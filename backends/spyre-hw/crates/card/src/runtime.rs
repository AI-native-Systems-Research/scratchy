// SPDX-License-Identifier: Apache-2.0
//! The typed card surface: streams, device addresses, launches, and the card's memory capacity —
//! flex-rs's own Rust types held directly, with no C ABI between this crate and its runtime.
//!
//! Errors are typed ([`HwError`]) and carry the refusing layer's own error; addresses are owned
//! `Arc<CompositeAddress>` values, not raw pointers; stream creation reports the bring-up or
//! context refusal; and [`DevAddr::from_chunk`] is infallible because building a descriptor value
//! cannot fail.
//!
//! Laws this surface holds:
//! - [`Stream::h2d`] takes its transfer length FROM THE SLICE — the over-read that motivated it
//!   is unrepresentable, not documented against.
//! - STREAM CREATION IS SERIALIZED — see the ⛔ doc on [`Stream::create`].
//! - Session-lifetime device handles are leaked ON PURPOSE at their drop sites (`OpProg`/
//!   `Executor` in [`crate::superdsc_exec`]) — see the ⛔ doc on [`DevAddr`].
//! - No process-wide card: one [`PfRuntime`] per open card, over the real senlib scheduler, and
//!   every stream and allocation names the `PfRuntime` it acts on.
//! - ONE LAUNCH STREAM PER CARD, minted at bring-up ([`PfRuntime::launches`]) with the step
//!   queue over it ([`PfRuntime::steps`]) — executors borrow it; the card's teardown drains it.
//! - THE STREAM SURFACE IS A ROLE TRAIT ([`CardStream`]): the doors the session code holds,
//!   stated once, with [`Stream`] as the PF's pure-delegation implementation.

use std::fmt;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

// ⭐ THE COLLECTIVE PLAN'S TWO WIRE FACTS ARE THE RUNTIME'S. The bundle crate is a leaf and cannot
// name flex-rs, so it declares the message cap and the flit itself; this is the one place both
// crates are in scope, and a disagreement fails the build here rather than cutting a fragment the
// card refuses or misaligning a window.
const _: () = {
    assert!(
        scratchy_target_spyre::bundle_code::collective::RDMA_MESSAGE_CAP_BYTES
            == flex_rs::scheduler::P2P_RDMA_WINDOW_SIZE
    );
    assert!(
        scratchy_target_spyre::bundle_code::collective::FLIT_BYTES
            == flex_rs::control_block_wire::Flits::BYTES
    );
};

use scratchy_target_spyre::bundle_code::collective::{
    PerRank, Rank, RecvWindow, Sid, TpWorld, WINDOW_SEGMENT,
};

use flex_rs::address::{Chunk, CompositeAddress, LogicalAddress, RegionId};
use flex_rs::allocator::{
    AllocationDirective, AllocationDirectiveError, FlexAllocator, FlexAllocatorError,
    FlexAllocatorInit,
};
pub use flex_rs::card::Card;
pub use flex_rs::card_table::{CardTable, CardTableError, EnumeratedCard};
// The claim is senlib-rs's ([`flex_rs::card_claim`]); the re-export keeps the
// `runtime::ClaimRefusal` path every consumer already speaks.
pub use flex_rs::card_claim::ClaimRefusal;
use flex_rs::compute::{BootstrapOffset, ComputeParams, KernelName, WireStamp};
use flex_rs::device_memory_allocator::DeviceMemoryAllocator;
use flex_rs::dma::{
    DmaDirection, DmaParams, DmaPipelineShape, DmaShaping, FillParams, FillPattern, FillPipeline,
    HostVirtualAddress, IovaAddress,
};
use flex_rs::flex_config::DeviceKind;
use flex_rs::iommu::{IommuMapping, PfIommuMapper};
use flex_rs::memory_region::{DomainId, MemoryType};
use flex_rs::numa::{CardCpus, PinError, PlacementError};
use flex_rs::pinned_host::{CardPin, HostPinError, PinIova, Pinned, PinnedMut};
use flex_rs::runtime::{RuntimeContext, RuntimeContextError};
use flex_rs::scheduler::{
    FlexAllocatorAddressResolver, HardwareSubmit, QueueCapacitySource, RdmaOperand, RdmaSendParams,
    SchedulerBackendConfig, SchedulerFactoryError, SenlibHardwareSubmit, SenlibQueueCapacity,
    TensorSegmentResolver, build_compute_cb, build_rdma_send_cb, create_scheduler,
};
use flex_rs::stream::{
    DeviceId, RuntimeStream, RuntimeStreamError, RuntimeStreamMode, RuntimeStreamPriority,
    SchedulerError, StreamId, UserCallback,
};
use flex_rs::topology::populate_domain_topology;
use scratchy_target_spyre::host_buf::HostBufError;

use crate::host_thread::CardHost;
use crate::pinned::{HostLead, HostLeadMut, HostPages, PinSource};

/// ⭐ ONE OPEN SPYRE CARD AND THE FLEX RUNTIME DRIVING IT. Nothing card-scoped is process-global:
/// every stream, allocation and capacity query goes through the `PfRuntime` it acts on, and a
/// process that drives several cards holds several (senlib serves them all in one process —
/// nickm5 held 8 open and linked at once, 2026-11-06). A one-card process is the same code with
/// one `PfRuntime`.
///
/// Built in two phases over a card its owner opened ([`WorldCards::claim`] then
/// [`WorldCards::build_all`]): the card BORROWED for `'a` — never cloned — its capacity read from
/// the card, then a real `RuntimeContext` over a `Pf` backend and a real `FlexAllocator` whose
/// address resolution is `FlexAllocatorAddressResolver` (production — see the
/// `flex_rs::scheduler` module doc). Every flex object the runtime holds (allocator, hardware
/// submitter, capacity source, IOMMU mapper, scheduler, context) borrows the card with the same
/// `'a`, so one card has one owner and the compiler — not a refcount — checks that nothing
/// outlives it.
pub struct PfRuntime<'a, T: ktir_superdsc::collective::Tp> {
    card: &'a flex_rs::card::Card,
    /// ⭐ THE CPUS THIS CARD'S HOST THREADS RUN ON — its NUMA node's, read from sysfs at open
    /// (`flex_rs::numa`). Its response worker, its host thread and its bring-up thread each pin
    /// themselves to it first.
    cpus: CardCpus,
    /// ⭐ THE CARD'S HOST — the thread a per-rank fan-out runs this card's share on when the card is
    /// a peer ([`crate::host_thread`]): a step's submit, a session's prepare. Spawned the first
    /// time a fan-out lends it a job, so a lead card never has one. Stopped by [`Self::shutdown`],
    /// or when the runtime drops.
    host: CardHost,
    memory: CardMemory,
    /// ⭐ THE CARD'S ONE IOMMU MAPPER — the scheduler's own, shared with every host buffer pinned
    /// for this card ([`flex_rs::pinned_host::PinnedHost`], [`Stream::pin_h2d`]), so one table records
    /// every mapping the card holds.
    mapper: Arc<PfIommuMapper<'a>>,
    rt: Arc<RuntimeContext<'a>>,
    /// ⭐ THE CARD'S ONE LAUNCH STREAM — minted once here, at bring-up, and
    /// BORROWED by every executor that launches on this card; never a
    /// per-session stream, whose serialization would hide what the card
    /// still owed from every host side. One stream per card is
    /// the law the step cadence rides: its FIFO is the submission order the
    /// [`steps`](Self::steps) queue's landings are drained in, and its
    /// teardown drain (this runtime's [`shutdown`](Self::shutdown), plus the
    /// handle's own Drop) is the one place a card's outstanding work is
    /// waited out.
    launches: Stream<'a>,
    /// ⭐ THE CARD'S STEP QUEUE — the landings of the steps submitted on
    /// [`launches`](Self::launches), in submission order (the flex step
    /// door's own law). ONE queue exists per card because one thread arms
    /// it: the worker's pipeline thread, which is also the only submitter —
    /// so the arm order IS the submission order, and draining pops landings
    /// in exactly the order the card retires them. In a sharded world only
    /// the LEAD rank's queue is ever armed (a step's landing is armed on the
    /// lead's doorbell; the collectives tie the peers, which settle through
    /// the lead's pick) — a peer's queue exists and stays empty, the same
    /// shape every card gets.
    steps: flex_rs::step::StepQueue<'a>,
    /// This card's p2p link, when it runs one rank of a sharded world — set once, by
    /// [`link_peers`]. A card's `XSEG` entries point at one window's slots, so the card holds at
    /// most one link for its life.
    link: std::sync::OnceLock<PeerLink<T>>,
}

impl<'a, T: ktir_superdsc::collective::Tp> fmt::Debug for PfRuntime<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PfRuntime")
            .field("pci", &self.card.pci())
            .field("cpus", &self.cpus)
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

impl<'a, T: ktir_superdsc::collective::Tp> PfRuntime<'a, T> {
    /// Build one card's runtime over a card its owner already opened ([`WorldCards::claim`])
    /// — the card BORROWED for `'a`, its capacity read from the card.
    ///
    /// Single on-card domain (`DomainId(0)`), unconditionally: nothing in this codebase has ever
    /// asked the topology which domain is real, and this module does not invent a multi-domain
    /// topology query that has no call site anywhere else.
    ///
    /// ⭐ THE CALLING THREAD IS THE CARD'S BRING-UP THREAD: it is pinned to the card's NUMA node
    /// before anything is built, so the host buffers the allocator's first touch lands on that
    /// node. [`WorldCards::build_all`] opens each card's build on its own scoped thread, so each
    /// thread lands on its card's node.
    ///
    /// `scope` is the SERVE SPAN's scope: `create_scheduler` parks its completion threads on it,
    /// so they run until the serve span ends and are joined at its close — the flex-rs law that
    /// the completion thread rides a caller's scope, never a thread of its own. That is why
    /// `'a` (the card's lifetime) must outlive `'scope`: the threads the scope joins borrow the
    /// hardware objects built here.
    fn build<'scope>(
        open: &'a OpenCard,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Self, BringUpError>
    where
        'a: 'scope,
    {
        let OpenCard { index, card } = open;
        let (index, pci) = (*index, card.pci());
        let cpus = CardCpus::read(pci).map_err(BringUpError::Placement)?;
        cpus.pin_current_thread().map_err(BringUpError::Pin)?;
        tracing::info!("[spyre-card] card {index} ({pci}): host threads on {cpus}");
        let host = CardHost::new(index, cpus.clone());
        // Real single on-card domain, sized off the card's actual HBM capacity and RCU core count —
        // `flex::populateDomainTopology` (`device_memory_topology.cpp`), ported natively as
        // `topology::populate_domain_topology`. A hardcoded placeholder here once mis-sized the
        // domain and caused a real `FlexAllocator` OOM during hardware testing — the capacity must
        // come from the card, not a literal.
        let memory = CardMemory(card.memory_bytes().map_err(BringUpError::Memory)?);
        let topo = populate_domain_topology(memory.0);

        let init = FlexAllocatorInit::default();
        let dma = DeviceMemoryAllocator::new(card, flex_rs::allocator::DEVICE_ALIGNMENT);
        let allocator = Arc::new(Mutex::new(
            FlexAllocator::new(init, topo, dma).map_err(BringUpError::AllocatorInit)?,
        ));

        let addr_resolver: Arc<dyn TensorSegmentResolver> =
            Arc::new(FlexAllocatorAddressResolver::new(allocator.clone()));
        let hw: Arc<dyn HardwareSubmit + 'a> =
            Arc::new(SenlibHardwareSubmit::new(card, cpus.clone()));
        let capacity: Arc<dyn QueueCapacitySource + 'a> = Arc::new(SenlibQueueCapacity::new(card));
        // `PfIommuMapper::new` derives the page size itself via `sysconf(_SC_PAGESIZE)`, matching
        // the real C++'s `PfIommuMapper::PfIommuMapper`'s `page_size_(common::page_size())`
        // (`pf_iommu_mapper.cpp:41-42`).
        let iommu_mapper = flex_rs::iommu::PfIommuMapper::new(card);
        // `DeviceKind::Pf` is hardcoded, not read from `RuntimeConfig::flex_device()`:
        // `Card::open` (the real senlib bring-up call) only ever opens a PF device
        // (`SenPci::pf(addr)`, in cxx-shim/senlib_ffi.cpp) — there is no VF/MOCK bring-up path
        // here for a config-selected `DeviceKind` to route to. `create_scheduler` still checks
        // `SPYRE_CHIP` against what `RuntimeSchedulerFactory` actually supports (`1P0`).
        let scheduler = create_scheduler(
            &DeviceKind::Pf,
            SchedulerBackendConfig::Real(hw, capacity, addr_resolver, iommu_mapper.clone()),
            scope,
        )
        .map_err(BringUpError::Scheduler)?;

        let rt = RuntimeContext::create(DeviceId(i64::from(index)), scheduler, allocator);
        // ⭐ THE ONE LAUNCH STREAM, minted at bring-up — serialized with every
        // other stream creation (see the ⛔ doc on [`Stream::create`]), with
        // the step queue over it in the same breath: a card whose launch
        // stream cannot open does not open at all ([`BringUpError::LaunchStream`]),
        // so an executor never reaches for a launch stream that is not there.
        let launches = Stream::open(
            &rt,
            RuntimeStreamPriority::Normal,
            RuntimeStreamMode::StrictOrdering,
            false,
        )
        .map_err(BringUpError::LaunchStream)?;
        let steps = launches.step_queue().map_err(BringUpError::LaunchStream)?;
        Ok(Self {
            card,
            cpus,
            host,
            memory,
            mapper: iommu_mapper,
            rt,
            launches,
            steps,
            link: std::sync::OnceLock::new(),
        })
    }

    /// The senlib card this runtime drives — borrowed for the card's own `'a`, not refcounted.
    pub fn card(&self) -> &'a flex_rs::card::Card {
        self.card
    }

    /// The card's one IOMMU mapper — what a host buffer is pinned for this card through.
    pub fn mapper(&self) -> &Arc<PfIommuMapper<'a>> {
        &self.mapper
    }

    /// The CPUs this card's host threads run on — its NUMA node's, read at [`Self::open`]. A
    /// thread that drives this card calls `pin_current_thread` on it first.
    pub fn cpus(&self) -> &CardCpus {
        &self.cpus
    }

    /// The card's host — where a per-rank fan-out runs this card's share as a peer.
    pub(crate) fn host(&self) -> &CardHost {
        &self.host
    }

    /// This card's key in the RB telemetry ring (`flex_rs::rb_telemetry::RbTiming::source`) —
    /// the same identity its hardware submitter records completions under, from the one
    /// definition both read ([`flex_rs::card::Card::telemetry_key`]).
    pub fn telemetry_key(&self) -> usize {
        self.card.telemetry_key()
    }

    /// This card's p2p link, when it runs one rank of a sharded world ([`link_peers`]).
    pub fn link(&self) -> Option<&PeerLink<T>> {
        self.link.get()
    }

    /// The flex `RuntimeContext` driving this card — for flex-level probes that drive the runtime's
    /// own types directly (`examples/shared_host_pool_probe.rs`).
    pub fn context(&self) -> &Arc<RuntimeContext<'a>> {
        &self.rt
    }

    /// ⭐ THE CARD'S ONE LAUNCH STREAM — the stream every executor on this
    /// card borrows to launch. Executors do NOT mint streams: one stream per
    /// card is the law (see the field's ⭐ doc), so a card's submissions all
    /// ride one FIFO and the [`steps`](Self::steps) queue's order is that
    /// FIFO's order.
    pub fn launches(&self) -> &Stream<'a> {
        &self.launches
    }

    /// ⭐ THE CARD'S STEP QUEUE — the landings of this card's submitted
    /// steps, in submission order. The worker's pipeline thread (the one
    /// submitter) arms a step's landing right after the submit that carries
    /// it; the drain pops from the front. See the field's ⭐ doc for the
    /// single-submitter law and the lead-rank law.
    pub fn steps(&self) -> &flex_rs::step::StepQueue<'a> {
        &self.steps
    }

    /// THE CARD'S REAL MEMORY CAPACITY, read from the card at [`Self::open`] — the one
    /// [`CardMemory`] constructor. A card that cannot report its capacity does not open, so a
    /// caller holding a `PfRuntime` never has a capacity to guess.
    pub fn memory(&self) -> CardMemory {
        self.memory
    }

    /// Tear this card's RuntimeContext down — the one-shot leak probe. BREAKS every live session
    /// on this card: their streams and allocations answer `NotCreated` from here on.
    pub fn reset(&self) -> Result<(), HwError> {
        self.rt.reset().map_err(HwError::Reset)
    }

    /// Stop this card's completion thread — the vendor's own teardown door (`Shutdown`), reached
    /// through the runtime context. Bounded by that door's own law, unchanged: a 5 s drain
    /// window for what is still pending, then a force flag and a wait for the exit signal.
    /// After this the card's sessions are dead; [`Self::reset`] is the mid-process probe, this
    /// is teardown — the serve span calls it on every card before it releases the scope the
    /// completion threads live on.
    ///
    /// ⭐ THE LAUNCH STREAM DRAINS FIRST: the one stream every executor on
    /// this card borrowed is the card's own, so the card's teardown — not
    /// each borrower's — is where its outstanding work is waited out
    /// (`drain_for_teardown`, the door that also waits on an errored
    /// stream). Its deferred error, if any, is logged by the stream's own
    /// teardown path, never swallowed into this void return's silence on
    /// purpose: teardown is past the point a caller could act on it.
    ///
    /// The card's host thread, if it ever ran, stops last.
    pub fn shutdown(&self) {
        let _ = self.launches.drain_for_teardown();
        self.rt.shutdown();
        self.host.stop();
    }
}

/// The alias the PF-concrete consumers name the PF runtime by — the worker's card types, the
/// world bring-up ([`WorldCards`], [`ServeSpan`]), the PF-only doors ([`link_peers`],
/// [`point_landing_slots`]) and the probes/examples. A consumer the VF proof must reach names
/// [`CardSurface`] instead; this alias exists so those PF-concrete spellings keep meaning exactly
/// [`PfRuntime`], never a role hidden behind one name. No parameter bounds: an alias's bounds
/// are never enforced at its use sites, so stating one is noise the lint rightly rejects.
pub type CardRuntime<'a, T> = PfRuntime<'a, T>;

/// ⭐ 4b — A ROLE'S REPLAY IMAGE, as the submit door reads it: how many CBs the image carries.
/// Scratchy's own image-bound — flex-rs's `CanvasPayload` sits on the role's BATCH types
/// (`ComputeWireBatch` / `VfCanvasBatch`), not on the rendered images a session caches between
/// steps, so this trait is the one statement of "an image is countable CBs" the replay player
/// and the cache accounting read. The PF's image is
/// `Arc<Vec<ControlBlockWire>>` ([`CardStream::Rendered`]).
pub trait RenderedCanvas: Send + Sync + 'static {
    /// The CBs the image carries.
    fn num_cbs(&self) -> usize;
}

impl RenderedCanvas for Arc<Vec<ControlBlockWire>> {
    fn num_cbs(&self) -> usize {
        self.len()
    }
}

/// ⭐ 4b — THE STREAM SURFACE EVERY ROLE SERVES: the doors the session code holds, stated once
/// over the role's own stream type, exactly as [`CardSurface`] states the runtime's doors. The
/// PF's implementation is [`Stream`], and every door of that implementation is PURE DELEGATION
/// to the inherent method that already held the law — no body moves, no law is restated — so a
/// role-generic consumer (`Executor` over `R: CardSurface<'a, T>`) compiles against
/// `R::Stream` unchanged while the PF's behavior stays byte-for-byte what it was.
///
/// What is deliberately NOT here: the PF-only stream doors — [`Stream::create`] (the surface's
/// [`CardSurface::create_stream`] mints it), [`Stream::step_queue`], [`Stream::drain_for_teardown`]
/// — stay on the PF type or ride the surface, never a second statement of a door this trait
/// already names.
///
/// ⭐ THE STEP-IMAGE DOOR IS ROWS, NOT ONE CANVAS ([`Self::submit_step_image`]): a role submits
/// a step's image ROWS because that is the most a role can be promised to share — the PF
/// concatenates them into one canvas and rings one doorbell; a role whose images cannot be
/// concatenated (sealed per-record wire) submits them as consecutive pipelined submissions with
/// the landing on the last. The EDEP1 lead law lives in the PF's implementation of that door,
/// stated once there.
pub trait CardStream<'a>: Send + Sync {
    /// Wait for every submission this stream owes.
    fn synchronize(&self) -> Result<(), HwError>;

    /// The stream's sticky error state — see [`Stream::is_dead`]'s own law (the waiter's
    /// dead-stream escape).
    fn is_dead(&self) -> bool;

    /// Async H2D of `src`, a page-aligned buffer's leading bytes, into `addr` — the lead-length
    /// law is the door's own ([`Stream::h2d`]).
    fn h2d(&self, src: HostLead<'_>, addr: &DevAddr) -> Result<(), HwError>;

    /// Async D2H into `dst`, a page-aligned buffer's leading bytes, from the device window
    /// `addr`.
    fn d2h(&self, dst: HostLeadMut<'_>, addr: &DevAddr) -> Result<(), HwError>;

    /// Device-side zero fill of `addr` — the card writes the pattern itself
    /// ([`Stream::fill_zero`]).
    fn fill_zero(&self, addr: &DevAddr) -> Result<(), HwError>;

    /// The compute-pipeline H2D with the op's completion callback armed — the shadow-write
    /// law's quiet point ([`Stream::h2d_on_compute_signaled`]). The window's host bytes are
    /// LENT at its extent (`lend` — the step stage's slot); a role whose stream DMAs host
    /// pointers unwraps them, the PF's pre-mapped iova rides the pin.
    fn h2d_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<ReadSignal, HwError>;

    /// [`Self::h2d_on_compute_signaled`] with no landing of its own — a step's send that
    /// another send FIFO-behind it on this stream lands for ([`Stream::h2d_on_compute`]).
    fn h2d_on_compute<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<(), HwError>;

    /// The compute-pipeline D2H with the op's completion callback armed — the read-scoped
    /// drain's one park ([`Stream::d2h_on_compute_signaled`]). The window's host bytes are
    /// LENT at its extent (`lend` — the read ring's slot); a role whose stream DMAs host
    /// pointers unwraps them, the PF's pre-mapped iova rides the pin.
    fn d2h_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> PinnedMut<'s>,
    ) -> Result<ReadSignal, HwError>;

    /// Submit a staged batch as ONE doorbell ([`Stream::submit_batch`]'s own law: a plain
    /// compute batch takes the per-op door, a collective's batch is rendered and submitted as
    /// wires with the leased tags stamped on).
    fn submit_batch(
        &self,
        items: &[BatchedCb],
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError>;

    /// Render the wire bytes of a staged batch WITHOUT submitting it — the image-render door
    /// ([`Stream`'s PF body, moved here whole]): the same `build_compute_cb` /
    /// `build_rdma_send_cb` the submit path runs, at caller-chosen tags, over the role's own
    /// resolver. Nothing here rings a doorbell, leases a tag, or touches a queue: the images
    /// are plain data until [`Self::submit_step_image`] submits them.
    fn render_batch(&self, items: &[BatchedCb], first_tag: u32) -> Result<Self::Rendered, HwError>;

    /// ⭐ SUBMIT ONE STEP'S IMAGE ROWS — the replay player's door. The rows are the step's
    /// launch rows in walk order, each a [`Self::render_batch`] image; `pipeline_barrier` is
    /// the OR of the step's per-row host fences; `land` is the `*_signaled` twin's hook on the
    /// submission. The PF concatenates the rows into ONE canvas (stamping the EDEP1 lead law
    /// on the first CB) and rings ONE doorbell; a role that cannot concatenate its images
    /// submits them as consecutive pipelined submissions with the landing on the last. An
    /// empty run of rows is the submit door's own empty-batch refusal, never a new check here.
    fn submit_step_image<'r>(
        &self,
        rows: impl Iterator<Item = &'r Self::Rendered>,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError>;

    /// The role's replay image — what [`Self::render_batch`] produces and
    /// [`Self::submit_step_image`] consumes. PF: `Arc<Vec<ControlBlockWire>>`.
    type Rendered: RenderedCanvas;
}

/// ⭐ B4 — THE RUNTIME IS A ROLE TRAIT WITH TWO STRUCTS, NOT ONE STRUCT WITH A ROLE PARAMETER.
///
/// The `&'a Card` vs `&'a mut VfCard` asymmetry (a VF backend owns its card exclusively) breaks a
/// uniform `PfRuntime<'a, R, T>`: the fields differ. So this trait states the ONE runtime surface
/// scratchy's consumers hold, and each role implements it once — flex-rs's own `StreamRole`
/// pattern (`flex_rs::stream`): [`PfRuntime`] is today's runtime over `RuntimeContext` +
/// `FlexAllocator` + `create_scheduler`; a second role supplies its own placement and mapping
/// without this trait naming PF types.
///
/// What is deliberately NOT here: the PF-only doors — [`PfRuntime::card`], [`PfRuntime::link`],
/// [`PfRuntime::context`], [`PfRuntime::memory`] — stay on the PF type, and a consumer that
/// needs one names [`PfRuntime`] (or the [`CardRuntime`] alias). The WORLD doors
/// ([`Self::link_peers`]/[`Self::point_landing_slots`]) are the exception step 5 made: the
/// worker's load body is role-generic and calls them, so they live on the surface with their
/// laws in the PF impls and each role's impl stating its own world's fact — still never an
/// enum arm refusing at runtime.
///
/// ⛔ A SURFACE OVER `'a` IS LIVE FOR `'a` (`where Self: 'a`), stated HERE and nowhere else. The
/// trait's doors hand out `Self::Stream` borrows (streams over `'a`, [`CardStream`]) and pins
/// out of `&self`, so a runtime that serves
/// a surface for `'a` cannot die inside `'a` — and every consumer bound (`R: CardSurface<'a, T>`)
/// inherits the fact instead of restating `R: 'a` at its own door.
pub trait CardSurface<'a, T: ktir_superdsc::collective::Tp>: Send + Sync
where
    Self: 'a,
{
    /// The role's pre-mapped-H2D pin — the guard that owns the role's IOMMU mapping of a host
    /// slice and borrows the bytes it pinned (PF: [`H2dPin`]), so the iova a window is sent from
    /// and the host bytes it reads are derived from ONE value. Minted only by [`Self::pin_h2d`],
    /// sent only by [`Self::send_pinned_window`].
    type H2dPin<'p>
    where
        'a: 'p;

    /// ⭐ THE ROLE THE RUNTIME SERVES — flex-rs's own [`flex_rs::stream::StreamRole`], so the
    /// surface's step queue ([`Self::steps`]) is the role's queue type exactly as flex-rs
    /// states it. PF: [`flex_rs::stream::Pf`].
    type Role: flex_rs::stream::StreamRole;

    /// ⭐ THE ROLE'S STREAM TYPE — the [`CardStream`] this surface's stream doors hand out
    /// ([`Self::launches`], [`Self::create_stream`], [`Self::pin_h2d`]). PF: [`Stream`].
    type Stream: CardStream<'a>;

    /// ⭐ THE CARD'S ONE LAUNCH STREAM — every executor on this card borrows it to launch (the
    /// field law on [`PfRuntime`]).
    fn launches(&self) -> &Self::Stream;

    /// ⭐ THE CARD'S STEP QUEUE — the landings of the steps submitted on the launch stream, in
    /// submission order (the flex step door's own law), over the role's stream
    /// ([`Self::Role`]).
    fn steps(&self) -> &flex_rs::step::StepQueue<'a, Self::Role>;

    /// The CPUs this card's host threads run on — its NUMA node's. A thread that drives this card
    /// pins itself to them first.
    fn cpus(&self) -> &CardCpus;

    /// ⭐ THE CARD'S HOST — the persistent thread a per-rank fan-out runs this card's share on
    /// when the card is a peer ([`crate::host_thread`]): a step's submit, a session's prepare.
    /// Spawned the first time a fan-out lends it a job, so a lead card never has one. Each role's
    /// runtime states its own; the thread is pinned to the card's NUMA node ([`Self::cpus`]) the
    /// moment it spawns.
    fn host(&self) -> &CardHost;

    /// This card's key in the RB telemetry ring — the identity its hardware submitter records
    /// completions under.
    fn telemetry_key(&self) -> usize;

    /// Tear this runtime down — the one-shot leak probe. BREAKS every live session on this card.
    fn reset(&self) -> Result<(), HwError>;

    /// ⭐ STOP THIS CARD'S HOST THREADS — the serve span's join-law door ([`ServeSpan`]'s Drop):
    /// bounded drain, then force, so the span's scope joins threads that are already stopping,
    /// never parked ones. PF: the vendor's teardown door ([`PfRuntime::shutdown`]); a role whose
    /// threads end another way states its own stop here. NOT [`Self::reset`] — that is the
    /// mid-process leak probe; this is teardown.
    fn halt(&self);

    /// ⭐ THE ROLE'S TENSOR CAPACITY, in bytes — the census's funding fact, or `None` on a role
    /// that states no capacity number (its quota door is a refusal at allocation, not a total to
    /// budget against; the VF's firmware answers Allocate with Grant-or-Refused and reports no
    /// total). A census that reads `None` funds no optional residency — the role's own law.
    fn tensor_capacity(&self) -> Option<u64>;

    /// ⭐ THE WORLD DOOR: LINK A SHARDED WORLD'S CARDS — each card's base-address table gets
    /// every peer's region-2 address, and every peer's route to it exists, before the entry that
    /// names the address is installed ([`link_peers_pf`]'s law, which IS the PF impl). A role
    /// with no peer link REFUSES BY NAME — the `seat()`/`Unlinked` precedent for the same
    /// no-link fact. Only a sharded bundle reaches this door (a world of one bakes no window),
    /// and a role that cannot serve a sharded world is refused at its own bring-up first.
    fn link_peers(
        &self,
        peers: &PerRank<T, Self>,
        window: RecvWindow<T>,
    ) -> Result<(), AttachRefusal<T>>
    where
        Self: Sized;

    /// ⭐ THE WORLD DOOR: POINT EVERY CARD'S LANDING SLOTS AT ITS RECEIVE WINDOW — the owner
    /// session's, once its weight segment exists (the loader calls this on the card the owner
    /// seats). The PF impl is the session-level law's body (each executor's slots, then the
    /// one-address check); a role that serves a world of ONE states that world's fact here —
    /// there are no slots to point, the PF body's own `!SHARDED` early-return's law.
    fn point_landing_slots<'c>(
        &self,
        peers: &PerRank<T, Self>,
        sess: &mut crate::sdsc_runner::SuperDscSession<'a, 'c, T, Self>,
    ) -> anyhow::Result<()>
    where
        Self: Sized;

    /// THE ALLOC DOOR — `nbytes` of device memory of the given [`MemoryType`], FOR the VA
    /// segment slot `slot` (B8: the vendor's VF addressing law keys every allocation to the
    /// segment its windows serve, so the door carries the slot and each role reads its own
    /// placement law out of it — the PF's `FlexAllocator` ignores it, the VF's pools by it).
    /// [`DevAddr::alloc`] is this door's free-fn spelling, so the law is stated once per role.
    fn alloc(
        &self,
        slot: crate::plan::AllocSlot,
        nbytes: ByteSize,
        kind: MemoryType,
    ) -> Result<DevAddr, HwError>;

    /// The seat a session over `code` takes on this card —
    /// [`crate::superdsc_exec::RankSeat::of`]'s law (stated once, there) over this role's link
    /// fact. PF: the card's p2p link ([`PfRuntime::link`]); a role with no peer link seats a
    /// world of one and refuses a sharded bundle by name.
    fn seat(
        &self,
        code: &scratchy_target_spyre::bundle_code::BundleCode<'_, T>,
    ) -> Result<crate::superdsc_exec::RankSeat<T>, crate::superdsc_exec::SeatRefusal<T>>;

    /// A dedicated stream of this role's — [`Stream::create`]'s values on PF (Normal priority,
    /// STRICT_ORDERING, untracked): the load stream a session's one-time uploads ride, drained
    /// before the session's first step. NOT the launch stream ([`Self::launches`]).
    fn create_stream(&self) -> Result<Self::Stream, HwError>;

    /// ⭐ THE PRE-MAPPED H2D PIN DOOR — pin `src` on `stream` for pre-mapped sends, through the
    /// role's own mapping (what `PfIommuMapper::new(card)` provides on PF; a second role supplies
    /// its own). The guard that comes back owns the mapping and borrows the slice it pinned.
    fn pin_h2d<'p>(
        &self,
        stream: &'p Self::Stream,
        src: &'p [u8],
    ) -> Result<Self::H2dPin<'p>, HwError>
    where
        'a: 'p;

    /// Send byte range `range` of a pin's shadow into `window` — the pre-mapped transfer, from
    /// the role's mapping (the pin's own [`H2dPin::send_window`] on PF).
    fn send_pinned_window<'p>(
        &self,
        pin: &Self::H2dPin<'p>,
        window: &DevAddr,
        range: std::ops::Range<usize>,
    ) -> Result<(), HwError>
    where
        'a: 'p;

    /// ⭐ THE ROLE'S PIN SOURCE — a cheap clonable handle that pins a whole host mapping on this
    /// card, stating the iova the mapping gives each byte ([`PinSource`]'s own law, the role's
    /// container behind it). The readback ring's slot, the step stage's slot, and the selftest's
    /// pack pin through it — the bytes and their iova derive from one value, whatever container
    /// this role's card maps through.
    fn pin_source(&self) -> std::sync::Arc<dyn PinSource<'a> + 'a>;
}

impl<'a, T: ktir_superdsc::collective::Tp> CardSurface<'a, T> for PfRuntime<'a, T> {
    type H2dPin<'p>
        = H2dPin<'p, 'a>
    where
        'a: 'p;
    type Role = flex_rs::stream::Pf;
    type Stream = Stream<'a>;

    fn launches(&self) -> &Stream<'a> {
        PfRuntime::launches(self)
    }

    fn steps(&self) -> &flex_rs::step::StepQueue<'a> {
        PfRuntime::steps(self)
    }

    fn cpus(&self) -> &CardCpus {
        PfRuntime::cpus(self)
    }

    fn host(&self) -> &CardHost {
        PfRuntime::host(self)
    }

    fn telemetry_key(&self) -> usize {
        PfRuntime::telemetry_key(self)
    }

    fn reset(&self) -> Result<(), HwError> {
        PfRuntime::reset(self)
    }

    fn halt(&self) {
        PfRuntime::shutdown(self)
    }

    fn tensor_capacity(&self) -> Option<u64> {
        Some(self.memory.tensor_capacity())
    }

    fn link_peers(
        &self,
        peers: &PerRank<T, Self>,
        window: RecvWindow<T>,
    ) -> Result<(), AttachRefusal<T>> {
        link_peers_pf(peers, window)
    }

    fn point_landing_slots<'c>(
        &self,
        peers: &PerRank<T, Self>,
        sess: &mut crate::sdsc_runner::SuperDscSession<'a, 'c, T, Self>,
    ) -> anyhow::Result<()> {
        point_landing_slots_pf(peers, sess)
    }

    /// The slot is IGNORED here by law: the PF's placement is the `FlexAllocator`'s, stated
    /// once there (B8) — the door carries the slot for the roles whose addressing keys on it.
    fn alloc(
        &self,
        _slot: crate::plan::AllocSlot,
        nbytes: ByteSize,
        kind: MemoryType,
    ) -> Result<DevAddr, HwError> {
        let directive = AllocationDirective::new(
            flex_rs::domain::PlacementPolicy::Bind,
            vec![DomainId(0)],
            None,
            kind,
        )
        .map_err(|e| HwError::Alloc(AllocError::Directive(e)))?;
        let allocator = self
            .rt
            .get_allocator()
            .map_err(|e| HwError::Alloc(AllocError::Context(e)))?;
        let mut guard = allocator.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .allocate(nbytes, &directive)
            .map(|a| DevAddr(Arc::new(a)))
            .map_err(|e| HwError::Alloc(AllocError::Allocator(e)))
    }

    fn seat(
        &self,
        code: &scratchy_target_spyre::bundle_code::BundleCode<'_, T>,
    ) -> Result<crate::superdsc_exec::RankSeat<T>, crate::superdsc_exec::SeatRefusal<T>> {
        crate::superdsc_exec::RankSeat::of(code, self.link.get())
    }

    fn create_stream(&self) -> Result<Stream<'a>, HwError> {
        Stream::create(self)
    }

    fn pin_h2d<'p>(
        &self,
        stream: &'p Stream<'a>,
        src: &'p [u8],
    ) -> Result<Self::H2dPin<'p>, HwError>
    where
        'a: 'p,
    {
        // One mapper per pin, where prepare held one per prepare: the mapper is its page size and
        // a table (`PfIommuMapper::new`), and every mapping the door mints carries its own
        // `Arc<PfIommuMapper>` and unpins through it — so the pins and unpins are the same pins
        // and unpins, each owning its table entry instead of sharing prepare's.
        let mapper = PfIommuMapper::new(self.card);
        stream.pin_h2d(&mapper, src)
    }

    fn send_pinned_window<'p>(
        &self,
        pin: &Self::H2dPin<'p>,
        window: &DevAddr,
        range: std::ops::Range<usize>,
    ) -> Result<(), HwError>
    where
        'a: 'p,
    {
        pin.send_window(window, range)
    }

    fn pin_source(&self) -> std::sync::Arc<dyn PinSource<'a> + 'a> {
        Arc::new(PfPinSource(Arc::clone(self.mapper())))
    }
}

/// The PF's pin source — the runtime's own one IOMMU mapper ([`PfRuntime::mapper`]), cloned
/// cheap exactly as the stage's slots always held it.
struct PfPinSource<'a>(Arc<PfIommuMapper<'a>>);

impl<'a> PinSource<'a> for PfPinSource<'a> {
    fn pin(&self, buf: &HostPages) -> Result<Box<dyn PinIova + Send + Sync + 'a>, HwError> {
        Ok(Box::new(
            CardPin::of(&self.0, buf).map_err(HwError::HostPin)?,
        ))
    }
}

/// `flex::PROG_OFFSET_BASE` — the device VA base every `job_bin_ptr` is rebased by at launch.
pub fn prog_offset_base() -> u64 {
    flex_rs::compute::PROG_OFFSET_BASE.0
}

/// ⛔⛔⛔ THE CARD'S OWN MEMORY CAPACITY — AND THE ONLY THING A KV BUDGET MAY BE DERIVED FROM.
///
/// 🛑 THE BUG THIS TYPE EXISTS TO MAKE UNREPRESENTABLE. The superdsc KV pool was sized from
/// `const POOL_BUDGET_BYTES: u64 = 8 GiB` — a literal with no relationship to the device it sized a
/// real allocation on. The card reports 114688 MB, so it was **14x too small**, and a bare
/// `scr serve` refused itself with arithmetic that never mentioned the card. A second copy of the
/// same literal (`determine_available_memory` returning `8usize << 30`) then capped the pool the
/// first one had already mis-sized. Both were plain integers, so nothing could tell them apart from
/// a measurement.
///
/// ⛔ AND THE SAME MISTAKE HAD ALREADY BEEN PAID FOR ONE LAYER DOWN: `build_runtime` sized the
/// allocator's domain off a 32 GiB placeholder until a real `FlexAllocator` OOM on hardware found
/// it. Fixing that one did not stop this one, because a `u64` from
/// `flex_senlib_device_memory_size()` and a `u64` written `8 * 1024 * 1024 * 1024` are the same
/// type. So they are not the same type any more.
///
/// The private field is the whole guard: [`PfRuntime::build`] is the ONLY constructor in the
/// crate, and it can only answer from `DeviceHandle::GetDmpaSize()`. A future literal cannot be
/// spent where a `CardMemory` is demanded — `8 * 1024 * 1024 * 1024` does not typecheck as one — so
/// re-introducing a hardcoded KV budget is a BUILD ERROR, not a silently mis-sized pool. That is the
/// [[guard-every-crash-at-build-time]] discipline applied to the quantity that actually regressed.
///
/// The guard, as a build failure — the exact literal that was there, in the slot it was there in:
///
/// ```compile_fail,E0603
/// // `POOL_BUDGET_BYTES = 8 GiB` cannot be reconstituted: the tuple field is private, so a
/// // literal has no way into the type the budget arithmetic demands.
/// let _budget = scratchy_target_spyre_card::runtime::CardMemory(8 * 1024 * 1024 * 1024);
/// ```
///
/// ```compile_fail,E0308
/// // ...and it cannot be smuggled in as a bare integer either.
/// fn wants_the_card(_: scratchy_target_spyre_card::runtime::CardMemory) {}
/// wants_the_card(8 * 1024 * 1024 * 1024);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct CardMemory(u64);

// ⛔ THE EMITTER'S CEILING AND THE ALLOCATOR'S ARE ONE NUMBER. `scratchy_spyre_bundle` is a leaf
// (it may depend on neither end of the pipeline), so it states `MAX_SEGMENT_BYTES` itself; this is
// the only crate that sees both, and it refuses to compile if they ever diverge — the build-time
// segment guard would otherwise silently stop matching what the card can serve.
const _: () = assert!(
    scratchy_target_spyre::bundle_code::MAX_SEGMENT_BYTES == flex_rs::allocator::MAX_REGION_BYTES
);

impl CardMemory {
    /// The card's TOTAL capacity in bytes — the number to REPORT, not the number to size an
    /// allocation from. See [`Self::tensor_capacity`] / [`Self::max_single_allocation`], which are
    /// the two quantities an allocation actually has to fit.
    ///
    /// Deliberately not `From<u64>`/`new`: the value leaves this type freely, but nothing outside
    /// [`PfRuntime::build`] can put one IN.
    pub const fn bytes(self) -> u64 {
        self.0
    }

    /// ⛔⛔⛔ THE BYTES A TENSOR ALLOCATION CAN ACTUALLY BE SERVED FROM — **not** the card.
    ///
    /// `FlexAllocator::pre_allocate_regions` carves the card into
    /// [`flex_rs::allocator::DEFAULT_MAX_REGIONS`] equal regions and reserves the first
    /// [`flex_rs::allocator::DEFAULT_NUM_PROGRAM_REGIONS`] of them for PROGRAM memory. A tensor
    /// allocation may only be served from the rest, so a budget derived from the whole card
    /// over-states what exists by one region's worth.
    ///
    /// 🛑 MEASURED, and it is the same class of bug [`CardMemory`] was created to stop — provenance
    /// was guarded, MEANING was not. `bytes()` (114,688 MB on dd2) was spent where this belonged, so
    /// the paged KV budget printed `86491 MB` while the allocator's own OOM diagnostic for the very
    /// next allocation reported `total_capacity_bytes=103079215104` — 96 GiB, i.e. 6 of 7 regions.
    /// The pool that budget sizes is one allocation on that same 96 GiB, so the missing 16 GiB was
    /// never the KV cache's to spend.
    pub const fn tensor_capacity(self) -> u64 {
        let regions = flex_rs::allocator::DEFAULT_MAX_REGIONS as u64;
        let program = flex_rs::allocator::DEFAULT_NUM_PROGRAM_REGIONS as u64;
        self.region_bytes() * (regions - program)
    }

    /// ⛔ THE LARGEST **SINGLE** ALLOCATION THIS CARD CAN SERVE = one region.
    ///
    /// A `FlexAllocator` allocation is satisfied from ONE pre-allocated region
    /// (`allocate_in_region`): the free space of several regions never combines. So an allocation
    /// larger than a region fails with plenty free — the exact fault shape that reads as a
    /// self-contradictory OOM (`requested_bytes=17365082112, free_space_bytes=103048964224`), and
    /// the reason the granite-3.1-8b fp16 weight segment (16.17 GiB) cannot load on a card whose
    /// regions are 16 GiB.
    pub const fn max_single_allocation(self) -> u64 {
        self.region_bytes()
    }

    /// One region's size, exactly as `pre_allocate_regions` computes it: an equal share of the card,
    /// capped at the hardware ceiling.
    const fn region_bytes(self) -> u64 {
        let per = self.0 / flex_rs::allocator::DEFAULT_MAX_REGIONS as u64;
        if per < flex_rs::allocator::MAX_REGION_BYTES {
            per
        } else {
            flex_rs::allocator::MAX_REGION_BYTES
        }
    }
}

/// Every failure the card surface can report. Distinct failures stay distinct: the runtime's own
/// refusal ([`HwError::Stream`]), the H2D length door refusing BEFORE submission
/// ([`HwError::OverrunsRegion`]), the handle outliving its runtime ([`HwError::StreamGone`]),
/// bring-up ([`HwError::BringUp`]), stream creation ([`HwError::StreamCreate`]), allocation
/// ([`HwError::Alloc`]) and reset ([`HwError::Reset`]) are different facts, not renderings of
/// `rc=-1`.
#[derive(Debug)]
pub enum HwError {
    /// The runtime rejected the launch, or `synchronize()` rethrew a deferred device error.
    Stream(RuntimeStreamError),
    /// The host slice is longer than the device region it targets — refused before submission.
    OverrunsRegion { len: u64, region: u64 },
    /// The stream no longer exists in its runtime: destroyed, or the `RuntimeContext` was reset.
    StreamGone,
    /// Opening a card's runtime failed.
    BringUp(Arc<BringUpError>),
    /// `RuntimeContext::create_stream` refused the new stream.
    StreamCreate(RuntimeContextError),
    /// A device-memory allocation was refused.
    Alloc(AllocError),
    /// `RuntimeContext::reset` refused.
    Reset(RuntimeContextError),
    /// Rendering compute-CB wire images OFF the submit path refused — the CB
    /// encoder cannot express an operand ([`CardStream::render_batch`]).
    /// Never a submission: nothing was sent to the device.
    CbRender(SchedulerError),
    /// Pinning host memory for a pre-mapped transfer ([`Stream::pin_h2d`],
    /// [`PinnedHost`](flex_rs::pinned_host::PinnedHost)) was refused — by the
    /// card's mapper, or because the pin does not cover the buffer. Never a
    /// submission: nothing was sent on any stream.
    HostPin(HostPinError),
    /// A pre-mapped transfer ([`H2dPin::send_window`], the pinned compute
    /// doors) was refused before submission — the window is not one chunk, or
    /// the host slice is not exactly the window's extent.
    Premapped(PremappedRefusal),
    /// The host buffer a pinned transfer needs could not be mapped
    /// ([`crate::pinned`]'s constructors). Never a submission.
    HostBuf(HostBufError),
    /// A VF-door scheduler refusal — the flex-rs VF backend's own named errors
    /// (`VfBackend::new`'s firmware facts, `compute_pair`'s placement laws), boxed as the
    /// scheduler's error. Never a PF door.
    Vf(SchedulerError),
    /// A collective's P2P control block reached a role whose stream cannot carry it:
    /// flex-rs's own law — `StreamRole::P2p` is `Unported` for the VF, so its stream has no
    /// P2P launch doors. Refused at the render door, never submitted.
    P2pUnported,
    /// A collective's send/wait reached the VF render door before the world's VFs were linked
    /// ([`CardSurface::link_peers`]) — the transport's one fact, the shared host window, does
    /// not exist yet. Refused at the render door, never submitted.
    P2pUnlinked,
}

/// Why a pre-mapped transfer was refused before submission ([`HwError::Premapped`]):
/// the facts the pre-mapped recipe states about the transfer it is handed — the
/// device window resolves one chunk, the host slice is exactly that window's
/// extent, and the byte range is inside the pinned buffer.
#[derive(Debug)]
pub enum PremappedRefusal {
    /// The window spans more than one chunk. The pre-mapped recipe resolves one
    /// chunk per transfer (the pool's `copyRaw` law); a caller walking a
    /// multi-chunk region must cut it with [`DevAddr::windows`] first.
    NotOneChunk { chunks: usize },
    /// The host slice's length is not the window's extent. The transfer length
    /// is the window's total size — the pin's iova maps the slice exactly, so
    /// any other length would DMA pages the mapping does not own.
    LengthMismatch { len: u64, window: u64 },
    /// The byte range is not inside the pinned shadow: the window walk and the
    /// shadow disagree about the transfer's extent, so the host side and the
    /// iova side of the transfer would not be the same bytes.
    RangeOutsideShadow { start: u64, end: u64, shadow: u64 },
}

impl fmt::Display for PremappedRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotOneChunk { chunks } => write!(
                f,
                "refused before submission: the device window spans {chunks} chunks and the \
                 pre-mapped recipe resolves one — cut the region into single-chunk windows with \
                 DevAddr::windows"
            ),
            Self::LengthMismatch { len, window } => write!(
                f,
                "refused before submission: the {len} B host slice is not the {window} B window — \
                 the pre-mapped transfer length is the window's extent, the span its iova maps"
            ),
            Self::RangeOutsideShadow { start, end, shadow } => write!(
                f,
                "refused before submission: byte range {start}..{end} is outside the {shadow} B \
                 pinned shadow — the window walk and the shadow disagree about the transfer's \
                 extent"
            ),
        }
    }
}

/// The pre-mapped pairing [`H2dPin::send_window`] demands of its (slice, window)
/// pair, stated apart from the door so it is checkable without a card: the window
/// resolves one chunk, and the slice is exactly that window's extent. Everything
/// past this check needs a live stream; the check itself is a fact about the pair.
pub(crate) fn premapped_pairing(bytes: &[u8], addr: &DevAddr) -> Result<(), PremappedRefusal> {
    if !addr.is_single_chunk() {
        return Err(PremappedRefusal::NotOneChunk {
            chunks: addr.0.chunks().len(),
        });
    }
    let window = addr.total_size();
    if bytes.len() as u64 != window.as_u64() {
        return Err(PremappedRefusal::LengthMismatch {
            len: bytes.len() as u64,
            window: window.as_u64(),
        });
    }
    Ok(())
}

impl fmt::Display for HwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stream(e) => write!(f, "{e}"),
            Self::OverrunsRegion { len, region } => write!(
                f,
                "refused before submission: the {len} B host slice is longer than its {region} B \
                 device region — this H2D would write past what was allocated"
            ),
            Self::StreamGone => write!(
                f,
                "the stream no longer exists in its runtime (destroyed, or the RuntimeContext was \
                 reset)"
            ),
            Self::BringUp(e) => write!(f, "runtime bring-up failed: {e}"),
            Self::StreamCreate(e) => write!(f, "{e}"),
            Self::Alloc(e) => write!(f, "{e}"),
            Self::Reset(e) => write!(f, "{e}"),
            Self::CbRender(e) => write!(f, "CB image render (no submission): {e}"),
            Self::HostPin(e) => write!(f, "{e}"),
            Self::Premapped(e) => write!(f, "{e}"),
            Self::HostBuf(e) => write!(f, "{e}"),
            Self::Vf(e) => write!(f, "VF door: {e}"),
            Self::P2pUnported => write!(
                f,
                "a collective's P2P control block reached a VF stream — P2P is unported on the \
                 VF role (flex-rs's `StreamRole::P2p` is `Unported`); refused at render, never \
                 submitted"
            ),
            Self::P2pUnlinked => write!(
                f,
                "a collective's send/wait reached the VF render door before the world's VFs were \
                 linked (`link_peers`) — the shared host window does not exist yet; refused at \
                 render, never submitted"
            ),
        }
    }
}
impl std::error::Error for HwError {}

/// ⭐ THE WORLD'S CARDS — one open card per rank of world `T`, OWNED: claimed from the host's
/// card table ([`CardTable`], senlib's enumeration read once) by senlib-rs's claim
/// ([`flex_rs::card_claim`]): the `RANKS`-card subset with the fewest switch crossings, every
/// card claimable at rest, ties to the least senlib indices. Rank `r` runs on the subset's
/// `r`-th card in senlib's order.
///
/// An open [`flex_rs::card::Card`] holds its card's VFIO group exclusively, so owning one IS
/// holding the card: no two ranks hold one card, dropping the world closes every card, and
/// every runtime borrows its card from here ([`Self::build_all`]).
///
/// ⭐ THE SOURCE, STATED: the world is the `T::RANKS`-card subset of senlib's enumeration with
/// the fewest switch crossings (see [`flex_rs::card_claim`] for the whole law) — a subset of the
/// machine's own cards, read from the machine's own files, never chosen by an environment
/// variable. The second source: [`WorldCards::one`] — a world of ONE card, named by its table
/// entry (`spyre card info --probe` opens each idle card on its own).
#[derive(Debug)]
pub struct WorldCards<T: ktir_superdsc::collective::Tp> {
    cards: PerRank<T, OpenCard>,
    /// Every enumerated card the claim refused, with its reason — the world's own record of
    /// what it skipped, shown beside its ranks ([`Self::describe`]).
    excluded: Vec<(String, flex_rs::card_claim::Excluded)>,
}

impl WorldCards<TpWorld<1>> {
    /// The world of one on `card` — any card of the host's table, not only its first — opened
    /// ([`open_card`], on a thread of its own pinned to the card's node).
    ///
    /// # Errors
    /// The card did not open — named ([`OpenFailure`]).
    pub fn one(card: &EnumeratedCard) -> Result<Self, OpenFailure<TpWorld<1>>> {
        let cards = PerRank::try_from_fn(|rank| {
            let (index, pci) = (card.index(), card.pci().to_string());
            std::thread::spawn(move || open_card(index, &pci))
                .join()
                .map_err(|_| OpenFailure::Panicked { rank })?
                .map_err(|error| OpenFailure::Refused { rank, error })
        })?;
        Ok(WorldCards {
            cards,
            excluded: Vec::new(),
        })
    }
}

impl<const N: usize> WorldCards<TpWorld<N>>
where
    TpWorld<N>: ktir_superdsc::collective::Tp,
{
    /// ⭐ THE WORLD'S CARDS, CLAIMED AND OPENED ONCE — PHASE 1 of the two-phase bring-up.
    /// senlib-rs's claim ([`flex_rs::card_claim::claim`]) for this world's `N` cards: the
    /// cards claimable at rest with the fewest switch crossings, rank `r` on the claim's `r`-th
    /// card. The claim's open IS the world's open ([`open_card`]: every chosen card at once, each
    /// on a thread of its own pinned to its card's NUMA node, so the host buffers `Card::open`
    /// touches first land there) and the claim hands back the cards it opened, so nothing opens
    /// a claimed card twice. A card whose open refuses is refused by the claim, by name, and the
    /// claim picks again. The claim's count is the world's: it hands back `[_; N]`, one per rank.
    ///
    /// # Errors
    /// The claim's refusal, by name — every refused card named with its reason — or the first
    /// rank whose card's open could not be placed on its node ([`ClaimFailure`]).
    pub fn claim(table: &CardTable) -> Result<Self, ClaimFailure<TpWorld<N>>> {
        // A card's own refusal is the claim's to judge (it refuses the card and picks again);
        // the rank's placement on its node is not the card's, so it rides out as the open's
        // answer.
        let claim =
            flex_rs::card_claim::claim::<N, _>(table, |c| match open_card(c.index(), c.pci()) {
                Err(BringUpError::Open(refusal)) => Err(refusal),
                placed => Ok(placed),
            })
            .map_err(ClaimFailure::Refused)?;
        let (opened, excluded) = claim.into_parts();
        let cards = PerRank::from_array(opened)
            .try_map_into(|rank, opened| {
                opened.map_err(|error| OpenFailure::Refused { rank, error })
            })
            .map_err(ClaimFailure::Open)?;
        Ok(WorldCards { cards, excluded })
    }
}

impl<T: ktir_superdsc::collective::Tp> WorldCards<T> {
    /// PHASE 2 of the two-phase bring-up: build every card's runtime over the world's cards,
    /// each BORROWED for the runtime's life, each on its own scoped thread (per-rank
    /// construction parallelism — those threads close when this returns; they are NOT the
    /// serve span), joined in rank order.
    ///
    /// `scope` is the SERVE SPAN's scope — the one `create_scheduler` parks each card's
    /// completion threads on (see [`PfRuntime::build`]), so it must outlive every runtime
    /// built here.
    ///
    /// # Errors
    /// The first rank whose runtime does not build — named.
    pub fn build_all<'a, 'scope>(
        &'a self,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<PerRank<T, PfRuntime<'a, T>>, String>
    where
        'a: 'scope,
    {
        std::thread::scope(|build| {
            let handles = PerRank::<T, _>::from_fn(|r| {
                let card = self.cards.get(r);
                build.spawn(move || PfRuntime::build(card, scope))
            });
            handles.try_map_into(|r, h| {
                h.join()
                    .map_err(|_| format!("card of rank {}: build thread panicked", r.get()))?
                    .map_err(|e| format!("build the card of rank {}: {e}", r.get()))
            })
        })
    }

    /// PHASE 2 FOR THE WORKER: build the world's runtimes on a serve-span scope a dedicated
    /// thread hosts ([`ServeSpan`] — the worker's serve span has no frame of its own to run a
    /// scope in). The scope that `create_scheduler` parks every card's completion threads on is
    /// the one this thread's body IS; the runtimes it returns borrow only the leaked `world`,
    /// never the scope, so they may be leaked in turn and outlive the call.
    ///
    /// Returns the span — drop it to stop every card and end the span — together with the build
    /// result. On failure the span is still live and must still be dropped (its [`Drop`] handles
    /// a failed build: the runtimes died with the error, so there is nothing to stop and nothing
    /// parked).
    pub fn build_on_serve_span(world: &'static WorldCards<T>) -> SpanBuild<T> {
        let (built_tx, built_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let host = std::thread::Builder::new()
            .name("serve-span".to_string())
            .spawn(move || {
                std::thread::scope(|span| {
                    let built = world.build_all(span);
                    // The channel-drop law: if the worker died before taking this, the send
                    // fails and DROPS the runtimes — their completion threads see their
                    // scheduler references go and exit — and the park below returns at once,
                    // because the release sender died with the span handle.
                    let _ = built_tx.send(built);
                    // Park for the serve span: every completion thread spawned on `span` runs
                    // until this scope closes, and it closes only when the span handle is
                    // dropped (or died with the worker, which the channel-drop case above
                    // already covered).
                    let _ = release_rx.recv();
                })
            })
            .expect(
                "spawn the serve-span hosting thread — a refusal here is boot-time resource \
                     exhaustion, not a load error to route around",
            );
        let built = built_rx.recv().expect(
            "the serve-span host returns the build result before it parks, or dies with \
                     the worker — neither leaves the channel silently empty",
        );
        (ServeSpan::parked(release_tx, host), built)
    }

    /// One line naming every rank's card — the world's card set, for the log.
    ///
    /// (A world of one is the same claim: its card is the first senlib enumerates.)
    pub fn describe(&self) -> String {
        let ranks = self
            .cards
            .iter()
            .map(|(r, c)| format!("r{}={}", r.get(), c.card.pci()))
            .collect::<Vec<_>>()
            .join(" ");
        if self.excluded.is_empty() {
            ranks
        } else {
            let refused = self
                .excluded
                .iter()
                .map(|(pci, why)| format!("{pci} ({why})"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{ranks} · refused {refused}")
        }
    }
}

/// One rank's card, OPEN: the card, owned, and its index in senlib's enumeration — the
/// `DeviceId` its runtime's streams carry ([`CardRuntime::build`]).
#[derive(Debug)]
pub struct OpenCard {
    index: u32,
    card: flex_rs::card::Card,
}

/// Open ONE card by its PCIe address — the claim's per-card open ([`WorldCards::claim`],
/// [`WorldCards::one`]). The CALLING THREAD (the claim's per-card thread) pins itself to the
/// card's NUMA node first, so the host buffers `Card::open` touches first land on that node;
/// the card comes back BY VALUE for the world to own, because phase 2 borrows it for the life
/// of the runtime built over it.
fn open_card(index: u32, pci: &str) -> Result<OpenCard, BringUpError> {
    let cpus = CardCpus::read(pci).map_err(BringUpError::Placement)?;
    cpus.pin_current_thread().map_err(BringUpError::Pin)?;
    tracing::info!("[spyre-card] card {index} ({pci}): opened on {cpus}");
    let card = flex_rs::card::Card::open(pci).map_err(BringUpError::Open)?;
    Ok(OpenCard { index, card })
}

/// The pair a serve-span build returns: the span hosting every card's host threads, and the
/// world's runtimes (or the first rank's build failure, named). Role-generic with the PF as the
/// default — the PF's [`WorldCards::build_on_serve_span`] and the VF's
/// [`crate::vf::build_on_serve_span`] both end in this shape, the one the worker's join consumes.
pub type SpanBuild<T, R = PfRuntime<'static, T>> = (ServeSpan<T, R>, Result<PerRank<T, R>, String>);

/// ⭐ THE WORKER'S SERVE SPAN — the one `thread::scope` that hosts every card's host threads
/// (the PF's completion threads, a VF's feeder). A worker driven by the shared engine
/// (`Box<dyn Worker>`, held for the process) has no frame of its own to run a scope in: the
/// engine calls in from its own threads. So the serve span lives HERE, on a dedicated hosting
/// thread whose body IS the scope: [`WorldCards::build_on_serve_span`] (PF) and
/// [`crate::vf::build_on_serve_span`] (VF) build the runtimes nested inside it, the built
/// runtimes — whose data borrows only the leaked cards and regions, never the scope — return
/// over a channel, and the thread parks for the span. Only those THREADS live in the scope;
/// that is why the runtimes may outlive the frame that built them.
///
/// Dropping this handle ends the span, in order:
///
/// 1. **The join law.** Every card's host thread is STOPPED first
///    ([`CardSurface::halt`] — the PF's vendor bounded-drain door, the VF's feeder stop), so
///    the scope's own join at exit drains threads that are already stopping, never parked
///    ones. Ranks stop in rank order; each stop is bounded by its own door's drain + force law.
/// 2. **The every-path release.** [`Drop`] IS the release — it runs on every path after the
///    runtimes were built (a failed later load step, a worker dropped without serving, a panic
///    unwind), not only happy teardown. A span whose build FAILED releases the same way: its
///    runtimes were already dropped with the error, their host threads saw their scheduler
///    references go, and the hosting thread's park returned when this handle's sender dropped.
/// 3. **The channel-drop law.** If the worker dies before the build result is taken, the
///    hosting thread's send fails — the send itself DROPS the runtimes, so their host threads
///    exit — and the park below it returns immediately (the release sender died with the
///    handle). No deadlock, no stranded thread.
pub struct ServeSpan<
    T: ktir_superdsc::collective::Tp,
    R: CardSurface<'static, T> = PfRuntime<'static, T>,
> {
    /// The hosting thread's release signal — `send(())` ends the park, the scope closes, the
    /// hosted threads join. `None` only inside [`Drop`], which takes it.
    release: Option<std::sync::mpsc::Sender<()>>,
    /// The hosting thread — joined in [`Drop`] after the release, so its scope (and the join it
    /// performs) is finished before the drop returns.
    host: Option<std::thread::JoinHandle<()>>,
    /// The LEAKED runtimes whose host threads this span hosts — adopted once the caller
    /// has leaked them, halted in rank order at [`Drop`] before the hosting thread is
    /// released. `None` when the build failed (nothing was leaked; nothing to stop).
    runtimes: Option<&'static PerRank<T, R>>,
}

impl<T: ktir_superdsc::collective::Tp, R: CardSurface<'static, T>> ServeSpan<T, R> {
    /// Adopt the leaked runtimes this span hosts — the one mint, called once by the owner that
    /// leaked them. Their host threads are stopped at [`Drop`], before the span releases.
    pub fn adopt(&mut self, runtimes: &'static PerRank<T, R>) {
        self.runtimes = Some(runtimes);
    }

    /// The span over an ALREADY-PARKED host — the two builders' one mint (the PF's
    /// [`WorldCards::build_on_serve_span`], the VF's [`crate::vf::build_on_serve_span`]):
    /// the hosting thread is parked on `release`, `host` is its handle, and no runtimes
    /// are adopted yet (the caller leaks and adopts them at its join).
    pub(crate) fn parked(
        release: std::sync::mpsc::Sender<()>,
        host: std::thread::JoinHandle<()>,
    ) -> Self {
        Self {
            release: Some(release),
            host: Some(host),
            runtimes: None,
        }
    }
}

impl<T: ktir_superdsc::collective::Tp, R: CardSurface<'static, T>> Drop for ServeSpan<T, R> {
    fn drop(&mut self) {
        // The join law: stop every card's host thread BEFORE the hosting thread is
        // released, so the scope's join drains already-stopping threads.
        if let Some(runtimes) = self.runtimes.take() {
            for (_, card) in runtimes.iter() {
                card.halt();
            }
        }
        // The every-path release: this runs however the worker got here. The send errors when
        // the hosting thread already ended (a failed build — nothing parks), and the join then
        // returns with it.
        if let Some(release) = self.release.take() {
            let _ = release.send(());
        }
        if let Some(host) = self.host.take() {
            let _ = host.join();
        }
    }
}

/// Why a world's cards could not be handed back open: the first rank whose card did not open.
pub enum OpenFailure<T: ktir_superdsc::collective::Tp> {
    /// The rank's open thread panicked.
    Panicked { rank: Rank<T> },
    /// The rank's open refused, in the refusing layer's own error.
    Refused { rank: Rank<T>, error: BringUpError },
}

impl<T: ktir_superdsc::collective::Tp> fmt::Display for OpenFailure<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Panicked { rank } => {
                write!(f, "card of rank {}: open thread panicked", rank.get())
            }
            Self::Refused { rank, error } => {
                write!(f, "open the card of rank {}: {error}", rank.get())
            }
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> fmt::Debug for OpenFailure<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Panicked { rank } => f
                .debug_struct("Panicked")
                .field("rank", &rank.get())
                .finish(),
            Self::Refused { rank, error } => f
                .debug_struct("Refused")
                .field("rank", &rank.get())
                .field("error", error)
                .finish(),
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> std::error::Error for OpenFailure<T> {}

/// Why [`WorldCards::claim`] could not hand back a world's cards, open.
pub enum ClaimFailure<T: ktir_superdsc::collective::Tp> {
    /// The claim refused, by name — every refused card named with its reason.
    Refused(ClaimRefusal),
    /// A claimed card's rank could not be handed back open.
    Open(OpenFailure<T>),
}

impl<T: ktir_superdsc::collective::Tp> fmt::Display for ClaimFailure<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "{why}"),
            Self::Open(why) => write!(f, "{why}"),
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> fmt::Debug for ClaimFailure<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(why) => f.debug_tuple("Refused").field(why).finish(),
            Self::Open(why) => f.debug_tuple("Open").field(why).finish(),
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> std::error::Error for ClaimFailure<T> {}

/// Why a card's runtime could not be constructed — the refusing layer's own error.
#[derive(Debug)]
pub enum BringUpError {
    /// `Card::open` refused: senlib could not open the card, opened a different one, or found
    /// it held by another open ([`flex_rs::card::OpenRefusal::Held`]).
    Open(flex_rs::card::OpenRefusal),
    /// The open card could not report its memory capacity.
    Memory(String),
    /// `FlexAllocator::new` refused the domain topology.
    AllocatorInit(FlexAllocatorError),
    /// `create_scheduler` refused the device kind / chip.
    Scheduler(SchedulerFactoryError),
    /// The card's NUMA placement could not be read from sysfs.
    Placement(PlacementError),
    /// The bring-up thread could not be run on the card's NUMA node.
    Pin(PinError),
    /// The card's ONE LAUNCH STREAM ([`PfRuntime::launches`]) could not be
    /// created — a card that cannot open its launch stream does not open at
    /// all, so no executor is ever left to mint its own.
    LaunchStream(HwError),
}

impl fmt::Display for BringUpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open(e) => write!(f, "card open: {e}"),
            Self::Memory(e) => write!(f, "card memory capacity: {e}"),
            Self::AllocatorInit(e) => write!(f, "{e}"),
            Self::Scheduler(e) => write!(f, "{e}"),
            Self::Placement(e) => write!(f, "card NUMA placement: {e}"),
            Self::Pin(e) => write!(f, "bring-up thread: {e}"),
            Self::LaunchStream(e) => write!(f, "card launch stream: {e}"),
        }
    }
}
impl std::error::Error for BringUpError {}

/// Why a device-memory allocation was refused — the refusing layer's own error.
#[derive(Debug)]
pub enum AllocError {
    /// `AllocationDirective::new` refused the placement.
    Directive(AllocationDirectiveError),
    /// The runtime's allocator handle could not be fetched — the context is inactive.
    Context(RuntimeContextError),
    /// `FlexAllocator::allocate` refused the size.
    Allocator(FlexAllocatorError),
    /// A `Bind` placement came back as other than the one chunk it is.
    NotOneChunk { chunks: usize },
    /// The VF's alloc door refused — the region table's own law (B8): its regions are keyed
    /// by the plan's allocation keys and sized at open from the plan prepare walks, so each
    /// refusal names which of those two facts the allocation contradicted. See
    /// [`VfRegionRefusal`].
    VfRegion(VfRegionRefusal),
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Directive(e) => write!(f, "{e}"),
            Self::Context(e) => write!(f, "{e}"),
            Self::Allocator(e) => write!(f, "{e}"),
            Self::NotOneChunk { chunks } => {
                write!(
                    f,
                    "a bound allocation came back as {chunks} chunk(s), not one"
                )
            }
            Self::VfRegion(e) => write!(f, "{e}"),
        }
    }
}

/// Why the VF's alloc door refused — the facts [`AllocError::VfRegion`] names. The
/// backstop class: the open sizes its regions from the plan's own entries
/// ([`crate::plan::DevicePlan::entries`]) and hands the pool each entry's placement, and
/// prepare walks the same constructor, so a refusal here is a plan/open disagreement,
/// never a tuning fact.
#[derive(Debug)]
pub enum VfRegionRefusal {
    /// A slotless allocation (a probe's scratch): the VF's regions are placed by the
    /// plan's slots — there is no placement for a slotless allocation, and the refusal
    /// says so rather than picking one.
    Slotless,
    /// The slot's allocation has no placement left — the open handed the pool one
    /// placement per plan entry at this slot and cover, and the walk asked for one
    /// more: the open and the plan disagree.
    Unassigned {
        slot: crate::plan::AllocSlot,
        asked: u64,
    },
    /// The placement's region cannot hold the allocation: `cursor..cursor + asked` runs
    /// past the `len` bytes the region was opened with — the open and the plan disagree.
    Exhausted {
        slot: crate::plan::AllocSlot,
        cursor: u64,
        asked: u64,
        len: u64,
    },
    /// An entry's cover is past the translation length field's maximum (2^27 flits): one
    /// VF region cannot hold it, and no packing can split a plan entry — the entry must
    /// be smaller (the PF's own answer to an allocation this large is the banks).
    TooLarge {
        slot: crate::plan::AllocSlot,
        flits: u64,
    },
    /// The plans' packing demands more regions than the activation protocol can name:
    /// an allocation index must be [1..16] (`xlat_activate_message_sbf.hpp`), sixteen
    /// live allocations per VF — the whole index space, confirmed by the firmware's own
    /// door (a seventeenth Allocate is answered with Retry).
    TooManyRegions { regions: usize },
}

impl fmt::Display for VfRegionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Slotless => write!(
                f,
                "a slotless allocation has no VF region — the VF's regions are placed \
                 by the plan's slots"
            ),
            Self::Unassigned { slot, asked } => write!(
                f,
                "{slot}'s allocation of {asked} B has no VF placement left — the open \
                 and the plan disagree"
            ),
            Self::Exhausted {
                slot,
                cursor,
                asked,
                len,
            } => write!(
                f,
                "{slot}'s VF region is exhausted: {cursor}..{} B asked of \
                 {len} B (the open and the plan disagree)",
                cursor + asked
            ),
            Self::TooLarge { slot, flits } => write!(
                f,
                "{slot}'s entry covers {flits} flits, past the translation length \
                 field's 2^27-flit maximum — one VF region cannot hold it, and no \
                 packing can split a plan entry"
            ),
            Self::TooManyRegions { regions } => write!(
                f,
                "the plans' packing demands {regions} regions, past the activation \
                 protocol's sixteen-allocation index space ([1..16], \
                 xlat_activate_message_sbf.hpp) — the firmware answers a seventeenth \
                 live Allocate with Retry"
            ),
        }
    }
}
impl std::error::Error for AllocError {}

/// ⭐ #32 — ONE DEFERRED READ'S OWN COMPLETION: armed by the D2H op's user
/// callback (the per-op completion hook every `launch_*` has always carried and
/// every seat door has always passed `None`), parked on by the read's finish
/// half instead of a whole-stream synchronize.
///
/// ⛔ THE LATCH ITSELF IS flex-rs's STEP DOOR's ([`flex_rs::step::Landing`]) —
/// refounded, not restated. The completion form ([`UserCallback::Latch`]), the
/// park, and the timeout tick whose only job is the dead-stream escape (an op
/// that FAILS never fires its user callback — the stream records a deferred
/// error and goes sticky-shutdown instead — so a waiter with no tick would
/// hang on a dead device) are stated ONCE, in `flex_rs::step`; this type names
/// that latch as a read's own landing and adds nothing the latch does not
/// already carry.
///
/// One signal names one transfer, and the finish half that parks on it is
/// its only WAITER (the ring law — a slot's bytes are read exactly once, by
/// the drain that owns the handle). The overlap probe gets its non-blocking
/// view through a separate HANDLE TYPE ([`ReadSignal::peek_handle`]) whose
/// whole surface is `fired` — the no-waiting law carried by the TYPE, not
/// by a comment: a handle with no `wait` method cannot break the ring law,
/// so the signal itself is not `Clone`.
pub struct ReadSignal {
    landing: std::sync::Arc<flex_rs::step::Landing>,
}

/// ⭐ #32 (E) — THE PEEK HANDLE: a read-only view of one transfer's
/// completion latch, minted only by [`ReadSignal::peek_handle`]. Its whole
/// surface is [`ReadPeek::fired`] — one latch read, never a park, never a
/// byte of the slot — so the overlap probe can hold it across a step
/// without being able to wait on it. The waiter's law stays on
/// `ReadSignal` itself, which this type deliberately cannot become.
pub struct ReadPeek(flex_rs::step::Peek);

impl ReadPeek {
    /// Has the transfer's callback fired? The card-busy answer the overlap
    /// probe asks at each submit about the PREVIOUS step's read — "not yet
    /// fired" is the card owing work, the overlap fraction the depth row
    /// cannot prove (depth counts submits-outstanding, which the
    /// pre-schedule could inflate while the card sat idle; this cannot lie
    /// that way).
    pub fn fired(&self) -> bool {
        self.0.fired()
    }
}

impl ReadSignal {
    pub fn new() -> Self {
        Self {
            landing: std::sync::Arc::new(flex_rs::step::Landing::new()),
        }
    }

    /// ⭐ THE QUEUE-ARM FORM — the landing's own `Arc`, for arming a card's step queue
    /// ([`PfRuntime::steps`]). The queue holds landings by `Arc` and parks the oldest at its
    /// drain; this is the SAME latch the finish half parks, handed to the one cadence that
    /// drains landings in submission order — not a second completion form, and not a waiter:
    /// the queue's drain and the read's finish are the same thread, one after the other.
    pub fn landing(&self) -> std::sync::Arc<flex_rs::step::Landing> {
        self.landing.clone()
    }

    /// The latch handed to `launch_d2h`/`launch_h2d` as the op's user
    /// callback: the landing's own `(flag, condvar)` pair, by `Arc` clone —
    /// the LAST per-crossing heap allocation on the seam, gone. Firing it
    /// (flex-rs's `UserCallback::Latch` arm, under the same catch_unwind
    /// protection the boxed closure got) sets the flag and wakes the parker;
    /// it runs on the scheduler's completion thread, touches nothing but
    /// this latch, and cannot borrow the transfer's host buffer — the buffer
    /// outlives the call site by the caller's own laws (the ring slot's
    /// index, the shadow's seat ownership). The waiter parks on the same
    /// pair the callback fires, with no intermediary state to agree on.
    pub(crate) fn arm(&self) -> UserCallback {
        self.landing.callback()
    }

    /// ⭐ #32 (E) — MINT THE PEEK HANDLE: the overlap probe's non-blocking
    /// view of this transfer's completion. [`ReadPeek::fired`] is the whole
    /// of what the holder can do — by type, not by comment, the handle
    /// cannot wait, so the drain's park on this signal stays its one waiter
    /// no matter who holds a peek.
    pub fn peek_handle(&self) -> ReadPeek {
        ReadPeek(self.landing.peek())
    }

    /// Park until the read's own callback fires — the step door's one park,
    /// over this read's landing. `dead` runs ONLY on the latch's timeout
    /// tick and answers "can the op this wait is for still complete at
    /// all". Returns `true` when the transfer landed, `false` when the
    /// stream died underneath it.
    pub fn wait_or(&self, dead: impl Fn() -> bool) -> bool {
        self.landing.wait_or(dead)
    }
}

impl Default for ReadSignal {
    fn default() -> Self {
        Self::new()
    }
}

/// One created `flex::RuntimeStream`. Dropping it destroys the stream, which synchronizes it and
/// erases its scheduler bookkeeping (per-stream fence deques included — though a resolved fence
/// now leaves its deque at completion, `SchedulerState::retire_fence`, so those hold only
/// in-flight fences and the stream can stay alive for a whole resident session).
///
/// `Send` by construction: the handle is an `Arc` clone of the shared `RuntimeContext` plus a
/// `StreamId` — both plain shared state. The stream is only ever used from the session's own
/// thread, but the session moves across worker threads between forwards.
pub struct Stream<'a> {
    rt: Arc<RuntimeContext<'a>>,
    id: StreamId,
}

/// ⛔⛔⛔ STREAM CREATION IS SERIALIZED, AND IT IS NOT A PERFORMANCE HEDGE.
///
/// `Stream::create` calls `RuntimeContext::create_stream`. The prefill ladder builds its rungs IN PARALLEL —
/// measured on granite-3.1-8b: `prefill ladder: 20 rung(s) ready in 6.19s wall — built in parallel`
/// — so twenty-odd threads enter that function at once on every load.
///
/// MEASURED: model load aborts intermittently, roughly one run in three, with `Signal Received: 6`
/// and NO message — the abort fires inside flex during concurrent stream creation (reached from
/// `Executor::prepare` ← `SuperDscSession::new_inner`), so nothing can be caught or retried, and
/// the process dies before serving a single token, taking a `scr batch` run's output file with it.
///
/// A concurrent runtime call with no documented thread-safety is the shape of that abort, so the calls are taken one at a time. The cost is bounded and small — 20 creations against
/// a 6.19 s parallel build — and correctness here is not tradeable: an aborted load is a lost run.
static STREAM_CREATE: Mutex<()> = Mutex::new(());

impl<'a> Stream<'a> {
    /// Create a dedicated stream: `Normal` priority, `STRICT_ORDERING`, untracked — the values
    /// every scratchy session has ever run. Sessions stay UNTRACKED deliberately: their streams
    /// are user-owned and order through their own submissions; the hazard tracker's conservative
    /// Compute address sets would cross-edge concurrent sessions sharing resident weights into
    /// full serialization. Delegates to [`Self::create_with`].
    pub fn create<T: ktir_superdsc::collective::Tp>(
        card: &PfRuntime<'a, T>,
    ) -> Result<Stream<'a>, HwError> {
        Self::create_with(
            card,
            RuntimeStreamPriority::Normal,
            RuntimeStreamMode::StrictOrdering,
            false,
        )
    }

    /// ⭐ The #546 door: a stream with the vendor's full creation surface — priority, ordering
    /// mode, and `track_hazards` (`runtime_context.hpp:70-78`). `track_hazards = true`
    /// registers the stream with the scheduler's cross-stream hazard tracker: its ops
    /// participate in RAW/WAR/WAW edge insertion against every OTHER tracked stream
    /// (same-stream ordering is unaffected; untracked streams are never edged, in either
    /// direction). This is the shape for concurrent pipelines over shared device memory —
    /// `OP_ORDERING` streams whose cross-stream ordering the tracker carries instead of a
    /// host-side lock; see `examples/hazard_concurrency.rs`, the #546 concurrency leg.
    pub fn create_with<T: ktir_superdsc::collective::Tp>(
        card: &PfRuntime<'a, T>,
        priority: RuntimeStreamPriority,
        mode: RuntimeStreamMode,
        track_hazards: bool,
    ) -> Result<Stream<'a>, HwError> {
        Self::open(&card.rt, priority, mode, track_hazards)
    }

    /// The one creation body behind every stream door, over a context the
    /// caller already holds — factored out so [`PfRuntime::build`] can
    /// mint the card's launch stream from its own freshly built context
    /// without going through a `PfRuntime` that does not exist yet.
    /// Carries the ⛔ serialization law's lock (see the doc above): every
    /// stream creation in the process, the launch stream's included, is one
    /// at a time.
    fn open(
        rt: &Arc<RuntimeContext<'a>>,
        priority: RuntimeStreamPriority,
        mode: RuntimeStreamMode,
        track_hazards: bool,
    ) -> Result<Stream<'a>, HwError> {
        // A poisoned lock still serializes (nothing is protected but the CALL), so recover rather than
        // panic: a panic here would turn one thread's failure into the whole load's.
        let _serialize = STREAM_CREATE.lock().unwrap_or_else(|e| e.into_inner());
        let id = rt
            .create_stream(priority, mode, track_hazards)
            .map_err(HwError::StreamCreate)?;
        Ok(Stream { rt: rt.clone(), id })
    }

    /// ⭐ THE STEP QUEUE OVER THIS STREAM — the flex step door's landings,
    /// in this stream's submission order. Minted once per card, over the
    /// card's launch stream ([`PfRuntime::steps`]); a stream handle cannot
    /// outlive the queue it minted, so the queue borrows nothing the stream
    /// does not already hold.
    pub fn step_queue(&self) -> Result<flex_rs::step::StepQueue<'a>, HwError> {
        Ok(flex_rs::step::StepQueue::on(&self.live()?))
    }

    /// The live `RuntimeStream` this handle names. `Err(StreamGone)` after the stream was destroyed
    /// or the runtime reset.
    fn live(&self) -> Result<Arc<RuntimeStream<'a>>, HwError> {
        match self.rt.get_stream(self.id) {
            Ok(Some(s)) => Ok(s),
            _ => Err(HwError::StreamGone),
        }
    }

    pub fn synchronize(&self) -> Result<(), HwError> {
        self.live()?.synchronize().map_err(HwError::Stream)
    }

    /// Teardown drain — port of the vendor's `drainForTeardown`
    /// (`runtime_stream.cpp:893`), exposed because it is the safety
    /// prerequisite for recycling memory a stream's outstanding operations
    /// still reference (#609): `synchronize` does NOT wait on a stream that
    /// took a device error (its `needsShutdown` guard returns without
    /// waiting), so "synchronize said it was idle" is not evidence a failed
    /// stream's pinned slots are free. This sets shutdown, waits for
    /// in-flight unconditionally, and surfaces the deferred error exactly
    /// once. The teardown paths (`RuntimeContext::destroy_stream`, `reset`,
    /// `RuntimeStream`'s drop) already call it; it is public for callers
    /// that recycle pinned slots after an errored step and need the same
    /// guarantee before the stream leaves their hands (#603 PR3's
    /// in-flight ring).
    pub fn drain_for_teardown(&self) -> Result<(), HwError> {
        self.live()?.drain_for_teardown().map_err(HwError::Stream)
    }

    /// ⛔⛔⛔ ASYNC H2D OF `src` INTO `addr`. THE LENGTH IS THE HOST SLICE'S — THERE IS NO OTHER FORM.
    ///
    /// `src` is a page-aligned buffer's leading bytes ([`HostLead`]), so the vendor's path pins
    /// them for this one transfer and DMAs them in place; it never copies them through a shadow
    /// it keeps. The door for a one-time send (a boot prefix, a probe): a transfer that repeats
    /// rides a buffer pinned once ([`Self::h2d_on_compute_signaled`]).
    ///
    /// A slice is the only form of door, and that is the point. A raw pointer plus an
    /// independent length
    /// cannot be made safe by documentation: a caller can source the length from a DIFFERENT
    /// object than the buffer, and when it comes from `addr.total_size()` — the DEVICE region's
    /// alignment-padded extent — the DMA pins past the host buffer's end whenever the pad exceeds
    /// it. That over-read was real (`alloc_ops_at` sending `addr.total_size()` bytes out of
    /// `op.code.init_binary`), though it was NOT the cause of the failure that found it — see
    /// that function, where a granite-3.1-8b program's VFIO pin returned `EFAULT` and cost
    /// prefill rung m=11; fixing the length alone moved that failure zero bytes.
    ///
    /// A slice carries its own length, so the over-read is UNREPRESENTABLE: a caller that wants
    /// fewer bytes than the region slices the buffer, and the slice bound is the proof.
    ///
    /// The device side is the other half of the same pairing, so it is checked here rather than
    /// trusted: a transfer LONGER than the region would write past what was allocated. That refusal
    /// is [`HwError::OverrunsRegion`] — a distinct variant, so a caller rendering the error cannot
    /// confuse "we refused" with "the card refused".
    pub fn h2d(&self, src: HostLead<'_>, addr: &DevAddr) -> Result<(), HwError> {
        self.h2d_shaped(src.bytes(), addr, DmaShaping::default(), None)
    }

    /// ⭐ DEVICE-SIDE ZERO FILL of `addr` — the vendor's `RuntimeOperationFill`
    /// (`SetHAFill`): the card writes the pattern itself, NO host bytes cross
    /// the wire. `addr` must be a single-chunk window (the scheduler's fill CB
    /// resolves one chunk — `DevAddr::windows` yields exactly that shape). The
    /// host→device path is bandwidth-bound (~3.5 GB/s effective), so zeroing a
    /// large region by host-pushed H2D costs seconds where the card's own fill
    /// costs a fraction of that — `fill_zero_probe` measures the real rate on
    /// the card it runs on.
    pub fn fill_zero(&self, addr: &DevAddr) -> Result<(), HwError> {
        fill_on_stream(&self.live()?, addr)
    }

    /// ⭐ A STEP'S H2D: PRE-MAPPED, ON THE COMPUTE PIPELINE, ITS LANDING ARMED.
    ///
    /// **Pre-mapped.** `src` is bytes of a buffer pinned on this card once
    /// ([`flex_rs::pinned_host::PinnedHost`]), lent with its iova, so the transfer DMAs them where they
    /// lie: no per-call pin and no shadow copy. The pairing is the pre-mapped recipe's, refused
    /// before submission: `addr` is one chunk, and `src` is exactly its extent.
    ///
    /// **On the compute pipeline.** Port of the vendor's `DmaParams::use_compute_pipeline = true`
    /// submission shape: the DMA rides `PipelineId::COMPUTE` with the step's compute ops instead
    /// of `ASYNC_DMAI` (`runtime_scheduler.cpp:440-461`). The step's `[preamble H2D, compute...]`
    /// junction stops being a pipeline switch at all, so the compute submission no longer
    /// HOST-BLOCKS on the preamble's fence, and the cross-step barrier that remains fences
    /// COMPUTE, draining the DMAI/DMAO deques (empty once every DMA rides COMPUTE) instead of
    /// waiting out the previous step's readback. The COMPUTE queue's FIFO carries the ordering.
    ///
    /// **Its landing armed** (#32). An H2D reads its host bytes at device-execution time, so the
    /// step stage's slot those bytes sit in may be rewritten only once every in-flight H2D out of
    /// it has executed. The LAST H2D a card enqueues out of a slot is the one the slot's quiet
    /// point waits — FIFO retires the whole prefix behind it — so no whole-stream synchronize is
    /// needed, and the steps' compute behind those DMAs keeps executing. A card's sends before its
    /// last ride [`Self::h2d_on_compute`], with no latch of their own.
    pub fn h2d_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<ReadSignal, HwError> {
        let signal = ReadSignal::new();
        self.h2d_on_compute_shaped(win, lend, Some(&signal))?;
        Ok(signal)
    }

    /// [`Self::h2d_on_compute_signaled`] with no landing of its own — a step's send that another
    /// send FIFO-behind it on this stream lands for.
    pub fn h2d_on_compute<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<(), HwError> {
        self.h2d_on_compute_shaped(win, lend, None)
    }

    /// The one body of the step's sends: pre-mapped, on the compute pipeline, its CB barrier set.
    /// The bytes are lent at the window's extent, the pre-mapped recipe's length.
    fn h2d_on_compute_shaped<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
        signal: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let src = lend(win.extent());
        let (bytes, iova) = src.parts();
        self.h2d_shaped(
            bytes,
            win.addr(),
            DmaShaping {
                iova: Some(IovaAddress(iova)),
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                // ⭐ #32 (E) — THE CB BARRIER BIT, SET. ⛔ CARD-OBSERVED
                // HARDWARE FACT (the v4/E1/E2 isolation triple, 2026-10-26,
                // golden-pinned ×2 per arm, back-to-back on one card): a
                // compute-pipeline H2D CB does NOT wait for the preceding
                // compute CB to finish reading its operands — the pipelined
                // loop queues step j+2's preamble H2D behind step j+1's
                // RUNNING compute, and with this bit clear the H2D overwrote
                // the fixed-placement per-step activations (rope cos/sin,
                // masks, KV index) mid-read: byte-wrong picks, fluent
                // garbage, deterministic within a session. The WAR edge
                // (compute READ → H2D WRITE) needs CB bit 32 — the vendor's
                // own SetBarrier site on CreateComputeDataTransfer
                // (control_block_wire.rs:1113-1119). The RAW edge (compute
                // WRITE → D2H read) held WITHOUT the bit — CARD-OBSERVED,
                // not vendor-stated: v3's per-step D2H read fresh sticks
                // behind running compute with the bit clear, and E2 (no
                // overlap) pinned clean with the bit clear too. They are
                // opposite edges; only the WAR one orders for free.
                // Host side the bit costs nothing: the barrier drains only
                // the DMAI/DMAO deques, which are empty once every DMA
                // rides COMPUTE.
                pipeline_barrier: true,
                ..Default::default()
            },
            signal,
        )
    }

    /// ⭐ A BOOT WINDOW'S H2D: PRE-MAPPED, ON THIS STREAM'S OWN DMA PIPELINE. `src` is bytes of a
    /// buffer pinned on this card once ([`flex_rs::pinned_host::PinnedHost`]), lent with its iova,
    /// so the transfer DMAs them where they lie — no per-call pin, no shadow. The pairing is the
    /// pre-mapped recipe's, by type: `win` is one chunk ([`ChunkWindow`]) and `lend` is handed its
    /// extent. The caller's buffer stays put until the stream is synchronized: the ring that lends
    /// it (`superdsc_exec`'s boot ring) synchronizes before it rewrites a window in flight.
    pub fn h2d_pinned<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<(), HwError> {
        let src = lend(win.extent());
        let (bytes, iova) = src.parts();
        self.h2d_shaped(
            bytes,
            win.addr(),
            DmaShaping {
                iova: Some(IovaAddress(iova)),
                ..Default::default()
            },
            None,
        )
    }

    /// The one body behind [`Self::h2d`], [`Self::h2d_pinned`] and the step's
    /// sends ([`Self::h2d_on_compute_shaped`]): the slice-length law and the
    /// `DmaParams` construction, parameterized by the shaping the door names
    /// and the per-op completion hook (`None` leaves the op silent, the doors'
    /// behavior before #32). One body — [`h2d_on_stream`], the free fn both
    /// roles' streams submit — so a new guard cannot land on one door's shape
    /// and skip the others.
    fn h2d_shaped(
        &self,
        bytes: &[u8],
        addr: &DevAddr,
        shaping: DmaShaping,
        signal: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        h2d_on_stream(&self.live()?, bytes, addr, shaping, signal)
    }

    /// ⭐ PIN A HOST SHADOW FOR PRE-MAPPED H2D — the constructor of the guard that carries
    /// the transfer's safety ([`H2dPin`]). The mapper pins and IOMMU-maps the slice's own
    /// pages ONCE (`PfIommuMapper::map`), and the guard that comes back owns that mapping
    /// and borrows the slice it was pinned from — so the iova a window is sent from and
    /// the bytes it reads are derived from ONE value and cannot disagree, and the borrow
    /// cannot end while a transfer may still be reading the bytes (the guard's [`Drop`]
    /// synchronizes before it unpins). Those per-call costs are the plain door's rate —
    /// 6-7 GB/s host-blocking, against ~59 GB/s pre-mapped (card-measured,
    /// `h2d_streams_probe`, 2026-11-10) — which is why boot weight staging, a one-shot
    /// multi-GiB transfer from a THP-backed region, wants this door.
    ///
    /// A mapping that does not cover the whole slice is refused BY NAME before any window
    /// is sent ([`HostPinError::ShortPin`]): the shim's mapping carries its first
    /// scatter-gather entry's length, not the size asked for, so a pin the driver split
    /// does not own an iova for every byte of the shadow.
    pub fn pin_h2d<'p>(
        &'p self,
        mapper: &std::sync::Arc<PfIommuMapper<'a>>,
        src: &'p [u8],
    ) -> Result<H2dPin<'p, 'a>, HwError> {
        let mapping = flex_rs::pinned_host::pin_span(mapper, src).map_err(HwError::HostPin)?;
        Ok(H2dPin {
            src,
            stream: self,
            mapping,
        })
    }

    /// Async D2H into `dst`, a page-aligned buffer's leading bytes ([`HostLeadMut`]), from the
    /// device window `addr` — the one-time readback twin of [`Self::h2d`], DMA'd in place.
    pub fn d2h(&self, dst: HostLeadMut<'_>, addr: &DevAddr) -> Result<(), HwError> {
        self.d2h_shaped(dst.bytes(), addr, DmaShaping::default(), None)
    }

    /// ⭐ A STEP'S READBACK: PRE-MAPPED, ON THE COMPUTE PIPELINE, ITS LANDING ARMED — the twin of
    /// [`Self::h2d_on_compute_signaled`].
    ///
    /// **Pre-mapped.** `dst` is bytes of a buffer pinned on this card once, lent with its iova
    /// ([`flex_rs::pinned_host::PinnedHost::lend_mut`]), so the card writes them where they lie: no
    /// per-call pin, no shadow, no copy back. `win` is one chunk ([`ChunkWindow`]) and `lend` is
    /// handed its extent.
    ///
    /// **On the compute pipeline** (`runtime_scheduler.cpp:519-540`). The `[compute..., logits
    /// D2H]` junction is still a pipeline switch by tag, so an auto-barrier still fires — but it
    /// fences COMPUTE, draining the DMAI/DMAO deques (empty once every DMA rides COMPUTE) instead
    /// of HOST-BLOCKING on the step's compute fences before the readback can even be submitted.
    /// The readback CB rides the same COMPUTE queue, FIFO-behind the step's compute CBs.
    ///
    /// **Its landing armed** (#32). The returned [`ReadSignal`] parks the finish half on THIS
    /// transfer's own retirement, so a drain waits the one read it asked for and not the whole
    /// stream — the whole-stream synchronize behind it waited out the very step the pipelined
    /// loop had just submitted for overlap (fence mean = one full step).
    ///
    /// ⛔ THE HOST BUFFER OUTLIVES THIS CALL while the DMA is in flight: the caller's ring slot
    /// stays put until the finish half returns it, the callback the proof of landing.
    pub fn d2h_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> PinnedMut<'s>,
    ) -> Result<ReadSignal, HwError> {
        let dst = lend(win.extent());
        let (bytes, iova) = dst.parts();
        let signal = ReadSignal::new();
        self.d2h_shaped(
            bytes,
            win.addr(),
            DmaShaping {
                iova: Some(IovaAddress(iova)),
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                ..Default::default()
            },
            Some(&signal),
        )?;
        Ok(signal)
    }

    /// The stream's sticky error state (`RuntimeStream::needs_shutdown`) — a
    /// read-only query for a waiter that must know whether the op it is parked
    /// on can still complete: a FAILED op never fires its user callback (the
    /// stream records a deferred error and goes sticky-shutdown instead), so
    /// [`ReadSignal::wait_or`]'s timeout tick asks this before waiting forever.
    /// A gone stream is dead by definition.
    pub fn is_dead(&self) -> bool {
        self.live().map(|s| s.needs_shutdown()).unwrap_or(true)
    }

    /// The one body behind [`Self::d2h`] and [`Self::d2h_on_compute_signaled`]: the shaping and
    /// the per-op completion hook are the doors' only differences (`None` leaves the op silent,
    /// `Some` arms the read's own landing signal). One body — [`d2h_on_stream`], the free fn
    /// both roles' streams submit — so a new guard cannot land on one door's shape and skip
    /// the other.
    fn d2h_shaped(
        &self,
        bytes: &mut [u8],
        addr: &DevAddr,
        shaping: DmaShaping,
        signal: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        d2h_on_stream(&self.live()?, bytes, addr, shaping, signal)
    }

    /// N compute launches as ONE submission — one doorbell for the whole list (the vendor's
    /// multi-CB branch; see `flex_rs::stream::RuntimeStream::launch_compute_batch` for the
    /// semantics, including why `pipeline_barrier` is the OR of what the caller would have
    /// passed per op). Device-side order is the list order — and a single launch IS a list of
    /// one, which is why there is no single-op compute door: every launch, plain or collective,
    /// takes this one.
    ///
    /// ⛔ THE ITEMS OWN THEIR HANDLES. A batch outlives the loop that builds it (the whole
    /// rung is collected, then flushed once), and that loop's shifted bases and `&DevAddr`
    /// borrows are loop-local — so an item carries `DevAddr` clones (descriptor refcounts,
    /// see [`DevAddr`]'s Clone note) rather than borrows.
    ///
    /// `kernel_name` and `tensor_byte_offsets` are not per-item parameters: the only caller
    /// of this door launches exactly the shape `compute` launches at its every call site —
    /// `kernel_name=""` and no tensor byte offsets, matching torch-spyre's
    /// JobPlanStepCompute (the resident binary runs by its bootstrap address; dxp does not
    /// apply `tensor_byte_offsets` to per-op addresses). Widening this to a general batch
    /// door means growing [`BatchedCompute`], not a new method.
    ///
    /// ⭐ THE `*_signaled` TWIN OF THE DMA DOORS: `land` is the per-op
    /// completion hook (`launch_compute_batch`'s `user_cb`) — `None` leaves
    /// the submission silent (every door's behavior until now), `Some` arms
    /// the given landing on the ONE callback the whole-list submission
    /// carries. One callback per submission is the vendor's own semantics
    /// (one in-flight increment, fired when the whole list retires), so the
    /// landing armed here is the fact "this step's last control block has
    /// retired" — a READLESS completion door: no bytes cross, no D2H is
    /// owed, and the submitter returns while the card still owes the work.
    /// The submitter arms the card's step queue with the landing right
    /// after this call returns (the step door's arm-order law).
    fn compute_batch<'l>(
        &self,
        launches: impl Iterator<Item = &'l BatchedCompute>,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let stream = self.live()?;
        let params: Vec<ComputeParams> = launches.map(BatchedCompute::params).collect();
        stream
            .launch_compute_batch(params, pipeline_barrier, land.map(ReadSignal::arm))
            .map_err(HwError::Stream)
    }

    /// Submit a staged batch as ONE doorbell. A batch of plain compute launches takes
    /// `Self::compute_batch`, the door it always took; a batch that carries a collective's
    /// control blocks is rendered through [`CardStream::render_batch`] and submitted as wires
    /// ([`Self::compute_wires`]) with the leased tags stamped on, so the sends, waits and consumes
    /// ride the same FIFO as the compute that produces and consumes their bytes.
    ///
    /// ⭐ `land` is the `*_signaled` twin's hook — see [`Self::compute_batch`]'s
    /// ⭐ doc: `Some` arms the given landing on this submission's ONE
    /// completion callback, a readless door for a step whose pick (if it
    /// owes one) rides a LATER read. Rides both arms unchanged.
    pub fn submit_batch(
        &self,
        items: &[BatchedCb],
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        if items.iter().all(|i| matches!(i, BatchedCb::Compute(_))) {
            return self.compute_batch(
                items.iter().filter_map(|i| match i {
                    BatchedCb::Compute(l) => Some(l),
                    _ => None,
                }),
                pipeline_barrier,
                land,
            );
        }
        let canvas = self.render_batch(items, 0)?;
        self.compute_wires(
            ComputeWireBatch {
                canvas,
                patch: tag_stamp(),
            },
            pipeline_barrier,
            land,
        )
    }

    /// #603 PR2's replay submit door — the write side of
    /// [`CardStream::render_batch`]'s images: submit a canvas the render
    /// door produced (and the prepare gates proved) as ONE doorbell, with
    /// the batch's stamp closure applying the step's patches and the
    /// pool-leased tags to the copy the backend takes under the submission
    /// lock. Same one-operation shape as `Self::compute_batch` — one
    /// barrier decision (`pipeline_barrier` is the OR of the step's per-op
    /// host fences), one fence, one capacity gate, in-flight accounting per
    /// CB — so the step is ordered on the ring exactly as its per-rung
    /// `compute_batch` calls were, with the same CBs in the same order.
    ///
    /// ⭐ `land` is the `*_signaled` twin's hook — see [`Self::compute_batch`]'s
    /// ⭐ doc: `Some` arms the given landing on this submission's ONE
    /// completion callback, a readless door for a step whose pick (if it
    /// owes one) rides a LATER read.
    pub fn compute_wires(
        &self,
        batch: ComputeWireBatch,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let stream = self.live()?;
        stream
            .launch_compute_wires(batch, pipeline_barrier, land.map(ReadSignal::arm))
            .map_err(HwError::Stream)
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        // `destroy_stream` teardown-drains (`drain_for_teardown`: set
        // shutdown, wait for in-flight unconditionally — including on a
        // stream that took a device error, where `synchronize` returns
        // without waiting — resolved fences leave their deque at
        // completion now, `retire_fence`) and itself logs-and-swallows any
        // deferred error.
        let _ = self.rt.destroy_stream(self.id);
    }
}

/// ⭐ THE ONE TAG STAMP — the replay patch every wire-canvas submission runs on the backend's
/// copy: the pool-leased tags (one per CB, in CB order) written over the render-time ones,
/// nothing else. Stated ONCE here because two doors need it — [`Stream::submit_batch`]'s
/// collective arm and [`CardStream::submit_step_image`]'s replay submission — and a second
/// copy of a stamp is a second place a CB's tag law can drift.
fn tag_stamp() -> Box<WireStamp> {
    Box::new(|tags, cbs| {
        for (cb, tag) in cbs.iter_mut().zip(tags.iter()) {
            cb.set_tag(*tag);
        }
    })
}

/// ⭐ 4b — THE ONE H2D BODY BOTH ROLES' STREAMS SUBMIT — the slice-length law and the
/// `DmaParams` construction over the role's own live [`RuntimeStream`], so a new guard
/// cannot land on one role's door and skip the other's. The PF's [`Stream::h2d_shaped`]
/// resolves its stream and calls this; the VF's stream holds its `RuntimeStream` directly
/// and calls this. The doors' own docs ([`Stream::h2d`]'s slice law) still state the law;
/// this is the one submission body under them.
pub(crate) fn h2d_on_stream<'a, R: flex_rs::stream::StreamRole>(
    stream: &std::sync::Arc<RuntimeStream<'a, R>>,
    bytes: &[u8],
    addr: &DevAddr,
    shaping: DmaShaping,
    signal: Option<&ReadSignal>,
) -> Result<(), HwError> {
    let region = addr.total_size();
    if ByteSize(bytes.len() as u64) > region {
        return Err(HwError::OverrunsRegion {
            len: bytes.len() as u64,
            region: region.as_u64(),
        });
    }
    // `bytes.len()` is the caller's own explicit DMA byte count — NOT `addr.total_size()`, whose
    // alignment pad can exceed the logical byte count the slice carries. Using
    // `DmaParams::from_device_allocation` here would silently substitute the region's padded
    // extent for the slice's length, over-reading past the caller's host buffer whenever the
    // two differ — the exact defect the slice-typed door exists to make unrepresentable.
    // `Some(...)` here can never trip `DmaParamsError::NullDeviceAddress`: `addr` is an owned
    // `DevAddr`, not a nullable pointer.
    let params = DmaParams::with_explicit_size(
        HostVirtualAddress(bytes.as_ptr() as usize),
        ByteSize(bytes.len() as u64),
        DmaDirection::HostToDevice,
        Some(addr.0.clone()),
        shaping,
    )
    .expect("device_address is Some, constructed from an owned DevAddr");
    stream
        .launch_h2d(params, signal.map(ReadSignal::arm))
        .map_err(HwError::Stream)
}

/// ⭐ 4b — [`h2d_on_stream`]'s D2H twin: the slice-length law and the `DmaParams`
/// construction for a readback, over the role's own live [`RuntimeStream`]. One body
/// under both roles' `d2h` doors.
pub(crate) fn d2h_on_stream<'a, R: flex_rs::stream::StreamRole>(
    stream: &std::sync::Arc<RuntimeStream<'a, R>>,
    bytes: &mut [u8],
    addr: &DevAddr,
    shaping: DmaShaping,
    signal: Option<&ReadSignal>,
) -> Result<(), HwError> {
    // See `h2d_on_stream`: the slice's own length is the explicit transfer size — substituting
    // `addr.total_size()` would risk writing past the caller's host buffer.
    let params = DmaParams::with_explicit_size(
        HostVirtualAddress(bytes.as_mut_ptr() as usize),
        ByteSize(bytes.len() as u64),
        DmaDirection::DeviceToHost,
        Some(addr.0.clone()),
        shaping,
    )
    .expect("device_address is Some, constructed from an owned DevAddr");
    stream
        .launch_d2h(params, signal.map(ReadSignal::arm))
        .map_err(HwError::Stream)
}

/// ⭐ 4b — THE ONE FILL BODY BOTH ROLES' STREAMS SUBMIT: the `FillParams` construction
/// (`FillParams::new` takes the caller's size verbatim — the C++ member-init list has no
/// validation — so the window's own extent is the byte count, the same pairing `h2d`
/// gets from a slice's length), over the role's own live [`RuntimeStream`].
pub(crate) fn fill_on_stream<'a, R: flex_rs::stream::StreamRole>(
    stream: &std::sync::Arc<RuntimeStream<'a, R>>,
    addr: &DevAddr,
) -> Result<(), HwError> {
    let params = FillParams::new(
        addr.0.clone(),
        addr.total_size(),
        FillPattern(0),
        FillPipeline::Dmai,
    );
    stream.launch_fill(params).map_err(HwError::Stream)
}

/// ⭐ 4b — THE PF'S STREAM SURFACE, pure delegation: every door calls the inherent method that
/// already held the law ([`Stream`]), the render door IS the body that method held, and the
/// step-image door is the merge the replay player used to do at its own site — so a
/// role-generic consumer and the PF-concrete one run the same code that ran before the trait
/// existed.
impl<'a> CardStream<'a> for Stream<'a> {
    type Rendered = Arc<Vec<ControlBlockWire>>;

    fn synchronize(&self) -> Result<(), HwError> {
        Stream::synchronize(self)
    }

    fn is_dead(&self) -> bool {
        Stream::is_dead(self)
    }

    fn h2d(&self, src: HostLead<'_>, addr: &DevAddr) -> Result<(), HwError> {
        Stream::h2d(self, src, addr)
    }

    fn d2h(&self, dst: HostLeadMut<'_>, addr: &DevAddr) -> Result<(), HwError> {
        Stream::d2h(self, dst, addr)
    }

    fn fill_zero(&self, addr: &DevAddr) -> Result<(), HwError> {
        Stream::fill_zero(self, addr)
    }

    fn h2d_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<ReadSignal, HwError> {
        Stream::h2d_on_compute_signaled(self, win, lend)
    }

    fn h2d_on_compute<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<(), HwError> {
        Stream::h2d_on_compute(self, win, lend)
    }

    fn d2h_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> PinnedMut<'s>,
    ) -> Result<ReadSignal, HwError> {
        Stream::d2h_on_compute_signaled(self, win, lend)
    }

    fn submit_batch(
        &self,
        items: &[BatchedCb],
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        Stream::submit_batch(self, items, pipeline_barrier, land)
    }

    /// Render the wire bytes of a staged batch WITHOUT submitting it (#603
    /// PR2's image-render door): the same `flex_rs::scheduler::build_compute_cb`
    /// the submit path runs per compute CB, and `build_rdma_send_cb` for a
    /// collective's send, over the same resolver TYPE the Pf backend
    /// resolves with (`FlexAllocatorAddressResolver` on the runtime's own
    /// allocator — the very `Arc` `build_runtime` handed the backend, so the
    /// region map both read is one map), at CALLER-chosen tags. Tags only
    /// reach the CTRL section's tag field; a caller comparing two renders
    /// feeds both sides the same `first_tag` and the field cancels — the
    /// 2b patch stage stamps real pool-leased tags there.
    ///
    /// Nothing here rings a doorbell, leases a tag, or touches a queue: the
    /// images are plain bytes until a caller submits them. The replay canvas
    /// (`cb_plan::WalkCanvas`) renders the walk's own staged batch THROUGH
    /// THIS ONE DOOR, so what it caches is exactly what the device would be
    /// handed.
    fn render_batch(&self, items: &[BatchedCb], first_tag: u32) -> Result<Self::Rendered, HwError> {
        let resolver = FlexAllocatorAddressResolver::new(
            self.rt
                .get_allocator()
                .map_err(|e| HwError::Alloc(AllocError::Context(e)))?,
        );
        let compute = |l: &BatchedCompute, tag: ResponseTag| {
            build_compute_cb(&resolver, &l.params(), tag).map_err(HwError::CbRender)
        };
        let mut cbs = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let tag = ResponseTag(first_tag + i as u32);
            cbs.push(match item {
                BatchedCb::Compute(l) => compute(l, tag)?,
                BatchedCb::Consume(l) => compute(l, tag)?.with_ctrl_barrier(),
                // ⭐ THE SEND WAITS FOR ITS PRODUCER: the barrier keeps the DMA engine from
                // reading the operand before the compute that writes it has retired.
                BatchedCb::Send(s) => build_rdma_send_cb(&resolver, &s.params(), tag, s.barrier)
                    .map_err(HwError::CbRender)?,
                // The wait is the scheduler submit's own CB (`submit_p2p_rdma_wait`): the Rdma10
                // wdone-barrier words, sync set, on an empty segment table. The wait's LANDING
                // fields are unread here by law: this transport's XSEG landed the peer's bytes in
                // the device window directly, hardware-routed — the wait is pure sync.
                BatchedCb::Wait { sids, .. } => ControlBlockWire::p2p_rdma_wait(
                    tag,
                    flex_rs::hal_sbf::rdma10_wdone_wait(
                        &sids.iter().map(|&s| u64::from(s)).collect::<Vec<_>>(),
                        true,
                    )
                    .map_err(|e| HwError::CbRender(format!("rdma10_wdone_wait: {e}").into()))?,
                ),
            });
        }
        Ok(Arc::new(cbs))
    }

    /// One step's rows, concatenated — the merge preserves the invariant
    /// (a concatenation of rendered walks is a rendered walk) — and stamps the
    /// canvas's first CB with the same EDEP1 the submit path stamps
    /// (`ResponseWorker::prepare_cbs`, the vendor `Finalize` port at
    /// control_block_stream.cpp:423): the replay patch rewrites tags in place
    /// and never touches the CTRL mode bits, so what derivation stores is what
    /// every replay of this image submits — a cached image must not hold the
    /// EDEP0 its rows were rendered with. The submit-side stamp makes the two
    /// agree rather than this one being load-bearing (a double-set of the same
    /// value is fine; a miss is the defect).
    fn submit_step_image<'r>(
        &self,
        rows: impl Iterator<Item = &'r Self::Rendered>,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let mut cbs = Vec::new();
        for row in rows {
            cbs.extend(row.iter().copied());
        }
        if let Some(first) = cbs.first_mut() {
            first.set_edep(1);
        }
        self.compute_wires(
            ComputeWireBatch {
                canvas: Arc::new(cbs),
                patch: tag_stamp(),
            },
            pipeline_barrier,
            land,
        )
    }
}

/// ⭐ THE GUARD THAT CARRIES A PRE-MAPPED H2D'S SAFETY: it owns the IOMMU
/// mapping and borrows the host bytes that mapping was pinned from, so the two
/// facts a pre-mapped transfer states — which host bytes it reads, and which
/// iova those bytes map to — are DERIVED from one value and cannot disagree.
/// [`H2dPin::send_window`] takes a byte range and derives both: `src[range]`
/// for the bytes, `iova + range.start` for the address, the same linear
/// arithmetic the #606 pool's slot resolution rides and the law the scheduler
/// states by advancing a caller iova with its host address.
///
/// The borrow is the lifetime proof, and the guard's [`Drop`] is what makes it
/// hold on EVERY exit, not just the caller's happy path: a refused later
/// window, a failed synchronize, a panic unwind — each one drops the guard,
/// the guard SYNCHRONIZES THE STREAM BEFORE THE MAPPING UNPINS, and only then
/// does the pin go away. A transfer can never read an iova that is already
/// unpinned, or host pages the borrow no longer covers. A caller that holds
/// pins across its own synchronize and drops them after pays one extra
/// (already-drained) sync per guard, never a race.
///
/// Built by [`Stream::pin_h2d`], which refuses a mapping that does not cover
/// the whole slice ([`HostPinError::ShortPin`] — the shim's mapping
/// carries its first scatter-gather entry's length, not the size asked for).
pub struct H2dPin<'a, 'ctx> {
    src: &'a [u8],
    stream: &'a Stream<'ctx>,
    mapping: IommuMapping<'ctx>,
}

impl H2dPin<'_, '_> {
    /// Send byte range `range` of the pinned shadow into `window` — the same
    /// transfer as [`Stream::h2d`] on the same consumer path the #606 pool
    /// rides: `DmaShaping::iova` tells the backend the caller already pinned
    /// and IOMMU-mapped the host pages, so it skips its per-call DmaBuf setup
    /// and VFIO pin and DMAs straight from the pin's mapping.
    ///
    /// The pairing the recipe states, refused before submission (cardless,
    /// like [`HwError::OverrunsRegion`]): `window` is a SINGLE-CHUNK window —
    /// the transfer resolves one chunk, so a caller walking a multi-chunk
    /// region cuts it with [`DevAddr::windows`] first — the range's slice IS
    /// the window's extent, the pool's `copyRaw` law, and the range is inside
    /// the shadow the pin borrows. The slice and the iova both come from the
    /// guard, so they cannot disagree.
    pub fn send_window(
        &self,
        window: &DevAddr,
        range: std::ops::Range<usize>,
    ) -> Result<(), HwError> {
        let bytes = self.src.get(range.clone()).ok_or(HwError::Premapped(
            PremappedRefusal::RangeOutsideShadow {
                start: range.start as u64,
                end: range.end as u64,
                shadow: self.src.len() as u64,
            },
        ))?;
        premapped_pairing(bytes, window).map_err(HwError::Premapped)?;
        // The mapping's iova maps `src[0]` (the constructor refused a shorter
        // pin), so `iova + range.start` maps `bytes` — the mapping's iova
        // advanced by the host offset. `bytes.len()` equals the window's
        // extent by the refusal above, so the explicit size is the window's
        // total size — the padded-extent over-read `h2d_shaped`'s doc guards
        // against cannot happen here: the equality is the proof the slice
        // spans the window.
        let params = DmaParams::with_explicit_size(
            HostVirtualAddress(bytes.as_ptr() as usize),
            ByteSize(bytes.len() as u64),
            DmaDirection::HostToDevice,
            Some(window.0.clone()),
            DmaShaping {
                iova: Some(IovaAddress(self.mapping.iova() + range.start)),
                ..Default::default()
            },
        )
        .expect("device_address is Some, constructed from an owned DevAddr");
        self.stream
            .live()?
            .launch_h2d(params, None)
            .map_err(HwError::Stream)
    }
}

impl Drop for H2dPin<'_, '_> {
    fn drop(&mut self) {
        // ⭐ THE PIN OUTLIVES ITS DMA, ON EVERY EXIT: synchronize BEFORE the
        // mapping unpins (`IommuMapping`'s own drop), so an in-flight transfer
        // never reads an iova that is already unpinned. Best-effort by
        // necessity — a refusal here is logged and the unpin proceeds, which
        // is no worse than the vendor's own RAII on a dying stream.
        if let Err(e) = self.stream.synchronize() {
            tracing::debug!("pre-mapped H2D pin: sync before unpin refused: {e}");
        }
    }
}

/// The byte types [`DevAddr`]'s signature speaks, re-exported so the player imports every device
/// address type from this one module — the typed card surface hands out the types it takes.
pub use flex_rs::address::{ByteOffset, ByteSize};
/// The replay payload [`Stream::compute_wires`] takes and the wire it is made of — same re-export
/// rule: the door hands out the types it takes, so the player names every submission type through
/// this one module.
pub use flex_rs::compute::ComputeWireBatch;
pub use flex_rs::control_block_wire::{ControlBlockWire, ResponseTag};
/// The world's placement the worker builds from its cards' ([`PfRuntime::cpus`]) and pins its
/// load and decode-loop threads to.
pub use flex_rs::numa::WorldCpus;

/// One compute launch of a [`Stream::submit_batch`] list — the owned handles one compute launch
/// needs. The handles are owned (not borrowed) because a batch outlives the loop that
/// builds it; see `compute_batch`'s ⛔ note. Field semantics match [`Stream::compute`]'s
/// parameters of the same names.
pub struct BatchedCompute {
    /// The program allocation (segment 7) the bootstrap offset is relative to.
    pub prog: DevAddr,
    /// POSITIONAL — entry i backs the program's logical segment i.
    pub tensor_allocs: Vec<DevAddr>,
    /// Offset within the program allocation where kernel execution begins.
    pub bootstrap_offset: u64,
}

impl BatchedCompute {
    /// The launch's parameters — `kernel_name=""` and no tensor byte offsets, the one shape every
    /// batched launch takes (see `Stream::compute_batch`).
    pub(crate) fn params(&self) -> ComputeParams {
        ComputeParams::new(
            self.prog.0.clone(),
            self.tensor_allocs.iter().map(|a| a.0.clone()).collect(),
            KernelName(String::new()),
            BootstrapOffset(self.bootstrap_offset),
            Vec::new(),
        )
    }
}

/// One control block of a staged batch ([`Stream::submit_batch`], [`CardStream::render_batch`]).
pub enum BatchedCb {
    /// A compute launch.
    Compute(BatchedCompute),
    /// A collective's consume: the compute launch with its CTRL barrier bit set, so it cannot start
    /// before the write-done wait in front of it retires (#1007 §3).
    Consume(BatchedCompute),
    /// A collective's F-send into the peer's receive window.
    Send(RdmaSend),
    /// Wait for one message from each of several peers to land: one write-done count on each sid
    /// the PEERS signal for that message's landing slot — the wdone barrier's own sid set.
    ///
    /// The wait also states its LANDINGS — `landings[i]` is where `sids[i]`'s message lands, the
    /// peer's own block of this rank's window segment, with the bytes that land there (the same
    /// `end()` resolution the send's window end takes, over the peer's block). The PF's transport
    /// never reads them (its XSEG lands the peer's bytes in the device window directly,
    /// hardware-routed); a transport whose peers land in HOST memory reads them to pull each slot
    /// home (the VF's H2D, one per peer). Stated by the mint once, beside the send's own window
    /// end — `sids` and `landings` are the same list, zipped by construction.
    Wait {
        sids: Vec<u8>,
        landings: Vec<RdmaEnd>,
        bytes: scratchy_target_spyre::bundle_code::collective::WireBytes,
    },
}

/// One end of a send, addressed as the launch it is aimed from addresses it: the allocation backing
/// program segment `segment` for that launch, and the byte offset inside it.
pub struct RdmaEnd {
    pub base: DevAddr,
    pub segment: u8,
    pub offset: u64,
}

/// ONE MESSAGE of a collective's F-send, its endpoints still allocations (rendered by
/// `flex_rs::scheduler::build_rdma_send_cb`).
pub struct RdmaSend {
    /// The SENDING rank's write-done sid.
    pub sid: u8,
    /// The peer's BAT index.
    pub dest_tid: u8,
    pub bytes: scratchy_target_spyre::bundle_code::collective::WireBytes,
    pub source: RdmaEnd,
    pub window: RdmaEnd,
    /// This message's place in its send's run.
    pub place: flex_rs::scheduler::RunPlace,
    /// Whether this message is its slot's ROW HEAD — the first of its collective's messages to
    /// land in that slot ([`cb_plan::site_cbs`]: the exchange's first peer's messages, every
    /// peer's list the same slot enumeration by the even-split law the waits already read). The
    /// VF's render fills the slot's counter row at the head and only there — ONCE per
    /// (collective, slot), the count law's own cadence, one fill and one wait, both minted in
    /// the same section. The PF's transport never reads it (its XSEG lands bytes
    /// hardware-routed) — the same shape as the wait's `landings`.
    pub row_head: bool,
    /// Whether this send waits for everything ahead of it to retire (the CTRL barrier). The FIRST
    /// send of a collective takes it — its operand is the compute just before it — and every later
    /// send of the same collective reads that same operand, already waited for, so it rides the
    /// FIFO behind the first without a barrier of its own.
    pub barrier: bool,
}

impl RdmaSend {
    fn params(&self) -> RdmaSendParams {
        let end = |e: &RdmaEnd| RdmaOperand {
            base: e.base.0.clone(),
            segment: e.segment,
            offset: e.offset,
        };
        RdmaSendParams {
            sid: self.sid,
            dest_tid: self.dest_tid,
            length: flex_rs::control_block_wire::TransferSize(self.bytes.get()),
            source: end(&self.source),
            window: end(&self.window),
            place: self.place,
        }
    }
}

/// One chunk's identity — what a shifted or sliced sub-address is built from. The fields are
/// flex-rs's own newtypes, so a chunk cannot be rebuilt with a region id in the offset's place
/// or a domain silently truncated.
#[derive(Clone, Copy, Debug)]
pub struct Chunk0 {
    pub region: RegionId,
    pub offset: ByteOffset,
    pub size: ByteSize,
    pub domain: DomainId,
}

/// An owned `flex::CompositeAddress` — the descriptor of a device allocation or window.
///
/// ⛔ DEVICE REGIONS ARE NEVER FREED, ONLY DESCRIBED. Dropping a `DevAddr` releases the descriptor
/// value (an `Arc<CompositeAddress>` refcount); the underlying device memory lives until process
/// exit. Freeing a region needs a live `RuntimeContext`'s allocator, which a plain descriptor drop
/// cannot reach — and session-lifetime handles are `mem::forget`d ON PURPOSE at their drop sites
/// (`OpProg`/`Executor` in [`crate::superdsc_exec`]; see the ⛔ doc there), so their drop never
/// becomes load-bearing against runtime lifetime. Per-step windows (`shifted`/`window`, built
/// per layer per launch) drop normally as owned values while the runtime is alive.
///
/// `Send` by construction: the descriptor is plain shared data.
///
/// `Clone` is a descriptor refcount bump and nothing more: the field is an `Arc`, the
/// underlying device memory is never freed (see above), so two handles describe the same
/// allocation exactly as one handle and a borrow do. The batch door ([`Stream::submit_batch`])
/// needs it — a batch item outlives the loop that built its shifted bases, so it must own its
/// handles instead of borrowing them.
#[derive(Clone)]
pub struct DevAddr(pub(crate) Arc<CompositeAddress>);

impl DevAddr {
    /// Allocate `nbytes` of device memory of the given [`MemoryType`], for the VA segment slot
    /// `slot`. The region is never freed (see the struct doc); this handle describes it. The
    /// free-fn spelling of the role's alloc door ([`CardSurface::alloc`]), generic over the
    /// role — the placement law itself is stated once, in the role's own implementation of the
    /// door.
    pub fn alloc<'a, T: ktir_superdsc::collective::Tp, R: CardSurface<'a, T>>(
        card: &R,
        slot: crate::plan::AllocSlot,
        nbytes: ByteSize,
        kind: MemoryType,
    ) -> Result<DevAddr, HwError> {
        card.alloc(slot, nbytes, kind)
    }

    /// A new single-chunk address naming the window (region, offset, size, domain) — the shifted
    /// per-layer base / sliced-DMA form. Infallible: building a descriptor value cannot fail.
    pub fn from_chunk(c: Chunk0) -> DevAddr {
        let addr = LogicalAddress::new(c.region, c.offset);
        let chunk = Chunk {
            addr,
            size: c.size,
            domain_id: c.domain,
        };
        DevAddr(Arc::new(CompositeAddress::from_chunk(chunk)))
    }

    pub fn total_size(&self) -> ByteSize {
        self.0.total_size()
    }

    pub fn is_single_chunk(&self) -> bool {
        self.0.is_single_chunk()
    }

    pub fn chunk0(&self) -> Option<Chunk0> {
        let c0 = self.0.chunks().first()?;
        Some(Chunk0 {
            region: c0.addr.region_id,
            offset: c0.addr.offset,
            size: c0.size,
            domain: c0.domain_id,
        })
    }

    /// The WHOLE region as single-chunk windows of at most `step` bytes, chunk by chunk in the
    /// region's chunk order — one chunk for a Bind allocation, one per stripe for an interleaved one.
    /// Every window lies inside one chunk and together they cover each chunk's bytes exactly once.
    /// [`Self::window`] cannot build this walk: it addresses chunk 0 only, so past chunk 0's end it
    /// names bytes the region does not own.
    pub fn windows(&self, step: NonZeroU64) -> impl Iterator<Item = ChunkWindow> {
        let step = step.get();
        self.0.chunks().iter().flat_map(move |c| {
            (0..c.size.0).step_by(step as usize).map(move |off| {
                ChunkWindow::of(Chunk0 {
                    region: c.addr.region_id,
                    offset: ByteOffset(c.addr.offset.0 + off),
                    size: ByteSize(step.min(c.size.0 - off)),
                    domain: c.domain_id,
                })
            })
        })
    }

    /// The WHOLE region as one window per chunk, in the region's chunk order — `windows` at the
    /// region's own total, stated in the region's type instead of re-derived as a nonzero step at
    /// the walk's door. No `NonZeroU64` is minted here because none is needed: a chunk's window
    /// IS the chunk, and the region's being non-empty is the allocation door's fact
    /// ([`scratchy_spyre_bundle::SegmentHold::alloc_bytes`]: every segment region is at least
    /// its 128 B placeholder), not this walk's.
    pub fn chunk_windows(&self) -> impl Iterator<Item = ChunkWindow> {
        self.0.chunks().iter().map(|c| {
            ChunkWindow::of(Chunk0 {
                region: c.addr.region_id,
                offset: c.addr.offset,
                size: c.size,
                domain: c.domain_id,
            })
        })
    }

    /// ⭐ THE REGION'S BYTES `span` (region-absolute), CLIPPED TO ITS CHUNKS — one single-chunk
    /// window per chunk the span touches, in region order, each with the region-absolute bytes it
    /// carries. The one statement of how a transfer over part of a region goes on the wire: a
    /// single-chunk region yields exactly the span's sub-window, an interleaved one the span's
    /// slice per chunk, so no transfer ever crosses a chunk boundary.
    pub fn clip(
        &self,
        span: std::ops::Range<u64>,
    ) -> impl Iterator<Item = (std::ops::Range<u64>, ChunkWindow)> + '_ {
        let mut end = 0u64;
        self.0.chunks().iter().filter_map(move |c| {
            let start = end;
            end += c.size.0;
            let (a, b) = (span.start.max(start), span.end.min(end));
            (a < b).then(|| {
                let win = ChunkWindow::of(Chunk0 {
                    region: c.addr.region_id,
                    offset: ByteOffset(c.addr.offset.0 + (a - start)),
                    size: ByteSize(b - a),
                    domain: c.domain_id,
                });
                (a..b, win)
            })
        })
    }

    /// The allocation this descriptor names, by its first chunk: region, offset and extent. Two
    /// regions with the same first chunk are the same allocation, since allocations never overlap.
    fn identity(&self) -> Option<(RegionId, ByteOffset, ByteSize)> {
        self.0
            .chunks()
            .first()
            .map(|c| (c.addr.region_id, c.addr.offset, c.size))
    }

    /// A shifted single-chunk window `sh` bytes into this region — size = the bytes remaining
    /// past `sh`, or the whole chunk when `sh` is beyond it.
    pub fn shifted(&self, sh: ByteSize) -> Option<DevAddr> {
        let c0 = self.chunk0()?;
        let nsz = if c0.size > sh {
            ByteSize(c0.size.0 - sh.0)
        } else {
            c0.size
        };
        Some(DevAddr::from_chunk(Chunk0 {
            region: c0.region,
            offset: ByteOffset(c0.offset.0 + sh.0),
            size: nsz,
            domain: c0.domain,
        }))
    }

    /// A sliced single-chunk window `[off, off+len)` of this region.
    pub fn window(&self, off: ByteOffset, len: ByteSize) -> Option<DevAddr> {
        let c0 = self.chunk0()?;
        Some(DevAddr::from_chunk(Chunk0 {
            region: c0.region,
            offset: ByteOffset(c0.offset.0 + off.0),
            size: len,
            domain: c0.domain,
        }))
    }
}

/// ⭐ ONE CHUNK OF A REGION — the window a pre-mapped transfer DMAs. Minted only by the region's
/// own cuts ([`DevAddr::windows`], [`DevAddr::chunk_windows`], [`DevAddr::clip`]), each of which
/// cuts inside one chunk, so the pre-mapped recipe's one-chunk law is this type's. The doors that
/// take one ([`Stream::h2d_pinned`], [`Stream::h2d_on_compute`],
/// [`Stream::d2h_on_compute_signaled`]) lend the host bytes at the window's own [`Self::extent`],
/// so the slice is its extent by construction.
#[derive(Clone)]
pub struct ChunkWindow(DevAddr);

impl ChunkWindow {
    fn of(c: Chunk0) -> Self {
        Self(DevAddr::from_chunk(c))
    }

    /// The window's extent in bytes — the length every pre-mapped transfer into it lends.
    pub fn extent(&self) -> usize {
        self.0.total_size().as_u64() as usize
    }

    /// The device descriptor of the window.
    pub fn addr(&self) -> &DevAddr {
        &self.0
    }
}

/// ⭐ A REGION'S CLIPPED WINDOWS, CUT ONCE PER SPAN — [`DevAddr::clip`]'s pieces, kept by the
/// allocation and the span they were cut for. A step's sends and its readback name the same
/// spans step after step (a bind's placement and a read's row are fixed for the session), and a
/// DMA names its window by an owned descriptor, so the descriptors are cut the first time a span
/// is sent and lent (a refcount) on every transfer after it. Keyed by the allocation itself
/// ([`DevAddr::identity`]), so a segment re-pointed at another region can never be handed the
/// old region's windows.
#[derive(Default)]
pub struct ClipWindows(std::collections::HashMap<ClipSpan, Box<[ClipPiece]>>);

/// One piece of a clipped span: the region-absolute bytes it carries, and its window.
pub type ClipPiece = (std::ops::Range<u64>, ChunkWindow);

/// What [`ClipWindows`] keeps a cut by: the allocation ([`DevAddr::identity`]) and the span.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClipSpan {
    region: (RegionId, ByteOffset, ByteSize),
    start: u64,
    end: u64,
}

impl ClipWindows {
    /// `region`'s bytes `span`, as [`DevAddr::clip`] cuts them — the one cut, made once.
    pub fn clip(&mut self, region: &DevAddr, span: std::ops::Range<u64>) -> &[ClipPiece] {
        match region.identity() {
            Some(at) => self
                .0
                .entry(ClipSpan {
                    region: at,
                    start: span.start,
                    end: span.end,
                })
                .or_insert_with(|| region.clip(span).collect()),
            // A region of no chunks: `clip` cuts nothing from it.
            None => &[],
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The p2p link — tensor parallelism's one load-time fact
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// Why a sharded world's cards could not be linked. Each is a load refusal: a topology without
/// device p2p RDMA is refused, never served over the host.
#[derive(Debug)]
pub enum AttachRefusal<T: ktir_superdsc::collective::Tp> {
    /// A card is already linked, as another rank or for another window.
    AlreadyLinked {
        card: String,
        linked: (Rank<T>, RecvWindow<T>),
        asked: (Rank<T>, RecvWindow<T>),
    },
    /// A peer card's region-2 bus address could not be read.
    PeerRegion(String),
    /// The cross-port P2P route to a peer under another PCIe root could not be established
    /// ([`flex_rs::card::Card::p2p_route_peer`]). Without it that peer's region-2 address has
    /// no route from this card, so the world cannot run: this is the load-time refusal of a
    /// cross-root link that did not attach (#1192).
    P2pMap {
        card: String,
        peer: String,
        why: String,
    },
    /// A base-address-table entry could not be installed.
    Bat { tid: u8, why: String },
    /// A landing slot's xseg word did not compose, or its `XSEG` entry could not be programmed.
    Xseg(String),
    /// The VF transport's own link facts: a MultiAiu message the sync plane needs is missing
    /// from a card's firmware Hello set, or the shared host window would not map into a card's
    /// IOMMU container. A load refusal — the world cannot serve over an unlinked transport.
    VfLink(String),
}

impl<T: ktir_superdsc::collective::Tp> fmt::Display for AttachRefusal<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyLinked {
                card,
                linked,
                asked,
            } => write!(
                f,
                "the card at {card} is linked as {linked:?} and cannot link again as {asked:?} — one \
                 card's XSEG entries point at one window's slots, so every bundle it runs shares \
                 one window"
            ),
            Self::PeerRegion(e) => write!(f, "a peer card's region 2 could not be read: {e}"),
            Self::P2pMap { card, peer, why } => write!(
                f,
                "the cross-port p2p route from the card at {card} to the peer at {peer} could \
                 not be established: {why} — a peer under another PCIe root has no route to the \
                 region-2 address the base-address table names until the cross-port IOMMU mapping \
                 exists"
            ),
            Self::Bat { tid, why } => write!(f, "base-address-table entry {tid}: {why}"),
            Self::Xseg(e) => write!(f, "programming a landing slot's XSEG entry failed: {e}"),
            Self::VfLink(e) => write!(f, "linking the VF transport: {e}"),
        }
    }
}

impl<T: ktir_superdsc::collective::Tp> std::error::Error for AttachRefusal<T> {}

/// ⭐ ONE CARD'S P2P LINK — tensor parallelism's one load-time fact per card: which rank the card
/// runs as and where its peer's sends land. Minted only by [`link_peers`], which installs every
/// peer card's region-2 address in this card's base-address table (device p2p RDMA — never host
/// DMA) and points this card's `XSEG` entry for each of the peer's landing slots at that slot of
/// the receive window. A session on a linked card has done both, so its sends have somewhere to
/// land and its waits have something to count.
///
/// ONE PER CARD, held by its [`PfRuntime`]: the card's `XSEG` entries point at one window's slots,
/// so every bundle the card runs (decode, prefill, every rung) lands its peer's sends in the one
/// window the link programmed — [`crate::superdsc_exec::Executor::load`] refuses a bundle whose
/// window is elsewhere.
#[derive(Debug)]
pub struct PeerLink<T: ktir_superdsc::collective::Tp> {
    me: Rank<T>,
    window: RecvWindow<T>,
    /// The window's first byte as the ALLOCATOR placed it on this card — set once, by
    /// [`point_landing_slots`], when the owning session's weight segment exists.
    landing: std::sync::OnceLock<u64>,
}

impl<T: ktir_superdsc::collective::Tp> PeerLink<T> {
    /// The rank this card runs as.
    pub fn identity(&self) -> Rank<T> {
        self.me
    }

    /// Where every peer's sends land on this card.
    pub fn window(&self) -> RecvWindow<T> {
        self.window
    }

    /// The window's first byte as the allocator placed it — `None` until [`point_landing_slots`].
    pub fn landing(&self) -> Option<u64> {
        self.landing.get().copied()
    }
}

/// Link a sharded world's cards — `cards.get(r)` runs rank `r` of world `T` — for sends landing
/// in `window` on every card. One process, every card: each card's base-address table gets every
/// peer's region-2 address (entry `tid = peer rank`), and for every peer `s` its `XSEG` entry for
/// each of `s`'s landing slots (`Sid::of(s, slot)`) points at that slot of `s`'s block of its own
/// window. Linking a card again as the same rank for the same window keeps the link it has.
///
/// ⭐ THE CROSS-ROOT ROUTE (#1192): the BAT entry names the peer's region-2 bus address, which a
/// peer under the same PCIe root is reachable at directly. A peer under another root has no route
/// to that address until the cross-port P2P IOMMU mapping exists — so linking establishes the
/// route ([`flex_rs::card::Card::p2p_route_peer`], senlib's
/// `create_iommu_mapping_for_cross_port_p2p_rdma`) for exactly the cross-root peers, at link,
/// before the entry that names the address is installed. Same-root pairs take the direct route
/// they have always taken; nothing about their path changes. A route pins only the peer's sid
/// regions this card's messages land through, because the kernel walks a pin page by page,
/// serially across cards however many threads ask: the pin's cost is the bytes it names.
///
/// The PF impl of [`CardSurface::link_peers`] — the door is the surface's, the law lives here.
///
/// # Errors
/// [`AttachRefusal`], by name.
fn link_peers_pf<T: ktir_superdsc::collective::Tp>(
    cards: &PerRank<T, PfRuntime<'_, T>>,
    window: RecvWindow<T>,
) -> Result<(), AttachRefusal<T>> {
    let region2: PerRank<T, u64> =
        PerRank::try_from_fn(|r| flex_rs::card::pci_addr_for_region(cards.get(r).card.pci(), 2))
            .map_err(AttachRefusal::PeerRegion)?;
    for (me, c) in cards.iter() {
        if let Some(link) = c.link.get() {
            if (link.me, link.window) == (me, window) {
                continue;
            }
            return Err(AttachRefusal::AlreadyLinked {
                card: c.card.pci().to_string(),
                linked: (link.me, link.window),
                asked: (me, window),
            });
        }
        // ⭐ THE SYMMETRIC BAT, AS THE tp37 CELL INSTALLS IT (#1008): entry `tid` — a peer's rank,
        // the destination every send names (`cb_plan::base_addr_entry`) — holds that peer card's
        // region-2 PCI address, from senlib's own region-address door (the vendor's
        // `initialize_p2p_address_table` value source), for the card the address names, never an
        // enumeration order. The peer's route to that address is established first: a peer under
        // another PCIe root is unreachable until its cross-port mapping exists, and the route
        // covers the peer's sid regions this card's messages land through — every sid of this
        // rank's ([`Sid::span_of`]) — and nothing else of its aperture.
        let (first, last) = Sid::span_of(me);
        let sids = flex_rs::card::SidSpan::new(
            flex_rs::card::Sid::new(first.get()),
            flex_rs::card::Sid::new(last.get()),
        );
        for peer in me.peers() {
            c.card
                .p2p_route_peer(cards.get(peer).card(), sids)
                .map_err(|why| AttachRefusal::P2pMap {
                    card: c.card.pci().to_string(),
                    peer: cards.get(peer).card.pci().to_string(),
                    why,
                })?;
            let addr = *region2.get(peer);
            let tid = crate::cb_plan::base_addr_entry(peer);
            c.card
                .set_base_addr_table(tid, addr)
                .map_err(|why| AttachRefusal::Bat { tid, why })?;
        }
        // Set only here, after the card is fully programmed; `get` above saw none.
        let _ = c.link.set(PeerLink {
            me,
            window,
            landing: std::sync::OnceLock::new(),
        });
    }
    Ok(())
}

/// ⭐ POINT EVERY CARD'S LANDING SLOTS AT ITS RECEIVE WINDOW, then check every rank's window
/// lands at one address — the owner session's, once it is prepared (its weight segment holds
/// the window every borrower aliases). A world of one points nothing. The PF impl of
/// [`CardSurface::point_landing_slots`]; the door is the surface's, the law lives here.
///
/// # Errors
/// A rank whose slots will not point, or windows that land apart.
fn point_landing_slots_pf<'a, 'c, T: ktir_superdsc::collective::Tp>(
    cards: &PerRank<T, PfRuntime<'a, T>>,
    sess: &mut crate::sdsc_runner::SuperDscSession<'a, 'c, T, PfRuntime<'a, T>>,
) -> anyhow::Result<()> {
    use ktir_superdsc::collective::World;
    if !<T as World>::SHARDED {
        return Ok(());
    }
    sess.each(|e| e.point_landing_slots())?;
    let landing = refuse_if_windows_apart(cards).map_err(|e| anyhow::anyhow!("{e}"))?;
    tracing::info!("[spyre-tp] every rank's receive window lands at 0x{landing:x}");
    Ok(())
}

/// ⭐ POINT EVERY PEER'S LANDING SLOTS AT THIS CARD'S WINDOW — one `XSEG` entry per (peer, slot),
/// each programmed once: an F-send lands where its sid's entry points and nowhere else (#1009, E8a),
/// so peer `from`'s message into slot `s` signals `Sid::of(from, s)` and that entry names the slot —
/// `hal_sbf::rdma_xseg` of the slot's flat VA plus the one-flit L4 compensation, the VA from
/// [`flex_rs::scheduler::landing_va_bytes`], the same compose the send's own word takes.
///
/// ⛔ THE VA IS THE ALLOCATOR'S, SO THIS RUNS ONCE THE WINDOW IS ALLOCATED. The window is a placement
/// in the weight segment, and where that segment's bytes ARE — the region's segment and the
/// allocation's offset inside it — exists only once the session that OWNS it has allocated it
/// (`window_region`; every other session aliases it). MEASURED, #1009 run 5 and again here on
/// 2026-11-06: entries pointed at `(program seg 1, layout offset)` name an address the allocator gave
/// to something else, and every collective runs clean over a window the peers' bytes never reach.
///
/// Every rank's window must land at ONE address: each send names its own window's address for its
/// peers' ([`flex_rs::scheduler::build_rdma_send_cb`]). The cards of one process allocate one
/// sequence, so they do; [`refuse_if_windows_apart`] checks it once every rank is pointed.
///
/// # Errors
/// [`AttachRefusal`]: an unlinked card, a slot past the allocation, a second pointing at another
/// address, or a word that will not compose or program.
pub fn point_landing_slots<T: ktir_superdsc::collective::Tp>(
    card: &PfRuntime<'_, T>,
    window_region: &DevAddr,
) -> Result<(), AttachRefusal<T>> {
    let Some(link) = card.link.get() else {
        return Err(AttachRefusal::Xseg(
            "point_landing_slots: the card is not linked".to_string(),
        ));
    };
    let resolver = FlexAllocatorAddressResolver::new(
        card.rt
            .get_allocator()
            .map_err(|e| AttachRefusal::Xseg(format!("allocator: {e:?}")))?,
    );
    let at = |offset: u64, len: u64| {
        flex_rs::scheduler::landing_va_bytes(
            &resolver,
            &RdmaOperand {
                base: window_region.0.clone(),
                segment: WINDOW_SEGMENT as u8,
                offset,
            },
            len,
        )
        .map_err(|e| AttachRefusal::Xseg(e.to_string()))
    };
    let window = link.window;
    let landing = at(window.offset(), window.size())?;
    if link.landing.get().is_some_and(|l| *l != landing) {
        return Err(AttachRefusal::Xseg(format!(
            "the window is pointed at 0x{landing:x}, but this card already pointed it at {:x?}",
            link.landing.get()
        )));
    }
    if link.landing.get().is_some() {
        return Ok(());
    }
    let cap = scratchy_target_spyre::bundle_code::collective::RDMA_MESSAGE_CAP_BYTES;
    for (from, (slot, off)) in link
        .me
        .peers()
        .flat_map(|from| window.slots_from(from).map(move |sa| (from, sa)))
    {
        // The slot's own extent: one message, or the block's remainder for its last.
        let len = (window.block().get() - u64::from(slot.message()) * cap).min(cap);
        let va = at(off, len)?;
        let word = flex_rs::hal_sbf::rdma_xseg(va + flex_rs::control_block_wire::Flits::BYTES)
            .map_err(AttachRefusal::Xseg)?;
        card.card
            .write_xseg(Sid::of(from, slot).get(), word)
            .map_err(AttachRefusal::Xseg)?;
    }
    let _ = link.landing.set(landing);
    tracing::info!(
        "[spyre-tp] rank {}: landing slots pointed at the receive window, landing 0x{landing:x}",
        link.me.get()
    );
    Ok(())
}

/// The ranks of a world placed their receive windows at different device addresses: a send names
/// its own window's address for its peers', so this world would send where its peers do not land.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsApart {
    pub landings: Vec<Option<u64>>,
}

impl fmt::Display for WindowsApart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the ranks' receive windows land at {:x?} — every rank of a world must place its window \
             at one address, which each send names for its peers'",
            self.landings
        )
    }
}

impl std::error::Error for WindowsApart {}

/// ⭐ EVERY RANK'S WINDOW AT ONE ADDRESS — checked once every card is pointed, before a step.
///
/// # Errors
/// [`WindowsApart`], naming every rank's landing.
pub fn refuse_if_windows_apart<T: ktir_superdsc::collective::Tp>(
    cards: &PerRank<T, PfRuntime<'_, T>>,
) -> Result<u64, WindowsApart> {
    let landings: Vec<Option<u64>> = cards
        .values()
        .map(|c| c.link().and_then(PeerLink::landing))
        .collect();
    match landings.first().copied().flatten() {
        Some(l) if landings.iter().all(|x| *x == Some(l)) => Ok(l),
        _ => Err(WindowsApart { landings }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(region: u64, offset: u64, size: u64, domain: u32) -> Chunk {
        Chunk::new(
            LogicalAddress::new(RegionId(region), ByteOffset(offset)),
            ByteSize(size),
            DomainId(domain),
        )
    }

    fn walk(addr: &DevAddr, step: u64) -> Vec<(u64, u64, u64, u32)> {
        addr.windows(NonZeroU64::new(step).expect("a nonzero step"))
            .map(|w| {
                assert!(w.addr().is_single_chunk(), "a window is one chunk");
                let c = w.addr().chunk0().expect("a window has a chunk");
                (c.region.0, c.offset.0, c.size.0, c.domain.0)
            })
            .collect()
    }

    /// ⭐ THE ZERO-FILL WALK OVER AN INTERLEAVED REGION (#672). `zero_seg` fills exactly these
    /// windows on the card, so this is the address half of zeroing a multi-chunk KV pool — the
    /// half a card is not needed for. Each chunk is cut at the step in its OWN
    /// region/offset/domain, a short tail stays short, a zero-length chunk sends nothing, and
    /// the bytes sum to the region's size.
    #[test]
    fn windows_cover_each_chunk_of_an_interleaved_region_once() {
        let addr = DevAddr(Arc::new(CompositeAddress::from_chunks(vec![
            chunk(7, 4096, 20, 0),
            chunk(9, 0, 8, 1),
            chunk(3, 64, 0, 1),
            chunk(7, 1 << 20, 13, 0),
        ])));
        assert!(!addr.is_single_chunk());
        let got = walk(&addr, 8);
        assert_eq!(
            got,
            vec![
                (7, 4096, 8, 0),
                (7, 4104, 8, 0),
                (7, 4112, 4, 0),
                (9, 0, 8, 1),
                (7, 1 << 20, 8, 0),
                (7, (1 << 20) + 8, 5, 0),
            ]
        );
        assert_eq!(
            got.iter().map(|w| w.2).sum::<u64>(),
            addr.total_size().as_u64()
        );
    }

    /// ⭐ THE CHUNK-A-TIME WALK NEEDS NO STEP MINTED AT ITS DOOR — `chunk_windows` is `windows`
    /// at the region's own total (each chunk exactly once, whole), so the preamble's merged-flit
    /// H2D walk reads the region's shape from the region itself and the "a region holds at least
    /// its 128 B placeholder" law stays where it lives (`SegmentHold::alloc_bytes`), never
    /// re-derived as a runtime `NonZeroU64` mint.
    #[test]
    fn chunk_windows_are_windows_at_the_regions_own_total() {
        let addr = DevAddr(Arc::new(CompositeAddress::from_chunks(vec![
            chunk(7, 4096, 20, 0),
            chunk(9, 0, 8, 1),
            chunk(3, 64, 0, 1),
            chunk(7, 1 << 20, 13, 0),
        ])));
        let got: Vec<(u64, u64, u64, u32)> = addr
            .chunk_windows()
            .map(|w| {
                assert!(w.addr().is_single_chunk(), "a window is one chunk");
                let c = w.addr().chunk0().expect("a window has a chunk");
                (c.region.0, c.offset.0, c.size.0, c.domain.0)
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (7, 4096, 20, 0),
                (9, 0, 8, 1),
                (3, 64, 0, 1),
                (7, 1 << 20, 13, 0)
            ]
        );
        // The walk never names bytes the region does not own: it sums to the total.
        assert_eq!(
            got.iter().map(|w| w.2).sum::<u64>(),
            addr.total_size().as_u64()
        );
    }

    /// The Bind shape — the only one `alloc` makes today — walks exactly as `zero_seg`'s old
    /// `window(off, min(step, total - off))` loop did, so the change moves no transfer on the card.
    #[test]
    fn windows_of_a_single_chunk_region_match_the_offset_loop() {
        let addr = DevAddr(Arc::new(CompositeAddress::from_chunk(chunk(5, 256, 17, 0))));
        let mut old = Vec::new();
        let mut off = 0;
        while off < 17 {
            let sz = 8.min(17 - off);
            let c = addr
                .window(ByteOffset(off), ByteSize(sz))
                .and_then(|w| w.chunk0())
                .expect("window builds a value");
            old.push((c.region.0, c.offset.0, c.size.0, c.domain.0));
            off += sz;
        }
        assert_eq!(walk(&addr, 8), old);
        assert_eq!(old.len(), 3);
    }

    /// ⭐ THE PRE-MAPPED DOOR'S REFUSALS ARE CARDLESS — the two facts of
    /// [`H2dPin::send_window`]'s pairing, stated in [`premapped_pairing`] apart
    /// from the door so they are checkable without a runtime: a window that
    /// spans chunks, and a slice that is not the window's extent, are both
    /// refused BY NAME before any stream is touched. The paired case — one
    /// chunk, slice == extent — is the walk `Executor::prepare` feeds the door,
    /// covered by the window-walk tests above.
    #[test]
    fn premapped_pairing_refuses_a_multi_chunk_window_and_a_mislength_slice() {
        let multi = DevAddr(Arc::new(CompositeAddress::from_chunks(vec![
            chunk(7, 4096, 20, 0),
            chunk(9, 0, 8, 1),
        ])));
        let bytes = vec![0u8; 28];
        match premapped_pairing(&bytes, &multi) {
            Err(PremappedRefusal::NotOneChunk { chunks }) => assert_eq!(chunks, 2),
            other => panic!("a 2-chunk window is refused by name, got {other:?}"),
        }

        let one = DevAddr(Arc::new(CompositeAddress::from_chunk(chunk(5, 256, 17, 0))));
        match premapped_pairing(&bytes, &one) {
            Err(PremappedRefusal::LengthMismatch { len, window }) => {
                assert_eq!((len, window), (28, 17));
            }
            other => panic!("a 28 B slice into a 17 B window is refused by name, got {other:?}"),
        }

        let one28 = DevAddr(Arc::new(CompositeAddress::from_chunk(chunk(5, 256, 28, 0))));
        assert!(premapped_pairing(&bytes, &one28).is_ok());
    }

    /// The refusal that needs a live stream to fire — a byte range outside the
    /// pinned shadow — still NAMES its facts when it does: the numbers an
    /// overrunning walk would have to be diagnosed from are in the refusal's own
    /// text. The refusal itself is constructed by the card
    /// ([`H2dPin::send_window`]); its words are a fact about the type, checkable
    /// cardlessly.
    #[test]
    fn premapped_refusal_names_an_outside_range() {
        let outside = PremappedRefusal::RangeOutsideShadow {
            start: 64,
            end: 128,
            shadow: 96,
        };
        let text = outside.to_string();
        assert!(text.contains("64..128"), "names the range: {text}");
        assert!(text.contains("96"), "names the shadow's extent: {text}");
    }
}
