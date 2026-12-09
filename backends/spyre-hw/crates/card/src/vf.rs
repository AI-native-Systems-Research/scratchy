//! 4b — THE VF ROLE: one open VF serving scratchy's [`CardSurface`].
//!
//! The laws this module keeps are the design's (STEP4B-DESIGN), each consumed from its ONE
//! home, never restated here:
//!
//! - **B7** — the step image is ROWS ([`CardStream::submit_step_image`]'s trait law): the PF
//!   concatenates and rings one doorbell; THIS role's images are sealed per-record wire
//!   (`VfCanvas`) whose records are PLAIN VALUES — stamped with their tags at ring-write
//!   time, never sealed into the image — so they concatenate as the trait's arm states:
//!   the rows ride as ONE canvas batch, ONE group, the fence and the landing on its one
//!   submission. The trait states the door; this module states only the VF's reading of
//!   it.
//! - **B8** — the alloc door carries the VA segment slot ([`crate::plan::AllocSlot`]): the
//!   PF's `FlexAllocator` ignores it; THIS role's [`VfPool`] places each plan entry by its
//!   slot and its cover into the segment's LADDER of regions ([`open_regions`]'s packing),
//!   region id = the firmware's own allocation index. Several regions share a VA segment
//!   (the KV segment's pool spans one per 2^27 flits); each compute op binds its tensors'
//!   region ids per op, so a segment's translation switches by the chunk it reads, never
//!   one assumed region.
//! - **B9** — the plan is the one enumeration ([`crate::plan`]): [`open_regions`] sizes the
//!   regions from its entries and hands the pool each entry's placement, prepare allocates
//!   from the same sequence, so the pool can never disagree with the open about what a
//!   region holds.
//!
//! - **B10** — the VF transport is the comms shape over the firmware's own sync plane
//!   (STEP6-DESIGN): a collective's send is a D2H into the PEER rank's slice of ONE shared
//!   host window (mapped into every VF's own IOMMU container at link) followed by the
//!   COUNTER LEGS — a `MEMORY_FILL` writing this rank's device cell row for the message
//!   (its pattern the send's issue ordinal, stamped per replay by flex-rs's feeder INTO THE
//!   PACK, keyed by the row) and the counter legs moving every send's cell flit to the
//!   counter flit that message owns in the receiver's slice — the produce TAIL, folded into
//!   the run's LAST data chain as trailing pack sections: the data legs, then the fenced
//!   row fills, then the counter legs, ONE walk in the count law's own order (proven on
//!   silicon: fills execute in a deferred walk; the fill's sync fence orders its writes
//!   before every section behind it, same-pack and across the pack link; a host rewrite of
//!   the fill's pattern word between walks reaches the next walk — the stamp's carrier).
//!   A wait is ONE multi-flit `MultiAiuWait` over the slot's whole every-peer counter range
//!   (the counter replay law — cumulative counts, the issue-count stamp in flex-rs's feeder
//!   owns the expected) followed by the H2Ds that pull each peer's landed slot home. NO
//!   HOST CPU TOUCHES THE WINDOW — the bytes move card-DMA end to end, and the firmware's
//!   own barrier law (a wait holds every later CB) orders the requests against the CBs
//!   around them.
//!
//! What is deliberately NOT here: a quota check. The firmware's own `allocate_region`
//! refusal IS the quota door — a second number restating it here would be a second law.
//!
//! ⛔ THE PIN RIDES THE STREAM IT WAS MINTED ON ([`VfPremapped`]): the PF's cross-stream
//! ordering law, consumed by construction — the guard holds the `&VfStream` its
//! [`CardSurface::pin_h2d`] was called with, so a pinned send cannot land on any other
//! stream's FIFO.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use flex_rs::address::{CompositeAddress, RegionId};
use flex_rs::compute::ComputeParams;
use flex_rs::control_block_wire::Flits;
use flex_rs::dma::{
    DmaDirection, DmaParams, DmaPipelineShape, DmaShaping, HostVirtualAddress, IovaAddress,
};
use flex_rs::memory_region::{DomainId, MemoryType};
use flex_rs::numa::CardCpus;
use flex_rs::pinned_host::{HostMapping, PinIova, Pinned, PinnedMut};
use flex_rs::scheduler::vf::{
    AllocGrant, AllocIndex, CHAIN_SLOT, CanvasEntry, CanvasFill, CanvasFills, CounterCells,
    DMA_FILL_SHIFT, DeferredLeg, FlitIova, Goodbye, MessageType, PACK_BYTES, PackCarver,
    ProduceRow, ProduceTail, Segment, VfBackend, VfCanvas, VfCanvasBatch, VfCard, VfH2dPin,
    VfRegions, VirtualAddr, WindowLen, compute_pair, deferred_chains,
};
use flex_rs::scheduler::{COMPUTE_CB_BARRIER, RuntimeScheduler, SchedulerBackend};
use flex_rs::step::StepQueue;
use flex_rs::stream::{
    DeviceId, Iova, RuntimeStream, RuntimeStreamError, RuntimeStreamMode, RuntimeStreamPriority,
    SchedulerError, SchedulerHandle, SignalKind, Vf, VfP2p, WaitFlitsMinusOne,
};
use scratchy_target_spyre::bundle_code::BundleCode;
use scratchy_target_spyre::bundle_code::collective::{PerRank, Rank, RecvWindow, Sid, TpWorld};

use crate::host_thread::CardHost;
use crate::pinned::{HostLead, HostLeadMut, HostPages, PinSource};
use crate::plan::{AllocSlot, DevicePlan, PROGRAM_VA_SEGMENT};
use crate::runtime::{
    AllocError, AttachRefusal, BatchedCb, BatchedCompute, ByteOffset, ByteSize, CardStream,
    CardSurface, Chunk0, ChunkWindow, DevAddr, HwError, ReadSignal, VfRegionRefusal, d2h_on_stream,
    fill_on_stream, h2d_on_stream, premapped_pairing,
};
use crate::superdsc_exec::{RankSeat, SeatRefusal};

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The pool — B8's placement law
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ THE VF'S PLACEMENT GRANULARITY — every chunk the pool cuts is a WHOLE number of flits,
/// the byte cover of the bytes asked. The device's every address and length field is
/// flit-granular (flex-rs's `Flits` law), so a chunk that straddled a flit boundary could not
/// be addressed at all; the cover is the VF's own alignment pad, paralleling the PF
/// allocator's. Stated ONCE, here, with TWO consumers that must agree — [`open_regions`]'s
/// sizing walk and [`VfPool`]'s bump — so a region can never be sized smaller than the sum of
/// the covers its allocations take.
fn cover_flits(bytes: u64) -> u64 {
    bytes.div_ceil(Flits::BYTES)
}

/// One region as the pool holds it: the firmware's allocation index (the region id every
/// chunk placed in it carries), its opened length, and the cursor, in flits.
#[derive(Clone, Copy)]
struct RegionPool {
    index: u8,
    len_flits: u64,
    cursor_flits: u64,
}

/// One plan entry's placement, as the open handed it to the pool: the slot and cover the
/// entry stated (the key the pool matches a walk's alloc by — two entries at one slot
/// with DIFFERENT covers are different placements), and the regions the open's packing
/// assigned that key's occurrences to, in walk order. Occurrences of one key are
/// interchangeable: each pops one region and bumps it by its own cover, so the order the
/// parallel prepares arrive in cannot overfill a region — every region's bumped total is
/// the packing's own sum, whatever order the pops land in.
struct Placement {
    slot: AllocSlot,
    cover: u64,
    regions: std::collections::VecDeque<usize>,
}

/// The pool's whole state, under one lock: the regions (by the open's ordinal) and the
/// placements. One lock because a placement's pop and its region's bump are one fact —
/// the entry's placing.
struct PoolState {
    regions: Vec<RegionPool>,
    placements: Vec<Placement>,
}

/// ⭐ B8's POOL — the segment ladders' runtime half. [`open_regions`] walks the plans
/// once: it packs each segment's entries whole into regions of at most 2^27 flits and
/// hands the pool one [`Placement`] per (slot, cover) the plans name. The alloc door
/// matches the walk's (slot, cover) exactly, pops the placement's next region, and bumps
/// that region's cursor — the region id of every chunk this pool mints is the firmware's
/// own allocation index, so flex-rs's `VfRegions` (the region table `compute_pair`
/// resolves against) finds it by the chunk's region id alone: the table is the law, the
/// pool never restates a placement. Built ONLY by [`open_regions`], from the same plans
/// prepare walks (B9), so a placement's regions and a region's size are the same walk;
/// whatever order the parallel prepares arrive in, every region's bumps sum to what its
/// packing assigned.
pub struct VfPool {
    state: Mutex<PoolState>,
}

impl VfPool {
    fn empty() -> Self {
        Self {
            state: Mutex::new(PoolState {
                regions: Vec::new(),
                placements: Vec::new(),
            }),
        }
    }

    /// The alloc door's body — [`CardSurface::alloc`]'s VF arm. `kind` is ignored BY LAW: a
    /// region's kind is its segment's (the vendor's addressing law), so there is no second
    /// placement fact to read.
    fn alloc(&self, slot: AllocSlot, nbytes: ByteSize) -> Result<DevAddr, HwError> {
        if slot.segment().is_none() {
            return Err(HwError::Alloc(AllocError::VfRegion(
                VfRegionRefusal::Slotless,
            )));
        }
        let flits = cover_flits(nbytes.0);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let unassigned = || {
            HwError::Alloc(AllocError::VfRegion(VfRegionRefusal::Unassigned {
                slot,
                asked: nbytes.0,
            }))
        };
        let placement = state
            .placements
            .iter_mut()
            .find(|p| p.slot == slot && p.cover == flits)
            .ok_or_else(unassigned)?;
        let ordinal = placement.regions.pop_front().ok_or_else(unassigned)?;
        let region = &mut state.regions[ordinal];
        let end = region.cursor_flits + flits;
        if end > region.len_flits {
            return Err(HwError::Alloc(AllocError::VfRegion(
                VfRegionRefusal::Exhausted {
                    slot,
                    cursor: Flits(region.cursor_flits).to_bytes(),
                    asked: Flits(flits).to_bytes(),
                    len: Flits(region.len_flits).to_bytes(),
                },
            )));
        }
        // The chunk names (region id, offset, size) over the placement's region — the exact
        // descriptor shape every `DevAddr` already is, so the executor's windows, shifts and
        // fills run over VF chunks unmodified.
        let chunk = Chunk0 {
            region: RegionId(u64::from(region.index)),
            offset: ByteOffset(Flits(region.cursor_flits).to_bytes()),
            size: ByteSize(Flits(flits).to_bytes()),
            domain: DomainId(0),
        };
        region.cursor_flits = end;
        Ok(DevAddr::from_chunk(chunk))
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The open — B9's one walk
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ OPEN THE VF'S REGIONS FROM THE PLANS — B9's read: the plans' entries, walked once,
/// grouped per VA segment (the slot's own statement, [`AllocSlot::segment`]) and packed
/// WHOLE into a LADDER of regions per segment — one region per run of entries whose
/// covers sum to at most the translation length law's 2^27 flits, in walk order. The
/// packing is stated ONCE, here, and handed to [`VfPool`] as the placements (each entry's
/// (slot, cover) → its region), so the runtime's bump CONSUMES the packing, never
/// re-derives it — whatever order the parallel prepares arrive in, every region's bumps
/// sum to what this walk assigned. The whole packing must fit the activation protocol's
/// index space: an allocation index must be [1..16] (`xlat_activate_message_sbf.hpp`),
/// sixteen live allocations per VF ([`AllocIndex::MAX`]) — a packing past it refuses by
/// name ([`VfRegionRefusal::TooManyRegions`]). The vendor's own VF shape is one region
/// per segment (the traced kernel's regions 0xa..0xf at segments 1..6, its program at
/// 7); the per-op `SetAllocationIndex` switching is what lets a segment's ladder hold
/// more than one, and what one region still cannot be is LONGER than the 2^27-flit
/// window law — the packing never splits an entry past it ([`VfRegionRefusal::TooLarge`]).
/// The plans are the whole budget's statement: ONE session's plan (a lone run,
/// `bundle_run`'s leg) or a LADDER's (the worker's every session, each its own plan,
/// walked here together). Each region comes back SPLIT — its facts into the
/// table (owned outright: the table holds values, borrows nothing, so nothing
/// has to be leaked to keep it alive) and its grant into the returned list, the
/// caller's to hand the runtime, whose `halt` returns both halves to the
/// firmware. The firmware's own `allocate_region` refusal is the quota door;
/// no second number is checked here.
pub fn open_regions(
    card: &mut VfCard,
    plans: &[DevicePlan],
) -> Result<(VfRegions, Vec<AllocGrant>, VfPool), HwError> {
    // ── Walk: every entry of every plan, grouped per VA segment in walk order. The
    //    BTreeMap keeps the segments in segment order, so the same plans always pack the
    //    same regions. Every entry's cover is at least one flit by the plan's own
    //    constructors (`staging_extent`'s `.max(128)`, the placeholder's 128 B, the banks'
    //    extents) — the packing states no zero law of its own. ──
    let mut segments: std::collections::BTreeMap<usize, Vec<(AllocSlot, u64)>> =
        std::collections::BTreeMap::new();
    for plan in plans {
        for entry in plan.entries() {
            let seg = entry
                .slot
                .segment()
                .ok_or(HwError::Alloc(AllocError::VfRegion(
                    VfRegionRefusal::Slotless,
                )))?;
            let cover = cover_flits(entry.reserve);
            if cover > WindowLen::MAX_FLITS {
                return Err(HwError::Alloc(AllocError::VfRegion(
                    VfRegionRefusal::TooLarge {
                        slot: entry.slot,
                        flits: cover,
                    },
                )));
            }
            segments.entry(seg).or_default().push((entry.slot, cover));
        }
    }
    // ── Pack: per segment, whole entries into regions of at most 2^27 flits, in walk
    //    order. `region_lens` is the packing (global ordinal → its segment and length);
    //    `placements` is its runtime half — each (slot, cover)'s occurrences, in walk
    //    order, as the queue of ordinals this walk put them in. An entry that would pass
    //    the window law closes the run so far as its own region and starts the next. ──
    let mut region_lens: Vec<(usize, u64)> = Vec::new();
    let mut placements: Vec<Placement> = Vec::new();
    for (&seg, entries) in segments.iter() {
        let mut cur_len = 0u64;
        for &(slot, cover) in entries {
            if cur_len + cover > WindowLen::MAX_FLITS {
                region_lens.push((seg, cur_len));
                cur_len = 0;
            }
            cur_len += cover;
            let ordinal = region_lens.len();
            match placements
                .iter_mut()
                .find(|p| p.slot == slot && p.cover == cover)
            {
                Some(p) => p.regions.push_back(ordinal),
                None => placements.push(Placement {
                    slot,
                    cover,
                    regions: [ordinal].into(),
                }),
            }
        }
        if cur_len > 0 {
            region_lens.push((seg, cur_len));
        }
    }
    // ── The cap: the activation protocol names indexes [1..16] — a packing past sixteen
    //    regions can never be translated, whatever the firmware would grant. ──
    if region_lens.len() > usize::from(AllocIndex::MAX) {
        return Err(HwError::Alloc(AllocError::VfRegion(
            VfRegionRefusal::TooManyRegions {
                regions: region_lens.len(),
            },
        )));
    }
    // ── Open: one Allocate per region, in ordinal order. Each answer splits as it is
    //    born — the facts into the table (by value), the grant into the caller's list —
    //    so the table owns nothing it borrows and the grants are the caller's to
    //    return. ──
    let mut regions = VfRegions::new();
    let mut metas = Vec::new();
    let mut grants = Vec::new();
    let mut granted_flits = 0u64;
    for &(seg, len_flits) in region_lens.iter() {
        // A packing run is at most the window law by the walk's own push (every cover
        // was refused past it, and a run closes the moment the next entry would pass) —
        // `from_flits` cannot refuse here, and no second law is stated for it.
        let len = WindowLen::from_flits(len_flits)
            .expect("a packing run is at most the translation length law");
        let granted = card.allocate_region(len).map_err(|e| {
            // The refusal names its facts — which region of the packing, how big, how much
            // the firmware had granted before it — because the firmware's own answer (a
            // Retry status past the vendor's retry budget) names none of them.
            HwError::Vf(
                anyhow::Error::new(e)
                    .context(format!(
                        "opening region {} of {} (segment {seg}, {len_flits} flits; \
                         {granted_flits} flits granted before it)",
                        metas.len() + 1,
                        region_lens.len(),
                    ))
                    .into(),
            )
        })?;
        granted_flits += granted.region.length().flits();
        metas.push((
            granted.region.index().get(),
            granted.region.length().flits(),
        ));
        grants.push(granted.grant);
        regions.insert(Segment::new(seg as u8), granted.region);
    }
    let pool = VfPool::empty();
    {
        let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        // `metas` and `grants` were pushed in lockstep — meta `i` names region `i`.
        for (i, &(index, granted)) in metas.iter().enumerate() {
            state.regions.insert(
                i,
                RegionPool {
                    index,
                    len_flits: granted,
                    cursor_flits: 0,
                },
            );
        }
        state.placements = placements;
    }
    Ok((regions, grants, pool))
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The link — the VF transport's one load-time fact
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The named refusal for a render whose window leg's base is not ONE chunk — the law
/// [`DevAddr::window`] states as `None` (its slice is single-chunk), said BY NAME at the
/// render door (never a bare `None` unwrap). The past-the-end law is the pair doors' own
/// span check, routed as its own refusal — this names only the slicing fact.
fn window_leg_not_one_chunk() -> SchedulerError {
    "the window leg's base is not one chunk — a collective's send or landing addresses a \
     multi-chunk allocation"
        .into()
}

/// The wait-width refusal — a wait record over peers in a world whose every-peer count is
/// not a legal multi-AIU wait. Unreachable for every world the bake can state (`MAX_WORLD`
/// 32 keeps the peer count inside the firmware's 32); named here so the width's checked
/// door is loud, never a silently dropped sync leg.
fn wait_width_missing() -> SchedulerError {
    "the world's every-peer count is not a legal multi-AIU wait width".into()
}

/// The named refusal for a send rendered in a world whose link minted no counter cells —
/// a world of one, which has no peers and no send; unreachable for every sharded world
/// (whose links mint cells), said BY NAME at the render door like the wait's width.
fn cells_missing() -> SchedulerError {
    "a send in a world of one has no peers and no counter cell".into()
}

/// The named refusal for a chain rendered in a world whose link minted no
/// pack plane — a world of one, which sends nothing, lands nothing and
/// walks nothing; unreachable for every sharded world (whose links mint
/// planes exactly when they mint cells), said BY NAME at the render door
/// like the cells' own.
fn packs_missing() -> SchedulerError {
    "a chain in a world of one has no packs and no walk".into()
}

/// ⭐ THE SEND RUN — one group's Send items, buffered for the chain flush:
/// the group's every data leg (the device end, host mirror offset and
/// bytes each immediate record carried) plus its every produce fact (the
/// row fills as `(row, bytes)`, and the counter legs as `(cell, counter
/// flit)` pairs — the facts the flush's ONE tail folds into the run's last
/// chain) and the run's one barrier (the first send's — the fence the
/// immediate form's first record carried). The flush (`render_batch`'s own,
/// through [`deferred_chains`]) collapses the data legs into as few
/// deferred chains as their windows state and folds the tail into the LAST
/// one: at `W` peers, `W` data records plus the fill CB plus the counter
/// chain become ONE walk, and the count law keeps its letter in the pack's
/// own order — the data legs, the fenced row fills, the counter legs.
struct SendRun {
    /// The data legs — `(device end, host IOVA, bytes)`, the SAME three
    /// facts a window pair's leg states, in the run's own item order (the
    /// device end rides its plan-owned `Arc` — the leg borrows it, never
    /// clones the address).
    legs: Vec<(Arc<CompositeAddress>, Iova, u64)>,
    /// The rows to fill — `(row, bytes)`, one per row-head send, the run's
    /// item order: the flush's tail folds each into the last chain's pack
    /// behind the data legs, fenced, its pattern the row's issue ordinal
    /// stamped per replay into the pack itself.
    rows: Vec<(VirtualAddr, u64)>,
    /// The counter legs — `(the device cell, the peer's counter flit)`,
    /// ONE per send item, the run's own item order: the flush's tail walks
    /// them all behind the fills (each one flit, the cell's content the
    /// fill's stamped ordinal — the legs read what the fill executed, so
    /// the stamp law is the fill's alone).
    counters: Vec<(VirtualAddr, Iova)>,
    /// The run's barrier — the FIRST buffered send's fence, carried by the
    /// flush's first chain.
    barrier: bool,
}

impl SendRun {
    /// The flush's own guard — a batch with no send renders no chain and
    /// resolves no link (the refusal law's floor).
    fn is_empty(&self) -> bool {
        self.legs.is_empty()
    }
}

/// The named refusal for a counter flit whose host address is not whole flits —
/// unreachable by the counter layout's own law (whole flits off a flit-aligned
/// base, the window's end), said BY NAME at the render door like the others.
fn counter_not_flit_aligned() -> SchedulerError {
    "a counter flit's host address is not whole flits".into()
}

/// The firmware wait's timeout, the vendor's own default
/// (`SPYRE_COMMS_HDMA_VF_WAIT_TIMEOUT`, spyre-comms `env_config.cpp:159` — 2 s): a wait past
/// it answers `MS_RETRY` and the group fails the check law, never a hang.
const VF_WAIT_TIMEOUT_S: u8 = 2;

/// ⭐ ONE VF'S VIEW OF THE WORLD'S WIRE — the transport's one load-time fact, minted only by
/// [`link_peers_vf`]. The world's VFs share ONE host window: every rank's slice is that rank's
/// data mirror (offset-parallel with its weight segment, `[0, window.end())`) followed by its
/// counters — the receiver's count of "that message landed", one flit per (message slot,
/// sending rank) in the PEER-RELATIVE SLOT-MAJOR layout [`Self::counter`] states (the counter
/// replay law, STEP6-DESIGN). Every VF maps the WHOLE window into its OWN IOMMU
/// container, so THIS card names any rank's slice by an IOVA its own DMAs can carry:
/// [`Self::slice`] is rank `r`'s slice as THIS container maps it, and a counter flit is
/// [`Self::counter`] past the slice's data mirror.
///
/// The link carries only the IOVAs its render arms name: the MAPPING they came from is
/// LEAKED for the process at the link (the same law as the window pages it maps — the
/// transport's floor is process-lifetime, and an unmap would pull it), so the link is plain
/// shared state, `Send + Sync` by its fields. The host CPU never touches the window — the
/// bytes move card-DMA end to end (the no-host-staging law), so the pin's synchronization
/// contract is the firmware's own barrier law.
pub struct VfLink<T: ktir_superdsc::collective::Tp> {
    me: Rank<T>,
    window: RecvWindow<T>,
    /// Rank `r`'s slice of the shared window, as THIS card's container maps it.
    slices: Vec<Iova>,
    /// Where the counters start inside every rank's slice — the data mirror's end
    /// (`RecvWindow::end`, flit-aligned by the window's own law).
    counter_base: u64,
    /// The every-peer wait width — `RANKS − 1` flits, the multi-flit wait's count: one wait
    /// watches a slot's whole every-peer range (the counter layout's own law). `None` in a
    /// world of one, which has no peers and no wait — the same fact a wait record's empty
    /// `sids` state. `Some` for every sharded world, legal by the world's own law
    /// (`MAX_WORLD` 32 keeps the peer count at most 31, inside the firmware's 32).
    wait_flits: Option<WaitFlitsMinusOne>,
    /// The counter cells — THIS rank's device-side staging for the sync plane's sends
    /// ([`Self::cell`]): one leaked region whose segment the region table left free and
    /// whose whole-region entry every counter leg composes into its table. `None`
    /// exactly in a world of one, which has no peers and no send — the same fact
    /// [`Self::wait_flits`] states for the wait. The fill that writes a cell rides the
    /// COMPUTE queue (proven on silicon: a MEMORY_FILL executes on CMPT and orders
    /// before the DMO beside it), replacing the `MultiAiuSignal` request — the ordinal
    /// travels in the CB image, stamped per replay by the feed.
    cells: Option<CounterCells>,
    /// ⭐ THE PACK PLANE — this rank's deferred-chain packs
    /// ([`PackPlane`]'s own law): the render carves one slot per chain
    /// and the chain's ONE CB walks it. Behind the Arc because the
    /// canvas's fill manifest ([`CanvasFills`], flex-rs's) carries the
    /// plane it carved from — the replay stamp's write door. Present
    /// exactly when [`Self::cells`] is (a world of one sends nothing and
    /// lands nothing — no chain to carry).
    packs: Option<Arc<PackPlane>>,
}

impl<T: ktir_superdsc::collective::Tp> VfLink<T> {
    /// The rank this VF runs as.
    pub fn identity(&self) -> Rank<T> {
        self.me
    }

    /// The window every rank's sends land in — the one `link_peers_vf` linked.
    pub fn window(&self) -> RecvWindow<T> {
        self.window
    }

    /// Rank `r`'s slice of the shared window, as this card's container maps it.
    fn slice(&self, r: u32) -> Iova {
        // `r < T::RANKS == self.slices.len()` by both types' construction.
        self.slices[r as usize]
    }

    /// ⭐ THE PEER-INDEX LAW — `peer`'s index among `of`'s peers (the world minus `of`, in
    /// rank order). The one statement both sides of the counter plane consume: the counter
    /// layout's `rel` (the SENDER's index among the receiver's peers) and the cell layout's
    /// (the RECEIVER's index among the sender's).
    fn peer_index(of: u32, peer: u32) -> u32 {
        if peer < of { peer } else { peer - 1 }
    }

    /// ⭐ THE COUNTER LAYOUT — PEER-RELATIVE SLOT-MAJOR: the counters a rank's slice carries
    /// are one range of `RANKS − 1` flits per slot — EVERY peer's counter for that slot,
    /// consecutive — so ONE multi-flit `MultiAiuWait` (the width [`Self::wait_flits`]
    /// carries) covers a collective's every peer at once. The counter flit `sid` owns in
    /// rank `receiver`'s slice sits at its slot's range plus the sender's index among the
    /// receiver's peers.
    fn counter(&self, sid: u8, receiver: u32) -> u64 {
        let (sender, slot) = Sid::decode::<T>(sid);
        let rel = Self::peer_index(receiver, sender);
        self.counter_range(slot) + u64::from(rel) * Flits::BYTES
    }

    /// Where slot `slot`'s every-peer range starts inside a rank's slice — the wait side of
    /// the counter layout above (the range's first flit is the receiver's first peer's:
    /// `rel` 0).
    fn counter_range(&self, slot: u32) -> u64 {
        self.counter_base + u64::from(slot) * u64::from(T::RANKS - 1) * Flits::BYTES
    }

    /// ⭐ THE CELL ROW — one slot's every cell, consecutive: `RANKS − 1` flits,
    /// the ONE row fill's base and length (the fill's pattern is the row's own
    /// issue count, stamped by the feed keyed by the row's address). The layout
    /// mirrors the counter plane's own law — slot-major, one range per slot —
    /// so the two planes state one geometry.
    fn cell_row_flits(slot: u32) -> u64 {
        u64::from(slot) * u64::from(T::RANKS - 1)
    }

    /// The row's own address — the fill's destination.
    fn cell_row(&self, cells: &CounterCells, slot: u32) -> VirtualAddr {
        VirtualAddr::from_flits(cells.segment, Self::cell_row_flits(slot))
    }

    /// ⭐ THE CELL — the sender's device-side staging for one counter leg: the
    /// row's flit at the receiver's index among THIS rank's peers — the flit
    /// THIS rank fills with the send's issue ordinal and the DMO beside it
    /// moves to the receiver's counter flit. Each (slot, peer) send owns its
    /// own cell (its own flit of the one row fill).
    fn cell(&self, cells: &CounterCells, sid: u8, receiver: u32) -> VirtualAddr {
        let (_, slot) = Sid::decode::<T>(sid);
        let rel = Self::peer_index(self.me.get(), receiver);
        VirtualAddr::from_flits(cells.segment, Self::cell_row_flits(slot) + u64::from(rel))
    }
}

/// ⭐ LINK A SHARDED WORLD'S VFs — [`CardSurface::link_peers`]'s VF arm, the law this role
/// keeps where the PF's installs BAT entries and XSEG words: mint the ONE shared host window
/// (every rank's data mirror and counters, zeroed), map it into EVERY VF's own IOMMU
/// container, check the sync plane's two MultiAiu messages are in every firmware's Hello set,
/// and hand every runtime its [`VfLink`] — the one view its render arms name the world's wire
/// by. One process, every VF; linking again as the same ranks for the same window keeps the
/// links it has.
///
/// The window is LEAKED for the process (like the cards and regions it sits beside): the link
/// is the process's one transport fact, and the host CPU never touches the window after this
/// returns — the devices own its bytes from here.
///
/// # Errors
/// [`AttachRefusal::VfLink`] (a missing Hello-set message, a window that will not map) or
/// [`AttachRefusal::AlreadyLinked`] (a VF linked before, as another rank or another window) —
/// each by name.
fn link_peers_vf<T: ktir_superdsc::collective::Tp>(
    cards: &PerRank<T, VfRuntime<'_, T>>,
    window: RecvWindow<T>,
) -> Result<(), AttachRefusal<T>> {
    // Idempotent per rank: a runtime already linked as this rank for this window keeps it.
    for (me, c) in cards.iter() {
        if let Some(link) = c.link.get() {
            if (link.identity(), link.window()) == (me, window) {
                continue;
            }
            return Err(AttachRefusal::AlreadyLinked {
                card: format!("VF of rank {}", me.get()),
                linked: (link.identity(), link.window()),
                asked: (me, window),
            });
        }
    }
    // The sync plane's two messages, checked on every card before anything maps — the direct
    // P2P door's own check (flex-rs `render_p2p`), stated here so a link over a firmware that
    // cannot answer either refuses at link, never at first send.
    for (me, c) in cards.iter() {
        for ty in [MessageType::MultiAiuSignal, MessageType::MultiAiuWait] {
            if !c.scheduler.backend().is_message_type_supported(ty) {
                return Err(AttachRefusal::VfLink(format!(
                    "the firmware of rank {}'s VF does not answer the MultiAiu message the sync \
                     plane needs ({ty:?})",
                    me.get()
                )));
            }
        }
    }
    // ⭐ THE ONE SHARED WINDOW. Per rank: the data mirror (offset-parallel with the weight
    // segment, up to the window's end — flit-aligned by `RecvWindow`'s own law) then the
    // counters — one every-peer range of `RANKS − 1` flits per slot (the layout
    // [`VfLink::counter`] states), `SLOTS_PER_RANK` ranges. Every range is whole flits, so
    // every counter is flit-aligned inside a slice whose base is flit-aligned by construction
    // (the mirror's end).
    let counters = u64::from(T::SLOTS_PER_RANK) * u64::from(T::RANKS - 1) * Flits::BYTES;
    let per_rank = window.end() + counters;
    let bytes = per_rank * u64::from(T::RANKS);
    let shared: &'static [u8] = leak_zeroed_flit_aligned(bytes);
    // The counter cells: one device region per rank, `SLOTS_PER_RANK` ranges of `RANKS − 1`
    // flits (the cell layout [`VfLink::cell`] states — the counter plane's own geometry,
    // device-side). A world of one mints none: it has no peers, no sends, no counters —
    // the same fact its `wait_flits` states.
    let cells_flits = u64::from(T::SLOTS_PER_RANK) * u64::from(T::RANKS - 1);
    // Every rank maps the WHOLE window into its own container; its view of rank `r`'s slice is
    // its mapping's IOVA offset to the slice — the typed arithmetic, never a second layout.
    let views: Vec<VfLink<T>> = cards
        .iter()
        .map(|(me, c)| {
            let map = c
                .scheduler
                .backend()
                .map_shared_window(shared)
                .map_err(|e| {
                    AttachRefusal::VfLink(format!(
                        "mapping the shared window into rank {}'s VF container: {e}",
                        me.get()
                    ))
                })?;
            let base = map.iova();
            // The transport's floor is process-lifetime: the mapping is forgotten here, never
            // unmapped, exactly as the window pages it maps were leaked above — the link
            // keeps only the IOVAs ([`VfLink`]'s own law).
            std::mem::forget(map);
            let cells = if T::RANKS == 1 {
                None
            } else {
                Some(
                    c.scheduler
                        .backend()
                        // THE CELLS' SEGMENT — the program's, the one segment no window leg
                        // names by the vendor's own segment law (tensor `i` at segment `i`,
                        // the program at 7; a send's or landing's device end is a tensor
                        // allocation, never a program): the counter legs' tables compose the
                        // cell entry with the operand legs', so the cells must ride a segment
                        // the plan's windows never name. A real plan places regions in all
                        // eight segments — there is no free one to hunt for.
                        .allocate_counter_cells(Segment::new(PROGRAM_VA_SEGMENT as u8), cells_flits)
                        .map_err(|e| {
                            AttachRefusal::VfLink(format!(
                                "allocating rank {}'s counter cells: {e}",
                                me.get()
                            ))
                        })?,
                )
            };
            let slices = (0..T::RANKS)
                .map(|r| base.offset(u64::from(r) * per_rank))
                .collect();
            // ⭐ THE PACK PLANE — this rank's deferred chains' packs: the
            // window's own floor pattern over a WRITABLE slice (packs are
            // control bytes the render composes once — the plane's own
            // law), mapped into THIS rank's container only (only this
            // rank's engine fetches its packs), leaked with its mapping
            // for the process. A world of one mints none: it sends
            // nothing, lands nothing, walks nothing.
            let packs = if T::RANKS == 1 {
                None
            } else {
                let slice = leak_zeroed_flit_aligned_mut(PACK_PLANE_BYTES);
                let map = c.scheduler.backend().map_pack_plane(slice).map_err(|e| {
                    AttachRefusal::VfLink(format!(
                        "mapping rank {}'s pack plane into its VF container: {e}",
                        me.get()
                    ))
                })?;
                // The flit-grid check AT THE MINT — the checked-constructor
                // rung: a plane whose mapping lands off the grid never
                // exists, so no carve ever re-checks an alignment (the
                // slot IOVAs are the typed `offset_flits` arithmetic).
                let base = FlitIova::of(map.iova()).ok_or_else(|| {
                    AttachRefusal::VfLink(format!(
                        "rank {}'s pack plane maps off a flit boundary: {:#x}",
                        me.get(),
                        map.iova().get()
                    ))
                })?;
                let plane = PackPlane::new(slice, base);
                std::mem::forget(map);
                Some(Arc::new(plane))
            };
            Ok(VfLink {
                me,
                window,
                slices,
                counter_base: window.end(),
                wait_flits: WaitFlitsMinusOne::of_flits_checked((T::RANKS - 1) as u8),
                cells,
                packs,
            })
        })
        .collect::<Result<_, AttachRefusal<T>>>()?;
    // Set only here, after every rank mapped: a half-linked world serves nothing, and the
    // locks above saw none.
    for (view, (_, c)) in views.into_iter().zip(cards.iter()) {
        let _ = c.link.set(view);
    }
    tracing::info!(
        "[spyre-vf] {} VF(s) linked on one shared window: {bytes} B (data mirror {}, \
         counters {}), counter base past the window at {}",
        T::RANKS,
        window.end(),
        counters,
        window.end()
    );
    Ok(())
}

/// The shared window as a LEAKED, FLIT-ALIGNED, ZEROED slice — the transport's floor, minted
/// once per process. The alignment is the wire's own law: every host address a window leg or
/// a counter names is `FlitIova`-checked (128 B), and the slice's base carries that law for
/// every offset taken from it.
///
/// # Safety
/// The `Vec` is forgotten, never dropped — its pages stay the process's, so the returned slice
/// stays valid, zeroed host memory for the process's life. The slice lies inside the
/// allocation by construction (the aligned base is at most `FLIT - 1` past the start, and the
/// slack is added to the length), and the host CPU never writes it after the link mints it:
/// the devices own its bytes (the no-host-staging law).
fn leak_zeroed_flit_aligned(bytes: u64) -> &'static [u8] {
    let slack = (Flits::BYTES - 1) as usize;
    let raw = vec![0u8; bytes as usize + slack];
    let base = raw.as_ptr() as usize;
    // Round UP to the next flit boundary: a `Vec<u8>`'s alignment is 1, so the base can sit
    // mid-flit; `base + slack` with the low bits MASKED OFF lands on the next boundary, at
    // most `slack` past the start (inside the allocation by the slack added above). The
    // mapping CARRIES this base's offset within its page into every IOVA it hands back
    // (`MappedPages::iova` = the page-aligned range base plus the caller pointer's page
    // offset), so a base that is not flit-aligned would poison every address the link
    // mints — measured on the card: the first window leg refused at IOVA `…307f`.
    let aligned = (base + slack) & !slack;
    debug_assert_eq!(
        aligned % Flits::BYTES as usize,
        0,
        "the round-up lands on the boundary"
    );
    // SAFETY: see the doc above — inside the forgotten allocation, `bytes` long, zeroed.
    let slice = unsafe { std::slice::from_raw_parts(aligned as *const u8, bytes as usize) };
    std::mem::forget(raw);
    slice
}

/// The pack plane as a LEAKED, FLIT-ALIGNED, ZEROED, WRITABLE slice —
/// [`leak_zeroed_flit_aligned`]'s twin for the plane the RENDER writes
/// (the packs are control bytes, not data bytes: the no-host-staging law
/// keeps its letter — the host composes the walk's descriptors exactly as
/// it composes the CB images themselves, once at render, never per
/// replay).
///
/// # Safety
/// The `Vec` is forgotten, never dropped — the same floor as the window's.
/// The slice is written only by the render (single-threaded bind: one
/// writer at a time by the session's bind law) and read only by the
/// device after that.
fn leak_zeroed_flit_aligned_mut(bytes: u64) -> &'static mut [u8] {
    let slack = (Flits::BYTES - 1) as usize;
    let raw = vec![0u8; bytes as usize + slack];
    let base = raw.as_ptr() as usize;
    // the same round-up as the window's — the mapping carries this base's
    // page offset into every IOVA it hands back
    let aligned = (base + slack) & !slack;
    debug_assert_eq!(
        aligned % Flits::BYTES as usize,
        0,
        "the round-up lands on the boundary"
    );
    // SAFETY: see the doc above — inside the forgotten allocation, `bytes`
    // long, zeroed, writable.
    let slice = unsafe { std::slice::from_raw_parts_mut(aligned as *mut u8, bytes as usize) };
    std::mem::forget(raw);
    slice
}

/// ⭐ THE PACK PLANE — the deferred chains' host storage
/// ([`deferred_chains`]' packs): a leaked, flit-aligned, mapped slice carved
/// per chain at RENDER time by a bump that never rewinds. A rebind's new
/// canvases take fresh packs; the old ones stay — the plane is
/// process-lifetime, exactly the window's own floor law. The RENDER
/// CADENCE is the image cache's own: the production path renders each
/// canvas ONCE, at its step image's derivation (the replay cache, one
/// distinct step body per key — hundreds, orders of magnitude inside the
/// budget); the instrumented walk (Diag on) re-renders per rep, and a walk
/// that outlives the plane is refused BY NAME — the checked door's own
/// rung — never a silent short walk.
struct PackPlane {
    /// The leaked slice's base — the render's write window.
    ptr: *mut u8,
    /// The plane's size in bytes.
    len: usize,
    /// The container's IOVA of the slice's base, flit-aligned by the
    /// link's own checked mint — the chain CBs name their packs here, each
    /// slot `offset_flits` past it.
    base: FlitIova,
    /// The bump, in bytes — every carve is whole packs (a whole number of
    /// flits), so every carved slot is flit-aligned by construction. An
    /// ATOMIC bump: the plane is carved from EVERY thread that renders
    /// (the step-image derivation and the submit path render
    /// concurrently — measured on the card, the tp/2 walk: a `Cell`
    /// cursor tore under the two minters and re-handed a live chain's
    /// slot, the engine walking the overwritten pack past its activated
    /// range, RB status 3 at the first chained group), so the carve is a
    /// linearizable compare-and-swap, never a premise about thread counts.
    cursor: AtomicU64,
}

// SAFETY: the carve hands every thread a DISTINCT slot — the atomic bump
// is linearizable, so no two carves ever name the same bytes — and each
// slot is written exactly once, by its own carver, before any CB that
// names it is submitted (program order on the carving thread). The device
// reads a slot only after that, and the mapping lives for the process.
// The raw pointer never aliases between live carves: exclusivity is the
// bump's own law, not a threading premise. THE STAMP JOINS THE CONTRACT:
// a folded fill's pattern word is the ONE field the plane rewrites after
// render — through [`PackCarver::write_fill_pattern`], ordered by the
// GATE LAW, never by the plane: the feed cannot reach replay N+1's stamp
// before the prior walk's counter legs executed (the peers' SPMD
// lockstep — flex-rs `PackCarver`'s doc), a 4-byte field inside a slot
// the render owns, written between walks, never under one.
unsafe impl Send for PackPlane {}
unsafe impl Sync for PackPlane {}

/// The pack plane's budget — 4 MiB, 32 Ki packs: chains for thousands of
/// binds. A bigger world needs more packs per chain, not a bigger plane
/// law; the exhaustion refusal is the bind's own.
const PACK_PLANE_BYTES: u64 = 4 << 20;

/// A pack IS one whole flit — the plane's own alignment law, at compile
/// time: every carve's slot boundary is a flit boundary, the typed
/// [`FlitIova::offset_flits`] arithmetic below rests on it, and a pack size
/// that ever left the flit grid fails the BUILD here, never the bind.
const _: () = assert!(
    PACK_BYTES as u64 == Flits::BYTES as u64,
    "a pack is one whole flit — the pack plane's slots are flit-aligned by construction"
);

impl PackCarver for PackPlane {
    /// Carve `packs` contiguous packs — the slot as a WRITE window for the
    /// render and the IOVA the chain's CB names. `None` when the plane is
    /// exhausted: the caller's own named refusal (the bind's), never a
    /// silent short walk. The bump is a compare-and-swap loop — every
    /// concurrent carve hands a DISTINCT slot, and a refused carve leaves
    /// the cursor where it was (a later, smaller carve still fits).
    fn carve(&self, packs: usize) -> Option<(&mut [u8], FlitIova)> {
        let need = packs * PACK_BYTES;
        let at = loop {
            let at = self.cursor.load(Ordering::Relaxed);
            let end = at.checked_add(need as u64)?;
            if end > self.len as u64 {
                return None;
            }
            if self
                .cursor
                .compare_exchange_weak(at, end, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break at as usize;
            }
        };
        // a pack is one flit (the const assert above) — the slot's IOVA is
        // the pack count past the typed base, alignment by construction
        let iova = self.base.offset_flits((at / PACK_BYTES) as u64);
        // SAFETY: the bump handed this carver `at..at+need` exclusively —
        // the struct's own safety contract — and the range lies inside the
        // leaked allocation by the bound check above.
        let slot = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(at), need) };
        Some((slot, iova))
    }

    /// The folded fill's stamp door — the pattern word of the section the
    /// manifest placed, written through the plane's own mapping (the same
    /// host bytes the card fetches the pack from). `false` names a chain
    /// this plane does not own: the manifest's fills ARE this plane's
    /// carves, so the false is not a path (the trait's doc names the
    /// failure posture — a stale pattern hangs its wait at the deadline,
    /// the loud door).
    fn write_fill_pattern(&self, chain: FlitIova, section: u16, pattern: u32) -> bool {
        // the chain's first pack, off this plane's base — a chain base is
        // a carve boundary, whole packs off the typed base
        let Some(at) = chain.iova().get().checked_sub(self.base.iova().get()) else {
            return false;
        };
        if at % PACK_BYTES as u64 != 0 {
            return false;
        }
        let at = at as usize
            + (section as usize / CHAIN_SLOT) * PACK_BYTES
            + (section as usize % CHAIN_SLOT) * 16;
        if at + 16 > self.len {
            return false;
        }
        // word1's upper half — the fill's pattern field, the chip's own
        // fill shift — with the low half (the type nibble, the fence bit)
        // kept exactly as the render wrote it
        // SAFETY: bounds-checked above against the leaked slice the plane
        // owns; the write's ordering is the gate law's own (the struct's
        // safety contract above).
        let word = unsafe { core::slice::from_raw_parts_mut(self.ptr.add(at + 8), 8) };
        let w1 = u64::from_le_bytes(word.try_into().unwrap());
        let stamped = (u64::from(pattern) << DMA_FILL_SHIFT)
            | (w1 & !(u64::from(u32::MAX) << DMA_FILL_SHIFT));
        word.copy_from_slice(&stamped.to_le_bytes());
        true
    }
}

impl PackPlane {
    /// The plane over a leaked slice and its flit-aligned container IOVA —
    /// the link's mint, once per rank, the alignment checked AT THE MINT
    /// (the checked-constructor rung: a plane off the flit grid never
    /// exists, so no carve ever re-checks it).
    fn new(bytes: &'static mut [u8], base: FlitIova) -> Self {
        let len = bytes.len();
        Self {
            ptr: bytes.as_mut_ptr(),
            len,
            base,
            cursor: AtomicU64::new(0),
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The stream — the CardStream the VF serves
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF's stream: the role's own `RuntimeStream` (over the `Vf` role's scheduler), the
/// region table its render door resolves against, and the LINK — the transport's one fact,
/// shared with the runtime that minted the stream, so every stream of one card names the same
/// wire. Every submission body is the ONE free fn both roles share (`h2d_on_stream` /
/// `d2h_on_stream` / `fill_on_stream`, or the role's own `launch_*` doors) — no law is
/// restated per role.
pub struct VfStream<'a, T: ktir_superdsc::collective::Tp> {
    stream: Arc<RuntimeStream<'a, Vf>>,
    regions: &'a VfRegions,
    link: Arc<OnceLock<VfLink<T>>>,
}

impl<T: ktir_superdsc::collective::Tp> Clone for VfStream<'_, T> {
    fn clone(&self) -> Self {
        Self {
            stream: Arc::clone(&self.stream),
            regions: self.regions,
            link: Arc::clone(&self.link),
        }
    }
}

impl<'a, T: ktir_superdsc::collective::Tp> CardStream<'a> for VfStream<'a, T> {
    type Rendered = Arc<VfCanvas>;

    fn synchronize(&self) -> Result<(), HwError> {
        self.stream.synchronize().map_err(HwError::Stream)
    }

    fn is_dead(&self) -> bool {
        // The stream is held, never looked up — a gone stream is not a state this type has,
        // so the PF's "gone is dead by definition" arm cannot arise here.
        self.stream.needs_shutdown()
    }

    fn h2d(&self, src: HostLead<'_>, addr: &DevAddr) -> Result<(), HwError> {
        h2d_on_stream(&self.stream, src.bytes(), addr, DmaShaping::default(), None)
    }

    fn d2h(&self, dst: HostLeadMut<'_>, addr: &DevAddr) -> Result<(), HwError> {
        d2h_on_stream(&self.stream, dst.bytes(), addr, DmaShaping::default(), None)
    }

    fn fill_zero(&self, addr: &DevAddr) -> Result<(), HwError> {
        fill_on_stream(&self.stream, addr)
    }

    fn h2d_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<ReadSignal, HwError> {
        // The #32 (E) WAR bit — PF's `h2d_on_compute_signaled` states the law; this is the
        // same shaping through the one shared body. The VF's stream DMAs the host bytes where
        // they lie, so the pin's iova — the PF's pre-mapped shortcut — is not consumed here.
        let signal = ReadSignal::new();
        let src = lend(win.extent());
        let (bytes, _iova) = src.parts();
        h2d_on_stream(
            &self.stream,
            bytes,
            win.addr(),
            DmaShaping {
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                pipeline_barrier: true,
                ..Default::default()
            },
            Some(&signal),
        )?;
        Ok(signal)
    }

    fn h2d_on_compute<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> Pinned<'s>,
    ) -> Result<(), HwError> {
        // The #32 (E) WAR bit and the VF's host-pointer DMA — [`Self::h2d_on_compute_signaled`]'s
        // own law, with no landing of its own.
        let src = lend(win.extent());
        let (bytes, _iova) = src.parts();
        h2d_on_stream(
            &self.stream,
            bytes,
            win.addr(),
            DmaShaping {
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                pipeline_barrier: true,
                ..Default::default()
            },
            None,
        )
    }

    fn d2h_on_compute_signaled<'s>(
        &self,
        win: &ChunkWindow,
        lend: impl FnOnce(usize) -> PinnedMut<'s>,
    ) -> Result<ReadSignal, HwError> {
        // The pin's iova is the PF's pre-mapped shortcut; the VF's stream writes the host
        // bytes where they lie.
        let signal = ReadSignal::new();
        let dst = lend(win.extent());
        let (bytes, _iova) = dst.parts();
        d2h_on_stream(
            &self.stream,
            bytes,
            win.addr(),
            DmaShaping {
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                ..Default::default()
            },
            Some(&signal),
        )?;
        Ok(signal)
    }

    fn submit_batch(
        &self,
        items: &[BatchedCb],
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        // The PF's own split, consumed: an all-compute batch takes the params door (the
        // VF backend's `submit_compute_batch` renders it per submission); anything else is
        // rendered once and submitted as wires.
        if items.iter().all(|i| matches!(i, BatchedCb::Compute(_))) {
            let params: Vec<ComputeParams> = items
                .iter()
                .filter_map(|i| match i {
                    BatchedCb::Compute(l) => Some(l),
                    _ => None,
                })
                .map(BatchedCompute::params)
                .collect();
            return self
                .stream
                .launch_compute_batch(params, pipeline_barrier, land.map(ReadSignal::arm))
                .map_err(HwError::Stream);
        }
        let canvas = self.render_batch(items, 0)?;
        self.stream
            .launch_compute_wires(
                VfCanvasBatch::one(canvas),
                pipeline_barrier,
                land.map(ReadSignal::arm),
            )
            .map_err(HwError::Stream)
    }

    fn render_batch(
        &self,
        items: &[BatchedCb],
        // ⭐ `first_tag` IS MEANINGLESS ON THIS ROLE, by flex-rs's own law: the VF's feeder
        // leases each group's tags at submit, out of the slot partition — a render-time tag
        // would only be overwritten. The door carries the parameter because the trait is the
        // one statement over both roles; this arm ignores it by name, never by silence.
        _first_tag: u32,
    ) -> Result<Self::Rendered, HwError> {
        let mut entries: Vec<CanvasEntry> = Vec::with_capacity(items.len());
        // ⚠️ RB_TIME INSTRUMENT — the canvas's own map, one label per entry
        // in entry order, printed at the canvas's seal under the same
        // `SCRATCHY_SDSC_RB_TIME` knob superdsc_exec's [sdsc-rbkind] reads
        // (through superdsc_exec's one `rb_time()` door — the knob's name is
        // never restated here): the rbkind line's "place" is the index WITHIN the forward's
        // CB list, and the forward's CB list IS this canvas's entry list in
        // order — so this line joins every top-gap/top-exec place to the
        // KIND of CB that carries it (compute, dchain, produce, wait,
        // lchain, consume). Print-only, never a render decision — and the
        // HARVEST is as gated as the print: a knob-off canvas allocates
        // nothing for the map (`Vec::new` stays empty, no label is pushed),
        // so the production path carries no instrument cost at all.
        let canvas_map = crate::superdsc_exec::rb_time();
        let mut kinds: Vec<&'static str> = Vec::new();
        if canvas_map {
            kinds.reserve_exact(items.len());
        }
        // The link, read at the FIRST send or wait — by name, never past a half-rendered
        // canvas, and never BEFORE a collective names the wire: a world of one bakes no
        // window and links no VFs, yet its batches still render (a consume group is not the
        // all-compute fast path in `submit_batch`), so the refusal belongs to the first send
        // or wait a batch carries, never to a batch without one.
        let link = || self.link.get().ok_or(HwError::P2pUnlinked);
        // ⭐ THE SEND RUN — the group's Send items buffer into one run
        // ([`SendRun`]'s own law), flushed by the closure below at the
        // run's END: the first non-Send item, or the items' own end — the
        // entries keep the wire's own order whatever the plan interleaves.
        let mut run = SendRun {
            legs: Vec::new(),
            rows: Vec::new(),
            counters: Vec::new(),
            barrier: false,
        };
        // the run's folded fills, collected across the flushes into the
        // canvas's manifest — the replay stamp's door
        let mut fills: Vec<CanvasFill> = Vec::new();
        // THE FLUSH — the run's legs through [`deferred_chains`]: the data
        // legs become chains (one per window-run, the first carrying the
        // run's barrier — the one decision the immediate form's first
        // record made), and the run's produce facts split over the last
        // TWO records: the rows fold into the LAST chain's pack as its
        // trailing sections, and the counter legs mint as the COUNT's own
        // walk behind that chain — the count law's order made two
        // records' order (a fill's writes are visible to a later CB,
        // never to a same-pack reader: measured on the card, the L4
        // probe's ARM 5; the corrected fold's inter-CB law measured
        // byte-exact, its ARM 6). The fill CBs and the counter chain the
        // old shape paid as extra records still fold away — the fills
        // ride the walk the data already walked, the count its one own.
        // The tail-carrying chain's table is composed with the cells'
        // entry BY THE MINT (flex-rs `mint_chain` — one entry per
        // segment, never merged), and the mint returns each folded fill
        // as its own fact, collected into the canvas's manifest for the
        // replay stamp. The empty run is a no-op that resolves no link —
        // the refusal law's own floor (a batch with no send never names
        // the wire).
        let flush_sends = |entries: &mut Vec<CanvasEntry>,
                           run: &mut SendRun,
                           kinds: &mut Vec<&'static str>,
                           fills: &mut Vec<CanvasFill>|
         -> Result<(), HwError> {
            if run.is_empty() {
                return Ok(());
            }
            let link = link()?;
            let plane = link
                .packs
                .as_deref()
                .ok_or_else(|| HwError::CbRender(packs_missing()))?;
            let cells = link
                .cells
                .ok_or_else(|| HwError::CbRender(cells_missing()))?;
            let legs: Vec<DeferredLeg> = run
                .legs
                .iter()
                .map(|(dev, host, bytes)| DeferredLeg {
                    device: dev.as_ref(),
                    host: *host,
                    bytes: *bytes,
                })
                .collect();
            // ⭐ THE PRODUCE TAIL — the run's rows and counter legs,
            // stated as the tail's own facts (the rows' device
            // addresses and bytes, the legs' flit-aligned counter
            // flits): the rows fold into the last chain's pack and
            // the legs ride the count's own walk, both BY THE MINT. A
            // run with no rows carries no tail: its chains are the
            // plain data walks the landing side rides.
            let rows: Vec<ProduceRow> = run
                .rows
                .iter()
                .map(|&(row, bytes)| ProduceRow { row, bytes })
                .collect();
            // the tail borrows both vectors, so both outlive the `if`:
            // `counters` is initialized exactly on the branch that
            // borrows it (a run with no rows carries no tail, and no
            // counters either — both are the send's own facts)
            let counters;
            let tail = if rows.is_empty() {
                None
            } else {
                counters = run
                    .counters
                    .iter()
                    .map(|(cell, counter)| {
                        Ok((
                            *cell,
                            FlitIova::of(*counter)
                                .ok_or_else(|| HwError::CbRender(counter_not_flit_aligned()))?,
                        ))
                    })
                    .collect::<Result<Vec<(VirtualAddr, FlitIova)>, HwError>>()?;
                Some(ProduceTail {
                    cells,
                    rows: &rows,
                    counters: &counters,
                })
            };
            let (chains, ccount, minted) = deferred_chains(
                self.regions,
                &legs,
                tail.as_ref(),
                plane,
                DmaDirection::DeviceToHost,
                run.barrier,
            )
            .map_err(HwError::Vf)?;
            run.legs.clear();
            run.rows.clear();
            run.counters.clear();
            // the kinds' own law: every chain the flush minted is one
            // entry; the tail-carrying one is the PRODUCE (the fills
            // ride its pack), the count's own walk follows it (the
            // legs ride their own record), the rest are plain data
            // walks
            let last = chains.len() - 1;
            for (i, (slots, cb)) in chains.into_iter().enumerate() {
                entries.push(CanvasEntry::Pair(slots, cb));
                if canvas_map {
                    kinds.push(if tail.is_some() && i == last {
                        "produce"
                    } else {
                        "dchain"
                    });
                }
            }
            if let Some((slots, cb)) = ccount {
                entries.push(CanvasEntry::Pair(slots, cb));
                if canvas_map {
                    kinds.push("ccount");
                }
            }
            fills.extend(minted);
            Ok(())
        };
        for item in items {
            match item {
                // The PF's compute law verbatim: `COMPUTE_CB_BARRIER` for a plain compute
                // (flex-rs's own constant), the barrier PF's `with_ctrl_barrier` adds for a
                // consumer.
                BatchedCb::Compute(l) => {
                    flush_sends(&mut entries, &mut run, &mut kinds, &mut fills)?;
                    let (slots, cb) = compute_pair(self.regions, &l.params(), COMPUTE_CB_BARRIER)
                        .map_err(HwError::Vf)?;
                    entries.push(CanvasEntry::Pair(slots, cb));
                    if canvas_map {
                        kinds.push("compute");
                    }
                }
                BatchedCb::Consume(l) => {
                    flush_sends(&mut entries, &mut run, &mut kinds, &mut fills)?;
                    let (slots, cb) =
                        compute_pair(self.regions, &l.params(), true).map_err(HwError::Vf)?;
                    entries.push(CanvasEntry::Pair(slots, cb));
                    if canvas_map {
                        kinds.push("consume");
                    }
                }
                // ⭐ THE SEND — one item of the run the flush collapses. The
                // DATA LEG is a D2H from this rank's device operand into the
                // PEER's slice of the shared window, at the offset the
                // send's window end names (the layout is card-symmetric:
                // the sender's own block, read in the receiver's mirror) —
                // buffered into [`SendRun`], not rendered: the flush's
                // chains walk every leg of the run in ONE record per
                // window (the measured door: 2.5× the immediate wire's
                // speed, 3× fewer records at `W` peers). The SYNC LEGS are
                // the COUNTER LEGS — the flush's produce TAIL folds them
                // into the last chain's pack behind the data legs: ONE
                // fenced MEMORY_FILL writing THIS rank's whole cell ROW for
                // the collective (every peer's cell consecutive,
                // [`VfLink::cell`]), then the run's counter legs — `(cell,
                // counter flit)`, one per send — moving each message's row
                // flit to the counter flit THIS message owns in the
                // RECEIVER's slice, all in the ONE walk the data already
                // walked (proven on silicon: a fill executes in a deferred
                // walk, its sync fence ordering its writes before every
                // section behind it, same-pack and across the pack link),
                // so the count never runs ahead of the bytes. ONE fill per
                // collective, not one per peer: the row's cells share one
                // pattern and one stamp key, and the fill rides the walk
                // the data legs already paid for. The `MultiAiuSignal`
                // request this replaces cost an R5 round trip per send;
                // the counter legs are sections the DMA pipeline walks.
                BatchedCb::Send(s) => {
                    let link = link()?;
                    let dest = u64::from(s.dest_tid) as u32;
                    let peer = link.slice(dest);
                    let host = peer.offset(s.window.offset);
                    let dev = s
                        .source
                        .base
                        .window(ByteOffset(s.source.offset), ByteSize(s.bytes.get()))
                        .ok_or_else(|| HwError::CbRender(window_leg_not_one_chunk()))?;
                    let cells = link
                        .cells
                        .ok_or_else(|| HwError::CbRender(cells_missing()))?;
                    let cell = link.cell(&cells, s.sid, dest);
                    let counter = peer.offset(link.counter(s.sid, dest));
                    // ⭐ THE ROW — at the message the MINT marks as its slot's row head
                    // (`RdmaSend::row_head`: the exchange's first peer's message for the slot,
                    // every peer's list the same slot enumeration by the even-split law). The
                    // row covers every peer's cell of the slot (consecutive,
                    // [`VfLink::cell`]'s layout law); the flush's tail folds its fill into
                    // the last chain's pack, its pattern the row's own issue ordinal,
                    // stamped per replay by the feed INTO THE PACK, keyed by the row; the
                    // non-head sends' counter legs read the flits it wrote. ONE fill per
                    // (collective, slot) — the count law's own cadence: a wait consumes one
                    // count per collective per slot, so the fill that feeds it is one per
                    // collective per slot too. SLOTS ARE SHARED ACROSS COLLECTIVES by the
                    // sid's own budget law — one sid per sending rank and landing slot,
                    // WHATEVER the collective, so the count of collectives in a forward never
                    // meets the card's sid budget — so a later collective of this canvas
                    // rides the same row and fills it AGAIN: the render reads the head the
                    // mint states and never derives a cadence from slot identity — a table
                    // keyed by slot alone starves every later collective on it (its wait
                    // counts the replay, the row never fills again) and the wait's own
                    // timeout door names it, loudly. The width is the link's every-peer
                    // count — the SAME width the wait's multi-flit compare covers
                    // ([`VfLink::wait_flits`]): one statement of the world's width, consumed
                    // by both planes.
                    let row = s
                        .row_head
                        .then(|| {
                            let width = link
                                .wait_flits
                                .ok_or_else(|| HwError::CbRender(wait_width_missing()))?;
                            let (_, slot) = Sid::decode::<T>(s.sid);
                            Ok((
                                link.cell_row(&cells, slot),
                                u64::from(width.flits()) * Flits::BYTES,
                            ))
                        })
                        .transpose()?;
                    // the run's own record: the leg first, the row and the
                    // counter leg behind it — the flush keeps the wire's
                    // own order at the run's scale
                    run.legs.push((dev.0, host, s.bytes.get()));
                    if let Some(row) = row {
                        run.rows.push(row);
                    }
                    run.counters.push((cell, counter));
                    run.barrier |= s.barrier;
                }
                // ⭐ THE WAIT — ONE MULTI-FLIT SYNC LEG, then the data legs. The record's
                // `sids` are one slot's every peer (the ladder's law at its construction:
                // one wait CB per message slot, over every peer of the exchange), and the
                // counter layout makes that slot's counters ONE consecutive range, so a
                // single `MultiAiuWait` over the range replaces the per-peer waits — at
                // `W` peers, `W − 2` fewer sync messages per collective. The
                // `expected_count` is ZERO AT RENDER because the replay stamp owns it (the
                // counter replay law: cumulative counts, the feeder's issue-count stamp on
                // every replay of this canvas — flex-rs `Feed::write`, keyed by the range
                // the record names). After the wait, the H2Ds that pull the peers' landed
                // slots home: from the same offsets in this rank's mirror into the same
                // window ends the consume's launch reads — the bytes never touch the host
                // CPU.
                BatchedCb::Wait {
                    sids,
                    landings,
                    bytes,
                } => {
                    flush_sends(&mut entries, &mut run, &mut kinds, &mut fills)?;
                    let link = link()?;
                    let me = link.slice(link.identity().get());
                    if let Some(&sid) = sids.first() {
                        // The width is the link's own — the world's every-peer count; a
                        // wait record over peers in a world with no width is named, never
                        // a silently dropped sync leg (unreachable for every legal world:
                        // `MAX_WORLD` 32 keeps the peer count inside the firmware's 32).
                        let flits = link
                            .wait_flits
                            .ok_or_else(|| HwError::CbRender(wait_width_missing()))?;
                        let (_, slot) = Sid::decode::<T>(sid);
                        // The wait is rendered as the record it is — the feeder's HOST
                        // SYNC GATE holds it (flex-rs `Feed::write`, law L8): the gate
                        // polls this range in the shared window and keeps the message
                        // off the ring, submitting it only at the wait's own timeout
                        // door. The `expected_count` is ZERO AT RENDER either way —
                        // the replay stamp owns it (the counter replay law: cumulative
                        // counts, the feeder's issue-count stamp on every replay of
                        // this canvas).
                        entries.push(CanvasEntry::P2p(VfP2p::FirmwareWait {
                            host: me.offset(link.counter_range(slot)),
                            expected_count: 0,
                            kind: SignalKind::Msg,
                            timeout_s: VF_WAIT_TIMEOUT_S,
                            flits_minus_one: flits,
                        }));
                        if canvas_map {
                            kinds.push("wait");
                        }
                    }
                    // ⭐ THE LANDING CHAIN — the wait's every peer's landing
                    // in ONE deferred CB (the send run's own door, the other
                    // direction): each landing its own descriptor — its own
                    // device end, its own host mirror offset, the message's
                    // exact bytes — so the dead spans between the live ones
                    // are ABSENT DESCRIPTORS, never copied bytes (the row
                    // landing's measured law). The landings share one window
                    // (the consume's launch input), so the chain is one
                    // record where the immediate form paid one per peer.
                    if !landings.is_empty() {
                        let plane = link
                            .packs
                            .as_ref()
                            .ok_or_else(|| HwError::CbRender(packs_missing()))?;
                        let mut legs: Vec<(Arc<CompositeAddress>, Iova, u64)> =
                            Vec::with_capacity(landings.len());
                        for landing in landings {
                            let dev = landing
                                .base
                                .window(ByteOffset(landing.offset), ByteSize(bytes.get()))
                                .ok_or_else(|| HwError::CbRender(window_leg_not_one_chunk()))?;
                            legs.push((dev.0, me.offset(landing.offset), bytes.get()));
                        }
                        let legs: Vec<DeferredLeg> = legs
                            .iter()
                            .map(|(dev, host, bytes)| DeferredLeg {
                                device: dev.as_ref(),
                                host: *host,
                                bytes: *bytes,
                            })
                            .collect();
                        // the count's own walk is the tail's alone — the
                        // landing side passes no tail, so the second
                        // return is the type's own `None`, read here by
                        // discarding it
                        let (chains, _, _) = deferred_chains(
                            self.regions,
                            &legs,
                            None,
                            plane.as_ref(),
                            DmaDirection::HostToDevice,
                            false,
                        )
                        .map_err(HwError::Vf)?;
                        for (slots, cb) in chains {
                            entries.push(CanvasEntry::Pair(slots, cb));
                            if canvas_map {
                                kinds.push("lchain");
                            }
                        }
                    }
                }
            }
        }
        // the run's own end — a group whose items end on sends flushes here
        flush_sends(&mut entries, &mut run, &mut kinds, &mut fills)?;
        // the canvas's fill manifest — the folded fills the flushes
        // minted, over the plane that carved them: the replay stamp's
        // door, keyed by the pack each produce record names. A canvas
        // with no fills (no send, or sends with no tail) is the plain
        // door's own shape.
        let canvas = if fills.is_empty() {
            VfCanvas::with_entries(entries).map_err(|e| HwError::Vf(Box::new(e)))?
        } else {
            let plane = link()?
                .packs
                .clone()
                .ok_or_else(|| HwError::CbRender(packs_missing()))?;
            let manifest = CanvasFills::new(plane, fills).map_err(HwError::Vf)?;
            VfCanvas::with_entries_and_fills(entries, Some(Arc::new(manifest)))
                .map_err(|e| HwError::Vf(Box::new(e)))?
        };
        // ⚠️ RB_TIME INSTRUMENT — the map printed at the seal (the same knob
        // as [sdsc-rbkind], read through the same `rb_time()` door;
        // print-only, and the harvest above was as gated). One line per
        // canvas: the entry count and every entry's kind in order — the
        // join key is POSITION (the rbkind "place" indexes this list).
        if canvas_map {
            let mut counts: std::collections::BTreeMap<&str, usize> =
                std::collections::BTreeMap::new();
            for k in &kinds {
                *counts.entry(k).or_default() += 1;
            }
            let summary: Vec<String> = counts.iter().map(|(k, n)| format!("{k}:{n}")).collect();
            eprintln!(
                "[sdsc-canvas] {} entries ({}) {}",
                kinds.len(),
                summary.join(" "),
                kinds.join(",")
            );
        }
        Ok(Arc::new(canvas))
    }

    fn submit_step_image<'r>(
        &self,
        rows: impl Iterator<Item = &'r Self::Rendered>,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let rows: Vec<&Arc<VfCanvas>> = rows.collect();
        // The submit door's own empty-batch refusal, produced here because the VF's canvas
        // cannot be empty by construction (`VfCanvas::new` refuses it) — the same named value
        // `launch_compute_wires` returns for an empty batch, never a second law.
        if rows.is_empty() {
            return Err(HwError::Stream(RuntimeStreamError::EmptyBatch(
                "RuntimeOperationCompute(wires)",
            )));
        }
        // B7's VF reading — the trait's CONCATENATE arm, the premise read from the wire
        // itself: the sealed records are plain values (stamped with their tags at
        // ring-write time, never sealed into the image), so the rows CONCATENATE — ONE
        // canvas batch, ONE group, the step-head fence and the landing together on its
        // one submission, the records' ring order unchanged. The per-row reading (one
        // group per row) starved the feeder's group slots — a decode step's rows against
        // slots sized for two steps' groups — parking every submit on the previous step's
        // retirements, card-slaved; the record order is identical, so the firmware's
        // barrier law sees the same sequence either way.
        let batch = VfCanvasBatch {
            rows: rows.into_iter().cloned().collect(),
        };
        self.stream
            .launch_compute_wires(batch, pipeline_barrier, land.map(ReadSignal::arm))
            .map_err(HwError::Stream)?;
        Ok(())
    }
}

/// The [`crate::runtime::RenderedCanvas`] law for the VF's image — the canvas's own CB count.
impl crate::runtime::RenderedCanvas for Arc<VfCanvas> {
    fn num_cbs(&self) -> usize {
        // Explicitly through the canvas: a bare `self.num_cbs()` would resolve to THIS impl
        // (the `Arc`'s own trait method) and recurse.
        (**self).num_cbs()
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The premapped pin — the cross-stream ordering law
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF's pre-mapped H2D guard: the role's own pin (flex-rs's `VfH2dPin`, mapped through
/// the VF's container by `VfBackend::pin_h2d`) PLUS the stream it was minted on — the PF's
/// cross-stream ordering law consumed by construction: a pinned send rides the FIFO of the
/// stream named at [`CardSurface::pin_h2d`], because the guard holds that stream and
/// [`CardSurface::send_pinned_window`] submits through it.
pub struct VfPremapped<'p, 'a: 'p, T: ktir_superdsc::collective::Tp> {
    pin: VfH2dPin<'a, 'p>,
    stream: &'p VfStream<'a, T>,
}

impl<'p, 'a, T: ktir_superdsc::collective::Tp> VfPremapped<'p, 'a, T> {
    /// Send byte range `range` of the pinned shadow into `window` — PF's
    /// `H2dPin::send_window` recipe over the VF's pin: the pairing refusal
    /// (`premapped_pairing`, the one shared check), the pin's own iova advanced by the
    /// range's start (`Iova::offset`, the typed arithmetic), and the explicit-size DMA from
    /// the minting stream.
    fn send_window(&self, window: &DevAddr, range: Range<usize>) -> Result<(), HwError> {
        let bytes = self
            .pin
            .bytes()
            .get(range.clone())
            .ok_or(HwError::Premapped(
                crate::runtime::PremappedRefusal::RangeOutsideShadow {
                    start: range.start as u64,
                    end: range.end as u64,
                    shadow: self.pin.bytes().len() as u64,
                },
            ))?;
        premapped_pairing(bytes, window).map_err(HwError::Premapped)?;
        let params = DmaParams::with_explicit_size(
            HostVirtualAddress(bytes.as_ptr() as usize),
            ByteSize(bytes.len() as u64),
            DmaDirection::HostToDevice,
            Some(window.0.clone()),
            DmaShaping {
                // `IovaAddress` speaks `usize` (the DMA param's own type); the host is
                // LP64, so the iova's `u64` widens no narrower than it.
                iova: Some(IovaAddress(
                    self.pin.iova().offset(range.start as u64).get() as usize,
                )),
                ..Default::default()
            },
        )
        .expect("device_address is Some, constructed from an owned DevAddr");
        self.stream
            .stream
            .launch_h2d(params, None)
            .map_err(HwError::Stream)
    }
}

impl<T: ktir_superdsc::collective::Tp> Drop for VfPremapped<'_, '_, T> {
    fn drop(&mut self) {
        // ⭐ THE PIN OUTLIVES ITS DMA, ON EVERY EXIT — PF's `H2dPin::drop` law, over this
        // role's own guard: synchronize the minting stream BEFORE the mapping unpins
        // (`VfH2dPin::drop` returns the range through the card's door). Best-effort by the
        // same necessity the PF's is.
        if let Err(e) = self.stream.synchronize() {
            tracing::debug!("VF pre-mapped H2D pin: sync before unpin refused: {e}");
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The runtime — the CardSurface the VF serves
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ THE VF RUNTIME — one open VF as a scratchy card of a world `T`: the `Vf` role's scheduler
/// (its feeder thread rides the caller's `Scope`, ended by the backend's drop), the card's one
/// launch stream and step queue over it, the pool its alloc door bumps, and the LINK — the
/// transport's one fact, an `Arc` every stream this runtime mints shares, set once by
/// [`link_peers_vf`] when the world links. Opened by [`VfRuntime::new`] over regions
/// [`open_regions`] sized from the session's plan, so the runtime serves THAT plan's session —
/// the regions are the budget, a second session's prepare refuses at the pool's own named door.
pub struct VfRuntime<'a, T: ktir_superdsc::collective::Tp> {
    launch: VfStream<'a, T>,
    steps: StepQueue<'a, Vf>,
    pool: VfPool,
    cpus: CardCpus,
    /// ⭐ THE VF'S HOST — the persistent thread a per-rank fan-out runs this rank's share on
    /// when this VF is a peer ([`crate::host_thread`]), the PF's own law for this role: spawned
    /// the first time a fan-out lends it a job, pinned to the VF's NUMA node, stopped by
    /// [`Self::halt`](CardSurface::halt) last.
    host: CardHost,
    key: usize,
    scheduler: Arc<RuntimeScheduler<'a, VfBackend<'a>>>,
    /// The world's link, shared with every stream this runtime mints — ONE lock per card, so
    /// every stream of one card names the same wire.
    link: Arc<OnceLock<VfLink<T>>>,
    /// The grants this card's regions were opened from — the regions'
    /// ownership half, split from their facts at the Allocate so this
    /// runtime can hold it — taken once by `halt`'s closing acts (the
    /// trait's doors are `&self`, so the take rides a lock). `None` after
    /// the first halt — the door runs once.
    grants: Mutex<Option<Vec<AllocGrant>>>,
}

impl<'a, T: ktir_superdsc::collective::Tp> VfRuntime<'a, T> {
    /// The feeder's stop-and-drain — the ONE body behind both of this role's stop doors: the
    /// trait's `reset` (the mid-process leak probe) and `halt` (the serve span's teardown).
    /// Inherent because the trait is implemented once per world `T`, and a call through it
    /// could not name which world's impl it meant — this body names no world fact at all.
    fn stop_feeder(&self) -> Result<(), HwError> {
        self.scheduler.backend().shutdown();
        self.launch
            .stream
            .drain_for_teardown()
            .map_err(HwError::Stream)
    }

    /// The runtime over `card`, this world's rank `rank` — the backend's feeder thread spawned
    /// into `scope` (the `VfBackend::new` contract: the thread rides the caller's scope, the
    /// runtime's drop ends it). The stream values are the PF's own
    /// ([`crate::runtime::Stream::create`]'s): Normal priority, STRICT_ORDERING, untracked.
    /// `grants` are the regions' ownership half — carried for `halt`'s closing acts, the one
    /// door that returns them. The rank names the host thread a fan-out lends this VF's share
    /// to ([`CardHost`]'s own identity law, the PF's card index for this role).
    pub fn new<'scope>(
        rank: u32,
        card: &'a mut VfCard,
        regions: &'a VfRegions,
        grants: Vec<AllocGrant>,
        pool: VfPool,
        cpus: CardCpus,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Self, HwError>
    where
        'a: 'scope,
    {
        let backend = VfBackend::new(card, regions, scope).map_err(HwError::Vf)?;
        // Read before the scheduler consumes the backend — the key is the feeder's own
        // identity, recorded under by the RB telemetry ring.
        let key = backend.telemetry_key();
        let scheduler = RuntimeScheduler::new(backend);
        let handle = scheduler.clone() as Arc<dyn SchedulerHandle<'a, Vf> + 'a>;
        let stream = RuntimeStream::new(
            handle,
            DeviceId(0),
            RuntimeStreamPriority::Normal,
            RuntimeStreamMode::StrictOrdering,
            false,
        );
        let steps = StepQueue::on(&stream);
        // The link is minted EMPTY with the runtime — one lock per card — and set once, by
        // `link_peers_vf`, when the world links. Every stream this runtime mints (the launch
        // stream here, `create_stream`'s load streams) shares this one Arc.
        let link = Arc::new(OnceLock::new());
        let host = CardHost::new(rank, cpus.clone());
        Ok(Self {
            launch: VfStream {
                stream,
                regions,
                link: Arc::clone(&link),
            },
            steps,
            pool,
            cpus,
            host,
            key,
            scheduler,
            link,
            grants: Mutex::new(Some(grants)),
        })
    }
}

impl<'a, T: ktir_superdsc::collective::Tp> CardSurface<'a, T> for VfRuntime<'a, T> {
    type H2dPin<'p>
        = VfPremapped<'p, 'a, T>
    where
        'a: 'p;
    type Role = Vf;
    type Stream = VfStream<'a, T>;

    fn launches(&self) -> &VfStream<'a, T> {
        &self.launch
    }

    fn steps(&self) -> &StepQueue<'a, Vf> {
        &self.steps
    }

    fn cpus(&self) -> &CardCpus {
        &self.cpus
    }

    fn host(&self) -> &CardHost {
        &self.host
    }

    fn telemetry_key(&self) -> usize {
        self.key
    }

    fn reset(&self) -> Result<(), HwError> {
        // The VF's teardown door: the backend's own shutdown (the feeder's stop — bounded
        // drain, then force, the vendor's law), then the launch stream's teardown drain —
        // the door that surfaces a deferred device error exactly once, the same door the
        // PF's own teardown drains through. The body is [`Self::stop_feeder`]'s, the one
        // home both stop doors share.
        self.stop_feeder()
    }

    fn halt(&self) {
        // The serve span's join-law door: the feeder must be stopped BEFORE the span's scope
        // joins it, exactly as the PF's completion threads are. The stop is the SAME body as
        // `reset`'s — there is no separate mid-process probe door on this role — drained
        // with the error logged (the span's teardown is past the point a caller could act on
        // it, the PF's own `shutdown` void-return law).
        if let Err(e) = self.stop_feeder() {
            tracing::debug!("VF teardown drain refused: {e}");
        }
        // ⭐ THE CLOSING ACTS — this door's own, never `reset`'s (a mid-process
        // probe may not close the card): the grants this card's regions were
        // opened from, returned to the firmware, then the card's context
        // reset — the exchange the leaked shell's drop would have run. The
        // process owes the firmware both before it exits; without them the
        // reclaim falls to the firmware's heuristics and the next process's
        // region opens can race it into exhaustion (measured, rapid-fire
        // sessions). Taken once: a second halt finds `None` and is done.
        let taken = self.grants.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(grants) = taken {
            let goodbye = self.scheduler.backend().retire(grants);
            if !matches!(goodbye, Goodbye::ContextResetAcknowledged { .. }) {
                tracing::error!("VF halt: the card's context reset did not answer: {goodbye:?}");
            }
        }
        // The VF's host thread, if it ever ran, stops LAST — the PF's own shutdown law
        // ([`PfRuntime::shutdown`]): a fan-out's lent job has drained with the feeder above,
        // so the stop joins a thread that is already parking.
        self.host.stop();
    }

    fn tensor_capacity(&self) -> Option<u64> {
        // The role states NO capacity number: the firmware answers Allocate with
        // Grant-or-Refused and reports no total, so there is nothing to budget a fraction
        // against — the census that reads `None` funds no optional residency, and the
        // quota door is the refusal itself (never a second number here, the module's own law).
        None
    }

    fn link_peers(
        &self,
        peers: &PerRank<T, Self>,
        window: RecvWindow<T>,
    ) -> Result<(), AttachRefusal<T>> {
        link_peers_vf(peers, window)
    }

    fn point_landing_slots<'c>(
        &self,
        _peers: &PerRank<T, Self>,
        _sess: &mut crate::sdsc_runner::SuperDscSession<'a, 'c, T, Self>,
    ) -> anyhow::Result<()> {
        // ⭐ NOTHING TO POINT, BY THE TRANSPORT'S OWN LAYOUT LAW. The PF points XSEG entries
        // because its peers land by hardware routing and the entries NAME where; THIS
        // transport's landing is the shared window's own layout — rank `r`'s sends land in
        // rank `r`'s slice at the sender's window end, BY CONSTRUCTION of [`VfLink`] — and the
        // PF body's one-address check would restate that layout (every rank's window IS its
        // slice of the ONE window the link minted). A law stated twice is the defect, so this
        // door states the transport's fact: the layout is the landing, no entry names it.
        Ok(())
    }

    fn alloc(
        &self,
        slot: crate::plan::AllocSlot,
        nbytes: ByteSize,
        _kind: MemoryType,
    ) -> Result<DevAddr, HwError> {
        self.pool.alloc(slot, nbytes)
    }

    fn seat(&self, code: &BundleCode<'_, T>) -> Result<RankSeat<T>, SeatRefusal<T>> {
        // The seat law over THIS role's link fact: the world's VfLink, when the world linked
        // (`link_peers_vf`), carries the rank and window `RankSeat::of_parts` agrees with the
        // bundle's bake — the same law the PF states over its PeerLink, over this role's own
        // link type.
        RankSeat::of_parts(code, self.link.get().map(|l| (l.identity(), l.window())))
    }

    fn create_stream(&self) -> Result<VfStream<'a, T>, HwError> {
        // The PF's `Stream::create` values, over this role's scheduler: a second stream of
        // the same card, registered with the same handle — the load stream a session's
        // one-time uploads ride, never the launch stream. It shares the runtime's ONE link
        // Arc, so every stream of this card names the same wire.
        let handle = self.scheduler.clone() as Arc<dyn SchedulerHandle<'a, Vf> + 'a>;
        Ok(VfStream {
            stream: RuntimeStream::new(
                handle,
                DeviceId(0),
                RuntimeStreamPriority::Normal,
                RuntimeStreamMode::StrictOrdering,
                false,
            ),
            regions: self.launch.regions,
            link: Arc::clone(&self.link),
        })
    }

    fn pin_h2d<'p>(
        &self,
        stream: &'p VfStream<'a, T>,
        src: &'p [u8],
    ) -> Result<Self::H2dPin<'p>, HwError>
    where
        'a: 'p,
    {
        let pin = self.scheduler.backend().pin_h2d(src).map_err(HwError::Vf)?;
        Ok(VfPremapped { pin, stream })
    }

    fn send_pinned_window<'p>(
        &self,
        pin: &Self::H2dPin<'p>,
        window: &DevAddr,
        range: Range<usize>,
    ) -> Result<(), HwError>
    where
        'a: 'p,
    {
        pin.send_window(window, range)
    }

    fn pin_source(&self) -> Arc<dyn PinSource<'a> + 'a> {
        Arc::new(VfPinSource(Arc::clone(&self.scheduler)))
    }
}

/// The VF's pin source — the runtime's own scheduler, whose backend holds the card behind its
/// lock: a pin mints through `VfBackend::pin_pages` exactly as the pre-mapped send pins mint
/// through `VfBackend::pin_h2d`, the same container either way.
struct VfPinSource<'a>(Arc<RuntimeScheduler<'a, VfBackend<'a>>>);

impl<'a> PinSource<'a> for VfPinSource<'a> {
    fn pin(&self, buf: &HostPages) -> Result<Box<dyn PinIova + Send + Sync + 'a>, HwError> {
        Ok(Box::new(
            self.0
                .backend()
                .pin_pages(buf.mapped())
                .map_err(HwError::Vf)?,
        ))
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The serve span — the worker's bring-up door
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF bring-up's PLAN-INDEPENDENT product: the world's opened cards (boxed so the values
/// can cross a thread join), one per rank in RANK order, each with its own NUMA node's CPUs.
/// Everything past this point — the regions, the runtimes — is plan-dependent and waits for
/// the loader's ladder facts.
pub struct VfOpened<T: ktir_superdsc::collective::Tp> {
    /// The opened VFs, greeting done, rank `r`'s at rank `r` — the scan's order IS the rank
    /// order (the deployment's `sen_bus_id` names the allocated VFs; the scan walks it).
    /// Leaked at [`finish_on_serve_span`], where the regions that borrow them are built.
    pub cards: PerRank<T, Box<VfCard>>,
    /// Each card's NUMA node's CPUs — the world's shared-work pinning reads them at the join.
    pub cpus: PerRank<T, CardCpus>,
}

/// ⭐ OPEN THE WORLD'S VFs — this role's whole plan-independent bring-up, stated ONCE for both
/// callers that need open VFs ([`run_vf`]'s lone run and the worker's bring-up thread): the
/// scan, the deployment's token, and one open per rank. The world CLAIMS the `N`-VF subset
/// of the scan's enumeration by the world's-card law ([`flex_rs::card_claim::law`]) — fewest
/// switch crossings, ties to the least scan indices, so the scan's order stays the rank order
/// among the chosen; a deployment that enumerates FEWER VFs than the world has ranks is
/// refused by name here, at the open, never downstream. A deployment that enumerates MORE is
/// exactly the claim's case: a world of one runs on the first VF of a four-VF deployment.
///
/// A VF's claimability is the ALLOCATION, not its at-rest state: the scan names this pod's own
/// VFs (the plugin granted them; no other pod can hold them), so the PF claim's at-rest read
/// ([`flex_rs::card_claim::pci::AtRest`]) has no VF counterpart — a dead VF refuses at
/// its own open, by name, and two config rows naming one VF refuse at the second open (the
/// vfio group is held): distinctness is the open's own door, never re-derived here.
pub fn open_world_vfs<const N: usize>() -> anyhow::Result<VfOpened<TpWorld<N>>> {
    use anyhow::Context as _;
    let scan = flex_rs::scheduler::vf::scan_vfs().context("VF scan")?;
    let found = scan.cards();
    let needed = N;
    if found.len() < needed {
        anyhow::bail!(
            "this build's world needs {needed} VF(s); the deployment enumerates {} — the claim \
             takes its fewest-crossings subset, never a world bigger than the allocation",
            found.len()
        );
    }
    // The claim's pair pricing: the SAME topology file the PF claim reads, a pair it does not
    // price (and every pair when the deployment has no file) priced far, never near — the
    // search's own law, consumed from its one home.
    let topo = flex_rs::card_claim::topo::TopoFile::read_deployed_if_present().map_err(|why| {
        anyhow::anyhow!("the device plugin's topology file cannot be read: {why}")
    })?;
    let bdfs: Vec<flex_rs::card_claim::pci::Bdf> = found
        .iter()
        .map(|dev| {
            dev.bdf()
                .to_string_lossy()
                .parse()
                .context("the VF scan named an address that is not a PCI address")
        })
        .collect::<anyhow::Result<_>>()?;
    let chosen = flex_rs::card_claim::law::fewest_crossings::<N>(found.len(), |a, b| {
        topo.as_ref()
            .and_then(|topo| topo.tier(bdfs[a], bdfs[b]))
            .map_or(flex_rs::card_claim::law::UNPRICED_PAIR_TIER, u64::from)
    });
    let token = flex_rs::scheduler::vf::config_vf_token().context("VF token")?;
    let cards = PerRank::try_from_fn(|r| -> anyhow::Result<Box<VfCard>> {
        let dev = &found[chosen[r.get() as usize]];
        let bdf = dev.bdf();
        let card =
            VfCard::open(dev.group(), bdf, token.clone()).with_context(|| format!("VF {bdf:?}"))?;
        Ok(Box::new(card))
    })?;
    let cpus = PerRank::from_fn(|r| {
        // `unwrap` is the claim's own: it chose `N` of the scan's VFs or the open
        // refused — `r` names one of the chosen.
        let bdf = found[chosen[r.get() as usize]].bdf();
        flex_rs::numa::CardCpus::read(&bdf.to_string_lossy()).expect("the claim named this VF")
    });
    Ok(VfOpened { cards, cpus })
}

/// One rank's plan-dependent bring-up facts, as [`finish_on_serve_span`] hands them to the
/// serve span: the leaked card, its leaked region table, its grants, its pool, its CPUs.
pub struct VfPart {
    /// The leaked card this rank's runtime borrows for the process.
    pub card: &'static mut VfCard,
    /// The leaked region table the runtime's render door resolves against.
    pub regions: &'static VfRegions,
    /// The grants the regions were opened from — their ownership half,
    /// carried, never orphaned: the runtime's `halt` returns them to the
    /// firmware and resets the card's context (the process-end door the
    /// leaked shell's own drop would otherwise never run).
    pub grants: Vec<AllocGrant>,
    /// The pool the runtime's alloc door bumps.
    pub pool: VfPool,
    /// The card's NUMA node's CPUs.
    pub cpus: CardCpus,
}

/// ⭐ BUILD THE WORLD'S VF RUNTIMES ON A SERVE SPAN — [`WorldCards::build_on_serve_span`]'s
/// mirror for this role: a dedicated hosting thread runs the ONE `thread::scope`, every
/// rank's runtime is built nested inside it (each feeder thread is spawned ON that scope,
/// exactly as the PF's completion threads are), the built runtimes — whose data borrows only
/// the LEAKED cards and regions, never the scope — return over a channel, and the thread
/// parks until the span handle drops.
pub fn build_on_serve_span<T: ktir_superdsc::collective::Tp>(
    parts: PerRank<T, VfPart>,
) -> crate::runtime::SpanBuild<T, VfRuntime<'static, T>> {
    let (built_tx, built_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let host = std::thread::Builder::new()
        .name("serve-span".to_string())
        .spawn(move || {
            std::thread::scope(|span| {
                let built = (|| -> Result<PerRank<T, VfRuntime<'static, T>>, String> {
                    // The parts walk in rank order (`into_values`'s own law); each rank's
                    // part is consumed by its runtime, whose feeder rides THIS scope.
                    let mut parts = parts.into_values();
                    PerRank::try_from_fn(|r| {
                        let part = parts.next().ok_or_else(|| {
                            format!("rank {} of this build's world has no VF to run on", r.get())
                        })?;
                        VfRuntime::new(
                            r.get(),
                            part.card,
                            part.regions,
                            part.grants,
                            part.pool,
                            part.cpus,
                            span,
                        )
                        .map_err(|e| e.to_string())
                    })
                })();
                // The channel-drop law, the PF span's own: if the worker died before taking
                // this, the send fails and DROPS the runtimes — their feeders see their
                // scheduler references go and exit — and the park below returns at once,
                // because the release sender died with the span handle.
                let _ = built_tx.send(built);
                // Park for the serve span: the feeders run until this scope closes, and it
                // closes only when the span handle is dropped (the `halt` in its Drop stops
                // them first — the join law).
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
    (crate::runtime::ServeSpan::parked(release_tx, host), built)
}

/// ⭐ THE JOIN'S OTHER HALF — finish this role's bring-up from the ladder's device plans:
/// open every rank's regions from its OWN plan's entries' sum (B9's one walk,
/// [`open_regions`], per card), leak each card and its region table for the process,
/// carry each rank's grants to its runtime (whose `halt` returns them), and build
/// every runtime on the ONE serve span over them ([`build_on_serve_span`]). The
/// worker's role door calls this with the per-rank plans its census funded.
///
/// ⭐ THE PLANS ARE PER RANK — a sharded bundle's every consume group belongs to EXACTLY
/// ONE rank (`launches_on`: the consume's `plays_at` IS the session), so the launch lists
/// — and therefore the device plans their walks state — genuinely differ per rank: each
/// rank's regions are packed from ITS plan, never a world-of-one reading of the bundle.
pub fn finish_on_serve_span<T: ktir_superdsc::collective::Tp>(
    opened: VfOpened<T>,
    plans: &PerRank<T, Vec<DevicePlan>>,
) -> Result<crate::runtime::SpanBuild<T, VfRuntime<'static, T>>, String> {
    let VfOpened { cards, cpus } = opened;
    // ⭐ OPENED ONCE, FOR THE PROCESS — the worker's own leak law, mirrored: the sessions land
    // in `Loaded`, which the worker holds for the life of the process, and every runtime
    // borrows its card and regions — `&'static` is the borrow that outlives them all, given
    // once here, the same as the bundles the load leaks.
    let parts = cards.try_map_into(|r, card| -> Result<VfPart, String> {
        let card: &'static mut VfCard = Box::leak(card);
        let (regions, grants, pool) =
            open_regions(card, plans.get(r)).map_err(|e| e.to_string())?;
        let regions: &'static VfRegions = Box::leak(Box::new(regions));
        Ok(VfPart {
            card,
            regions,
            grants,
            pool,
            cpus: cpus.get(r).clone(),
        })
    })?;
    Ok(build_on_serve_span(parts))
}
