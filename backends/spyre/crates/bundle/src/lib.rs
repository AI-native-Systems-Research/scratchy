// SPDX-License-Identifier: Apache-2.0
//! A baked SuperDSC bundle: the artifact the Spyre emitter produces and the Spyre runtime consumes.
//!
//! ## One type family, two lifetimes
//!
//! Every struct here is generic over `'a` and holds [`Cow`], so ONE type serves both ends:
//!
//! * the **emitter** builds `BundleCode<'static>` with `Cow::Owned` from data it is about to drop,
//! * the **macro** emits it as a `const`-constructed `Cow::Borrowed` value inside
//!   `inventory::submit!`, with the device image as `include_bytes!`,
//! * the **runtime** reads that `&'static BundleCode` directly.
//!
//! ⛔ THE SINGLE TYPE IS THE POINT. A separate emit-side and runtime-side struct means a
//! field-for-field conversion between them, and that conversion is where a field goes missing without
//! anything failing. Here a field exists once, so the only way to have it at one end and not the other
//! is not to declare it.
//!
//! ## Identity is a fingerprint
//!
//! [`bundle`] looks a bundle up by its content fingerprint. A rolled body names its prefix, suffix,
//! fold-fused twin and every ladder rung as fingerprints ([`SiblingFp`]), and each of those is another
//! registered [`BundleCode`] — so resolving a sibling is a lookup, and one this binary does not carry
//! is `None` at the call site that asked for it.
//!
//! ## Why this is its own crate
//!
//! Three crates name these types and none of them may depend on another:
//!
//! * `scratchy-subtile`'s SuperDSC lowering BUILDS them — and subtile is the generic scheduling layer
//!   shared with every target, so it must not own Spyre artifacts.
//! * the `#[forward]` macro BAKES them, emitting `inventory::submit!` tokens into each arch crate.
//! * `scratchy-target-spyre` READS them at load, and re-exports this crate as its `bundle_code` so the
//!   emitted tokens have one stable path to name.
//!
//! So the family lives below all three, with no features and no backend deps.

/// The DeepTools `processComputeOnHostCommand` port, run at BUILD time — see [`correction`].
pub mod correction;

/// Tensor parallelism's control-block pipeline as baked data: the world, the rank, the receive
/// window, the sids and the send → wait → consume ring — see [`collective`].
pub mod collective;

/// Re-exported so the `inventory::submit!` the macro emits into each arch crate resolves through the
/// same path as the types it submits — the arch crate need not depend on `inventory` itself.
pub use inventory;

use std::borrow::Cow;

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The two axes of the rung grid
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐⭐⭐⭐⭐ THE BATCH WIDTH A DECODE RUNG WAS BAKED AT — how many requests one launch holds.
///
/// ⛔ NOT A SWEEP EXTENT. [`SweptCols`] is the number of KV COLUMNS one fold pass sweeps. Both are
/// counts, both were bare `u32` in lists that have both been called `decode_rungs`, and the two
/// ladders even share plausible values — so "smallest rung >= live request count" compiled fine
/// against either. A body baked for a 64-column sweep, selected because four requests are live, is a
/// wrong ANSWER and not a fault: the fold covers `active_cap * pages` columns, and a row deeper than
/// that silently attends its prompt and its newest token alone.
///
/// One quantity, one type. There is no `From<u32>`: the only way in is [`Self::new`], at the site that
/// knows which axis it is holding.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct RungSeqs(u32);

impl RungSeqs {
    /// The width, from a site that has just decided this is a WIDTH and not a sweep.
    pub const fn new(seqs: u32) -> RungSeqs {
        RungSeqs(seqs)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// ⭐⭐⭐⭐⭐ THE COLUMNS ONE FOLD PASS SWEEPS in the body a rung actually runs — its `active_cap`.
///
/// The fold covers `swept * pages` columns, NOT `POOL_PAGE_SLOTS * pages`. The emitter bakes bodies at 64,
/// 128 and 256; at 128 with 6 pages the covered window is 768 slots, so a batch whose shared write
/// slot is 1441 leaves the DEEPEST row's tail described by no swept column — a wrong answer with no
/// fault.
///
/// A distinct type from [`RungSeqs`] because they are the two axes of the rung grid and both are
/// counts. Defined HERE, in the leaf, so the baked ladder ([`LadderRung::active_cap`]) can be typed:
/// while the launch path still crossed into C++ this had to be a bare `u32` on the way through, which
/// is the whole reason the two axes were ever interchangeable.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct SweptCols(u32);

impl SweptCols {
    /// The swept extent of the body this rung names — the emitter's `active_cap` for that bundle.
    pub const fn new(cols: u32) -> SweptCols {
        SweptCols(cols)
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    /// Does a fold whose window is this wide cover `positions` of KV?
    ///
    /// The one comparison rung selection makes, named so `swept >= valid_len` cannot be written
    /// operand-swapped on bare integers — and so it cannot be asked of a [`RungSeqs`] at all.
    pub const fn covers(self, positions: u64) -> bool {
        self.0 as u64 >= positions
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  Placements — the memory plan
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The ≤7-packed-segment executor model: one device region per occupied segment —
/// READ from the baked generation's table (`<Baked as DeviceGen>::NUM_SEGMENTS`,
/// senlib's 8 VA segments with the executor packing 7, under its citation).
pub const NUM_SEGMENTS: usize =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::NUM_SEGMENTS;

/// ⛔⛔⛔ THE BYTES ONE SEGMENT MAY HOLD — because "one device region per occupied segment" (above)
/// is not just a mental model, it is an ALLOCATION, and a flex region is capped at 16 GiB
/// (`flex::MAX_REGION_SIZE`; the port is `flex_rs::allocator::MAX_REGION_BYTES`, and
/// `scratchy-target-spyre` const-asserts the two are equal so they cannot drift). A `FlexAllocator`
/// request is served from ONE region and never spans two, so this is a hard ceiling on a segment
/// regardless of how much of the card is free.
///
/// 🛑 MEASURED, and it is why this constant exists rather than being discovered on a card:
/// granite-3.1-8b at **fp16** packs a 17,365,082,112 B (16.17 GiB) weight segment — 40 layers ×
/// 423,641,088 B, plus the 51200-wide tied embedding — which is 177 MiB past this ceiling. The load
/// dies in `prepare` with an OOM whose own numbers look self-contradictory
/// (`requested_bytes=17365082112, free_space_bytes=103048964224`) because the free space is spread
/// across the five regions the request cannot reach. Every byte in that sum is a compile-time
/// constant of the bundle, so the refusal belongs at `cargo build`, naming the segment — see
/// `audit_layout_addresses`. READ from the baked generation's table
/// (`<Baked as DeviceGen>::MAX_SEGMENT_BYTES`, senlib's `XLAT_LEN_MAX_FLITS`
/// = 2^27 flits of 128 B, under its citation); the flex-rs pin this crate
/// already carried stays.
pub const MAX_SEGMENT_BYTES: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::MAX_SEGMENT_BYTES;

/// ⭐ THE HOST PAGE — the smallest page a host maps, and so the grain the card allocates every segment
/// region and weight bank at ([`page_cover`]); a region's host shadow is mapped at the same cover. The
/// ONE statement of the page — every card-side spelling (the card's
/// `staging_extent`, the shared `HostBuf`) covers by it.
pub const HOST_PAGE_BYTES: u64 = 4096;

/// `bytes` rounded up to whole [`HOST_PAGE_BYTES`] — the host page law.
pub const fn page_cover(bytes: u64) -> u64 {
    bytes.div_ceil(HOST_PAGE_BYTES) * HOST_PAGE_BYTES
}

/// ⭐ THE PAGE A RESIDENT WEIGHT REGION'S BASE STAGGERS BY — the generation's own fact
/// (`<Baked as DeviceGen>::WEIGHT_STAGGER_BYTES`): the weights stream fastest from a base that is an
/// odd multiple of it.
pub const WEIGHT_STAGGER_BYTES: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::WEIGHT_STAGGER_BYTES;

/// ⭐ WHERE A RESIDENT WEIGHT TENSOR BEGINS INSIDE ITS WEIGHT REGION — a whole number of
/// [`WEIGHT_STAGGER_BYTES`] page pairs in. The region itself begins on an odd stagger page
/// ([`SegmentHold::weight_window`]), so every weight tensor of every model begins on an odd page.
/// The base alone is not enough: a tensor packed a sub-page or an odd number of pages into the
/// region begins on an even page from an odd base (41% of gemma-4-12b tp/4's weight bytes, #1429
/// 7358847637), and the device streams weights ~1.4% slower from an even page (one matmul, no
/// model, MB1, 7358488056).
pub const WEIGHT_TENSOR_ALIGN_BYTES: u64 = 2 * WEIGHT_STAGGER_BYTES;

/// A weight region's bytes inside its allocation ([`SegmentHold::weight_window`]): `skip` bytes in,
/// `size` long.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WeightWindow {
    pub skip: u64,
    pub size: u64,
}

/// ⭐ THE RESIDENT SEGMENTS — the weights and the KV pool, placed identically in every bundle: the owner session allocates them, and every other session aliases the owner's.
pub const RESIDENT_SEGMENTS: [ktir_superdsc::placement::SegRole; 2] = [
    ktir_superdsc::placement::SegRole::Weight,
    ktir_superdsc::placement::SegRole::Kv,
];

/// ⭐ THE SCRATCH SEGMENT — the intermediates every session of a world runs its forwards out of: the
/// owner's one region at the world's [`ScratchArena`], taken by every other session.
pub const SCRATCH_SEGMENT: ktir_superdsc::placement::SegRole =
    ktir_superdsc::placement::SegRole::Intermediate;

/// ⭐ HOW THE SESSIONS OF A WORLD HOLD ONE SEGMENT — each segment has exactly one of these
/// ([`SEGMENT_SHARE`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SegShare {
    /// Placed identically in every bundle ([`RESIDENT_SEGMENTS`]): the owner allocates it, and
    /// every other session aliases the owner's.
    Resident,
    /// The world's scratch ([`SCRATCH_SEGMENT`]): the owner allocates the world's arena, and every
    /// session's forwards run in it.
    Arena,
    /// The session's own: it allocates the segment itself and no other session writes it. The
    /// only kind of segment a step binds into, and the only kind that holds what no op writes
    /// (the held segment, `ktir_superdsc::placement::HELD_SEGMENT`).
    Own,
}

/// ⭐ EVERY SEGMENT'S ONE SHARE, by index — the resident segments and the arena as named above,
/// and every other segment the session's own. A borrower takes exactly the segments this does not
/// call [`SegShare::Own`] ([`SessionRole::holds`]), and a step binds only into those it does.
pub const SEGMENT_SHARE: [SegShare; NUM_SEGMENTS] = {
    let mut share = [SegShare::Own; NUM_SEGMENTS];
    let mut i = 0;
    while i < RESIDENT_SEGMENTS.len() {
        share[RESIDENT_SEGMENTS[i].segment()] = SegShare::Resident;
        i += 1;
    }
    share[SCRATCH_SEGMENT.segment()] = SegShare::Arena;
    share
};

/// ⭐ HOW A SESSION HOLDS ONE SEGMENT ON THE CARD — its own allocation, or the owner's, aliased.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SegmentHold {
    Allocated,
    Borrowed,
}

impl SegmentHold {
    /// The smallest region a segment is allocated as — an empty segment's, and a borrowed one's: `tensor_allocs` is positional, so every segment has an address, and a borrowed one's is replaced by the owner's region at alias.
    pub const PLACEHOLDER_BYTES: u64 = 128;

    /// ⭐ THE BYTES A SESSION ALLOCATES FOR A SEGMENT of `extent` bytes held this way — its region at
    /// the host page cover ([`page_cover`]) of the extent, or of the placeholder for a borrowed or
    /// empty one — the ONE statement the card's `prepare` allocates by and the bake's residency
    /// charges by. A weight region adds the page [`Self::weight_region_bytes`] states.
    pub const fn alloc_bytes(self, extent: u64) -> u64 {
        page_cover(match self {
            Self::Borrowed => Self::PLACEHOLDER_BYTES,
            Self::Allocated => {
                if extent > Self::PLACEHOLDER_BYTES {
                    extent
                } else {
                    Self::PLACEHOLDER_BYTES
                }
            }
        })
    }

    /// ⭐ THE BYTES A SESSION ALLOCATES FOR A WEIGHT REGION — the weight segment or an extra weight
    /// bank — of `extent` bytes held this way: [`Self::alloc_bytes`], plus, for a region the session
    /// owns, the one [`WEIGHT_STAGGER_BYTES`] its window may skip ([`Self::weight_window`]). The ONE
    /// statement the card's `prepare` allocates a weight region by and the bake's residency charges
    /// one by.
    pub const fn weight_region_bytes(self, extent: u64) -> u64 {
        match self {
            Self::Allocated => self.alloc_bytes(extent) + WEIGHT_STAGGER_BYTES,
            Self::Borrowed => self.alloc_bytes(extent),
        }
    }

    /// ⭐ WHERE A WEIGHT REGION'S BYTES SIT IN ITS ALLOCATION — the region of `extent` bytes held this
    /// way, allocated [`Self::weight_region_bytes`] at device offset `base`. An owned region's
    /// weights begin on an odd [`WEIGHT_STAGGER_BYTES`] page, the first of its allocation's first two
    /// pages that is odd; a borrowed one is its placeholder, the whole allocation.
    pub const fn weight_window(self, extent: u64, base: u64) -> WeightWindow {
        let size = self.alloc_bytes(extent);
        match self {
            Self::Borrowed => WeightWindow { skip: 0, size },
            Self::Allocated => WeightWindow {
                skip: if (base / WEIGHT_STAGGER_BYTES).is_multiple_of(2) {
                    WEIGHT_STAGGER_BYTES
                } else {
                    0
                },
                size,
            },
        }
    }
}

/// ⭐ A SESSION'S ROLE ON THE CARD — the owner allocates the resident segments ([`RESIDENT_SEGMENTS`]: the weights with every extra bank, and the KV pool) and the world's scratch ([`SCRATCH_SEGMENT`]); every other session borrows them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SessionRole {
    Owner,
    Borrower,
}

impl SessionRole {
    /// How a session of this role holds segment `seg`: a borrower borrows every segment the
    /// sessions share ([`SEGMENT_SHARE`]) and allocates its own.
    pub fn holds(self, seg: usize) -> SegmentHold {
        match (self, SEGMENT_SHARE.get(seg)) {
            (Self::Borrower, Some(SegShare::Resident | SegShare::Arena)) => SegmentHold::Borrowed,
            (Self::Borrower | Self::Owner, _) => SegmentHold::Allocated,
        }
    }
}

/// WHAT A LAUNCH'S PROGRAM COMPUTES, and the pointwise kinds it names — re-exported for the same
/// reason as [`PlaceId`]: [`LaunchProgram::program`] carries the kind, so the token emitter
/// (`ktir_tokens`) renders it through THIS crate's path into the generated source, and the macro
/// crate depends on the target crate, never on `ktir-superdsc` directly.
pub use ktir_superdsc::ktir_node::{Elementwise, Program};
/// ⭐ THE OPERAND IDENTITY — declared in the lowering's own scratchy-free leaf and re-exported here,
/// so every `bundle::PlaceId` / `bundle::SynthRole` path in the tree resolves unchanged. See
/// [`ktir_superdsc::place`] for both types and for why a [`SynthRole`] belongs to the lowering that
/// invents the intermediate rather than to the bake that places it.
///
/// ⚠️ THIS CRATE'S HEADER SAYS IT MAY "DEPEND ON NOTHING EITHER END OWNS", AND THIS IS A DEPENDENCY.
/// `ktir-superdsc` is neither end: it is a leaf BELOW all three crates that header names, with no
/// scratchy dependency of its own, and all three still reach these types through this crate.
/// Recorded rather than reworded: the rule stands as written, and this note is the exception it does
/// not name.
pub use ktir_superdsc::place::{HeldRole, OpLocalKind, OpLocalRole, PlaceId, SynthId, SynthRole};
/// The segment budget's verdict on the weight tail, declared beside the producer's layout for the
/// same reason as [`PlaceId`]: both ends read the one type.
pub use ktir_superdsc::placement::{FLIT_BYTES, FlitOffset, KvBank, ScratchArena, WeightTail};

/// One tensor's baked placement inside its segment.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    /// Which tensor this places.
    pub id: PlaceId,
    /// Segment id (`0..NUM_SEGMENTS`).
    pub segment: u32,
    /// ⭐ WHICH **BANK** OF THAT SEGMENT — the second coordinate a weight needs once one segment's
    /// worth of addresses is no longer one device region's worth of bytes.
    ///
    /// A segment is ONE region and a region is [`MAX_SEGMENT_BYTES`], so the weight segment looks
    /// like the ceiling on a model. It is not a ceiling on the *addresses*: the rolled body bakes only
    /// LAYER 0's offsets and reaches layer `v` by advancing the base it is handed
    /// (`off[SEG_WEIGHT] = v·weight_stride`), and `tensor_allocs` is positional PER LAUNCH with no
    /// segment identity in a `DevAddr`. So the weight segment can be a BANK of regions, each holding
    /// a whole number of layers and each addressed as segment 1 by the same descriptors.
    ///
    /// ⛔ A LAUNCH HAS ONE BASE PER SEGMENT, so a launch may only touch ONE bank — which is why this
    /// is a property of the PLACEMENT and the split is at a LAYER boundary. The emitter proves the
    /// one-bank-per-launch-group rule at build time (`bank_weight_segment`); nothing here can.
    ///
    /// 0 for every tensor of every bundle whose weights fit one region — which is every bundle that
    /// worked before banking existed, so their placements are byte-identical.
    pub bank: u32,
    /// Byte offset WITHIN the segment region — and within its BANK, when `bank` is
    /// set: each bank is packed from 0, so this is what the descriptor bakes either way.
    /// A [`FlitOffset`]: on the device's flit grid by the mint that made it.
    pub offset: FlitOffset,
    /// Byte size.
    pub size: u64,
    /// This is the graph result read back each step (`SegRole::Logits`).
    pub is_logits: bool,
}

impl Placement {
    /// ⭐ THE SLOT this placement's bytes land in — the slot space is the segments first, then the
    /// weight segment's extra banks, so staging treats both as one flat list.
    pub const fn boot_slot(&self) -> usize {
        match self.bank {
            0 => self.segment as usize,
            b => NUM_SEGMENTS + b as usize - 1,
        }
    }

    /// ⭐ THE ORDER EVERY CARD'S BOOT STREAM STAGES ITS VALUES IN — slot by slot, offset by offset
    /// in each — so the order the boot's read plan reads the checkpoint in.
    pub const fn boot_order(&self) -> (usize, u64) {
        (self.boot_slot(), self.offset.get())
    }
}

/// A row of a placement-row list: which [`Placement`] an entry of a bundle's [`Places`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceRow(u32);

impl PlaceRow {
    /// The row at index `v`.
    pub const fn new(v: u32) -> Self {
        Self(v)
    }

    /// Its index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// ⭐ A BUNDLE'S PLACEMENTS: a table of [`PlaceRow`]s into a list of distinct [`Placement`]s.
///
/// The rungs of a ladder share most of their placements, so a baked emission states each distinct
/// placement once, in one row list, and each bundle's table names its rows (MEASURED at 4fb7d26b8:
/// granite-2b's tables held 103,714 placements, 33,129 of them distinct). A layout built at run
/// time owns its rows and names them in order ([`From<Vec<Placement>>`]).
#[derive(Clone, Default)]
pub struct Places<'a> {
    rows: Cow<'a, [Placement]>,
    table: Cow<'a, [PlaceRow]>,
}

/// A baked placement table: its rows of one baked row list, proven in range once, by the `static`
/// it initialises — however many bundles name it.
#[derive(Debug)]
pub struct PlaceTable<'a> {
    rows: &'a [Placement],
    table: &'a [PlaceRow],
}

impl<'a> PlaceTable<'a> {
    /// A table over a row list. A `const fn`, so the static it initialises refuses, at build, a
    /// table naming a row the list does not have.
    pub const fn baked(rows: &'a [Placement], table: &'a [PlaceRow]) -> Self {
        let mut i = 0;
        while i < table.len() {
            assert!(
                (table[i].0 as usize) < rows.len(),
                "a placement table names a row past its row list"
            );
            i += 1;
        }
        PlaceTable { rows, table }
    }
}

impl<'a> Places<'a> {
    /// A bundle's placements: a baked table.
    pub const fn baked(table: &'a PlaceTable<'a>) -> Self {
        Places {
            rows: Cow::Borrowed(table.rows),
            table: Cow::Borrowed(table.table),
        }
    }

    /// Every placement, in the table's order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Placement> + Clone + '_ {
        let rows: &[Placement] = &self.rows;
        self.table.iter().map(move |r| &rows[r.0 as usize])
    }

    /// How many placements the table names.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether the table names none.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

impl From<Vec<Placement>> for Places<'_> {
    fn from(rows: Vec<Placement>) -> Self {
        let table = (0..rows.len() as u32).map(PlaceRow).collect();
        Places {
            rows: Cow::Owned(rows),
            table: Cow::Owned(table),
        }
    }
}

/// Two tables are equal when they name equal placements in the same order, however their rows are
/// stored.
impl PartialEq for Places<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl std::fmt::Debug for Places<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// A matmul KERNEL weight's device-tile walk — the PT array reads the device TILE layout
/// (`[out/64, in, 64]`), not the row-major flat bytes, so staging re-tiles through this.
///
/// Derived solely from the emitter's `DeviceTileLayout` witness, which is also what the per-core
/// address is derived from, so the staging walk and the baked address cannot disagree.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelWeight<'a> {
    /// The tensor this describes.
    pub id: PlaceId,
    /// (device extent, host-element stride) per device axis — ONE slice, not an extent list and
    /// a stride list: the two are one fact per axis, and separate slices could disagree in
    /// length. The bake pairs the emitter's descriptor or refuses.
    pub axes: Cow<'a, [(u64, u64)]>,
    /// Elements per stick (64 for fp16).
    pub stick_size: u32,
    /// Bytes per element (2 for fp16, 1 for fp8/int8).
    pub word_length: u32,
}

/// The whole-bundle memory plan.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BundleLayout<'a> {
    /// Bytes occupied per segment. For the weight segment this is BANK 0's bytes — see
    /// [`BundleLayout::weight_bank_bytes`].
    pub segment_bytes: [u64; NUM_SEGMENTS],
    /// ⭐ THE WEIGHT SEGMENT'S EXTRA BANKS, in bank order — bytes of banks `1..N`, so bank `b`'s
    /// extent is `weight_bank_bytes[b - 1]` and bank 0's is `segment_bytes[SEG_WEIGHT]`.
    ///
    /// EMPTY for every bundle whose weights fit one device region, which is what keeps every such
    /// bundle's layout and every runtime path byte-identical: an empty list means "one bank", the
    /// single-region case that existed before banking. See [`Placement::bank`] for why a bank is a
    /// coordinate rather than another segment (there is no free segment slot: 0/3 are
    /// intermediates+activations, 2 is KV, 4 logits, 5+6 intermediate COLORS).
    pub weight_bank_bytes: Cow<'a, [u64]>,
    /// ⭐ THE KV SEGMENT'S EXTRA BANKS, in bank order — bytes of banks `1..N`, one per (class,
    /// iteration) launch block past the first ([`KvBank`]), so bank `b`'s extent is
    /// `kv_bank_bytes[b - 1]` and bank 0's is `segment_bytes[SEG_KV]`. Each layer's pools are
    /// their own device allocation, so the pool holds the model's whole context however its total
    /// compares to a region. Empty for a bundle that places no per-layer pools.
    pub kv_bank_bytes: Cow<'a, [u64]>,
    /// ⭐ WHERE THE NON-PER-LAYER WEIGHT TAIL LIVES — the bake's verdict, not the runtime's inference.
    /// [`WeightTail::Spilled`] is the work list every borrowing session's tail copy reads; see
    /// [`WeightTail`] for why this is a field.
    pub weight_tail: WeightTail,
    /// ⭐ THE SCRATCH REGION OF THE WORLD THIS BUNDLE RUNS IN ([`ScratchArena`]) — what a session
    /// that allocates the scratch segment allocates it at ([`Self::region_extent`]), so every
    /// other session of the world fits inside it.
    pub world_scratch: ScratchArena,
    /// Every placed tensor, in a deterministic order.
    pub places: Places<'a>,
    /// The matmul kernel weights that must be staged tiled.
    pub kernel_weights: Cow<'a, [KernelWeight<'a>]>,
    /// Distinct ScalarMul scale VALUES, in a stable order. Index `i` ↔ the reserved const tid
    /// `scalarmul_scale_tid(i)`, which the worker binds as a `[1,1]` const so the on-device
    /// pointwise `mul` gets its real multiplier (unbound = 0 = wrong output).
    pub scalarmul_scales: Cow<'a, [f32]>,
    /// ⭐ THE SCALARMUL WEIGHT FOLDS — `(weight tensor id, multiplier)`: the compile-time
    /// multipliers that commuted into their matmul's weight and so never became device ops.
    /// The worker multiplies each listed weight's STAGED fp16 bytes by its multiplier at load
    /// (`stage_bound_weights`), which is the whole of the fold's runtime half.
    pub weight_scale_folds: Cow<'a, [(u32, f32)]>,
    /// Bytes between two requests' KV inside one page+layer, or 0 for an unpaged bundle. The
    /// EMITTER's number, travelling to the runtime rather than being re-derived there.
    pub kv_request_stride_bytes: u64,
    /// ⭐ THE RUNG'S OP-LOCAL LX PIN SLOTS, in bytes — the top-down footprint-class slots the
    /// emitter placed below [`LX_PIN_END`]. The HOST's term of the one window budget
    /// (`lx_window_fits`): `chunk_gather_index_table` refuses a chunk whose core-local pins plus
    /// THIS number leave the frontend window, so the host budgets against the same pins the bake
    /// did. The pin PLACEMENTS stay emit-only (they live in the compiled sdsc allocates); this is
    /// the SUM, which is all the budget asks. Every bundle of one rung carries the same number —
    /// the slot map is the rung layout's, shared by prefix, bodies and suffix alike.
    pub lx_op_local_bytes: u64,
    /// ⭐ THE CHUNK FORM'S PROBABILITY-PART LX PINS, in bytes — the `cesub` (and a prompt chunk's
    /// `cexp`) per-core slices the emission pins beside its gathers. The HOST's SECOND core-local
    /// term of the same window budget: the bake's `lx_form` admission summed it beside the gather
    /// pins, and `chunk_gather_index_table` passes it beside [`Self::lx_op_local_bytes`] so the
    /// host refuses exactly what the bake refused. 0 for a bundle whose chunk form mints none.
    pub lx_prob_pin_bytes: u64,
    /// ⭐ THE WHOLE PIN WINDOW, in bytes — core-local pins + op-local slot classes, the exact
    /// budget the bake's own `lx_window_fits` guard proved for this bundle's layout. Stamped from
    /// the placement layout's own two terms (one accessor, no recomputation) so the EMULATOR's
    /// resident fused path can charge the same window per segment: the card holds exactly these
    /// pins for a fused segment's run and nothing else (its intermediates are HBM synth regions),
    /// so the emulator's LX guard and the bake's guard prove one budget. Each of this bundle's
    /// `LaunchProgram`s carries the same number beside its func. `None` when no placement layout
    /// was computed for this bundle — no window was ever proven, and the resident fused path
    /// REFUSES such a program at load rather than charging nothing silently.
    pub lx_pin_window_bytes: Option<u64>,
    /// ⭐ THE GRAPH'S OWN CALLER-FILLED SOURCE COUNT — ids `0..num_sources` are host-filled every
    /// forward, and the runtime's completeness check walks exactly that range. Stamped by the
    /// bake (the same `ir.num_sources` the placement pass packed from) because the count is
    /// GRAPH-LOCAL: the sample mint's eleven seats (the per-row noise and temperature plus the
    /// nine tables) live at `[num_sources, num_sources+11)` of the minted graph, so the minted
    /// wiring's count does not name an unminted rung's sources.
    /// Every session — owner, ladder rung, batch rung — reads the count off the bundle it
    /// actually runs, the `SegRole::Logits` law: a bundle-stated fact survives renumbering
    /// because each bundle states its own.
    pub num_sources: u32,
    /// ⭐ THE SOURCES NO PER-STEP BIND FILLS — prefix-KV caches and load-time constant tables,
    /// the ids the completeness check excuses. The bake derives them from the same nodes the
    /// wiring's `layers`/`load_consts` lists derive from, and asserts each is a real source of
    /// THIS graph (`< num_sources`). The worker chains the spilled weight tail on at load (a
    /// copy decision the layout cannot make for it) and hands the union to the session.
    pub resident_source_tids: Cow<'a, [u32]>,
}

impl<'a> BundleLayout<'a> {
    /// The placement of `id`, if this bundle placed it.
    ///
    /// ⛔ BY IDENTITY, NOT BY A FORMATTED NAME. The reserved ids are `u32` consts
    /// (`IDENTITY_TID`, `ATTN_MASK_TID`, `ksplit_block_tid(0)`), so asking by id keeps the question in
    /// the type the answer is in — no `format!("t{}", CONST)` round trip. This was TWO lookups, one
    /// by name and one by tid, which is what having two spellings of one identity costs.
    pub fn place(&self, id: PlaceId) -> Option<&Placement> {
        self.places.iter().find(|p| p.id == id)
    }

    /// The placement of SubtileIR tensor `tid`, if this bundle placed it.
    pub fn place_of_tid(&self, tid: u32) -> Option<&Placement> {
        self.place(PlaceId::Act(tid))
    }

    /// The graph result's placement (`SegRole::Logits`).
    pub fn logits(&self) -> Option<&Placement> {
        self.places.iter().find(|p| p.is_logits)
    }

    /// ⭐ THE EXTENT SEGMENT `seg`'S REGION IS ALLOCATED AT by a session that allocates it — its
    /// own extent, and for the scratch segment ([`SCRATCH_SEGMENT`]) the world's arena
    /// ([`Self::world_scratch`]; the bake proves it covers the bundle's own scratch). The one
    /// statement the card's `prepare` allocates by and the worker's budget charges by.
    pub fn region_extent(&self, seg: usize) -> u64 {
        if seg == SCRATCH_SEGMENT.segment() {
            self.world_scratch.get()
        } else {
            self.segment_bytes[seg]
        }
    }

    /// How many BANKS the weight segment occupies — always ≥ 1, and exactly 1 for every bundle
    /// whose weights fit one device region. Derived from [`Self::weight_bank_bytes`] so the count
    /// and the extents cannot disagree.
    pub fn weight_banks(&self) -> usize {
        1 + self.weight_bank_bytes.len()
    }

    /// Bank `b`'s extent in bytes: bank 0 is the weight segment's own total, the rest come from
    /// [`Self::weight_bank_bytes`]. `None` for a bank this bundle does not have.
    pub fn weight_bank_extent(&self, b: usize, weight_seg: usize) -> Option<u64> {
        match b.checked_sub(1) {
            None => self.segment_bytes.get(weight_seg).copied(),
            Some(i) => self.weight_bank_bytes.get(i).copied(),
        }
    }

    /// ⭐ THE KV POOL'S BYTES: bank 0 ([`Self::segment_bytes`] at `SegRole::Kv`) plus every extra
    /// bank ([`Self::kv_bank_bytes`]).
    pub fn kv_pool_bytes(&self) -> u64 {
        self.segment_bytes[ktir_superdsc::placement::SegRole::Kv.segment()]
            + self.kv_bank_bytes.iter().sum::<u64>()
    }

    /// ⭐⭐⭐ ONE MODEL PACKS ONE RESIDENT WEIGHT SEGMENT — this SHIPPED layout's packed size for
    /// it, as the runtime's own alias guard reads it: bank 0's bytes ([`Self::segment_bytes`] at
    /// `SegRole::Weight`) plus the extra banks ([`Self::weight_bank_bytes`]).
    ///
    /// The twin of the producer-side `lower_subtile_tape_to_superdsc::weight_seg_record`, which
    /// reads the SAME numbers off the ktir-side plan the bake just built. The bake's parity ledger
    /// compares that one; the model-side expansion tests compare THIS one
    /// back off the `inventory` registry, off the bundles that actually shipped — so the two
    /// readings cannot drift apart, because this crate's one-type-family law is exactly what
    /// forbids a field-for-field conversion between them.
    pub fn weight_seg_record(&self) -> (u64, Vec<u64>) {
        (
            self.segment_bytes[ktir_superdsc::placement::SegRole::Weight.segment()],
            self.weight_bank_bytes.to_vec(),
        )
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The per-op launch index
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// How a launch group relaunches and what its segment bases read: a walk's body, a gathered read, or a
/// collective's consume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvShifts<T: ktir_superdsc::collective::Tp> {
    /// ⭐ This group reads the pool through the GATHER — each page came from the index the host stages
    /// rather than from a segment shift. Two consequences the runtime must know: the group's KV shift
    /// must be ZERO (an absolute entry plus a page base composes two bases and lands inside neither),
    /// and the host must stage the index table for any body carrying such a group. On a non-fold group
    /// it is the split-KV chunk's gather copies, launched once.
    pub gathered: bool,
    /// ⭐ `Some` iff this group is a COLLECTIVE'S CONSUME. Its launch is preceded by this rank's send
    /// of the operand fragment — an F-send control block, device p2p RDMA — and the wait for the
    /// peer's ([`collective::cb_pipeline`]), and it reads the receive window — a weight-segment
    /// placement no per-layer weight shift or bank may move. Always `None` in a world of one.
    pub tp: Option<collective::TpConsume<T>>,
    /// ⭐ A WALK'S BLOCK BODY — this group is the `scf.for` page walk's one body, built at trip 0: the
    /// runtime launches it [`Walk::trips`] times, the activation segment (the step's page table and
    /// mask stack) shifted [`Walk::step_bytes`] further each time, and nothing else. A bake fact — the
    /// rung's walk — so the count and the step never come from the session. `None` for every group
    /// outside a walk.
    pub walk: Option<Walk>,
}

/// How a walk's body group relaunches — see [`KvShifts::walk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    /// The walk's trip count: how many times the body runs.
    pub trips: u32,
    /// The bytes the activation segment advances per trip — one trip's page-table row and mask tile.
    pub step_bytes: u32,
}

impl<T: ktir_superdsc::collective::Tp> KvShifts<T> {
    /// ⭐ THIS IS A WALK'S BODY GROUP — the runtime relaunches it [`Walk::trips`] times. Read off
    /// [`Self::walk`], the one statement: a group is a page fold exactly when it carries a walk.
    pub const fn page_fold(&self) -> bool {
        self.walk.is_some()
    }

    /// ⭐ WHERE THIS LAUNCH'S WEIGHT SLOT RESOLVES — `(byte shift, bank)` from the layer's own
    /// `(layer_shift, layer_bank)`.
    ///
    /// ⛔ A CONSUME IS NEVER SHIFTED OR BANKED. Its weight-segment operand is the receive window, ONE
    /// placement in the base region where the peer's send lands; a rolled body hands layer `v` a
    /// weight base shifted by `v · weight_stride`, and a banked launch resolves the slot through
    /// another region entirely — either one aims the consume at bytes no send ever wrote. Every
    /// other group takes the layer's own pair unchanged.
    pub const fn weight_slot(self, layer_shift: u64, layer_bank: usize) -> (u64, usize) {
        match self.tp {
            None => (layer_shift, layer_bank),
            Some(_) => (0, 0),
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  A launch: the shifts and the program they apply to, as ONE value
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// One program of a launch group: the function, and which PLACED tensor each of its parameters
/// points at.
///
/// ⛔ A PARAMETER IS AN `index` — A START ADDRESS. `ktdp.construct_memory_view`'s first operand is
/// that offset and the memref is its result, so a launch binds an ADDRESS per parameter: the
/// segment's base, plus that launch's shift, plus the placement's offset. Nothing here is a shape
/// or a name.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchProgram<'a> {
    /// The constructed program.
    pub func: ktir_core::ir::IRFunction<'a>,
    /// WHAT THE PROGRAM COMPUTES — the node kind, carried from the minting KtirNode's own
    /// non-optional `program` (the one statement of the fact, paired with the payload at
    /// construction), so a consumer that dispatches on the kind reads a TYPE, never a name.
    /// Pure carry: the hw runtime never reads it — `into_code`'s hw arm serializes no
    /// `programs` — so it changes no emitted byte.
    pub program: ktir_superdsc::ktir_node::Program,
    /// Parameter -> the tensor it carries, in parameter order. Carried from the construction that
    /// minted the parameter, never re-derived from a name.
    pub args: Cow<'a, [(ktir_core::ir::Ssa, PlaceId)]>,
    /// ⭐ THE LX PIN WINDOW THIS PROGRAM RUNS UNDER — its bundle layout's own
    /// `lx_window_fits` budget (core-local pins + op-local slot classes), stamped at the
    /// construction that minted the program from that layout. The resident fused path's
    /// ONLY LX charge (auditor ruling 2026-10-27): the card holds these pins and nothing
    /// else for the run — intermediates are HBM — so the emulator charges this per
    /// segment and never the tiles. Read from the bundle, never inferred from shape.
    /// `None` = no window was ever proven for this program (minted without a placement
    /// layout): the resident fused path REFUSES a `None` at load, naming the program —
    /// a missing window must not pass the LX guard as a silent zero. A hand-built
    /// program states its window explicitly, or it does not run.
    pub lx_pin_window_bytes: Option<u64>,
}

/// ⭐ THE BUILD'S WHOLE IMAGE SET, AS ITS BINARY HOLDS IT — one blob of zstd frames, one dictionary
/// every frame is compressed against, and each frame's extent and decompressed size.
///
/// The metal AOT precedent is `backends/metal/crates/metal/src/aot.rs`'s `pack`: one dictionary trained on
/// every metallib the build bakes, each metallib one frame against it, because the images are
/// near-copies of one another and the dictionary carries the bytes they share. Measured on
/// granite-3.1-8b fp8: 156 MB of distinct device images is ~97% redundant — one blob of frames
/// against one dictionary is single-digit MB.
///
/// ⛔ A LEAF OF BYTES, DELIBERATELY. This crate is named by both ends of the pipeline and depends on
/// nothing either end owns; zstd DECODING is card-runtime behavior, so it lives in the card crate
/// (`backends/spyre-hw/crates/card`), which digests `dictionary` once and decompresses `blob`'s
/// frames against it. Nothing here knows a decoder exists.
///
/// One `static` of this type per `#[forward]` expansion names the whole set; a launch group's
/// [`BakedImage`] points at it with a row.
pub struct BakedImages {
    /// Every frame, concatenated. A frame is `[offset, offset + frame_len)` — one zstd window
    /// compressed against `dictionary`.
    pub blob: &'static [u8],
    /// The dictionary `blob`'s frames are compressed against — trained at the bake on every image
    /// the build baked. Raw bytes: the card crate prepares the decoder.
    pub dictionary: &'static [u8],
    /// One row per DISTINCT image the build baked, in first-seen order. A row's index is the row
    /// a launch group's `BakedImage::Baked` names.
    pub frames: &'static [BakedFrame],
}

/// ONE DISTINCT IMAGE'S EXTENT IN ITS BUILD'S [`BakedImages`] BLOB — where the frame is, how long
/// it is, and the image's size once decompressed. All three are baked facts; the decompress door
/// checks the third and names both numbers when they disagree (the metal precedent's
/// `BakedMetallib::decompress` check).
pub struct BakedFrame {
    /// The frame's offset into `BakedImages::blob`.
    pub offset: u32,
    /// The frame's length in bytes.
    pub frame_len: u32,
    /// The image's size, decompressed — the quantity every launch and window math names.
    pub len: u32,
}

/// A LAUNCH GROUP'S DEVICE IMAGE, IN ONE OF ITS TWO PROVENANCES.
///
/// `Raw` is the image as bytes: the bake's arena copy (built by `into_code` from what dxp wrote),
/// the dev runner's file read, an empty image for a group dxp compiled to a job plan alone. `Baked`
/// is the binary's copy: one row of its build's [`BakedImages`] — a zstd frame, decompressed at the
/// card door that uploads it. The card receives byte-identical bytes either way; which arm holds
/// them is a statement about WHERE they live, not what they are.
// NOT `Eq`: `Raw` carries an image's bytes, and an image is not a set of exact float-free bytes —
// two bakes of one model agree in content, not in allocation.
#[derive(Clone)]
pub enum BakedImage<'a> {
    /// The image as bytes. `Cow`, as every other baked slice in this crate: borrowed from the bake's
    /// `'static` arena when the lowering built it, owned when a file read or a test supplied it.
    Raw(Cow<'a, [u8]>),
    /// The image as its build's compressed row: `images` is the one `static` `BakedImages` the
    /// expansion emitted, `row` its frame's index in `images.frames`.
    Baked {
        images: &'static BakedImages,
        row: u32,
    },
}

impl PartialEq for BakedImage<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            // Byte equality, as the `Cow<'a, [u8]>` this replaces compared.
            (Self::Raw(a), Self::Raw(b)) => a == b,
            // Same table, same row — the blob is not diffed: two statics of one build are one
            // table, and content equality across arms is a decompression, not a comparison.
            (Self::Baked { images: a, row: ar }, Self::Baked { images: b, row: br }) => {
                std::ptr::eq(a, b) && ar == br
            }
            _ => false,
        }
    }
}

impl Default for BakedImage<'_> {
    /// An empty `Raw` image — the same default the `Cow<'a, [u8]>` this replaces had, for the same
    /// reason: a defaulted launch group is one dxp compiled to a job plan alone.
    fn default() -> Self {
        Self::Raw(Cow::Borrowed(&[]))
    }
}

impl<'a> BakedImage<'a> {
    /// The image's size, decompressed — the one quantity every consumer names: the H2D window, the
    /// allocation extent, the readback diff. `Raw` holds the bytes so it measures them; `Baked`
    /// holds the baked `len` so it reads it.
    pub fn len(&self) -> usize {
        match self {
            Self::Raw(c) => c.len(),
            Self::Baked { images, row } => images.frames[*row as usize].len as usize,
        }
    }

    /// `len() == 0` — a group dxp compiled to a job plan alone carries no image.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for BakedImage<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never the bytes: a `Baked` image's frame is megabytes of the blob, and a `Raw` one is the
        // whole image. The provenance and the length are the identity a reader wants.
        match self {
            Self::Raw(c) => f.debug_struct("Raw").field("len", &c.len()).finish(),
            Self::Baked { images, row } => f
                .debug_struct("Baked")
                .field("row", row)
                .field("len", &images.frames[*row as usize].len)
                .finish(),
        }
    }
}

/// ONE LAUNCH: a contiguous run of up to `group_size()` trips that dxp compiled into a single device
/// program, together with the address shifts the launch applies to it.
///
/// ⛔ THE SHIFTS AND THE PROGRAM ARE ONE STRUCT, AND LAUNCH ORDER IS SLICE ORDER. They were two
/// parallel slices joined by a `group: u32` stored in BOTH, rejoined by a linear search, with the load
/// path refusing when an index did not resolve. A bundle naming a program it does not carry was
/// constructible, and the refusal was the proof it was constructible. There is no index to dangle now.
///
/// A group size of `1` makes this one trip per program, which is the fault-isolation end of that range —
/// not a different mode. It is a compile-time constant (`GroupSize::PRODUCTION`), reached by a source
/// edit; it was an env read until the two values were measured to give DIFFERENT OUTPUT at width 8.
// NOT `Eq`: a group carries its PROGRAMS, and a program carries float constants.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaunchGroup<'a, T: ktir_superdsc::collective::Tp> {
    /// What the launch shifts this program's segment bases by.
    pub kv: KvShifts<T>,
    /// ⭐⭐⭐ THE PROGRAMS THIS LAUNCH RUNS, IN ORDER — the group's KTIR, constructed by the lowering
    /// and baked here as const data. A launch group IS its programs.
    ///
    /// ⛔ NOTHING PARSES THESE. They are `IRFunction` values from end to end: the lowering builds
    /// them, `#[forward]` submits them, and the device executes them. On the emulator that is
    /// direct; on a card the device image below is compiled FROM these, and is their artifact
    /// rather than a second source of truth.
    pub programs: Cow<'a, [LaunchProgram<'a>]>,
    /// dxp's device image, in one of its two provenances ([`BakedImage`]): the bake's raw bytes, or
    /// the binary's compressed row. Empty for a group dxp compiled to a job plan alone.
    pub init_binary: BakedImage<'a>,
    /// The device VA execution starts at. The launch passes `job_bin_ptr - PROG_OFFSET_BASE` as the
    /// bootstrap OFFSET (flex bounds the seg7 translation to the program allocation's size).
    pub job_bin_ptr: u64,
    /// The program-correction flits, already computed. Non-empty ⇒ H2D these into the head of the
    /// program allocation before each launch, so the device patches its own symbolic addresses; EMPTY ⇒
    /// this program needs no correction step (every concretely-addressed bundle).
    ///
    /// ⭐ ITS LENGTH IS THE CORRECTION REGION'S SIZE — one quantity, carried once. dxp states that size
    /// separately as `ComputeOnHost.size`; the bake checks the finished payload against it and refuses a
    /// mismatch, so only the payload needs to reach the binary.
    pub correction: Cow<'a, [u8]>,
}

impl<T: ktir_superdsc::collective::Tp> LaunchGroup<'_, T> {
    /// ⭐⭐⭐⭐⭐ WHERE THIS PROGRAM SITS INSIDE ITS OWN ALLOCATION AND HOW BIG THAT ALLOCATION IS — ONE
    /// value, minted from [`Self::job_bin_ptr`] alone.
    ///
    /// 🛑 **ONE SUBTRACTION, HERE.** `job_bin_ptr.checked_sub(prog_base)` is the prologue dxp
    /// reserved, and both the allocation path and the launch read it from this one place, so an
    /// underflow is refused once for both. The device starts executing where the image was uploaded
    /// because the two can't disagree.
    ///
    /// ⛔ THIS IS THE QUANTITY DXP DECLARES TWICE. `ComputeOnDevice.job_bin_ptr` and
    /// `InitTransfer.dev_ptr` are the same device VA — `parse_spyrecode` refuses a plan where they
    /// differ, because a plan that separates them is not expressible on this side: there is one
    /// `job_bin_ptr`, and this is the one door it leaves through. Uploading at offset 0 while
    /// bootstrapping `mq*128` in is what made the device read the image's own flit `mq` as its first job
    /// header (`syndrome=0xc00 [PrepZeroFlitCnt, PrepSwVer]`, `job_count=0`), and it was expressible
    /// only because the offset and the bootstrap were two derivations rather than one value.
    ///
    /// `None` when `job_bin_ptr` is below the program segment's base — an address that names no offset
    /// at all, and the same answer on every path, never a refusal on one and a wrap on another.
    pub fn prog_image(&self, prog_base: u64) -> Option<ProgImage> {
        Some(ProgImage {
            head: self.job_bin_ptr.checked_sub(prog_base)?,
            image: self.init_binary.len() as u64,
        })
    }
}

/// ⭐⭐⭐ A PROGRAM'S PLACEMENT IN ITS PROGRAM-SEGMENT ALLOCATION: the prologue dxp reserves and does not
/// fill, plus the image that follows it. See [`LaunchGroup::prog_image`], the only constructor.
///
/// The three numbers a launch needs — where to upload, where to start, how much to allocate — are all
/// this one pair, so none of them can be computed from a different `job_bin_ptr` than the others.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProgImage {
    head: u64,
    image: u64,
}

impl ProgImage {
    /// The bootstrap OFFSET the launch passes, which is ALSO the offset the image is uploaded at. One
    /// accessor for both, because they are one number: flex bounds the seg7 translation to the
    /// allocation's size, so the launch passes an offset and not the full VA.
    pub const fn bootstrap(self) -> u64 {
        self.head
    }
    /// Bytes the program allocation must hold: the unfilled prologue AND the image above it.
    pub const fn alloc_bytes(self) -> u64 {
        self.head + self.image
    }
    /// The image itself, for the diagnostics that report the two halves separately.
    pub const fn image_bytes(self) -> u64 {
        self.image
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The re-rolled layer loop
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// A fingerprint naming ANOTHER registered [`BundleCode`].
///
/// ⛔ A NEWTYPE AND NOT A `String`, because a fingerprint here is an OBLIGATION: the load will resolve
/// it and fail if this binary does not carry it. [`sibling`] is the one resolver, so there is no second
/// list of "which fields hold a fingerprint" to keep in step with this one — [`RerollMeta::siblings`]
/// walks the fields themselves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SiblingFp<'a>(Cow<'a, str>);

impl<'a> SiblingFp<'a> {
    /// The sibling fingerprint `v`.
    pub const fn new(v: Cow<'a, str>) -> Self {
        Self(v)
    }

    /// The fingerprint.
    pub const fn get(&self) -> &Cow<'a, str> {
        &self.0
    }
}

impl<'a> SiblingFp<'a> {
    /// No sibling of this kind.
    pub const fn none() -> SiblingFp<'a> {
        SiblingFp::new(Cow::Borrowed(""))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_none(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<String> for SiblingFp<'static> {
    fn from(s: String) -> SiblingFp<'static> {
        SiblingFp::new(Cow::Owned(s))
    }
}

/// One rung of the decode sk_bucket ladder: the same tape re-lowered at a narrower attention sweep.
///
/// ⛔ KEYED BY [`SweptCols`], NOT BY A BARE `u32`. Two other ladders in this codebase are keyed by the
/// BATCH WIDTH ([`RungSeqs`]); while all three were `(u32, fingerprint)` pairs, reading the wrong one to
/// answer "which body serves four live requests" type-checked and returned a plausible, wrong body —
/// one baked for a 64-column sweep, which attends the prompt and the newest token and nothing between.
///
/// ⭐ ONE BODY **PER ATTENTION CLASS**. A hybrid-attention model (gemma-4: sliding nqh=16/nkvh=8/hd=256
/// alternating with global nqh=16/nkvh=1/hd=512) re-rolls into one body per class, and a rung at a
/// narrower sweep needs BOTH of them — one fingerprint per class, in the SAME order as
/// [`RerollMeta::bodies`]. A single-class model's rungs carry exactly one, which is the case every
/// existing rung was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LadderRung<'a> {
    /// The columns one fold pass of this rung's body sweeps.
    pub active_cap: SweptCols,
    /// This rung's body per class, in the meta's `bodies` order — each class's program, its fused
    /// twin and the walk the host stages for it, as one record, so a class cannot have one without
    /// the others.
    pub bodies: Cow<'a, [RungBody<'a>]>,
}

/// One class's body at a rung: the program, its fused twin, and the walk its step is staged at. The
/// walk is the bake's (`PagedStep::staged_walk`, evaluated for the session's own step); the host
/// stages at it and never re-derives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RungBody<'a> {
    /// The class's body at this rung.
    pub body: SiblingFp<'a>,
    /// The same body with the per-page fold fused in — one fewer launch per layer, run whenever the
    /// context fits ONE page. [`SiblingFp::none`] means the class always uses the split body:
    /// correct, one launch per layer dearer.
    pub fused: SiblingFp<'a>,
    /// The pages the class's step walks at this rung.
    pub walk: ktir_superdsc::sdsc_abstract::WalkBlocks,
}

/// ⭐ ONE LAYER LAUNCH, IN TRUE LAYER ORDER — the whole of the executor's per-layer arithmetic.
///
/// A class-split roll runs its bodies OUT of true order (all of class 0's layers, then class 1's), so
/// the tape alone cannot say which body serves layer `v`. This is that answer, as DECLARED DATA: one
/// entry per layer, in the order the layers actually execute, each naming its body (an index into
/// [`RerollMeta::bodies`]) and its class-relative iteration.
///
/// ⛔ THE OFFSETS ARE THE PLACEMENTS', DISTILLED. `w_bank`/`w_off` are the weight segment's shift:
/// `(w_bank, w_off + placement(t₀).offset)` must equal `placement(t_v)` for every per-layer weight
/// `t` of the body's class — a relation the lowering PROVES at cargo-build for every tensor and every
/// layer, so the runtime never re-derives an address from a stride. `kv_bank` is the KV segment's:
/// the layer's own pool region, whose pools sit at the body's own baked offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerLaunch {
    /// Which body (index into [`RerollMeta::bodies`]) runs this layer.
    pub body: u8,
    /// The class-relative iteration this layer is for that body.
    pub iter: u32,
    /// The weight-segment bank this layer's weights live in.
    pub w_bank: u8,
    /// The weight-segment offset shift (from the body's baked layer-0 offsets).
    pub w_off: u64,
    /// The KV region this layer's pools live in — the layout's own
    /// (`placement::BundleLayout::kv_block_banks`).
    pub kv_bank: KvBank,
}

/// The re-rolled layer loop: ONE BODY PER ATTENTION CLASS, each re-launched for its own layers with
/// the weight and KV segment bases advanced per layer, between a prefix (embed) and a suffix (lm_head).
///
/// ⛔ THE DESTRUCTURE THAT BAKES THIS IS EXHAUSTIVE (`codegen::reroll_tokens`), so adding a field here
/// is a build error until it is baked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RerollMeta<'a> {
    /// The prefix (embedding → first layer input).
    pub prefix: SiblingFp<'a>,
    /// The suffix (final norm → lm_head → logits).
    pub suffix: SiblingFp<'a>,
    /// ⭐ ONE BODY PER ATTENTION CLASS, in a fixed order. `bodies[0]` is the ANCHOR — the bundle this
    /// meta is attached to — and the executor binds the others by the fingerprints they carry. A
    /// single-class model (every model but the hybrid-attention ones) has exactly one, which is the
    /// case every existing rolled bundle was.
    pub bodies: Cow<'a, [SiblingFp<'a>]>,
    /// Each body's fold-fused twin, in the SAME order as [`Self::bodies`].
    pub bodies_fused: Cow<'a, [SiblingFp<'a>]>,
    /// The sk_bucket ladder, ASCENDING by `active_cap` — never empty, its fallback one of its rungs,
    /// by type ([`BakedLadder`]); each rung carries one body per class.
    pub ladder: BakedLadder<'a>,
    /// One entry per layer, IN TRUE LAYER ORDER — see [`LayerLaunch`]. The executor runs exactly
    /// this sequence; there is no per-layer arithmetic left at runtime.
    pub launches: Cow<'a, [LayerLaunch]>,
    /// The weight bank the PREFIX program's weight operands live in, and the SUFFIX's.
    ///
    /// ⛔ A LAUNCH HAS ONE BASE PER SEGMENT, so each group's weights must be in ONE bank — proven at
    /// build time by `bank_weight_segment`, carried here because the runtime cannot re-derive which
    /// bank a program's baked operands came from. 0 for an unbanked bundle.
    pub prefix_weight_bank: u32,
    pub suffix_weight_bank: u32,
}

/// ⭐ A ROLLED BODY'S LADDER — its rungs, never empty, and the rung a context past every sweep runs.
///
/// The one reading of [`RerollMeta::ladder`] and selection over it ([`Ladder::rung_for`]): every
/// position gets a rung and every rung's class carries its walk ([`RungBody::walk`]), so a paged
/// bundle stages a walk at every position it admits, a one-rung ladder included.
#[derive(Clone, Copy, Debug)]
pub struct Ladder<'m, 'a> {
    rungs: &'m [LadderRung<'a>],
    fallback: usize,
}

impl<'m, 'a> Ladder<'m, 'a> {
    /// The rungs, ascending by sweep — at least one.
    pub fn rungs(self) -> &'m [LadderRung<'a>] {
        self.rungs
    }

    /// The narrowest rung and the wider ones, in order — total, because a baked ladder has at least
    /// one rung ([`BakedLadder`]'s law, which its fallback index proves).
    pub fn split_first(self) -> (&'m LadderRung<'a>, &'m [LadderRung<'a>]) {
        (&self.rungs[0], &self.rungs[1..])
    }

    /// ⭐ THE RUNG A STEP REACHING `positions` RUNS — its index and the rung: the narrowest whose sweep
    /// covers them, else the baked fallback.
    pub fn rung_for(self, positions: u64) -> (usize, &'m LadderRung<'a>) {
        self.rungs
            .iter()
            .enumerate()
            .find(|(_, r)| r.active_cap.covers(positions))
            .unwrap_or((self.fallback, &self.rungs[self.fallback]))
    }
}

/// A baked ladder: at least one rung, strictly ascending by sweep, and a fallback that is one of
/// them, by type (so [`Ladder::rung_for`]'s first covering rung is the narrowest and no reader
/// sorts). The fallback is an index proven at bake (`fold_plan::the_fallback_serves_any_length`).
/// Minted only by [`Self::of_static`] and [`Self::of_owned`], both over [`Self::admits`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakedLadder<'a> {
    rungs: Cow<'a, [LadderRung<'a>]>,
    fallback: u32,
}

impl<'a> BakedLadder<'a> {
    /// THE LAW — the rungs strictly ascend by sweep, and `fallback` names one of them (so there is
    /// at least one).
    const fn admits(rungs: &[LadderRung<'_>], fallback: u32) -> bool {
        let mut i = 1;
        while i < rungs.len() {
            if rungs[i - 1].active_cap.get() >= rungs[i].active_cap.get() {
                return false;
            }
            i += 1;
        }
        (fallback as usize) < rungs.len()
    }

    /// The baked static's ladder. A const panic — a build failure — on a ladder the law refuses.
    pub const fn of_static(rungs: &'a [LadderRung<'a>], fallback: u32) -> Self {
        assert!(
            Self::admits(rungs, fallback),
            "a baked ladder has at least one rung, its rungs strictly ascend by sweep, and its \
             fallback is one of them"
        );
        Self {
            rungs: Cow::Borrowed(rungs),
            fallback,
        }
    }

    /// The bake's ladder, `None` where the law refuses it (the bake names it and panics).
    pub fn of_owned(rungs: Vec<LadderRung<'a>>, fallback: u32) -> Option<Self> {
        Self::admits(&rungs, fallback).then_some(Self {
            rungs: Cow::Owned(rungs),
            fallback,
        })
    }

    /// The rungs, ascending by sweep — at least one.
    pub fn rungs(&self) -> &[LadderRung<'a>] {
        &self.rungs
    }

    /// The fallback rung's index.
    pub const fn fallback(&self) -> u32 {
        self.fallback
    }
}

impl<'a> RerollMeta<'a> {
    /// This body's [`Ladder`] — total: the ladder is never empty and its fallback is one of its
    /// rungs by type ([`BakedLadder`]).
    pub fn ladder(&self) -> Ladder<'_, 'a> {
        Ladder {
            rungs: self.ladder.rungs(),
            fallback: self.ladder.fallback() as usize,
        }
    }

    /// The launch table addresses only what this meta and its bundle carry: at least one layer,
    /// every layer's body one of [`Self::bodies`], every weight bank one of the bundle's bank
    /// regions (`BundleLayout::weight_bank_bytes`). Proven at the bake beside the layout, so the
    /// executor plays the table unchecked.
    pub fn launch_table_within(&self, banks: usize) -> Result<(), String> {
        if self.launches.is_empty() {
            return Err(
                "the launch table is empty — the layer sequence is the one thing the \
                        executor cannot re-derive"
                    .to_string(),
            );
        }
        for (what, b) in [
            ("prefix", self.prefix_weight_bank),
            ("suffix", self.suffix_weight_bank),
        ] {
            if b as usize >= banks {
                return Err(format!(
                    "the {what}'s weights sit in bank {b}, and the bundle holds {banks} weight \
                     bank(s)"
                ));
            }
        }
        for l in self.launches.iter() {
            if l.body as usize >= self.bodies.len() {
                return Err(format!(
                    "layer (body {}, iter {}) names body {}, and the meta carries {} body(ies)",
                    l.body,
                    l.iter,
                    l.body,
                    self.bodies.len()
                ));
            }
            if l.w_bank as usize >= banks {
                return Err(format!(
                    "layer (body {}, iter {}) sits in weight bank {}, and the bundle holds {banks} \
                     weight bank(s)",
                    l.body, l.iter, l.w_bank
                ));
            }
        }
        Ok(())
    }

    /// Every sibling fingerprint this meta names, whatever kind it is — one walk over the fields, so a
    /// sibling cannot be named in the struct and missed by the resolver.
    pub fn siblings(&self) -> impl Iterator<Item = &str> {
        [&self.prefix, &self.suffix]
            .into_iter()
            .chain(self.bodies.iter())
            .chain(self.bodies_fused.iter())
            .chain(
                self.ladder
                    .rungs()
                    .iter()
                    .flat_map(|r| r.bodies.iter().flat_map(|b| [&b.body, &b.fused])),
            )
            .filter(|s| !s.is_none())
            .map(|s| s.as_str())
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The bundle, and the registry
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ONE baked SuperDSC bundle: its memory plan, its launch index, its compiled device programs, and
/// — when it is a re-rolled body — the layer-loop parameters and the siblings that complete it.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleCode<'a, T: ktir_superdsc::collective::Tp> {
    /// Content fingerprint — this bundle's identity, and how a sibling names it.
    pub fp: Cow<'a, str>,
    /// The memory plan every launch addresses through.
    pub layout: BundleLayout<'a>,
    /// This bundle's launches, IN LAUNCH ORDER. EMPTY on a cardless build (no `dxp_standalone` to
    /// run), which is why [`have_device_code`] exists.
    pub groups: Cow<'a, [LaunchGroup<'a, T>]>,
    /// `Some` ⇒ this bundle is a re-rolled BODY (one layer).
    pub reroll: Option<RerollMeta<'a>>,
}

/// ⭐ ONE REGISTERED BUNDLE, OF ITS OWN WORLD. A bundle's world is its type, so the registry holds
/// each one type-erased and a lookup names its world: [`bundle::<T>`] finds only the bundles that
/// are `BundleCode<'static, T>`, so a bundle baked for one world is never found by a session of
/// another — there is no world field to compare, and no lookup to refuse.
///
/// `#[forward]` submits `RegisteredBundle { code: &BundleCode::<'static, W> { … } }` for its one
/// world `W`.
pub struct RegisteredBundle {
    pub code: &'static (dyn core::any::Any + Send + Sync),
}

inventory::collect!(RegisteredBundle);

/// Every bundle of world `T` the binary carries.
pub fn registered<T: collective::Tp>() -> impl Iterator<Item = &'static BundleCode<'static, T>> {
    inventory::iter::<RegisteredBundle>
        .into_iter()
        .filter_map(|r| r.code.downcast_ref::<BundleCode<'static, T>>())
}

/// The bundle of world `T` registered under `fp`, if this binary carries it.
pub fn bundle<T: collective::Tp>(fp: &str) -> Option<&'static BundleCode<'static, T>> {
    registered::<T>().find(|b| b.fp == fp)
}

/// The bundle a [`SiblingFp`] names — the whole of "resolve a sibling". A sibling is of its
/// bundle's world.
pub fn sibling<T: collective::Tp>(fp: &SiblingFp<'_>) -> Option<&'static BundleCode<'static, T>> {
    if fp.is_none() {
        return None;
    }
    bundle::<T>(fp.as_str())
}

/// Is any dxp-compiled device code of world `T` in this binary? False for every cardless build,
/// where the emit had no `dxp_standalone` to run.
pub fn have_device_code<T: collective::Tp>() -> bool {
    registered::<T>().any(|b| !b.groups.is_empty())
}

/// Where the NUMERIC-BISECTION GOLDEN for `fp` lives — written by the emit under
/// `SCRATCHY_SUPERDSC_DBG`, read back by the worker under `SPYRE_SUPERDSC_SELFTEST`.
///
/// ⛔ ONE FUNCTION BECAUSE IT IS ONE AGREEMENT between a build-time writer and a run-time reader that
/// share no other state. Both ends call this; neither spells the path.
///
/// `SCRATCHY_SUPERDSC_DBG` holding a path uses it; any other value (`=1`) puts it under the temp dir.
/// `None` ⇒ the golden was not requested, and the self-test says so rather than reading a stale one.
pub fn dbg_golden_dir(fp: &str) -> Option<std::path::PathBuf> {
    let v = std::env::var_os("SCRATCHY_SUPERDSC_DBG")?;
    let base = std::path::Path::new(&v);
    let root = if base.is_absolute() {
        base.to_path_buf()
    } else {
        std::env::temp_dir().join("scratchy-superdsc-dbg")
    };
    Some(root.join(fp))
}

/// Every registered fingerprint, for diagnostics that need to say what IS here.
pub fn registered_fps<T: collective::Tp>() -> Vec<&'static str> {
    let mut v: Vec<&str> = registered::<T>().map(|b| b.fp.as_ref()).collect();
    v.sort_unstable();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(pages: u32) -> ktir_superdsc::sdsc_abstract::WalkBlocks {
        ktir_superdsc::sdsc_abstract::WalkBlocks::new(
            std::num::NonZeroU32::new(pages).expect("a fixture walks at least one page"),
        )
    }

    #[test]
    fn a_borrower_holds_the_resident_segments_and_the_scratch_as_placeholders() {
        use ktir_superdsc::placement::{HELD_SEGMENT, SegRole};
        // The weights and the KV pool are resident, the intermediate segment is the arena, and
        // the activations, the logits, the held segment and the last colour are every session's
        // own: the colours hold the pool's statics and a spilled weight tail, which no arena
        // carries.
        let share = |seg: usize| SEGMENT_SHARE[seg];
        assert_eq!(share(SegRole::Weight.segment()), SegShare::Resident);
        assert_eq!(share(SegRole::Kv.segment()), SegShare::Resident);
        assert_eq!(share(SegRole::Intermediate.segment()), SegShare::Arena);
        for seg in [
            SegRole::Activation.segment(),
            SegRole::Logits.segment(),
            HELD_SEGMENT,
            6,
        ] {
            assert_eq!(share(seg), SegShare::Own);
        }
        for seg in 0..NUM_SEGMENTS {
            let borrowed = share(seg) != SegShare::Own;
            assert_eq!(
                SessionRole::Borrower.holds(seg) == SegmentHold::Borrowed,
                borrowed
            );
            assert_eq!(SessionRole::Owner.holds(seg), SegmentHold::Allocated);
        }
        assert_eq!(
            (page_cover(0), page_cover(1), page_cover(4096)),
            (0, 4096, 4096)
        );
        assert_eq!(
            SegmentHold::Borrowed.alloc_bytes(1 << 30),
            page_cover(SegmentHold::PLACEHOLDER_BYTES)
        );
        assert_eq!(SegmentHold::Allocated.alloc_bytes(0), HOST_PAGE_BYTES);
        assert_eq!(SegmentHold::Allocated.alloc_bytes(4096), 4096);
        assert_eq!(
            SegmentHold::Allocated.alloc_bytes(4097),
            2 * HOST_PAGE_BYTES
        );
    }

    /// ⭐ THE SCRATCH SEGMENT IS ALLOCATED AT ITS WORLD'S ARENA; every other segment at its own
    /// extent, whatever the arena.
    #[test]
    fn the_scratch_region_is_the_worlds_arena() {
        let scratch = SCRATCH_SEGMENT.segment();
        let l = BundleLayout {
            segment_bytes: [1000, 20, 30, 40, 50, 60, 70],
            world_scratch: ScratchArena::covering([1000, 4096, 2048]),
            ..BundleLayout::default()
        };
        assert_eq!(l.region_extent(scratch), 4096);
        for seg in (0..NUM_SEGMENTS).filter(|&s| s != scratch) {
            assert_eq!(l.region_extent(seg), l.segment_bytes[seg]);
        }
        assert_eq!(
            ScratchArena::covering([8, 3]).with(ScratchArena::covering([5])),
            ScratchArena::covering([8])
        );
        assert_eq!(ScratchArena::covering([]), ScratchArena::default());
    }

    /// ⭐ AN OWNED WEIGHT REGION'S BYTES BEGIN ON AN ODD STAGGER PAGE, whatever page its allocation
    /// begins on, and fit inside the allocation; a borrowed one is its whole placeholder.
    #[test]
    fn an_owned_weight_region_begins_on_an_odd_page() {
        let page = WEIGHT_STAGGER_BYTES;
        let extent = 3 * page + 1;
        let held = SegmentHold::Allocated;
        assert_eq!(
            held.weight_region_bytes(extent),
            held.alloc_bytes(extent) + page
        );
        for base in [0, page, 2 * page, 7 * page, 40 * page] {
            let w = held.weight_window(extent, base);
            assert!(
                !((base + w.skip) / page).is_multiple_of(2),
                "base {base}: the weights begin on page {}",
                (base + w.skip) / page
            );
            assert_eq!(w.size, held.alloc_bytes(extent));
            assert!(w.skip + w.size <= held.weight_region_bytes(extent));
        }
        assert_eq!(held.weight_window(extent, 2 * page).skip, page);
        assert_eq!(held.weight_window(extent, 7 * page).skip, 0);
        let borrowed = SegmentHold::Borrowed;
        assert_eq!(
            borrowed.weight_region_bytes(1 << 30),
            borrowed.alloc_bytes(1 << 30)
        );
        assert_eq!(
            borrowed.weight_window(1 << 30, 2 * page),
            WeightWindow {
                skip: 0,
                size: borrowed.alloc_bytes(1 << 30)
            }
        );
    }

    /// ⭐ RUNG SELECTION ASKS THE SWEEP EXTENT ITS OWN QUESTION, and the batch width cannot answer it.
    ///
    /// The two axes of the rung grid are both counts; as bare `u32` in lists both called
    /// `decode_rungs`, `rung.0 >= live` would compile against either — and selecting a
    /// body baked for a 64-column sweep because four requests are live is a wrong ANSWER with no fault.
    ///
    /// ⛔ THE COMPILE-TIME HALF OF THIS GUARD CANNOT BE ASSERTED HERE, WHICH IS THE POINT: there is no
    /// `SweptCols::covers` on [`RungSeqs`], no `From` between them and no public field on either, so
    /// asking a width whether it covers a KV length does not compile. The lines this test would need in
    /// order to check that are in `compile_fail` territory; what it CAN pin is that the surviving
    /// question is the one the fold's geometry actually poses.
    #[test]
    fn a_rung_covers_by_its_swept_extent() {
        let rung = SweptCols::new(128);
        assert!(rung.covers(128), "the extent covers exactly its own width");
        assert!(rung.covers(127));
        assert!(
            !rung.covers(129),
            "one position past the sweep is NOT covered"
        );
        // The ladder is ordered by this axis, and ordering is all `select_body` needs of it.
        let mut ladder = [SweptCols::new(256), SweptCols::new(64), SweptCols::new(128)];
        ladder.sort();
        assert_eq!(ladder.map(SweptCols::get), [64, 128, 256]);
        // A width is a different type with a different question — it has no `covers` at all.
        assert_eq!(RungSeqs::new(4).get(), 4);
    }

    /// ⭐ A LAUNCH IS ITS PROGRAM, so a bundle cannot name one it does not carry.
    ///
    /// The shifts and the program were two parallel slices joined by a `group: u32` held in BOTH, with
    /// the load path refusing when an index did not resolve — i.e. a bundle with a dangling program
    /// reference was constructible, and the refusal was the proof of it. Launch order is slice order
    /// now, so there is no index to dangle and no refusal to write.
    /// The KTIR the two launches below carry, in the CONST form `#[forward]` bakes: a program is
    /// data, so a test can hold one the same way the binary does.
    const F_A: ktir_core::ir::IRFunction<'static> = ktir_core::ir::IRFunction {
        name: "a",
        arguments: &[],
        operations: &[],
        grid: (1, 1, 1),
        return_type: None,
    };
    const F_B: ktir_core::ir::IRFunction<'static> = ktir_core::ir::IRFunction {
        name: "b",
        arguments: &[],
        operations: &[],
        grid: (2, 1, 1),
        return_type: None,
    };
    // The kind is inert at these two consts (ordering fixtures over EMPTY functions — no ops, so
    // the enum's own "only program with no compute op at all" class); the field's readers are the
    // door discriminators, and no fixture here is a door.
    const PROGS_A: &[LaunchProgram<'static>] = &[LaunchProgram {
        func: F_A,
        program: ktir_superdsc::ktir_node::Program::LmLast,
        args: Cow::Borrowed(&[]),
        // Stated EXPLICITLY (auditor ruling 2026-10-27): a hand-built const program
        // mints no LX pins, so its window is zero — stated, not defaulted.
        lx_pin_window_bytes: Some(0),
    }];
    const PROGS_B: &[LaunchProgram<'static>] = &[LaunchProgram {
        func: F_B,
        program: ktir_superdsc::ktir_node::Program::LmLast,
        args: Cow::Borrowed(&[]),
        lx_pin_window_bytes: Some(0),
    }];

    #[test]
    fn a_launch_carries_its_own_program() {
        let code = BundleCode {
            fp: Cow::Borrowed("fp"),
            layout: BundleLayout::default(),
            groups: Cow::Borrowed(&[
                LaunchGroup::<ktir_superdsc::collective::TpWorld<1>> {
                    kv: KvShifts::default(),
                    programs: Cow::Borrowed(PROGS_A),
                    init_binary: BakedImage::Raw(Cow::Borrowed(&[1, 2, 3])),
                    job_bin_ptr: 64,
                    correction: Cow::Borrowed(&[]),
                },
                LaunchGroup {
                    kv: KvShifts::default(),
                    programs: Cow::Borrowed(PROGS_B),
                    init_binary: BakedImage::Raw(Cow::Borrowed(&[4])),
                    job_bin_ptr: 128,
                    correction: Cow::Borrowed(&[]),
                },
            ]),
            reroll: None,
        };
        // Every launch has a program, by construction — there is nothing to resolve. The program is
        // reached through the launch ITSELF, with no index and no registry lookup in between, which
        // is the whole claim: `groups[i].programs` cannot name a program some other slice holds.
        assert_eq!(code.groups.len(), 2);
        assert_eq!(code.groups[0].programs[0].func.name, "a");
        assert_eq!(code.groups[1].programs[0].func.name, "b");
        assert_eq!(code.groups[1].programs[0].func.grid, (2, 1, 1));
        assert_eq!(code.groups[0].job_bin_ptr, 64);
        assert_eq!(
            code.groups[1].init_binary,
            BakedImage::Raw(Cow::Borrowed(&[4]))
        );
    }

    /// ⭐ A LADDER OF ONE RUNG IS A LADDER — every position up to its sweep runs that rung — and a
    /// longer one runs the narrowest rung covering a step, the fallback past them all. No rung, or a
    /// fallback that is none of them, is no ladder.
    #[test]
    fn a_ladder_runs_its_narrowest_covering_rung() {
        let rung = |cap: u32| LadderRung {
            active_cap: SweptCols::new(cap),
            bodies: Cow::Owned(vec![RungBody {
                body: SiblingFp::from(format!("{cap:016x}")),
                fused: SiblingFp::none(),
                walk: walk(cap / 64),
            }]),
        };
        let meta = |rungs: Vec<LadderRung<'static>>, fallback: u32| RerollMeta {
            prefix: SiblingFp::none(),
            suffix: SiblingFp::none(),
            bodies: Cow::Owned(vec![SiblingFp::none()]),
            bodies_fused: Cow::Owned(vec![SiblingFp::none()]),
            ladder: BakedLadder::of_owned(rungs, fallback).expect("a lawful fixture ladder"),
            launches: Cow::Owned(Vec::new()),
            prefix_weight_bank: 0,
            suffix_weight_bank: 0,
        };
        // One rung: a prompt chunk's own pages.
        let one = meta(vec![rung(128)], 0);
        let l = one.ladder();
        for p in [1, 64, 128] {
            assert_eq!(l.rung_for(p).0, 0, "position {p}");
        }
        // Three: the narrowest covering, and the fallback past them all.
        let three = meta(vec![rung(64), rung(128), rung(256)], 2);
        let l = three.ladder();
        assert_eq!(l.rung_for(1).0, 0);
        assert_eq!(l.rung_for(64).0, 0);
        assert_eq!(l.rung_for(65).0, 1);
        assert_eq!(l.rung_for(256).0, 2);
        assert_eq!(l.rung_for(257).0, 2, "past every sweep: the fallback");
        // No rung, or a fallback that is none of them, is no ladder — it cannot be minted.
        assert!(BakedLadder::of_owned(Vec::new(), 0).is_none(), "no rung");
        assert!(
            BakedLadder::of_owned(vec![rung(64)], 1).is_none(),
            "a fallback past the rungs"
        );
        assert!(
            BakedLadder::of_owned(vec![rung(128), rung(64)], 1).is_none(),
            "rungs out of order — `rung_for` would run the wider one first"
        );
        assert!(
            BakedLadder::of_owned(vec![rung(64), rung(64)], 1).is_none(),
            "two rungs of one sweep"
        );
    }

    /// ⭐ A LAUNCH TABLE ADDRESSES ONLY ITS META'S BODIES AND ITS BUNDLE'S BANKS — and each way out
    /// of them is named: no layer, a layer's body past the bodies, a layer's bank or a seam's bank
    /// past the bundle's.
    #[test]
    fn a_launch_table_addresses_only_its_bodies_and_banks() {
        let launch = |body: u8, w_bank: u8| LayerLaunch {
            body,
            iter: 0,
            w_bank,
            w_off: 0,
            kv_bank: KvBank::BASE,
        };
        let meta = |launches: Vec<LayerLaunch>, prefix_weight_bank: u32| RerollMeta {
            prefix: SiblingFp::none(),
            suffix: SiblingFp::none(),
            bodies: Cow::Owned(vec![SiblingFp::none(), SiblingFp::none()]),
            bodies_fused: Cow::Owned(vec![SiblingFp::none(), SiblingFp::none()]),
            ladder: BakedLadder::of_owned(
                vec![LadderRung {
                    active_cap: SweptCols::new(64),
                    bodies: Cow::Owned(Vec::new()),
                }],
                0,
            )
            .expect("a lawful fixture ladder"),
            launches: Cow::Owned(launches),
            prefix_weight_bank,
            suffix_weight_bank: 0,
        };
        // Two bodies, two banks: every layer and seam inside them.
        assert_eq!(
            meta(vec![launch(0, 0), launch(1, 1)], 1).launch_table_within(2),
            Ok(())
        );
        assert!(
            meta(Vec::new(), 0).launch_table_within(2).is_err(),
            "no layer"
        );
        assert!(
            meta(vec![launch(2, 0)], 0).launch_table_within(2).is_err(),
            "a body past the bodies"
        );
        assert!(
            meta(vec![launch(0, 2)], 0).launch_table_within(2).is_err(),
            "a layer's bank past the bundle's"
        );
        assert!(
            meta(vec![launch(0, 0)], 2).launch_table_within(2).is_err(),
            "the prefix's bank past the bundle's"
        );
    }

    /// ⛔ EVERY ONE OF THESE IS A BUNDLE THE LOAD OPENS, and a missing interior ladder rung is a fatal
    /// load error — so `siblings` must reach the fingerprints buried inside `rungs`, not just the scalar
    /// fields. Fail-first: dropping the `rungs` arm returns three of six.
    #[test]
    fn siblings_cover_every_scalar_and_every_ladder_rung() {
        let m = RerollMeta {
            prefix: SiblingFp::from("cdfd5b3768384100".to_string()),
            suffix: SiblingFp::from("de8ab8a9205d4b1e".to_string()),
            bodies: Cow::Owned(vec![SiblingFp::from("443aebd9890d269af".to_string())]),
            bodies_fused: Cow::Owned(vec![SiblingFp::from("443aebd9890d269af".to_string())]),
            ladder: BakedLadder::of_owned(
                vec![
                    LadderRung {
                        active_cap: SweptCols::new(64),
                        bodies: Cow::Owned(vec![RungBody {
                            body: SiblingFp::from("2f65540feaf0b24b".to_string()),
                            fused: SiblingFp::from("2f65540feaf0b24bf".to_string()),
                            walk: walk(1),
                        }]),
                    },
                    LadderRung {
                        active_cap: SweptCols::new(256),
                        bodies: Cow::Owned(vec![RungBody {
                            body: SiblingFp::from("443aebd9890d269a".to_string()),
                            fused: SiblingFp::none(),
                            walk: walk(4),
                        }]),
                    },
                ],
                1,
            )
            .expect("a lawful fixture ladder"),
            launches: Cow::Owned(vec![LayerLaunch {
                body: 0,
                iter: 0,
                w_bank: 0,
                w_off: 0,
                kv_bank: KvBank::BASE,
            }]),
            // Every layer in one bank — the unbanked case, where every launch binds bank 0.
            prefix_weight_bank: 0,
            suffix_weight_bank: 0,
        };
        let sibs: Vec<&str> = m.siblings().collect();
        for want in [
            "cdfd5b3768384100",
            "de8ab8a9205d4b1e",
            "443aebd9890d269af",
            "2f65540feaf0b24b",
            "2f65540feaf0b24bf",
            "443aebd9890d269a",
        ] {
            assert!(sibs.contains(&want), "sibling {want} lost: {sibs:?}");
        }
        // An ABSENT sibling contributes nothing — an empty fingerprint used to name the scratch
        // ROOT as if it were a bundle.
        assert!(!sibs.iter().any(|s| s.is_empty()));
        // DISTINCT coverage is what the resolver needs; a class's scalar body and its fold-fused
        // twin are LEGALLY the same fingerprint (an unfused-emitting class), so count the set.
        let unique: std::collections::BTreeSet<&str> = sibs.iter().copied().collect();
        assert_eq!(unique.len(), 6);
    }

    /// ⭐ A LAYOUT ANSWERS BY IDENTITY. It used to answer by NAME *and* by TID — two keys for one
    /// thing, which is what let a caller ask the wrong one. The sharp case is below: a synthetic
    /// DERIVED FROM 728 must not answer "did the bake place tensor 728", even though it carries
    /// that tid, because it is a different tensor.
    #[test]
    fn a_layout_answers_by_identity_and_a_synthetic_is_not_its_source() {
        let l = BundleLayout {
            segment_bytes: [10, 20, 30, 40, 50, 60, 70],
            places: Places::from(vec![
                Placement {
                    id: PlaceId::Act(788),
                    segment: 4,
                    bank: 0,
                    offset: FlitOffset::mint(0),
                    size: 98304,
                    is_logits: true,
                },
                Placement {
                    id: PlaceId::Act(728).synth(SynthRole::Sq16).place(),
                    segment: 0,
                    bank: 0,
                    offset: FlitOffset::mint(4096),
                    size: 2048,
                    is_logits: false,
                },
            ]),
            ..BundleLayout::default()
        };
        assert_eq!(l.logits().unwrap().id, PlaceId::Act(788));
        assert_eq!(l.place_of_tid(788).unwrap().size, 98304);
        assert_eq!(
            l.place(PlaceId::Act(728).synth(SynthRole::Sq16).place())
                .unwrap()
                .offset
                .get(),
            4096
        );
        // ⛔ THE ONE THAT MATTERS. `t728_sq16` shares tid 728, so a tid-only key would return it
        // here and the host would bind an activation onto a device-internal scratch buffer.
        assert!(
            l.place_of_tid(728).is_none(),
            "a synthetic must not answer for the tensor it derives from"
        );
        assert_eq!(l.places.iter().filter(|p| !p.id.is_bindable()).count(), 1);
    }
}

#[cfg(test)]
mod place_id_tests {
    use super::*;

    /// ⭐ THE SPELLING IS DERIVED, NOT AGREED. Both ends used to build `format!("t{tid}")`
    /// independently and join on the result; this pins that there is now ONE renderer, so the
    /// emitted program's operand and the host's bind cannot drift.
    #[test]
    fn an_act_spells_as_the_tid_and_a_synth_as_its_role() {
        assert_eq!(PlaceId::Act(7).to_string(), "t7");
        assert_eq!(PlaceId::Act(7).synth(SynthRole::Rot).to_string(), "t7_rot");
        assert_eq!(
            PlaceId::Act(7).synth(SynthRole::Blk(3)).to_string(),
            "t7_blk3"
        );
    }

    /// A synthetic shares its `of` tid with the tensor it derives from, so a tid ALONE cannot
    /// identify a placement — which is why `bindable()` exists and why the host, which keys by
    /// tid, may only ever be handed `Act`s.
    #[test]
    fn a_synthetic_is_not_bindable_even_though_it_shares_a_tid() {
        let a = PlaceId::Act(7);
        let s = a.synth(SynthRole::Rot).place();
        assert_eq!(a.tid(), s.tid(), "same tid");
        assert_ne!(a, s, "different identities");
        assert_eq!(a.bindable(), Some(7));
        assert_eq!(
            s.bindable(),
            None,
            "device-internal: the host must not bind it"
        );
    }

    /// ⛔ EVERY ROLE SPELLS DISTINCTLY. Two roles sharing a rendering would give two tensors one
    /// operand name, and the allocator — which is keyed by the rendering, because a SuperDSC op
    /// names its operands — would hand them the SAME address.
    #[test]
    fn no_two_roles_share_a_spelling() {
        use SynthRole::*;
        let roles = [
            Rot,
            Xc,
            Rs,
            Silu,
            Qs,
            KRep,
            VRep,
            NewKRep,
            NewVRep,
            NewKScaled,
            FqAbsX,
            FqAfp8,
            FqAmax,
            FqAmaxFl,
            FqAscale,
            FqChi,
            FqCl,
            FqInvS,
            FqSc,
            FqDqA,
            FqMm,
            FqRaw,
            FqAmaxP(0),
            ReducePartial(0),
            Sq16,
            Mean,
            Meps,
            Rinv,
            Xn,
            NewKt,
            Sc,
            BMax,
            NewM,
            Corr,
            CorrSubT,
            ExpB,
            ESubT,
            BSum,
            OTmp,
            LTmp,
            RunM,
            RunL,
            RunO,
            Blk(0),
            Acc(0),
            LBlk(0),
            LAcc(0),
            GatherKtLx(0),
            GatherVLx(0),
            GatherKt,
            GatherV,
            ChunkSc,
            ChunkESub,
            ChunkExp,
            ChunkQGroup,
            ChunkRed(0),
            NewChunkSc,
            NewChunkESub,
            NewChunkExp,
        ];
        let mut seen = std::collections::BTreeSet::new();
        for r in roles {
            assert!(seen.insert(r.to_string()), "duplicate spelling: {r}");
        }
        assert_eq!(seen.len(), roles.len());
    }

    /// An `Act`'s spelling can never collide with a synthetic's — the host binds by `Act`, and a
    /// collision would let a device-internal buffer answer to a bound tensor's name.
    #[test]
    fn an_act_never_spells_like_a_synthetic() {
        for tid in [0u32, 7, 4242, u32::MAX] {
            let a = PlaceId::Act(tid).to_string();
            assert!(!a.contains('_'), "an act's spelling has no role part: {a}");
        }
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    use collective::TpWorld;

    fn find<T: collective::Tp>(fp: &str, among: &[RegisteredBundle]) -> bool {
        among
            .iter()
            .filter_map(|r| r.code.downcast_ref::<BundleCode<'static, T>>())
            .any(|b| b.fp == fp)
    }

    fn leaked<T: collective::Tp>(fp: &'static str) -> RegisteredBundle {
        RegisteredBundle {
            code: Box::leak(Box::new(BundleCode::<'static, T> {
                fp: Cow::Borrowed(fp),
                layout: BundleLayout::default(),
                groups: Cow::Borrowed(&[]),
                reroll: None,
            })),
        }
    }

    /// A lookup finds a bundle only in its own world: the world is the bundle's type, read by the
    /// same downcast [`bundle`] reads the registry through.
    #[test]
    fn a_bundle_is_found_only_in_its_own_world() {
        let among = [leaked::<TpWorld<1>>("one"), leaked::<TpWorld<4>>("four")];
        assert!(find::<TpWorld<1>>("one", &among));
        assert!(find::<TpWorld<4>>("four", &among));
        assert!(!find::<TpWorld<4>>("one", &among));
        assert!(!find::<TpWorld<1>>("four", &among));
        assert!(!find::<TpWorld<2>>("four", &among));
        // Nothing is registered under a test binary's inventory for these fingerprints.
        assert!(bundle::<TpWorld<4>>("four").is_none());
    }
}
