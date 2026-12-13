// SPDX-License-Identifier: Apache-2.0
//! THE WHOLE-BUNDLE MEMORY PLAN — every tensor's `(segment, bank, offset, size, role)`, the
//! synthetic-intermediate allocator, and the arrangement authority.
//!
//! ⛔⛔⛔ THIS IS NOT A TRAIT, AND IT MUST NOT BECOME ONE. The extraction plan filed everything
//! reached as `layout: Option<&BundleLayout>` as scratchy's plan, to be abstracted behind a
//! `trait Placement`, and two attempts began by designing that trait. It is not scratchy's plan: it
//! is a DEVICE memory plan, and — established by grep over the whole moving set, not by reading —
//! the only scratchy-shaped names in the whole region were `bundle::PlaceId` and
//! `sdsc_abstract::StickLayout`, both of which already live in this crate. The trait would have cost
//! 71 signatures changed to `Option<&dyn Placement>`, which does not coerce through `Option`, and
//! every build-time refusal below re-derived behind a `&dyn`.
//!
//! ⭐ THE SEAM IS THE **CONSTRUCTION**, NOT THE STRUCT. What is scratchy's is how a plan gets built:
//! `compute_bundle_layout` walks SubtileIR liveness to colour intermediates, `audit_layout_addresses`
//! audits the baked `bundle::Placement` list, `bake_layout` converts to the bundle's own type. All
//! three stayed. A third-party KTIR producer builds a [`BundleLayout`] from whatever it has and hands
//! in the same struct — which is strictly easier for it than implementing a trait, and keeps the
//! refusals here (the footprint guard, [`BundleLayout::declare_arrangement`], the segment ceiling)
//! as the ONE implementation rather than something each consumer re-derives.

use crate::addr::{DevOff, Win};
use crate::place::{HeldId, PlaceId, SynthId};
use crate::sdsc_abstract::{KindTag, StickKind, StickLayout, Stk};
use crate::superdsc_error::SuperDscError;
use crate::superdsc_opspec::{DataFormat, Df};

/// HBM SEGMENT each tensor ROLE owns in the packed bundle (≤7; seg7 is the
/// flex-reserved program segment, never a data operand). Indexes [`crate::wire::SEGMENT_OFFSETS`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, serde::Serialize)]
pub enum SegRole {
    // DIAGNOSTIC SWAP (2026-06-28): Intermediate↔Activation (was 0/3) to land the SFP
    // transcendental's operands (meps/inv = Intermediates) in REGION 0 like torch-spyre's
    // working rsqrt (input region1 / output region0), vs scratchy's region3. Tests whether
    // the operand region is the lever for the SFP Newton-Raphson refine (the SOLE remaining
    // byte-difference vs torch-spyre's byte-identical program). All segs are MemoryType::Tensor
    // so this SHOULD be inert — if it refines, the region matters despite same memory type.
    /// Per-step graph inputs (embeddings / cos / sin / positions) — DMA'd each step.
    Activation = 3,
    /// Model weights — packed, uploaded ONCE, resident across decode steps.
    Weight = 1,
    /// Paged K/V cache — resident (reserved; attention is host-routed today, see
    /// `lower_graph_to_superdsc` — populated once attention moves on-device).
    Kv = 2,
    /// Produced-and-consumed scratch — lifetime-colored (slots reused across
    /// non-overlapping live ranges, sized to max-concurrent-live, not the sum).
    Intermediate = 0,
    /// The single graph output (logits) — D2H'd each step.
    Logits = 4,
}

// ⛔⛔⛔ THERE IS NO FREE SEGMENT FOR A SECOND WEIGHT SEGMENT, so an over-size weight segment
// (see `bundle::MAX_SEGMENT_BYTES`) has to SHARE one. All 7 of `SEGMENT_OFFSETS`'s non-aliasing
// slots are allocated: 0 intermediates, 1 weights, 2 KV, 3 activations/mask, 4 logits, and
// **5 + 6 are intermediate COLORS** (`inter_segs` in `compute_bundle_layout` — dxp's ModuleStitcher
// wires producer→consumer BY SEGMENT, so simultaneously-live intermediates must not share one;
// cramming them together was the "multi-op all-seg3 orphans" bug). Trying `WeightOverflow = 5`
// TOOK one of those colors, and a per-layer intermediate colored into seg5 then tripped `reroll`'s
// per-layer-stride guard. A color is not available to take: MEASURED on granite-3.1-8b-fp16, all
// three are occupied (seg0 13,495,424 B / seg5 2,850,816 B / seg6 1,826,816 B), so dropping to two
// pushes live intermediates into the offset-packed `None` arm that the stitcher cannot tell apart.
//
// ⭐ BUT A COLOR SEGMENT IS 16 GiB AND HOLDS 1.8 MB OF IT. Sharing needs no color, so the ceiling
// moves without touching the coloring at all — see [`WEIGHT_SPILL_SEGS`].

/// ⭐ THE SLOTS AN OVER-SIZE WEIGHT SEGMENT MAY SPILL ITS **NON-PER-LAYER** TAIL INTO, and the
/// reason this table has exactly one row.
///
/// A spill slot has to survive four independent per-step mechanisms, and each one eliminates a
/// candidate outright. All four were read off the code, not assumed:
///
/// | slot | per-step H2D | per-step D2H | fold-shifted | also in the SUFFIX program |
/// |------|--------------|--------------|--------------|----------------------------|
/// | 0 intermediates | no | no | **yes** (`off[SEG_INTERMEDIATE] += delta.intermediate`) | the residual + the lm_head's activation input |
/// | 3 activations   | covering runs | no | **yes** (`off[SEG_MASK] += delta.mask`) | — |
/// | 4 logits        | no | **THE WHOLE SEGMENT** | no | the logits |
/// | 5 color 2       | no | no | no | **the lm_head's OUTPUT** |
/// | **6 color 3**   | **no** | **no** | **no** | **nothing** |
///
/// 🛑 seg4 is the trap, and it looks like the obvious answer: it holds ONE tensor (the 102,400 B
/// logits row) in a 16 GiB slot. But `predict`'s logits readback is `d2h_bytes =
/// addr.total_size()` — the whole segment, every token, as its own comment measures ("~3 MB of
/// untouched memory (~1.7 ms)"). A 419 MB tail there costs ~240 ms PER TOKEN. Nothing about the
/// placement would look wrong; the model would simply be an order of magnitude slow.
///
/// seg6 survives all four: intermediates are never in `Executor::bound`, so `refill_activations`
/// never marks it dirty; only the logits segment is read back; no `LaunchDelta` names it; and
/// `zero_seg` is only ever called for seg2. What makes it *correct* rather than merely cheap is the
/// last column — MEASURED on granite-3.1-8b-fp16, the suffix's four tensors are t1127 and t1128 in
/// seg0, t1129 in seg5 and t1130 in seg4, so a tail spilled here is the SOLE seg6 dataspace in the
/// one program that reads it, and the stitcher has nothing to confuse it with. Sharing with seg5
/// would put the lm_head's weight input and its own output in one segment, which is the
/// producer→consumer ambiguity this whole coloring pass exists to prevent.
///
/// ⛔ ONLY THE NON-PER-LAYER TAIL. The rolled body reaches layer `v` by advancing ONE segment's base
/// (`off[SEG_WEIGHT] = v · weight_stride`), so a per-layer weight outside [`SegRole::Weight`] gets no
/// stride and every layer reads layer 0's copy — silent garbage. `reroll` refuses that by ROLE (a
/// per-layer *intermediate* colored here is fine and must stay fine — that distinction is what the
/// `WeightOverflow = 5` attempt got wrong). So this raises the ceiling on the tail, NOT on the
/// per-layer block: the per-layer block still has to fit one segment, which caps dense fp16 near 8B.
/// Splitting THAT needs the body launch to pick a segment per layer — expressible, for the reasons
/// `spill_weight_tail` records, but not built here.
pub const WEIGHT_SPILL_SEGS: [usize; 1] = [6];

/// ⭐ WHERE THE WEIGHT SEGMENT'S NON-PER-LAYER TAIL LIVES, as the bake decided it: the segment budget's
/// verdict, carried in the baked layout as a typed fact rather than left for the runtime to infer
/// from where the placements happen to sit.
///
/// ⛔ A SPILLED TAIL IS NOT FREE, AND IT WAS FOUND IN A SERVE LOG. The spill slot is an intermediate
/// colour, so it cannot be aliased between bundles: every borrowing session gets its own copy of the
/// tail (granite-3.1-8b fp16 padded its gate/up to 224 sticks, spilled its 400 MiB tied embedding
/// into seg6, and reserved 12,000 MB of copies across 30 sessions — 28,644 MB against 15,683 MB
/// unspilled). Nothing at `cargo build` said it had spilled: the bake's own line goes to a stderr
/// that cargo swallows on success. So the verdict is a field of the bundle, every consumer matches on
/// it, and a model whose weights are meant to fit pins it in a test.
///
/// ⚠️ WHAT THE SPILL COSTS IS MEMORY AND LOAD, NOT DECODE TIME — MEASURED. That padded build decoded
/// 18–26% slower, and a keyed `SCRATCHY_SDSC_GROUP_TIME` split of one 10k-context step put all of it
/// (49.1 of 49.6 ms) in the MLP group: 224 sticks on 32 cores is 7 sticks a core, a prime, so each of
/// gate and up ran 7 one-stick trips where 200 sticks on 25 cores runs 4 two-stick trips. The suffix
/// that reads the spilled embedding ran 3.37 ms a step against 3.35 ms in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub enum WeightTail {
    /// Every weight sits in the weight segment: it fits one device region.
    #[default]
    InPlace,
    /// The tail was moved to `segment` (one of [`WEIGHT_SPILL_SEGS`]) at `[0, bytes)`, which every
    /// borrowing session has to be handed its own copy of.
    Spilled { segment: u32, bytes: u64 },
}

/// ⭐ ONE SCRATCH REGION FOR A WHOLE WORLD — the largest [`SegRole::Intermediate`] extent any
/// session of the world allocates, folded once over the world's sessions by the bake (`max`, never
/// a sum) and stamped into every one of their layouts.
///
/// An intermediate is produced and consumed inside one forward (its role: lifetime-colored scratch,
/// no host bind, no readback), and a world's forwards run one at a time on each card's queue, a
/// step's host sends queued behind the previous step's compute. So every session of a world can run
/// its forwards out of one region: the owner allocates it at this extent, every other session holds
/// a placeholder and takes the owner's region. A world whose sessions each allocated their own paid
/// the SUM — at gemma-4-26b's prompt ladder, 20 GB of a 96 GiB card for regions no two forwards
/// ever used at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ScratchArena(u64);

impl ScratchArena {
    /// The arena that covers one session's intermediate extent.
    pub const fn of_extent(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The arena that covers every one of `extents` — each session's own intermediate extent.
    pub fn covering(extents: impl IntoIterator<Item = u64>) -> Self {
        extents
            .into_iter()
            .map(Self::of_extent)
            .fold(Self::default(), Self::with)
    }

    /// Whether a session whose intermediate extent is `bytes` runs inside this arena.
    pub const fn covers(self, bytes: u64) -> bool {
        bytes <= self.0
    }

    /// The arena two worlds' sessions need together: the larger.
    pub const fn with(self, other: ScratchArena) -> Self {
        if self.0 >= other.0 { self } else { other }
    }

    /// The bytes.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl WeightTail {
    /// ⭐ WHETHER SEGMENT `seg` HOLDS WEIGHTS — the weight segment, and the slot a spilled tail moved
    /// to. The one statement of which regions are weight regions: the bake's residency charges them
    /// as weight regions and the card allocates them as weight regions (their weights begin on an
    /// odd page).
    pub fn holds_weights(self, seg: usize) -> bool {
        seg == SegRole::Weight.segment()
            || matches!(self, WeightTail::Spilled { segment, .. } if segment as usize == seg)
    }
}

// ⛔⛔⛔ THERE IS NO `MAX_PAGES_PER_REQUEST` AND NO `MAX_FOLD_PASSES`, AND THE GUARD THAT TIED THEM
// TO THE ROW CONST IS GONE WITH ALL THREE.
//
// Both constants were hand-picked page ceilings on the prefix mask — 32 was chosen to keep the
// reservation byte-identical to a pre-paged mask that no longer exists, and 64 was the pass budget
// of an uncollapsed fold the gathered form superseded — and together they bound a row's context
// before the pool's memory ever got a vote. The mask's block count is now DERIVED at bake from the
// device (`compute_bundle_layout`: `MAX_SEGMENT_BYTES / page_bytes`, the most pages one region of
// KV can hold), one expression feeding the `rows_are_requests` and broadcast arms alike, so there
// are no two constants left to relate and no guard left to fire. The runtime reads the ceiling
// from the artifact (`BakedMaskBlocks`) — see `sdsc_abstract`'s fold-pass ceiling block for the
// enforcement chain.

impl SegRole {
    pub const fn segment(self) -> usize {
        self as usize
    }
}

/// ⭐ THE HELD SEGMENT — where a value whose bytes no op writes lives: a [`PlaceId::Held`]
/// ([`BundleLayout::held`]), and the paged steps' static seats (the `kv_row_pool` and the int32
/// zero). Its one property is that the session allocates it ITSELF and fills it at boot: no other
/// session's forward writes it, and no launch shifts it. So what an op reads there and no op
/// writes is the session's own. The intermediate segment is not that: every session of a world
/// runs its forwards out of one arena there. It is the second intermediate colour; a colour holds
/// only values a forward writes before it reads them, and a held value sits past the packed
/// colours, so the two share the segment without sharing a byte.
pub const HELD_SEGMENT: usize = 5;

/// ⭐ ONE LAYER'S KV REGION — the bank of the KV segment that holds one (class, iteration) launch
/// block's pools. Every layer's pools are their OWN device allocation, at the same intra-layer
/// offsets for every layer of a class, so a layer's launch re-bases the KV slot by handing it this
/// bank's region and nothing else: no shift, no packing against a region size. Bank 0 is the
/// segment's own region (the first block, plus any pool no layer owns).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KvBank(u32);

impl KvBank {
    /// The KV segment's own region.
    pub const BASE: KvBank = KvBank(0);

    /// The bank a KV placement names ([`TensorPlacement::bank`]).
    pub const fn of_placement(bank: u32) -> KvBank {
        KvBank(bank)
    }

    /// The index into the segment's extra-bank list ([`BundleLayout::kv_bank_bytes`]), or `None`
    /// for [`Self::BASE`].
    pub const fn extra(self) -> Option<usize> {
        (self.0 as usize).checked_sub(1)
    }

    /// The bank's number, as a placement and the bake's token stream spell it.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One tensor's global placement in the packed bundle.
#[derive(Clone, Copy, Debug, Hash, serde::Serialize)]
pub struct TensorPlacement {
    /// SubtileIR tensor id (the stable global name is `t{id}`).
    pub tid: u32,
    pub role: SegRole,
    pub segment: usize,
    /// Which BANK of that segment — see `bundle::Placement::bank`. 0 for everything except a
    /// weight in a bundle whose weights need more than one device region, and a layer's own KV
    /// pools ([`KvBank`]).
    pub bank: u32,
    /// Byte offset WITHIN the segment region, and within its BANK when banked — a
    /// [`FlitOffset`]: on the flit grid by the mint that made it.
    pub offset: FlitOffset,
    /// Byte size (f16 = 2 B/elem, rows*cols*2).
    pub size: u64,
}

/// The device-tile re-tile spec the executor (C++ shim) consumes to stage a matmul
/// KERNEL weight in the PT array's device layout. DERIVED SOLELY from the
/// [`DeviceTileLayout`] witness (`host_retile_descriptor`-style), so the shim's
/// re-tile and the emitter's per-core address read the SAME device layout — they
/// cannot diverge. `device(coord)` reads `host[Σ coord·stride_map]`, written in
/// contiguous `device_size` order.
///
/// [`DeviceTileLayout`]: crate::superdsc_opspec::DeviceTileLayout
#[derive(Clone, Debug, Hash, serde::Serialize)]
pub struct RetileDescriptor {
    /// Device extents in dim_map order, e.g. `[out/64, in, 64]` for a `[in,out]` KERNEL.
    pub device_size: Vec<u64>,
    /// Host-element stride per device axis, e.g. `[64, out, 1]`.
    pub stride_map: Vec<u64>,
    /// Elements per stick (64 for fp16).
    pub stick_size: u32,
    /// Bytes per element (2 for fp16).
    pub word_length: u32,
}

/// The order of each row of a buffer allocated row-outermost — what a row's bytes are, which every
/// reader of the row takes from here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOrder {
    /// The row's elements in order — the paged KV cache's rows.
    Elements,
    /// The row is one matmul kernel block, stick-blocked on its `n` ([`StickLayout::kernel_df`]) —
    /// a dense weight's staged tile, one a row ([`KernelRow`]).
    KernelBlock(KernelRow),
}

/// ⭐ ONE ROW OF A BANK OF KERNEL BLOCKS — a `[k, n]` kernel block at the bank's own format,
/// stick-blocked on `n` at that format's stick ([`StickLayout::kernel_df`]: its `n / stick` stick
/// columns of `k` sticks one after another). A 16-bit row IS the f16 block a contraction reads,
/// where it lies; a float8 row is that block only once widened — `fp8todl16` reads its `[k, 128]`
/// stick columns and lands each as the f16 block's two `[k, 64]` stick columns, and since the
/// widen deals each stick's octiles between the two, every float8 stick is staged in the order
/// that undoes it ([`crate::element_arrangement::FP8TODL16_STAGING`]), so the widened row is the
/// f16 `[k, n]` block in order. Minted by [`Self::of`] alone, the one statement of the row's law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelRow {
    block: StickLayout,
    held: RowFormat,
}

/// The formats a bank of kernel rows is held at ([`KernelRowFormat`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFormat {
    /// The block's own 16-bit elements.
    Fp16,
    /// The block's elements as float8, one byte each, read only through their widen to f16.
    Fp8,
    /// The block's e4m3 CODES, one byte each, in the device's packed contraction-kernel layout
    /// (`batchmatmulfp8`'s operand, the dense W8A8 weight's own staging): each stick holds 64 of
    /// the block's out-columns by two of its in-rows. A contraction of codes reads them where they
    /// lie ([`KernelRow::codes`]).
    Codes,
}

impl RowFormat {
    /// The device format the bank's bytes are.
    pub const fn df(self) -> Df {
        match self {
            RowFormat::Fp16 => Df::Fp16,
            RowFormat::Fp8 | RowFormat::Codes => Df::Fp8,
        }
    }
}

/// A format a bank of kernel rows is held at — each by name.
pub trait KernelRowFormat: DataFormat {
    /// This format as a row's.
    const FORMAT: RowFormat;
}

impl KernelRowFormat for crate::superdsc_opspec::Fp16 {
    const FORMAT: RowFormat = RowFormat::Fp16;
}

impl KernelRowFormat for crate::superdsc_opspec::Fp8 {
    const FORMAT: RowFormat = RowFormat::Fp8;
}

impl KernelRow {
    /// The row of a `[k, n]` kernel block held at `DF`: `n` whole `DF` sticks, the block's stick
    /// columns.
    pub fn of<DF: KernelRowFormat>(
        k: std::num::NonZeroU32,
        n: std::num::NonZeroU32,
    ) -> Result<Self, SuperDscError> {
        if !n.get().is_multiple_of(DF::ELEMS_PER_STICK) {
            return Err(SuperDscError(format!(
                "a `[{k}, {n}]` kernel block held at {}: its `n` must be whole {}-element sticks",
                DF::DF.dataformat(),
                DF::ELEMS_PER_STICK,
            )));
        }
        Ok(KernelRow {
            block: StickLayout::kernel_df(k.get() as usize, n.get() as usize, DF::DF),
            held: DF::FORMAT,
        })
    }

    /// The row of a `[k, n]` kernel block held as e4m3 codes ([`RowFormat::Codes`]): `k` whole
    /// sticks of the codes the contraction reads it against, `n` whole sticks of the f16 output it
    /// contracts into (the packed stick's 64 out-columns).
    pub fn codes(k: std::num::NonZeroU32, n: std::num::NonZeroU32) -> Result<Self, SuperDscError> {
        let block = format!("a `[{k}, {n}]` kernel block held as e4m3 codes");
        crate::superdsc_opspec::Contracted::Codes
            .whole_k(crate::extent::Extent::lit(k.get()))
            .map_err(|e| SuperDscError(format!("{block}: its `k`: {e}")))?;
        crate::superdsc_opspec::StickExtent::<crate::superdsc_opspec::Fp16>::new(n.get())
            .map_err(|e| SuperDscError(format!("{block}: its `n`: {e}")))?;
        Ok(KernelRow {
            block: StickLayout::kernel_df(k.get() as usize, n.get() as usize, Df::Fp8),
            held: RowFormat::Codes,
        })
    }

    /// The kernel block the row is, at the format it is held at.
    pub fn block(self) -> StickLayout {
        self.block
    }

    /// The format the bank holds the row at.
    pub fn held(self) -> RowFormat {
        self.held
    }

    /// The row's whole-stick column blocks ([`StickLayout::column_block`]) held as the row is.
    pub fn column_row(self, elems: u64) -> Option<Self> {
        Some(KernelRow {
            block: self.block.column_block(elems)?,
            held: self.held,
        })
    }

    /// The block where the bank's bytes ARE it — a 16-bit row, read where it lies; `None` for a
    /// row held narrower, whose bytes are the block only once widened.
    pub fn in_place(self) -> Option<StickLayout> {
        match self.held {
            RowFormat::Fp16 => Some(self.block),
            RowFormat::Fp8 | RowFormat::Codes => None,
        }
    }
}

/// Every row-outermost buffer's [`RowOrder`], written only by its allocation
/// ([`BundleLayout::allocate_row_outermost`], [`BundleLayout::allocate_kernel_rows`]).
#[derive(Clone, Debug, Default)]
pub struct RowOrders(std::cell::RefCell<std::collections::BTreeMap<u32, RowOrder>>);

/// The whole-bundle memory plan: every tensor → (segment, offset, size, role),
/// plus each segment's total packed bytes. Exported as `bundle_layout.json` for
/// the resident executor (which allocates one region per occupied segment).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct BundleLayout {
    /// Placement per tensor id, ordered by id for determinism.
    pub placements: std::collections::BTreeMap<u32, TensorPlacement>,
    /// IDENTITY BY OPERAND SPELLING — populated wherever a name is MINTED.
    ///
    /// ⛔ THIS EXISTS TO DELETE A PARSE. `resolve_seg_base` used to recover a tensor's id with
    /// `name.strip_prefix('t').and_then(|s| s.parse::<u32>())` — the emitter rendering `t{tid}`
    /// at one site and reading the number back out of the rendering at another, which is the
    /// compile-time-fact-through-a-string round trip in its purest form. An operand carries a
    /// STRING because the layout handle it comes from (`scratchy_subtile`'s `Stk`) is shared,
    /// target-neutral code that must not learn a Spyre type; so spyre keeps its own table from
    /// that spelling to its own identity, filled where the spelling is created.
    #[serde(skip)]
    pub ids: std::cell::RefCell<std::collections::BTreeMap<String, PlaceId>>,
    /// ⭐ THE INTERMEDIATE-TID CURSOR — the ONE source of fresh intermediate tids, bundle-unique.
    ///
    /// ⛔ MEASURED on the card (2026-10-20, granite-2b fp16 at `load_model`): the mint used to
    /// be seeded per NODE from that node's own bindings' max, so node B's mint landed on node
    /// A's placement — `1310 placements collapse to 1214 distinct ids` (96 duplicates = the
    /// number of intermediates one rope mints per node), the runtime refused to load, and the
    /// load-time aliasing is worse than the refusal: a `BTreeMap` keeps ONE entry per id, so
    /// the other tensor has NO placement at all and the device reads whatever shares its
    /// address. The cursor is seeded LAZILY, on first mint, above the highest non-reserved
    /// placement id in the WHOLE bundle — `#[forward]` expands every node before any lowering
    /// runs, so the seed sees every placement — and advances monotonically past reserved tids
    /// (the rope P / identity / scalarmul const tables live above `u32::MAX/2` and are skipped,
    /// never minted onto). `take_inter_tid(floor)` also honors a caller-passed floor, so a
    /// node lowered into TWO layouts (declare pass then real pass) can demand the same
    /// tid again; [`KtirNode::minted`] replays the node's own record for exactly that.
    #[serde(skip)]
    pub inter_cursor: std::cell::Cell<Option<u32>>,
    /// Bytes occupied per segment (index = segment id 0..6). For the weight segment this is BANK
    /// 0's bytes — see [`BundleLayout::weight_bank_bytes`].
    pub segment_bytes: [u64; 7],
    /// ⭐ THE WEIGHT SEGMENT'S EXTRA BANKS: bytes of banks `1..N`, empty when the weights fit ONE
    /// device region (every model that worked before banking existed). See
    /// `bundle::Placement::bank` and `bank_weight_segment`.
    #[serde(default)]
    pub weight_bank_bytes: Vec<u64>,
    /// ⭐ THE KV SEGMENT'S EXTRA BANKS: bytes of banks `1..N`, one per (class, iteration) launch
    /// block past the first ([`KvBank`]); bank 0's bytes are [`Self::segment_bytes`] at
    /// `SegRole::Kv`. Empty for a bundle that places no per-layer pools — every off-card bake —
    /// and skipped from the serialization then, so those bundles' fingerprints do not carry it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kv_bank_bytes: Vec<u64>,
    /// ⭐ WHICH KV BANK EACH PER-LAYER POOL TABLE'S LAYERS LIVE IN — keyed by the table's layer-0
    /// tid (the key every per-layer table is owned by), one bank per iteration: the one statement
    /// both the placements and the launch table read. The tables of one class share one list.
    #[serde(skip)]
    pub kv_block_banks: std::collections::BTreeMap<u32, Vec<KvBank>>,
    /// ⭐ THE SEGMENT BUDGET'S VERDICT on the non-per-layer weight tail — see [`WeightTail`].
    #[serde(default)]
    pub weight_tail: WeightTail,
    /// ⭐ THE SCRATCH REGION OF THE WORLD THIS LAYOUT RUNS IN — see [`ScratchArena`]. Stamped when
    /// the bake places the world's pool, the same pass that places every session's KV pools, so
    /// every layout a session launches carries its world's arena. A world fact, not this bundle's:
    /// kept out of the bundle's own serialization.
    #[serde(skip)]
    pub world_scratch: ScratchArena,
    /// Matmul KERNEL weights → their device-tile [`RetileDescriptor`] (built ONLY via
    /// `DeviceTileLayout`, the same witness the per-core address uses). The PT array
    /// reads the device TILE layout `[out/64, in, 64]`, NOT the row-major flat bytes;
    /// the shim re-tiles every weight in this map during H2D staging via the descriptor.
    /// Tensors absent here (activations, embed gather table, 1-D rmsnorm gains) stay
    /// flat — `[1,N]`/`[N]` are tiling-invariant. Includes per-layer copies.
    #[serde(default)]
    pub kernel_weights: std::collections::BTreeMap<u32, RetileDescriptor>,
    /// Distinct granite ScalarMul scale VALUES (embedding/residual/attn/logits multipliers), in a stable
    /// order. Index `i` ↔ reserved const TID `scalarmul_scale_tid(i)` (a worker-bound `[1,1]` const,
    /// exactly the ATTN_SCALE mechanism). The emitter (the door's scalarmul lowering) looks up its scale's index
    /// here → the const TID it multiplies by; the WORKER reads this list (serde) and binds each
    /// `t{tid} = [scale]`. So the emitter and worker agree on scale↔TID by construction (no reward-hack
    /// fold, no host-route — the op is a real on-device pointwise `mul`).
    #[serde(default)]
    pub scalarmul_scales: Vec<f32>,
    /// ⭐ THE WEIGHT FOLDS — `(weight tensor id, multiplier)`, one per fold the producer half
    /// recognized, of EITHER kind: a `ScalarMul` multiplier scaling a MATMUL's whole, unshared
    /// output (`scalar_mul_weight_folds`), or an attention's `√scale` scaling its `W_q`/`W_k`
    /// (`attn_scale_weight_folds` — the node stays on the tape at scale 1.0). The weight's
    /// staged bytes are multiplied by `multiplier` at load — dense `[A, W]` folds into `W`, fp8
    /// `[A, qW, ws]` into the `ws` dequant row — and neither the `[1,1]` const bind nor the
    /// pointwise `mul` is emitted. EMPTY for every model whose multipliers scale something
    /// other than a private matmul product (granite's tied-embedding `embedding_multiplier` is
    /// exactly that), which is what keeps those bundles byte-identical to before this field
    /// existed.
    #[serde(default)]
    pub weight_scale_folds: Vec<(u32, f32)>,
    /// ⭐ THE ROPE-P CLASS SET — the DISTINCT head dims of this tape's ropes that READ a P table
    /// (their rotate has a lane factor, [`crate::reserved_tids::rope_p_table_class_hds`]), sorted
    /// descending: empty, or the one-stick head `[64]` — a rope whose half is whole sticks (granite's
    /// 128, gemma-4's 256 and 512) rotates by stick moves and names no table. Index `i` ↔
    /// [`rope_p_class_tid`](crate::reserved_tids::rope_p_class_tid)`(i)`, so the one class is class 0
    /// = `ROPE_P_TID`. The lowering resolves a rope's table here ([`Self::rope_p_tid`]) — the same
    /// registry lookup `scalarmul_scales` established — so the emitter, the placement pass and the
    /// worker's load-time bind all agree on class↔tid by construction.
    #[serde(default)]
    pub rope_class_hds: Vec<u32>,
    /// ⭐ THE IDENTITY CLASS SET — this tape's DISTINCT `AttnDecode` head dims, sorted descending.
    /// Index `i` ↔ [`identity_class_tid`](crate::reserved_tids::identity_class_tid)`(i)` (class 0 =
    /// the widest = `IDENTITY_TID`). Same defect, same fix: the GQA krep/vrep matmuls read the
    /// identity at THEIR class's head dim, and one max-sized placement holding a base-hd table zeroes
    /// the wide class's upper lanes (dump-proven on gemma-4 tiny-allglobal).
    #[serde(default)]
    pub attn_class_hds: Vec<u32>,
    /// SYNTHETIC intermediates created during lowering (silu's `{out}_silu`,
    /// rmsnorm's `{out}_sq/mean/meps/inv/tmp/eps`) are NOT SubtileIR tensors, so
    /// they have no `t{id}` placement. They are lazily assigned a STABLE offset in
    /// the Intermediate segment (seg3) ABOVE the colored intermediates, so a
    /// producer and consumer of the same synthetic name resolve to the SAME address
    /// and they NEVER collide with weights (seg1)/activations (seg0). Interior-
    /// mutable so `resolve_seg_base` can allocate on first sight through `&layout`. Exported to
    /// `bundle_layout.json` (segment is always [`SegRole::Intermediate`], offset is `synth.map[name]`)
    /// so a runtime diagnostic can look up a synthetic intermediate's address by NAME, the same way
    /// it looks up a `t{id}`'s.
    pub synth: std::cell::RefCell<SynthAlloc>,
    /// ⭐ HELD PLACEMENTS — the [`PlaceId::Held`]s the lowering minted ([`Self::held`]), bump-
    /// allocated in [`HELD_SEGMENT`] above that segment's packed placements, never in the
    /// intermediate segment [`Self::synth`] fills.
    pub held: std::cell::RefCell<SynthAlloc>,
    /// ⭐ PINNED-LX INTERMEDIATES — the residency twin of [`Self::synth`]. A tensor declared
    /// here (via [`Self::synth_lx_op_local`]) is addressed in the per-core LX scratchpad at a pinned
    /// byte address instead of the Intermediate HBM segment: its producer replicates across
    /// all cores ([`crate::superdsc_opspec::WorkPlan::replicate`]) and its consumers read
    /// their own core's copy. Empty for every bundle that declares none (all models before
    /// the exx2 rmsnorm chain), keeping those byte-identical. Interior-mutable so the
    /// `&layout`-threaded emit can consult it by name.
    #[serde(skip)]
    pub lx: std::cell::RefCell<LxAlloc>,
    /// ⭐ THE SCRATCHPAD PLAN — the intermediates [`crate::emit::lx_plan`] keeps in LX, core-locally,
    /// by id: each one's per-core bytes and the pin the plan placed it at ([`LxPin`]).
    /// [`Self::synth_df`] honours it: a planned id is declared through [`Self::synth_lx_planned`]
    /// instead of the HBM synth allocator, so the mint sites stay as they are. Empty unless a plan
    /// ran.
    #[serde(skip)]
    pub lx_planned: std::cell::RefCell<std::collections::BTreeMap<PlaceId, LxPin>>,
    /// ⭐ THE PLANNER'S PROBE — `Some` while [`crate::emit::lx_plan`] lowers a function on a copy of
    /// this layout to learn how every op slices every tensor: each op's per-core slices land in the
    /// log ([`LxTouch`]), and a pointwise op divides as it will once an operand of it is a pin binding
    /// the probe's division ([`LxProbe::binds`], [`Self::pointwise_core_local`]), so the slices the
    /// plan reads are the ones the real lowering emits. `None` on every real lowering.
    #[serde(skip)]
    pub lx_probe: std::cell::RefCell<Option<LxProbe>>,
    /// ⭐ THE SCRATCHPAD PLAN'S DIVISION — `Some` while a program is lowered under a plan
    /// that divides its elementwise and reduce ops into row groups, one a core
    /// ([`crate::work::EwDivision::Groups`]); `None` otherwise. [`Self::ew_law`] and
    /// [`Self::reduce_rows`] read it where those ops resolve their default division, and the walk's
    /// contractions take the form it names.
    #[serde(skip)]
    pub lx_division: std::cell::Cell<Option<WalkDivision>>,
    /// ⭐ THE SCRATCHPAD PLAN'S OTHER CHOICE — whether the program's ops take the divisions their
    /// writers offer ([`crate::work::EwDivision::Writer`]), read by [`Self::ew_writer`]. Set and
    /// cleared with [`Self::lx_division`]; [`WriterDivision::Declined`] outside a planned program.
    #[serde(skip)]
    pub lx_writers: std::cell::Cell<WriterDivision>,
    /// ⭐ THE SCRATCHPAD PLAN'S RESULT PLACEMENT — where a program's lane-for-lane results go while it
    /// is lowered under a plan ([`ResultPlacement`]); [`ResultPlacement::Minted`] otherwise.
    #[serde(skip)]
    pub result_placement: std::cell::Cell<ResultPlacement>,
    /// ⭐ THE PLANNED PROGRAM'S LIVE SLOT FLOOR — the lowest op-local slot the program lowered under
    /// a plan holds ([`LiveSlotFloor`]), set and cleared with [`Self::lx_division`]: its plan and its
    /// core-local pins stay below it ([`Self::lx_floor_now`]). `None` outside a planned program,
    /// where the floor is the layout's lowest slot.
    #[serde(skip)]
    pub lx_floor: std::cell::Cell<Option<LiveSlotFloor>>,
    /// THE arrangement authority: `tensor name → its ONE device [`StickLayout`]`. The FIRST op to
    /// address a tensor declares its layout; every later op must address it EQUIVALENTLY
    /// ([`StickLayout::addr_eq`]) or `declare_arrangement` returns a build `Err` naming the tensor. A
    /// tensor has ONE physical layout — so a producer that writes it stick-major and a consumer that
    /// reads it flat (the M>1 prefill scramble) is a COMPILE-TIME failure, not silently-wrong bytes.
    /// Interior-mutable so the `&layout`-threaded `emit_sdsc` can declare on first sight.
    #[serde(skip)]
    pub arrangements: std::cell::RefCell<std::collections::BTreeMap<String, StickLayout>>,
    /// The order of each row of every buffer allocated row-outermost — stated with its arrangement,
    /// by the one allocation ([`Self::row_order`]); empty where a layout is built.
    #[serde(skip)]
    pub row_orders: RowOrders,
    /// BYTES BETWEEN TWO REQUESTS' KV inside one page+layer — [`PagedKvPool::request_stride`] in
    /// bytes, or 0 when this bundle has no paged KV.
    ///
    /// The EMITTER's number, travelling to the runtime rather than being re-derived there. Every
    /// baked KV address already has the request dimension in it (`block_index` puts `ROWS` requests
    /// inside each kv head), so the launch shifting the KV segment by `r * this` is the other half of
    /// one law. A runtime that computed its own would be free to disagree, and disagreeing means
    /// reading another request's keys under a mask that thinks they are this one's — fluent output,
    /// wrong tokens, nothing to catch it.
    ///
    /// [`PagedKvPool::request_stride`]: crate::sdsc_abstract::PagedKvPool::request_stride
    #[serde(default)]
    pub kv_request_stride_bytes: u64,
    /// ⭐ THE GRAPH'S OWN CALLER-FILLED SOURCE COUNT — ids `0..num_sources` are host-filled every
    /// forward, and the runtime's completeness check (`Executor::require_sources_filled`) walks
    /// exactly that range. Stamped on the LAYOUT because the count is GRAPH-LOCAL: the argmax
    /// mint inserts its seven staged tables at `[num_sources, num_sources+7)` of the ONE-REQUEST
    /// graph, so the minted wiring's count is seven higher than an unminted rung's, and a session
    /// built on another graph's number walks ids its own bundle never defined — the seven extra
    /// ids canceling against seven minted table ids is correctness by coincidence, the same class
    /// as the `SegRole::Logits` re-point. Every session reads the count off the bundle it
    /// actually runs.
    #[serde(default)]
    pub num_sources: u32,
    /// ⭐ THE SOURCES NO PER-STEP BIND FILLS — the prefix-KV caches (the pool and the device's
    /// own cachewr write them) and the load-time constant tables (the owner session binds them
    /// once at load). The runtime's completeness check excuses exactly these ids, so the list is
    /// stamped where the graph itself is: derived from the same nodes the wiring's `layers` and
    /// `load_consts` lists derive from, and asserted inside `0..num_sources` at the stamp — an id
    /// at or past the count would excuse a REAL source and turn a refused launch into a silent
    /// read of unfilled memory.
    #[serde(default)]
    pub resident_source_tids: Vec<u32>,
    /// ⭐ EACH GRAPH TENSOR'S OWN FRAME — `tid → [rows, cols]`, the shape its producer wrote it at,
    /// stick-major on the card. A program reads a parameter through a view it states itself, and a
    /// Triton descriptor may state a different frame of the same elements (the decode batch's folded
    /// query, `[tokens · kv, heads · hd / kv]` over a `[tokens, heads · hd]` tensor): row-major the
    /// two are one element order, stick-major they are different bytes. No program states which
    /// frame the bytes are in, so the layout that placed the tensor states it here, and a relayout
    /// starts from it. Empty for a layout that places no graph tensors.
    #[serde(skip)]
    pub frames: std::collections::BTreeMap<u32, [u32; 2]>,
}

/// Bump allocator for synthetic-intermediate offsets within the Intermediate
/// segment (task #55). The cursor starts at the colored-intermediate high-water; each
/// distinct synthetic name gets one 128B-aligned range, reused on later sight.
///
/// ⭐ DISJOINT BY CONSTRUCTION. The fields are private and [`Self::take`] is the one writer: it
/// hands out `[align128(cursor), +align128(bytes))` and advances the cursor past it, recording the
/// offset and the size together. No two names can share a byte, and no name can have an offset
/// without a size — the facts an after-the-fact overlap audit used to re-check.
#[derive(Clone, Debug, Default, Hash, serde::Serialize)]
pub struct SynthAlloc {
    next: u64,
    map: std::collections::BTreeMap<String, FlitOffset>,
    /// The FULL footprint (bytes) of each name, reserved with its offset.
    sizes: std::collections::BTreeMap<String, u64>,
}

impl SynthAlloc {
    /// An allocator whose first range starts at `base` (128-aligned at the first take).
    pub fn new(base: u64) -> Self {
        Self {
            next: base,
            ..Self::default()
        }
    }

    /// Reserve `bytes` for `name` once: its offset, the first time; the same offset after. A
    /// synthetic of no bytes is a tensor with a zero extent, which no op can read or write — so the
    /// door takes a [`std::num::NonZeroU64`] and there is no zero case to round up.
    fn take(&mut self, name: String, bytes: std::num::NonZeroU64) -> FlitOffset {
        if let Some(&o) = self.map.get(&name) {
            return o;
        }
        let o = FlitOffset::mint(align128(self.next));
        let fp = align128(bytes.get());
        self.next = o.get() + fp;
        self.map.insert(name.clone(), o);
        self.sizes.insert(name, fp);
        o
    }

    /// `name`'s offset in the Intermediate segment, when it was reserved.
    pub fn offset(&self, name: &str) -> Option<FlitOffset> {
        self.map.get(name).copied()
    }

    /// `name`'s reserved footprint in bytes, when it was reserved.
    pub fn size(&self, name: &str) -> Option<u64> {
        self.sizes.get(name).copied()
    }

    /// Whether `name` was reserved.
    pub fn contains(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// How many names are reserved.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether nothing is reserved.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The end of the last range: the Intermediate segment's extent must cover it.
    pub fn high_water(&self) -> u64 {
        self.next
    }

    /// Every reservation as `(name, offset, size)`, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, FlitOffset, u64)> + '_ {
        self.map
            .iter()
            .map(|(name, &o)| (name.as_str(), o, self.sizes[name]))
    }
}

/// A minted tensor's place ([`BundleLayout::minted`]): its segment, its offset there, and the
/// footprint its allocator reserved with the offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Minted {
    pub segment: usize,
    pub offset: FlitOffset,
    pub bytes: u64,
}

/// The segment each minted allocator fills, as `[scratch, held]` — the scratch
/// ([`BundleLayout::synth`]) in the intermediate segment, the held ([`BundleLayout::held`]) in
/// [`HELD_SEGMENT`]. The one statement of it: the allocators are seeded from it
/// ([`minted_allocators`]) and every lookup of a minted tensor reads it.
const MINTED_SEGMENTS: [usize; 2] = [SegRole::Intermediate.segment(), HELD_SEGMENT];

/// A layout's two minted allocators, `[scratch, held]`, each starting above its segment's packed
/// placements (`segment_bytes`, the packed extents), so a minted tensor shares no byte with a
/// packed one. Every layout constructor takes its allocators from here.
pub fn minted_allocators(segment_bytes: &[u64; 7]) -> [std::cell::RefCell<SynthAlloc>; 2] {
    MINTED_SEGMENTS.map(|seg| std::cell::RefCell::new(SynthAlloc::new(segment_bytes[seg])))
}

/// A minted tensor's declared footprint as the allocators take it. A tensor of no bytes has a zero
/// extent, which no op can read or write, so it is refused where it is declared.
fn declared_extent(name: &str, bytes: u64) -> std::num::NonZeroU64 {
    std::num::NonZeroU64::new(bytes).unwrap_or_else(|| {
        panic!(
            "'{name}' declared at 0 bytes — a tensor with a zero extent is not a tensor; the \
             declaring site's dims (or the placement it shadows) are wrong"
        )
    })
}

/// LX scratchpad size per core — the SAME fact `superdsc_opspec`'s
/// `LX_CAPACITY_BYTES` states, READ from the baked generation's table
/// (the vendor's own `sysdef.h:169 lxCap` default and torch-spyre's
/// confirmation under its citation; `sysdef.cpp:587`'s `lxSize =
/// 2L*1024*1024` restates the same 2 MiB). One fact, one spelling.
pub const LX_SIZE: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::LX_CAPACITY_BYTES;

/// ⭐ THE CEILING EVERY PINNED LX ADDRESS + FOOTPRINT MUST FIT UNDER — the frontend's end of the LX
/// split, [`crate::superdsc_opspec::FRONTEND_LX_END`] (1,625,344 B), not the 2 MiB scratchpad. dxp
/// allocates its own landings and staging from that address up (dbo's `reserveFrontendLx`), and it
/// does not know about our pins. A pin past it would share bytes with them on card. The pin allocator's
/// overflow is a `cargo build` panic, never an on-card overlap.
pub const LX_PIN_END: u64 = crate::superdsc_opspec::FRONTEND_LX_END;

const _: () = assert!(
    LX_PIN_BASE < LX_PIN_END && LX_PIN_END <= LX_SIZE,
    "the pinning window [LX_PIN_BASE, LX_PIN_END) lies inside the scratchpad"
);

/// Where PINNED LX-resident intermediates start: stick 1024. The runtime's own L3 landing
/// allocator demonstrably never touches the low region — every landing in a real 128-dsc
/// granite bundle sits in sticks [12698, 14778] (1.62–1.84 MiB), unchanged when a pin is
/// placed inside the low zone (measured: a stick-1000 pin compiled with a byte-identical
/// landing set and zero collisions in the compiled register image) — and the vendor's own
/// standalone fixtures pin `lxStartAddress_` at exactly this scale (`128*1000`, `128*2000`,
/// `1000000` in dsc_standalone.cpp:195/:259). Low LX is the pinning zone by the device's
/// own conventions; the landings live high.
pub const LX_PIN_BASE: u64 = 128 * 1024;

/// The pinned-LX twin of [`SynthAlloc`]: byte-granular addresses in the per-core LX
/// scratchpad for intermediates declared via [`BundleLayout::synth_lx_op_local`]. LX residency
/// exists for ONE measured reason: a SUB-STICK read offset on a collapsed stick dim (the
/// rmsnorm `rinv` lane read at element 8 of the exx2 pair) survives the whole compile chain
/// only on the LX path — the HBM path floors it away (the L3 EBR is stick-granular, and the
/// reader's 2bsplat reads the landing stick base with imm 0), which silently reads element 0
/// instead. An LX-pinned allocate is byte-granular end-to-end (`lbrInit_` in bytes → lxlu
/// register → LDSTU address), so writer-at-A / reader-at-A+16 is exactly expressible.
/// Bake-verified against dxp_standalone: the +16 lands in the compiled reader registers and
/// every HBM leg for the tensor vanishes.
#[derive(Clone, Debug)]
pub struct LxAlloc {
    /// Next free pin byte for CORE-LOCAL pins (starts at [`LX_PIN_BASE`]; bumps by each
    /// tensor's 128-aligned footprint so pinned tensors never overlap each other). It falls back
    /// only when a scratchpad plan's program has lowered and nothing was pinned above the plan's
    /// window ([`BundleLayout::release_lx_plan`]).
    pub next: u64,
    /// The highest [`Self::next`] has reached: every byte a core-local pin or a plan has held, over
    /// every program. The window's extent ([`BundleLayout::lx_window_bytes`]).
    pub peak: u64,
    /// The highest [`Self::next`] has reached since the program lowering now began
    /// ([`BundleLayout::lx_held_over`]): the top of the bytes that program holds ([`LiveHeldTop`]).
    held: u64,
    /// Next free byte for OP-LOCAL shared slots, bumping DOWN from [`LX_PIN_END`]. While programs
    /// lower, the two cursors never meet ([`lx_window_fits`]), so a chunk pin landing later in
    /// walk order can never eat a slot reserved earlier.
    pub next_down: u64,
    /// Sum of the op-local slot footprints reserved so far — the [`lx_window_fits`] term the
    /// allocator guard and the `lx_form` witness both read (one number, two consults).
    pub op_local_bytes: u64,
    /// The probability-part pins the chunk form mints BESIDE its gathers — the other
    /// core-local term of the `lx_form` witness's budget, recorded at the chunk's admission
    /// ([`BundleLayout::note_chunk_prob_pin_bytes`]) so the baked artifact carries it to the
    /// host's own `chunk_gather_index_table` read. RECORDED, not bumped: the mint itself bumps
    /// `next`; this is the number the ADMISSION budgeted, noted so the two arms cannot drift.
    pub prob_pin_bytes: u64,
    /// The shared slot's start address per footprint class (bytes) — one slot per class,
    /// every op-local pin of that class resolving to the same address ([`LxAlloc::next_down`]).
    pub op_local_slots: std::collections::BTreeMap<u64, u64>,
    /// Every name an op-local claim has asked a slot for ([`BundleLayout::synth_lx_op_local`]), with
    /// the ONE answer its first claim got ([`OpLocalSlot`]). A `Slotted` name is short-lived scratch
    /// whose def and use both live inside one assembly call, so same-class names share a slot under
    /// [`crate::emit::lx_op_local_pair`]'s construction. One map, so a name is never both, and never
    /// asked twice.
    pub op_local: std::collections::BTreeMap<String, OpLocalSlot>,
    /// Pinned byte address per synth name.
    pub map: std::collections::BTreeMap<String, u64>,
    /// Declared footprint (bytes) per name — the resolve-time window guard's bound. For a
    /// CORE-LOCAL tensor this is ONE core's slice, not the tensor.
    pub sizes: std::collections::BTreeMap<String, u64>,
    /// The names declared CORE-LOCAL ([`BundleLayout::synth_lx_core_local`]): each core holds only its
    /// own work slice at the pin, so they are readable only under the work division that wrote them —
    /// the one each binds ([`PinDivision`]).
    pub core_local: std::collections::BTreeMap<String, PinDivision>,
    /// The work division the first op to touch each core-local tensor used, as a comparable
    /// signature ([`BundleLayout::record_lx_division`]). Every later op must match it.
    pub divisions: std::collections::BTreeMap<String, String>,
    /// The WHOLE tensor's footprint for a core-local name the scratchpad plan declared
    /// ([`BundleLayout::synth_df`]) — the shape the width laws read off an HBM synthetic's
    /// [`SynthAlloc::sizes`], so a tensor's residency never changes the width an op sweeps it at.
    pub full_sizes: std::collections::BTreeMap<String, u64>,
}
/// The one answer an op-local name's first claim got, which every later claim of the name reads —
/// so the bake's declare pass and its real pass lower one norm in one form, however the window has
/// filled between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpLocalSlot {
    /// The name holds its class's shared slot.
    Slotted,
    /// The class's slot did not fit the window: the name holds none.
    Declined,
}

impl Default for LxAlloc {
    fn default() -> Self {
        LxAlloc {
            next: LX_PIN_BASE,
            peak: LX_PIN_BASE,
            held: LX_PIN_BASE,
            next_down: LX_PIN_END,
            op_local_bytes: 0,
            prob_pin_bytes: 0,
            op_local_slots: std::collections::BTreeMap::new(),
            op_local: std::collections::BTreeMap::new(),
            map: std::collections::BTreeMap::new(),
            sizes: std::collections::BTreeMap::new(),
            core_local: std::collections::BTreeMap::new(),
            divisions: std::collections::BTreeMap::new(),
            full_sizes: std::collections::BTreeMap::new(),
        }
    }
}

/// ⭐ ONE PROGRAM's op-local LX scope — created ONCE per program by the lowering door that lowers it,
/// and handed `&mut` to every op-local claim ([`BundleLayout::claim_op_local`]) the program makes.
/// It records the footprint classes the program has already pinned, so a second same-class claim in
/// one program finds the slot taken. Its one constructor is crate-private, called by the door that
/// lowers one program (`whole_function::lower_function_folded`, the per-op rmsnorm door), so a scope
/// is never carried across two programs and no caller outside the crate can mint one:
/// ```compile_fail,E0624
/// let _ = ktir_superdsc::placement::LxScope::program(); // E0624: private associated function
/// ```
///
/// ⚖️ WHY THE TAKEN SLOT IS A MAP AND NOT A MOVED VALUE. A class is a pin's 128-aligned footprint
/// in bytes, derived from the pin's dims, so the class SET is known only when the bake lowers the
/// program — it cannot be one `ClassSlot` field per class for the compiler to move. The claim's answer is therefore read at `#[forward]` expansion, and a
/// claim that finds its slot taken holds no pin.
#[derive(Debug)]
pub struct LxScope {
    classes: std::collections::BTreeMap<OpLocalClass, String>,
}

/// ⭐ THE LOWEST OP-LOCAL SLOT LIVE OVER A SPAN OF PROGRAMS — the LX byte a value living over that
/// span must stay below. An op-local slot holds its pin only inside the programs that claim it
/// ([`LxScope`]), so over a span whose programs touch no slot the floor is [`LX_PIN_END`], and a
/// value kept there may use bytes a slot holds in other programs. Minted only from a program's own
/// pins ([`Self::of_program`]) and narrowed only by [`Self::min`], so no caller names a raw address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveSlotFloor(u64);

impl LiveSlotFloor {
    /// The floor over no program: the window's end.
    pub const OPEN: LiveSlotFloor = LiveSlotFloor(LX_PIN_END);

    /// The floor one program sets: the lowest slot among the op-local pins it touches.
    pub fn of_program(layout: &BundleLayout, touched: impl IntoIterator<Item = PlaceId>) -> Self {
        touched
            .into_iter()
            .filter_map(|id| layout.lx_op_local_slot(id))
            .fold(Self::OPEN, |f, slot| Self(f.0.min(slot)))
    }

    /// The floor over two spans together.
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }
}

/// ⭐ THE TOP OF THE LX BYTES ONE PROGRAM HOLDS from [`LX_PIN_BASE`] — every core-local pin
/// declared before or while it lowers (they are never handed back) and its own scratchpad plan's
/// window. Minted only by measuring the program as it lowers ([`BundleLayout::lx_held_over`]), so
/// no caller names a raw address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveHeldTop(u64);

/// ⭐ THE LX BYTES A VALUE LIVING OVER A SPAN OF PROGRAMS MAY HOLD — above every byte a program of
/// the span holds ([`LiveHeldTop`]) and below every op-local slot one of them holds
/// ([`LiveSlotFloor`]). A program's plan and a slot hold their bytes only while their own program
/// runs, so a value over a span leaves alone only what that span's programs hold, never every byte
/// some program of the layout once held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBand {
    low: u64,
    high: u64,
}

impl LiveBand {
    /// The band over no program: the whole pin window.
    pub const OPEN: LiveBand = LiveBand {
        low: LX_PIN_BASE,
        high: LX_PIN_END,
    };

    /// The band one program leaves a value living over it.
    pub fn of_program(held: LiveHeldTop, floor: LiveSlotFloor) -> Self {
        Self {
            low: held.0,
            high: floor.0,
        }
    }

    /// The band over two spans together.
    pub fn join(self, other: Self) -> Self {
        Self {
            low: self.low.max(other.low),
            high: self.high.min(other.high),
        }
    }

    /// Its bytes, from a pin-aligned start; empty where the span's programs hold them all.
    pub fn bytes(self) -> std::ops::Range<u64> {
        align128(self.low)..self.high
    }
}

/// An op-local pin's FOOTPRINT CLASS: its fp16 footprint, 128-aligned, in bytes. Every pin of one
/// class shares one slot, and a program holds at most one pin of a class. Computed once per pin, by
/// [`OpLocalClass::of`], so the slot ([`BundleLayout::synth_lx_op_local`]) and the program's rule
/// ([`LxScope`]) cannot key on different footprints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OpLocalClass(u64);

/// ⭐ AN OP-LOCAL PIN ITS PROGRAM HOLDS — the pin's operand spelling and its one shape, minted only
/// by [`BundleLayout::claim_op_local`] once the pin's class has its slot, and opened only by
/// [`crate::emit::lx_op_local_pair`], which builds the pin's writer and reader from it. Its fields
/// are private, so no other code reads the spelling or holds a pin it did not claim.
#[derive(Debug)]
pub struct ClaimedPin {
    name: String,
    shape: OpLocalShape,
}

impl ClaimedPin {
    /// The pin's spelling and shape, for the pair that writes and reads it.
    pub(crate) fn into_parts(self) -> (String, OpLocalShape) {
        (self.name, self.shape)
    }
}

/// An op-local pin's SHAPE: `rows` one-stick fp16 rows — the per-row scalar an op chain writes and
/// reads back (the rmsnorm `rinv`). `rows` is non-zero by construction, so the footprint is at
/// least one stick and its class is positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpLocalShape {
    rows: crate::sdsc_abstract::RowCount,
}

impl OpLocalShape {
    /// `rows` one-stick rows; `None` for no row.
    pub const fn rows_of_one_stick(rows: crate::sdsc_abstract::RowCount) -> Option<OpLocalShape> {
        if rows.get() == 0 {
            None
        } else {
            Some(OpLocalShape { rows })
        }
    }

    /// The pin's row count.
    pub const fn rows(self) -> u32 {
        self.rows.get()
    }

    /// The pin's rows, with the dim they are the value of.
    pub const fn row_count(self) -> crate::sdsc_abstract::RowCount {
        self.rows
    }

    /// The pin's width, one fp16 stick.
    pub const fn cols(self) -> u32 {
        crate::sdsc_abstract::POOL_STICK
    }
}

impl OpLocalClass {
    /// The class of a pin of shape `shape`: its fp16 footprint, 128-aligned — `rows` one-stick
    /// rows of `Df::Fp16`, so at least one 128-byte stick, with no floor: `rows` is non-zero by type.
    fn of(shape: OpLocalShape) -> OpLocalClass {
        let stick_bytes = u64::from(shape.cols()) * u64::from(Df::Fp16.word_length());
        OpLocalClass(align128(u64::from(shape.rows.get()) * stick_bytes))
    }

    /// The class's footprint in bytes — the slot every pin of it shares.
    pub fn bytes(self) -> u64 {
        self.0
    }
}

impl LxScope {
    /// The scope of one program's lowering — minted only by the door that lowers that program.
    pub(crate) fn program() -> LxScope {
        LxScope {
            classes: std::collections::BTreeMap::new(),
        }
    }

    /// A program's scope for a fixture that lowers a body without its door. Test builds only.
    #[cfg(feature = "test-support")]
    pub fn for_test() -> LxScope {
        LxScope::program()
    }
}

/// Where the scratchpad plan pins one tensor ([`BundleLayout::lx_planned`]): one core's slice of it,
/// `per_core` bytes, at the LX byte address `at`, the same on every core. Two planned tensors live at
/// disjoint times may share bytes, as torch-spyre's placement lets them ([`crate::emit::lx_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LxPin {
    pub per_core: u64,
    pub at: u64,
    pub binds: PinDivision,
}

/// ⭐ THE DIVISION A CORE-LOCAL PIN BINDS — what touching it does to an elementwise op under the law
/// ([`crate::work::EwDivision::resolve`]). Core `c`'s slice is whatever core `c`'s producer wrote, so
/// every op touching a pin divides as the pin was laid out ([`BundleLayout::record_lx_division`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinDivision {
    /// Laid out rows first: every elementwise op under the law that touches it divides rows first, as
    /// the row reductions beside it do — a form's pin, a program plan's, and a bundle value whose ops
    /// agree on no other division.
    RowsFirst,
    /// Laid out under the division its ops' law takes without it: touching it changes no op's
    /// division, so keeping it only removes its HBM round trip.
    Own,
}

/// The bytes one scratchpad plan holds in the core-local pin window, `[base, end)`: reserved before
/// its program lowers ([`BundleLayout::reserve_lx_plan`]) and handed back after it has
/// ([`BundleLayout::release_lx_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct LxPlanWindow {
    base: u64,
    end: u64,
}

impl LxPlanWindow {
    /// The window's first byte: a planned tensor's pin is this plus its offset in the plan.
    pub const fn base(self) -> u64 {
        self.base
    }
}

/// How the scratchpad plan divides a program ([`BundleLayout::lx_division`]) — the two
/// divisions torch-spyre's compiled walks take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkDivision {
    /// The walk's batched contractions split by batch, `batches` of them of `rows` rows each, each
    /// batch's rows into `chunks` contiguous runs, one run a core.
    /// - One chunk is the decode trip: all-heads contractions, each core's kernel in its LX.
    /// - More is the grouped expert trip: each batch's kernel read from HBM by the cores of its rows.
    Batches {
        batches: u32,
        rows: u32,
        chunks: std::num::NonZeroU32,
    },
    /// The walk's per-head rows held query-row-major (row `p·heads + h`) and split into `chunks`
    /// contiguous runs, one a core: its prompt trip (contractions split by rows, every core reading
    /// one shared kernel per query head from HBM).
    HeadsInner { chunks: u32 },
}

impl WalkDivision {
    /// The row groups the walk's elementwise and reduce ops divide into.
    pub const fn row_groups(self) -> u32 {
        match self {
            WalkDivision::Batches {
                batches, chunks, ..
            } => batches * chunks.get(),
            WalkDivision::HeadsInner { chunks } => chunks,
        }
    }

    /// The row runs each batch's rows split into when this divides the walk by a batched
    /// contraction's own `batch` batches, one batch a core group ([`WalkDivision::Batches`]); `None`
    /// otherwise.
    pub const fn batch_runs(self, batch: u32) -> Option<std::num::NonZeroU32> {
        match self {
            WalkDivision::Batches {
                batches, chunks, ..
            } if batches == batch => Some(chunks),
            WalkDivision::Batches { .. } | WalkDivision::HeadsInner { .. } => None,
        }
    }

    /// Whether the walk's batched transposes and contractions over `batch` batches each run as ONE
    /// op: the decode trip's, one batch a core, and the prompt trip's, every batch on every core.
    pub const fn one_op_over(self, batch: u32) -> bool {
        match self {
            WalkDivision::Batches { .. } => self.batch_runs(batch).is_some(),
            WalkDivision::HeadsInner { .. } => true,
        }
    }
}

/// Where a lane-for-lane op's result is placed ([`BundleLayout::result_placement`]) — a placement,
/// so the scratchpad plan's to choose ([`crate::emit::lx_plan`]), never a law of the op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResultPlacement {
    /// Every result in a buffer of its own: the tree's placement.
    #[default]
    Minted,
    /// A result written over a lane operand it reads for the last time, where the two share one
    /// frame: the operand's bytes are dead once the op has read each lane, so the result takes its
    /// buffer and no further value is placed.
    OverDyingOperand,
}

/// ⭐ WHETHER A CORE-LOCAL TENSOR TAKES THIS WINDOW. Each core's slice sits at the pin, so the views
/// into it are the whole tensor and whole stick planes of its rows: a STICK-PLANE window sits at that
/// plane of every core's slice (`emit::stick_plane`), which the read law bounds by the pin. The law
/// [`BundleLayout::check_window`] refuses a core-local operand by, and the scratchpad probe logs a
/// tensor by, so no plan keeps in LX a tensor some op windows otherwise.
///
/// ⭐ A ROW BLOCK OF A ONE-STICK TENSOR IS A PLANE TOO. One stick wide, a stick-major tensor's bytes
/// are its rows in order, so a window of whole rows at a whole-row offset is the same kind of view a
/// stick plane is: the tensor cut into equal blocks of `rows` rows, the window block
/// `off / (rows · stick)` of them. Each core holding every block's share of its rows holds that
/// block's share at block · per-core rows · stick into its slice — the offset `emit::stick_plane`
/// computes from the op's own division, which the core-local read law then holds every op of the
/// tensor to.
fn core_local_window(layout: StickLayout, off_elems: u64, rows: u32, cols: u32) -> bool {
    let stick = layout.df.elems_per_stick() as u64;
    let plane = u64::from(layout.rows as u32) * stick;
    let plane_window = layout.kind == StickKind::RowBlocked
        && rows as usize == layout.rows
        && off_elems.is_multiple_of(plane.max(1));
    let block = u64::from(rows) * stick;
    let row_block = layout.kind == StickKind::RowBlocked
        && layout.cols as u64 == stick
        && cols as u64 == stick
        && rows > 0
        && (layout.rows as u64).is_multiple_of(u64::from(rows))
        && off_elems.is_multiple_of(block);
    off_elems == 0 || plane_window || row_block
}

/// One probe of the scratchpad planner ([`BundleLayout::lx_probe`]): the lowering it runs takes every
/// candidate as a pin binding `binds`, and `log` is how each op then slices each tensor. `offers` is
/// whether an op of the lowering offered its writer's division and was declined
/// ([`BundleLayout::ew_writer`]): the plan probes taking the offers only for a program that made one.
#[derive(Clone, Debug)]
pub struct LxProbe {
    pub binds: PinDivision,
    pub log: Vec<LxTouch>,
    pub offers: WriterOffers,
}

impl LxProbe {
    /// A probe whose candidates bind `binds`, with nothing logged and no offer seen yet.
    pub fn binding(binds: PinDivision) -> LxProbe {
        LxProbe {
            binds,
            log: Vec::new(),
            offers: WriterOffers::None,
        }
    }
}

/// Whether a probed lowering's ops offered their writers' divisions ([`crate::work::EwDivision::Writer`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterOffers {
    None,
    Made,
}

/// Whether a program's elementwise ops take the divisions their writers offer
/// ([`BundleLayout::lx_writers`]) — the scratchpad plan's choice, with its row groups
/// ([`BundleLayout::lx_division`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WriterDivision {
    /// Every op divides by the law, offer or none.
    #[default]
    Declined,
    /// An op offering its writer's division takes it.
    Taken,
}

/// One op's touch of one tensor, as the planner's probe records it ([`BundleLayout::lx_probe`]): how
/// the op hands the tensor out to its cores, or why it cannot share it core-locally at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LxTouch {
    pub op: String,
    pub tensor: String,
    pub share: LxShare,
}

/// How one op slices one tensor across its cores — the planner's whole view of an op
/// ([`crate::emit::lx_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LxShare {
    /// Core `c` holds `bytes` of the tensor starting at element `corners[c]` of its device layout —
    /// the signature the core-local read law compares ([`BundleLayout::record_lx_division`]).
    Slices { bytes: u64, corners: Vec<u64> },
    /// The op walks the tensor a trip at a time, and a pin holds one slice.
    TimeTiled,
    /// The op reads the tensor's words as indices, or reads it through them.
    Indirect,
    /// The op views the tensor from an offset — part of it (torch-spyre's "partial/offset read"). A
    /// core-local tensor's slices all start at its pin, so no view into it has an offset to take.
    Partial,
    /// The op views the tensor with a pitch — a gap between its rows — and no LX view carries one
    /// ([`crate::superdsc_opspec::Allocation`]'s back-gap law): the tensor lives in HBM.
    Pitched,
    /// The op's form needs the tensor core-local — an all-heads contraction's kernel, which the
    /// reference keeps in each core's LX and which faults read from HBM per core. A plan that does not
    /// keep it there cannot take the form ([`crate::emit::lx_plan`]).
    Required,
}

/// ⭐⭐ THE ONE PIN-WINDOW BUDGET — the single place the window's arithmetic lives. Both
/// regions of the pin window are summed here and nowhere else: core-local chunk pins bump
/// UP from [`LX_PIN_BASE`], op-local shared slots bump DOWN from [`LX_PIN_END`], and the
/// window holds exactly when the two never meet. Every guard consults THIS function — the
/// allocator's per-declaration asserts (below) with the live cursor state, and the
/// `ChunkScratch::lx_form` admission witness with the chunk's would-be bytes — so the
/// witness can never admit a form the allocator would refuse: one law, two readers,
/// zero drift (#645's ruling 4).
pub const fn lx_window_fits(core_local_bytes: u64, op_local_slot_bytes: u64) -> bool {
    LX_PIN_BASE + core_local_bytes + op_local_slot_bytes <= LX_PIN_END
}

/// Footprint (bytes) of a synth tensor with shape `dims` (outermost→innermost; the inner dim
/// is the stick axis, padded up to the dtype's stick-elem multiple). The allocator reserves THIS —
/// the tensor's true size — not a single per-op view (which under-reserved multi-head tensors → HBM
/// overlap). The dtype is the tensor's typed [`Df`]: fp32 split-K merge partials are 4-byte /
/// 32-elem-stick, fp8/int8 are 1-byte / 128-elem-stick (½ fp16), everything else fp16 (2-byte /
/// 64-elem-stick). INERT for fp16 (the working 1318-emit build is unchanged).
pub fn synth_footprint_bytes(dims: &[u32], df: Df) -> u64 {
    let stick_elems = df.elems_per_stick();
    let word_length = df.word_length();
    let inner = dims.last().copied().unwrap_or(stick_elems);
    // ⭐ AN fp32 ROW HOLDS THE WIDTH A POINTWISE OP SWEEPS IT AT — whole pointwise units
    // ([`crate::work::DeviceWidth::pointwise_unit`]), two fp32 sticks for a row narrower than 64
    // lanes. A `[·, 1]` column is read lane 0 per row (the per-row law) and holds its one stick.
    let unit = match df {
        Df::Fp32 if inner > 1 => crate::work::DeviceWidth::pointwise_unit(df),
        _ => stick_elems,
    };
    let inner_stick = inner.div_ceil(unit) * unit;
    // The product of the outer dims (1 for a rank-1 tensor). A zero outer dim is a zero-byte
    // tensor, which the allocator's door refuses — never rounded up to one row.
    let outer: u64 = dims
        .iter()
        .rev()
        .skip(1)
        .map(|&d| d as u64)
        .product::<u64>();
    outer * inner_stick as u64 * word_length as u64
}

/// The FLIT — the device's own granularity, 128 B (`runtime_operation.hpp:365`): every
/// placement base sits on this grid and every device length is a multiple of it.
pub const FLIT_BYTES: u64 = 128;

/// Round `n` up to a [`FLIT_BYTES`] boundary. This is the ACTUAL primitive the segment `pack`
/// closure advances every tensor base by; `pub` so the SegLayout island's Kani proof
/// (`align128_emitter_equals_model`) can assert the on-card packing rests on the proven round-up.
pub fn align128(n: u64) -> u64 {
    (n + FLIT_BYTES - 1) & !(FLIT_BYTES - 1)
}

/// ⭐ A PLACEMENT BASE — a byte offset ON THE [`FLIT_BYTES`] GRID. The device address of a
/// placement is written in flits, so a base off the grid would TRUNCATE on the card; the
/// type makes that unconstructible: the one mint ([`FlitOffset::new`], taken by every
/// placement allocator) refuses an off-grid base at the bake, so no card DMA alignment
/// error and no load-time alignment check can exist — the law is stated once, here, as a
/// type, not in a doc comment on the offset nor re-derived where the offset is spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(transparent)]
pub struct FlitOffset(u64);

impl FlitOffset {
    /// The one mint: an offset already on the flit grid, or `None`.
    pub const fn new(raw: u64) -> Option<Self> {
        if raw.is_multiple_of(FLIT_BYTES) {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// [`Self::new`] with the bake's own refusal — a base off the grid is a placement-pass
    /// defect the bake names the moment it is minted, never a card incident an hour later.
    /// `const` so a baked placement row states it in the `static` the card reads: the refusal
    /// is a build error of the model that bakes it.
    pub const fn mint(raw: u64) -> Self {
        match Self::new(raw) {
            Some(o) => o,
            // A plain literal: a const mint (the baked `static` rows) cannot format. The grid
            // is FLIT_BYTES; the base is the `raw` this was called with.
            None => panic!("a placement base is off the FLIT_BYTES flit grid"),
        }
    }

    /// The offset as raw bytes — the spelling of every address arithmetic on a placement base.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Mint a synthetic's operand SPELLING and record its identity with the layout in one step.
///
/// Every `{tensor}_{role}` name goes through here, so `resolve_seg_base` can recover the identity
/// by LOOKUP. Minting and registering are one call because a name minted without being registered
/// is exactly the case the parse used to paper over.
pub fn syn(layout: Option<&BundleLayout>, id: impl Into<SynthId>) -> String {
    let id: SynthId = id.into();
    let n = id.to_string();
    if let Some(l) = layout {
        l.ids.borrow_mut().insert(n.clone(), id.place());
    }
    n
}

/// Door 1 of the window mints — the DECLARED-SHAPE bound, on the operand facts (name + declared
/// [`StickLayout`]) rather than a handle. Shared by [`BundleLayout::check_window`] (which adds the
/// placement door) and the pointwise family's operand mint, whose callers hold handles but no
/// `BundleLayout` (every unit test; the gate probes). `off_elems` and the extents are ELEMENTS of
/// the operand's own `df`.
pub(crate) fn window_fits_declared(
    name: &str,
    layout: StickLayout,
    off_elems: u64,
    rows: u32,
    cols: u32,
    what: &str,
) -> Result<(), String> {
    let shape_elems = layout.rows as u64 * layout.cols as u64;
    let end_elems = off_elems + rows as u64 * cols as u64;
    if end_elems > shape_elems {
        return Err(format!(
            "{what}: the operand window [{off_elems}, {end_elems}) (elements) of '{name}' \
             runs past the end its handle declares — {rows}×{cols} = {shape_elems} elements \
             at {:?}. An op that sweeps past its own tensor is a defect in the computation \
             that produced this offset; it cannot compile.",
            layout.df,
        ));
    }
    Ok(())
}

/// ⭐ A LAYOUT'S IDENTITY, HASHED AS THE VALUE IT IS: every field a bundle's placements and its
/// serialized plan state, each in its own type (a float as its bits). The exhaustive destructure is
/// the guard: a field added to the layout names itself here or does not compile, so no field the
/// plan carries can be left out of the bundle's fingerprint. The interior-mutable working state
/// (the name table, the cursors, the planner's probe and plan, the arrangement authority) is the
/// lowering's scratch, not the plan, and is not hashed — as the serialized plan never carried it.
impl std::hash::Hash for BundleLayout {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let BundleLayout {
            placements,
            ids: _,
            inter_cursor: _,
            segment_bytes,
            weight_bank_bytes,
            kv_bank_bytes,
            kv_block_banks: _,
            weight_tail,
            // The world's fact, not this bundle's plan: the arena sizes the region a session
            // allocates, and no program or placement of the bundle reads it.
            world_scratch: _,
            kernel_weights,
            scalarmul_scales,
            weight_scale_folds,
            rope_class_hds,
            attn_class_hds,
            synth,
            held,
            lx: _,
            lx_planned: _,
            lx_probe: _,
            lx_division: _,
            lx_writers: _,
            result_placement: _,
            lx_floor: _,
            arrangements: _,
            row_orders: _,
            kv_request_stride_bytes,
            num_sources,
            resident_source_tids,
            frames: _,
        } = self;
        placements.hash(h);
        segment_bytes.hash(h);
        weight_bank_bytes.hash(h);
        kv_bank_bytes.hash(h);
        weight_tail.hash(h);
        kernel_weights.hash(h);
        for s in scalarmul_scales {
            s.to_bits().hash(h);
        }
        for (tid, m) in weight_scale_folds {
            (tid, m.to_bits()).hash(h);
        }
        rope_class_hds.hash(h);
        attn_class_hds.hash(h);
        synth.borrow().hash(h);
        held.borrow().hash(h);
        kv_request_stride_bytes.hash(h);
        num_sources.hash(h);
        resident_source_tids.hash(h);
    }
}

impl BundleLayout {
    /// The identity behind an emitted operand's spelling, or `None` if nothing minted it.
    pub fn id_of(&self, name: &str) -> Option<PlaceId> {
        self.ids.borrow().get(name).copied()
    }

    /// ⭐ THE P TABLE A ROPE OF HEAD DIM `hd` READS — its class's tid off [`Self::rope_class_hds`]
    /// ([`rope_p_class_tid`](crate::reserved_tids::rope_p_class_tid) of its index), or `None` when
    /// the registry holds no class for it. The ONE class ↔ tid resolution on the emitting side: the
    /// rope's lowering asks it for a rotate whose lane factor reads a table, and for no other.
    pub fn rope_p_tid(&self, hd: u32) -> Option<u32> {
        self.rope_class_hds
            .iter()
            .position(|&h| h == hd)
            .map(crate::reserved_tids::rope_p_class_tid)
    }

    /// ⭐⭐⭐ THE PLACEMENT-AUTHORITY MINT — a [`Win`] over a tensor THIS layout places.
    ///
    /// Closes the class the bake-time guard could only catch late: an operand's offset and its
    /// name arriving from different laws and sweeping past the tensor they name (the windowed
    /// matmul that read 1/8 past its own tensor; the pad law that swept 512 columns out of a
    /// 64-column window). Identity, offset and extents are minted as ONE value here, checked
    /// against BOTH bounds at expansion time — a refusal is a `cargo build` failure:
    ///
    /// 1. THE DECLARED SHAPE — the handle's own [`StickLayout`] (`rows × cols` at its `df`): a
    ///    window whose `off + rows·cols` runs past the tensor's own element count is an `Err`.
    /// 2. THE PLACEMENT FOOTPRINT — resolved by NAME exactly the way `resolve_seg_base` resolves
    ///    it at bake (LX pin → `Act` placement → declared synth), against the same `align128`
    ///    granule, so the mint and the bake-time guard can never disagree about where a tensor
    ///    ends. A window past the footprint is an `Err` naming the segment it would alias.
    ///
    /// And a placement SMALLER than the tensor's declared shape is itself an `Err`: the two
    /// authorities disagree about the tensor, and every window over it is suspect — caught even
    /// when the window itself fits both.
    ///
    /// `what` names the computation the window is for (op + operand role); every refusal carries
    /// it with the offset, the extents and the bound it exceeded, so a failed build names the
    /// defect, not just the number.
    pub fn win<'a, K: KindTag>(
        &self,
        stk: &'a Stk<K>,
        off: DevOff,
        rows: u32,
        cols: u32,
        what: &str,
    ) -> Result<Win<'a, K>, String> {
        self.check_window(
            stk.name(),
            stk.layout(),
            off.into_raw_elems() as u64,
            rows,
            cols,
            what,
        )?;
        Ok(Win::minted(stk, off, rows, cols))
    }

    /// ⭐ The placement-authority CHECK behind [`Self::win`], on the operand FACTS — the handle's
    /// name and declared [`StickLayout`] — instead of the handle itself. For the kind-erased
    /// operand lists the pointwise family lowers ([`crate::emit::EwOperand`]): one slice holds
    /// many layout kinds, so none of them can mint a kind-tagged [`Win`], but every one of them
    /// runs the SAME two doors against the same numbers. A facts-checked operand and a
    /// handle-minted window can never disagree about where a tensor ends.
    pub(crate) fn check_window(
        &self,
        name: &str,
        layout: StickLayout,
        off_elems: u64,
        rows: u32,
        cols: u32,
        what: &str,
    ) -> Result<(), String> {
        let word = layout.df.word_length() as u64;
        let shape_elems = layout.rows as u64 * layout.cols as u64;
        let shape_bytes = shape_elems * word;
        let end_elems = off_elems + rows as u64 * cols as u64;
        let end_bytes = end_elems * word;
        // 1. THE DECLARED SHAPE — the window fits the tensor the HANDLE declares.
        window_fits_declared(name, layout, off_elems, rows, cols, what)?;
        // The scratchpad probe reads the core-local window law here, where it is stated: a tensor
        // some op windows in a way no core-local tensor takes is no candidate for LX.
        let core_local_view = core_local_window(layout, off_elems, rows, cols);
        if !core_local_view {
            self.note_lx_touch(what, name, LxShare::Partial);
        }
        // 2. THE PLACEMENT FOOTPRINT — `resolve_seg_base`'s three arms, same numbers, so the mint
        //    and the bake-time guard read ONE window model.
        if let Some((_pin, fp)) = self.lx_pin(name) {
            // A CORE-LOCAL tensor's pin holds ONE core's slice, so the whole-operand window is
            // not its bound (`core_local_reads_agree` checks the per-core slice against it) and
            // its declared shape may be the full tensor's — the same early return the bake-time
            // guard takes. But it has no addressable offset: every core's slice starts AT the pin.
            if self.lx_core_local(name) {
                if !core_local_view {
                    return Err(format!(
                        "{what}: core-local LX tensor '{name}' windowed at element {off_elems} — \
                         each core's slice sits at the pin, and only a whole stick plane of its \
                         rows is a view into it"
                    ));
                }
                return Ok(());
            }
            if end_bytes > fp {
                return Err(format!(
                    "{what}: the operand window [{off_elems}, {end_elems}) = {end_bytes}B of \
                     '{name}' exceeds its pinned-LX footprint {fp}B — the sweep would run past \
                     the pin into the next pinned intermediate. Fix the declared shape \
                     (`BundleLayout::synth_lx_op_local`) or the op's view/extents."
                ));
            }
            if fp < shape_bytes {
                return Err(format!(
                    "{what}: '{name}' is pinned in LX at {fp}B but its handle declares \
                     {rows}×{cols} = {shape_bytes}B — a pin smaller than the tensor's own \
                     declared shape. The layout and the handle disagree about this tensor."
                ));
            }
            return Ok(());
        }
        // A real caller-bound buffer → its global placement. The id comes from the layout's own
        // mint table, NOT from picking the digits back out of the spelling.
        if let Some(PlaceId::Act(tid)) = self.id_of(name)
            && let Some(p) = self.placements.get(&tid)
        {
            let fp = align128(p.size).max(128);
            if end_bytes > fp {
                return Err(format!(
                    "{what}: the operand window [{off_elems}, {end_elems}) = {end_bytes}B of \
                     '{name}' (t{tid}) exceeds its placement footprint {fp}B (seg{}) — the sweep \
                     addresses PAST its own tensor and would alias whatever is placed next. The \
                     offset arithmetic and the placement must come from the SAME layout \
                     authority.",
                    p.segment
                ));
            }
            if fp < shape_bytes {
                return Err(format!(
                    "{what}: '{name}' (t{tid}) is placed at {fp}B but its handle declares \
                     {rows}×{cols} = {shape_bytes}B at {:?} — a placement smaller than the \
                     tensor's own declared shape. The layout and the handle disagree about this \
                     tensor; every window over it is suspect.",
                    layout.df,
                ));
            }
            return Ok(());
        }
        // A MINTED tensor (a synthetic or a held placement) — declared or refused; the mint never
        // allocates.
        match self.minted(name).map(|m| m.bytes) {
            None => Err(format!(
                "{what}: '{name}' is windowed but was never declared to the layout. Every \
                 intermediate is known at bake — declare it with `BundleLayout::synth(id, dims)` \
                 at the site that mints the name."
            )),
            Some(fp) => {
                if end_bytes > fp {
                    return Err(format!(
                        "{what}: the operand window [{off_elems}, {end_elems}) = {end_bytes}B of \
                         '{name}' exceeds its declared footprint {fp}B — the sweep would run \
                         past the tensor into the next one. Fix the declared shape \
                         (`BundleLayout::synth` / `BundleLayout::held`) or the op's view/extents."
                    ));
                }
                if fp < shape_bytes {
                    return Err(format!(
                        "{what}: '{name}' is declared at {fp}B but its handle declares \
                         {rows}×{cols} = {shape_bytes}B — a declaration smaller than the \
                         tensor's own declared shape. The layout and the handle disagree about \
                         this tensor."
                    ));
                }
                Ok(())
            }
        }
    }

    /// ⭐ THE `[hd, hd]` IDENTITY TABLE an attention class of head dim `hd` reads — its tid from this
    /// bundle's [`Self::attn_class_hds`] registry, the one lookup every identity-kernel copy (krep/vrep,
    /// the KV cache write, the query group re-layout) resolves through. `None` when `hd` is not one of
    /// the tape's attention classes — a registry desync each caller refuses at build.
    pub fn identity_tid_of_class(&self, hd: u32) -> Option<u32> {
        self.attn_class_hds
            .iter()
            .position(|&h| h == hd)
            .map(crate::reserved_tids::identity_class_tid)
    }

    /// Mint the NEXT intermediate tid — bundle-unique by construction. First call seeds the
    /// cursor above the highest non-reserved placement id in the whole bundle (reserved tids
    /// are the const tables and are skipped, never landed on); every later call advances
    /// monotonically. `floor` is the caller's node-derived bound: the returned tid is at or
    /// above it, so a node whose bindings sit above the current cursor still mints clear of
    /// its own tensors too. See [`Self::inter_cursor`] for why the seed is bundle-wide.
    pub fn take_inter_tid(&self, floor: u32) -> u32 {
        let mut cur = match self.inter_cursor.get() {
            Some(c) => c,
            None => {
                let above_places = self
                    .placements
                    .keys()
                    .copied()
                    .filter(|t| !crate::reserved_tids::is_reserved(*t))
                    .max()
                    .map_or(0, |m| m + 1);
                above_places.max(floor)
            }
        };
        if cur < floor {
            cur = floor;
        }
        while crate::reserved_tids::is_reserved(cur) {
            cur += 1;
        }
        let tid = cur;
        self.inter_cursor.set(Some(cur + 1));
        tid
    }

    /// Declare a SYNTHETIC intermediate at its FULL shape (`dims`, outermost→innermost),
    /// reserving its true footprint in the Intermediate-segment allocator UP FRONT. The tensor
    /// then OWNS its shape: a later per-head write at offset h·stride cannot land on the next
    /// synthetic (no under-reservation), and `resolve_seg_base` turns any access beyond the
    /// footprint into a `cargo build` Err (the typed-shape contract). Idempotent per name.
    ///
    /// This is the principled replacement for the old bump allocator that sized each synthetic
    /// from its FIRST op's per-op view (ONE head) — which aliased sp/spprod/mxp on-card and
    /// produced the garbage attention. The shape is now part of the tensor, not guessed per-op.
    pub fn synth(&self, id: impl Into<SynthId>, dims: &[u32]) {
        self.synth_df(id, dims, Df::Fp16);
    }

    /// [`synth`](Self::synth) for a NON-fp16 intermediate — the packed fp8/int8 (1-byte / 128-stick)
    /// or fp32-merge (4-byte / 32-stick) tensors. The footprint is reserved at the given [`Df`]'s true
    /// width, so a fp8 activation reserves HALF the fp16 bytes (the residency win) — not a name-suffix
    /// guess. `synth(name, dims)` is exactly `synth_df(name, dims, Df::Fp16)`.
    ///
    /// ⭐ A PLANNED id ([`Self::lx_planned`]) is declared core-local in LX instead, at its planned
    /// pin: the scratchpad plan's one point of effect on the lowering.
    pub fn synth_df(&self, id: impl Into<SynthId>, dims: &[u32], df: Df) {
        let id: SynthId = id.into();
        let planned = self.lx_planned.borrow().get(&id.place()).copied();
        match planned {
            Some(pin) => {
                self.synth_lx_planned(id, pin);
                self.lx
                    .borrow_mut()
                    .full_sizes
                    .insert(id.to_string(), synth_footprint_bytes(dims, df));
            }
            None => self.synth_bytes(id, synth_footprint_bytes(dims, df)),
        }
    }

    /// The whole footprint of a core-local tensor the scratchpad plan declared ([`LxAlloc::full_sizes`]).
    pub fn lx_full_size(&self, name: &str) -> Option<u64> {
        self.lx.borrow().full_sizes.get(name).copied()
    }

    /// Whether a pointwise op over `names` (its output and inputs) divides as a core-local op does:
    /// when one of them is a pin binding rows first ([`PinDivision::RowsFirst`]), or while a probe
    /// for such pins runs ([`Self::lx_probe`]), which must see the division the op takes once one is.
    /// A pin binding its ops' own division ([`PinDivision::Own`]) leaves the op's division as it is.
    pub fn pointwise_core_local<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> bool {
        let rows_first = Some(PinDivision::RowsFirst);
        self.lx_probe.borrow().as_ref().map(|p| p.binds) == rows_first
            || names
                .into_iter()
                .any(|n| self.lx.borrow().core_local.get(n).copied() == rows_first)
    }

    /// The division an elementwise op under the law takes: the scratchpad plan's row groups while it
    /// is in force ([`Self::lx_division`]) — its batches, where the plan divides a grouped trip's
    /// batches into row runs, so an op over the trip's batches numbers its cores as the trip's
    /// contractions do — else the law's own resolution.
    pub fn ew_law(&self, stick_major: bool, core_local: bool) -> crate::work::EwDivision {
        match self.lx_division.get() {
            Some(d) => crate::work::TripBatches::of(d).map_or(
                crate::work::EwDivision::Groups(d.row_groups()),
                crate::work::EwDivision::Batches,
            ),
            None => crate::work::EwDivision::Law.resolve(stick_major, core_local),
        }
    }

    /// The division an elementwise op offering its writer's split `w` takes: that split while its
    /// program is lowered under a plan that takes the offers ([`Self::lx_writers`]), `None` — the
    /// law's ([`Self::ew_law`]) — otherwise. A declined offer is noted on a running probe, so the
    /// plan knows this program has one to probe ([`LxProbe::offers`]).
    pub fn ew_writer(&self, w: crate::work::WriterSplit) -> Option<crate::work::EwDivision> {
        match self.lx_writers.get() {
            WriterDivision::Taken => Some(crate::work::EwDivision::Writer(w)),
            WriterDivision::Declined => {
                if let Some(probe) = self.lx_probe.borrow_mut().as_mut() {
                    probe.offers = WriterOffers::Made;
                }
                None
            }
        }
    }

    /// The division a row-wise reduce takes: the scratchpad plan's row groups while it is in force —
    /// its batches, where the plan divides a grouped trip's batches into row runs, as an elementwise
    /// op's ([`Self::ew_law`]) — else rows first.
    pub fn reduce_rows(&self) -> crate::ir::bridge::tiled_op_sdsc_op::reduce::ReduceDivision {
        use crate::ir::bridge::tiled_op_sdsc_op::reduce::ReduceDivision;
        self.lx_division.get().map_or(ReduceDivision::Rows, |d| {
            crate::work::TripBatches::of(d).map_or(
                ReduceDivision::Groups(d.row_groups()),
                ReduceDivision::Batches,
            )
        })
    }

    /// The grouped trip's batches while the scratchpad plan divides them into row runs
    /// ([`crate::work::TripBatches::of`]) — the division a convert over them takes; `None` otherwise.
    pub fn trip_batches(&self) -> Option<crate::work::TripBatches> {
        self.lx_division
            .get()
            .and_then(crate::work::TripBatches::of)
    }

    /// Log one op's touch of one tensor while the planner's probe runs; a no-op otherwise.
    pub fn note_lx_touch(&self, op: &str, tensor: &str, share: LxShare) {
        if let Some(probe) = self.lx_probe.borrow_mut().as_mut() {
            probe.log.push(LxTouch {
                op: op.to_string(),
                tensor: tensor.to_string(),
                share,
            });
        }
    }

    /// Declare a SYNTHETIC intermediate LX-RESIDENT and OP-LOCAL at its FULL shape (`dims`,
    /// outermost→innermost): short-lived scratch whose DEF and USE both live inside one
    /// assembly call (the rmsnorm `rinv`: rsqrt produces it, apply consumes it, nothing else
    /// touches it). Like [`Self::synth`] this REPLACES the seg3 HBM slot — an LX-resident
    /// tensor has no HBM copy at all — and like [`Self::synth_lx_core_local`] it pins in the
    /// per-core scratchpad. Idempotent per name.
    ///
    /// ⭐ SAME-CLASS PINS SHARE ONE SLOT. The class is the 128-aligned footprint, and every
    /// name of one class resolves to the SAME address — one 64-KiB slot serves every norm in
    /// the group, so a bundle's pin demand is the number of CLASSES, not of norms (#645: a
    /// rung's ~23 stacked `[rows,64]` rinvs refused the window; as ~3 classes they fit with
    /// room for the chunk forms). This is sound because each name's live range is confined to
    /// its own assembly call — which is the shape of the code, not a check: the only door is
    /// [`crate::emit::lx_op_local_pair`], which builds the pin's writer and reader as one construction
    /// inside one program's [`LxScope`] (see its doc for the three facts it makes structural).
    ///
    /// Slots bump DOWN from [`LX_PIN_END`] so the two pin families are independent by
    /// construction: a chunk core-local pin declared later in walk order (bumping up from
    /// [`LX_PIN_BASE`]) can never eat a slot reserved earlier — the only place the two regions
    /// are compared is [`lx_window_fits`].
    ///
    /// ⭐ A CLASS SLOTS ONLY WHERE IT FITS. A slot holds its pin only inside the programs claiming
    /// its class, so it fits when it clears the core-local bytes the claiming program holds now (its
    /// plan and pins, [`LxAlloc::next`]); a later program's plan and pins keep below it by that
    /// program's [`LiveSlotFloor`], and the bundle's plan by its values' floors. The answer is
    /// returned: `false` slots nothing and pins no name. The claim ([`Self::claim_op_local`]) turns
    /// that answer into its type.
    ///
    /// ⭐ THE ANSWER IS ONE FACT PER NAME ([`OpLocalSlot`]). The first claim of a name decides it,
    /// and every later claim reads that decision — never a fresh fit against a window that has
    /// filled since (a declined norm's whole-stick `Rinv`, which the scratchpad plan may make
    /// core-local, would otherwise be claimed as the fused head's pin on the next pass).
    fn synth_lx_op_local(&self, id: PlaceId, class: OpLocalClass) -> bool {
        let name = id.to_string();
        let mut a = self.lx.borrow_mut();
        if let Some(&decided) = a.op_local.get(&name) {
            return decided == OpLocalSlot::Slotted;
        }
        let fp = class.bytes();
        // A new class's slot is the `fp` bytes below the lowest slot, where those bytes exist: a
        // class wider than the room below `next_down` has no slot (a windowed norm's pin at a
        // prefill rung's rows), rather than an address below the scratchpad's start.
        let (slot, added) = match a.op_local_slots.get(&fp) {
            Some(&s) => (Some(s), 0),
            None => (a.next_down.checked_sub(fp), fp),
        };
        // The slot holds its pin only in the programs claiming its class: it must clear the bytes
        // this program's own core-local pins and plan hold, and a later program's plan keeps below
        // it by its floor ([`LiveSlotFloor`]).
        let Some(slot) = slot.filter(|&s| s >= a.next) else {
            a.op_local.insert(name, OpLocalSlot::Declined);
            return false;
        };
        if added > 0 {
            a.next_down = slot;
            a.op_local_bytes += added;
            a.op_local_slots.insert(fp, slot);
        }
        a.map.insert(name.clone(), slot);
        a.sizes.insert(name.clone(), fp);
        a.op_local.insert(name, OpLocalSlot::Slotted);
        true
    }

    /// ⭐ CLAIM ONE OP-LOCAL PIN FOR ONE PROGRAM — `Some` with the pin when its class's slot is
    /// free to it, `None` when it is not. A slot is not free when:
    ///
    /// * this program already holds a pin of the class ([`LxScope`]): the class's one shared slot
    ///   alternates only across programs, and within one program (one SDSC phase) dxp may order
    ///   two chains' descriptors either way, so a second writer could land on the first pin
    ///   before its reader runs;
    /// * the class has no slot in the frontend's LX window ([`Self::synth_lx_op_local`]).
    ///
    /// With no layout there is no window to miss. The pin's operand spelling rides inside the
    /// [`ClaimedPin`], which only [`crate::emit::lx_op_local_pair`] opens: it builds the pin's
    /// writer and reader from it and lets the spelling go no further.
    pub(crate) fn claim_op_local(
        layout: Option<&BundleLayout>,
        scope: &mut LxScope,
        of: SynthId,
        role: crate::place::OpLocalRole,
        shape: OpLocalShape,
    ) -> Option<ClaimedPin> {
        let id = of.place().op_local(role);
        let name = id.to_string();
        // The pin's class, stated once: the slot it shares and the program's one-per-class rule
        // both key on it.
        let class = OpLocalClass::of(shape);
        if scope.classes.contains_key(&class) {
            // The name's answer is decided here as surely as by the window: it holds no pin.
            if let Some(l) = layout {
                l.lx.borrow_mut()
                    .op_local
                    .entry(name)
                    .or_insert(OpLocalSlot::Declined);
            }
            return None;
        }
        if let Some(l) = layout {
            if !l.synth_lx_op_local(id, class) {
                return None;
            }
            l.ids.borrow_mut().insert(name.clone(), id);
        }
        scope.classes.insert(class, name.clone());
        Some(ClaimedPin { name, shape })
    }

    /// [`Self::claim_op_local`] for a fixture that reads an op-local pin's windows without a
    /// writer or reader of its own (the window mint's bounds): the pin's spelling, when its class
    /// slots. Test builds only.
    #[cfg(feature = "test-support")]
    pub fn claim_op_local_for_test(
        &self,
        scope: &mut LxScope,
        of: SynthId,
        shape: OpLocalShape,
    ) -> Option<String> {
        Self::claim_op_local(
            Some(self),
            scope,
            of,
            crate::place::OpLocalRole::RINV,
            shape,
        )
        .map(|p| p.name)
    }

    /// Declare a synthetic intermediate LX-resident CORE-LOCALLY: every core holds only ITS OWN work
    /// slice, `per_core_bytes` of it, at one pinned address shared by all cores — the reference's form
    /// for every softmax intermediate (`allocate … component_ lx`, one `startAddressCoreCorelet_` value
    /// on all 32 cores). Like [`Self::synth_lx_op_local`] it REPLACES the seg3 HBM slot: the tensor never leaves
    /// LX. Idempotent per name.
    ///
    /// ⛔ ONLY AN OP THAT DIVIDES THE WORK EXACTLY AS THE PRODUCER DID CAN READ IT — core `c`'s slice is
    /// whatever core `c`'s producer pass wrote. The emitter records the first op's division and refuses
    /// every op that differs, at build ([`Self::record_lx_division`]).
    ///
    /// ⛔ PANICS past [`LX_PIN_END`], the same `cargo build` guard as [`Self::synth_lx_op_local`].
    pub fn synth_lx_core_local(&self, id: impl Into<SynthId>, per_core_bytes: u64) {
        let id: SynthId = id.into();
        let name = id.to_string();
        self.ids.borrow_mut().insert(name.clone(), id.place());
        let mut a = self.lx.borrow_mut();
        if a.map.contains_key(&name) {
            return;
        }
        let o = a.next;
        let fp = align128(per_core_bytes.max(1));
        let floor = self.lx_floor_now(&a);
        assert!(
            a.next + fp <= floor,
            "a core-local LX intermediate overflows the frontend's LX window: '{name}' pins at {o} \
             with a {fp}-byte per-core slice, meeting the op-local slot at {floor} this program \
             holds. Cut the op into smaller parts so one core's slice fits, or keep the tensor in \
             HBM (`BundleLayout::synth`). The `lx_form` witness reads the window's budget \
             (`lx_window_fits`), so this chunk form being refused there instead is the designed \
             alternative, not this panic."
        );
        a.next = o + fp;
        a.peak = a.peak.max(a.next);
        a.held = a.held.max(a.next);
        a.map.insert(name.clone(), o);
        a.sizes.insert(name.clone(), fp);
        a.core_local.insert(name, PinDivision::RowsFirst);
    }

    /// Reserve `bytes` of the core-local pin window for one scratchpad plan and return them: the
    /// plan places its tensors at offsets within them ([`LxPin::at`] is the window's base plus the
    /// offset), and every pin declared while its program lowers lands past them.
    ///
    /// ⛔ PANICS past [`LX_PIN_END`], as [`Self::synth_lx_core_local`] does.
    pub fn reserve_lx_plan(&self, bytes: u64) -> LxPlanWindow {
        let mut a = self.lx.borrow_mut();
        let base = a.next;
        let floor = self.lx_floor_now(&a);
        assert!(
            base + bytes <= floor,
            "a scratchpad plan of {bytes} B per core overflows the frontend's LX window at {base}, \
             meeting the op-local slot at {floor} its program holds — the plan sized itself against \
             the room it was handed (`lx_plan::plan`, `lx_plan_room_below`)"
        );
        a.next = base + bytes;
        a.peak = a.peak.max(a.next);
        a.held = a.held.max(a.next);
        LxPlanWindow {
            base,
            end: base + bytes,
        }
    }

    /// ⭐ HAND A PLAN'S WINDOW BACK once its program has lowered. A plan keeps only what its own
    /// program mints and reads ([`crate::emit::lx_plan`]), and a bundle's programs run one after
    /// another, so every tensor in the window is dead before the next program's first op: the next
    /// plan may take the same bytes, as the op-local slots are one per class for every program
    /// ([`Self::synth_lx_op_local`]). Without it every program's plan would hold its bytes for the
    /// whole bundle, and the window would run out a few programs in.
    ///
    /// The cursor falls back only when nothing was pinned above the window while the program
    /// lowered (a walk's chunk pins are), so a pin outside the plan is never handed out twice.
    pub fn release_lx_plan(&self, window: LxPlanWindow) {
        let mut a = self.lx.borrow_mut();
        if a.next == window.end {
            a.next = window.base;
        }
    }

    /// The bytes a scratchpad plan may take now: from the core-local cursor up to `floor`, the
    /// lowest op-local slot its program holds.
    pub fn lx_plan_room_below(&self, floor: LiveSlotFloor) -> u64 {
        floor.0.saturating_sub(self.lx.borrow().next)
    }

    /// The LX byte the program now lowering keeps its core-local bytes below: its plan's
    /// [`Self::lx_floor`], else the layout's lowest op-local slot.
    fn lx_floor_now(&self, a: &LxAlloc) -> u64 {
        self.lx_floor.get().map_or(a.next_down, |f| f.0)
    }

    /// Lower one program, and the top of the LX bytes it holds while it lowers ([`LiveHeldTop`]):
    /// what a value the bundle's scratchpad plan keeps over that program must stay above
    /// ([`LiveBand`]).
    pub fn lx_held_over<R>(&self, lower: impl FnOnce() -> R) -> (R, LiveHeldTop) {
        {
            let mut a = self.lx.borrow_mut();
            a.held = a.next;
        }
        let lowered = lower();
        (lowered, LiveHeldTop(self.lx.borrow().held))
    }

    /// Hold the bundle's scratchpad plan, its values pinned below `reach` in the bands of their
    /// spans ([`LiveBand`]): the cursor moves past it and every byte a program held, so a pin the
    /// real pass declares afresh lands on neither.
    ///
    /// ⛔ PANICS past [`LX_PIN_END`].
    pub fn hold_lx_bundle_plan(&self, reach: u64) {
        let mut a = self.lx.borrow_mut();
        assert!(
            reach <= LX_PIN_END,
            "the bundle's scratchpad plan reaches {reach} B per core, past the frontend's LX window \
             at {LX_PIN_END} — it placed each value inside its span's band (`LiveBand`)"
        );
        a.next = a.peak.max(reach);
        a.peak = a.next;
    }

    /// Declare a PLANNED tensor core-local at its pin ([`Self::lx_planned`]), inside the window the
    /// plan reserved ([`Self::reserve_lx_plan`]) — the same declaration as
    /// [`Self::synth_lx_core_local`], at the plan's address instead of the next free one. Idempotent
    /// per name.
    pub fn synth_lx_planned(&self, id: SynthId, pin: LxPin) {
        let name = id.to_string();
        self.ids.borrow_mut().insert(name.clone(), id.place());
        let mut a = self.lx.borrow_mut();
        if a.map.contains_key(&name) {
            return;
        }
        let fp = align128(pin.per_core.max(1));
        assert!(
            pin.at >= LX_PIN_BASE && pin.at + fp <= a.next,
            "planned core-local LX tensor '{name}' pins at {} with a {fp}-byte slice, outside the \
             window its plan reserved (below {})",
            pin.at,
            a.next
        );
        a.map.insert(name.clone(), pin.at);
        a.sizes.insert(name.clone(), fp);
        a.core_local.insert(name, pin.binds);
    }

    /// The op-local slot bytes reserved so far — one slot per footprint class
    /// ([`Self::synth_lx_op_local`]). THE `lx_form` witness's op-local term: by the time the
    /// consumer pass runs, the declare pass has already declared every op-local pin of the
    /// rung, so this number is final and the witness and the allocator's guard read the same
    /// quantity through [`lx_window_fits`].
    pub fn lx_op_local_slot_bytes(&self) -> u64 {
        self.lx.borrow().op_local_bytes
    }

    /// ⭐ THE PIN WINDOW ITSELF, as one number — every LX byte this layout pins: the bytes the
    /// up-cursor has reached ([`LX_PIN_BASE`] to [`LxAlloc::peak`]) together with the op-local
    /// slots ([`LxAlloc::next_down`] to [`LX_PIN_END`]), counted once where the bundle's plan
    /// kept a value over a slot no program of its lifetime uses ([`LiveSlotFloor`]). This is the
    /// number the emulator's resident fused path charges per segment (auditor ruling
    /// 2026-10-27): the card holds exactly these pins for a fused segment's run and nothing else
    /// (its intermediates are HBM synth regions), so the emulator's LX guard proves the same
    /// window the bake accepted. Read from the layout — never recomputed from shapes.
    pub fn lx_window_bytes(&self) -> u64 {
        let a = self.lx.borrow();
        let up = a.peak - LX_PIN_BASE;
        let down = LX_PIN_END - a.next_down;
        up + down - a.peak.saturating_sub(a.next_down)
    }

    /// The op-local slot `id` holds, when its claim slotted it ([`OpLocalSlot::Slotted`]).
    fn lx_op_local_slot(&self, id: PlaceId) -> Option<u64> {
        let name = id.to_string();
        let a = self.lx.borrow();
        (a.op_local.get(&name) == Some(&OpLocalSlot::Slotted)).then(|| a.map[&name])
    }

    /// Record the probability-part pins the chunk form mints beside its gathers
    /// ([`crate::ir::bridge::tiled_op_sdsc_op::attn::chunk_prob_pins`]) — the second core-local
    /// term of the `lx_form` witness's budget, summed with the gather pins at the chunk's
    /// admission. Noted so the baked artifact carries the term to the host's own
    /// `chunk_gather_index_table` read — the bake/host agreement law: the host must refuse
    /// exactly what the bake refused. REPLACEMENT, not a sum: one bundle mints one attention
    /// op's probability parts, so re-emitting the same chunk (the declare pass, then the real
    /// one) notes the same number.
    pub fn note_chunk_prob_pin_bytes(&self, bytes: u64) {
        self.lx.borrow_mut().prob_pin_bytes = bytes;
    }

    /// The recorded probability-part term ([`Self::note_chunk_prob_pin_bytes`]) — `0` for a
    /// bundle whose chunk form mints none.
    pub fn lx_prob_pin_bytes(&self) -> u64 {
        self.lx.borrow().prob_pin_bytes
    }

    /// The core-local pin bytes the layout has held at most (the up-cursor's highest reach above
    /// [`LX_PIN_BASE`], [`LxAlloc::peak`]) — the other [`lx_window_fits`] term.
    pub fn lx_core_local_bytes(&self) -> u64 {
        self.lx.borrow().peak - LX_PIN_BASE
    }

    /// Whether `name` was declared OP-LOCAL ([`Self::synth_lx_op_local`]) — a same-class
    /// shared-slot pin, as opposed to a core-local one.
    pub fn lx_op_local(&self, name: &str) -> bool {
        self.lx.borrow().op_local.get(name) == Some(&OpLocalSlot::Slotted)
    }

    /// Whether `name` is LX-resident CORE-LOCALLY ([`Self::synth_lx_core_local`]).
    pub fn lx_core_local(&self, name: &str) -> bool {
        self.lx.borrow().core_local.contains_key(name)
    }

    /// ⭐ THE OP-LOCAL PIN TABLE — one row per shared-slot pin, `(name, class bytes, slot address)`,
    /// name-sorted. THE dump ledger's whole view of the op-local family:
    /// the class is the row's `bytes` (the footprint IS the class key, [`LxAlloc::op_local_slots`]),
    /// and every name of one class carries the same slot address. Empty for a bundle that declares
    /// no op-local pins — the walk's own no-op case.
    pub fn lx_op_local_pins(&self) -> Vec<(String, u64, u64)> {
        let a = self.lx.borrow();
        a.op_local
            .iter()
            .filter(|(_, decided)| **decided == OpLocalSlot::Slotted)
            .map(|(name, _)| {
                let fp = a.sizes[name];
                let slot = a.map[name];
                (name.clone(), fp, slot)
            })
            .collect()
    }

    /// ⛔ THE CORE-LOCAL READ LAW, at build: the FIRST op to touch core-local `name` records its work
    /// division (`signature`); every later op must present the same one, or this is an `Err` naming both.
    /// A different division hands core `c` a slice core `c`'s producer never wrote — fluent garbage on
    /// card with no fault.
    pub fn record_lx_division(
        &self,
        name: &str,
        op: &str,
        signature: String,
    ) -> Result<(), String> {
        let mut a = self.lx.borrow_mut();
        match a.divisions.get(name) {
            None => {
                a.divisions.insert(name.to_string(), signature);
                Ok(())
            }
            Some(first) if *first == signature => Ok(()),
            Some(first) => Err(format!(
                "op '{op}' divides core-local LX tensor '{name}' as {signature}, but its first op \
                 divided it as {first} — each core holds only the slice its own producer pass wrote, so \
                 every op on a core-local tensor must divide the work identically"
            )),
        }
    }

    /// The pinned-LX address + declared footprint of `name`, or `None` when the tensor is not
    /// LX-resident. THE name-keyed residency consult — `resolve_seg_base` turns it into the
    /// view's address and the pointwise builders' LX pass turns it into `Allocation::Lx`.
    pub fn lx_pin(&self, name: &str) -> Option<(u64, u64)> {
        let a = self.lx.borrow();
        a.map
            .get(name)
            .and_then(|&pin| a.sizes.get(name).map(|&fp| (pin, fp)))
    }

    /// ⛔⛔⛔ DECLARE A SYNTH AT THE FOOTPRINT OF THE TENSOR IT SHADOWS, NOT OF ONE CHUNK OF IT.
    ///
    /// A decomposition's intermediate usually has EXACTLY the shape of the node's output —
    /// `silu(gate) -> tmp` then `multiply(tmp, up) -> out`. But a wide op is CHUNKED: the tape splits
    /// granite's 12800-wide MLP intermediate into column blocks, and `lower_*_node` sees only its own
    /// block. Declaring `[rows, cols]` from the node therefore reserves the FIRST chunk's width, and
    /// since declaration is first-one-wins ([`Self::synth_bytes`]) every later chunk writes past it.
    ///
    /// On granite-3.1-8b that is chunk 2 — offset 8192, width 4608 of 12800 — landing 9216 B past a
    /// 16384 B reservation, straight into the next intermediate. The footprint guard turns it into a
    /// build error rather than on-card garbage, and this is the cure: take the width from the OUTPUT
    /// TENSOR's placement, which `compute_bundle_layout` sized from `ir.tensors` before any chunking.
    ///
    /// Falls back to `dims` when the tensor has no placement (a synth OF a synth, and every unit test
    /// that lowers without a layout) — the old behaviour, correct whenever the op is not chunked.
    pub fn synth_like(&self, id: impl Into<SynthId>, shadows: u32, dims: &[u32], df: Df) {
        let id: SynthId = id.into();
        match self.placements.get(&shadows) {
            Some(p) => self.synth_bytes(id, p.size),
            None => self.synth_bytes(id, synth_footprint_bytes(dims, df)),
        }
    }

    /// The byte-exact core of [`Self::synth_df`]: bump-allocate `bytes` for `id`, once.
    fn synth_bytes(&self, id: SynthId, bytes: u64) {
        let name = id.to_string();
        let bytes = declared_extent(&name, bytes);
        // The IDENTITY is recorded even when the OFFSET already exists: declaration order decides
        // the offset, never the identity.
        self.ids.borrow_mut().insert(name.clone(), id.place());
        self.synth.borrow_mut().take(name, bytes);
    }

    /// Declare a HELD placement ([`PlaceId::Held`]) at its FULL fp16 shape (`dims`,
    /// outermost→innermost) in [`HELD_SEGMENT`] — the ONE door a held id has, and it lands in no
    /// segment a session shares. Idempotent per id, as [`Self::synth`] is.
    pub fn held(&self, id: HeldId, dims: &[u32]) {
        let name = id.to_string();
        let bytes = declared_extent(&name, synth_footprint_bytes(dims, Df::Fp16));
        self.ids.borrow_mut().insert(name.clone(), id.place());
        self.held.borrow_mut().take(name, bytes);
    }

    /// ⭐ WHERE A TENSOR THE LOWERING MINTED LIVES — a [`PlaceId::Held`] in [`HELD_SEGMENT`]'s
    /// allocator, any other minted name in the intermediate segment's ([`Self::synth`]), or `None`
    /// when `name` was never declared. The one lookup every reader of a minted tensor's address or
    /// footprint takes, so the segment a minted id lies in is stated here and nowhere else.
    pub fn minted(&self, name: &str) -> Option<Minted> {
        let [scratch, held] = self.minted_allocs();
        let (alloc, segment) = match self.id_of(name) {
            Some(PlaceId::Held { .. }) => held,
            _ => scratch,
        };
        let a = alloc.borrow();
        Some(Minted {
            segment,
            offset: a.offset(name)?,
            bytes: a.size(name)?,
        })
    }

    /// Every minted tensor, as `(name, place)`: the scratch's in name order, then the held ones.
    pub fn minted_places(&self) -> Vec<(String, Minted)> {
        self.minted_allocs()
            .into_iter()
            .flat_map(|(alloc, segment)| {
                alloc
                    .borrow()
                    .iter()
                    .map(|(name, offset, bytes)| {
                        (
                            name.to_owned(),
                            Minted {
                                segment,
                                offset,
                                bytes,
                            },
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The two allocators a minted tensor lies in, each with the segment it fills — the scratch
    /// ([`Self::synth`], the intermediate segment) and the held ([`Self::held`],
    /// [`HELD_SEGMENT`]). The one statement of which segment a minted tensor lies in.
    fn minted_allocs(&self) -> [(&std::cell::RefCell<SynthAlloc>, usize); 2] {
        let [scratch, held] = MINTED_SEGMENTS;
        [(&self.synth, scratch), (&self.held, held)]
    }

    /// ⭐ THE SEGMENT EXTENTS THIS LAYOUT ADDRESSES — [`Self::segment_bytes`], each minted
    /// allocator's segment grown to its high-water mark ([`SynthAlloc::high_water`]). Every minted
    /// tensor sits above its segment's packed placements, so the packed extent alone ends below
    /// the last one the door declared. The one statement the bake's segment table and the
    /// session's residency read.
    pub fn segment_extents(&self) -> [u64; 7] {
        let mut extents = self.segment_bytes;
        for (alloc, seg) in self.minted_allocs() {
            extents[seg] = extents[seg].max(alloc.borrow().high_water());
        }
        extents
    }

    /// THE arrangement authority. Record that tensor `name` is addressed through `want`; a later op that
    /// addresses it NON-equivalently ([`StickLayout::addr_eq`]) is a build `Err` naming the tensor.
    /// `addr_eq` is true for the same layout, and for a byte-identical RESHAPE (same total elements, both
    /// contiguous — e.g. `[1,2048]` ↔ `[32,64]`), which IS safe: identical bytes. It is FALSE for the M>1
    /// same-shape Dense-vs-stick scramble AND for a different-TOTAL disagreement (`[4,64]` vs `[32,64]`),
    /// because a consumer that reads more elements than the producer wrote reads garbage. That is NOT
    /// silently allowed — it names the tensor at build time so the size mismatch is confronted, not baked.
    pub fn declare_arrangement(
        &self,
        name: &str,
        want: StickLayout,
    ) -> Result<StickLayout, SuperDscError> {
        let mut m = self.arrangements.borrow_mut();
        match m.get(name) {
            Some(existing) if !existing.addr_eq(&want) => Err(SuperDscError(format!(
                "tensor '{name}': device arrangement {want:?} conflicts with the earlier {existing:?} — a \
                 tensor has ONE physical layout, but a producer and consumer address it differently (a \
                 same-shape Dense-vs-stick scramble, OR a different-TOTAL size mismatch where the consumer \
                 reads bytes the producer never wrote). Address it ONE way, or insert an explicit \
                 restickify/replication op. This is the arrangement authority (declare_arrangement)."
            ))),
            Some(existing) => Ok(*existing),
            None => {
                m.insert(name.to_string(), want);
                Ok(want)
            }
        }
    }

    /// The arrangement the authority HOLDS for `name` — the record a consumer reads to
    /// address the tensor as its producer laid it. Reading it here is CONSUMING the one
    /// statement [`Self::declare_arrangement`] wrote (a second front re-deriving the
    /// layout from its own view of the shape is the restatement this kills); `None` when
    /// no op has declared the tensor yet — a consumer that needs the bytes to copy then
    /// refuses rather than assumes.
    pub fn arrangement_of(&self, name: &str) -> Option<StickLayout> {
        self.arrangements.borrow().get(name).copied()
    }

    /// The row-outermost arrangement of `tid` at its placement's present size, at format `df` —
    /// row-major, whole `df` sticks, as many as the placement holds. Refuses an unplaced buffer or a
    /// size that is not whole sticks. The ONE statement of what a row-outermost allocation is.
    fn row_outermost_layout(&self, tid: u32, df: Df) -> Result<StickLayout, SuperDscError> {
        let Some(p) = self.placements.get(&tid) else {
            return Err(SuperDscError(format!(
                "t{tid} is allocated row-outermost but this bundle never placed it"
            )));
        };
        let stick = u64::from(df.elems_per_stick());
        let elems = p.size / u64::from(df.word_length());
        if !elems.is_multiple_of(stick) {
            return Err(SuperDscError(format!(
                "t{tid}: a row-outermost allocation of {elems} {} elements is not whole \
                 {stick}-element sticks",
                df.dataformat()
            )));
        }
        Ok(StickLayout::flat_df(
            (elems / stick) as usize,
            stick as usize,
            df,
        ))
    }

    /// ⭐ A BUFFER ALLOCATED ROW-OUTERMOST — its `DF` elements in order, `[rows][sticks][stick]`:
    /// torch-spyre's row-outermost `SpyreTensorLayout`, the one spyre-inference allocates its paged
    /// KV cache in (`head_major_kv_layout`, device `[pages·kv, block, sticks, eps]` at the cache's own
    /// `eps = get_elem_in_stick(dtype)`, which keeps the indexed row whole at device position 0). One
    /// row of it is one contiguous run in whatever frame a program reads it, so a gather of a row is
    /// one copy. Stated by whoever allocates the buffer, at the buffer's own format, through the
    /// arrangement authority and before any op addresses it, so an op that then addresses it
    /// stick-major is the authority's build `Err`.
    pub fn allocate_row_outermost<DF: DataFormat>(&self, tid: u32) -> Result<(), SuperDscError> {
        self.allocate_rows::<DF>(tid, RowOrder::Elements)
    }

    /// ⭐ A BUFFER ALLOCATED AS ROWS OF MATMUL KERNEL BLOCKS — row-outermost
    /// ([`Self::allocate_row_outermost`]: each row one contiguous run, so a gather of a row is one
    /// copy), each row one `[k, n]` kernel block held at `DF` ([`KernelRow::of`]): the layout a
    /// dense weight is staged in ([`crate::superdsc_opspec::DeviceTileLayout`]'s `["in", "out"]`
    /// tile), one block a row. A contraction reads a 16-bit row where it lies, as its kernel, and a
    /// gather of rows lands the blocks a batched contraction reads. The buffer's elements must be
    /// whole blocks.
    pub fn allocate_kernel_rows<DF: KernelRowFormat>(
        &self,
        tid: u32,
        k: std::num::NonZeroU32,
        n: std::num::NonZeroU32,
    ) -> Result<(), SuperDscError> {
        let row = KernelRow::of::<DF>(k, n).map_err(|e| SuperDscError(format!("t{tid}: {e}")))?;
        self.allocate_block_rows::<DF>(tid, row)
    }

    /// ⭐ A BUFFER ALLOCATED AS ROWS OF E4M3-CODE KERNEL BLOCKS — [`Self::allocate_kernel_rows`]
    /// with each row one `[k, n]` block of codes in the packed contraction-kernel layout
    /// ([`KernelRow::codes`]): a contraction of codes reads a row where it lies, as its kernel.
    pub fn allocate_code_rows(
        &self,
        tid: u32,
        k: std::num::NonZeroU32,
        n: std::num::NonZeroU32,
    ) -> Result<(), SuperDscError> {
        let row = KernelRow::codes(k, n).map_err(|e| SuperDscError(format!("t{tid}: {e}")))?;
        self.allocate_block_rows::<crate::superdsc_opspec::Fp8>(tid, row)
    }

    /// Rows of `row`, the buffer's `DF` elements whole blocks of it.
    fn allocate_block_rows<DF: DataFormat>(
        &self,
        tid: u32,
        row: KernelRow,
    ) -> Result<(), SuperDscError> {
        let held = self.row_outermost_layout(tid, DF::DF)?;
        let elems = (held.rows * held.cols) as u64;
        let block = row.block();
        let block_elems = (block.rows * block.cols) as u64;
        if !elems.is_multiple_of(block_elems) {
            return Err(SuperDscError(format!(
                "t{tid}: {elems} {} elements as rows of `[{}, {}]` kernel blocks — the buffer \
                 is whole blocks",
                DF::DF.dataformat(),
                block.rows,
                block.cols,
            )));
        }
        self.allocate_rows::<DF>(tid, RowOrder::KernelBlock(row))
    }

    /// The one statement of a row-outermost allocation: the arrangement, and the order of each row.
    fn allocate_rows<DF: DataFormat>(
        &self,
        tid: u32,
        order: RowOrder,
    ) -> Result<(), SuperDscError> {
        let want = self.row_outermost_layout(tid, DF::DF)?;
        self.declare_arrangement(&crate::place::act_name(tid), want)?;
        let mut orders = self.row_orders.0.borrow_mut();
        match orders.get(&tid) {
            Some(held) if *held != order => Err(SuperDscError(format!(
                "t{tid}: its rows are allocated {held:?} and then {order:?} — a buffer's rows have \
                 ONE order"
            ))),
            _ => {
                orders.insert(tid, order);
                Ok(())
            }
        }
    }

    /// Every buffer allocated as rows of kernel blocks ([`Self::allocate_kernel_rows`]): its tid,
    /// its row, and its row count — the placement's elements over the block's, whole by the
    /// allocation.
    pub fn kernel_row_banks(&self) -> Result<Vec<(u32, KernelRow, u32)>, SuperDscError> {
        let mut banks = Vec::new();
        for (&tid, order) in self.row_orders.0.borrow().iter() {
            let RowOrder::KernelBlock(row) = order else {
                continue;
            };
            let (held, block) = (
                self.row_outermost_layout(tid, row.held().df())?,
                row.block(),
            );
            let rows = u32::try_from((held.rows * held.cols) / (block.rows * block.cols)).map_err(
                |_| SuperDscError(format!("t{tid}: more `{row:?}` rows than a u32 counts")),
            )?;
            banks.push((tid, *row, rows));
        }
        Ok(banks)
    }

    /// The order of each row of `tid`, where it is allocated row-outermost
    /// ([`Self::allocate_row_outermost`], [`Self::allocate_kernel_rows`]); `None` otherwise.
    pub fn row_order(&self, tid: u32) -> Option<RowOrder> {
        self.row_orders
            .0
            .borrow()
            .get(&tid)
            .copied()
            .filter(|_| self.is_row_outermost(tid))
    }

    /// ⭐ A ROW-OUTERMOST BUFFER RE-PLACED — `tid`'s arrangement re-stated at its placement's present
    /// size, its kind and its format kept.
    ///
    /// A row-outermost arrangement is its allocation's ([`Self::row_outermost_layout`]), so a buffer its allocator re-places at a new size (the KV pools at the bake's pages) states the new size here. This is the one re-statement the arrangement authority admits, and only for a buffer whose arrangement is row-major ([`Self::is_row_outermost`]). Any other arrangement, a buffer never arranged, or a size that is not whole sticks is refused, so a stick-major buffer can never be re-stated row-major.
    pub fn resize_row_outermost(&self, tid: u32) -> Result<(), SuperDscError> {
        let Some(held) = self.row_outermost(tid) else {
            return Err(SuperDscError(format!(
                "t{tid} is re-sized row-outermost, but its arrangement is not row-outermost"
            )));
        };
        let want = self.row_outermost_layout(tid, held.df)?;
        self.arrangements
            .borrow_mut()
            .insert(crate::place::act_name(tid), want);
        Ok(())
    }

    /// `tid`'s arrangement where it is row-major — allocated so ([`Self::allocate_row_outermost`]).
    fn row_outermost(&self, tid: u32) -> Option<StickLayout> {
        self.arrangements
            .borrow()
            .get(&crate::place::act_name(tid))
            .copied()
            .filter(|a| a.kind == StickKind::Flat)
    }

    /// Whether `tid`'s arrangement is row-major — allocated so ([`Self::allocate_row_outermost`]).
    pub fn is_row_outermost(&self, tid: u32) -> bool {
        self.row_outermost(tid).is_some()
    }

    /// ⭐ A POOL'S ROWS IN A `cols`-WIDE FRAME — the rows of a buffer allocated row-outermost (the
    /// paged KV cache's allocation, at the format its allocator stated: [`StickLayout::df`]), read off
    /// its arrangement: its elements in order, whatever their format, so its rows in any frame are
    /// its elements over the frame's width. `None` for a buffer this layout does not hold
    /// row-outermost, or a width that does not divide it. A paged kernel's view of a pool is not this
    /// — it states the context's pages ([`crate::sdsc_abstract::ContextPages`]) and its gathers and
    /// scatters reach any page of the pool — so the pool's extent is the placement's fact, and this is
    /// where the door reads it.
    pub fn pool_rows(&self, tid: u32, cols: u32) -> Option<u32> {
        let a = self.row_outermost(tid)?;
        let elems = u64::try_from(a.rows)
            .ok()?
            .checked_mul(u64::try_from(a.cols).ok()?)?;
        let cols = u64::from(cols);
        let rows = elems
            .checked_div(cols)
            .filter(|&rows| rows * cols == elems)?;
        u32::try_from(rows).ok()
    }
}

#[cfg(test)]
mod pool_rows_tests {
    use super::*;
    use crate::superdsc_opspec::{Fp8, Fp16};

    /// A layout holding one pool — `bytes` bytes at `tid` in the KV segment.
    fn pool_at(tid: u32, bytes: u64) -> BundleLayout {
        let mut layout = BundleLayout::default();
        layout.placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Kv,
                segment: SegRole::Kv.segment(),
                bank: 0,
                offset: FlitOffset::mint(0),
                size: bytes,
            },
        );
        layout
    }

    /// A pool's rows are its elements over the frame's width — the placement's own bytes at the
    /// allocation's own format — and a width that does not divide them is no frame of the pool.
    #[test]
    fn a_pools_rows_are_its_elements_over_the_frames_width() {
        let layout = pool_at(7, 8 * 128);
        layout
            .allocate_row_outermost::<Fp16>(7)
            .expect("1024 B is whole 64-element fp16 sticks");
        assert_eq!(layout.pool_rows(7, 64), Some(8));
        assert_eq!(layout.pool_rows(7, 128), Some(4));
        assert_eq!(layout.pool_rows(7, 96), None);
        // The same bytes held float8: twice the elements, twice the rows at a width.
        let mut layout = pool_at(7, 8 * 128);
        layout
            .allocate_row_outermost::<Fp8>(7)
            .expect("1024 B is whole 128-element fp8 sticks");
        assert_eq!(layout.pool_rows(7, 128), Some(8));
        assert_eq!(layout.pool_rows(7, 64), Some(16));
        // A tid the layout placed but never allocated row-outermost holds no pool, and a tid it
        // never placed at all holds none either.
        layout.placements.insert(
            9,
            TensorPlacement {
                tid: 9,
                role: SegRole::Kv,
                segment: SegRole::Kv.segment(),
                bank: 0,
                offset: FlitOffset::mint(8 * 128),
                size: 8 * 128,
            },
        );
        assert_eq!(layout.pool_rows(9, 64), None);
        assert_eq!(layout.pool_rows(8, 64), None);
    }
}

#[cfg(test)]
mod row_outermost_tests {
    use super::*;
    use crate::superdsc_opspec::{Fp8, Fp16};

    fn pool(size: u64) -> TensorPlacement {
        TensorPlacement {
            tid: 7,
            role: SegRole::Kv,
            segment: SegRole::Kv.segment(),
            bank: 0,
            offset: FlitOffset::mint(0),
            size,
        }
    }

    /// ⭐ A ROW-OUTERMOST BUFFER RE-SIZES WITH ITS PLACEMENT, AND ONLY IT DOES. The authority refuses a second, different allocation; the re-size re-states the allocation's own law at the new size, keeping the row-major kind. A buffer not allocated row-outermost, or a size that is not whole sticks, is refused.
    #[test]
    fn a_row_outermost_buffer_resizes_with_its_placement_and_nothing_else_does() {
        let mut l = BundleLayout::default();
        l.placements.insert(7, pool(4 * 128));
        l.allocate_row_outermost::<Fp16>(7).expect("4 whole sticks");
        l.placements.insert(7, pool(8 * 128));
        assert!(
            l.allocate_row_outermost::<Fp16>(7).is_err(),
            "a second, different allocation is refused"
        );
        l.resize_row_outermost(7)
            .expect("re-sized at its placement");
        let a = *l
            .arrangements
            .borrow()
            .get(&crate::place::act_name(7))
            .expect("arranged");
        assert_eq!((a.rows, a.cols), (8, 64));
        assert!(l.is_row_outermost(7));
        l.placements.insert(8, pool(8 * 128));
        assert!(
            l.resize_row_outermost(8).is_err(),
            "a buffer never allocated row-outermost is refused"
        );
        l.placements.insert(7, pool(8 * 128 + 2));
        assert!(
            l.resize_row_outermost(7).is_err(),
            "a size that is not whole sticks is refused"
        );
        // The same re-size keeps a float8 pool's format: its sticks stay 128 wide.
        let mut m = BundleLayout::default();
        m.placements.insert(7, pool(4 * 128));
        m.allocate_row_outermost::<Fp8>(7).expect("4 fp8 sticks");
        m.placements.insert(7, pool(8 * 128));
        m.resize_row_outermost(7).expect("re-sized");
        let a = *m
            .arrangements
            .borrow()
            .get(&crate::place::act_name(7))
            .expect("arranged");
        assert_eq!(
            (a.rows, a.cols, a.df),
            (8, 128, Df::Fp8),
            "a float8 pool keeps its format"
        );
    }
}
