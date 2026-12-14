//! The DECLARED WALK of a matmul operand — the axis ORDER the descriptor carries
//! (`layoutDimOrder_`), which IS a stride assignment:
//!
//!   * a row-major (`Flat`-classified) tensor is walked with axis `i` striding by the
//!     product of the extents of every axis AFTER it ([`StickLayout::off_view`]'s
//!     `RowMajor` fold, and dxp's own reconstruction of a pinned `maxDimSizes_`);
//!   * a rank-2 stick-on-last tensor is stick-blocked (`RowBlocked`/`Kernel`), where the
//!     row axis strides by the stick width WITHIN each stick group and dxp reconstructs
//!     the walk from `-1` extents.
//!
//! So "which stride does `mb` get" is decided by nothing but the ORDER of two string
//! literals — a quantity with no name and no type, and the recorded mq>1 defect class
//! (attn.rs, "the two are SWAPPED"): `[mb, y, in]` assigns mb the batch BLOCK `y·in`
//! while the physical head-major operand's row pitch is `in`, numerically equal exactly
//! at `mb == 1`. Every matmul walk axis has a NAME ([`WalkAxis`], stated once in
//! [`crate::superdsc_opspec`], where an operand's pitch reads it too), and this module gives
//! every walk a CONSTRUCTOR named for the stride assignment it encodes — and the batch-inner
//! pair (`[mb, y, ·]`, the assignment that swaps at `mb > 1`) has PRIVATE constructors
//! whose only door is the proven regime's [`RungRegime`] impl, so a batch-decode rung
//! cannot be handed the walk that is right only at one row: its own regime's associated
//! order IS `[y, mb, ·]`, and the batch-inner walk is a different type.
//!
//! The stick axis of every matmul walk is its LAST axis — [`Walk2`]/[`Walk3`] have no
//! other constructor shape, so a stick-not-innermost matmul operand is unrepresentable.
//!
//! [`StickLayout::off_view`]: crate::sdsc_abstract::StickLayout::off_view

use std::marker::PhantomData;

use crate::sdsc_abstract::QueryRowCount;
pub(crate) use crate::superdsc_opspec::{InAxis, MbAxis, OutAxis, WalkAxis, YAxis};

/// ⭐ WHICH FORM a SHARED-KERNEL batched (`y > 1`, 2-D-kernel) matmul takes: the RUNG REGIME it is
/// emitted under, carried as a VALUE of that regime's sealed type. Threaded from `assemble_attn`
/// down through the opspec builders — no env var, no thread-local, no site that infers it from a
/// row count. The declared rank-3 walk ORDER and the work-division policy are not stored here at
/// all: both are ASSOCIATED to the regime type ([`RungRegime`]), so this form can only relay them,
/// never recombine them.
///
/// The field is private and there are exactly two doors:
///   * [`SharedKernelBmmForm::of_attn_rows`] — the attention emitter's ONE parse boundary, and the
///     ONLY constructor that can yield the request-batch regime;
///   * [`SharedKernelBmmForm::batch_inner_proven`] — for every batched matmul that is not
///     attention decode (the dense wrappers, the Kani-tower seam, the fp8 chain): the walk those
///     callers have always emitted. It demands a [`NonAttnBmmSite`] witness, mintable only inside
///     the matmul wrapper module and the tape lowering — the attention emitter owns neither, so
///     inside it this door does not open and `of_attn_rows` is the only source of a form.
///
/// So a batch-decode rung CANNOT take the mq==1-proven walk — its own boundary returns the
/// request-batch regime, whose walk is a DIFFERENT TYPE — and nothing outside the emitter can
/// claim its rows are requests.
#[derive(Clone, Copy)]
pub struct SharedKernelBmmForm(SharedKernelBmmRegime);

impl SharedKernelBmmForm {
    /// THE attention emitter's parse boundary — the only door to the request-batch regime. Rows
    /// that are independent REQUESTS at `mq > 1` are a batch-decode rung and take the corrected
    /// head-outermost walk; everything else — the mq==1 solo bundle (proven on hardware) and every
    /// prefill chunk — keeps the batch-inner form byte-for-byte.
    pub fn of_attn_rows(rows_are_requests: bool, mq: QueryRowCount) -> Self {
        if rows_are_requests && mq.get() > 1 {
            SharedKernelBmmForm(SharedKernelBmmRegime::Requests(HeadOutermostRequests(())))
        } else {
            SharedKernelBmmForm(SharedKernelBmmRegime::Proven(BatchInnerMq1Proven(())))
        }
    }

    /// ⭐⭐⭐⭐⭐ THE SCORE LEG'S DOOR when its contraction is SLAB-SPLIT — the head-OUTERMOST order,
    /// because it is the only one whose `y` stride depends on the operand's pitch at all.
    ///
    /// ⛔ `BatchInnerMq1Proven` DERIVES `y` = `in`, FULL STOP. Its order is `[mb, y, in]`, so `mb` sits
    /// OUTSIDE `y` and contributes nothing: with a one-stick `in` the walk strides `y` by 64 whatever
    /// pitch the operand declares. That is the build-time refusal "strides `y` by 64 elems
    /// (derived=64, in=64), but adjacent heads are 128 elems apart" — the pitch was right and the ORDER
    /// could not use it.
    ///
    /// `[y, mb, in]` derives `mb_dev * in`, so with each operand at its own pitch
    /// ([`crate::sdsc_abstract::BatchStrides`]):
    ///   qs (token stream) pitch `mq*nslab` ⇒ `mq*nslab*stick` = `mq*hd`    — its real head stride ✓
    ///   sc (head-major)   pitch `mq`       ⇒ `mq*stick`                    — its real head stride ✓
    ///
    /// At one slab the split degenerates and this door returns the proven form, so every hd=64 bundle
    /// keeps the on-hardware-proven walk byte-for-byte.
    pub fn of_score_leg(
        rows_are_requests: bool,
        mq: QueryRowCount,
        slabs: crate::addr::Slabs,
    ) -> Self {
        if slabs.get() > 1 {
            SharedKernelBmmForm(SharedKernelBmmRegime::Requests(HeadOutermostRequests(())))
        } else {
            Self::of_attn_rows(rows_are_requests, mq)
        }
    }

    /// ⭐⭐⭐⭐⭐ THE KV CACHE WRITE'S DOOR — the plane walk, head-OUTERMOST at EVERY head dim, and no
    /// witness to charge because there is nothing here for a caller to choose.
    ///
    /// The write's `y` axis covers `(kv head, slab)` PAIRS ([`crate::sdsc_abstract::KvPlanes`]), whose
    /// step is ONE STICK PLANE on each operand — `mq*stick` on the token stream, `PLANE_SLOTS*stick` on
    /// the pool. `[mb, y, in]` cannot express either: `mb` sits outside `y`, so the walk strides `y` by
    /// exactly `in` (64) whatever pitch an operand declares. So the batch-inner order is not an
    /// alternative for this site at any width — including `mq == 1`, where every OTHER site's proven
    /// form is the batch-inner one. That asymmetry is why this is its own door rather than a call to
    /// [`Self::of_score_leg`] (which degenerates at one slab).
    pub fn of_kv_cache_write() -> Self {
        SharedKernelBmmForm(SharedKernelBmmRegime::Requests(HeadOutermostRequests(())))
    }

    /// ⭐ THE QUERY GROUP RE-LAYOUT's DOOR ([`crate::sdsc_abstract::QGroupBlock`]) — the cache write's
    /// own descriptor shape for the same reason: `y` walks a GQA group's heads, one stick plane per step
    /// on the stream (`nslab` planes apart) and one row per step on the block, and `[mb, y, in]` strides
    /// `y` by exactly `in` whatever pitch an operand declares. Head-outermost at every width.
    pub fn of_query_group_copy() -> Self {
        SharedKernelBmmForm(SharedKernelBmmRegime::Requests(HeadOutermostRequests(())))
    }

    /// Every batched matmul OUTSIDE the attention emitter: the dense/bmm wrappers, the Kani-tower
    /// seam, the fp8 chain. None of them has request rows, so none of them can be the rung the
    /// corrected walk exists for — they keep the walk they have always emitted. Inside the
    /// attention emitter this constructor is not a door: it takes a [`NonAttnBmmSite`] witness,
    /// and both witness mints live in modules the attention emitter is not part of — the block
    /// assembler takes its form as a parameter, and the only value that parameter can be fed is
    /// one from [`Self::of_attn_rows`].
    pub(crate) fn batch_inner_proven(_: impl NonAttnBmmSite) -> Self {
        SharedKernelBmmForm(SharedKernelBmmRegime::Proven(BatchInnerMq1Proven(())))
    }

    /// The regime VALUE this form carries — the only exit, so the emission path can become generic
    /// over a [`RungRegime`] only by being handed one that came through a boundary door.
    pub(crate) fn regime(self) -> SharedKernelBmmRegime {
        self.0
    }
}

/// The two rung regimes a shared-kernel batched matmul can be emitted under, as VALUES of their
/// sealed types. Matching this enum is the ONE runtime dispatch; everything downstream of an arm is
/// monomorphic in that arm's regime, and the walk pair exists only as that regime's associated
/// order — an input order from one regime cannot ride with the output order of the other, because
/// no value carries them separately.
#[derive(Clone, Copy)]
pub(crate) enum SharedKernelBmmRegime {
    Proven(BatchInnerMq1Proven),
    Requests(HeadOutermostRequests),
}

/// The batch-inner `[mb, y, ·]` regime + joint cost-model split — what every shipped bundle
/// carries, on-hardware-proven for the mq==1 decode g-form. The private field seals construction
/// into this module's two form doors.
#[derive(Clone, Copy)]
pub(crate) struct BatchInnerMq1Proven(());

/// The head-outermost `[y, mb, ·]` regime + batch-divides-first split — the corrected form for
/// rows-are-requests decode rungs at mq>1. NOT yet proven on hardware. The private field seals
/// construction into [`SharedKernelBmmForm::of_attn_rows`], the one parse boundary.
#[derive(Clone, Copy)]
pub(crate) struct HeadOutermostRequests(());

mod sealed {
    /// [`super::RungRegime`]'s implementor set is CLOSED over the two rung regimes: a third
    /// "regime" (or a re-implementation that pairs the proven split with the request walk) cannot
    /// exist outside this module, because it cannot name this supertrait.
    pub(crate) trait Sealed {}
    impl Sealed for super::BatchInnerMq1Proven {}
    impl Sealed for super::HeadOutermostRequests {}
}

mod site_sealed {
    /// [`super::NonAttnBmmSite`]'s implementor set is CLOSED over the two site witnesses below:
    /// a module cannot admit itself to the proven-form door by implementing the witness trait for
    /// a type of its own, because it cannot name this supertrait.
    pub trait Sealed {}
    impl Sealed for super::MatmulWrapperSite {}
    impl Sealed for crate::emit::bmm_site::TapeLoweringSite {}
}

/// ⭐ A CALL SITE whose batched matmuls can never carry request rows, as a WITNESS VALUE. This is
/// what [`SharedKernelBmmForm::batch_inner_proven`] charges at its door: the proven batch-inner
/// walk is only mintable by a module that holds one of these, and the two mints —
/// [`MatmulWrapperSite::witness`] (the matmul wrapper family: the untyped dense wrapper and the
/// Kani-tower seam) and `TapeLoweringSite::witness` (the tape lowering's dense/fp8/RoPE/krep/vrep
/// wrappers) — are each private to their owning module. The attention emitter owns neither, so an
/// attention builder cannot state the proven form locally; its one source of a form is
/// [`SharedKernelBmmForm::of_attn_rows`].
pub(crate) trait NonAttnBmmSite: site_sealed::Sealed {}

/// The matmul wrapper family's [`NonAttnBmmSite`]: [`super::opspec::matmul_opspec`] (the untyped
/// dense-projection wrapper) and [`super::assemble::assemble_matmul_split`] (the Kani-tower seam).
/// The private field seals construction into [`Self::witness`], whose visibility is the matmul
/// module.
pub(crate) struct MatmulWrapperSite(());

impl MatmulWrapperSite {
    /// Mintable only inside the matmul module — the wrapper sites named on the type.
    pub(in crate::ir::bridge::tiled_op_sdsc_op::matmul) fn witness() -> Self {
        MatmulWrapperSite(())
    }
}

impl NonAttnBmmSite for MatmulWrapperSite {}
impl NonAttnBmmSite for crate::emit::bmm_site::TapeLoweringSite {}

/// ⭐ THE RUNG REGIME AS A TYPE. Its associated types `A0`/`A1` ARE the axis order of the batched
/// rank-3 walk (`Walk3<A0, A1, stick>`), so `[mb, y, ·]` under the proven regime and `[y, mb, ·]`
/// under the request regime are DIFFERENT TYPES, and the stride assignment each order encodes is a
/// consequence of which regime a bundle parsed into — not of a constructor picked at an emission
/// site. Handing the solo-decode walk to a batch rung is an `E0308`, not a wrong bundle.
///
/// One impl per regime also fixes, in the same breath:
///   * input/output orders move TOGETHER — both walks project the SAME `A0`/`A1`, so a crossed
///     pair has no type;
///   * the stick axis is the LAST axis of both walks, by the trait's own return types;
///   * the work-division policy ([`Self::split_map`]) is paired with the walk in the impl, so the
///     split policy and the declared order cannot be paired across regimes.
pub(crate) trait RungRegime: sealed::Sealed + Copy {
    /// The OUTERMOST axis of this regime's declared batched walk.
    type A0: WalkAxis;
    /// The middle axis — with `A0`, the whole stride assignment.
    type A1: WalkAxis;
    /// This regime's batched INPUT walk, `[A0, A1, in]`. Takes the regime VALUE: a walk exists
    /// only downstream of a boundary door, never from naming a type.
    fn input_walk(self) -> Walk3<Self::A0, Self::A1, InAxis>;
    /// This regime's batched OUTPUT walk, `[A0, A1, out]` — the same order on the N stick.
    fn output_walk(self) -> Walk3<Self::A0, Self::A1, OutAxis>;
    /// The work-division policy this regime pairs with its walk: the joint cost-model split for
    /// the proven regime, batch-divides-first for the request regime (each documented on its
    /// splitter in `matmul/dims.rs`).
    fn split_map(self) -> super::dims::SplitMapFn;

    /// ⭐⭐⭐ THE ELEMENT DISTANCE THIS REGIME'S WALK ASSIGNS TO `y` — the stride the op will actually
    /// use to reach the next head.
    ///
    /// A row-major walk gives an axis the product of the extents AFTER it, so the answer is decided
    /// entirely by where `y` sits in this regime's order — which is why it belongs HERE, paired with
    /// the walk in one impl, exactly as `split_map` is. Derived from the same `A0`/`A1` that define
    /// `input_walk`/`output_walk`, so a regime cannot report a stride its own order does not produce.
    ///
    /// `mb_dev` is the operand's DEVICE `mb` extent (its `phys_mb` when it declares one, else the
    /// op's own `m`); `stick_extent` is the walk's last axis — `in` for the input, `out` for the
    /// output. The caller compares the answer against the stride the OPERAND really has
    /// ([`crate::sdsc_abstract::BatchStrides`]) and refuses on mismatch.
    fn y_stride_elems(self, mb_dev: u32, stick_extent: u32) -> u32;
}

impl RungRegime for BatchInnerMq1Proven {
    type A0 = MbAxis;
    type A1 = YAxis;
    fn input_walk(self) -> Walk3<MbAxis, YAxis, InAxis> {
        Walk3::input_batch_inner_mq1_proven()
    }
    fn output_walk(self) -> Walk3<MbAxis, YAxis, OutAxis> {
        Walk3::output_batch_inner_mq1_proven()
    }
    fn split_map(self) -> super::dims::SplitMapFn {
        super::dims::matmul_split_map
    }
    /// `[mb, y, stick]` — `y` is followed only by the stick, so it strides by ONE stick extent. `mb`
    /// is OUTSIDE `y` here and therefore contributes nothing: the batch-inner order's whole
    /// character is that `mb` gets the batch block and `y` gets a single stick.
    fn y_stride_elems(self, _mb_dev: u32, stick_extent: u32) -> u32 {
        stick_extent
    }
}

impl RungRegime for HeadOutermostRequests {
    type A0 = YAxis;
    type A1 = MbAxis;
    fn input_walk(self) -> Walk3<YAxis, MbAxis, InAxis> {
        Walk3::input_head_outermost()
    }
    fn output_walk(self) -> Walk3<YAxis, MbAxis, OutAxis> {
        Walk3::output_head_outermost()
    }
    fn split_map(self) -> super::dims::SplitMapFn {
        super::dims::matmul_split_map_batch_requests
    }
    /// `[y, mb, stick]` — `y` is OUTERMOST, so it strides by everything after it: one whole `mb`
    /// PLANE, `mb_dev * stick`. `mb_dev` is the DEVICE extent, so an operand that declares a
    /// `phys_mb` larger than the rows this op sweeps gets the plane it really has.
    fn y_stride_elems(self, mb_dev: u32, stick_extent: u32) -> u32 {
        mb_dev * stick_extent
    }
}

/// A rank-2 declared walk `[A, S]`, sticked on `S` (the last axis, by construction).
/// The axis order lives in the TYPE, so two walks with different stride assignments are
/// different types; the field is private, so one can only be minted by the named
/// constructors below — each of which states the stride assignment it encodes.
pub(crate) struct Walk2<A: WalkAxis, S: WalkAxis> {
    _order: PhantomData<(A, S)>,
}

/// A rank-3 declared walk `[A, B, S]`, sticked on `S`. Same sealing as [`Walk2`].
pub(crate) struct Walk3<A: WalkAxis, B: WalkAxis, S: WalkAxis> {
    _order: PhantomData<(A, B, S)>,
}

impl<A: WalkAxis, S: WalkAxis> Walk2<A, S> {
    /// The `layoutDimOrder_` this walk declares, in walk order.
    pub(crate) fn order(&self) -> [&'static str; 2] {
        [A::NAME, S::NAME]
    }
    /// The stick axis — always the walk's LAST axis.
    pub(crate) fn stick(&self) -> &'static str {
        S::NAME
    }
}

impl<A: WalkAxis, B: WalkAxis, S: WalkAxis> Walk3<A, B, S> {
    /// The `layoutDimOrder_` this walk declares, in walk order.
    pub(crate) fn order(&self) -> [&'static str; 3] {
        [A::NAME, B::NAME, S::NAME]
    }
    /// The stick axis — always the walk's LAST axis.
    pub(crate) fn stick(&self) -> &'static str {
        S::NAME
    }
}

impl Walk2<InAxis, OutAxis> {
    /// The SHARED 2-D KERNEL walk `[in, out]`, stick `out` — the weight broadcast across
    /// `mb` and the batch. Rank-2 stick-on-last classifies stick-blocked (`Kernel`): the
    /// device tile is `[out/stick, in, stick]`, dxp reconstructs it from `-1` extents, and
    /// the per-core `out` corner strides by `in·stick` (a whole stick group).
    pub(crate) fn kernel_shared() -> Self {
        Walk2 {
            _order: PhantomData,
        }
    }
}

impl Walk2<MbAxis, InAxis> {
    /// The plain 2-D matmul ACTIVATION walk `[mb, in]`, stick `in`. Rank-2 stick-on-last
    /// classifies stick-blocked (`RowBlocked`): rows interleave inside each stick group,
    /// the `mb` corner strides by one stick width, and dxp reconstructs from `-1`.
    pub(crate) fn input_rows_by_k() -> Self {
        Walk2 {
            _order: PhantomData,
        }
    }
}

impl Walk2<MbAxis, OutAxis> {
    /// The plain 2-D matmul OUTPUT walk `[mb, out]`, stick `out`. Same stick-blocked
    /// residency as [`Walk2::input_rows_by_k`], on the N stick.
    pub(crate) fn output_rows_by_n() -> Self {
        Walk2 {
            _order: PhantomData,
        }
    }
}

impl Walk3<MbAxis, YAxis, InAxis> {
    /// ⛔ The ON-HARDWARE-PROVEN mq==1 shared-kernel batched INPUT walk `[mb, y, in]` — the walk
    /// whose row-major stride assignment gives `mb` the batch BLOCK `y·in` and `y` ONE stick
    /// (`in`). A head-major operand (`qs` head `h`, row `r` at `h·mb·in + r·in`) has row pitch
    /// `in` and head stride `mb·in` — the OTHER assignment. The two coincide exactly at
    /// `mb == 1`, which is the ONLY regime this walk has ever been proven in: at `mb > 1` a
    /// PINNED (`maxDimSizes_` = actual) walk of this order declares the strides SWAPPED
    /// (measured at mq=23: `{mb:23, y:1}`, `maxDimSizes_ [23,4,64]` — mb-stride 256 / y-stride
    /// 64 against the tensor's real 64 / mq·hd).
    ///
    /// PRIVATE — the only door is the proven regime's [`RungRegime::input_walk`], and the
    /// request regime's associated order is `[y, mb, ·]`, so a batch-decode rung cannot take the
    /// walk that is right only at one row: this type does not fit its regime's walk.
    fn input_batch_inner_mq1_proven() -> Self {
        Walk3 {
            _order: PhantomData,
        }
    }
}

impl Walk3<MbAxis, YAxis, OutAxis> {
    /// ⛔ The ON-HARDWARE-PROVEN mq==1 batched OUTPUT walk `[mb, y, out]` — same stride
    /// assignment as [`Walk3::input_batch_inner_mq1_proven`] on the N stick: `mb` gets the
    /// batch block `y·out`, `y` one stick, while the head-major score buffer's row pitch is
    /// `out` and head stride `mb·out`. Coincides with the physical layout only at `mb == 1`,
    /// and is private for the same reason as its input twin.
    fn output_batch_inner_mq1_proven() -> Self {
        Walk3 {
            _order: PhantomData,
        }
    }
}

impl Walk3<YAxis, MbAxis, InAxis> {
    /// The batched bmm INPUT walk `[y, mb, in]` — batch OUTERMOST. Row-major provenance:
    /// `y` strides by `mb·in` (one head PLANE — the head-major head stride at any `mb`,
    /// `mb` being the DEVICE extent so a declared physical row count sets the plane) and
    /// `mb` by `in` (the row pitch). This is the assignment that matches a head-major
    /// activation at EVERY `mb`; the batch-inner order `[mb, y, in]` swaps those two
    /// strides when pinned (see [`Walk3::input_batch_inner_mq1_proven`]) and is reachable
    /// only through the proven regime.
    pub(crate) fn input_head_outermost() -> Self {
        Walk3 {
            _order: PhantomData,
        }
    }
}

impl Walk3<YAxis, InAxis, OutAxis> {
    /// The per-batch 3-D KERNEL walk `[y, in, out]`, stick `out` — `y` carries the head,
    /// striding one `in·out` block per batch (each head its OWN K/V; the whole difference
    /// from [`Walk2::kernel_shared`]).
    pub(crate) fn kernel_per_head() -> Self {
        Walk3 {
            _order: PhantomData,
        }
    }
}

impl Walk3<YAxis, MbAxis, OutAxis> {
    /// The batched bmm OUTPUT walk `[y, mb, out]` — batch outermost, same provenance as
    /// [`Walk3::input_head_outermost`] on the N stick: `y` one head plane (`mb·out`),
    /// `mb` one row (`out`). The batch-inner `[mb, y, out]` is reachable only through
    /// the proven regime.
    pub(crate) fn output_head_outermost() -> Self {
        Walk3 {
            _order: PhantomData,
        }
    }
}

/// One work-slice corner component ALONG A NAMED AXIS, in device elements. The axis is the
/// TYPE, so a start-address term cannot be composed without saying which axis it steps —
/// the per-core fp8 kernel offset takes `Corner<InAxis>`/`Corner<OutAxis>`, and handing it
/// the corner components in the wrong order is an `E0308`, not a silent transposition.
pub(crate) struct Corner<A: WalkAxis> {
    elems: u64,
    _axis: PhantomData<A>,
}

impl<A: WalkAxis> Corner<A> {
    /// The corner component, for the offset fold.
    pub(crate) const fn elems(&self) -> u64 {
        self.elems
    }
}

/// The most places a packed kernel has: its dims are distinct [`crate::wire::Dim`]s.
const PACK_RANK: usize = crate::wire::Dim::COUNT;

/// ⭐ THE PACKED fp8 W8A8 KERNEL'S DEVICE FRAME — BLOCKS OF PACKS. Its `in` (K) and `out` (N)
/// places, found by name, are one pack staged OUT-STICK-MAJOR (its RetileDescriptor), `K·N`
/// codes; every other place indexes the packs a bank, a page gather or a batched transpose lays one
/// after another, outermost first — the kernel a batched contraction reads batch `x`'s block of at
/// `x·K·N`, which the tape proves against the view's stated blocks
/// ([`crate::wire::Blocks`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Fp8KernelPack {
    rank: usize,
    ext: [u64; PACK_RANK],
    in_at: usize,
    out_at: usize,
}

impl crate::tape::Tokens for Fp8KernelPack {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        crate::tape::put!(out, "Fp8KernelPack::baked({}, ", self.rank);
        self.ext.tokens(w, out);
        crate::tape::put!(out, ", {}, {})", self.in_at, self.out_at);
    }
}

impl Fp8KernelPack {
    /// The frame a bake minted, re-stated as the constant it is.
    pub const fn baked(
        rank: usize,
        ext: [u64; PACK_RANK],
        in_at: usize,
        out_at: usize,
    ) -> Fp8KernelPack {
        assert!(
            rank <= PACK_RANK && in_at < rank && out_at < rank && in_at != out_at,
            "a packed kernel's in and out are two of its places"
        );
        Fp8KernelPack {
            rank,
            ext,
            in_at,
            out_at,
        }
    }

    /// The frame of a kernel view of `layout` over its device extents `host_size`, place for
    /// place: its `in` and `out` places by name.
    pub(crate) fn of(
        name: &str,
        layout: &[&str],
        host_size: &[u64],
    ) -> Result<Fp8KernelPack, crate::superdsc_error::SuperDscError> {
        let at = |axis: &str| {
            layout.iter().position(|&d| d == axis).ok_or_else(|| {
                crate::superdsc_error::SuperDscError(format!(
                    "packed fp8 kernel '{name}': its layout {layout:?} names no '{axis}' place"
                ))
            })
        };
        let (in_at, out_at) = (at(InAxis::NAME)?, at(OutAxis::NAME)?);
        let mut ext = [0u64; PACK_RANK];
        ext[..host_size.len()].copy_from_slice(host_size);
        Ok(Fp8KernelPack {
            rank: host_size.len(),
            ext,
            in_at,
            out_at,
        })
    }

    /// The pack's K rows.
    pub(crate) const fn k_rows(&self) -> u64 {
        self.ext[self.in_at]
    }

    /// The pack's N columns.
    pub(crate) const fn n_cols(&self) -> u64 {
        self.ext[self.out_at]
    }

    /// The `in` (K-row) component of a corner over this frame's places.
    const fn in_corner(&self, corner: &[usize]) -> Corner<InAxis> {
        Corner {
            elems: corner[self.in_at] as u64,
            _axis: PhantomData,
        }
    }

    /// The `out` (N-column) component of a corner over this frame's places.
    const fn out_corner(&self, corner: &[usize]) -> Corner<OutAxis> {
        Corner {
            elems: corner[self.out_at] as u64,
            _axis: PhantomData,
        }
    }

    /// The pack a corner sits in: its block places, outermost first, folded over their extents.
    const fn block(&self, corner: &[usize]) -> u64 {
        let (mut block, mut p) = (0u64, 0);
        while p < self.rank {
            if p != self.in_at && p != self.out_at {
                block = block * self.ext[p] + corner[p] as u64;
            }
            p += 1;
        }
        block
    }

    /// Device element offset of the stick a corner lies in: its pack's first code, `block·K·N`,
    /// then inside the pack its `out` stick, `(n/64)·(K·64)`, and its `in` pair, `(i/2)·128`. A
    /// stick's own order (the stager's) is no term of a start: every law over this frame steps
    /// whole sticks ([`Self::steps_whole_sticks`]), so every core's corner is a stick's first code.
    /// For the decode out-split corner (`i = 0`, `n = c·perN`) the term is `c·perN·K`,
    /// per-core-contiguous.
    pub(crate) const fn stage_off(&self, corner: &[usize]) -> u64 {
        let k = self.k_rows();
        let (i, n) = (
            self.in_corner(corner).elems(),
            self.out_corner(corner).elems(),
        );
        let (out_gran, in_gran) = (
            crate::work::FP8_PACKED_KERNEL_OUT_GRAN as u64,
            crate::work::FP8_PACKED_KERNEL_IN_GRAN as u64,
        );
        // A stick is `out_gran` columns of `in_gran` rows.
        self.block(corner) * k * self.n_cols()
            + (n / out_gran) * (k * out_gran)
            + (i / in_gran) * (in_gran * out_gran)
    }

    /// Whether `steps` (a law's corner step at each of this frame's places) moves every corner by
    /// whole sticks: the `out` place by whole [`crate::work::FP8_PACKED_KERNEL_OUT_GRAN`] columns,
    /// the `in` place by whole [`crate::work::FP8_PACKED_KERNEL_IN_GRAN`] rows.
    pub(crate) const fn steps_whole_sticks(
        &self,
        steps: &[Option<(crate::wire::Dim, u32)>],
    ) -> bool {
        const fn whole(step: Option<(crate::wire::Dim, u32)>, gran: u32) -> bool {
            match step {
                Some((_, step)) => step % gran == 0,
                None => true,
            }
        }
        whole(steps[self.out_at], crate::work::FP8_PACKED_KERNEL_OUT_GRAN)
            && whole(steps[self.in_at], crate::work::FP8_PACKED_KERNEL_IN_GRAN)
    }
}
