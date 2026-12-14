// SPDX-License-Identifier: Apache-2.0
//! Typed FRONTEND core for the SuperDSC (SDSC) emitter — a Rust port of
//! torch-spyre's `torch_spyre/_inductor/op_spec.py` (`OpSpec`/`TensorArg`) and
//! the FRONTEND half of `codegen/compute_ops.py`.
//!
//! The whole point of this module is to make the historical SuperDSC bug
//! classes UNREPRESENTABLE rather than runtime-checked:
//!
//! * (a) a sub-stick split of the matmul N (output stick) / K (reduction stick)
//!   extents — [`StickExtent`] can only be constructed for a multiple of the
//!   data-format stick (`fp16 = 64`), and the work-division divides its STICK
//!   COUNT, so a per-core extent is a whole multiple of 64 by arithmetic.
//! * (b)/(f) over-subscription of the 32 cores or a frontend corelet split —
//!   [`WorkPlan`] is a SEALED proof produced ONLY by [`WorkPlan::divide`], which
//!   asserts `product(splits) ≤ 32` and `≥1 stick/core` for every stick dim, and
//!   carries no corelet field at all (corelet is the const [`ACTIVE_CORELETS`]).
//! * (c) a `startAddr` fold whose `[core,corelet]` factors disagree with the
//!   declared `coreFoldProp_`/`coreletFoldProp_` — [`SdscFoldSet`] is the single
//!   source of truth for all fold factors and [`crate::wire::AddrMint`] copies them from
//!   it; there is no public field setter to diverge them.
//! * (d) a `scale_`/`device_dims`/layout rank mismatch — [`TensorArg`] is generic
//!   over the device rank `const D: usize`, so `scale: [Scale; D]`,
//!   `device_dims: [IterSym; D]` and the layout `[&'static str; D]` share the
//!   SAME `D` (a mismatch is a compile error). Erased via [`AnyTensorArg`].
//! * (e) an `IterSym` that is not a key of the op's iteration space — `IterSym`
//!   is ONLY mintable from a [`WorkPlan`].
//! * (f)/(#6) a hand-set `exUnit` on a matmul — [`ExUnit`] is a sealed newtype
//!   produced ONLY by [`OpFunc::ex_unit`].
//! * register-file `memOrg_` (the DtException 1535 root cause) — [`MemOrg`] is a
//!   sealed struct with exactly `hbm`/`lx`; there is no API to add a register
//!   file in the frontend.
//!
//! The typed core does NOT derive `Serialize`. The wire structs in [`crate::wire`] do;
//! [`emit_sdsc`](crate::emit::emit_sdsc) is the sole bridge. (That module used to be in the target
//! crate this leaf must not depend on, so this could not be a link; it has since moved in, so it is
//! one again.)

#![allow(non_snake_case)]

use crate::superdsc_error::SuperDscError;
use crate::wire::Dim;
use crate::work_split::Splits;
use std::marker::PhantomData;
use std::num::NonZeroU32;

// ───────────────────────────────────────────────────────────────────────────
// Hardware constants. The core count is a fact of the card generation
// ([`crate::device_gen::DeviceGen::CORES`], read through `Baked`), not a constant here.
// ───────────────────────────────────────────────────────────────────────────

/// Corelets declared per core in the FRONTEND SDSC = 1 (matches torch-spyre's
/// `compute_ops.py` `coreletFoldProp_`={factor_:1} / `numCoreletsUsed_`:1). The
/// L3 scheduler decides the real corelet split — the frontend does NOT
/// pre-specify it. Promoted from a convention to a const the [`WorkPlan`] cannot
/// influence (witness (f)): there is no corelet field anywhere in the frontend.
pub const ACTIVE_CORELETS: u32 = 1;

// ───────────────────────────────────────────────────────────────────────────
// LX scratchpad capacity — the binding limit for the time-tiling (coarse_tile)
// pass. SINGLE SOURCE OF TRUTH, shared with the wire module. The pass fits every
// op it tiles inside `USABLE_LX_BYTES`, and the typed [`TimeTile`] witness makes a
// shape that cannot fit a `cargo build` `Err` BEFORE the bundle is ever baked.
// ⛔ It is not a law that every op's per-core slab must fit — but an unbatched
// matmul's KERNEL load has the chip's EAR ceiling ([`KernelSpan::fits_ear`]), past which
// whole-dxp is refused by the toolchain and the op takes the trips.
// ───────────────────────────────────────────────────────────────────────────

/// LX scratchpad bytes PER CORE on dd2 = 2 MiB — READ from the baked
/// generation's table (`<Baked as DeviceGen>::LX_CAPACITY_BYTES`), which
/// states the vendor's own default (`sysdef.h:169 lxCap = 2 * 1024 * 1024`)
/// and the torch-spyre confirmation (`scratchpad/allocator.py:305`,
/// `sentient_dd2_sysconfig.json`) under its citation.
pub const LX_CAPACITY_BYTES: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::LX_CAPACITY_BYTES;

/// LX live-set budget for fused-segment planning: SEVEN EIGHTHS of the per-core
/// LX ([`LX_CAPACITY_BYTES`]) — the 7/8 leaves headroom for a node's transient
/// temporaries and the planner's model-vs-mechanism gap. ONE source for every
/// consumer: the emulator's fusion planner reads it (`lx_fusion_budget`), and
/// the emu prefill-width derivation in the forward macro reads it through this
/// crate. Its provenance is the measured fused-MLP overflow without it (llama
/// m=32: a whole transformer MLP fused into one segment and overflowed LX).
pub const LX_FUSION_BUDGET_BYTES: u64 = LX_CAPACITY_BYTES * 7 / 8;

/// The DXP-reserved fraction of the LX scratchpad (torch-spyre
/// `config.py:41 dxp_lx_frac_avail = 0.2`). The frontend may only PLAN against
/// `1 - DXP_LX_FRAC_AVAIL` of the pad; the rest is the toolchain's working set.
pub const DXP_LX_FRAC_AVAIL: f64 = 0.2;

/// LX bytes the frontend may PLAN a per-core tile into. A clearly-named TUNABLE
/// const so a future double-buffer ping-pong (halve) or 1× start (full pad) is a
/// one-line change, not a scattered float at the call site. Today =
/// `floor(LX_CAPACITY_BYTES * (1 - DXP_LX_FRAC_AVAIL))` = `floor(2 MiB * 0.8)` =
/// `1_677_721` B, mirroring torch-spyre `allocator.py:305` exactly. (Start the
/// fit check at this 0.8× value; if on-card still hits 1535, halve it for the
/// double-buffer overlap — a tunable, not a structural change. See design risk
/// #3.)
pub const USABLE_LX_BYTES: u64 = 1_677_721;

/// ⭐ THE KERNEL'S MUTABLE SPAN — the L3 address range one whole-dxp matmul's kernel load walks, in
/// elements of its operand format: the core's `out` extent times the WHOLE `in`. The kernel is laid
/// stick-major by `out`, so each `out` step strides the full `in` — dxp's own `initMASData` terms for
/// the load (`MutableAddrSplitting.cpp`: `Σ (trips − 2) · coeff`, the `out` chunks at stride
/// `in · chunk` plus the `in` chunks inside one) stay under this product, read on gemma-4-12b's
/// lm-heads: 31,457,280 bounds dxp's 30,670,720 (one row, `out` split 32), and 125,829,120 bounds
/// its 124,927,872 (two rows, `out` split 8). Minted only by [`KernelSpan::of_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KernelSpan(u64);

impl KernelSpan {
    /// The span of the division the whole-dxp form would run.
    pub fn of_plan(plan: &WorkPlan) -> KernelSpan {
        KernelSpan(
            plan.per_core_extent(crate::wire::Dim::Out) as u64
                * plan.extent(crate::wire::Dim::In) as u64,
        )
    }

    /// The span, in elements.
    pub const fn elems(self) -> u64 {
        self.0
    }

    /// ⭐ dxp's EAR LAW — the span fits the L3 units' EAR register: `2^L3_EAR_BITS` sticks of the
    /// operand's elements (`hasMutableAddrOverflow` against `getMaxMutableRange / elem_bits`, i.e.
    /// `2^EAR · bytesPerStick · 8 / elem_bits`). `df` is the operand's residency format (an fp8 W8A8
    /// kernel's stick holds twice the elements). A span that fits is one dxp accepts whole; past it
    /// the op takes the LX-fit time trips over `out`.
    pub fn fits_ear(self, df: Df) -> bool {
        self.0
            <= (1u64
                << <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::L3_EAR_BITS)
                * df.elems_per_stick() as u64
    }
}

/// LX bytes the VENDOR dxp SCHEDULER can actually allocate a single op into — a
/// different, much smaller budget than [`USABLE_LX_BYTES`], and the binding one
/// for one op's LX demand. Two vendor facts compose:
///
/// 1. `reserveFrontendLx` (ProgramLayout.cpp:81-98) carves
///    `memCapacity × DXP_LX_FRAC_AVAIL` out of the scheduler-visible capacity
///    BEFORE any op is placed — and the scheduler-visible capacity is already
///    the 64 KiB-truncated `lxCapacity` (2 MiB − 64 KiB), not the raw 2 MiB.
///    So the free pool is `floor((2 MiB − 64 KiB) × (1 − 0.2))` = **406,323 B**.
/// 2. `allocAllMem` (L3DlOpsScheduler.cpp:6455) charges each gathered op
///    `2 buffers × value-capacity + 2 buffers × output-capacity` at its MINIMUM
///    chunk candidate (one page), i.e. **4 × one entry's bytes**.
///
/// Pod-proven on the 26b expert door (group_15/sdsc_79.json, wall #6): the
/// gate/up page of 180,224 B ⇒ demand 720,896 B > 406,323 B ⇒
/// `Expect valid chunk size that fits in LX` (L3DlOpsScheduler.cpp:2242).
/// Control RC=1; `DXP_LX_FRAC_AVAIL=1.0` ⇒ RC=0; shrinking ONLY Tensor0's
/// maxDimSizes[0] 1408→704 ⇒ RC=0 with init_binary emitted — the refusal keys
/// on the page width alone, exactly this arithmetic.
pub const VENDOR_LX_SCHED_BYTES: u64 = (LX_CAPACITY_BYTES - 64 * 1024) / 5;

const _: () = assert!(
    VENDOR_LX_SCHED_BYTES == 406_323,
    "vendor LX scheduler budget: (2 MiB - 64 KiB) * 0.8 = 406,323 B"
);

/// LX the dxp memory tracker manages per core: the 2 MiB scratchpad less the 64 KiB the toolchain keeps
/// for program and debug data (`sys-arch-spec/sysdef.cpp:211`, `lxCapacity = lxCap - 64 * 1024`).
/// `reserveFrontendLx` reads its `memCapacity`.
pub const LX_TRACKER_CAPACITY_BYTES: u64 = LX_CAPACITY_BYTES - 64 * 1024;

/// dxp's allocation granularity, in bytes. The tracker is built at `bytesPerStick` (128), and every
/// reservation is rounded up to it.
pub const LX_ALLOCATION_GRANULARITY_BYTES: u64 = 128;

/// ⭐⭐⭐ WHERE THE FRONTEND's LX ENDS AND dxp's BEGINS, on every core: an exclusive upper bound, in bytes.
///
/// dbo's `reserveFrontendLx` (`dbo/src/Transforms/ProgramLayout.cpp:81-98`) marks
/// `int64_t reserved = memCapacity * (1 - lx_avail_frac)` bytes of each core's LX tracker taken, from
/// address 0, before it places any op. `lx_avail_frac` is `DXP_LX_FRAC_AVAIL`, default 0.2. The tracker
/// rounds the reservation up to its 128-byte granularity. dxp then allocates every landing, staging
/// buffer and spill AT OR ABOVE this address. torch-spyre computes the same boundary for its own LX
/// planning (`scratchpad/allocator.py`, `_lx_planning_size`).
///
/// So `[0, FRONTEND_LX_END)` is the only LX a pinned intermediate may occupy. A pin past it shares bytes
/// with whatever dxp places there, and dxp cannot see it. Measured: every landing in a real granite
/// bundle sits in sticks `[12698, 14778]`, and stick 12698 is exactly this address.
///
/// ⛔ IT IS A CONTRACT CONSTANT, NOT A PER-BUNDLE VALUE. Its inputs are the scratchpad size, the 64 KiB
/// program reservation, the granularity and `DXP_LX_FRAC_AVAIL`'s default: the bake's compile is
/// dxp's in Rust (`dxp_frontend`), whose frontend reserves the LX at that default and reads no knob.
/// `FRONTEND_LX_END == 1_625_344` is pinned by `the_frontend_lx_end_is_dbos_reservation`, which
/// recomputes it from dbo's own formula.
pub const FRONTEND_LX_END: u64 = {
    let reserved = (LX_TRACKER_CAPACITY_BYTES as f64 * (1.0 - DXP_LX_FRAC_AVAIL)) as u64;
    reserved.div_ceil(LX_ALLOCATION_GRANULARITY_BYTES) * LX_ALLOCATION_GRANULARITY_BYTES
};

const _: () = assert!(
    FRONTEND_LX_END == 1_625_344,
    "the frontend LX end: round_up_128(trunc((2 MiB - 64 KiB) * (1 - 0.2))) = 1,625,344 B"
);

/// fp16 = 2 bytes / element. The emitter is fp16-only ([`Fp16::WORD_LENGTH`]);
/// this alias documents the residency-byte arithmetic in [`WorkPlan::time_tile_for_lx`].
pub const FP16_BYTES: u64 = 2;

/// f16 ELEMENT budget for one whole-region pointwise live set — the pointwise row-block
/// guards read this (the builder's elementwise/silumul arms and the Triton splice's
/// fallthroughs, which must agree about which of them takes a node). `EW_LX_ELEMS` f16
/// elements ≈ 2 MB = `LX_CAPACITY_BYTES`; the SAME reasoning as a per-core tile fit,
/// applied to the tiles a pointwise program holds resident together.
pub const EW_LX_ELEMS: u64 = 1024 * 1024;

/// How many `[rows, cols]` tiles of one elementwise lowering are LIVE AT ONCE — what
/// `EW_LX_ELEMS` is divided by. Silu's decomposition is the worst case (`x`, `neg`,
/// `exp`, the splat `1.0`, the denominator, the result); a binary op holds three.
/// ⛔ THE BUDGET IS THE LIVE SET, NOT ONE TILE: sizing a block so a single tile fits is
/// what produced `ArithMulf: LX capacity exceeded` on a `[64, 8192]` block (each tile
/// 1 MB, three resident).
pub const EW_SILU_LIVE_TILES: u32 = 6;
/// The binary-op live set (two operands and the result).
pub const EW_BINARY_LIVE_TILES: u32 = 3;
/// The silu-mul live set: gate, up, neg, exp, the splat, denom, silu, y — EIGHT tiles,
/// the widest live set in the model.
pub const SILU_MUL_LIVE_TILES: u32 = 8;
/// The block-copy live set: the one tile it loads and stores.
pub const BLOCK_COPY_LIVE_TILES: u32 = 1;

/// How many ROWS of a `cols`-wide region keep `live` tiles inside [`EW_LX_ELEMS`] —
/// ONE LAW, shared by the deleted builder's row-block arms (`lower_elementwise_node_rows`,
/// `lower_scalarmul_node`'s `by_row`, `KtirFunc::silu_mul`) and the Triton splice's
/// pointwise constexprs, so the two paths cannot disagree about a block height and
/// emit windows that overlap or leave a gap.
///
/// ⛔ NOT ONE ROW. A row at a time is correct and fits trivially, but it emits `m`
/// copies of every op, and a forward's cost is dominated by PER-OP work: at the m=96
/// prefill rung that put 3.7 s of a 5.6 s forward outside the GEMMs entirely. Blocking
/// at the widest height that still fits is what keeps both the LX bound and the op
/// count.
pub fn rows_per_block(cols: u32, live: u32) -> u32 {
    ((EW_LX_ELEMS / live.max(1) as u64 / cols.max(1) as u64) as u32).max(1)
}

// ───────────────────────────────────────────────────────────────────────────
// (a) DataFormat + StickExtent — the fp16-stick / multiple-of-stick witness.
// ───────────────────────────────────────────────────────────────────────────

/// Sealed data-format trait carrying the per-stick element count. fp16 = 64
/// elems / 128 B stick. (fp32 = 32, fp8/int8 = 128 — present for completeness;
/// the emitter is fp16-only today.)
///
/// ⭐ THE STICK WIDTH IS THE DEVICE'S OWN QUOTIENT LAW, not a per-format
/// literal: the vendor states `getNumElemsInStick = (STICK_BYTESIZE << 3) >>
/// bitWidth` (util/sendefs/dataType.h:22-24, with `#define STICK_BYTESIZE
/// 128` at :9) — elems per stick = the baked generation's `FLIT_BYTES` /
/// this format's `WORD_LENGTH` — and its `dataFormatToStickSize` map
/// (util/sendefs/sendefs.h:65-72) holds exactly that quotient for all
/// twelve of its rows, packed int2/int4 included. Every impl below derives
/// `ELEMS_PER_STICK` by that law, and `superdsc_opspec::tests` pins each
/// derived value against the vendor map's own row.
///
/// A format is a zero-variant TYPE-LEVEL marker, so it is `Copy` and `Debug` by its own trait: a
/// value generic over its format (`StickExtent<DF>`, `LandingFrame<DF>`, `IndexSelectPage<DF>`)
/// derives `Copy`/`Debug` under `DF: DataFormat` alone.
pub trait DataFormat: private::SealedDf + Copy + core::fmt::Debug {
    const ELEMS_PER_STICK: u32;
    /// DeepTools `dataFormat_` string.
    const NAME: &'static str;
    /// `wordLength` (bytes per element). 128-byte stick / elems-per-stick.
    const WORD_LENGTH: u32;
    /// The runtime [`Df`] this type-level marker corresponds to — the bridge that
    /// lets a `DF`-generic emitter stamp the erased `ItDim`/`TensorArg` fields from
    /// its COMPILE-TIME format, so the stick basis a work-division sees can only be
    /// this format's (fp8 ⇒ 128), never a hand-picked constant.
    const DF: Df;
}

/// fp16 — the storage/compute format for the matmul PE + activations. 64 elems / 128 B stick.
#[derive(Clone, Copy, Debug)]
pub enum Fp16 {}
impl DataFormat for Fp16 {
    // 64 = Gen1's 128-B flit / 2-B word (the stick law on the trait's doc).
    const ELEMS_PER_STICK: u32 = ktir_core::ddl_binds::stick_elems(Self::WORD_LENGTH as u64);
    const NAME: &'static str = "SEN169_FP16";
    const WORD_LENGTH: u32 = 2;
    const DF: Df = Df::Fp16;
}

/// fp32 (IEEE_FP32) — 32 elems / 128 B stick, 4 bytes/elem. Used ONLY by the fp32-SFP-merge split-K
/// accumulation path: the matmul PE stays fp16 (RCUDD1A has no fp32 PE — SEN1P5-only), but the split-K
/// partials are merged with fp32 SFP `add` ops (`broadcast_ops.ddl` binds "add" for [fp16, fp32]) so the
/// accumulation approaches the fp32 golden (a GPU gemm's `c_scratch: float`). 4-byte, so the byte/stride
/// math must NOT reuse `Fp16::WORD_LENGTH` for fp32 tensors (the `_bf16`-marker shortcut fails here).
#[derive(Clone, Copy, Debug)]
pub enum Fp32 {}
impl DataFormat for Fp32 {
    // 32 = Gen1's 128-B flit / 4-B word (the stick law on the trait's doc).
    const ELEMS_PER_STICK: u32 = ktir_core::ddl_binds::stick_elems(Self::WORD_LENGTH as u64);
    const NAME: &'static str = "IEEE_FP32";
    const WORD_LENGTH: u32 = 4;
    const DF: Df = Df::Fp32;
}

/// SENINT8 — signed 8-bit integer weight residency (torch-spyre `DataFormats::SENINT8`,
/// `csrc/module.cpp:303`). **128 elems / 128-byte stick, 1 byte/elem** — exactly HALF the
/// fp16 residency (64 elems / 128-byte stick, 2 bytes/elem), which IS the decode
/// HBM-bandwidth win: the weight stays PACKED (1 byte) in HBM and is DMA'd packed, then
/// dequantized ON-CARD (SFP `int8·scale→f16`, or a SENINT8 PE-matmul input — both listed
/// supported: `dataflow_architecture.md:162,268` "int8 on SFP+PE"; the int8 stick is 128
/// elems / 128 B per `work_division_planning.md:118 device_dtype.elems_per_stick()`).
/// A resident int8 weight that instead materialized f16-dense (2 bytes) would be the
/// REJECTED dequant-on-load reward-hack — `senint8_resident_is_half_fp16_footprint`
/// (in the sdsc crate) is the fail-first guard against exactly that (RED if WORD_LENGTH==2).
#[derive(Clone, Copy, Debug)]
pub enum SenInt8 {}
impl DataFormat for SenInt8 {
    // 128 = Gen1's 128-B flit / 1-B word, the packed int8 residency (the
    // stick law on the trait's doc).
    const ELEMS_PER_STICK: u32 = ktir_core::ddl_binds::stick_elems(Self::WORD_LENGTH as u64);
    const NAME: &'static str = "SENINT8";
    const WORD_LENGTH: u32 = 1; // 1 byte/elem — the packed int8 residency (½ f16 = the bandwidth win)
    const DF: Df = Df::SenInt8;
}

/// SEN143_FP8 — E4M3 (1-4-3) 8-bit float weight/activation residency (torch-spyre `DataFormats`, hw doc
/// "int/fp8 on SFP+PE"; DDL `%type_fp8 = SEN143_FP8`). 128 elems / 128-byte stick, 1 byte/elem — HALF the
/// fp16 residency (the ÷2 decode-bandwidth win), same stick geometry as [`SenInt8`]. IBM PR #2401 (89ac601)
/// wired the fp8 quant/dequant (qfp8ch, fp8todl16, quantize/dequantize_fp8_with_scale); the DDL
/// `matmulfp8`/`batchmatmulfp8` kernels (bmm.ddl:55,60) consume fp8×fp8 → fp16 (%ptsum_fp accumulate). A
/// tensor's fp8-ness is the arg's typed [`Df::Fp8`] (`TensorArg::with_df`), driving its `wordLength` /
/// `stickSize_` / `dataFormat_` — NOT a `_fp8` name substring.
#[derive(Clone, Copy, Debug)]
pub enum Fp8 {}
impl DataFormat for Fp8 {
    // 128 = Gen1's 128-B flit / 1-B word, the packed fp8 residency (the
    // stick law on the trait's doc).
    const ELEMS_PER_STICK: u32 = ktir_core::ddl_binds::stick_elems(Self::WORD_LENGTH as u64);
    const NAME: &'static str = "SEN143_FP8";
    const WORD_LENGTH: u32 = 1; // 1 byte/elem — packed fp8 residency (½ f16 = the ÷2 bandwidth win)
    const DF: Df = Df::Fp8;
}

/// ⭐⭐⭐⭐⭐ SENUINT32 — THE **ONLY** FORMAT A GATHER'S INDEX TENSOR MAY CARRY. 32 elems / 128-byte
/// stick, 4 bytes per entry.
///
/// ⛔ IT IS NOT THE VALUE OPERAND'S FORMAT, AND THAT MISTAKE WAS IN THIS FILE. `attach_gather_index`
/// gave the index operand `self.args[value_idx].view().df` — fp16 — on the reasoning that "an index
/// lives where the value does and is read at the same word length". The second half is false. Verified
/// against the vendor's own fixtures, where the index and value LDS are independent:
///
/// ```text
/// dxp/test/test_gather_1core/sdsc_1.json          index: KERNEL_IDX wordLength 4 SENUINT32
///                                                value: OUTPUT     wordLength 2 SEN169_FP16
/// dcg/.../test/sdsc_add_paged_l3lu.json           index: KERNEL_IDX wordLength 4 SENUINT32
/// dcg/.../test/sdsc_identity_gather.json          index: KERNEL_IDX wordLength 4 SENUINT32
/// primaryDsInfo_ KERNEL_IDX stickSize_ [32]  vs   OUTPUT stickSize_ [64]
/// ```
///
/// NOT A SILENT DEFECT, WHICH IS THE ONE MERCY HERE: `L3DlOpsScheduler.cpp:5928` is
/// `DT_CHECK(indexLds.wordLength == 4)` and `GatherIndexConversion.cpp:133` is
/// `DT_CHECK(inputLds.dataFormat_ == DataFormats::SENUINT32)`, so a 2-byte index fails the BAKE. It
/// would still have been a wrong emission shipped as "descriptor-verified" — the vendor-fixture test
/// compared the alloc nodes, and the alloc node carries no dataFormat field at all (it lives on the
/// `labeledDs_` entry joined by `ldsIdx_`), which is exactly why the diff was green.
///
/// The host side needs no change: `ConvertData_gather_idx` accepts `IEEE_INT32 -> SENUINT32` (and
/// int64), and nothing else — so int32 host entries were right all along.
#[derive(Clone, Copy, Debug)]
pub enum SenUint32 {}
impl DataFormat for SenUint32 {
    // 32 = Gen1's 128-B flit / 4-B word (the stick law on the trait's doc).
    const ELEMS_PER_STICK: u32 = ktir_core::ddl_binds::stick_elems(Self::WORD_LENGTH as u64);
    const NAME: &'static str = "SENUINT32";
    const WORD_LENGTH: u32 = 4;
    const DF: Df = Df::SenUint32;
}

/// ⭐ A FLOATING FORMAT'S LARGEST FINITE VALUE — `torch.finfo(dtype).max`, stated ONCE per format.
/// spyre-inference's `quantize_kv` saturates to it before narrowing a value to a smaller float
/// (`fmax = torch.finfo(dtype).max`, `ops/reshape_and_cache.py:23`); the splice hands the KV pool
/// format's to the write kernel as its `FMAX` constexpr.
pub trait FloatFormat: DataFormat {
    const FMAX: f32;
}

impl FloatFormat for Fp16 {
    const FMAX: f32 = half::f16::MAX.to_f32_const();
}

impl FloatFormat for Fp32 {
    const FMAX: f32 = f32::MAX;
}

impl FloatFormat for Fp8 {
    const FMAX: f32 = ktir_core::codec::E4M3_FMAX;
}

/// ⭐ WHAT A CONTRACTION CONTRACTS — read once, off its operands' element types: f16 values, or
/// the e4m3 codes of a contraction whose activations are quantized per row (W8A8, the device's
/// `matmulfp8` / `batchmatmulfp8`, [`OpSpec::contract_codes`]). Its output is f16 either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Contracted {
    /// f16 × f16.
    Values,
    /// e4m3 × e4m3, accumulated in DL16-f16.
    Codes,
}

impl Contracted {
    /// The contraction of an activation `a` and a kernel `w` of these element types; `None` for a
    /// pair the device contracts in neither form.
    pub fn of(a: ktir_core::dtypes::DType, w: ktir_core::dtypes::DType) -> Option<Self> {
        use ktir_core::dtypes::DType;
        match (a, w) {
            (DType::F16, DType::F16) => Some(Contracted::Values),
            (DType::Fp8E4m3, DType::Fp8E4m3) => Some(Contracted::Codes),
            _ => None,
        }
    }

    /// The format the operands are read at — what they cost where they are held.
    pub const fn operand_df(self) -> Df {
        match self {
            Contracted::Values => Df::Fp16,
            Contracted::Codes => Df::Fp8,
        }
    }

    /// The elements one stick of the activation holds along the contraction axis: the axis is
    /// whole sticks of the operands' own format.
    pub const fn k_stick(self) -> u32 {
        self.operand_df().elems_per_stick()
    }

    /// The contraction axis `k` as whole sticks of the operands' format, by that format's own stick
    /// law ([`StickExtent`]).
    pub fn whole_k(self, k: crate::extent::Extent) -> Result<(), String> {
        match self {
            Contracted::Values => StickExtent::<Fp16>::of(k).map(drop),
            Contracted::Codes => StickExtent::<Fp8>::of(k).map(drop),
        }
    }
}

mod private {
    /// Seals [`DataFormat`](super::DataFormat) so only the formats defined in this
    /// module (`Fp16`, `Fp32`, `SenInt8`) can implement it. `Scale`/`OpFunc` are
    /// sealed by being concrete enums — no external crate can add a variant.
    pub trait SealedDf {}
    impl SealedDf for super::Fp16 {}
    impl SealedDf for super::Fp32 {}
    impl SealedDf for super::SenInt8 {}
    impl SealedDf for super::Fp8 {}
    impl SealedDf for super::SenUint32 {}

    /// Seals [`WalkAxis`](super::WalkAxis) so the axis vocabulary is the four markers defined in
    /// this module (`MbAxis`, `YAxis`, `InAxis`, `OutAxis`).
    pub trait SealedAxis {}
    impl SealedAxis for super::MbAxis {}
    impl SealedAxis for super::YAxis {}
    impl SealedAxis for super::InAxis {}
    impl SealedAxis for super::OutAxis {}
}

/// **Value-level** mirror of the [`DataFormat`] sealed marker trait — the ONE dtype a dataspace
/// carries, threaded on [`TensorArg`]/[`ArgView`] so per-tensor dtype is a TYPE the emitter reads,
/// not a substring of the dataspace name. Every constant delegates to the corresponding type-level
/// `DataFormat` impl, so the numbers live in exactly one place (the impls above); this enum is the
/// total by-value dispatch onto them. It REPLACES the old `name.contains("_fp8")` string-sniffing
/// (`word_length_for` / `stick_elems_for` / `dataformat_for`): a missing or mistyped name suffix can
/// no longer silently downgrade a tensor to fp16 (½-residency weight read as 2-byte, `matmulfp8` read
/// as `matmul`) — the dtype is declared once, at the arg, and checked by the compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Df {
    /// SEN169_FP16 — the default storage/compute format (matmul PE + activations). 2-byte / 64-stick.
    Fp16,
    /// IEEE_FP32 — 4-byte / 32-stick. The split-K fp32-SFP-merge partials only.
    Fp32,
    /// SEN143_FP8 (E4M3) — 1-byte / 128-stick. Packed fp8 weight/activation (½ fp16 = the ÷2 bandwidth win).
    Fp8,
    /// SENINT8 — 1-byte / 128-stick. Packed int8 weight residency (½ fp16).
    SenInt8,
    /// BF16E — 2-byte / 64-stick (fp16 geometry, wider exponent). DORMANT: no emitter site creates a
    /// bf16 dataspace today (the score path stays SEN169_FP16; bf16-output matmul is dxp-rejected). Kept
    /// representable for main's `lower_attn_node` bf16-operand check.
    Bf16,
    /// ⭐ SENUINT32 — 4-byte / 32-stick. A GATHER'S INDEX TENSOR AND NOTHING ELSE. See [`SenUint32`]
    /// for why it cannot be the value operand's format.
    SenUint32,
}

impl Df {
    /// Every format, in declaration order.
    pub const ALL: [Df; 6] = [
        Df::Fp16,
        Df::Fp32,
        Df::Fp8,
        Df::SenInt8,
        Df::Bf16,
        Df::SenUint32,
    ];

    /// Elements per 128-byte stick — from the type-level [`DataFormat`] impl (single source of truth).
    pub const fn elems_per_stick(self) -> u32 {
        match self {
            Df::Fp16 => <Fp16 as DataFormat>::ELEMS_PER_STICK,
            Df::Fp32 => <Fp32 as DataFormat>::ELEMS_PER_STICK,
            Df::Fp8 => <Fp8 as DataFormat>::ELEMS_PER_STICK,
            Df::SenInt8 => <SenInt8 as DataFormat>::ELEMS_PER_STICK,
            Df::Bf16 => <Fp16 as DataFormat>::ELEMS_PER_STICK, // BF16E shares fp16 geometry (2-byte / 64-stick)
            Df::SenUint32 => <SenUint32 as DataFormat>::ELEMS_PER_STICK,
        }
    }
    /// ⭐ THE STICK PAD-UP, stated once: the whole sticks of this format a `logical`-element axis
    /// occupies, in elements — [`StickExtent::padding`]'s law, read where the format is a value.
    /// `Err` only for an empty axis, which occupies no stick.
    pub fn stick_padded(self, logical: u32) -> Result<u32, String> {
        ktir_core::ddl_binds::stick_padded(logical, u64::from(self.word_length())).ok_or_else(
            || {
                format!(
                    "an axis of 0 elements occupies no {}-element {self:?} stick",
                    self.elems_per_stick()
                )
            },
        )
    }
    /// Bytes per element (`wordLength`) — from the type-level [`DataFormat`] impl.
    pub const fn word_length(self) -> u32 {
        match self {
            Df::Fp16 => <Fp16 as DataFormat>::WORD_LENGTH,
            Df::Fp32 => <Fp32 as DataFormat>::WORD_LENGTH,
            Df::Fp8 => <Fp8 as DataFormat>::WORD_LENGTH,
            Df::SenInt8 => <SenInt8 as DataFormat>::WORD_LENGTH,
            Df::Bf16 => <Fp16 as DataFormat>::WORD_LENGTH,
            Df::SenUint32 => <SenUint32 as DataFormat>::WORD_LENGTH,
        }
    }
    /// DeepTools `dataFormat_` string — from the type-level [`DataFormat`] impl (`Bf16` has no marker type).
    pub const fn dataformat(self) -> &'static str {
        match self {
            Df::Fp16 => <Fp16 as DataFormat>::NAME,
            Df::Fp32 => <Fp32 as DataFormat>::NAME,
            Df::Fp8 => <Fp8 as DataFormat>::NAME,
            Df::SenInt8 => <SenInt8 as DataFormat>::NAME,
            Df::Bf16 => "BF16E",
            Df::SenUint32 => <SenUint32 as DataFormat>::NAME,
        }
    }
}

/// ⭐ EVERY FORMAT FILLS ONE FLIT EXACTLY: its word bytes times its elements per stick is the chip's
/// `FLIT_BYTES` (the vendor's `getNumElemsInStick` quotient), so a stick's elements and an element's
/// bytes are the format's two views of one fact.
const _: () = {
    let flit = <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::FLIT_BYTES;
    let mut i = 0;
    while i < Df::ALL.len() {
        let df = Df::ALL[i];
        assert!(df.word_length() as u64 * df.elems_per_stick() as u64 == flit);
        i += 1;
    }
};

/// A stick-axis extent whose ONLY constructor succeeds iff `elems` is a whole
/// multiple of `DF::ELEMS_PER_STICK` (witness (a)). Matmul N (output stick) and
/// K (reduction stick) extents are wrapped in this, so a non-multiple-of-64 N/K
/// cannot reach the splitter (it surfaces as a `cargo`-level lowering `Err`, not
/// an on-card DtException 1535 / L3DlOpsScheduler:1040).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickExtent<DF: DataFormat> {
    elems: crate::extent::Extent,
    _df: PhantomData<DF>,
}

impl<DF: DataFormat> StickExtent<DF> {
    /// Build a stick extent. `Err` iff `elems` is not a whole multiple of the
    /// stick — this is the (a) guard, surfaced at SubtileIR-lowering time.
    pub fn new(elems: u32) -> Result<Self, String> {
        Self::of(crate::extent::Extent::lit(elems))
    }

    /// [`Self::new`] of an extent with its dim: `Err` on the same law, the dim kept.
    pub fn of(extent: crate::extent::Extent) -> Result<Self, String> {
        let elems = extent.get();
        if elems == 0 || !elems.is_multiple_of(DF::ELEMS_PER_STICK) {
            return Err(format!(
                "stick extent {elems} is not a whole multiple of the {}-elem {} stick \
                 (sub-stick tiles are rejected by the dxp scheduler, L3DlOpsScheduler:1040)",
                DF::ELEMS_PER_STICK,
                DF::NAME
            ));
        }
        Ok(StickExtent {
            elems: extent,
            _df: PhantomData,
        })
    }

    /// ⭐ THE STICK-PADDED EXTENT — the whole sticks a `logical`-element axis occupies on the
    /// device. The allocator hands out whole sticks, so a sub-stick axis IS this many elements
    /// wide in memory, and an op walking it walks the pad lanes too: the vendor pads every
    /// iteration space to stick alignment (`_get_padded_iteration_space`,
    /// codegen/superdsc.py:477-507). What the pad lanes hold is the reader's concern, stated once
    /// per reader: a reduction over the axis masks them with its identity
    /// (`reduce_coordinate_mask`), a pointwise op computes them unmasked ("Unmasked, the valid
    /// lanes are correct", `_get_coordinate_mask`), and a contraction over a padded K is refused
    /// at its own door. `Err` only for an empty axis, which occupies no stick.
    pub fn padding(logical: u32) -> Result<Self, String> {
        Self::new(DF::DF.stick_padded(logical)?)
    }

    /// Element extent.
    pub fn elems(&self) -> u32 {
        self.elems.get()
    }

    /// The element extent, with its dim.
    pub fn extent(&self) -> crate::extent::Extent {
        self.elems
    }

    /// Stick count = `elems / ELEMS_PER_STICK` (≥1 by the ctor invariant).
    pub fn stick_count(&self) -> u32 {
        self.elems.get() / DF::ELEMS_PER_STICK
    }
}

/// The device TILE layout of a tensor — the SINGLE typed source from which the
/// per-core start stride (emitter `per_core_addr`) AND the host re-tile descriptor
/// (the C++ shim's weight staging, via the manifest) BOTH derive, so they cannot
/// silently disagree. That disagreement was the matmul bug: scratchy uploaded the
/// weight row-major flat while the per-core address used a row-major stride, but the
/// PT systolic array reads the DEVICE tile layout — a `[a,b]` weight sticked on `b`
/// lives on-device as `[b/STICK, a, STICK]` (the b-stick-tile OUTERMOST), confirmed
/// against torch-spyre `SpyreTensorLayout` / `test_tensor_layout` ([512,256] fp16 →
/// device_size [4,512,64]). Routing both consumers through this witness makes the
/// "host re-tile ⟺ per-core stride" mismatch unrepresentable (the silent-numeric
/// analogue of the StickExtent DtException guard). The stick extent is validated via
/// [`StickExtent`] so a non-stick-multiple is a `cargo` Err, never an on-card fault.
#[derive(Clone, Debug)]
pub struct DeviceTileLayout<DF: DataFormat> {
    /// Host dim names in layout order (e.g. `["in","out"]` for a matmul KERNEL).
    layout: Vec<&'static str>,
    /// Innermost stick axis (one of `layout`).
    stick: &'static str,
    /// Host extents in layout order.
    host_size: Vec<u64>,
    stick_idx: usize,
    _df: PhantomData<DF>,
}

impl<DF: DataFormat> DeviceTileLayout<DF> {
    /// Sole constructor. `Err` (a `cargo build` failure) if the stick axis is absent
    /// from `layout`, ranks mismatch, or the stick extent is not a whole multiple of
    /// the stick (the last routed through [`StickExtent`], reusing that witness).
    pub fn new(
        layout: &[&'static str],
        stick: &'static str,
        host_size: &[u64],
    ) -> Result<Self, SuperDscError> {
        if layout.len() != host_size.len() {
            return Err(SuperDscError(format!(
                "DeviceTileLayout: layout {layout:?} (rank {}) and host_size {host_size:?} \
                 (rank {}) differ",
                layout.len(),
                host_size.len()
            )));
        }
        let stick_idx = layout.iter().position(|&d| d == stick).ok_or_else(|| {
            SuperDscError(format!(
                "DeviceTileLayout: stick '{stick}' not in layout {layout:?}"
            ))
        })?;
        StickExtent::<DF>::new(host_size[stick_idx] as u32).map_err(SuperDscError)?;
        Ok(Self {
            layout: layout.to_vec(),
            stick,
            host_size: host_size.to_vec(),
            stick_idx,
            _df: PhantomData,
        })
    }

    /// The scratchy `per_core_addr` multiplier for dim `d`: the device per-ELEMENT
    /// stride such that `off += slice_idx · per_core_extent(d) · THIS` lands a core on
    /// the start of its device tile. For the STICK dim, its tile axis is OUTERMOST
    /// on-device, so advancing one stick element crosses the whole inner tile → the
    /// product of all NON-stick host extents (KERNEL `[in,out]` stick=out → `in`).
    /// For a non-stick dim it is the row-major inner product (extents to its right),
    /// unchanged from the pre-fix behaviour so activation INPUT/OUTPUT addresses (m=1)
    /// don't shift. THIS is the matmul cos→1.0 fix, now the sole producer of the stride.
    pub fn per_core_stride_elems(&self, d: &str) -> u64 {
        if d == self.stick {
            self.host_size
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != self.stick_idx)
                .map(|(_, &e)| e)
                .product()
        } else if let Some(i) = self.layout.iter().position(|&x| x == d) {
            self.host_size[i + 1..].iter().product()
        } else {
            1
        }
    }

    /// device_size in dim_map order. For the re-tiled case — a 2-D `[a,b]` sticked on
    /// its LAST dim `b` (the matmul KERNEL) — this is `[b/STICK, a, STICK]` (b-tile
    /// OUTER, a, stick), matching torch-spyre's rank-2 `get_generic_stick_layout`
    /// `{d1,d0,d1}`. Other shapes (activations, never host-re-tiled) get a flat
    /// `[total/STICK, STICK]` that still round-trips byte-for-byte.
    pub fn device_size(&self) -> Vec<u64> {
        let (mut extents, _, _) = self.disk_order_outer();
        extents.push(DF::ELEMS_PER_STICK as u64);
        extents
    }

    /// The device axes OUTSIDE the stick against the on-disk buffer — their extents and host
    /// strides, outermost first — and the host stride between a stick's consecutive lanes: the one
    /// statement of the tile's form, which [`device_size`](Self::device_size) and
    /// [`stride_map_disk_order`](Self::stride_map_disk_order) end with the stick's lanes in order.
    fn disk_order_outer(&self) -> (Vec<u64>, Vec<u64>, u64) {
        let stk = DF::ELEMS_PER_STICK as u64;
        if self.layout.len() == 2 && self.stick_idx == 1 {
            // `host_size` is the LOGICAL `[in, out]`; on disk that buffer is `[out, in]`.
            let (a, b) = (self.host_size[0], self.host_size[1]);
            (vec![b / stk, a], vec![stk * a, 1], a)
        } else {
            let total: u64 = self.host_size.iter().product();
            (vec![total / stk], vec![stk], 1)
        }
    }

    /// stride_map: the host-element stride per device axis, so the host re-tile is
    /// `device(coord) = host[Σ coord·stride_map]`. For 2-D `[a,b]` stick=b over device
    /// `[b/STICK, a, STICK]`: `[STICK, b, 1]` → `host_off = t·STICK + i·b + s`.
    pub fn stride_map(&self) -> Vec<u64> {
        let stk = DF::ELEMS_PER_STICK as u64;
        if self.layout.len() == 2 && self.stick_idx == 1 {
            vec![stk, self.host_size[1], 1]
        } else {
            vec![stk, 1]
        }
    }

    /// [`stride_map`](Self::stride_map) against the ON-DISK `[b, a]` buffer instead of the logical
    /// `[a, b]` one — i.e. the same gather, reading the weight in the orientation safetensors stores
    /// it, so nothing has to transpose it first.
    ///
    /// A GEMM weight is stored `[out, in]` and the graph wants `[in, out]`, so the worker transposes
    /// every one at load: 4.4s of granite-3.1-8b's 6.94s `load_weights`, writing a full second copy of
    /// the model. But the re-tile below is ALREADY a strided gather — it reads
    /// `host[Σ coord·stride_map]` per element and never assumes contiguity. Feeding it the disk
    /// orientation is two swapped strides, not a data movement:
    ///
    /// ```text
    /// host [in,out] (transposed):  device(t,i,s) <- host[i·out + t·STK+s]   [STK,    out, 1  ]
    /// host [out,in] (on disk):     device(t,i,s) <- host[(t·STK+s)·in + i]  [STK·in, 1,   in ]
    /// ```
    ///
    /// Same output bytes, same element count, one fewer pass over the model.
    ///
    /// TRADE-OFF, worth measuring rather than assuming: the shim's re-tile has a fast path when the
    /// INNERMOST device axis is contiguous in the source (`stride_map` ending in 1), which lets it
    /// `memcpy` a row at a time. That holds for the transposed map and NOT for this one, where the
    /// innermost stride is `in`. So this trades a whole pass for a slower gather.
    pub fn stride_map_disk_order(&self) -> Vec<u64> {
        let (_, mut strides, lane) = self.disk_order_outer();
        strides.push(lane);
        strides
    }

    /// The on-device byte size = `prod(device_size)·WORD_LENGTH` — used to size-check
    /// the staged weight against the host buffer.
    pub fn device_bytes(&self) -> u64 {
        self.device_size().iter().product::<u64>() * DF::WORD_LENGTH as u64
    }
}

impl DeviceTileLayout<Fp8> {
    /// The float8 re-tile with each stick staged in the order `fp8todl16` reads back in order
    /// ([`FP8TODL16_STAGING`](crate::element_arrangement::FP8TODL16_STAGING)): the device extents
    /// and on-disk host strides of [`device_size`](Self::device_size) and
    /// [`stride_map_disk_order`](Self::stride_map_disk_order), the stick's lanes in order replaced
    /// by the staging's axes. A float8 buffer read only through the widen is staged so.
    pub fn disk_order_widen_staged(&self) -> (Vec<u64>, Vec<u64>) {
        let (mut extents, mut strides, lane) = self.disk_order_outer();
        for a in crate::element_arrangement::FP8TODL16_STAGING {
            extents.push(u64::from(a.extent));
            strides.push(u64::from(a.lanes) * lane);
        }
        (extents, strides)
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (g) PackedInt8Scale — the SENINT8 per-group dequant contract (sealed).
// ───────────────────────────────────────────────────────────────────────────

/// The per-group scale plan for a PACKED [`SenInt8`] weight — the typed contract that
/// carries the f16 scale shape alongside the 1-byte-resident int8 codes, so the on-card
/// dequant (`w[k] = scale[scale_index_for(k)] · q[k]`, symmetric affine, bias 0 / no
/// zero-point — the math grounded in scratchy's CUDA `affine_dequant_b8_bf16`) has a
/// provably-consistent scale index for every code.
///
/// Fields are PRIVATE; the SOLE constructor [`PackedInt8Scale::new`] enforces the
/// **GroupDivides** invariant — `group_size` MUST divide `k_elems` exactly, so every one
/// of the `k_elems` int8 codes belongs to EXACTLY one of the `groups = k_elems/group_size`
/// scales (no orphan code, no orphan scale). A mismatch is a `cargo build`-surfaced `Err`
/// (the SDSC bundle is baked at build time), NEVER a runtime assert. `group_size` is a
/// [`NonZeroU32`] so a zero group size is unrepresentable at the type level. Per-CHANNEL
/// symmetric int8 is the `group_size == k_elems` case (`groups == 1`); per-GROUP is any
/// exact divisor (e.g. g64). The int8 codes stay 1-byte resident ([`SenInt8::WORD_LENGTH`]
/// == 1) — proven half the f16 footprint by `senint8_resident_is_half_fp16_footprint`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedInt8Scale {
    k_elems: u32,
    group_size: NonZeroU32,
    groups: u32,
}

impl PackedInt8Scale {
    /// Sole constructor. `Err` (a build-time bake failure) unless `group_size` divides
    /// `k_elems` exactly and `k_elems > 0` (the **GroupDivides** guard). No runtime assert.
    pub fn new(k_elems: u32, group_size: NonZeroU32) -> Result<Self, SuperDscError> {
        let g = group_size.get();
        if !Self::group_divides(k_elems, group_size) {
            return Err(SuperDscError(format!(
                "PackedInt8Scale: group_size {g} does not divide k_elems {k_elems} exactly \
                 — a partial final group would leave int8 codes with no scale (or a scale with \
                 no codes). Refusing to construct (GroupDivides witness)."
            )));
        }
        Ok(Self {
            k_elems,
            group_size,
            groups: k_elems / g,
        })
    }

    /// The pure **GroupDivides** predicate [`new`](Self::new) branches on: `group_size`
    /// divides `k_elems` exactly and `k_elems > 0`. `new` returns `Ok` iff this holds and
    /// `Err` otherwise — by construction it is the SOLE branch condition. Factored out as a
    /// pure `const fn` so the guard's LOGIC is Kani-verifiable directly (locked by
    /// `senint8_packed_scale_rejects_indivisible_group`) without the model checker having to
    /// model the `Err`-string `format!` (an I/O leaf, factored out like the float-ALU leaf
    /// the transcendental proofs skip).
    pub const fn group_divides(k_elems: u32, group_size: NonZeroU32) -> bool {
        k_elems != 0 && k_elems.is_multiple_of(group_size.get())
    }

    /// The number of f16 scales this weight carries = `k_elems / group_size` (≥1 by ctor).
    pub fn groups(&self) -> u32 {
        self.groups
    }

    /// The group (scale index) that dequantizes int8 code `k`: `k / group_size`. Provably
    /// in `[0, groups)` for every `k < k_elems` (the covering map — no code is unscaled),
    /// locked by `senint8_dequant_scale_index_is_covering_partition`.
    pub fn scale_index_for(&self, k: u32) -> u32 {
        k / self.group_size
    }

    /// Codes per group (the ctor's `group_size`).
    pub fn group_size(&self) -> u32 {
        self.group_size.get()
    }

    /// Total int8 codes (the reduction / in-feature extent).
    pub fn k_elems(&self) -> u32 {
        self.k_elems
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (g2) Fp8W8A8Dequant — the fp8 W8A8 output-dequant scale contract (sealed).
// ───────────────────────────────────────────────────────────────────────────

/// The fp8 W8A8 output-dequant scale contract: `out[m,n] = raw_fp16[m,n] · w_scale[n] · a_scale[m]`.
/// `w_scale` is PER-CHANNEL (one f16 per output channel `n`, STATIC from the ckpt); `a_scale` is PER-TOKEN
/// (one f16 per row `m`, DYNAMIC, computed on-card via `quantscalepertoken`). BOTH are CONSTANT ALONG the
/// K (reduction) axis, so they FACTOR OUT of the matmul sum ⇒ dequant is a single OUTPUT scale, NOT a
/// per-K-block scale (this is exactly why per-channel/per-token is the turnkey scheme vs blockwise, which
/// varies along K). Sealed: the SOLE constructor [`Fp8W8A8Dequant::new`] enforces `w_scale` sized to
/// `n_channels` and `a_scale` to `m_rows` — a mis-axised scale (e.g. `w_scale` sized to rows) would dequant
/// the WRONG axis, and is a `cargo build`-surfaced `Err` (bundle baked at build time), NEVER runtime
/// garbage. Scheme = the RedHatAI granite fp8-dynamic ckpt; the ÷2 residency win is the fp8 WEIGHT itself
/// (proven by `fp8_resident_half_*`), independent of this scale plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8W8A8Dequant {
    m_rows: u32,
    n_channels: u32,
}

impl Fp8W8A8Dequant {
    /// Sole constructor. `Err` (a build-time bake failure) unless `w_scale_len == n_channels` (PER-CHANNEL
    /// weight scale) AND `a_scale_len == m_rows` (PER-TOKEN activation scale). No runtime assert.
    pub fn new(
        m_rows: u32,
        n_channels: u32,
        w_scale_len: u32,
        a_scale_len: u32,
    ) -> Result<Self, SuperDscError> {
        if !Self::scales_well_shaped(m_rows, n_channels, w_scale_len, a_scale_len) {
            return Err(SuperDscError(format!(
                "Fp8W8A8Dequant: w_scale_len {w_scale_len} must == n_channels {n_channels} (PER-CHANNEL \
                 weight scale) AND a_scale_len {a_scale_len} must == m_rows {m_rows} (PER-TOKEN activation \
                 scale) — a mis-axised scale dequantizes the wrong axis. Refusing to construct."
            )));
        }
        Ok(Self { m_rows, n_channels })
    }

    /// The pure shape predicate [`new`](Self::new) branches on (factored out so the guard LOGIC is
    /// Kani-verifiable without modeling the `format!` I/O leaf — mirrors `PackedInt8Scale::group_divides`).
    pub const fn scales_well_shaped(
        m_rows: u32,
        n_channels: u32,
        w_scale_len: u32,
        a_scale_len: u32,
    ) -> bool {
        w_scale_len == n_channels && a_scale_len == m_rows
    }

    /// The `(w_scale index, a_scale index)` that dequantizes output element `(m, n)`: `w` by output CHANNEL
    /// `n`, `a` by TOKEN `m`. In-range + covering for every `(m < m_rows, n < n_channels)`, locked by
    /// `fp8_w8a8_dequant_scale_indices_covering`.
    pub const fn scale_indices(m: u32, n: u32) -> (u32, u32) {
        (n, m) // (w_scale[n], a_scale[m])
    }

    pub fn m_rows(&self) -> u32 {
        self.m_rows
    }
    pub fn n_channels(&self) -> u32 {
        self.n_channels
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (b)/(f) WorkPlan — sealed proof of the work-division. Sole minter of IterSym.
// ───────────────────────────────────────────────────────────────────────────

/// An iteration dimension fed to the work-division. `is_stick` carries the
/// stick count (already divided by the per-stick element count) so the split
/// divides STICK COUNT, keeping per-core extents stick-aligned by arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItDim {
    /// Which dim it is.
    pub dim: crate::wire::Dim,
    /// Element extent of the dim, and the dim it is the value of.
    pub size: crate::extent::Extent,
    /// Reduction dim (matmul K): split last, ≤1 may carry a >1 split.
    pub is_reduction: bool,
    /// Stick (innermost device) axis: split basis is the stick COUNT, not elems.
    pub is_stick: bool,
    /// The device format of the operand this dim indexes — the SOLE source of the
    /// stick basis (`df.elems_per_stick()`: fp16=64, fp8/int8=128). The work-division
    /// [`WorkPlan::divide`] splits a stick dim by its `df`-derived stick COUNT and
    /// rejects (`Err`, at emit) any split leaving a core a sub-`df`-stick tile — so an
    /// fp8 (128-lane) matmul that splits at the fp16 64-granularity is a Rust-surfaced
    /// error, NOT an on-card `DtException L3DlOpsScheduler:1040`. Non-stick dims ignore it.
    pub df: Df,
}

impl ItDim {
    /// dxp's name for the dim.
    pub const fn name(&self) -> &'static str {
        self.dim.name()
    }
}

/// ⭐ AN OP'S ITERATION DIMS, AS A VALUE — at most one of each [`Dim`], in the op's own order (the order
/// its splitters break ties in), held in place: `Copy`, `const`-constructible, no heap. Reads as the
/// `[ItDim]` it holds, and by dim ([`Self::get`]).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct OpDims {
    dims: [ItDim; Dim::COUNT],
    len: usize,
}

impl OpDims {
    /// `dims`, in order. Each [`Dim`] at most once: a dim twice is not an iteration space, and a
    /// `const` that states one fails to compile.
    pub const fn of(dims: &[ItDim]) -> OpDims {
        const UNUSED: ItDim = ItDim {
            dim: Dim::In,
            size: crate::extent::Extent::lit(0),
            is_reduction: false,
            is_stick: false,
            df: Df::Fp16,
        };
        let mut out = [UNUSED; Dim::COUNT];
        let mut seen = [false; Dim::COUNT];
        let mut i = 0;
        while i < dims.len() {
            let d = dims[i].dim as usize;
            assert!(!seen[d], "an op iterates each dim at most once");
            seen[d] = true;
            out[i] = dims[i];
            i += 1;
        }
        OpDims {
            dims: out,
            len: dims.len(),
        }
    }

    /// The dims, in the op's order.
    pub const fn as_slice(&self) -> &[ItDim] {
        self.dims.split_at(self.len).0
    }

    /// The op's `dim`, if it iterates one.
    pub const fn get(&self, dim: Dim) -> Option<ItDim> {
        let mut i = 0;
        while i < self.len {
            if self.dims[i].dim as usize == dim as usize {
                return Some(self.dims[i]);
            }
            i += 1;
        }
        None
    }

    /// The op's `dim`, to change in place.
    pub fn get_mut(&mut self, dim: Dim) -> Option<&mut ItDim> {
        self.dims[..self.len].iter_mut().find(|d| d.dim == dim)
    }
}

impl std::ops::Deref for OpDims {
    type Target = [ItDim];
    fn deref(&self) -> &[ItDim] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for OpDims {
    fn deref_mut(&mut self) -> &mut [ItDim] {
        &mut self.dims[..self.len]
    }
}

/// A core count no larger than its budget, with no public constructor — minted only by
/// [`WorkPlan::divide`] (witness (b): the product of the splits is `≤` the [`CoreBudget`] by
/// type, not by a runtime re-check) and [`WorkPlan::replicate`] (all cores,
/// no splits — the LX-producer shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoresUsed(u32);
impl CoresUsed {
    pub fn get(&self) -> u32 {
        self.0
    }
}

/// One core's slice INDEX along one split dim — `0..split_of(dim)`, the value
/// `coreIdToWkSlice_` carries per `(core, dim)`. It is an ORDINAL, not an element count:
/// the ONLY way it becomes an address term is [`WorkPlan::corner_elems`], which pairs it
/// with the SAME plan's per-core extent for that dim. A slice index multiplied by any
/// other quantity (a stride, a stick width, another dim's extent) no longer type-checks —
/// that hand product is the mq>1 conflation class this type removes.
///
/// Constructors are NAMED for their provenance: the mixed-radix core decomposition
/// ([`crate::work_split::WorkSplit::slice_of`]) and the unsplit dim. Serializes as the bare integer, so
/// `coreIdToWkSlice_` is byte-identical on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceIndex(u32);

impl SliceIndex {
    /// The slice index of an UNSPLIT dim — every core holds the whole dim, so its
    /// work-slice corner along it is slice 0.
    pub const UNSPLIT: SliceIndex = SliceIndex(0);

    /// Minted by the mixed-radix decomposition of a core id over the split dims
    /// ([`crate::work_split::WorkSplit::slice_of`]): the `core_id % split` digit for one dim.
    pub const fn of_core_decomposition(digit: u32) -> SliceIndex {
        SliceIndex(digit)
    }

    /// The slice's number along its dim.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The number the slice indices `digits` make in mixed radix, each with the slice count of its
    /// dim, the first the lowest digit: the inverse of [`crate::work_split::WorkSplit::slice_of`] over
    /// those dims (dxp's `getCrossCoreReductionGroupInfo` numbers its groups and chains so).
    pub fn mixed_radix(digits: impl IntoIterator<Item = (SliceIndex, u32)>) -> u32 {
        let mut value = 0;
        let mut radix = 1;
        for (digit, count) in digits {
            value += digit.0 * radix;
            radix *= count;
        }
        value
    }
}

impl serde::Serialize for SliceIndex {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

/// ⭐ THE CORE BUDGET — how many of the BAKED generation's
/// ([`Baked`](crate::device_gen::Baked)) cores one op may be divided over. SEALED: the field is
/// private and the constructors are [`Self::whole`] (public — the budget of every division that
/// is a correctness law of its own) and [`Self::for_bytes`] (crate-private;
/// [`crate::work::EwDivision::budget`] is its only caller, where the byte law is applied), so no
/// caller can hand the splitter a count it computed itself.
///
///   * [`Self::whole`] — every core the generation has. The budget of every division that is a
///     correctness law of its own (a gather's entries, a walk's row groups, a matmul's cost search,
///     a replicated LX producer), and of every op whose bytes fill the card anyway.
///   * [`Self::for_bytes`] — the cores an elementwise op's bytes pay for: one core per
///     [`DeviceGen::BYTES_PER_CORE`](crate::device_gen::DeviceGen::BYTES_PER_CORE) of the bytes it
///     moves, at least one, at most every core. A descriptor's fixed cost grows with the cores it is
///     spread over while its byte cost is flat for a few KiB a core, so a decode-sized op is cheapest
///     on the few cores its bytes need.
///
/// `WorkPlan::divide` holds every split to the budget's [`Self::get`], so a split past it is a
/// `cargo build` `Err`.
pub struct CoreBudget {
    cores: u32,
}

impl Clone for CoreBudget {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for CoreBudget {}
impl std::fmt::Debug for CoreBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CoreBudget({}/{})",
            self.cores,
            crate::device_gen::BUILD_CORES
        )
    }
}

impl CoreBudget {
    /// Every core of the baked generation.
    pub const fn whole() -> Self {
        CoreBudget {
            cores: crate::device_gen::BUILD_CORES,
        }
    }

    /// The cores `bytes` of operand traffic pay for: `ceil(bytes / BYTES_PER_CORE)`, clamped to
    /// `1..=CORES`. SEALED crate-private: [`crate::work::EwDivision::budget`] — where the byte
    /// law is stated — is its only caller.
    pub(crate) const fn for_bytes(bytes: u64) -> Self {
        let want = bytes
            .div_ceil(<crate::device_gen::Baked as crate::device_gen::DeviceGen>::BYTES_PER_CORE);
        let cores = if want < 1 {
            1
        } else if want > crate::device_gen::BUILD_CORES as u64 {
            crate::device_gen::BUILD_CORES
        } else {
            want as u32
        };
        CoreBudget { cores }
    }

    /// The budget's core count — what the splitter is handed and the split product is held to.
    pub const fn get(self) -> u32 {
        self.cores
    }
}

/// An iteration-space symbol. SEALED: the only way to obtain one is
/// [`WorkPlan::iter_sym`] / [`WorkPlan::iter_syms`], so any `IterSym` referenced
/// by a [`TensorArg`] is guaranteed to be a key of the op's iteration space
/// (witness (e), enforced by construction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct IterSym {
    name: &'static str,
    // Private unit field so external code cannot brace-construct one.
    _seal: (),
}
impl IterSym {
    pub fn name(&self) -> &'static str {
        self.name
    }
}

/// The SEALED work-division proof (witnesses (b) and (f)). Private fields; the
/// only constructor is [`WorkPlan::divide`].
#[derive(Clone, Debug)]
pub struct WorkPlan {
    /// Ordered iteration dims (extent + stick flag), the iteration vocabulary.
    dims: OpDims,
    /// Each dim's split count (1 = unsplit). `product ≤` the budget by ctor.
    splits: Splits,
    cores: CoresUsed,
}

impl WorkPlan {
    /// Build a work-division for `dims`, capped at the `budget`'s cores. Runs the supplied
    /// `splitter` (the cost-model / 3-pass distribute_cores ported in the wire
    /// module) and ASSERTS the (b) invariants:
    ///   * `product(splits) ≤ budget.get()`,
    ///   * every STICK dim keeps `≥1 stick / core` (stick_count(size) ≥ split).
    ///
    /// A violation is a `cargo`-surfaced `Err`, never an on-card DtException.
    ///
    /// `splitter` returns a `name → split` map (1-splits may be present or
    /// omitted). It is supplied by the caller so the wire module keeps its
    /// existing `matmul_cost_split`/`distribute_cores` logic verbatim — this
    /// type only OWNS the proof, not the heuristic.
    pub fn divide(
        dims: &[ItDim],
        budget: CoreBudget,
        splitter: impl FnOnce(&[ItDim], u32) -> Splits,
    ) -> Result<WorkPlan, String> {
        let cap = budget.get();
        let splits = splitter(dims, cap);

        let product: u32 = splits.product();
        if product > cap {
            return Err(format!(
                "work-division product {product} exceeds the {cap}-core budget \
                 (splits={splits:?})"
            ));
        }
        // ⛔ A STICK DIM'S PER-CORE SLICE MUST BE A WHOLE NUMBER OF STICKS — not merely ≥1.
        //
        // This clause used to check ONLY `split > sticks` ("at least one stick per core"), which is a
        // necessary condition and not a sufficient one. `out = 12800` at the fp16 64-stick is 200 sticks;
        // a 32-way split satisfies `32 <= 200` and yet hands every core `12800/32 = 400` elements =
        // **6.25 sticks**. dxp cannot schedule a sub-stick-multiple slab and refuses the whole group with
        // `DtException: There must be at least one valid candidate` (L3DlOpsScheduler:1375) — a bake
        // failure whose message names neither the op, the dim, nor the number that is wrong.
        //
        // MEASURED: that is exactly why granite-3.1-8b-instruct-FP8 stopped baking. Its MLP is 12800 wide
        // (200 sticks, and 200 is not divisible by 32), while granite-2b's 8192 is 128 sticks and 128 IS
        // divisible by 32 — so the 2b passed by ARITHMETIC LUCK and the hole stayed invisible. Any model
        // whose split dim is not a multiple of `32 * stick` trips it.
        //
        // Stated as `sticks % split == 0` the wrong split is UNCONSTRUCTABLE: `WorkPlan` is the sealed
        // proof every op's work division is minted from, so no emitter can route around this, and the
        // failure arrives at `cargo build` naming the dim, its stick count, the split and the remainder.
        for d in dims {
            let split = splits.of_dim(d.dim);
            if split > 1 && d.is_stick {
                let basis = stick_basis(d);
                let sticks = d.size.get().div_ceil(basis);
                if split > sticks {
                    return Err(format!(
                        "stick dim '{}' (size {}, {sticks} stick(s)) split {split} ways \
                             leaves <1 stick/core (L3DlOpsScheduler:1040)",
                        d.name(),
                        d.size.get()
                    ));
                }
                if sticks % split != 0 {
                    return Err(format!(
                        "stick dim '{}' (size {}, {basis}-elem sticks ⇒ {sticks} stick(s)) split \
                             {split} ways gives {} elem(s)/core = {}.{:02} sticks — a per-core slab that \
                             is not a WHOLE number of sticks, which dxp refuses to schedule \
                             (DtException 'There must be at least one valid candidate', \
                             L3DlOpsScheduler:1375). Split the STICK COUNT, not the element count: the \
                             largest divisor of {sticks} that is ≤ the core budget.",
                        d.name(),
                        d.size.get(),
                        d.size.get() / split,
                        sticks / split,
                        (sticks % split) * 100 / split
                    ));
                }
            }
        }

        Ok(WorkPlan {
            dims: OpDims::of(dims),
            splits,
            cores: CoresUsed(product),
        })
    }

    /// Build a REPLICATED work-division for `dims`: EVERY core runs the whole
    /// iteration space (`splits` empty, every core of the build's generation). The producer side of
    /// [`Allocation::Lx`] residency — LX is per-core private, so a consumer on any
    /// core can only read a byte that core's own producer pass wrote; replicating
    /// the producer puts the full tensor in every core's scratchpad, and the
    /// consumer's own work-slice corner (which `per_core_addr` folds into the LX
    /// base exactly as it does for HBM) then selects its rows there.
    ///
    /// The redundant compute is the deliberate trade: it is only ever chosen for
    /// tiny per-row scalar tensors (the rmsnorm `rinv` stick), where one copy per core
    /// — of a handful of sticks cost nothing next to the L3 store + multicast
    /// round-trip through HBM it deletes. A split division would leave the tensor
    /// partitioned across DIFFERENT cores' private scratchpads — unreadable by the
    /// cores whose slices reference rows another core wrote.
    ///
    /// Infallible by construction: no splits exist to validate (the stick-multiple
    /// guards of [`Self::divide`] apply to splits, and the per-dim extents keep
    /// their downstream `DeviceTileLayout` validation).
    pub fn replicate(dims: &[ItDim]) -> WorkPlan {
        WorkPlan {
            dims: OpDims::of(dims),
            splits: Splits::NONE,
            cores: CoresUsed(crate::device_gen::BUILD_CORES),
        }
    }

    /// `≤ budget` cores used (witness (b) by type).
    pub fn cores_used(&self) -> CoresUsed {
        self.cores
    }

    /// Split count of `dim` (1 = unsplit).
    pub const fn split_of(&self, dim: Dim) -> u32 {
        self.splits.of_dim(dim)
    }

    /// The dim of the plan a layout names `name` (layouts still name their dims, the plan types
    /// them); `None` for a name the plan has no dim of.
    fn dim_named(&self, name: &str) -> Option<Dim> {
        self.dims.iter().find(|d| d.name() == name).map(|d| d.dim)
    }

    /// [`Self::split_of`] of the dim a layout names `name` (1 for a dim the plan has not).
    pub fn split_of_name(&self, name: &str) -> u32 {
        self.dim_named(name).map_or(1, |d| self.split_of(d))
    }

    /// [`Self::extent`] of the dim a layout names `name` (1 for a dim the plan has not).
    pub fn extent_of_name(&self, name: &str) -> u32 {
        self.dim_named(name).map_or(1, |d| self.extent(d))
    }

    /// [`Self::per_core_extent`] of the dim a layout names `name` (1 for a dim the plan has not).
    pub fn per_core_extent_of_name(&self, name: &str) -> u32 {
        self.dim_named(name).map_or(1, |d| self.per_core_extent(d))
    }

    /// [`Self::corner_elems`] along the dim a layout names `name` (a dim the plan has not is one
    /// element a core).
    pub fn corner_elems_of_name(&self, name: &str, idx: SliceIndex) -> u32 {
        idx.0 * self.per_core_extent_of_name(name)
    }

    /// Each dim's split, for `numWkSlicesPerDim_`/`coreIdToWkSlice_`.
    pub const fn splits(&self) -> Splits {
        self.splits
    }

    /// The iteration dims (the vocabulary), for `N_`/`ss_`/coordInfo extents.
    pub fn dims(&self) -> &[ItDim] {
        &self.dims
    }

    /// Element extent of `dim` (≥1), looked up in the iteration space.
    pub fn extent(&self, dim: Dim) -> u32 {
        self.dims
            .iter()
            .find(|d| d.dim == dim)
            .map(|d| d.size.get())
            .unwrap_or(1)
            .max(1)
    }

    /// Mint the `IterSym` for `name` — the SOLE way to obtain one (witness (e)).
    /// `name` MUST be one of the plan's dims (panics otherwise — a programming
    /// error in the builder, not reachable from user input).
    pub fn iter_sym(&self, name: &'static str) -> IterSym {
        assert!(
            self.dims.iter().any(|d| d.name() == name),
            "IterSym('{name}') is not a dim of this WorkPlan {:?}",
            self.dims.iter().map(|d| d.name()).collect::<Vec<_>>()
        );
        IterSym { name, _seal: () }
    }

    /// Mint several `IterSym`s at once.
    pub fn iter_syms<const D: usize>(&self, names: [&'static str; D]) -> [IterSym; D] {
        names.map(|n| self.iter_sym(n))
    }

    /// ⭐⭐⭐⭐⭐ THE **INDEX OPERAND'S** OWN ITERATION SPACE — this plan with every paged dim measured in
    /// ENTRIES ([`PageExtent::entries_in`]) instead of positions, and UNSPLIT.
    ///
    /// ## Why it is a whole plan and not four divisions
    /// The emitter reads a view's extents in FOUR places, each independently: the arrangement
    /// classifier (`view_stick_layout`), the on-card walk (`maxDimSizes_`), the coordinate folds
    /// (`build_coordinates` → `plan.extent / plan.split_of`) and the per-core START
    /// (`per_core_addr` → `WorkPlan::corner_elems`, which is `slice_idx · per_core_extent`). Only the
    /// first two go through [`crate::sdsc_abstract::DeviceExtents::of_view`], so a declared extent
    /// (`TensorArg::with_device_extent`) reaches two of them and is DROPPED by the other two — which is
    /// exactly how the index came to declare 2048 entries and a 256-byte per-core step. Handing the
    /// index view a plan of its own makes all four read ONE number; there is no per-reader division to
    /// forget.
    ///
    /// ## Why the paged dims come out UNSPLIT
    /// dxp's own construction says so in words — `dsm/progCorrection.cpp:524`:
    /// *"core work division : all cores operate on all sticks of arrayB, each scattering
    /// `32/numCores` index out of 32 indicies"* — and its code gives `arrayB` (the index) **no
    /// per-core HBM offset at all** (only `arrayA`, the value, gets one), setting
    /// `arrayB_startIdx[core c] = num_index_per_core * c` instead. Both vendor fixtures agree: the
    /// paged-attention one has 32 cores and only TWO distinct index addresses. Confirmed by baking
    /// both declarations on the pod (`dxp_standalone`, `DBO_DEBUG=1`): unsplit gives ONE index address
    /// for all 32 cores, and the per-core IBR word each core reads (`c`) is unchanged.
    ///
    /// `cores` is carried through untouched: the OP still uses every core it was divided over, and
    /// `numWkSlicesPerDim_`/`coreIdToWkSlice_` are emitted from the op's own plan, never from this one.
    ///
    /// `None` when a pin names a dim this plan does not have, or does not divide it — the same refusal
    /// [`PageExtent::entries_in`] documents, surfaced as the caller's build error.
    pub fn of_index_entries(&self, pins: &[(&'static str, PageExtent)]) -> Option<WorkPlan> {
        let mut dims = self.dims;
        let mut splits = self.splits;
        for &(name, pin) in pins {
            let d = dims.iter_mut().find(|d| d.name() == name)?;
            d.size = crate::extent::Extent::lit(pin.entries_in(d.size.get())?);
            // The index is the WHOLE table on every core — see the note above.
            splits = splits.with(d.dim, 1);
        }
        Some(WorkPlan {
            dims,
            splits,
            cores: self.cores,
        })
    }

    /// Per-core extent of `dim` = `extent / split` (≥1). The work-division
    /// hands each core this much of it.
    pub fn per_core_extent(&self, dim: Dim) -> u32 {
        crate::work_split::WorkSplit::per_core_extent(self.extent(dim), self.split_of(dim))
    }

    /// The element CORNER along `name` of the work-slice at `idx` — the typed
    /// `(axis, slice-index)` pair from which a per-core start offset is derived:
    /// `idx · per_core_extent(name)`, with both factors read from THIS plan. This is
    /// the sole consumer of a [`SliceIndex`], so a slice index can only ever be scaled
    /// by its own dim's per-core extent — never by a stride or another dim's extent.
    pub fn corner_elems(&self, dim: Dim, idx: SliceIndex) -> u32 {
        idx.0 * self.per_core_extent(dim)
    }

    /// LX-fit TIME-TILING (the Rust port of torch-spyre's `coarse_tile`, reduced
    /// to the single-op case). Decide whether the per-core resident set under THIS
    /// work-division fits the [`USABLE_LX_BYTES`] scratchpad; if not, split the
    /// `tiled_dim` (always the OUTPUT stick dim `out`) into `time` trips so each
    /// per-time tile fits.
    ///
    /// `resident_bytes_fn(self, out_per_time)` returns the per-core LX residency
    /// (in bytes) when the tiled dim is sliced to `out_per_time` elements per trip.
    /// It MUST include the batch/x factor (that is why the known bmm is 576 KiB,
    /// not 37 KiB — the KERNEL term dominates and is NOT divided by the mb split).
    ///
    /// Returns:
    ///   * `Ok(None)` — `resident(per_core_out) ≤ USABLE_LX`: time = 1, today's
    ///     single-shot path (already green). No [`TimeTile`] is minted.
    ///   * `Ok(Some(TimeTile{count>1, dim}))` — the SMALLEST `time>1` dividing the
    ///     per-core STICK COUNT of `tiled_dim` for which `out_per_time =
    ///     per_core_out / time` (a) keeps `resident ≤ USABLE_LX` AND (b) is a whole
    ///     64-fp16 stick (the [`StickExtent`] / **TiledStickExtent** invariant — a
    ///     time-tile can NEVER create a sub-stick slab).
    ///   * `Err(SuperDscError)` — NO divisor fits, even tiling `tiled_dim` to single
    ///     sticks. THIS is the whole point: "matmul too big to tile on N alone"
    ///     (it would need K-time PSUM accumulation, out of scope) becomes a `cargo
    ///     build` failure, NEVER an on-card DtException 1535.
    ///
    /// `dim` is minted via [`WorkPlan::iter_sym`], so the returned [`TimeTile`] is
    /// provably a key of this op's iteration space (witness (e)).
    pub fn time_tile_for_lx(
        &self,
        resident_bytes_fn: impl Fn(&WorkPlan, u32) -> u64,
        tiled_dim: &'static str,
    ) -> Result<Option<TimeTile>, crate::superdsc_error::SuperDscError> {
        use crate::superdsc_error::SuperDscError;

        let per_core_out = self.per_core_extent_of_name(tiled_dim);
        // time=1 (no split): does the full per-core tile already fit?
        if resident_bytes_fn(self, per_core_out) <= USABLE_LX_BYTES {
            return Ok(None);
        }

        // The STICK of the tiled dim is its OPERAND device format's, NOT a hardcoded 64:
        // fp8/int8 = 128, fp16 = 64. A time-tile of an fp8 (128-lane) dim to a 64-wide slab is a
        // whole fp16 stick but HALF an fp8 stick — the exact `L3DlOpsScheduler:1070 multiple-of-stick`
        // DtException. Deriving the stick from `df` makes such a slab either a whole fp8 stick or a
        // typed `Err` here (build-time), never an on-card fault. fp16 dims are byte-identical (stk=64).
        let df = self
            .dims()
            .iter()
            .find(|d| d.name() == tiled_dim)
            .map(|d| d.df)
            .unwrap_or(Df::Fp16);
        let stk = df.elems_per_stick();

        // The per-core stick count of the tiled dim — the divisor search space.
        // `out_per_time = per_core_out / time` must stay a whole DF-stick, so we only
        // ever search divisors of the STICK COUNT (TiledStickExtent).
        let stick_count = per_core_out / stk;
        if !per_core_out.is_multiple_of(stk) || stick_count == 0 {
            return Err(SuperDscError(format!(
                "time_tile_for_lx('{tiled_dim}'): per-core extent {per_core_out} is not a whole \
                 multiple of the {stk}-elem {} stick — a time-tile cannot be derived from a \
                 sub-stick per-core slab (the spatial split should have rejected this; \
                 L3DlOpsScheduler.cpp:1040)",
                df.dataformat()
            )));
        }

        // Search divisors of the stick count ASCENDING for the smallest time>1
        // whose per-time tile fits. `time` divides `stick_count`, so
        // `out_per_time = (stick_count / time) * stk` is a whole DF-stick by arithmetic.
        for time in 2..=stick_count {
            if !stick_count.is_multiple_of(time) {
                continue;
            }
            let out_per_time = (stick_count / time) * stk;
            // Re-assert the DF-stick invariant via the SAME typed constructor the spatial split
            // uses (witness (a) / TiledStickExtent) — a sub-DF-stick slab is a propagated `Err`.
            assert_df_stick_multiple(out_per_time, df).map_err(SuperDscError)?;
            if resident_bytes_fn(self, out_per_time) <= USABLE_LX_BYTES {
                return Ok(Some(TimeTile {
                    count: time,
                    dim: self.iter_sym(tiled_dim),
                    sticks: stick_count,
                    _seal: (),
                }));
            }
        }

        // Even tiling the dim to single DF-sticks (time == stick_count, out_per_time = stk) does not
        // fit. That needs K-time PSUM accumulation (Stage 2) — refuse to bake; this Err is the
        // build-time guard for DtException 1535.
        let single_stick_resident = resident_bytes_fn(self, stk);
        Err(SuperDscError(format!(
            "time_tile_for_lx('{tiled_dim}'): per-core tile does NOT fit the {USABLE_LX_BYTES}-B \
             usable LX scratchpad even after tiling '{tiled_dim}' to single {stk}-elem {} sticks \
             (resident at out_per_time={stk} is {single_stick_resident} B > {USABLE_LX_BYTES} B). \
             This matmul needs K-time PSUM accumulation (Stage 2), which the frontend does not \
             yet emit. Refusing to bake — this would be an on-card DtException 1535 \
             (register-file / LX over-subscription). {}",
            df.dataformat(),
            self.shape_note()
        )))
    }

    /// The iteration extents and per-core slices behind an LX-fit refusal — the numbers that decide
    /// [`Self::time_tile_for_lx`]'s answer, so the message names the shape instead of only the byte
    /// count. Without it the refusal says a matmul is too big without saying which one or how it was
    /// divided, and finding that out costs a whole traced rebuild.
    fn shape_note(&self) -> String {
        let per = self
            .dims
            .iter()
            .map(|d| {
                format!(
                    "{}={}/{}={}",
                    d.name(),
                    d.size.get(),
                    self.split_of(d.dim),
                    self.per_core_extent(d.dim)
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        format!("(extent/split=per-core: {per})")
    }

    /// ⭐ THE WHOLE TILER: work-division, LX-fit time-tiling, and — when the cost model's own split
    /// admits NO time-tile that fits — a REDUCTION-SPLIT REPAIR that trades spatial cores for
    /// reduction cores and tries again.
    ///
    /// [`Self::time_tile_for_lx`]'s only lever is the OUTPUT stick dim, and that lever bottoms out at
    /// one stick. Past that point the per-core resident set is
    /// `per_core_mb·per_core_in + per_core_in·stick + per_core_mb·stick` — a function of the SPLIT,
    /// not of the time-tiling — so "does not fit even at one stick" is a statement about the
    /// work-division, and the frontier is the per-core REDUCTION extent. Splitting the reduction axis
    /// `r` ways divides it by `r`: the `r` cores each contract a K-slice into a partial product dxp
    /// PSUM-accumulates into the shared output tile (the output carries no `in`, so the disjoint-write
    /// rule #50 does not apply), and each weight byte is still read exactly once card-wide — unlike an
    /// `mb` split, which hands every core the SAME stationary weight and so multiplies the weight
    /// stream that a decode is bandwidth-bound on.
    ///
    /// ⛔ MEASURED, and it is why this exists: granite-3.1-8b at fp16 has a `k=12800 n=4096` down_proj.
    /// At one decode row the cost model's `out=32` leaves `per_core_in=12800`, whose one-stick weight
    /// slab is 12800·64·2 = 1,638,400 B — 97.7 % of [`USABLE_LX_BYTES`] on its own. It fits with 0.8 %
    /// spare. At TWO rows the activation slab grows by 25,600 B and the same op needs 1,689,856 B, so
    /// every decode-batch rung of the model was a build refusal reading "needs Stage 2" for a shape
    /// one reduction split away from fitting.
    ///
    /// The repair fires ONLY where the build would otherwise fail, and asks for the SMALLEST reduction
    /// split that fits, so every op the cost model already placed is untouched and byte-identical.
    /// Exhausting every divisor of the reduction stick count still yields the Stage-2 `Err` — a shape
    /// that genuinely needs K-TIME (not K-core) accumulation is still a `cargo build` failure, never
    /// an on-card DtException 1535.
    pub fn divide_and_time_tile_for_lx(
        dims: &[ItDim],
        budget: CoreBudget,
        tiled_dim: &'static str,
        splitter: impl Fn(&[ItDim], u32) -> Splits,
        resident_bytes_fn: impl Fn(&WorkPlan, u32) -> u64,
    ) -> Result<(WorkPlan, Option<TimeTile>), crate::superdsc_error::SuperDscError> {
        use crate::superdsc_error::SuperDscError;

        let plan = WorkPlan::divide(dims, budget, &splitter).map_err(SuperDscError)?;
        let refusal = match plan.time_tile_for_lx(&resident_bytes_fn, tiled_dim) {
            Ok(tt) => return Ok((plan, tt)),
            Err(e) => e,
        };

        // The reduction axis is the ONLY per-core extent left to shrink (see the doc above). A
        // non-stick or absent reduction dim has no divisor ladder to walk, so the refusal stands.
        let Some(red) = dims.iter().find(|d| d.is_reduction && d.is_stick) else {
            return Err(refusal);
        };
        let red_sticks = red.size.get() / stick_basis(red).max(1);
        let cap = budget.get();
        for r in 2..=red_sticks.min(cap) {
            if !red_sticks.is_multiple_of(r) {
                continue;
            }
            // Ask the cost model for its own best split of the cores the reduction does NOT take, then
            // pin the reduction to `r` (or to its own larger choice). Re-running the SAME splitter
            // under a smaller budget keeps the spatial shape the model's decision, not this pass's.
            let splits = splitter(dims, (cap / r).max(1));
            let splits = splits.with(red.dim, splits.of_dim(red.dim).max(r));
            // `divide` re-checks the core budget and the whole-stick-per-core law, so an illegal
            // candidate self-eliminates here rather than reaching dxp.
            let Ok(cand) = WorkPlan::divide(dims, budget, |_, _| splits) else {
                continue;
            };
            if let Ok(tt) = cand.time_tile_for_lx(&resident_bytes_fn, tiled_dim) {
                return Ok((cand, tt));
            }
        }
        Err(SuperDscError(format!(
            "{} A reduction-core split was also tried at every divisor of '{}'s {red_sticks}-stick \
             reduction (2..={}) and none of them fit either — this shape needs K-TIME accumulation, \
             not more K cores.",
            refusal.0,
            red.name(),
            red_sticks.min(cap)
        )))
    }
}

/// A validated TIME-TILE count for the LX-fit (coarse_tile) pass — the
/// **TimeTile** witness. SEALED (private `_seal` field, no public ctor): the SOLE
/// producer is [`WorkPlan::time_tile_for_lx`], which only mints a `TimeTile` whose
///   * `count > 1` (a 1-trip "tile" is [`Option::None`], NEVER `TimeTile{count:1}`),
///   * `count` divides the per-core STICK COUNT of `dim` exactly (so
///     `per_core_out / count` is a whole 64-fp16 stick — TiledStickExtent), and
///   * resulting per-time per-core resident set fits [`USABLE_LX_BYTES`].
///
/// A shape that cannot satisfy all three is a `cargo build` `Err`, NEVER an
/// on-card DtException 1535. `dim` is an [`IterSym`], hence provably a key of the
/// op's iteration space (witness (e)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeTile {
    count: u32,
    dim: IterSym,
    /// The per-core STICK COUNT of the tiled dim at the mint — `count` divides it by the
    /// search's own law (every non-divisor is skipped above), carried so a consumer can
    /// state whole-stick slices per trip without re-deriving or re-checking divisibility.
    sticks: u32,
    // Private unit field so external code cannot brace-construct one.
    _seal: (),
}
impl TimeTile {
    /// The number of tile-loop trips (`> 1` by the ctor invariant).
    pub fn count(&self) -> u32 {
        self.count
    }
    /// The tiled iteration-space dim (a key of the op's `WorkPlan`).
    pub fn dim(&self) -> IterSym {
        self.dim
    }
    /// The trips and the stick count they divide, as ONE typed witness — see
    /// [`DividedSticks`].
    pub fn divided_sticks(&self) -> DividedSticks {
        DividedSticks {
            trips: self.count,
            sticks: self.sticks,
        }
    }
}

/// ⭐ A (trips, sticks) pair where `trips` DIVIDES `sticks` — minted only inside
/// [`WorkPlan::time_tile_for_lx`]'s divisor search, where every non-divisor is skipped before
/// a `TimeTile` exists, so "each trip covers a whole number of the dim's own sticks" is
/// carried by the type and never re-checked (or re-derived) at a consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DividedSticks {
    trips: u32,
    sticks: u32,
}
impl DividedSticks {
    /// The number of trips (`> 1` — a `TimeTile` is only minted for a split).
    pub fn trips(&self) -> u32 {
        self.trips
    }
    /// The whole sticks each trip covers — exact, by the mint's own divisibility law.
    pub fn sticks_per_trip(&self) -> u32 {
        self.sticks / self.trips
    }
}

/// Stick basis for a dim — the per-stick element count, derived from the dim's
/// operand device format (fp16=64, fp8/int8=128). This is what makes the
/// [`WorkPlan::divide`] stick clause reject a sub-`df`-stick per-core slice at
/// emit time (fp8 split at fp16 granularity ⇒ `Err`, not a DtException).
fn stick_basis(d: &ItDim) -> u32 {
    d.df.elems_per_stick()
}

/// Assert `elems` is a whole multiple of `df`'s stick, via the TYPED [`StickExtent<DF>`] witness
/// (fp8/int8 ⇒ 128, fp32 ⇒ 32, fp16/bf16 ⇒ 64). A sub-stick extent is the sealed constructor's
/// `Err` — the SAME witness the spatial split uses, so the time-tile pass cannot mint a sub-DF-stick
/// slab (an fp8 dim tiled to a 64-wide fp16-stick slab is rejected here, at emit, not on-card).
pub fn assert_df_stick_multiple(elems: u32, df: Df) -> Result<(), String> {
    match df {
        Df::Fp8 => StickExtent::<Fp8>::new(elems).map(|_| ()),
        Df::SenInt8 => StickExtent::<SenInt8>::new(elems).map(|_| ()),
        Df::Fp32 => StickExtent::<Fp32>::new(elems).map(|_| ()),
        Df::Fp16 | Df::Bf16 => StickExtent::<Fp16>::new(elems).map(|_| ()),
        // A gather's index table — 32 elems / 128-byte stick, the vendor's `KERNEL_IDX stickSize_ [32]`.
        Df::SenUint32 => StickExtent::<SenUint32>::new(elems).map(|_| ()),
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (c) SdscFoldSet — the single source of truth for fold factors; wire::AddrMint.
// ───────────────────────────────────────────────────────────────────────────

/// The fold factors for one SuperDSC op: `coreFold = num_cores`, `coreletFold =
/// ACTIVE_CORELETS (1)`, `timeFold = 1`. Created ONCE per `SdscOp`; every
/// `startAddr`/coordInfo/`coreFoldProp_`/`coreletFoldProp_` factor is copied
/// from it, so all fold cardinalities are provably equal (witness (c) — converts
/// foldInfrastructure.h:2775 'Different cardinality' into an unbuildable state).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SdscFoldSet {
    core_fold: u32,
    corelet_fold: u32,
    time_fold: u32,
}

impl SdscFoldSet {
    /// Build the fold set for an op using `cores` cores. `coreletFold`/`timeFold`
    /// are the frontend constants (1) — there is no setter to diverge them.
    pub fn new(cores: CoresUsed) -> Self {
        SdscFoldSet {
            core_fold: cores.get().max(1),
            corelet_fold: ACTIVE_CORELETS,
            time_fold: 1,
        }
    }

    pub fn core_fold(&self) -> u32 {
        self.core_fold
    }
    pub fn corelet_fold(&self) -> u32 {
        self.corelet_fold
    }
    /// This set over `corelets` corelets per core: what dxp's corelet split makes of it
    /// ([`crate::wire::SdscOp::written`]).
    pub(crate) fn over_corelets(self, corelets: u32) -> Self {
        SdscFoldSet {
            corelet_fold: corelets,
            ..self
        }
    }
    pub fn time_fold(&self) -> u32 {
        self.time_fold
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (d) Scale (sealed) + Role + Allocation.
// ───────────────────────────────────────────────────────────────────────────

/// `scale_` per device dim. SEALED enum (witness (d)): `Active(1)` |
/// `RedNonStick(-1)` | `RedStick(-2)`. Never a free integer the caller could
/// mis-set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scale {
    /// Active dim — present in the output. JSON `1`.
    Active,
    /// Reduction dim, non-stick axis. JSON `-1`.
    RedNonStick,
    /// Reduction dim aligned to the stick axis. JSON `-2`.
    RedStick,
}
impl Scale {
    /// The dim is present in the output (`Active`), not reduced away. The one
    /// spelling of the test the emitters make per operand dim — every reducer
    /// asks the same question, so it is a method on the sealed enum, exhaustive
    /// (a new variant is a compile error here, not a silently-wrong `matches!`
    /// at a site that forgot to grow).
    pub const fn is_active(&self) -> bool {
        match self {
            Scale::Active => true,
            Scale::RedNonStick | Scale::RedStick => false,
        }
    }

    /// The JSON `scale_` integer.
    pub fn to_i64(self) -> i64 {
        match self {
            Scale::Active => 1,
            Scale::RedNonStick => -1,
            Scale::RedStick => -2,
        }
    }
    /// A reduction-stick dim drives `is_stick_reduction` in coordInfo.
    pub fn is_stick_reduction(self) -> bool {
        matches!(self, Scale::RedStick)
    }
}

/// Tensor role — drives the `(Role, OpFunc) → layout` const table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Input,
    Kernel,
    Output,
    /// ⭐⭐⭐⭐⭐ A GATHER'S INDEX TABLE — the vendor's `KERNEL_IDX`, and its OWN role for one reason:
    /// `primaryDsInfo_` is keyed by `ds_type()`.
    ///
    /// ⛔ THIS WAS `Role::Input`, AND THAT SILENTLY DROPPED THE INDEX'S WHOLE LAYOUT. `emit_sdsc`
    /// builds `primaryDsInfo_` with `primary.entry(role.ds_type()).or_insert_with(..)` — first writer
    /// wins per role — and the op's real activation is operand 0 while the index is inserted just
    /// before the output. So the index's `layoutDimOrder_ ["out"]` / `stickSize_ [32]` never reached
    /// the JSON at all: dxp read the ACTIVATION's `["mb","in"]` / `[64]` for it. Different rank,
    /// different stick, and (after the dtype fix) 4-byte entries described at 2 bytes.
    ///
    /// The vendor emits it as a separate role for exactly this reason — both fixtures carry
    /// `primaryDsInfo_` with an `OUTPUT` entry at `stickSize_ [64]` AND a `KERNEL_IDX` entry at
    /// `stickSize_ [32]`:
    /// ```text
    /// dxp/test/test_gather_1core/sdsc_1.json  KERNEL_IDX layoutDimOrder_ ["mb"]      stickSize_ [32]
    /// dcg/.../sdsc_add_paged_l3lu.json        KERNEL_IDX layoutDimOrder_ ["x","y"]   stickSize_ [32]
    /// ```
    /// ⛔ NOT `Role::Kernel` EITHER: a kernel is a matmul weight, gets a `RetileDescriptor` and is
    /// staged tiled; an index is host data bound per step. Sharing the name would put it through the
    /// kernel-weight staging path.
    Index,
}
impl Role {
    /// Every role.
    pub const ALL: [Role; 4] = [Role::Input, Role::Kernel, Role::Output, Role::Index];

    pub fn ds_type(self) -> &'static str {
        match self {
            Role::Input => "INPUT",
            Role::Kernel => "KERNEL",
            Role::Output => "OUTPUT",
            Role::Index => "KERNEL_IDX",
        }
    }
}

/// Roles order as their [`Role::ds_type`] names do: the order `primaryDsInfo_`'s keys take.
impl Ord for Role {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ds_type().cmp(other.ds_type())
    }
}

impl PartialOrd for Role {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// The memory an allocation is resident in (an allocate node's `component_`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Component {
    Hbm,
    Lx,
}

impl Component {
    /// dxp's name for the memory.
    pub const fn name(self) -> &'static str {
        match self {
            Component::Hbm => "hbm",
            Component::Lx => "lx",
        }
    }
}

impl std::fmt::Display for Component {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Frontend allocation — exactly ONE residency. Sizes stay UNSET (the scheduler
/// fills them). Sealed so "both hbm and lx address" is unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allocation {
    /// Resident in HBM (default for matmul operands).
    Hbm,
    /// Resident in the LX scratchpad only (memOrg_ → lx only), the WHOLE tensor in every core's copy:
    /// produced by a REPLICATED op ([`WorkPlan::replicate`]), so a consumer's own slice corner selects
    /// its rows inside its core's copy.
    Lx,
    /// Resident in the LX scratchpad only, each core holding exactly ITS OWN work slice at the pin —
    /// the reference's form for every softmax intermediate (one LX start address on all 32 cores, the
    /// coordinates the HBM operand would carry). Readable only by an op that divides the work exactly
    /// as its producer did, which the emitter proves at build (`apply_lx_residency`).
    LxCoreLocal,
}
impl Allocation {
    pub fn is_lx(self) -> bool {
        matches!(self, Allocation::Lx | Allocation::LxCoreLocal)
    }
    /// Each core holds only its own slice, at the pin — no per-core corner.
    pub fn is_core_local(self) -> bool {
        matches!(self, Allocation::LxCoreLocal)
    }
    pub fn component(self) -> Component {
        if self.is_lx() {
            Component::Lx
        } else {
            Component::Hbm
        }
    }

    /// No LX view carries a pitch: dxp takes an LX gap only uniform across cores
    /// (`dsc/dsc2.cpp:3938-3955`) and none is card-proven. Both writers of the two facts
    /// ([`TensorArg::with_pitch`], [`AnyTensorArg::set_allocation`]) refuse the pair, so an LX view
    /// with a pitch cannot be built in either order — and the scratchpad plan's probe reads the
    /// same statement, so it never plans a pitched tensor into LX (`emit::note_lx_touches`).
    pub(crate) fn carries_pitch_on(
        self,
        view: &str,
        pitched: &[&'static str],
    ) -> Result<(), SuperDscError> {
        if self.is_lx() && !pitched.is_empty() {
            return Err(SuperDscError(format!(
                "tensor '{view}' is LX-resident and states a pitch on {pitched:?} — no LX back-gap \
                 form is proven on the card (dxp takes an LX gap only uniform across cores, \
                 dsc2.cpp:3946-3953), so a pitched view lives in HBM"
            )));
        }
        Ok(())
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (e)/(#6) OpFunc (sealed) → ExUnit (sealed newtype).
// ───────────────────────────────────────────────────────────────────────────

/// The op function. SEALED enum — `exUnit` is derived solely from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpFunc {
    Matmul,
    BatchMatmul,
    /// `interslicetranspose_fp16` — an 8×8 inter-slice block transpose on the PT
    /// (matrix) unit. ONE input, ONE output; the transpose is expressed by the
    /// OUTPUT's `stickDimOrder_` swapping the inner two layout axes vs the INPUT
    /// (input stick=[`out`] 64; output stick=[`out`,`mb`] [8,8]). Used by
    /// in-bundle attention to transpose the current chunk's new-K `[mq,hd]→[hd,mq]`
    /// for the new-token `Q·Kᵀ` score block (free reshape when mq=1).
    Transpose,
    /// `restickify` — a DEPLOYED device dim-reorder / re-tile (vs the UNDEPLOYED
    /// `interslicetranspose`). ONE input, ONE output; the relayout is expressed by
    /// the OUTPUT's `layoutDimOrder_`/`stickDimOrder_` differing from the INPUT (e.g.
    /// `[cap,hd]` hd-sticked → `[hd,cap]` cap-sticked). torch-spyre inserts exactly
    /// this for a TRANSPOSED matmul input (test_padding.py: "restickify reorders x's
    /// device dims"); in-bundle attention uses it to turn the natural-written K cache
    /// `[cap,hd]` into the matmul-kernel layout `[hd,cap]` WITHOUT a fused
    /// bmm-transpose (which SIGABRTs in dxp_standalone — IBM issue #1731).
    /// POD-CONFIRM: opFuncName + exUnit against the SDK `dscdefn.cpp opFuncsToString`.
    Restickify,
    Add,
    Subtract,
    Multiply,
    /// `realdiv` — elementwise a/b of TWO tensors (sfp unit). torch-spyre `spyre__sdpa_overrideable`
    /// normalizes the attention output as `output / denominator` (decompositions.py); this is that op.
    RealDiv,
    /// `abs` — elementwise |x| (unary_parallel.ddl, sfp unit). The dynamic per-token fp8 activation scale is
    /// `amax = max(|x|)`; this is its `|x|` (then a MAX reduce), replacing the L2-norm smooth-max approx.
    Abs,
    Silu,
    Exp,
    /// `log` — elementwise natural log (sfp unit). `arch_enums.cpp`'s `LOG_FWD`
    /// bind (`{OpFuncs::LOG_FWD, "log"}`, the opFuncsToString row the sampler's
    /// on-card Gumbel noise targets — front-b-noise, auditor order 2026-10-26).
    /// The card's log is its own approximation (~90% correctly-rounded, worst
    /// near 1 — card leg B1), so a bit-exact reference routes through the card,
    /// never a host log.
    Log,
    /// `neg` — elementwise negation (sfp unit). `arch_enums.cpp`'s `NEG` bind
    /// (`{OpFuncs::NEG, "neg"}`). The sampler's on-card Gumbel noise negates
    /// twice around the inner log (`g = -log(-log(u))`, front-b-noise) — the
    /// negation is the card's own opFunc, never a subtract-from-zero.
    Neg,
    Reciprocal,
    Sqrt,
    Rsqrt,
    Sigmoid,
    Gelu,
    Mish,
    Tanh,
    /// `dl16tofp32` / `fp32todl16` — SFP dtype CONVERTS (DeepTools binds both, unit="sfp"). The KSPLIT
    /// fp32-merge converts each f16 block partial → fp32 (bridging the 64→32 elem-stick), does all-fp32 adds
    /// (same-stick, so dxp resolves the shared dim — the mixed [f16,fp32] add failed `lit_dim_size`), then
    /// converts the fp32 accumulator → f16 for the output.
    Dl16ToFp32,
    Fp32ToDl16,
    /// `fp8todl16` — the SFP widen SEN143_FP8 → fp16 (quantization_double_pad.ddl:60, the upcast
    /// twin of [`Dl16ToFp32`](OpFunc::Dl16ToFp32)): the read of a float8 KV page, `qfp8ch`'s inverse.
    Fp8ToDl16,
    /// `fp32toint32` — the SFP VALUE CAST fp32 → 32-bit integer (unary_parallel.ddl:50, ICVT imm=8;
    /// "the conversion is carried out in fp32 mode"). The MoE expert gather's index producer: the
    /// router's top-k ids, computed on device as fp16 lane values, become the `SENUINT32` entries a
    /// gather's index tensor must carry ([`SenUint32`]'s DT_CHECK law). The output tensor's DDL type
    /// list accepts EITHER 32-bit integer format (unary_parallel.ddl:22) — `[%type_uint32,
    /// %type_int32]` — so an IEEE_INT32 OUTPUT and a SENUINT32 INDEX are the same op under two type
    /// spellings, which is what lets [`crate::emit::convert_dtypes`] pair `Df::Fp32` input with
    /// `Df::SenUint32` output here while the vendor binds only the int32 side. Round-to-nearest is
    /// the fp32 mode's conversion; every caller feeds ids that are already whole numbers, so the
    /// rounding direction never reaches a value. ⛔ OUTPUT STICK NARROWER THAN THE INPUT (64→32):
    /// the SAME rank-3 law as the fp16↔fp32 converts — a rank-2 collapse of a narrowing convert
    /// drops the `y` dim dxp's buffer walk needs (see [`crate::emit::convert_opspec`]).
    Fp32ToInt32,
    /// `int32tofp32` — the REVERSE value cast, a SENUINT32 word → an IEEE fp32 value. Card-proven
    /// by leg B1's `i2f_g1` cell (bit-matched against host `as f32` over full-range u32 patterns:
    /// exact below 2^24, ties-up rounding above — an exactly-representable value rounds to itself).
    /// The on-card Gumbel noise's wrap-fold extraction rides it (front-b-noise): the extracted
    /// word is a multiple of 2^8 with ≤24 significant bits, exact even at magnitude ~2^31.
    Int32ToFp32,
    /// `muli32toi32` — elementwise WRAPPING i32 multiply on SENUINT32 data (`arch_enums.cpp:496`,
    /// sfp unit). Card-proven by leg B1's `muli32toi32` cell (bit-matched against host wrapping
    /// i32 mul): `SENUINT32` labeledDs at wordLength 4 with the computeOp's `dataFormat_` marker
    /// `IEEE_FP32` — the integer ops ride the SFP unit's fp32-mode datapath, so the marker states
    /// the MODE, never the data. The on-card noise hash's mixing multiplies (front-b-noise).
    MulI32ToI32,
    /// `addi32toi32` — elementwise WRAPPING i32 add, the `muli32toi32` cell's own twin
    /// (`arch_enums.cpp:497`, same SENUINT32/IEEE_FP32-marker form, card leg B1). The hash's
    /// seed and lane additions.
    AddI32ToI32,
    Sum,
    Max,
    /// `min` — the same `summeanmaxexx2.ddl` template's row-minimum (`:47`), fp16, its pad lanes
    /// masked with the template's own `posInf` identity.
    Min,
    Mean,
    /// ⭐ `exx2` — the machine's OWN fused `mean(x²)` reduce: the same `summeanmaxexx2.ddl` template
    /// [`Mean`] rides (its `%exx2_op` bind, `:50`), computing the square INSIDE the reduce's SFP
    /// accumulate loop (`SFP_FMA src0=lxlu src1=lxlu src2=R4`, exx2_fwd.smc) so `x` is read ONCE and
    /// no `x²` intermediate is written to memory. Replaces the `x·x` pointwise + `mean` reduce pair
    /// (our `rmsq` + `rmmean`) — the vendor's inductor does exactly this fusion (their sdsc fixture
    /// `ddc/ddl_templates/test/sdsc_exx2.json` is a `mean_2-Exx2` node with the SAME `[data, accum] →
    /// [accum]` operand shape our reduce emits).
    ///
    /// ⭐ BOTH MOMENTS, ONE OP. The op computes `E[x]` AND `E[x²]` and writes them as TWO
    /// half-stick values (`ElementArrangement.EXX2`, torch-spyre constants.py: "a
    /// reduction mode (two values per stick)"): row i's E[x] at stick elements [0..8), E[x²] at
    /// elements [8..16). The vendor's own write of the second value AND their read-back of it
    /// (cross-chunk accumulation) both carry `stick_replicated_dim_offset_elements=8`
    /// (summeanmaxexx2.ddl:625/:192), and their layernormscale reads it at the same offset
    /// (layernormscale_32.ddl:75) — the map is the DDL's, not inferred. The RMS tail IGNORES the
    /// E[x] half (computed and unread — the plain op always produces both) and reads the E[x²]
    /// half's first element with a one-element view step ([`crate::emit::In::col_at`] +
    /// `DevOff::from_view_step(8)`): `rsqrt(E[x²]+eps)·γ` is RMS norm's exact math either way.
    /// ⚠ THAT VIEW STEP IS LX-ONLY: a sub-stick offset on a collapsed stick dim survives the
    /// compile chain only when the operand is LX-pinned (`BundleLayout::synth_lx_op_local`) — on HBM the
    /// L3 EBR floors it to the stick base and the reader's 2bsplat reads element 0 instead
    /// (silently wrong, green bake — the failure mode this chain's first three card runs hit).
    /// See [`crate::placement::LxAlloc`] for the measured details.
    ///
    /// ⛔ THE WIRE FORM: opFuncName is `"exx2"` — the ONLY runtime-supported spelling (the one
    /// updatelibrary.cpp's `libMapping` resolves to `exx2_fwd.smc`). The `useZeroMean` constant
    /// must be the RAW integer **0**: at 1, ddc rewrites the name to `exx2_zeromean`
    /// (ddcv1.cpp:2072) — a DISTINCT `OpFuncs` enum (arch_enums.cpp:395) with NO `libMapping`
    /// entry, so the runtime's `libMapping.at()` throws on the miss and the op executes as
    /// garbage (green bake, degenerate output — measured on card 2026-10-10). The vendor's
    /// production lowering never emits 1 (decompositions.py:1038 passes `False`; the golden
    /// fixture carrying 1, `sdsc_exx2.json`, is compile-tested only). The scale
    /// (`exx2scale` = 1/N, SEN169) is read by the
    /// template's setup (`sum_max_exx2_fwd.cpp:246`, `& 0xFFFF` → `@outDivisor@`) the same way
    /// `scaling_factor` feeds `mean` — see [`OpInfo::Exx2Scale`].
    ///
    /// ⛔ fp16 ONLY: the ddl template binds `%type_fp16` exclusively — there is no fp32 exx2 (the
    /// mq>1 fp32 `mean(x²)` island keeps its elementary chain). Guarded at build time in
    /// `reduce_opspec_df`.
    Exx2,
    /// `identity` — an elementwise copy (sfp unit). Used by in-bundle attention to
    /// GQA-replicate the new chunk's K/V (nkvh→nqh heads) via sliced-read /
    /// offset-write copies, and as a generic relayout/move.
    Identity,
    /// `maximum` — elementwise max of TWO tensors (sfp unit; distinct from the
    /// `Max` REDUCTION). Used by in-bundle attention's combined softmax to take the
    /// cross-block max (`max(max_prefix, max_new)`) for numerical stabilization.
    Maximum,
    /// `minimum` — elementwise min of TWO tensors (sfp unit; the min twin of [`Maximum`]). Used with
    /// `Maximum` to CLAMP the fp8 activation into `[-448, 448]` before [`Qfp8ch`]: `min(max(x,-448),448)`.
    Minimum,
    /// ⭐ `clip` — the device's OWN clamp, ONE input: `FMIN(FMAX(x, clipMin), clipMax)` with both
    /// bounds arriving as the external constants `clipMin`/`clipMax`
    /// (`unary_pipeline.ddl:32-33`, fp16 binding `:16` — the SAME min/max pair [`Minimum`]/[`Maximum`]
    /// encoded, so the swap is value-preserving by construction). Registered on dd2
    /// (`sentient_dd2_sysconfig.json` PE supportedOps/5/OpfuncNames/15). It REPLACES the two-op
    /// `maximum`+`minimum` pair the fp8 chain used to clamp the scaled activation, folding the
    /// ±448 quant constants into the descriptor instead of binding them as `[1, stick]` H2D tensors.
    Clip,
    /// `qfp8ch` — cast/quantize fp16 → SEN143_FP8 (E4M3), the fp8 W8A8 activation quantizer (SFP unit;
    /// DDL `quantization_*.ddl` opFuncName "qfp8ch", IBM PR #2401). The input MUST be CLAMPED to [-448, 448]
    /// FIRST (`mul-by-1/scale → clamp±448 → qfp8ch`, mirroring IBM's `quantize_fp8_with_scale`): the
    /// "`act/(amax/448)` ≤ 448 by construction" bound holds in REAL arithmetic but NOT necessarily in fp16
    /// (rounding at the row's absmax element can nudge it past 448 ⇒ E4M3 overflow), so the clamp is a real
    /// compute step, not an unproven skip. (If we ever drop the clamp it MUST be gated by a Kani proof of
    /// the fp16 bound.) Output tensor is `_fp8`-named so the residency + `matmulfp8` dispatch activate.
    Qfp8ch,
    /// ⭐⭐⭐⭐⭐ `quantscalepertoken` — THE HARDWARE'S OWN FUSED PER-TOKEN ACTIVATION SCALE, which
    /// replaces FIVE ops we currently emit per quantized activation.
    ///
    /// `~/git/deeptools/ddc/ddl_templates/quant_scale_per_token.ddl:40` binds it as ONE input, ONE
    /// output and THREE `ddl.internal_tensor` intermediates (`output_tensor_reduce`,
    /// `output_tensor_intermediate`, `reciprocal_tensor`) — so the abs, the max-reduce, the floor, the
    /// scale and the reciprocal all happen INSIDE one op with its partials on-chip. The body is an
    /// `FABSMAX` tree: chunk absmax in PE (`:178`), the nfwd combine (`:191-197`), `SPLAT` (`:211`),
    /// `REDUCE mode=10` on the SFP (`:219`) and an FABSMAX psum ring across cores (`:232`). Its
    /// `1/448` and clamp bounds arrive as the external constants `mulConst` / `clipMin` / `clipMax`
    /// (`:52-54`).
    ///
    /// ⭐ IT IS REGISTERED AND ENABLED ON OUR PART, so this is not a speculative opcode:
    /// `sys-arch-spec/arch_enums.cpp:455-456` maps `OpFuncs::QUANT_SCALE_PER_TOKEN{,_FP8}`, and
    /// `perfdsc/.../sysConfigs2.0/multi_sentient_dd2_sysconfig.json:87` lists both for **dd2**.
    ///
    /// ⛔ THE OUTPUT IS THE SCALE, NOT THE QUANTIZED TENSOR — `%global_layout_output` drops the reduce
    /// dim that `%global_layout_input` carries, so it is `[tokens, 1]`. It therefore replaces
    /// `fq_absx → fq_amax → fq_amaxfl → fq_ascale → fq_invs`; the `fq_sc → fq_chi → fq_cl → fq_afp8`
    /// tail that produces the `[m,k]` fp8 activation still stands. 5 ops → 1, ×4 activations a layer =
    /// 16 of the 51 glue ops that are 67% of a bs=1 decode layer.
    ///
    /// ⛔ WHY IT WAS NEVER CALLED: [`EpilogueOpFunc`] is sealed to what `bmm.ddl`'s EPILOGUE SLOTS
    /// expose, and that was read as the machine's whole op menu — the standalone fused templates were
    /// never opened. A sealed enum in this crate records what we emit, never what the device can do.
    /// ⛔ THE **FP8** VARIANT IS THE ONE WITH THE CONSTANT CONTRACT. The compiler's own construction
    /// code supplies `clipMin`/`clipMax`/`mulConst` only for `QUANT_SCALE_PER_TOKEN_FP8`
    /// (`dsm/translators/sengraphToPerfDsc/sengraphFoldingHelperAuxMethods.cpp:1421-1435`, each guarded
    /// by a `DT_CHECK` that the attribute is present), so that is the variant to emit — the plain
    /// `quantscalepertoken` has no such branch and is not what an fp8 activation wants.
    QuantScalePerTokenFp8,
    /// `lesserthan` — elementwise `a < b` as a 0/1 fp16 tensor (SFP unit; broadcast_ops.ddl:40).
    /// The vendor realizes it as `LESSERTHAN` into a BOOL state reg, then `SELECT(plus1, zero)` —
    /// so the wire-level result IS fp16 0.0/1.0, the exact shape every pointwise assembler here
    /// already emits (same arity-2 broadcast op as `maximum`/`minimum`). NaN compares FALSE on the
    /// SFP unit, matching the emulator's ordered `cmpf olt` — the MoE argsort's NaN→+inf sanitize
    /// runs BEFORE this op, so no unsanitized NaN ever reaches one.
    LesserThan,
    /// `equal` — elementwise `a == b` as 0/1 fp16 (SFP unit; broadcast_ops.ddl:41, `EQUAL` +
    /// SELECT). Used by the MoE router's one-hot selectors: `equal(x, splat(target))` masks a
    /// single matching lane and the `sum` reduce extracts it.
    Equal,
    /// `notequal` — elementwise `a != b` as 0/1 fp16 (SFP unit; broadcast_ops.ddl:42, `NOTEQUAL` +
    /// SELECT).
    NotEqual,
    /// `where3` — elementwise `cond ? a : b` over THREE fp16 tensors (SFP unit;
    /// broadcast_ops.ddl:36): `NOTEQUAL(cond, zero)` into the state reg, then `SELECT(a, b)`. The
    /// select primitive of the MoE port's sanitize/extract chains; the `cond` operand may
    /// broadcast.
    Where3,
    /// ⭐⭐⭐ `topkindex` / `topkvalue` — the vendor's fused top-k PAIR (`topk.ddl`), the k largest
    /// with slots DESCENDING (slot 0 = the max), ties keeping the LOWER index — `torch.topk`'s
    /// order. MEASURED on the card (`topk_probe`, 2026-12-03: `[64 candidates, 64
    /// tokens]`, 8 slots, four-way ties in every token, element-exact at every slot of every
    /// token) against the template the bake compiles (deeptools-rs `topk.ddl:217-229`, a stable
    /// insertion: an element equal to a slot stops below it).
    /// `topkindex` emits the `[.., k]` indices, `topkvalue` the `[.., k]` values at those indices —
    /// the pair the graph compiler's fission produces (`nodeFissionFusion.cpp:6542+` fissures a
    /// "TopK" into "TopKValue"+"TopKIndex"), and the optimizer's own decomposition law
    /// (`dwsrsAct2.cpp:601-716`) DT_CHECKs: ONE input, ONE output, the K dim the OUTPUT-ONLY dim
    /// (`getNotIncludedDimId(output, input)` must be exactly `{K}`). The DDL binds the running
    /// `(max, idx)` state and its ring as `ddl.internal_tensor`s — FIVE of them (`current_max`,
    /// `current_idx`, `state_reg`, `tmp_val`, `tmp_idx`) — initialized `(-inf, -1)` and scanned by
    /// a GREATERTHAN running max over the reduce dims, so the pair needs NO external constants
    /// (`maskbyindex`/`keepbyindex` — the other two opFuncs in the same template, exactly one of
    /// the four per dsc — are the decomposition's masking legs; `keepbyindex` alone takes
    /// `maskval`). Registered in the shared vocabulary (`arch_enums.cpp` `opFuncsToString`
    /// :491-492), same status as `quantscalepertokenfp8`.
    ///
    /// ⛔ THE STICK LAW, AND THE DOOR THAT NOW SATISFIES IT. The vendor's own
    /// validator (`torch_spyre/_inductor/op_spec_validation.py:_check_stick_topk`)
    /// refuses a topk whose REDUCTION dim or K dim rides the stick, and the DDL's
    /// dataflow says why: the recipe is a SCALAR SFP scan (`unit="sfp"` per element,
    /// the running max and the counter in single-element LRFs, `topk.ddl:117-195`) —
    /// the stick lanes are PARALLEL instances of the whole recipe, so the candidates
    /// must live on a sequentially-scanned non-stick dim and the stick axis must be a
    /// SURVIVING batch. The MoE router's scores `[m, W]` are row-blocked with the
    /// experts ON the stick, so the fused pair reads the TRANSPOSED form `[W, m_pad]`
    /// (the tokens on the stick) — the dance this registry row used to record as the
    /// M4b worklist is now [`crate::emit::topk_opspec`]'s door
    /// (`lower_ktir_to_superdsc::route_topk`): the stage to `[m_pad, W]`, the Kᵀ
    /// restickify to `[W, m_pad]`, the pair at slots 64, and the landing transposes
    /// back token-major `[m_pad, 64]`. These rows carry the vocabulary facts (name,
    /// unit, arity, consts) the door emits against.
    TopKIndex,
    TopKValue,
    /// `keepbyindex` — the masking leg of the same template (`topk.ddl:38`): the values `[in, y]`
    /// kept at the lanes the pair's indices `[out, y]` name, every other element the descriptor's
    /// `maskval` (`topk.ddl:60`, [`OpInfo::MaskValue`]). Its ring is the pair's: each core holds
    /// its slots' indices, the selected flag passes core to core, and the end core writes
    /// `SELECT(flag, x, maskval)` (`topk.ddl:247-293`).
    KeepByIndex,
}

/// How an op function's DDL template binds a reduction's accumulator ([`OpFunc::reduction_binding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionBinding {
    /// Not a reduction.
    None,
    /// A seeded reduce: the accumulator is the output AND an input the template binds.
    Seeded,
    /// A reduction whose running state the template keeps internally: the output is only the output.
    Internal,
}

impl ReductionBinding {
    /// Whether the op reduces at all.
    pub const fn is_reduction(self) -> bool {
        !matches!(self, ReductionBinding::None)
    }

    /// Whether the accumulator is also one of the op's bound inputs.
    pub const fn accum_is_input(self) -> bool {
        matches!(self, ReductionBinding::Seeded)
    }
}

impl OpFunc {
    /// The op function after this one in declaration order. Exhaustive, so a variant cannot be
    /// added without its place in [`Self::ALL`], which is built from it.
    const fn next(self) -> Option<OpFunc> {
        match self {
            OpFunc::Matmul => Some(OpFunc::BatchMatmul),
            OpFunc::BatchMatmul => Some(OpFunc::Transpose),
            OpFunc::Transpose => Some(OpFunc::Restickify),
            OpFunc::Restickify => Some(OpFunc::Add),
            OpFunc::Add => Some(OpFunc::Subtract),
            OpFunc::Subtract => Some(OpFunc::Multiply),
            OpFunc::Multiply => Some(OpFunc::RealDiv),
            OpFunc::RealDiv => Some(OpFunc::Abs),
            OpFunc::Abs => Some(OpFunc::Silu),
            OpFunc::Silu => Some(OpFunc::Exp),
            OpFunc::Exp => Some(OpFunc::Log),
            OpFunc::Log => Some(OpFunc::Neg),
            OpFunc::Neg => Some(OpFunc::Reciprocal),
            OpFunc::Reciprocal => Some(OpFunc::Sqrt),
            OpFunc::Sqrt => Some(OpFunc::Rsqrt),
            OpFunc::Rsqrt => Some(OpFunc::Sigmoid),
            OpFunc::Sigmoid => Some(OpFunc::Gelu),
            OpFunc::Gelu => Some(OpFunc::Mish),
            OpFunc::Mish => Some(OpFunc::Tanh),
            OpFunc::Tanh => Some(OpFunc::Dl16ToFp32),
            OpFunc::Dl16ToFp32 => Some(OpFunc::Fp32ToDl16),
            OpFunc::Fp32ToDl16 => Some(OpFunc::Fp8ToDl16),
            OpFunc::Fp8ToDl16 => Some(OpFunc::Fp32ToInt32),
            OpFunc::Fp32ToInt32 => Some(OpFunc::Int32ToFp32),
            OpFunc::Int32ToFp32 => Some(OpFunc::MulI32ToI32),
            OpFunc::MulI32ToI32 => Some(OpFunc::AddI32ToI32),
            OpFunc::AddI32ToI32 => Some(OpFunc::Sum),
            OpFunc::Sum => Some(OpFunc::Max),
            OpFunc::Max => Some(OpFunc::Min),
            OpFunc::Min => Some(OpFunc::Mean),
            OpFunc::Mean => Some(OpFunc::Exx2),
            OpFunc::Exx2 => Some(OpFunc::Identity),
            OpFunc::Identity => Some(OpFunc::Maximum),
            OpFunc::Maximum => Some(OpFunc::Minimum),
            OpFunc::Minimum => Some(OpFunc::Clip),
            OpFunc::Clip => Some(OpFunc::Qfp8ch),
            OpFunc::Qfp8ch => Some(OpFunc::QuantScalePerTokenFp8),
            OpFunc::QuantScalePerTokenFp8 => Some(OpFunc::LesserThan),
            OpFunc::LesserThan => Some(OpFunc::Equal),
            OpFunc::Equal => Some(OpFunc::NotEqual),
            OpFunc::NotEqual => Some(OpFunc::Where3),
            OpFunc::Where3 => Some(OpFunc::TopKIndex),
            OpFunc::TopKIndex => Some(OpFunc::TopKValue),
            OpFunc::TopKValue => Some(OpFunc::KeepByIndex),
            OpFunc::KeepByIndex => None,
        }
    }

    /// How many op functions there are.
    pub const COUNT: usize = {
        let mut n = 1;
        let mut op = OpFunc::Matmul;
        while let Some(next) = op.next() {
            op = next;
            n += 1;
        }
        n
    };

    /// Every op function, in declaration order.
    pub const ALL: [OpFunc; OpFunc::COUNT] = {
        let mut all = [OpFunc::Matmul; OpFunc::COUNT];
        let mut i = 1;
        while i < OpFunc::COUNT {
            all[i] = match all[i - 1].next() {
                Some(next) => next,
                None => unreachable!(),
            };
            i += 1;
        }
        all
    };
}

impl OpFunc {
    /// [`OpFunc::Exx2`]'s half stick: the reduce writes E[x] at lanes `0..EXX2_HALF_STICK` of each
    /// row's stick and E[x²] at `EXX2_HALF_STICK..2·EXX2_HALF_STICK` (the DDL's
    /// `stick_replicated_dim_offset_elements`), and no lane past them.
    pub const EXX2_HALF_STICK: u32 = 8;

    /// `matmul` for a PLAIN 2-D matmul (batch==1); `batchmatmul` for a true batched matmul
    /// (batch>1, the attention bmm). PROVEN 2026-07-07 by diffing torch-spyre's OWN generate_sdsc:
    /// for a batch=1 mm the reference emits opFuncName "matmul" with 2-D tensors ([mb,in]/[in,out]/
    /// [mb,out], no `y`); for a 3-D batched mm it emits "batchmatmul". The prior ALWAYS-batchmatmul
    /// was the mq>1 PREFILL BUG: bmm.ddl treats the row dim under a batch loop and, at batch=1, wrote
    /// only the FIRST mb row of each core's tile (mb=1 decode tolerated it → never caught; mb>1
    /// prefill scattered rows → the 8→1/even-row collapse). torch-spyre `lower_mm` (2-D) → matmul,
    /// `lower_bmm`/3-D → batchmatmul; this mirrors that. The earlier "plain matmul → orthogonal
    /// product" was with the 3-D `y` tensors still present (matmul opfunc + 3-D rank mismatch); the
    /// reference uses matmul WITH 2-D tensors (`matmul_dims`/`matmul_opspec_split` drop `y` at batch==1).
    pub fn matmul(_batch: u32) -> OpFunc {
        // ALWAYS batchmatmul — PROVEN 2026-07-07 (torch-spyre repo + issues #3064/#617/#984 via the
        // matmul-search workflow): IBM's inductor emits opFuncName "batchmatmul" on EVERY matmul path
        // (lower_mm → BATCH_MATMUL_OP), NEVER "matmul". A plain "matmul" opFuncName hits an untested
        // DeepTools PT microcode path. (My earlier batch==1→"matmul" was based on a HAND-BUILT
        // reference SDSC that wrongly used "matmul"; the REAL lower_mm uses batchmatmul.)
        OpFunc::BatchMatmul
    }

    /// The DeepTools `opFuncName`.
    pub fn name(self) -> &'static str {
        match self {
            OpFunc::Matmul => "matmul",
            OpFunc::BatchMatmul => "batchmatmul",
            OpFunc::Transpose => "interslicetranspose_fp16",
            // dxp's recognized name is "ReStickifyOpHBM" (the DscType op-node name,
            // dscdefn.h:267-271 + restickify.ddl operation_bind opFuncName). Plain
            // "restickify" was REJECTED on-card (DtException Unrecognized opFunc,
            // designSpaceConfig.cpp:7713 — caught at build by build.rs:230).
            OpFunc::Restickify => "ReStickifyOpHBM",
            OpFunc::Add => "add",
            OpFunc::Subtract => "sub",
            // dxp's recognized name is "mul", NOT "multiply" (on-card 2026-06-25:
            // DtException "Unrecognized opFunc: multiply", designSpaceConfig.cpp:7713;
            // recognized set = dscdefn.cpp `opFuncsToString`).
            OpFunc::Multiply => "mul",
            OpFunc::RealDiv => "realdiv",
            OpFunc::Abs => "abs",
            OpFunc::Silu => "silu",
            OpFunc::Exp => "exp",
            OpFunc::Log => "log",
            OpFunc::Neg => "neg",
            OpFunc::Reciprocal => "reciprocal",
            OpFunc::Sqrt => "sqrt",
            OpFunc::Rsqrt => "rsqrt",
            OpFunc::Sigmoid => "sigmoid",
            // dxp's recognized name is "gelufwd", NOT "gelu" (dscdefn.cpp opFuncsToString).
            OpFunc::Gelu => "gelufwd",
            OpFunc::Mish => "mish",
            OpFunc::Tanh => "tanh",
            OpFunc::Dl16ToFp32 => "dl16tofp32",
            OpFunc::Fp32ToDl16 => "fp32todl16",
            OpFunc::Fp8ToDl16 => "fp8todl16",
            OpFunc::Fp32ToInt32 => "fp32toint32",
            OpFunc::Int32ToFp32 => "int32tofp32",
            OpFunc::MulI32ToI32 => "muli32toi32",
            OpFunc::AddI32ToI32 => "addi32toi32",
            OpFunc::Sum => "sum",
            OpFunc::Max => "max",
            OpFunc::Min => "min",
            OpFunc::Mean => "mean",
            // The ONLY runtime-supported spelling: plain `exx2` maps to OpFuncs::EXX2 →
            // exx2_fwd.smc (updatelibrary.cpp's libMapping). The `exx2_zeromean` spelling ddc
            // rewrites to at useZeroMean=1 is a distinct enum with NO smc-table entry — see
            // the variant's doc for the full chain of evidence.
            OpFunc::Exx2 => "exx2",
            OpFunc::Identity => "identity",
            OpFunc::Maximum => "maximum",
            OpFunc::Minimum => "minimum",
            OpFunc::Clip => "clip",
            OpFunc::Qfp8ch => "qfp8ch",
            OpFunc::QuantScalePerTokenFp8 => "quantscalepertokenfp8",
            // dxp's recognized names, per broadcast_ops.ddl's operation_binds and
            // dscdefn.cpp opFuncsToString (LESSERTHAN/EQUAL/NOTEQUAL/WHERE3 enums).
            OpFunc::LesserThan => "lesserthan",
            OpFunc::Equal => "equal",
            OpFunc::NotEqual => "notequal",
            OpFunc::Where3 => "where3",
            // The vendor top-k pair's spellings (topk.ddl's operation_binds,
            // arch_enums.cpp opFuncsToString :491-492).
            OpFunc::TopKIndex => "topkindex",
            OpFunc::TopKValue => "topkvalue",
            OpFunc::KeepByIndex => "keepbyindex",
        }
    }

    /// The SOLE producer of [`ExUnit`] (witness #6): `pt` for matmul/bmm, `sfp`
    /// otherwise. It is impossible to put `sfp` on a matmul.
    pub fn ex_unit(self) -> ExUnit {
        let engine = match self {
            // ReStickifyOpHBM is an APE-engine relayout, but `APEOpHBM` is a DscType
            // op-NODE, not a SenComponents hardware unit — there is NO "ape" exUnit. The
            // dxp-validated golden sdsc_restickify.json emits exUnit "sfp" (dxp synthesizes
            // the multi-stage relayout dataflow from the dual-stick layout). So Restickify
            // falls through to the "sfp" default below.
            OpFunc::Matmul | OpFunc::BatchMatmul | OpFunc::Transpose => Engine::Pt,
            _ => Engine::Sfp,
        };
        ExUnit(engine)
    }

    /// ⭐ THE NAMED EXTERNAL CONSTANTS THIS OP FUNC REQUIRES — a const table, empty for every op but
    /// one. They are emitted into the descriptor's **`constantInfo_`**, not `opConsts` (see the
    /// emission site in [`crate::emit::emit_sdsc`] for the witness and for why `opConsts` is the wrong
    /// field).
    ///
    /// ⛔ REQUIRED, NOT OPTIONAL, AND THE DESCRIPTOR IS REFUSED WITHOUT THEM. `quant_scale_per_token.ddl`
    /// reaches its bounds through `ddl.get_external_constant` by NAME (`:52-54`), and the compiler's own
    /// builder `DT_CHECK`s all three before pushing them
    /// (`sengraphFoldingHelperAuxMethods.cpp:1423-1434`). Omitting them is
    /// `DtException: Scheduler failed to find a suitable op mapping` at bake — a message that names the
    /// op and not the missing constants, which is how this cost a build to discover. MEASURED with the
    /// two-stage `L3DlOpsScheduler_standalone` + `ddc_standalone` oracle: the same descriptor is
    /// refused carrying only `scaling_factor` and accepted carrying these three.
    ///
    /// ⛔ THE VALUES ARE **SEN169** BIT PATTERNS, NOT IEEE fp16. `dsc/dscdefn.h:504` types the field
    /// `map<string, array<uint32_t,4>>` and `dsc2.cpp:5296`'s `getConstValues` reads those four words as
    /// a PACKED buffer at the format's bit width, so with the DDL's `num_elements=1` only word 0 is
    /// read. SEN169_FP16 is 1-6-9 with exponent bias 31 — the DDL's own `%tff = 0x4DFC` decodes to
    /// exactly 255 in that format and to nothing meaningful in IEEE, which is the check that a
    /// hand-written IEEE constant would have failed silently. [`crate::emit::sen169_bits`] is the
    /// encoder, so the value is spelled as the REAL NUMBER here and encoded once.
    pub fn op_consts(self) -> &'static [(&'static str, f32)] {
        match self {
            // ⭐⭐⭐ THE OP COMPUTES `FMIN(FMAX(absmax·mulConst, clipMin), clipMax)`, AND THESE THREE
            // NUMBERS ARE CHOSEN TO MAKE THAT BIT-FOR-BIT THE CHAIN IT REPLACES — read off the DDL
            // body, not off the vendor's defaults.
            //
            // `quant_scale_per_token.ddl` fp8 branch, in order: `:259` `FMA16(absmax, mulConst, 0)`,
            // `:283` `FMAX(·, clipMin)`, `:287` `FMIN(·, clipMax)`. What we emit today is
            // `fq_amaxfl: maximum(amax, 1/448)` then `fq_ascale: mul(·, 1/448)`, i.e.
            // `max(amax/448, 1/448²)`. So:
            //
            // * `mulConst = 1/448` — `fq_ascale`'s multiplier. (The vendor derives it the same way:
            //   `nodeFissionFusion.cpp:22838` sets `mulConst = 1.0 / constValues.at(0)` from the
            //   `RealDiv`'s divisor in the `X → AbsMax → RealDiv → Clip` pattern it fuses,
            //   `utilInfoInit.cpp:5083-5117`.)
            //
            // * ⛔ `clipMin = 1/448²`, **NOT the vendor's `-448`** (`nodeFissionFusion.cpp:3916`).
            //   `FMAX` here clamps the SCALE, and the scale is a magnitude, so a negative bound is
            //   inert — which would silently DROP `fq_amaxfl`'s floor. That floor is a scratchy padding
            //   guard, not part of torch-spyre's decomposition: an all-zero (padded) row has
            //   `amax == 0`, and an unfloored `0` scale makes `fq_invs` `recip(0) = inf` and then
            //   `0·inf = NaN` for the whole row. `1/448²` is exactly `max(amax, 1/448)·(1/448)`
            //   evaluated at the floor, so every real row (whose `amax ≫ 1/448`) is untouched.
            //
            // * `clipMax = 448` — PROVABLY INERT, kept at the vendor's value only so the upper bound is
            //   not invented here. The input is fp16, so `amax ≤ 65504` and `amax·(1/448) ≤ 146.2 < 448`
            //   for every finite activation; `fq_amaxfl`/`fq_ascale` had no upper clamp and this one
            //   cannot fire.
            OpFunc::QuantScalePerTokenFp8 => &[
                ("clipMin", ktir_core::codec::E4M3_ROW_SCALE_FLOOR),
                ("clipMax", ktir_core::codec::E4M3_FMAX),
                ("mulConst", ktir_core::codec::E4M3_INV_FMAX),
            ],
            // ⭐ THE W8A8 ACTIVATION QUANTIZE'S SATURATION CLAMP — the fold's `min(max(x, -448), 448)`
            // the min/max pair encoded, in the same order-independent clamp form. The bounds are the
            // E4M3 finite range, so they are quant-format constants, not model constants: they belong
            // to the op, which is why they live in this table.
            OpFunc::Clip => &[
                ("clipMin", -ktir_core::codec::E4M3_FMAX),
                ("clipMax", ktir_core::codec::E4M3_FMAX),
            ],
            // ⭐ THE TOP-K PAIR NEEDS NONE — the running `(max, idx)` state, the `-inf`/`-1`/`1`
            // SFP constants and the ring are ALL `ddl.internal_tensor`s or template-internal
            // constant units (`topk.ddl:87-115`), reached by no `ddl.get_external_constant` in
            // either operation_bind. Only `keepbyindex` (the masking leg, not this pair) reads an
            // external `maskval`, and it is the op's own data, not the op function's: it rides
            // [`OpInfo::MaskValue`]. Stated explicitly — not left to the `_` default — so the fact
            // is pinned where the next reader looks for it.
            OpFunc::TopKIndex | OpFunc::TopKValue | OpFunc::KeepByIndex => &[],
            _ => &[],
        }
    }

    /// ⭐⭐⭐ HOW MANY INPUT TENSORS THIS OP FUNC'S DDL TEMPLATE BINDS — `None` = the template does not
    /// pin it (every op that shipped before this table existed), `Some(n)` = a hard match criterion.
    ///
    /// ⛔ AN INPUT-ARITY MISMATCH IS NOT A DIAGNOSABLE ERROR IN THE COMPILER, IT IS A SILENT
    /// NON-MATCH. `DdlConversion::matchDdl2Dsc` (`ddc/ddl/ddl_conversion.cpp:2158-2163`) walks the
    /// template's `ddl.operation_bind`s and, for each, hunts a computeOp with the same op func, the same
    /// `inputLabeledDs.size()` and the same `outputLabeledDs.size()`. `continue` on any of the three.
    /// If no computeOp maps, the template is unsuitable, `selectAndParseDdlTemplate` prints
    /// `[DDC] DDL found but not suitable for op <name>` and `sbf::runDdc` turns that into
    /// `DtException: Scheduler failed to find a suitable op mapping for sdsc: <op>` — which names the op
    /// and says nothing about arity.
    ///
    /// ⛔ THIS IS WHY THE SEEDED-REDUCE CONVENTION IS NOT UNIVERSAL. Our `sum`/`max`/`mean` reduces pass
    /// the accumulator as `inputLabeledDs[1]` AND as the sole output, which is exactly what
    /// `summeanmaxexx2.ddl` binds (two inputs) — so those stay `None`. The machine's FUSED reduces keep
    /// their accumulator on-chip as a `ddl.internal_tensor` and bind ONE input
    /// (`quant_scale_per_token.ddl:41`: `[%input_tensor]`, `[%output_tensor]`,
    /// `[%output_tensor_reduce]`), so passing them a seed operand makes them unmatchable.
    ///
    /// ⭐ The emitter turns a violation into a `cargo build` error rather than a bake refusal, so this
    /// row and the operand list cannot drift apart.
    pub fn ddl_input_arity(self) -> Option<usize> {
        match self {
            // `summeanmaxexx2.ddl` binds the data AND the seeded accumulator — TWO inputs (the reduce
            // fixture: accum is `inputLabeledDs[1]`). The accumulator counts because these rows
            // bind it so ([`OpFunc::reduction_binding`] `Seeded`), so one data operand is the bind.
            OpFunc::Sum | OpFunc::Max | OpFunc::Min | OpFunc::Mean | OpFunc::Exx2 => Some(2),
            OpFunc::QuantScalePerTokenFp8 => Some(1),
            // `unary_pipeline.ddl:16` binds clip as `([%type_fp16], [%inptensor], [%outtensor])` —
            // ONE input. Both bounds are external constants, so unlike the seeded reduces there is no
            // second operand to get wrong; the row exists so the emitter's build-time arity check
            // covers this op too.
            OpFunc::Clip => Some(1),
            // `topk.ddl:36-37` binds both pair members as `([%inp1_tensor], [%topk_output_tensor])`
            // — ONE input, ONE output; the K dim is the OUTPUT-ONLY dim (the optimizer's own
            // `getNotIncludedDimId(output, input) == {K}` DT_CHECK). An unseeded op: the running
            // state is internal, so passing an accumulator makes it unmatchable exactly like the
            // fused scale above.
            OpFunc::TopKIndex | OpFunc::TopKValue => Some(1),
            // `topk.ddl:38` binds keepbyindex as `([%inp1_tensor, %topk_output_tensor],
            // [%mask_output_tensor])`: the values and the pair's indices.
            OpFunc::KeepByIndex => Some(2),
            _ => None,
        }
    }

    /// ⭐ WHETHER THIS OP FUNC REDUCES, AND HOW ITS DDL TEMPLATE BINDS THE ACCUMULATOR — a const
    /// table, one row per op func, read by [`OpSpec::new`] (the accumulator is a bound input exactly
    /// when the row says `Seeded`) and by the coordinates' stick-group stride. A fact of the op
    /// function's template, never of the operand count an op happens to be built with.
    pub const fn reduction_binding(self) -> ReductionBinding {
        match self {
            // `summeanmaxexx2.ddl`: the accumulator is the output AND `inputLabeledDs[1]`.
            OpFunc::Sum | OpFunc::Max | OpFunc::Min | OpFunc::Mean | OpFunc::Exx2 => {
                ReductionBinding::Seeded
            }
            // The contraction's K, the fused per-token scale (`quant_scale_per_token.ddl:41`, an
            // on-chip `ddl.internal_tensor`) and the top-k ring (`topk.ddl:36-37`): the running
            // state is the template's own, so the output is only the output.
            OpFunc::Matmul
            | OpFunc::BatchMatmul
            | OpFunc::QuantScalePerTokenFp8
            | OpFunc::TopKIndex
            | OpFunc::TopKValue
            | OpFunc::KeepByIndex => ReductionBinding::Internal,
            OpFunc::Transpose
            | OpFunc::Restickify
            | OpFunc::Add
            | OpFunc::Subtract
            | OpFunc::Multiply
            | OpFunc::RealDiv
            | OpFunc::Abs
            | OpFunc::Silu
            | OpFunc::Exp
            | OpFunc::Log
            | OpFunc::Neg
            | OpFunc::Reciprocal
            | OpFunc::Sqrt
            | OpFunc::Rsqrt
            | OpFunc::Sigmoid
            | OpFunc::Gelu
            | OpFunc::Mish
            | OpFunc::Tanh
            | OpFunc::Dl16ToFp32
            | OpFunc::Fp32ToDl16
            | OpFunc::Fp8ToDl16
            | OpFunc::Fp32ToInt32
            | OpFunc::Int32ToFp32
            | OpFunc::MulI32ToI32
            | OpFunc::AddI32ToI32
            | OpFunc::Identity
            | OpFunc::Maximum
            | OpFunc::Minimum
            | OpFunc::Clip
            | OpFunc::Qfp8ch
            | OpFunc::LesserThan
            | OpFunc::Equal
            | OpFunc::NotEqual
            | OpFunc::Where3 => ReductionBinding::None,
        }
    }

    /// ⭐⭐⭐ WHETHER THIS OP's DDL TEMPLATE COMBINES A CORE-SPLIT REDUCED AXIS ITSELF — the template
    /// binds `genericpartialreduction` (`%psum_op`) and rings each core's partial over a
    /// `core_to_core_communication` on the reduced dims, the last core writing the result. Only then may
    /// the work division split the axis the op reduces while every core addresses ONE shared accum: the
    /// template, not the emitter, merges the partials. Every other op, split that way, is 32 cores writing
    /// one address — the collision `emit_sdsc`'s disjoint-output guard exists to refuse.
    ///
    /// A target-ABI fact read off the pod's templates (deeptools `share/ddc/ddl_templates`), as a const
    /// table:
    ///   * `summeanmaxexx2.ddl` — `sum`, `max` (also `mean`, `min`, `absmax`, `exx2`, unused here):
    ///     `%psum_op = ddl.operation_bind(.., {opFuncName="genericpartialreduction"})`, and the
    ///     dataflow's `psum_start`/`psum_end` ring combines with FMA16 (sum) and FMAX (max);
    ///   * the matmul's `bmm.ddl` binds the same op. That is the K-split PV's path, admitted separately
    ///     by its own split-`in` rule.
    ///
    /// `mean` is deliberately absent: its `1/N` scaling const is applied per core, so a split mean is a
    /// sum of per-core means. Not a combine this crate has a use for or a test of.
    pub fn template_combines_a_core_split_reduction(self) -> bool {
        matches!(self, OpFunc::Sum | OpFunc::Max)
    }

    /// ⭐⭐⭐ THE ONE OP PAIR WHOSE SHIPPED `constantInfo_` IS NOT THE GENERIC FORM. Both
    /// vendor fixtures (`ddc/ddl_templates/test/sdsc_topKIndex.json` / `sdsc_topKValue.json`
    /// — the only descriptors anywhere that name either opFunc) carry the FALSY empty OBJECT,
    /// against this crate's generic truthy STRING `"{}"`. Not a matter of taste:
    ///
    /// • `constantInfo_` the FALSY empty OBJECT keeps dxp's `if constantInfo_:` SKIPPING the SFP
    ///   constant-table setup. For every other op the truthy string exists to make an NR refinement
    ///   run; `topk.ddl` HAS no refinement — it sources every constant it reads (negInf/negOne/one)
    ///   from its own `ddl.define_constant` SFP-LRFs (`topk.ddl:45-50, 81-98`) and reads NO external
    ///   constant, so a truthy entry can only install a table the template never consumes.
    ///
    /// The fixtures' OTHER divergence — the five-field scheduling row (`auxLoopName: ""`,
    /// `isAtMainLoop: 1`, `isAtTop: 1`, `level: 0`, `opConsts: {}`) — is NOT shippable: the
    /// dev stack's new SDSC-JSON validator rejects all five fields outright ("Unrecognized
    /// field"). MEASURED: the tiny26 bake's dxp refused the pair's group with exactly that
    /// error on both members (reproduced via manual dxp_standalone on the persisted stage
    /// dir) — the same validator class as the `location: "invalid"` rejection. The fixtures
    /// predate the validator; the pair now omits the row like every other op (see the
    /// `ComputeOp` doc in `wire`), so this predicate keys the `constantInfo_` conversion
    /// in `emit_sdsc_tiled` alone.
    pub fn is_topk_pair(self) -> bool {
        matches!(self, OpFunc::TopKIndex | OpFunc::TopKValue)
    }

    /// Whether `topk.ddl` serves this op function: the pair, and the by-index keep over the pair's
    /// indices (the vendor's `isTopkLikeOpFunc`, `dsc/dscdefn.cpp:164`).
    pub fn in_topk_template(self) -> bool {
        self.is_topk_pair() || self == OpFunc::KeepByIndex
    }

    /// True for the transcendental sfp ops that need the SFP polynomial constant
    /// table (the on-card `setupVariables`/`map::at` guard). `add`/`multiply`/
    /// `sum`/`max`/`mean` are NOT in this set.
    pub fn needs_sfp_const_table(self) -> bool {
        // NOTE (2026-06-27): rsqrt/sqrt EXCLUDED — their dxp DDL branch (unary_parallel.ddl
        // RSQRT/SQRT) gets its Newton-Raphson bit-trick constants (ffff/maskone/zero) from
        // the DDL's OWN `ddl.define_constant` placed into SFP-LRF; scratchy's 20-entry
        // SfpConstTable may SHADOW/conflict with those (the on-card rsqrt computes 1/x =
        // the unrefined passthrough, exactly what happens if the bit-trick constants are
        // wrong). The working `add` op carries an EMPTY constantInfo, proving empty is
        // valid. Testing whether dropping the table lets rsqrt refine correctly.
        //
        // NOTE (2026-07-02): Silu EXCLUDED — same shadowing pattern, now DDL-CONFIRMED. The `silu`
        // opFuncName's DDL path (unary_parallel.ddl:155-210) computes SIGMOID(x) then FMUL(x,sig),
        // sourcing ALL 6 sigmoid coefficients (`expVal1..5`, `zero`) via `ddl.define_constant`
        // [INTERNAL] and reading ZERO `get_external_constant`. scratchy's SfpConstTable is non-empty
        // AND repeats `expVal1..5` as EXTERNAL constants → collision in SFP-LRF → the sigmoid refines
        // against shadowed coefficients. MEASURED on-card (granite micro-g3.3 layer0): gate/up matmuls
        // exact, but silu·up |.|=69.4 vs golden 81.5 with max PRESERVED (44.9 vs 45.0) — the mid-range
        // under-refinement fingerprint. Empty constantInfo (this exclusion) lets the DDL's own
        // define_constants drive the sigmoid. LOCKED by `silu_constant_info_matches_ddl_contract`.
        // NOTE (2026-07-04): Exp EXCLUDED — same shadowing pattern as silu, DDL-CONFIRMED. The `exp`
        // opFuncName's DDL path (unary_parallel.ddl:98-137) sources ALL its polynomial coefficients
        // expVal1..5 (0x46dc/0x46e2/0x34c5/0x2121/0x3e00) + eps via `ddl.define_constant` [INTERNAL],
        // allocating them into SFP-LRF itself, and reads ZERO `get_external_constant`. scratchy's
        // SfpConstTable REPEATS expVal1..5 as EXTERNAL constants → collision in SFP-LRF → the softmax
        // exp refines against shadowed coefficients (the SAME silu·up under-refinement, but corrupting
        // the decode-attention softmax at EVERY step). Empty constantInfo (this exclusion) lets the
        // DDL's own define_constants drive exp. LOCKED by `exp_constant_info_matches_ddl_contract`.
        // AUDIT (2026-07-04, DDL-CONFIRMED on-pod unary_parallel.ddl): EVERY SFP transcendental lowered
        // through this path — silu(155-210) / exp(98-137) / reciprocal(382-417) / sigmoid / gelu / mish /
        // tanh / rsqrt / sqrt — sources its coefficients via `ddl.define_constant` [INTERNAL] into SFP-LRF and
        // reads ZERO `get_external_constant`. scratchy's external SfpConstTable REPEATS those coefficients
        // (expVal1..5, plus1/minus1, sigmoid coeffs), so attaching it can ONLY collide/shadow them in SFP-LRF
        // — the MEASURED silu·up under-refinement, and the exp/reciprocal softmax corruption fixed this
        // session. Ops that genuinely read external constants (clip: clipMin/clipMax) are not lowered here.
        // ⇒ NO op needs the external table. LOCKED per-op by the {silu,exp,reciprocal,sigmoid,gelu,mish,tanh}
        // `_constant_info_matches_ddl_contract` Kani harnesses. Was `matches!(Exp|Reciprocal|Sigmoid|Gelu|
        // Mish|Tanh)`; Exp+Reciprocal removed (softmax fix, measured), then the rest by DDL audit.
        let _ = self;
        false
    }
}

/// The engine an op runs on: the PT array or the SFP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Engine {
    Pt,
    Sfp,
}

/// SEALED `exUnit` newtype — no public constructor; minted only by
/// [`OpFunc::ex_unit`] (and, for a fused epilogue's own entry, [`ExUnit::FUSED_EPILOGUE`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExUnit(Engine);
impl ExUnit {
    /// A fused epilogue's `computeOp_` entry: it runs on the SFP whatever its matmul runs on.
    pub(crate) const FUSED_EPILOGUE: ExUnit = ExUnit(Engine::Sfp);

    pub fn engine(self) -> Engine {
        self.0
    }

    /// dxp's name for the engine, the `exUnit` value.
    pub fn as_str(&self) -> &'static str {
        match self.0 {
            Engine::Pt => "pt",
            Engine::Sfp => "sfp",
        }
    }
}

// ───────────────────────────────────────────────────────────────────────────
// (d) TensorArg<D> + AnyTensorArg.
// ───────────────────────────────────────────────────────────────────────────

/// A frontend tensor argument of device rank `D` (witness (d)): `scale`,
/// `device_dims` and the `layout`/`stick` share the SAME `D`, so a rank mismatch
/// is a compile error. `arg_index` is NOT stored — it is the position in
/// `OpSpec.args` (derived at emit time, the op_spec.py invariant).
///
/// Fields are PRIVATE: the SOLE constructor [`TensorArg::new`] enforces the
/// **MaterializedStick** invariant (the stick dim's scale is `Active` or
/// `RedStick`, never the phantom `RedNonStick`/-1). That makes the on-card
/// DtException-1535 chunk-size rule (`Π(dimSize)·wordLength % 128 == 0`) hold BY
/// CONSTRUCTION — a phantom-scaled stick dim collapses the stick to `dimSize=1`,
/// dropping the ×64×2 factor. With [`StickExtent`] already forcing the stick
/// extent to a multiple of 64, a materialized stick ⇒ its `dimSize` is a multiple
/// of 64 ⇒ the per-core LX chunk is ALWAYS a multiple of 128, independent of the
/// other dims' extents. So invalid IR is unconstructible — no emit-time assert and
/// no grep of generated JSON is needed downstream.
/// ⭐ HOW AN OP'S VIEW OF A TENSOR PRESENTS THE TENSOR'S OWN FRAME — for the arrangement authority,
/// which compares every op's arrangement of one tensor in that tensor's frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewFrame {
    /// The view is the tensor's own frame: its arrangement is the view's ([`StickLayout::for_view_df`]).
    Own,
    /// The view iterates the STICK COLUMNS of a stick-major `[R, C·L]` tensor in order —
    /// `[stick column, row, lane]`, which the view classifies as the row-major `[C, R·L]` of the same
    /// bytes (a stick permute's stick-major side). The tensor's arrangement is derived from it
    /// ([`StickLayout::of_stick_columns`]).
    StickColumns,
    /// ⭐ The view's non-stick dims fold, OUTERMOST FIRST, into the ROWS of a stick-major
    /// `[rows, stick]` tensor — the flat frame a walk's rank-3 values live in, which a batched
    /// contraction iterates as `[x, mb, stick]`. Arranged and addressed as that flat tensor
    /// ([`StickLayout::row_blocked_df`]): core `(x, mb)`'s slice starts at row `x·MB + mb` of it,
    /// the row the flat frame's own row-wise ops hand the same core.
    FoldedRows,
    /// ⭐ A PAGE LANDING — `blocks` stick-major `[rows, cols]` blocks one after another over the
    /// view's `[mb, y, x, out]` (the frame a page gather writes and the batched contraction reads,
    /// `batch_blocks` / `BatchFrame::Blocks`). It ADDRESSES as those blocks ([`PageLanding::off`]):
    /// a core's start is its corner's block, then that block's stick-major `(x, out)`, whatever axes
    /// the op divides — the start and the walk read one frame. Its DECLARATION is
    /// [`PageLanding::declared`]: the one block's stick-major arrangement when the landing is one block
    /// several sticks wide, and the view's own otherwise (several blocks are bytes no `StickKind`
    /// states, and stamping them would declare the batched transpose's read wrong — the arrangement
    /// authority refuses the conflict).
    Landing(PageLanding),
}

/// ⭐ A PAGE LANDING'S OWN FRAME — how many blocks, and the one block's stick-major `[rows, cols]` at
/// the landing's format. Minted by the landing's one stamp (`landing_arg`); the address law and the
/// declaration are both read off it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageLanding {
    blocks: u32,
    block: crate::sdsc_abstract::StickLayout,
}

impl PageLanding {
    /// `blocks` blocks, each the stick-major `[rows, cols]` at `df`.
    pub fn of(blocks: u32, rows: usize, cols: usize, df: Df) -> PageLanding {
        PageLanding {
            blocks,
            block: crate::sdsc_abstract::StickLayout::row_blocked_df(rows, cols, df),
        }
    }

    /// The arrangement the landing declares to the authority: its one block's, when it is ONE block
    /// several sticks wide; otherwise none of its own (the view's).
    pub fn declared(self) -> Option<crate::sdsc_abstract::StickLayout> {
        (self.blocks == 1 && self.block.cols > self.block.lanes()).then_some(self.block)
    }

    /// The element offset of row `row`, column `col` of block `block`: the blocks one after another,
    /// each stick-major ([`crate::sdsc_abstract::StickLayout::dev_off`]).
    pub const fn off(self, block: usize, row: usize, col: usize) -> usize {
        block * self.block.rows * self.block.cols + self.block.dev_off(row, col)
    }
}

/// ⭐ A TENSOR'S STATED DEVICE ORDER — the order dxp reads its dims in, innermost first, as the dims
/// themselves and as their positions in the tensor's `layout`. A PERMUTATION OF THE LAYOUT BY
/// CONSTRUCTION: its one constructor is [`TensorArg::with_device_order`], which proves it, so every
/// reader holds a proven fact and none re-checks it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceOrder<const D: usize> {
    /// The dims, innermost first.
    dims: [&'static str; D],
    /// `positions[i]` is the `layout` position of `dims[i]`.
    positions: [usize; D],
    /// Where the order lists the tensor's stick dim.
    stick: StickPlace,
}

impl<const D: usize> DeviceOrder<D> {
    /// The dims, innermost first — `layoutDimOrder_`.
    pub fn dims(&self) -> &[&'static str] {
        &self.dims
    }

    /// Where each dim sits in the layout: entry `i` is the `layout` position of the `i`-th dim dxp
    /// reads. A permutation of `0..D`.
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// Where the order lists the tensor's stick dim.
    pub fn stick(&self) -> StickPlace {
        self.stick
    }

    /// The same proven order, rank-erased — the one way to a [`DeviceOrderView`].
    pub fn view(&self) -> DeviceOrderView<'_> {
        DeviceOrderView {
            dims: &self.dims,
            positions: &self.positions,
            stick: self.stick,
        }
    }
}

/// Where a [`DeviceOrder`] lists its tensor's stick dim — read once, by the order's one constructor
/// ([`TensorArg::with_device_order`]), from the order and the tensor's own stick.
///
/// A walk dxp rebuilds stick-blocked from `-1` reads a [`StickPlace::Moved`] order at strides no
/// stick-major tensor has, so only an arrangement that is not a stick-major data tensor reads one
/// (`StickLayout::read_in`, the law).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StickPlace {
    /// The stick dim is the order's last entry: the row dims, in any order, under the stick.
    Last,
    /// The stick dim sits before a row dim.
    Moved,
}

/// A rank-erased [`DeviceOrder`], as an [`ArgView`] carries it — the same proven permutation and
/// stick place, minted only by [`DeviceOrder::view`].
#[derive(Clone, Copy, Debug)]
pub struct DeviceOrderView<'a> {
    dims: &'a [&'static str],
    positions: &'a [usize],
    stick: StickPlace,
}

impl<'a> DeviceOrderView<'a> {
    /// The dims, innermost first — `layoutDimOrder_`.
    pub fn dims(&self) -> &'a [&'static str] {
        self.dims
    }

    /// Entry `i` is the `layout` position of the `i`-th dim dxp reads. A permutation of `0..D`.
    pub fn positions(&self) -> &'a [usize] {
        self.positions
    }

    /// Where the order lists the tensor's stick dim.
    pub fn stick(&self) -> StickPlace {
        self.stick
    }
}

/// How one axis of a view sits in its allocation, one slot per axis:
///
/// * [`DeviceAxis::Swept`]: the allocation's extent is the swept one.
/// * [`DeviceAxis::Window`]: a window of a larger allocation ([`TensorArg::with_device_extent`]);
///   address readers see the allocation's extent and a row-major walk's `maxDimSizes_` caps at it
///   (`dsc/dsc2.cpp:2806-2815`).
/// * [`DeviceAxis::Pitch`]: iterated whole, the next outer step a [`Pitch`] on, past a gap the op
///   never touches: the walk's back gap (`backGapCore_`, `dsc/dsc2.cpp:2900-2926`).
///
/// A window and a pitch state the same physical extent ([`DeviceAxis::declared`]); only the walk
/// tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceAxis {
    /// The allocation's extent along the axis IS the swept extent.
    Swept,
    /// A window of an allocation this many elements long along the axis.
    Window(u32),
    /// Iterated whole, the next outer step a [`Pitch`] on — the walk's back gap.
    Pitch(Pitch),
}

impl DeviceAxis {
    /// The physical extent an ADDRESS reads — a window's allocation and a pitch's declared extent
    /// alike; `None` where the axis is swept whole.
    pub fn declared(self) -> Option<u32> {
        match self {
            DeviceAxis::Swept => None,
            DeviceAxis::Window(p) => Some(p),
            DeviceAxis::Pitch(p) => Some(p.declared()),
        }
    }
}

/// ⭐ A NAMED WALK AXIS. `NAME` is the ONE spelling of the axis's `ItDim`/layout/split key — the
/// matmul dims, the split maps, every declared matmul walk and every pitch
/// ([`TensorArg::with_pitch`]) read it from here, so the axis vocabulary cannot fork into
/// per-file string literals. SEALED: the axes are the four markers below.
pub trait WalkAxis: private::SealedAxis {
    /// The axis, as the wire's typed dim.
    const DIM: crate::wire::Dim;
    /// Its dxp spelling — the dim's own name, never a second literal.
    const NAME: &'static str = Self::DIM.name();
}

/// M — the row / token / request axis (`mb`). Carried across the PT array rows.
pub struct MbAxis;
impl WalkAxis for MbAxis {
    const DIM: crate::wire::Dim = crate::wire::Dim::Mb;
}

/// The batch axis (`y`) — a GQA group's query head, or the request in the request-axis form.
pub struct YAxis;
impl WalkAxis for YAxis {
    const DIM: crate::wire::Dim = crate::wire::Dim::Y;
}

/// K — the reduction stick axis (`in`).
pub struct InAxis;
impl WalkAxis for InAxis {
    const DIM: crate::wire::Dim = crate::wire::Dim::In;
}

/// The output stick axis (`out`) — of a matmul (its N, the output columns) and of a pointwise view
/// (the swept stick axis every operand of the op shares, e.g. the stick bands' band width). One
/// marker, because both ops name that axis `out`.
pub struct OutAxis;
impl WalkAxis for OutAxis {
    const DIM: crate::wire::Dim = crate::wire::Dim::Out;
}

/// The axis a [`Pitch`] is stated on and the key of [`crate::wire::BackGap`]: minted only from a
/// marker ([`DimName::of`]), ordered as its dim is (by its wire spelling).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DimName(crate::wire::Dim);

impl DimName {
    /// The axis the marker `A` states.
    pub fn of<A: WalkAxis>() -> DimName {
        DimName(A::DIM)
    }

    /// The axis, as the wire's dim — what the back gap is keyed by ([`crate::wire::BackGap`]).
    pub fn dim(self) -> crate::wire::Dim {
        self.0
    }
}

/// The KIND of axis a [`Pitch`] is stated on — rows or the operand's stick — the one fact the
/// back-gap law reads besides its two extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PitchAxis {
    /// A non-stick axis: the swept extent is the op's whole `N_` sweep along it, element for
    /// element.
    Rows,
    /// The operand's stick axis, in sticks of this format: the swept extent rounds up to whole
    /// sticks and the declared extent is whole sticks (torch-spyre's `superdsc.py:1630-1633`; dxp
    /// rounds then adds the gap, `dsc/dsc2.cpp:3930-3956`). Card-proven: 40/40 cells bit-exact.
    Stick(Df),
}

/// The back-gap law in one type: `gap = declared − swept`, `swept` the op's whole swept extent
/// along the axis (an HBM view's capacity is `N_`, `dsc/dsc2.cpp:3626-3632`), stick-rounded on the
/// stick axis; torch-spyre states the same (`superdsc.py:1686-1691`). Card-measured: `pitch −
/// per-core extent` reads gap fill past block 0; `pitch − whole extent` is bit-exact.
///
/// The gap is a [`NonZeroU32`]: an extent at the swept one is no pitch ([`Pitch::past`] answers
/// `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pitch {
    /// The axis the pitch is stated on — the key its back gap is written under
    /// ([`crate::wire::BackGap`]).
    dim: DimName,
    /// The kind of axis the pitch was built on — kept so a time-tiled trip re-builds it through
    /// the same constructor ([`Pitch::per_trip`]) instead of re-deciding which law applies.
    axis: PitchAxis,
    declared: u32,
    gap: NonZeroU32,
}

impl Pitch {
    /// The one constructor: axis `dim` of kind `axis`, swept `swept` elements, allocated
    /// `declared`. `Ok(None)` when `declared` is the (stick-rounded) swept extent. Refuses a
    /// `declared` shorter than the sweep, and a stick-axis `declared` that is not whole sticks.
    pub fn past(
        dim: DimName,
        axis: PitchAxis,
        swept: u32,
        declared: u32,
    ) -> Result<Option<Pitch>, SuperDscError> {
        let swept = match axis {
            PitchAxis::Rows => swept,
            PitchAxis::Stick(df) => {
                let lanes = df.elems_per_stick();
                if !declared.is_multiple_of(lanes) {
                    return Err(SuperDscError(format!(
                        "a stick axis declared {declared} elements long — an allocation is whole \
                         {lanes}-element sticks"
                    )));
                }
                swept.checked_next_multiple_of(lanes).ok_or_else(|| {
                    SuperDscError(format!(
                        "a stick axis swept {swept} elements does not round to whole \
                         {lanes}-element sticks inside u32"
                    ))
                })?
            }
        };
        let gap = declared.checked_sub(swept).ok_or_else(|| {
            SuperDscError(format!(
                "an axis swept {swept} elements at a pitch of {declared} — a pitch shorter than \
                 the extent would land the next step inside this one"
            ))
        })?;
        Ok(NonZeroU32::new(gap).map(|gap| Pitch {
            dim,
            axis,
            declared,
            gap,
        }))
    }

    /// The allocation's extent along the axis — what an ADDRESS reads.
    pub fn declared(self) -> u32 {
        self.declared
    }

    /// The elements the walk skips past the whole swept extent before the next outer step — what
    /// `backGapCore_` carries. Never zero, by type.
    pub fn gap(self) -> NonZeroU32 {
        self.gap
    }

    /// The axis the pitch is stated on — the key of its back gap.
    pub fn dim(self) -> DimName {
        self.dim
    }

    /// ⭐ THE SAME PITCH OVER ONE TRIP OF A TIME-TILED OP — the axis swept `swept` elements a trip
    /// (the trip's whole `N_` along it), the allocation unchanged. Built by the ONE constructor
    /// ([`Pitch::past`]) over this pitch's own axis and declared extent, so the trip's gap is the
    /// law's, never a re-derivation of it; `Ok(None)` when one trip sweeps the whole allocation.
    pub fn per_trip(self, swept: u32) -> Result<Option<Pitch>, SuperDscError> {
        Pitch::past(self.dim, self.axis, swept, self.declared)
    }
}

#[derive(Clone, Debug)]
pub struct TensorArg<const D: usize> {
    is_input: bool,
    name: String,
    role: Role,
    scale: [Scale; D],
    /// Per-dim iteration symbols (only mintable from the op's `WorkPlan`).
    device_dims: [IterSym; D],
    /// `layoutDimOrder_` — the const role/op layout. Same `D` as `scale`.
    layout: [&'static str; D],
    /// Innermost stick axis name (one of `layout`). torch-spyre `stickDimOrder_`.
    stick: &'static str,
    /// Where `stick` sits in `layout` — found once, by [`TensorArg::new`], which refuses a stick
    /// outside the layout.
    stick_idx: usize,
    allocation: Allocation,
    /// SLICE offset into the source dataspace, in ELEMENTS along the stick axis
    /// (0 = whole tensor). A non-zero offset reads `x[offset_elems ..]` — the
    /// AllocNode `startAddr` is bumped by `offset_elems · wordLength`. Used for
    /// RoPE's half-slices (`x[half:]`). Set via [`TensorArg::with_offset`].
    offset_elems: u32,
    /// The dataspace dtype — drives `wordLength` / `stickSize_` / `dataFormat_` at emit. Defaults to
    /// [`Df::Fp16`] (the format of ~every tensor); set to a packed format via [`TensorArg::with_df`] for
    /// the fp8/fp32/int8 tensors. Carrying it here (vs sniffing a `_fp8` name suffix) makes a forgotten
    /// declaration a compile-visible `Df::Fp16` at the call site, not a silent runtime residency mismatch.
    df: Df,
    /// FORCE the RowBlocked (stick-major `[feat/stk, m, stk]`) DEVICE layout regardless of iteration rank —
    /// the minimal `ElementArrangement` (torch-spyre carries a per-tensor device layout independent of the
    /// op's iteration nesting; scratchy otherwise derives layout from rank via `for_view_df`). Needed for the
    /// fp32 RMSNorm island: its ops must stay rank-3 (dxp's per-dim buffer walk faults on a rank-2 narrowing
    /// convert) yet ADDRESS RowBlocked (the residual is RowBlocked, and a flat rank-3 read row-mixes). Default
    /// `false` = rank-based (`for_view_df`). Set via [`TensorArg::with_row_blocked`].
    row_blocked: bool,
    /// Per-dim device axis ([`DeviceAxis`]): how each `layout` dim sits in its allocation,
    /// torch-spyre's `arg.device_size` (`superdsc.py:447-469`). [`DeviceAxis::Swept`] (the default)
    /// is the op's own extent; a window ([`TensorArg::with_device_extent`]) or a pitch
    /// ([`TensorArg::with_pitch`]) declares a larger allocation that every address reader folds
    /// over ([`ArgView::declared_extents`]). One mechanism per axis.
    device_extent: [DeviceAxis; D],
    /// How this view presents the tensor's own frame, for the arrangement authority ([`ViewFrame`]).
    frame: ViewFrame,
    /// ⭐ THE ORDER dxp READS THIS TENSOR'S DIMS IN, when it is not `layout`'s. dxp takes
    /// `layoutDimOrder_` INNERMOST-first (entry `i`'s stride is the product of the entries before it,
    /// `dsc/dsc2.cpp:2971-2979`), while `layout` here is this emitter's own address frame, outermost
    /// first. A one-row-dim view reads the same either way. A view with TWO row dims, e.g. the stick
    /// permute's `[y, mb, out]`, has its row dims swapped by dxp unless the order is given reversed.
    /// MEASURED: the prompt mask add's `["y","mb","out"]` wrote sticks `21c + 32m` on the card, `y`
    /// walked innermost. `None` = dxp reads `layout` as written. Set via
    /// [`TensorArg::with_device_order`]; it reaches only the JSON (`layoutDimOrder_`, `maxDimSizes_`),
    /// never this emitter's start addresses.
    device_order: Option<DeviceOrder<D>>,
    /// ⭐ THE BLOCKS THE VIEW IS ([`crate::wire::Blocks`]): stated where the view is built, from the
    /// extents of the block, and proven against the view's start law by the tape. Set via
    /// [`TensorArg::with_blocks`].
    blocks: Option<crate::wire::Blocks>,
}

impl<const D: usize> TensorArg<D> {
    /// The SOLE constructor (fields are private). Enforces the **MaterializedStick**
    /// invariant: `stick` MUST be one of `layout`, and its `scale` MUST be
    /// `Active` or `RedStick` — never `RedNonStick` (the phantom -1 that collapses
    /// the stick to `dimSize=1` and would cause the on-card DtException 1535
    /// "Incorrect chunk size in bytes"). Returns `Err` (a `cargo build` failure)
    /// otherwise — so a non-128-multiple LX chunk is unrepresentable, not a
    /// runtime crash.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        is_input: bool,
        name: String,
        role: Role,
        scale: [Scale; D],
        device_dims: [IterSym; D],
        layout: [&'static str; D],
        stick: &'static str,
        allocation: Allocation,
    ) -> Result<TensorArg<D>, SuperDscError> {
        let stick_idx = layout.iter().position(|&d| d == stick).ok_or_else(|| {
            SuperDscError(format!(
                "TensorArg '{name}': stick dim '{stick}' is not in layout {layout:?}"
            ))
        })?;
        if matches!(scale[stick_idx], Scale::RedNonStick) {
            return Err(SuperDscError(format!(
                "TensorArg '{name}': stick dim '{stick}' carries scale RedNonStick (-1), which \
                 collapses it to dimSize=1 — the per-core LX chunk would NOT be a multiple of \
                 bytesPerStick (128) → on-card DtException 1535. A stick dim must materialize \
                 (Active or RedStick). Refusing to construct (MaterializedStick witness)."
            )));
        }
        Ok(TensorArg {
            is_input,
            name,
            role,
            scale,
            device_dims,
            layout,
            stick,
            stick_idx,
            allocation,
            offset_elems: 0,
            df: Df::Fp16,
            row_blocked: false,
            device_extent: [DeviceAxis::Swept; D],
            frame: ViewFrame::Own,
            device_order: None,
            blocks: None,
        })
    }

    /// State that this view is blocks laid one after another along its `dim`, each `stride`
    /// elements: a bank's experts, a page gather's pages, a batched transpose's batches. `stride` is
    /// the block's own extents' product, carrying their dims, so the tape spells it as a type over
    /// the model's facts and proves the view's start law steps `dim` by exactly it. Chains off
    /// [`TensorArg::new`]; `dim` must be in the layout.
    pub fn with_blocks(
        mut self,
        dim: crate::wire::Dim,
        stride: crate::extent::Extent,
    ) -> Result<TensorArg<D>, SuperDscError> {
        self.axis_at(dim.name(), "blocks")?;
        self.blocks = Some(crate::wire::Blocks::baked(dim, stride));
        Ok(self)
    }

    /// A gather's index operand: [`Role::Index`], every axis active, HBM-resident, in the index
    /// table's own `df`. `Role::Input` would share `primaryDsInfo_["INPUT"]` with the activation,
    /// which wins by insertion order, so the index's layout and stick size would never be emitted
    /// (pinned by `the_index_operand_carries_the_vendors_own_dtype_and_its_own_layout`).
    fn index_operand(
        name: String,
        device_dims: [IterSym; D],
        layout: [&'static str; D],
        stick: &'static str,
        df: Df,
    ) -> Result<TensorArg<D>, SuperDscError> {
        let index = TensorArg::new(
            true,
            name,
            Role::Index,
            [Scale::Active; D],
            device_dims,
            layout,
            stick,
            Allocation::Hbm,
        )?;
        Ok(TensorArg { df, ..index })
    }

    /// State the order dxp reads this tensor's dims in — innermost first — when it is not `layout`'s
    /// (see the `device_order` field). `order` must be a permutation of `layout` (a `cargo build`
    /// `Err` otherwise); the order records where it lists the stick ([`StickPlace`]), which the
    /// tensor's arrangement reads it by (`StickLayout::read_in`). Chains off [`TensorArg::new`].
    pub fn with_device_order(
        mut self,
        order: [&'static str; D],
    ) -> Result<TensorArg<D>, SuperDscError> {
        let not_a_permutation = || {
            SuperDscError(format!(
                "TensorArg '{}': device order {order:?} is not a permutation of layout {:?}",
                self.name, self.layout
            ))
        };
        // Each dim's position in the layout, every layout position taken once: the permutation, proven.
        let mut positions = [0usize; D];
        let mut taken = [false; D];
        for (i, d) in order.iter().enumerate() {
            let p = self
                .layout
                .iter()
                .position(|l| l == d)
                .ok_or_else(not_a_permutation)?;
            if std::mem::replace(&mut taken[p], true) {
                return Err(not_a_permutation());
            }
            positions[i] = p;
        }
        let stick = if order.last() == Some(&self.stick) {
            StickPlace::Last
        } else {
            StickPlace::Moved
        };
        self.device_order = Some(DeviceOrder {
            dims: order,
            positions,
            stick,
        });
        Ok(self)
    }

    /// State how this view presents the tensor's own frame (see [`ViewFrame`]). Chains off
    /// [`TensorArg::new`].
    pub fn with_frame(mut self, frame: ViewFrame) -> TensorArg<D> {
        self.frame = frame;
        self
    }

    /// Set the SLICE offset (elements along the stick axis) — a builder that reads
    /// `x[offset_elems ..]` (the AllocNode `startAddr` is bumped by `offset_elems ·
    /// wordLength` at emit). For RoPE half-slices. Chains off [`TensorArg::new`].
    pub fn with_offset(mut self, offset_elems: u32) -> TensorArg<D> {
        self.offset_elems = offset_elems;
        self
    }

    /// Set the dataspace dtype (default [`Df::Fp16`]) — for the packed fp8 / int8 / fp32-merge tensors.
    /// Chains off [`TensorArg::new`]. The `wordLength` / `stickSize_` / `dataFormat_` emitted for this
    /// arg all derive from `df`, so declaring it here is the ONLY place a non-fp16 residency is chosen.
    /// Refused by name on a view whose stick axis already states a pitch (`state_df`, the one
    /// writer of `df`).
    pub fn with_df(mut self, df: Df) -> Result<TensorArg<D>, SuperDscError> {
        self.state_df(df)?;
        Ok(self)
    }

    /// The one writer of `df` ([`Self::with_df`], [`AnyTensorArg::set_df`]). A stick-axis pitch
    /// freezes the format (its gap is in that df's sticks), so a change under it is refused;
    /// restating the same df passes.
    fn state_df(&mut self, df: Df) -> Result<(), SuperDscError> {
        if df != self.df && matches!(self.device_extent[self.stick_idx], DeviceAxis::Pitch(_)) {
            return Err(SuperDscError(format!(
                "TensorArg '{}': the stick axis '{}' states a pitch in {:?} sticks — re-formatting \
                 the view to {df:?} would leave its back gap in another format's sticks; state the \
                 df before the pitch",
                self.name, self.stick, self.df
            )));
        }
        self.df = df;
        Ok(())
    }

    /// FORCE the RowBlocked device layout (see the `row_blocked` field). The fp32 RMSNorm island's
    /// per-tensor `ElementArrangement`: stay rank-3 for dxp, address RowBlocked for correctness.
    pub fn with_row_blocked(mut self, row_blocked: bool) -> TensorArg<D> {
        self.row_blocked = row_blocked;
        self
    }

    /// Declare this tensor's TRUE physical device extent for one `layout` dim, distinct from this
    /// op's own iteration-space view of it — torch-spyre's `arg.device_size` (`superdsc.py:447-469`).
    /// `dim` must name one of `layout`'s entries (a `cargo build` `Err` otherwise, same discipline as
    /// [`TensorArg::new`]'s stick-dim witness). Chains off [`TensorArg::new`].
    ///
    /// The dim is a WINDOW of the allocation ([`DeviceAxis::Window`]): its extent reaches the
    /// address readers, never a stride past the swept extent. An axis that already states a pitch
    /// is refused by name — one axis, one mechanism.
    pub fn with_device_extent(
        mut self,
        dim: &'static str,
        phys_extent: u32,
    ) -> Result<TensorArg<D>, SuperDscError> {
        self.state_window(dim, phys_extent)?;
        Ok(self)
    }

    /// Iterate axis `A` whole, the next outer step `declared` elements on: the walk's back gap
    /// ([`DeviceAxis::Pitch`]), built once by [`Pitch::past`] over `A`'s whole sweep. `declared` at
    /// the sweep is no pitch. Refused: `A` not in the layout, an axis that already states a window,
    /// a pitch shorter than the sweep, an LX-resident view. On the stick axis the df is then frozen
    /// ([`Self::with_df`]).
    pub fn with_pitch<A: WalkAxis>(
        mut self,
        plan: &WorkPlan,
        declared: u32,
    ) -> Result<TensorArg<D>, SuperDscError> {
        self.state_pitch::<A>(plan, declared)?;
        Ok(self)
    }

    /// Where `dim` sits in this view's layout — the one lookup every per-axis statement makes.
    fn axis_at(&self, dim: &'static str, what: &str) -> Result<usize, SuperDscError> {
        self.layout.iter().position(|&d| d == dim).ok_or_else(|| {
            SuperDscError(format!(
                "TensorArg '{}': {what} dim '{dim}' is not in layout {:?}",
                self.name, self.layout
            ))
        })
    }

    /// THE ONE WRITER OF A [`DeviceAxis::Window`] — [`Self::with_device_extent`] and the
    /// rank-erased [`AnyTensorArg::set_device_extent`] both go through it.
    fn state_window(&mut self, dim: &'static str, phys_extent: u32) -> Result<(), SuperDscError> {
        let idx = self.axis_at(dim, "device_extent")?;
        if let DeviceAxis::Pitch(p) = self.device_extent[idx] {
            return Err(SuperDscError(format!(
                "TensorArg '{}': axis '{dim}' already states a pitch of {} — a window of a \
                 {phys_extent}-long allocation is the other device mechanism for the axis, and one \
                 axis states one",
                self.name,
                p.declared()
            )));
        }
        self.device_extent[idx] = DeviceAxis::Window(phys_extent);
        Ok(())
    }

    /// THE ONE WRITER OF A [`DeviceAxis::Pitch`] — [`Self::with_pitch`] and the rank-erased
    /// [`AnyTensorArg::set_pitch`] both go through it. Re-stating a pitch over the same slot is
    /// the same law again (the last statement holds); a window there is the other mechanism and
    /// is refused.
    fn state_pitch<A: WalkAxis>(
        &mut self,
        plan: &WorkPlan,
        declared: u32,
    ) -> Result<(), SuperDscError> {
        let dim = A::NAME;
        let idx = self.axis_at(dim, "pitch")?;
        if let DeviceAxis::Window(p) = self.device_extent[idx] {
            return Err(SuperDscError(format!(
                "TensorArg '{}': axis '{dim}' already states a window of a {p}-long allocation — a \
                 pitch of {declared} is the other device mechanism for the axis, and one axis \
                 states one",
                self.name
            )));
        }
        // ⭐ THE STICK AXIS TAKES `PitchAxis::Stick`'s LAW, stated once: the sweep rounds UP to
        // whole sticks of the view's df — which the pitch then freezes (`state_df`). Card-proven
        // by step 0 of the rope plan (2026-11-19: 40/40 cells bit-exact, `{"out": {"-1": "128"}}`
        // in ELEMENTS, accepted by dxp).
        let axis = if idx == self.stick_idx {
            PitchAxis::Stick(self.df)
        } else {
            PitchAxis::Rows
        };
        let swept = plan.extent(A::DIM);
        let pitch = Pitch::past(DimName::of::<A>(), axis, swept, declared).map_err(|e| {
            SuperDscError(format!("TensorArg '{}': axis '{dim}': {}", self.name, e.0))
        })?;
        if pitch.is_some() {
            self.allocation.carries_pitch_on(&self.name, &[dim])?;
        }
        self.device_extent[idx] = pitch.map_or(DeviceAxis::Swept, DeviceAxis::Pitch);
        Ok(())
    }
}

/// Rank-erased tensor arg (ranks ≤ 4 in practice), so `OpSpec.args` can hold a
/// heterogeneous-rank `Vec`.
#[derive(Clone, Debug)]
pub enum AnyTensorArg {
    /// Rank-1: a SINGLE dim that IS the stick (a reduced scalar laid out as one
    /// 64-stick). torch-spyre's REAL rmsnorm reduced-scalar ops (reduce output / add
    /// / rsqrt) are rank-1 `N_={mb:64}` / layout=stick=`["mb"]` — emitting them rank-3
    /// `[mb=1,out=64,y=1]` (the phantom row/y dims wrapping the stick) collapses the
    /// SFP Newton-Raphson to the seed (rsqrt→1/x). The systolic matmul tolerates
    /// rank-3; the SFP transcendental does not.
    R1(TensorArg<1>),
    R2(TensorArg<2>),
    R3(TensorArg<3>),
    R4(TensorArg<4>),
}

/// A uniform VIEW over an `AnyTensorArg`, so `emit_sdsc` reads the fields without
/// matching the rank everywhere. Borrows from the arg.
pub struct ArgView<'a> {
    pub is_input: bool,
    pub name: &'a str,
    pub role: Role,
    pub scale: &'a [Scale],
    pub device_dims: &'a [IterSym],
    pub layout: &'a [&'static str],
    pub stick: &'static str,
    /// Where `stick` sits in `layout` (the [`TensorArg`]'s own, found at its construction).
    pub stick_idx: usize,
    pub allocation: Allocation,
    /// Slice offset in elements along the stick axis (0 = whole tensor).
    pub offset_elems: u32,
    /// The dataspace dtype — the emitter reads `df.word_length()` / `df.elems_per_stick()` /
    /// `df.dataformat()` instead of sniffing the name for a `_fp8`/`_fp32` suffix.
    pub df: Df,
    /// FORCE RowBlocked device addressing regardless of rank (the fp32 island `ElementArrangement`).
    pub row_blocked: bool,
    /// Per-`layout`-dim device axis (torch-spyre `arg.device_size`) — [`DeviceAxis::Swept`] means
    /// "physical extent == this op's own iteration extent for that dim" (see [`TensorArg`]'s
    /// `device_extent`). Every address reader reads [`Self::declared_extents`]; only the walk tells
    /// a window ([`Self::window_extents`]) from a pitch ([`crate::wire::BackGap`]).
    pub device_extent: &'a [DeviceAxis],
    /// How the view presents the tensor's own frame ([`ViewFrame`]).
    pub frame: ViewFrame,
    /// The order dxp reads the dims in, innermost first, when it is not `layout`'s (see
    /// [`TensorArg`]'s `device_order`) — a proven permutation of `layout` ([`DeviceOrder`]).
    pub device_order: Option<DeviceOrderView<'a>>,
    /// The blocks the view states it is ([`TensorArg::with_blocks`]).
    pub blocks: Option<crate::wire::Blocks>,
}

impl ArgView<'_> {
    /// The physical extent every ADDRESS reader folds over, per `layout` dim — a window's and a
    /// pitch's alike ([`DeviceAxis::declared`]); `None` where the axis is swept whole.
    pub fn declared_extents(&self) -> Vec<Option<usize>> {
        self.device_extent
            .iter()
            .map(|a| a.declared().map(|p| p as usize))
            .collect()
    }

    /// The extent the walk's `maxDimSizes_` reads, per `layout` dim — a WINDOW's only. A pitch
    /// never reaches it: there it would be a size cap, not a stride; its stride is the back gap.
    pub fn window_extents(&self) -> Vec<Option<usize>> {
        self.device_extent
            .iter()
            .map(|a| match *a {
                DeviceAxis::Window(p) => Some(p as usize),
                DeviceAxis::Swept | DeviceAxis::Pitch(_) => None,
            })
            .collect()
    }

    /// The dims this view states a pitch on — what the residency half of the back-gap law reads
    /// ([`Allocation::carries_pitch_on`]).
    pub fn pitched_dims(&self) -> Vec<&'static str> {
        self.layout
            .iter()
            .zip(self.device_extent)
            .filter(|(_, a)| matches!(a, DeviceAxis::Pitch(_)))
            .map(|(&d, _)| d)
            .collect()
    }

    /// The order dxp reads this view's dims in, innermost first: the stated order, else `layout`.
    pub fn device_dims_order(&self) -> &[&'static str] {
        self.device_order.map_or(self.layout, |o| o.dims)
    }

    /// The broadcast-axis / device-order law: an input axis the source's frame lacks is a
    /// zero-stride fact, never a `RedNonStick` marker under an order that re-derives the frame (dxp
    /// derives every stride from `layoutDimOrder_`, `dsc/dsc2.cpp:2971-2979`).
    ///
    /// * No stated order (the marker over the source's own frame: rmsnorm gamma, reduced-dim row,
    ///   softcap cap, fused-epilogue operand): passes.
    /// * The layout read innermost-first — its row dims reversed, the stick last — at any rank:
    ///   passes. The law states the reading, not a rank. The spray's swap
    ///   (`SprayOrder::device_layout`) reads it at rank 3, and #1439 card-proved it at rank 4
    ///   (granite-3.1-8b 142/142 and gemma-4-12b 131/131 byte-identical to the per-slot copies'
    ///   answers).
    /// * An order that moves the stick dim: refuses (at gemma-4 rung 29 a phantom `x` under
    ///   `["y","out","x","mb"]` read V at `g·W² + b·W`).
    /// * Any other row permutation: unproven, refuses until it has a card proof.
    ///
    /// A broadcast in a refused form is stated as explicit strides
    /// ([`crate::ir::bridge::tiled_op_sdsc_op::StickRuns`]).
    pub fn broadcast_order_law(&self) -> Result<(), SuperDscError> {
        if let Some(order) = self
            .device_order
            .filter(|_| self.is_input && self.scale.contains(&Scale::RedNonStick))
        {
            // The layout read innermost-first: the stick last in the layout and in the order (the
            // order's own `StickPlace`), the row dims reversed under it — the one card-proven form
            // at every rank.
            let rank = self.layout.len();
            let innermost_first = self.stick_idx == rank - 1
                && order.stick() == StickPlace::Last
                && self
                    .layout
                    .iter()
                    .take(rank - 1)
                    .rev()
                    .eq(order.dims().iter().take(rank - 1));
            if !innermost_first {
                return Err(SuperDscError(format!(
                    "operand '{}': an input axis the source's own frame lacks (scale \
                     RedNonStick) stated under device order {:?} over layout {:?} — the ONE \
                     proven stated order for a marked input is the layout read innermost-first \
                     (its row dims reversed, the stick last: card-proven at ranks 3 and \
                     4). A stick-moving order re-derives the source's frame and walks \
                     the marked axis at its dense stride (MEASURED at gemma-4 rung 29: \
                     g·W² + b·W, every row, every head); any other row-dim permutation is \
                     unproven and refuses until it arrives with its own card proof. State the \
                     broadcast as explicit strides (StickRuns) instead.",
                    self.name,
                    self.device_dims_order(),
                    self.layout
                )));
            }
        }
        Ok(())
    }
}

impl AnyTensorArg {
    /// The arg's device-buffer NAME (rank-erased read) — the key the layout's LX-residency
    /// consult looks the tensor up by.
    pub fn arg_name(&self) -> &str {
        match self {
            AnyTensorArg::R1(t) => &t.name,
            AnyTensorArg::R2(t) => &t.name,
            AnyTensorArg::R3(t) => &t.name,
            AnyTensorArg::R4(t) => &t.name,
        }
    }

    /// Rank-erased [`TensorArg::with_row_blocked`] setter.
    pub fn set_row_blocked(&mut self, rb: bool) {
        match self {
            AnyTensorArg::R1(t) => t.row_blocked = rb,
            AnyTensorArg::R2(t) => t.row_blocked = rb,
            AnyTensorArg::R3(t) => t.row_blocked = rb,
            AnyTensorArg::R4(t) => t.row_blocked = rb,
        }
    }

    /// Set the dtype on the wrapped arg (rank-erased) — the typed way for a matmul builder to declare
    /// its fp8/int8 operands after construction, without a per-rank `with_df`. Mirrors [`TensorArg::with_df`]:
    /// the same one writer of `df`, the same refusal by name on a stick-pitched view.
    pub fn set_df(&mut self, df: Df) -> Result<(), SuperDscError> {
        match self {
            AnyTensorArg::R1(t) => t.state_df(df),
            AnyTensorArg::R2(t) => t.state_df(df),
            AnyTensorArg::R3(t) => t.state_df(df),
            AnyTensorArg::R4(t) => t.state_df(df),
        }
    }

    /// Set the residency on the wrapped arg (rank-erased). The one door for the layout-keyed LX
    /// consult ([`crate::emit`]'s `apply_lx_residency`): a tensor's residency is decided by its NAME
    /// in the [`crate::placement::BundleLayout`] — the same name-keyed authority that resolves its
    /// address — so an operand declared LX-resident there is flipped here rather than by every
    /// builder growing a residency parameter. Byte-identical for every HBM tensor.
    ///
    /// ⛔ AN LX RESIDENCY ON A PITCHED VIEW IS REFUSED BY NAME, and the view is left as it was —
    /// the residency half of the back-gap law, read from its one statement on [`Allocation`]
    /// ([`TensorArg::with_pitch`] reads the same statement from the other side).
    pub fn set_allocation(&mut self, allocation: Allocation) -> Result<(), SuperDscError> {
        {
            let view = self.view();
            allocation.carries_pitch_on(view.name, &view.pitched_dims())?;
        }
        match self {
            AnyTensorArg::R1(t) => t.allocation = allocation,
            AnyTensorArg::R2(t) => t.allocation = allocation,
            AnyTensorArg::R3(t) => t.allocation = allocation,
            AnyTensorArg::R4(t) => t.allocation = allocation,
        }
        Ok(())
    }

    /// Rank-erased device-buffer NAME setter — for cloning an EXISTING arg's whole shape (scale/
    /// device_dims/layout/stick/allocation/df) onto a DIFFERENT device buffer. The intended use is a
    /// fused epilogue's extra operand (mask/bias/residual): `bmm.ddl` declares `bias`/`resadd`
    /// with the SAME layout as `%outtensor` (not a fresh shape), so cloning the
    /// real OUTPUT arg and renaming it is the correct construction, not a shortcut around one.
    pub fn set_name(&mut self, name: String) {
        match self {
            AnyTensorArg::R1(t) => t.name = name,
            AnyTensorArg::R2(t) => t.name = name,
            AnyTensorArg::R3(t) => t.name = name,
            AnyTensorArg::R4(t) => t.name = name,
        }
    }

    /// Rank-erased SLICE offset setter (elements along the stick axis). Mirrors [`TensorArg::with_offset`]
    /// — pairs with [`Self::set_name`] to address a per-head/per-group slice of a cloned-shape operand.
    pub fn set_offset_elems(&mut self, offset_elems: u32) {
        match self {
            AnyTensorArg::R1(t) => t.offset_elems = offset_elems,
            AnyTensorArg::R2(t) => t.offset_elems = offset_elems,
            AnyTensorArg::R3(t) => t.offset_elems = offset_elems,
            AnyTensorArg::R4(t) => t.offset_elems = offset_elems,
        }
    }

    /// Rank-erased [`TensorArg::with_device_extent`] — declares one `layout` dim a WINDOW of a
    /// larger allocation on an arg a builder already assembled. For the windowed dense matmul
    /// (`assemble_matmul_windowed`), whose kernel is a K/N-tiled slice of the caller's own weight
    /// buffer: the swept `in` extent is the tile's k while the allocation's is the tensor's. The
    /// same refusals as [`TensorArg::with_device_extent`], by name: a dim not in the layout, an
    /// axis that already states a pitch.
    pub fn set_device_extent(
        &mut self,
        dim: &'static str,
        phys_extent: u32,
    ) -> Result<(), SuperDscError> {
        match self {
            AnyTensorArg::R1(t) => t.state_window(dim, phys_extent),
            AnyTensorArg::R2(t) => t.state_window(dim, phys_extent),
            AnyTensorArg::R3(t) => t.state_window(dim, phys_extent),
            AnyTensorArg::R4(t) => t.state_window(dim, phys_extent),
        }
    }

    /// Rank-erased [`TensorArg::with_pitch`] — a door that assembled its args through a
    /// rank-generic builder (the convert band, the row-sliced contraction) states a pitch here,
    /// over the same one slot. The same law and the same refusals, by name.
    pub fn set_pitch<A: WalkAxis>(
        &mut self,
        plan: &WorkPlan,
        declared: u32,
    ) -> Result<(), SuperDscError> {
        match self {
            AnyTensorArg::R1(t) => t.state_pitch::<A>(plan, declared),
            AnyTensorArg::R2(t) => t.state_pitch::<A>(plan, declared),
            AnyTensorArg::R3(t) => t.state_pitch::<A>(plan, declared),
            AnyTensorArg::R4(t) => t.state_pitch::<A>(plan, declared),
        }
    }

    /// Rank-erased ROLE setter. The epilogue's extra operand is tagged [`Role::Output`] to match
    /// `bmm.ddl`'s own convention (bias/resadd share the OUTPUT dsType/layout bucket, not
    /// INPUT) — confirmed against the golden `sdsc_bmm_lxopt.json` fixture, whose bias arg carries
    /// `dsType_: "OUTPUT"`.
    pub fn set_role(&mut self, role: Role) {
        match self {
            AnyTensorArg::R1(t) => t.role = role,
            AnyTensorArg::R2(t) => t.role = role,
            AnyTensorArg::R3(t) => t.role = role,
            AnyTensorArg::R4(t) => t.role = role,
        }
    }

    /// Rank-erased is_input setter — the epilogue's extra operand is READ, never written, by the
    /// matmul's own compute (only the fused epilogue's SECOND `computeOp_` entry touches it), so it
    /// must clear the `is_input=false` a cloned OUTPUT arg carries or the collision guard in
    /// `emit_sdsc` (which only checks non-input OUTPUT-role args) would wrongly compare its address
    /// against the real output's.
    pub fn set_is_input(&mut self, is_input: bool) {
        match self {
            AnyTensorArg::R1(t) => t.is_input = is_input,
            AnyTensorArg::R2(t) => t.is_input = is_input,
            AnyTensorArg::R3(t) => t.is_input = is_input,
            AnyTensorArg::R4(t) => t.is_input = is_input,
        }
    }

    /// Rank-erased "mark ONE named dim broadcast/reduced" setter — finds `dim` in this arg's OWN
    /// `layout` (never a positional guess: `layout` and `scale` are the SAME `D`-length arrays by
    /// construction, so the position `layout` answers is the ONLY correct index into `scale`) and
    /// overwrites `scale[idx]`. This is what lets a fused epilogue's operand express the SAME
    /// broadcast semantics [`EwOperand::scale`] already gives a STANDALONE pointwise op's operand
    /// (`mb_broadcast` → `RedNonStick`, `out_broadcast` → `RedStick`) while still being a CLONE of the
    /// matmul's own output arg (same `device_dims`/`layout`/stick — proven `sdsc_bmm_lxopt.json`
    /// confirms a matmul's own output layout is `["mb","out","y"]`, the SAME names/order
    /// `pointwise_broadcast_opspec_df`'s rank-3 operand uses, so the SAME dim name means the SAME
    /// axis in both places).
    ///
    /// PANICS if `dim` is not in this arg's layout. An earlier version of this method silently
    /// no-op'd here — reasoning "every current call site names a dim the golden confirms is
    /// present" — and that confidence was WRONG in practice: the pmask fusion's first landing named
    /// only `"mb"` and forgot `"y"` (the GQA-group batch axis a batched score matmul ALSO needs
    /// broadcast, since pmask is head-independent within a group too), and the silent no-op meant
    /// the emitter built a plausible-looking, wrong SDSC JSON with zero signal — garbled generation
    /// on the card was the FIRST anyone noticed. A caller asking to broadcast a dim this arg does
    /// not have is a real bug, and it must fail here, in `cargo build`/local bake, not on hardware.
    pub fn set_scale_for_dim(&mut self, dim: &str, scale: Scale) {
        match self {
            AnyTensorArg::R1(t) => {
                let i = t.layout.iter().position(|&d| d == dim).unwrap_or_else(|| {
                    panic!(
                        "set_scale_for_dim: '{dim}' not in layout {:?} (arg '{}')",
                        t.layout, t.name
                    )
                });
                t.scale[i] = scale;
            }
            AnyTensorArg::R2(t) => {
                let i = t.layout.iter().position(|&d| d == dim).unwrap_or_else(|| {
                    panic!(
                        "set_scale_for_dim: '{dim}' not in layout {:?} (arg '{}')",
                        t.layout, t.name
                    )
                });
                t.scale[i] = scale;
            }
            AnyTensorArg::R3(t) => {
                let i = t.layout.iter().position(|&d| d == dim).unwrap_or_else(|| {
                    panic!(
                        "set_scale_for_dim: '{dim}' not in layout {:?} (arg '{}')",
                        t.layout, t.name
                    )
                });
                t.scale[i] = scale;
            }
            AnyTensorArg::R4(t) => {
                let i = t.layout.iter().position(|&d| d == dim).unwrap_or_else(|| {
                    panic!(
                        "set_scale_for_dim: '{dim}' not in layout {:?} (arg '{}')",
                        t.layout, t.name
                    )
                });
                t.scale[i] = scale;
            }
        }
    }

    pub fn view(&self) -> ArgView<'_> {
        match self {
            AnyTensorArg::R1(t) => ArgView {
                is_input: t.is_input,
                name: &t.name,
                role: t.role,
                scale: &t.scale,
                device_dims: &t.device_dims,
                layout: &t.layout,
                stick: t.stick,
                stick_idx: t.stick_idx,
                allocation: t.allocation,
                offset_elems: t.offset_elems,
                df: t.df,
                row_blocked: t.row_blocked,
                device_extent: &t.device_extent,
                frame: t.frame,
                device_order: t.device_order.as_ref().map(DeviceOrder::view),
                blocks: t.blocks,
            },
            AnyTensorArg::R2(t) => ArgView {
                is_input: t.is_input,
                name: &t.name,
                role: t.role,
                scale: &t.scale,
                device_dims: &t.device_dims,
                layout: &t.layout,
                stick: t.stick,
                stick_idx: t.stick_idx,
                allocation: t.allocation,
                offset_elems: t.offset_elems,
                df: t.df,
                row_blocked: t.row_blocked,
                device_extent: &t.device_extent,
                frame: t.frame,
                device_order: t.device_order.as_ref().map(DeviceOrder::view),
                blocks: t.blocks,
            },
            AnyTensorArg::R3(t) => ArgView {
                is_input: t.is_input,
                name: &t.name,
                role: t.role,
                scale: &t.scale,
                device_dims: &t.device_dims,
                layout: &t.layout,
                stick: t.stick,
                stick_idx: t.stick_idx,
                allocation: t.allocation,
                offset_elems: t.offset_elems,
                df: t.df,
                row_blocked: t.row_blocked,
                device_extent: &t.device_extent,
                frame: t.frame,
                device_order: t.device_order.as_ref().map(DeviceOrder::view),
                blocks: t.blocks,
            },
            AnyTensorArg::R4(t) => ArgView {
                is_input: t.is_input,
                name: &t.name,
                role: t.role,
                scale: &t.scale,
                device_dims: &t.device_dims,
                layout: &t.layout,
                stick: t.stick,
                stick_idx: t.stick_idx,
                allocation: t.allocation,
                offset_elems: t.offset_elems,
                df: t.df,
                row_blocked: t.row_blocked,
                device_extent: &t.device_extent,
                frame: t.frame,
                device_order: t.device_order.as_ref().map(DeviceOrder::view),
                blocks: t.blocks,
            },
        }
    }
}

// ───────────────────────────────────────────────────────────────────────────
// OpInfo — op-specific aux (only the sfp constant-table request today).
// ───────────────────────────────────────────────────────────────────────────

/// ⭐ DLFloat16's LARGEST FINITE VALUE — torch-spyre's `DLFLOAT16_MAX`
/// (`torch_spyre/_inductor/constants.py:197`, `(1 + 510/512)·2³²`): the bound `lower_clamp` gives the
/// side of a one-sided clamp the program does not state (`lowering.py:1537-1546`, "DLFloat16, whose
/// infinity encoding is finite"). [`sen169_bits`](crate::emit::sen169_bits) saturates it to that
/// encoder's largest finite word, which exceeds every fp16 value just as this one does.
pub const DLFLOAT16_MAX: f32 = (1.0 + 510.0 / 512.0) * 4_294_967_296.0;

/// ⭐ A `clip`'s TWO NAMED EXTERNAL CONSTANTS — `clipMin` and `clipMax`, as SEN169 words. The clip body
/// is `FMAX(x, clipMin)` in PE (`unary_pipeline.ddl:370-377`) then `FMIN(·, clipMax)` on the SFP
/// (`:472-479`), its bounds read by `ddl.get_external_constant` out of `constantInfo_`. torch-spyre
/// states them per op (`PointwiseOp("clip", [x], {"constants": {"clipMin", "clipMax"}})`,
/// `spyre_kernel.py:236-244`), so they are each op's own data: [`OpInfo::Clip`] carries them, and
/// [`crate::emit::assemble_clip`] is the one door a `clip` descriptor is built by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipBounds {
    min: u16,
    max: u16,
}

impl ClipBounds {
    /// `spyre.clamp(x, min, max)` — both bounds stated (torch-spyre's fp8 quantize,
    /// `decompositions.py:3938-3941`).
    pub fn new(min: f32, max: f32) -> ClipBounds {
        ClipBounds {
            min: crate::emit::sen169_bits(min),
            max: crate::emit::sen169_bits(max),
        }
    }

    /// `clamp_min(x, min)` — `lower_clamp(x, min=min, max=None)`: the upper bound is
    /// [`DLFLOAT16_MAX`].
    pub fn at_least(min: f32) -> ClipBounds {
        ClipBounds::new(min, DLFLOAT16_MAX)
    }

    /// `clamp_max(x, max)` — `lower_clamp(x, min=None, max=max)`: the lower bound is
    /// `−`[`DLFLOAT16_MAX`].
    pub fn at_most(max: f32) -> ClipBounds {
        ClipBounds::new(-DLFLOAT16_MAX, max)
    }

    /// The descriptor's two constants, in the DDL's order.
    pub fn named_words(self) -> [(&'static str, u16); 2] {
        [("clipMin", self.min), ("clipMax", self.max)]
    }
}

/// Op-specific aux, serialized into `constantInfo_` ONLY when non-empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OpInfo {
    /// No aux — `constantInfo_` = `{}`.
    #[default]
    None,
    /// Emit the SFP polynomial constant table (transcendental sfp ops).
    SfpConstTable,
    /// Emit the `scaling_factor` external constant (= 1/N, fp16, replicated into
    /// the u32 word) that the `sum`/`mean`/`max` reduce template
    /// (`summeanmaxexx2.ddl`) requires — else DtException "Missing external constant
    /// in DSC: scaling_factor" (ddl_conversion.cpp:718). `mean` → 1/N; `sum`/`max`
    /// → 1.0. The value is the PACKED fp16 bits (`bits<<16 | bits`).
    ReduceScaling(u32),
    /// Same `scaling_factor` external constant, but for an **fp32** reduce (the
    /// mq>1 rmsnorm mean(x²)). The const's `dataFormat_` MUST match the op's
    /// data_format (torch-spyre `encode_constant(value, data_format)`,
    /// compute_ops.py:127) — a SEN169_FP16 const feeding an fp32 op makes it a
    /// MIXED [fp16,fp32] op → DD2 "Unsupported result precision conversion".
    /// The value is the raw IEEE_FP32 bits (`f32::to_bits`).
    ReduceScalingFp32(u32),
    /// The TWO named external constants the `exx2` reduce requires (same writer contract as
    /// [`OpInfo::ReduceScaling`], one entry per name — the ddl reaches them via
    /// `get_external_constant`):
    ///
    /// * `exx2scale` = 1/N — the reduce's own divisor, the twin of `mean`'s `scaling_factor`
    ///   (`sum_max_exx2_fwd.cpp:246` reads it as `& 0xFFFF` → `@outDivisor@`, the SFP register the
    ///   `E[x²]` outputs are multiplied by). The value is the single SEN169 word
    ///   (`sen169_bits(1/cols) as u32`).
    /// * `useZeroMean` = 0 — the RAW integer, NOT a sen169-encoded value: ddcv1.cpp:2072
    ///   compares the data word `== 1` to rewrite the opFuncName to `exx2_zeromean`, a name
    ///   the runtime's smc table cannot resolve (`libMapping.at()` throw — see
    ///   [`OpFunc::Exx2`]'s doc for the card-measured failure). 0 is the vendor's own
    ///   production spelling (decompositions.py:1038 passes `False`).
    Exx2Scale(u32),
    /// A `clip`'s two bounds ([`ClipBounds`]), its `clipMin`/`clipMax` external constants.
    Clip(ClipBounds),
    /// A `keepbyindex`'s `maskval` external constant (`topk.ddl:60`): the SEN169 word written to
    /// every element the indices do not name.
    MaskValue(u16),
    /// A SECOND `computeOp_` entry chained onto this (matmul) op's own PE/SFP-resident output,
    /// mirroring IBM's own golden fixture (`sdsc_bmm_lxopt.json`'s `MatMul_122`: `batchmatmul` +
    /// `biasadd`, the second reading AND writing the first's own output labeled-ds in place).
    /// `arg_idx` names the extra operand ALREADY inserted into
    /// `OpSpec.args` (its own shape/layout cloned from the real output's, per `bmm.ddl`'s
    /// bias/resadd declaring the SAME layout as `%outtensor` — this is not a fresh addressing
    /// derivation, it reuses the output's own proven placement with a different device name). The
    /// epilogue reads `[this op's own output, args[arg_idx]]` and writes back to the SAME output —
    /// no new HBM round trip, matching the DDL's one-`lxsu`-store-at-the-end structure.
    FusedEpilogue {
        arg_idx: usize,
        op_func: EpilogueOpFunc,
    },
}

/// What the fused epilogue needs from its caller. The aux operand's shape/layout is NOT here: it is
/// cloned from the real output's proven placement (`bmm.ddl` declares `bias`/`resadd` with
/// the SAME layout as `%outtensor`), so the caller contributes a name, an offset, and a broadcast
/// pattern — never a fresh addressing derivation.
pub struct EpilogueSpec<'a> {
    pub operand_name: String,
    pub offset_elems: u32,
    pub op_func: EpilogueOpFunc,
    pub broadcast_dims: &'a [(&'a str, Scale)],
    pub broadcast_batch: bool,
}

/// ⭐⭐⭐ ONE EPILOGUE, AS A TYPE — not a `Vec` of stages. Every shipped fusion chains exactly one
/// `stridedadd` onto its matmul (`bmm.ddl`'s `stradd_op`); the never-built second register
/// (`stradd2_op`) has no constructor here. Equally, there is no empty form — an op with no epilogue
/// does not call [`OpSpec::attach_fused_epilogue`] at all, so "attached an epilogue with zero
/// stages" is not a state the emitter can reach.
pub struct EpilogueSpecs<'a> {
    pub one: EpilogueSpec<'a>,
}

/// The DDL `opFuncName` a fused epilogue selects — SEALED to the menu `bmm.ddl` actually exposes
/// (verified against IBM's golden `sdsc_bmm_lxopt.json` + the DDL source), never a hand-typed
/// string. A wrong opFuncName string is a runtime `DtException Unrecognized opFunc`, not a
/// build error — this enum is what turns "which DDL aux op fires" back into a closed,
/// compile-time-checked set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpilogueOpFunc {
    /// `bmm.ddl`'s `stridedadd`: `sfp_output_lrf += operand` in place, SFP-resident, one PE/SFP-LRF
    /// register — the shape a full-tensor (never broadcast) second operand needs, per the DDL's own
    /// `bias`/`resadd` declaring the SAME layout as `%outtensor`.
    StridedAdd,
}

impl EpilogueOpFunc {
    /// The epilogue op function after this one in declaration order. Exhaustive, so a variant
    /// cannot be added without its place in [`Self::ALL`].
    const fn next(self) -> Option<EpilogueOpFunc> {
        match self {
            EpilogueOpFunc::StridedAdd => None,
        }
    }

    /// Every epilogue op function, in declaration order.
    pub const ALL: [EpilogueOpFunc; 1] = {
        let all = [EpilogueOpFunc::StridedAdd];
        assert!(
            all[0].next().is_none(),
            "every epilogue op function is listed"
        );
        all
    };

    pub fn name(self) -> &'static str {
        match self {
            EpilogueOpFunc::StridedAdd => "stridedadd",
        }
    }
}

// ───────────────────────────────────────────────────────────────────────────
// Indirect (gathered) HBM access.
// ───────────────────────────────────────────────────────────────────────────

/// A GATHERED HBM read: operand [`Self::value`] is addressed through the int32 indices held in
/// operand [`Self::index`], one entry per index.
///
/// ## Why this is ONE struct and not two operand flags
/// dxp requires the two allocate nodes to CROSS-LINK — each names the other in
/// `relatedIndirectAccessAlloc_` — and the compute op to name the index side in
/// `indirectAccessIndexLabeledDs`. Three fields that must agree. Declared per-operand, a
/// half-set pair is representable and lowers to a `map::at` with no message; declared once
/// here, it is not.
///
/// ## The vendor shape this reproduces
/// `dxp/test/test_gather_1core/sdsc_1.json`, the fixture that BAKES:
/// ```text
/// allocate-Tensor1_hbm  indirectAllocType_ index_tensor  indexTensorType_ index
///                       relatedIndirectAccessAlloc_ allocate-Tensor2_hbm
/// allocate-Tensor2_hbm  indirectAllocType_ value_tensor  isStartAddrSymbolic_ 1
///                       relatedIndirectAccessAlloc_ allocate-Tensor1_hbm
///                       maxDimSizes_ [1, -1, -1]
/// computeOp_[0]         indirectAccessIndexLabeledDs ["Tensor1-idx1"]
/// ```
/// The whole address computation is affine — `ConvertData_gather_idx` does
/// `addr = idx * skip_addr + base_addr`, with `skip_addr` documented *"in sticks: amt to skip
/// per idx"*. Nothing in it means "page": an index step advances by whatever the declaration
/// says, so the ENTRY is ours to choose.
///
/// ⛔ `skip_addr` is NOT free. It is derived from the value tensor's own per-dim capacities
/// (`getBufferCapacityForNodePerDim`), where an unbounded dim contributes its datastage extent
/// and the pinned dim is clamped to the page. So it equals the ENTRY'S OWN SIZE, which makes
/// the gathered entries' HBM spacing a CONSTRAINT, not a parameter: they must be packed
/// exactly `entry_size` apart. A declaration that disagrees with the real spacing produces
/// wrong addresses that BAKE CLEAN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectAccess {
    /// Operand position holding the indices (int32). Becomes the `index_tensor` node.
    pub index: usize,
    /// Operand position read THROUGH those indices. Becomes the `value_tensor` node.
    pub value: usize,
    /// The axis of `value` carrying the PAGE granularity, and how many of its positions one entry
    /// covers. The emitter pins `maxDimSizes_` along it, which is what declares it paged:
    /// `getPageSize` (`dsc2.cpp:4493-4526`) erases every negative entry, so the surviving pinned dims
    /// ARE the paged dims.
    pub entry_dim: KernelAxis,
    /// HOW MANY positions along [`Self::entry_dim`] one index entry selects — the PAGE.
    pub page: PageExtent,
    /// ⭐⭐⭐ THE SECOND PAGED AXIS, PINNED TO 1 — one index entry PER POSITION along it.
    ///
    /// This is what makes a gather cover a whole batch in ONE launch: with only the page axis pinned,
    /// an entry names a page but not a ROW, so each launch still serves one row and the launch count
    /// keeps its batch factor. Pinning the batch axis as well puts both factors inside the index.
    ///
    /// `None` = pages only, which is a legal and smaller win (the vendor's own `test_gather_1core`
    /// pins one dim), so it is not a defect — but it is not batch-invariant either, and the two must
    /// not be confused.
    ///
    /// ⛔ NOT A "REQUEST" AXIS. This emitter is handed a batch of rows and executes it; a row is a
    /// row, and `mb` is where they live. Nothing about a serving request is visible or needed here.
    pub per_position: Option<KernelAxis>,
}

impl IndirectAccess {
    /// The paged dims with their pins, in the order the VALUE's layout has them — which is exactly the
    /// order the index tensor's own layout must be in (both vendor fixtures, see
    /// `zz_the_index_tensors_shape_is_the_paged_dims.rs`).
    ///
    /// Returned as `(dim name, pin)` so the emitter and the index-operand builder read ONE list rather
    /// than each re-deriving which dims are paged from two fields.
    pub fn pins(&self) -> Vec<(&'static str, PageExtent)> {
        let mut v = vec![(self.entry_dim.dim(), self.page)];
        if let Some(pp) = self.per_position {
            v.push((pp.dim(), PageExtent::single_position()));
        }
        v.sort_by_key(|(d, _)| KernelAxis::layout_rank(d));
        v
    }
}

/// ⭐⭐⭐ THE PAGE, IN POSITIONS OF THE PAGED AXIS — how much of `entry_dim` ONE index entry covers.
///
/// dxp clamps the paged axis's capacity to this and multiplies by the other axes' full per-core
/// extents, so `skip_addr = page × (the rest)`. That makes this the ONE knob that sets the address
/// stride, and the reason it is a type rather than a `u32`: the two useful values differ by 64× and
/// both bake.
///
/// ## Measured, not assumed
/// At the score leg's geometry (`in=64, out=256`), `zz_the_gathered_kv_operands_page_geometry.rs`
/// records:
/// ```text
/// Slot pinned 1   -> skip_addr = 64      (one entry per KV column)
/// Slot pinned 64  -> skip_addr = 4096    (one entry per POOL BLOCK)
/// ```
/// Both divide the pool's 4096-element block, so both can name a block base — but only the second
/// makes an entry a plain BLOCK NUMBER. With the first, the entry is `64·block + column` and the index
/// needs 64 entries per block, so a host that stages block numbers would address 64× short.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageExtent(u32);

impl PageExtent {
    /// ⭐ ONE STICK of positions — for a Slot-paged KV read, one 64-slot Kᵗ block, i.e. exactly one
    /// pool block. This is the door that makes an index entry a plain block number.
    ///
    /// Spelled from the format rather than from `sdsc_abstract::POOL_STICK` (which is this same
    /// expression) because that module is layered ABOVE this one.
    pub const fn of_one_stick() -> Self {
        PageExtent(<Fp16 as DataFormat>::ELEMS_PER_STICK)
    }

    /// ONE POSITION — the vendor gather fixture's `[1, -1, -1]`. An entry is then a single position
    /// along the axis, not a block.
    pub const fn single_position() -> Self {
        PageExtent(1)
    }

    /// ⭐ AN EXPLICIT NUMBER OF POSITIONS — the gather-copy op's page, which is `cols / POOL_STICK` sub-rows
    /// of a block ([`crate::sdsc_abstract::GatherScratch::entry_page`]). Neither of the two named doors above
    /// fits: the entry is neither one position nor one fp16 stick of them, it is one POOL BLOCK expressed in
    /// the one-stick sub-rows a row-major destination forces. Kept a separate constructor so the two
    /// geometry-named doors keep meaning exactly what they say.
    pub const fn of_positions(n: u32) -> Self {
        PageExtent(n)
    }

    /// The pin, as `maxDimSizes_` carries it.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// ⭐⭐⭐⭐⭐ HOW MANY INDEX ENTRIES A DIM OF `positions` NEEDS UNDER THIS PIN — **THE ONLY DIVISION
    /// IN THE GATHER**, because dxp performs exactly this one and nothing else decides the entry count.
    ///
    /// `createIdx2AddrSdsc` (`dbo/src/Transforms/sdsc_bundle/GatherIndexConversion.cpp`) builds the
    /// index→address conversion as a SINGLE-CORE SDSC whose `N_` is the gather op's `N_` **divided by
    /// the value tensor's page size per dim** (`AllocateNode::getPageSize`, `dsc/dsc2.cpp:4493` — the
    /// surviving non-negative `maxDimSizes_` entries), then rounded up to the index's stick:
    /// ```text
    /// for ([dim, size] : indexAlloc->getPageSize())  dsc.N_[dim] /= size;  // then ceil to stickSize
    /// dsc.dataStageParam_[0].ss_ = dsc.N_;                                // ONE core
    /// ```
    /// MEASURED on the pod with `DBO_DEBUG=1`: the shipped `mb = 2048`, page `64` gather yields
    /// `idx2addr_lds1_sdsc_0` with `N_ mb_ = 32`, and `allocateAndModifyGather`
    /// (`dbo/src/Utils/sdsc_bundle/GatherBuffers.cpp`) allocates its converted-address output at
    /// `getBufferCapacityForNode(indexAlloc)` = 32 entries = **128 bytes**, reading its input as ONE
    /// CONTIGUOUS RUN starting at the MINIMUM of the index's per-core start addresses and writing one
    /// contiguous run out. It then shifts every per-core index address by that single constant,
    /// PRESERVING their spread.
    ///
    /// ⛔⛔⛔ SO THE INDEX'S DECLARED EXTENT IS NOT THE OP'S `mb`, AND DECLARING IT SO IS A WILD DMA.
    /// The index operand used to take the op's own `mb` extent (2048) and the op's own 32-way `mb`
    /// split, which put core `c`'s index start `64` ENTRIES (256 B) along — so cores 1..31 addressed
    /// bytes 256..7936 of a 128-byte buffer that nothing ever wrote, and the card read raw index
    /// bytes (or uninitialised HBM) as ABSOLUTE stick addresses. Entry `0` — the table's pad — becomes
    /// address `0` that way, which is a PCIe bus-master abort, not a wrong answer.
    ///
    /// ⛔ AND THE ENTRY EACH CORE PICKS IS NOT AFFECTED BY THIS AT ALL, which is why the bug was
    /// invisible: the DataflowIR shows core `c` indexing its IBR at word `c`
    /// (`get_logical_memory_view %ibr, %c<c>`) **byte-identically before and after** — dxp derives that
    /// from the op's own work-slice along the gather dim, not from the index allocation. The per-core
    /// start address only decides which 32 words get loaded into the IBR in the first place.
    ///
    /// `None` when the pin is zero or does not divide, because a partial entry is an address.
    pub const fn entries_in(self, positions: u32) -> Option<u32> {
        if self.0 == 0 || !positions.is_multiple_of(self.0) {
            None
        } else {
            Some(positions / self.0)
        }
    }
}

/// ⭐⭐⭐⭐⭐ WHERE A GATHER OP'S INDEX OPERAND STARTS INSIDE THE INDEX TENSOR — **IN WHOLE INDEX
/// STICKS**, because that is the unit dxp loads it in.
///
/// ⛔ A STICK COUNT AND NOT AN ENTRY COUNT, AND THAT IS THE WHOLE TYPE. The index tensor reaches the
/// L3LU IBR as ONE transfer "in the granularity of one stick"
/// (`L3DlOpsScheduler::fillTransferMulticastInfo`), so a base that is not a stick multiple hands the
/// op 32 words straddling two different runs of entries — every core then converts the right index
/// arithmetic over the wrong half of the table, with a clean bake. Spelled as sticks, that is not
/// expressible; spelled as entries, `first_entry + 1` compiles.
///
/// `ZERO` is the whole-tensor case every non-split gather takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct EntryBase(u32);

impl EntryBase {
    /// The index tensor's own start — every gather whose index is not cut into runs.
    pub const ZERO: EntryBase = EntryBase(0);

    /// `sticks` whole index sticks in.
    pub const fn of_sticks(sticks: u32) -> EntryBase {
        EntryBase(sticks * <SenUint32 as DataFormat>::ELEMS_PER_STICK)
    }

    /// ⭐ THE FIRST STICK OF ONE ROW OF A STICK-SCATTERED `[rows, …]` TENSOR — the scatter
    /// law's own spelling of "row `r`'s index starts here", and the ONLY spelling a per-row
    /// index base may take.
    ///
    /// ⛔ A `[rows, cols]` DEVICE TENSOR IS STICK-SCATTERED: element `(r, c)` lands at stick
    /// `(c/EPS)·rows + r`, so row `r`'s first stick is flat stick `r` and its LATER sticks sit
    /// at `b·rows + r`, interleaved with every other row's — a multi-stick row is NEVER
    /// contiguous on the device. A base spelled as a WORD offset of a row-major layout
    /// (`64·r` for a 64-word row) compiles at `rows == 1`, where the two spellings coincide,
    /// and at every wider width reads ANOTHER ROW's lanes with a clean bake — the exact
    /// W=1-hidden defect this constructor removes. It takes the ROW and the tensor's own row
    /// count and nothing else, so a word count or a row-major stride cannot be expressed as
    /// one: `row` must name a real row of a `rows`-row tensor, and the scatter law answers
    /// the stick.
    pub const fn of_scattered_row(row: u32, rows: u32) -> EntryBase {
        assert!(
            rows > 0,
            "of_scattered_row: a 0-row tensor has no row to name"
        );
        assert!(
            row < rows,
            "of_scattered_row: the row is past the tensor's own row count — the scatter law \
             names only real rows"
        );
        EntryBase::of_sticks(row)
    }

    /// A base stated directly in ENTRIES — the program's own anchor for a gather whose run starts
    /// past its index buffer's first word (an unrolled sweep's trip `b` states `b · BLOCK_N`).
    ///
    /// ⛔ THE BASE MUST BE STICK-ALIGNED, and this constructor IS the check: the IBR is loaded one
    /// `SenUint32` stick at a time, so a base straddling two sticks hands the core 32 words of the
    /// wrong run — the same clean-bake address `of_sticks`'s spelling removes for the cut. A whole
    /// number of BLOCKS over a whole number of entries is aligned; a program stating otherwise is
    /// refused here rather than emitted at a fractional stick. There is no other constructor from
    /// entries, so an unaligned base cannot be built.
    ///
    /// `>32-entry` CUT legs reach this through
    /// [`super::emit::EntryBase::of_entries`] (`first_entry + k · cap`, the leg stride), which is
    /// why the stride must itself be a whole stick.
    pub fn of_entries(entries: u32) -> Result<Self, String> {
        if !entries.is_multiple_of(<SenUint32 as DataFormat>::ELEMS_PER_STICK) {
            return Err(format!(
                "a gather run starts at entry {entries}, which is not a whole {}-entry \
                 `SenUint32` stick — the IBR is loaded one stick at a time, so the core would read \
                 words of two different runs with a clean bake",
                <SenUint32 as DataFormat>::ELEMS_PER_STICK,
            ));
        }
        Ok(EntryBase(entries))
    }

    /// `entries` whole sticks further on — the CUT leg's stride add, checked with the same rule
    /// [`EntryBase::of_entries`] states: a stride that is not a whole stick (or a base that would
    /// overflow) refuses rather than emitting at a fractional stick.
    pub fn plus_entries(self, entries: u32) -> Result<Self, String> {
        EntryBase::of_entries(self.0.checked_add(entries).ok_or_else(|| {
            format!(
                "a gather run starting at entry {} plus a {}-entry stride overflows the entry count",
                self.0, entries
            )
        })?)
    }

    /// Refuse a base that is not a whole number of index sticks — see [`EntryBase::of_entries`].
    /// Kept only for callers holding a bare `u32` from outside the crate's own walks.
    pub fn assert_stick_aligned(self) -> Result<Self, String> {
        EntryBase::of_entries(self.0)
    }

    /// The base in ENTRIES — what the operand's `offset_elems` is, since an entry is one SENUINT32
    /// word and `resolve_seg_base` multiplies by the arg's own `wordLength`.
    pub const fn entries(self) -> u32 {
        self.0
    }

    /// The base in whole INDEX STICKS — the unit [`StickRun`] counts its span in, so a run's start
    /// and its length are stated in the SAME unit without an entry round-trip.
    pub const fn sticks(self) -> u32 {
        self.0 / <SenUint32 as DataFormat>::ELEMS_PER_STICK
    }
}

/// ⭐ THE ENTRIES ONE `index_select` OP GATHERS — minted ONLY by chunking a run at
/// [`Self::chunks`], one `SenUint32` stick of entries at a time, so `entries == 0` and
/// `entries > ENTRIES_PER_OP` are UNWRITABLE: every `GatherEntries` is 1..=32 by construction
/// (the vendor's ceiling on one gather op's index — one 128-B stick of entries,
/// `CopyDims::ENTRIES_PER_OP`, which `sdsc_abstract` defines AS this same
/// stick). The walk composes past the ceiling by chunking, never by refusing an entry count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GatherEntries(NonZeroU32);

impl GatherEntries {
    /// THE ONLY CONSTRUCTOR — the runs a total entry count chunks into at one index stick a run.
    /// Each run carries its own [`EntryBase`] (whole sticks by construction: every run starts a
    /// multiple of the stick in), so the chunk leg's base and its length are stated together and
    /// a partial or over-long run has no spelling.
    pub fn chunks(total: NonZeroU32) -> impl Iterator<Item = (EntryBase, GatherEntries)> {
        const CAP: NonZeroU32 = match NonZeroU32::new(<SenUint32 as DataFormat>::ELEMS_PER_STICK) {
            Some(c) => c,
            None => panic!("an index stick holds at least one entry"),
        };
        // `remaining` is a NonZeroU32 for every run the loop yields, so `remaining.min(CAP)` —
        // two non-zeros — is non-zero by type: an empty run has no spelling.
        let mut start = 0u32;
        std::iter::from_fn(move || {
            let remaining = NonZeroU32::new(total.get() - start)?;
            let n = remaining.min(CAP);
            let run = (EntryBase(start), GatherEntries(n));
            start += n.get();
            Some(run)
        })
    }

    /// The run's entry count — the ONE site the u32 reaches a device descriptor
    /// (`dim("mb", ..)`), nowhere else.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// ⭐ ONE GATHERED ENTRY'S PLANE, in whole fp16 sticks — `sticks · 64` elements by construction,
/// so a sub-stick or zero plane has no spelling. What `page_gather_of` reads off the tile
/// (`slab / stick`), typed at the one place the program's view is minted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PagePlane {
    sticks: NonZeroU32,
}

impl PagePlane {
    /// The plane's stick count, straight off the tile's own slab law — a `NonZeroU32` the
    /// gather's own fold minted (a whole number of sticks, or the tile was already refused,
    /// by name, at that fold), so this constructor cannot fail and no zero plane exists.
    pub fn of_sticks(sticks: NonZeroU32) -> Self {
        PagePlane { sticks }
    }

    /// The plane's element count — `sticks · <Fp16 as DataFormat>::ELEMS_PER_STICK`.
    pub const fn elems(self) -> u64 {
        self.sticks.get() as u64 * <Fp16 as DataFormat>::ELEMS_PER_STICK as u64
    }
}

/// ⭐ THE CONSUMER'S LANDING FRAME — the reshape's `to`, typed ONCE against the plane it
/// re-frames. `index_select` keeps the entry axis whole (the reference reshapes the gathered
/// `[entries, slab]` keeping dim 0), so the frame must tile each entry's plane into whole
/// blocks; the two ways it can not are the type's own two errors, and NOTHING downstream
/// re-checks them — the variants make the refused shapes unrepresentable.
///
/// `DF` is the landing's format: the table's frame is `LandingFrame<Fp16>`, minted by [`Self::of`];
/// a narrower page lands the same frame at its own format ([`Self::in_format`]).
#[derive(Clone, Copy, Debug)]
pub enum LandingFrame<DF: DataFormat = Fp16> {
    /// Rank ≥ 3 `[..., blocks, rows, w]`, `rows` above one — each entry is `blocks` stick-major
    /// `[rows, w]` blocks, landed one after another (`batch_blocks`: the only frame that registers
    /// them). A frame of one-row blocks is its rows' rank-2 frame.
    Blocks {
        /// The gather's TOTAL entry count — stored here (minted once, at [`LandingFrame::of`])
        /// so every reader reads it off the frame and no other count can be passed in.
        entries: NonZeroU32,
        /// Blocks ONE ENTRY lands.
        blocks: NonZeroU32,
        rows: NonZeroU32,
        w: StickExtent<DF>,
    },
    /// Rank-2 `[T, w]` with one entry or a one-stick width, or a rank ≥ 3 frame one stick wide
    /// whose blocks span several entries — the landing IS the frame's own bytes (a single stick
    /// column), no permute follows.
    Flat {
        entries: NonZeroU32,
        rows: NonZeroU32,
        w: StickExtent<DF>,
    },
    /// Rank-2 `[T, w]`, several entries, `w` wider than one stick — each entry lands as
    /// one-row blocks (row-major `[T, w]`) and ONE whole-stick `RowToStick` permute
    /// restickifies the landing into the frame's own column.
    Restickify {
        entries: NonZeroU32,
        /// The whole landing's rows — `T` of the row-major `[T, w]`.
        t_rows: NonZeroU32,
        /// ONE ENTRY'S one-row blocks — `t_rows / entries`, the division the rank-2 law
        /// guarantees exact (stored here so no reader re-derives it).
        rows: NonZeroU32,
        w: StickExtent<DF>,
    },
}

impl LandingFrame<Fp16> {
    /// ⭐ THE ONE PLACE THE PROGRAM'S VIEW IS READ — the reshape's `to` dims against the
    /// gather's own plane and entry count. The two remaining refusals of the gather live HERE
    /// and nowhere else:
    /// * [`FrameError::NotWholeSticks`] — the frame's last dim is not a whole number of
    ///   fp16 sticks (a plane of the folded cache is whole sticks, stick dim last);
    /// * [`FrameError::CrossesEntry`] — the frame does not tile each entry's plane into
    ///   whole `[rows, w]` blocks (a zero row count, a plane not divisible by the block, or
    ///   a stated block count that disagrees with `entries · plane / block`).
    pub fn of(to: &[i64], plane: PagePlane, entries: NonZeroU32) -> Result<Self, FrameError> {
        let stick = <Fp16 as DataFormat>::ELEMS_PER_STICK as u64;
        let slab = plane.elems();
        // ⭐ A DIM NO LANDING CAN HOLD is its own named refusal, never folded into the two
        // shape refusals below: a negative dim, or a stated extent whose product overflows.
        let mut total: u64 = 1;
        for &d in to {
            let dim = u64::try_from(d).map_err(|_| FrameError::NotStatable { dim: d })?;
            total = total
                .checked_mul(dim)
                .ok_or(FrameError::NotStatable { dim: d })?;
        }
        let width = to.last().copied().unwrap_or(0);
        let width = u64::try_from(width).map_err(|_| FrameError::NotStatable { dim: width })?;
        if width == 0 || !width.is_multiple_of(stick) || width > u32::MAX as u64 {
            return Err(FrameError::NotWholeSticks {
                width,
                stick: stick as u32,
            });
        }
        let w = StickExtent::<Fp16>::new(width as u32).map_err(|_| FrameError::NotWholeSticks {
            width,
            stick: stick as u32,
        })?;
        let nz = |x: u64| NonZeroU32::new(u32::try_from(x).unwrap_or(0));
        if to.len() < 3 {
            // Rank-2 `[T, w]`: each entry's plane is `slab / w` one-row blocks — `r` rows a
            // block never enters; the block is the row.
            if !slab.is_multiple_of(width) {
                return Err(FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                });
            }
            let t_rows = nz(total / width).ok_or_else(|| FrameError::CrossesEntry {
                entries: entries.get(),
                slab,
                frame: to.to_vec(),
            })?;
            if entries.get() == 1 || width == stick {
                let rows = nz(slab / width).ok_or_else(|| FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                })?;
                Ok(LandingFrame::Flat { entries, rows, w })
            } else {
                // One entry's one-row blocks are `slab / w`: exact because `slab % w == 0` was
                // checked above. A zero or over-u32 count is refused through the door's own
                // FrameError, the same one the flat arm uses; there is no panic path here.
                let rows = nz(slab / width).ok_or_else(|| FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                })?;
                Ok(LandingFrame::Restickify {
                    entries,
                    t_rows,
                    rows,
                    w,
                })
            }
        } else {
            // Rank ≥ 3: the frame's own `[..., blocks, rows, w]`, each entry `slab / (rows·w)`
            // blocks — the stated blocks must agree with the entries it re-frames.
            let rows = to[to.len() - 2];
            let rows = u64::try_from(rows).map_err(|_| FrameError::NotStatable { dim: rows })?;
            // ⭐ A FRAME OF ONE-ROW BLOCKS IS ITS ROWS' RANK-2 FRAME. A stick-major `[1, w]` block
            // is its one row, so blocks of one row one after another are the row-major table of
            // those rows: no block structure the landing could register, the `[T, w]` frame's
            // bytes. It re-frames exactly the gathered bytes, or it crosses an entry.
            if rows == 1 {
                if total != entries.get() as u64 * slab {
                    return Err(FrameError::CrossesEntry {
                        entries: entries.get(),
                        slab,
                        frame: to.to_vec(),
                    });
                }
                return Self::of(&[(total / width) as i64, width as i64], plane, entries);
            }
            let block = rows.checked_mul(width).filter(|b| *b > 0);
            let Some(block) = block else {
                return Err(FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                });
            };
            let blocks_per_entry = slab
                .checked_div(block)
                .filter(|_| slab.is_multiple_of(block));
            let Some(blocks_per_entry) = blocks_per_entry else {
                // ⭐ AT ONE STICK WIDE NO FRAME CROSSES AN ENTRY IN ITS BYTES. A one-stick
                // stick-major `[rows, w]` block IS its rows, one after another, so a block that
                // spans several gathered entries is byte for byte those entries' rows landed back
                // to back — the flat landing, whatever rank the frame states. Each entry must
                // still be whole rows of the frame (`slab % w == 0`) and the frame must re-frame
                // exactly the gathered bytes; anything else still crosses an entry.
                if width == stick
                    && slab.is_multiple_of(width)
                    && total == entries.get() as u64 * slab
                {
                    let rows = nz(slab / width).ok_or_else(|| FrameError::CrossesEntry {
                        entries: entries.get(),
                        slab,
                        frame: to.to_vec(),
                    })?;
                    return Ok(LandingFrame::Flat { entries, rows, w });
                }
                return Err(FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                });
            };
            if total != blocks_per_entry * entries.get() as u64 * block {
                return Err(FrameError::CrossesEntry {
                    entries: entries.get(),
                    slab,
                    frame: to.to_vec(),
                });
            }
            let blocks = nz(blocks_per_entry).ok_or_else(|| FrameError::CrossesEntry {
                entries: entries.get(),
                slab,
                frame: to.to_vec(),
            })?;
            let rows = nz(rows).ok_or_else(|| FrameError::CrossesEntry {
                entries: entries.get(),
                slab,
                frame: to.to_vec(),
            })?;
            Ok(LandingFrame::Blocks {
                entries,
                blocks,
                rows,
                w,
            })
        }
    }
}

impl<DF: DataFormat> LandingFrame<DF> {
    /// The gather's TOTAL entry count, read off the frame — minted once, at [`Self::of`], so
    /// no reader can pass any other count in.
    pub fn entries(self) -> NonZeroU32 {
        match self {
            LandingFrame::Blocks { entries, .. }
            | LandingFrame::Flat { entries, .. }
            | LandingFrame::Restickify { entries, .. } => entries,
        }
    }

    /// The elements ONE entry lands — `blocks · rows · w` (the restickify's stored per-entry
    /// one-row blocks) — the unit the chunk legs step the landing offset by.
    pub fn elems_per_entry(self) -> u32 {
        match self {
            LandingFrame::Blocks {
                blocks, rows, w, ..
            } => blocks.get() * rows.get() * w.elems(),
            LandingFrame::Flat { rows, w, .. } => rows.get() * w.elems(),
            LandingFrame::Restickify { rows, w, .. } => rows.get() * w.elems(),
        }
    }

    /// The landing's ROW count — `blocks · rows` over every entry (the restickify's row-major
    /// `[T, w]` rows; the flat's one stick column over all `T`).
    pub fn landing_rows(self) -> u32 {
        let entries = self.entries().get();
        match self {
            LandingFrame::Blocks { blocks, rows, .. } => blocks.get() * rows.get() * entries,
            LandingFrame::Flat { rows, .. } => rows.get() * entries,
            LandingFrame::Restickify { t_rows, .. } => t_rows.get(),
        }
    }

    /// The frame's width — the landing's column extent in elements.
    pub fn width(self) -> StickExtent<DF> {
        match self {
            LandingFrame::Blocks { w, .. }
            | LandingFrame::Flat { w, .. }
            | LandingFrame::Restickify { w, .. } => w,
        }
    }

    /// ⭐ THE FRAME'S OWN CHUNK LEGS — one `index_select` op a run of one index stick
    /// ([`GatherEntries::chunks`], the type's own iterator over the frame's stored entries),
    /// each leg at its own entry base and its own landing offset (whole landed blocks in,
    /// minted from the frame's proved [`Self::elems_per_entry`]). The offset has no other
    /// public spelling: [`LandingOffset::after`] is private to this mint.
    pub fn legs(self) -> impl Iterator<Item = (EntryBase, GatherEntries, LandingOffset)> {
        let block = self.elems_per_entry();
        let mut emitted = 0u32;
        GatherEntries::chunks(self.entries()).map(move |(base, run)| {
            let offset = LandingOffset::after(emitted, block);
            emitted += run.get();
            (base, run, offset)
        })
    }

    /// ⭐ ONE ENTRY'S LANDED BLOCKS — `(blocks, rows, w)`: the frame's own `[rows, w]` blocks, the
    /// ONE block the flat landing states, or the restickify's per-entry one-row blocks. What every op
    /// over a landing iterates per entry (`mb` entries × `y` blocks × `x` rows × `out` columns).
    pub fn block_extents(self) -> (NonZeroU32, NonZeroU32, StickExtent<DF>) {
        let one = NonZeroU32::MIN;
        match self {
            LandingFrame::Blocks {
                blocks, rows, w, ..
            } => (blocks, rows, w),
            LandingFrame::Flat { rows, w, .. } => (one, rows, w),
            LandingFrame::Restickify { rows, w, .. } => (rows, one, w),
        }
    }

    /// ⭐ THE SAME FRAME AT ANOTHER FORMAT — the variant and every extent kept, the width re-typed: a
    /// float8 page lands the table frame's own blocks at its own format, so the one law that can
    /// refuse is the width's, `StickExtent::<F>::new` — a row that is not whole sticks of `F`
    /// (spyre-inference's `head_size % 128`: "a float8 stick holds 128 elements").
    pub fn in_format<F: DataFormat>(self) -> Result<LandingFrame<F>, FrameError> {
        let w = self.width();
        let wf = StickExtent::<F>::new(w.elems()).map_err(|_| FrameError::NotWholeSticks {
            width: u64::from(w.elems()),
            stick: F::ELEMS_PER_STICK,
        })?;
        Ok(match self {
            LandingFrame::Blocks {
                entries,
                blocks,
                rows,
                ..
            } => LandingFrame::Blocks {
                entries,
                blocks,
                rows,
                w: wf,
            },
            LandingFrame::Flat { entries, rows, .. } => LandingFrame::Flat {
                entries,
                rows,
                w: wf,
            },
            LandingFrame::Restickify {
                entries,
                t_rows,
                rows,
                ..
            } => LandingFrame::Restickify {
                entries,
                t_rows,
                rows,
                w: wf,
            },
        })
    }
}

/// ⭐ THE LANDING OFFSET — whole landed blocks into the destination, minted ONLY by
/// [`LandingFrame::legs`] (each leg's offset from the frame's own proved elems-per-entry), so
/// a raw `dst_elems` — or a mid-block offset — is unwritable: the constructor is private to
/// this module. `after(0, _)` is the first leg's `ZERO`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LandingOffset(u32);

impl LandingOffset {
    /// `prior` entries already landed, each landing `block_elems` elements — private to the
    /// frame's own leg mint (and this crate's tests of it).
    pub(crate) fn after(prior: u32, block_elems: u32) -> Self {
        LandingOffset(prior * block_elems)
    }

    /// The offset in elements — the device descriptor's `offset_elems`.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// ⭐ THE PAGE AN `index_select` TAKES — ONE POSITION along the folded axis (the reference's
/// own `kv.index_select(0, page_ids)`: an entry is one page). The only constructor mints the
/// one-position page itself, so the opspec's old `gather.page.get() != 1` refusal is a type:
/// a multi-position page cannot be handed to this op.
#[derive(Clone, Debug)]
pub struct OnePositionIndex {
    name: String,
    base: EntryBase,
}

impl OnePositionIndex {
    /// The gather index one `index_select` states — one position a page, `base` entries into
    /// the index buffer (the chunk leg's own base).
    pub fn of_scratch_rows(name: String, base: EntryBase) -> Self {
        OnePositionIndex { name, base }
    }

    /// The device-side [`GatherIndex`] this is.
    pub fn gather_index(self) -> GatherIndex {
        GatherIndex::of_scratch_rows(self.name, PageExtent::single_position(), self.base)
    }
}

/// The ways a program's landing frame can be outside the gather's domain — the ONE error
/// of the program-view mint ([`LandingFrame::of`]), named, with nothing downstream re-checking
/// any of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// The frame states a dim no landing can hold — negative, or a stated extent whose
    /// product overflows.
    NotStatable { dim: i64 },
    /// The frame's last dim is not a whole number of the landing format's sticks.
    NotWholeSticks { width: u64, stick: u32 },
    /// The frame does not tile each gathered entry's plane into whole `[rows, w]` blocks —
    /// `index_select` keeps the entry axis whole, so each entry's plane must be a whole
    /// number of the frame's blocks.
    CrossesEntry {
        entries: u32,
        slab: u64,
        frame: Vec<i64>,
    },
}

impl core::fmt::Display for FrameError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FrameError::NotStatable { dim } => write!(
                f,
                "states a dim of {dim} — no landing holds it (a negative dim, or a stated \
                 extent whose product overflows)"
            ),
            FrameError::NotWholeSticks { width, stick } => write!(
                f,
                "reads the gathered pages {width} wide — a plane of the folded cache is whole \
                 sticks (its `[num_pages, block, sticks, eps]` layout, stick dim last), so a \
                 frame not a whole number of {stick}-element sticks wide is outside this \
                 gather's domain"
            ),
            FrameError::CrossesEntry {
                entries,
                slab,
                frame,
            } => write!(
                f,
                "re-frames {entries} gathered planes of {slab} elements as {frame:?} — the \
                 frame crosses a gathered entry: `index_select` keeps the entry axis whole \
                 (the reference reshapes the gathered `[entries, slab]` keeping dim 0), so \
                 each entry's plane must be a whole number of the frame's blocks"
            ),
        }
    }
}

///
/// ⛔ THE RUN IS NAMED IN STICKS, AND THAT IS THE WHOLE TYPE. The index tensor reaches the L3LU IBR
/// as ONE transfer "in the granularity of one stick" (`L3DlOpsScheduler::fillTransferMulticastInfo`),
/// so both facts that decide whether a run is loadable are STICK facts: where it starts (a whole
/// stick in, or the 32-word load straddles two runs — [`EntryBase`]'s own law) and how many sticks
/// it spans. Spelled as a `StickRun`, a MID-STICK run cannot be built: the fields are private, the
/// constructors are [`Self::of_sticks`] (whole sticks by spelling) and [`Self::covering`] (checked —
/// the start goes through [`EntryBase::of_entries`], whose refusal is the one that fired on the
/// per-J merge form), so a kernel asking for four 8-entry runs at entries 0/8/16/24 fails at the
/// walk, naming its source, before any descriptor exists — the run at entry 8 has no spelling.
///
/// ⭐ THE CONSUMED-ENTRY COUNT IS **NOT** THE RUN. An op may use fewer entries than its run spans —
/// the vendor's own `dxp/test/test_gather_1core` runs 3 entries of one stick, an embedding at one
/// token consumes 1, and a cut's short tail consumes part of its last stick — because the IBR load
/// is whole sticks while the op's `mb` is the op's own work. The span is the whole number of sticks
/// those entries occupy; what may not happen is a run STARTING between sticks, and the type is what
/// makes that unstatable rather than merely checked at one walk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StickRun {
    /// The stick-aligned start — see [`EntryBase`].
    start: EntryBase,
    /// How many WHOLE sticks the run spans — at least one.
    sticks: u32,
}

impl StickRun {
    /// The run starting `start_sticks` whole sticks into the index buffer, spanning `sticks`
    /// sticks. THE raw door: whole sticks by spelling, so nothing is checked and nothing can be
    /// mis-stated — a caller holding stick counts (the serving path's `GatherCopy`, the leg cut's
    /// per-stick legs) states the run exactly.
    pub const fn of_sticks(start_sticks: u32, sticks: u32) -> Self {
        StickRun {
            start: EntryBase::of_sticks(start_sticks),
            sticks,
        }
    }

    /// The run COVERING `entries` consumed entries starting at `start_entries` — the constructor a
    /// walk calls with the numbers the program states (an anchor in entries, a consumed count).
    ///
    /// ⛔ THE CONSTRUCTOR IS THE CHECK, IN ITS START HALF: `start_entries` goes through
    /// [`EntryBase::of_entries`], so an anchor that is not a whole stick into the index buffer
    /// refuses HERE with the IBR law's own text — the per-J merge form's run at entry 8 dies at
    /// this door, not at the emitter. The span half is a CEILING by design (`covering`, not
    /// `of_entries`): the consumed count may be short (the vendor's 3-entry fixture, a short
    /// tail), and the run is the whole sticks those entries occupy — never a fractional stick,
    /// which is the unstatable half.
    pub fn covering(start_entries: u32, entries: u32) -> Result<Self, String> {
        let start = EntryBase::of_entries(start_entries)?;
        if entries == 0 {
            return Err(
                "a gather run covering 0 entries is not a run — an index operand with nothing to \
                 convert names no rows and no sticks"
                    .to_string(),
            );
        }
        let per = <SenUint32 as DataFormat>::ELEMS_PER_STICK;
        Ok(StickRun {
            start,
            sticks: entries.div_ceil(per),
        })
    }

    /// The run's stick-aligned start.
    pub const fn start(self) -> EntryBase {
        self.start
    }

    /// How many WHOLE sticks the run spans.
    pub const fn sticks(self) -> u32 {
        self.sticks
    }

    /// The entries the run SPANS — `sticks × 32`. NOT the consumed count (see the type's doc):
    /// this is the number of index words the IBR loads for the run, which is why it is a whole
    /// number of sticks and never the op's `mb`.
    pub const fn entries(self) -> u32 {
        self.sticks * <SenUint32 as DataFormat>::ELEMS_PER_STICK
    }

    /// ⭐ LEG `k` OF THIS RUN — the run of ONE stick, `k` sticks in, that the per-stick cut emits.
    /// The leg stride is one stick by construction (the cut exists because one op's index is one
    /// stick), so the leg's start needs no `plus_entries` check: `of_sticks` states in the unit
    /// the stride already is.
    ///
    /// ⛔ `k` MUST BE INSIDE the run — a leg past the span reads sticks the run never declared,
    /// which is another run's words. Refused here rather than emitted, because the cut that
    /// computes `k` is the same arithmetic that knows the bound.
    pub fn leg(self, k: u32) -> Result<Self, String> {
        if k >= self.sticks {
            return Err(format!(
                "gather leg {k} of a run spanning {} stick(s) starting at stick {} — the leg is \
                 past the run, reading index sticks the run never declared",
                self.sticks,
                self.start.sticks(),
            ));
        }
        Ok(StickRun::of_sticks(self.start.sticks() + k, 1))
    }
}

/// ⭐⭐⭐⭐⭐ WHERE A GATHER RUN'S OUTPUT STARTS IN THE DESTINATION — **IN ENTRIES, AND DELIBERATELY NOT AN
/// [`EntryBase`].**
///
/// ⛔⛔⛔ THESE TWO WERE ONE VALUE AND THE CARD FOUND IT. `gather_copy_opspec` derived the destination base
/// from the INDEX base, which is exact only while a run's entries and its destination rows advance
/// together — true of the window-granular cut, where one index stick IS 32 consecutive destination rows.
/// A page-granular copy names ONE entry but must still start at a stick boundary (the IBR is loaded one
/// stick at a time, see [`EntryBase`]), so its index base steps 32 per op while its destination steps 1.
/// Reusing the index base there put every run's rows 32× too far out — past the scratch, into the next
/// intermediate's bytes, read as page addresses with a clean bake.
///
/// ⛔ SO THE TYPES MUST DIFFER, NOT JUST THE VALUES. `EntryBase` is a STICK count that reports itself in
/// entries; this is an ENTRY count with no stick constraint at all. One `of_sticks` where `of_entries`
/// belongs is a 32× address error that compiles, which is precisely what separate types remove.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DestEntry(u32);

impl DestEntry {
    /// The destination's own start — every gather whose output is not cut into runs.
    pub const ZERO: DestEntry = DestEntry(0);

    /// `entries` whole entries in. NOT sticks: a destination run has no stick alignment requirement,
    /// because nothing loads it through the IBR.
    pub const fn of_entries(entries: u32) -> DestEntry {
        DestEntry(entries)
    }

    /// The base in entries, which the caller multiplies by its own elements-per-entry.
    pub const fn entries(self) -> u32 {
        self.0
    }
}

/// ⭐⭐⭐⭐⭐ WHERE THIS RUN'S COPY STARTS, AT EACH END — the destination entry AND the source's own
/// base, as ONE argument.
///
/// `addr = idx·skip_addr + base_addr` has a half at each end: `DestEntry` carries where the run
/// lands in the destination, and the source's own base (in elements, relative to the source
/// buffer's declared start) carries where the run reads from. They are handed over together
/// because they advance together — a run cut out of a longer copy starts `n` entries into the
/// destination AND `n·elems_per_entry` elements into the source — and a caller that supplies one
/// without deciding the other has not stated the copy it wants.
///
/// ⛔ THE KV POOL'S ZERO IS A LAW, NOT A DEFAULT. A gathered KV copy's entries are GLOBAL stick-block
/// numbers, and the pool's base is already folded into `skip_addr`'s derivation — see
/// [`crate::sdsc_abstract::GatherCopy`]'s "source base stays ZERO" note. `GatherRun::contiguous`
/// states that shape; the expert bank's chunk-major runs state theirs with `split` — both halves
/// explicit, neither derivable from the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GatherRun {
    /// The destination entry the run starts at (see [`DestEntry`]).
    pub dest: DestEntry,
    /// The source's own base, in ELEMENTS relative to the source buffer's declared start.
    /// Zero for every KV copy (the pool's entries are global); the expert bank's chunk-major
    /// staging puts chunk χ's base at `χ·E·chunk_elems`.
    pub src_elems: u32,
}

impl GatherRun {
    /// A run that is contiguous with its buffer's own start at both ends — the gathered KV copy's
    /// shape: the pool's entries are GLOBAL block numbers, so the source needs no base of its own.
    pub const CONTIGUOUS: GatherRun = GatherRun {
        dest: DestEntry::ZERO,
        src_elems: 0,
    };

    /// A run starting `dest` entries into the destination, with an explicit source base in elements.
    pub const fn split(dest: DestEntry, src_elems: u32) -> GatherRun {
        GatherRun { dest, src_elems }
    }
}

/// ⭐⭐⭐ THE TOKEN-PLANE GATHERED CONTRACTION'S ENTRIES — at most ONE A CORE, the division the card
/// computes it under.
///
/// MEASURED on the card (2026-12-06, one gathered contraction a bundle against a bank stick-blocked
/// as the bake allocates it, every output element checked against the host): one entry a core is
/// exact — 8, 16 and 32 entries, at `[k, n]` = `[2816, 704]` and `[704, 2816]`. Every division that
/// puts two or more entries on a core is wrong from a clean bake, at one-stick and multi-stick `n`
/// alike:
///
/// | entries | cores | `[k, n]`      | within 2% |
/// |---------|-------|---------------|-----------|
/// | 33      | 11    | `[2816, 704]` | 97.7%     |
/// | 40      | 20    | `[704, 2816]` | 80.6%     |
/// | 48      | 24    | `[2816, 704]` | 74.6%     |
/// | 64      | 32    | `[2816, 64]`  | 67.6%     |
/// | 96      | 32    | `[2816, 64]`  | 54.5%     |
///
/// So an entry count past the machine's cores has no division at all: [`Self::of`] is `None` there,
/// the walk's fold leaves such a chain to land its rows, and the builder's token-plane arm divides
/// `mb` by exactly this count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneEntryACore(NonZeroU32);

impl OneEntryACore {
    /// `entries` index entries, one a core of the baked generation — `None` for none or for more
    /// than its cores.
    pub const fn of(entries: u32) -> Option<OneEntryACore> {
        match NonZeroU32::new(entries) {
            Some(e) if entries <= crate::device_gen::BUILD_CORES => Some(OneEntryACore(e)),
            _ => None,
        }
    }

    /// The entries, which are the cores the contraction divides over.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// ⭐⭐⭐ A GATHER, AS ONE ARGUMENT — the index operand's name plus the two facts that decide what an
/// entry MEANS.
///
/// ⛔ ONE STRUCT, NOT A TUPLE, BECAUSE THE TWO FACTS ARE READ TOGETHER OR NOT AT ALL. `entry_dim`
/// says which axis the entries enumerate and `page` says how much of it each covers; the address
/// stride is a function of BOTH (`skip_addr = page × the other axes`). Supplied positionally, the
/// pair reads as two independent knobs, and the combination that matters — Slot paged by one stick,
/// so an entry is a plain pool block number — looks like a coincidence rather than the contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatherIndex {
    /// The index operand's tensor name. It is APPENDED as a read-only operand and never listed as an
    /// arithmetic input — see the emitter's `inputLabeledDs` note.
    pub name: String,
    /// The axis the entries enumerate.
    pub entry_dim: KernelAxis,
    /// How many positions along that axis one entry covers.
    pub page: PageExtent,
    /// The SECOND paged axis, pinned to 1 — see [`IndirectAccess::per_position`]. `None` pages the
    /// entry axis only.
    pub per_position: Option<KernelAxis>,
    /// ⭐ WHERE THIS OP'S RUN OF ENTRIES STARTS inside the index tensor — see [`EntryBase`].
    /// [`EntryBase::ZERO`] for every gather whose index is not cut into one-stick runs.
    pub first_entry: EntryBase,
}

impl GatherIndex {
    /// ⭐ THE PAGED-KV FORM: entries enumerate the KERNEL'S SLOTS, one stick each — so ONE entry is
    /// ONE 4096-element pool block and the value staged is a plain global block number.
    ///
    /// This is the only combination the KV pool's own layout makes natural, which is why it has a
    /// named door: every stride the pool defines is a multiple of one stick-block, so `idx * skip +
    /// base` lands exactly on a block boundary for every integer `idx`.
    pub fn of_pool_blocks(name: String) -> Self {
        Self {
            name,
            entry_dim: KernelAxis::Slot,
            page: PageExtent::of_one_stick(),
            // ⛔ PAGES ONLY. Every row of the batch reads the same gathered block, so this collapses
            // the PAGE relaunch and nothing else. Use [`Self::of_pool_blocks_per_row`] for the
            // batch-invariant form; the two are separate doors precisely because they look identical
            // in a descriptor diff and differ by the launch count.
            per_position: None,
            // The whole index tensor — this form is not cut into runs.
            first_entry: EntryBase::ZERO,
        }
    }

    /// ⭐⭐⭐⭐⭐ THE GATHER-COPY OP'S FORM — one entry PER `mb` ROW of the copy, which is one 64-slot pool
    /// block for one (kv head, slot window, request).
    ///
    /// ⛔ THE ENTRY AXIS IS `mb` AND THERE IS NO SECOND PINNED AXIS, which is what makes the index a
    /// single FLAT array. [`Self::of_pool_blocks`] and [`Self::of_pool_blocks_per_row`] both page the SLOT
    /// axis, because they were written for the matmul KERNEL as the gathered operand — a shape deeptools
    /// refuses (it cannot schedule a gather on an op that has a `KERNEL`; two bracketing card refusals,
    /// and `emit_sdsc` now refuses it at build time). The copy op's dims are `[mb, out, y]` and it has no
    /// `KERNEL`, so `out` stays whole and `mb` carries the entries.
    ///
    /// ⭐ AND THE `page` IS WHAT MAKES `skip_addr` ONE POOL BLOCK. `skip_addr` is
    /// `page × the per-core extents of the unpinned dims`, and the copy declares ONE STICK of `out` (see
    /// [`crate::sdsc_abstract::GatherScratch::sub_rows`] for why it must, and what a wider `out` scrambles),
    /// so the entry spans `page × 64` elements. With `page = cols / POOL_STICK` that is exactly
    /// [`crate::sdsc_abstract::GatherScratch::cols`] — the pool's own stick block — and an entry is a plain
    /// global block number, which is what the host's table stages.
    ///
    /// ⛔ THE WORK DIVISION MUST NOT CUT AN ENTRY. `skip_addr` clamps the pinned axis to
    /// `min(per_core_extent, page)`, so a core owning fewer than `page` positions of `mb` shrinks the entry:
    /// at bs=2 an unrestricted split would give each of 32 cores 32 sub-rows against a 64-position page and
    /// halve `skip_addr` — a clean bake whose every index step lands half a block short. `gather_copy_cores`
    /// divides by whole entries for exactly this reason.
    ///
    /// ⭐ AND `first_entry` IS WHERE THIS OP'S RUN STARTS, because the pass is cut into one op per index
    /// stick ([`crate::sdsc_abstract::GatherScratch::copies`]). It is an [`EntryBase`] — a STICK count —
    /// so a run that starts mid-stick cannot be named here.
    pub fn of_scratch_rows(name: String, page: PageExtent, first_entry: EntryBase) -> Self {
        Self {
            name,
            entry_dim: KernelAxis::Batch,
            page,
            // ⛔ NO SECOND PAGED AXIS. `out` must stay UNPINNED: it is the factor `skip_addr` is made of,
            // and pinning it too would collapse the entry to one position and make every index step move
            // a single element.
            per_position: None,
            first_entry,
        }
    }

    /// ⭐⭐⭐⭐⭐ THE BATCH-INVARIANT FORM: entries are a table over (KV block, BATCH ROW), so ONE launch
    /// serves every row of the batch at its own KV base.
    ///
    /// Two paged axes, which is what IBM's paged attention declares (`[-1,-1,64,1]`): the slot axis
    /// carries the page granularity, and `mb` is pinned to 1 so there is one entry per row.
    ///
    /// ⛔ THE VALUE OPERAND MUST ACTUALLY DECLARE `mb`. A matmul kernel is the BARE 2-D shared weight
    /// `["in","out"]`, and the emitter refuses a paged axis the operand does not have — which is the
    /// right failure, because a silently-dropped `mb` pin is this door's own promise unkept and reads
    /// as a working gather.
    pub fn of_pool_blocks_per_row(name: String) -> Self {
        Self {
            name,
            entry_dim: KernelAxis::Slot,
            page: PageExtent::of_one_stick(),
            per_position: Some(KernelAxis::Batch),
            // The whole index tensor — this form is not cut into runs.
            first_entry: EntryBase::ZERO,
        }
    }

    /// ⭐⭐⭐⭐⭐ THE TOKEN-PLANE FORM — one entry PER TOKEN ROW, each naming ONE WHOLE KERNEL PLANE:
    /// the prefill-m>1 per-expert batched matmul, where entry `t` is token `t`'s RAW EXPERT ID and the
    /// value operand is the chunk-major expert bank (`e·chunk + χ·E·chunk`, the chunk-major
    /// bank law). Probe-proven end to end (2026-10-09, `/tmp/prefill-m1-probe-report.md`): this shape
    /// schedules to `init_binary` with the gather ENGAGED at both the small (m8, in128) and the 26b
    /// gate (m96, in2816) geometries — `RC=0`, `srcIndirect=YES`, the vendor's own paged loop nest
    /// built by `processHbmPagedTensors`.
    ///
    /// The descriptor this door produces (all pinned by
    /// `zz_the_token_plane_gathered_matmul_is_the_probe_form.rs` against the probe's emitted JSON):
    /// kernel re-declared rank-3 `["mb","in","out"]` — the PINNED DIM FIRST, unlike the KV form's
    /// `["in","out","mb"]` — with `maxDimSizes_ [1,-1,-1]`; index rank-1 `["mb"]`, SENUINT32,
    /// HBM-only, `indexTensorType_ "index"` (every path — the wall-#8 law: the vendor's
    /// GatherIndexConversion builds the INT32IDXTOADDR conversion from the mint's raw expert ids,
    /// zeroes the value start, and flips the type to ADDRESS itself before the scheduler's reuse
    /// path reads it); tensor order `[INPUT, KERNEL, INDEX, OUTPUT]` with array position ==
    /// `ldsIdx_`.
    ///
    /// ⛔ ITS GROUP COMPILES WITH `DISABLE_ABOVE_LX_CHUNK_EXPLORE=1`. The exploration path
    /// (`calculateFlopPerByte`) demands transfer users on the index's HBM alloc that only a pass
    /// AFTER `addChunkDataStage` creates — a vendor ordering gap, not a gather prohibition. The bake
    /// reads this shape off the group's descriptors and sets the knob on THAT group's dxp child only
    /// (`superdsc_bake::ChunkExplore`). ⚠️ "Does not affect plain bundles" was a compile verdict
    /// (`RC=0` both ways), not a performance one: a plain group compiled with the explorer off is
    /// valid and SLOWER — granite-2b fp16 TTFT 18.1 s vs 8.8 s at a 35300-token prompt.
    ///
    /// ⛔ THE WORK DIVISION MUST SPLIT `mb` ONLY. `skip_addr` is the pin (1) × the per-core extents
    /// of the UNPINNED dims, so one expert plane is `in·out` only while `in` and `out` stay whole —
    /// the emitter refuses a plan that splits either, for the same reason `gather_copy_cores` divides
    /// by whole entries.
    ///
    /// `first_entry` names where this op's run of the index table starts (whole index sticks); ZERO
    /// for the whole-table form the probe validated.
    pub fn of_expert_planes(name: String, first_entry: EntryBase) -> Self {
        Self {
            name,
            entry_dim: KernelAxis::Batch,
            page: PageExtent::single_position(),
            per_position: None,
            first_entry,
        }
    }
}

/// ⭐⭐⭐ THE AXIS AN INDEX STEPS ALONG, AS A CLOSED SET OF TWO — the matmul kernel's own dims.
///
/// ⛔ THIS REPLACES A FREE `&'static str`, AND THE DIFFERENCE IS A WHOLE FAILURE CLASS. A misspelled
/// or foreign dim name resolved to nothing, and "nothing" is not a refusal the card can make: a value
/// tensor whose `entry_dim` names a dim it does not have still emits a `value_tensor` node, still
/// cross-links, and still BAKES — gathering with no page declared, which is wrong addresses from a
/// clean build. The emitter had to carry a build-`Err` for that, and the assembler a `panic!`. Neither
/// is needed now, because there is no third inhabitant to pass.
///
/// The two names are `Stk::kernel`'s own layout, which is `["in", "out"]` for every kernel operand
/// this emitter builds — so [`position`](Self::position) is carried rather than searched for, and
/// `zz_the_gathered_kv_operands_page_geometry.rs` asserts that layout off the real emission so the
/// constant cannot drift silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelAxis {
    /// `"in"` — the CONTRACTED axis (head dim). An index step advances a whole feature row.
    Feature,
    /// `"out"` — the kernel's output-column axis, which for a KV read is its SLOTS. This is the
    /// paged axis of a paged attention: consecutive index entries name consecutive KV blocks.
    Slot,
    /// ⭐ `"mb"` — THE BATCH ROWS. Pinned to 1 this gives one index entry per row, which is what lets
    /// one launch serve the whole batch.
    ///
    /// ⛔ A KERNEL OPERAND DOES NOT DECLARE THIS BY DEFAULT, and that is the whole gap. `matmul_opspec`
    /// builds the kernel as the BARE 2-D shared weight `["in","out"]`, broadcast across the batch —
    /// `matmul/opspec.rs` records that a 3-D kernel "makes dxp treat the weight as per-batch →
    /// garbage". That warning is about an UNGATHERED kernel, where per-batch means a dxp-DERIVED
    /// stride the KV pool does not have. Under `isStartAddrSymbolic_` the base comes from the index,
    /// so per-batch is exactly right — and IBM's own gathered value tensor is rank-4 WITH `mb`. The
    /// rank-3 kernel and the gather are correct only TOGETHER.
    Batch,
}

impl KernelAxis {
    /// The dim name, as `layoutDimOrder_` spells it.
    pub const fn dim(self) -> &'static str {
        match self {
            Self::Feature => "in",
            Self::Slot => "out",
            Self::Batch => "mb",
        }
    }

    /// This axis's position in a GATHERED kernel's layout — the sort key that puts a pin list into the
    /// value's own layout order, which is the order the index tensor's layout must be in.
    ///
    /// A gathered kernel is declared `["in", "out", "mb"]`: the shared 2-D weight's own order with the
    /// batch appended, so the ungathered `["in","out"]` prefix is unchanged and a bundle that declares
    /// no gather emits exactly what it did.
    pub const fn layout_rank(dim: &str) -> usize {
        match dim.as_bytes() {
            b"in" => 0,
            b"out" => 1,
            _ => 2,
        }
    }
}
// ⛔ THERE IS DELIBERATELY NO `position()`. A first draft carried one (`Feature => 0, Slot => 1`, the
// kernel's own layout order) so the emitter could pin `maxDimSizes_` without a name lookup. It is
// wrong for any value operand that is NOT a kernel: an ACTIVATION's layout is `["mb", "in"]`, so
// `Feature => 0` pins "mb" — a different axis, a different `skip_addr`, and no complaint from
// anything. `zz_skip_addr_computed_from_our_own_emission.rs` caught it immediately by pinning one dim
// and excluding another. The emitter resolves [`KernelAxis::dim`] against the operand's OWN layout,
// which is correct for every operand; the closed type is what makes that lookup succeed, not a
// substitute for doing it.

impl IndirectAccess {
    /// The two operands must be DISTINCT — a tensor indexed by itself cross-links to itself,
    /// which dxp reads as a cycle. Returns `None` rather than letting the emitter discover it.
    pub fn of(
        index: usize,
        value: usize,
        entry_dim: KernelAxis,
        page: PageExtent,
        // ⛔ The second paged axis must not be the SAME axis as the page one: two pins on one dim is
        // one pin, and the one that survives decides `skip_addr`. Refused rather than silently merged.
        per_position: Option<KernelAxis>,
    ) -> Option<Self> {
        (index != value && per_position != Some(entry_dim)).then_some(Self {
            index,
            value,
            entry_dim,
            page,
            per_position,
        })
    }

    /// This operand's role, if any. The emitter matches on this instead of comparing indices at
    /// three separate sites.
    pub fn role_of(&self, operand: usize) -> Option<IndirectRole> {
        if operand == self.index {
            Some(IndirectRole::Index {
                value: self.value,
                // ⭐ THE SAME LIST THE VALUE SIDE GETS, from the same call. The index's extents are the
                // op's divided by these pins ([`WorkPlan::of_index_entries`]), so the divisor and the
                // dims it is applied to cannot drift from the pins the value tensor declares.
                pins: self.pins(),
            })
        } else if operand == self.value {
            Some(IndirectRole::Value {
                index: self.index,
                pins: self.pins(),
            })
        } else {
            None
        }
    }
}

/// One operand's side of an [`IndirectAccess`], carrying what that side needs to emit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndirectRole {
    Index {
        value: usize,
        /// `(dim name, page)` for every paged dim — the SAME list the value side carries. The index's
        /// own extents are the op's divided by these ([`WorkPlan::of_index_entries`]).
        pins: Vec<(&'static str, PageExtent)>,
    },
    Value {
        index: usize,
        /// `(dim name, page)` for EVERY paged dim, in the value's own layout order — the same list the
        /// index tensor's layout must be, so the emitter and the index builder read one thing.
        pins: Vec<(&'static str, PageExtent)>,
    },
}

// ───────────────────────────────────────────────────────────────────────────
// OpSpec — the typed frontend op.
// ───────────────────────────────────────────────────────────────────────────

/// The SAMV COORDINATE MASKING on a seeded reduce's PADDED stick dim — the backend
/// feature torch-spyre's `codegen/superdsc.py` emits and this crate did not:
/// when the reduced stick dim's extent was rounded up to a whole stick, the
/// padded lanes are substituted with a per-kind REDUCTION IDENTITY constant
/// (`samv-maskvalue`) instead of reading whatever the buffer holds there.
///
/// Without it, a `max` over an unaligned width reduces the padding too: the
/// padded lanes read whatever the allocation holds (a fresh buffer: zeros), so
/// the result is `max(identity, data, 0)` — for non-positive data that is `0`,
/// the exact `mxp = 0` signature once measured over `[nqh, cap]`. torch-spyre
/// hit the same class and root-caused the SEED VALUE
/// (`codegen/superdsc.py:244-264`): `float("-inf")` mis-encodes through
/// `deeptools::FloatToFp16Bin` as a NaN bit pattern and `max(x, NaN) == NaN`
/// poisons the whole reduction, so the identity is the FINITE fp16 limit —
/// which on the wire is the template's own `negInf`/`posInf` words (below).
///
/// The wire fields (mirrored from torch-spyre `compute_ops.py:1357-1410`, and
/// stated by the backend's own reduce fixture `ddc/ddl_templates/test/sdsc_max.json`:
/// `coordinateMasking_ {"out": [[514, 62]]}`, `maskingConstId_ 8`,
/// `constantInfo_ {"8": {name_: "samv-maskvalue", data_ "[0,0,0]": ["65534"]}}`):
///   * `coordinateMasking_` — one `[[valid, pad]]` pair per masked dim, in
///     ELEMENTS, `valid + pad` = the stick-padded extent;
///   * a `samv-maskvalue` entry appended to `constantInfo_` AFTER the op's own
///     constants (insertion order — mean's `scaling_factor` shifts it, #4390),
///     with `maskingConstId_` = that entry's index.
///
/// `mask_bits` is a RAW SEN169 word, NOT `sen169_bits(f32)`: the identities are
/// the DDL's own `ddl.define_constant` patterns (`summeanmaxexx2.ddl:69-72`:
/// `zero 0x0`, `negInf 0xFFFE`, `posInf 0x7FFE`) — the same words the template
/// seeds its PE accumulator LRFs from (`:209`, `:235`), so the padded lanes and
/// the on-chip seed can never disagree. `sen169_bits(-65504.0)` would emit the
/// VALUE-TRUE encoding of −65504 (a different word); the backend's fixture pins
/// `0xFFFE` = 65534 and so does this crate's own SFP table (`negInf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamvCoordinateMask {
    /// The reduced STICK dim (`out` for this crate's reduce family).
    pub dim: crate::wire::Dim,
    /// The LOGICAL (pre-padding) extent, in elements.
    pub valid: u32,
    /// The pad amount, in elements (`stick_padded − valid`). Always > 0 — the
    /// builder only states a mask when the stick extent actually padded.
    pub pad: u32,
    /// The identity's RAW SEN169 word — `0xFFFE` (negInf) for `max`, `0` for
    /// every other reduce kind, per `_get_mask_value`'s table.
    pub mask_bits: u32,
}

/// The TYPED FRONTEND op. Carries ONLY what the frontend decides; everything the
/// L3 scheduler fills (corelet split, time fold, lx/hbm sizes, register-file
/// residency) is ABSENT by construction. Faithful to op_spec.py `OpSpec`, but the
/// `iteration_space` tuple `(range, work_div)` is REPLACED by the typed
/// [`WorkPlan`] so over-specification is unrepresentable.
///
/// ⭐ BUILT ONLY BY [`OpSpec::new`], which takes the output as its own argument and refuses an operand
/// list its op function's DDL template cannot bind. `op`, `args` and the bound-input count are
/// private, so what that arity is a function of cannot change after the check: an operand can be
/// ATTACHED (an epilogue addend, a gather or scatter index) only PAST the bound inputs, and the
/// descriptor's `inputLabeledDs` is read from [`OpSpec::bound_inputs`] alone — an attach adds a
/// tensor, never an input the template binds. No operand is pushed or removed.
///
/// The op's aux constants, time tile and coordinate mask are set ONE way — the `with_*` builders
/// chained on [`OpSpec::new`] (and [`OpSpec::attach_fused_epilogue`] for the epilogue) — and read
/// through their accessors; none is a public field to overwrite:
/// ```compile_fail,E0616
/// fn retile(op: &mut ktir_superdsc::superdsc_opspec::OpSpec) {
///     op.time_tile = None; // E0616: private field
/// }
/// ```
#[derive(Clone, Debug)]
pub struct OpSpec {
    op: OpFunc,
    /// The named iteration space + validated work-division (witnesses (a)(b)(f)).
    pub iter: WorkPlan,
    /// Ordered tensor args, the output LAST; `arg_index == position` is a type invariant. Never
    /// empty: [`OpSpec::new`] takes the output separately.
    args: Vec<AnyTensorArg>,
    /// How many of `args` are the inputs the op's DDL template BINDS — the list [`OpSpec::new`] built
    /// and checked against [`OpFunc::ddl_input_arity`]. Fixed there: every later operand (a fused
    /// epilogue's addend, a gather or scatter index) is ATTACHED after them and before the output, so
    /// `args[..bound]` is the bound list by construction and no attach can move it.
    bound: usize,
    op_info: OpInfo,
    /// The LX-fit TIME-TILE for this op (the **TimeTile** witness). `None` = the
    /// per-core tile fits [`USABLE_LX_BYTES`] in one trip (today's single-shot
    /// path). `Some(TimeTile{count>1, dim})` = the op's `dim` extent is sliced
    /// into `count` per-time trips so each per-time tile fits the scratchpad —
    /// produced ONLY by [`WorkPlan::time_tile_for_lx`], so "doesn't fit LX" is a
    /// `cargo build` `Err`, never an on-card DtException 1535.
    time_tile: Option<TimeTile>,
    /// This op reads one operand THROUGH another's indices — the hardware gather. `None` (every
    /// op today) emits `indirectAllocType_: "no_indirection"` on every node and an empty
    /// `indirectAccessIndexLabeledDs`, i.e. byte-identical to before this field existed.
    ///
    /// One `Option` for the whole op, never a flag per operand: see [`IndirectAccess`] for why a
    /// half-declared pair must be unrepresentable. Private, and set only with the operand it
    /// declares ([`Self::attach_gather_index`], [`Self::attach_scatter_index`]): the index it names is
    /// left out of the inputs the DDL template binds, so it is part of the arity [`Self::new`] fixed.
    indirect: Option<IndirectAccess>,
    /// The SAMV coordinate masking on a seeded reduce's padded stick dim. `None` (every
    /// stick-aligned reduce) emits `coordinateMasking_: {}`, `maskingConstId_: -1` and no
    /// `samv-maskvalue` constant — byte-identical to before this field existed. See
    /// [`SamvCoordinateMask`] for the wire fields and the identity-value law.
    coordinate_mask: Option<SamvCoordinateMask>,
}

impl OpSpec {
    /// ⭐⭐⭐ THE ONE DOOR, AND WHERE THE DDL ARITY IS CHECKED.
    ///
    /// `DdlConversion::matchDdl2Dsc` (`ddl_conversion.cpp:2161-2163`) walks every `ddl.operation_bind`
    /// in the selected template and SKIPS a computeOp whose `inputLabeledDs.size()` differs from the
    /// bind's input count — an arity mismatch is indistinguishable from "wrong op", so dxp refuses the
    /// whole bundle with a message that names only the op. The count dxp sees is fixed HERE: the
    /// inputs, plus the accumulator when it is also an input. An op function with a row in
    /// [`OpFunc::ddl_input_arity`] whose operands disagree with it is a construction `Err` — a
    /// `cargo build` failure naming the template, at the builder that made the list, for every shape
    /// that builder is ever handed.
    ///
    /// ⭐ THE ACCUMULATOR. A reduction accumulator is BOTH an input AND the output (the reduce
    /// fixture: accum is `inputLabeledDs[1]` and the sole `outputLabeledDs`) for a seeded reduce —
    /// `sum`/`max`/`mean`/`exx2` → `summeanmaxexx2.ddl`, which binds TWO inputs. The machine's FUSED
    /// reduces (`quantscalepertokenfp8` → `quant_scale_per_token.ddl:41`, one `%input_tensor`, its
    /// accumulator an on-chip `ddl.internal_tensor`) bind ONE. Both are the op function's row
    /// ([`OpFunc::reduction_binding`]), never the operand count, so nothing attached later (an index,
    /// an epilogue operand) can change what the template is asked to bind.
    ///
    /// Takes exactly the facts the arity is a function of. What the template does not count — the
    /// aux constants, the time tile, the coordinate mask — chains on after ([`Self::with_op_info`],
    /// [`Self::with_time_tile`], [`Self::with_coordinate_mask`]).
    pub fn new(
        op: OpFunc,
        iter: WorkPlan,
        inputs: Vec<AnyTensorArg>,
        output: AnyTensorArg,
    ) -> Result<OpSpec, SuperDscError> {
        let arity = op.ddl_input_arity();
        let accum_is_input = op.reduction_binding().accum_is_input();
        let bound = inputs.len() + usize::from(accum_is_input);
        if let Some(want) = arity
            && bound != want
        {
            return Err(SuperDscError(format!(
                "{}: its DDL template binds exactly {want} input tensor(s), but this op is built \
                 with {bound} ({} operand(s){}). `DdlConversion::matchDdl2Dsc` \
                 (ddl_conversion.cpp:2161) SKIPS a computeOp whose input count differs from the \
                 `ddl.operation_bind`'s, so the template is declared unsuitable and dxp refuses the \
                 whole bundle with a message that names only the op. Fix the operand list, or the \
                 `OpFunc::ddl_input_arity` row if the template really binds a different arity.",
                op.name(),
                inputs.len(),
                if accum_is_input {
                    " + the accumulator"
                } else {
                    ""
                },
            )));
        }
        let bound_inputs = inputs.len();
        let mut args = inputs;
        args.push(output);
        Ok(OpSpec {
            op,
            iter,
            args,
            bound: bound_inputs,
            op_info: OpInfo::None,
            time_tile: None,
            indirect: None,
            coordinate_mask: None,
        })
    }

    /// The op's aux constants (`constantInfo_`), or its fused epilogue — set by [`Self::with_op_info`]
    /// or [`Self::attach_fused_epilogue`], read here.
    pub fn op_info(&self) -> OpInfo {
        self.op_info
    }

    /// The LX-fit time tile ([`Self::with_time_tile`]); `None` is one trip.
    pub fn time_tile(&self) -> Option<TimeTile> {
        self.time_tile
    }

    /// The SAMV coordinate masking ([`Self::with_coordinate_mask`]).
    pub fn coordinate_mask(&self) -> Option<SamvCoordinateMask> {
        self.coordinate_mask
    }

    /// The op's aux constants (`constantInfo_`).
    pub fn with_op_info(mut self, op_info: OpInfo) -> OpSpec {
        self.op_info = op_info;
        self
    }

    /// The LX-fit time tile, as [`WorkPlan::time_tile_for_lx`] produced it (`None`: one trip).
    pub fn with_time_tile(mut self, time_tile: Option<TimeTile>) -> OpSpec {
        self.time_tile = time_tile;
        self
    }

    /// The SAMV coordinate masking on a seeded reduce's padded stick dim.
    pub fn with_coordinate_mask(mut self, mask: Option<SamvCoordinateMask>) -> OpSpec {
        self.coordinate_mask = mask;
        self
    }

    /// The op function — fixed at construction, as the arity check needs it to be.
    pub fn op(&self) -> OpFunc {
        self.op
    }

    /// Whether the op reduces — its op function's row ([`OpFunc::reduction_binding`]).
    pub fn is_reduction(&self) -> bool {
        self.op.reduction_binding().is_reduction()
    }

    /// Every operand, in `Tensor{i}` order, the output last. Never empty.
    pub fn args(&self) -> &[AnyTensorArg] {
        &self.args
    }

    /// Every operand, mutably — as a SLICE, so a caller can restate an operand's view (its offset,
    /// its residency, a device extent) but cannot add, drop or reorder one.
    pub fn args_mut(&mut self) -> &mut [AnyTensorArg] {
        &mut self.args
    }

    /// ⭐ A CONTRACTION OF CODES — the W8A8 contraction's operands are float8: every operand but
    /// the output and a gather's index (which the device reads as SENUINT32 whatever the values
    /// are) is stated `Df::Fp8`, and the first non-output operand's format selects the device's
    /// fp8 contraction (`matmulfp8`, `batchmatmulfp8`). Its geometry is the f16 contraction's: the
    /// packed fp8 kernel's stick is an f16 stick's columns, each holding two rows.
    pub fn contract_codes(&mut self) -> Result<(), SuperDscError> {
        for arg in self.args.iter_mut() {
            if !matches!(arg.view().role, Role::Output | Role::Index) {
                arg.set_df(Df::Fp8)?;
            }
        }
        Ok(())
    }

    /// The contraction `contracted` states, on this contraction's operands: values as they are,
    /// codes stated [`Self::contract_codes`].
    pub fn contract(&mut self, contracted: Contracted) -> Result<(), SuperDscError> {
        match contracted {
            Contracted::Values => Ok(()),
            Contracted::Codes => self.contract_codes(),
        }
    }

    /// The inputs the op's DDL template binds — the list [`Self::new`] checked, in `Tensor{i}` order.
    /// Never moved by an attached operand (an epilogue addend, an index), which sits past it.
    pub fn bound_inputs(&self) -> std::ops::Range<usize> {
        0..self.bound
    }

    /// The output operand — the last arg, which exists because [`Self::new`] took it.
    pub fn output_mut(&mut self) -> &mut AnyTensorArg {
        let last = self.args.len() - 1;
        &mut self.args[last]
    }

    /// Whether the reduction's accumulator is also listed as an input ([`Self::new`]'s doc).
    pub fn accum_is_input(&self) -> bool {
        self.op.reduction_binding().accum_is_input()
    }

    /// The gathered (or scattered) access this op declares, if any — set only with its index operand.
    pub fn indirect(&self) -> Option<IndirectAccess> {
        self.indirect
    }

    pub fn ex_unit(&self) -> ExUnit {
        self.op.ex_unit()
    }

    /// Attach a fused pointwise epilogue (mask-add / bias-add / residual-add) to THIS matmul, mirroring
    /// `sdsc_bmm_lxopt.json`'s `MatMul_122` golden: the extra operand is inserted as a CLONE of this
    /// op's own output arg (same scale/device_dims/layout/stick/allocation/df — `bmm.ddl` declares
    /// `bias`/`resadd` with the output's own layout, not a fresh shape), renamed
    /// to `operand_name` and offset to `offset_elems`, then inserted immediately BEFORE the real output
    /// so `out_idx` (always "the last arg") still resolves correctly. Marks it `is_input=true` (read-only
    /// — the epilogue mutates the output in place, not this operand) and `Role::Output` (the golden's own
    /// bias arg carries `dsType_: "OUTPUT"`, not "INPUT").
    ///
    /// `broadcast_dims` marks specific NAMED dims of the cloned operand as broadcast/reduced —
    /// e.g. `[("mb", Scale::RedNonStick)]` for an operand that repeats the SAME row across every row
    /// this op sweeps (the standalone pointwise mechanism's `EwOperand::mb_broadcast`, reused here so
    /// a fused epilogue's operand can express the identical semantics a STANDALONE op's operand
    /// already does — see [`AnyTensorArg::set_scale_for_dim`]). Empty for the common full-tensor case.
    /// Every dim named here MUST exist on the cloned operand's layout (`set_scale_for_dim` panics
    /// otherwise) — this is for dims `matmul_dims` ALWAYS emits (`"mb"`, `"out"`), never `"y"`.
    ///
    /// `broadcast_batch`: mark the op's BATCH axis broadcast too, IF one exists — see
    /// [`Self::batch_dim_name`]. This is NOT a `("y", Scale)` entry in `broadcast_dims`: whether "y"
    /// exists depends on `batch > 1` (`matmul_dims`'s own "NO y at batch==1" rule), a fact this
    /// `OpSpec`'s own `self.iter` ALREADY carries authoritatively — asking the CALLER to separately
    /// recompute "is this op batched" to decide whether "y" is safe to name is exactly the bug this
    /// method shipped once already (attn.rs's pmask fusion forgot the check on its first landing;
    /// `set_scale_for_dim`'s panic caught a SECOND version of the same mistake immediately after).
    /// Folding the presence check into the one place that already knows the answer turns "two
    /// computations that must agree" into "one computation, asked once" — this flag can no longer
    /// disagree with `matmul_dims` about whether "y" exists, because it asks the same `self.iter`.
    ///
    /// Only sound when `self.time() == 1` (single-shot, untiled) — the mask/bias tensor is NOT threaded
    /// through `rewrite_op_for_time_tile`'s per-trip affine-stride machinery, so a tiled matmul must not
    /// call this (the caller decides; this method does not check, since `OpSpec` alone cannot see whether
    /// `emit_sdsc_tiled` will time-tile it).
    /// The addend is a TENSOR of the op, not one of the inputs its DDL template binds: it lands past
    /// [`Self::bound_inputs`], so the matmul's `inputLabeledDs` is the list [`Self::new`] checked,
    /// and the addend is named only by the epilogue's own computeOp_ entry.
    ///
    /// ⛔ TAKES THE WHOLE EPILOGUE AT ONCE. Assigning `self.op_info` here is the ONLY write —
    /// there is no "already has a stage" state to clobber, and [`EpilogueSpecs`] makes a second
    /// stage (which nothing has ever shipped) unrepresentable rather than runtime-rejected.
    pub fn attach_fused_epilogue(&mut self, spec: EpilogueSpecs<'_>) {
        // The operand is inserted BEFORE the output, so the output slides one slot right —
        // `arg_idx` is recorded as it is built, never re-derived afterwards.
        let out_idx = self.args.len().saturating_sub(1);
        let mut operand = self.args[out_idx].clone();
        operand.set_name(spec.one.operand_name.clone());
        operand.set_offset_elems(spec.one.offset_elems);
        operand.set_is_input(true);
        operand.set_role(Role::Output);
        for &(dim, scale) in spec.one.broadcast_dims {
            operand.set_scale_for_dim(dim, scale);
        }
        if spec.one.broadcast_batch
            && let Some(batch_dim) = self.batch_dim_name()
        {
            operand.set_scale_for_dim(batch_dim, Scale::RedNonStick);
        }
        self.args.insert(out_idx, operand);
        self.op_info = OpInfo::FusedEpilogue {
            arg_idx: out_idx,
            op_func: spec.one.op_func,
        };
    }

    /// ⭐⭐⭐ MAKE OPERAND `value_idx` A GATHERED READ: append an index operand and declare the pair.
    ///
    /// This is the whole frontend surface of the hardware gather. It exists as a METHOD, mirroring
    /// [`Self::attach_fused_epilogue`], so no assembler signature has to grow an `Option` that every
    /// caller then passes `None` to — and so the operand and the declaration are added TOGETHER. A
    /// caller cannot push an index tensor and forget to declare it (an inert extra operand dxp reads
    /// as a real input), nor declare a pair naming an operand that does not exist.
    ///
    /// ## What the index operand holds
    /// int32, one entry per gathered read, in the units the value tensor's `entry_dim` steps. For
    /// paged KV that is `phys(logical_page) * layers + layer`, which is one multiply and one add over
    /// the block table the host already holds — see `fold_plan::page_base_bytes`, whose
    /// `phys * page_stride_bytes` the gather reproduces exactly.
    ///
    /// ## Why the index is INSERTED BEFORE THE OUTPUT, not appended
    /// ⛔ THIS WAS APPENDED, AND APPENDING IS A SILENT WRONG-DESTINATION BUG. `emit_sdsc` defines the
    /// output as `views.len() - 1` — literally "the last arg" — so an appended index BECOMES the
    /// output: the op stops writing its real destination and writes over the block table instead.
    /// Caught by diffing the gathered and ungathered emissions of the shipped prefix score op
    /// (`the_gather_does_not_displace_the_output`): the last node's walk went from `[4,8,64]` (the
    /// score buffer) to `[-1,-1]`. The previous version of this note argued the opposite and was
    /// simply wrong; an argument about an emitter is worth exactly one diff.
    ///
    /// Inserting at `out_idx` is also what the VENDOR does — `test_gather_1core/sdsc_1.json` orders its
    /// three tensors `[input, index, output]`, index in the middle. And it composes with a fused
    /// epilogue, whose operands insert at the same place for the same reason: each insertion slides the
    /// output right, so the output stays last however many operands are added.
    ///
    /// `value_idx` is unaffected because it must be less than `out_idx` (that is the refusal below).
    ///
    /// Returns `None` — declaring nothing — if `value_idx` is out of range or names the output, since
    /// gathering INTO an output is a write through an index, which is a scatter and a different op.
    /// ⛔ IT TAKES THE WHOLE [`GatherIndex`], NOT ITS FIELDS. It took four of them side by side
    /// (`index_name, entry_dim, page, per_position`) and both callers spread one `GatherIndex` across
    /// them — so a field added to that type (`first_entry`, the run's base) was DROPPED at every call
    /// site with nothing to say so, and a dropped base is every run of entries reading run 0's.
    pub fn attach_gather_index(
        &mut self,
        gather: GatherIndex,
        value_idx: usize,
    ) -> Option<IndirectAccess> {
        let out_idx = self.args.len().saturating_sub(1);
        if value_idx >= self.args.len() || value_idx == out_idx {
            return None;
        }
        self.attach_index(gather, value_idx)
    }

    /// ⭐⭐⭐ MAKE THE OUTPUT A SCATTERED WRITE: insert an index operand before the output and declare
    /// the output the pair's VALUE — the write through an index that [`Self::attach_gather_index`]
    /// refuses. The vendor's own `dxp/test/test_scatter_1core/sdsc_1.json` is exactly this shape: an
    /// `identity` whose input is plain, whose index (`Tensor1`, `index_tensor`) sits in the middle,
    /// and whose output (`Tensor2`, `value_tensor`, `maxDimSizes_ [1, -1, -1]`) is the paged tensor.
    /// The scheduler turns that output's LX→HBM transfer indirect (`L3DlOpsScheduler.cpp:6880-6945`,
    /// `convertTransferDirectToIndirect`'s `L3SUIBR` arm), the mirror of the gather's HBM→LX read.
    ///
    /// The index is inserted where the gather inserts it, so the output slides one right and stays
    /// last — and that slid position is the value. Returns `None` on an op with no operands.
    pub fn attach_scatter_index(&mut self, scatter: GatherIndex) -> Option<IndirectAccess> {
        let out_idx = self.args.len().checked_sub(1)?;
        self.attach_index(scatter, out_idx + 1)
    }

    /// The shared body of [`Self::attach_gather_index`] and [`Self::attach_scatter_index`]: the index
    /// operand inserted before the output, paired with operand `value_idx` as it stands AFTER that
    /// insertion (an input keeps its position; the output slides one right).
    fn attach_index(&mut self, gather: GatherIndex, value_idx: usize) -> Option<IndirectAccess> {
        let GatherIndex {
            name: index_name,
            entry_dim,
            page,
            per_position,
            first_entry,
        } = gather;
        let out_idx = self.args.len().saturating_sub(1);
        // ⭐⭐⭐ THE INDEX IS SHAPED BY THE PAGED DIMS, NOT BY THE VALUE.
        //
        // Both vendor fixtures give the index the value's PINNED dims only, in the value's own order —
        // rank 1 for one pin, rank 2 for two (`zz_the_index_tensors_shape_is_the_paged_dims.rs` reads
        // it off both). This CLONED the value operand, which handed dxp a table of a different shape
        // from the one it walks: for the score leg, `["in","out"]` — 64x256 positions — where the rule
        // says `["out"]`, a table of pages. Neither a fault nor a bake failure; a wrong address.
        //
        // The declaration is built FIRST so the pin list is the single source for both the walk (via
        // `role_of`) and this layout: the index's dims cannot disagree with the dims that were pinned.
        let ia = IndirectAccess::of(out_idx, value_idx, entry_dim, page, per_position)?;
        let pins = ia.pins();
        // ⛔⛔⛔ EVERY PAGED DIM MUST BE A DIM OF **THIS OP**, CHECKED BEFORE ANY SYMBOL IS MINTED.
        //
        // `iter_syms` ASSERTS on a name the plan does not carry — so asking for the matmul axis `in` on
        // an op whose dims are `[mb, out, y]` PANICKED out of a function whose whole contract is to
        // return `None`. The caller's `?` never ran, and a build panic naming `IterSym('in')` sends the
        // reader to the work plan rather than to the declaration that is wrong. The closed `KernelAxis`
        // type makes a MISSPELLED axis unrepresentable; it cannot make a well-spelled axis belong to
        // every op, and those are different guarantees.
        if pins
            .iter()
            .any(|&(d, _)| !self.iter.dims().iter().any(|k| k.name() == d))
        {
            return None;
        }
        // ⛔⛔⛔ THE INDEX'S DTYPE IS **NOT** THE VALUE'S — see [`SenUint32`]. The value operand supplies
        // only its RESIDENCY; the format is `SENUINT32` in every vendor fixture, and the two `DT_CHECK`s
        // that read it (`L3DlOpsScheduler.cpp:5928`, `GatherIndexConversion.cpp:133`) fail the bake on
        // anything else. Its SHAPE comes from the pins.
        //
        // This line was `self.args[value_idx].view().df`, with the note "an index lives where the value
        // does and is read at the same word length". The residency half is right; the width half is not.
        let df = <SenUint32 as DataFormat>::DF;
        // ── THE INDEX'S STICK DIM: THE **INNERMOST** PAGED DIM, SUB-STICK ALLOWED ──
        //
        // ⛔ AND OUR `StickExtent` GUARD DOES NOT APPLY HERE, WHICH BOTH FIXTURES SETTLE OUTRIGHT:
        // ```text
        // test_gather_1core   index ["mb"]      N_ mb_ = 3     KERNEL_IDX stickDimOrder_ ["mb"] stickSize_ [32]
        // sdsc_add_paged_l3lu index ["x","y"]   N_ y_  = 2     KERNEL_IDX stickDimOrder_ ["y"]  stickSize_ [32]
        // ```
        // Extents of THREE and TWO against a 32-entry stick. The vendor declares its index sub-stick,
        // on its INNERMOST dim, in both files — so the guard is not describing a hardware requirement
        // for an index, and this is the third instance of it being stronger than the fixtures
        // (`our-stick-extent-guard-is-stronger-than-the-vendors-own-fixtures`).
        //
        // ⛔ AND KEEPING IT WAS NOT THE SAFE CHOICE, WHICH IS WHY THIS CHANGED. The previous rule —
        // "the first paged dim whose extent is a whole multiple of 32" — did not merely refuse the
        // vendor's shapes: on a two-pin declaration it silently picked the WRONG DIM. For an index
        // `["out","mb"]` at a batch of 8 it took `out` (extent 256, a multiple of 32) where the vendor
        // takes the innermost (`mb`), i.e. a different HBM layout for the very table the host stages.
        // A refusal would have been honest; a different layout is an address. So the rule is now the
        // vendor's own, and a sub-stick extent is accepted rather than steered around.
        //
        // ⭐⭐⭐ AND THE STICK DIM IS THE **ENTRY (GATHER) DIM**, WHICH THE C++ ASSERTS DIRECTLY.
        // `dcg/dcg_fe/transfer_compute/transfer_compute.cpp:778-782` (`arrayB` is the index):
        // ```cpp
        // DT_CHECK(myOp->arrayA->dimToStickSize_.count(myOp->gatherScatterDim) == 0);
        // DT_CHECK(myOp->arrayC->dimToStickSize_.count(myOp->gatherScatterDim) == 0);
        // DT_CHECK(myOp->arrayB->dimToStickSize_.count(myOp->gatherScatterDim));
        // DT_CHECK(myOp->arrayB->stickDimOrder_[0] ==
        //          myOp->arrayB->layoutDimOrder_[0]);  // stick should be inner most
        // ```
        // Three requirements in four lines: the index MUST be stickified on the gather dim, the VALUE
        // and OUTPUT must NOT be, and the index's stick dim must be `layoutDimOrder_[0]`. And
        // `layoutDimOrder_` is **innermost-first** — stated on the field itself in three parallel
        // structs (`perfdsc/perfLdsInfo.h:29`, `dsc/dataOpDsc.h:347`,
        // `dsm/translators/sdscToPerfDsc/sdscHelper.cpp:47`: *"idx 0 means innermost"*) and confirmed by
        // the stride arithmetic at `dsc/dsc2.cpp:2971-2979`, where entry `i`'s stride is the product of
        // the entries BEFORE it.
        //
        // `pins()` is sorted by `KernelAxis::layout_rank`, which puts the entry axis ahead of the
        // per-position one — so `first()` is both `layoutDimOrder_[0]` and the gather dim, satisfying
        // all of it at once.
        //
        // ⛔ NOT `last()`. A previous line here took the last pin on the reasoning that "the innermost
        // dim is the LAST of `pins()`" — the opposite of the convention the field's own comment states,
        // and it would have declared `mb` as the stick of an `["out","mb"]` index while dxp asserts the
        // gather dim. Same class of error as the stick-multiple guard it replaced: a plausible layout
        // for the table the host stages, which is an address rather than a build failure.
        let stick = pins.first().map(|&(d, _)| d)?;
        let operand = match pins.len() {
            1 => {
                let layout = [pins[0].0];
                AnyTensorArg::R1(
                    TensorArg::<1>::index_operand(
                        index_name,
                        self.iter.iter_syms(layout),
                        layout,
                        stick,
                        df,
                    )
                    .ok()?
                    // ⭐ THIS OP'S RUN OF THE TABLE — see [`EntryBase`]. Zero for every uncut gather,
                    // which is what `resolve_seg_base` already did with no offset at all.
                    .with_offset(first_entry.entries()),
                )
            }
            2 => {
                let layout = [pins[0].0, pins[1].0];
                AnyTensorArg::R2(
                    TensorArg::<2>::index_operand(
                        index_name,
                        self.iter.iter_syms(layout),
                        layout,
                        stick,
                        df,
                    )
                    .ok()?
                    .with_offset(first_entry.entries()),
                )
            }
            // ⛔ NOT A FALLBACK TO THE CLONE. A third paged dim is a shape neither fixture shows and
            // this cannot invent; declaring nothing is the honest answer, and the caller's `?` turns it
            // into the build error the gathered builder already reports.
            _ => return None,
        };
        // BEFORE the output, so the output slides right and stays last — see the note above on the
        // append that made the index the output.
        self.args.insert(out_idx, operand);
        self.indirect = Some(ia);
        self.indirect
    }

    /// The name of THIS op's own batch axis, if it has one — `Some("y")` when `self.iter` carries
    /// that dim, `None` when it doesn't (`matmul_dims`'s own rule: batch==1 omits the dim entirely,
    /// not merely sizes it 1). The SAME `self.iter` `matmul_dims`/`WorkPlan::divide` already built,
    /// so this can never disagree with the decision that determined whether "y" exists — the ONE
    /// question, asked once, [`Self::attach_fused_epilogue`]'s `broadcast_batch` relies on instead of
    /// making the caller re-derive "is this op batched" (`batch > 1`) in a SECOND place that could
    /// drift out of sync with `matmul_dims`'s own answer. The name is [`YAxis::NAME`], the axis
    /// vocabulary's one spelling, stated in this FOUNDATION module that `matmul/opspec.rs` builds
    /// on.
    pub fn batch_dim_name(&self) -> Option<&'static str> {
        self.iter
            .dims()
            .iter()
            .find(|d| d.dim == crate::wire::Dim::Y)
            .map(|d| d.name())
    }

    /// The number of time-tile trips (1 when not time-tiled). Drives the
    /// `scf.for` bound in `bundle.mlir` and the per-time `out` divisor in
    /// `emit_sdsc`.
    pub fn time(&self) -> u32 {
        self.time_tile.map(|t| t.count()).unwrap_or(1)
    }

    /// The time-tile's trips AND the stick count they divide, as one typed witness — `None`
    /// when the op is not time-tiled (one trip, nothing divided). See [`DividedSticks`].
    pub fn time_divided(&self) -> Option<DividedSticks> {
        self.time_tile.map(|t| t.divided_sticks())
    }
}

impl crate::tape::Tokens for ItDim {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        out.push_str("ItDim { dim: ");
        self.dim.tokens(w, out);
        out.push_str(", size: ");
        self.size.tokens(w, out);
        crate::tape::put!(
            out,
            ", is_reduction: {}, is_stick: {}, df: ",
            self.is_reduction,
            self.is_stick
        );
        self.df.tokens(w, out);
        out.push_str(" }");
    }
}

impl crate::tape::Tokens for OpDims {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("OpDims", out, |w, e| {
            e.push_str("OpDims::of(&[");
            crate::tape::list(&self.dims[..self.len], w, e);
            e.push_str("])");
        });
    }
}

impl SdscFoldSet {
    /// The fold set a bake minted, re-stated as the constant it is.
    pub const fn baked(core_fold: u32, corelet_fold: u32, time_fold: u32) -> SdscFoldSet {
        SdscFoldSet {
            core_fold,
            corelet_fold,
            time_fold,
        }
    }
}

impl crate::tape::Tokens for SdscFoldSet {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        w.shared("SdscFoldSet", out, |_, e| {
            crate::tape::put!(
                e,
                "SdscFoldSet::baked({}, {}, {})",
                self.core_fold,
                self.corelet_fold,
                self.time_fold
            );
        });
    }
}

impl ExUnit {
    /// The unit a bake minted, re-stated as the constant it is.
    pub const fn baked(engine: Engine) -> ExUnit {
        ExUnit(engine)
    }
}

impl crate::tape::Tokens for ExUnit {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        out.push_str("ExUnit::baked(");
        self.0.tokens(w, out);
        out.push(')');
    }
}

impl PageExtent {
    /// The extent a bake minted, re-stated as the constant it is.
    pub const fn baked(positions: u32) -> PageExtent {
        PageExtent(positions)
    }
}

impl crate::tape::Tokens for PageExtent {
    fn tokens(&self, _: &mut crate::tape::TapeWriter, out: &mut String) {
        crate::tape::put!(out, "PageExtent::baked({})", self.0);
    }
}

impl PageLanding {
    /// The landing a bake minted, re-stated as the constant it is.
    pub const fn baked(blocks: u32, block: crate::sdsc_abstract::StickLayout) -> PageLanding {
        PageLanding { blocks, block }
    }
}

impl crate::tape::Tokens for PageLanding {
    fn tokens(&self, w: &mut crate::tape::TapeWriter, out: &mut String) {
        crate::tape::put!(out, "PageLanding::baked({}, ", self.blocks);
        self.block.tokens(w, out);
        out.push(')');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⭐ THE DERIVED STICK WIDTHS ARE THE VENDOR MAP'S OWN ROWS. Every
    /// `ELEMS_PER_STICK` is derived by the device's quotient law (the trait
    /// doc's citation); this pins each derived value against the row the
    /// vendor's own `dataFormatToStickSize` map states
    /// (util/sendefs/sendefs.h:65-72, read on the card pod 2026-11-08):
    /// SEN169_FP16 64.0, IEEE_FP32 32.0, SEN143_FP8 128.0, SENINT8 128.0,
    /// SENUINT32 32.0. A wrong flit size or word length fails HERE, at the
    /// derivation's own pin — the quotient is the device's law, not a
    /// formula that happens to fit.
    #[test]
    fn the_derived_stick_widths_are_the_vendor_map_rows() {
        assert_eq!(<Fp16 as DataFormat>::ELEMS_PER_STICK, 64);
        assert_eq!(<Fp32 as DataFormat>::ELEMS_PER_STICK, 32);
        assert_eq!(<Fp8 as DataFormat>::ELEMS_PER_STICK, 128);
        assert_eq!(<SenInt8 as DataFormat>::ELEMS_PER_STICK, 128);
        assert_eq!(<SenUint32 as DataFormat>::ELEMS_PER_STICK, 32);
    }

    /// Each format's word bytes, elements per stick and `dataFormat_`, as the vendor map states
    /// them (BF16E: the fp16 geometry).
    #[test]
    fn each_format_is_its_word_its_stick_and_its_name() {
        let rows = Df::ALL.map(|df| (df, df.word_length(), df.elems_per_stick(), df.dataformat()));
        assert_eq!(
            rows,
            [
                (Df::Fp16, 2, 64, "SEN169_FP16"),
                (Df::Fp32, 4, 32, "IEEE_FP32"),
                (Df::Fp8, 1, 128, "SEN143_FP8"),
                (Df::SenInt8, 1, 128, "SENINT8"),
                (Df::Bf16, 2, 64, "BF16E"),
                (Df::SenUint32, 4, 32, "SENUINT32"),
            ]
        );
    }

    /// ⭐ THE FRONTEND's LX END IS dbo's OWN RESERVATION, recomputed from the formula's named inputs rather
    /// than read back from the constant. `reserveFrontendLx` (`dbo/src/Transforms/ProgramLayout.cpp:81-98`)
    /// reserves `int64_t(memCapacity * (1 - DXP_LX_FRAC_AVAIL))` per core, where `memCapacity` is
    /// `sysdef.cpp:211`'s `lxCap - 64 * 1024` and `DXP_LX_FRAC_AVAIL` defaults to 0.2. The tracker rounds it
    /// up to 128 bytes. That boundary is the LX landing floor measured on card: stick 12698.
    ///
    /// The `2 * 1024 * 1024` below is a deliberate INDEPENDENT ORACLE — dbo's
    /// own `lxSize` input restated from its source, not a read of
    /// `LX_CAPACITY_BYTES` — so the test recomputes the formula from the
    /// vendor's stated inputs and would catch a wrong table value, not
    /// mirror it.
    #[test]
    fn the_frontend_lx_end_is_dbos_reservation() {
        let lx_cap: u64 = 2 * 1024 * 1024;
        let program_and_debug: u64 = 64 * 1024;
        let lx_avail_frac = 0.2f64;
        let granularity: u64 = 128;
        let mem_capacity = lx_cap - program_and_debug;
        // `int64_t reserved = lx_tracker.memCapacity * (1 - lx_avail_frac);` — truncation toward zero.
        let reserved = (mem_capacity as f64 * (1.0 - lx_avail_frac)).trunc() as u64;
        let end = reserved.div_ceil(granularity) * granularity;
        assert_eq!(end, FRONTEND_LX_END);
        assert_eq!(end, 1_625_344);
        assert_eq!(end / 128, 12_698, "the measured landing floor, in sticks");
        // The named inputs are the constants the formula uses, so a change to either side shows here.
        assert_eq!(LX_CAPACITY_BYTES, lx_cap);
        assert_eq!(LX_TRACKER_CAPACITY_BYTES, mem_capacity);
        assert_eq!(DXP_LX_FRAC_AVAIL, lx_avail_frac);
        assert_eq!(LX_ALLOCATION_GRANULARITY_BYTES, granularity);
    }

    #[test]
    fn stick_extent_rejects_sub_stick() {
        assert!(StickExtent::<Fp16>::new(64).is_ok());
        assert!(StickExtent::<Fp16>::new(384).is_ok());
        assert!(StickExtent::<Fp16>::new(65).is_err()); // not a multiple of 64
        assert!(StickExtent::<Fp16>::new(0).is_err());
        assert_eq!(StickExtent::<Fp16>::new(384).unwrap().stick_count(), 6);
    }

    /// The broadcast/order law's fixture: the five un-ordered marker forms and the canonical spray
    /// pass; the phantom-axis shape (a marked `x` under a stick-moving order) refuses at the arg
    /// and at emission.
    #[test]
    fn the_census_of_broadcast_markers_holds_the_order_law() {
        let dim = |dim: crate::wire::Dim, size: u32, is_stick: bool| ItDim {
            dim,
            size: crate::extent::Extent::lit(size),
            is_reduction: false,
            is_stick,
            df: Df::Fp16,
        };
        let plan3 = WorkPlan::divide(
            &[
                dim(crate::wire::Dim::Mb, 8, false),
                dim(crate::wire::Dim::Out, 64, true),
                dim(crate::wire::Dim::Y, 128, false),
            ],
            crate::device_gen::whole(),
            crate::work::EwDivision::Law.splitter(),
        )
        .expect("a rank-3 plan");
        let row = |name: &str, scale: [Scale; 3], layout: [&'static str; 3]| {
            AnyTensorArg::R3(
                TensorArg::<3>::new(
                    true,
                    name.to_string(),
                    Role::Input,
                    scale,
                    plan3.iter_syms(layout),
                    layout,
                    "out",
                    Allocation::Hbm,
                )
                .expect("a legitimate broadcast row"),
            )
        };
        // The census's five legitimate un-ordered rows, at their own construction forms. The
        // marker with NO stated order — dxp derives strides from the unpermuted frame, where
        // the collapsed dim's read is the vendor's reduced-dim law.
        let rows = [
            // The rmsnorm gamma / vocab-wide x·gamma (`EwOperand`'s mb_broadcast arm).
            row(
                "gamma",
                [Scale::RedNonStick, Scale::Active, Scale::Active],
                ["mb", "out", "y"],
            ),
            // The merged source's vendor reduced-dim row (the spray dim, stride-0 read).
            row(
                "merged",
                [Scale::RedNonStick, Scale::Active, Scale::Active],
                ["mb", "out", "y"],
            ),
            // `EwOperand`'s y-broadcast arm (the tanhsoftcap cap's form).
            row(
                "y_bcast",
                [Scale::Active, Scale::Active, Scale::RedNonStick],
                ["mb", "out", "y"],
            ),
            // The sprayed source in the `[mb, y, out]` order.
            row(
                "sprayed",
                [Scale::Active, Scale::RedNonStick, Scale::Active],
                ["mb", "y", "out"],
            ),
            // The fused-epilogue route: the marker set AFTER construction (`set_scale_for_dim`).
            {
                let mut fused = row("fused", [Scale::Active; 3], ["mb", "out", "y"]);
                fused.set_scale_for_dim("mb", Scale::RedNonStick);
                fused
            },
        ];
        for leg in &rows {
            assert!(
                leg.view().broadcast_order_law().is_ok(),
                "a collapsed dim over the source's own unpermuted frame is the vendor's law"
            );
        }
        // The spray row — the counterexample that refined the law: the marker under the
        // CANONICAL respelling of its own layout (the row dims swap, the stick KEEPS its
        // layout position), `SprayOrder::Outer::device_layout` — the card-proven
        // prompt-mask-add form (`a_y_major_op_takes_one_spray_per_core`).
        let spray_layout = ["y", "mb", "out"];
        let spray = AnyTensorArg::R3(
            TensorArg::<3>::new(
                true,
                "mask".to_string(),
                Role::Input,
                [Scale::RedNonStick, Scale::Active, Scale::Active],
                plan3.iter_syms(spray_layout),
                spray_layout,
                "out",
                Allocation::Hbm,
            )
            .expect("the spray row builds")
            .with_device_order(["mb", "y", "out"])
            .expect("the canonical respelling is a permutation"),
        );
        assert!(
            spray.view().broadcast_order_law().is_ok(),
            "the marker under the canonical respelling — the stick keeps its layout position — \
             is the card-proven spray form"
        );
        // The phantom-axis shape — the fired defect's own input (the deleted expansion op's):
        // a marked `x` the source's frame lacks, PLUS a stated device order.
        let plan4 = WorkPlan::divide(
            &[
                dim(crate::wire::Dim::Mb, 8, false),
                dim(crate::wire::Dim::X, 4, false),
                dim(crate::wire::Dim::Y, 64, false),
                dim(crate::wire::Dim::Out, 128, true),
            ],
            crate::device_gen::whole(),
            |_, _| crate::work_split::Splits::NONE,
        )
        .expect("a rank-4 plan");
        let layout4 = ["mb", "x", "y", "out"];
        let phantom = TensorArg::<4>::new(
            true,
            "w".to_string(),
            Role::Output,
            [
                Scale::Active,
                Scale::RedNonStick,
                Scale::Active,
                Scale::Active,
            ],
            plan4.iter_syms(layout4),
            layout4,
            "out",
            Allocation::Hbm,
        )
        .expect("the arg builds — the gate is at the law, not the constructor")
        .with_device_order(["y", "out", "x", "mb"])
        .expect("the order is a permutation — the law refuses the COMBINATION");
        let phantom = AnyTensorArg::R4(phantom);
        let err = phantom
            .view()
            .broadcast_order_law()
            .expect_err("the phantom shape refuses");
        assert!(
            err.0.contains("rung 29"),
            "the refusal names the measured kill: {}",
            err.0
        );
        // The RANK-4 ROW REVERSAL, stick last — admitted by its card proof (#1439: granite-3.1-8b
        // 142/142 and gemma-4-12b 131/131, byte-identical to the per-slot copies).
        let reversal = AnyTensorArg::R4(
            TensorArg::<4>::new(
                true,
                "reversal".to_string(),
                Role::Input,
                [
                    Scale::Active,
                    Scale::RedNonStick,
                    Scale::Active,
                    Scale::Active,
                ],
                plan4.iter_syms(layout4),
                layout4,
                "out",
                Allocation::Hbm,
            )
            .expect("the reversal row builds")
            .with_device_order(["y", "x", "mb", "out"])
            .expect("a permutation with the stick last"),
        );
        assert!(
            reversal.view().broadcast_order_law().is_ok(),
            "the layout read innermost-first is the card-proven form at rank 4"
        );
        // The UNPROVEN MIDDLE — a row-dim permutation with the stick UNMOVED that is not the
        // layout read innermost-first: the compiler's answer to an unmeasured form is refusal,
        // not assumption. It refuses until it arrives with its own card proof.
        let middle_layout = ["mb", "x", "y", "out"];
        let middle = AnyTensorArg::R4(
            TensorArg::<4>::new(
                true,
                "middle".to_string(),
                Role::Input,
                [
                    Scale::Active,
                    Scale::RedNonStick,
                    Scale::Active,
                    Scale::Active,
                ],
                plan4.iter_syms(middle_layout),
                middle_layout,
                "out",
                Allocation::Hbm,
            )
            .expect("the middle row builds")
            .with_device_order(["x", "y", "mb", "out"])
            .expect("a permutation with the stick unmoved"),
        );
        let err = middle
            .view()
            .broadcast_order_law()
            .expect_err("the unproven middle refuses");
        assert!(
            err.0.contains("unproven"),
            "the refusal names the unproven form: {}",
            err.0
        );
        // And at the one choke point: the emission refuses the op that carries it, whatever
        // route built the arg.
        let output = TensorArg::<4>::new(
            false,
            "expanded".to_string(),
            Role::Output,
            [Scale::Active; 4],
            plan4.iter_syms(layout4),
            layout4,
            "out",
            Allocation::Hbm,
        )
        .expect("the output builds");
        let op = OpSpec::new(
            OpFunc::Identity,
            plan4,
            vec![phantom],
            AnyTensorArg::R4(output),
        )
        .expect("the op builds");
        let folds = SdscFoldSet::new(op.iter.cores_used());
        let err = crate::emit::emit_sdsc("phantom_o1", &op, &folds, None)
            .expect_err("the emission refuses the phantom shape");
        assert!(
            err.0.contains("rung 29"),
            "the choke point names the measured kill: {}",
            err.0
        );
    }

    /// ⭐ A MID-STICK RUN START CANNOT BE BUILT — `covering`'s start half IS the check, with the
    /// IBR law's own text. This is the refusal that fired on the per-J merge form (four 8-entry
    /// runs at entries 0/8/16/24); stated as the type, the run at entry 8 has no spelling at all,
    /// and the kernel fails at the walk naming its source rather than at the emitter.
    #[test]
    fn a_mid_stick_run_start_cannot_be_built() {
        let err = StickRun::covering(8, 8).expect_err("entry 8 is a quarter stick — refused");
        assert!(
            err.contains("a gather run starts at entry 8"),
            "the refusal must name the entry the program stated. Got: {err}"
        );
        assert!(
            err.contains("SenUint32"),
            "the refusal must name the index format whose stick law it enforces. Got: {err}"
        );
        // The other mid-stick starts of the per-J form, so the refusal is the rule and not one
        // lucky number.
        assert!(StickRun::covering(16, 16).is_err());
        assert!(StickRun::covering(24, 8).is_err());
        // And the starts that ARE whole sticks build.
        assert!(StickRun::covering(0, 8).is_ok());
        assert!(StickRun::covering(32, 8).is_ok());
    }

    /// ⭐ A ROW-MAJOR PICK BASE CANNOT BE BUILT — `of_scattered_row` takes the ROW and the
    /// tensor's own row count, so the `2·r` word-offset spelling that read row 0's lanes as
    /// row 1's pick at every width past one (the W=1-hidden b2 defect) has no expression:
    /// only a real row of a real row count goes in, and the scatter law answers the stick.
    #[test]
    fn a_row_major_pick_base_cannot_be_built() {
        // Row r's first stick IS flat stick r at every width — the scatter law.
        for rows in [1u32, 2, 4, 8] {
            for r in 0..rows {
                assert_eq!(
                    EntryBase::of_scattered_row(r, rows),
                    EntryBase::of_sticks(r),
                    "row {r} of a {rows}-row tensor starts at its own flat stick"
                );
            }
        }
        // A row past the tensor's own row count is refused, never wrapped onto
        // another row's sticks — the `2·r` shape dies here at every width > 1.
        let err = std::panic::catch_unwind(|| EntryBase::of_scattered_row(2, 2))
            .expect_err("row 2 of a 2-row tensor is not a row");
        let err = err.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(
            err.contains("scatter law names only real rows"),
            "the refusal must name the scatter law. Got: {err}"
        );
        assert!(std::panic::catch_unwind(|| EntryBase::of_scattered_row(1, 0)).is_err());
    }

    /// ⭐ THE RUN IS THE STICKS THE ENTRIES OCCUPY, NOT THE ENTRIES — the span half of `covering`
    /// is a ceiling, because the consumed count may be short (the vendor's own
    /// `dxp/test/test_gather_1core` runs 3 entries of one stick; an embedding at one token
    /// consumes 1; a cut's short tail consumes part of its last stick). What is never statable is
    /// a fractional stick, in either half.
    #[test]
    fn the_run_spans_whole_sticks_even_when_the_op_consumes_fewer_entries() {
        let per = <SenUint32 as DataFormat>::ELEMS_PER_STICK;
        // The vendor fixture's own shape: 3 entries, one stick.
        let vendor = StickRun::covering(0, 3).unwrap();
        assert_eq!(vendor.sticks(), 1);
        assert_eq!(vendor.entries(), per);
        assert_eq!(vendor.start().sticks(), 0);
        // One entry past the stick boundary spans two.
        let straddle = StickRun::covering(0, per + 1).unwrap();
        assert_eq!(straddle.sticks(), 2);
        assert_eq!(straddle.entries(), 2 * per);
        // A start past the buffer's first word, stick-aligned (an unrolled sweep's `b · BLOCK_N`).
        let later = StickRun::covering(2 * per, 3).unwrap();
        assert_eq!(later.start().sticks(), 2);
        assert_eq!(later.sticks(), 1);
        // The raw door states sticks directly and agrees.
        assert_eq!(later, StickRun::of_sticks(2, 1));
    }

    /// An index operand with nothing to convert names no rows and no sticks — refused rather than
    /// emitting a gather leg with an empty index window.
    #[test]
    fn a_zero_entry_run_is_not_a_run() {
        let err = StickRun::covering(0, 0).expect_err("0 entries — refused");
        assert!(
            err.contains("a gather run covering 0 entries"),
            "the refusal must name the empty covering. Got: {err}"
        );
    }

    /// ⭐ A LEG IS INSIDE THE RUN OR IT IS ANOTHER RUN'S WORDS — the cut computes `k` by the same
    /// arithmetic that knows the bound, so a leg past the span refuses here rather than reading
    /// index sticks the run never declared.
    #[test]
    fn a_gather_leg_must_be_inside_the_run() {
        let run = StickRun::covering(0, 64).unwrap(); // 2 sticks
        let leg0 = run.leg(0).unwrap();
        assert_eq!(leg0, StickRun::of_sticks(0, 1));
        let leg1 = run.leg(1).unwrap();
        assert_eq!(leg1, StickRun::of_sticks(1, 1));
        assert_eq!(leg1.start().entries(), 32);
        let err = run
            .leg(2)
            .expect_err("leg 2 of a 2-stick run — past the span");
        assert!(
            err.contains("gather leg 2 of a run spanning 2 stick(s)"),
            "the refusal must name the leg and the span. Got: {err}"
        );
        assert!(
            err.contains("never declared"),
            "the refusal must say what the leg would read. Got: {err}"
        );
        // A one-stick run has only leg 0 — the uncut gather's whole life.
        let single = StickRun::of_sticks(0, 1);
        assert!(single.leg(0).is_ok());
        assert!(single.leg(1).is_err());
    }

    #[test]
    fn device_tile_layout_matches_torch_spyre() {
        // Confirmed reference value (torch-spyre tests/tensor/test_tensor_layout.py):
        // a 2-D [512,256] fp16 tensor → device_size [4,512,64], stride_map [64,256,1].
        let t = DeviceTileLayout::<Fp16>::new(&["in", "out"], "out", &[512, 256]).unwrap();
        assert_eq!(t.device_size(), vec![4, 512, 64]); // [out/64, in, 64]
        assert_eq!(t.stride_map(), vec![64, 256, 1]); // [stk, out, 1]
        assert_eq!(t.device_bytes(), 4 * 512 * 64 * 2);

        // The per-core multiplier for the split stick dim `out` is the product of the
        // NON-stick extents (= in), NOT in·64 — scratchy folds the 64-elem per_core in
        // separately. The CRITICAL invariant (the factor-64 bug the workflow critic
        // caught): per_core_extent(out) · per_core_stride_elems(out) MUST equal the
        // device tile span prod(device_size[1..]) so a core lands on a tile boundary.
        assert_eq!(t.per_core_stride_elems("out"), 512); // = in, NOT in*64
        let per_core_out = 256 / 4; // out split 4 ways → 64 elems/core (one stick)
        let tile_span: u64 = t.device_size()[1..].iter().product(); // in·64 = 32768
        assert_eq!(
            per_core_out as u64 * t.per_core_stride_elems("out"),
            tile_span
        );

        // q_proj [576,576]: device [9,576,64]; stride 576 (=in); 9 out-tiles.
        let q = DeviceTileLayout::<Fp16>::new(&["in", "out"], "out", &[576, 576]).unwrap();
        assert_eq!(q.device_size(), vec![9, 576, 64]);
        assert_eq!(q.per_core_stride_elems("out"), 576);
        // a core owning 1 out-stick (64) lands at tile t: 64·576 = 36864 elems/tile.
        assert_eq!(64u64 * q.per_core_stride_elems("out"), 576 * 64);

        // Non-stick-multiple stick extent is a cargo-build Err (StickExtent witness).
        assert!(DeviceTileLayout::<Fp16>::new(&["in", "out"], "out", &[576, 100]).is_err());
        // Stick axis absent from layout → Err.
        assert!(DeviceTileLayout::<Fp16>::new(&["in", "out"], "zzz", &[576, 576]).is_err());
    }

    #[test]
    fn workplan_caps_cores_and_sticks() {
        let dims = [
            ItDim {
                dim: crate::wire::Dim::Mb,
                size: crate::extent::Extent::lit(384),
                is_reduction: false,
                is_stick: false,
                df: Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::Out,
                size: crate::extent::Extent::lit(384),
                is_reduction: false,
                is_stick: true,
                df: Df::Fp16,
            },
        ];
        // A splitter that over-subscribes is rejected (witness b).
        let bad = WorkPlan::divide(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            |_, _| {
                crate::work_split::Splits::of(&[
                    (crate::wire::Dim::Mb, 16),
                    (crate::wire::Dim::Out, 4),
                ]) // 64 > 32
            },
        );
        assert!(bad.is_err());
        // A valid split is accepted and ≤32 by type.
        let ok = WorkPlan::divide(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            |_, _| {
                crate::work_split::Splits::of(&[
                    (crate::wire::Dim::Mb, 16),
                    (crate::wire::Dim::Out, 2),
                ]) // 32
            },
        )
        .unwrap();
        assert_eq!(ok.cores_used().get(), 32);
        // A stick dim split beyond its stick count is rejected (≥1 stick/core).
        let sub = WorkPlan::divide(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            |_, _| {
                crate::work_split::Splits::of(&[(crate::wire::Dim::Out, 7)]) // 384 = 6 sticks; 7 > 6
            },
        );
        assert!(sub.is_err());
    }

    #[test]
    fn ex_unit_sealed_by_op() {
        assert_eq!(OpFunc::Matmul.ex_unit().as_str(), "pt");
        assert_eq!(OpFunc::BatchMatmul.ex_unit().as_str(), "pt");
        assert_eq!(OpFunc::Add.ex_unit().as_str(), "sfp");
        assert_eq!(OpFunc::Silu.ex_unit().as_str(), "sfp");
    }

    #[test]
    fn fold_set_is_single_source() {
        let f = SdscFoldSet::new(CoresUsed(32));
        assert_eq!(f.core_fold(), 32);
        assert_eq!(f.corelet_fold(), 1);
        assert_eq!(f.time_fold(), 1);
    }

    /// Build the matmul iteration dims (mb=M, out=N stick, in=K reduction-stick,
    /// x=batch) and a validated WorkPlan with an explicit split, for the
    /// time-tiling tests.
    fn matmul_plan(m: u32, n: u32, k: u32, batch: u32, mb_split: u32, out_split: u32) -> WorkPlan {
        WorkPlan::divide(
            &matmul_dims(m, n, k, batch),
            crate::superdsc_opspec::CoreBudget::whole(),
            |_, _| {
                crate::work_split::Splits::of(&[
                    (crate::wire::Dim::Mb, mb_split),
                    (crate::wire::Dim::Out, out_split),
                ])
            },
        )
        .unwrap()
    }

    /// [`matmul_plan`]'s iteration vocabulary on its own — what
    /// [`WorkPlan::divide_and_time_tile_for_lx`] takes, since it owns the division itself.
    fn matmul_dims(m: u32, n: u32, k: u32, batch: u32) -> [ItDim; 5] {
        [
            ItDim {
                dim: crate::wire::Dim::Mb,
                size: crate::extent::Extent::lit(m),
                is_reduction: false,
                is_stick: false,
                df: Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::Out,
                size: crate::extent::Extent::lit(n),
                is_reduction: false,
                is_stick: true,
                df: Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::In,
                size: crate::extent::Extent::lit(k),
                is_reduction: true,
                is_stick: true,
                df: Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::X,
                size: crate::extent::Extent::lit(batch),
                is_reduction: false,
                is_stick: false,
                df: Df::Fp16,
            },
            ItDim {
                dim: crate::wire::Dim::Y,
                size: crate::extent::Extent::lit(1),
                is_reduction: false,
                is_stick: false,
                df: Df::Fp16,
            },
        ]
    }

    /// The matmul per-core LX residency (a + w + o), fp16 = 2 B, INCLUDING the
    /// batch/x factor. KERNEL `w` is NOT divided by the mb split (it dominates).
    /// `out_per_time` is the per-time slice of the per-core `out` extent.
    fn matmul_resident(plan: &WorkPlan, out_per_time: u32) -> u64 {
        let per_core_mb = plan.per_core_extent(crate::wire::Dim::Mb) as u64;
        let k = plan.extent(crate::wire::Dim::In) as u64;
        let batch = plan.extent(crate::wire::Dim::X) as u64;
        let opt = out_per_time as u64;
        let a = per_core_mb * k * batch * FP16_BYTES;
        let w = k * opt * batch * FP16_BYTES;
        let o = per_core_mb * opt * batch * FP16_BYTES;
        a + w + o
    }

    #[test]
    fn time_tile_ffn_up_proj_tiles_to_multiple_of_64() {
        // FFN up-proj 384×2048×2048 (batch 1). The cost split here is mb16×out2
        // → per_core_mb=24, per_core_out=1024. Full per-core resident:
        //   a = 24*2048*2     = 98_304
        //   w = 2048*1024*2   = 4_194_304   (KERNEL dominates — > USABLE_LX alone)
        //   o = 24*1024*2     = 49_152
        //   resident ≈ 4.34 MiB ≫ 1_677_721 → MUST time-tile.
        let plan = matmul_plan(384, 2048, 2048, 1, 16, 2);
        assert_eq!(plan.per_core_extent(crate::wire::Dim::Out), 1024);
        let tt = plan
            .time_tile_for_lx(matmul_resident, "out")
            .expect("ffn up-proj must tile, not Err")
            .expect("ffn up-proj must need a time-tile (Some)");
        assert!(tt.count() > 1, "time count must be > 1");
        assert_eq!(tt.dim().name(), "out");
        let out_per_time = 1024 / tt.count();
        assert_eq!(
            out_per_time % 64,
            0,
            "out_per_time must be a whole 64-fp16 stick"
        );
        assert!(
            matmul_resident(&plan, out_per_time) <= USABLE_LX_BYTES,
            "per-time tile must fit USABLE_LX ({} B)",
            USABLE_LX_BYTES
        );
        // It is the SMALLEST such time: time-1 (=count/?) would overflow. Verify
        // the previous divisor does NOT fit.
        // out=1024 sticks=16; divisors ascending: 2,4,8,16. w at time=2 is
        // 2048*512*2 = 2_097_152 > USABLE_LX, so time=2 fails; time=4 (out=256):
        // w = 2048*256*2 = 1_048_576, a+o small → fits. Expect count == 4.
        assert_eq!(tt.count(), 4, "smallest fitting time for ffn up-proj is 4");
    }

    #[test]
    fn time_tile_bmm_fits_in_one_trip() {
        // The known-good bmm: M384 N384 K64 batch16, split mb16×out2 →
        // per_core_mb=24, per_core_out=192. Resident (INCLUDING batch):
        //   a = 24*64*16*2   = 49_152
        //   w = 64*192*16*2  = 393_216
        //   o = 24*192*16*2  = 147_456
        //   resident = 589_824 B (≈576 KiB) < 1_677_721 → time = 1 (None).
        let plan = matmul_plan(384, 384, 64, 16, 16, 2);
        assert_eq!(plan.per_core_extent(crate::wire::Dim::Out), 192);
        let resident = matmul_resident(&plan, 192);
        assert_eq!(resident, 589_824, "bmm per-core resident incl. batch");
        assert!(resident < USABLE_LX_BYTES);
        let tt = plan.time_tile_for_lx(matmul_resident, "out").unwrap();
        assert!(
            tt.is_none(),
            "bmm fits LX in one trip — time=1, no TimeTile"
        );
    }

    #[test]
    fn time_tile_impossibly_large_matmul_is_build_err() {
        // An lm_head-scale single core tile that cannot fit even at single sticks:
        // pretend the split leaves per_core_out huge AND K huge so that even
        // out_per_time=64 overflows: w = K * 64 * batch * 2 must exceed USABLE_LX.
        // K=49152, batch=1: w at out=64 = 49152*64*2 = 6_291_456 B ≫ 1.6 MiB → Err.
        let plan = matmul_plan(64, 4096, 49152, 1, 1, 1);
        let r = plan.time_tile_for_lx(matmul_resident, "out");
        assert!(
            r.is_err(),
            "a matmul too big to tile on N alone must be a build Err (DtException-1535 guard), got {r:?}"
        );
    }

    // ── the reduction-split LX repair (`divide_and_time_tile_for_lx`) ──────────────────────────

    /// The residency the LIVE emitter uses (`TileOp::resident_bytes` → `matmul_lx_resident_generic`):
    /// the reduction extent is the PER-CORE one, which is what makes a reduction split a lever on the
    /// per-core tile at all. [`matmul_resident`] above deliberately reads the FULL `in` extent (the
    /// "K is not divided" form the older tests were written against), so it cannot exercise the repair.
    fn matmul_resident_per_core_k(plan: &WorkPlan, out_per_time: u32) -> u64 {
        let per_core_mb = plan.per_core_extent(crate::wire::Dim::Mb) as u64;
        let k = plan.per_core_extent(crate::wire::Dim::In) as u64;
        let batch = plan
            .extent(crate::wire::Dim::X)
            .max(plan.extent(crate::wire::Dim::Y))
            .max(1) as u64;
        let opt = out_per_time as u64;
        per_core_mb * k * batch * FP16_BYTES
            + k * opt * batch * FP16_BYTES
            + per_core_mb * opt * batch * FP16_BYTES
    }

    /// Give every core its own `out` stick-slice and never split `mb` — the live decode-batch policy,
    /// reduced to what these tests need. It HONOURS the core budget it is handed, which is what lets
    /// the repair trade cores away from it.
    fn out_only_splitter(dims: &[ItDim], max_cores: u32) -> crate::work_split::Splits {
        let out = dims
            .iter()
            .find(|d| d.dim == crate::wire::Dim::Out)
            .map_or(1, |d| d.size.get());
        let sticks = (out / 64).max(1);
        let mut s = max_cores.min(sticks).max(1);
        while s > 1 && !sticks.is_multiple_of(s) {
            s -= 1;
        }
        crate::work_split::Splits::of(&[(crate::wire::Dim::Out, s)])
    }

    /// ⭐ granite-3.1-8b fp16 down_proj (k=12800, n=4096) at a TWO-ROW decode batch — the shape that
    /// refused to bake. The control comes first: the cost model's own `out=32` division has NO
    /// time-tile that fits (this is the exact `Err` the build reported), and the repair then places it
    /// with the SMALLEST reduction split that does.
    #[test]
    fn lx_repair_places_granite_8b_down_proj_at_two_decode_rows() {
        let dims = matmul_dims(2, 4096, 12800, 1);

        // CONTROL — without the repair this shape is a build refusal, so the assertions below are
        // measuring the repair and not a plan that fitted all along.
        let unrepaired = WorkPlan::divide(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            out_only_splitter,
        )
        .unwrap();
        assert_eq!(unrepaired.split_of(crate::wire::Dim::Out), 32);
        assert_eq!(
            matmul_resident_per_core_k(&unrepaired, 64),
            1_689_856,
            "the measured per-core resident at one out-stick"
        );
        assert!(
            unrepaired
                .time_tile_for_lx(matmul_resident_per_core_k, "out")
                .is_err(),
            "out-tiling alone must still refuse this shape"
        );

        let (plan, tt) = WorkPlan::divide_and_time_tile_for_lx(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            "out",
            out_only_splitter,
            matmul_resident_per_core_k,
        )
        .expect("the reduction-split repair must place the down_proj");
        assert_eq!(
            plan.split_of(crate::wire::Dim::In),
            2,
            "the SMALLEST reduction split that fits (6400 per core), not a bigger one"
        );
        assert_eq!(plan.per_core_extent(crate::wire::Dim::In), 6400);
        assert_eq!(
            plan.cores_used().get(),
            32,
            "the reduction cores come OUT of the out split — the card stays full"
        );
        let tt = tt.expect("a 6400-deep reduction still needs an out time-tile");
        let out_per_time = plan.per_core_extent(crate::wire::Dim::Out) / tt.count();
        assert!(
            out_per_time.is_multiple_of(64),
            "whole fp16 sticks per trip"
        );
        assert!(
            matmul_resident_per_core_k(&plan, out_per_time) <= USABLE_LX_BYTES,
            "the repaired per-time tile must actually fit LX"
        );
    }

    /// An op the cost model already placed is returned UNTOUCHED — the repair is reachable only from
    /// a refusal, so every bundle that bakes today keeps its division and its trip count.
    #[test]
    fn lx_repair_leaves_a_fitting_op_byte_identical() {
        let dims = matmul_dims(384, 384, 64, 16);
        let fixed = |_: &[ItDim], _: u32| {
            crate::work_split::Splits::of(&[(crate::wire::Dim::Mb, 16), (crate::wire::Dim::Out, 2)])
        };
        let (plan, tt) = WorkPlan::divide_and_time_tile_for_lx(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            "out",
            fixed,
            matmul_resident_per_core_k,
        )
        .expect("the known-good bmm fits");
        assert!(tt.is_none(), "it fitted in one trip before and still does");
        assert_eq!(
            plan.splits(),
            crate::work_split::Splits::of(&[
                (crate::wire::Dim::Mb, 16),
                (crate::wire::Dim::Out, 2)
            ])
        );
        assert_eq!(
            plan.split_of(crate::wire::Dim::In),
            1,
            "no reduction split was introduced"
        );
    }

    /// NEGATIVE CONTROL: a shape whose OUTPUT tile alone busts LX (`per_core_mb · stick · 2` =
    /// 2,097,152 B at mb=16384 unsplit) cannot be rescued by any reduction split, because the
    /// reduction is absent from the output term. It stays a `cargo build` failure — the Stage-2 guard
    /// is narrowed by the repair, not removed — and the message says the ladder was walked.
    #[test]
    fn lx_repair_still_refuses_a_shape_that_needs_k_time() {
        let dims = matmul_dims(16384, 4096, 4096, 1);
        let fixed = |_: &[ItDim], _: u32| Splits::NONE;
        let e = WorkPlan::divide_and_time_tile_for_lx(
            &dims,
            crate::superdsc_opspec::CoreBudget::whole(),
            "out",
            fixed,
            matmul_resident_per_core_k,
        )
        .expect_err("no reduction split can shrink the OUTPUT tile");
        assert!(
            e.0.contains("reduction-core split was also tried"),
            "the refusal must say the reduction ladder was walked, got: {}",
            e.0
        );
        assert!(
            e.0.contains("K-TIME accumulation"),
            "and must name what the shape actually needs, got: {}",
            e.0
        );
    }
}
