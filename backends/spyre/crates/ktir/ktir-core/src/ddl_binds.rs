// SPDX-License-Identifier: Apache-2.0
//! THE DEVICE-FACTS TABLE — one const table, keyed by a TYPED device op,
//! stating every (op, dtype, layout) fact the ladder's lowerings read.
//!
//! The card does not have "an exp op"; it has a DDL `operation_bind` of an
//! opFuncName at a list of data formats, and an op asked for at a format the
//! bind does not list is an op the card was never asked to compute. That
//! fact — and the output-arrangement (layout) fact beside it — is a
//! TARGET-ABI FACT, so it lives here, in the dependency-free core both
//! sides depend on, as ONE table each row of which cites the vendor
//! template and line it was read from:
//!
//! * the TRITON SIDE (`triton-ktir`'s `legalize_types`) reads it at the
//!   RED-stop: an op the card binds at fp32 lowers AS f32 — nothing narrows,
//!   so there is nothing to refuse — exactly the decision the pass's old
//!   inline `FP32_CARD_BINDS` table made, now read through the typed key;
//! * the ARRANGEMENT PROPAGATION (`ktir-superdsc`'s
//!   `element_arrangement`-fed walk) reads each row's arrangement — the
//!   output layout an op carries when both operands are standard — so no
//!   staging rule lives in a match arm (the old `OP_OUTPUT_ARRANGEMENT`
//!   string-keyed table, absorbed here).
//!
//! This commit is the RE-HOMING only: every reader decides exactly what it
//! decided before, and the emitted bundles are byte-identical. The rows the
//! table also carries beyond today's readers — the fp16 census, the reduce
//! family, the converts' binds — are measured facts stated with their
//! citations for the readers that land next (#1142's island collapse and
//! door refusals, the MoE reduce consult): a row no reader reads changes no
//! decision, and a reader that lands reads a row that already exists. The
//! measured defect those readers close: `exp` bound fp32-only in the
//! pointwise family (`unary_parallel.ddl:39`) was collapsed to f16 by an
//! island collapse that never consulted any bind; dxp compiled it, and the
//! card computed a smooth WRONG function (card-gate-1112, run-6 follow-up:
//! max_ulp 6872–13536 against the host f16 chain). Nothing refused, because
//! nothing asked.
//!
//! ⛔ THE FACTS ARE A GENERATION'S, never "the device's" (user, 2026-11-07:
//! spyre gen1 now, gen2 soon). [`DeviceGen`] is the generation type; every
//! row belongs to the generation whose templates it cites (`Gen1` today),
//! and bringing gen2 up means filling in ITS table beside this one with
//! gen2's own citations — never an edit to a gen1 row, never a lowering
//! change. A lowering asks the generation it bakes for; a literal baked
//! into a lowering is a review failure.
//!
//! ⛔ THE OP IS KEYED BY TYPE, never by its string spelling: a typo'd or
//! renamed door key would silently miss every row, read as "no device op",
//! and refuse something the device has. [`DeviceOp`] is the key; the door's
//! string spelling is a PROPERTY of the enum ([`DeviceOp::op_func`]), not a
//! second key. Each side maps its own vocabulary onto `DeviceOp` at its own
//! door; the FACTS are stated once, here.
//!
//! ⛔ EVERY ROW IS A MEASURED FACT, read directly from the vendor templates
//! on the card pod (2026-11-07, `/opt/ibm/spyre/deeptools/share/ddc/`
//! `ddl_templates/`): the citation names the template and line. Nothing is
//! inferred from a composition or from another op's bind.
//!
//! ⛔ ROW COVERAGE IS A COMPILE-TIME FACT, NOT A TEST. Each generation's
//! table is `[DeviceOpRow; DEVICE_OP_COUNT]`, indexed by `op as usize` over
//! the SAME macro token list the enum and [`DeviceOp::ALL`] are generated
//! from, and the TRAIT'S OWN consts pin the table's laws for EVERY
//! generation: key order (entry `i` names `ALL[i]`) and `admitted ⊆ dfs`.
//! A missing row (short array), a duplicate (two entries naming one op), or
//! an op added to the enum without its row is a BUILD ERROR, so the lookups
//! below answer by indexing, never by searching an `Option` out of a slice.
//! An op a generation does not bind is a row with `dfs: &[]` — EMPTY,
//! stated, not absent.

/// A data format a DDL `operation_bind` lists. The doors lower in these
/// only; every other `superdsc_opspec`-style format is refused by the door
/// before this table is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DdlDf {
    /// `SEN169_FP16` — `%type_fp16`.
    Fp16,
    /// `IEEE_FP32` — `%type_fp32`.
    Fp32,
    /// `SEN143_FP8` — `%type_fp8` (float8 e4m3).
    Fp8,
}

/// The element arrangement a value's buffer carries: the order of elements
/// within each 64-element block of the flat word stream. A TYPE, not a
/// string — the ABI fact the arrangement rows state, moved beside the table
/// so the fact and its row live in one place.
///
/// `Dl16ToFp32` is the MEASURED `dl16tofp32` output stagger (2026-10-26,
/// granite-2b fp8, probe-8): when both operands are addressed standard, the
/// convert writes value-exact but lane-permuted output — within each
/// 64-element block, the sixteen 4-lane groups permute by a 1-bit right
/// rotation of the 4-bit group index. The permutation itself (and the
/// staging over it) stays in `ktir-superdsc`'s `element_arrangement`, which
/// re-exports this enum.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ElementArrangement {
    /// Logical lane `i` at buffer position `i` — every buffer the card's ops
    /// address unless a table row says otherwise.
    Standard,
    /// Logical lane `4g + r` at buffer position `4·ror(g) + r` within each
    /// 64-element block — the measured `dl16tofp32` output stagger.
    Dl16ToFp32,
}

/// ⭐ ONE MEASURED INVERSE — `op`, reading an input whose buffer carries `undoes`, writes its output
/// in STANDARD order: the op's own measured lane permutation is the inverse of `undoes`'s, so the
/// two compose to the identity. A generation's rows are its card's measurements of both
/// permutations; a staggered input with no row here composes to no fact the table states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrangementInverse {
    pub op: DeviceOp,
    pub undoes: ElementArrangement,
    pub citation: &'static str,
}

/// ⭐ ONE MEASURED KEEPER — `op`, reading an input whose buffer carries `keeps`, writes its output in
/// that SAME arrangement: the op moves each element lane for lane, so a staggered input's order
/// survives it. A generation's rows are its card's measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArrangementKeeper {
    pub op: DeviceOp,
    pub keeps: ElementArrangement,
    pub citation: &'static str,
}

/// The device family an op is asked in — the layout half of the table's
/// key. The pointwise door, the reduce door and the convert door are three
/// different asks of the card; `max` at the reduce door and `maximum` at
/// the pointwise door are different rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceFamily {
    /// The pointwise doors (`elementwise_df`, `scalar_binary`).
    Pointwise,
    /// The reduce door (`reduce_df`).
    Reduce,
    /// The convert door (`convert`).
    Convert,
    /// The top-k door (`topk.ddl`): a scan of the stick axis keeping `k` slots, and the
    /// by-index keep and mask over a scan's indices.
    TopK,
}

/// The device ops, spelled ONCE: the enum and its exhaustive list [`ALL`]
/// are generated from the same token list, so a variant cannot exist
/// without its list entry — adding one to the invocation extends `ALL` in
/// the same breath. This is the pin: no pattern to arm, no index to
/// renumber, no second list to forget.
macro_rules! device_ops {
    ($($variant:ident),* $(,)?) => {
        /// The variant count, taken from the list itself — no literal to
        /// go stale.
        pub const DEVICE_OP_COUNT: usize = <[&str]>::len(&[$(stringify!($variant)),*]);

        /// A device op, TYPED — the table's key. One variant per opFuncName
        /// the table states a fact for; the door's string spelling is
        /// [`DeviceOp::op_func`], a property, never a second key.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum DeviceOp {
            $($variant,)*
        }

        impl DeviceOp {
            /// Every variant, exactly once, in the spelled order — generated
            /// from the same list as the enum itself, so it cannot go stale.
            pub const ALL: [DeviceOp; DEVICE_OP_COUNT] = [$(DeviceOp::$variant),*];
        }
    };
}

device_ops!(
    // ── the pointwise family
    Add,
    Sub,
    Multiply,
    RealDiv,
    Maximum,
    Minimum,
    Equal,
    Where3,
    Gelu,
    Reciprocal,
    Tanh,
    Abs,
    Neg,
    Silu,
    Exp,
    Sigmoid,
    Sqrt,
    Rsqrt,
    Mish,
    Log,
    Identity,
    // ── the convert family
    AddI32ToI32,
    MulI32ToI32,
    Int32ToFp32,
    Fp32ToInt32,
    Dl16ToFp32,
    Fp32ToDl16,
    Fp8ToDl16,
    Qfp8ch,
    // ── the reduce family
    Sum,
    Mean,
    Max,
    Min,
    AbsMax,
    // ── the top-k family
    TopkIndex,
    TopkValue,
    KeepByIndex,
    MaskByIndex,
);

impl DeviceOp {
    /// The door's own spelling — the `op_func_from_str` key the emitter
    /// spells (`"multiply"`, not the DDL's `"mul"`; `"gelu"`, not
    /// `"gelufwd"`). A property of the op, read at emission; never a lookup
    /// key.
    pub const fn op_func(self) -> &'static str {
        match self {
            DeviceOp::Add => "add",
            DeviceOp::Sub => "sub",
            DeviceOp::Multiply => "multiply",
            DeviceOp::RealDiv => "realdiv",
            DeviceOp::Maximum => "maximum",
            DeviceOp::Minimum => "minimum",
            DeviceOp::Equal => "equal",
            DeviceOp::Where3 => "where3",
            DeviceOp::Gelu => "gelu",
            DeviceOp::Reciprocal => "reciprocal",
            DeviceOp::Tanh => "tanh",
            DeviceOp::Abs => "abs",
            DeviceOp::Neg => "neg",
            DeviceOp::Silu => "silu",
            DeviceOp::Exp => "exp",
            DeviceOp::Sigmoid => "sigmoid",
            DeviceOp::Sqrt => "sqrt",
            DeviceOp::Rsqrt => "rsqrt",
            DeviceOp::Mish => "mish",
            DeviceOp::Log => "log",
            DeviceOp::Identity => "identity",
            DeviceOp::AddI32ToI32 => "addi32toi32",
            DeviceOp::MulI32ToI32 => "muli32toi32",
            DeviceOp::Int32ToFp32 => "int32tofp32",
            DeviceOp::Fp32ToInt32 => "fp32toint32",
            DeviceOp::Dl16ToFp32 => "dl16tofp32",
            DeviceOp::Fp32ToDl16 => "fp32todl16",
            DeviceOp::Fp8ToDl16 => "fp8todl16",
            DeviceOp::Qfp8ch => "qfp8ch",
            DeviceOp::Sum => "sum",
            DeviceOp::Mean => "mean",
            DeviceOp::Max => "max",
            DeviceOp::Min => "min",
            DeviceOp::AbsMax => "absmax",
            DeviceOp::TopkIndex => "topkindex",
            DeviceOp::TopkValue => "topkvalue",
            DeviceOp::KeepByIndex => "keepbyindex",
            DeviceOp::MaskByIndex => "maskbyindex",
        }
    }

    /// The device family this op is asked in.
    pub const fn family(self) -> DeviceFamily {
        match self {
            DeviceOp::Add
            | DeviceOp::Sub
            | DeviceOp::Multiply
            | DeviceOp::RealDiv
            | DeviceOp::Maximum
            | DeviceOp::Minimum
            | DeviceOp::Equal
            | DeviceOp::Where3
            | DeviceOp::Gelu
            | DeviceOp::Reciprocal
            | DeviceOp::Tanh
            | DeviceOp::Abs
            | DeviceOp::Neg
            | DeviceOp::Silu
            | DeviceOp::Exp
            | DeviceOp::Sigmoid
            | DeviceOp::Sqrt
            | DeviceOp::Rsqrt
            | DeviceOp::Mish
            | DeviceOp::Log
            | DeviceOp::Identity => DeviceFamily::Pointwise,
            DeviceOp::AddI32ToI32 | DeviceOp::MulI32ToI32 => DeviceFamily::Pointwise,
            DeviceOp::Int32ToFp32
            | DeviceOp::Fp32ToInt32
            | DeviceOp::Dl16ToFp32
            | DeviceOp::Fp32ToDl16
            | DeviceOp::Fp8ToDl16
            | DeviceOp::Qfp8ch => DeviceFamily::Convert,
            DeviceOp::Sum | DeviceOp::Mean | DeviceOp::Max | DeviceOp::Min | DeviceOp::AbsMax => {
                DeviceFamily::Reduce
            }
            DeviceOp::TopkIndex
            | DeviceOp::TopkValue
            | DeviceOp::KeepByIndex
            | DeviceOp::MaskByIndex => DeviceFamily::TopK,
        }
    }
}

/// One device fact: the op, the data formats the vendor DDL binds it at,
/// the arrangement its output carries when both operands are standard, and
/// the template line the fact was read from.
#[derive(Debug)]
pub struct DeviceOpRow {
    /// The typed device op — the key.
    pub op: DeviceOp,
    /// The formats the bind lists. An op asked at a format not here is
    /// refused by the reader, never silently degraded.
    pub dfs: &'static [DdlDf],
    /// The formats the LADDER ADMITS the op at — the policy half of the row,
    /// beside the vendor fact. `admitted ⊆ dfs` always: a bind that is not
    /// admitted is a measured owner decision (the fp32 log: bound at
    /// unary_parallel.ddl:40, not admitted pending a card cell), and an
    /// admission without a bind is impossible by construction. The
    /// RED-stop (`legalize_types`) reads THIS field, never `dfs`, so "what
    /// the card binds" and "what the ladder lets through" are both table
    /// reads, never a match arm at a reader.
    pub admitted: &'static [DdlDf],
    /// The output arrangement the op carries at standard addressing.
    pub arrangement: ElementArrangement,
    /// The vendor template and line(s) the fact was read from.
    pub citation: &'static str,
}

/// The tensor memory one card holds for the program's buffers, in bytes —
/// the quantity a budget over the card's tensors is spent from and capped
/// at ([`DeviceGen::TENSOR_MEMORY_BYTES`]). A newtype, not a bare count:
/// the value leaves through `get()`, and only a [`DeviceGen`] impl puts
/// one in, at its own `TENSOR_MEMORY_BYTES` const.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct TensorMemoryBytes(u64);

impl TensorMemoryBytes {
    /// State the tensor memory a generation's card holds. Only a
    /// [`DeviceGen`] impl calls this — the one statement per card is its
    /// [`TENSOR_MEMORY_BYTES`](DeviceGen::TENSOR_MEMORY_BYTES) const — and
    /// only this crate holds those impls, so the constructor is private to
    /// it: no other crate can state a card's memory.
    const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The bytes, for the arithmetic that spends them.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A span of device time — the unit a generation's two rates are stated in
/// ([`DeviceGen::HBM_BYTE`], [`DeviceGen::OP_FIXED`]) and a lowering's time is summed in. A
/// newtype, not a bare count: a rate enters through the constructor of the unit it was measured in,
/// and only a [`DeviceGen`] impl states one, so the constructors are private to this crate; every
/// other crate builds a time from the rates alone, by scaling and summing them. The value leaves
/// through `femtos()`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct DeviceTime(u64);

impl DeviceTime {
    /// A rate measured in femtoseconds.
    const fn from_femtos(femtos: u64) -> Self {
        Self(femtos)
    }

    /// A rate measured in nanoseconds.
    const fn from_nanos(nanos: u64) -> Self {
        Self(nanos * 1_000_000)
    }

    /// The time, in femtoseconds.
    pub const fn femtos(self) -> u64 {
        self.0
    }
}

impl core::ops::Add for DeviceTime {
    type Output = DeviceTime;
    fn add(self, other: DeviceTime) -> DeviceTime {
        DeviceTime(self.0 + other.0)
    }
}

/// A time taken `n` times over: a rate times the bytes it is paid on, or an op's time times its
/// launches.
impl core::ops::Mul<u64> for DeviceTime {
    type Output = DeviceTime;
    fn mul(self, n: u64) -> DeviceTime {
        DeviceTime(self.0 * n)
    }
}

impl core::iter::Sum for DeviceTime {
    fn sum<I: Iterator<Item = DeviceTime>>(times: I) -> DeviceTime {
        times.fold(DeviceTime::default(), core::ops::Add::add)
    }
}

/// A chip's core generation as dxp names it (`IsaCoreGen`, `sys-arch-spec/isa/isa.hpp`): the
/// generations of the chips scratchy builds for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CoreGen {
    /// `RCUDD1A_ISA`: Spyre generation 1.
    Rcudd1a,
}

impl CoreGen {
    /// `arch >= RCUDD1A_ISA` (`IsaCoreGen`'s order).
    pub const fn rcudd1a_or_later(self) -> bool {
        match self {
            Self::Rcudd1a => true,
        }
    }

    /// `arch <= RCUDD1A_ISA` (`IsaCoreGen`'s order).
    pub const fn rcudd1a_or_earlier(self) -> bool {
        match self {
            Self::Rcudd1a => true,
        }
    }

    /// `arch >= SEN1P5_ISA` (`IsaCoreGen`'s order).
    pub const fn sen1p5_or_later(self) -> bool {
        match self {
            Self::Rcudd1a => false,
        }
    }
}

/// A device GENERATION. Each generation states its own device facts — the
/// op/dtype/layout table AND the geometry constants below — so a lowering
/// reads them through the generation it bakes for, never as free constants.
/// `Gen1` is today's only implementor; `Gen2` will be a second impl with
/// its own citations, not an edit here.
///
/// A reader cannot drift from the table: the constants are read through
/// these associated consts, so there is no second spelling of a value to
/// get wrong. What is NOT claimed here is a pin against senlib itself —
/// scratchy does not build-depend on senlib-chip, and a module of
/// hand-refreshed senlib literals compared against this table tested the
/// typist, not the silicon ("two literals in one repo"); it is deleted.
/// The one cross-crate pin that compares two things the build actually
/// compiles is `scratchy-target-spyre`'s `runtime.rs`, which const-asserts
/// [`DeviceGen::FLIT_BYTES`] against `flex_rs::control_block_wire::Flits::BYTES`.
/// The follow-up is a direct dependency on senlib-chip's public half once
/// it is CI-fetchable, at which point a senlib change fails the build.
pub trait DeviceGen {
    /// This generation's device-facts table — the one statement of its
    /// card's (op, dtype, layout) facts, read by `legalize_types`
    /// (RED-stop) and the arrangement propagation today; the island
    /// collapse and pointwise-door consults that land next read the same
    /// rows.
    ///
    /// ⛔ THE ARRAY IS THE LAW: `[DeviceOpRow; DEVICE_OP_COUNT]`, one entry
    /// per variant of [`DeviceOp`], IN [`DeviceOp::ALL`] ORDER, indexed by
    /// `op as usize` — never searched. The pin is the trait's own
    /// [`Self::KEY_ORDER_PINNED`] const below, so a missing, duplicated, or
    /// misplaced row is a compile error for EVERY impl of this trait, never
    /// a per-impl assert to remember and never a runtime `None` a caller
    /// has to refuse. An op this generation does not bind is a row with
    /// `dfs: &[]`, never an absent row.
    const DEVICE_OPS: [DeviceOpRow; DEVICE_OP_COUNT];
    /// This generation's measured arrangement inverses ([`ArrangementInverse`]): the compositions of
    /// a staggered input with an op's own stagger that land standard. Read by
    /// [`output_arrangement_over`] alone.
    const ARRANGEMENT_INVERSES: &'static [ArrangementInverse];
    /// This generation's measured arrangement keepers ([`ArrangementKeeper`]): the ops that carry
    /// a staggered input's arrangement through to their output. Read by [`output_arrangement_over`]
    /// alone.
    const ARRANGEMENT_KEEPERS: &'static [ArrangementKeeper];
    /// ⛔ THE KEY-ORDER PIN, EVERY GENERATION'S — the compile-time half of
    /// the table's law, stated ONCE here over [`Self::DEVICE_OPS`]: entry
    /// `i` MUST state the row for `DeviceOp::ALL[i]`, the variant list the
    /// same macro token list generates as the enum itself. A row named for
    /// the wrong op (the duplicate-shadowing case), a missing row (a short
    /// array cannot compile), or a variant added without its row is a BUILD
    /// ERROR — the readers ([`row`] and its twins) read this const, so every
    /// generation is pinned the moment anything asks it, not only the one
    /// whose assert was copied.
    const KEY_ORDER_PINNED: () = {
        let mut i = 0;
        while i < DEVICE_OP_COUNT {
            assert!(
                Self::DEVICE_OPS[i].op as usize == i,
                "a device-facts table entry does not name its own ALL-order op — rows are indexed by op, never searched"
            );
            i += 1;
        }
    };
    /// ⛔ `admitted ⊆ dfs`, EVERY GENERATION'S ROWS — admission is policy
    /// and may only NARROW a bind (the fp32 log: bound, not admitted,
    /// pending a card cell); an admission without a bind would let the
    /// ladder ask the card for an op at a format it was never asked to
    /// compute. Stated once here, over [`Self::DEVICE_OPS`], and read by
    /// the readers beside the key-order pin — a compile error on any impl,
    /// never a runtime test.
    const ADMISSION_NARROWS_ONLY: () = {
        let mut i = 0;
        while i < DEVICE_OP_COUNT {
            let mut a = 0;
            while a < Self::DEVICE_OPS[i].admitted.len() {
                let admitted = Self::DEVICE_OPS[i].admitted[a];
                let mut d = 0;
                let mut bound = false;
                while d < Self::DEVICE_OPS[i].dfs.len() {
                    if Self::DEVICE_OPS[i].dfs[d] as u8 == admitted as u8 {
                        bound = true;
                    }
                    d += 1;
                }
                assert!(
                    bound,
                    "an admitted format is not bound — admission may never widen a bind"
                );
                a += 1;
            }
            i += 1;
        }
    };
    /// The card's compute cores — the count every work plan caps at (one
    /// entry per core on the gather's index stick; `CoreBudget` in the work
    /// planner). The frontend's default core count is the SAME fact.
    const CORES: u32;
    /// Corelets per compute tile.
    const CORELETS: u32;
    /// Per-core LX scratchpad, in bytes.
    const LX_CAPACITY_BYTES: u64;
    /// How many write-done sids a card holds.
    const MAX_SIDS: u32;
    /// The widest single p2p message, in bytes — a longer send is a run of
    /// messages.
    const RDMA_MESSAGE_CAP_BYTES: u64;
    /// Segments of the executor's packed-segment model.
    const NUM_SEGMENTS: usize;
    /// The bytes one segment may hold.
    const MAX_SEGMENT_BYTES: u64;
    /// The device page a resident weight region's base staggers by: the weights stream fastest when
    /// their base is an ODD multiple of this page, and a region begins on whichever of its first two
    /// such pages is odd (`scratchy_spyre_bundle::WeightWindow`).
    const WEIGHT_STAGGER_BYTES: u64;
    /// The tensor memory this card holds for the program's buffers, in
    /// bytes — the LPDDR left after the program regions are reserved. The
    /// ceiling a budget over the card's tensors is spent from, carried as
    /// [`TensorMemoryBytes`], never a bare count.
    const TENSOR_MEMORY_BYTES: TensorMemoryBytes;
    /// One flit, in bytes — the unit every CB address and length field
    /// counts in, and (by the device's own stick law) the width of every
    /// format's stick: elems per stick = `FLIT_BYTES / element size`.
    const FLIT_BYTES: u64;
    /// The width, in bits, of the L3 load/store units' EAR register — the mutable part of an L3
    /// address. A data transfer's mutable span may reach `2^L3_EAR_BITS` sticks of its elements
    /// before the descriptor overflows the register.
    const L3_EAR_BITS: u32;
    /// The bytes one core's share of an elementwise op may carry before another core pays for
    /// itself. A descriptor's fixed cost grows with the cores it is spread over while its byte cost
    /// is flat for a few KiB a core, so a free elementwise division spends one core per this many of
    /// the bytes the op moves (`ktir-superdsc`'s `CoreBudget::for_bytes`).
    const BYTES_PER_CORE: u64;
    /// The time one byte of HBM costs an op over the whole machine, read or written alike — the
    /// slope of a plain op's time over the bytes it moves. One of the two device rates a lowering's
    /// time is priced by (`ktir-superdsc`'s `device_time`).
    const HBM_BYTE: DeviceTime;
    /// The time an op costs the card beside its bytes, over the whole machine — the intercept of the
    /// same line. The other of the two device rates (`device_time`).
    const OP_FIXED: DeviceTime;
    /// The fewest cores a FLOP-heavy matmul (`macs ≥ 2^20`) may be split onto — the floor the
    /// windowed drop test, guard #11 and the bridge's floor test share.
    const UTIL_FLOOR_CORES: u32;
    /// This generation's `dl16tofp32` lane permutation:
    /// `DL16TOFP32_PERMUTATION[i]` is the buffer position logical lane `i`
    /// of a 64-element block occupies in a staggered buffer. A const
    /// table, not a derivation — the staging over it lives in
    /// `ktir-superdsc`'s `element_arrangement`.
    const DL16TOFP32_PERMUTATION: [u8; 64];
    /// This generation's `fp8todl16` octile law: the widen lands each 128-lane float8 stick as
    /// two 64-lane f16 sticks, and output octile `o` of the sixteen 8-lane octiles those two hold
    /// holds input octile `FP8TODL16_OCTILES[o]`. A const table, not a derivation — the staging
    /// that undoes it lives in `ktir-superdsc`'s `element_arrangement`.
    const FP8TODL16_OCTILES: [u8; 16];

    /// The top of each core's LX that dxp keeps for program and debug data:
    /// dxp tracks `LX_CAPACITY_BYTES - LX_PROGRAM_RESERVE_BYTES` per core.
    const LX_PROGRAM_RESERVE_BYTES: u64;
    /// One corelet's L0, in bytes.
    const L0_BYTES: u64;
    /// One corelet's L0 scale buffer, in bytes (none on gen1).
    const L0_SCALE_BYTES: u64;
    /// PT rows per corelet: each has its own ARF, IRF and XRF.
    const PT_ROWS: u32;
    /// The core generation dxp builds the chip's `SenSystemDef` for (`IsaCoreGen`), which its
    /// scheduler reads (`L3DlOpsScheduler::setLxBufferType`).
    const CORE_GEN: CoreGen;
    /// The register files dxp's scheduler allocates from, one of each per
    /// corelet (per PT row for the PT ones).
    const SFP_LRF: RegFile;
    const SFP_STATE: RegFile;
    const PE_LRF: RegFile;
    const PE_STATE: RegFile;
    const PT_ARF: RegFile;
    const PT_IRF: RegFile;
    const PT_XRF: RegFile;
    const LXLU_SCALE: RegFile;
    /// The most sticks one L3 load or store request moves (`l3BurstSize`).
    const L3_BURST_STICKS: u32;
    /// The most sticks one LX load or store request moves (`lxBurstSize`).
    const LX_BURST_STICKS: u32;
    /// The most sticks one L0 load or store request moves (`l0BurstSize`).
    const L0_BURST_STICKS: u32;
    /// The largest trip count one loop count register holds (`maxLoopCountPerLCCR`).
    const MAX_LOOP_COUNT: u64;
    /// PT columns per row (`numPTCols`).
    const PT_COLS: u32;
    /// SIMD lanes per PT (`numSimdPerPT`).
    const SIMD_PER_PT: u32;
    /// The slices of a stick (`numSlicesPerStick`).
    const SLICES_PER_STICK: u32;
    /// Sub-SIMD lanes per SIMD lane, by the format a matmul computes in (`numSubSimdPerPT`).
    const SUB_SIMD_PER_PT: SubSimd;
    /// The core clock, in GHz (`coreFreq`).
    const CORE_GHZ: f64;
    /// HBM bandwidth, in GB/s (`hbmBw`).
    const HBM_GBPS: f64;
    /// The largest group id a group tag register names (`maxGroupID`): the group a multicast L3
    /// load is tagged with.
    const MAX_GTR_GROUP_ID: u32;
    /// The group tag registers of an L3 load or store unit
    /// (`regInfoPerUnit.at(L3LU|L3SU).at(RegType::GTR).maxNum`).
    const L3_GTR_REGS: u32;
    /// The bits of an L3 load or store unit's immutable address register, counted in sticks
    /// (`regInfoPerUnit.at(L3LU|L3SU).at(RegType::EBR).bitSize`).
    const L3_EBR_BITS: u32;
}

/// Sub-SIMD lanes per SIMD lane of a PT, by the format it computes in (`numSubSimdPerPT`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SubSimd {
    pub fp16: u32,
    pub int8: u32,
    pub fp8: u32,
}

/// A register file: how many registers, each this many bits wide. dxp sizes
/// a register file's tracker as `registers * bits` and allocates whole
/// registers (`bits` at a time).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegFile {
    pub registers: u32,
    pub bits: u32,
}

/// Spyre generation 1 — the card this tree bakes today.
pub struct Gen1;

/// The generation this tree bakes for — the ONE name the bake's readers
/// hold. It is [`Chip`], the feature-named selection: `Gen1` is spelled
/// here alone; gen2 lands as a second [`DeviceGen`] impl with its own
/// table and constants, and a `snt2p0`-style feature row moves `Chip` (and
/// so this alias) to it — a one-line change in one place, not a grep.
pub type Baked = Chip;

/// Elements of `word_bytes` each in one stick of the baked generation: its flit over the word
/// (`getNumElemsInStick = (STICK_BYTESIZE << 3) >> bitWidth`, the stick law on
/// [`DeviceGen::FLIT_BYTES`]).
pub const fn stick_elems(word_bytes: u64) -> u32 {
    (<Baked as DeviceGen>::FLIT_BYTES / word_bytes) as u32
}

/// The width a row top-k's `k` slots land at, `k` at whole sticks, when the device top-k pair
/// ([`DeviceOp::TopkIndex`], [`DeviceOp::TopkValue`]) lowers `k` slots over `candidates` of
/// `word_bytes` each: the candidates whole sticks holding at least that width, and `k` on a ring
/// of the cores ([`topk_ring`]). The pair scans a candidate axis that is not the stick and writes
/// its slots with the tokens on the stick, so a row top-k transposes whole sticks of both extents
/// there and back, its `k` slots padded to the landing width. `None` is a top-k the pair does not
/// lower.
pub fn topk_slots(candidates: u32, k: u32, word_bytes: u64) -> Option<u32> {
    let width = stick_padded(k, word_bytes)?;
    (stick_padded(candidates, word_bytes)? == candidates
        && width <= candidates
        && topk_ring(k, <Baked as DeviceGen>::CORES).is_some())
    .then_some(width)
}

/// The most slots one core of a `topk.ddl` ring holds, AS THIS CRATE STAGES IT: 1. The emitter pins
/// the template's datastage minimum on the k dim at ONE slot (the vendor pair fixtures' per-core
/// geometry, `emit_sdsc_tiled`'s datastage law), so a core holding more runs past its staging.
/// MEASURED on the card (2026-12-03): the pair at 8 slots on a ring of 8 and the by-index
/// keep at 8 on 8 are element-exact; the pair at 8 on a ring of 2 (4 a core) and at 64 on 8 (8 a
/// core) return slot 0 alone right (`topk_probe 64 8`, `topk_probe 128 64`, `keep_probe`).
/// torch-spyre runs up to 4 a core (`TOPK_MAX_K_PER_CORE`, `work_division_constraints.py:774`)
/// with a datastage of its own; that is the staging this crate does not state.
pub const TOPK_SLOTS_PER_CORE: u32 = 1;

/// The ring a `topk.ddl` op runs `slots` slots on within `cores`: the smallest divisor of the
/// slots that leaves at most [`TOPK_SLOTS_PER_CORE`] a core (torch-spyre's choice for the
/// by-index ops, which leaves the most cores to the token instances). `None` when no ring of at
/// most `cores` does.
pub fn topk_ring(slots: u32, cores: u32) -> Option<u32> {
    (1..=cores.min(slots)).find(|d| slots.is_multiple_of(*d) && slots / d <= TOPK_SLOTS_PER_CORE)
}

/// ⭐ THE COLUMN BLOCKS A GATHERED CONTRACTION'S BLOCKS ARE READ IN — `s` whole-stick column blocks
/// of each `[k, n]` block of `word_bytes` elements, when its `entries` entries, one a core (the
/// device's token-plane gathered contraction), leave cores idle: the most `s` dividing `n`'s sticks
/// that `entries · s` cores hold. Each column block of a block stick-blocked on `n` is itself a
/// `[k, n / s]` stick-blocked block, contiguous, so entry `e · s + q` reads block `q` of entry
/// `e`'s block where it lies. `None` when the entries already hold the cores or `n`'s sticks have no
/// such division.
///
/// MEASURED on the card (2026-12-06, one gathered contraction 512 times in one launch):
/// `[704, 2816]` blocks at 8 entries ~0.40 ms (8 cores), as 32 `[704, 704]` blocks ~0.27–0.30 ms.
pub fn gathered_column_blocks(entries: u32, n: u32, word_bytes: u64) -> Option<u32> {
    let stick = stick_elems(word_bytes);
    let cores = <Baked as DeviceGen>::CORES;
    if entries == 0 || !n.is_multiple_of(stick) {
        return None;
    }
    let sticks = n / stick;
    (2..=sticks)
        .filter(|d| {
            sticks.is_multiple_of(*d) && entries.checked_mul(*d).is_some_and(|c| c <= cores)
        })
        .max()
}

/// ⭐ THE WIDTH A GATHERED CONTRACTION'S `n` IS BOUND AT — of the whole-stick widths at or past
/// `n`, the one whose [`gathered_column_blocks`] leave the fewest sticks a core (a width with no
/// blocks is one block), and of those the narrowest. A core streams its block's sticks, so the
/// slowest core's sticks are the contraction's time; columns past `n` are zero weights, which a
/// contraction makes inert. An `n` of a prime count of sticks (eleven) that its entries leave cores
/// idle at binds one stick past it (twelve, in four blocks of three at eight entries).
///
/// The search ends at twice `n`'s sticks: the narrowest width of `s` blocks of `p` sticks covering
/// `n`'s `t` sticks is `s · ⌈t / s⌉ < t + s`, and `s ≤ t` (`s` divides the width's sticks, and
/// more blocks than `t` would leave a core one stick, which `t` sticks in `t` blocks already does).
/// `None` for an empty axis or no entries.
pub fn gathered_column_width(entries: u32, n: u32, word_bytes: u64) -> Option<u32> {
    let stick = stick_elems(word_bytes);
    if entries == 0 {
        return None;
    }
    let sticks = stick_padded(n, word_bytes)? / stick;
    let per_core = |w: u32| w / gathered_column_blocks(entries, w * stick, word_bytes).unwrap_or(1);
    (sticks..=2 * sticks)
        .min_by_key(|&w| (per_core(w), w))
        .map(|w| w * stick)
}

/// `logical` elements of `word_bytes` each at whole sticks — the storage an axis occupies.
/// `None` for an empty axis, which occupies no stick.
pub fn stick_padded(logical: u32, word_bytes: u64) -> Option<u32> {
    let stick = stick_elems(word_bytes);
    (logical > 0).then(|| logical.div_ceil(stick) * stick)
}

/// The chip this build bakes for, named by its feature — `snt1p0` is Spyre
/// generation 1, [`Gen1`]. THE ONE SELECTION: a build that names no chip
/// does not compile (the `compile_error!` beside this), the law senlib-rs
/// holds for flex-rs — whose same-named feature `backends/spyre-hw`'s
/// workspace row already turns on, and whose meeting with this one the
/// card crate states. Forwarded up the chain the way `tp-N` is:
/// `scratchy-target-spyre` → its compiler → its models → the spyre-hw
/// worker and CLI.
#[cfg(feature = "snt1p0")]
pub type Chip = Gen1;

// The chip's facts are compile-time facts: a build that names no chip has
// none, and a default chip would be a silently wrong one.
#[cfg(not(feature = "snt1p0"))]
compile_error!(
    "this build names no spyre chip: name one with the `snt1p0` feature \
     (ktir-core's, forwarded by scratchy-target-spyre and every crate above \
     it, the way `tp-N` is forwarded)"
);

/// Gen1's own constants — the chip is the type of its constants, so the
/// LPDDR facts sit beside the trait impl that derives from them, read as
/// `Gen1::` (or `Self::` inside the impl), never as free module consts.
impl Gen1 {
    /// snt1p0's LPDDR as flex-rs carves it: the card's 112 GiB split into
    /// this many equal regions — flex-rs's `allocator::DEFAULT_MAX_REGIONS`.
    const LPDDR_REGIONS: u64 = 7;

    /// Of [`Self::LPDDR_REGIONS`], the regions flex-rs reserves for program
    /// memory — its `allocator::DEFAULT_NUM_PROGRAM_REGIONS`.
    const LPDDR_PROGRAM_REGIONS: u64 = 1;
}

impl DeviceGen for Gen1 {
    /// GEN1'S ONE MEASURED INVERSE: the narrow-back over the widen's stagger. Both permutations are
    /// card measurements of the same 8-byte input-group map in opposite directions — the
    /// `dl16tofp32` widen a 1-bit right rotation of the group index (probe-8, granite-2b fp8,
    /// 2026-10-26), the `fp32todl16` narrow the 1-bit left rotation (convert-probe, 2026-11-07,
    /// element-exact at [256,2048] and [1,2048]) — so a narrow reading a widened buffer writes
    /// standard order.
    const ARRANGEMENT_INVERSES: &'static [ArrangementInverse] = &[ArrangementInverse {
        op: DeviceOp::Fp32ToDl16,
        undoes: ElementArrangement::Dl16ToFp32,
        citation: "dl16tofp32 ror (probe-8, 2026-10-26) ∘ fp32todl16 rol (convert-probe, \
                   2026-11-07): inverse rotations of one group index",
    }];
    /// GEN1'S ONE MEASURED KEEPER: the integer cast moves its fp32 input lane for lane — over a
    /// standard input it writes standard, over the widen's stagger it writes that stagger, both
    /// element-exact (`convert_lanes_probe`, 2026-12-03, `[2, 64]`).
    const ARRANGEMENT_KEEPERS: &'static [ArrangementKeeper] = &[ArrangementKeeper {
        op: DeviceOp::Fp32ToInt32,
        keeps: ElementArrangement::Dl16ToFp32,
        citation: "fp32toint32 over dl16tofp32's output (convert_lanes_probe widen_int, \
                   2026-12-03): the widen's stagger, element-exact",
    }];
    /// GEN1'S TABLE. Every row cites the gen1 vendor templates (read on the
    /// card pod, 2026-11-07) and line; an op gen1 does not bind is a row
    /// with `dfs: &[]` — stated, never absent.
    const DEVICE_OPS: [DeviceOpRow; DEVICE_OP_COUNT] = [
        // ── broadcast_ops.ddl — the two-tensor pointwise family, every row
        //    bound at BOTH fp16 and fp32.
        DeviceOpRow {
            op: DeviceOp::Add,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:25 add [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Sub,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:26 sub [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Multiply,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:27 mul [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::RealDiv,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:44 realdiv [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Maximum,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:45 maximum [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Minimum,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:46 minimum [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Equal,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:41 equal [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Where3,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:36 where3 [%type_fp16, %type_fp32], 3 inputs; :291-296 \
                   NOTEQUAL(inp1, 0) into the state reg, then SELECT(state, inp2, inp3)",
        },
        // ── unary_parallel.ddl — the one-input family, most rows bound at both
        //    formats (the fp32 rows ride an internal tensor).
        DeviceOpRow {
            op: DeviceOp::Gelu,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:26 gelufwd [%type_fp16] (FEST) / :27 \
                   gelufp32 [%type_fp32] with an interim tensor — TWO recipes",
        },
        DeviceOpRow {
            op: DeviceOp::Reciprocal,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:30 reciprocal [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Tanh,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:34 tanh [%type_fp16] (FEST, two \
                   interims) / :35 tanhfp32 [%type_fp32] with an interim \
                   tensor — TWO recipes",
        },
        DeviceOpRow {
            op: DeviceOp::Abs,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:36 abs [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Neg,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:37 neg [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Silu,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:38 silu [%type_fp16, %type_fp32]",
        },
        // ⭐ THE ROW THIS TABLE EXISTS FOR: the pointwise family binds `exp` at
        // FP32 ALONE. The PIPELINE family binds an fp16 exp (`unary_pipeline.ddl:19`,
        // FEST-based, `exp.smc`: "THIS IMPLEMENTATION IS FP32 SPECIFIC (ICVT
        // changes imm)" on the parallel form), and that pipeline bind does not
        // serve the pointwise door: MEASURED on card (card-gate-1112 run-6
        // follow-up), an exp collapsed to f16 and emitted through this door
        // compiled clean and computed a smooth wrong function — max_ulp
        // 6872–13536 against the host f16 chain, E(0)≈e^0.5, log-slope→0.63. So
        // the fp16 pipeline bind is NOT an fp16 bind of this door's op, and the
        // row states the parallel family's alone.
        DeviceOpRow {
            op: DeviceOp::Exp,
            dfs: &[DdlDf::Fp32],
            admitted: &[DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:39 exp [%type_fp32] — fp32 ONLY; the \
                   unary_pipeline.ddl:19 fp16 exp is a FEST form this door \
                   does not instantiate (measured wrong on card, cg1112)",
        },
        DeviceOpRow {
            op: DeviceOp::Sigmoid,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:42 sigmoid [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Sqrt,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:43 sqrt [%type_fp16, %type_fp32]",
        },
        DeviceOpRow {
            op: DeviceOp::Rsqrt,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:44 rsqrt [%type_fp16, %type_fp32]",
        },
        // ── unary_pipeline.ddl — the FEST pipeline family. Mish is fp16
        //    ALONE because the template says so in its own words ("not
        //    possible in fp32 (FEST hardware limitation)"). Log binds BOTH:
        //    its fp16 is the pipeline bind, and an fp32 PARALLEL bind exists
        //    (unary_parallel.ddl:40). The row states the template fact; the
        //    POLICY — f32 log not admitted, main's decision, no card cell
        //    yet — lives at the reader that holds it (the RED-stop in
        //    legalize_types names it), never as a falsified bind here.
        DeviceOpRow {
            op: DeviceOp::Mish,
            dfs: &[DdlDf::Fp16],
            admitted: &[DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "unary_pipeline.ddl:21 mish [%type_fp16] — not possible in \
                   fp32 (FEST hardware limitation)",
        },
        DeviceOpRow {
            op: DeviceOp::Log,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            // ⭐ THE ONE ROW WHERE ADMISSION NARROWS THE BIND — the policy,
            // stated as the row's own data: the
            // fp32 PARALLEL bind exists (unary_parallel.ddl:40) but no card
            // cell has admitted it, and main refused f32 log. A card cell
            // that measures the parallel form widens THIS field, never dfs.
            admitted: &[DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "unary_pipeline.ddl:22 log [%type_fp16] (PE+SFP \
                   pipeline) / unary_parallel.ddl:40 log [%type_fp32] \
                   (parallel)",
        },
        // The byte move. Its bind states NO type list — it moves bytes at every format — so it is
        // bound at both float formats the pointwise family states, and admitted at both: a byte
        // move computes nothing a format could get wrong.
        DeviceOpRow {
            op: DeviceOp::Identity,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:45 identity [] over %inptensor_shuf -> %outtensor_shuf \
                   (a byte move at any format; :46 shuffle is its alias)",
        },
        // ── the integer broadcast ops — the MoE lanes chain's own rows (the
        //    i32 mul/add). Bound in fp32 MODE over uint32 tensors, the value
        //    casts' reading: the type list names the MODE, the tensor roles
        //    carry the integer data.
        DeviceOpRow {
            op: DeviceOp::AddI32ToI32,
            dfs: &[DdlDf::Fp32],
            admitted: &[DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:28 addi32toi32 [%type_fp32] \
                   (uint32 tensors in and out)",
        },
        DeviceOpRow {
            op: DeviceOp::MulI32ToI32,
            dfs: &[DdlDf::Fp32],
            admitted: &[DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "broadcast_ops.ddl:30 muli32toi32 [%type_fp32] \
                   (uint32 tensors in and out)",
        },
        // ── the value casts, for the RED-stop's projection (`arith.sitofp` from
        //    an IEEE_INT32 input). Not pointwise-door ops; they ride the convert
        //    lowering. Bound fp32 alone, keyed on the DDL's own opFuncName.
        DeviceOpRow {
            op: DeviceOp::Int32ToFp32,
            dfs: &[DdlDf::Fp32],
            admitted: &[DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:50 int32tofp32 [%type_fp32] (IEEE_INT32 in)",
        },
        DeviceOpRow {
            op: DeviceOp::Fp32ToInt32,
            dfs: &[DdlDf::Fp32],
            admitted: &[DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "unary_parallel.ddl:51 fp32toint32 [%type_fp32] (IEEE_INT32 out)",
        },
        // ── the dl16 converts. The stagger row: the WIDEN's output is measured
        //    lane-permuted at standard addressing (probe-8, granite-2b fp8,
        //    2026-10-26) — the arrangement fact the propagation reads, cited to
        //    the card measurement because the DDL does not state it. The
        //    NARROW-BACK (`fp32todl16`) is ALSO MEASURED — the inverse stagger,
        //    shift −1 (convert-probe on the card, 2026-11-07: element-exact at
        //    [256,2048] and [1,2048], legs 1 and 2) — but main's arrangement
        //    table stated NO row for it, so the propagation stages it Standard;
        //    this row keeps main's behavior (Standard) with the measured fact
        //    recorded in its citation, and moving the arrangement field to the
        //    measured inverse stagger is the Z4 solve's own PR, where the
        //    staging over it lands with it.
        DeviceOpRow {
            op: DeviceOp::Dl16ToFp32,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Dl16ToFp32,
            citation: "quantization_double_pad.ddl:58 dl16tofp32 — a \
                   TYPELESS bind ([]) states no type list; the dtypes are \
                   the CARD's (probe-8, 2026-10-26: fp16 in / fp32 out, the \
                   lane stagger measured there)",
        },
        DeviceOpRow {
            op: DeviceOp::Fp32ToDl16,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "quantization_double_pad.ddl:59 fp32todl16 — a \
                   TYPELESS bind ([]) states no type list; the dtypes are \
                   the CARD's (convert-probe, 2026-11-07: fp32 in / fp16 \
                   out, element-exact at [256,2048] and [1,2048]). The \
                   inverse stagger MEASURED — shift −1, \
                   convert-probe 2026-11-07, element-exact at [256,2048] and \
                   [1,2048]; main stages it Standard, so this row keeps main's \
                   behavior, and moving it is the Z4 solve's PR",
        },
        DeviceOpRow {
            op: DeviceOp::Fp8ToDl16,
            dfs: &[DdlDf::Fp8, DdlDf::Fp16],
            admitted: &[DdlDf::Fp8, DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "quantization_double_pad.ddl:60 fp8todl16 — a TYPELESS bind ([]); \
                   %inp_tensor is [%type_fp16, %type_fp32, %type_fp8] (:42-43) and the output \
                   %output_fp16_tensor [%type_fp16] (:51): fp8 in, fp16 out. The upcast twin \
                   of dl16tofp32 (%chupcast_ops, :98; one fp8 stick SHUFFLEd into two fp16 \
                   sticks, :315-321). Its input is the QFP8CH in-stick order qfp8ch writes, so \
                   its fp16 output is standard",
        },
        DeviceOpRow {
            op: DeviceOp::Qfp8ch,
            dfs: &[DdlDf::Fp16, DdlDf::Fp8],
            admitted: &[DdlDf::Fp16, DdlDf::Fp8],
            arrangement: ElementArrangement::Standard,
            citation: "qfp8ch — f16 in, SEN143_FP8 out: the W8A8 activation quantizer's convert \
                   (`emit::convert_dtypes`' own row, `fq_afp8_op`). Its output is the QFP8CH \
                   in-stick order the fp8todl16 row reads, so the widen of it is standard; \
                   card-proven by the kv_fp8_round_trip leg (qfp8ch, the scatter and fp8todl16 \
                   return the pattern bit-exact)",
        },
        // ── summeanmaxexx2.ddl / summeanmaxexx2_fp32.ddl — the reduce family,
        //    every combiner bound at BOTH formats (the fp16 template's stick
        //    binds and the fp32 template's alike; the two files' rows are
        //    line-for-line twins). THE MoE ROW: the i32 max composition's middle
        //    leg — the fp32 max reduce over the widened lanes — is this table's
        //    `Max` row, not a hand-written arm.
        DeviceOpRow {
            op: DeviceOp::Sum,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "summeanmaxexx2.ddl:38 sum (stick) / :39 sumnonstick; \
                   summeanmaxexx2_fp32.ddl:39 / :40",
        },
        DeviceOpRow {
            op: DeviceOp::Mean,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "summeanmaxexx2.ddl:41 mean (stick) / :42 meannonstick; \
                   summeanmaxexx2_fp32.ddl:42 / :43",
        },
        DeviceOpRow {
            op: DeviceOp::Max,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "summeanmaxexx2.ddl:44 max (stick) / :45 maxnonstick; \
                   summeanmaxexx2_fp32.ddl:45 / :46",
        },
        DeviceOpRow {
            op: DeviceOp::Min,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "summeanmaxexx2.ddl:47 min (stick) / :48 minnonstick; \
                   summeanmaxexx2_fp32.ddl:48 / :49",
        },
        DeviceOpRow {
            op: DeviceOp::AbsMax,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16, DdlDf::Fp32],
            arrangement: ElementArrangement::Standard,
            citation: "summeanmaxexx2.ddl:53 absmax (stick) / :54 absmaxnonstick; \
                   summeanmaxexx2_fp32.ddl:54 / :55",
        },
        // ── topk.ddl — a scan of a NON-stick axis into `k` slots, descending, a STABLE insertion
        //    (ties keep the lower index, :217-229), and the by-index keep and mask over a scan's
        //    output. Bound at fp16 and fp32 (:35-38). The pair is admitted at fp16, the format the
        //    card measured it at: `torch.topk`'s order, element-exact (`topk_probe`,
        //    2026-12-03). The by-index pair and fp32 await a card cell of their own
        //    (the fp32 `log` precedent).
        DeviceOpRow {
            op: DeviceOp::TopkIndex,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "topk.ddl:35 topkindex [%type_fp16, %type_fp32]; card: topk_probe 2026-12-03",
        },
        DeviceOpRow {
            op: DeviceOp::TopkValue,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "topk.ddl:36 topkvalue [%type_fp16, %type_fp32]; card: topk_probe 2026-12-03",
        },
        DeviceOpRow {
            op: DeviceOp::KeepByIndex,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[DdlDf::Fp16],
            arrangement: ElementArrangement::Standard,
            citation: "topk.ddl:38 keepbyindex [%type_fp16, %type_fp32]; card: keep_probe \
                       2026-12-03, fills 0 and -inf element-exact",
        },
        DeviceOpRow {
            op: DeviceOp::MaskByIndex,
            dfs: &[DdlDf::Fp16, DdlDf::Fp32],
            admitted: &[],
            arrangement: ElementArrangement::Standard,
            citation: "topk.ddl:37 maskbyindex [%type_fp16, %type_fp32]",
        },
    ];

    /// GEN1'S GEOMETRY. Every constant cites the device's own statement —
    /// the vendor's deeptools headers (read on the card pod, 2026-11-08)
    /// and senlib-rs's snt1p0 table — and the spyre-target crate pins the
    /// numerics it can against senlib's own names, so a wrong copy here is
    /// a build failure there.
    ///
    /// deeptools paths below are on the card pod
    /// (`/opt/ibm/spyre/deeptools/include/...`); senlib-rs paths are
    /// `~/git/senlib-rs/crates/chip/src/generation/snt1p0.rs`.
    ///
    /// CORES = 32: senlib-rs `RCU_CORES: u32 = 32` (snt1p0.rs:225,
    /// "probe-pinned at 32 on snt1p0 silicon; chip geometry, not a
    /// per-card discovery") and the vendor `SenSystemDef`'s own default
    /// `core = 32` (sys-arch-spec/sysdef.h:169).
    const CORES: u32 = 32;

    /// CORELETS = 2: the vendor `SenSystemDef`'s own default
    /// `corelets = 2` (sys-arch-spec/sysdef.h:169).
    const CORELETS: u32 = 2;

    /// LX = 2 MiB per core: the vendor `SenSystemDef`'s own default
    /// `lxCap = 2 * 1024 * 1024` (sys-arch-spec/sysdef.h:169); confirmed
    /// against torch-spyre `scratchpad/allocator.py:305` and
    /// `sentient_dd2_sysconfig.json` (the citation the old literal site
    /// carried). No senlib name exists for the LX — senlib is the
    /// host/wire layer; the LX is device-internal.
    const LX_CAPACITY_BYTES: u64 = 2 * 1024 * 1024;

    /// SIDS = 64: senlib-rs `BASE_ADDR_TABLE_ENTRIES: usize = 64`
    /// (snt1p0.rs:246) — the same 64 its `Tid::new` refuses to exceed.
    const MAX_SIDS: u32 = 64;

    /// RDMA = 4 MiB per message: the vendor's per-message RDMA window
    /// (`P2P_RDMA_WINDOW_SIZE`, pf_runtime_scheduler.cpp:50; flex-rs's
    /// `scheduler::P2P_RDMA_WINDOW_SIZE`, which the target crate pins
    /// equal).
    const RDMA_MESSAGE_CAP_BYTES: u64 = 4 * 1024 * 1024;

    /// SEGMENTS = 7: the executor's ≤7-packed-segment model over the
    /// device's VA segments — senlib-rs states 8 VA segments for snt1p0
    /// (snt1p0.rs:545) and the executor model packs 7.
    const NUM_SEGMENTS: usize = 7;

    /// One segment = 16 GiB: senlib-rs `XLAT_LEN_MAX_FLITS: u64 = 1 << 27`
    /// (snt1p0.rs:535 — "a stored length of zero is the field maximum,
    /// 2^27 flits (16 GiB)") at 128 B per flit; flex-rs's
    /// `MAX_REGION_BYTES`, which the target crate pins equal.
    const MAX_SEGMENT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

    /// WEIGHT STAGGER = 4 KiB, address bit 12: MEASURED on the card, granite-3.1-8b tp/4, the same
    /// weights and programs with the weight segment's base walked one 4 KiB page at a time through
    /// 32 KiB (scratchy #1429 7353653314) — decode ran 38.48–38.57 ms a token at every base with bit
    /// 12 clear and 38.01–38.16 at every base with it set, two rounds agreeing to 0.03 ms. No vendor
    /// source states it; the measurement is its citation.
    const WEIGHT_STAGGER_BYTES: u64 = 4096;

    /// TENSOR MEMORY = 96 GiB, as flex-rs carves snt1p0's 112 GiB of LPDDR:
    /// [`Gen1::LPDDR_REGIONS`] regions of `Self::MAX_SEGMENT_BYTES` (16 GiB), of
    /// which [`Gen1::LPDDR_PROGRAM_REGIONS`] are reserved for programs — the
    /// buffers get the other six. The same law the card crate's
    /// `CardMemory::tensor_capacity` states over flex-rs's own names, and
    /// measured there (2026-11-18): the allocator's own OOM diagnostic
    /// reports `total_capacity_bytes` at exactly 6 of 7 regions.
    const TENSOR_MEMORY_BYTES: TensorMemoryBytes = TensorMemoryBytes::new(
        (Self::LPDDR_REGIONS - Self::LPDDR_PROGRAM_REGIONS) * Self::MAX_SEGMENT_BYTES,
    );

    /// FLIT = 128 B: senlib-rs `FLIT_SHIFT: u32 = 7` (snt1p0.rs:292) and
    /// the vendor's own `#define STICK_BYTESIZE 128`
    /// (util/sendefs/dataType.h:9) — the flit and the stick are the same
    /// width, which is the stick law the per-format stick widths derive
    /// from: `getNumElemsInStick = (STICK_BYTESIZE << 3) >> bitWidth`
    /// (dataType.h:22-24), i.e. elems per stick = FLIT_BYTES / element
    /// size, for EVERY format (the vendor's `dataFormatToStickSize` map —
    /// util/sendefs/sendefs.h:65-72 — holds exactly that quotient for all
    /// twelve of its rows, packed int2/int4 included).
    const FLIT_BYTES: u64 = 128;

    /// L3 EAR = 21 bits: the vendor's `regInfoPerUnit[L3LU][EAR]` and `[L3SU][EAR]` bit size
    /// (`sys-arch-spec/sysdef.cpp:314`, `:337`), the register `MutableAddrSplitting`'s
    /// `getMaxMutableRange` reads: `2^21 · bytesPerStick · 8` bits of mutable range.
    const L3_EAR_BITS: u32 = 21;

    /// BYTES_PER_CORE = 3 KiB: measured on the card (2026-11-08, the cycle counter over 200 launches
    /// of 32 chained descriptors, pinned). A `[1, 2048]` add costs 0.51 µs a descriptor on 4–8 cores
    /// against 0.80 µs on 32, flat from 1 to 8 cores; 32 cores win from 24–32 KiB of output up (6%
    /// at 24 KiB, 16–19% at 32 KiB). A binary op moves three times its output, so 32 KiB of output
    /// is 96 KiB = 32 cores at 3 KiB a core.
    const BYTES_PER_CORE: u64 = 3 * 1024;

    /// HBM_BYTE = 6.6 ps and OP_FIXED = 1.6 µs: measured on the card (2026-12-07, scratchy
    /// #1583 7481418908), the response blocks' exec cycles at 1.012 GHz over 8 and 24 chained
    /// copies, two runs each agreeing within 5.2%. One fp16 `identity` op over 32 cores at 64 to 2048
    /// rows of 2048 and of 2816, in three placements: HBM into a core-local pin, a pin out to HBM,
    /// and HBM to HBM. The line `OP_FIXED + bytes moved · HBM_BYTE` fitted over all 36 points by
    /// relative error is 1.6 µs and 6.6 ps a byte, off by 16% RMS and at most 38% (at the smallest
    /// ops). A byte written costs what a byte read costs: from 2 MiB up, 6.8–6.9 ps written against
    /// 7.7–7.9 read.
    const HBM_BYTE: DeviceTime = DeviceTime::from_femtos(6_600);
    const OP_FIXED: DeviceTime = DeviceTime::from_nanos(1_600);

    /// UTIL_FLOOR_CORES = 8: the fewest cores a FLOP-heavy matmul may land on — below it the gemm
    /// streams its weight through a quarter of the machine (the 1.45× sengraph regression the
    /// emitter's guard #11 names; issue 201 item 5 unified the three readers' `8`s).
    const UTIL_FLOOR_CORES: u32 = 8;

    /// GEN1'S `dl16tofp32` LANE PERMUTATION — measured on the card
    /// (2026-10-26, granite-2b fp8, probe-8): within each 64-element block
    /// of the f32 word stream, the sixteen 4-lane groups permute by a
    /// 1-bit RIGHT rotation of the 4-bit group index — logical lane `4g+r`
    /// lands at buffer position `4·ror(g)+r`, `ror(g) = (g>>1) |
    /// ((g&1)<<3)`. The staging over this table stays in ktir-superdsc's
    /// `element_arrangement`; only the table itself moved here, so a
    /// generation is one impl with its own measured permutation.
    const DL16TOFP32_PERMUTATION: [u8; 64] = dl16tofp32_permutation();

    /// GEN1'S `fp8todl16` OCTILE LAW — measured on the card (2026-12-11, nickm4,
    /// `convert_lanes_probe`'s `fp8_widen` leg: one `[1,128]` float8 stick of 128 distinct normal
    /// codes widened to f16): output octile `o` holds input octile `rol(o)`, the 1-bit LEFT
    /// rotation of the 4-bit octile index, so the even input octiles fill the first f16 stick and
    /// the odd ones the second. `qfp8ch`'s narrowing deals them back, which is why a float8 round
    /// trip through the KV cache reads back in order. The same leg's first run measured the
    /// widen reading exponent-zero codes as normals (`0x01` → 1.125·2⁻⁷, not the subnormal 2⁻⁹).
    const FP8TODL16_OCTILES: [u8; 16] = fp8todl16_octiles();

    // The rest are deeptools' `SenSystemDef` for gen1, which it builds as
    // `IsaCoreGen::RCUDD1A_ISA`, its `DEFAULT_ISA` (sys-arch-spec/isa/isa.hpp:31).

    /// 64 KiB: `lxCapacity = lxCap - 64 * 1024; // for program+debug data`
    /// (sys-arch-spec/sysdef.cpp:100).
    const LX_PROGRAM_RESERVE_BYTES: u64 = 64 * 1024;
    /// 64 sticks: `l0Capacity = ... 64 * bytesPerStick` (sysdef.cpp:96).
    const L0_BYTES: u64 = 64 * Self::FLIT_BYTES;
    /// None: `l0ScaleCapacity = ... 0` (sysdef.cpp:98).
    const L0_SCALE_BYTES: u64 = 0;
    /// 8: `numPTRows = ... 8` (sysdef.cpp:112).
    const PT_ROWS: u32 = 8;
    /// `IsaCoreGen::DEFAULT_ISA = RCUDD1A_ISA` (sys-arch-spec/isa/isa.hpp:31), what
    /// `Isa::defaultCoreGen` returns and dxp builds gen1 for.
    const CORE_GEN: CoreGen = CoreGen::Rcudd1a;
    /// sysdef.cpp:289-291.
    const SFP_LRF: RegFile = RegFile {
        registers: 16,
        bits: 128,
    };
    const SFP_STATE: RegFile = RegFile {
        registers: 1,
        bits: 128,
    };
    /// sysdef.cpp:304-306.
    const PE_LRF: RegFile = RegFile {
        registers: 16,
        bits: 128,
    };
    const PE_STATE: RegFile = RegFile {
        registers: 1,
        bits: 128,
    };
    /// sysdef.cpp:323 (the ARF: gen1 is not before RCUDD1A_ISA).
    const PT_ARF: RegFile = RegFile {
        registers: 4,
        bits: 128,
    };
    /// sysdef.cpp:333.
    const PT_IRF: RegFile = RegFile {
        registers: 2,
        bits: 128,
    };
    /// sysdef.cpp:327.
    const PT_XRF: RegFile = RegFile {
        registers: 64,
        bits: 128,
    };
    /// sysdef.cpp:256.
    const LXLU_SCALE: RegFile = RegFile {
        registers: 1,
        bits: 1024,
    };
    /// 32: `l3BurstSize = 32` (sysdef.cpp:104).
    const L3_BURST_STICKS: u32 = 32;
    /// 64: `lxBurstSize = 64` (sysdef.cpp:105).
    const LX_BURST_STICKS: u32 = 64;
    /// 64: `l0BurstSize = 64` (sysdef.cpp:106).
    const L0_BURST_STICKS: u32 = 64;
    /// 65535: `maxLoopCountPerLCCR = 65535` (sysdef.cpp:117).
    const MAX_LOOP_COUNT: u64 = 65535;
    /// 8: `numPTCols = 8` (sysdef.cpp:113).
    const PT_COLS: u32 = 8;
    /// 8: `numSimdPerPT = 8` (sysdef.cpp:115).
    const SIMD_PER_PT: u32 = 8;
    /// 8: `numSlicesPerStick = 8` (sysdef.cpp:118).
    const SLICES_PER_STICK: u32 = 8;
    /// sysdef.cpp:120-122, gen1 not after RCUDD1A_ISA.
    const SUB_SIMD_PER_PT: SubSimd = SubSimd {
        fp16: 1,
        int8: 4,
        fp8: 2,
    };
    /// 1.5: `coreFreq = 1.5` (sysdef.cpp:110).
    const CORE_GHZ: f64 = 1.5;
    /// 170: `hbmBw`, gen1 at RCUDD1A_ISA with more than one core (sysdef.cpp:130-132).
    const HBM_GBPS: f64 = 170.0;
    /// 63: `maxGroupID = 64 - 1`, 6 bits of group id (sysdef.cpp:119).
    const MAX_GTR_GROUP_ID: u32 = 63;
    /// 8: `regInfoPerUnit[L3LU][GTR] = {8, ...}`, and L3SU's alike (sysdef.cpp:218, 241).
    const L3_GTR_REGS: u32 = 8;
    /// 30: `regInfoPerUnit[L3LU][EBR] = {8, 30, ...}` below `SEN1P5_ISA`, and L3SU's alike
    /// (sysdef.cpp:209-210, 232-233).
    const L3_EBR_BITS: u32 = 30;
}

/// The const constructor behind Gen1's
/// [`DL16TOFP32_PERMUTATION`](DeviceGen::DL16TOFP32_PERMUTATION) — evaluated
/// at compile time, so the table on disk IS the formula (the right rotation
/// of the 4-bit group index), stated once.
const fn dl16tofp32_permutation() -> [u8; 64] {
    let mut table = [0u8; 64];
    let mut g = 0;
    while g < 16 {
        // ror(g) = (g >> 1) | ((g & 1) << 3) — a 1-bit right rotation of the 4-bit group index.
        let rotated = (g >> 1) | ((g & 1) << 3);
        let mut r = 0;
        while r < 4 {
            table[g * 4 + r] = (rotated * 4 + r) as u8;
            r += 1;
        }
        g += 1;
    }
    table
}

/// The const constructor behind Gen1's
/// [`FP8TODL16_OCTILES`](DeviceGen::FP8TODL16_OCTILES) — the left rotation of the 4-bit octile
/// index, evaluated at compile time, so the table IS the formula, stated once.
const fn fp8todl16_octiles() -> [u8; 16] {
    let mut table = [0u8; 16];
    let mut o = 0;
    while o < 16 {
        // rol(o) = ((o << 1) | (o >> 3)) & 0xF — a 1-bit left rotation of the 4-bit octile index.
        table[o] = (((o << 1) | (o >> 3)) & 0xF) as u8;
        o += 1;
    }
    table
}

/// The row stating `op`'s facts on generation `G` — BY INDEX, never by
/// search: the array is one entry per variant in [`DeviceOp::ALL`] order
/// (pinned by the trait's key-order const), so every op the enum names has
/// exactly one row by construction and this cannot miss. The two table
/// laws — key order and `admitted ⊆ dfs` — are read HERE, at the one door
/// every reader goes through, so a generation is pinned the moment
/// anything asks it.
pub fn row<G: DeviceGen>(op: DeviceOp) -> &'static DeviceOpRow {
    let () = G::KEY_ORDER_PINNED;
    let () = G::ADMISSION_NARROWS_ONLY;
    &G::DEVICE_OPS[op as usize]
}

/// The formats `op` is bound at on `G`. An op the generation does not bind
/// answers `&[]` — EMPTY, stated by its row, never absent: the caller
/// refuses by name, never degrades.
pub fn bound_dfs<G: DeviceGen>(op: DeviceOp) -> &'static [DdlDf] {
    row::<G>(op).dfs
}

/// Whether `op` is bound at `df` on `G`. An unbound op is `false` at every
/// format, and the caller refuses by name.
pub fn binds<G: DeviceGen>(op: DeviceOp, df: DdlDf) -> bool {
    bound_dfs::<G>(op).contains(&df)
}

/// Whether the LADDER ADMITS `op` at `df` on `G` — the policy read, the
/// twin of [`binds`]' vendor read. Admission never widens a bind (each row's
/// `admitted ⊆ dfs`), so an admitted op is bound; the gap is the measured
/// owner decision the row states (the fp32 log today).
pub fn admits<G: DeviceGen>(op: DeviceOp, df: DdlDf) -> bool {
    row::<G>(op).admitted.contains(&df)
}

/// The arrangement `op`'s output carries on `G` when both operands are
/// addressed standard. There is no silent `Standard` default and no absent
/// row to guess at — the array states one row per op by construction.
pub fn output_arrangement<G: DeviceGen>(op: DeviceOp) -> ElementArrangement {
    row::<G>(op).arrangement
}

/// The arrangement `op`'s output carries on `G` when its input carries `input`: a standard input
/// is the op's own row ([`output_arrangement`]); a staggered one lands standard where the
/// generation measured the op to invert it ([`DeviceGen::ARRANGEMENT_INVERSES`]), stays staggered
/// where it measured the op to keep it ([`DeviceGen::ARRANGEMENT_KEEPERS`]), and is `None` — no
/// fact the table states — everywhere else.
pub fn output_arrangement_over<G: DeviceGen>(
    op: DeviceOp,
    input: ElementArrangement,
) -> Option<ElementArrangement> {
    match input {
        ElementArrangement::Standard => Some(output_arrangement::<G>(op)),
        staggered
            if G::ARRANGEMENT_INVERSES
                .iter()
                .any(|r| r.op == op && r.undoes == staggered) =>
        {
            Some(ElementArrangement::Standard)
        }
        staggered => G::ARRANGEMENT_KEEPERS
            .iter()
            .any(|r| r.op == op && r.keeps == staggered)
            .then_some(staggered),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gathered contraction's `n` binds at the width its column blocks split over the cores at,
    /// and that width's split is the one [`gathered_column_blocks`] reads: eleven sticks (704) at
    /// eight entries bind at 768 in four 3-stick blocks, 44 sticks (2816) as they are in four
    /// 11-stick blocks; entries that already hold the cores bind at whole sticks alone.
    #[test]
    fn a_gathered_width_splits_over_the_cores_at_the_fewest_sticks_a_core() {
        let w = |entries, n| gathered_column_width(entries, n, 2);
        assert_eq!(w(8, 704), Some(768));
        assert_eq!(gathered_column_blocks(8, 768, 2), Some(4));
        assert_eq!(w(8, 2816), Some(2816));
        assert_eq!(gathered_column_blocks(8, 2816, 2), Some(4));
        assert_eq!(w(8, 768), Some(768));
        assert_eq!(w(32, 704), Some(704));
        assert_eq!(w(64, 700), Some(704));
        assert_eq!(w(16, 704), Some(768));
        assert_eq!(gathered_column_blocks(16, 768, 2), Some(2));
        assert_eq!(w(8, 64), Some(64));
        assert_eq!(w(0, 704), None);
        assert_eq!(w(8, 0), None);
    }

    /// THE LAW THIS TABLE EXISTS FOR: exp is bound fp32 alone in the
    /// pointwise family — the fact the RED-stop has always consulted (and
    /// the island-collapse reader that lands with #1142 exists to honor).
    #[test]
    fn exp_is_bound_fp32_alone() {
        assert!(binds::<Gen1>(DeviceOp::Exp, DdlDf::Fp32));
        assert!(!binds::<Gen1>(DeviceOp::Exp, DdlDf::Fp16));
    }

    /// The pipeline family, asserted as the TEMPLATES state it. Mish is
    /// fp16 alone (the template's own words); log binds BOTH — the pipeline
    /// fp16 and the parallel fp32. The fp32 log's ADMISSION is the row's own
    /// policy data (`admitted` narrows `dfs`): bound, not admitted, pending
    /// a card cell — the vendor fact is never falsified to carry the policy.
    #[test]
    fn mish_is_fp16_alone_by_template_and_log_binds_but_does_not_admit_fp32() {
        assert!(binds::<Gen1>(DeviceOp::Mish, DdlDf::Fp16));
        assert!(!binds::<Gen1>(DeviceOp::Mish, DdlDf::Fp32));
        assert!(binds::<Gen1>(DeviceOp::Log, DdlDf::Fp16));
        assert!(binds::<Gen1>(DeviceOp::Log, DdlDf::Fp32));
        assert!(admits::<Gen1>(DeviceOp::Log, DdlDf::Fp16));
        assert!(
            !admits::<Gen1>(DeviceOp::Log, DdlDf::Fp32),
            "the fp32 log is bound but not admitted — the row's policy, pending a card cell"
        );
    }

    /// The (op, format) pairs where admission NARROWS the bind, each pending a
    /// card cell: the fp32 log, the top-k pair and the by-index keep at fp32 (the
    /// card measured both at fp16), and the by-index mask at both formats. The inclusion law
    /// itself (`admitted ⊆ dfs`, every row, every generation) is the trait's own
    /// const — a build error — so this test states Gen1's POLICY datum alone.
    #[test]
    fn the_narrowed_admissions_are_the_ones_pending_a_card_cell() {
        let narrowed: Vec<(DeviceOp, DdlDf)> = Gen1::DEVICE_OPS
            .iter()
            .flat_map(|r| {
                r.dfs
                    .iter()
                    .filter(|df| !r.admitted.contains(df))
                    .map(move |&df| (r.op, df))
            })
            .collect();
        assert_eq!(
            narrowed,
            [
                (DeviceOp::Log, DdlDf::Fp32),
                (DeviceOp::TopkIndex, DdlDf::Fp32),
                (DeviceOp::TopkValue, DdlDf::Fp32),
                (DeviceOp::KeepByIndex, DdlDf::Fp32),
                (DeviceOp::MaskByIndex, DdlDf::Fp16),
                (DeviceOp::MaskByIndex, DdlDf::Fp32),
            ]
        );
    }

    /// The two-tensor family and the one-input family collapse to f16 as
    /// they always have: every pointwise op the enum names is bound at both
    /// formats, except the measured exceptions — exp is fp32-only (measured
    /// wrong on card through the pipeline form, cg1112), mish is fp16-only
    /// (the template's own words), and the two integer broadcast ops run in
    /// fp32 MODE over uint32 tensors (the value casts' reading). Iterated
    /// over the enum's own exhaustive list, not a hand-picked slice.
    #[test]
    fn every_pointwise_op_the_door_ships_is_bound_except_the_measured_exceptions() {
        for op in DeviceOp::ALL {
            if op.family() != DeviceFamily::Pointwise {
                continue;
            }
            if matches!(
                op,
                DeviceOp::Exp | DeviceOp::Mish | DeviceOp::AddI32ToI32 | DeviceOp::MulI32ToI32
            ) {
                continue;
            }
            assert!(binds::<Gen1>(op, DdlDf::Fp16), "{op:?} must stay f16-bound");
            assert!(
                binds::<Gen1>(op, DdlDf::Fp32),
                "{op:?} must stay fp32-bound"
            );
        }
    }

    /// Every row's op spells a non-empty door key, states its family, and
    /// carries a citation — the row's own shape, pinned. (Row coverage and
    /// uniqueness are no longer tests: the array is one entry per variant
    /// in `ALL` order, pinned by the key-order const assert, so a missing
    /// or duplicated row is a build error.)
    #[test]
    fn every_row_carries_a_spelling_a_family_and_a_citation() {
        for r in Gen1::DEVICE_OPS {
            assert!(!r.op.op_func().is_empty());
            assert!(!r.citation.is_empty());
            assert!(!r.dfs.is_empty(), "{:?} states no formats", r.op);
        }
    }

    /// The dl16 stagger row: the widen's output is the measured permuted
    /// arrangement; the narrow-back's is not (yet) — main's behavior, kept
    /// until the Z4 solve's own PR moves it (see the row's citation).
    #[test]
    fn the_dl16_stagger_row_is_the_widen_alone() {
        assert_eq!(
            output_arrangement::<Gen1>(DeviceOp::Dl16ToFp32),
            ElementArrangement::Dl16ToFp32
        );
        assert_eq!(
            output_arrangement::<Gen1>(DeviceOp::Fp32ToDl16),
            ElementArrangement::Standard
        );
    }

    /// The narrow back over the widen's stagger lands standard — the measured inverse — the
    /// integer cast keeps it — the measured keeper — and no other op over a staggered input
    /// composes to a stated fact: a second widen stays unstated.
    #[test]
    fn the_widens_stagger_composes_only_through_measured_rows() {
        let st = ElementArrangement::Dl16ToFp32;
        assert_eq!(
            output_arrangement_over::<Gen1>(DeviceOp::Fp32ToDl16, st),
            Some(ElementArrangement::Standard)
        );
        assert_eq!(
            output_arrangement_over::<Gen1>(DeviceOp::Dl16ToFp32, st),
            None
        );
        assert_eq!(
            output_arrangement_over::<Gen1>(DeviceOp::Fp32ToInt32, st),
            Some(ElementArrangement::Dl16ToFp32)
        );
        assert_eq!(
            output_arrangement_over::<Gen1>(DeviceOp::Int32ToFp32, st),
            None
        );
        // A standard input reads the op's own row.
        assert_eq!(
            output_arrangement_over::<Gen1>(DeviceOp::Dl16ToFp32, ElementArrangement::Standard),
            Some(ElementArrangement::Dl16ToFp32)
        );
    }

    /// THE MoE ROW: the max reduce is bound at BOTH formats (the fp16 and
    /// fp32 reduce templates are line-for-line twins), and its output is
    /// standard — a reduction over a staggered operand is order-free, so
    /// the arrangement never escapes through it.
    #[test]
    fn the_reduce_family_is_bound_at_both_formats() {
        for op in DeviceOp::ALL {
            if op.family() != DeviceFamily::Reduce {
                continue;
            }
            assert!(binds::<Gen1>(op, DdlDf::Fp16), "{op:?} must stay f16-bound");
            assert!(
                binds::<Gen1>(op, DdlDf::Fp32),
                "{op:?} must stay fp32-bound"
            );
            assert_eq!(output_arrangement::<Gen1>(op), ElementArrangement::Standard);
        }
    }
}
