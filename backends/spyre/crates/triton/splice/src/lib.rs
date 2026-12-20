// SPDX-License-Identifier: Apache-2.0
//! THE SPLICE — where the tape's node and the kernel meet.
//!
//! Two producers can hand [`ktir_superdsc::ktir_node::KtirNode`] to the one KTIR→SuperDSC
//! lowering, and this crate is the second one's door:
//!
//! * the TRITON LADDER (`triton-frontend` → TTIR → `triton-ktir` → KTIR), re-hosted at
//!   `backends/spyre/crates/triton/` — a `.py` kernel compiled at `#[forward]` expansion time, in-process,
//!   with no Python executing (the same discipline the torch carriers landed under #112).
//!   This crate is the ONLY producer for the ops it covers: `lower_one_node` routes
//!   every spliced kind here unconditionally, and there is no builder arm to fall
//!   through to for them.
//!
//! # WHAT THE TAPE STATES THAT A KERNEL CANNOT
//!
//! A Triton kernel is a function over its parameters. It has no words for "which graph
//! buffer is parameter 0" or "this is an rmsnorm". The tape states both:
//!
//! * **The operand binding.** The registry row declares the kernel's parameter order to be
//!   the node's operand order — parameter `i` is `node.inputs[i]`'s tensor, and the last
//!   parameter is the node's output. [`lower`] then re-states the adapter's positional
//!   `BufferId`s with the tape's real tensor indices, because `regions()` resolves a
//!   parameter's `Region.tid` — the operand name every descriptor addresses by, and the
//!   slot `scalarmul_scales` is looked up through — from `bindings[i]`. A splice that
//!   kept the positional ids would emit descriptors over buffers `t0/t1/t2` while the
//!   tape's buffers are `t37/t41/t42`: well-formed, and wrong.
//! * **The kind.** The row states the [`Program`] classification, the same value the
//!   builder path's `finish_shaped` states. The standalone triton-spyre position had to
//!   INFER this from the op soup; scratchy has the tape, so it STATES it, and the golden
//!   pins the `op_name` this row's stem produces rather than trusting a classifier that
//!   could mis-recognize.
//!
//! # ⛔⭐ TOTALITY BY CONSTRUCTION — NO LOOKUP, NO FALLTHROUGH, NO REFUSAL
//!
//! **We are a proc-macro compiler and everything is known at compile time.** The registry
//! is not a lookup table an op kind can miss at runtime: it is a set of TOTAL per-family
//! functions ([`rmsnorm_row`], [`matmul_row`], [`elementwise_row`], plus the silumul,
//! scalarmul and rope rows in [`row`]), each an EXHAUSTIVE match over its family's
//! vocabulary with NO `_` arm and no `Option`. A family member without a kernel is an
//! E0004 non-exhaustive-match error at compile time IN THIS CRATE — the kernel lands
//! with the match arm or the tree is red, and no build can ever reach a runtime
//! "no kernel for {:?}".
//!
//! The members whose device realization does not exist yet are likewise DECLARED, never
//! discovered at runtime:
//!
//! * **A gemm weight no row of [`E4M3_PER_CHANNEL_ROW`] or the dense row accepts** (packed
//!   unsigned codes under a scale and offset) — the wavefront lowering skips such presets before a tape is ever lowered
//!   (`codegen`'s `no superdsc bundle` gate), so no such node reaches this crate on any
//!   build today. [`matmul_row`] refuses it by its scheme until a kernel lands with a row.
//! * **`EwKind::QuickGelu` / `EwKind::GeluErf`** — the DDL has NO primitive for either
//!   (the consumer's `elementwise_op_func` refuses them by name, and substituting
//!   `"gelu"` would run a different function and report success). [`elementwise_row`]
//!   enumerates them so the same law holds.
//!
//! `GainConvention::OnePlusScale` WAS this list's third member and is a ROW now: the
//! kernel states the `+1` as an addf over the loaded gain and the door states the same
//! add against the offset's `[1,1]` registry const (the epsilon's own mechanism) —
//! see [`rmsnorm_row`].
//!
//! # THE GATE, AND WHY IT IS AT THE DESCRIPTOR LEVEL
//!
//! The golden (`tests/triton_splice_golden.rs`) checks the splice's `EmittedOp`s: the
//! `op_name` (the builder's naming law), the attention arm the shape took, and an
//! emulator `max_abs` numeric comparison for the families the emulator runs (matmul,
//! elementwise, gelu, rope, fp8 matmul). The builder that preceded the splice is
//! DELETED — there is no byte-identity control anymore, and nothing in this crate
//! should claim one. The strongest surviving gates are the numeric ones and the
//! canonical card A/B per model/quant pair at the PR level.
//!
//! # ⛔ THE SHAPE WORK LIST, AS NAMED ERRORS
//!
//! The kernel families here state ONE whole-tensor tile at corner 0. A node whose shape
//! needs more than that is refused LOUDLY, naming the kernel capability that must land.
//! The historical items (windowed regions, LX row-blocking, the odd-N vocab matmul, the
//! prefill lm-head fold) have all LANDED — their kernels state the corner (`C_START`),
//! the row blocks, the device width, and the fold (`lmlast.py` + the m=S tail); what
//! remains is whatever the current guards name, which is the honest work list.
//!
//! ⭐ ROPE SPLICES — the module-header claim that it could not was OVERSTATED, audited
//! against the door: `rope_at` derives every fact it needs (`mq`, `total`, `hd`) from the
//! PROGRAM's own views and access tiles, and it reads no bundle fact at all (its one form
//! serves every row count and row kind). The kernel
//! states the builder's own view extents (`[mq·heads, hd]`) and takes one `[heads, half]`
//! access tile per position, which is what the door's first-tile read needs.
//!
//! fp8 `MatmulTile` — a row after all: the activation-quantize dedup (`quantized`) is
//! threaded BUNDLE-WIDE by the door's callers, which run DOWNSTREAM of the splice: both
//! producers' `EmittedOp`s flow through the SAME door call, and `matmul_fp8_descriptors`
//! dedups there. The splice only has to mint a `Program::Matmul` `KtirNode` whose weight
//! view's element type is f8E4M3FN; the door lowers the contraction at that type.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_superdsc::emit::EmittedOp;
use ktir_superdsc::ktir_node::{BufferId, Elementwise, KtirNode, Program};
use ktir_superdsc::superdsc_opspec::Df;
use scratchy_subtile::extent::Extent;
use scratchy_subtile::lower::{GemmWeight, Row};
use scratchy_subtile::subtile_ir::{
    AttnScaleSite, EwKind, GainConvention, SubOp, SubtileIR, SubtileNode,
};

use ktir_superdsc::superdsc_opspec::{DataFormat, FloatFormat};
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;
use triton_frontend::ttir::FloatKind;
use triton_ktir_superdsc::CompiledKernel;

/// The Triton float a pool held at format `P` is stated as — found in the door's own mapping
/// ([`stated_float`]) as an associated CONST, evaluated for every `P` a caller names, so a format
/// with no Triton float is a compile error at that caller.
struct PoolFloat<P>(core::marker::PhantomData<P>);

impl<P: DataFormat> PoolFloat<P> {
    const KIND: FloatKind = stated_float(P::DF);
}

/// ⭐ A PAGED POOL'S POINTER TYPE at format `P` — the one statement every paged kernel's
/// `k_pages`/`v_pages` and the write's `k_rows`/`v_rows` take.
fn pool_ptr<P: DataFormat>() -> ArgSpec {
    ArgSpec::Ptr(triton_frontend::ttir::Type::Float(PoolFloat::<P>::KIND))
}

/// One registry row: the kernel's SOURCE TEXT and entry, and the STATED classification —
/// declared data, not logic. Adding a kernel is a row; nothing else in this crate changes.
///
/// ⭐ THE SOURCE RIDES THE ROW AS `include_str!` — a missing kernel file is a COMPILE
/// error in this crate, not a runtime file-read failure at `#[forward]` expansion. The
/// include is also cargo's own dependency edge: editing a `.py` rebuilds every caller,
/// so the tracking block the macros crate used to carry (reading this directory with
/// `std::fs` per expansion) is gone.
pub enum TritonKernelRow {
    /// A kernel this crate can compile: its full source, its entry, its classification.
    Spliced {
        src: &'static str,
        file: &'static str,
        entry: &'static str,
        program: Program,
    },
    /// A family member whose device realization does not exist yet — DECLARED, never
    /// discovered at expansion. The message is the refusal the splice states if the
    /// routing ever hands it here, and the arm keeps the family match exhaustive (E0004
    /// stays the failure mode for a new family member, not a runtime miss).
    Refused(&'static str),
}

// ── THE TOTAL REGISTRY, FAMILY BY FAMILY ─────────────────────────────────────────
//
// ⛔⭐ Each function is an EXHAUSTIVE match over one family's vocabulary with no `_`
// arm and no `Option` — a family member without a kernel is E0004 at compile time
// here, which is the whole design: we are a procmacro compiler, everything is known
// at compile time, and no runtime lookup can miss.

/// `SubOp::RmsNorm`'s two gain conventions — two entries of one kernel file. The
/// Scale form multiplies by the loaded gain; the `(1 + w)` class (gemma) adds the
/// offset over the load first, a constant the door resolves through the SAME
/// `[1,1]` registry slot mechanism the epsilon uses (`program_gain_offset` reads
/// it off the program; `compute_bundle_layout` collects `gain.offset()`).
pub fn rmsnorm_row(gain: GainConvention) -> TritonKernelRow {
    match gain {
        GainConvention::Scale => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/rmsnorm.py"),
            file: "rmsnorm.py",
            entry: "rmsnorm_fwd",
            program: Program::RmsNorm,
        },
        // ⭐ THE (1 + w) ROW — the offset is CARRIED, never folded into the weights
        // (folding would make the loaded gain disagree with the checkpoint, so every
        // consumer that re-reads it — dumps, the numeric reference, a second target —
        // would see a different tensor). The kernel states the addf over the load;
        // the door states the SAME add against the offset's registry const, so the
        // descriptor computes the formula the program runs — the GPU target's own
        // `ScalarOffsetRmsNorm` (whose kernel applies `weight + offset`) is the
        // precedent shape.
        GainConvention::OnePlusScale => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/rmsnorm.py"),
            file: "rmsnorm.py",
            entry: "rmsnorm_oneplus_fwd",
            program: Program::RmsNorm,
        },
    }
}

/// ⭐ SPYRE'S e4m3 W8A8 GEMM ROW: `e4m3` codes, one scale of the checkpoint's element per weight
/// row (`[1, K]`), and the activation quantized to `e4m3` per row (`[1, K]`) at forward time. The
/// spliced `matmul_fp8_fwd` and the superdsc `matmulfp8` compute it.
pub const E4M3_PER_CHANNEL_ROW: Row = {
    use scratchy_subtile::lower::facts::{
        ActQuant, ActScale, Axis, BlockRow, CodesRow, Extent, Number, ScaleElem,
    };
    const E4M3: Number = Number::Float {
        signed: true,
        exp: 4,
        man: 3,
    };
    const PER_ROW: [Extent; 2] = [Extent::Count(1), Extent::Whole(Axis::K)];
    Row {
        codes: CodesRow::Stated {
            elem: &[E4M3],
            word: E4M3,
        },
        scale: Some(BlockRow {
            elem: ScaleElem::Checkpoint,
            block: [&[PER_ROW[0]], &[PER_ROW[1]]],
        }),
        offset: None,
        act: Some(ActQuant {
            elem: E4M3,
            block: PER_ROW,
            scale: ActScale::Computed,
        }),
    }
};

/// `SubOp::MatmulTile`'s kernel, by the row that accepts its weight's scheme. Affine-int4 is
/// skipped preset-side by the wavefront lowering (no superdsc bundle is emitted for an affine
/// preset), so no node of a scheme no row accepts reaches [`lower`] on any build today.
pub fn matmul_row(weight: &GemmWeight) -> TritonKernelRow {
    let scheme = weight.scheme();
    if Row::DENSE.accepts(scheme) {
        TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/matmul.py"),
            file: "matmul.py",
            entry: "matmul_fwd",
            program: Program::Matmul,
        }
    } else if E4M3_PER_CHANNEL_ROW.accepts(scheme) {
        // THE fp8 W8A8 ROW — the delivery target (granite 8b fp8). Same
        // `Program::Matmul` classification as dense: the DOOR lowers the contraction at
        // the weight view's element type, never at the program kind, so both rows reach
        // the same `matmul` door arm. The kernel's spelled
        // `* w_scale` epilogue is what the ladder's
        // `verify_canonical_fp8_matmul_kernel` requires.
        TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/matmul_fp8.py"),
            file: "matmul_fp8.py",
            entry: "matmul_fp8_fwd",
            program: Program::Matmul,
        }
    } else {
        // ⛔ NO KERNEL: the wavefront lowering skips affine presets before a tape is
        // lowered (`codegen`'s `no superdsc bundle` gate) and no consumer realizes an
        // affine contraction on this path, so nothing constructs this node on the spyre
        // path. A realization lands here WITH its kernel and its row (the GPU target's
        // qmv family is the precedent shape).
        TritonKernelRow::Refused(
            "a weight scheme no spyre gemm row accepts: the wavefront lowering skips affine \
             presets before a tape is lowered, so no node of this shape is constructed on the \
             spyre path. A realization lands here WITH its kernel",
        )
    }
}

/// Whether a row of Spyre's gemm kernels computes `weight` ([`matmul_row`]'s spliced rows).
pub fn gemm_runs(weight: &GemmWeight) -> bool {
    matches!(matmul_row(weight), TritonKernelRow::Spliced { .. })
}

/// `SubOp::Elementwise`'s kinds. The kinds the DDL has no primitive for are enumerated
/// with the same names the consumer's own refusal uses, so wiring one in fails at E0004
/// until a producer-side decomposition lands.
pub fn elementwise_row(kind: EwKind) -> TritonKernelRow {
    let ew_src = || include_str!("../../../../kernels/elementwise.py");
    match kind {
        // Add AND BiasAdd share `add_fwd` — both map to `Elementwise::Add` and the same
        // `add_s{id}` name (the builder's own law).
        EwKind::Add | EwKind::BiasAdd => TritonKernelRow::Spliced {
            src: ew_src(),
            file: "elementwise.py",
            entry: "add_fwd",
            program: Program::Elementwise(Elementwise::Add),
        },
        EwKind::Mul => TritonKernelRow::Spliced {
            src: ew_src(),
            file: "elementwise.py",
            entry: "mul_fwd",
            program: Program::Elementwise(Elementwise::Mul),
        },
        EwKind::Sub => TritonKernelRow::Spliced {
            src: ew_src(),
            file: "elementwise.py",
            entry: "sub_fwd",
            program: Program::Elementwise(Elementwise::Sub),
        },
        EwKind::Silu => TritonKernelRow::Spliced {
            src: ew_src(),
            file: "elementwise.py",
            entry: "silu_fwd",
            program: Program::Elementwise(Elementwise::Silu),
        },
        // A REAL DDL primitive (`OpFunc::Gelu`): the SFP constant table ships gelu's
        // tanh polynomial, so this is one pointwise op. The kernel spells the tanh
        // form through the exp island (the frontend has no `tanh`), which is the same
        // approximation the `"gelu"` primitive itself makes — see `elementwise.py`'s
        // `gelu_fwd`.
        EwKind::Gelu => TritonKernelRow::Spliced {
            src: ew_src(),
            file: "elementwise.py",
            entry: "gelu_fwd",
            program: Program::Elementwise(Elementwise::Gelu),
        },
        // ⛔ NO DDL PRIMITIVE, and substituting the nearest one is the bug: quick-gelu
        // is x·σ(1.702x), a DIFFERENT function from OpFunc::Gelu's tanh polynomial —
        // emitting "gelu" for it would run the wrong model and report success (the
        // consumer's own `elementwise_op_func` refusal names exactly this). A
        // realization must DECOMPOSE producer-side (its building blocks — sigmoid,
        // mul — ARE primitives), which is a kernel family of its own.
        EwKind::QuickGelu => TritonKernelRow::Refused(
            "quick-gelu: x·σ(1.702x) is a different function from the DDL's tanh-polynomial \
             gelu, and the DDL has no quick-gelu primitive — substituting `gelu` would run \
             the wrong model and report success. A realization must decompose \
             producer-side (sigmoid and mul ARE primitives)",
        ),
        // ⛔ SAME LAW: exact-erf gelu is the erf form, not the tanh polynomial, and the
        // consumer has no `erf` op either, so a decomposition cannot lower today.
        EwKind::GeluErf => TritonKernelRow::Refused(
            "exact-erf gelu: the erf form, not the tanh polynomial the DDL primitive makes, \
             and there is no `erf` op to decompose with — the realization is a kernel \
             family of its own",
        ),
        // No elementwise kernel for squared ReLU in `elementwise.py` — an arch using it
        // (Nemotron-H) fails the build at this row, by name.
        EwKind::Relu2 => TritonKernelRow::Refused(
            "relu2: no squared-ReLU kernel in the elementwise family — a realization is a \
             new `elementwise.py` entry",
        ),
    }
}

/// The prefill lm-head fold's extraction row. The fold is TWO ops from ONE
/// `MatmulTile` node (see [`lower_all`]), and the extraction half is its own kernel
/// family — the row is declared here so the registry's own law holds ("adding a
/// kernel is a row; nothing else in this crate changes").
pub fn lmlast_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/lmlast.py"),
        file: "lmlast.py",
        entry: "lmlast_fwd",
        program: Program::LmLast,
    }
}

/// THE BLOCK COPY — an all-gather consume's leg (`blockcopy.py`), placed by
/// [`lower_block_copy`], which the spyre emitter's collective arm calls; no `SubOp` reaches it
/// through [`row`].
pub fn blockcopy_row() -> TritonKernelRow {
    // The row's `entry` is the whole-block copy; a copy whose rows leave a tail is
    // `BLOCKCOPY_TAIL_ENTRY`, the same file's other entry (`blockcopy.py` says why there are two).
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/blockcopy.py"),
        file: "blockcopy.py",
        entry: "blockcopy_fwd",
        program: Program::BlockCopy,
    }
}

/// `blockcopy.py`'s second entry: the whole-block copy followed by its one shorter tail.
const BLOCKCOPY_TAIL_ENTRY: &str = "blockcopy_tail_fwd";

/// THE ROW FOR A NODE — the family functions composed. Every `SubOp` that can reach the
/// splice has a family below (attention rides its own `lower_attn` entry); the ops the
/// spyre target has no kernel FOR (the 2b expansion kinds, the host-routed pairs, …)
/// never reach this crate — `lower_one_node`'s own arms own those refusals by name.
pub fn row<F: scratchy_subtile::subtile_ir::RopeForm>(op: &SubOp<F>) -> TritonKernelRow {
    match op {
        SubOp::RmsNorm { gain, .. } => rmsnorm_row(*gain),
        SubOp::MatmulTile { weight, .. } => matmul_row(weight),
        SubOp::Elementwise(kind) => elementwise_row(*kind),
        SubOp::SiluMul => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/silumul.py"),
            file: "silumul.py",
            entry: "silumul_fwd",
            program: Program::SiluMul,
        },
        SubOp::ScalarMul { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/scalarmul.py"),
            file: "scalarmul.py",
            entry: "scalarmul_fwd",
            program: Program::ScalarMul,
        },
        // `RopeAppend` carries 6 inputs but only the first three are the rotation (V
        // and the KV-cache destinations flow through GRAPH edges — the builder's own
        // `lower_rope_node` reads `inputs[0..3]`), so the kernel consumes x/cos/sin/out
        // and the row covers BOTH `RopeAppend` and the standalone `RopeRotate`.
        SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/rope.py"),
            file: "rope.py",
            entry: "rope_fwd",
            program: Program::Rope,
        },
        // ATTENTION SPLICES — `lower_attn` is the entry: the kernel states the same
        // three arms as constexpr-selected cases, and the door (`attn_operands`) reads
        // every fact — the q/out views, the swept rung, the scale — off the program
        // itself. This row exists so `row()` stays exhaustive; the walk never routes
        // attention through `lower_one` (attention needs door-order bindings, the mask
        // binding, and the dead-prefix view injection that no pure-Triton program can
        // state).
        SubOp::AttnDecode { .. } => attn_row(),
        // ⛔ THE MoE SUB-OPS ARE NOT SPLICED KINDS ANY MORE — the MoE lowers
        // only from `kernels/moe.py` through KTIR, and
        // `lower_subtile_tape_to_ktir` refuses every MoE SubOp before the
        // splice (its one Unhandled arm). A node reaching this row means the
        // routing changed; the fix is a kernel plus a KTIR path, never a
        // per-op row.
        SubOp::RouterNorm { .. }
        | SubOp::RouterLogits { .. }
        | SubOp::RouteScale { .. }
        | SubOp::RouteSoftmax
        | SubOp::RouteRenorm
        | SubOp::RouteArgsort
        | SubOp::RouteTopK { .. }
        | SubOp::RouteGatherScores
        | SubOp::RouteExpertScale { .. }
        | SubOp::ExpertGatedAct { .. }
        | SubOp::ExpertSort { .. }
        | SubOp::ExpertUnsort
        | SubOp::ExpertCombine { .. }
        | SubOp::ExpertMatmul { .. } => TritonKernelRow::Refused(
            "the MoE lowers only from kernels/moe.py through KTIR — no per-op MoE row exists",
        ),
        // ⛔ A COLLECTIVE IS NOT ONE KERNEL. It is a control-block sequence in the compute
        // stream — p2p sends to the peers' receive windows, a write-done wait, then the
        // consume — and its only kernel (the consume's add) is the `Add` row's. The spyre
        // emitter's collective arm owns it; no Triton program states a card-to-card transfer.
        SubOp::AllReduce | SubOp::AllGather { .. } | SubOp::ReduceScatter { .. } => {
            TritonKernelRow::Refused(
                "a collective lowers as a CB sequence by the spyre emitter's collective arm, \
                 never as one spliced kernel",
            )
        }
        SubOp::TanhSoftCap { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/tanhsoftcap.py"),
            file: "tanhsoftcap.py",
            entry: "tanhsoftcap_fwd",
            program: Program::TanhSoftCap,
        },
        SubOp::RmsNormUnit { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/rmsnormunit.py"),
            file: "rmsnormunit.py",
            entry: "rmsnormunit_fwd",
            program: Program::RmsNormUnit,
        },
        SubOp::ScalarWeightMul => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/scalarwmul.py"),
            file: "scalarwmul.py",
            entry: "scalarwmul_fwd",
            program: Program::ScalarWeightMul,
        },
        SubOp::Reshape { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/reshape.py"),
            file: "reshape.py",
            entry: "reshape_fwd",
            program: Program::Reshape,
        },
        // ⭐ THE FLOAT8 KV CACHE'S QUANTIZE — the one-op splice of `quantize_kv.py`.
        SubOp::KvQuantize { .. } => quantize_kv_row(),
        // ⭐ THE TOKEN DRAW — the whole vocab scan as ONE kernel per request
        // row: the row, its per-row noise block and temperature reciprocals,
        // the nine staged tables (functions of the vocab alone, host-staged at
        // load — the seventh is the pad law's offset row), and the `[rows,
        // 64]` i32 idx stick out. The vocab and the row count ride the node
        // (never a model name); every constexpr below derives from them.
        SubOp::Sample { .. } => TritonKernelRow::Spliced {
            src: include_str!("../../../../kernels/sample_fwd.py"),
            file: "sample_fwd.py",
            entry: "sample_fwd",
            program: Program::Sample,
        },
        // ⛔⭐ THE OPS `lower_one_node` NEVER ROUTES HERE — enumerated by NAME, never
        // `_`, so adding a SubOp is an E0004 in this crate too. `lower_one_node`'s own
        // match is the gate: these kinds have their own arms there (attention's
        // const-generic geometry door, the host-routed rmsnorm pair, the by-name
        // refusals), and a kind reaching THIS match means the routing changed — the
        // message names what must land, and no `_` arm can swallow it.
        SubOp::RmsNormReduce { .. }
        | SubOp::RmsNormApply { .. }
        | SubOp::SumReduce { .. }
        | SubOp::GateSplit { .. }
        | SubOp::GateApply
        | SubOp::Concat { .. }
        | SubOp::GateScale
        | SubOp::LoadRows { .. }
        | SubOp::EmbeddingGather { .. }
        | SubOp::VisionRope
        | SubOp::VarlenAttention { .. }
        | SubOp::EncoderAttn { .. }
        | SubOp::GatedDeltaNet
        | SubOp::Mamba2 { .. }
        | SubOp::KvAppend { .. }
        | SubOp::Mean
        | SubOp::SliceCols { .. }
        | SubOp::MlaRopeQ { .. }
        | SubOp::MlaAppend { .. }
        | SubOp::HeadMatmul { .. }
        | SubOp::MlaAttend { .. }
        // ⛔ AND THE 2b EXPANSION KINDS, named here instead of `expansion_ops!()`: the
        // 2a routing above made the macro's patterns for THOSE kinds unreachable
        // (unreachable_patterns is `-D warnings`), and the remaining members are a
        // fixed list the registry's `@expansion` section states — a new expansion op
        // is E0004 here until it gets its own row or refusal, exactly as before.
        // The remaining router rows are the biased routers (the Phase-2b
        // worklist); the rest have their own `lower_one_node` arms.
        | SubOp::KvEncode { .. }
        | SubOp::KvStage { .. }
        | SubOp::AttnPackedKv
        | SubOp::RouteSigmoidBias { .. }
        | SubOp::RouteBias { .. }
        | SubOp::ExpertAct { .. }
        | SubOp::SampleRowsGather
        | SubOp::SampleRowsScatter
        | SubOp::AllRowsMatmul
        // ⛔ THE CHAINED HEAD'S PAIR — its by-name refusals DIED with the
        // chained-head emission rung: both ops are HAND-MINTED KTIR programs
        // (`lower_one_node`'s chain arms, the spyre emitter — the door bodies
        // `lk::embed_row_gather`/`lk::chain_stage`, never Triton kernels), so
        // they are ordinary members of the "not a spliced kind" class: reaching
        // the splice means the routing changed, not that a kernel is missing.
        | SubOp::EmbedRowGather { .. }
        | SubOp::ChainStage { .. } => TritonKernelRow::Refused(
            "not a spliced kind — `lower_one_node` owns this op's lowering (its own arm, a \
             host routing, or its own by-name refusal); reaching the splice means the \
             routing changed, and the fix is a family function plus a kernel",
        ),
        // A DFlash2 drafter's ops and its target's capture: Splash's kernels, ported as
        // the GPU target's opcode lowerings alone.
        SubOp::CaptureHidden { .. }
        | SubOp::DraftConv { .. }
        | SubOp::DraftAttention { .. }
        | SubOp::DraftContextKv { .. }
        | SubOp::DraftWindowStore
        | SubOp::DraftWindowLoad
        | SubOp::DraftSelect => TritonKernelRow::Refused(
            "a DFlash2 drafter's op (or its target's capture): its kernels are Splash's, \
             lowered on the GPU target alone — a spyre drafter needs its kernels first",
        ),
    }
}

/// THE SPLICE — the ONLY producer for a spliced kind. Compile the kernel the registry
/// names for this node and hand back the [`EmittedOp`]: `EmittedOp::bare(name)` with
/// `ktir` set.
///
/// There is no `Ok(None)` and no builder to fall through to: every spliced kind either
/// emits or the bake stops, loudly, naming the kernel capability that must land. The
/// shape guards below are the work list — each one dies when its kernel states that
/// shape, and the end state has none.
///
/// The name is the builder's own law — `rmsnorm_s{node.id}` — so the spliced op's
/// `op_name` and the emulator's function key follow the same naming law the builder
/// path established. That is what the golden's `op_name` pins.
///
/// ⭐ ONE NODE MAY LOWER TO MORE THAN ONE OP, and only the splice knows which kinds:
/// [`lower_all`] is the entry the walk calls, and it routes every one-op kind here.
pub fn lower<T: ktir_superdsc::collective::Tp, F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    // Whether this bundle's rows are separate requests (the lm-head fold's own fact).
    rows_are_requests: bool,
) -> Result<EmittedOp<T>, String> {
    lower_one(node, ir, rows_are_requests)
}

/// The prefill lm-head tail predicate, stated ONCE — every consumer of the fold
/// (the `lower_all` rewrite, the one-op `lower`'s routing echo below, and the
/// bake-time numeric gate's tail compare, which states the fold's last-row law
/// against the golden) reads the same conjuncts. The tail is the lm-head's chain to the draw
/// ([`lm_head_tail`], by data flow, never by width: a layer's q projection can be as wide as the
/// vocabulary). Only the tail's own rows are dead ([`tensor_feeds_result_through_row_local_ops`]).
/// The last conjunct names the fold's own product: a matmul whose activation is the
/// beyond-the-graph `LAST_HIDDEN` staging is the fold's re-lowered half-2
/// ALREADY — never a tail to fold (at m=1 the rows conjunct excluded it; at
/// m=S the activation must).
pub fn is_prefill_lm_head_tail<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    rows_are_requests: bool,
) -> bool {
    // The tail is the lm-head's chain to the draw, by data flow ([`lm_head_tail`]); every caller
    // (the `lower_all` rewrite, the routing echo, the numeric gate) reads this one predicate.
    let feeds_the_tail_product = lm_head_tail(ir).is_some_and(|tail| tail.contains(&node.id));
    // A projection's rows are its ACTIVATION's: a folded tail that gathers is declared one row from
    // the projection's output down (`subtile_ir::mint_sample`, so the gather's operand is a whole
    // one-row tensor), while the prompt rows it folds over are still `mq`. Every other tail op, and
    // every projection of a tail that does not gather, has the same rows in and out.
    let rows = match &node.op {
        SubOp::MatmulTile { .. } => node.inputs.first().map_or(0, |a| a.region.rows.len()),
        _ => node.output.region.rows.len(),
    };
    feeds_the_tail_product
        && rows > 1
        && !rows_are_requests
        // ⭐ THE FOLD'S HALF-2 IS NEVER A TAIL TO FOLD — its activation is the
        // reserved `LAST_HIDDEN` staging, a synthetic BEYOND the graph (an id
        // past `ir.tensors`); a graph matmul's activation is always a graph
        // tensor. At m=1 the rows conjunct alone excluded the half-2; at m=S
        // this conjunct does, and no graph node changes side.
        && node
            .inputs
            .first()
            .is_some_and(|a| a.tensor.index() < ir.tensors.len())
        && tensor_feeds_result_through_row_local_ops(ir, node.output.tensor)
}

/// The lm-head and its tail, by data flow: walked back from the draw's logits
/// ([`SAMPLE_LOGITS_INPUT`]) through single-input epilogue ops (soft cap, scale, a split
/// vocabulary's all-gather) to the first matmul, which is the lm-head. Every node writing that
/// chain is the tail. `None` when the chain meets any other op.
///
/// [`SAMPLE_LOGITS_INPUT`]: scratchy_subtile::subtile_ir::SAMPLE_LOGITS_INPUT
pub fn lm_head_tail<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
) -> Option<Vec<scratchy_subtile::subtile_ir::SubtileId>> {
    let mut t = match ir
        .nodes
        .iter()
        .find(|n| matches!(n.op, SubOp::Sample { .. }))
    {
        Some(draw) => {
            draw.inputs
                .get(scratchy_subtile::subtile_ir::SAMPLE_LOGITS_INPUT)?
                .tensor
        }
        None => ir.result,
    };
    let mut tail = Vec::new();
    loop {
        let writers: Vec<&SubtileNode<F>> =
            ir.nodes.iter().filter(|n| n.output.tensor == t).collect();
        let first = writers.first()?;
        tail.extend(writers.iter().map(|n| n.id));
        match &first.op {
            // The projection — the chain's end.
            SubOp::MatmulTile { .. } => return Some(tail),
            // A single-input epilogue: the chain continues through its one input, which every
            // tile of it reads. The reduce-scatter is one too (row `r` of its output is row `r`
            // of the sums, my columns — no row mixing), so a split projection's tail passes
            // through the scatter and its gather alike.
            SubOp::TanhSoftCap { .. }
            | SubOp::ScalarMul { .. }
            | SubOp::AllGather { .. }
            | SubOp::ReduceScatter { .. }
                if writers.iter().all(|n| {
                    n.inputs.len() == 1 && n.inputs[0].tensor == first.inputs[0].tensor
                }) =>
            {
                t = first.inputs[0].tensor;
            }
            _ => return None,
        }
    }
}

/// The rung's extent pair, proven to describe its graph: minted from the rung
/// ([`QueryExtent::of_baked_rung`]) and checked once by [`Self::of`] against every node that spends
/// it (every `AttnDecode`'s query rows, every prefill lm-head tail matmul's activation rows).
/// Holders take the agreement as given.
///
/// [`QueryExtent`]: ktir_superdsc::sdsc_abstract::QueryExtent
/// [`QueryExtent::of_baked_rung`]: ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphExtent(ktir_superdsc::sdsc_abstract::QueryExtent);

impl GraphExtent {
    /// THE MINT — `extent` checked against `ir`, the graph it is the rung of. `rows_are_requests`
    /// is the rung's row kind, which decides whether the lm-head tail folds (the fold's own
    /// predicate reads it). A disagreement is a bake bug, named here by the node that disagrees.
    pub fn of<F: scratchy_subtile::subtile_ir::RopeForm>(
        ir: &SubtileIR<F>,
        extent: ktir_superdsc::sdsc_abstract::QueryExtent,
        rows_are_requests: bool,
    ) -> Result<Self, String> {
        let want = extent.graph_rows().get();
        for node in &ir.nodes {
            let spent = match &node.op {
                SubOp::AttnDecode { .. } => {
                    Some(("AttnDecode query rows", node.output.region.rows.len()))
                }
                SubOp::MatmulTile { .. }
                    if is_prefill_lm_head_tail(node, ir, rows_are_requests) =>
                {
                    node.inputs
                        .first()
                        .map(|a| ("prefill lm-head tail activation rows", a.region.rows.len()))
                }
                _ => None,
            };
            if let Some((what, rows)) = spent
                && rows != want
            {
                return Err(format!(
                    "the rung's extent pair (per-request {} × {} request(s) = {want} row(s)) does \
                     not describe its graph: node s{} ({what}) runs {rows} row(s) — the mint and \
                     the graph come from different rungs",
                    extent.per_request().get(),
                    extent.requests().get(),
                    node.id.index(),
                ));
            }
        }
        Ok(Self(extent))
    }

    /// The proven pair.
    pub const fn extent(self) -> ktir_superdsc::sdsc_abstract::QueryExtent {
        self.0
    }

    /// The pair's per-request width.
    pub const fn per_request(self) -> ktir_superdsc::sdsc_abstract::RungWidth {
        self.0.per_request()
    }

    /// The pair's request count.
    pub const fn requests(self) -> ktir_superdsc::sdsc_abstract::RungCap {
        self.0.requests()
    }

    /// The pair's held product — the graph's own row count, proven by [`Self::of`].
    pub const fn graph_rows(self) -> ktir_superdsc::sdsc_abstract::RungWidth {
        self.0.graph_rows()
    }
}

/// EVERY OP THE SPLICE EMITS FOR ONE NODE. Every kind is one op except the prefill
/// lm-head tail, whose fold is TWO — the answer-row extraction (its own program, the
/// reserved `LAST_HIDDEN_TID` staging) plus the re-lowered m=S matmul — main's
/// `lower_prefill_lm_head_at_m1` shape, stated at the rung's own request count
/// (exactly m=1 there, byte-identical).
pub fn lower_all<T: ktir_superdsc::collective::Tp, F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    rows_are_requests: bool,
    // ⭐ THE QUERY'S EXTENT PAIR, PROVEN AGAINST THIS GRAPH ([`GraphExtent`]) — the same
    // witness `lower_attn` takes. The lm-head tail's fold is the reader here: it mints the
    // tail's [`AnswerRows`] from the pair. Every other interception ignores it, exactly as the
    // decode and batch arms of `lower_attn` read the graph's rows and never the pair's split.
    query_rows: GraphExtent,
) -> Result<Vec<EmittedOp<T>>, String> {
    // ── THE HEAD-NORM SANDWICH'S THREE SEATS — the split (head) is where the fused
    // programs (one per norm reading the view) are emitted; the flatten-backs (tails) and
    // the middles (norms) self-identify as fused-away and emit NOTHING. The match is
    // dataflow-based ([`sandwiches_at_split`]), so it is a pure function of the graph — every walk
    // reaches the same answer at the same nodes, and any failed check falls back to
    // the byte-identical un-fused lowering (the ordinary reshape/norm rows below).
    // ⛔ THE MATCHER ACCEPTS GAINED (`Scale`/`OnePlusScale`) AND `RmsNormUnit`
    // MIDDLES. The two gained conventions are two ENTRIES of the same windowed
    // body (`windowedrmsnorm_gained_fwd` / `windowedrmsnorm_oneplus_fwd`), and the
    // door reads the oneplus form's offset off the program's own addf — the same
    // law the plain rmsnorm row carries — so neither convention needs to stay
    // un-fused: the matcher is a pure function of the graph either way.
    if let SubOp::Reshape { .. } = &node.op {
        if is_sandwich_flatten(node, ir) {
            return Ok(Vec::new());
        }
        if let Some(sandwiches) = sandwiches_at_split(node, ir) {
            let mut programs = Vec::new();
            for sandwich in &sandwiches {
                programs.extend(lower_sandwich_node(sandwich)?);
            }
            return Ok(programs);
        }
    }
    if matches!(&node.op, SubOp::RmsNorm { .. } | SubOp::RmsNormUnit { .. })
        && is_sandwich_norm(node, ir)
    {
        return Ok(Vec::new());
    }
    let is_prefill_lm_head_tail = is_prefill_lm_head_tail(node, ir, rows_are_requests);
    if let SubOp::MatmulTile { .. } = &node.op
        && is_prefill_lm_head_tail
    {
        return lower_prefill_lm_head_fold(node, ir, query_rows);
    }
    // ⭐ THE LOGITS SCALARMUL IS THE TAIL'S SECOND HALF — main's own law
    // (`lower_scalarmul_node(&node_at_one_row(node), …)` under the same
    // `is_prefill_lm_head_tail`), stated at the rung's own request count: the
    // m>1 matmul above it is folded to the m=S tail that writes S logits rows,
    // so the scale must run over those S rows too. Left un-folded it scales
    // mq × vocab logits of which mq−S rows were never written — row 0 is still
    // right (which is why text A/Bs pass), but the device pays mq−S rows of
    // reads of unwritten logits for nothing.
    if let SubOp::ScalarMul { .. } = &node.op
        && is_prefill_lm_head_tail
    {
        let at_tail = node_at_tail_rows(node, tail_requests(query_rows));
        return lower_one(&at_tail, ir, rows_are_requests).map(|e| vec![e]);
    }
    // ⭐ AND THE LOGITS TANH-SOFTCAP IS THE TAIL'S THIRD KIND — the same
    // `node_at_tail_rows` law (main gives TanhSoftCap the fold ScalarMul has):
    // the softcap sits ON the logits, so the folded tail caps the S written rows
    // of them instead of mq rows of which mq−S were never written.
    if let SubOp::TanhSoftCap { .. } = &node.op
        && is_prefill_lm_head_tail
    {
        let at_tail = node_at_tail_rows(node, tail_requests(query_rows));
        return lower_one(&at_tail, ir, rows_are_requests).map(|e| vec![e]);
    }
    // ⭐ THE TOKEN DRAW NEEDS NO ARM OF ITS OWN — the mint states its window:
    // `mint_sample`'s Folded arm reads the rung's request count and hands the
    // node the `[S, vocab]` region the folded tail writes (row 0 alone at
    // S = 1), so the ordinary one-op row below lowers the draw as minted and
    // the splice never re-derives the window (the draw's kernel view IS the
    // region — both corners 0, extents free — the law `lower_one`'s
    // whole-region guard already states for it).
    // ⭐ A KV WRITER IS TWO PROGRAMS: the rotation (`rope.py`, the node's own output) and the paged
    // write that scatters the rotated K and the V into the pools (`reshape_and_cache_head_major.py`) — spyre-
    // inference's `do_kv_cache_update`, run before the step's attention reads the pages.
    if let SubOp::RopeAppend { .. } = &node.op {
        return Ok(vec![
            lower_one(node, ir, rows_are_requests)?,
            lower_kv_write(node, ir)?,
        ]);
    }
    // ⭐ AN UN-ROTATED KV WRITER IS ITS PAGED WRITE ALONE — the float8 cache's (`KvCodec::Fp8E4m3`:
    // its K and V are its `KvQuantize`s) and any other.
    if let SubOp::KvAppend { .. } = &node.op {
        return Ok(vec![lower_kv_write(node, ir)?]);
    }
    lower_one(node, ir, rows_are_requests).map(|e| vec![e])
}

/// The folded lm-head tail's own row window — the FIRST `s` rows (the region's own
/// `rows.start`, length `s`) of the input and the output, where `s` is the rung's
/// request CAPACITY: the folded tail writes the `[S, vocab]` prefix of the `[mq, vocab]`
/// logits storage (request r's row is row r), so its consumers run over exactly those
/// rows. At `s = 1` this is main's own one-row law, byte-identical.
fn node_at_tail_rows<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    s: u32,
) -> SubtileNode<F> {
    let s_rows = |tr: &scratchy_subtile::subtile_ir::TensorRegion| {
        scratchy_subtile::subtile_ir::TensorRegion {
            tensor: tr.tensor,
            region: scratchy_subtile::subtile_ir::Region {
                rows: scratchy_subtile::subtile_ir::Range::new(
                    tr.region.rows.start,
                    Extent::lit(s),
                ),
                cols: tr.region.cols,
            },
        }
    };
    let mut inputs = node.inputs.clone();
    if let Some(a) = inputs.first_mut() {
        *a = s_rows(a);
    }
    SubtileNode {
        id: node.id,
        op: node.op,
        inputs,
        output: s_rows(&node.output),
    }
}

/// The folded tail's own row count — the rung's request capacity `S` off the extent
/// pair the walk hands every lowering. The tail writes `S` rows on every launch of the
/// rung, including the empty windows a launch seated fewer requests leaves (their
/// logits rows are pads, never read); the readback takes the live count off the
/// launch's own slot list.
fn tail_requests(query_rows: GraphExtent) -> u32 {
    query_rows.extent().requests().get()
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE HEAD-NORM SANDWICH — `Reshape{Times(H)} → RmsNorm/RmsNormUnit → Reshape{Times(1)}`,
//  gemma-4's per-head q/k norms (87% of its descriptors when un-fused), fused to ONE
//  windowed program over the ORIGINAL tensor with both reshapes deleted.
//
//  The flatten-back proof the match demands: the split states `Times(H)` (a per-head view
//  multiplies rows), the flatten states `Times(1)`, both preserve the element count and
//  row-major order (the Reshape law), and the flatten's `[rows, cols]` must equal the
//  SPLIT'S INPUT's `[rows, cols]` — the same extents, not merely the same count, so the
//  flatten restores exactly the arrangement the split left and head window `h` of the
//  output is the split input's columns `h·D..(h+1)·D`.
//
//  A view read by SEVERAL such norms (a shared per-head K view, normalized gained for K
//  and unit for V) folds to one windowed program per norm, every one over the original
//  tensor: the view is bytes nobody needs once every reader of it is fused.
//
//  ⛔ EVERY CHECK IS A REFUSAL BACK TO THE UN-FUSED PATH. Any reader of the split's
//  output that is not such a norm (a skip connection reading the per-head rows), any op
//  between norm and flatten, an in-place alias (split output == flatten output), a windowed region (the
//  splice's own addition: the kernel addresses the TENSOR BASES where the builder's
//  `load_region` honored a region's corner) — the matcher returns `None` and all three
//  nodes lower exactly as they did before this existed, through their ordinary rows.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The matched sandwich, carried from the split (the one position the fused program
/// is emitted from) to the mint.
struct HeadNormSandwich<'a, F: scratchy_subtile::subtile_ir::RopeForm> {
    /// The split `Reshape{Times(H)}` node.
    split: &'a SubtileNode<F>,
    /// The per-head norm node (gained or unit).
    norm: &'a SubtileNode<F>,
    /// The flatten-back `Reshape{Times(1)}` node.
    flatten: &'a SubtileNode<F>,
    /// The per-head width `D` (the split's output columns). The head COUNT is not
    /// carried: it is `full / D` of the split input's own extents, re-derived by the
    /// spec and the door alike, so no second spelling can disagree.
    head_dim: u32,
    /// The norm's epsilon, read once here so the mint states one value.
    eps: f32,
    /// Whether the norm carries a gamma row (`RmsNorm`) or not (`RmsNormUnit`).
    gained: bool,
    /// Whether the gained form is the `(1 + w)` convention — a THIRD entry of the
    /// same windowed body whose gamma leg adds `GAIN_OFFSET` over the load. Kept
    /// separate from `gained`: the unit form is neither, and the two gained
    /// conventions differ in the ENTRY and one constexpr only, never in bindings.
    oneplus: bool,
}

/// The nodes reading `t` (any region of it) — the consumers a single-use match demands.
fn consumers_of<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    t: scratchy_subtile::subtile_ir::TensorId,
) -> Vec<&SubtileNode<F>> {
    ir.nodes
        .iter()
        .filter(|n| n.inputs.iter().any(|r| r.tensor == t))
        .collect()
}

/// Whether `n`'s input region is the WHOLE of `t` at the norm's own output extents —
/// the fused norm must read every element of the re-laid view (a partial read means a
/// window this fusion cannot state).
fn reads_whole<F: scratchy_subtile::subtile_ir::RopeForm>(
    n: &SubtileNode<F>,
    t: scratchy_subtile::subtile_ir::TensorId,
) -> bool {
    let Some(r) = n.inputs.iter().find(|r| r.tensor == t) else {
        return false;
    };
    r.region.rows.start == 0
        && r.region.cols.start == 0
        && r.region.rows.len() == n.output.region.rows.len()
        && r.region.cols.len() == n.output.region.cols.len()
}

/// The node whose OUTPUT is `t`, if exactly one — the producer a chain-walk follows
/// upward. `None` for a source (no producer) or a tensor two nodes write (not a chain).
fn producer_of<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    t: scratchy_subtile::subtile_ir::TensorId,
) -> Option<&SubtileNode<F>> {
    let mut it = ir.nodes.iter().filter(|n| n.output.tensor == t);
    let p = it.next()?;
    it.next().is_none().then_some(p)
}

/// Match the sandwiches AT THE SPLIT — the one position their fused programs are
/// emitted from. The split is a pure view (the Reshape law: the same bytes, re-read as
/// `H` rows of `D` per row), so a per-head norm reading the WHOLE view reads exactly
/// the split source's head windows. The view folds away when EVERY reader of it is a
/// per-head norm whose only reader is a flatten-back restoring the source's extents —
/// one sandwich per such norm, each its own windowed program over the split's SOURCE.
/// One reader is the q/k norm; two are a shared per-head K view normalized twice
/// (gained for K, unit for V). Any other reader of the view (a skip connection reading
/// the per-head rows) means the view's bytes are needed: nothing folds, and every node
/// lowers through its ordinary row.
///
/// Both gained conventions and the unit form match: the gained forms are two entries
/// of the same windowed body, and the door resolves the OnePlusScale form's offset off
/// the program's own addf (the plain rmsnorm row's law), so the matcher stays a pure
/// function of the graph for every convention.
fn sandwiches_at_split<'a, F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &'a SubtileNode<F>,
    ir: &'a SubtileIR<F>,
) -> Option<Vec<HeadNormSandwich<'a, F>>> {
    use scratchy_subtile::subtile_ir::RowScale;
    let SubOp::Reshape {
        rows: RowScale::Times(heads),
        cols: head_dim,
    } = &node.op
    else {
        return None;
    };
    // A per-head view MULTIPLIES rows; `Times(1)` is a shape-preserving op's non-view.
    if heads.get() == 1 {
        return None;
    }
    if node.inputs.len() != 1 {
        return None;
    }
    let src = &node.inputs[0];
    // ⭐ THE SPLICE'S OWN LAW, the one the builder did not need: the kernel addresses
    // the TENSOR BASES (its descriptors bind the split's source and the flatten's
    // output directly), where the builder's `load_region` honored a region's corner.
    // A windowed sandwich stays un-fused — the ordinary reshape + norm + reshape rows
    // spell it.
    if !whole_region(ir, src) {
        return None;
    }
    let readers = consumers_of(ir, node.output.tensor);
    if readers.is_empty() {
        return None;
    }
    readers
        .into_iter()
        .map(|norm| sandwich_at_norm(node, norm, *head_dim, ir))
        .collect()
}

/// Whether `tr` is the WHOLE of its tensor — the corner at the base and every row and
/// column read, the one region the windowed kernel's base-bound descriptors address.
fn whole_region<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    tr: &scratchy_subtile::subtile_ir::TensorRegion,
) -> bool {
    let s = &ir.tensors[tr.tensor.index()];
    tr.region.rows.start == 0
        && tr.region.rows.len() == s.rows.len()
        && tr.region.cols.start == 0
        && tr.region.cols.len() == s.cols.len()
}

/// The one sandwich `norm` closes over the per-head view `split` writes: `norm` reads
/// the whole view, and its only reader is the flatten-back restoring the split source's
/// extents. `None` for any other reader of the view — which refuses the view's fold.
fn sandwich_at_norm<'a, F: scratchy_subtile::subtile_ir::RopeForm>(
    split: &'a SubtileNode<F>,
    norm: &'a SubtileNode<F>,
    head_dim: u32,
    ir: &'a SubtileIR<F>,
) -> Option<HeadNormSandwich<'a, F>> {
    use scratchy_subtile::subtile_ir::RowScale;
    let src = &split.inputs[0];
    let split_out = split.output.tensor;
    let (eps, gained, oneplus) = match &norm.op {
        SubOp::RmsNorm {
            eps,
            gain: GainConvention::Scale,
        } => (*eps, true, false),
        SubOp::RmsNorm {
            eps,
            gain: GainConvention::OnePlusScale,
        } => (*eps, true, true),
        SubOp::RmsNormUnit { eps } => (*eps, false, false),
        _ => return None,
    };
    if gained && norm.inputs.len() != 2 || !gained && norm.inputs.len() != 1 {
        return None;
    }
    if !reads_whole(norm, split_out) {
        return None;
    }
    // The norm's single consumer must be the flatten-back, restoring the split's input.
    let norm_out = norm.output.tensor;
    let [flatten] = consumers_of(ir, norm_out)[..] else {
        return None;
    };
    let SubOp::Reshape {
        rows: RowScale::Times(one),
        cols: flat_cols,
    } = &flatten.op
    else {
        return None;
    };
    if one.get() != 1 {
        return None;
    }
    // THE FLATTEN-BACK PROOF: same extents as the split's input, so the flat
    // arrangement — and therefore each head window — is restored exactly. A
    // same-count/different-shape flatten (e.g. `[m, H·D] → [m·D, H]`) permutes
    // elements and is NOT this fusion.
    if flatten.inputs.len() != 1
        || flatten.inputs[0].tensor != norm_out
        || flatten.output.region.rows.len() != src.region.rows.len()
        || *flat_cols != src.region.cols.len()
        || flatten.output.tensor == split_out
    {
        return None;
    }
    // The splice's base-bound law (above, for the source) for the output and gamma.
    if !whole_region(ir, &flatten.output) || gained && !whole_region(ir, &norm.inputs[1]) {
        return None;
    }
    Some(HeadNormSandwich {
        split,
        norm,
        flatten,
        head_dim,
        eps,
        gained,
        oneplus,
    })
}

/// Whether `node` is the MIDDLE (norm) of a sandwich matched at its own split — the
/// node whose program is emitted there and whose own lowering must therefore be NOTHING.
fn is_sandwich_norm<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> bool {
    let Some(x) = node.inputs.first() else {
        return false;
    };
    producer_of(ir, x.tensor).is_some_and(|split| {
        sandwiches_at_split(split, ir).is_some_and(|ss| ss.iter().any(|s| s.norm.id == node.id))
    })
}

/// Whether `node` is the TAIL (flatten-back) of a sandwich — same derivation, one hop up.
fn is_sandwich_flatten<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> bool {
    let Some(x) = node.inputs.first() else {
        return false;
    };
    producer_of(ir, x.tensor).is_some_and(|norm| is_sandwich_norm(norm, ir))
}

/// Lower the per-head norm SANDWICH to ONE program — the norm applied to head windows
/// of the ORIGINAL tensor, both reshapes deleted. [`HeadNormSandwich`]'s docs carry
/// the proof; this mints the kernel: `windowedrmsnorm.py`'s gained, oneplus, or unit
/// entry, compiled at the sandwich's own geometry, bound to the split's SOURCE `x`, the
/// gamma row (gained form only) and the flatten's OUTPUT — the same
/// synthetic-node-and-mint shape the prefill lm-head fold uses for `lmlast.py`.
fn lower_sandwich_node<
    T: ktir_superdsc::collective::Tp,
    F: scratchy_subtile::subtile_ir::RopeForm,
>(
    sandwich: &HeadNormSandwich<'_, F>,
) -> Result<Vec<EmittedOp<T>>, String> {
    let HeadNormSandwich {
        split,
        norm,
        flatten,
        head_dim,
        eps,
        gained,
        oneplus,
    } = sandwich;
    let x_r = &split.inputs[0];
    let out_r = &flatten.output;
    let (m, full) = (out_r.region.rows.len(), out_r.region.cols.len());
    if *head_dim == 0 || full % head_dim != 0 {
        return Err(format!(
            "triton splice: rmsnorm_s{} (head-norm sandwich): the output t{} is [{m}, {full}] \
             over head dim {head_dim}, which does not divide — a per-head window must tile the \
             width exactly",
            split.id.index(),
            out_r.tensor.index()
        ));
    }
    let heads = full / head_dim;
    let src = include_str!("../../../../kernels/windowedrmsnorm.py");
    // THREE entries, one body: the matcher's own convention triple, stated as the
    // entry name only — the bindings are identical across the gained forms, and the
    // oneplus entry is the only one that takes `GAIN_OFFSET`.
    let entry = match (*gained, *oneplus) {
        (true, true) => "windowedrmsnorm_oneplus_fwd",
        (true, false) => "windowedrmsnorm_gained_fwd",
        (false, _) => "windowedrmsnorm_unit_fwd",
    };
    let mut signature: HashMap<String, ArgSpec> = HashMap::new();
    let mut constexprs: HashMap<String, Val> = HashMap::new();
    let params: &[&str] = if *gained {
        &["desc_x", "desc_gamma", "desc_o"]
    } else {
        &["desc_x", "desc_o"]
    };
    for p in params {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
        );
    }
    let mut ce = |k: &str, v: Val| -> Result<(), String> {
        signature.insert(k.to_string(), ArgSpec::Constexpr);
        constexprs.insert(k.to_string(), v);
        Ok(())
    };
    ce("M", Val::Int(i128::from(m)))?;
    ce("D", Val::Int(i128::from(*head_dim)))?;
    ce("HEADS", Val::Int(i128::from(heads)))?;
    ce("EPS", Val::Float(f64::from(*eps)))?;
    ce("INV_D", Val::Float(1.0 / f64::from(*head_dim)))?;
    if *oneplus {
        // The convention's own `offset()` (1.0), the same value the census
        // collects and the door resolves — one constant, three readers, one
        // value, the epsilon's law.
        ce(
            "GAIN_OFFSET",
            Val::Float(f64::from(GainConvention::OnePlusScale.offset())),
        )?;
    }
    let spec = KernelSpec {
        file: "windowedrmsnorm.py".to_string(),
        kernel: entry.to_string(),
        signature,
        constexprs,
    };
    let module = compile_kernel(src, &spec, &[1])?;
    // The synthetic node: the NORM's op and id (so `mint` names it `rmsnorm_s{norm.id}`,
    // the norm whose program it is — one name per sandwich, however many norms read the
    // view), and the bindings in the kernel's parameter order — the split's source, the
    // gamma row (gained form only), the flatten's output.
    let mut inputs = vec![*x_r];
    if *gained {
        inputs.push(norm.inputs[1]);
    }
    let synth = SubtileNode {
        id: norm.id,
        op: norm.op,
        inputs,
        output: *out_r,
    };
    let program = Program::WindowedRmsNorm { unit: !*gained };
    let k = mint(&synth, &module, &program, default_bindings(&synth))?;
    let name = k.func.name.to_string();
    let mut e = EmittedOp::bare(name);
    e.ktir = Some(k);
    Ok(vec![e])
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE PREFILL TAIL'S DATAFLOW WALK — main's own law, ported verbatim.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The ROW-LOCAL op set: ops whose output row `r` depends only on input row `r` (plus
/// weights and per-row tables). The prefill lm-head fold is sound only inside this set —
/// see [`tensor_feeds_result_through_row_local_ops`].
///
/// Pub for the spyre numeric gate, which closes its fold-law set with this same
/// classifier — every compared tid whose producer is row-local, consumes a
/// fold-family tensor and feeds the result rides the fold's one-row compare —
/// so the gate states the fold the program carries, never a re-derived set.
pub fn row_local_tail_op<F: scratchy_subtile::subtile_ir::RopeForm>(op: &SubOp<F>) -> bool {
    matches!(
        op,
        SubOp::MatmulTile { .. }
            | SubOp::SumReduce { .. }
            | SubOp::Elementwise(_)
            | SubOp::SiluMul
            | SubOp::ScalarMul { .. }
            | SubOp::RmsNorm { .. }
            | SubOp::RmsNormReduce { .. }
            | SubOp::RmsNormApply { .. }
            | SubOp::RmsNormUnit { .. }
            | SubOp::TanhSoftCap { .. }
            | SubOp::ScalarWeightMul
            // ⭐ THE DRAW IS ROW-LOCAL IN THE TAIL'S OWN SENSE: it reads one
            // row region of its input (the fold's product) and writes the idx
            // stick — no row mixing — so a minted graph's feeds-walk traverses
            // it from the tail to the re-pointed result.
            | SubOp::Sample { .. }
            // ⭐ AN ALL-GATHER IS ROW-LOCAL: row `r` of its output is row `r` of every rank's
            // block, side by side — a split vocabulary projection's tail passes through it.
            | SubOp::AllGather { .. }
            // ⭐ SO IS THE REDUCE-SCATTER BEFORE IT: row `r` of its output is row `r` of the
            // sums, this rank's columns — no row mixing either.
            | SubOp::ReduceScatter { .. }
    )
}

/// Does tensor `t` feed `ir.result` through ROW-LOCAL consumers only (or is it the result)?
///
/// Pub for the spyre numeric gate, which keys its result-riding fold law on this
/// same walk — the admission predicate itself, not a re-derived guess: the result
/// takes the fold's one-row compare iff a FOLDED node's output reaches it through
/// this walk, so nothing un-folded can ride in.
///
/// The prefill lm-head fold must fire ONLY on the result's own tail. The width test alone
/// (`cols == result_cols`) was falsified by the gemma-4 parity fixture (vocab 512): its
/// GLOBAL-layer q projection is also 512 cols (4 heads × hd 128), so the fold fired there
/// too — the q matmul ran at m=1, only row 0 of the roped Q was ever real, attention saw
/// zero rows past it, and the first sampled token was garbage while every width-128
/// tensor stayed fp16-clean. A width COLLISION is not an identity.
///
/// What separates the real tail: its rows die at the result (the host reads row 0 only),
/// and everything between it and the result is ROW-LOCAL — so computing one row and
/// placing it at row 0 loses nothing. The q projection fails that: its output passes
/// through a norm, a rope, and an ATTENTION (row-mixing — output row `i` reads K/V rows
/// `0..=i`), so every one of its rows is live and folding to one row corrupts the layer.
/// Rope is excluded from the row-local set deliberately: `RopeAppend` also writes the
/// paged KV cache, a consumer the prefill graph cannot see.
pub fn tensor_feeds_result_through_row_local_ops<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    t: scratchy_subtile::subtile_ir::TensorId,
) -> bool {
    if t == ir.result {
        return true;
    }
    // Every consumer of `t` must be a row-local op whose own output keeps the property —
    // one row-mixing reader anywhere in the chain makes `t`'s other rows live and the
    // fold unsound.
    let mut any_reader = false;
    for n in &ir.nodes {
        if !n.inputs.iter().any(|i| i.tensor == t) {
            continue;
        }
        any_reader = true;
        if !row_local_tail_op(&n.op)
            || !tensor_feeds_result_through_row_local_ops(ir, n.output.tensor)
        {
            return false;
        }
    }
    any_reader
}

fn lower_one<T: ktir_superdsc::collective::Tp, F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    rows_are_requests: bool,
) -> Result<EmittedOp<T>, String> {
    // ⛔ THE ROUTING IS `lower_one_node`'s EXHAUSTIVE MATCH, and a `Refused` row here
    // is its echo: the kinds that never route here carry one, and a node that reaches
    // this check means the routing changed without adding a family function — the
    // message names the owner. Unreachable through `lower_one_node` by construction
    // (its match is exhaustive over the same enum); this is a public fn, so the echo
    // exists for the direct caller.
    let row = row(&node.op);
    let TritonKernelRow::Spliced {
        src,
        file,
        entry,
        program,
    } = &row
    else {
        let TritonKernelRow::Refused(why) = &row else {
            unreachable!()
        };
        return Err(format!(
            "triton splice: {:?} — {why}. Routing it here means adding a family \
             function and a kernel",
            node.op
        ));
    };
    // ⛔ THE LM-HEAD TAIL'S FOLD IS `lower_all`'s now — the vocab-wide m>1 matmul is
    // rewritten THERE (answer-row extraction + the re-lowered m=S matmul), so a
    // MatmulTile reaching THIS one-op body as the tail means the one-op `lower`
    // was called where the walk's `lower_all` belongs. The test is the FULL
    // [`is_prefill_lm_head_tail`] — width, m>1, rows-not-requests, AND the
    // row-local dataflow walk — because the echo must not fire on a width
    // COLLISION the walk already refused (the q-projection law: a collision
    // matmul that feeds the result through rope lowers through here normally,
    // un-folded, every row kept).
    //
    // ⭐ THE ODD VOCAB SPLICES. A decode lm_head at vocab 49155 (granite) has N odd,
    //    and the ladder's `PlanCorelets` now re-patterns an odd N to `single_corelet`
    //    (the same re-patterning the C++ itself made for `split` at one stick) — the
    //    builder path has emitted exactly this matmul for this repo's whole life, so
    //    the device runs it, and the two-corelet plan was a LADDER artifact, not a
    //    device fact.
    if matches!(node.op, SubOp::MatmulTile { .. })
        && is_prefill_lm_head_tail(node, ir, rows_are_requests)
    {
        let rows = node.output.region.rows.len();
        return Err(format!(
            "triton splice: matmul_s{} is the prefill lm-head tail (vocab-wide, m={rows}, \
             rows not requests) — the fold is `lower_all`'s; call it, not the one-op \
             `lower`",
            node.id.index()
        ));
    }
    // ⛔⛔⛔ A NODE WHOSE REGIONS ARE NOT WHOLE TENSORS IS A SHAPE ONLY A KERNEL THAT
    // STATES ITS CORNER CAN SPELL. The measured instance was the front end's COLUMN
    // CHUNKING of a wide pointwise op (`n_blocks(out_cols, nb)`; production `nb =
    // 8192`): the builder's program states each chunk's access-tile corner
    // (`load_region` honors `region.cols.start`), which the door turns into the
    // operand's column offset. MEASURED, granite-3.1-8b fp8 on card: the 12800-wide
    // MLP intermediate is TWO chunks (0..8192, 8192..12800), and a kernel stating
    // corner 0 read and wrote the FIRST chunk's columns — fluent garbage out, on a
    // divergence the whole-region golden could not see because every fixture is
    // whole-region. 2b passed only because its intermediate is 8192 = exactly one
    // block.
    //
    // ⭐ THE POINTWISE FAMILY NOW SPELLS IT: `elementwise.py` / `silumul.py` /
    // `scalarmul.py` state `N_TOTAL` (the tensor's storage width, named by the
    // descriptor's shape/strides) and `C_START` (the region's column corner, named
    // by the load/store offsets) — the same facts the builder's `load_region` /
    // `store_region` state, so the door reads the SAME region off the spliced
    // program. AND THE MATMUL FAMILY SPELLS ITS OWN ROW-0 WINDOW: `matmul.py` /
    // `matmul_fp8.py` state `M_TOTAL` (the output tensor's row extent) with the
    // `[M, N]` tile at row 0 — the prefill lm-head fold's m=S tail, whose activation
    // is the LAST_HIDDEN synthetic and whose output is the `[S, vocab]` prefix of
    // the `[mq, vocab]` logits storage. Every OTHER row states ONE whole-tensor tile at corner 0 and
    // cannot name a window, so the refusal stands for it (rope regions are whole in
    // production today), and this guard reads the REGION, not the op kind, so a
    // front-end change that windows any other op's regions reproduces the same
    // refusal with the kernel row named — a windowed kernel is the fix shape.
    // ⭐ ROPE STATES ITS OWN ROW WINDOW — `R_START` bakes the region's row corner into
    // every access tile and `Y_TOTAL` the tensor's full re-tiled height, so the
    // per-position decomposition's windowed regions ARE spellable. The law (whole
    // columns on all four regions, ONE shared row window, equal tensor heights) is
    // stated where the facts are read, in the rope arm of `kernel_spec` below — which
    // is stricter than either branch here, so the generic guard stands down for it.
    if !matches!(
        &node.op,
        SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. }
    ) {
        let states_the_corner = matches!(
            &node.op,
            SubOp::SiluMul
                | SubOp::ScalarMul { .. }
                | SubOp::MatmulTile { .. }
                | SubOp::Elementwise(
                    EwKind::Silu | EwKind::Gelu | EwKind::Add | EwKind::Mul | EwKind::Sub,
                )
        );
        // ⭐ THE TANH-SOFTCAP AND THE TOKEN DRAW STATE NEITHER CORNER — the softcap
        // kernel's view IS the region (`[M, N]`, tiles from row 0 / column 0), so BOTH
        // corners must be 0 while the extents are free: the prefill lm-head fold
        // re-lowers the vocab-wide softcap at m=S (the `[S, vocab]`
        // prefix of the `[mq, vocab]` logits storage, a legal prefix view), and the front end's chunker never tiles this
        // op (its chunk set is the elementwise/scalarmul/silumul family), so a column
        // window never arises. The draw's kernel is the same law: its view is the
        // region — the minted prefill draw reads rows 0..S of the `[mq, pad_vocab]`
        // storage (row 0 alone at S = 1), a legal prefix view — and every operand
        // the draw binds (the per-row pair, the nine tables, the idx stick) is
        // whole at corner 0.
        // The float8 cache's quantize is the same law: its view is the whole `[T, kv_width]` K or V.
        let states_neither_corner = matches!(
            &node.op,
            SubOp::TanhSoftCap { .. } | SubOp::Sample { .. } | SubOp::KvQuantize { .. }
        );
        if states_neither_corner {
            let corner0 = |tr: &scratchy_subtile::subtile_ir::TensorRegion| {
                tr.region.rows.start == 0 && tr.region.cols.start == 0
            };
            if !corner0(&node.output) || node.inputs.iter().any(|tr| !corner0(tr)) {
                return Err(format!(
                    "triton splice: {} t{} has a nonzero region corner (row {} / column {}) — \
                     the softcap kernel's view IS the region with tiles from the origin, and no \
                     constant carries a corner; a windowed softcap is a kernel-family worklist \
                     item",
                    program_stem(node, program),
                    node.output.tensor.index(),
                    node.output.region.rows.start,
                    node.output.region.cols.start,
                ));
            }
        } else if !states_the_corner {
            let whole = |tr: &scratchy_subtile::subtile_ir::TensorRegion, ir: &SubtileIR<F>| {
                let s = &ir.tensors[tr.tensor.index()];
                tr.region.rows.start == 0
                    && tr.region.rows.len() == s.rows.len()
                    && tr.region.cols.start == 0
                    && tr.region.cols.len() == s.cols.len()
            };
            if !whole(&node.output, ir) || node.inputs.iter().any(|tr| !whole(tr, ir)) {
                return Err(format!(
                    "triton splice: {} t{} has a windowed region (not the whole tensor) — the \
                     one-tile kernels state corner 0 only; the windowed-kernel family (access-tile \
                     corners stated from the region) has not landed",
                    program_stem(node, program),
                    node.output.tensor.index()
                ));
            }
        } else {
            // ⛔ THE COLUMN CORNER IS STATED; THE ROW CORNER IS NOT. The pointwise
            // kernels load at `start_m * BLOCK_M` with a `[1]` grid — row 0 — so a
            // region whose ROW corner is nonzero is still a shape this family cannot
            // spell (the prefill lm-head fold's row extraction is exactly that, and
            // it is the fold worklist item). Production chunking never moves the row
            // corner (`lower_region` tiles columns only), so this is the loud edge.
            let row0 = |tr: &scratchy_subtile::subtile_ir::TensorRegion| tr.region.rows.start == 0;
            if !row0(&node.output) || node.inputs.iter().any(|tr| !row0(tr)) {
                return Err(format!(
                    "triton splice: {} t{} has a nonzero ROW corner — the pointwise kernels \
                     load row 0 (`start_m * BLOCK_M` at a [1] grid); a row-windowed kernel is the \
                     prefill-fold worklist item",
                    program_stem(node, program),
                    node.output.tensor.index()
                ));
            }
        }
    }

    // ⛔ THE ARITY IS THE NODE'S OWN CONTRACT, stated once per op kind so the splice and
    // the builder cannot disagree about it. The builder arm's own check is identical.
    // ⭐ ROPE'S ARITY IS 3, NOT THE NODE'S INPUT COUNT: `lower_rope_node` reads only
    // `inputs[0..3]` (x, cos, sin) — a `RopeAppend` carries 6 inputs but its V and
    // KV-cache destinations flow through GRAPH edges, not through the op — so the
    // splice binds the same first three operands the builder's program does, and the
    // check below is `>= 3` exactly as the builder's own `inputs.len() < 3` refusal is.
    let arity = match &node.op {
        SubOp::RmsNorm { .. } => 2,
        SubOp::SiluMul => 2,
        // ⭐ THE MATMUL'S ARITY IS THE WEIGHT SCHEME'S OWN: `[act, weight]`, and a scheme
        // that quantizes the activation binds its weight's scale as a third operand
        // (`[act, weight_fp8, weight_scale]`, the same routing `lower_matmul_node` does on
        // `node.inputs.get(2)`). A weight's other tensors (an affine one's scales and
        // biases) resolve from the SAME weight source under tensor roles.
        SubOp::MatmulTile { weight, .. } => 2 + usize::from(weight.scheme().act.is_some()),
        SubOp::Elementwise(EwKind::Silu | EwKind::Gelu) => 1,
        SubOp::Elementwise(_) => 2,
        SubOp::ScalarMul { .. } => 1,
        SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. } => 3,
        // ⭐ SCALAR-WEIGHT MUL IS ARITY-2 (`[act, weight]`, the builder's own
        // binding). The MoE sub-ops have NO arity here any more: the registry
        // refuses them before the splice — the MoE lowers only from
        // `kernels/moe.py` through KTIR.
        SubOp::ScalarWeightMul => 2,
        // ⭐ THE SAMPLER'S ARITY IS THE MINT'S (`SAMPLE_ARITY`): the logits
        // row, its per-row seed quadruple's FOUR `[rows, 1]` word tables and
        // its per-row temperature reciprocals, then every staged
        // `SampleTable` — every kernel parameter but the output is a tape
        // operand, per the splice's own positional law. (Four word tables,
        // not one `[rows, 4]` table: the Col operand mode addresses the stick
        // head alone — the int-bcast leg's measured law — so each word rides
        // its own corner-free table, the auditor's wall-4 ruling (a); the row
        // word is GONE from the key — the P3 localization ruling, 2026-10-27,
        // request-owned noise alone.)
        SubOp::Sample { .. } => scratchy_subtile::subtile_ir::SAMPLE_ARITY,
        SubOp::TanhSoftCap { .. }
        | SubOp::RmsNormUnit { .. }
        | SubOp::Reshape { .. }
        | SubOp::KvQuantize { .. } => 1,
        // ⛔ NO `_` ARM. A spliced kind is a row above, and a row without an arity here is
        // an unreachable — the same discipline `lower_one_node`'s match holds.
        _ => {
            return Err(format!(
                "triton splice: {file} has a registry row but no arity — the row is incomplete"
            ));
        }
    };
    if node.inputs.len() < arity {
        return Err(format!(
            "triton splice: {file} t{} expects at least {} operand(s), found {}",
            node.output.tensor.index(),
            arity,
            node.inputs.len()
        ));
    }
    let BoundSpec { spec, ints } = kernel_spec(node, ir, file, entry)?;
    let m = compile_kernel(src, &spec, &grid(node, ir)?)?;
    let mut k = mint(node, &m, program, default_bindings(node))?;
    k.values = Some(declared_values(src, &spec, &ints, &m)?);
    let name = format!("{}_s{}", program_stem(node, program), node.id.index());
    let mut e = EmittedOp::bare(name);
    e.ktir = Some(k);
    Ok(e)
}

/// ⭐ THE PREFILL LM-HEAD FOLD — main's `lower_prefill_lm_head_at_m1` shape, with the
/// Triton `lmlast.py` kernel as the extraction's body. The vocab-wide lm_head cannot
/// run at m>1 (it time-tiles; per-row time-tiling is unimplemented), and only each
/// request's LAST prompt token's logits are ever read, so the tail is TWO ops:
///
/// 1. THE EXTRACTION — `lmlast_fwd` copies each request window's answer row (its
///    `r·w + selector_lastrow_col(w)`, the [`AnswerRows`] law minted from the rung's
///    own extent pair) of the `[mq, hidden]` activation into the reserved `[S, hidden]`
///    `LAST_HIDDEN_TID` staging, one single-stick tile per `(request, stick-group)`
///    (the only representable form: the source buffer is stick-major, so a wider
///    window over the row is not expressible). Its KtirNode carries `node_out_tid` =
///    the tail's OWN output tid — the door's `lmlast` arm names its copies
///    `lmlast{j}_o{tid}` after it, the same suffix the tail matmul's `matmul_o{tid}`
///    uses, so the whole tail reads as one node's — and `answer_rows` = the rows
///    themselves, the ONE statement the door's copies take each request's row from.
/// 2. THE MATMUL — the SAME node at m=S, reading the staging's whole `[S, hidden]`
///    and writing the `[S, vocab]` prefix of the `[mq, vocab]` logits storage
///    (request r's logits row is row r), through the ordinary matmul row
///    (`lower_one`, `M_TOTAL` naming the storage while the store takes the `[S, n]`
///    tile at row 0). At `S = 1` the tail is exactly the shape the PROVEN decode
///    path lowers, fp8 chain included — byte-identical, the same one-row window.
///
/// ⛔ THE ROWS ARE THE EXTENT PAIR'S OWN, STATED ONCE — not `rows.start + mq - 1`:
/// the extraction addresses the buffer the tape takes to be exactly `[mq, hidden]`
/// at row 0, which is the only shape that reaches the fold (a non-whole activation
/// region is refused by the whole-region guard before this), and the pair's held
/// product IS that `mq` by its witness ([`GraphExtent::of`], the one agreement
/// `lower_attn` spends too). At `S = 1` (`w = mq`) request 0's row is
/// `selector_lastrow_col(mq)`, exactly the single-row law, and every tile, corner and
/// constexpr the fold states is byte-identical to it.
///
/// ⛔ THE COUNT IS THE RUNG'S CAPACITY, NOT THE LAUNCH'S LIVE REQUESTS. The splice
/// extracts `S` rows on every launch of the rung — including the empty windows a
/// launch seated fewer requests than the rung packs leaves. An empty window's hidden
/// is a PAD row's: the copy is harmless, and the row is never read (the readback
/// takes `rows().take(live)` with the live count off the launch's own slot list).
fn lower_prefill_lm_head_fold<
    T: ktir_superdsc::collective::Tp,
    F: scratchy_subtile::subtile_ir::RopeForm,
>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    query_rows: GraphExtent,
) -> Result<Vec<EmittedOp<T>>, String> {
    use scratchy_subtile::subtile_ir::Region as SubRegion;

    let a = &node.inputs[0];
    let hidden = a.region.cols.len();
    let hidden_extent = a.region.cols.extent();
    // The fp16 stick — the one the door's lmlast arm checks.
    let stk = ktir_superdsc::sdsc_abstract::POOL_STICK;
    if !hidden.is_multiple_of(stk) {
        return Err(format!(
            "triton splice: matmul_s{} (prefill lm-head tail): hidden={hidden} is not a whole \
             {stk}-fp16 stick, so the last prompt row is not a run of whole stick-groups — the \
             per-stick extraction cannot address it",
            node.id.index()
        ));
    }
    // ⭐ THE PAIR DESCRIBES THIS GRAPH BY ITS WITNESS ([`GraphExtent::of`] checked this tail's
    // activation rows against the pair's product), so the pair is spent as given.
    let query_rows = query_rows.extent();
    let mq = query_rows.graph_rows().get();
    let answers = ktir_superdsc::sdsc_abstract::AnswerRows::of_extent(query_rows);
    let (w, s) = (
        query_rows.per_request().get(),
        u32::try_from(answers.count())
            .map_err(|_| "triton splice: the rung's request capacity overflows u32".to_string())?,
    );
    let last_hidden = ktir_superdsc::reserved_tids::LAST_HIDDEN_TID;
    // The bake-log proof the fold fired: every prefill rung's bake names its
    // own LAST_HIDDEN extraction — the op, the rows it takes, and the staging
    // it lands in. A rung whose bake lacks this line folded nothing. The count
    // stated is the rung's CAPACITY: a launch seated fewer requests still
    // extracts S rows, and the empty windows' rows are pad rows, never read.
    eprintln!(
        "[spyre-superdsc] prefill lm-head tail folded — lmlast_s{} extracts {} answer row(s) \
         (request r's at r·{} + {}) of {} (hidden {}) into LAST_HIDDEN t{}",
        node.id.index(),
        s,
        w,
        ktir_superdsc::sdsc_abstract::selector_lastrow_col(w as usize) as u32,
        mq,
        hidden,
        last_hidden
    );

    // ── Half 1: the extraction, through the lmlast kernel. ──
    let src = match lmlast_row() {
        TritonKernelRow::Spliced { src, .. } => src,
        TritonKernelRow::Refused(why) => return Err(why.to_string()),
    };
    let mut signature: HashMap<String, ArgSpec> = HashMap::new();
    let mut constexprs: HashMap<String, Val> = HashMap::new();
    for p in ["desc_src", "desc_dst"] {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
        );
    }
    let mut ce = |k: &str, v: Val| -> Result<(), String> {
        signature.insert(k.to_string(), ArgSpec::Constexpr);
        constexprs.insert(k.to_string(), v);
        Ok(())
    };
    ce("MQ", Val::Int(i128::from(mq)))?;
    ce("HIDDEN", Val::Int(i128::from(hidden)))?;
    ce("W", Val::Int(i128::from(w)))?;
    ce("S", Val::Int(i128::from(s)))?;
    ce("N_STICKS", Val::Int(i128::from(hidden / stk)))?;
    let spec = KernelSpec {
        file: "lmlast.py".to_string(),
        kernel: "lmlast_fwd".to_string(),
        signature: signature.clone(),
        constexprs: constexprs.clone(),
    };
    let module = compile_kernel(src, &spec, &[1])?;
    let extraction_node = SubtileNode {
        id: node.id,
        op: node.op,
        inputs: vec![*a],
        output: scratchy_subtile::subtile_ir::TensorRegion {
            tensor: scratchy_subtile::subtile_ir::TensorId::from_index(last_hidden as usize),
            region: SubRegion {
                rows: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(s)),
                cols: scratchy_subtile::subtile_ir::Range::new(0, hidden_extent),
            },
        },
    };
    let lmlast_program = match lmlast_row() {
        TritonKernelRow::Spliced { program, .. } => program,
        TritonKernelRow::Refused(why) => return Err(why.to_string()),
    };
    let mut k = mint(
        &extraction_node,
        &module,
        &lmlast_program,
        default_bindings(&extraction_node),
    )?;
    // The KtirNode's own fields: `node_out_tid` names the TAIL'S output (the door
    // names its copies `lmlast{j}_o{tid}` after it), and `answer_rows` states the rows
    // themselves — the ONE statement the door's `S · hidden/64` copies take each
    // request's row from, never re-derived from the view extents. The name is the
    // builder's `lmlast_s{id}` law.
    k.node_out_tid = Some(BufferId::new(node.output.tensor.index() as u32));
    k.answer_rows = Some(answers);
    let xname = format!("lmlast_s{}", node.id.index());
    k.func.name = Arena::global().str(xname.clone());
    let mut extract = EmittedOp::bare(xname);
    extract.ktir = Some(k);

    // ── Half 2: the SAME node at m=S, reading the staging's whole [S, hidden] ──
    let mut at_ms = node.clone();
    let s_rows = |tr: &scratchy_subtile::subtile_ir::TensorRegion| {
        scratchy_subtile::subtile_ir::TensorRegion {
            tensor: tr.tensor,
            region: SubRegion {
                rows: scratchy_subtile::subtile_ir::Range::new(
                    tr.region.rows.start,
                    Extent::lit(s),
                ),
                cols: tr.region.cols,
            },
        }
    };
    at_ms.inputs[0] = scratchy_subtile::subtile_ir::TensorRegion {
        tensor: scratchy_subtile::subtile_ir::TensorId::from_index(last_hidden as usize),
        region: SubRegion {
            rows: scratchy_subtile::subtile_ir::Range::new(0, Extent::lit(s)),
            cols: scratchy_subtile::subtile_ir::Range::new(0, hidden_extent),
        },
    };
    if let Some(w) = at_ms.inputs.get_mut(1) {
        *w = s_rows(w);
    }
    at_ms.output = s_rows(&at_ms.output);
    let matmul = lower_one(&at_ms, ir, false)?;

    Ok(vec![extract, matmul])
}

/// THE BLOCK COPY'S PRODUCER — `dst[:, off .. off + C_SRC] = src[:, src.region.cols.start ..]`:
/// the source region's column block of a `src_cols`-wide source tensor (a graph tensor, or the
/// receive window beyond the graph — a whole source is the corner-0 case), placed at the
/// destination region's column window `[0, R) × [off, off + C_SRC)` of a `dst_cols`-wide tensor:
/// one spliced `blockcopy.py` program named `name`. `node` is the collective the copy realizes —
/// its id and op key the program like every other.
pub fn lower_block_copy<
    T: ktir_superdsc::collective::Tp,
    F: scratchy_subtile::subtile_ir::RopeForm,
>(
    node: &SubtileNode<F>,
    src: scratchy_subtile::subtile_ir::TensorRegion,
    src_cols: u32,
    dst: scratchy_subtile::subtile_ir::TensorRegion,
    dst_cols: u32,
    name: &str,
) -> Result<EmittedOp<T>, String> {
    use ktir_superdsc::superdsc_opspec::{Fp16, StickExtent};
    let rows = src.region.rows.len();
    // ⭐ THE WHOLE-STICK LAW, STATED ONCE: both widths are `StickExtent`s and the column is a
    // `ColWindow`, each refusing a sub-stick value at its own constructor, so the kernel and the
    // door are handed whole sticks and restate no check of their own.
    let whole = |what: &str, r: Result<u32, String>| {
        r.map_err(|e| format!("triton splice: {name}: the block copy's {what}: {e}"))
    };
    let c_src = whole(
        "source width",
        StickExtent::<Fp16>::new(src.region.cols.len()).map(|s| s.elems()),
    )?;
    let c_src_total = whole(
        "source storage width",
        StickExtent::<Fp16>::new(src_cols).map(|s| s.elems()),
    )?;
    let c_dst = whole(
        "destination width",
        StickExtent::<Fp16>::new(dst_cols).map(|s| s.elems()),
    )?;
    let src_off = whole(
        "source column",
        ktir_superdsc::addr::col_window_of(rows, c_src_total, src.region.cols.start, Df::Fp16)
            .map(|w| w.column()),
    )?;
    let off = whole(
        "destination column",
        ktir_superdsc::addr::col_window_of(rows, c_dst, dst.region.cols.start, Df::Fp16)
            .map(|w| w.column()),
    )?;
    // ⭐ THE SOURCE-PAST-END LAW LIVES ONCE, in the SuperDSC door's `block_copy`
    // (`lower_ktir_to_superdsc`): every copy reaches it through the splice or through its own
    // callers, so it is not restated here.
    let (src_py, file, whole_entry) = match blockcopy_row() {
        TritonKernelRow::Spliced {
            src, file, entry, ..
        } => (src, file, entry),
        TritonKernelRow::Refused(why) => return Err(why.to_string()),
    };
    let mut signature: HashMap<String, ArgSpec> = HashMap::new();
    let mut constexprs: HashMap<String, Val> = HashMap::new();
    for p in ["desc_src", "desc_dst"] {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
        );
    }
    // The row blocks: the elementwise LX law over the copy's one live tile, so the program is
    // `O(rows / BLOCK_M)` straight-line copies at any width (`blockcopy.py`'s own doc says why).
    // The row count is not a constexpr: the kernel states it as `N_BLOCKS · BLOCK_M (+ TAIL_H)`.
    // A copy with no tail takes the whole-block entry, which has no `TAIL_H` to state.
    let (block_m, n_blocks, tail_h) = blocks_of(
        rows,
        c_src,
        ktir_superdsc::superdsc_opspec::BLOCK_COPY_LIVE_TILES,
    );
    let tail = std::num::NonZeroU32::new(tail_h);
    let mut stated = vec![
        ("C_SRC", c_src),
        ("C_SRC_TOTAL", c_src_total),
        ("SRC_OFF", src_off),
        ("C_DST", c_dst),
        ("COL_OFF", off),
        ("BLOCK_M", block_m),
        ("N_BLOCKS", n_blocks),
    ];
    let entry = match tail {
        None => whole_entry,
        Some(t) => {
            stated.push(("TAIL_H", t.get()));
            BLOCKCOPY_TAIL_ENTRY
        }
    };
    for (k, v) in stated {
        signature.insert(k.to_string(), ArgSpec::Constexpr);
        constexprs.insert(k.to_string(), Val::Int(i128::from(v)));
    }
    let spec = KernelSpec {
        file: file.to_string(),
        kernel: entry.to_string(),
        signature,
        constexprs,
    };
    let module = compile_kernel(src_py, &spec, &[1])?;
    let copy = SubtileNode {
        id: node.id,
        op: node.op,
        inputs: vec![src],
        output: dst,
    };
    let mut k = mint(&copy, &module, &Program::BlockCopy, default_bindings(&copy))?;
    k.func.name = Arena::global().str(name.to_string());
    let mut e = EmittedOp::bare(name.to_string());
    e.ktir = Some(k);
    Ok(e)
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  PAGED ATTENTION — spyre-inference's serving step (`SpyreHeadMajorAttentionImpl`, the decoder
//  backend its default `SPYRE_ATTN_KV_LAYOUT=head_major` selects): the KV cache write
//  (`reshape_and_cache_head_major`) and the online-softmax page walk
//  (`page_attn_head_major_decode` / `_prefill`), as `kernels/reshape_and_cache_head_major.py`,
//  `kernels/page_attn_head_major_decode.py` and `kernels/page_attn_head_major_prefill.py` —
//  their kernels, operand for operand.
//
//  * the K and V CACHE TENSORS the layout names ARE THE POOLS, read head-major as
//    `[pages, nkvh, SchedulerBlockTokens::REFERENCE, hd]` — the same bytes as the cache's `[cap, nkvh·hd]`, so the
//    graph's own tensors carry the pages and nothing is re-allocated;
//  * a PAGE is the scheduler's KV block ([`SchedulerBlockTokens::REFERENCE`] slots, the block size the worker hands
//    the engine), so a block id the scheduler allocates IS a page of these pools;
//  * the PAGE INDEX TABLE, the MASK STACK, the QUERY ROW INDEX, `kv_row_pool` and the KV WRITE
//    INDEX are the step's host sources — tensors at RESERVED tids ([`PagedStepTids`]), filled from
//    the request's blocks (spyre-inference's `SpyreAttentionMetadataBuilder.build` and
//    `kv_write_index`);
//  * the write runs BEFORE the attention — the `RopeAppend` precedes its `AttnDecode` on the tape,
//    as `do_kv_cache_update` precedes the page walk — so a step's own keys are in the pool when its
//    pages are gathered, and the attention reads nothing but the pools.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// Token slots per KV page — the scheduler's block, the block the page walk tiles (`BLOCK_SIZE`) and
/// the modulus the write's rows step by.
///
/// ⭐ spyre-inference's OWN block size, 128: `_DEFAULT_BLOCK_SIZE` (`spyre_inference/platform.py:146`),
/// which `_align_block_size` only ever aligns a user's size up to, and which every torch-spyre serve
/// runs (its compiled decode walk steps the page table and mask by 128 a trip, `affine_map<(d0)[s0]
/// -> (s0 + 128*d0)>`). Half the trips of a 64-slot page for the same context.
///
/// A whole page gathered as ONE index entry (the prompt kernel's `k_pages.index_select(0,
/// page_idx)`, every kv head) — 128 KB at 8 kv heads × 64 head dims, 256 KB at 128 — is gathered in
/// one op, as torch-spyre's compiled prefill gathers it
/// ([`ktir_superdsc::ir::bridge::tiled_op_sdsc_op::index_select_opspec`]).
///
/// ⭐ THE TWO PAGE QUANTITIES, AS TYPES — re-exported from their one home in
/// `sdsc_abstract` (the law that relates them, [`PoolPageSlots::of_scheduler_blocks`],
/// needs both types in one scope, and the dependency edge runs this crate →
/// ktir-superdsc, so that is the only home both can see):
/// [`SchedulerBlockTokens`] is the block size of the serving step we port — a TYPED
/// REFERENCE INPUT, NOT A DERIVATION, minted ONCE at
/// [`SchedulerBlockTokens::REFERENCE`]. The reference's own law for the value — a
/// multiple of 64 (`_BLOCK_SIZE_MULTIPLE`, the 128-byte fp16 stick), measured-throughput
/// argmax — is cited, not re-derived: we port the step, we do not redesign its block.
/// Every reader (the splice's walk and write, the worker, `required_block_size`) reads
/// that one value. The pool's page ([`PagedKvPool::POOL_PAGE_SLOTS`], a
/// [`PoolPageSlots`]) is a DIFFERENT quantity: before they were types, a plain integer
/// accepted either. Integer boundaries call `.get()`.
pub use ktir_superdsc::sdsc_abstract::{
    ContextPages, HeadWidth, PoolPageSlots, SchedulerBlockTokens,
};
/// The shared head facts every paged kernel's geometry states — re-exported so the leg and the tests
/// mint them from the same crate the splice reads them from.
pub use scratchy_ir::model_facts::{
    AttnScale, BlockSize, HeadDim, HeadGeometry, KvHeads, QueryHeads, RotDim, RotStart, RotWindow,
};

/// An int32 stick (spyre-inference's `INT32_ELEMS_PER_STICK`) — the baked generation's flit in
/// 4-byte elements, the stick law every `DataFormat` states (`FLIT_BYTES / element size`).
pub const INT32_STICK: u32 =
    (<ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::FLIT_BYTES
        / std::mem::size_of::<i32>() as u64) as u32;

/// ⭐ WHAT A PAGED BUNDLE'S ROWS ARE — the fact spyre-inference's dispatch reads besides the query
/// width: one sequence's query rows, or one decode row of each sequence of a batch
/// (`SPYRE_BATCHED_DECODE=1`, their default). The bake knows it (a decode rung baked wider than one
/// row carries one token of each running request); the graph does not, so it is handed in, typed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedRows {
    /// One sequence's rows: `page_attn_head_major_decode` at one row, `_prefill` past it.
    Sequence,
    /// One decode row per sequence: `batched_decode_head_major`.
    Batch,
}

impl PagedRows {
    /// The bake's `rows_are_requests`: a decode rung whose rows are separate requests is a batch.
    pub const fn of_requests(rows_are_requests: bool) -> PagedRows {
        if rows_are_requests {
            PagedRows::Batch
        } else {
            PagedRows::Sequence
        }
    }
}

/// ⭐ A DECODE BATCH'S CHUNKING — spyre-inference's `batched_decode_chunking`
/// (`spyre_attn_bucketer.py`, 297fc48) over a batch of `seqs` sequences walking `blocks` blocks:
/// `blocks_per_chunk` block slots per chunk, so a chunk gathers `entries = blocks_per_chunk · seqs`
/// pages (their target: one per core), and `num_chunks` chunks cover the walk.
///
/// Triton's gather takes at least 8 indices (`semantic.py`'s `descriptor_gather`). A chunk of 8
/// entries or more gathers its pages whole, one index a page, as theirs does. A chunk of fewer
/// cannot, and gathers each page's kv heads as the folded cache's rows instead (`rows_per_page =
/// nkvh`, the per-sequence decode kernel's `kv_row_pool` form) — OURS, not theirs: their batched
/// kernel never folds, and measured folding "roughly 1.5-2x slower" (its docstring). Its gather is
/// `entries · nkvh` rows, and only a chunk under 8 of those takes more block slots than theirs: at
/// least `ceil(8 / (seqs · nkvh))`, the slots past a sequence's blocks gathering page 0 under a fully
/// masked tile, their own padding law ("padding columns gather page 0 under an all -inf mask and
/// contribute zero").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchChunking {
    pub seqs: u32,
    pub blocks_per_chunk: u32,
    pub num_chunks: u32,
    /// The index rows one page's gather takes: 1 (the whole page), or the kv heads (each head's
    /// block, the index tables folded by kv head).
    pub rows_per_page: u32,
}

impl BatchChunking {
    /// `spyre_attn_bucketer._SPYRE_CORE_COUNT`: the cores a chunk's entries are sized to.
    pub const CORES: u32 = 32;
    /// Triton's gather floor.
    pub const GATHER_FLOOR: u32 = 8;

    /// One stick of fp16 lanes — a gathered row of the folded cache or the folded query is whole
    /// sticks of it, or the gather has no addressing for it. The pool's own stick.
    pub const STICK: u32 = ktir_superdsc::sdsc_abstract::POOL_STICK;

    /// The fold's page-side law, stated rather than relied on: the cut is `kv_heads · 2^i` rows a
    /// page with `2^i < GATHER_FLOOR`, so a page's share is `page_slots · head_size / 2^i`, whole
    /// rows of a one-stick head exactly when the floor divides the page's slots. The scheduler's
    /// block is a const, so this is a build fact.
    const PAGE_TAKES_THE_CUT: () = assert!(
        SchedulerBlockTokens::REFERENCE
            .get()
            .is_multiple_of(Self::GATHER_FLOOR),
        "a page's slots must divide by the gather floor, or a fold cut of a page is not whole rows"
    );

    /// `nkvh` and `head_size` are positive by type ([`KvHeads`], [`HeadDim`]); `seqs` is clamped to
    /// one so this `const fn` is total.
    ///
    /// The fold also reads the query's own row width, `q_width = num_heads · head_size`, and the
    /// head's: a page and a query row split into `rows_per_page` rows each, and every one of those
    /// rows must be whole sticks of what the landing reads back.
    ///
    /// Under the gather floor, the fold cuts each page (and each query row) into as many rows as
    /// reach the floor with THEIR block slots, so a chunk under the floor takes no masked block
    /// slots past theirs: the rows are `kv_heads · 2^i`, the smallest that reaches the floor and
    /// keeps a query row's share `q_width / rows` whole sticks. A page's share needs no test of its
    /// own: it is `block_size · head_size / 2^i` for a cut of `2^i` rows a kv head, and the cut
    /// never passes the floor's 8, so the share is at least 16 whole sticks. Where no such cut
    /// reaches the floor, the widest whole-stick cut is taken and the block slots make up the rest
    /// as before — the law stays total. At `kv_heads` rows a page this is the kv-head fold exactly;
    /// its cut is a cut of the same bytes into finer equal rows.
    pub const fn of(
        seqs: u32,
        blocks: u32,
        nkvh: KvHeads,
        q_width: u32,
        head_size: HeadDim,
    ) -> BatchChunking {
        let () = Self::PAGE_TAKES_THE_CUT;
        let seqs = if seqs < 1 { 1 } else { seqs };
        let theirs = {
            let j = Self::CORES / seqs;
            let j = if j < blocks { j } else { blocks };
            if j < 1 { 1 } else { j }
        };
        let rows_per_page = if theirs * seqs < Self::GATHER_FLOOR {
            let mut rows = nkvh.get();
            // Double the cut while it is short of the floor at their block slots and the doubled
            // query share is still whole sticks — and only for a head one stick wide: a kv head's
            // page is then its slots' rows one after another, so a finer cut is whole rows of it,
            // and the landing reads those rows back to back as the page (the gather's one-stick
            // frame law). Two sticks or wider, a page's sticks interleave its rows, and a sub-page
            // entry is no block of it.
            // `rows < GATHER_FLOOR` bounds it: every doubling stays below twice the floor.
            while head_size.get() == Self::STICK
                && rows < Self::GATHER_FLOOR
                && theirs * seqs * rows < Self::GATHER_FLOOR
                && q_width.is_multiple_of(rows * 2)
                && (q_width / (rows * 2)).is_multiple_of(Self::STICK)
                && q_width / (rows * 2) > 0
            {
                rows *= 2;
            }
            rows
        } else {
            1
        };
        let floor = Self::GATHER_FLOOR.div_ceil(seqs * rows_per_page);
        let blocks_per_chunk = if theirs < floor { floor } else { theirs };
        BatchChunking {
            seqs,
            blocks_per_chunk,
            num_chunks: blocks.div_ceil(blocks_per_chunk),
            rows_per_page,
        }
    }

    /// Pages one chunk gathers.
    pub const fn entries(self) -> u32 {
        self.blocks_per_chunk * self.seqs
    }

    /// Index rows one chunk gathers — `entries · rows_per_page`, the words of each chunk's page ids
    /// and of `rep_row_ids`.
    pub const fn index_rows(self) -> u32 {
        self.entries() * self.rows_per_page
    }
}

/// ⭐⭐⭐ THE PAGED STEP'S HOST SOURCES — the buffers a paged forward's attention and KV write read
/// besides the pools, at their RESERVED tids (`ktir_superdsc::reserved_tids::PAGED_STEP_BASE`): one
/// session holds every bundle's programs, so a source numbered past ONE graph can be a real tensor of
/// another, and the reserved region names the same ids for every bundle. The splice that binds them
/// and the wiring that exposes them read them here. Each is spyre-inference's own operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedStepTids {
    /// `mask_stack` `[num_blocks, padded_query_len, block_size]`: one additive tile per walked block.
    pub mask: u32,
    /// `page_index_table` `[num_blocks, INT32_ELEMS_PER_STICK]` int32: row i holds the i-th block's
    /// page id at column 0.
    pub page_table: u32,
    /// `kv_write_index`: one `[T]` int32 index per kv head, one after another — the cache row of
    /// each token of each head.
    pub write_rows: u32,
    /// `query_row_index` `[padded_query_len]` int32: the sequence's rows of the query.
    pub query_rows: u32,
    /// `kv_row_pool` `[num_pages, num_kv_heads, 1]` int32: every page's folded-cache rows
    /// `page * num_kv_heads + kv` (the decode kernel's).
    pub kv_row_pool: u32,
    /// A decode batch's `rep_row_ids` `[entries · rows_per_page]` int32 ([`BatchChunking`]): entry
    /// `j · seqs + s`'s row `a` holds `row · rows_per_page + a` of sequence `s`'s query row.
    pub rep_rows: u32,
    /// A decode batch's `chunk_page_ids` `[num_chunks, entries · rows_per_page]` int32: chunk `c`'s
    /// entry `j · seqs + s`'s row `a` holds `page · rows_per_page + a` of block slot `j` of sequence
    /// `s` (at `rows_per_page = num_kv_heads`, our fold under Triton's gather floor: [`BatchChunking`]).
    pub chunk_pages: u32,
    /// A decode batch's `mask_by_chunk` `[num_chunks, blocks_per_chunk, seqs, 1, 1, block_size]`:
    /// one row per block slot and sequence, broadcast over the kv heads in the kernel.
    pub chunk_masks: u32,
    /// The decode step's int32 zero stick, staged beside `kv_row_pool`: the add identity the chained
    /// index's run copy reads on the card.
    pub int32_zero: u32,
}

impl PagedStepTids {
    pub const RESERVED: PagedStepTids = PagedStepTids {
        mask: ktir_superdsc::reserved_tids::PAGED_MASK_TID,
        page_table: ktir_superdsc::reserved_tids::PAGED_PAGE_TABLE_TID,
        write_rows: ktir_superdsc::reserved_tids::PAGED_WRITE_ROWS_TID,
        query_rows: ktir_superdsc::reserved_tids::PAGED_QUERY_ROWS_TID,
        kv_row_pool: ktir_superdsc::reserved_tids::PAGED_KV_ROW_POOL_TID,
        rep_rows: ktir_superdsc::reserved_tids::PAGED_REP_ROWS_TID,
        chunk_pages: ktir_superdsc::reserved_tids::PAGED_CHUNK_PAGES_TID,
        chunk_masks: ktir_superdsc::reserved_tids::PAGED_CHUNK_MASKS_TID,
        int32_zero: ktir_superdsc::reserved_tids::PAGED_INT32_ZERO_TID,
    };

    /// The step's tables at attention class `class` ([`attn_step_classes`]'s order). Class 0 is
    /// [`Self::RESERVED`], so a single-class model binds the tids it always has. Later classes take
    /// [`PAGED_STEP_CLASS_STRIDE`] slots each: the seven class-dependent tables, then the
    /// per-window tables [`paged_window_of_class`] reads (query rows and the int32 zero are
    /// shared).
    pub fn of_class(class: usize) -> PagedStepTids {
        if class == 0 {
            return Self::RESERVED;
        }
        // The seven class-dependent tables, in PagedStepTids field order; class 1 takes the
        // region's BASE slot (class 0 lives on the sentinels, so no slot is wasted).
        let slot = |table: usize| {
            ktir_superdsc::reserved_tids::paged_step_class_tid(
                (class as u32 - 1) * ktir_superdsc::reserved_tids::PAGED_STEP_CLASS_STRIDE
                    + table as u32,
            )
        };
        PagedStepTids {
            mask: slot(0),
            page_table: slot(1),
            write_rows: slot(2),
            kv_row_pool: slot(3),
            rep_rows: slot(4),
            chunk_pages: slot(5),
            chunk_masks: slot(6),
            query_rows: Self::RESERVED.query_rows,
            int32_zero: Self::RESERVED.int32_zero,
        }
    }

    /// Every table a walk's trip reads at attention class `class` — its decode batch's chunk page
    /// ids and chunk masks, and every packed-prefill window's page table and mask stack
    /// ([`paged_window_of_class`]; window 0 is the class's own step tables).
    pub fn walked_sources(class: usize) -> Vec<u32> {
        let tids = Self::of_class(class);
        let mut walked = vec![tids.chunk_pages, tids.chunk_masks];
        for r in 0..ktir_superdsc::reserved_tids::PAGED_MAX_WINDOWS {
            for table in [WindowTable::PageTable, WindowTable::Mask] {
                walked.push(paged_window_of_class(class, r, table));
            }
        }
        walked
    }

    /// Is `tid` a table some class's walk reads ([`Self::walked_sources`])? The class is decoded from
    /// the tid itself ([`ktir_superdsc::reserved_tids::paged_step_class_of`]; class 0's tables are the
    /// sentinels and the window region), so this answers for every class a model can state without
    /// enumerating, or bounding, the classes.
    pub fn is_walked_source(tid: u32) -> bool {
        let class =
            ktir_superdsc::reserved_tids::paged_step_class_of(tid).map_or(0, |c| c as usize);
        Self::walked_sources(class).contains(&tid)
    }
}

/// A packed prefill window's table at an attention class: the query row index is shared by every
/// class ([`reserved_tids::paged_window_tid`]); the page table and mask stack are the class's own,
/// window 0 being the class's step tables ([`PagedStepTids::of_class`]) and later windows the class
/// region's ([`reserved_tids::paged_step_class_window_tid`]). The splice's binding and the wiring's
/// mask check both read this.
pub fn paged_window_of_class(class: usize, window: u32, table: WindowTable) -> u32 {
    use ktir_superdsc::reserved_tids::{
        ClassWindowTable, paged_step_class_window_tid, paged_window_tid,
    };
    match (class, window, table) {
        // Class 0 is the `paged_window` family, sentinels at window 0.
        (0, _, t) => paged_window_tid(window, t),
        // The query row index gathers the graph's own rows — class-independent.
        (_, _, WindowTable::QueryRows) => paged_window_tid(window, WindowTable::QueryRows),
        // Window 0 is the class's own step tables.
        (c, 0, WindowTable::PageTable) => PagedStepTids::of_class(c).page_table,
        (c, 0, WindowTable::Mask) => PagedStepTids::of_class(c).mask,
        // The windows past the first take the class region's slots.
        (c, w, WindowTable::PageTable) => {
            paged_step_class_window_tid(c as u32, w, ClassWindowTable::PageTable)
        }
        (c, w, WindowTable::Mask) => {
            paged_step_class_window_tid(c as u32, w, ClassWindowTable::Mask)
        }
    }
}

/// The graph's paged-step classes ([`AttnStepKey`]), in class order — its model's
/// ([`AttnStepKey::classes`], read off any attention's own facts). A uniform model has one class,
/// whose tids are [`PagedStepTids::RESERVED`]; a hybrid model (gemma-4: sliding and global) has one
/// per geometry, as spyre-inference builds one metadata builder per kv-cache group. The splice's
/// binding and the wiring's mint both read this list. Empty for a graph with no attention.
pub fn attn_step_classes<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
) -> Vec<AttnStepKey> {
    ir.nodes
        .iter()
        .find_map(|n| match &n.op {
            SubOp::AttnDecode { attention, .. } => Some(AttnStepKey::classes(attention)),
            _ => None,
        })
        .unwrap_or_default()
}

/// ⭐ ONE ATTENTION STEP GEOMETRY — the op's own window (`None`: causal), its kv heads, and its class
/// index, the triple a paged step's tables are specific to. All three are read off the op's own
/// facts (its mask's class and its model's attention), so a writer and its reader state the same
/// key without either looking at the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttnStepKey {
    window: Option<std::num::NonZeroU32>,
    kv_heads: scratchy_ir::model_facts::KvHeads,
    class: usize,
}

impl AttnStepKey {
    /// The key an op of `mask`'s class states in a model of `attention`. ⭐ THE CLASS ORDER is the
    /// widest window first: a sliding layer is class 0, and a full layer is class 1 in a model that
    /// has sliding layers (class 0 otherwise) — the order the reserved tids were laid in.
    pub fn of_attention(
        mask: &scratchy_subtile::subtile_ir::AttnMask,
        attention: &scratchy_ir::model_facts::Attention,
    ) -> AttnStepKey {
        let class = match mask.class() {
            scratchy_ir::model_facts::AttnClass::Sliding => 0,
            scratchy_ir::model_facts::AttnClass::Full => usize::from(attention.window().is_some()),
        };
        AttnStepKey {
            window: mask.window(),
            kv_heads: attention.class(mask.class()).kv_heads(),
            class,
        }
    }

    /// Every class of a model of `attention`, in class order: its sliding class when it has one,
    /// then its full class.
    pub fn classes(attention: &scratchy_ir::model_facts::Attention) -> Vec<AttnStepKey> {
        let sliding = attention
            .window()
            .and_then(|w| std::num::NonZeroU32::new(w.get()))
            .map(|window| scratchy_subtile::subtile_ir::AttnMask::SlidingWindow { window });
        sliding
            .into_iter()
            .chain(std::iter::once(
                scratchy_subtile::subtile_ir::AttnMask::Causal,
            ))
            .map(|mask| AttnStepKey::of_attention(&mask, attention))
            .collect()
    }

    /// The op's window, `None` for a causal one.
    pub fn window(self) -> Option<std::num::NonZeroU32> {
        self.window
    }

    /// The op's kv-head count.
    pub fn kv_heads(self) -> scratchy_ir::model_facts::KvHeads {
        self.kv_heads
    }

    /// The class index — the one its tables' tids ([`PagedStepTids::of_class`]) and its wiring
    /// step are numbered by.
    pub fn class(self) -> usize {
        self.class
    }
}

/// THE ATTENTION FAMILY's prefill kernel — `page_attn_head_major_prefill.py`, spyre-inference's
/// `page_attn_head_major_prefill_kernel`. [`lower_attn`] dispatches as spyre-inference does: this
/// kernel past one query row, [`attn_decode_row`]'s at one.
pub fn attn_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/page_attn_head_major_prefill.py"),
        file: "page_attn_head_major_prefill.py",
        entry: "page_attn_head_major_prefill_kernel",
        program: Program::PagedAttn,
    }
}

/// THE ATTENTION FAMILY's decode kernel — `page_attn_head_major_decode.py`, spyre-inference's
/// `page_attn_head_major_decode_kernel`, at one query row.
pub fn attn_decode_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/page_attn_head_major_decode.py"),
        file: "page_attn_head_major_decode.py",
        entry: "page_attn_head_major_decode_kernel",
        program: Program::PagedAttn,
    }
}

/// THE ATTENTION FAMILY's batched decode kernel — `batched_decode_head_major.py`, spyre-inference's
/// `batched_decode_head_major_kernel`, for a decode rung whose rows are separate sequences.
pub fn batched_decode_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/batched_decode_head_major.py"),
        file: "batched_decode_head_major.py",
        entry: "batched_decode_head_major_kernel",
        program: Program::PagedAttn,
    }
}

/// The paged KV write's row — `reshape_and_cache_head_major.py`, spyre-inference's
/// `reshape_and_cache_head_major_kernel`: the scatter half of a KV writer (`RopeAppend`), its own
/// program.
pub fn kv_write_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/reshape_and_cache_head_major.py"),
        file: "reshape_and_cache_head_major.py",
        entry: "reshape_and_cache_head_major_kernel",
        program: Program::PagedKvWrite,
    }
}

/// The pool a cache tensor is: `pages` of `SchedulerBlockTokens::REFERENCE` slots at `kv_width = nkvh · hd` per slot.
/// Refused unless the cache is exactly that — a whole, positive number of pages of the stated width,
/// which is the `NonZeroU32` it answers.
fn pool_pages<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    cache: &scratchy_subtile::subtile_ir::TensorRegion,
    kv_width: u32,
    what: &str,
) -> Result<std::num::NonZeroU32, String> {
    let t = &ir.tensors[cache.tensor.index()];
    let block = SchedulerBlockTokens::REFERENCE.get();
    std::num::NonZeroU32::new(t.rows.len() / block)
        .filter(|_| t.cols.len() == kv_width && t.rows.len().is_multiple_of(block))
        .ok_or_else(|| {
            format!(
                "triton splice: the {what} cache t{} is [{}, {}], which is not a whole number of \
                 {block}-slot pages at {kv_width} columns — the pool it is read as is \
                 [pages, nkvh, {block}, hd] over exactly those bytes",
                cache.tensor.index(),
                t.rows.len(),
                t.cols.len()
            )
        })
}

/// A count a graph region states, as the nonzero a paged kernel's geometry takes. A region of no
/// rows, or a walk of no pages, is a malformed graph: refused by name at the bake, never compiled
/// at an empty extent.
fn positive(n: u32, what: &str) -> Result<std::num::NonZeroU32, String> {
    std::num::NonZeroU32::new(n).ok_or_else(|| {
        format!("triton splice: {what} is zero — a paged kernel counts positive extents")
    })
}

/// A test's positive extent, as the nonzero a geometry takes.
#[cfg(test)]
fn nz(v: u32) -> std::num::NonZeroU32 {
    std::num::NonZeroU32::new(v).expect("a test extent is positive")
}

/// An attention's K and V caches are one pool read in two planes: the constructor refuses unless
/// both are the same whole number of pages at `kv_width`, and carries the one page count every
/// reader uses.
struct KvPools {
    pages: std::num::NonZeroU32,
}

impl KvPools {
    /// The sole constructor — both planes stated, both verified one pool.
    fn of<F: scratchy_subtile::subtile_ir::RopeForm>(
        ir: &SubtileIR<F>,
        k: &scratchy_subtile::subtile_ir::TensorRegion,
        v: &scratchy_subtile::subtile_ir::TensorRegion,
        kv_width: u32,
        at: &str,
    ) -> Result<Self, String> {
        let pages = pool_pages(ir, k, kv_width, "K")?;
        let v_pages = pool_pages(ir, v, kv_width, "V")?;
        if v_pages != pages {
            return Err(format!(
                "triton splice: {at}: the K pool is {pages} page(s) and the V pool {v_pages} — \
                 they are one pool in two planes and must state the same page count"
            ));
        }
        Ok(Self { pages })
    }

    /// The verified count — the only way a front reads either pool's pages.
    fn pages(&self) -> u32 {
        self.pages.get()
    }
}

/// A region that is its whole tensor, `rows × cols` — what a kernel viewing the tensor from corner
/// `[0, 0]` requires of its operand.
fn whole<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    r: &scratchy_subtile::subtile_ir::TensorRegion,
    rows: u32,
    cols: u32,
    what: &str,
) -> Result<(), String> {
    let t = &ir.tensors[r.tensor.index()];
    let (rr, rc) = (&r.region.rows, &r.region.cols);
    if t.rows.len() != rows
        || t.cols.len() != cols
        || rr.start != 0
        || rc.start != 0
        || rr.len() != rows
        || rc.len() != cols
    {
        return Err(format!(
            "triton splice: the {what} t{} is [{}, {}] read at rows {}+{} cols {}+{}; the paged \
             kernels view it whole as [{rows}, {cols}]",
            r.tensor.index(),
            t.rows.len(),
            t.cols.len(),
            rr.start,
            rr.len(),
            rc.start,
            rc.len()
        ));
    }
    Ok(())
}

/// The window's walk bound, the reference's `_max_active_blocks`: one request's queries span
/// `window + per_request − 1` positions, the block straddling the window start adds one, the pool
/// caps it: `min(pages, ceil((window + per_request − 1) / block) + 1)`.
pub fn window_walk_blocks(
    pages: u32,
    window: std::num::NonZeroU32,
    per_request: u32,
    block: u32,
) -> u32 {
    ((window.get() + per_request - 1).div_ceil(block) + 1).min(pages)
}

/// ⭐ A DECODE BATCH'S CHUNK FITS ITS POOL — it gathers fewer pages than the pool holds: a gather of
/// the whole pool faults the card (torch-spyre#4033), and this port has no per-sequence loop to
/// serve that step. The ONE statement the splice checks at the pool it lowers over and the bake's
/// placement checks again at the pool the card is given.
pub fn chunk_fits_pool(chunking: &BatchChunking, pool_pages: u32) -> bool {
    chunking.entries() < pool_pages
}

/// ⭐ THE WALK — how many blocks of the page table a rung's attention reads (`NUM_BLOCKS`): the rung's
/// swept extent in pages: every page of the context at `ActiveCap::FULL`, the pages `mq` rows fill
/// at `ActiveCap::NONE` (`mq` the arm's own fill, `per_request` one request's width). A windowed op
/// caps the walk at [`window_walk_blocks`] (`min`, never widening).
///
/// Blocks past a sequence's length carry a fully-masked tile, so a walk wider than the context costs
/// time, never correctness; a walk NARROWER than the context drops keys. So the walk is also the reach
/// of the rung: a step whose span fits `walk · SchedulerBlockTokens::REFERENCE` can run on it, whatever its
/// start — the mask stack, not the rung, says which of the walked keys each row attends. The splice
/// bakes it and the wiring states it (`PagedStep::walk`) from this one function.
pub fn walk_pages(
    context_pages: u32,
    mq: u32,
    per_request: u32,
    active_cap: ktir_superdsc::ktir_node::ActiveCap,
    window: Option<std::num::NonZeroU32>,
) -> u32 {
    walk_pages_at(
        context_pages,
        ktir_superdsc::extent::Extent::lit(mq),
        per_request,
        active_cap,
        window,
    )
    .get()
}

/// [`walk_pages`] over the rows' extent: the blocks of the walk with the dim the query's rows are
/// of where the cap sweeps none. The block, the cap, the window and the context are the rung's
/// numbers, so they are literals of it.
pub fn walk_pages_at(
    context_pages: u32,
    mq: ktir_superdsc::extent::Extent,
    per_request: u32,
    active_cap: ktir_superdsc::ktir_node::ActiveCap,
    window: Option<std::num::NonZeroU32>,
) -> ktir_superdsc::extent::Extent {
    let swept = active_cap.resolve(
        context_pages * SchedulerBlockTokens::REFERENCE.get(),
        ktir_superdsc::sdsc_abstract::POOL_STICK,
    );
    walk_of_sweep_at(
        swept,
        mq,
        context_pages,
        per_request,
        window,
        SchedulerBlockTokens::REFERENCE.get(),
    )
}

/// The blocks of `block` slots a body sweeping `swept` slots reads (its own `mq` rows when it
/// sweeps none), capped by the window and by `context_pages`. The one statement of a walk's block
/// count: [`walk_pages`] and the host's staged step (`PagedStep::walk_at`) both read it.
pub fn walk_of_sweep(
    swept: u32,
    mq: u32,
    context_pages: u32,
    per_request: u32,
    window: Option<std::num::NonZeroU32>,
    block: u32,
) -> u32 {
    walk_of_sweep_at(
        swept,
        ktir_superdsc::extent::Extent::lit(mq),
        context_pages,
        per_request,
        window,
        block,
    )
    .get()
}

/// [`walk_of_sweep`] over the rows' extent: `min(cdiv(walked, block), the window's bound, the
/// context's pages)`, the walked rows the query's own where the sweep is none.
pub fn walk_of_sweep_at(
    swept: u32,
    mq: ktir_superdsc::extent::Extent,
    context_pages: u32,
    per_request: u32,
    window: Option<std::num::NonZeroU32>,
    block: u32,
) -> ktir_superdsc::extent::Extent {
    let lit = ktir_superdsc::extent::Extent::lit;
    let walked = if swept == 0 { mq } else { lit(swept) };
    let mut blocks = walked.ceil_div(lit(block));
    if let Some(w) = window {
        blocks = blocks.min(lit(window_walk_blocks(
            context_pages,
            w,
            per_request,
            block,
        )));
    }
    blocks.min(lit(context_pages))
}

/// ⭐ THE WALK RUNGS — spyre-inference's `SpyreAttnBucketer` (`spyre_attn_bucketer.py`, 297fc48): its
/// kv buckets are the powers of two from one block up to `max_model_len`, plus `max_model_len`
/// itself, and the kernel is specialized on `num_blocks = ceil(kv / block)` of each. Over a pool of
/// `pages` pages that is every power of two below `pages`, then `pages`. A step runs on the smallest
/// rung whose walk reaches its context, so a walk is at most about twice the context it serves —
/// "the extra padding each bucket costs is absorbed by the mask".
pub fn walk_buckets(pages: u32) -> Vec<u32> {
    let mut buckets = Vec::new();
    let mut b = 1u32;
    while b < pages {
        buckets.push(b);
        b *= 2;
    }
    buckets.push(pages);
    buckets
}

/// ⭐ A PER-SEQUENCE WALK IN TRIPS — its blocks `trips · blocks`, a trip the `blocks` the prefill
/// kernel's `TRIP_BLOCKS` names. Minted only by [`Self::of`]: `GATHER_FLOOR / kv_heads` blocks a
/// trip, so a prompt trip gathers the gather floor's head-pages (`J · kv_heads = 8`), the tile one
/// page is at eight kv heads, at every width. The trip's pages sit side by side and the page body
/// runs over them, its softmax state and output rescale paid once a trip instead of once a page.
/// One block a trip when the walk is the decode kernel's (one query row), when the kv heads already
/// reach the floor, when the walk does not divide into whole trips (a gather under the floor has no
/// addressing), and when the head is wider than [`Self::TRIP_HEAD`]: the page-at-a-time walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripWalk {
    blocks: std::num::NonZeroU32,
    trips: std::num::NonZeroU32,
}

impl TripWalk {
    /// ⭐ THE WIDEST HEAD A TRIP GATHERS — two sticks. A trip's gathered tile is the floor's eight
    /// head-pages whatever the head, so its K/V tiles and its score rows grow with the head's width.
    /// MEASURED (#1501): at granite's 128-wide heads the trip is −37.5% of the walk at −13% bake
    /// RSS. At gemma-4's 512-wide global heads (8 pages a trip, one kv head) it bought no prefill at
    /// tp/1 or tp/4 and tripled the bake's peak RSS (2.7 → 8.4 GB, 3.3 → 9.3 GB), so a wider head
    /// walks a page a trip.
    pub const TRIP_HEAD: u32 = 2 * ktir_superdsc::sdsc_abstract::POOL_STICK;

    /// The law, for a walk of `walk` blocks over `nkvh` kv heads `head` wide at `rows` query rows a
    /// request.
    pub const fn of(rows: u32, walk: WalkBlocks, nkvh: KvHeads, head: HeadDim) -> TripWalk {
        let (floor, kv) = (BatchChunking::GATHER_FLOOR, nkvh.get());
        let page_at_a_time = TripWalk {
            blocks: std::num::NonZeroU32::MIN,
            trips: walk.nonzero(),
        };
        if rows == 1 || kv >= floor || !floor.is_multiple_of(kv) || head.get() > Self::TRIP_HEAD {
            return page_at_a_time;
        }
        match (
            std::num::NonZeroU32::new(floor / kv),
            std::num::NonZeroU32::new(walk.get() / (floor / kv)),
        ) {
            (Some(blocks), Some(trips)) if walk.get().is_multiple_of(blocks.get()) => {
                TripWalk { blocks, trips }
            }
            _ => page_at_a_time,
        }
    }

    /// The blocks one trip reads: the kernel's `TRIP_BLOCKS`.
    pub const fn blocks(self) -> u32 {
        self.blocks.get()
    }

    /// The trips the walk relaunches its body.
    pub const fn trips(self) -> u32 {
        self.trips.get()
    }
}

/// ⭐ THE CHUNK LADDER — the fine rungs ONE family walks by: a solo (one-request) prompt chunk of
/// `PagedKvPool::PREFILL_CHUNK_SLOTS` rows. A 512-row prompt chunk's walk advances
/// `PREFILL_CHUNK_SLOTS / SchedulerBlockTokens::REFERENCE` = 4 pages per chunk, so this ladder
/// gives every chunk its exact walk: 1, 2, then every multiple of that step up to 128, then every
/// power of two, then `pages`. MEASURED on the granite-8b card chat run (rbattrib 2026-11-28):
/// a 10k-token prefill's chunk `j` holds `4j` pages, and on the geometric ladder alone it walks
/// the smallest power-of-two rung over them — its CB count exactly `681 + 40·(B−1)` with `B`
/// that rounded-up bucket, 89 chunk-units of masked-page walk ≈ 458 ms of a 4.49 s prefill.
/// Every other family (decode, batch, packed prefill, the other prefill widths) keeps
/// [`walk_buckets`]: the fine rungs are a bake-side cost (one bundle per rung), paid only where
/// the masked walk is the measured cost.
pub fn chunk_walk_buckets(pages: u32) -> Vec<u32> {
    const FINE_STEP: u32 = (ktir_superdsc::sdsc_abstract::PagedKvPool::PREFILL_CHUNK_SLOTS as u32)
        / SchedulerBlockTokens::REFERENCE.get();
    const FINE_CAP: u32 = 128;
    let mut buckets = Vec::new();
    // The sub-step rungs a one-page context needs: the fold-fused twin's selection reads the
    // narrowest rung, so a one-page walk must still be one.
    for b in [1u32, 2] {
        if b < pages {
            buckets.push(b);
        }
    }
    // The fine rungs: every multiple of the chunk's page advance up to the fine cap, or to a
    // smaller pool's own end.
    let fine_end = pages.min(FINE_CAP);
    let mut b = FINE_STEP;
    while b <= fine_end {
        buckets.push(b);
        b += FINE_STEP;
    }
    // The geometric rungs past the cap, then the pool itself.
    let mut b = FINE_CAP;
    while b < pages {
        b *= 2;
        if b < pages {
            buckets.push(b);
        }
    }
    if buckets.last() != Some(&pages) {
        buckets.push(pages);
    }
    buckets
}

#[cfg(test)]
mod window_walk_law {
    use super::*;
    use ktir_superdsc::ktir_node::ActiveCap;

    fn nz(n: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(n).expect("nonzero")
    }

    /// The reference's `_max_active_blocks` at B = 64: a 1024-position window walks 17 blocks at
    /// one query row, 18 for a 64-row chunk; the pool caps it.
    #[test]
    fn the_bound_is_the_reference_s_max_active_blocks() {
        assert_eq!(window_walk_blocks(780, nz(1024), 1, 64), 17);
        assert_eq!(window_walk_blocks(780, nz(1024), 64, 64), 18);
        assert_eq!(window_walk_blocks(4, nz(1024), 1, 64), 4);
    }

    /// A windowed body never walks the rung's whole sweep: the pool's 780 blocks at FULL cap to
    /// the 9-block bound (the reference's own 128-token block — a 1024-position window at one
    /// query row: `ceil(1024/128) + 1`), and a windowless op keeps every block — the cap only
    /// ever narrows.
    #[test]
    fn a_windowed_walk_caps_the_sweep_at_its_bound() {
        assert_eq!(walk_pages(780, 1, 1, ActiveCap::FULL, Some(nz(1024))), 9);
        assert_eq!(walk_pages(780, 1, 1, ActiveCap::FULL, None), 780);
    }

    /// The cap never widens a walk: a chunk narrower than its window keeps its own pages — a
    /// prefix-free chunk's 64 rows fill one page, below the 17-block bound.
    #[test]
    fn a_chunk_narrower_than_its_window_keeps_its_own_pages() {
        assert_eq!(walk_pages(780, 64, 64, ActiveCap::NONE, Some(nz(1024))), 1);
    }
}

/// The KV cache's allocation in a one-kernel bundle — see
/// [`triton_ktir_superdsc::layout::allocate_paged_cache`], where the one-kernel layout lives.
pub use triton_ktir_superdsc::layout::allocate_paged_cache;

/// ⭐ WHAT AN ATTENTION'S CONSTEXPRS ARE THE VALUES OF — each from the graph's own extents: the
/// query's rows (`NUM_TOKENS`, `NUM_SEQS` at one row a sequence, and one request's width when the
/// rung holds one request), the head width the graph states (`HEAD_SIZE`), and the head counts as
/// the query's and the cache's widths per head (`NUM_HEADS`, `NUM_KV_HEADS`, their quotient
/// `NUM_QUERIES_PER_KV`). A head count needs the head width, so a graph that states none leaves the
/// counts at the geometry's numbers. The scheduler's block (`BLOCK_SIZE`) is the compiler's constant,
/// and the context's pages and the batch's chunking (`NUM_PAGES`, `BLOCKS_PER_CHUNK`, `NUM_CHUNKS`,
/// `ROWS_PER_PAGE`) are a ceiling of the rung's context and a search, numbers of the rung. The
/// walk's pages (`NUM_BLOCKS`) are the ceiling and minimum over the query's rows ([`walk_pages_at`]).
///
/// ⭐ EACH IS ITS CONSTEXPR'S BINDING. The kernel builders ([`paged_attn_kernel_of`],
/// [`batched_decode_kernel_of`]) bind a constexpr this states AT this extent: the number the kernel
/// compiles at is the extent's own, so a declaration and the program it declares cannot disagree.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnExtents {
    pub rows: Option<ktir_superdsc::extent::Extent>,
    pub per_request: Option<ktir_superdsc::extent::Extent>,
    pub head: Option<ktir_superdsc::extent::Extent>,
    pub q_heads: Option<ktir_superdsc::extent::Extent>,
    pub kv_heads: Option<ktir_superdsc::extent::Extent>,
    /// `NUM_BLOCKS`, the pages the walk reads ([`walk_pages_at`]).
    pub blocks: Option<ktir_superdsc::extent::Extent>,
}

impl AttnExtents {
    /// One request's rows: the graph's rows when the rung holds one request, else the rung's
    /// width, a number of the rung.
    fn per_request_of(
        rows: ktir_superdsc::extent::Extent,
        query_rows: ktir_superdsc::sdsc_abstract::QueryExtent,
    ) -> ktir_superdsc::extent::Extent {
        if query_rows.requests().get() == 1 {
            rows
        } else {
            ktir_superdsc::extent::Extent::lit(query_rows.per_request().get())
        }
    }

    /// No constexpr declared: every one bound at the geometry's number.
    pub const NONE: AttnExtents = AttnExtents {
        rows: None,
        per_request: None,
        head: None,
        q_heads: None,
        kv_heads: None,
        blocks: None,
    };

    fn of<F: scratchy_subtile::subtile_ir::RopeForm>(
        node: &SubtileNode<F>,
        ir: &SubtileIR<F>,
        hd: HeadWidth,
        query_rows: ktir_superdsc::sdsc_abstract::QueryExtent,
    ) -> AttnExtents {
        let rows = declared_extent(node.output.region.rows.extent());
        let head = ir
            .dims
            .fact(scratchy_subtile::extent::DimFact::HeadDim, hd.get())
            .map(declared_extent);
        let width = |i: usize| declared_extent(node.inputs[i].region.cols.extent());
        AttnExtents {
            rows: Some(rows),
            per_request: (query_rows.requests().get() == 1).then_some(rows),
            head,
            q_heads: head.map(|h| width(0).per(h)),
            kv_heads: head.map(|h| width(1).per(h)),
            blocks: None,
        }
    }
}

/// THE ATTENTION SPLICE — compile spyre-inference's kernel for this node's rows (one sequence's:
/// the decode kernel at one row, the prefill kernel past it; a decode batch's: the batched decode
/// kernel) at its geometry and the rung's walk ([`walk_pages`]), and mint the `Program::PagedAttn`
/// node over their operands, in their order: `[query, query_row_index, k_pages, v_pages,
/// page_index_table, (kv_row_pool,) mask_stack, out]`, or the batch's `[query, rep_row_ids, k_pages,
/// v_pages, chunk_page_ids, mask_by_chunk, out]`.
///
/// ⭐ THE PREFILL FAMILY — a packed prefill rung's pair (`per_request w`, `requests S > 1`) lowers
/// to `S` rebinds of the ONE compiled module: every constexpr of a window's program
/// (`NUM_TOKENS = w·S`, `PADDED_QUERY_LEN = w`, geometry, `SCALE`, `NUM_BLOCKS`) is identical
/// across windows, so the module is one object and a window differs only in which buffers its
/// `query_row_index`, `page_index_table` and `mask_stack` name — window `r`'s are
/// [`ktir_superdsc::reserved_tids::paged_window_tid`], window 0's being the step's own sentinels
/// (so a solo rung's family is the one op it has always baked, byte for byte). The windows are
/// `S` ordinary ops over the graph's absolute rows — the outputs are disjoint by construction
/// (window `r` scatters rows `r·w .. r·w+w` through its own query row index), the kvwrite stays
/// the one whole-graph program, and nothing below the splice knows a window exists.
pub fn lower_attn<T: ktir_superdsc::collective::Tp, F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    scale_site: AttnScaleSite,
    active_cap: ktir_superdsc::ktir_node::ActiveCap,
    // ⭐ THE QUERY'S EXTENT PAIR — the rung's own `(width, capacity)`, minted once at the bake and
    // never divided back out of the graph's rows ([`GraphExtent::of`]). Prefill spends it as
    // `NUM_TOKENS` (graph rows), `PADDED_QUERY_LEN` (one request's width) and the walk's extent;
    // decode and batch read the graph's rows.
    query_rows: GraphExtent,
    paged_rows: PagedRows,
) -> Result<Vec<EmittedOp<T>>, String> {
    let batch = paged_rows == PagedRows::Batch;
    let decode = !batch && node.output.region.rows.len() == 1;
    // ⛔ EVERY FIELD NAMED, NO `..`: spyre-inference's kernels take a soft cap, a float8 cache and
    // the query's dtype. The cache's element type is the tape's (`attn_pool_format`), stated on the
    // pool pointers ([`pool_ptr`]) and widened in the kernel exactly where theirs is
    // (`k_page.dtype != q.dtype`); the soft cap and the query's dtype this port does not take (the
    // state and dots are f16). The op states neither, so neither reaches here today; a field added
    // for one is a compile error at this line rather than an attention run without it.
    let SubOp::AttnDecode {
        valid_len,
        layout: _,
        producer,
        softmax_state: _,
        mask,
        attention,
    } = &node.op
    else {
        return Err(
            "triton splice: lower_attn called on a node that is not an AttnDecode".to_string(),
        );
    };
    // The window rides the mask stack, never the kernels: a key is live for the query at `pos` iff
    // `pos − window + 1 ≤ kv ≤ pos`, staged over the walk the window bounds. The paged walk reads a
    // resident prefix (the pools, inputs 1 and 2) and the step's new rows (inputs 3 and 4).
    if node.inputs.len() < 5 {
        return Err(format!(
            "triton splice: AttnDecode t{} expects 5 inputs [q, k cache, v cache, new k, new v], \
             found {}",
            node.output.tensor.index(),
            node.inputs.len()
        ));
    }
    // The walk reads the step's own keys out of the pools, and the only thing that puts them there
    // is this forward's KV writer — a `RopeAppend`, whose lowering scatters them before the walk.
    if !matches!(
        producer,
        scratchy_subtile::subtile_ir::KvCacheProducer::SameForwardRopeAppend { .. }
    ) {
        return Err(format!(
            "triton splice: AttnDecode t{}: its cache is not written by this forward's RopeAppend, \
             so the paged walk would read pools that never received this step's keys",
            node.output.tensor.index()
        ));
    }
    // The class's geometry off the op's own attention facts (minted at the bridge), and the
    // softmax scale at the site the weight fold decided: `InKernel` is the model's own scale,
    // `FoldedIntoWeights` the 1.0 the node runs at once √scale rides its W_q/W_k.
    let g = attention.class(mask.class());
    let (nqh, nkvh) = (g.q_heads().get(), g.kv_heads().get());
    // ⭐ THE HEAD WIDTH IS A TYPE — whole sticks by construction, so the extents below spend a
    // proven quantity and the one-stick/multi-stick question is `sticks()`, never a division.
    let hd = HeadWidth::of_whole_sticks(g.head_dim().get());
    let scale = scale_site.scale(*attention);
    // ⭐ THE PAIR DESCRIBES THIS GRAPH BY ITS WITNESS — [`GraphExtent::of`] proved every
    // attention's query rows are the pair's product, so nothing here divides `mq` back to a
    // per-request width and nothing re-proves the agreement.
    let query_rows = query_rows.extent();
    let mq = query_rows.graph_rows().get();
    let kv_width = nkvh * hd.get();
    // The pools meet their law HERE, once: both planes one pool, the verified count threaded
    // to every front below (the chunk bound's eligibility, the placement's pool).
    // The pools are the resident prefix — the layout's first segment.
    let pools = KvPools::of(
        ir,
        &node.inputs[1],
        &node.inputs[2],
        kv_width,
        &format!("AttnDecode t{}", node.output.tensor.index()),
    )?;
    // The kernel's view of the pools is the context's pages ([`ContextPages::of_slots`]); the
    // pool's own count stays what `pools` states, which the batch's eligibility below compares a
    // chunk's gather against.
    let view = ContextPages::of_slots(positive(*valid_len, "the attention's context")?);
    whole(ir, &node.inputs[0], mq, nqh * hd.get(), "query")?;
    whole(ir, &node.output, mq, nqh * hd.get(), "attention output")?;
    // ⭐ THE WALK'S EXTENT IS PER-REQUEST FOR A PREFILL CHUNK, THE GRAPH'S ROWS FOR THE BATCHED
    // KERNELS. The prefill kernel walks ONE request's pages — at one request the two are the same
    // number, which is why one `mq` served until S > 1; a packed rung's walk must cover one
    // request's `width` rows of its own record, not `width · S` rows of both records fused. The
    // decode kernel (one query row) and the batched kernel (the request axis carried inside one
    // launch) keep the graph's row count, exactly as before. The window's span bound always reads
    // ONE request's width — a batch's sequences sweep their own windows, never each other's.
    let window = mask.window();
    let rows_e = declared_extent(node.output.region.rows.extent());
    let w = query_rows.per_request().get();
    let blocks_e = walk_pages_at(
        view.get(),
        if batch || decode {
            rows_e
        } else {
            AttnExtents::per_request_of(rows_e, query_rows)
        },
        w,
        active_cap,
        window,
    );
    let blocks = blocks_e.get();
    // The node's class (its [`AttnStepKey`] in the mint's list) picks its tids, so each attention
    // geometry reads its own page table, mask stack and write rows; the window family below is
    // class-aware too ([`paged_window_of_class`]).
    let class = AttnStepKey::of_attention(mask, attention).class();
    let tids = PagedStepTids::of_class(class);
    // ⭐ THE POOLS' FORMAT IS THE TAPE'S — the writer this attention's cache names
    // ([`attn_pool_format`]), never a build selection.
    let format = attn_pool_format(ir, node)?;
    let t =
        |tr: &scratchy_subtile::subtile_ir::TensorRegion| BufferId::new(tr.tensor.index() as u32);
    let dims = AttnExtents {
        blocks: Some(blocks_e),
        ..AttnExtents::of(node, ir, hd, query_rows)
    };
    if batch {
        // ⛔ spyre-inference's ELIGIBILITY (`_batched_decode_preconditions_met`, `spyre_attn.py`
        // 297fc48): a chunk gathering as many pages as the pool holds faults their device
        // (torch-spyre#4033), and their per-sequence LOOP — one launch a sequence — serves that step
        // instead. We have no per-sequence loop: one rung is one launch, so the only honest answer
        // is this refusal, by name. It needs a pool of at most `CORES` pages to fire, i.e. a context
        // of at most `CORES · SchedulerBlockTokens::REFERENCE` positions, and the one config in scope that small
        // (tinyllama-1.1b, 2048) bakes no spyre decode at all (its head is untied). PORTING their
        // loop is what admits such a pool.
        let chunking = BatchChunking::of(mq, blocks, g.kv_heads(), g.q_width(), g.head_dim());
        if !chunk_fits_pool(&chunking, pools.pages()) {
            return Err(format!(
                "triton splice: AttnDecode t{}: a {mq}-sequence decode walking {blocks} block(s) \
                 gathers {} page(s) a chunk, and the pool holds {} — a gather of the whole \
                 pool faults the card, so spyre-inference serves this step with its per-sequence \
                 loop, one launch a sequence, which this port does not have",
                node.output.tensor.index(),
                chunking.entries(),
                pools.pages()
            ));
        }
        let positional = batched_decode_kernel_at(
            format,
            dims,
            BatchedDecodeGeometry {
                rows: TokenRows::new(query_rows.graph_rows().rows()),
                heads: g,
                block: SchedulerBlockTokens::REFERENCE,
                pages: view,
                chunking,
                scale: AttnScale::new(scale),
            },
        )?
        .program_declared()?;
        let k = rebind(
            positional,
            format!("attn_s{}", node.id.index()),
            vec![
                t(&node.inputs[0]),
                BufferId::new(tids.rep_rows),
                t(&node.inputs[1]),
                t(&node.inputs[2]),
                BufferId::new(tids.chunk_pages),
                BufferId::new(tids.chunk_masks),
                t(&node.output),
            ],
            Some(BufferId::new(tids.chunk_masks)),
        )?;
        let mut e = EmittedOp::bare(format!("attn_s{}", node.id.index()));
        e.ktir = Some(k);
        return Ok(vec![e]);
    }
    let positional = paged_attn_kernel_at(
        format,
        dims,
        PagedAttnGeometry {
            seq: if decode {
                PagedSequence::Decode
            } else {
                PagedSequence::Prefill {
                    padded_query_len: TokenRows::new(query_rows.per_request().rows()),
                }
            },
            rows: TokenRows::new(query_rows.graph_rows().rows()),
            heads: g,
            block: SchedulerBlockTokens::REFERENCE,
            pages: view,
            blocks: WalkBlocks::new(positive(blocks, "the attention's walked pages")?),
            scale: AttnScale::new(scale),
        },
    )?
    .program_declared()?;
    // ⭐ THE WINDOW FAMILY — a prefill pair's capacity is how many one-sequence programs the one
    // compiled module is rebind to. Every OTHER arm is one window by its own pair: a batch's rows
    // are one request's one token each (`paged_rows == Batch`), so its capacity names QUERY ROWS a
    // rows==1 graph cannot split and the batch carries inside one launch; a one-row decode is the
    // same pair at capacity 1. Only the SEQUENCE arm with rows > 1 packs. A capacity past the
    // reserved tid space is REFUSED BY NAME — the bake's packed table outgrew what the region
    // holds, a bake bug, never a wrap onto another region's tids.
    let windows = if batch || decode {
        1
    } else {
        let s = query_rows.requests().get();
        if s > ktir_superdsc::reserved_tids::PAGED_MAX_WINDOWS {
            return Err(format!(
                "triton splice: AttnDecode t{}: a packed prefill of {s} window(s) — the reserved \
                 tid space holds {} (PAGED_MAX_WINDOWS); the bake's packed table outgrew it",
                node.output.tensor.index(),
                ktir_superdsc::reserved_tids::PAGED_MAX_WINDOWS,
            ));
        }
        s
    };
    // ⭐ THE BINDINGS ARE THE WINDOW'S WHOLE REACH. A window's activation-segment operands are
    // EXACTLY its three per-request tables (`query_row_index`, `page_index_table`, `mask_stack`)
    // at its own window tid, and nothing else — the list below is that law stated literally:
    // `query`/`out` are the graph's own rows (gathered and scattered through `query_row_index` —
    // absolute rows, window `r`'s being `r·w .. r·w+w`, never shifted), the pools are append-only
    // KV, and the decode-only `kv_row_pool` stays the step's own (decode never packs). A new
    // activation-segment operand added here is a new table the host must stage per window — it
    // does not ride for free.
    let KtirNode {
        func,
        program,
        values,
        ..
    } = positional;
    let mut out = Vec::with_capacity(windows as usize);
    for r in 0..windows {
        // ⭐ THE WINDOW FAMILY AT THE OP'S OWN CLASS — the query row index is the graph's own rows
        // (shared), the page table and mask stack are the class's own ([`paged_window_of_class`],
        // the one law the wiring's mask-family check also reads).
        let window = |table: WindowTable| BufferId::new(paged_window_of_class(class, r, table));
        let mut bindings = vec![
            t(&node.inputs[0]),
            window(WindowTable::QueryRows),
            t(&node.inputs[1]),
            t(&node.inputs[2]),
            window(WindowTable::PageTable),
        ];
        if decode {
            bindings.push(BufferId::new(tids.kv_row_pool));
        }
        bindings.extend([window(WindowTable::Mask), t(&node.output)]);
        let name = if r == 0 {
            format!("attn_s{}", node.id.index())
        } else {
            format!("attn_s{}_w{}", node.id.index(), r)
        };
        if func.arguments.len() != bindings.len() {
            return Err(format!(
                "triton splice: {name} compiled to {} parameters but the node states {} \
                 bindings — the kernel's parameter list diverged from the row's contract",
                func.arguments.len(),
                bindings.len()
            ));
        }
        let k = KtirNode {
            func: ktir_core::ir::IRFunction {
                name: Arena::global().str(name.clone()),
                ..func
            },
            program,
            bindings,
            mask: Some(window(WindowTable::Mask)),
            node_out_tid: None,
            answer_rows: None,
            values: values.clone(),
            minted: Default::default(),
            lx_plan: Default::default(),
        };
        let mut e = EmittedOp::bare(name);
        e.ktir = Some(k);
        out.push(e);
    }
    Ok(out)
}

/// ⭐ A ROUTED-EXPERTS BLOCK'S GEOMETRY — every constexpr `kernels/moe.py` takes: each the fact the
/// routed block's own steps state — its rows (`tokens`), the combine's `hidden`, the gate
/// projection's width (`inter`), the sort's `experts` and `top_k`, and `RouteScale`'s constant —
/// and the experts the persistent form walks a trip (`group`, [`RoutedBlockGeometry::grouped`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutedBlockGeometry {
    pub tokens: u32,
    pub hidden: u32,
    pub inter: u32,
    pub experts: u32,
    pub top_k: u32,
    pub route_scale: f32,
    pub group: ExpertGroup,
    /// How each bank is stored: its projection's own weight type, per weight.
    pub banks: RoutedBanks,
}

/// ⭐ EACH BANK'S STORAGE — the `ExpertMatmul` step of each projection states its own weight's
/// format ([`ExpertWeight`](scratchy_subtile::lower::ExpertWeight)), so a checkpoint whose
/// projections differ binds each bank at its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedBanks {
    pub gate: scratchy_subtile::lower::ExpertWeight,
    pub up: scratchy_subtile::lower::ExpertWeight,
    pub down: scratchy_subtile::lower::ExpertWeight,
}

impl RoutedBanks {
    /// Every bank dense f16.
    pub const DENSE: RoutedBanks = RoutedBanks {
        gate: scratchy_subtile::lower::ExpertWeight::DENSE,
        up: scratchy_subtile::lower::ExpertWeight::DENSE,
        down: scratchy_subtile::lower::ExpertWeight::DENSE,
    };

    /// The weight type of the bank `b`.
    pub const fn of(&self, b: Bank) -> scratchy_subtile::lower::ExpertWeight {
        match b {
            Bank::Gate => self.gate,
            Bank::Up => self.up,
            Bank::Down => self.down,
        }
    }
}

/// One of the block's expert banks — the stated operands that are one ([`RoutedOperand::bank`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bank {
    Gate,
    Up,
    Down,
}

/// ⭐ THE EXPERTS ONE TRIP OF THE PERSISTENT WALK TAKES — `moe_persistent`'s `GROUP`, the
/// reference's `tile_size=group` (R:574), each expert of the trip on its own group of cores with the
/// rows over the cores the group leaves (`work_div {G, T}`, R:561-578). Minted only where the
/// reference's own fit holds (`_expert_group_fits`, R:191-202): the group is at most the cores and
/// divides them and the experts (R:200, no short last trip). How a trip's rows divide over the cores
/// the group leaves is the ladder's to state, over the batched contraction the trip lowers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGroup(std::num::NonZeroU32);

impl ExpertGroup {
    /// One expert a trip (R:582-590): every geometry admits it.
    pub const ONE: ExpertGroup = ExpertGroup(std::num::NonZeroU32::MIN);

    /// `group` experts a trip of `experts` on `cores` cores — `None` where the group exceeds the
    /// cores or does not divide them or the experts.
    pub const fn new(group: u32, experts: u32, cores: u32) -> Option<ExpertGroup> {
        let Some(g) = std::num::NonZeroU32::new(group) else {
            return None;
        };
        if group > cores || !cores.is_multiple_of(group) || !experts.is_multiple_of(group) {
            return None;
        }
        Some(ExpertGroup(g))
    }

    /// The experts a trip.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// One of the block's kernel parameters the graph states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedOperand {
    X,
    RouterLogits,
    Gate,
    Up,
    Down,
    PerExpertScale,
    Out,
}

impl RoutedOperand {
    /// The parameter's name in `kernels/moe.py`.
    pub const fn name(self) -> &'static str {
        match self {
            RoutedOperand::X => "x",
            RoutedOperand::RouterLogits => "router_logits",
            RoutedOperand::Gate => "gate",
            RoutedOperand::Up => "up",
            RoutedOperand::Down => "down",
            RoutedOperand::PerExpertScale => "per_expert_scale",
            RoutedOperand::Out => "out",
        }
    }

    /// The bank this operand is; `None` for an operand that is no bank.
    pub const fn bank(self) -> Option<Bank> {
        match self {
            RoutedOperand::Gate => Some(Bank::Gate),
            RoutedOperand::Up => Some(Bank::Up),
            RoutedOperand::Down => Some(Bank::Down),
            RoutedOperand::X
            | RoutedOperand::RouterLogits
            | RoutedOperand::PerExpertScale
            | RoutedOperand::Out => None,
        }
    }
}

/// The block's kernel parameters the graph states. Their order is the compiled kernel's own
/// ([`RoutedParameters`]).
pub const ROUTED_BLOCK_OPERANDS: [RoutedOperand; 7] = {
    use RoutedOperand as O;
    [
        O::X,
        O::RouterLogits,
        O::Gate,
        O::Up,
        O::Down,
        O::PerExpertScale,
        O::Out,
    ]
};

/// The operands the block's kernel reads by whole-row gathers — each expert's block one row of
/// its bank (`moe_gathered`'s `g_rows`/`u_rows`/`d_rows`), and as a contraction's kernel
/// (`moe_persistent`'s `g_tiles`/`u_tiles`/`d_tiles`), so each bank is allocated as rows of the
/// projection's kernel blocks ([`RoutedBlockGeometry::bank_block`]).
pub const ROUTED_BLOCK_ROW_GATHERED: [RoutedOperand; 3] =
    [RoutedOperand::Gate, RoutedOperand::Up, RoutedOperand::Down];

impl RoutedBlockGeometry {
    /// ⭐ THE FORM BY THE EXPERT BYTES IT MOVES — the block streams its experts' weights, and
    /// nothing else it moves comes near them. The persistent form (`moe_persistent`) contracts
    /// against every expert's block where the bank holds it: `experts` blocks, each read once. The
    /// gathered form (`moe_gathered`, one token after another in one program, as the reference's
    /// `_gathered_tokens` loops its gathered kernel inside one compiled region) contracts each
    /// token against its `top_k` selected blocks where the bank holds them (the walk lowers the
    /// gather its contraction reads as the contraction's own indexed kernel read): `tokens ·
    /// top_k` blocks, each read once. The block takes the gathered form while it moves no more.
    fn gathered(&self) -> bool {
        u64::from(self.tokens) * u64::from(self.top_k) <= u64::from(self.experts)
    }

    /// ⭐ THE TRIP WIDTH, BY THE BLOCK'S DEVICE TIME — of every group the reference's fit admits
    /// ([`ExpertGroup`]: one expert a trip, and each divisor of the cores that divides the experts),
    /// the persistent walk takes the one whose whole block, lowered as the bake lowers it, the device
    /// runs soonest ([`Self::device_time`]); on a tie, the fewest trips. A cost that is the same at
    /// every group drops out of the comparison by itself. The gathered form walks no experts: one.
    pub fn grouped(self) -> Result<RoutedBlockGeometry, String> {
        let one = RoutedBlockGeometry {
            group: ExpertGroup::ONE,
            ..self
        };
        if self.gathered() {
            return Ok(one);
        }
        let cores = ktir_superdsc::device_gen::BUILD_CORES;
        let mut best: Option<((ktir_core::ddl_binds::DeviceTime, u32), RoutedBlockGeometry)> = None;
        for group in std::iter::once(ExpertGroup::ONE)
            .chain((2..=cores).filter_map(|w| ExpertGroup::new(w, self.experts, cores)))
        {
            let at = RoutedBlockGeometry { group, ..self };
            let trips = self.experts / group.get();
            let score = (at.device_time()?, trips);
            if best.as_ref().is_none_or(|(b, _)| score < *b) {
                best = Some((score, at));
            }
        }
        Ok(best.map_or(one, |(_, at)| at))
    }

    /// The device time of the whole block at this geometry ([`ktir_superdsc::emit::device_time`]),
    /// lowered on its own as the bake lowers it ([`lower_routed_block_alone`]): its scratchpad plan
    /// has pinned what it keeps, so the plan adds nothing on top.
    pub fn device_time(self) -> Result<ktir_core::ddl_binds::DeviceTime, String> {
        let (ops, layout) = lower_routed_block_alone(self)?;
        Ok(ktir_superdsc::emit::device_time(
            &ops,
            &layout,
            &std::collections::BTreeSet::new(),
        ))
    }

    /// ⭐ THE INTERMEDIATE THE BLOCK IS BOUND AT — the model's `inter` at whole sticks of the gate
    /// bank's format ([`ktir_core::ddl_binds::stick_padded`]: a kernel row is stick-blocked on it;
    /// columns past `inter` are zero weights), or the wider width a
    /// gathered contraction of the gate bank splits over the cores at
    /// ([`ktir_core::ddl_binds::gathered_column_width`]) when the gathered kernel bound there reads
    /// its gate in more entries than at `inter` (its column blocks: the split pass's own claim,
    /// never restated here). The entries are the rows the gathered kernel's own gathers of the gate
    /// bank state. Both forms bind it, for both read the one bank: the gate and up blocks' columns
    /// past `inter` and the down blocks' rows past it are zero weights, inert to every contraction
    /// they enter (a pad column's gate and up are 0, `gelu(0) · 0 = 0`, and `0 · w` adds 0 to the
    /// down).
    pub fn bound_inter(&self) -> Result<u32, String> {
        let gate_rows = |inter: u32| {
            let gathered = RoutedBlockGeometry { tokens: 1, ..*self };
            let k = routed_block_kernel_at(gathered, inter)?;
            let module = compile_kernel(k.src, &k.spec, &[1])?;
            let at = RoutedParameters::compiled(&k)
                .and_then(|params| params.operand(RoutedOperand::Gate))
                .map_err(|e| e.to_string())?;
            gathered_rows(&module, at)
        };
        let (entries, word) = gate_rows(self.inter)?;
        let width = ktir_core::ddl_binds::gathered_column_width(entries, self.inter, word)
            .ok_or_else(|| {
                format!(
                    "the block at {self:?}: a gathered contraction of {entries} entries over a \
                     {}-wide gate binds at no whole-stick width",
                    self.inter
                )
            })?;
        // The narrowest width the gate bank holds: the model's `inter` at whole sticks of the
        // bank's own format, the storage its axis occupies — a kernel row is stick-blocked on it.
        let whole = ktir_core::ddl_binds::stick_padded(self.inter, word)
            .ok_or_else(|| format!("the block at {self:?} states an empty intermediate"))?;
        if width == whole || gate_rows(width)?.0 <= entries {
            return Ok(whole);
        }
        Ok(width)
    }

    /// The `[k, n]` kernel block one expert's row of the bank at `op` holds — its projection's
    /// contraction, `x · Wᵀ` over `W [n, k]` at the bound intermediate ([`Self::bound_inter`]).
    /// `None` for an operand that is no bank.
    pub fn bank_block(
        &self,
        op: RoutedOperand,
    ) -> Result<Option<(std::num::NonZeroU32, std::num::NonZeroU32)>, String> {
        Ok(self.block_at(op, self.bound_inter()?))
    }

    /// ⭐ EACH BANK'S ROWS, AS THE CHECKPOINT STATES THEM AND AS THE KERNEL BINDS THEM — one
    /// expert's `[n, k]` disk rows at the stated intermediate and at the bound one
    /// ([`Self::bank_block`]), `experts` of them. `None` for an operand that is no bank.
    pub fn bank_rows(&self, op: RoutedOperand) -> Result<Option<BankRows>, String> {
        let bound = self.bound_inter()?;
        let disk = |b: Option<(std::num::NonZeroU32, std::num::NonZeroU32)>| b.map(|(k, n)| [n, k]);
        let experts = std::num::NonZeroU32::new(self.experts);
        let (Some(experts), Some(stated), Some(staged)) = (
            experts,
            disk(self.block_at(op, self.inter)),
            disk(self.block_at(op, bound)),
        ) else {
            return Ok(None);
        };
        BankRows::new(experts, stated, staged).map(Some).ok_or_else(|| {
            format!(
                "the block at {self:?}: `{}` binds {staged:?} rows an expert, narrower than its \
                 stated {stated:?} or past a u32 of rows over its {experts} experts",
                op.name()
            )
        })
    }

    /// The one block law: the gate and up `[hidden, inter]`, the down `[inter, hidden]`, as `[k, n]`
    /// at the intermediate `inter`.
    fn block_at(
        &self,
        op: RoutedOperand,
        inter: u32,
    ) -> Option<(std::num::NonZeroU32, std::num::NonZeroU32)> {
        self.block_of(op.bank()?, inter)
    }

    /// [`Self::block_at`] of the bank `b`; `None` where an extent is empty.
    fn block_of(
        &self,
        b: Bank,
        inter: u32,
    ) -> Option<(std::num::NonZeroU32, std::num::NonZeroU32)> {
        let (k, n) = match b {
            Bank::Gate | Bank::Up => (self.hidden, inter),
            Bank::Down => (inter, self.hidden),
        };
        std::num::NonZeroU32::new(k).zip(std::num::NonZeroU32::new(n))
    }
}

/// ⭐ A BANK'S ROWS: `experts` groups of one expert's `[rows, cols]` disk rows, `stated` as the
/// checkpoint holds them and `staged` as the kernel binds them ([`RoutedBlockGeometry::bank_rows`]).
/// The staged rows widen the stated ones with zeros — the zero pad the bound intermediate takes, inert
/// through the block's activation and its down contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankRows {
    experts: std::num::NonZeroU32,
    stated: [std::num::NonZeroU32; 2],
    staged: [std::num::NonZeroU32; 2],
    form: BankForm,
}

/// How a bank's tensor holds the elements of its frame ([`BankRows::stated_frame`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankForm {
    /// The tensor IS the frame: `experts` stacked blocks of one expert's rows.
    Rows,
    /// The tensor is the column `[experts · n, 1]` of one value per channel of a bank's `n`
    /// rows an expert, and the frame reads each expert's `n` values as one row
    /// ([`BankRows::channels`]) — the same elements in the same order.
    Channels,
}

impl BankRows {
    /// The bank of `experts` experts' `stated` rows staged as `staged` — `None` where a staged
    /// extent is narrower than its stated one (the staged rows HOLD the stated ones, so every copy
    /// of a stated row lands inside its staged one), or where the whole staged bank's rows pass a
    /// `u32`: every frame of the bank ([`Self::stated_frame`], [`Self::staged_frame`]) is a `u32`
    /// frame by construction.
    pub const fn new(
        experts: std::num::NonZeroU32,
        stated: [std::num::NonZeroU32; 2],
        staged: [std::num::NonZeroU32; 2],
    ) -> Option<BankRows> {
        if staged[0].get() < stated[0].get() || staged[1].get() < stated[1].get() {
            return None;
        }
        if experts.get().checked_mul(staged[0].get()).is_none() {
            return None;
        }
        Some(BankRows {
            experts,
            stated,
            staged,
            form: BankForm::Rows,
        })
    }

    /// ⭐ THE BANK OF ONE VALUE PER ROW OF THESE ROWS — a bank's per-channel scales, one an output
    /// channel: each expert's ONE row of them, `[1, rows]` stated and staged at these rows' own
    /// counts, so it holds its stated values as these hold their rows. Staged `[experts, staged
    /// rows]`, the frame the kernel reads them in (an expert's scales a row); row-major, the same
    /// elements in the same order as the `[E·n, 1]` column the tape binds.
    pub const fn channels(&self) -> BankRows {
        let one = std::num::NonZeroU32::MIN;
        BankRows {
            experts: self.experts,
            stated: [one, self.stated[0]],
            staged: [one, self.staged[0]],
            form: BankForm::Channels,
        }
    }

    /// How the bank's tensor holds its frame's elements.
    pub fn form(&self) -> BankForm {
        self.form
    }

    /// How many experts' rows the bank holds.
    pub fn experts(&self) -> std::num::NonZeroU32 {
        self.experts
    }

    /// One expert's `[rows, cols]` disk rows, as the checkpoint states them.
    pub fn stated(&self) -> [std::num::NonZeroU32; 2] {
        self.stated
    }

    /// One expert's `[rows, cols]` disk rows, as the kernel binds them — at least the stated ones.
    pub fn staged(&self) -> [std::num::NonZeroU32; 2] {
        self.staged
    }

    /// The bank's rows as groups: `[experts, stated rows, staged rows]`, one group an expert — the
    /// numbers a share box is staged by.
    pub fn row_groups(&self) -> [std::num::NonZeroU32; 3] {
        [self.experts, self.stated[0], self.staged[0]]
    }

    /// The whole bank's `(rows, cols)` over one expert's `[rows, cols]`: `experts` blocks of them,
    /// stacked, over one expert's columns.
    fn stacked(&self, [rows, cols]: [std::num::NonZeroU32; 2]) -> (u64, std::num::NonZeroU32) {
        (u64::from(self.experts.get()) * u64::from(rows.get()), cols)
    }

    /// The whole bank's `(rows, cols)` as the checkpoint states it.
    pub fn stated_shape(&self) -> (u64, std::num::NonZeroU32) {
        self.stacked(self.stated)
    }

    /// The whole bank's `(rows, cols)` as the kernel binds it.
    pub fn staged_shape(&self) -> (u64, std::num::NonZeroU32) {
        self.stacked(self.staged)
    }

    /// The whole bank's `[rows, cols]` frame over one expert's `[rows, cols]`: `experts` blocks of
    /// them, stacked — a `u32` frame, as [`Self::new`] mints only those (the stated rows are no
    /// more than the staged ones).
    fn frame(&self, [rows, cols]: [std::num::NonZeroU32; 2]) -> [u32; 2] {
        [self.experts.get() * rows.get(), cols.get()]
    }

    /// The whole bank's [`BankRows::stated_shape`] as a frame's `[rows, cols]` — its tensor's
    /// elements, in their order, framed as the bank reads them: a routed block's bank is minted
    /// only over a tensor that is these rows ([`RoutedBlockGeometry::bank_rows`]'s reader).
    pub fn stated_frame(&self) -> [u32; 2] {
        self.frame(self.stated)
    }

    /// The whole bank's [`BankRows::staged_shape`] as a frame's `[rows, cols]` — the frame its
    /// staging writes it in.
    pub fn staged_frame(&self) -> [u32; 2] {
        self.frame(self.staged)
    }

    /// The bank's staged elements: its [`BankRows::staged_shape`]'s rows times its columns.
    pub fn staged_elems(&self) -> u64 {
        let (rows, cols) = self.staged_shape();
        rows * u64::from(cols.get())
    }
}

/// The rows every gather of the kernel parameter at `at` reads and its elements' bytes
/// ([`triton_ktir::ir::Module::gathered_tables`]) — the one count each gather of that table
/// states. A kernel that gathers it nowhere, or at two counts, or at a format with no device word,
/// states no such count.
fn gathered_rows(module: &triton_ktir::ir::Module, at: usize) -> Result<(u32, u64), String> {
    use triton_ktir::ir::DType;
    let mut counts = std::collections::BTreeSet::new();
    for g in module.gathered_tables.iter().filter(|g| g.param == at) {
        let word = match g.elem {
            DType::F16 => ktir_core::dtypes::DType::F16.bytes_per_elem() as u64,
            DType::Fp8E4m3 => ktir_core::dtypes::DType::Fp8E4m3.bytes_per_elem() as u64,
            other => {
                return Err(format!(
                    "a gather of parameter {at} reads {other:?} rows, no device word"
                ));
            }
        };
        counts.insert((g.rows, word));
    }
    match counts.into_iter().collect::<Vec<_>>()[..] {
        [one] => Ok(one),
        ref other => Err(format!(
            "the kernel's gathers of parameter {at} state {} row counts ({other:?}), not one",
            other.len()
        )),
    }
}

/// The block's kernel at its geometry: `moe.py`'s gathered or persistent entry, by token count, its
/// pointers in the kernel's order and its constexprs off the geometry.
pub fn routed_block_kernel(g: RoutedBlockGeometry) -> Result<PagedKernel, String> {
    routed_block_kernel_at(g, g.bound_inter()?)
}

/// ⭐ THE ROUTED BLOCK'S OWN REFUSALS, AS FACTS — one variant per expansion-time refusal the
/// block's parameter surface states ([`routed_operand_spec`], [`routed_parameter_df`],
/// [`RoutedParameters`], [`RoutedBlockTensors::parameter`]), each carrying the facts its
/// message names. A deeper refusal — the geometry's bound intermediate, the kernel's
/// compilation and parse, a stated type's format — is carried verbatim by [`Self::Source`]:
/// this surface never restates a deeper law.
#[derive(Clone, Debug, PartialEq)]
pub enum RoutedBlockError {
    /// A bank stored at a scheme moe.py's banks are not stated in.
    BankScheme { op: RoutedOperand },
    /// A bank whose codes fill not their own word.
    PackedCodes { op: RoutedOperand },
    /// A bank that binds an empty block at the geometry.
    EmptyBlock {
        g: Box<RoutedBlockGeometry>,
        op: RoutedOperand,
    },
    /// A bank whose codes are stored at no Triton float type.
    CodesNoFloat {
        op: RoutedOperand,
        elem: scratchy_subtile::lower::facts::Number,
    },
    /// A compiler buffer taken where a stated operand is asked for.
    CompilerNoOperand {
        g: Box<RoutedBlockGeometry>,
        b: triton_ktir::ir::CompilerBuffer,
    },
    /// A parameter stated at a spec that lays out no elements.
    NoLayout {
        g: Box<RoutedBlockGeometry>,
        op: RoutedOperand,
        spec: ArgSpec,
        p: RoutedParameter,
    },
    /// The kernel's file states no entry of the name.
    NoFunction { file: String, kernel: String },
    /// The kernel's signature states no parameter at the position.
    NoKernelParameter {
        kernel: String,
        ix: triton_frontend::ttir::ParamIx,
    },
    /// A parameter of the kernel's signature that no stated operand is.
    NoStatedOperand { name: String, kernel: String },
    /// The compiled kernel states no such parameter.
    NoParameter { p: RoutedParameter },
    /// The kernel's node binds no tensor at the parameter.
    NoBinding { func: String, p: RoutedParameter },
    /// A bank the kernel reads group-scaled states no scales.
    NoScales { op: RoutedOperand },
    /// A compiler buffer is minted by the block's caller, never a graph tensor.
    CompilerNoTensor { b: triton_ktir::ir::CompilerBuffer },
    /// A deeper refusal, carried verbatim.
    Source(String),
}

impl std::fmt::Display for RoutedBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoutedBlockError::BankScheme { op } => write!(
                f,
                "the routed block's `{}` bank is stored at a scheme moe.py's banks are not \
                 stated in",
                op.name()
            ),
            RoutedBlockError::PackedCodes { op } => write!(
                f,
                "the routed block's `{}` bank packs its codes several to a word, which moe.py's \
                 banks are not stated in",
                op.name()
            ),
            RoutedBlockError::EmptyBlock { g, op } => {
                write!(
                    f,
                    "the block at {g:?}: `{}` binds an empty block",
                    op.name()
                )
            }
            RoutedBlockError::CodesNoFloat { op, elem } => write!(
                f,
                "the routed block's `{}` bank stores its codes at {elem:?}, which no Triton \
                 float type is",
                op.name()
            ),
            RoutedBlockError::CompilerNoOperand { g, b } => write!(
                f,
                "the block at {g:?}: the compiler's buffer {b:?} is no stated operand"
            ),
            RoutedBlockError::NoLayout { g, op, spec, p } => write!(
                f,
                "the block at {g:?}: `{}` is stated {spec:?}, which lays out no {p:?}",
                op.name()
            ),
            RoutedBlockError::NoFunction { file, kernel } => {
                write!(f, "{file} states no `{kernel}`")
            }
            RoutedBlockError::NoKernelParameter { kernel, ix } => {
                write!(f, "{kernel} states no parameter {}", ix.0)
            }
            RoutedBlockError::NoStatedOperand { name, kernel } => {
                write!(f, "`{name}` of {kernel} is no stated operand")
            }
            RoutedBlockError::NoParameter { p } => {
                write!(f, "the block's kernel states no parameter {p:?}")
            }
            RoutedBlockError::NoBinding { func, p } => {
                write!(f, "{func}: no binding for {p:?}")
            }
            RoutedBlockError::NoScales { op } => write!(
                f,
                "the kernel reads `{}` group-scaled; its bank states no scales",
                op.name()
            ),
            RoutedBlockError::CompilerNoTensor { b } => write!(
                f,
                "the compiler buffer {b:?} is minted by the block's caller, never a graph tensor"
            ),
            RoutedBlockError::Source(e) => write!(f, "{e}"),
        }
    }
}

/// ⭐ HOW THE BLOCK'S KERNEL TAKES `op` — at its storage type: an operand that is no bank, or a
/// bank at the dense row ([`Row::DENSE`]), as `*fp16`; a bank whose scheme states one scale per
/// output channel — a scale block of `[1, K]`, `K` the projection's contraction width, each
/// channel one run of `k` along the expert's `[n, k]` row — as its code element widened by that
/// scale ([`ArgSpec::Scaled`]: the kernel reads `codes · scale`, `moe.py` unchanged), the group
/// that run. Any other storage is refused by name: `moe.py`'s banks are stated in no other
/// format.
fn routed_operand_spec(
    g: RoutedBlockGeometry,
    inter: u32,
    op: RoutedOperand,
) -> Result<ArgSpec, RoutedBlockError> {
    use scratchy_subtile::lower::facts::{Axis, Block, CodesElem, Extent, Scheme};
    let Some(b) = op.bank() else {
        return Ok(ArgSpec::Ptr(triton_frontend::ttir::Type::f16()));
    };
    let weight = g.banks.of(b);
    let scheme = weight.scheme();
    if Row::DENSE.accepts(scheme) {
        return Ok(ArgSpec::Ptr(triton_frontend::ttir::Type::f16()));
    }
    // ⭐ THE SCALE BLOCK THE KERNEL'S GROUP-SCALED READ TAKES — one scale per output channel, and
    // codes that fill their own word (the read is elementwise). The code element is the scheme's
    // own ([`stated_number`]); the value the kernel widens to is the f16 of its blocks.
    let Scheme {
        codes: CodesElem::Stated { elem, word },
        scale:
            Some(Block {
                block: [Extent::Count(1), Extent::Whole(Axis::K)],
                ..
            }),
        offset: None,
        ..
    } = scheme
    else {
        return Err(RoutedBlockError::BankScheme { op });
    };
    if elem.bits() != word.bits() {
        return Err(RoutedBlockError::PackedCodes { op });
    }
    let (k, _) = g
        .block_of(b, inter)
        .ok_or_else(|| RoutedBlockError::EmptyBlock { g: Box::new(g), op })?;
    Ok(ArgSpec::Scaled(triton_frontend::ttir::GroupScaled {
        codes: stated_number(*elem).ok_or(RoutedBlockError::CodesNoFloat { op, elem: *elem })?,
        value: FloatKind::F16,
        group: k,
    }))
}

/// ⭐ THE FORMAT THE BLOCK'S KERNEL STATES FOR ITS PARAMETER `p` — read off the parameter's stated
/// type ([`routed_operand_spec`], the statement its kernel compiles from): a pointer at its
/// element, a group-scaled bank's codes at their float and its scales at theirs. The format a
/// stated operand's buffer is sized at, as every spliced kernel's operands are
/// ([`operand_dfs`]). A buffer the kernel's compiler appends states no operand type.
pub fn routed_parameter_df(
    g: RoutedBlockGeometry,
    p: RoutedParameter,
) -> Result<Df, RoutedBlockError> {
    use triton_frontend::ttir::Type;
    let inter = g.bound_inter().map_err(RoutedBlockError::Source)?;
    let (op, scale) = match p {
        RoutedParameter::Operand(op) => (op, false),
        RoutedParameter::Scale(op) => (op, true),
        RoutedParameter::Compiler(b) => {
            return Err(RoutedBlockError::CompilerNoOperand { g: Box::new(g), b });
        }
    };
    match (routed_operand_spec(g, inter, op)?, scale) {
        (ArgSpec::Ptr(t) | ArgSpec::Scalar(t), false) => {
            df_of_stated_type(op.name(), &t).map_err(RoutedBlockError::Source)
        }
        (ArgSpec::Scaled(s), false) => {
            df_of_stated_type(op.name(), &Type::Float(s.codes)).map_err(RoutedBlockError::Source)
        }
        (ArgSpec::Scaled(s), true) => {
            df_of_stated_type(op.name(), &Type::Float(s.value)).map_err(RoutedBlockError::Source)
        }
        (spec, _) => Err(RoutedBlockError::NoLayout {
            g: Box::new(g),
            op,
            spec,
            p,
        }),
    }
}

/// [`routed_block_kernel`] with its intermediate bound at `inter`.
fn routed_block_kernel_at(g: RoutedBlockGeometry, inter: u32) -> Result<PagedKernel, String> {
    let row = TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/moe.py"),
        file: "moe.py",
        entry: if g.gathered() {
            "moe_gathered"
        } else {
            "moe_persistent"
        },
        program: Program::Walk,
    };
    let mut pointers = Vec::new();
    for p in ROUTED_BLOCK_OPERANDS {
        pointers.push((
            p.name(),
            routed_operand_spec(g, inter, p).map_err(|e| e.to_string())?,
        ));
    }
    let mut constexprs = vec![
        ("TOKENS", int(g.tokens)),
        ("H", int(g.hidden)),
        ("I", int(inter)),
        ("E", int(g.experts)),
        ("TOP_K", int(g.top_k)),
        ("ROUTE_SCALE", Bound::Float(f64::from(g.route_scale))),
        // The device's fp16 stick — the reference's `spyre_moe_stick` (`get_elem_in_stick`).
        (
            "STICK",
            int(<ktir_superdsc::superdsc_opspec::Fp16 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK),
        ),
    ];
    // The walk's trip width, the persistent entry's alone: the gathered form walks no experts.
    if !g.gathered() {
        constexprs.push(("GROUP", int(g.group.get())));
    }
    paged_kernel(row, pointers, constexprs)
}

/// ⭐ THE BLOCK'S BANKS ALLOCATED ROW-OUTERMOST — each parameter the kernel `node` gathers whole
/// rows of, at the tensor `tid_of` names for it, at the format the kernel's own parameter states:
/// - a bank's codes ([`ROUTED_BLOCK_ROW_GATHERED`]) as rows of kernel blocks, each row one
///   expert's `[k, n]` kernel block ([`RoutedBlockGeometry::bank_block`]) — a row gathered whole,
///   a row read as a contraction's kernel;
/// - a bank's scales ([`RoutedParameter::Scale`]) as rows of their elements, each row one
///   expert's scales ([`BankRows::channels`]) — a row gathered whole, a row read as the row
///   vector its contraction's output is scaled by.
pub fn allocate_routed_block_banks(
    node: &KtirNode,
    g: RoutedBlockGeometry,
    tid_of: impl Fn(RoutedParameter) -> Result<u32, String>,
    layout: &ktir_superdsc::placement::BundleLayout,
) -> Result<(), String> {
    allocate_routed_block_banks_at(node, g, g.bound_inter()?, tid_of, layout)
}

/// [`allocate_routed_block_banks`] with the intermediate bound at `inter`.
fn allocate_routed_block_banks_at(
    node: &KtirNode,
    g: RoutedBlockGeometry,
    inter: u32,
    tid_of: impl Fn(RoutedParameter) -> Result<u32, String>,
    layout: &ktir_superdsc::placement::BundleLayout,
) -> Result<(), String> {
    use triton_ktir_superdsc::layout::ParamRows;
    let params = RoutedParameters::compiled(&routed_block_kernel_at(g, inter)?)
        .map_err(|e| e.to_string())?;
    for (at, p) in params.iter().enumerate() {
        let rows = match p {
            RoutedParameter::Operand(op) if ROUTED_BLOCK_ROW_GATHERED.contains(&op) => {
                let Some((k, n)) = g.block_at(op, inter) else {
                    return Err(format!(
                        "{}: `{}` is not a stated bank of the block at {g:?}",
                        node.func.name,
                        op.name()
                    ));
                };
                ParamRows::KernelBlocks { k, n }
            }
            RoutedParameter::Scale(_) => ParamRows::Elements,
            RoutedParameter::Operand(_) | RoutedParameter::Compiler(_) => continue,
        };
        triton_ktir_superdsc::layout::allocate_param_row_outermost(
            node,
            at,
            tid_of(p)?,
            rows,
            layout,
        )?;
    }
    Ok(())
}

/// ⭐ THE BLOCK LOWERED ON ITS OWN — `g`'s kernel from Triton source to SuperDSC as the bake lowers
/// every program, under the scratchpad plan
/// ([`ktir_superdsc::emit::whole_function::lower_planned`]), into a layout of its own regions with
/// its banks allocated as the bake allocates them ([`allocate_routed_block_banks`]), after the
/// bake's arrangement propagation over the same program. The block's program states no collective,
/// so it lowers in a world of one.
pub fn lower_routed_block_alone(
    g: RoutedBlockGeometry,
) -> Result<
    (
        Vec<EmittedOp<ktir_superdsc::collective::TpWorld<1>>>,
        ktir_superdsc::placement::BundleLayout,
    ),
    String,
> {
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let inter = g.bound_inter()?;
    let k = routed_block_kernel_at(g, inter)?;
    let node = k.program()?;
    let params = RoutedParameters::compiled(&k).map_err(|e| e.to_string())?;
    ktir_superdsc::emit::whole_function::staggered_sources::<ktir_core::ddl_binds::Baked>(&node)
        .map_err(|e| format!("arrangement: {}", e.message))?;
    let flat =
        ktir_superdsc::emit::loop_fold::flatten(&node).map_err(|e| format!("flatten: {e:?}"))?;
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).map_err(|e| format!("regions: {e:?}"))?;
    let layout = triton_ktir_superdsc::layout::for_regions(&node, &regions)
        .map_err(|e| format!("layout: {e}"))?;
    allocate_routed_block_banks_at(
        &node,
        g,
        inter,
        |p| params.bound(&node, p).map_err(|e| e.to_string()),
        &layout,
    )?;
    let mut sym = 0i64;
    let ops = ktir_superdsc::emit::whole_function::lower_planned(
        &node,
        Some(&layout),
        &mut sym,
        &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
    )
    .map_err(|e| format!("door: {}", e.message))?;
    Ok((ops, layout))
}

/// What one parameter of the block's compiled kernel binds ([`RoutedParameters`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedParameter {
    /// A stated operand ([`RoutedOperand`]) — a group-scaled bank by its codes.
    Operand(RoutedOperand),
    /// The scales of the group-scaled bank at this operand.
    Scale(RoutedOperand),
    /// A buffer the kernel's compiler appended ([`triton_ktir::ir::CompilerBuffer`]) — a constant
    /// its caller mints and stages.
    Compiler(triton_ktir::ir::CompilerBuffer),
}

/// ⭐ THE BLOCK'S KERNEL PARAMETERS, IN ORDER — the compiled kernel's own statement of them
/// ([`triton_ktir::ir::Module::parameters`]), each kernel argument named as the operand its
/// parameter is. Every binder of the block reads a parameter's position here, never by counting
/// the operands before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedParameters(Vec<RoutedParameter>);

impl RoutedParameters {
    /// The parameters of the block's kernel at `g` ([`routed_block_kernel`]).
    pub fn of(g: RoutedBlockGeometry) -> Result<RoutedParameters, RoutedBlockError> {
        Self::compiled(&routed_block_kernel(g).map_err(RoutedBlockError::Source)?)
    }

    /// The parameters of the block's kernel `k`, as it compiles.
    fn compiled(k: &PagedKernel) -> Result<RoutedParameters, RoutedBlockError> {
        use triton_frontend::ttir::KernelArg;
        use triton_ktir::ir::Parameter;
        let module = compile_kernel(k.src, &k.spec, &[1]).map_err(RoutedBlockError::Source)?;
        let parsed = parse_py(k.src).map_err(|e| {
            RoutedBlockError::Source(format!("triton splice: {}: {e}", k.spec.file))
        })?;
        let kernel =
            parsed
                .function(&k.spec.kernel)
                .ok_or_else(|| RoutedBlockError::NoFunction {
                    file: k.spec.file.clone(),
                    kernel: k.spec.kernel.clone(),
                })?;
        let operand = |ix: triton_frontend::ttir::ParamIx| {
            let name = kernel
                .params
                .get(ix.0 as usize)
                .map(|p| p.name.as_str())
                .ok_or_else(|| RoutedBlockError::NoKernelParameter {
                    kernel: k.spec.kernel.clone(),
                    ix,
                })?;
            ROUTED_BLOCK_OPERANDS
                .into_iter()
                .find(|o| o.name() == name)
                .ok_or_else(|| RoutedBlockError::NoStatedOperand {
                    name: name.to_string(),
                    kernel: k.spec.kernel.clone(),
                })
        };
        module
            .parameters()
            .map(|p| {
                Ok(match p {
                    Parameter::Kernel(KernelArg::Param(ix)) => {
                        RoutedParameter::Operand(operand(ix)?)
                    }
                    Parameter::Kernel(KernelArg::Scale { of, .. }) => {
                        RoutedParameter::Scale(operand(of)?)
                    }
                    Parameter::Compiler(b) => RoutedParameter::Compiler(b),
                })
            })
            .collect::<Result<_, RoutedBlockError>>()
            .map(RoutedParameters)
    }

    /// Every parameter, in order.
    pub fn iter(&self) -> impl Iterator<Item = RoutedParameter> + '_ {
        self.0.iter().copied()
    }

    /// The position of the parameter `p`.
    pub fn position(&self, p: RoutedParameter) -> Result<usize, RoutedBlockError> {
        self.0
            .iter()
            .position(|&q| q == p)
            .ok_or(RoutedBlockError::NoParameter { p })
    }

    /// The position of the stated operand `op`.
    pub fn operand(&self, op: RoutedOperand) -> Result<usize, RoutedBlockError> {
        self.position(RoutedParameter::Operand(op))
    }

    /// The tensor `node` — the block's kernel, compiled — binds at the parameter `p`.
    pub fn bound(&self, node: &KtirNode, p: RoutedParameter) -> Result<u32, RoutedBlockError> {
        let at = self.position(p)?;
        node.bindings
            .get(at)
            .map(|b| b.get())
            .ok_or_else(|| RoutedBlockError::NoBinding {
                func: node.func.name.to_string(),
                p,
            })
    }
}

/// The routed block's operands, each the graph tensor its step states — the block's input (the
/// sort's), the router logits (the argsort's), the three expert banks (the projections' weights),
/// the per-expert scale (`RouteExpertScale`'s), the combine's output — and the compiler's
/// buffers, in the kernel's parameter order.
pub struct RoutedBlockOperands<'a> {
    pub tensors: RoutedBlockTensors<'a>,
    pub compiler_buffers: &'a [BufferId],
}

/// One expert bank's graph tensors: its bundle, and the scales its projection's weight type
/// states (`ExpertWeight::scale_operand`), if it states any.
#[derive(Clone, Copy, Debug)]
pub struct RoutedBankTensors<'a> {
    pub bundle: &'a scratchy_subtile::subtile_ir::TensorRegion,
    pub scales: Option<&'a scratchy_subtile::subtile_ir::TensorRegion>,
}

/// The graph tensor at each of the block's stated operands ([`RoutedOperand`]).
#[derive(Clone, Copy, Debug)]
pub struct RoutedBlockTensors<'a> {
    pub x: &'a scratchy_subtile::subtile_ir::TensorRegion,
    pub logits: &'a scratchy_subtile::subtile_ir::TensorRegion,
    pub gate: RoutedBankTensors<'a>,
    pub up: RoutedBankTensors<'a>,
    pub down: RoutedBankTensors<'a>,
    pub per_expert_scale: &'a scratchy_subtile::subtile_ir::TensorRegion,
    pub out: &'a scratchy_subtile::subtile_ir::TensorRegion,
}

impl<'a> RoutedBlockTensors<'a> {
    /// The tensor bound at `op` — a bank's bundle.
    pub const fn get(&self, op: RoutedOperand) -> &'a scratchy_subtile::subtile_ir::TensorRegion {
        match op {
            RoutedOperand::X => self.x,
            RoutedOperand::RouterLogits => self.logits,
            RoutedOperand::Gate => self.gate.bundle,
            RoutedOperand::Up => self.up.bundle,
            RoutedOperand::Down => self.down.bundle,
            RoutedOperand::PerExpertScale => self.per_expert_scale,
            RoutedOperand::Out => self.out,
        }
    }

    /// The scales of the bank at `op`; `None` for an operand that is no bank, or a bank that
    /// states none.
    pub const fn scales(
        &self,
        op: RoutedOperand,
    ) -> Option<&'a scratchy_subtile::subtile_ir::TensorRegion> {
        match op {
            RoutedOperand::Gate => self.gate.scales,
            RoutedOperand::Up => self.up.scales,
            RoutedOperand::Down => self.down.scales,
            RoutedOperand::X
            | RoutedOperand::RouterLogits
            | RoutedOperand::PerExpertScale
            | RoutedOperand::Out => None,
        }
    }

    /// ⭐ THE GRAPH TENSOR AT THE KERNEL PARAMETER `p` — a stated operand's, or the scales of the
    /// group-scaled bank the kernel reads at `p`. The one reading of a parameter into the graph's
    /// tensors, every binder of the block takes it. `Err` naming the bank where the kernel reads it
    /// group-scaled and the bank states no scales, and for a compiler buffer, which no graph tensor
    /// is.
    pub fn parameter(
        &self,
        p: RoutedParameter,
    ) -> Result<&'a scratchy_subtile::subtile_ir::TensorRegion, RoutedBlockError> {
        match p {
            RoutedParameter::Operand(op) => Ok(self.get(op)),
            RoutedParameter::Scale(op) => self.scales(op).ok_or(RoutedBlockError::NoScales { op }),
            RoutedParameter::Compiler(b) => Err(RoutedBlockError::CompilerNoTensor { b }),
        }
    }
}

/// ⭐ THE BLOCK SPLICED — the one program `moe.py` is, bound to the graph's tensors. The only
/// routed-experts knowledge past the fold: which kernel entry, its constexprs, and which tensor is
/// which parameter.
pub fn lower_routed_block<T: ktir_superdsc::collective::Tp>(
    name: String,
    g: RoutedBlockGeometry,
    o: RoutedBlockOperands<'_>,
) -> Result<Vec<EmittedOp<T>>, String> {
    let k = routed_block_kernel(g)?;
    let positional = k.program()?;
    let buffer =
        |t: &scratchy_subtile::subtile_ir::TensorRegion| BufferId::new(t.tensor.index() as u32);
    let mut minted = o.compiler_buffers.iter().copied();
    let bindings = RoutedParameters::compiled(&k)
        .map_err(|e| e.to_string())?
        .iter()
        .map(|p| match p {
            RoutedParameter::Operand(_) | RoutedParameter::Scale(_) => o
                .tensors
                .parameter(p)
                .map(buffer)
                .map_err(|e| format!("{name}: {e}")),
            RoutedParameter::Compiler(_) => minted
                .next()
                .ok_or_else(|| format!("{name}: a compiler buffer the caller minted none for")),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let k = rebind(positional, name.clone(), bindings, None)?;
    let mut e = EmittedOp::bare(name);
    e.ktir = Some(k);
    Ok(vec![e])
}

/// ⭐ A KV POOL'S ELEMENT FORMAT, AS THE TAPE STATES IT — one answer per KV writer, read by every
/// reader of its pools: the write's and the attention's kernels ([`kv_write_at`],
/// [`paged_attn_at`], [`batched_decode_at`]) and the bake's pool placement ([`kv_pool_formats`]).
/// The shared float8 codec (`KvCodec::Fp8E4m3`) states its cache as a `KvAppend` of two
/// `KvQuantize` outputs (`scratchy_subtile::kv_codec::expand_kv_quantize`); a writer storing values
/// no quantize produced stores the model's 16-bit values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPoolFormat {
    Fp16,
    /// Float8 at the model's KV scales — the writer's quantizes' own.
    Fp8(scratchy_ir::KvCacheScales),
}

impl KvPoolFormat {
    /// The pools' device format.
    pub const fn df(self) -> Df {
        match self {
            KvPoolFormat::Fp16 => Df::Fp16,
            KvPoolFormat::Fp8(_) => Df::Fp8,
        }
    }
}

/// The format of the pools `writer` fills ([`KvPoolFormat`]). A writer whose K and V disagree is
/// refused by name: one pool pair holds one format.
pub fn kv_pool_format<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    writer: &SubtileNode<F>,
) -> Result<KvPoolFormat, String> {
    // The scales of the quantize that produced `r`, if one did.
    let quantized = |r: &scratchy_subtile::subtile_ir::TensorRegion| {
        ir.nodes.iter().find_map(|n| match n.op {
            SubOp::KvQuantize { scales, .. } if n.output.tensor == r.tensor => Some(scales),
            _ => None,
        })
    };
    match (&writer.op, &writer.inputs[..]) {
        (SubOp::RopeAppend { .. }, _) => Ok(KvPoolFormat::Fp16),
        (SubOp::KvAppend { .. }, [k, v, _, _]) => match (quantized(k), quantized(v)) {
            (Some(ks), Some(vs)) if ks == vs => Ok(KvPoolFormat::Fp8(ks)),
            (None, None) => Ok(KvPoolFormat::Fp16),
            _ => Err(format!(
                "triton splice: KvAppend t{}: one of its K and V is a KvQuantize output and the \
                 other is not, or their scales differ — one pool pair holds one format",
                writer.output.tensor.index()
            )),
        },
        (op, _) => Err(format!(
            "triton splice: t{} ({}) is not a KV writer, so it states no pool format",
            writer.output.tensor.index(),
            op.name()
        )),
    }
}

/// The format of the pools `attn` reads: its cache's writer's ([`kv_pool_format`]), the node its
/// producer names. A cache no writer of this forward fills states none, refused by name.
pub fn attn_pool_format<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
    attn: &SubtileNode<F>,
) -> Result<KvPoolFormat, String> {
    let SubOp::AttnDecode {
        producer:
            scratchy_subtile::subtile_ir::KvCacheProducer::SameForwardRopeAppend {
                producer_node_idx,
                ..
            },
        ..
    } = &attn.op
    else {
        return Err(format!(
            "triton splice: t{}: an attention whose cache no writer of this forward fills states \
             no pool format",
            attn.output.tensor.index()
        ));
    };
    let writer = ir.nodes.get(*producer_node_idx as usize).ok_or_else(|| {
        format!(
            "triton splice: t{}: its cache's producer, node {producer_node_idx}, is not in the \
             graph",
            attn.output.tensor.index()
        )
    })?;
    kv_pool_format(ir, writer)
}

/// ⭐ EVERY KV POOL'S FORMAT, in the order the graph's attentions name their caches — the bake's
/// placement reads these, never a build selection. A pool two attentions read at two formats is
/// refused by name.
pub fn kv_pool_formats<F: scratchy_subtile::subtile_ir::RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<Vec<(u32, KvPoolFormat)>, String> {
    let mut out: Vec<(u32, KvPoolFormat)> = Vec::new();
    for n in &ir.nodes {
        let SubOp::AttnDecode { layout, .. } = &n.op else {
            continue;
        };
        let format = attn_pool_format(ir, n)?;
        for t in [layout.cache_tensor(), layout.v_cache_tensor()] {
            let tid = t.index() as u32;
            match out.iter().find(|(p, _)| *p == tid) {
                None => out.push((tid, format)),
                Some(&(_, f)) if f == format => {}
                Some(&(_, f)) => {
                    return Err(format!(
                        "triton splice: pool t{tid} is read at {f:?} and at {format:?}"
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// The KV write's program at the pools' format — the one data→type door over [`KvPoolFormat`] for
/// [`kv_write_program`].
/// The KV write's program at the pools' format, its constexprs bound at `d` and each value's
/// shape stated over them ([`PagedKernel::program_declared`]).
fn kv_write_declared(
    format: KvPoolFormat,
    d: KvWriteExtents,
    g: KvWriteGeometry,
) -> Result<KtirNode, String> {
    match format {
        KvPoolFormat::Fp16 => {
            kv_write_kernel_of::<ktir_superdsc::superdsc_opspec::Fp16>(d, g)?.program_declared()
        }
        KvPoolFormat::Fp8(_) => {
            kv_write_kernel_of::<ktir_superdsc::superdsc_opspec::Fp8>(d, g)?.program_declared()
        }
    }
}

pub fn kv_write_at(format: KvPoolFormat, g: KvWriteGeometry) -> Result<KtirNode, String> {
    match format {
        KvPoolFormat::Fp16 => kv_write_program::<ktir_superdsc::superdsc_opspec::Fp16>(g),
        // The write stores rows already scaled by their quantize: it is scale-free, the reference's
        // `index_copy_`.
        KvPoolFormat::Fp8(_) => kv_write_program::<ktir_superdsc::superdsc_opspec::Fp8>(g),
    }
}

/// The per-sequence attention's program at the pools' format ([`paged_attn_program`]).
pub fn paged_attn_at(format: KvPoolFormat, g: PagedAttnGeometry) -> Result<KtirNode, String> {
    paged_attn_kernel_at(format, AttnExtents::NONE, g)?.program()
}

/// The per-sequence attention's kernel at the pools' format, its constexprs bound at `dims`
/// ([`paged_attn_kernel_of`]).
pub fn paged_attn_kernel_at(
    format: KvPoolFormat,
    dims: AttnExtents,
    g: PagedAttnGeometry,
) -> Result<PagedKernel, String> {
    match format {
        KvPoolFormat::Fp16 => paged_attn_kernel_of::<ktir_superdsc::superdsc_opspec::Fp16>(dims, g),
        // Unscaled: the softmax scale takes no `k_scale` and the output no `v_scale`, the reference's
        // `_read_scales` and `page_attn_decode.py:143-144` at a cache stored unscaled.
        KvPoolFormat::Fp8(scratchy_ir::KvCacheScales::Unscaled) => {
            paged_attn_kernel_of::<ktir_superdsc::superdsc_opspec::Fp8>(dims, g)
        }
    }
}

/// The batched decode's program at the pools' format ([`batched_decode_program`]).
pub fn batched_decode_at(
    format: KvPoolFormat,
    g: BatchedDecodeGeometry,
) -> Result<KtirNode, String> {
    batched_decode_kernel_at(format, AttnExtents::NONE, g)?.program()
}

/// The batched decode's kernel at the pools' format, its constexprs bound at `dims`
/// ([`batched_decode_kernel_of`]).
pub fn batched_decode_kernel_at(
    format: KvPoolFormat,
    dims: AttnExtents,
    g: BatchedDecodeGeometry,
) -> Result<PagedKernel, String> {
    match format {
        KvPoolFormat::Fp16 => {
            batched_decode_kernel_of::<ktir_superdsc::superdsc_opspec::Fp16>(dims, g)
        }
        KvPoolFormat::Fp8(scratchy_ir::KvCacheScales::Unscaled) => {
            batched_decode_kernel_of::<ktir_superdsc::superdsc_opspec::Fp8>(dims, g)
        }
    }
}

/// The float8 KV cache's quantize — `quantize_kv.py`, spyre-inference's `quantize_kv`
/// (4a7d21d, `ops/reshape_and_cache.py:20-29`): one whole-tensor saturate and cast.
pub fn quantize_kv_row() -> TritonKernelRow {
    TritonKernelRow::Spliced {
        src: include_str!("../../../../kernels/quantize_kv.py"),
        file: "quantize_kv.py",
        entry: "quantize_kv_fwd",
        program: Program::KvQuantize,
    }
}

/// ⭐ THE FLOAT8 KV CACHE'S QUANTIZE GEOMETRY — what `quantize_kv` is compiled at: the new K's (or
/// V's) token rows and its width, whole float8 sticks.
#[derive(Clone, Copy, Debug)]
pub struct KvQuantizeGeometry {
    pub rows: TokenRows,
    pub cols: ktir_superdsc::superdsc_opspec::StickExtent<ktir_superdsc::superdsc_opspec::Fp8>,
}

/// ⭐ THE FLOAT8 KV CACHE'S QUANTIZE KERNEL — spyre-inference's `quantize_kv` over one whole
/// `[rows, cols]` tensor (`[desc_x, desc_o]`): saturate to `±FMAX` (their
/// `torch.finfo(dtype).max`, the float8 format's own), then cast to e4m3. ONE whole-tensor tile, as
/// their one elementwise pass is: the program states no row corner, and the lowering's own work
/// division splits the tensor across the cores, as it does every elementwise op's.
pub fn kv_quantize_kernel(g: KvQuantizeGeometry) -> Result<PagedKernel, String> {
    kv_quantize_kernel_of((None, None), g)
}

/// [`kv_quantize_kernel`] with `M` and `N` bound at `(rows, cols)`, the extents of the tensor's
/// rows and columns (`None` binds the geometry's number).
fn kv_quantize_kernel_of(
    (rows, cols): (
        Option<ktir_superdsc::extent::Extent>,
        Option<ktir_superdsc::extent::Extent>,
    ),
    g: KvQuantizeGeometry,
) -> Result<PagedKernel, String> {
    paged_kernel(
        quantize_kv_row(),
        vec![
            ("desc_x", fixed("*fp16")?),
            ("desc_o", pool_ptr::<ktir_superdsc::superdsc_opspec::Fp8>()),
        ],
        vec![
            ("M", int_at(rows, g.rows.get())),
            ("N", int_at(cols, g.cols.elems())),
            (
                "FMAX",
                Bound::Float(f64::from(
                    <ktir_superdsc::superdsc_opspec::Fp8 as FloatFormat>::FMAX,
                )),
            ),
        ],
    )
}

/// ⭐ THE FLOAT8 KV CACHE'S QUANTIZE PROGRAM — [`kv_quantize_kernel`] minted positionally (`[x,
/// out]`), the program `lower_one` splices for a `KvQuantize` node and the card leg launches.
pub fn kv_quantize_program(g: KvQuantizeGeometry) -> Result<KtirNode, String> {
    kv_quantize_kernel(g)?.program()
}

/// THE KV WRITE'S SPLICE — the scatter of a KV writer: compile spyre-inference's
/// `reshape_and_cache_head_major_kernel` for the writer's rows and pools at the pools' format
/// ([`kv_pool_format`]), and mint the `Program::PagedKvWrite` node over `[key, value, k_rows,
/// v_rows, row_index]`. A `RopeAppend`'s `key` is its own output (the rotated K) and its `value` its
/// V input; a `KvAppend`'s are its two value operands — the float8 cache's `KvQuantize`s
/// (`KvCodec::Fp8E4m3`).
pub fn lower_kv_write<
    T: ktir_superdsc::collective::Tp,
    F: scratchy_subtile::subtile_ir::RopeForm,
>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> Result<EmittedOp<T>, String> {
    // The writer's key, value and pools, and the class's facts off the op's own attention value
    // (minted at the bridge): the head dim is the writer's own, the head count the mask class's —
    // never a division of the region's width, which is CHECKED against them below.
    let (attention, head_dim, attn, [key, value, k_pool, v_pool]) =
        match (&node.op, &node.inputs[..]) {
            (
                SubOp::RopeAppend {
                    attention,
                    rope,
                    attn,
                    ..
                },
                [_, _, _, v, kc, vc],
            ) => (
                *attention,
                rope.head_dim(*attention),
                *attn,
                [&node.output, v, kc, vc],
            ),
            (
                SubOp::KvAppend {
                    attention,
                    head_dim,
                    attn,
                    ..
                },
                [k, v, kc, vc],
            ) => (*attention, *head_dim, *attn, [k, v, kc, vc]),
            (op, inputs) => {
                return Err(format!(
                    "triton splice: lower_kv_write called on {} t{} with {} inputs — a KV writer \
                     is a RopeAppend `[k, cos, sin, v, k cache, v cache]` or a KvAppend `[k, v, \
                     k cache, v cache]`",
                    op.name(),
                    node.output.tensor.index(),
                    inputs.len()
                ));
            }
        };
    let name = node.op.name();
    let g = attention.class(attn.class());
    let (hd, nkvh) = (
        HeadWidth::of_whole_sticks(head_dim.get()),
        g.kv_heads().get(),
    );
    let (rows, kv_width) = (key.region.rows.len(), key.region.cols.len());
    if kv_width != nkvh * hd.get() {
        return Err(format!(
            "triton splice: {name} t{}: its {kv_width}-column K is not the class's {nkvh} whole \
             heads of {hd_wide}",
            node.output.tensor.index(),
            hd_wide = hd.get()
        ));
    }
    whole(ir, key, rows, kv_width, "K")?;
    whole(ir, value, rows, kv_width, "V")?;
    let pages = pool_pages(ir, k_pool, kv_width, "K")?;
    if pool_pages(ir, v_pool, kv_width, "V")? != pages {
        return Err(format!(
            "triton splice: {name} t{}: the K and V pools differ in pages",
            node.output.tensor.index()
        ));
    }
    // The write's view of the pools covers its reader's context ([`ContextPages::of_slots`]), as
    // the attention's does; its scatter lands a row wherever the index names it in the placed pool.
    let view = ContextPages::of_slots(written_context(node, ir)?);
    let head = ir
        .dims
        .fact(scratchy_subtile::extent::DimFact::HeadDim, hd.get())
        .map(declared_extent);
    let positional = kv_write_declared(
        kv_pool_format(ir, node)?,
        KvWriteExtents {
            rows: Some(declared_extent(key.region.rows.extent())),
            head,
            kv_heads: head.map(|h| declared_extent(key.region.cols.extent()).per(h)),
        },
        KvWriteGeometry {
            rows: TokenRows::new(positive(rows, "the KV write's token rows")?),
            nkvh: g.kv_heads(),
            hd,
            block: SchedulerBlockTokens::REFERENCE,
            pages: view,
        },
    )?;
    let t =
        |tr: &scratchy_subtile::subtile_ir::TensorRegion| BufferId::new(tr.tensor.index() as u32);
    // The write rows' class is its reader's, read off the writer's own facts: it carries its
    // reader's mask class (`attn`) and the model's attention, the pair its reader's key is made of.
    let class = AttnStepKey::of_attention(&attn, &attention).class();
    let bindings = vec![
        t(key),
        t(value),
        t(k_pool),
        t(v_pool),
        BufferId::new(PagedStepTids::of_class(class).write_rows),
    ];
    let name = format!("kvwrite_s{}", node.id.index());
    let k = rebind(positional, name.clone(), bindings, None)?;
    let mut e = EmittedOp::bare(name);
    e.ktir = Some(k);
    Ok(e)
}

/// The context a KV writer's pools serve — the `valid_len` of the attention whose producer is this
/// writer (a `RopeAppend`, or the float8 cache's `KvAppend`), the bridge's one mint of the context,
/// read off the op that carries it.
fn written_context<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> Result<std::num::NonZeroU32, String> {
    ir.nodes
        .iter()
        .find_map(|n| match &n.op {
            SubOp::AttnDecode {
                valid_len,
                producer:
                    scratchy_subtile::subtile_ir::KvCacheProducer::SameForwardRopeAppend {
                        producer_node_idx,
                        ..
                    },
                ..
            } if *producer_node_idx as usize == node.id.index() => {
                std::num::NonZeroU32::new(*valid_len)
            }
            _ => None,
        })
        .ok_or_else(|| {
            format!(
                "triton splice: {} t{}: no attention of a positive context reads the pools it \
                 writes, so the context its view of them covers is unstated",
                node.op.name(),
                node.output.tensor.index()
            )
        })
}

/// ⭐ A POSITIVE COUNT OF A PAGED KERNEL'S GEOMETRY — one type per quantity, so a kernel's rows
/// cannot stand where its pages do. The law is the storage's type, `NonZeroU32`: the constructor
/// takes one and checks nothing, and a caller hands over the nonzero it already holds.
macro_rules! paged_count {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name(std::num::NonZeroU32);
        impl $name {
            /// The count.
            pub const fn new(v: std::num::NonZeroU32) -> Self {
                Self(v)
            }
            /// The count as a number.
            pub const fn get(self) -> u32 {
                self.0.get()
            }
            /// The count as its nonzero — handed over, never re-minted.
            pub const fn nonzero(self) -> std::num::NonZeroU32 {
                self.0
            }
        }
    )*};
}

paged_count! {
    /// A paged kernel's token rows: the write's `T`, the attention's `NUM_TOKENS`, the prefill
    /// kernel's `PADDED_QUERY_LEN`.
    TokenRows,
}

/// The pages a per-sequence walk reads (`NUM_BLOCKS`, [`walk_pages`]) — the KTIR crate's one type,
/// which a baked ladder rung also carries.
pub use ktir_superdsc::sdsc_abstract::WalkBlocks;

/// One of a step window's three tables — the reserved tids' own type.
pub use ktir_superdsc::reserved_tids::WindowTable;

/// ⭐ A PAGED KERNEL'S COMPILE STATEMENT — its source, the spec it is compiled at, and the program
/// it mints. The ONE statement each of the KV cache's five kernels has: production, the card leg
/// and every test take it from the kernel's builder ([`kv_quantize_kernel`], [`kv_write_kernel`],
/// [`paged_attn_kernel`], [`batched_decode_kernel`]), so a constexpr a kernel adds is a missing
/// entry in ONE place, never in a test's copy of its spec.
pub struct PagedKernel {
    pub src: &'static str,
    pub spec: KernelSpec,
    program: Program,
    /// Each integer constexpr's binding: the extent whose number the spec holds for it.
    ints: Vec<(&'static str, ktir_superdsc::extent::Extent)>,
}

impl PagedKernel {
    /// The program, compiled at its spec and minted positionally.
    pub fn program(&self) -> Result<KtirNode, String> {
        let module = compile_kernel(self.src, &self.spec, &[1])?;
        triton_ktir_superdsc::node_for_compiled(&module, self.program)
            .map_err(|e| format!("triton splice: node_for: {e}"))
    }

    /// The program, with each value's shape the kernel computed from its constexprs stated over
    /// their bindings ([`KtirNode::values`]): each kernel parameter, by its position in the
    /// kernel's signature, at the extent it is bound to.
    pub fn program_declared(&self) -> Result<KtirNode, String> {
        let module = compile_kernel(self.src, &self.spec, &[1])?;
        let mut node = triton_ktir_superdsc::node_for_compiled(&module, self.program)
            .map_err(|e| format!("triton splice: node_for: {e}"))?;
        node.values = Some(declared_values(self.src, &self.spec, &self.ints, &module)?);
        Ok(node)
    }
}

/// ⭐ EACH VALUE'S SHAPE A KERNEL COMPUTED FROM ITS CONSTEXPRS, OVER THEIR BINDINGS
/// ([`KtirNode::values`]): each kernel parameter, by its position in the kernel's signature, at the
/// extent it is bound to (`ints`), the module's derived shapes resolved over those.
fn declared_values(
    src: &str,
    spec: &KernelSpec,
    ints: &[(&'static str, ktir_superdsc::extent::Extent)],
    module: &CompiledKernel,
) -> Result<ktir_superdsc::ktir_node::ValueDims, String> {
    let params = || {
        let refused = |message| triton_ktir_superdsc::Error {
            stage: "value-dims",
            message,
        };
        let parsed = parse_py(src).map_err(|e| refused(format!("{}: {e}", spec.file)))?;
        let kernel = parsed
            .function(&spec.kernel)
            .ok_or_else(|| refused(format!("{} states no `{}`", spec.file, spec.kernel)))?;
        Ok(kernel.params.iter().map(|p| p.name.clone()).collect())
    };
    triton_ktir_superdsc::value_dims(module, params, ints)
        .map_err(|e| format!("triton splice: {e}"))
}

/// A paged kernel's row compiled at `pointers` and `constexprs`: every constexpr is both a
/// signature entry and a binding.
fn paged_kernel(
    row: TritonKernelRow,
    pointers: Vec<(&str, ArgSpec)>,
    constexprs: Vec<(&'static str, Bound)>,
) -> Result<PagedKernel, String> {
    let (src, file, entry, program) = match row {
        TritonKernelRow::Spliced {
            src,
            file,
            entry,
            program,
        } => (src, file, entry, program),
        TritonKernelRow::Refused(why) => return Err(why.to_string()),
    };
    let mut signature: HashMap<String, ArgSpec> = HashMap::new();
    let mut values: HashMap<String, Val> = HashMap::new();
    for (p, ty) in pointers {
        signature.insert(p.to_string(), ty);
    }
    let mut ints = Vec::new();
    for (k, v) in constexprs {
        bind(&mut signature, &mut values, &mut ints, k, v);
    }
    Ok(PagedKernel {
        src,
        spec: KernelSpec {
            kernel: entry.to_string(),
            signature,
            constexprs: values,
            file: file.to_string(),
        },
        program,
        ints,
    })
}

/// A paged kernel's constexpr binding: an integer at the extent it is the value of, or a float.
enum Bound {
    Int(ktir_superdsc::extent::Extent),
    Float(f64),
}

/// A fixed-type pointer parameter.
fn fixed(ty: &str) -> Result<ArgSpec, String> {
    ArgSpec::parse(ty).map_err(|e| e.to_string())
}

/// An integer constexpr, the literal it is.
fn int(v: u32) -> Bound {
    Bound::Int(ktir_superdsc::extent::Extent::lit(v))
}

/// An integer constexpr at `declared`, the extent it is the value of, else the literal `v`.
fn int_at(declared: Option<ktir_superdsc::extent::Extent>, v: u32) -> Bound {
    Bound::Int(declared.unwrap_or(ktir_superdsc::extent::Extent::lit(v)))
}

/// ⭐ THE PAGED KV WRITE'S GEOMETRY — what `reshape_and_cache_head_major` is compiled at: the token
/// rows, the kv heads, the head width, the scheduler's block, and the pages its view of the pools
/// covers ([`ContextPages`]).
#[derive(Clone, Copy, Debug)]
pub struct KvWriteGeometry {
    pub rows: TokenRows,
    pub nkvh: KvHeads,
    pub hd: HeadWidth,
    /// The scheduler's block — the rows a page holds per kv head (production's is
    /// [`SchedulerBlockTokens::REFERENCE`]).
    pub block: SchedulerBlockTokens,
    pub pages: ContextPages,
}

/// ⭐ THE KV WRITE'S KERNEL — spyre-inference's `reshape_and_cache_head_major_kernel` at `g` with its
/// pools held at format `P` (`[key, value, k_rows, v_rows, row_index]`).
pub fn kv_write_kernel<P: DataFormat>(g: KvWriteGeometry) -> Result<PagedKernel, String> {
    kv_write_kernel_of::<P>(KvWriteExtents::default(), g)
}

/// ⭐ THE KV WRITE'S EXTENTS — the graph's extent of each constexpr [`kv_write_kernel_of`] binds:
/// `T` the token rows, `HEAD_SIZE` the graph's head dim, `NUM_KV_HEADS` the key's width per head.
/// `None` binds the geometry's number. `NUM_ROWS` is the pool view's rows, the context's pages (a
/// number of the rung) times the kv heads times the scheduler's block.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvWriteExtents {
    pub rows: Option<ktir_superdsc::extent::Extent>,
    pub head: Option<ktir_superdsc::extent::Extent>,
    pub kv_heads: Option<ktir_superdsc::extent::Extent>,
}

/// [`kv_write_kernel`] with the constexprs `d` states bound at their extents ([`KvWriteExtents`]).
pub fn kv_write_kernel_of<P: DataFormat>(
    d: KvWriteExtents,
    g: KvWriteGeometry,
) -> Result<PagedKernel, String> {
    let KvWriteGeometry {
        rows,
        nkvh,
        hd,
        block,
        pages,
    } = g;
    paged_kernel(
        kv_write_row(),
        vec![
            // A float8 cache's key and value arrive quantized (`KvQuantize`): the write is a pure
            // scatter at the pools' format, their `index_copy_`.
            ("key", pool_ptr::<P>()),
            ("value", pool_ptr::<P>()),
            ("k_rows", pool_ptr::<P>()),
            ("v_rows", pool_ptr::<P>()),
            ("row_index", fixed("*i32")?),
        ],
        vec![
            ("T", int_at(d.rows, rows.get())),
            ("NUM_KV_HEADS", int_at(d.kv_heads, nkvh.get())),
            ("HEAD_SIZE", int_at(d.head, hd.get())),
            (
                "NUM_ROWS",
                int_at(
                    d.kv_heads.map(|h| {
                        let lit = ktir_superdsc::extent::Extent::lit;
                        lit(pages.get()).times(h).times(lit(block.get()))
                    }),
                    pages.get() * nkvh.get() * block.get(),
                ),
            ),
        ],
    )
}

/// ⭐ THE KV WRITE'S PROGRAM — [`kv_write_kernel`] minted positionally (buffers 0..5). The one
/// statement of the write's launch contract: [`lower_kv_write`] rebinds it at the pools' format
/// ([`KvPoolFormat`]), and the card's KV round-trip leg launches it as minted.
pub fn kv_write_program<P: DataFormat>(g: KvWriteGeometry) -> Result<KtirNode, String> {
    kv_write_kernel::<P>(g)?.program()
}

/// Which of spyre-inference's two per-sequence paged kernels a program is: the decode kernel at
/// one query row, or the prefill kernel at a padded query length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedSequence {
    Decode,
    Prefill { padded_query_len: TokenRows },
}

/// ⭐ A PER-SEQUENCE PAGED ATTENTION'S GEOMETRY — what `page_attn_head_major_decode` /
/// `_prefill` is compiled at.
#[derive(Clone, Copy, Debug)]
pub struct PagedAttnGeometry {
    pub seq: PagedSequence,
    /// `NUM_TOKENS` — the query's rows.
    pub rows: TokenRows,
    /// The class's heads: `NUM_HEADS`, `NUM_KV_HEADS` and `HEAD_SIZE`.
    pub heads: HeadGeometry,
    /// `BLOCK_SIZE` — the scheduler's block (production's is [`SchedulerBlockTokens::REFERENCE`]).
    pub block: SchedulerBlockTokens,
    /// `NUM_PAGES` — the pages the kernel's view of the pools covers: the context's ([`ContextPages`]).
    pub pages: ContextPages,
    /// `NUM_BLOCKS` — the pages the walk reads ([`walk_pages`]).
    pub blocks: WalkBlocks,
    pub scale: AttnScale,
}

/// ⭐ THE PER-SEQUENCE PAGED ATTENTION'S KERNEL — spyre-inference's kernel for `g.seq` at `g` with its
/// pools held at format `P` (`[query, query_row_index, k_pages, v_pages, page_index_table,
/// (kv_row_pool,) mask_stack, out]`).
pub fn paged_attn_kernel<P: DataFormat>(g: PagedAttnGeometry) -> Result<PagedKernel, String> {
    paged_attn_kernel_of::<P>(AttnExtents::NONE, g)
}

/// [`paged_attn_kernel`] with the constexprs `d` states bound at their extents ([`AttnExtents`]).
pub fn paged_attn_kernel_of<P: DataFormat>(
    d: AttnExtents,
    g: PagedAttnGeometry,
) -> Result<PagedKernel, String> {
    let PagedAttnGeometry {
        seq,
        rows,
        heads,
        block,
        pages,
        blocks,
        scale,
    } = g;
    let mut pointers = vec![
        ("query", fixed("*fp16")?),
        ("query_row_index", fixed("*i32")?),
        ("k_pages", pool_ptr::<P>()),
        ("v_pages", pool_ptr::<P>()),
        ("page_index_table", fixed("*i32")?),
    ];
    if seq == PagedSequence::Decode {
        pointers.push(("kv_row_pool", fixed("*i32")?));
    }
    pointers.extend([("mask_stack", fixed("*fp16")?), ("out", fixed("*fp16")?)]);
    let mut constexprs = vec![
        ("NUM_TOKENS", int_at(d.rows, rows.get())),
        ("NUM_HEADS", int_at(d.q_heads, heads.q_heads().get())),
        ("NUM_KV_HEADS", int_at(d.kv_heads, heads.kv_heads().get())),
        (
            "HEAD_SIZE",
            int_at(
                d.head,
                HeadWidth::of_whole_sticks(heads.head_dim().get()).get(),
            ),
        ),
        ("BLOCK_SIZE", int(block.get())),
        ("NUM_PAGES", int(pages.get())),
        ("NUM_BLOCKS", int_at(d.blocks, blocks.get())),
        ("SCALE", Bound::Float(f64::from(scale.get()))),
    ];
    // ⭐ ONE REQUEST'S QUERY WIDTH, NOT THE GRAPH'S ROWS — the prefill kernel gathers `P` rows
    // through `query_row_index` (a per-request table) and scatters them back through the same rows,
    // so its padded query length is the rung's per-request width.
    let row = match seq {
        PagedSequence::Decode => attn_decode_row(),
        PagedSequence::Prefill { padded_query_len } => {
            constexprs.push((
                "PADDED_QUERY_LEN",
                int_at(d.per_request, padded_query_len.get()),
            ));
            let trip = TripWalk::of(
                padded_query_len.get(),
                blocks,
                heads.kv_heads(),
                heads.head_dim(),
            );
            constexprs.push(("TRIP_BLOCKS", int(trip.blocks())));
            attn_row()
        }
    };
    paged_kernel(row, pointers, constexprs)
}

/// ⭐ THE PER-SEQUENCE PAGED ATTENTION'S PROGRAM — [`paged_attn_kernel`] minted positionally. The
/// one statement of its launch contract: [`lower_attn`] rebinds it at the pools' format
/// ([`KvPoolFormat`]) per window, and the card's KV round-trip leg launches it as minted.
pub fn paged_attn_program<P: DataFormat>(g: PagedAttnGeometry) -> Result<KtirNode, String> {
    paged_attn_kernel::<P>(g)?.program()
}

/// ⭐ A BATCHED DECODE'S GEOMETRY — what `batched_decode_head_major` is compiled at: one query row a
/// sequence, the class's heads, the scheduler's block, the pages its view of the pools covers, the
/// chunking ([`BatchChunking::of`]) and the scale.
#[derive(Clone, Copy, Debug)]
pub struct BatchedDecodeGeometry {
    /// `NUM_TOKENS` — one query row a sequence.
    pub rows: TokenRows,
    /// The class's heads: `NUM_KV_HEADS`, `NUM_QUERIES_PER_KV` and `HEAD_SIZE`.
    pub heads: HeadGeometry,
    /// `BLOCK_SIZE` — the scheduler's block (production's is [`SchedulerBlockTokens::REFERENCE`]).
    pub block: SchedulerBlockTokens,
    pub pages: ContextPages,
    pub chunking: BatchChunking,
    pub scale: AttnScale,
}

/// ⭐ THE BATCHED DECODE'S KERNEL — spyre-inference's `batched_decode_head_major_kernel` at `g` with
/// its pools held at format `P` (`[query, rep_row_ids, k_pages, v_pages, chunk_page_ids,
/// mask_by_chunk, out]`).
pub fn batched_decode_kernel<P: DataFormat>(
    g: BatchedDecodeGeometry,
) -> Result<PagedKernel, String> {
    batched_decode_kernel_of::<P>(AttnExtents::NONE, g)
}

/// [`batched_decode_kernel`] with the constexprs `d` states bound at their extents
/// ([`AttnExtents`]): one query row a sequence, so `NUM_SEQS` is the rows.
pub fn batched_decode_kernel_of<P: DataFormat>(
    d: AttnExtents,
    g: BatchedDecodeGeometry,
) -> Result<PagedKernel, String> {
    let BatchedDecodeGeometry {
        rows,
        heads,
        block,
        pages,
        chunking,
        scale,
    } = g;
    paged_kernel(
        batched_decode_row(),
        vec![
            ("query", fixed("*fp16")?),
            ("rep_row_ids", fixed("*i32")?),
            ("k_pages", pool_ptr::<P>()),
            ("v_pages", pool_ptr::<P>()),
            ("chunk_page_ids", fixed("*i32")?),
            ("mask_by_chunk", fixed("*fp16")?),
            ("out", fixed("*fp16")?),
        ],
        vec![
            ("NUM_TOKENS", int_at(d.rows, rows.get())),
            ("NUM_SEQS", int_at(d.rows, chunking.seqs)),
            ("BLOCKS_PER_CHUNK", int(chunking.blocks_per_chunk)),
            ("NUM_CHUNKS", int(chunking.num_chunks)),
            ("NUM_KV_HEADS", int_at(d.kv_heads, heads.kv_heads().get())),
            (
                "NUM_QUERIES_PER_KV",
                int_at(
                    d.q_heads.zip(d.kv_heads).map(|(q, kv)| q.per(kv)),
                    heads.gqa().get(),
                ),
            ),
            ("BLOCK_SIZE", int(block.get())),
            (
                "HEAD_SIZE",
                int_at(
                    d.head,
                    HeadWidth::of_whole_sticks(heads.head_dim().get()).get(),
                ),
            ),
            ("NUM_PAGES", int(pages.get())),
            ("ROWS_PER_PAGE", int(chunking.rows_per_page)),
            ("SCALE", Bound::Float(f64::from(scale.get()))),
        ],
    )
}

/// ⭐ THE BATCHED DECODE'S PROGRAM — [`batched_decode_kernel`] minted positionally; [`lower_attn`]
/// rebinds it at the pools' format ([`KvPoolFormat`]).
pub fn batched_decode_program<P: DataFormat>(g: BatchedDecodeGeometry) -> Result<KtirNode, String> {
    batched_decode_kernel::<P>(g)?.program()
}

/// A compiled program re-stated with this node's own name and bindings (`node_for` mints positional
/// buffer ids), refused if the kernel's parameter list and the bindings disagree in length.
fn rebind(
    positional: KtirNode,
    name: String,
    bindings: Vec<BufferId>,
    mask: Option<BufferId>,
) -> Result<KtirNode, String> {
    let KtirNode {
        func,
        program,
        values,
        ..
    } = positional;
    if func.arguments.len() != bindings.len() {
        return Err(format!(
            "triton splice: {name} compiled to {} parameters but the node states {} bindings — \
             the kernel's parameter list diverged from the row's contract",
            func.arguments.len(),
            bindings.len()
        ));
    }
    Ok(KtirNode {
        func: ktir_core::ir::IRFunction {
            name: Arena::global().str(name),
            ..func
        },
        program,
        bindings,
        mask,
        node_out_tid: None,
        answer_rows: None,
        values,
        minted: Default::default(),
        lx_plan: Default::default(),
    })
}

/// THE KERNEL'S LAUNCH CONTRACT, stated from the node's own shapes — the signature (one
/// descriptor per operand plus the output), the constexprs (the node's facts as
/// `tl.constexpr`s, the monomorphisation key), all in the case-table's own shape
/// (`cases::spec`).
/// The `rope_fwd` door's contract, stated from the node's own facts — the one body both rope
/// ops' arms in `kernel_spec` run, each reading its head dim off its own fields: the rotate's
/// own, the append's rope class off its attention.
fn rope_fwd<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    signature: &mut HashMap<String, ArgSpec>,
    constexprs: &mut HashMap<String, Val>,
    ints: &mut Vec<(&'static str, ktir_superdsc::extent::Extent)>,
    hd: HeadWidth,
) -> Result<(), String> {
    // total = the output's declared width (`heads * hd`), heads = total / hd, mq = the
    // output's rows — the same derivation `KtirFunc::rope`'s views state. The builder's own
    // refusal (`total` not a whole number of `hd`-wide heads) is mirrored here as an
    // `Err`: the node is malformed, and no kernel can state it.
    let out = &node.output;
    let total = out.region.cols.len();
    if !total.is_multiple_of(hd.get()) {
        return Err(format!(
            "triton splice: rope t{}: {total} cols is not a whole number of \
             {hd}-wide heads",
            out.tensor.index(),
            hd = hd.get()
        ));
    }
    let heads = total / hd.get();
    for p in ["desc_x", "desc_cos", "desc_sin", "desc_o"] {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
        );
    }
    let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
        bind(signature, constexprs, ints, k, v);
        Ok(())
    };
    // ⭐ THE ROW WINDOW, THE PER-ROW ROPE LAW. The real front end's
    // per-position decomposition mints rope nodes whose regions are ONE
    // row's slice of the shared q plane — a row slice expressed by the
    // ACCESS TILE's row corner (`R_START`), never by a taller view. The
    // kernel therefore states `Y_TOTAL` (the x TENSOR's full re-tiled
    // height `rows·H`, so the tile corners stay in bounds) and `R_START`
    // (the window's row corner `ri·H`, baked into every load/store row);
    // `MQ` is then the REGION's row count. A whole-region node states
    // `R_START = 0`, `Y_TOTAL = MQ·H` — byte-identical to the one form
    // this kernel used to state. ⛔ THE WINDOWING LAW, stated here because
    // only this body reads the facts: all four regions share ONE row
    // window, take WHOLE columns of `total`, and sit over tensors of ONE
    // height (the single `Y_TOTAL` names all four views, and the
    // head-replicated cos/sin reinterpretation is same-bytes only at that
    // width).
    let x = &node.inputs[0];
    let window = (x.region.rows.start, x.region.rows.len());
    let y_rows = ir.tensors[x.tensor.index()].rows.len();
    for (tr, role) in [
        (x, "the `x` view"),
        (&node.inputs[1], "the `cos` view"),
        (&node.inputs[2], "the `sin` view"),
        (out, "the `out` view"),
    ] {
        let t_rows = ir.tensors[tr.tensor.index()].rows.len();
        let shared = (tr.region.rows.start, tr.region.rows.len()) == window;
        let cols_whole = tr.region.cols.start == 0 && tr.region.cols.len() == total;
        if !shared || !cols_whole || t_rows != y_rows {
            return Err(format!(
                "triton splice: rope t{}: {role} states rows [{}, {}] × cols [{}, \
                 {}] of a [{t_rows}, {}] tensor, but `x` states rows [{}, {}] over a \
                 [{y_rows}, {total}] one — a rope's four regions must share ONE row \
                 window and whole `total` columns over tensors of one height (the \
                 single `Y_TOTAL` names all four views)",
                out.tensor.index(),
                tr.region.rows.start,
                tr.region.rows.len(),
                tr.region.cols.start,
                tr.region.cols.len(),
                ir.tensors[tr.tensor.index()].cols.len(),
                window.0,
                window.1,
            ));
        }
    }
    let lit = ktir_superdsc::extent::Extent::lit;
    // The head dim the graph states for this width, and the heads every column of the output's
    // holds: `total / hd`.
    let hd_e = ir
        .dims
        .fact(scratchy_subtile::extent::DimFact::HeadDim, hd.get())
        .map_or(lit(hd.get()), declared_extent);
    let heads_e = declared_extent(out.region.cols.extent()).per(hd_e);
    let r_start = window.0 * heads;
    let y_total = declared_extent(ir.tensors[x.tensor.index()].rows).times(heads_e);
    ce("H", Bound::Int(heads_e))?;
    ce("MQ", Bound::Int(declared_extent(x.region.rows.extent())))?;
    ce("HEAD_DIM", Bound::Int(hd_e))?;
    ce("HALF", Bound::Int(hd_e.per(lit(2))))?;
    ce("Y_TOTAL", Bound::Int(y_total))?;
    ce("R_START", Bound::Int(lit(r_start)))?;
    // ⭐ WHICH SIN TABLE THE ROPE READS — where its rotate keeps the sign, the one derivation
    // (`RotateHalf::sin_table`, over `rope_p_entry`) the worker stages by: a rotate of stick moves
    // reads the SIGNED table, a lane factor's (its P carries the sign) the plain one.
    let rotate = ktir_superdsc::sdsc_abstract::RotateHalf::of(
        hd,
        ktir_superdsc::sdsc_abstract::Lanes::FP16,
    )
    .ok_or_else(|| {
        format!(
            "triton splice: rope t{}: head_dim {} has no factored rotate-half form (its half \
             straddles a stick)",
            out.tensor.index(),
            hd.get()
        )
    })?;
    ce(
        "SIN_SIGNED",
        Bound::Int(lit(u32::from(rotate.sin_table().is_signed()))),
    )?;
    Ok(())
}

/// ⭐ THE fp8-DYNAMIC EPILOGUE'S LIVE `[m, N]` f16 TILES AT ITS PEAK — a fact of
/// the program the `SubOp::MatmulTile` [`E4M3_PER_CHANNEL_ROW`] arm of
/// [`kernel_spec`] mints (`matmul_fp8_fwd`): the dot result `p`, the broadcast's
/// shape-defining `tensor.empty`, and the broadcast replica of the per-channel
/// scale row. MEASURED by the isolated single-node probe through the production
/// session entry (K=3840/N=15360): the refusal `1935360 + 952320 > 2097152`
/// decomposes exactly into p + empty + scale-row + the charging broadcast; the
/// zero-init splat is freed by the resident scheduler's dies-at reclaim right
/// after the dot, and the activation/weight loads are uncharged views. The fp8
/// form CANNOT be N-blocked down to fit (`verify_canonical_fp8_matmul_kernel`
/// refuses `BLOCK_N < N` by name), so the only lever that shrinks the epilogue
/// is the baked WIDTH — which is why the emu's prefill-width derivation reads
/// this. Pinned by the live-tile count over the minted program
/// (`the_fp8_epilogue_holds_three_live_mn_tiles_at_its_peak`).
pub const FP8_EPILOGUE_LIVE_TILES: u128 = 3;

/// The fp8-dynamic epilogue's intra-node LX footprint at its peak: the
/// [`FP8_EPILOGUE_LIVE_TILES`] live `[m, N]` f16 tiles plus the collapsed `[N]`
/// scale row. Plain arithmetic on the op's stated extents.
pub const fn fp8_epilogue_peak_bytes(m: u32, n: u64) -> u128 {
    FP8_EPILOGUE_LIVE_TILES * m as u128 * n as u128 * 2 + n as u128 * 2
}

fn kernel_spec<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    file: &str,
    entry: &str,
) -> Result<BoundSpec, String> {
    let out = &node.output;
    let (m, c) = (out.region.rows.len(), out.region.cols.len());
    let (m_e, c_e) = (
        declared_extent(out.region.rows.extent()),
        declared_extent(out.region.cols.extent()),
    );
    let lit = ktir_superdsc::extent::Extent::lit;
    let mut signature: HashMap<String, ArgSpec> = HashMap::new();
    let mut constexprs: HashMap<String, Val> = HashMap::new();
    let mut ints: Vec<(&'static str, ktir_superdsc::extent::Extent)> = Vec::new();
    match (&node.op, entry) {
        (SubOp::RmsNorm { eps, .. }, "rmsnorm_fwd") => {
            // The fixture's own parameter spellings: desc_x, desc_w, desc_o, then the
            // constexprs M / D_MODEL / BLOCK_M / EPS / INV_D. Every constexpr is BOTH a
            // signature entry (`ArgSpec::Constexpr`) and a binding, exactly as the case
            // table's `spec` helper states a configuration.
            for p in ["desc_x", "desc_w", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            ce("M", Bound::Int(m_e))?;
            ce("D_MODEL", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(m_e))?;
            // ⛔ THE EPSILON AND ITS RECIPROCAL ARE BIT-PINNED, AND THE DIRECTION
            // MATTERS. The consumer's eps lookup (`scale_slot`) matches the registry by
            // BITS, and the registry holds the tape's f32 eps. The Triton ladder's
            // `LegalizeTypes` collapses the f32 island around `rsqrt` and
            // `step_2b_island_constants` ROUNDS THE VALUE to f16 (`f.to_f16()`), so
            // `1e-5f32` becomes `0.00001001358` in the program — measured in
            // triton-ktir-superdsc's own layout docs. The consumer's lookup therefore
            // takes an f16-image fallback (builder-exact bits first, then the registry
            // entry whose f16 image equals the program's eps), which is physically exact:
            // the worker binds ONE fp16 per registry slot (`SCALE_BYTES = 2`), so the
            // value the descriptor reads is the f16 image either way.
            ce("EPS", Bound::Float(f64::from(*eps)))?;
            // `1.0 / D_MODEL` folded on the host, exactly as the fixture's own
            // `constexprs()` helper does — one multiply instead of a divide, and NOT a
            // registry scale (the consumer binds `1/cols` at the reserved
            // `RMS_INVCOLS_TID`, never through `scalarmul_scales`).
            ce("INV_D", Bound::Float(1.0 / f64::from(c)))?;
        }
        // ⭐ THE (1 + w) FORM'S OWN SPEC — the same signature and constants as the Scale
        // arm, plus the offset itself. The value is the convention's own `offset()`
        // (1.0; `GainConvention::from_offset` refuses every other value), and it is the
        // SAME value `compute_bundle_layout` collects into `scalarmul_scales` and the
        // door reads back off the program's splat — one constant, three readers, one
        // value, the epsilon's law.
        (
            SubOp::RmsNorm {
                eps,
                gain: GainConvention::OnePlusScale,
            },
            "rmsnorm_oneplus_fwd",
        ) => {
            for p in ["desc_x", "desc_w", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            ce("M", Bound::Int(m_e))?;
            ce("D_MODEL", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(m_e))?;
            ce("EPS", Bound::Float(f64::from(*eps)))?;
            ce("INV_D", Bound::Float(1.0 / f64::from(c)))?;
            ce(
                "GAIN_OFFSET",
                Bound::Float(f64::from(GainConvention::OnePlusScale.offset())),
            )?;
        }
        (
            SubOp::MatmulTile {
                n,
                weight: GemmWeight::DENSE,
            },
            "matmul_fwd",
        ) => {
            // A is [M, K] (m from the node's output rows, k from A's own columns); W is
            // the FUF convention's [K, N] region, n from the Linear's own stated width —
            // the tile keeps its Linear's `n` even when col-tiling split the output.
            let k = node.inputs[0].region.cols.len();
            for p in ["desc_a", "desc_w", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            // ONE tile, the whole region — `KtirFunc::matmul`'s own whole-region law
            // (one linalg.matmul, no K loop). `M_TOTAL`/`N_TOTAL`/`C_START` are
            // `matmul_window_of`'s storage window: the out descriptor names the output tensor's
            // extent, the store takes the `[M, N]` tile at `[0, C_START]`.
            // ⛔ `N` IS THE DEVICE WIDTH — the door's own padding law, stated here so
            // the view/tile name the storage every consumer addresses: the card writes
            // `n_dev` columns (`out_width_the_weight_holds`'s staged-weight contract),
            // the layout reserves `n_dev` (`pointwise_width_the_output_holds`'s
            // case-(b) proof), and a pointwise consumer on the same buffer (granite's
            // logits scalarmul, whose chunk-6 window is `for_pointwise`-padded) needs
            // the VIEW to hold the tile. `for_matmul` is IDEMPOTENT at a padded width
            // and the weight-holds drop is the door's, applied to both paths — so this
            // spelling and the builder's logical one reach the same emit. The fp8 arm
            // stays LOGICAL: its door arm returns early through
            // `matmul_fp8_descriptors(m, k, n)` and is not pad-idempotent.
            let k_e = declared_extent(node.inputs[0].region.cols.extent());
            // The width the readers address: the node's own columns, or the padded width
            // (`matmul_out_width`), the device's.
            let n_dev_width = matmul_out_width(node, ir, m, *n, k);
            let n_dev = match n_dev_width {
                n_dev if n_dev == c => c_e,
                n_dev => lit(n_dev),
            };
            let (m_total, _a_total, n_total, c_start) = matmul_window_of(node, ir, n_dev_width)?;
            ce("M", Bound::Int(m_e))?;
            ce("K", Bound::Int(k_e))?;
            ce("N", Bound::Int(n_dev))?;
            ce("BLOCK_M", Bound::Int(m_e))?;
            ce("BLOCK_K", Bound::Int(k_e))?;
            ce("BLOCK_N", Bound::Int(n_dev))?;
            ce("M_TOTAL", Bound::Int(m_total))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
        }
        (SubOp::MatmulTile { n, weight }, "matmul_fp8_fwd")
            if E4M3_PER_CHANNEL_ROW.accepts(weight.scheme()) =>
        {
            // The arity-3 twin of the dense arm: A [M, K], W fp8-packed [N, K] (the
            // checkpoint's own on-disk layout, 1 byte per element — the descriptor's
            // elem says fp8, the load widens on read), ws the [1, N] per-channel scale
            // row. K from A's own columns, n from the Linear's stated width — the same
            // derivations the dense arm states, and the ones `KtirFunc::matmul_fp8`
            // states for the builder path.
            signature.insert(
                "desc_x".to_string(),
                ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
            );
            signature.insert(
                "desc_w".to_string(),
                ArgSpec::parse("*fp8e4nv").map_err(|e| e.to_string())?,
            );
            signature.insert(
                "desc_ws".to_string(),
                ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
            );
            signature.insert(
                "desc_o".to_string(),
                ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
            );
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            // ONE tile, the whole region — and the fp8 contract REFUSES anything else
            // (`verify_canonical_fp8_matmul_kernel`: `BLOCK_K < K` and `BLOCK_N < N`
            // are refused by name; a K-looped fp8 form is a follow-on, not this row).
            // `M_TOTAL`/`N_TOTAL`/`C_START` are the dense arm's window law (see
            // there), with the fp8 arm's own write width — the LOGICAL `n`, its
            // door arm pads nothing.
            let k_e = declared_extent(node.inputs[0].region.cols.extent());
            let (m_total, _, n_total, c_start) = matmul_window_of(node, ir, *n)?;
            // The Linear's width: the node's own columns when it spans all of them.
            let n_e = if *n == c { c_e } else { lit(*n) };
            ce("M", Bound::Int(m_e))?;
            ce("K", Bound::Int(k_e))?;
            ce("N", Bound::Int(n_e))?;
            ce("BLOCK_M", Bound::Int(m_e))?;
            ce("BLOCK_K", Bound::Int(k_e))?;
            ce("BLOCK_N", Bound::Int(n_e))?;
            ce("M_TOTAL", Bound::Int(m_total))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
        }
        (SubOp::SiluMul, "silumul_fwd") => {
            // The kernel's own parameter spellings: desc_g, desc_u, desc_o, then the
            // constexprs M / N / BLOCK_M / BLOCK_N / N_TOTAL / C_START.
            for p in ["desc_g", "desc_u", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            // The whole region, one tile: `BLOCK_M = M` rows and `BLOCK_N = N` columns,
            // the same no-row-blocking law `KtirFunc::silu_mul` states for itself —
            // PLUS the STORAGE the region windows: the descriptor names the TENSOR
            // (`[M, N_TOTAL]`, strides `[N_TOTAL, 1]` — `KtirFunc::view`'s own shape
            // read) and the load/store names the CORNER (`C_START`), exactly as the
            // builder's `load_region`/`store_region` state it. A whole-region node
            // states `N_TOTAL = N`, `C_START = 0`.
            let (n_total, c_start) = window_of(node, ir)?;
            let (block_m, n_blocks, tail_h) =
                blocks_at(m_e, c, ktir_superdsc::superdsc_opspec::SILU_MUL_LIVE_TILES);
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(block_m))?;
            ce("BLOCK_N", Bound::Int(c_e))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
            ce("N_BLOCKS", Bound::Int(lit(n_blocks)))?;
            ce("TAIL_H", Bound::Int(lit(tail_h)))?;
        }
        (SubOp::Elementwise(EwKind::Silu | EwKind::Gelu), "silu_fwd" | "gelu_fwd") => {
            for p in ["desc_x", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            let (n_total, c_start) = window_of(node, ir)?;
            let (block_m, n_blocks, tail_h) =
                blocks_at(m_e, c, ktir_superdsc::superdsc_opspec::EW_SILU_LIVE_TILES);
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(block_m))?;
            ce("BLOCK_N", Bound::Int(c_e))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
            ce("N_BLOCKS", Bound::Int(lit(n_blocks)))?;
            ce("TAIL_H", Bound::Int(lit(tail_h)))?;
        }
        (SubOp::Elementwise(_), "add_fwd" | "mul_fwd" | "sub_fwd") => {
            // The kernel's own parameter spellings: desc_a, desc_b, desc_o for every
            // binary entry, then the constexprs M / N / BLOCK_M / BLOCK_N / N_TOTAL /
            // C_START — the same whole-region single-tile law `lower_elementwise_node`
            // states when the region fits, PLUS the storage-window facts (see
            // `window_of`).
            for p in ["desc_a", "desc_b", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            let (n_total, c_start) = window_of(node, ir)?;
            let (block_m, n_blocks, tail_h) =
                blocks_at(m_e, c, ktir_superdsc::superdsc_opspec::EW_BINARY_LIVE_TILES);
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(block_m))?;
            ce("BLOCK_N", Bound::Int(c_e))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
            ce("N_BLOCKS", Bound::Int(lit(n_blocks)))?;
            ce("TAIL_H", Bound::Int(lit(tail_h)))?;
        }
        (SubOp::ScalarMul { scale }, "scalarmul_fwd") => {
            for p in ["desc_x", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            let (n_total, c_start) = window_of(node, ir)?;
            // ⛔ THE WINDOW IS THE DEVICE WIDTH, NOT THE LOGICAL ONE — the door's own
            // law for this family. `scalarmul_scaled` pads the window through
            // `DeviceWidth::for_pointwise` (a ScalarMul on the padded logits must use
            // the width its producer matmul emitted), and the Triton front end refuses
            // a block whose last dim is under 16 bytes (`semantic.py:1863`), so
            // granite's 3-wide logits tail chunk is not spellable at its logical
            // width. Stating the DEVICE width clears that floor AND states the window
            // the descriptor actually computes. `for_pointwise` is IDEMPOTENT (every
            // branch of `bump_sticks_to_splittable` reproduces its input: a
            // full-occupancy pad is 32-divisible and stays; an 8-stick pad is
            // core-split ≥8 and stays), so the door re-derives the SAME width from
            // this program as from the builder's logical one — including through the
            // `pointwise_width_the_output_holds` cap, which sees identical `cols` on
            // both paths. The other pointwise families (elementwise, silumul) state
            // the LOGICAL width because their door arms do — `check_pointwise_cols`
            // refuses a non-stick width rather than padding it.
            // ⛔ AND SO IS `N_TOTAL` — the STORAGE is the device width too: the
            // producer matmul wrote `for_matmul`-padded columns and the layout
            // reserved exactly that (the weight-holds / output-holds proofs both rely
            // on the pad being real), so a view at the logical width understates the
            // buffer and a device-width TILE at the chunk corner leaves it — granite's
            // chunk 6 (`[31, 512]` at 49152 of a 49159-wide view) is exactly that
            // refusal. `for_pointwise` of the logical storage IS the producer's
            // `for_output` width (the documented equality, for any matmul above the
            // util floor), so the widened view names the storage the placement
            // actually holds.
            // A width the pad leaves as it is is the same width; a padded one is the device's.
            let padded = |e: ktir_superdsc::extent::Extent| {
                let dev = ktir_superdsc::work::DeviceWidth::for_pointwise(e.get()).get();
                if dev == e.get() { e } else { lit(dev) }
            };
            let c_dev = padded(c_e);
            let (block_m, n_blocks, tail_h) = blocks_at(m_e, c_dev.get(), 3);
            let n_total_dev = padded(n_total);
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_dev))?;
            ce("BLOCK_M", Bound::Int(block_m))?;
            ce("BLOCK_N", Bound::Int(c_dev))?;
            ce("N_TOTAL", Bound::Int(n_total_dev))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
            ce("N_BLOCKS", Bound::Int(lit(n_blocks)))?;
            ce("TAIL_H", Bound::Int(lit(tail_h)))?;
            // THE SCALE, from the node's own payload. The consumer reads it OFF THE
            // PROGRAM (`program_scalarmul_scale`: one splat feeding every `arith.mulf`)
            // and looks the value up in `BundleLayout::scalarmul_scales`, the registry
            // the tape-side layout pass fills FROM THIS SAME PAYLOAD — so stating it
            // here as the kernel's constexpr keeps the program and the registry slot in
            // agreement by construction.
            ce("SCALE", Bound::Float(f64::from(*scale)))?;
        }
        (SubOp::RopeRotate { head_dim, .. }, "rope_fwd") => {
            rope_fwd(
                node,
                ir,
                &mut signature,
                &mut constexprs,
                &mut ints,
                HeadWidth::of_whole_sticks(head_dim.get()),
            )?;
        }
        (
            SubOp::RopeAppend {
                attention, rope, ..
            },
            "rope_fwd",
        ) => {
            rope_fwd(
                node,
                ir,
                &mut signature,
                &mut constexprs,
                &mut ints,
                HeadWidth::of_whole_sticks(rope.head_dim(*attention).get()),
            )?;
        }
        // The float8 cache's quantize: the spec is its ONE builder's ([`kv_quantize_kernel`]).
        // Unscaled: `quantize_kv` divides by nothing (the reference's `if scale != 1.0` is about a
        // scale this cache does not have).
        (
            SubOp::KvQuantize {
                scales: scratchy_ir::KvCacheScales::Unscaled,
                ..
            },
            "quantize_kv_fwd",
        ) => {
            let cols = ktir_superdsc::superdsc_opspec::StickExtent::new(c)?;
            return kv_quantize_kernel_of(
                (Some(m_e), Some(c_e)),
                KvQuantizeGeometry {
                    rows: TokenRows::new(positive(m, "the float8 quantize's rows")?),
                    cols,
                },
            )
            .map(|k| BoundSpec {
                spec: k.spec,
                ints: k.ints,
            });
        }
        (SubOp::TanhSoftCap { cap }, "tanhsoftcap_fwd") => {
            // The kernel's own parameter spellings: desc_x, desc_o, then the constexprs
            // M / N / BLOCK_M / BLOCK_N / CAP / N_BLOCKS / TAIL_H / N_TOTAL / C_START.
            for p in ["desc_x", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            // ⛔ THE CAP DIVIDES THE LOGITS — a non-positive cap makes `x / cap` a
            // division by zero or a sign flip, and no kernel can state it. The
            // producer-side refusal (main's own), re-homed here where the value is
            // read.
            if *cap <= 0.0 {
                return Err(format!(
                    "triton splice: tanhsoftcap t{} states cap {cap} — the cap divides the \
                     logits (`x / cap`) and multiplies the tanh back up, so it must be positive",
                    node.output.tensor.index()
                ));
            }
            // The storage window (`window_of`): descriptors name the output tensor's column extent,
            // accesses the region's corner. The softcap reads a PAD_V logits tensor wider than the
            // projection, so a descriptor pitched at the region's width would mis-stride every row
            // past 0.
            let (n_total, c_start) = window_of(node, ir)?;
            // ROW BLOCKING, the builder's own law: three live tiles (x, the tanh's
            // operand, the result) over the VOCAB-wide logits, wider than any
            // activation — prefill rungs exceed the LX budget while decode (m=1)
            // never does.
            let (block_m, n_blocks, tail_h) = blocks_at(m_e, c, 3);
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(block_m))?;
            ce("BLOCK_N", Bound::Int(c_e))?;
            ce("CAP", Bound::Float(f64::from(*cap)))?;
            ce("N_BLOCKS", Bound::Int(lit(n_blocks)))?;
            ce("TAIL_H", Bound::Int(lit(tail_h)))?;
            ce("N_TOTAL", Bound::Int(n_total))?;
            ce("C_START", Bound::Int(lit(c_start)))?;
        }
        (SubOp::RmsNormUnit { eps }, "rmsnormunit_fwd") => {
            // The rmsnorm arm's constants minus the weight: desc_x, desc_o, then M /
            // D_MODEL / BLOCK_M / EPS / INV_D — the unit form has ONE tensor parameter
            // where RmsNorm has two, the only structural difference.
            for p in ["desc_x", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            ce("M", Bound::Int(m_e))?;
            ce("D_MODEL", Bound::Int(c_e))?;
            ce("BLOCK_M", Bound::Int(m_e))?;
            ce("EPS", Bound::Float(f64::from(*eps)))?;
            ce("INV_D", Bound::Float(1.0 / f64::from(c)))?;
        }
        (SubOp::ScalarWeightMul, "scalarwmul_fwd") => {
            // desc_x, `w` (the `[1]` weight as a RUNTIME fp16 SCALAR — rung 3 of the
            // address-provenance ladder, `mul_scale.py`'s own shape), desc_o, then
            // M / N — the logical width (the door's own `check_pointwise_cols` law for
            // this family; the weight is read in the scalar broadcast mode and pads its
            // own placement). ⛔ THE WEIGHT IS NOT A DESCRIPTOR: a `[1]`-region load
            // would have to broadcast its `[1, 1]`-widened tile over `[M, N]`, an
            // all-unit source `to_ktir` refuses (it would need a rank-0 source), while
            // a rank-0 argument SPLATS — no broadcast anywhere — and the launch binds
            // the same staged buffer through the `[1, 1]` view the rung-3 rewrite
            // mints over the argument.
            for p in ["desc_x", "desc_o"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            signature.insert(
                "w".to_string(),
                ArgSpec::parse("fp16").map_err(|e| e.to_string())?,
            );
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            ce("M", Bound::Int(m_e))?;
            ce("N", Bound::Int(c_e))?;
        }
        (SubOp::Reshape { .. }, "reshape_fwd") => {
            // The stick walk's own facts: both sides at their TRUE region extents
            // (the whole-tensor law is the region guard's), the element-count law,
            // and the stick law the walk's `// 64` arithmetic assumes.
            let src = &node.inputs[0];
            let (r_in, c_in) = (src.region.rows.len(), src.region.cols.len());
            let (r_out, c_out) = (out.region.rows.len(), out.region.cols.len());
            let elems_in = u64::from(r_in) * u64::from(c_in);
            let elems_out = u64::from(r_out) * u64::from(c_out);
            if elems_in != elems_out {
                return Err(format!(
                    "triton splice: reshape t{}: [{r_in}, {c_in}] → [{r_out}, {c_out}] is \
                     {elems_in} → {elems_out} elements — a re-laying copy preserves the flat \
                     element sequence (the Reshape law), and no kernel can state a count change",
                    node.output.tensor.index()
                ));
            }
            let stk: u32 = 64; // Fp16::ELEMS_PER_STICK — the door's own stick law
            if c_in % stk != 0 || c_out % stk != 0 {
                return Err(format!(
                    "triton splice: reshape t{}: a {c_in}- or {c_out}-wide side is not a whole \
                     {stk}-fp16 stick — a device tensor is stick-blocked, so flat elements \
                     {stk}q..{stk}q+{stk} are one `[1, {stk}]` tile of each side only when both \
                     column extents are whole sticks (the door's own law, stated here so the \
                     walk's `// {stk}` arithmetic is well-formed)",
                    node.output.tensor.index()
                ));
            }
            for p in ["desc_src", "desc_dst"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
                );
            }
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            let (r_in, c_in) = (
                declared_extent(src.region.rows.extent()),
                declared_extent(src.region.cols.extent()),
            );
            ce("R_IN", Bound::Int(r_in))?;
            ce("C_IN", Bound::Int(c_in))?;
            ce("R_OUT", Bound::Int(m_e))?;
            ce("C_OUT", Bound::Int(c_e))?;
            ce("N_STICKS", Bound::Int(r_in.times(c_in).per(lit(stk))))?;
        }
        (SubOp::Sample { vocab, rows: _ }, "sample_fwd") => {
            // The token draw's own facts, all derived from the node's vocab and
            // row count — never a model name: PAD_V is the power-of-two padded
            // row (`sample_pad_vocab`, ONE derivation shared with the host
            // reference and the load-time table staging), BLOCK the output
            // stick, B the row count this rung serves (the grid's own width).
            // The signature states every kernel parameter's dtype: the fp16
            // row, the PER-ROW SEED WORD TABLES in i32 — four `[rows, 1]`
            // tables, one per word of the quadruple (seed_lo, seed_hi, step,
            // greedy_gate), each loaded corner-free at `[pid, 0]` (the Col
            // operand mode reads the stick head alone — the int-bcast leg's
            // measured law — so no word rides a windowed column; the
            // auditor's wall-4 ruling (a); the row word is gone from the key
            // — the P3 localization ruling, request-owned noise alone); the
            // noise is computed on the card, no f32 noise staging rides —
            // then the per-row temperature reciprocals in f32, every staged
            // `SampleTable` at its own dtype (the selection is f32 — a sum the
            // f16 grid would round), and the i32 output stick (the
            // index-ingestion law).
            signature.insert(
                "logits_ptr".to_string(),
                ArgSpec::parse("*fp16").map_err(|e| e.to_string())?,
            );
            for p in ["slo_ptr", "shi_ptr", "stp_ptr", "sgate_ptr"] {
                signature.insert(
                    p.to_string(),
                    ArgSpec::parse("*i32").map_err(|e| e.to_string())?,
                );
            }
            signature.insert(
                "invt_ptr".to_string(),
                ArgSpec::parse("*fp32").map_err(|e| e.to_string())?,
            );
            for t in scratchy_subtile::subtile_ir::SampleTable::ALL {
                let ty = match t.elem() {
                    scratchy_subtile::subtile_ir::SampleElem::F32 => "*fp32",
                    scratchy_subtile::subtile_ir::SampleElem::I32 => "*i32",
                    scratchy_subtile::subtile_ir::SampleElem::F16 => "*fp16",
                };
                signature.insert(
                    t.param().to_string(),
                    ArgSpec::parse(ty).map_err(|e| e.to_string())?,
                );
            }
            signature.insert(
                "idx_ptr".to_string(),
                ArgSpec::parse("*i32").map_err(|e| e.to_string())?,
            );
            let mut ce = |k: &'static str, v: Bound| -> Result<(), String> {
                bind(&mut signature, &mut constexprs, &mut ints, k, v);
                Ok(())
            };
            // The logits window the sampler reads is minted at the rows it samples and the padded
            // vocabulary (`subtile_ir`'s sample mint), so those two are its extents.
            let logits = &node.inputs[0].region;
            ce("V", Bound::Int(lit(*vocab)))?;
            ce("PAD_V", Bound::Int(declared_extent(logits.cols.extent())))?;
            ce(
                "BLOCK",
                Bound::Int(lit(scratchy_subtile::subtile_ir::SAMPLE_BLOCK)),
            )?;
            ce("B", Bound::Int(declared_extent(logits.rows.extent())))?;
        }
        (op, entry) => {
            return Err(format!(
                "triton splice: no kernel signature for {op:?} at entry `{entry}` — the row is \
                 incomplete"
            ));
        }
    }
    Ok(BoundSpec {
        spec: KernelSpec {
            kernel: entry.to_string(),
            signature,
            constexprs,
            file: file.to_string(),
        },
        ints,
    })
}

/// A kernel's spec and each integer constexpr's binding: the extent whose number the spec holds
/// for it ([`Bound::Int`]), so a value's shape the kernel computes from its constexprs is stated
/// over the dims they are bound to ([`declared_values`]).
struct BoundSpec {
    spec: KernelSpec,
    ints: Vec<(&'static str, ktir_superdsc::extent::Extent)>,
}

/// Bind constexpr `k`: a signature entry, the spec's number, and an integer's extent.
fn bind(
    signature: &mut HashMap<String, ArgSpec>,
    constexprs: &mut HashMap<String, Val>,
    ints: &mut Vec<(&'static str, ktir_superdsc::extent::Extent)>,
    k: &'static str,
    v: Bound,
) {
    signature.insert(k.to_string(), ArgSpec::Constexpr);
    let v = match v {
        Bound::Int(e) => {
            ints.push((k, e));
            Val::Int(i128::from(e.get()))
        }
        Bound::Float(f) => Val::Float(f),
    };
    constexprs.insert(k.to_string(), v);
}

/// The STORAGE-WINDOW FACTS a pointwise kernel states: the tensor's full column
/// extent (`N_TOTAL` — the descriptor's own shape/strides name the STORAGE, exactly
/// as `KtirFunc::view` reads it from the graph) and the region's column corner
/// (`C_START` — the load/store offsets name the WINDOW, exactly as the builder's
/// `load_region`/`store_region` state it from `region.cols.start`).
///
/// ⛔ READ OFF THE OUTPUT'S TENSOR. The front end's chunking gives every operand of a
/// chunked node the SAME column window (`lower_region` tiles all of a node's regions
/// by the output's block), so any operand would answer the same — but the OUTPUT is
/// the tensor the descriptor's store addresses, and a node whose operands DISAGREE
/// about the window is malformed in a way no kernel can spell: it is refused by name
/// here rather than silently strided wrong. A whole-region node answers
/// `(cols, 0)`, the constants the one-tile form always implied.
///
/// A SYNTHETIC BEYOND THE GRAPH (the tensor-parallel receive window) has no storage in the graph:
/// its storage IS its region, from its first byte — `matmul_window_of`'s law for the LAST_HIDDEN
/// staging — on the OUTPUT exactly as on an input (a reduce-scatter's tree writes its non-final
/// sums into window blocks, spelled as just such tensors). So it joins the node's one storage
/// window only when that region is exactly the window the output states; anything else is the
/// disagreement refused below.
fn window_of<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> Result<(ktir_superdsc::extent::Extent, u32), String> {
    let out = &node.output;
    let storage = ir.tensors.get(out.tensor.index());
    let n_total = storage.map_or(out.region.cols.len(), |s| s.cols.len());
    let (r, c_start) = (out.region.rows.start, out.region.cols.start);
    // The operands must window the SAME slice of the SAME storage — the builder's
    // own law (`load_region` per operand, one chunk per node).
    for tr in &node.inputs {
        let in_total = ir
            .tensors
            .get(tr.tensor.index())
            .map_or(tr.region.cols.len(), |s| s.cols.len());
        if tr.region.rows.start != r || tr.region.cols.start != c_start || in_total != n_total {
            return Err(format!(
                "triton splice: t{}'s operands disagree about the window (output [{r}, \
                 {c_start}] of a {n_total}-wide tensor, input [{}, {}] of a {in_total}-wide one) \
                 — a chunked node windows ALL its regions by the output's block \
                 (`lower_region`), so a disagreement is a malformed node no kernel can spell",
                out.tensor.index(),
                tr.region.rows.start,
                tr.region.cols.start,
            ));
        }
    }
    Ok((
        storage.map_or(declared_extent(out.region.cols.extent()), |s| {
            declared_extent(s.cols)
        }),
        c_start,
    ))
}

/// The matmul's window facts in both axes, storage vs store: rows as the lm-head fold's m=S tail
/// states them (out descriptor at the tensor's `M_TOTAL`, store at row 0); columns as `window_of`
/// (descriptor pitched at `N_TOTAL`, the max of the write width and the tensor's columns; store at
/// `C_START`). A whole-region node answers `(out_rows, a_rows, write_width, 0)`.
///
/// ⛔ THE ROW CORNER MUST BE 0 — the door's `base_addressed` refuses a nonzero row
/// corner on both the activation and the output, and no matmul kernel in this family
/// spells one. The fold's m=S tail is the `[S, vocab]` prefix of the `[mq, vocab]` logits storage, so
/// it passes; any other row-windowed matmul is a shape to spell with a kernel, not to
/// silently mis-address.
/// ⛔ THE COLUMN CORNER MUST BE WHOLE STICKS — the door's `rcol` law; stated here
/// so the splice (the emulator's producer) refuses what the door (the card's)
/// refuses, and the two paths cannot diverge.
/// ⭐ THE WIDTH A DENSE MATMUL'S PROGRAM STATES FOR ITS OUTPUT — the width its READERS address.
///
/// The door's device width (`DeviceWidth::for_matmul`) may pad the output's stick count to fill
/// the util floor, and the layout reserves the padded width. The program's output view must name
/// what its readers read, because the program's views are row-major (the emulator runs them as
/// stated): a reader that states the LOGICAL width over a buffer written at the padded one reads
/// every row past the first at the wrong stride. So:
/// - when EVERY reader is a family whose kernel states the logical width — the census
///   [`reader_states_logical_width`] names them, ONE list consumed here — the output is the
///   logical width, stick-rounded;
/// - otherwise the padded width stands: a pad-aware reader (the ScalarMul family, whose window IS
///   `DeviceWidth::for_pointwise` — the logits scale over the padded lm head) or one this law does
///   not name (the sampler's widened row) reads the storage the door pads.
///
/// The card is unchanged either way: the door re-derives its padded write from the stated width
/// (`for_matmul` is idempotent at a padded width and pads the logical one alike), and a card
/// activation is stick-major, so the leading sticks of a padded write are the logical tensor's
/// bytes. MEASURED (the emulator gates): smollm2's one-rank prefill k/v (`[31, 192]`, 3 sticks)
/// and granite's two-rank prefill k/v (`[31, 256]`, 4 sticks) were written at 512 and read at
/// their logical widths — row 0 right, every later row at the wrong stride.
///
/// A family missing from the census pads its producer: gemma-4's global kv projection (256 wide,
/// read by `RmsNorm` and `RmsNormUnit`) was padded to the 512 util floor while its readers read
/// 256, so every row past 0 read pad zeros.
///
/// The reader-width census: the consumer families that read a producer matmul's output at its
/// logical width, so the producer must not take the occupancy pad ([`matmul_out_width`] reads this
/// list). Each family named states its width from its own region in its own constexpr arm; families
/// not named state a padded width themselves (`ScalarMul`) or read their own mint (the sampler's
/// widened row).
fn reader_states_logical_width<F: scratchy_subtile::subtile_ir::RopeForm>(op: &SubOp<F>) -> bool {
    matches!(
        op,
        SubOp::RopeRotate { .. }
            | SubOp::RopeAppend { .. }
            | SubOp::AttnDecode { .. }
            | SubOp::RmsNorm { .. }
            | SubOp::RmsNormUnit { .. }
            | SubOp::Elementwise(_)
            | SubOp::SiluMul
            | SubOp::ScalarWeightMul
            | SubOp::Reshape { .. }
            | SubOp::KvQuantize { .. }
            | SubOp::TanhSoftCap { .. }
            | SubOp::AllReduce
            | SubOp::AllGather { .. }
            | SubOp::ReduceScatter { .. }
    )
}

fn matmul_out_width<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &scratchy_subtile::subtile_ir::SubtileIR<F>,
    m: u32,
    n: u32,
    k: u32,
) -> u32 {
    let out = node.output.tensor;
    let mut readers = ir
        .nodes
        .iter()
        .filter(|r| r.inputs.iter().any(|i| i.tensor == out))
        .peekable();
    let logical_readers =
        readers.peek().is_some() && readers.all(|r| reader_states_logical_width(&r.op));
    if logical_readers {
        n.next_multiple_of(ktir_superdsc::work::FP16_ELEMS_PER_STICK)
    } else {
        ktir_superdsc::work::DeviceWidth::for_matmul(m, n, k, false).get()
    }
}

fn matmul_window_of<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
    write_width: u32,
) -> Result<
    (
        ktir_superdsc::extent::Extent,
        u32,
        ktir_superdsc::extent::Extent,
        u32,
    ),
    String,
> {
    let out = &node.output;
    let a = &node.inputs[0];
    let a_total = ir.tensors.get(a.tensor.index()).map(|s| s.rows.len());
    if out.region.rows.start != 0 || a.region.rows.start != 0 {
        return Err(format!(
            "triton splice: matmul t{} has a nonzero ROW corner (output row {}, activation \
             row {}) — the door's `base_addressed` refuses a nonzero row corner on a matmul \
             operand, and the kernels state row 0; the prefill lm-head fold is the row-0 \
             window form",
            out.tensor.index(),
            out.region.rows.start,
            a.region.rows.start,
        ));
    }
    if let Some(a_rows) = a_total
        && a.region.rows.len() != a_rows
    {
        return Err(format!(
            "triton splice: matmul t{}: the activation region is [1, {}] of a [{}, {}] tensor — \
             only the lm-head fold's LAST_HIDDEN synthetic (beyond the graph) windows a matmul's \
             activation; a graph activation must be read whole",
            out.tensor.index(),
            a.region.cols.len(),
            a_rows,
            ir.tensors[a.tensor.index()].cols.len(),
        ));
    }
    // The column window: the kernel writes `write_width` columns (dense: `n_dev`, pad included;
    // fp8: logical `n`), so the descriptor is pitched at the larger of that and the tensor's own
    // columns, or every row past 0 lands on the wrong bytes (the lm-head's `[32, 512]` region of a
    // `[32, 4096]` PAD_V tensor). The tensor's own columns keep the dim they are the value of; a
    // wider write is the target's number.
    let out_cols = ir.tensors[out.tensor.index()].cols;
    let n_total = if write_width <= out_cols.len() {
        declared_extent(out_cols)
    } else {
        ktir_superdsc::extent::Extent::lit(write_width)
    };
    let c_start = out.region.cols.start;
    if !c_start.is_multiple_of(ktir_superdsc::work::FP16_ELEMS_PER_STICK) {
        return Err(format!(
            "triton splice: matmul t{} has a column corner {c_start} that is not whole \
             sticks — the door's `rcol` law (a sub-stick column corner has no card address) \
             refuses it there; the splice states the same law so the emulator and the card \
             cannot diverge",
            out.tensor.index(),
        ));
    }
    Ok((
        declared_extent(ir.tensors[out.tensor.index()].rows),
        a_total.unwrap_or(a.region.rows.len()),
        n_total,
        c_start,
    ))
}

/// THE ROW-BLOCK CONSTANTS the pointwise kernels take — the builder's own blocking
/// law, stated from the node's own region: `BLOCK_M` is the SHARED `rows_per_block`
/// (`EW_LX_ELEMS / live / cols` — one function both paths read, so the builder's
/// programs and the spliced ones cannot disagree about a block height and emit
/// windows that overlap or leave a gap), `N_BLOCKS` full blocks follow, and `TAIL_H`
/// is the shorter last tile when the region does not divide evenly (the builder's
/// `h = blk.min(rows - off)`).
///
/// A region that FITS the budget answers `(rows, 1, 0)` — ONE whole-region tile, the
/// constants the one-tile form always implied, so nothing changes for decode (m=1)
/// or any prefill rung inside the LX.
///
/// ⛔ THE `live` COUNT IS THE FAMILY'S OWN — `EW_SILU_LIVE_TILES` /
/// `EW_BINARY_LIVE_TILES` / `SILU_MUL_LIVE_TILES` / 3 for scalarmul — read by the
/// CALLER, because it is the same fact the builder's own `by_row` condition reads and
/// a wrong count here would block at a different height than the builder and diverge
/// the door's windows.
fn blocks_of(rows: u32, cols: u32, live: u32) -> (u32, u32, u32) {
    let (blk, n_blocks, tail) = blocks_at(ktir_superdsc::extent::Extent::lit(rows), cols, live);
    (blk.get(), n_blocks, tail)
}

/// [`blocks_of`] over the rows' extent: a region that fits is one tile of its own rows, a
/// blocked one's block height the target's literal.
fn blocks_at(
    rows: ktir_superdsc::extent::Extent,
    cols: u32,
    live: u32,
) -> (ktir_superdsc::extent::Extent, u32, u32) {
    let blk = ktir_superdsc::superdsc_opspec::rows_per_block(cols, live);
    if blk >= rows.get() {
        // The region FITS: one whole-region tile, the constants the one-tile form
        // always stated (and the builder's un-blocked arm still states).
        return (rows, 1, 0);
    }
    let n_blocks = rows.get() / blk;
    let tail = rows.get() % blk;
    (ktir_superdsc::extent::Extent::lit(blk), n_blocks, tail)
}

/// The launch grid. The builder's programs are `(gx, gy) = (1, 1)` for every pointwise
/// kind; the kernel is compiled at the same grid the case table states (`vec![1]`).
fn grid<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    _ir: &SubtileIR<F>,
) -> Result<Vec<i64>, String> {
    match &node.op {
        SubOp::RmsNorm { .. } => Ok(vec![1]),
        SubOp::SiluMul => Ok(vec![1]),
        SubOp::MatmulTile { .. } => Ok(vec![1]),
        SubOp::Elementwise(_) => Ok(vec![1]),
        SubOp::ScalarMul { .. } => Ok(vec![1]),
        // ONE WORK ITEM: the position loop is a constant-trip `tl.range` inside the
        // kernel, unrolled by the ladder (`to_ktir::unroll_constant_trip_loops`), so the
        // spliced program is straight-line like the builder's — no grid axis at all.
        SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. } => Ok(vec![1]),
        // The same one-work-item law: the row blocks are in-kernel tiles. The MoE
        // sub-ops have no grid row any more — the registry refuses them before the
        // splice (the MoE lowers only from `kernels/moe.py` through KTIR).
        SubOp::TanhSoftCap { .. }
        | SubOp::RmsNormUnit { .. }
        | SubOp::ScalarWeightMul
        | SubOp::Reshape { .. }
        | SubOp::KvQuantize { .. } => Ok(vec![1]),
        // ⭐ ONE PROGRAM PER REQUEST ROW: the sampler's grid is the rung's
        // own row count — 1 on the solo rung, the batched rung's baked width
        // on every batch rung. Every per-row operand is a `[B, ·]` descriptor
        // this program's own row indexes (`[pid, 0]`).
        SubOp::Sample { rows, .. } => Ok(vec![i64::from(*rows)]),
        // ⛔ NO `_` ARM. A spliced kind is a row above, and a row without a grid here is
        // an unreachable — the same discipline the arity match holds.
        _ => Err("triton splice: no grid for this op kind — the row is incomplete".to_string()),
    }
}

/// THE FULL LADDER for one kernel: parse → TTIR → `make_ttir` → `from_ttir` → `make_ktir`
/// → `to_ktir` — the exact sequence `bake_py.rs` drives, stated once.
///
/// ⭐⭐⭐ MEMOIZED BY SPEC — THE EXPANSION-COST LAW. A bake asks for the SAME (kernel,
/// spec, grid) many times over: the prefill ladder's 21 rungs × 40 layers state one
/// program per (kind, shape) cell, and the shape repeats across every layer of a rung —
/// MEASURED before this cache, the 2b card bake spent ~100 minutes in the models build
/// script, ~17 s per attention program alone (~26 programs in the golden's 442 s run),
/// where main's direct-emission builder paid none of it. The compile is a pure function
/// of (source, spec, grid) — the ladder is deterministic — so the second and later
/// callers SHARE the first result (one `Arc`, no per-caller deep copy of the module
/// tree: MEASURED on the tp/8 fp8 bake, 2026-11-11, the clone-on-hit was the memo's own
/// second cost). No consumer mutates the module — `mint` and the attention doors only
/// READ it (`node_for` takes `&Module`), and everything a node re-states (name,
/// bindings, mask, `node_out_tid`) is a field of the MINTED NODE, not of the module.
///
/// ⭐ THE KEY RIDES ALONG, INSIDE THE VALUE ([`CompiledKernel`]): the memo's own mint
/// pairs the module with the key that produced it, and the mint hands the pair to
/// `triton_ktir_superdsc::node_for_compiled`, so the KTIR handoff lowers each kernel
/// ONCE, not once per node that splices it (the same layers-times-rungs law that
/// motivated this memo).
fn compile_kernel(
    src: &'static str,
    spec: &KernelSpec,
    grid: &[i64],
) -> Result<CompiledKernel, String> {
    /// The module memo: one compile per key, and the ONLY mint of the paired
    /// [`CompiledKernel`] the doors take, keyed by [`memo_key`]'s [`CompileKey`].
    static CACHE: triton_ktir_superdsc::ModuleMemo<CompileKey> =
        triton_ktir_superdsc::ModuleMemo::new();
    CACHE.compile_under(memo_key(src, spec, grid), || {
        compile_kernel_uncached(src, spec, grid)
    })
}

/// ⭐ A PROCESS-WIDE MEMO, SHARED BY EVERY THREAD OF THE EMIT — one compile per key, ever.
///
/// It was `thread_local!`, which made a second thread compile what the first already had, so the
/// emit could not lower nodes in parallel without paying each kernel once per thread. Each key owns a
/// `OnceLock`: the first caller computes, a concurrent caller for the SAME key waits on that one
/// computation, and callers for different keys never wait on each other (the map is read under a
/// shared lock to find a cell, and written under an exclusive one only to insert one). A failure is
/// memoized like a success — the compile is a pure function of the key, so a retry could only say
/// the same thing.
struct Memo<T> {
    cells: std::sync::RwLock<std::collections::BTreeMap<String, MemoCell<T>>>,
}

/// One key's result: computed at most once, by whichever caller gets there first. The value is
/// behind an `Arc` — every caller is handed the SAME result, never a deep copy of it (the module
/// tree is megabytes at bake scale; cloning it per caller was the memo's own second cost, measured
/// on the tp/8 fp8 bake, 2026-11-11).
type MemoCell<T> = std::sync::Arc<std::sync::OnceLock<Result<std::sync::Arc<T>, String>>>;

impl<T> Memo<T> {
    const fn new() -> Memo<T> {
        Memo {
            cells: std::sync::RwLock::new(std::collections::BTreeMap::new()),
        }
    }

    /// `f()` once per `key`, the same `Arc` handed to every caller. A `None` key (a spec
    /// [`memo_key`] cannot spell injectively) is never memoized: it computes every time, and the
    /// fresh result is still wrapped so the caller's type is one shape.
    fn get_or_compute(
        &self,
        key: Option<&str>,
        f: impl FnOnce() -> Result<T, String>,
    ) -> Result<std::sync::Arc<T>, String> {
        let Some(key) = key else {
            return f().map(std::sync::Arc::new);
        };
        let held = self
            .cells
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned();
        let cell = held.unwrap_or_else(|| {
            let mut cells = self.cells.write().unwrap_or_else(|p| p.into_inner());
            std::sync::Arc::clone(cells.entry(key.to_string()).or_default())
        });
        match cell.get_or_init(|| f().map(std::sync::Arc::new)) {
            Ok(value) => Ok(std::sync::Arc::clone(value)),
            Err(e) => Err(e.clone()),
        }
    }
}

/// ⭐ THE KEY OF ONE (source, spec, grid) COMPILE — every field the compile reads, as a type.
///
/// ⛔ THE SOURCE TEXT IS PART OF THE KEY, not the file path: a same-named file of another text
/// must never be served the first text's module. The text is held by the static it is
/// ([`KernelSource`]), never copied.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct CompileKey {
    file: String,
    kernel: String,
    /// Each parameter and how it is passed, by name.
    params: Vec<(String, ParamKey)>,
    /// Each constexpr's value, by name.
    constexprs: Vec<(String, ConstKey)>,
    grid: Box<[i64]>,
    /// Last: compared only once every other field is equal.
    src: KernelSource,
}

/// How a parameter is passed, as a [`CompileKey`] holds it.
///
/// ⛔ THE FULL TYPE, NOT JUST THE DISCRIMINANT: a `*fp16` and a `*fp8` parameter of one kernel
/// name are different programs, and keying on the pointer alone would serve one for the other.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ParamKey {
    Constexpr,
    Ptr(DtypeKey),
    Scalar(DtypeKey),
    Scaled(triton_frontend::ttir::GroupScaled),
}

/// A signature's dtype (what [`triton_frontend::codegen::parse_dtype`] spells), as a
/// [`CompileKey`] holds it.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum DtypeKey {
    Int(u32, triton_frontend::ttir::Signedness),
    Float(triton_frontend::ttir::FloatKind),
}

impl DtypeKey {
    /// `t`'s key, `None` for a type no signature spells.
    fn of(t: &triton_frontend::ttir::Type) -> Option<Self> {
        match *t {
            triton_frontend::ttir::Type::Int(bits, sign) => Some(DtypeKey::Int(bits, sign)),
            triton_frontend::ttir::Type::Float(kind) => Some(DtypeKey::Float(kind)),
            _ => None,
        }
    }
}

/// A constexpr's value, as a [`CompileKey`] holds it. An extent is its number, as every reading
/// of it but a shape's is. A float is its BITS: -0.0 and 0.0 compile identically but
/// `f64::to_bits` distinguishes them, and distinguishing is the safe direction for a cache key.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ConstKey {
    Int(i128),
    Float(u64),
    Bool(bool),
    Str(String),
    None,
}

/// A kernel's source text, borrowed from the static that holds it. Two are one text when they
/// are one static, or when their texts are equal.
#[derive(Clone, Copy)]
struct KernelSource(&'static str);

impl PartialEq for KernelSource {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for KernelSource {}

impl PartialOrd for KernelSource {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KernelSource {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if std::ptr::eq(self.0, other.0) {
            std::cmp::Ordering::Equal
        } else {
            self.0.cmp(other.0)
        }
    }
}

/// THE KEY of one (source, spec, grid) compile — `None` for a spec this key cannot hold, which
/// sits it out of every memo keyed on it.
fn memo_key(src: &'static str, spec: &KernelSpec, grid: &[i64]) -> Option<CompileKey> {
    // ⛔ A VARIANT THE KEY CANNOT HOLD SITS THE WHOLE SPEC OUT of the memo: a parameter of a
    // type no signature spells, and a constexpr `Dtype`/`Seq`/`Ir`/`Desc`/`Slice`, carry
    // payloads this key does not hold, so two specs differing only inside one would share a key
    // and the second would be served the first's module. No row binds them today; a row that
    // ever does pays a full compile per call (correct, just unmemoized) rather than risking a
    // wrong hit.
    let mut params: Vec<(String, ParamKey)> = Vec::with_capacity(spec.signature.len());
    for (name, arg) in &spec.signature {
        let kind = match arg {
            ArgSpec::Constexpr => ParamKey::Constexpr,
            ArgSpec::Ptr(t) => ParamKey::Ptr(DtypeKey::of(t)?),
            ArgSpec::Scalar(t) => ParamKey::Scalar(DtypeKey::of(t)?),
            ArgSpec::Scaled(s) => ParamKey::Scaled(*s),
        };
        params.push((name.clone(), kind));
    }
    params.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut constexprs: Vec<(String, ConstKey)> = Vec::with_capacity(spec.constexprs.len());
    for (name, v) in &spec.constexprs {
        let v = match v {
            Val::Int(i) => ConstKey::Int(*i),
            Val::Ext(e) => ConstKey::Int(i128::from(e.get())),
            Val::Float(f) => ConstKey::Float(f.to_bits()),
            Val::Bool(b) => ConstKey::Bool(*b),
            Val::Str(s) => ConstKey::Str(s.clone()),
            Val::None => ConstKey::None,
            Val::Dtype(_)
            | Val::Seq(_)
            | Val::Ir(_)
            | Val::Desc { .. }
            | Val::Scaled { .. }
            | Val::ScaledDesc { .. }
            | Val::Slice => {
                return None;
            }
        };
        constexprs.push((name.clone(), v));
    }
    // Every constexpr, canonically ordered: a HashMap's iteration order never reaches the key.
    constexprs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Some(CompileKey {
        file: spec.file.clone(),
        kernel: spec.kernel.clone(),
        params,
        constexprs,
        grid: grid.into(),
        src: KernelSource(src),
    })
}

/// The compile itself, unstated above so the memo's key construction cannot interleave
/// with the ladder's phases.
fn compile_kernel_uncached(
    src: &str,
    spec: &KernelSpec,
    grid: &[i64],
) -> Result<triton_ktir::ir::Module, String> {
    let mut tt = triton_frontend::codegen::compile(src, spec, Target::spyre())
        .map_err(|e| format!("triton splice: {}: {e}", spec.file))?;
    triton_frontend::opt::make_ttir(&mut tt)
        .map_err(|e| format!("triton splice: make_ttir: {e}"))?;
    let mut m = triton_ktir::from_ttir::convert(&tt)
        .map_err(|e| format!("triton splice: from_ttir: {e}"))?;
    triton_ktir::make_ktir(&mut m, grid).map_err(|e| format!("triton splice: make_ktir: {e}"))?;
    triton_ktir::passes::to_ktir::run(&mut m, grid)
        .map_err(|e| format!("triton splice: to_ktir: {e}"))?;
    Ok(m)
}

/// ⛔ THE DEFAULT BINDING LAW — the node's operand prefix, the output LAST. Rope binds
/// three (a `RopeAppend`'s V and KV-cache destinations flow through GRAPH edges, so the
/// kernel consumes x, cos, sin only).
fn default_bindings<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
) -> Vec<BufferId> {
    let t =
        |tr: &scratchy_subtile::subtile_ir::TensorRegion| BufferId::new(tr.tensor.index() as u32);
    let n_bound = match &node.op {
        SubOp::RopeRotate { .. } | SubOp::RopeAppend { .. } => 3,
        _ => node.inputs.len(),
    };
    let mut bindings: Vec<BufferId> = node.inputs.iter().take(n_bound).map(&t).collect();
    bindings.push(t(&node.output));
    bindings
}

/// ⭐ THE PYTHON PARSE, MEMOIZED BY SOURCE TEXT — the parse (a `Lexer`/`Parser` walk over
/// the WHOLE `.py` source) is a pure function of the source alone, and the placement
/// census calls [`operand_dfs`] once per NODE per rung per world
/// (`compute_bundle_layout`'s width walk), so the same kernel source was re-parsed
/// thousands of times in one expansion (MEASURED on the tp/8 fp8 bake, 2026-11-11: the
/// build script spent ~666% CPU / 40+ CPU-min / 17-25 GB RSS, with the parser at the
/// top of the profile). The key is the source text itself — the same law
/// [`memo_key`]'s source clause states — and the memo hands every caller the SAME
/// `Arc<PyModule>`, never a copy. The error is the parse's own display, memoized with
/// the success (the parse is pure, so a retry could only say the same thing); the
/// caller frames it with its own file name.
fn parse_py(src: &str) -> Result<std::sync::Arc<triton_frontend::py::ast::PyModule>, String> {
    static CACHE: Memo<triton_frontend::py::ast::PyModule> = Memo::new();
    CACHE.get_or_compute(Some(src), || {
        triton_frontend::py::parser::parse(src).map_err(|e| e.to_string())
    })
}

/// ⭐⭐⭐ THE OPERAND FORMATS A SPLICED KERNEL STATES — every buffer parameter's
/// element format, as `(tensor id, format)` pairs in the node's OPERAND ORDER
/// ([`default_bindings`]' law: the node's inputs, the output LAST). This is the
/// PLACEMENT PASS's width authority: a tensor whose consumer is a spliced
/// kernel is sized at the format that kernel's signature states for it, never
/// at a per-op width census — a `[1, 64]` f32 table or an i32 idx stick states
/// its own element width in the kernel that reads it, and a placement sized at
/// the fp16 default would under-reserve by half and the footprint guard would
/// refuse the CORRECT descriptor.
///
/// The ORDER comes from the kernel's own declared parameter list — the
/// signature map is keyed by NAME and unordered — and each entry is the
/// SIGNATURE's stated pointer dtype, the same statement the compile itself
/// reads. `Ok(None)` for a kind that is not a `lower_one` kernel: a `Refused`
/// row's formats are another producer's statement, and attention — a Spliced
/// row that lowers through `lower_attn`'s door-order bindings — states its
/// widths at the door (the per-parameter view dtype), not here.
///
/// The device-format mapping is the door's own law: a stated dtype with no
/// device format is refused BY NAME, because sizing it at some other format's
/// bytes would turn the footprint guard into a rubber stamp for exactly the
/// access it exists to catch. ⚠ AN `Err` HERE IS THE SEAT'S OWN REFUSAL — the
/// same `kernel_spec` the compile runs — so a caller that does not itself
/// compile the node (the placement pass's width census) treats it as "no
/// formats from this seat" and leaves the refusal to the lowering, which
/// raises it loudly on every node it actually mints; a caller that does
/// compile should propagate it unchanged.
pub fn operand_dfs<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> Result<Option<Vec<(u32, Df)>>, String> {
    // Attention is a Spliced ROW but not a `lower_one` kernel (its door-order
    // bindings and mask slot are `lower_attn`'s); its widths are the door's
    // statement. This names the ROUTING, not a format.
    if matches!(node.op, SubOp::AttnDecode { .. }) {
        return Ok(None);
    }
    // ⭐ THE CHAINED HEAD'S PAIR — HAND-MINTED KTIR, NOT SPLICED, but its
    // operand formats are still THIS census's to state, because the placement
    // widths read no other seat: the door's own u32-stick law (a staged
    // table's gathered destination is exactly one `[1, 32]` SENUINT32 stick,
    // and the pick's `[1, 64]` i32 lanes are the same bytes at the argmax's
    // own SenUint32 statement) sizes those tensors at FOUR bytes an element.
    // Left to the fp16 default the placement under-reserves by half and the
    // footprint guard refuses the CORRECT descriptor — the exact defect this
    // census exists to prevent. The formats are the DOOR's law
    // (`lk::embed_row_gather`'s idx-stick class check, `lk::chain_stage`'s
    // destination class check), stated here because the emitter that mints
    // the programs has no kernel signature to read them from.
    if matches!(
        node.op,
        SubOp::EmbedRowGather { .. } | SubOp::ChainStage { .. }
    ) {
        let bindings = default_bindings(node);
        let dfs = match &node.op {
            // `[s_stick, l_stick, weight, out]`: the two index sticks are
            // SENUINT32; the weight and the `[1, hidden]` row are fp16. ⭐ The
            // list is the COMPLETE operand census in `default_bindings` order,
            // the output LAST — the ktir consumers (`node_output_on_f16_stick`,
            // `result_dtype_of_ir`) read it as the node's full parameter list
            // and refuse a node whose own output is absent (the check-8
            // pre-scan catch: the u32-only partial list panicked the reference
            // legs' stick walk at the gather). The Fp16 entries are inert for
            // the placement census by its own skip law (`df != Df::Fp16`), so
            // completion changes no sizing.
            SubOp::EmbedRowGather { .. } if bindings.len() == 4 => vec![
                (bindings[0].get(), Df::SenUint32),
                (bindings[1].get(), Df::SenUint32),
                (bindings[2].get(), Df::Fp16),
                (bindings[3].get(), Df::Fp16),
            ],
            // `[pick, s_stick, l_stick, s_tab, l_tab, out]`: every operand is
            // a u32 stick or a u32 table — all SENUINT32.
            SubOp::ChainStage { .. } if bindings.len() == 6 => {
                bindings.iter().map(|b| (b.get(), Df::SenUint32)).collect()
            }
            // A chain node off the mint's arity — the operand-order contract
            // this function's own zip law states below.
            _ => {
                return Err(format!(
                    "triton splice: a chained-head node states {} operand(s) — the mint's \
                     shape is exactly four for the gather and six for the stage (see \
                     `mint_embed_chain`)",
                    bindings.len()
                ));
            }
        };
        return Ok(Some(dfs));
    }
    let row = row(&node.op);
    let TritonKernelRow::Spliced {
        src, file, entry, ..
    } = &row
    else {
        return Ok(None);
    };
    let spec = kernel_spec(node, ir, file, entry)?.spec;
    let module = parse_py(src).map_err(|e| format!("triton splice: {file}: {e}"))?;
    let f = module
        .function(entry)
        .ok_or_else(|| format!("triton splice: {file} declares no function {entry}"))?;
    use triton_frontend::codegen::{ArgKind, kernel_args};
    use triton_frontend::ttir::{Laid, Type, lay_out};
    let args = kernel_args(&f.params, &spec.signature, entry)
        .map_err(|e| format!("triton splice: {file}: {e}"))?;
    let mut laid = Vec::with_capacity(args.len());
    for a in &args {
        let name = &a.param.name;
        laid.push(match a.kind {
            // A runtime scalar is still an operand (`scalarwmul.py`'s `w`): a `[1]`-element staged
            // buffer, carried at its stated dtype.
            ArgKind::Ptr(t) | ArgKind::Scalar(t) => Laid::One(df_of_stated_type(name, t)?),
            ArgKind::Scaled(s) => Laid::Scaled {
                codes: df_of_stated_type(name, &Type::Float(s.codes))?,
                scales: df_of_stated_type(name, &Type::Float(s.value))?,
            },
        });
    }
    let dfs = lay_out(laid);
    let bindings = default_bindings(node);
    if bindings.len() != dfs.len() {
        return Err(format!(
            "triton splice: {file}'s {entry} states {} buffer parameter(s) for {} operand(s) — \
             the registry's operand-order contract is violated",
            dfs.len(),
            bindings.len()
        ));
    }
    Ok(Some(
        bindings
            .into_iter()
            .zip(dfs)
            .map(|(b, df)| (b.get(), df))
            .collect(),
    ))
}

/// ⭐ THE DOOR'S FLOAT MAPPING — a stated Triton float → its device format, or `None` for a float
/// the device has no format for. ONE table, read both ways: [`df_of_stated_type`] maps a kernel's
/// stated dtype to its format, and [`stated_float`] finds the float a selected format is stated as.
const fn float_df(k: FloatKind) -> Option<Df> {
    match k {
        FloatKind::F16 => Some(Df::Fp16),
        FloatKind::BF16 => Some(Df::Bf16),
        FloatKind::F32 => Some(Df::Fp32),
        FloatKind::F8E4M3FN => Some(Df::Fp8),
        FloatKind::F64 | FloatKind::F8E5M2 => None,
    }
}

/// The Triton float a device format is stated as — the one [`float_df`] maps to it. A format no
/// float maps to fails the const evaluation that asks.
const fn stated_float(df: Df) -> FloatKind {
    const KINDS: [FloatKind; 6] = [
        FloatKind::F16,
        FloatKind::BF16,
        FloatKind::F32,
        FloatKind::F64,
        FloatKind::F8E4M3FN,
        FloatKind::F8E5M2,
    ];
    let mut i = 0;
    while i < KINDS.len() {
        if let Some(d) = float_df(KINDS[i])
            && d as u8 == df as u8
        {
            return KINDS[i];
        }
        i += 1;
    }
    panic!("no Triton float type is stated as this device format");
}

/// The Triton float a stated number is — `None` for one no Triton float type is. ONE table with
/// [`float_df`]: a storage's stated code element ([`scratchy_subtile::lower::facts::Number`])
/// reaches the kernel's dtype through it.
const fn stated_number(n: scratchy_subtile::lower::facts::Number) -> Option<FloatKind> {
    match n {
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 5,
            man: 10,
        } => Some(FloatKind::F16),
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 8,
            man: 7,
        } => Some(FloatKind::BF16),
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 8,
            man: 23,
        } => Some(FloatKind::F32),
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 11,
            man: 52,
        } => Some(FloatKind::F64),
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 4,
            man: 3,
        } => Some(FloatKind::F8E4M3FN),
        scratchy_subtile::lower::facts::Number::Float {
            signed: true,
            exp: 5,
            man: 2,
        } => Some(FloatKind::F8E5M2),
        _ => None,
    }
}

/// One stated pointer dtype → its device format — the door's own mapping law ([`float_df`] for a
/// float, i32→SenUint32): a dtype with no device format is refused BY NAME.
fn df_of_stated_type(param: &str, t: &triton_frontend::ttir::Type) -> Result<Df, String> {
    use triton_frontend::ttir::Type;
    let df = match t {
        Type::Float(k) => float_df(*k),
        Type::Int(32, _) => Some(Df::SenUint32),
        _ => None,
    };
    df.ok_or_else(|| {
        format!(
            "triton splice: parameter `{param}` states element type {t:?}, which has no \
             device format — the placement would be sized at some other format's bytes and \
             the footprint guard would then compare an access against a fiction. Give the \
             buffer a dtype the device has (f16, bf16, f32, f8E4M3FN, i32)."
        )
    })
}

/// Mint the [`KtirNode`]: the adapter's `node_for` compilation, then RE-STATE the fields
/// the tape owns — the name (the builder's naming law), the bindings (resolved by
/// [`default_bindings`]: the tape's tensor indices, the output LAST), `mask` (none for
/// rmsnorm), and `node_out_tid` (None — the program writes its own node's output).
///
/// ⛔ THE RE-STATE IS THE WHOLE POINT. `node_for` mints positional `BufferId`s
/// (`0, 1, 2`); the tape's rmsnorm node reads `t37`/`t41` and writes `t42`. The
/// bindings are ours to state, exactly as `KtirFunc::finish_shaped` states them, because
/// only the splice knows which graph tensor each kernel parameter addresses.
fn mint<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    compiled: &CompiledKernel,
    program: &Program,
    bindings: Vec<BufferId>,
) -> Result<KtirNode, String> {
    // The adapter's mint: `to_ktir_emit::lower` over the module, positional buffer ids —
    // KEYED by the compile's own memo key (riding inside the `CompiledKernel` the memo
    // minted), so a kernel spliced once per layer per rung lowers its handoff ONCE, not
    // once per node.
    let positional = triton_ktir_superdsc::node_for_compiled(compiled, *program)
        .map_err(|e| format!("triton splice: node_for: {e}"))?;
    // ⭐ THE NAME IS THE BUILDER'S LAW, so the op_name and the emulator's function key
    // follow the same law the builder path established — what the golden pins.
    let name = Arena::global().str(format!(
        "{}_s{}",
        program_stem(node, program),
        node.id.index()
    ));
    let KtirNode { func, program, .. } = positional;
    if func.arguments.len() != bindings.len() {
        return Err(format!(
            "triton splice: {} compiled to {} parameters but the node states {} bindings — \
             the row's operand-order contract is violated",
            func.name,
            func.arguments.len(),
            bindings.len()
        ));
    }
    Ok(KtirNode {
        func: ktir_core::ir::IRFunction { name, ..func },
        program,
        bindings,
        mask: None,
        node_out_tid: None,
        answer_rows: None,
        values: None,
        minted: Default::default(),
        lx_plan: Default::default(),
    })
}

/// `e` as the door's extent: a literal as itself, a graph dim named by its row of the graph's
/// `Dims` — the producer's numbering, which the bake renumbers by its model's dims table.
fn declared_extent(e: Extent) -> ktir_superdsc::extent::Extent {
    match e.dim().row() {
        Some(row) => ktir_superdsc::extent::Extent::named(e.len(), row),
        None => ktir_superdsc::extent::Extent::lit(e.len()),
    }
}

/// The program stem the builder's naming law uses for this node (`rmsnorm_s{id}`,
/// `add_s{id}`, …). ⛔ READ OFF THE NODE, NOT THE ROW: the elementwise rows carry the
/// CONSUMER's kind (`Elementwise::Add`), and the builder's name comes from the
/// PRODUCER's `EwKind` (`ew_kind_stem` — BiasAdd is named `add`, not `biasadd`). One
/// row may therefore mint several stems; the node states which.
fn program_stem<F: scratchy_subtile::subtile_ir::RopeForm>(
    node: &SubtileNode<F>,
    program: &Program,
) -> &'static str {
    if let SubOp::Elementwise(kind) = &node.op {
        return match kind {
            EwKind::Add | EwKind::BiasAdd => "add",
            EwKind::Mul => "mul",
            EwKind::Sub => "sub",
            EwKind::Silu => "silu",
            EwKind::Gelu => "gelu",
            // ⛔ NO `_` ARM. A spliced elementwise kind has a row above; reaching here
            // with a kind that has none is an unreachable — the same discipline the
            // arity match holds.
            other => unreachable!("elementwise kind {other:?} has no program stem"),
        };
    }
    // ⭐ THE 2a KINDS THAT SHARE ANOTHER FAMILY'S PROGRAM but keep their OWN builder
    // names — read off the NODE, like the elementwise stems above, because the
    // program match below would answer the shared family's name.
    match program {
        Program::RmsNorm => "rmsnorm",
        Program::SiluMul => "silumul",
        Program::Matmul => "matmul",
        Program::Rope => "rope",
        Program::ScalarMul => "scalarmul",
        // ⭐ THE SANDWICH'S OWN STEM — `rmsnorm_s{norm.id}`, the fused per-head norm named
        // by the norm it is.
        Program::WindowedRmsNorm { .. } => "rmsnorm",
        Program::RmsNormUnit => "rmsnormunit",
        Program::TanhSoftCap => "tanhsoftcap",
        Program::ScalarWeightMul => "scalarwmul",
        Program::Reshape => "reshape",
        Program::BlockCopy => "blockcopy",
        // ⭐ THE SAMPLER'S OWN STEM — #813's argmax law: a spliced whole-function kernel
        // keeps its own name (`argmax_s{id}`), never the generic `triton`, so a bake log
        // names the draw's descriptors for what they are.
        Program::Sample => "sample",
        _ => "triton",
    }
}

#[cfg(test)]
mod production_ktir_dump {
    //! ⭐ THE LEGALIZE-TYPES BYTE-IDENTITY PROOF DRIVER (auditor order, 2026-10-26):
    //! `LegalizeTypes` runs on EVERY kernel the ladder compiles, so a change that widens
    //! what stays f32 could move bytes in kernels that work today. This test dumps the
    //! post-`to_ktir` module text — `triton_ktir::text::print::print`, the deterministic
    //! module printer — for EVERY production kernel in `backends/spyre/kernels/`
    //! except `sample_fwd.py` (the sampler this proof guards), each at one representative
    //! admitted geometry, into `<workspace>/target/spyre-ktir-dump/`.
    //!
    //! The proof is the EXTERNAL DIFF, not this test: run once with the tree's
    //! `legalize_types.rs`, once with the pre-change file swapped in, and diff the two dump
    //! directories — byte-identical per kernel is the bar, and any nonzero diff names the
    //! kernel it stopped on. That is why the test is `#[ignore]`d: it produces evidence,
    //! asserts nothing about the numbers, and would be dead weight in every ordinary test
    //! run. Run it explicitly with
    //! `cargo test -p scratchy-triton-splice --lib production_ktir_dump -- --ignored`.
    //!
    //! Every spec below mirrors the `kernel_spec` arm (or `lower_attn` / `lower_kv_write` /
    //! `lower_sandwich_node` / `lower_prefill_lm_head_fold` / the MoE numeric tests'
    //! golden geometry) that the production bake states for that kernel — cited per entry
    //! — at a whole-region decode-shaped geometry so every blocking law answers the
    //! one-tile constants. The compile goes through the crate's own [`compile_kernel`]:
    //! the exact memoized ladder (`codegen::compile` → `make_ttir` → `from_ttir` →
    //! `make_ktir` → `to_ktir`) the bake runs, so the dump cannot drift from what
    //! production emits.
    use super::*;

    const ELEMENTWISE: &str = include_str!("../../../../kernels/elementwise.py");
    const LMLAST: &str = include_str!("../../../../kernels/lmlast.py");
    const MATMUL: &str = include_str!("../../../../kernels/matmul.py");
    const MATMUL_FP8: &str = include_str!("../../../../kernels/matmul_fp8.py");
    const MOE_PREFILL: &str = include_str!("../../../../kernels/moe_prefill.py");
    /// `moe.py`'s two forms, each at the token count the splice picks it at.
    const MOE_FORMS: [(&str, u32); 2] = [("moe_gathered", 1), ("moe_persistent", 64)];
    /// The routed block at the emulator tests' small geometry, `tokens` rows.
    fn moe_geometry(tokens: u32) -> RoutedBlockGeometry {
        RoutedBlockGeometry {
            tokens,
            hidden: 128,
            inter: 64,
            experts: 64,
            top_k: 8,
            route_scale: 0.25,
            group: ExpertGroup::ONE,
            banks: RoutedBanks::DENSE,
        }
    }
    const RESHAPE: &str = include_str!("../../../../kernels/reshape.py");
    const SAMPLE: &str = include_str!("../../../../kernels/sample_fwd.py");
    const RMSNORM: &str = include_str!("../../../../kernels/rmsnorm.py");
    const RMSNORMUNIT: &str = include_str!("../../../../kernels/rmsnormunit.py");
    const ROPE: &str = include_str!("../../../../kernels/rope.py");
    const SCALARMUL: &str = include_str!("../../../../kernels/scalarmul.py");
    const SCALARWMUL: &str = include_str!("../../../../kernels/scalarwmul.py");
    const SILUMUL: &str = include_str!("../../../../kernels/silumul.py");
    const TANHSOFTCAP: &str = include_str!("../../../../kernels/tanhsoftcap.py");
    const WINDOWEDRMSNORM: &str = include_str!("../../../../kernels/windowedrmsnorm.py");

    /// The case table's `spec` shape: pointer parameters by stated dtype, then the
    /// constexprs — every constexpr is BOTH a signature entry and a binding.
    fn spec(file: &str, kernel: &str, ptrs: &[(&str, &str)], ces: &[(&str, Val)]) -> KernelSpec {
        let mut signature = HashMap::new();
        for (k, v) in ptrs {
            signature.insert(
                (*k).to_string(),
                ArgSpec::parse(v)
                    .unwrap_or_else(|e| panic!("{file}:{kernel}: bad spec {k}={v}: {e}")),
            );
        }
        let mut constexprs = HashMap::new();
        for (k, v) in ces {
            signature.insert((*k).to_string(), ArgSpec::Constexpr);
            constexprs.insert((*k).to_string(), v.clone());
        }
        KernelSpec {
            kernel: kernel.to_string(),
            signature,
            constexprs,
            file: file.to_string(),
        }
    }

    use ktir_superdsc::superdsc_opspec::{
        EW_BINARY_LIVE_TILES, EW_SILU_LIVE_TILES, SILU_MUL_LIVE_TILES,
    };

    /// One entry per (kernel file, entry point) — the multi-entry files (`elementwise.py`,
    /// `rmsnorm.py`, `windowedrmsnorm.py`, `matmul.py`, `page_attn_head_major_*.py`) state every entry, so a
    /// guard that only one arm trips is itself covered.
    fn entries() -> Vec<(&'static str, &'static str, KernelSpec, Vec<i64>)> {
        // The whole-region pointwise constants every `blocks_of(1, c, live)` answers.
        let ew = |file: &str, kernel: &str, ptrs: &[(&str, &str)], live: u32| {
            let (block_m, n_blocks, tail_h) = blocks_of(1, 2048, live);
            spec(
                file,
                kernel,
                ptrs,
                &[
                    ("M", Val::Int(1)),
                    ("N", Val::Int(2048)),
                    ("BLOCK_M", Val::Int(i128::from(block_m))),
                    ("BLOCK_N", Val::Int(2048)),
                    ("N_TOTAL", Val::Int(2048)),
                    ("C_START", Val::Int(0)),
                    ("N_BLOCKS", Val::Int(i128::from(n_blocks))),
                    ("TAIL_H", Val::Int(i128::from(tail_h))),
                ],
            )
        };
        let mut v: Vec<(&'static str, &'static str, KernelSpec, Vec<i64>)> = Vec::new();
        // ── rmsnorm.py: the Scale arm and the (1 + w) form's own spec. ──
        for entry in ["rmsnorm_fwd", "rmsnorm_oneplus_fwd"] {
            let mut ces = vec![
                ("M", Val::Int(1)),
                ("D_MODEL", Val::Int(2048)),
                ("BLOCK_M", Val::Int(1)),
                ("EPS", Val::Float(1e-5)),
                ("INV_D", Val::Float(1.0 / 2048.0)),
            ];
            if entry == "rmsnorm_oneplus_fwd" {
                ces.push((
                    "GAIN_OFFSET",
                    Val::Float(f64::from(GainConvention::OnePlusScale.offset())),
                ));
            }
            v.push((
                entry,
                RMSNORM,
                spec(
                    "rmsnorm.py",
                    entry,
                    &[
                        ("desc_x", "*fp16"),
                        ("desc_w", "*fp16"),
                        ("desc_o", "*fp16"),
                    ],
                    &ces,
                ),
                vec![1],
            ));
        }
        // ── matmul.py (Dense): N is the DEVICE width, the arm's own padding law. ──
        let n_dev = ktir_superdsc::work::DeviceWidth::for_matmul(1, 2048, 2048, false).get();
        v.push((
            "matmul_fwd",
            MATMUL,
            spec(
                "matmul.py",
                "matmul_fwd",
                &[
                    ("desc_a", "*fp16"),
                    ("desc_w", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(1)),
                    ("K", Val::Int(2048)),
                    ("N", Val::Int(i128::from(n_dev))),
                    ("BLOCK_M", Val::Int(1)),
                    ("BLOCK_K", Val::Int(2048)),
                    ("BLOCK_N", Val::Int(i128::from(n_dev))),
                    ("M_TOTAL", Val::Int(1)),
                    ("N_TOTAL", Val::Int(i128::from(n_dev))),
                    ("C_START", Val::Int(0)),
                ],
            ),
            vec![1],
        ));
        // ── matmul_fp8.py: the arity-3 twin, LOGICAL widths (the arm's own early-return
        // door is not pad-idempotent), one whole-region tile. ──
        v.push((
            "matmul_fp8_fwd",
            MATMUL_FP8,
            spec(
                "matmul_fp8.py",
                "matmul_fp8_fwd",
                &[
                    ("desc_x", "*fp16"),
                    ("desc_w", "*fp8e4nv"),
                    ("desc_ws", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(1)),
                    ("K", Val::Int(2048)),
                    ("N", Val::Int(2048)),
                    ("BLOCK_M", Val::Int(1)),
                    ("BLOCK_K", Val::Int(2048)),
                    ("BLOCK_N", Val::Int(2048)),
                    ("M_TOTAL", Val::Int(1)),
                    ("N_TOTAL", Val::Int(2048)),
                    ("C_START", Val::Int(0)),
                ],
            ),
            vec![1],
        ));
        // ── elementwise.py: every binary entry plus both unary acts. ──
        for (entry, ptrs, live) in [
            (
                "add_fwd",
                &[
                    ("desc_a", "*fp16"),
                    ("desc_b", "*fp16"),
                    ("desc_o", "*fp16"),
                ][..],
                EW_BINARY_LIVE_TILES,
            ),
            (
                "mul_fwd",
                &[
                    ("desc_a", "*fp16"),
                    ("desc_b", "*fp16"),
                    ("desc_o", "*fp16"),
                ][..],
                EW_BINARY_LIVE_TILES,
            ),
            (
                "sub_fwd",
                &[
                    ("desc_a", "*fp16"),
                    ("desc_b", "*fp16"),
                    ("desc_o", "*fp16"),
                ][..],
                EW_BINARY_LIVE_TILES,
            ),
            (
                "silu_fwd",
                &[("desc_x", "*fp16"), ("desc_o", "*fp16")][..],
                EW_SILU_LIVE_TILES,
            ),
            (
                "gelu_fwd",
                &[("desc_x", "*fp16"), ("desc_o", "*fp16")][..],
                EW_SILU_LIVE_TILES,
            ),
        ] {
            v.push((
                entry,
                ELEMENTWISE,
                ew("elementwise.py", entry, ptrs, live),
                vec![1],
            ));
        }
        // ── silumul.py: the [M, N] gate·up product, whole-region single tile. ──
        v.push((
            "silumul_fwd",
            SILUMUL,
            ew(
                "silumul.py",
                "silumul_fwd",
                &[
                    ("desc_g", "*fp16"),
                    ("desc_u", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                SILU_MUL_LIVE_TILES,
            ),
            vec![1],
        ));
        // ── scalarmul.py: the WINDOW is the device width — `for_pointwise` on both N and
        // N_TOTAL, the arm's own law. ──
        {
            let c_dev = ktir_superdsc::work::DeviceWidth::for_pointwise(2048).get();
            let (_, n_blocks, tail_h) = blocks_of(1, c_dev, 3);
            v.push((
                "scalarmul_fwd",
                SCALARMUL,
                spec(
                    "scalarmul.py",
                    "scalarmul_fwd",
                    &[("desc_x", "*fp16"), ("desc_o", "*fp16")],
                    &[
                        ("M", Val::Int(1)),
                        ("N", Val::Int(i128::from(c_dev))),
                        ("BLOCK_M", Val::Int(1)),
                        ("BLOCK_N", Val::Int(i128::from(c_dev))),
                        ("N_TOTAL", Val::Int(i128::from(c_dev))),
                        ("C_START", Val::Int(0)),
                        ("N_BLOCKS", Val::Int(i128::from(n_blocks))),
                        ("TAIL_H", Val::Int(i128::from(tail_h))),
                        ("SCALE", Val::Float(8.0)),
                    ],
                ),
                vec![1],
            ));
        }
        // ── rope.py: a whole-region node — R_START = 0, Y_TOTAL = MQ·H. ──
        v.push((
            "rope_fwd",
            ROPE,
            spec(
                "rope.py",
                "rope_fwd",
                &[
                    ("desc_x", "*fp16"),
                    ("desc_cos", "*fp16"),
                    ("desc_sin", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("H", Val::Int(8)),
                    ("MQ", Val::Int(1)),
                    ("HEAD_DIM", Val::Int(128)),
                    ("HALF", Val::Int(64)),
                    ("Y_TOTAL", Val::Int(8)),
                    ("R_START", Val::Int(0)),
                    // Which sin table this head width's rotate reads: the door's own derivation
                    // (`RotateHalf::sin_table`, over `rope_p_entry`), at this entry's HEAD_DIM.
                    (
                        "SIN_SIGNED",
                        Val::Int(i128::from(
                            ktir_superdsc::sdsc_abstract::RotateHalf::of(
                                HeadWidth::of_whole_sticks(128),
                                ktir_superdsc::sdsc_abstract::Lanes::FP16,
                            )
                            .expect("a 128-wide head's rotate factors into whole-stick moves")
                            .sin_table()
                            .is_signed(),
                        )),
                    ),
                ],
            ),
            vec![1],
        ));
        // ── tanhsoftcap.py: the vocab-wide cap, three live tiles. ──
        {
            let (_, n_blocks, tail_h) = blocks_of(1, 8192, 3);
            v.push((
                "tanhsoftcap_fwd",
                TANHSOFTCAP,
                spec(
                    "tanhsoftcap.py",
                    "tanhsoftcap_fwd",
                    &[("desc_x", "*fp16"), ("desc_o", "*fp16")],
                    &[
                        ("M", Val::Int(1)),
                        ("N", Val::Int(8192)),
                        ("BLOCK_M", Val::Int(1)),
                        ("BLOCK_N", Val::Int(8192)),
                        ("CAP", Val::Float(30.0)),
                        ("N_BLOCKS", Val::Int(i128::from(n_blocks))),
                        ("TAIL_H", Val::Int(i128::from(tail_h))),
                        ("N_TOTAL", Val::Int(8192)),
                        ("C_START", Val::Int(0)),
                    ],
                ),
                vec![1],
            ));
        }
        // ── rmsnormunit.py: the rmsnorm arm's constants minus the weight. ──
        v.push((
            "rmsnormunit_fwd",
            RMSNORMUNIT,
            spec(
                "rmsnormunit.py",
                "rmsnormunit_fwd",
                &[("desc_x", "*fp16"), ("desc_o", "*fp16")],
                &[
                    ("M", Val::Int(1)),
                    ("D_MODEL", Val::Int(128)),
                    ("BLOCK_M", Val::Int(1)),
                    ("EPS", Val::Float(1e-5)),
                    ("INV_D", Val::Float(1.0 / 128.0)),
                ],
            ),
            vec![1],
        ));
        // ── scalarwmul.py: `w` is a RUNTIME fp16 SCALAR, not a descriptor. ──
        v.push((
            "scalarwmul_fwd",
            SCALARWMUL,
            spec(
                "scalarwmul.py",
                "scalarwmul_fwd",
                &[("desc_x", "*fp16"), ("w", "fp16"), ("desc_o", "*fp16")],
                &[("M", Val::Int(1)), ("N", Val::Int(2048))],
            ),
            vec![1],
        ));
        // ── reshape.py: both sides whole sticks, element count preserved. ──
        v.push((
            "reshape_fwd",
            RESHAPE,
            spec(
                "reshape.py",
                "reshape_fwd",
                &[("desc_src", "*fp16"), ("desc_dst", "*fp16")],
                &[
                    ("R_IN", Val::Int(1)),
                    ("C_IN", Val::Int(1024)),
                    ("R_OUT", Val::Int(2)),
                    ("C_OUT", Val::Int(512)),
                    ("N_STICKS", Val::Int(16)),
                ],
            ),
            vec![1],
        ));
        // ── lmlast.py: the extraction, one entry per request count — k = 1, 2 and 3 (3 is
        // not a power of two), each at w = 5 so MQ is the pair's own product. ──
        for (name, s) in [
            ("lmlast_fwd_s1", 1i128),
            ("lmlast_fwd_s2", 2),
            ("lmlast_fwd_s3", 3),
        ] {
            v.push((
                name,
                LMLAST,
                spec(
                    "lmlast.py",
                    "lmlast_fwd",
                    &[("desc_src", "*fp16"), ("desc_dst", "*fp16")],
                    &[
                        ("MQ", Val::Int(5 * s)),
                        ("HIDDEN", Val::Int(2048)),
                        ("W", Val::Int(5)),
                        ("S", Val::Int(s)),
                        ("N_STICKS", Val::Int(32)),
                    ],
                ),
                vec![1],
            ));
        }
        // ── windowedrmsnorm.py: all three entries of the one body. ──
        for (entry, gained, oneplus) in [
            ("windowedrmsnorm_gained_fwd", true, false),
            ("windowedrmsnorm_oneplus_fwd", true, true),
            ("windowedrmsnorm_unit_fwd", false, false),
        ] {
            let ptrs: &[(&str, &str)] = if gained {
                &[
                    ("desc_x", "*fp16"),
                    ("desc_gamma", "*fp16"),
                    ("desc_o", "*fp16"),
                ]
            } else {
                &[("desc_x", "*fp16"), ("desc_o", "*fp16")]
            };
            let mut ces = vec![
                ("M", Val::Int(1)),
                ("D", Val::Int(128)),
                ("HEADS", Val::Int(8)),
                ("EPS", Val::Float(1e-6)),
                ("INV_D", Val::Float(1.0 / 128.0)),
            ];
            if oneplus {
                ces.push((
                    "GAIN_OFFSET",
                    Val::Float(f64::from(GainConvention::OnePlusScale.offset())),
                ));
            }
            v.push((
                entry,
                WINDOWEDRMSNORM,
                spec("windowedrmsnorm.py", entry, ptrs, &ces),
                vec![1],
            ));
        }
        // ── spyre-inference's paged step: `page_attn_head_major_decode` (one query row) and
        // `page_attn_head_major_prefill` (a prompt chunk) at granite's head geometry over a four-page
        // pool (`lower_attn`'s spec), and `reshape_and_cache_head_major`: one decode token's write
        // (`lower_kv_write`'s spec) at granite's 8 kv heads and at 2. Grid [1]. ──
        // ...plus the walk at granite-3.1-2b's own pool — `max_position_embeddings` 131072 in 2048
        // pages — decoding over the whole of it and a prompt chunk walking four pages, so the card
        // compile is checked at the extents a bake states, not only at a toy pool.
        // The paged kernels at the 16-bit pool, each through its ONE builder.
        let heads = |hd: u32| {
            HeadGeometry::new(
                QueryHeads::new(32),
                KvHeads::new(8),
                HeadDim::new(hd),
                RotDim::new(hd),
                BlockSize::new(SchedulerBlockTokens::REFERENCE.get()),
            )
        };
        let scale = AttnScale::new(0.125);
        for (name, mq, blocks, pages, hd) in [
            ("paged_attn_decode", 1u32, 4u32, 4u32, 64u32),
            ("paged_attn_prefill", 64, 1, 4, 64),
            ("paged_attn_decode_pool", 1, 2048, 2048, 64),
            ("paged_attn_prefill_walk", 64, 4, 2048, 64),
            // granite-3.1-8b's head dim: a kv-head slab is two sticks wide.
            ("paged_attn_decode_hd128", 1, 4, 4, 128),
            ("paged_attn_prefill_hd128", 64, 4, 4, 128),
        ] {
            let k = paged_attn_kernel::<ktir_superdsc::superdsc_opspec::Fp16>(PagedAttnGeometry {
                seq: if mq == 1 {
                    PagedSequence::Decode
                } else {
                    PagedSequence::Prefill {
                        padded_query_len: TokenRows::new(nz(mq)),
                    }
                },
                rows: TokenRows::new(nz(mq)),
                heads: heads(hd),
                block: SchedulerBlockTokens::REFERENCE,
                pages: ContextPages::new(nz(pages)),
                blocks: WalkBlocks::new(nz(blocks)),
                scale,
            })
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            v.push((name, k.src, k.spec, vec![1]));
        }
        // ── and the paged kernels at GEMMA-4-12B's two classes, the geometries a prompt chunk past
        // its first page runs on the card: the SLIDING class (16 q heads over 8 kv heads at hd 256)
        // and the GLOBAL class (16 q heads over ONE kv head at hd 512, a 16-query group), each a
        // 128-row chunk walking two pages of its pool. (A decode row runs the batched kernel.) ──
        let gemma = |nkvh: u32, hd: u32| {
            HeadGeometry::new(
                QueryHeads::new(16),
                KvHeads::new(nkvh),
                HeadDim::new(hd),
                RotDim::new(hd),
                BlockSize::new(SchedulerBlockTokens::REFERENCE.get()),
            )
        };
        for (name, mq, nkvh, hd) in [
            ("paged_attn_prefill_gemma4_sliding", 128u32, 8u32, 256u32),
            ("paged_attn_prefill_gemma4_global", 128, 1, 512),
        ] {
            let k = paged_attn_kernel::<ktir_superdsc::superdsc_opspec::Fp16>(PagedAttnGeometry {
                seq: if mq == 1 {
                    PagedSequence::Decode
                } else {
                    PagedSequence::Prefill {
                        padded_query_len: TokenRows::new(nz(mq)),
                    }
                },
                rows: TokenRows::new(nz(mq)),
                heads: gemma(nkvh, hd),
                block: SchedulerBlockTokens::REFERENCE,
                pages: ContextPages::new(nz(2048)),
                blocks: WalkBlocks::new(nz(2)),
                scale: AttnScale::new(1.0),
            })
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            v.push((name, k.src, k.spec, vec![1]));
        }
        // ── and the PREFILL kernel at a PACKED rung's split extents (M2's S=2 shape, stated at the
        // splice level): `NUM_TOKENS` is the graph's rows (two requests of 64) while
        // `PADDED_QUERY_LEN` and the walk are ONE request's 64 rows — the two extents
        // [`QueryExtent`] separates, compiled at the pair a (64, 2) rung mints. The walk is the
        // rung's own law at `ActiveCap::NONE` (a start==0 chunk: the pages its own per-request
        // rows fill), stated by the same [`walk_pages`] the splice bakes it with.
        let k = paged_attn_kernel::<ktir_superdsc::superdsc_opspec::Fp16>(PagedAttnGeometry {
            seq: PagedSequence::Prefill {
                padded_query_len: TokenRows::new(nz(64)),
            },
            rows: TokenRows::new(nz(128)),
            heads: heads(64),
            block: SchedulerBlockTokens::REFERENCE,
            pages: ContextPages::new(nz(4)),
            blocks: WalkBlocks::new(nz(walk_pages(
                4 * SchedulerBlockTokens::REFERENCE.get(),
                64,
                64,
                ktir_superdsc::ktir_node::ActiveCap::NONE,
                None,
            ))),
            scale,
        })
        .expect("paged_attn_prefill_packed");
        v.push(("paged_attn_prefill_packed", k.src, k.spec, vec![1]));
        // ...and `batched_decode_head_major` over that pool, the chunkings a decode batch rung
        // states (`BatchChunking::of`): 4 sequences on the 4-page rung (one chunk), on the 64-page
        // rung (8 chunks, each block slot its own softmax), 2 sequences on the 2-page rung (four
        // pages, 32 kv rows), and 32 on the 4-page rung (4 chunks of ONE block slot —
        // the widest batch rung, where the slots' merge folds one). At head dim 128 (granite-3.1-8b)
        // the one-chunk and many-chunk batches, and the widest rung on its one-page walk.
        for (name, seqs, walk, hd) in [
            ("batched_decode", 4u32, 4u32, 64u32),
            ("batched_decode_chunks", 4, 64, 64),
            ("batched_decode_pair", 2, 2, 64),
            ("batched_decode_one_slot", 32, 4, 64),
            ("batched_decode_hd128", 4, 4, 128),
            ("batched_decode_chunks_hd128", 4, 64, 128),
            ("batched_decode_one_slot_hd128", 32, 1, 128),
        ] {
            let k = batched_decode_kernel::<ktir_superdsc::superdsc_opspec::Fp16>(
                BatchedDecodeGeometry {
                    rows: TokenRows::new(nz(seqs)),
                    heads: heads(hd),
                    block: SchedulerBlockTokens::REFERENCE,
                    pages: ContextPages::new(nz(2048)),
                    chunking: BatchChunking::of(
                        seqs,
                        walk,
                        KvHeads::new(8),
                        32 * hd,
                        HeadDim::new(hd),
                    ),
                    scale,
                },
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            v.push((name, k.src, k.spec, vec![1]));
        }
        // A decode step's write (8 kv heads, one store per head), one below the scatter floor (2
        // heads, one store per row), a 20-token prompt chunk's (160 index entries, five scatter ops
        // of 32), and at head dim 128 the first two and a prompt chunk's.
        for (name, t, nkvh, hd) in [
            ("paged_kv_write", 1u32, 8u32, 64u32),
            ("paged_kv_write_rows", 1, 2, 64),
            ("paged_kv_write_prompt", 20, 8, 64),
            ("paged_kv_write_hd128", 1, 8, 128),
            ("paged_kv_write_rows_hd128", 1, 2, 128),
            ("paged_kv_write_prompt_hd128", 96, 8, 128),
        ] {
            let k = kv_write_kernel::<ktir_superdsc::superdsc_opspec::Fp16>(KvWriteGeometry {
                rows: TokenRows::new(nz(t)),
                nkvh: KvHeads::new(nkvh),
                hd: HeadWidth::of_whole_sticks(hd),
                block: SchedulerBlockTokens::REFERENCE,
                pages: ContextPages::new(nz(4)),
            })
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            v.push((name, k.src, k.spec, vec![1]));
        }
        // ── moe.py / moe_prefill.py: the MoE numeric tests' golden geometry — the
        // smallest geometry the real-Triton compile admits — at grid [1]. ──
        let h = 128.0f64;
        let moe_ces = |rows: &'static str, m: i128| -> Vec<(&'static str, Val)> {
            vec![
                (rows, Val::Int(m)),
                ("H", Val::Int(128)),
                ("I", Val::Int(64)),
                ("E", Val::Int(64)),
                ("K", Val::Int(8)),
                ("EPS", Val::Float(1e-6)),
                ("INV_H", Val::Float(1.0 / h)),
                ("TEMP", Val::Float(h.powf(-0.5))),
                ("INV_QMAX", Val::Float(1.0 / 448.0)),
                ("SCALE_FLOOR", Val::Float(1.0 / 448.0 / 448.0)),
            ]
        };
        // `moe.py`: both entry points as the splice binds them (`routed_block_kernel`), at the
        // emulator tests' small geometry — one token runs the gathered form, a whole-stick 64 the
        // persistent.
        for (name, tokens) in MOE_FORMS {
            let k =
                routed_block_kernel(moe_geometry(tokens)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                k.spec.kernel, name,
                "the splice picks the entry by token count"
            );
            v.push((name, k.src, k.spec, vec![1]));
        }
        // `moe_prefill.py`'s signature: `moe.py`'s first twelve, then the dense route
        // (`desc_dense`) — no id/scratch sticks, the route is dense in the prompt form.
        v.push((
            "moe_prefill_fwd",
            MOE_PREFILL,
            spec(
                "moe_prefill.py",
                "moe_prefill_fwd",
                &[
                    ("desc_xr", "*fp16"),
                    ("desc_rg", "*fp16"),
                    ("desc_rw", "*fp16"),
                    ("desc_pes", "*fp16"),
                    ("desc_xe", "*fp16"),
                    ("desc_wg", "*fp8e4nv"),
                    ("desc_sg", "*fp16"),
                    ("desc_wu", "*fp8e4nv"),
                    ("desc_su", "*fp16"),
                    ("desc_wd", "*fp8e4nv"),
                    ("desc_sd", "*fp16"),
                    ("desc_o", "*fp16"),
                    ("desc_dense", "*fp16"),
                ],
                &moe_ces("T", 16),
            ),
            vec![1],
        ));
        // ── sample_fwd.py: the token draw at solo and batched grids — the sampler this
        // proof guards, and the ONE kernel the grid-[B] fix is allowed to move. The
        // spec mirrors the `SubOp::Sample` arm of `kernel_spec`'s registry row: the
        // logits row, its per-row seed quadruple's four word tables and temperature
        // reciprocal, the fifteen staged tables (the four of the selection and the
        // noise section's own eleven), and the `[B, 64]` idx stick out. ──
        {
            let sample_ptrs: &[(&str, &str)] = &[
                ("logits_ptr", "*fp16"),
                ("slo_ptr", "*i32"),
                ("shi_ptr", "*i32"),
                ("stp_ptr", "*i32"),
                ("sgate_ptr", "*i32"),
                ("invt_ptr", "*fp32"),
                ("rramp_ptr", "*fp32"),
                ("negones_ptr", "*fp32"),
                ("padv_ptr", "*fp32"),
                ("padoff_ptr", "*fp32"),
                ("hc1_ptr", "*i32"),
                ("hc2_ptr", "*i32"),
                ("hc3_ptr", "*i32"),
                ("c256_ptr", "*i32"),
                ("lane_ptr", "*fp32"),
                ("fm8_ptr", "*fp32"),
                ("ftop_ptr", "*fp32"),
                ("fzero_ptr", "*fp32"),
                ("fhalf_ptr", "*fp32"),
                ("fm22_ptr", "*fp32"),
                ("cmin_ptr", "*fp16"),
                ("idx_ptr", "*i32"),
            ];
            for (name, b, grid) in [
                ("sample_fwd_b1", 1i128, vec![1i64]),
                ("sample_fwd_b2", 2, vec![2]),
                ("sample_fwd_b32", 32, vec![32]),
            ] {
                v.push((
                    name,
                    SAMPLE,
                    spec(
                        "sample_fwd.py",
                        "sample_fwd",
                        sample_ptrs,
                        &[
                            ("V", Val::Int(49155)),
                            ("PAD_V", Val::Int(65536)),
                            ("BLOCK", Val::Int(64)),
                            ("B", Val::Int(b)),
                        ],
                    ),
                    grid,
                ));
            }
        }
        v
    }

    /// The `Program` each dumped kernel's registry row states — the same fact
    /// `TritonKernelRow::Spliced { program }` (or the attention/MoE producers) carries,
    /// restated here because the entries table is keyed by kernel name.
    /// ⛔ NO `_` ARM: a new entry without a program here is a panic naming it, never a
    /// silent skip — the no-silent-skip law, applied to the dump driver itself.
    fn program_of(name: &str) -> Program {
        match name {
            "rmsnorm_fwd" | "rmsnorm_oneplus_fwd" => Program::RmsNorm,
            "matmul_fwd" | "matmul_fp8_fwd" => Program::Matmul,
            "add_fwd" => Program::Elementwise(Elementwise::Add),
            "mul_fwd" => Program::Elementwise(Elementwise::Mul),
            "sub_fwd" => Program::Elementwise(Elementwise::Sub),
            "silu_fwd" => Program::Elementwise(Elementwise::Silu),
            "gelu_fwd" => Program::Elementwise(Elementwise::Gelu),
            "silumul_fwd" => Program::SiluMul,
            "scalarmul_fwd" => Program::ScalarMul,
            "tanhsoftcap_fwd" => Program::TanhSoftCap,
            "rmsnormunit_fwd" => Program::RmsNormUnit,
            "scalarwmul_fwd" => Program::ScalarWeightMul,
            "reshape_fwd" => Program::Reshape,
            "lmlast_fwd_s1" | "lmlast_fwd_s2" | "lmlast_fwd_s3" => Program::LmLast,
            "windowedrmsnorm_gained_fwd" | "windowedrmsnorm_oneplus_fwd" => {
                Program::WindowedRmsNorm { unit: false }
            }
            "windowedrmsnorm_unit_fwd" => Program::WindowedRmsNorm { unit: true },
            "sample_fwd_b1" | "sample_fwd_b2" | "sample_fwd_b32" => Program::Sample,
            "paged_attn_decode"
            | "paged_attn_prefill"
            | "paged_attn_prefill_packed"
            | "paged_attn_decode_pool"
            | "paged_attn_prefill_walk"
            | "paged_attn_decode_hd128"
            | "paged_attn_prefill_hd128"
            | "paged_attn_prefill_gemma4_sliding"
            | "paged_attn_prefill_gemma4_global"
            | "batched_decode"
            | "batched_decode_chunks"
            | "batched_decode_pair"
            | "batched_decode_one_slot"
            | "batched_decode_hd128"
            | "batched_decode_chunks_hd128"
            | "batched_decode_one_slot_hd128" => Program::PagedAttn,
            "paged_kv_write"
            | "paged_kv_write_rows"
            | "paged_kv_write_prompt"
            | "paged_kv_write_hd128"
            | "paged_kv_write_rows_hd128"
            | "paged_kv_write_prompt_hd128" => Program::PagedKvWrite,
            "moe_gathered" | "moe_persistent" => Program::Walk,
            other => panic!(
                "`{other}` is in the dump table but `program_of` states no Program for it — \
                 a dumped kernel with no program is a silent skip of the SDSC leg, which the \
                 no-silent-skip law refuses. Add the row."
            ),
        }
    }

    /// The kernels whose SDSC this driver CANNOT emit, each for a stated reason — a
    /// NAMED skip, never a silent one. Everything else must lower or the dump fails.
    fn sdsc_skip_of(name: &str) -> Option<&'static str> {
        match name {
            // The geometry const door: `rope_at::<HD>` monomorphises on head geometry the
            // driver would have to state from the fixture's constexprs (`bake_py`'s rope
            // arm). The KTIR-text leg still covers it.
            "rope_fwd" => Some("the model-geometry const door (rope_at::<HD>)"),
            // No splice binds `moe_prefill.py`, so no row names a program for it. Stating one in a
            // dump driver would be routing invented outside the registry.
            "moe_prefill_fwd" => Some("no Program variant — no splice binds it"),
            _ => None,
        }
    }

    /// One emitted op as STABLE TEXT for the byte-identity diff: `wire::SdscOp` derives
    /// `Serialize` (the wire format's own serializer — deterministic maps, no Debug
    /// float spelling), and every non-serializable field rides as its `Debug` string.
    /// `ktir` is dropped on purpose: it is the program the op CARRIES, not bytes the
    /// device consumes, and the `.ktir` file beside this one already pins it.
    fn sdsc_line(
        op: &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
    ) -> String {
        let mut obj = serde_json::Map::new();
        obj.insert("op_name".into(), serde_json::json!(op.op_name));
        obj.insert(
            "op".into(),
            match &op.op {
                Some(o) => serde_json::to_value(o)
                    .unwrap_or_else(|e| panic!("serialize {}: {e}", op.op_name)),
                // `None` is the answer for a KTIR op, not an empty descriptor.
                None => serde_json::Value::Null,
            },
        );
        obj.insert(
            "arg_bindings".into(),
            serde_json::json!(format!("{:?}", op.arg_bindings)),
        );
        obj.insert("time".into(), serde_json::json!(op.time));
        obj.insert(
            "affine_strides".into(),
            serde_json::json!(format!("{:?}", op.affine_strides)),
        );
        obj.insert("kv_page_fold".into(), serde_json::json!(op.kv_page_fold));
        obj.insert("kv_gathered".into(), serde_json::json!(op.kv_gathered));
        obj.insert("walk".into(), serde_json::json!(format!("{:?}", op.walk)));
        serde_json::Value::Object(obj).to_string()
    }

    /// Emit one dumped kernel's SDSC through the SAME dispatch the production door
    /// (`scratchy-target-spyre`'s `ktir_superdsc_door::lower`) states, arm for arm:
    /// the pointwise kinds, the matmuls, the sampler and LmLast through
    /// `whole_function::lower_planned`; the leaf kinds through their own
    /// `lower_ktir_to_superdsc` bodies; the column-window guard on exactly the kinds
    /// the door wraps it around. This crate cannot call that door (the dependency runs
    /// the other way — the target crate depends on the splice), so the arms are
    /// mirrored here and the mirror is the dump's own cited limitation.
    fn emit_sdsc(name: &str, node: &KtirNode) -> Result<Vec<String>, String> {
        use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
        use ktir_superdsc::emit::whole_function::lower_planned;

        let lk_name = node.func.name;
        // A WALKING program's windows are its trip-0 windows (`loop_fold::flatten`), the reading
        // the walk's own lowering takes.
        let flat = ktir_superdsc::emit::loop_fold::flatten(node)
            .map_err(|e| format!("{name}: flatten: {e:?}"))?;
        let at_trip0 = flat.as_ref().map_or(node, |f| &f.node);
        let regions = lk::regions(at_trip0).map_err(|e| format!("{name}: regions: {e:?}"))?;
        let layout = triton_ktir_superdsc::layout::for_regions(node, &regions)
            .map_err(|e| format!("{name}: layout: {e}"))?;
        if matches!(program_of(name), Program::PagedAttn | Program::PagedKvWrite) {
            allocate_paged_cache(node, &layout)?;
        }
        if let Some(&(_, tokens)) = MOE_FORMS.iter().find(|(form, _)| *form == name) {
            // The block's banks at the kernel's own parameters, allocated as the bake does.
            let g = moe_geometry(tokens);
            let params = RoutedParameters::of(g).map_err(|e| e.to_string())?;
            allocate_routed_block_banks(
                node,
                g,
                |p| params.bound(node, p).map_err(|e| e.to_string()),
                &layout,
            )?;
        }
        let windowed = |ops: Result<
            Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>>,
            lk::Error,
        >| {
            let ops = ops.map_err(|e| format!("{name}: {e:?}"))?;
            lk::column_windows_are_honoured(lk_name, &regions, &ops)
                .map_err(|e| format!("{name}: {e:?}"))?;
            Ok::<_, String>(ops)
        };
        let mut sym = 0i64;
        let ops = match program_of(name) {
            // The door's walk, whatever the program computes: the body at trip 0, marked for the
            // card's relaunch.
            _ if flat.is_some() => Ok(ktir_superdsc::emit::whole_function::lower_planned(
                node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .map_err(|e| format!("{name}: {e:?}"))?),
            // The door's `windowed(...)`-wrapped whole-function kinds.
            Program::Elementwise(_)
            | Program::SiluMul
            | Program::RmsNorm
            | Program::ScalarMul
            | Program::Sample
            | Program::PagedAttn
            | Program::PagedKvWrite
            | Program::KvQuantize
            | Program::Walk => windowed(lower_planned(
                node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )),
            // The door's unwrapped whole-function kinds.
            Program::Matmul | Program::LmLast => Ok(lower_planned(
                node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .map_err(|e| format!("{name}: {e:?}"))?),
            Program::RmsNormUnit => windowed(lk::rmsnorm_unit(
                lk_name,
                node,
                &regions,
                &mut sym,
                Some(&layout),
            )),
            Program::TanhSoftCap => windowed(lk::tanhsoftcap(
                lk_name,
                node,
                &regions,
                &mut sym,
                Some(&layout),
            )),
            Program::ScalarWeightMul => windowed(lk::scalarweightmul(
                lk_name,
                &regions,
                &mut sym,
                Some(&layout),
            )),
            Program::Reshape => Ok(lk::reshape(lk_name, &regions, &mut sym, Some(&layout))
                .map_err(|e| format!("{name}: {e:?}"))?),
            Program::WindowedRmsNorm { .. } => {
                Ok(
                    lk::windowed_rmsnorm(lk_name, node, &regions, &mut sym, Some(&layout))
                        .map_err(|e| format!("{name}: {e:?}"))?,
                )
            }
            // `program_of` states none of these and `sdsc_skip_of` names the ones that
            // reach this far — a geometry-door or MoE name here means the two tables
            // disagree, which is a defect in the driver, not a skip.
            other => {
                return Err(format!(
                    "`{name}` states {other:?}, which the dump's door mirror has no arm for — \
                     `sdsc_skip_of` must name it or `program_of` must not state it"
                ));
            }
        }?;
        if ops.is_empty() {
            return Err(format!(
                "`{name}` emitted ZERO ops — a dump of nothing proves nothing (the \
                 no-silent-skip law, applied to the SDSC leg)"
            ));
        }
        Ok(ops.iter().map(sdsc_line).collect())
    }

    /// ⭐ THE STRUCTURAL TWIN, RUN IN EVERY TEST PASS — the same driver over the same `entries()`,
    /// writing nothing and asserting the SHAPE of the result rather than its bytes. Every production
    /// kernel compiles to a non-empty KTIR module; every one the door lowers emits at least one op;
    /// and the kernels the door does NOT lower are exactly the two named tables — the skips
    /// (`sdsc_skip_of`, kernels with no door row) and the refusals below (kernels whose door
    /// refuses them by name, each with the substring its refusal must carry). A kernel that starts
    /// refusing, stops refusing, or refuses for another reason fails here, by name, with no golden
    /// to regenerate: the byte-level proof stays the ignored driver's diff.
    #[test]
    fn every_production_kernel_lowers_or_is_refused_by_name() {
        // (kernel, a substring its door refusal carries).
        const EXPECTED_REFUSALS: &[(&str, &str)] = &[
            ("lmlast_fwd_s1", "states no `node_out_tid`"),
            ("lmlast_fwd_s2", "states no `node_out_tid`"),
            ("lmlast_fwd_s3", "states no `node_out_tid`"),
        ];
        let mut refused: Vec<(&str, String)> = Vec::new();
        let mut skipped: Vec<&str> = Vec::new();
        for (name, src, spec, grid) in entries() {
            let module = compile_kernel(src, &spec, &grid)
                .unwrap_or_else(|e| panic!("`{name}` did not compile: {e}"));
            assert!(
                !triton_ktir::text::print::print(&module).trim().is_empty(),
                "`{name}` printed an empty module"
            );
            if sdsc_skip_of(name).is_some() {
                skipped.push(name);
                continue;
            }
            let node = triton_ktir_superdsc::node_for(&module, program_of(name))
                .unwrap_or_else(|e| panic!("`{name}` did not mint a node: {e}"));
            match emit_sdsc(name, &node) {
                Ok(lines) => assert!(!lines.is_empty(), "`{name}` emitted no ops"),
                Err(reason) => refused.push((name, reason)),
            }
        }
        let names: Vec<&str> = refused.iter().map(|(n, _)| *n).collect();
        let expected: Vec<&str> = EXPECTED_REFUSALS.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names, expected,
            "the kernels the door refuses moved — refusals: {refused:#?}"
        );
        for ((name, reason), (_, why)) in refused.iter().zip(EXPECTED_REFUSALS) {
            assert!(
                reason.contains(why),
                "`{name}` is refused, but not for the named reason ({why:?}): {reason}"
            );
        }
        skipped.sort_unstable();
        assert_eq!(
            skipped,
            ["moe_prefill_fwd", "rope_fwd"],
            "the named skips moved"
        );
    }

    #[test]
    #[ignore = "the LegalizeTypes byte-identity proof driver: dumps every production \
                kernel's post-to_ktir module text and asserts nothing about the numbers — \
                the proof is the diff of two runs (see the module docs)"]
    fn dump_production_ktir() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/spyre-ktir-dump");
        std::fs::create_dir_all(&dir).expect("create the dump dir");
        for (name, src, spec, grid) in entries() {
            let module = compile_kernel(src, &spec, &grid)
                .unwrap_or_else(|e| panic!("`{name}` did not compile: {e}"));
            let text = triton_ktir::text::print::print(&module);
            assert!(
                !text.trim().is_empty(),
                "`{name}` printed an empty module — a dump of nothing proves nothing"
            );
            let path = dir.join(format!("{name}.ktir"));
            std::fs::write(&path, &text)
                .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
            eprintln!(
                "dumped {name} -> {} ({} lines)",
                path.display(),
                text.lines().count()
            );

            // THE SDSC LEG — the emitted-descriptor half of the same proof: the grid-[B]
            // fix changes `Region`/`windowed_region`/the mint, so the byte-identity bar
            // applies to what the doors EMIT, not only to the module text. Same law:
            // the diff of two runs is the proof; a named skip (`sdsc_skip_of`) is the
            // only kernel without an `.sdsc.jsonl`, and every other kernel must lower.
            match sdsc_skip_of(name) {
                Some(reason) => {
                    eprintln!("SDSC-SKIP {name}: {reason}");
                }
                None => {
                    let node = triton_ktir_superdsc::node_for(&module, program_of(name))
                        .unwrap_or_else(|e| panic!("`{name}` did not mint a node: {e}"));
                    let sdsc_path = dir.join(format!("{name}.sdsc.jsonl"));
                    match emit_sdsc(name, &node) {
                        Ok(lines) => {
                            std::fs::write(&sdsc_path, format!("{}\n", lines.join("\n")))
                                .unwrap_or_else(|e| panic!("write {}: {e}", sdsc_path.display()));
                            eprintln!(
                                "dumped {name} -> {} ({} ops)",
                                sdsc_path.display(),
                                lines.len()
                            );
                        }
                        // ⭐ A KERNEL THE DOOR REFUSES IS A NAMED SKIP, CARRIED AS DATA — the
                        // driver mirrors what the production door lowers and NOTHING wider
                        // (auditor ruling 2026-10-27: never fix the door to suit the driver).
                        // The refusal is the door's own message, written as the kernel's one
                        // `.sdsc.jsonl` line, so the before/after diff still sees it: a kernel
                        // that flips refused↔emitted, or whose refusal reason moves, is a diff.
                        Err(reason) => {
                            std::fs::write(
                                &sdsc_path,
                                format!("{{\"refused\": {}}}\n", serde_json::json!(reason)),
                            )
                            .unwrap_or_else(|e| panic!("write {}: {e}", sdsc_path.display()));
                            eprintln!("SDSC-REFUSED {name}: {reason}");
                        }
                    }
                }
            }
        }
    }
}

/// ⭐ THE PAGE WALK ON THE CARD — spyre-inference's page walk at granite-3.1-2b's own pool (2048 pages of
/// [`SchedulerBlockTokens::REFERENCE`] slots, 32 query heads over 8 kv heads at head dim 64), through the card's walk lowering
/// (`whole_function::lower_planned`): the loop becomes ONE body built at trip 0 that the card relaunches
/// once per trip, and every fact of that relaunch is read off the program.
#[cfg(test)]
mod walk_on_the_card {
    use super::*;
    use ktir_superdsc::emit::loop_fold::{WalkTrips, flatten};

    fn walk(mq: i128, blocks: i128) -> KtirNode {
        walk_at(mq, blocks, 64)
    }

    /// [`walk`] at head dim `hd`.
    fn walk_at(mq: i128, blocks: i128, hd: i128) -> KtirNode {
        walk_over::<ktir_superdsc::superdsc_opspec::Fp16>(
            mq as u32,
            blocks as u32,
            hd as u32,
            8,
            2048,
        )
    }

    /// [`walk_at`] at `kv_heads` kv heads of four query heads each, its pools held at `DF` and
    /// viewed as `pages` pages.
    fn walk_over<DF: DataFormat>(
        mq: u32,
        blocks: u32,
        hd: u32,
        kv_heads: u32,
        pages: u32,
    ) -> KtirNode {
        paged_attn_program::<DF>(PagedAttnGeometry {
            seq: if mq == 1 {
                PagedSequence::Decode
            } else {
                PagedSequence::Prefill {
                    padded_query_len: TokenRows::new(nz(mq)),
                }
            },
            rows: TokenRows::new(nz(mq)),
            heads: HeadGeometry::new(
                QueryHeads::new(4 * kv_heads),
                KvHeads::new(kv_heads),
                HeadDim::new(hd),
                RotDim::new(hd),
                BlockSize::new(SchedulerBlockTokens::REFERENCE.get()),
            ),
            block: SchedulerBlockTokens::REFERENCE,
            pages: ContextPages::new(nz(pages)),
            blocks: WalkBlocks::new(nz(blocks)),
            scale: AttnScale::new(0.125),
        })
        .expect("the walk mints")
    }

    /// ⭐ A PROMPT TRIP OF FOUR PAGES ([`TripWalk`]) — at tp/4's two kv heads, a 512-row chunk
    /// walks its pages four at a time: each kv head's four pages gathered in one op, their Kᵀ side
    /// by side (the batched transpose's blocks, no byte moved) and their V merged by stick runs, so
    /// the trip is today's page body over 512 keys — its softmax state and output rescale paid once
    /// for the four pages. 30 descriptors a trip of four pages, against the page walk's 20 a page.
    /// The mask tile moves the same `P · 128` B a trip: the trip's tile is its pages' tiles side by
    /// side, so its stick-major rows are the chunk's own.
    #[test]
    fn a_prompt_trip_of_four_pages_runs_the_page_body_over_its_four_pages() {
        for (kv, trips, body_ops) in [(2u32, 2u32, 30usize), (8, 8, 20)] {
            let node = walk_over::<ktir_superdsc::superdsc_opspec::Fp16>(512, 8, 128, kv, 64);
            let flat = flatten(&node)
                .expect("the walk flattens")
                .expect("a multi-trip walk states its loop");
            assert_eq!(flat.fold.trips, trips, "kv={kv}");
            assert_eq!(flat.fold.step_bytes, 512 * 128, "kv={kv}");
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("kv={kv}: the walk lowers: {}", e.message));
            let body: Vec<&str> = ops
                .iter()
                .filter(|e| e.walk.is_some())
                .map(|e| e.op_name.as_str())
                .collect();
            assert_eq!(body.len(), body_ops, "kv={kv}: {body:?}");
            let count = |p: &str| body.iter().filter(|n| n.starts_with(p)).count();
            assert_eq!(
                (count("gather"), count("transpose"), count("bmm")),
                (2, 1, 2),
                "kv={kv}: one gather each of K and V, one Kᵀ, the two products"
            );
            assert_eq!(
                count("merge"),
                if kv == 2 { 4 } else { 0 },
                "kv={kv}: V's pages merged one stick column of a kv head at a time"
            );
        }
    }

    /// ⭐ A HEAD WIDER THAN [`TripWalk::TRIP_HEAD`] WALKS A PAGE A TRIP — gemma-4's 512-wide global
    /// head at one kv head would trip at eight pages; it walks one, as before the trip law. Two sticks
    /// still trips.
    #[test]
    fn a_head_wider_than_two_sticks_walks_a_page_a_trip() {
        for (hd, trips) in [(512u32, 16u32), (256, 16), (128, 2)] {
            let node = walk_over::<ktir_superdsc::superdsc_opspec::Fp16>(512, 16, hd, 1, 64);
            let flat = flatten(&node)
                .expect("the walk flattens")
                .expect("a multi-trip walk states its loop");
            assert_eq!(flat.fold.trips, trips, "hd={hd}");
        }
    }

    /// ⭐ ONE TRIP OF FOUR PAGES — a first 512-row chunk's walk is its own four pages, one trip, and
    /// a short chunk's too: the walk states no loop to relaunch, and the trip lowers straight-line
    /// and writes the output.
    #[test]
    fn a_one_trip_walk_of_four_pages_lowers_straight_line() {
        for mq in [512u32, 64, 7] {
            let node = walk_over::<ktir_superdsc::superdsc_opspec::Fp16>(mq, 4, 128, 2, 64);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq}: the one-trip walk lowers: {}", e.message));
            assert!(
                ops.iter().all(|e| e.walk.is_none()),
                "mq={mq}: one trip relaunches nothing"
            );
            let out = ktir_superdsc::place::act_name((node.bindings.len() - 1) as u32);
            assert!(
                ops.iter().any(|e| e
                    .arg_bindings
                    .iter()
                    .any(|a| !a.is_input && a.buffer == out)),
                "mq={mq}: some op writes the stored output {out}"
            );
        }
    }

    /// ⭐ A PROMPT CHUNK UNDER TRITON'S SCATTER FLOOR WRITES ITS OUTPUT. Under 8 query rows the
    /// prefill kernel stores its attention as the tile at the first row the index names
    /// (`out_tile.store([first, 0], attn)`), not by a scatter; the lowering must still write `out`.
    #[test]
    fn a_short_prompt_chunk_writes_its_output() {
        for (mq, blocks, hd) in [(7i128, 1i128, 64i128), (7, 4, 64), (3, 1, 128), (64, 1, 64)] {
            let node = walk_at(mq, blocks, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq} blocks={blocks} hd={hd}: {}", e.message));
            let out = ktir_superdsc::place::act_name((node.bindings.len() - 1) as u32);
            assert!(
                ops.iter().any(|e| e
                    .arg_bindings
                    .iter()
                    .any(|a| !a.is_input && a.buffer == out)),
                "mq={mq} blocks={blocks} hd={hd}: some op writes the stored output {out}"
            );
        }
    }

    /// ⭐⭐ THE DECODE TRIP IN torch-spyre's FORM — its compiled program's, at head dim 64 and 128: one
    /// kv head a core for every op of the trip, the page's Kᵀ re-laid by ONE all-heads restickify, the
    /// scores and the value product each ONE all-heads contraction, and the kernels, the scores and
    /// the probabilities all in each core's LX, beside the carried accumulator.
    #[test]
    fn the_decode_trip_runs_one_kv_head_a_core_in_lx() {
        for hd in [64, 128] {
            the_decode_trip_runs_one_kv_head_a_core_in_lx_at(hd);
        }
    }

    fn the_decode_trip_runs_one_kv_head_a_core_in_lx_at(hd: i128) {
        let node = walk_at(1, 4, hd);
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the walk lowers: {}", e.message));
        let named = |prefix: &str| -> Vec<
            &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
        > {
            ops.iter()
                .filter(|e| e.op_name.starts_with(prefix))
                .collect()
        };
        let lx = |name: &str| layout.lx_core_local(name);
        let bmms = named("bmm");
        assert_eq!(
            bmms.iter()
                .map(|e| e.op_name.as_str())
                .collect::<Vec<_>>()
                .len(),
            2,
            "hd={hd}: the scores and the value product, one all-heads contraction each: {:?}",
            bmms.iter().map(|e| &e.op_name).collect::<Vec<_>>()
        );
        assert_eq!(
            named("transpose").len(),
            1,
            "hd={hd}: one all-heads restickify"
        );
        for e in &bmms {
            assert!(e.walk.is_some(), "hd={hd} {}: on every trip", e.op_name);
            let [_, kernel, out] = e.arg_bindings.as_slice() else {
                panic!("{}: activation, kernel, output", e.op_name);
            };
            assert!(
                lx(&kernel.buffer),
                "hd={hd} {}: its kernel in LX",
                e.op_name
            );
            assert!(lx(&out.buffer), "hd={hd} {}: its product in LX", e.op_name);
        }
        // The trip's per-row columns — the scores' row max, the carried running max and the row
        // sum — are in LX too: a reduction writes each core's rows one stick a row, and the ops
        // reading them broadcast across the page read the same slice.
        for prefix in ["max_o", "maximum_o", "sum_o"] {
            let ops = named(prefix);
            assert!(!ops.is_empty(), "hd={hd}: a {prefix} op");
            for e in ops {
                let out = e.arg_bindings.last().expect("an output");
                assert!(
                    e.walk.is_none() || lx(&out.buffer),
                    "hd={hd} {}: its column in LX",
                    e.op_name
                );
            }
        }
        // ⭐ AND EVERY VALUE THE TRIP COMPUTES, as the reference's trip keeps every one in LX: the mask
        // add runs a stick plane at a time, and each plane of a core's rows sits in its own slice.
        // Only the page's index run, gathered through the position table, is read from HBM.
        for e in ops
            .iter()
            .filter(|e| e.walk.is_some() && !e.op_name.starts_with("gather_run"))
        {
            let out = e.arg_bindings.last().expect("an output");
            assert!(
                lx(&out.buffer),
                "hd={hd} {}: writes t{} outside LX",
                e.op_name,
                out.buffer
            );
        }
    }

    /// ⭐ THE SCRATCHPAD PLAN ON THE DECODE WALK — torch-spyre's LX planning: the carried output
    /// accumulator lives in each core's LX across the whole walk (seeded before it, accumulated by
    /// every trip, divided after it).
    #[test]
    fn the_decode_walk_keeps_its_accumulator_in_lx() {
        for hd in [64, 128] {
            let node = walk_at(1, 4, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("hd {hd}: the walk lowers: {}", e.message));
            let lx = |name: &str| layout.lx_core_local(name);
            let div = ops
                .iter()
                .find(|e| e.op_name.starts_with("realdiv"))
                .expect("the output's division");
            let acc = div.arg_bindings[0].buffer.as_str();
            assert!(lx(acc), "hd {hd}: the accumulator {acc} is core-local");
            let touching: Vec<_> = ops
                .iter()
                .filter(|e| e.arg_bindings.iter().any(|a| a.buffer == acc))
                .collect();
            assert!(
                touching
                    .iter()
                    .any(|e| e.walk.is_none() && e.op_name.starts_with("fill")),
                "hd {hd}: {acc} is seeded before the walk"
            );
            assert!(
                touching.iter().any(|e| e.walk.is_some()),
                "hd {hd}: {acc} is accumulated on every trip"
            );
        }
    }

    /// `batched_decode_head_major` at granite's geometry over its 2048-page pool: `seqs` sequences
    /// walking `walk` blocks, at the chunking a decode batch rung states.
    fn batched_walk(seqs: u32, walk: u32) -> (KtirNode, BatchChunking) {
        batched_walk_at(seqs, walk, 64)
    }

    /// [`batched_walk`] at head dim `hd`.
    fn batched_walk_at(seqs: u32, walk: u32, hd: u32) -> (KtirNode, BatchChunking) {
        batched_walk_heads(seqs, walk, hd, 8, 4)
    }

    /// [`batched_walk_at`] at `kv_heads` kv heads of `group` query heads each — a tensor-parallel
    /// rank's share of the attention.
    fn batched_walk_heads(
        seqs: u32,
        walk: u32,
        hd: u32,
        kv_heads: u32,
        group: u32,
    ) -> (KtirNode, BatchChunking) {
        batched_walk_over::<ktir_superdsc::superdsc_opspec::Fp16>(
            seqs, walk, hd, kv_heads, group, 2048,
        )
    }

    /// [`batched_walk_heads`] with its pools held at `DF` and viewed as `pages` pages.
    fn batched_walk_over<DF: DataFormat>(
        seqs: u32,
        walk: u32,
        hd: u32,
        kv_heads: u32,
        group: u32,
        pages: u32,
    ) -> (KtirNode, BatchChunking) {
        let c = BatchChunking::of(
            seqs,
            walk,
            KvHeads::new(kv_heads),
            kv_heads * group * hd,
            HeadDim::new(hd),
        );
        let node = batched_decode_program::<DF>(BatchedDecodeGeometry {
            rows: TokenRows::new(nz(seqs)),
            heads: HeadGeometry::new(
                QueryHeads::new(kv_heads * group),
                KvHeads::new(kv_heads),
                HeadDim::new(hd),
                RotDim::new(hd),
                BlockSize::new(SchedulerBlockTokens::REFERENCE.get()),
            ),
            block: SchedulerBlockTokens::REFERENCE,
            pages: ContextPages::new(nz(pages)),
            chunking: c,
            scale: AttnScale::new(0.125),
        })
        .expect("the batched walk mints");
        (node, c)
    }

    /// A decode batch's walk relaunches its chunk body once per chunk: its trips are the
    /// chunks, and ONE trip moves the chunk's mask tile — `entries · kv heads` one-stick rows of the
    /// stick-major stack — which is the one shift a relaunch applies (the chunk's page ids pitched
    /// to it). The body is one contiguous run of descriptors, one launch group.
    #[test]
    fn a_decode_batch_relaunches_its_chunk_body_once_per_chunk() {
        let (node, c) = batched_walk(4, 64);
        assert_eq!(
            (c.blocks_per_chunk, c.num_chunks),
            (8, 8),
            "4 sequences over 64 blocks"
        );
        let flat = flatten(&node)
            .expect("the walk flattens")
            .expect("a multi-chunk walk states its loop");
        assert_eq!(flat.fold.trips, c.num_chunks);
        assert_eq!(flat.fold.step_bytes, c.entries() * 128);
        assert_eq!(
            flat.fold.carried.len(),
            3,
            "each block slot's running max, sum and output"
        );
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the batched walk lowers: {}", e.message));
        let marked: Vec<usize> = (0..ops.len()).filter(|&i| ops[i].walk.is_some()).collect();
        let (first, last) = (marked[0], *marked.last().expect("a body"));
        assert_eq!(
            marked.len(),
            last - first + 1,
            "the body's descriptors are one contiguous run — one launch group"
        );
        for e in &ops[first..=last] {
            assert_eq!(
                e.walk,
                Some(WalkTrips {
                    trips: c.num_chunks,
                    step_bytes: c.entries() * 128
                }),
                "{}",
                e.op_name
            );
            assert!(e.kv_page_fold && e.kv_gathered, "{}", e.op_name);
        }
    }

    /// ⭐ A DECODE BATCH LOWERS AT EVERY RUNG SHAPE THE BAKE ASKS FOR — two sequences to thirty-two,
    /// one chunk to many, at head dim 64 and at 128 (granite-3.1-8b, its query rows split into head
    /// rows of two sticks) — its body marked for the relaunch exactly when the walk loops. The widest
    /// rung's one-page walk (32 sequences, one chunk of one block slot) is the one a bake used to skip.
    #[test]
    fn a_decode_batch_lowers_at_every_rung_shape() {
        for hd in [64, 128] {
            for (seqs, walk) in [
                (1, 1),
                (1, 64),
                (1, 2048),
                (2, 1),
                (2, 64),
                (32, 1),
                (32, 64),
                (4, 2048),
            ] {
                let at = format!("{seqs} sequences over {walk} blocks at head dim {hd}");
                let (node, c) = batched_walk_at(seqs, walk, hd);
                let layout = triton_ktir_superdsc::layout::for_node(&node)
                    .unwrap_or_else(|e| panic!("{at}: {e:?}"));
                allocate_paged_cache(&node, &layout).expect("the cache allocates");
                let mut sym = 0i64;
                let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                    ktir_superdsc::collective::TpWorld<1>,
                >(
                    &node,
                    Some(&layout),
                    &mut sym,
                    &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                )
                .unwrap_or_else(|e| panic!("{at}: {}", e.message));
                assert_eq!(
                    ops.iter().any(|e| e.walk.is_some()),
                    c.num_chunks > 1,
                    "{at}"
                );
            }
        }
    }

    /// ⭐ A DECODE BATCH LOWERS AT EVERY TENSOR-PARALLEL RANK'S SHARE of granite's 8 kv heads of 4
    /// query heads — tp/2's 4 kv heads, tp/4's 2, tp/8's 1 — at both head dims and the rung shapes
    /// a bake asks for: a rank's attention is the same kernel over fewer heads, and every world's
    /// must reach the card.
    #[test]
    fn a_decode_batch_lowers_at_every_ranks_head_share() {
        for kv_heads in [8u32, 4, 2, 1] {
            for hd in [64, 128] {
                for (seqs, walk) in [(1, 1), (1, 64), (1, 2048), (4, 64), (32, 1)] {
                    let at = format!(
                        "{kv_heads} kv heads, {seqs} sequences over {walk} blocks at hd {hd}"
                    );
                    let (node, _) = batched_walk_heads(seqs, walk, hd, kv_heads, 4);
                    let layout = triton_ktir_superdsc::layout::for_node(&node)
                        .unwrap_or_else(|e| panic!("{at}: {e:?}"));
                    allocate_paged_cache(&node, &layout).expect("the cache allocates");
                    let mut sym = 0i64;
                    ktir_superdsc::emit::whole_function::lower_planned::<
                        ktir_superdsc::collective::TpWorld<1>,
                    >(
                        &node,
                        Some(&layout),
                        &mut sym,
                        &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                    )
                    .unwrap_or_else(|e| panic!("{at}: {}", e.message));
                }
            }
        }
    }

    /// ⛔ `BatchChunking::of` IS TOTAL over its bare counts — `seqs` divides in it, so a zero would be
    /// a panic inside a `const` evaluation at BAKE rather than a wrong answer a test could catch.
    /// (Its kv heads and head width are the model facts' positive types, so a zero there is no
    /// value at all.)
    #[test]
    fn the_chunking_is_total_at_zero_counts() {
        for (seqs, blocks, nkvh, q_width, head_size) in [
            (0u32, 4u32, 8u32, 2048u32, 64u32),
            (0, 0, 1, 0, 64),
            (1, 0, 8, 2048, 64),
            (1, 1, 1, 0, 64),
        ] {
            let c = BatchChunking::of(
                seqs,
                blocks,
                KvHeads::new(nkvh),
                q_width,
                HeadDim::new(head_size),
            );
            assert!(
                c.seqs >= 1 && c.blocks_per_chunk >= 1 && c.rows_per_page >= 1,
                "of({seqs}, {blocks}, {nkvh}) = {c:?}"
            );
            // `entries` and `index_rows` multiply those, so they are non-zero too — the extents
            // every caller sizes a placement and an index table by.
            assert!(c.entries() >= 1 && c.index_rows() >= 1, "{c:?}");
        }
        // And the real geometries are untouched by the clamps.
        let granite =
            |seqs, blocks| BatchChunking::of(seqs, blocks, KvHeads::new(8), 2048, HeadDim::new(64));
        assert_eq!(
            granite(1, 128),
            BatchChunking {
                seqs: 1,
                blocks_per_chunk: 32,
                num_chunks: 4,
                rows_per_page: 1
            }
        );
        assert_eq!(granite(2, 1).rows_per_page, 8, "under the floor");
    }

    /// ⭐ A BATCH CHUNK FITS ONLY A POOL LARGER THAN IT — a chunk gathers fewer pages than the pool
    /// holds or its gather of the whole pool faults the card (torch-spyre#4033): [`chunk_fits_pool`]
    /// is false at the pool's own count, true one page past it.
    #[test]
    fn a_batch_chunk_fits_only_a_pool_larger_than_it() {
        // The `batched_walk_heads` shapes: granite's geometry and its rank shares, over the
        // walk lengths the batch rungs bake.
        for (seqs, walk, hd, kv_heads, group) in [
            (4u32, 64u32, 64u32, 8u32, 4u32),
            (1, 128, 64, 8, 4),
            (32, 1, 64, 8, 4),
            (4, 64, 128, 4, 8),
        ] {
            let c = BatchChunking::of(
                seqs,
                walk,
                KvHeads::new(kv_heads),
                kv_heads * group * hd,
                HeadDim::new(hd),
            );
            assert!(!chunk_fits_pool(&c, c.entries()), "{c:?}");
            assert!(chunk_fits_pool(&c, c.entries() + 1), "{c:?}");
        }
    }

    /// ⛔ A DECODE BATCH GATHERS EACH OF ITS PAGES WHOLE, ONE OP FOR ALL OF THEM — the whole-page
    /// gather over its `J · B` entries, a page a core, never the pieces form. At 128-slot pages a
    /// granite page is 128 KB (2b) or 256 KB (8b), past the one-stick sub-row copy's 64 KB entry, and
    /// a batch's several entries went through it in pieces: the ids doubled, each half-page piece of
    /// every entry landed in a scratch, then copied to the entry's pitch. Two concurrent requests
    /// decoded garbage on the card from their first batched step (bisected: `b82250b17`, 64-slot
    /// pages, coherent; the 128-slot page, which switched 2b onto the pieces, first bad).
    ///
    /// A chunk of fewer than 8 pages (two sequences' one block each) gathers its pages' kv heads, a
    /// head a core — still each page whole, and spyre-inference's own one block slot.
    #[test]
    fn a_decode_batch_gathers_each_page_whole() {
        for (seqs, walk, hd, rows_per_page) in [
            (2u32, 1u32, 64u32, 8u32),
            (2, 1, 128, 8),
            (8, 1, 64, 1),
            (4, 4, 128, 1),
        ] {
            let (node, c) = batched_walk_at(seqs, walk, hd);
            assert_eq!(
                (c.blocks_per_chunk, c.rows_per_page),
                ((32 / seqs).min(walk), rows_per_page),
                "B={seqs} walk={walk}: spyre-inference's block slots"
            );
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("the batch lowers: {}", e.message));
            let at = format!("B={seqs} hd={hd}");
            assert!(
                ops.iter()
                    .all(|e| !e.op_name.starts_with("pieces")
                        && !e.op_name.starts_with("addi32toi32")),
                "{at}: no piece copy and no scaled index"
            );
            // The query rows' gathers are named a stick column (`gather{c}_..`) or a run of rows.
            let pages: Vec<_> = ops
                .iter()
                .filter(|e| e.op_name.starts_with("gather_o"))
                .collect();
            assert_eq!(
                pages.len(),
                2,
                "{at}: one gather for the K pages, one for the V pages"
            );
            for e in pages {
                let split = serde_json::to_value(e.op.as_ref().expect("a descriptor"))
                    .expect("json")["numWkSlicesPerDim_"]
                    .clone();
                assert_eq!(
                    split["mb"],
                    c.index_rows(),
                    "{at} {}: a page (or a page's kv head) a core over the chunk's {} index rows",
                    e.op_name,
                    c.index_rows()
                );
            }
        }
    }

    /// ⭐⭐ A DECODE BATCH's CHUNK IN THE DECODE TRIP's FORM — the kernel spyre-inference serves every
    /// decode with (`batched_decode_head_major`, one sequence included). A chunk's `J · B · KV` page
    /// blocks are the trip's batch: its K and V pages each gathered in ONE op (a page a core), Kᵀ
    /// laid by one all-blocks restickify, the scores and the value product each ONE contraction over
    /// every block, and the softmax between them — as many consecutive blocks a core as divide over
    /// the 32 (8 at 256 blocks). 22 ops a chunk, from ~800 one block at a time.
    #[test]
    fn a_decode_batch_chunk_runs_in_the_decode_trips_form() {
        for hd in [64, 128] {
            for seqs in [1, 4] {
                let at = format!("{seqs} sequences over 128 blocks at head dim {hd}");
                let (node, c) = batched_walk_at(seqs, 128, hd);
                let blocks = c.index_rows() * 8 / c.rows_per_page;
                let layout =
                    triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
                allocate_paged_cache(&node, &layout).expect("the cache allocates");
                let mut sym = 0i64;
                let ops = ktir_superdsc::emit::whole_function::lower_planned(
                    &node,
                    Some(&layout),
                    &mut sym,
                    &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                )
                .unwrap_or_else(|e| panic!("{at}: {}", e.message));
                let body: Vec<_> = ops.iter().filter(|e| e.walk.is_some()).collect();
                assert_eq!(body.len(), 22, "{at}: the chunk's ops");
                let named = |prefix: &str| -> Vec<
                    &&ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
                > {
                    body.iter()
                        .filter(|e| e.op_name.starts_with(prefix))
                        .collect()
                };
                assert_eq!(
                    named("gather").len(),
                    2,
                    "{at}: the K and the V pages, one op each"
                );
                let split =
                    |e: &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>| {
                        serde_json::to_value(e.op.as_ref().expect("a descriptor")).expect("json")
                        ["numWkSlicesPerDim_"]
                        .clone()
                    };
                let bmms = named("bmm");
                assert_eq!(bmms.len(), 2, "{at}: the scores and the value product");
                for e in bmms {
                    assert_eq!(
                        split(e)["x"],
                        serde_json::json!(ktir_superdsc::work::core_split(blocks, 32)),
                        "{at} {}: every block, over the cores",
                        e.op_name
                    );
                }
                assert_eq!(
                    named("transpose").len(),
                    1,
                    "{at}: one all-blocks restickify"
                );
            }
        }
    }

    /// ⭐ A DECODE BATCH'S CARRIED STATE LIVES IN LX — the running maximum, the running sum and the
    /// output accumulator each core keeps across the walk, as torch-spyre's compiled walk keeps all
    /// three. Every walk op that writes a carried value writes it core-locally.
    #[test]
    fn a_decode_batch_keeps_its_carried_state_in_lx() {
        for (seqs, walk, hd) in [
            (1u32, 128u32, 64u32),
            (4, 128, 64),
            (1, 128, 128),
            (4, 64, 128),
        ] {
            let (node, _) = batched_walk_at(seqs, walk, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("the batch lowers: {}", e.message));
            let at = format!("B={seqs} walk={walk} hd={hd}");
            // The walk's carried buffers: what a trip writes that a seed before the walk filled.
            let filled: Vec<String> = ops
                .iter()
                .filter(|e| e.walk.is_none() && e.op_name.starts_with("fill_o"))
                .filter_map(|e| e.arg_bindings.last().map(|a| a.buffer.clone()))
                .collect();
            let seeded: Vec<String> = filled
                .into_iter()
                .filter(|b| {
                    ops.iter()
                        .filter(|e| e.walk.is_some())
                        .any(|e| e.arg_bindings.iter().any(|a| !a.is_input && a.buffer == *b))
                })
                .collect();
            assert_eq!(
                seeded.len(),
                3,
                "{at}: max, sum and output carried: {seeded:?}"
            );
            let spilled: Vec<String> = ops
                .iter()
                .filter(|e| e.walk.is_some())
                .flat_map(|e| {
                    e.arg_bindings
                        .iter()
                        .filter(|a| seeded.contains(&a.buffer))
                        .filter(|a| !layout.lx_core_local(&a.buffer))
                        .map(move |a| format!("{} {}", e.op_name, a.buffer))
                })
                .collect();
            assert!(
                spilled.is_empty(),
                "{at}: carried state outside LX: {spilled:?}"
            );
        }
    }

    /// ⭐ A DECODE BATCH'S SLOT MERGE STAYS IN LX — the merged sum and output its `J` block slots fold
    /// into after the walk, read and rewritten by every one of the `J - 1` combines and then read by
    /// the normalising divide. The merge leaves `B · KV · G` query rows, fewer than the walk's blocks
    /// at one or two kv heads a rank, and the divide splits those rows as the combines do — whole
    /// rows a core ([`ktir_superdsc::work::row_groups`]) — so the plan keeps the merge core-local.
    #[test]
    fn a_decode_batch_keeps_its_slot_merge_in_lx() {
        for (hd, kv_heads, group) in [
            (256u32, 1u32, 16u32),
            (512, 1, 16),
            (256, 2, 8),
            (128, 8, 4),
        ] {
            let (node, c) = batched_walk_heads(1, 128, hd, kv_heads, group);
            let at = format!("hd={hd} kv={kv_heads} group={group}");
            assert!(c.num_chunks > 1, "{at}: the slots merge after the walk");
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("{at}: the batch lowers: {}", e.message));
            let merged: Vec<&str> = ops
                .iter()
                .filter(|e| e.walk.is_none() && e.op_name.starts_with("add"))
                .flat_map(|e| e.arg_bindings.iter().filter(|a| !a.is_input))
                .map(|a| a.buffer.as_str())
                .collect();
            assert!(!merged.is_empty(), "{at}: the slots merge by combines");
            let spilled: Vec<&str> = merged
                .into_iter()
                .filter(|b| !layout.lx_core_local(b))
                .collect();
            assert!(
                spilled.is_empty(),
                "{at}: the slot merge outside LX: {spilled:?}"
            );
        }
    }

    /// ⭐ THE LEADING-AXIS MAXIMUM FOLDS BY HALVING — `log₂ J` ops, not `J - 1`. A decode batch's
    /// one-chunk arm shares one maximum across its `J` block slots (`torch.amax(..., dim=0)`), and
    /// the card's reduce folds only along the stick, so the fold is a chain of combines; folding the
    /// first half against the second makes that chain `log₂ J` levels of half the windows each — the
    /// same elements, the same answer (`max` reassociates EXACTLY), 5 ops instead of 31 at `J = 32`.
    ///
    /// Counted against the `J = 1` lowering, where the fold is skipped entirely, so the kernel's own
    /// non-fold maximums (its `finfo.min` clamp, its rescale) cancel out of both sides.
    ///
    /// ⛔ THE SUM FOLDS KEEP WALKING, and the last assertion says what lifts that rather than
    /// blessing the walk: fp16 addition does not reassociate and nothing local executes these
    /// descriptors, so a sum tree is an unverified re-rounding — and so is the walk, since which
    /// order torch-spyre's compiled program sums in is not known here. The walk is the incumbent,
    /// not the reference; only a card run holding a new order to spyre-inference's own output
    /// settles it.
    #[test]
    fn the_leading_axis_maximum_folds_by_halving() {
        for hd in [64, 128] {
            for seqs in [1u32, 2] {
                let count = |walk: u32, prefix: &str| -> u32 {
                    let (node, _) = batched_walk_at(seqs, walk, hd);
                    let layout =
                        triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
                    allocate_paged_cache(&node, &layout).expect("the cache allocates");
                    let mut sym = 0i64;
                    let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                        ktir_superdsc::collective::TpWorld<1>,
                    >(
                        &node,
                        Some(&layout),
                        &mut sym,
                        &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                    )
                    .unwrap_or_else(|e| panic!("B={seqs} walk={walk} hd={hd}: {}", e.message));
                    ops.iter().filter(|e| e.op_name.starts_with(prefix)).count() as u32
                };
                // `J = 1`: no fold at all, so this is the kernel's own non-fold maximums.
                let base = count(1, "maximum");
                for slots in [4u32, 16, 32 / seqs] {
                    let at = format!("B={seqs} J={slots} hd={hd}");
                    let (_, c) = batched_walk_at(seqs, slots, hd);
                    assert_eq!(
                        (c.blocks_per_chunk, c.num_chunks),
                        (slots, 1),
                        "{at}: the one-chunk arm"
                    );
                    let levels = slots.trailing_zeros();
                    assert_eq!(
                        count(slots, "maximum") - base,
                        levels,
                        "{at}: the slot maximum folds in {levels} level(s), where the walk would \
                         take {}",
                        slots - 1
                    );
                    // ⛔ THE SUM FOLDS STILL WALK, AND NOT BECAUSE THE WALK IS THE FAITHFUL ORDER.
                    // Two of them (the running sum and the carried output), one op a window, so at
                    // least `2·(J-1)` adds survive. WHAT LIFTS THIS: a card run that holds a sum
                    // tree to spyre-inference's own output. Until then a tree is an UNVERIFIED
                    // re-rounding — fp16 addition does not reassociate and nothing but the card
                    // executes these descriptors — and so is the walk: which order torch-spyre's
                    // compiled program sums in is NOT known here (our `.scratch/torch_ref` capture
                    // holds 6 of its 28 descriptors and the reductions are not among them). The walk
                    // is the INCUMBENT, not the reference; this assertion pins "do not change the
                    // summation order without card evidence", in either direction.
                    assert!(
                        count(slots, "add") >= 2 * (slots - 1),
                        "{at}: the sum folds changed shape ({} adds for {slots} slots). Lift this \
                         only with a card run holding the new order to spyre-inference's own \
                         output — fp16 addition re-rounds and nothing local executes these \
                         descriptors, so neither order is verified here",
                        count(slots, "add")
                    );
                }
            }
        }
    }

    /// ⛔ A DECODE BATCH LAYS ITS PROBABILITIES OUT AS BLOCKS ONE RUN A CORE. At 128-slot pages a
    /// probability row is two sticks, and the value contraction reads it as `J · B · KV` blocks of
    /// `G` rows: one stick-run copy a plane, a run a block. Past 32 blocks one copy hands a core
    /// several runs, stepped by the run's device-extent pitch, a stride no copy on the card has run
    /// with; the runs go out 32 an op instead, so every core copies one run. Two sequences over four
    /// blocks, or eight over one, are 64 blocks (two ops a plane); two over one gather a kv head a
    /// core and read the probabilities with no relayout at all.
    /// ⭐ A BATCH OF ONE WRITES ITS ATTENTION TO THE OUTPUT IT STORES. One sequence's attention at a
    /// head two sticks wide (granite-3.1-8b) is one `[1, heads·128]` row read from the stick-major
    /// `[kv·group, 128]` blocks, which the lowering lands row-major with one permute. That permute
    /// went into a minted buffer and nothing stored the output parameter: on the card the output
    /// projection read bytes no op had written ("Fraryning000…" from the second token at every
    /// walk). So the permute's destination is the stored output itself, at every batch width and
    /// both head dims.
    #[test]
    fn a_decode_batch_writes_its_attention_to_the_output_it_stores() {
        for (seqs, walk, hd) in [
            (1u32, 1u32, 128u32),
            (1, 64, 128),
            (1, 1, 64),
            (2, 1, 128),
            (2, 4, 64),
        ] {
            let (node, _) = batched_walk_at(seqs, walk, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("the batch lowers: {}", e.message));
            let at = format!("B={seqs} walk={walk} hd={hd}");
            // `out` is the kernel's last parameter.
            let out = ktir_superdsc::place::act_name((node.bindings.len() - 1) as u32);
            assert!(
                ops.iter().any(|e| e
                    .arg_bindings
                    .iter()
                    .any(|a| !a.is_input && a.buffer == out)),
                "{at}: some op writes the stored output {out}; writers: {:?}",
                ops.iter()
                    .filter(|e| e.op_name.starts_with("permute"))
                    .map(|e| (
                        e.op_name.clone(),
                        e.arg_bindings
                            .iter()
                            .filter(|a| !a.is_input)
                            .map(|a| a.buffer.clone())
                            .collect::<Vec<_>>()
                    ))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// ⭐ A DECODE BATCH'S QUERY TABLE IS RELAID FROM THE QUERY'S OWN FRAME. Folded under Triton's
    /// gather floor, the kernel reads the `[tokens, heads·hd]` query as `[tokens·kv, heads·hd/kv]`
    /// rows; stick-major on the card those are different bytes, and the producer wrote the query's
    /// own. Card-measured (granite-3.1-2b, two short requests): the table permuted as if the bytes
    /// were the view's (`[16, 256]`) equalled the query read in the wrong frame to the last bit, and
    /// both replies decoded garbage. So the permute's rows are the query's own (two), and one row
    /// is its elements in order already, so a batch of one permutes nothing.
    #[test]
    fn a_decode_batch_relays_its_query_from_the_querys_own_frame() {
        for (seqs, walk, hd) in [(2u32, 1u32, 64u32), (1, 1, 64), (2, 4, 64), (2, 1, 128)] {
            let (node, c) = batched_walk_at(seqs, walk, hd);
            let mut layout =
                triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            // Parameter 0 is the query; its producer wrote it `[tokens, heads · hd]`.
            layout.frames.insert(0, [seqs, 32 * hd]);
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("the batch lowers: {}", e.message));
            let at = format!("B={seqs} walk={walk} hd={hd} rows/page={}", c.rows_per_page);
            let reads_query =
                |e: &&ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>| {
                    e.arg_bindings
                        .iter()
                        .any(|a| a.is_input && a.buffer == ktir_superdsc::place::act_name(0))
                };
            let permutes: Vec<_> = ops
                .iter()
                .filter(|e| e.op_name.starts_with("permute"))
                .filter(reads_query)
                .collect();
            if seqs == 1 {
                assert!(
                    permutes.is_empty(),
                    "{at}: one row is its own row-major table"
                );
                continue;
            }
            assert_eq!(permutes.len(), 1, "{at}: one relayout of the query");
            let v =
                serde_json::to_value(permutes[0].op.as_ref().expect("a descriptor")).expect("json");
            let n = &v["dscs_"][0][&permutes[0].op_name]["N_"];
            assert_eq!(
                (n["mb_"].as_u64(), n["y_"].as_u64()),
                (Some(u64::from(seqs)), Some(u64::from(32 * hd / 64))),
                "{at} {}: the query's own rows and sticks",
                permutes[0].op_name
            );
        }
    }

    #[test]
    fn a_decode_batch_lays_its_probabilities_out_one_run_a_core() {
        for (seqs, walk, hd) in [(2u32, 1u32, 64u32), (2, 4, 64), (8, 1, 64), (2, 4, 128)] {
            let (node, c) = batched_walk_at(seqs, walk, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("the batch lowers: {}", e.message));
            let at = format!("B={seqs} walk={walk} hd={hd}");
            let copies: Vec<_> = ops
                .iter()
                .filter(|e| e.op_name.starts_with("heads"))
                .collect();
            // At head dim 64 the probabilities are the walk's only relayout (at 128 the query's
            // two-stick rows go to blocks the same way, and ride the same law). A chunk gathered a
            // kv head a core reads them as the decode trip does, with no relayout at all.
            let blocks = c.entries() * 8;
            if hd == 64 {
                let want = match c.rows_per_page {
                    1 => 2 * blocks.div_ceil(32),
                    _ => 0,
                };
                assert_eq!(
                    copies.len() as u32,
                    want,
                    "{at}: two planes, {blocks} runs 32 an op ({} rows a page)",
                    c.rows_per_page
                );
            }
            for e in copies {
                let v = serde_json::to_value(e.op.as_ref().expect("a descriptor")).expect("json");
                let runs = v["dscs_"][0][&e.op_name]["N_"]["mb_"].clone();
                assert!(
                    runs.as_u64().is_some_and(|r| r <= 32),
                    "{at} {}: {runs} runs",
                    e.op_name
                );
                assert_eq!(
                    v["numWkSlicesPerDim_"]["mb"], runs,
                    "{at} {}: one run a core",
                    e.op_name
                );
            }
        }
    }

    /// One chunk is straight-line: no loop to relaunch, every descriptor once.
    #[test]
    fn a_one_chunk_decode_batch_is_straight_line() {
        let (node, c) = batched_walk(4, 4);
        assert_eq!(c.num_chunks, 1);
        assert!(
            flatten(&node).expect("the walk flattens").is_none(),
            "a single chunk states no loop"
        );
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the one-chunk batch lowers: {}", e.message));
        assert!(ops.iter().all(|e| e.walk.is_none()));
    }

    /// The walk's trips are its blocks, and ONE trip moves the mask tile `[P, block]` — `P` stick rows
    /// of the stick-major stack — and the page index table's row by the same card bytes, which is
    /// the one shift a relaunch applies.
    #[test]
    fn the_walk_relaunches_its_body_once_per_block() {
        for (mq, blocks) in [(1i128, 2048i128), (64, 4)] {
            let node = walk(mq, blocks);
            let flat = flatten(&node)
                .expect("the walk flattens")
                .expect("a multi-block walk states its loop");
            assert_eq!(flat.fold.trips, blocks as u32, "mq={mq}");
            assert_eq!(flat.fold.step_bytes, mq as u32 * 128, "mq={mq}");
            assert_eq!(
                flat.fold.carried.len(),
                3,
                "the running max, sum and output (mq={mq})"
            );
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq}: the walk lowers: {}", e.message));
            let marked: Vec<usize> = (0..ops.len()).filter(|&i| ops[i].walk.is_some()).collect();
            let (first, last) = (marked[0], *marked.last().expect("a body"));
            assert_eq!(
                marked.len(),
                last - first + 1,
                "mq={mq}: the body's descriptors are one contiguous run — one launch group"
            );
            for e in &ops[first..=last] {
                assert_eq!(
                    e.walk,
                    Some(WalkTrips {
                        trips: blocks as u32,
                        step_bytes: mq as u32 * 128
                    }),
                    "mq={mq}: {}",
                    e.op_name
                );
                assert!(e.kv_page_fold && e.kv_gathered, "mq={mq}: {}", e.op_name);
            }
            // The carried buffers are seeded, and the body's constants filled, BEFORE the body (a
            // relaunch shifts the segment the registry constants live in) — beside the query's own
            // `index_select`, which spyre-inference runs before its walk, and a prompt's relayout of
            // those rows query-row-major, the frame its trip runs in (one permute at a head one
            // stick wide), and the query's one `* SCALE`, taken out of the
            // trip so the score tile is not scaled again every page.
            assert!(
                ops[..first]
                    .iter()
                    .all(|e| ["fill", "gather", "permute", "scalarmul"]
                        .iter()
                        .any(|p| e.op_name.starts_with(p))),
                "mq={mq}: only fills, the query's gather, its relayout and its scale precede the body"
            );
            assert_eq!(
                ops[..first]
                    .iter()
                    .filter(|e| e.op_name.starts_with("permute"))
                    .count(),
                usize::from(mq > 1),
                "mq={mq}: a prompt's query rows are laid query-row-major once"
            );
            // The decode walk copies its `kv_row_pool` run against the int32 zero the host stages
            // beside the pool, as it stages every int32 the attention reads — nothing makes it on
            // the card.
            let zero = ktir_superdsc::place::act_name(PagedStepTids::RESERVED.int32_zero);
            assert_eq!(
                ops[first..=last]
                    .iter()
                    .any(|e| e.arg_bindings.iter().any(|a| a.buffer == zero)),
                mq == 1,
                "mq={mq}: the body reads the host-staged int32 zero exactly when the walk chains \
                 `kv_row_pool`"
            );
            assert!(
                ops[..first].iter().any(|e| e.op_name.starts_with("gather")),
                "mq={mq}: the query's rows are gathered through `query_row_index`"
            );
            assert!(
                ops[last + 1..]
                    .iter()
                    .any(|e| e.op_name.starts_with("scatter")),
                "mq={mq}: the output rows are scattered through `query_row_index`"
            );
            assert!(
                ops[first..=last]
                    .iter()
                    .all(|e| !e.op_name.starts_with("fill") && !e.op_name.starts_with("scalarmul")),
                "mq={mq}: the body reads no registry constant"
            );
            assert!(
                ops[first..=last]
                    .iter()
                    .any(|e| e.op_name.starts_with("gather")),
                "mq={mq}: the body gathers its pages"
            );
            assert!(
                ops[last + 1..].iter().all(|e| e.walk.is_none()),
                "mq={mq}: the epilogue runs once"
            );
        }
    }

    /// ⭐ A HEAD TWO STICKS WIDE (granite-3.1-8b's 128): each trip gathers its K page and its V page in
    /// ONE op each, `[KV, BLOCK, 128]` one kv head a core, every head's row-major block landed
    /// stick-major by the gather itself (torch-spyre's compiled page gather: value
    /// `['out','x','mb','y']`, landing `['x','out','mb','y']`) — so nothing in the body re-lays a
    /// page. The query row is permuted once into the stick-major `[KV·G, 128]` before the walk, and
    /// the output back to its `[1, H·128]` row after it, which the scatter then writes.
    #[test]
    fn a_two_stick_head_gathers_each_kv_heads_page_stick_major() {
        let node = walk_at(1, 4, 128);
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the hd128 walk lowers: {}", e.message));
        let pages: Vec<&ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> =
            ops.iter()
                .filter(|e| e.op_name.starts_with("gather_o"))
                .collect();
        assert_eq!(pages.len(), 2, "the K page and the V page, one op each");
        for e in pages {
            assert!(e.walk.is_some(), "{}: on every trip", e.op_name);
            let json = serde_json::to_value(e.op.as_ref().expect("a descriptor")).expect("json");
            let dsc = json["dscs_"][0]
                .as_object()
                .and_then(|m| m.values().next())
                .expect("one dsc");
            assert_eq!(
                dsc["N_"],
                serde_json::json!({"name_": "n", "mb_": 8, "y_": 1, "x_": SchedulerBlockTokens::REFERENCE.get(), "out_": 128}),
                "{}: one [BLOCK, 128] block an entry — the one op's `blocks == 1` case",
                e.op_name
            );
            assert_eq!(
                json["numWkSlicesPerDim_"]["mb"], 8,
                "{}: one kv head a core",
                e.op_name
            );
            let orders: Vec<&serde_json::Value> = dsc["scheduleTree_"]
                .as_array()
                .expect("a tree")
                .iter()
                .filter(|n| n["nodeType_"] == "allocate")
                .map(|n| &n["layoutDimOrder_"])
                .collect();
            assert_eq!(
                orders,
                [
                    &serde_json::json!(["out", "x", "y", "mb"]),
                    &serde_json::json!(["mb"]),
                    &serde_json::json!(["x", "out", "y", "mb"]),
                ],
                "{}: the page read row-major through its index, landed stick-major — at one block \
                 an entry the one op's orders, the same bytes the split form's spelled",
                e.op_name
            );
        }
        let permutes: Vec<&ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> =
            ops.iter()
                .filter(|e| e.op_name.starts_with("permute"))
                .collect();
        assert_eq!(
            permutes.len(),
            2,
            "the query row in, the output row out: {:?}",
            permutes.iter().map(|e| &e.op_name).collect::<Vec<_>>()
        );
        assert!(
            permutes.iter().all(|e| e.walk.is_none()),
            "nothing in the body re-lays a page"
        );
        assert!(
            ops.iter().any(|e| e.op_name.starts_with("scatter")),
            "the output row is scattered to its query row"
        );
    }

    /// ⭐ A PREFILL TRIP'S PAGE-GATHER LANDING IS HBM, NOT LX — the placement fact the one
    /// `index_select` gather's "no LX law bounds a whole-page entry's size" rests on (the deleted
    /// 64 KiB sub-row bound's territory), shown in the emitted bundle rather than stated: every
    /// in-body page-gather op's destination is a SYNTHETIC of the Intermediate segment
    /// (`BundleLayout::synth`, its footprint reserved there), pinned NOWHERE in the scratchpad —
    /// neither core-locally nor op-locally (`lx_core_local`/`lx_op_local`). An entry's size is
    /// bounded by HBM, so no compose-around is owed for a page the pool holds.
    ///
    /// The DECODE trip is a separate front: its whole body — page gathers included — the
    /// scratchpad plan pins in LX beside the compute, and the plan's own window guard is the
    /// build-time bound that trip answers to; this test does not speak for it.
    #[test]
    fn a_prefill_trips_page_gather_lands_in_hbm_not_lx() {
        for (mq, blocks, hd) in [(128i128, 4i128, 64i128), (128, 4, 128), (512, 4, 64)] {
            let node = walk_at(mq, blocks, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq} hd={hd}: the walk lowers: {}", e.message));
            // The ONE gather's in-body ops — `gather_o{tid}` / `gather{chunk}_o{tid}` with the
            // trip's walk flag — not the head-major staging path's `gather{c}_{i}_o{tid}` copies
            // and not the query row's gather before the body, both separate fronts.
            let one_gather = |name: &str| {
                let Some(rest) = name.strip_prefix("gather") else {
                    return false;
                };
                let Some((mid, _tid)) = rest.split_once("_o") else {
                    return false;
                };
                mid.is_empty() || mid.chars().all(|c| c.is_ascii_digit())
            };
            let gathers: Vec<
                &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
            > = ops
                .iter()
                .filter(|e| one_gather(&e.op_name) && e.walk.is_some())
                .collect();
            assert!(
                !gathers.is_empty(),
                "mq={mq} hd={hd}: the trip gathers its pages"
            );
            for e in gathers {
                let dsts: Vec<&str> = e
                    .arg_bindings
                    .iter()
                    .filter(|a| !a.is_input)
                    .map(|a| a.buffer.as_str())
                    .collect();
                assert_eq!(dsts.len(), 1, "mq={mq} hd={hd}: {}: one landing", e.op_name);
                let dst = dsts[0];
                assert!(
                    !layout.lx_core_local(dst) && !layout.lx_op_local(dst),
                    "mq={mq} hd={hd}: {}: the landing {dst} is pinned in the LX scratchpad",
                    e.op_name
                );
                let synth = layout.synth.borrow();
                let footprint = synth.size(dst).unwrap_or_else(|| {
                    panic!(
                        "mq={mq} hd={hd}: {}: the landing {dst} is no HBM synthetic of the \
                         Intermediate segment",
                        e.op_name
                    )
                });
                let page_bytes =
                    u64::from(SchedulerBlockTokens::REFERENCE.get()) * u64::from(hd as u32) * 2;
                assert!(
                    footprint >= page_bytes,
                    "mq={mq} hd={hd}: {}: the landing {dst} reserves {footprint} B, less than the \
                     {page_bytes} B one page holds",
                    e.op_name
                );
            }
        }
    }

    /// ⭐ A PROMPT CHUNK'S ROWS MOVE IN ONE OP EACH. torch-spyre's compiled prefill gathers all 512
    /// of a chunk's query rows in one op (`sdsc_0`), each core reading its own stick of the row
    /// index, and scatters the output the same way (`sdsc_26`). The query and the output are
    /// stick-major here, and no index entry names a stick-major row whole, so each is laid row-major
    /// around its one gather or scatter — never one op a stick column.
    #[test]
    fn a_prompt_chunks_rows_move_in_one_op_each() {
        // A chunk of rows no split of the cores reads a stick of the index each (55: past one stick,
        // and no core count divides it into runs within a stick) moves in one op a run of whole
        // sticks and one for the rest.
        for (mq, hd, runs) in [(64, 64, 1), (512, 64, 1), (64, 128, 1), (55, 64, 2)] {
            let node = walk_at(mq, 4, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned::<
                ktir_superdsc::collective::TpWorld<1>,
            >(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq}: the prompt walk lowers: {}", e.message));
            let outside = |prefix: &str| {
                ops.iter()
                    .filter(|e| e.walk.is_none() && e.op_name.starts_with(prefix))
                    .count()
            };
            assert_eq!(outside("gather"), runs, "mq={mq} hd={hd}: the query rows");
            assert_eq!(outside("scatter"), runs, "mq={mq} hd={hd}: the output rows");
        }
    }

    /// ⭐ A WALK LOWERED TWICE INTO ONE LAYOUT LOWERS THE SAME BOTH TIMES. A card bake lowers each
    /// program once to declare the bundle's synthetics and again for real, into the same layout; the
    /// second lowering takes the first's tensors and scratchpad plan, so it neither mints a second
    /// set of buffers nor plans its LX around the first's pins (which left the real pass of a
    /// 128-row prompt walk only the window the declaring pass had not taken).
    #[test]
    fn a_walk_lowered_twice_into_one_layout_lowers_the_same() {
        for (mq, hd) in [(1, 64), (128, 64), (128, 128)] {
            let node = walk_at(mq, 4, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let lower = || {
                let mut sym = 0i64;
                ktir_superdsc::emit::whole_function::lower_planned(
                    &node,
                    Some(&layout),
                    &mut sym,
                    &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                )
                .unwrap_or_else(|e| panic!("mq={mq} hd={hd}: the walk lowers: {}", e.message))
            };
            let shape = |ops: &[ktir_superdsc::emit::EmittedOp<
                ktir_superdsc::collective::TpWorld<1>,
            >]|
             -> Vec<(String, Vec<(String, u32)>)> {
                ops.iter()
                    .map(|e| {
                        (
                            e.op_name.clone(),
                            e.arg_bindings
                                .iter()
                                .map(|a| (a.buffer.clone(), a.offset_elems))
                                .collect(),
                        )
                    })
                    .collect()
            };
            let declaring = shape(&lower());
            let window = layout.lx_window_bytes();
            let real = shape(&lower());
            assert_eq!(
                real, declaring,
                "mq={mq} hd={hd}: the real pass lowers as the declaring pass did"
            );
            assert_eq!(
                layout.lx_window_bytes(),
                window,
                "mq={mq} hd={hd}: and pins nothing more"
            );
        }
    }

    /// ⭐ A WALK'S TRIPS UNROLLED INTO ONE LAUNCH, as dxp unrolls torch-spyre's walk. Four trips of a
    /// 23-op body fit a 128-descriptor launch group: the body four times over, relaunched once, copy `t`
    /// reading the activation segment (the step's page-table row and mask tile) `t` steps further in
    /// and every other address where the bake placed it.
    #[test]
    fn a_walks_trips_unroll_into_one_launch() {
        use ktir_superdsc::emit::loop_fold::{WalkTrips, unroll_walk};
        let addrs = |e: &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>| -> Vec<u64> {
            let v = serde_json::to_value(e.op.as_ref().expect("a descriptor")).expect("json");
            let mut out = Vec::new();
            for m in v["dscs_"].as_array().expect("dscs") {
                for dsc in m.as_object().expect("a map").values() {
                    for n in dsc["scheduleTree_"].as_array().expect("a tree") {
                        if n["nodeType_"] == "allocate" && n["component_"] == "hbm" {
                            for a in n["startAddressCoreCorelet_"]["data_"]
                                .as_object()
                                .expect("addresses")
                                .values()
                            {
                                out.push(
                                    a.as_str().expect("an address").parse().expect("a number"),
                                );
                            }
                        }
                    }
                }
            }
            out
        };
        let segment = 0x4_0000_0000u64;
        let activation = 3 * segment..4 * segment;
        for mq in [1, 128] {
            let node = walk_at(mq, 4, 64);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq}: the walk lowers: {}", e.message));
            let body: Vec<_> = ops.iter().filter(|e| e.walk.is_some()).cloned().collect();
            let walk = body[0].walk.expect("a walk");
            assert_eq!(walk.trips, 4, "mq={mq}: four pages, four trips");
            let unrolled = unroll_walk(ops.clone(), 128);
            let copies: Vec<_> = unrolled.iter().filter(|e| e.walk.is_some()).collect();
            assert_eq!(
                copies.len(),
                4 * body.len(),
                "mq={mq}: the body four times over"
            );
            assert_eq!(
                unrolled.len() - copies.len(),
                ops.len() - body.len(),
                "mq={mq}: and nothing else repeated"
            );
            for c in &copies {
                assert_eq!(
                    c.walk,
                    Some(WalkTrips {
                        trips: 1,
                        step_bytes: 4 * walk.step_bytes
                    }),
                    "mq={mq} {}: one launch of four steps",
                    c.op_name
                );
            }
            let mut stepped = 0;
            for (i, c) in copies.iter().enumerate() {
                let (t, e) = (i / body.len(), &body[i % body.len()]);
                for (a0, at) in addrs(e).into_iter().zip(addrs(c)) {
                    let expect = if activation.contains(&a0) {
                        stepped += 1;
                        a0 + t as u64 * u64::from(walk.step_bytes)
                    } else {
                        a0
                    };
                    assert_eq!(at, expect, "mq={mq} trip {t} {}", c.op_name);
                }
            }
            assert!(stepped > 0, "mq={mq}: the body reads the step's tables");
        }
    }

    /// ⭐⭐ THE PROMPT TRIP IN torch-spyre's FORM — its compiled prefill's: the query rows split across
    /// the cores, each core holding whole query rows of every head (row `p·32 + h`), the scores and
    /// the value product each ONE contraction over every query head against the kv head's OWN block,
    /// unexpanded — the group of query heads that share a kv head folded into the contraction's own
    /// flat row (its `y` place, `p·batch + kv·group + g`), so no expansion op runs and every core
    /// reads one kernel at one start, from HBM, the
    /// mask added a stick plane at a time sprayed over each query row's heads in place, and the
    /// scores, the softmax and the carried state all in each core's LX. The trip's ops do not grow
    /// with the rows: 20 at either head dim (the scale is the query's, applied once before the
    /// walk), each page gathered in one op (the reference's own trip count). At 512 rows every
    /// value still fits, because a pin is held
    /// for its value's lifetime rather than the walk's (torch-spyre's placement), so values the trip
    /// is done with hand their bytes to the next.
    #[test]
    fn the_prompt_trip_splits_its_query_rows_across_the_cores_in_lx() {
        for (mq, hd, trip) in [(128, 64, 20), (512, 64, 20), (128, 128, 20), (512, 128, 20)] {
            let blocks = 4;
            let node = walk_at(mq, blocks, hd);
            let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
            allocate_paged_cache(&node, &layout).expect("the cache allocates");
            let mut sym = 0i64;
            let ops = ktir_superdsc::emit::whole_function::lower_planned(
                &node,
                Some(&layout),
                &mut sym,
                &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
            )
            .unwrap_or_else(|e| panic!("mq={mq} hd={hd}: the walk lowers: {}", e.message));
            let lx = |name: &str| layout.lx_core_local(name);
            let body: Vec<_> = ops.iter().filter(|e| e.walk.is_some()).collect();
            assert_eq!(body.len(), trip, "mq={mq} hd={hd}: the trip's ops");
            let named = |prefix: &str| -> Vec<
                &ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
            > {
                body.iter()
                    .copied()
                    .filter(|e| e.op_name.starts_with(prefix))
                    .collect()
            };
            // The walk's 32 query heads over its 8 kv heads: NO expansion op — the group folds
            // into the contraction's own flat row, and each contraction's kernel is a page block
            // the trip itself laid (the restickified K, the gathered V), read unexpanded.
            assert!(
                named("expand").is_empty(),
                "mq={mq} hd={hd}: no expansion op on the trip"
            );
            let bmms = named("bmm");
            assert_eq!(
                bmms.len(),
                2,
                "mq={mq} hd={hd}: one contraction for the scores and one for the value product"
            );
            let laid: Vec<&str> = body
                .iter()
                .filter(|e| {
                    e.op_name.starts_with("gather_o") || e.op_name.starts_with("transpose_o")
                })
                .filter_map(|e| e.arg_bindings.last().map(|a| a.buffer.as_str()))
                .collect();
            for e in bmms.iter() {
                let [a, k, out] = e.arg_bindings.as_slice() else {
                    panic!("{}: activation, kernel, output", e.op_name);
                };
                assert!(
                    !lx(&k.buffer),
                    "mq={mq} hd={hd} {}: its kernel read from HBM at one start",
                    e.op_name
                );
                assert!(
                    laid.contains(&k.buffer.as_str()),
                    "mq={mq} hd={hd} {}: its kernel the page's own block, unexpanded",
                    e.op_name
                );
                assert!(
                    lx(&a.buffer) && lx(&out.buffer),
                    "mq={mq} hd={hd} {}: its rows in each core's LX",
                    e.op_name
                );
                let split = serde_json::to_value(e.op.as_ref().expect("a descriptor"))
                    .expect("json")["numWkSlicesPerDim_"]
                    .clone();
                assert_eq!(
                    split["mb"], 32,
                    "mq={mq} hd={hd} {}: the query rows split across 32 cores",
                    e.op_name
                );
            }
            // The mask, `[P, SchedulerBlockTokens::REFERENCE]` of the stick-major stack of `blocks` tiles: one add a
            // stick plane, each reading that plane of the mask.
            let adds: Vec<_> = (0..SchedulerBlockTokens::REFERENCE.get() / 64)
                .map(|c| {
                    let e = named(&format!("add{c}_o"));
                    assert_eq!(e.len(), 1, "mq={mq} hd={hd}: plane {c}'s mask add");
                    e[0]
                })
                .collect();
            for (c, e) in adds.iter().enumerate() {
                let mask = &e.arg_bindings[1];
                assert_eq!(
                    mask.offset_elems,
                    c as u32 * blocks as u32 * mq as u32 * 64,
                    "mq={mq} hd={hd} {}: the mask's plane {c}",
                    e.op_name
                );
                assert!(
                    lx(&e.arg_bindings[0].buffer) && lx(&e.arg_bindings[2].buffer),
                    "mq={mq} hd={hd} {}: the scores' plane in LX",
                    e.op_name
                );
            }
            // Every value the trip computes from the scores on is in LX, beside the carried state.
            for prefix in [
                "multiply_o",
                "add_o",
                "max_o",
                "sub_o",
                "maximum_o",
                "neg_o",
                "exp_o",
                "sum_o",
            ] {
                let chain = named(prefix);
                assert!(!chain.is_empty(), "mq={mq} hd={hd}: a {prefix} op");
                for e in chain {
                    let out = e.arg_bindings.last().expect("an output");
                    assert!(
                        lx(&out.buffer),
                        "mq={mq} hd={hd} {}: writes {} outside LX",
                        e.op_name,
                        out.buffer
                    );
                }
            }
        }
    }

    /// ⭐ THE PROMPT WALK AT A HEAD TWO STICKS WIDE, in torch-spyre's prompt trip. The query rows are
    /// laid query-row-major before the walk — the table laid row-major, its rows gathered there, each
    /// head's row laid stick-major into `[64·32, 128]`, row `p·32 + h`: two whole-tensor permutes —
    /// and the output back after it (each head's row laid row-major, scattered into the output laid
    /// row-major and back: three), so each contraction is ONE op over every query head, its kernel the
    /// kv head's OWN block unexpanded (the group folded into the contraction's flat row), and nothing
    /// re-lays a head on a trip.
    /// Each page (8 kv heads × [`SchedulerBlockTokens::REFERENCE`] slots × 128, 256 KB) is gathered in ONE op, as the
    /// reference's compiled prefill gathers it (`sdsc_4` / `sdsc_5`): its one entry the page, every kv
    /// head's block landed stick-major — no pieces, no scaled page id, no permute on the trip.
    #[test]
    fn a_two_stick_head_prompt_walk_relays_its_heads_and_gathers_each_page_in_one_op() {
        let node = walk_at(64, 4, 128);
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the walk places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the hd128 prompt walk lowers: {}", e.message));
        let first_body = ops.iter().position(|e| e.walk.is_some()).expect("a body");
        let last_body = ops.iter().rposition(|e| e.walk.is_some()).expect("a body");
        let named = |prefix: &str| -> Vec<usize> {
            (0..ops.len())
                .filter(|&i| ops[i].op_name.starts_with(prefix))
                .collect()
        };
        let stick = 64u32;
        assert_eq!(
            SchedulerBlockTokens::REFERENCE.get() / stick,
            2,
            "a page two sticks wide, as the head is"
        );
        assert!(
            named("heads").is_empty(),
            "no head is copied into a block of its own"
        );
        // The whole-tensor relayouts: the query's two before the walk, the output's three after it.
        let relays = named("permute_o");
        assert_eq!(
            relays.iter().map(|&i| i < first_body).collect::<Vec<_>>(),
            [true, true, false, false, false],
            "the query's two permutes precede the walk, the output's three follow it"
        );
        for &i in &relays {
            let e = &ops[i];
            assert!(
                e.walk.is_none() && (i < first_body || i > last_body),
                "{}: once, outside the trip",
                e.op_name
            );
            assert!(
                e.arg_bindings.iter().all(|x| x.offset_elems == 0),
                "{}: a whole-tensor relayout",
                e.op_name
            );
        }
        // Each contraction is one op on every trip, its kernel the page's OWN block — the group
        // of query heads that share a kv head folds into the contraction's flat row, so no
        // expansion op runs.
        assert!(
            named("expand").is_empty(),
            "no expansion op anywhere: the group folds into the contraction's own flat row"
        );
        let bmms = named("bmm");
        assert_eq!(
            bmms.len(),
            2,
            "the scores and the value product: one contraction each"
        );
        let laid: Vec<&str> = ops
            .iter()
            .filter(|e| e.op_name.starts_with("gather_o") || e.op_name.starts_with("transpose_o"))
            .filter_map(|e| e.arg_bindings.last().map(|a| a.buffer.as_str()))
            .collect();
        for &i in &bmms {
            let e = &ops[i];
            assert!(e.walk.is_some(), "{}: on the trip", e.op_name);
            assert!(
                laid.contains(&e.arg_bindings[1].buffer.as_str()),
                "{}: its kernel a block the walk itself laid, unexpanded",
                e.op_name
            );
        }
        let pages: Vec<usize> = named("gather_o")
            .into_iter()
            .filter(|&i| ops[i].walk.is_some())
            .collect();
        assert_eq!(pages.len(), 2, "the K page and the V page, one op each");
        for &i in &pages {
            let e = &ops[i];
            let split = serde_json::to_value(e.op.as_ref().expect("a descriptor"))
                .expect("json")["numWkSlicesPerDim_"]
                .clone();
            assert_eq!(
                split,
                serde_json::json!({"mb": 1, "y": 1, "x": 1, "out": 1}),
                "{}: the whole page on one core, as the reference's",
                e.op_name
            );
        }
        for e in ops.iter().filter(|e| e.walk.is_some()) {
            assert!(
                !e.op_name.starts_with("addi32toi32") && !e.op_name.starts_with("permute"),
                "{}: nothing scales a page id or re-lays a page on the trip",
                e.op_name
            );
        }
    }

    /// ⛔ A PAGE IN BLOCKS IS READ ONLY AS BLOCKS. Read `[KV, BLOCK, 128]`, a page lands as its kv
    /// heads' stick-major blocks one after another — the frame a batched transpose and a batched
    /// contraction's kernel take a block of at its base, and not the flat frame any other op reads.
    /// An elementwise op over two such pages is refused by name, not lowered at the flat frame's
    /// addresses — and so is a shape op naming one in any frame.
    #[test]
    fn an_elementwise_read_of_a_page_in_blocks_is_refused() {
        // (what the program stores, the refusal's own words)
        for (stored, says) in [
            (
                "tl.reshape(k + v, [4 * 64, 128])",
                "only a batched transpose's input or a batched contraction's kernel reads",
            ),
            (
                "tl.reshape(k, [4 * 64, 128]) + tl.reshape(v, [4 * 64, 128])",
                "every frame a shape op names is the flat frame's",
            ),
        ] {
            refused_over_pages_in_blocks(stored, says);
        }
    }

    fn refused_over_pages_in_blocks(stored: &str, says: &str) {
        const SRC: &str = r#"
import triton
import triton.language as tl


@triton.jit
def two_pages(k_index, v_index, k_pages, v_pages, out, NUM_PAGES: tl.constexpr):
    k_desc = tl.make_tensor_descriptor(k_pages, shape=[NUM_PAGES, 4 * 64 * 128],
                                       strides=[4 * 64 * 128, 1], block_shape=[1, 4 * 64 * 128])
    v_desc = tl.make_tensor_descriptor(v_pages, shape=[NUM_PAGES, 4 * 64 * 128],
                                       strides=[4 * 64 * 128, 1], block_shape=[1, 4 * 64 * 128])
    rows = tl.make_tensor_descriptor(out, shape=[4 * 64, 128], strides=[128, 1],
                                     block_shape=[4 * 64, 128])
    k = tl.reshape(k_desc.load([tl.load(k_index), 0]), [4, 64, 128])
    v = tl.reshape(v_desc.load([tl.load(v_index), 0]), [4, 64, 128])
    rows.store([0, 0], STORED)
"#;
        // A kernel's source is a static: this variant is made one for the process's life.
        let src: &'static str = SRC.replace("STORED", stored).leak();
        let mut signature = HashMap::new();
        let mut constexprs = HashMap::new();
        for (p, ty) in [
            ("k_index", "*i32"),
            ("v_index", "*i32"),
            ("k_pages", "*fp16"),
            ("v_pages", "*fp16"),
            ("out", "*fp16"),
        ] {
            signature.insert(p.to_string(), ArgSpec::parse(ty).expect("spec"));
        }
        signature.insert("NUM_PAGES".to_string(), ArgSpec::Constexpr);
        constexprs.insert("NUM_PAGES".to_string(), Val::Int(4));
        let spec = KernelSpec {
            kernel: "two_pages".to_string(),
            signature,
            constexprs,
            file: "two_pages.py".to_string(),
        };
        let module = compile_kernel(src, &spec, &[1]).expect("the kernel compiles");
        let node =
            triton_ktir_superdsc::node_for(&module, Program::PagedAttn).expect("the program mints");
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("the program places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let Err(e) = ktir_superdsc::emit::whole_function::lower_function::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            &node,
            Some(&layout),
            &mut sym,
            None,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        ) else {
            panic!("{stored}: an add over two pages in blocks lowered");
        };
        assert!(e.message.contains(says), "{stored}: {}", e.message);
    }

    /// A one-block walk states no loop — the front end promotes a one-trip `scf.for` to its body —
    /// and lowers as the straight-line program it is, nothing marked for a relaunch.
    #[test]
    fn a_one_block_walk_is_straight_line() {
        let node = walk(1, 1);
        assert!(flatten(&node).expect("flattens").is_none());
        let layout = triton_ktir_superdsc::layout::for_node(&node).expect("places");
        allocate_paged_cache(&node, &layout).expect("the cache allocates");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("the one-block walk lowers: {}", e.message));
        assert!(!ops.is_empty() && ops.iter().all(|e| e.walk.is_none()));
    }

    /// `src` — `reshape_and_cache_head_major` or a variant of its source — writing `t` tokens of
    /// `nkvh` kv heads at head dim `hd` into a four-page-per-head pool held at format `DF`, through the
    /// card's lowering against its one-kernel layout. The spec is the write's ONE builder's
    /// ([`kv_write_kernel`]); only the source may be a variant.
    fn kv_write_lowered<DF: ktir_superdsc::superdsc_opspec::FloatFormat>(
        src: &'static str,
        t: i128,
        nkvh: i128,
        hd: i128,
    ) -> Result<Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>>, String>
    {
        let spec = kv_write_kernel::<DF>(KvWriteGeometry {
            rows: TokenRows::new(nz(t as u32)),
            nkvh: KvHeads::new(nkvh as u32),
            hd: HeadWidth::of_whole_sticks(hd as u32),
            block: SchedulerBlockTokens::REFERENCE,
            pages: ContextPages::new(nz(4)),
        })?
        .spec;
        let module = compile_kernel(src, &spec, &[1])?;
        let node = triton_ktir_superdsc::node_for(&module, Program::PagedKvWrite)
            .map_err(|e| e.to_string())?;
        let layout = triton_ktir_superdsc::layout::for_node(&node).map_err(|e| e.to_string())?;
        allocate_paged_cache(&node, &layout)?;
        let mut sym = 0i64;
        ktir_superdsc::emit::whole_function::lower_planned(
            &node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .map_err(|e| e.message)
    }

    /// The write kernel's own source.
    fn kv_write_src() -> &'static str {
        let TritonKernelRow::Spliced { src, .. } = kv_write_row() else {
            panic!("the KV write row is spliced");
        };
        src
    }

    /// The write at the 16-bit pool, lowered.
    fn kv_write_ops(
        t: i128,
        nkvh: i128,
        hd: i128,
    ) -> Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> {
        kv_write_lowered::<ktir_superdsc::superdsc_opspec::Fp16>(kv_write_src(), t, nkvh, hd)
            .unwrap_or_else(|e| panic!("t={t} nkvh={nkvh} hd={hd}: the write lowers: {e}"))
    }

    /// The write's production program at `DF`, its pools viewed as `pages` pages ([`kv_write_program`]).
    fn kv_write_over<DF: DataFormat>(t: u32, nkvh: u32, hd: u32, pages: u32) -> KtirNode {
        kv_write_program::<DF>(KvWriteGeometry {
            rows: TokenRows::new(nz(t)),
            nkvh: KvHeads::new(nkvh),
            hd: HeadWidth::of_whole_sticks(hd),
            block: SchedulerBlockTokens::REFERENCE,
            pages: ContextPages::new(nz(pages)),
        })
        .unwrap_or_else(|e| panic!("t={t} nkvh={nkvh} hd={hd} pages={pages}: the write mints: {e}"))
    }

    /// ⭐ A HEAD TWO STICKS WIDE IS WRITTEN WHOLE, one index entry per row. The pool is row-outermost,
    /// so a row's two sticks are one entry there; a prompt chunk's rows are first relaid row-major,
    /// one stick permute per kv head of K and of V, and a decode step's one row per head already is.
    /// At head dim 64 nothing is relaid.
    #[test]
    fn a_two_stick_head_is_scattered_one_row_per_entry() {
        let count =
            |ops: &[ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>],
             prefix: &str| {
                ops.iter().filter(|e| e.op_name.starts_with(prefix)).count()
            };
        for (t, hd, permutes) in [(1, 64, 0), (96, 64, 0), (1, 128, 0), (96, 128, 2 * 8)] {
            let ops = kv_write_ops(t, 8, hd);
            assert_eq!(
                count(&ops, "scatter_rows"),
                permutes,
                "t={t} hd={hd}: one relayout per kv head of K and of V, and only at two sticks"
            );
            // `t · 8` rows each for K and for V, one op serving every core a stick of 32 index
            // entries: one op for the whole write at t=96 (768 entries, 24 cores).
            let runs = ktir_superdsc::emit::lower_ktir_to_superdsc::index_runs(t as u32 * 8);
            assert_eq!(runs.len(), 1, "t={t}: {runs:?}");
            assert_eq!(count(&ops, "scatter_run"), 2 * runs.len(), "t={t} hd={hd}");
            assert_eq!(
                ops.len(),
                count(&ops, "scatter_"),
                "t={t} hd={hd}: nothing else"
            );
        }
        // Below the scatter floor (two kv heads, one store per row) the rows coalesce the same way.
        let rows = kv_write_ops(1, 2, 128);
        assert_eq!(rows.len(), 2, "one scatter each for K and V: {:?}", {
            rows.iter().map(|e| e.op_name.clone()).collect::<Vec<_>>()
        });
    }

    /// NEIGHBOUR — the 16-bit write states no narrowing, so the walk emits no clip and no convert: the write is
    /// main's: one relaid head group per kv head at two sticks, one scatter run each for K and V, no
    /// clip and no convert.
    #[test]
    fn a_16_bit_write_is_not_a_narrowing_family() {
        let ops = kv_write_ops(96, 8, 128);
        let names: Vec<&str> = ops.iter().map(|e| e.op_name.as_str()).collect();
        assert!(
            names
                .iter()
                .all(|n| !n.starts_with("clip") && !n.starts_with("qfp8ch")),
            "{names:?}"
        );
    }

    /// `node` lowered through the door's walk over the pools `placed_from` places (its one-kernel
    /// layout, the cache allocated as the bake allocates a pool), as the stable text of every
    /// descriptor the card is handed: its name, its wire serialization, its bindings, its trips,
    /// its strides and its walk.
    fn over_placed_pool(node: &KtirNode, placed_from: &KtirNode) -> Result<Vec<String>, String> {
        let layout =
            triton_ktir_superdsc::layout::for_node(placed_from).map_err(|e| format!("{e:?}"))?;
        allocate_paged_cache(node, &layout)?;
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .map_err(|e| e.message)?;
        Ok(ops
            .iter()
            .map(|e| {
                format!(
                    "{} {} {:?} {:?} {:?} {:?}",
                    e.op_name,
                    serde_json::to_string(&e.op)
                        .unwrap_or_else(|err| panic!("serialize {}: {err}", e.op_name)),
                    e.arg_bindings,
                    e.time,
                    e.affine_strides,
                    e.walk
                )
            })
            .collect())
    }

    /// ⭐ THE POOL'S PAGE COUNT NEVER REACHES A CARD PROGRAM. Every paged kernel compiled at two
    /// views of its pools — `NUM_PAGES` (`NUM_ROWS` for the KV write), the context's pages the
    /// splice states ([`context_pages`]) — lowers to the same descriptors over one placed pool: a
    /// page is gathered and a row scattered through the index, at the placement's addresses, and
    /// the one window a pool's extent decides reads the placement (`BundleLayout::pool_rows`). So
    /// one compile serves a context at every pool the bake sizes.
    #[test]
    fn a_paged_kernel_lowers_alike_at_any_view_of_one_placed_pool() {
        use ktir_superdsc::superdsc_opspec::{Fp8, Fp16};
        let alike = |at: &str, narrow: &KtirNode, wide: &KtirNode| {
            let lowered = |node: &KtirNode| {
                over_placed_pool(node, wide).unwrap_or_else(|e| panic!("{at}: {e}"))
            };
            assert_eq!(
                lowered(narrow),
                lowered(wide),
                "{at}: the view's pages reached a descriptor"
            );
        };
        for hd in [64u32, 128] {
            alike(
                &format!("decode fp16 hd={hd}"),
                &walk_over::<Fp16>(1, 4, hd, 8, 4),
                &walk_over::<Fp16>(1, 4, hd, 8, 64),
            );
            alike(
                &format!("prefill fp16 hd={hd}"),
                &walk_over::<Fp16>(64, 4, hd, 8, 4),
                &walk_over::<Fp16>(64, 4, hd, 8, 64),
            );
            alike(
                &format!("decode batch fp16 hd={hd}"),
                &batched_walk_over::<Fp16>(4, 64, hd, 8, 4, 64).0,
                &batched_walk_over::<Fp16>(4, 64, hd, 8, 4, 2048).0,
            );
        }
        // ⭐ AND OVER A FLOAT8 POOL, at granite-3.1-8b's 8 kv heads of 128 (a 64-wide head is #1371):
        // its pages land widened by their own gathers, through the same window.
        alike(
            "decode fp8",
            &walk_over::<Fp8>(1, 4, 128, 8, 4),
            &walk_over::<Fp8>(1, 4, 128, 8, 64),
        );
        alike(
            "prefill fp8",
            &walk_over::<Fp8>(64, 4, 128, 8, 4),
            &walk_over::<Fp8>(64, 4, 128, 8, 64),
        );
        alike(
            "decode batch fp8",
            &batched_walk_over::<Fp8>(4, 8, 128, 8, 4, 16).0,
            &batched_walk_over::<Fp8>(4, 8, 128, 8, 4, 2048).0,
        );
        for (t, nkvh, hd) in [
            (1u32, 8u32, 64u32),
            (96, 8, 64),
            (1, 8, 128),
            (96, 8, 128),
            (1, 2, 128),
        ] {
            alike(
                &format!("kv write fp16 t={t} nkvh={nkvh} hd={hd}"),
                &kv_write_over::<Fp16>(t, nkvh, hd, 4),
                &kv_write_over::<Fp16>(t, nkvh, hd, 64),
            );
        }
        for t in [1u32, 96] {
            alike(
                &format!("kv write fp8 t={t}"),
                &kv_write_over::<Fp8>(t, 8, 128, 4),
                &kv_write_over::<Fp8>(t, 8, 128, 64),
            );
        }
        // ⭐ AND WHERE A VIEW'S HEIGHT WOULD DECIDE A WINDOW: the decode kernel under the gather floor
        // reads a page's kv heads as one tile at a computed corner, as tall as a one-page view. The
        // window reads the pool's placed rows, so a one-page view lowers exactly as the four-page
        // view of the same pool does, whatever the door makes of that.
        let wide = walk_over::<Fp16>(1, 1, 64, 2, 4);
        assert_eq!(
            over_placed_pool(&walk_over::<Fp16>(1, 1, 64, 2, 1), &wide).ok(),
            over_placed_pool(&wide, &wide).ok(),
            "a one-page view of a four-page pool"
        );
    }
}

/// ⭐ THE KV CACHE AT EACH POOL FORMAT, PINNED — the paged programs the kv-fp8 card build bakes,
/// minted by their one builders at granite-3.1-8b's geometry (32 query heads over 8 kv heads of
/// 128), placed by the one-kernel layout and lowered by the walk chat's bake runs. The emulator runs
/// KTIR, not SuperDSC, so the emitted descriptor sequence is pinned here, against the 16-bit one.
#[cfg(test)]
mod kv_pool_formats {
    use super::*;
    use ktir_superdsc::superdsc_opspec::{Fp8, Fp16, OpFunc};

    /// granite-3.1-8b's attention class.
    fn granite_8b() -> HeadGeometry {
        HeadGeometry::new(
            QueryHeads::new(32),
            KvHeads::new(8),
            HeadDim::new(128),
            RotDim::new(128),
            BlockSize::new(SchedulerBlockTokens::REFERENCE.get()),
        )
    }

    /// What a read lowers to: its emitted descriptors, in order, each named by its op kind (its name
    /// without the buffer number it ends in) beside the device op it computes (its first
    /// `computeOp_`'s `opFuncName`, `None` for a KTIR op), and how the scratchpad plan divided its
    /// walk.
    type Read = (
        Vec<(String, Option<String>)>,
        Option<ktir_superdsc::placement::WalkDivision>,
    );

    /// A program's [`Read`].
    fn kinds(node: &KtirNode) -> Read {
        let layout = triton_ktir_superdsc::layout::for_node(node).expect("the program places");
        allocate_paged_cache(node, &layout).expect("the pools allocate");
        let mut sym = 0i64;
        let ops = ktir_superdsc::emit::whole_function::lower_planned::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            node,
            Some(&layout),
            &mut sym,
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        )
        .unwrap_or_else(|e| panic!("{}: the walk lowers: {}", node.func.name, e.message));
        let kinds = ops
            .iter()
            .map(|e| {
                let op =
                    e.op.as_ref()
                        .and_then(|o| o.dscs_.dsc().computeOp_.first())
                        .map(|c| c.opFuncName.to_string());
                let kind = e
                    .op_name
                    .trim_end_matches(|c: char| c.is_ascii_digit())
                    .to_string();
                (kind, op)
            })
            .collect();
        (kinds, layout.lx_division.get())
    }

    /// ⭐ THE fp8 PAGE READ IS THE 16-BIT READ, ITS PAGE GATHERS WIDENING AS THEY LAND: descriptor
    /// for descriptor the same sequence — no float8 local and no separate widen — the one difference
    /// a page gather leg's device op, an `identity` at 16 bits and one `fp8todl16` at fp8, a K and a
    /// V leg a page fill; and the walk divided across the cores as the 16-bit walk is.
    fn the_read_is_the_16_bit_read_widened_by_its_gathers((at16, div16): Read, (at8, div8): Read) {
        assert_eq!(
            div8, div16,
            "the fp8 read divides its walk as the 16-bit read does"
        );
        let names = |r: &[(String, Option<String>)]| -> Vec<String> {
            r.iter().map(|(kind, _)| kind.clone()).collect()
        };
        assert_eq!(
            names(&at8),
            names(&at16),
            "the fp8 read is the 16-bit read, descriptor for descriptor"
        );
        let (identity, widen) = (
            Some(OpFunc::Identity.name().to_string()),
            Some(OpFunc::Fp8ToDl16.name().to_string()),
        );
        let widened: Vec<usize> = (0..at8.len()).filter(|&i| at8[i].1 != at16[i].1).collect();
        assert!(
            !widened.is_empty() && widened.len().is_multiple_of(2),
            "a K and a V gather widen a page fill: {at8:?}"
        );
        for &i in &widened {
            assert!(
                at16[i].0.starts_with("gather") && at16[i].1 == identity && at8[i].1 == widen,
                "descriptor {i}: {:?} at 16 bits, {:?} at fp8 — only a page gather's `identity` \
                 becomes its `fp8todl16`",
                at16[i],
                at8[i]
            );
        }
    }

    /// The per-sequence kernels over a 16-page pool, each walking 8 pages (a 1024-token context): a
    /// decode row, and a 64-row prefill chunk over that cached prefix.
    #[test]
    fn a_float8_sequence_read_is_the_16_bit_read_widened_by_its_gathers() {
        let pages = 16;
        for (name, seq, rows) in [
            ("decode", PagedSequence::Decode, 1u32),
            (
                "prefill",
                PagedSequence::Prefill {
                    padded_query_len: TokenRows::new(nz(64)),
                },
                64,
            ),
        ] {
            let g = PagedAttnGeometry {
                seq,
                rows: TokenRows::new(nz(rows)),
                heads: granite_8b(),
                block: SchedulerBlockTokens::REFERENCE,
                pages: ContextPages::new(nz(pages)),
                blocks: WalkBlocks::new(nz(8)),
                scale: AttnScale::new(1.0 / 128f32.sqrt()),
            };
            let at16 = kinds(&paged_attn_program::<Fp16>(g).expect(name));
            let at8 = kinds(&paged_attn_program::<Fp8>(g).expect(name));
            the_read_is_the_16_bit_read_widened_by_its_gathers(at16, at8);
        }
    }

    /// The batched kernel at the decode batch rungs the kv-fp8 slowdown is measured at — two and four
    /// sequences — each walking 8 pages of a 16-page pool.
    #[test]
    fn a_float8_batched_read_is_the_16_bit_read_widened_by_its_gathers() {
        let (pages, heads) = (16, granite_8b());
        for seqs in [2u32, 4] {
            let g = BatchedDecodeGeometry {
                rows: TokenRows::new(nz(seqs)),
                heads,
                block: SchedulerBlockTokens::REFERENCE,
                pages: ContextPages::new(nz(pages)),
                chunking: BatchChunking::of(
                    seqs,
                    8,
                    heads.kv_heads(),
                    heads.q_width(),
                    heads.head_dim(),
                ),
                scale: AttnScale::new(1.0 / 128f32.sqrt()),
            };
            let at16 = kinds(&batched_decode_program::<Fp16>(g).expect("16-bit batch"));
            let at8 = kinds(&batched_decode_program::<Fp8>(g).expect("fp8 batch"));
            the_read_is_the_16_bit_read_widened_by_its_gathers(at16, at8);
        }
    }
}
