// SPDX-License-Identifier: Apache-2.0

//! BRIDGE TWO: **ttir value -> KTIR value**, 100% Rust.
//!
//! This crate PORTS THE BEHAVIOUR of the C++ passes in
//! `third_party/spyre/lib/Dialect/KTDP/Transforms/` and
//! `.../KTDF/Transforms/PlanCorelets.cpp`. It does not invoke them. The pass
//! ORDER is `make_ktir`'s (`third_party/spyre/backend/compiler.py`), and that
//! order is part of the spec:
//!
//! ```text
//!   DotToLinalg              tt.dot -> linalg.matmul (+ the P1.0 canonical gate)
//!   ConvertTTIRToKTDP        descriptors -> memory view / access tile / load-store,
//!                            then tt.trans folded into access_tile_order
//!   DistributeWork           tt.get_program_id -> get_compute_tile_id + grid loop
//!   LegalizeTypes            collapse Triton's f32 stability-widening island
//!   canonicalize             CSE + fold + DCE + constant hoist
//!   DecomposeDenseConstants  splat dense<> -> scalar constant + tensor.splat
//!   PlanCorelets             the two-corelet coordination plan
//! ```
//!
//! and then, because THE TRANSLATION IS NOT FINISHED THERE:
//!
//! ```text
//!   ToSchedulerKTIR          tt.* OUT -- func.func + a 1-D grid, !tt.ptr -> index,
//!                            tt.reduce -> linalg.generic with a reduction iterator,
//!                            tt.broadcast -> a yield-only linalg.generic, the corelet
//!                            plan dropped, the grid loop folded
//! ```
//!
//! The pipeline is Triton -> ttir -> **Triton-free KTIR** -> backend, and the backend
//! knows nothing about Triton. `make_ktir` alone leaves `tt.*` in the output, and the
//! tools downstream do not register the `tt` dialect at all -- so its KTIR cannot even
//! be PARSED by them. [`passes::to_ktir`] finishes the translation; that is
//! all it is, and it is not optional.
//!
//! # NO TEXT IN THE PIPELINE
//!
//! The compile path is value-in, value-out: [`ir::Module`] goes in carrying `tt.*`
//! ops and comes out carrying `ktdp.*`/`ktdf.*`/`linalg.*` ops. Nothing in
//! [`passes`] serializes or parses.
//!
//! [`text`] is a TEST INSTRUMENT and is the only place a string form exists:
//!
//! * [`text::parse`] reads MLIR generic-ish text so a golden `.mlir` file can be
//!   turned into an input VALUE in a test fixture. It is how this crate is
//!   exercised before bridge one (Python -> ttir) is finished.
//! * [`text::print`] writes KTIR text so the result can be diffed, field by
//!   field, against what the C++ toolchain emits.
//!
//! Neither is reachable from [`passes`]. If you find yourself wanting to parse in
//! a pass, the thing you want is a field on [`ir::Op`].
//!
//! # THE SWAP POINT IS [`ir`], AND ONLY [`ir`]
//!
//! There is an open decision about whether these types become scratchy's vendored
//! `ktir-core` (13 files, dependency-free, Apache-2.0, and its emulator then
//! becomes usable as an oracle) or stay ours. **[`ir`] is the one module that
//! decision touches.** Everything else -- every pass, the printer, the parser --
//! goes through [`ir`]'s API and names no representation detail of its own.
//!
//! Where agreeing was cheap, this module already USES scratchy's shapes so the
//! swap is mechanical rather than a rewrite:
//!
//! | scratchy `ktir::ir`                  | here                     |
//! |--------------------------------------|--------------------------|
//! | `Ssa(pub u32)`                       | [`ir::Ssa`], identical   |
//! | `OpKind` (a variant per op spelling) | [`ir::OpKind`], same shape |
//! | `AttrKey` (a variant per attr name)  | [`ir::AttrKey`], same shape |
//! | `Attr<'a>` (a tagged attribute)      | [`ir::Attr`], same variants |
//! | `IrType<'a>` (dims + elem, not text) | [`ir::IrType`], same shape |
//! | `Operation<'a>` arena-borrowed, `Copy` | [`ir::Op`], **owned** |
//!
//! THE ONE DELIBERATE DIVERGENCE is that last row, and it is a divergence with a
//! reason rather than an oversight. scratchy's `Operation<'a>` is `Copy` and
//! immutable, built once into an `Arena` and thereafter only rebuilt
//! (`with_attr` returns a new op). That is right for a macro that BAKES a program
//! into a binary. It is wrong for nine passes whose entire job is to erase,
//! insert, retype and rewire ops in place -- `LegalizeTypes` alone runs a forward
//! fixed point that mutates result types until nothing changes. So [`ir::Op`]
//! owns its `Vec`s and passes mutate it. An arena-borrowed `'static` form is
//! recoverable from an owned one whenever the vendoring decision lands; the
//! reverse is not, which is why the mutable form is the one that is written here.

//! # WHAT IS DONE, AND WHAT IS NOT
//!
//! DONE, and measured against the C++ chain per fixture (see
//! `third_party/spyre/test/goldens/ktir/`):
//!
//! * the seven `make_ktir` stages above, for `attention_flash` (non-causal, causal,
//!   and the unit-scale variant that folds) and `swiglu_mlp` -- census and structure
//!   both matching;
//! * the refusals, by name: `vector_add` and `mul` on the one-stick corelet split;
//! * END TO END -- the port's own KTIR through `triton-superdsc-lower` and
//!   `dxp_standalone` reaches a **byte-identical** `init_binary.bin` to the one the
//!   C++ path produces, for all three fixtures that have a downstream. Run
//!   `bash third_party/spyre/test/goldens/ktir/e2e.sh`.
//!
//! NOT DONE, stated plainly rather than left to be discovered:
//!
//! * **The KTIR -> SuperDSC leg is no longer ours.** scratchy's `ktir_to_superdsc`
//!   walks `ktir_core::ir` directly, and our text-reading `triton-superdsc-lower` is
//!   superseded -- so the 35 text sites in it are NOT work to do, they are work that
//!   was deleted. What replaces it is emitting `ktir_core` values at our boundary.
//!   [`consumer`] measures how far that is, per fixture, and the answer is gated on
//!   the next bullet: `ktir_core::OpKind` has no `tt.*` variants, so our stage-1
//!   output is not merely unsupported by their walker but UNREPRESENTABLE in their
//!   type. `ToSchedulerKTIR` is what removes those ops, which makes it the
//!   prerequisite rather than the leftover.
//! * **THREE PASSES ARE DELIBERATELY NOT PORTED, AND MUST NOT BE**: `LaneMajorLayout`,
//!   `CarriedValuesToMemory` and `GridIndexChains`. Recorded here so nobody re-derives
//!   the reasoning and quietly "finishes" the port by adding them.
//!
//!   All three exist to satisfy deeptools' **V1 dataflow-scheduler** -- its compute-group
//!   model, its transfer laws, and a hole in its own `QueryMapArithCollapse`. THIS PATH
//!   ROUTES AROUND THAT SCHEDULER: SuperDSC is reached directly. Two of them would be
//!   ACTIVELY WRONG here, not merely unnecessary:
//!
//!   * `CarriedValuesToMemory` builds a FOLD TREE because V1 has no contraction op.
//!     SuperDSC has a native `MACC`, so the tree is work that exists to avoid a
//!     capability the target has. Their walker also handles the loop-carried accumulator
//!     its own way -- one `scf.for` iter_arg becomes a caller-seeded "carried" bundle
//!     argument -- so the transformation is not merely redundant, it removes the shape the
//!     consumer is looking for.
//!   * `LaneMajorLayout` inserts TRANSPOSES for V1's transfer model. `bmm.ddl` wants
//!     Triton's own layout with nothing prepared, so those transposes are data movement
//!     added for a consumer that is not on this path. (It is also why the stage-3
//!     reduction check in `tests/golden_sched.rs` is structural rather than
//!     axis-for-axis: the C++ golden reduces along the transposed axis BECAUSE that pass
//!     ran.)
//!   * `GridIndexChains` rebuilds tile-index expressions in the one form V1's
//!     `QueryMapArithCollapse` can fold into a per-core constant. It is a workaround for
//!     a hole in that pass, and the hole is not ours.
//!
//!   The two REFUSALS their goldens record still stand and are still tested: `swiglu_mlp`
//!   at stage 2 ("not a contiguous flat block") and `attention_flash_causal` at stage 4
//!   ("bounds are not all constant") -- measurements of the C++ chain, kept so causal's
//!   position-dependent trip count cannot be misread as a defect here.

pub mod consumer;
pub mod from_ttir;

pub mod ir;
pub mod passes;
pub mod text;

pub use ir::{Module, Op, OpKind, Ssa};
use ktir_core::ddl_binds;

/// Every way this crate refuses.
///
/// FAIL CLOSED: an unsupported construct is an error that NAMES it. A port that
/// silently lowers part of a kernel is the failure mode this type exists to make
/// unrepresentable -- there is no `Option`-returning "best effort" entry point.
///
/// `pass` is the pass that refused, so a diagnostic reads like the C++ one it is
/// ported from (`"spyre-dot-to-linalg: ..."`, `"PlanCorelets: ..."`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub pass: &'static str,
    pub message: String,
}

impl Refusal {
    pub fn new(pass: &'static str, message: impl Into<String>) -> Refusal {
        Refusal {
            pass,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.pass, self.message)
    }
}

pub type Result<T> = std::result::Result<T, Refusal>;

/// One pass of a pipeline table: a named step plus the function that runs it.
/// Both drivers' tables are `[(name, Pass); N]`, walked by one runner.
pub type Pass = fn(&mut Module, &[i64]) -> Result<()>;

/// Run `make_ktir`'s pipeline, in `make_ktir`'s order, on a ttir value.
///
/// After every pass the SSA verifier runs ([`passes::verify_defs`]): a module
/// that uses a value nothing defines is refused the moment the pass that left
/// it that way completes, naming that pass.
///
/// `grid` is the launch grid, fastest-varying axis first -- the same list
/// `spyre.passes.add_ktir_lowering(pm, list(options.grid))` threads into the C++
/// pipeline. An empty grid keeps `DistributeWork`'s single-axis heuristic, and a
/// multi-axis kernel then RED-stops rather than guessing a block count.
/// One runner, one pipeline table: each row is a pass, and the runner runs the
/// SSA verifier after EVERY entry, so no pass can be added to `make_ktir`
/// without a verify line following it and none can be quietly skipped. A row's
/// comment says why the pass sits where it sits.
pub fn make_ktir(module: &mut Module, grid: &[i64]) -> Result<()> {
    let pipeline: [(&'static str, Pass); 18] = [
        // FIRST, while the lane ramps are still `tt.make_range`: a row top-k's rounds are proven
        // over the ramps they read, and the selection leaves none of them behind.
        ("make_ktir:select_topk", |m, _| passes::select_topk::run(m)),
        // A select on a ramp compare that holds uniformly is its operand — read off the same
        // `tt.make_range`.
        ("make_ktir:fold_ramp_selects", |m, _| {
            passes::fold_ramp_selects::run(m)
        }),
        // A contraction's kernel scaled along its output axis scales the output instead — before
        // the sink, which then takes the scale's spread along the output rows with the rest.
        ("make_ktir:scale_contractions", |m, _| {
            passes::scale_contractions::run(m)
        }),
        // A contraction against a parameter whose activations are quantized per row contracts
        // codes — once the parameter's own scale is on the output, so the kernel is its codes
        // alone, and before the sink, which then quantizes each broadcast activation once, over
        // its source.
        ("make_ktir:quantize_activations", |m, _| {
            passes::quantize_activations::run(m)
        }),
        // An op over broadcasts runs once over their sources, before any pass lowers an op at the
        // broadcast shape: the selections above have taken the broadcasts their rounds read.
        ("make_ktir:sink_broadcasts", |m, _| {
            passes::sink_broadcasts::run(m)
        }),
        // A gathered-block contraction whose entries leave cores idle reads its blocks' column
        // blocks, one an entry — over the one-row contraction the sink left, and before the lane
        // ramp its index adds is staged and the index it computes is spilled.
        ("make_ktir:split_gathered_blocks", |m, _| {
            passes::split_gathered_blocks::run(m)
        }),
        // Then: a lane ramp is a compile-time constant read from memory, so every later pass —
        // the gather spill included, whose indices may be computed from one — sees a load.
        ("make_ktir:stage_lane_ramps", |m, _| {
            passes::stage_lane_ramps::run(m)
        }),
        // A row→column reshape is a relayout; it lowers to ops every later pass already lowers.
        ("make_ktir:relayout_row_vectors", |m, _| {
            passes::relayout_row_vectors::run(m)
        }),
        // Its mirror: a row reduction read as a vector is a column relaid as a row — before the
        // gather spill, whose index may be one.
        ("make_ktir:relayout_reduced_vectors", |m, _| {
            passes::relayout_reduced_vectors::run(m)
        }),
        // Every later pass reads a gather's indices from memory, so a computed index is given its
        // index buffer before any of them runs.
        ("make_ktir:spill_gather_indices", |m, _| {
            passes::spill_gather_indices::run(m)
        }),
        // Every pass that reshapes a gather has run, and the descriptors are not yet lowered:
        // each gather of a parameter's rows is recorded for whoever binds the kernel.
        ("make_ktir:record_gathered_tables", |m, _| {
            passes::record_gathered_tables::run(m)
        }),
        ("make_ktir:dot_to_linalg", |m, _| {
            passes::dot_to_linalg::run(m)
        }),
        ("make_ktir:convert_ttir_to_ktdp", |m, _| {
            passes::convert_ttir_to_ktdp::run(m)
        }),
        ("make_ktir:distribute_work", |m, g| {
            passes::distribute_work::run(m, g)
        }),
        // The BAKE'S ENTRY chooses the generation ONCE: every reader below is
        // generic over `G`, and this row — the one place the pipeline enters
        // them — names the baked generation.
        ("make_ktir:legalize_types", |m, _| {
            passes::legalize_types::run::<ddl_binds::Baked>(m)
        }),
        ("make_ktir:canonicalize", |m, _| {
            passes::canonicalize::run(m)
        }),
        ("make_ktir:decompose_dense_constants", |m, _| {
            passes::decompose_dense_constants::run(m)
        }),
        ("make_ktir:plan_corelets", |m, _| {
            passes::plan_corelets::run(m)
        }),
    ];
    for (name, pass) in pipeline {
        pass(module, grid)?;
        passes::verify_defs::verify_module_defs(module, name).map_err(|v| v.refusal())?;
    }
    Ok(())
}
