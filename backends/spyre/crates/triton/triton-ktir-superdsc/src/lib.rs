// SPDX-License-Identifier: Apache-2.0

//! ADAPTER: our KTIR value -> `ktir-superdsc`'s request type and per-kind entry points.
//!
//! # WHAT THIS IS AND IS NOT
//!
//! It is NOT a lowering. Every descriptor decision belongs to `ktir-superdsc`, whose output is
//! validated by byte-identity against a bake proven on silicon. This crate's whole job is to
//! present our KTIR in the shape that crate's door takes:
//!
//! ```text
//!   our Module --(triton_ktir::handoff)--> ktir_core::IRFunction
//!                                              |
//!                                              +--> KtirNode { func, program, bindings, ... }
//!                                                        |
//!                                                        +--> emit::{rmsnorm, attn_at, ...}
//! ```
//!
//! # THE FIVE FIELDS, AND WHICH ARE HARD
//!
//! `KtirNode` is `{ func, program, bindings, mask, node_out_tid }`. Four are mechanical:
//!
//! * `func` — [`triton_ktir::handoff::lower`] already builds it. Their type wants `'static`, so
//!   the arena is [`ktir_core::arena::Arena::global`].
//! * `bindings` — a `BufferId` per parameter, in order. Their crate treats these as opaque keys
//!   and never asks what a buffer is, so parameter position IS the numbering.
//! * `mask` / `node_out_tid` — `None` for everything we emit today.
//!
//! **`program` is the one that is not mechanical**, and it is the whole open question:
//! [`Program`] names what a program COMPUTES (`RmsNorm`, `Attn`, `Matmul`,
//! `Elementwise(Silu)`, …). Their producer knows it because it built the node from a tape.
//! We have to say it about a Triton kernel.
//!
//! # WHY THAT IS NOT AUTOMATICALLY A "RECOGNIZER"
//!
//! Their `Program` doc says the kind "is NOT derivable … a pointwise KTIR body is the same
//! op-DAG shape whichever function it applies". That is true of THEIR producer's KTIR and
//! false of ours: we emit `arith.addf` where an add is meant and `arith.mulf` where a multiply
//! is, so `Elementwise(Add)` is a 1:1 op mapping, not pattern matching.
//!
//! The fused kinds are the real question, and there are two honest answers — the choice is the
//! owner's, not this crate's:
//!
//! 1. **Source provenance.** Triton names these things: a `@triton.jit` helper called `rmsnorm`,
//!    a `tl.sigmoid` call the frontend sees BEFORE inlining, the kernel's own name. Carried as
//!    an attribute, the kind is a fact the PROGRAMMER stated -- not one the compiler inferred.
//! 2. **Structural matching.** Recognise the silu longhand, the rmsnorm shape, the online
//!    softmax. This is what "no kernel recognizers, no algorithm names in the compiler" rules
//!    out, and it is fragile in exactly the way that constraint anticipates.
//!
//! Until that is settled, [`drive`] takes the `Program` as an ARGUMENT. The driver states it per
//! fixture, so bring-up is not blocked on the design decision and no classifier is smuggled in
//! by accident.

use ktir_core::arena::Arena;
use ktir_superdsc::emit::{self, EmittedOp};
use ktir_superdsc::ktir_node::{BufferId, KtirNode, Program, ValueDims, ValueShapes};
use ktir_superdsc::placement::BundleLayout;

// dxp's door, behind `dxp`: the lowering reads `layout` alone, and carries no dxp edge.
#[cfg(feature = "dxp")]
pub mod bake;
// THE FOURTEEN CONFIGURATIONS. `examples/bake_py` (the dxp bake) and `triton-numeric` (the
// emulator's NUMERIC check) both need "what is `rope_q32`?" answered, and a configuration restated
// in two places is one that drifts in one of them -- see the module's own `rope_q32` note, where a
// second statement of the grid left 252 of 256 token positions unwritten and still baked.
pub mod cases;
pub mod layout;

/// What went wrong, and at which stage.
#[derive(Debug, Clone)]
pub struct Error {
    pub stage: &'static str,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.stage, self.message)
    }
}

/// Our Triton-free module as their request type.
///
/// Run [`triton_ktir::passes::to_ktir`] first — [`triton_ktir::handoff::lower`] refuses every
/// `tt.*` op by name, which is what keeps a half-converted module from reaching a device program.
///
/// This is the UNCACHED door: it lowers the handoff (`to_ktir_emit::lower`, with
/// `verify_defs` inside it) every call. The splice's per-bake path goes through
/// [`node_for_compiled`], which lowers each distinct kernel once.
pub fn node_for(m: &triton_ktir::ir::Module, program: Program) -> Result<KtirNode, Error> {
    mint_node(lower_handoff(m)?, program)
}

/// One memoized compile's result, as ONE VALUE: the compile every caller of the same key
/// SHARES (a single `Arc`, never a per-caller copy of the module tree), with what is derived
/// from its module once. `Deref` to the module, so a `&CompiledKernel` reads as the `&Module`
/// every door takes.
///
/// ⛔ THE ONLY MINT is [`ModuleMemo::compile_under`], where the key names the cell and the
/// compile comes from that cell, so what a compile derives (its handoff, its value shapes) is
/// held in the compile it is derived from, and the cached door ([`node_for_compiled`]) takes
/// exactly this type.
pub struct CompiledKernel {
    kernel: std::sync::Arc<Compiled>,
}

impl std::ops::Deref for CompiledKernel {
    type Target = triton_ktir::ir::Module;
    fn deref(&self) -> &Self::Target {
        &self.kernel.module
    }
}

/// One compile: the module, its handoff ([`node_for_compiled`]) and its value shapes over the
/// kernel's parameters ([`KernelShapes`]), each derived the first time a caller asks for it and
/// shared by every caller after.
struct Compiled {
    module: triton_ktir::ir::Module,
    handoff: std::sync::OnceLock<Result<ktir_core::ir::IRFunction<'static>, Error>>,
    shapes: std::sync::OnceLock<Result<std::sync::Arc<KernelShapes>, Error>>,
}

impl Compiled {
    fn of(module: triton_ktir::ir::Module) -> std::sync::Arc<Compiled> {
        std::sync::Arc::new(Compiled {
            module,
            handoff: std::sync::OnceLock::new(),
            shapes: std::sync::OnceLock::new(),
        })
    }
}

/// One key's module: computed at most once, by whichever caller gets there first.
type ModuleCell = std::sync::Arc<std::sync::OnceLock<Result<std::sync::Arc<Compiled>, String>>>;

/// ⭐ ONE COMPILE PER KEY, EVER — the process-wide module memo, and THE ONLY MINT of
/// [`CompiledKernel`].
///
/// A bake splices the SAME kernel many times over — once per layer, per rung, per world —
/// and every one of those compiles re-ran the whole ladder over identical (source, spec,
/// grid) (MEASURED on the tp/8 fp8 bake, 2026-11-11: the module tree is megabytes at
/// bake scale, and cloning it per caller was the memo's own second cost). The compile is
/// a pure function of the key, so the second and later callers SHARE the first result:
/// one `Arc`, handed to every caller, never a deep copy. Each key owns a `OnceLock` —
/// the first caller computes, a concurrent caller for the SAME key waits on that one
/// computation, callers for different keys never wait on each other (the map is read
/// under a shared lock to find a cell, and written under an exclusive one only to insert
/// one) — and a failure is memoized like a success (the compile is pure, so a retry could
/// only say the same thing). Shared by every thread of the emit, like the splice's own
/// memos. `K` is the caller's key: what names one compile, a type of its own.
pub struct ModuleMemo<K> {
    cells: std::sync::RwLock<std::collections::BTreeMap<K, ModuleCell>>,
}

impl<K: Ord> Default for ModuleMemo<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord> ModuleMemo<K> {
    pub const fn new() -> ModuleMemo<K> {
        ModuleMemo {
            cells: std::sync::RwLock::new(std::collections::BTreeMap::new()),
        }
    }

    /// The compile under `key`, computed once: the key names the cell, the compile comes from
    /// that cell. A `None` key (a spec the caller's key cannot spell injectively) is never
    /// memoized: it compiles every time, into a compile of its own, so the caller's type is one
    /// shape.
    pub fn compile_under(
        &self,
        key: Option<K>,
        compile: impl FnOnce() -> Result<triton_ktir::ir::Module, String>,
    ) -> Result<CompiledKernel, String> {
        let Some(key) = key else {
            return Ok(CompiledKernel {
                kernel: Compiled::of(compile()?),
            });
        };
        let held = self
            .cells
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .cloned();
        let cell = held.unwrap_or_else(|| {
            let mut cells = self.cells.write().unwrap_or_else(|p| p.into_inner());
            std::sync::Arc::clone(cells.entry(key).or_default())
        });
        match cell.get_or_init(|| compile().map(Compiled::of)) {
            Ok(kernel) => Ok(CompiledKernel {
                kernel: std::sync::Arc::clone(kernel),
            }),
            Err(e) => Err(e.clone()),
        }
    }
}

/// The CACHED door: [`node_for`] over a [`CompiledKernel`], the handoff lowered once per
/// compile.
///
/// A bake splices the SAME kernel many times over — once per layer, per rung, per world —
/// and every one of those mints re-ran the whole handoff (`to_ktir_emit::lower` plus the
/// `verify_defs` at its boundary) over an identical module (MEASURED on the tp/8 fp8
/// bake, 2026-11-11: ~666% CPU / 40+ CPU-min / 17-25 GB RSS in the build script, the
/// handoff and its arena interning high in the profile). The handoff is a pure function
/// of the module, so the lowered [`IRFunction`] is computed once per compile, held in it,
/// and shared by every caller the memo hands that compile. A compile under a `None` key
/// (never memoized) is its caller's alone, and so is its handoff.
///
/// WHY CACHING THE `IRFunction` IS SOUND: every borrow in it comes from
/// [`Arena::global()`], which is process-lived and append-only (it pins every string,
/// argument list and op it hands out and never removes one), so a cached borrow stays
/// valid and identical for the life of the process; and `IRFunction` is `Copy` over
/// those borrows, so every mint gets its own struct while SHARING the immutable
/// operations — nothing downstream can mutate what it does not own. The node's own
/// re-statements (name, bindings, mask, `node_out_tid`, `answer_rows`) are fields of
/// the `KtirNode`, rebuilt per mint, never of the cached function.
pub fn node_for_compiled(compiled: &CompiledKernel, program: Program) -> Result<KtirNode, Error> {
    let func = compiled
        .kernel
        .handoff
        .get_or_init(|| lower_handoff(&compiled.kernel.module))
        .clone()?;
    mint_node(func, program)
}

/// ⭐ THE PROGRAM'S VALUE SHAPES OVER THE CALLER'S DIMS — every value whose shape the kernel
/// computed from its constexprs ([`triton_ktir::passes::to_ktir_emit::derived_shapes`]), each
/// axis's arithmetic over the extent each kernel parameter is bound to: the binding `ints` holds
/// under the parameter's name (a parameter bound to no extent is the literal it was compiled at).
/// `params` names the kernel's parameters in its signature's order; it is read once per compile.
///
/// The compiled module's shapes are over the kernel's own parameters, so one table per compile
/// ([`ModuleMemo`]) is right for every caller of the same numbers: it is built once, and each
/// caller's values are that table and its own bindings ([`ValueDims`]). A parameter's extent is the
/// binding it was compiled at, so its number is the one the shapes hold.
pub fn value_dims(
    compiled: &CompiledKernel,
    params: impl FnOnce() -> Result<Box<[String]>, Error>,
    ints: &[(&str, ktir_superdsc::extent::Extent)],
) -> Result<ValueDims, Error> {
    let shapes = compiled
        .kernel
        .shapes
        .get_or_init(|| {
            KernelShapes::of(&compiled.kernel.module, params()?).map(std::sync::Arc::new)
        })
        .clone()?;
    let bound = shapes
        .params
        .iter()
        .map(|p| ints.iter().find(|(n, _)| n == p).map(|(_, e)| *e))
        .collect();
    Ok(ValueDims::new(shapes, bound))
}

/// A compiled kernel's value shapes ([`ValueShapes`]): its parameters' names, in its signature's
/// order, and each value the kernel computed from its constexprs, by SSA value, each axis's
/// arithmetic over those parameters, every number of it a `u32`.
struct KernelShapes {
    params: Box<[String]>,
    values: std::collections::HashMap<ktir_core::ir::Ssa, Box<[triton_frontend::ttir::Ext]>>,
}

impl KernelShapes {
    fn of(module: &triton_ktir::ir::Module, params: Box<[String]>) -> Result<KernelShapes, Error> {
        use triton_frontend::ttir::{Derive, Ext};
        fn checked(e: &Ext) -> Result<(), Error> {
            u32::try_from(e.get()).map_err(|_| Error {
                stage: "value-dims",
                message: format!("a shape extent {} is not a u32", e.get()),
            })?;
            match e.derive() {
                None | Some(Derive::Param(_)) => Ok(()),
                Some(Derive::Mul(a, b) | Derive::Div(a, b)) => checked(a).and(checked(b)),
            }
        }
        let shapes =
            triton_ktir::passes::to_ktir_emit::derived_shapes(module).map_err(|e| Error {
                stage: "value-dims",
                message: e.to_string(),
            })?;
        let values = shapes
            .into_iter()
            .map(|(v, s)| {
                let axes: Box<[Ext]> = s.exts().collect();
                axes.iter().try_for_each(checked)?;
                Ok((v, axes))
            })
            .collect::<Result<_, Error>>()?;
        Ok(KernelShapes { params, values })
    }
}

impl ValueShapes for KernelShapes {
    fn shape(
        &self,
        v: ktir_core::ir::Ssa,
        params: &[Option<ktir_superdsc::extent::Extent>],
    ) -> Option<Box<[ktir_superdsc::extent::Extent]>> {
        use ktir_superdsc::extent::Extent;
        use triton_frontend::ttir::{Derive, Ext};
        fn resolve(e: &Ext, params: &[Option<Extent>]) -> Extent {
            let n = u32::try_from(e.get())
                .expect("every number of the table is a u32, checked as it was built");
            match e.derive() {
                None => Extent::lit(n),
                Some(Derive::Param(ix)) => params
                    .get(ix.0 as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(Extent::lit(n)),
                Some(Derive::Mul(a, b)) => resolve(a, params).times(resolve(b, params)),
                Some(Derive::Div(a, b)) => resolve(a, params).per(resolve(b, params)),
            }
        }
        self.values
            .get(&v)
            .map(|axes| axes.iter().map(|e| resolve(e, params)).collect())
    }
}

/// The handoff itself, unstated above so the compile's cell cannot interleave with the
/// lowering.
fn lower_handoff(m: &triton_ktir::ir::Module) -> Result<ktir_core::ir::IRFunction<'static>, Error> {
    triton_ktir::passes::to_ktir_emit::lower(m, Arena::global()).map_err(|e| Error {
        stage: "handoff",
        message: e.to_string(),
    })
}

/// The mint both doors share: positional `BufferId`s over the lowered function.
fn mint_node(
    func: ktir_core::ir::IRFunction<'static>,
    program: Program,
) -> Result<KtirNode, Error> {
    // PARAMETER POSITION IS THE BUFFER NUMBER. Their crate documents `BufferId` as opaque —
    // it renders an operand name for it and looks it up in a `BundleLayout`, never asking what
    // the buffer holds, because extents/strides/format all come from the program's own
    // `ktdp.construct_memory_view`. So there is nothing to invent here.
    let bindings: Vec<BufferId> = (0..func.arguments.len())
        .map(|i| BufferId::new(i as u32))
        .collect();
    Ok(KtirNode {
        func,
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

/// Hand one node to the entry point its `Program` names, under a layout DERIVED FROM THE PROGRAM.
///
/// The layout comes from [`layout::for_regions`] over the node's own
/// [`regions`](emit::lower_ktir_to_superdsc::regions) — the same parameter walk the chosen body
/// reads, so the memory plan and the descriptors that address through it are built from ONE reading
/// of the program. See [`layout`] for why `None` is not an option for two of the bodies.
///
/// [`emit_node_with`] is the same call with the layout stated explicitly; it exists so the
/// no-layout arm stays MEASURABLE from the same binary, and so a caller that wants to INSPECT the
/// plan can build it itself.
pub fn emit_node<T: ktir_superdsc::collective::Tp>(
    node: &KtirNode,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let regions = emit::lower_ktir_to_superdsc::regions(node).map_err(|e| Error {
        stage: "regions",
        message: format!("{e:?}"),
    })?;
    let l = layout::for_regions(node, &regions)?;
    emit_regions(node, &regions, Some(&l))
}

/// [`emit_node`] with the layout stated by the caller — `None` selects `ktir-superdsc`'s unit-test
/// arm (per-op `segment_base(arg_index)`, no scale registry). The DRIVER's `KTIR_NO_LAYOUT=1` path,
/// kept so "did adding a layout change this verdict?" is a question one binary can answer.
pub fn emit_node_with<T: ktir_superdsc::collective::Tp>(
    node: &KtirNode,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let regions = emit::lower_ktir_to_superdsc::regions(node).map_err(|e| Error {
        stage: "regions",
        message: format!("{e:?}"),
    })?;
    emit_regions(node, &regions, layout)
}

fn emit_regions<T: ktir_superdsc::collective::Tp>(
    node: &KtirNode,
    regions: &[emit::lower_ktir_to_superdsc::Region],
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let mut sym = 0i64;
    let name = node.func.name;

    let out = match node.program {
        Program::RmsNorm => {
            emit::lower_ktir_to_superdsc::rmsnorm(name, node, regions, &mut sym, layout)
        }
        Program::ScalarMul => {
            emit::lower_ktir_to_superdsc::scalarmul(name, node, regions, &mut sym, layout)
        }
        Program::Elementwise(kind) => {
            // NO BROADCAST FLAGS: this per-NODE door takes regions the caller already resolved and
            // has no program to prove a broadcast chain from. The whole-function walk is what
            // recognises `m[:, None]` and states the axes; here an empty slice says "every operand is
            // dense", which is what a `Program::Elementwise` node with resolved regions is.
            emit::lower_ktir_to_superdsc::elementwise(name, kind, regions, &[], &mut sym, layout)
        }
        Program::SiluMul => emit::lower_ktir_to_superdsc::silumul(name, regions, &mut sym, layout),
        Program::LmLast => {
            emit::lower_ktir_to_superdsc::lmlast(name, node, regions, &mut sym, layout)
        }
        Program::BlockCopy => {
            emit::lower_ktir_to_superdsc::block_copy(name, regions, &mut sym, layout)
        }
        Program::Transpose => {
            emit::lower_ktir_to_superdsc::transpose(name, regions, &mut sym, layout)
        }
        // `matmul` threads a per-BUNDLE fp8 activation-quantize dedup set. One node at a time
        // here, so a fresh set per call is correct; a real bundle walk threads one across nodes.
        //
        // ⛔ AND IT NEEDS THE B ORIENTATION, WHICH IS READ FROM THE NODE'S OWN `indexing_maps` — never
        // defaulted. The framing of the W REGION is `[n, k]` for the transpose-B form and `[k, n]` for
        // the plain one, the extent guards inside `matmul` read that framing, and at `k == n` neither
        // is recoverable from the extents (granite's `[4096, 4096]` output projection). This door
        // lowers ONE program per node, so it reads the node's `linalg.matmul` ops and requires them to
        // agree; the whole-function door proves it per op, which is what a multi-matmul kernel needs.
        Program::Matmul => {
            let mms: Vec<_> = node
                .func
                .operations
                .iter()
                .filter(|o| o.op_type == ktir_core::opkind::OpKind::LinalgMatmul)
                .collect();
            let mut orient = None;
            let mut disagree = false;
            for op in &mms {
                match emit::whole_function::matmul_b_orientation(&node.func, op) {
                    Err(e) => {
                        return Err(Error {
                            stage: "b-orientation",
                            message: e.message,
                        });
                    }
                    Ok(b) => match orient {
                        None => orient = Some(b),
                        Some(prev) if prev != b => disagree = true,
                        Some(_) => {}
                    },
                }
            }
            let Some(b) = orient.filter(|_| !disagree) else {
                return Err(Error {
                    stage: "b-orientation",
                    message: format!(
                        "{name}: this node states `Program::Matmul` but its function holds {}                          `linalg.matmul` op(s){} — so there is no ONE proven B orientation for the                          single descriptor this door emits. The orientation decides which of the W                          region's two extents is K and cannot be recovered from the extents at                          `k == n`, so it is refused rather than assumed. The whole-function door                          (`emit_whole`) proves it per op.",
                        mms.len(),
                        if disagree {
                            ", and they do not agree"
                        } else {
                            ""
                        }
                    ),
                });
            };
            // One program is its own bundle here, so its quantize set starts empty.
            let mut quantized = emit::ktir_matmul_fp8::QuantizedActivations::default();
            emit::lower_ktir_to_superdsc::matmul_oriented(
                name,
                regions,
                &mut sym,
                layout,
                &mut quantized,
                emit::lower_ktir_to_superdsc::MatmulProof {
                    b,
                    // The per-`Program` door's operands are whole staged tensors, not windows of
                    // the caller's parameters — the fact the spurious-pad drop discriminates on.
                    origin: emit::lower_ktir_to_superdsc::OperandOrigin::Staged,
                    // ⭐ NO HEAD-MAJOR o_proj HANDOFF HERE. That fact is minted from a spyre
                    // BUNDLE's attention-output row count (mq == 1 over a multi-slab head dim) and
                    // is the spyre caller's to state; this Triton producer states no bundle facts,
                    // so its matmul takes no head-major handoff.
                    headmajor: None,
                },
            )
        }
        // THE NOT-YET-LOWERED VOCABULARY, REFUSED BY NAME — enumerated, never `_`, so a new
        // `Program` variant is E0004 here rather than a surprise at emission. None of these has a
        // row on this ladder: the splice's registry produces none of them (its by-name refusals
        // stop their SubOps at the producer), so a node carrying one here is a ROUTING CHANGE, not
        // a missing arm — the day the splice learns to produce one, its arm moves out of this
        // group and takes a real entry point with it. (The MoE programs are no longer variants at
        // all — the MoE lowers only from `kernels/moe.py` through KTIR.)
        //
        // `EmbedRowGather` and `ChainStage` are HERE and only here: their bodies (the slab
        // gather, the restickify transpose, the row gather, the relayout; the three one-entry
        // table gathers) are the SPYRE door's — `ktir_superdsc_door`'s `lk::embed_row_gather`
        // and `lk::chain_stage`, the `#603` chained head — minted by the spyre-side emitter and
        // refused by name at the splice's registry, so a node carrying either into THIS crate is
        // a routing change, not a missing arm.
        Program::RmsNormUnit
        | Program::TanhSoftCap
        | Program::ScalarWeightMul
        | Program::Reshape
        | Program::WindowedRmsNorm { .. }
        | Program::EmbedRowGather { .. }
        | Program::ChainStage { .. } => {
            return Err(Error {
                stage: "program",
                message: format!(
                    "{:?} has no entry point on the Triton ladder — the splice produces none of \
                     these, so a node carrying one here is a routing change, not a missing arm",
                    node.program
                ),
            });
        }
        // ⭐ THE SAMPLER IS THE ATTENTION'S OWN CLASS HERE: a multi-op whole-function
        // body (whole-row reduces, the equality chain, the f32 selection) over
        // THIRTEEN parameters — lowered from its compiled ops through the
        // whole-function door (`emit_whole`), and a per-`Program` dispatch would be a
        // second, hand-rolled path. Do not add one.
        Program::Sample
        | Program::PagedAttn
        | Program::PagedKvWrite
        | Program::KvQuantize
        | Program::Moe => {
            return Err(Error {
                stage: "program",
                message: format!(
                    "{:?} is a whole-function body — `emit_whole` is its door, and a \
                     per-`Program` dispatch would be a second, hand-rolled path",
                    node.program
                ),
            });
        }
        // THE MONOMORPHISATION DOOR. `rope_at::<HD>` is not reachable without the geometry, and
        // the geometry is a const parameter, so `Program::Rope` is refused here and driven from
        // `drive_rope` which takes it explicitly. Refused rather than defaulted: a wrong head
        // count is a silently wrong grouping.
        Program::Rope => {
            return Err(Error {
                stage: "program",
                message: format!(
                    "{:?} crosses the model-geometry const door (`rope_at::<HD>`), so it cannot \
                     be dispatched from a runtime `Program`. Call the generic entry with the \
                     fixture's own tl.constexpr values",
                    node.program
                ),
            });
        }
    };
    // ⛔ Every body here is held to the column windows its program states, the spyre door's law
    // (`column_windows_are_honoured`); a whole-tensor node passes without looking.
    out.and_then(|ops| {
        emit::lower_ktir_to_superdsc::column_windows_are_honoured(name, regions, &ops)?;
        Ok(ops)
    })
    .map_err(|e| Error {
        stage: "ktir-superdsc",
        message: format!("{e:?}"),
    })
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE MODEL-GEOMETRY CONST DOOR
//
//  `rope_at::<HD>` and `attn_at::<NQH, NKVH, HD>` are const-generic because the head geometry
//  parameterises the DEVICE layout — GQA grouping, slabs, head strides — so a branch on it is a
//  branch on a const the compiler can hold onto (`rope_at`'s own doc: "the collapsed RoPE form and
//  the slab RoPE form become TWO INSTANTIATIONS rather than two arms of one function"). A runtime
//  `Program` cannot reach them; something has to name the triple.
//
//  ⛔ THE VALUES ARE THE FIXTURE'S OWN `tl.constexpr`, READ, NEVER DEFAULTED. `HEAD_DIM`, `H` and
//  `GQA` are constexpr parameters of the kernels themselves (`attention_flash.py` line 339-343,
//  `rope.py` line 132-135) and are recorded per configuration in
//  `test/experiment1/index.json`'s `constexprs`, which `run_experiment1.py` fills from the
//  fixture's own `constexprs()` (line 174/223, `constexprs=ce`). A DEFAULT here would be a wrong
//  GQA grouping — every query head reading the wrong kv plane — with nothing to catch it, so the
//  driver refuses a configuration whose keys it cannot read.
//
//  ⛔ AND `GQA` IS THE GROUPING, NOT THE KV HEAD COUNT. `attention_flash.py`: "a query head reads
//  the kv plane it shares, `off_h // GQA`" and "the kv planes are nkvh-deduped, so their descriptor
//  extent is `H // GQA` planes". So NQH = H and NKVH = H / GQA — the division is the whole point,
//  and inverting it is exactly the silent mis-grouping the const door exists to make visible.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// WHICH AXIS IS OUTERMOST in a roped `[·, head_dim]` plane — the fact the view's SHAPE cannot
/// state, and therefore the one that has to be said out loud.
///
/// ⛔⛔⛔ THE TWO ORDERS PRODUCE THE SAME `regions()` SHAPE AND DIFFERENT BYTES. `rope_kv8`'s `x`
/// view is `[2048, 128]`; so is a token-major `[256, 8·128]` plane reinterpreted as `[rows·heads,
/// hd]`. Nothing in the program distinguishes them, `declare_arrangement`'s `addr_eq` admits a
/// same-total contiguous reshape, and the footprint guard sees one buffer of the right size — so a
/// mismatch here is not caught anywhere and comes out as a wrong answer.
///
/// ⭐⭐⭐ AND IT IS NOW SETTLED, BY THE PRODUCER `rope_at` WAS WRITTEN AGAINST. It is
/// [`TokenMajor`](RopeRows::TokenMajor). `KtirFunc::rope` (scratchy
/// `lower_subtile_tape_to_ktir.rs:3527`) is the whole argument in five lines:
///
/// ```text
///   let mh = rows * heads;
///   let x_view = self.view_shaped(x_t, mh, hd);          // the `[rows·heads, hd]` view
///   for ri in 0..rows {
///       let rbase = self.idx(ri * heads);                // ← THE ROW BASE OF POSITION ri
///       let xf_acc = self.tile(x_view, rbase, zero, heads, half);   // heads ROWS TALL
///       let cos1 = self.load_1d(cos_t, rows * tbl_cols, ri * tbl_cols, half);
///       let cosb = self.broadcast(cos1, vec![heads, half], 0);      // ONE row, over those heads
/// ```
///
/// Position `ri` occupies rows `ri·heads .. ri·heads + heads`, one row per head, and the SINGLE
/// cos/sin row of that position is broadcast across exactly those rows. So the row index is
/// `token·heads + head` — token outermost, head the FAST row axis. Head-outermost rows would make
/// that same tile `heads` CONSECUTIVE TOKENS of one head, every one of them rotated by position
/// `ri`'s angle, which is the silent-garbage case this enum exists to name.
///
/// ⭐ THE CONSUMER SIDE AGREES INDEPENDENTLY: scratchy's own door
/// (`ktir_superdsc_door.rs`, the rope arm) derives `heads = ins[0].r_len.get()` — the x ACCESS TILE's row
/// extent — and then `mq = v_rows / heads`. The tile's rows ARE the head axis, inside one token, or
/// that derivation reads a token count as a head count.
///
/// ⭐ AND IT IS THE SAME BYTES AS THE PLANE ATTENTION READS. Row-major `[mq, heads·hd]` puts
/// element `(ri, h·hd + d)` at flat `ri·heads·hd + h·hd + d`, which IS row `ri·heads + h`, column `d`
/// of the tall `[mq·heads, hd]` view — the contiguous reshape `addr_eq` admits. A head-outermost
/// tall view is instead the reshape of `[heads, mq, hd]`, i.e. the TRANSPOSED plane.
///
/// ⛔ DO NOT READ `rope_at`'s COLLAPSE COMMENT AS THE OTHER ANSWER. It says "head `h` row `r` of the
/// roped `[mq, heads*hd]` tensor sits at `h*mq*hd + r*hd`, and a `[heads*mq, hd]` view indexed
/// `h*mq + r` gives exactly `(h*mq+r)*hd`" — that is the DEVICE offset of a stick-scattered
/// `[mq, total]` tensor (`dev_off: [r,c] → (c/64)·(mq·64) + r·64 + c%64`), where the column-stick
/// scattering has already made head-major contiguous ON CARD. It is a statement about the device
/// arrangement of the wide plane, not about the row order of the host view, and mistaking the two is
/// what makes a head-major fixture look plausible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeRows {
    /// Row = token, head in COLUMNS: the `[mq, heads·hd]` plane `rope_at` addresses, whose device
    /// offset for `(row r, head h)` is the `["row", "head", "feat"]` nest over `[mq, heads, hd]`.
    TokenMajor,
    /// Row = `head·n_tok + token`, i.e. head OUTERMOST — what `rope.py` builds
    /// (`x = torch.randn(h * n_tok, head_dim)`, `offs_m = off_h * N_TOK + start_m * BLOCK_M`).
    HeadMajor,
}

/// `Program::Rope` at its const head dim.
///
/// `mq`/`total` are the roped plane's TOKEN ROWS and FULL WIDTH (`heads · head_dim`) — the two
/// numbers `[rows·heads, hd]` cannot separate, since `v_rows = mq · heads` is one equation in two
/// unknowns. They come from the fixture's `N_TOK` and `H · HEAD_DIM`, and are CROSS-CHECKED against
/// the output view here so a geometry that does not belong to this program is a refusal, not an
/// address.
pub fn drive_rope<T: ktir_superdsc::collective::Tp>(
    node: &KtirNode,
    head_dim: u32,
    mq: u32,
    total: u32,
    rows: RopeRows,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let name = node.func.name;
    let r = emit::lower_ktir_to_superdsc::regions(node).map_err(|e| Error {
        stage: "regions",
        message: format!("{e:?}"),
    })?;
    // x, cos, sin, out — `KtirFunc::rope`'s parameters, and `RopeAt`'s four names in order.
    let (ins, out) =
        emit::lower_ktir_to_superdsc::split_out(name, &r, layout, 3).map_err(|e| Error {
            stage: "ktir-superdsc",
            message: format!("{e:?}"),
        })?;
    if head_dim == 0 || total == 0 || !total.is_multiple_of(head_dim) {
        return Err(Error {
            stage: "geometry",
            message: format!(
                "{name}: head_dim {head_dim} does not divide the roped width {total} — the fixture's \
                 own `HEAD_DIM` and `H · HEAD_DIM` must agree, and `rope_at` derives its head count \
                 as `total / hd`"
            ),
        });
    }
    let heads = total / head_dim;
    // THE CROSS-CHECK. `rope_at` addresses a `[mq, total]` plane through a `[rows·heads, hd]` view,
    // so the geometry crossed and the program's own view have to reconcile — `v_cols` IS the head
    // dim (`Region`'s doc: "`KtirFunc::rope` views `x` as `[rows·heads, hd]`, so this states the
    // HEAD DIM directly") and `v_rows` is `mq · heads`. Without this a wrong `H` would silently
    // rescale every per-(row, head) offset.
    if (out.v_rows.get(), out.v_cols.get()) != (mq * heads, head_dim) {
        return Err(Error {
            stage: "geometry",
            message: format!(
                "{name}: the output t{} states a `[{}, {}]` view, but head_dim {head_dim} with \
                 {mq} token row(s) and {heads} head(s) makes it `[{}, {head_dim}]` — the geometry \
                 crossed does not belong to this program",
                out.tid,
                out.v_rows.get(),
                out.v_cols.get(),
                mq * heads,
            ),
        });
    }
    // ⛔⛔⛔ AND THE ROW ORDER, WHICH THE SHAPES CANNOT SETTLE AND `KtirFunc::rope` DOES. Token
    // outermost — see [`RopeRows`] for the five lines of the producer that settle it and for the two
    // independent confirmations (its consumer door reads `heads` off the x tile's ROW extent; the
    // token-major tall view is the contiguous reshape of the `[mq, heads·hd]` plane attention reads).
    // `rope.py` indexes `off_h * N_TOK + start_m * BLOCK_M` over an `[H · N_TOK, HEAD_DIM]` buffer,
    // i.e. HEAD outermost, so THE KERNEL IS THE SIDE THAT IS WRONG. Same element count, same view
    // shape, different byte for every (r, h) but (0, 0) — so emitting anyway is the
    // silent-wrong-answer case, and it is refused BY NAME.
    if rows != RopeRows::TokenMajor {
        return Err(Error {
            stage: "geometry",
            message: format!(
                "{name}: this program's roped plane is HEAD-MAJOR in rows (row = head·{mq} + token, \
                 which is `rope.py`'s `offs_m = off_h * N_TOK + start_m * BLOCK_M` over an \
                 `[H · N_TOK, HEAD_DIM]` buffer) while the rope this adapter drives is TOKEN-major: \
                 `KtirFunc::rope` views the plane as `[rows·heads, hd]`, tiles it `heads` rows tall at \
                 row base `ri·heads` for position `ri`, and broadcasts that position's ONE cos/sin \
                 row across those rows — so row = token·{heads} + head. Both views are \
                 `[{}, {head_dim}]`, so no shape check, no arrangement check (`addr_eq` admits a \
                 same-total contiguous reshape) and no footprint guard distinguishes them: lowering \
                 this would place every (row, head) block at another block's address and report \
                 success. THE KERNEL IS THE SIDE THAT CHANGES — a head-major nest in `rope_at` would \
                 also have to transpose the `[mq, heads·hd]` plane its attention consumer reads.",
                out.v_rows.get(),
            ),
        });
    }
    let mut sym = 0i64;
    let a = emit::lower_ktir_to_superdsc::RopeAt {
        name,
        x: ins[0].name(),
        cos: ins[1].name(),
        sin: ins[2].name(),
        out: out.name(),
        t: out.tid,
        mq: ktir_superdsc::extent::Extent::lit(mq),
        total: ktir_superdsc::extent::Extent::lit(total),
        head: ktir_superdsc::extent::Extent::lit(head_dim),
        sym_id_base: &mut sym,
        layout,
    };
    // THE DOOR. Enumerated, so a head dim outside the set is a refusal naming it rather than a
    // monomorphisation nobody asked for; 64/128/256 are the head dims this tree's fixtures state
    // (`rope.py`'s `HEAD_DIM = 128`). The table a lane-factor rotate reads is the lowering's to
    // resolve off `layout` — the registry the consumer ladder's layout fills the same way.
    let out = match head_dim {
        64 => emit::lower_ktir_to_superdsc::rope_at::<T, 64>(a),
        128 => emit::lower_ktir_to_superdsc::rope_at::<T, 128>(a),
        256 => emit::lower_ktir_to_superdsc::rope_at::<T, 256>(a),
        other => {
            return Err(Error {
                stage: "geometry",
                message: format!(
                    "{name}: head_dim {other} has no `rope_at::<HD>` instantiation here (64, 128, \
                     256). It is a CONST parameter of the device layout, so a new head dim is a new \
                     arm in this match — never a runtime value threaded past the door."
                ),
            });
        }
    };
    out.map_err(|e| Error {
        stage: "ktir-superdsc",
        message: format!("{e:?}"),
    })
}

// ⛔ `drive_attn` IS DELETED (2026-09-29). It was the pattern-match door: read `H`/`GQA`/
// `HEAD_DIM` off a `Program::Attn` kernel's constexprs, pick the matching
// `attn_at::<NQH, NKVH, HD>` instantiation, and emit scratchy's prebuilt attention fragment
// assembly — substituting a hand-rolled implementation for the given Triton code. Attention
// goes through the whole-function door (`bake_py` `KTIR_WHOLE=1`): the compiled fixture's ops,
// lowered one at a time. `attn_at` itself stays in the vendored `ktir-superdsc` crate (scratchy
// still uses it); it is simply no longer reachable from our layer. Do not re-add this door.

/// THE HANDED-OFF FUNCTION AS THEIR MATCHERS READ IT, one line per op.
///
/// An instrument, not part of the compile path. Their structural readings (`program_rmsnorm_eps`,
/// `program_score_scale`, …) walk `func.operations` / `ops_deep()` looking for exact op-kind chains,
/// so when one refuses the only way to see WHY is to read the same list it read. `Debug` on
/// `IRFunction` prints the arena's whole graph and is unusable for that.
pub fn dump(node: &KtirNode) -> String {
    use std::fmt::Write as _;
    let f = &node.func;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "@{} args={} grid={:?} top={} deep={}",
        f.name,
        f.arguments.len(),
        f.grid,
        f.operations.len(),
        f.ops_deep().len()
    );
    fn walk(ops: &[ktir_core::ir::Operation<'static>], depth: usize, s: &mut String) {
        use std::fmt::Write as _;
        for o in ops {
            let pad = "  ".repeat(depth + 1);
            let res = o.result.map(|r| format!("%{} = ", r.0)).unwrap_or_default();
            let ins: Vec<String> = o.operands.iter().map(|v| format!("%{}", v.0)).collect();
            let attrs: Vec<String> = o
                .attributes
                .iter()
                .map(|(k, v)| format!("{k:?}={v:?}"))
                .collect();
            let _ = writeln!(
                s,
                "{pad}{res}{:?}({}) {}",
                o.op_type,
                ins.join(", "),
                attrs.join(" ")
            );
            for r in o.regions {
                walk(r, depth + 1, s);
            }
        }
    }
    walk(f.operations, 0, &mut s);
    s
}

/// Lower a WHOLE-KERNEL function through `ktir-superdsc`'s whole-function door.
///
/// The per-`Program` entry points read a function's parameter list as one op's operands, which is
/// exact for scratchy's one-node-per-function producer and wrong for ours -- and for IBM's C++
/// reference producer, which puts 3 `linalg.matmul` in one function for a SwiGLU MLP and 12 for a
/// decoder layer. `emit::whole_function::lower_function` walks the ops instead, handing each body
/// only its own operands' regions. It recognises nothing: an op with no 1:1 `Program` is refused by
/// name rather than assigned a node kind on the producer's behalf.
pub fn emit_whole<T: ktir_superdsc::collective::Tp>(
    node: &KtirNode,
    layout: Option<&BundleLayout>,
) -> Result<Vec<EmittedOp<T>>, Error> {
    let mut sym = 0i64;
    let quantized = &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default();
    // A program the scratchpad plan divides lowers through its walk, as the card door lowers it.
    if ktir_superdsc::emit::lx_plan::planned(node) {
        return ktir_superdsc::emit::whole_function::lower_walk(node, layout, &mut sym, quantized)
            .map_err(|e| Error {
                stage: "whole-function",
                message: format!("{e:?}"),
            });
    }
    ktir_superdsc::emit::whole_function::lower_function(node, layout, &mut sym, None, quantized)
        .map_err(|e| Error {
            stage: "whole-function",
            message: format!("{e:?}"),
        })
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE RECOGNIZER BRIDGE — one module, both `uniform_corners`, one contract.
//
//  The uniform-corner family is stated TWICE by design (this crate's leaf, `ktir-superdsc`, cannot
//  depend on the pass crate): `triton_ktir::passes::uniform_grid_corners::uniform_corners` decides
//  what the pass mints, and `ktir-superdsc`'s twin decides what the door resolves. Two statements
//  of one family are free to drift, and the one drift that already happened is why this test
//  exists: the twin unpacked `arith.index_cast` as a two-operand op, so it skipped every cast —
//  and the pass's minted spelling is `index_cast(muli(index_cast(landmark), S))`, casts all the
//  way down. The twin resolved NOTHING the pass shipped, and silently: a corner it cannot claim
//  is a refusal at the door, not a wrong answer, so nothing downstream ever compared the two.
//
//  So: both recognizers over one module, and the per-tile corner forms must AGREE. Two witnesses,
//  because the family has two spellings: the MINTED one (the pass's own `AFFINE` fixture, a
//  delinearized corner the pass rewrites) and the SHIPPED one (`mul_scale_small`, whose corner
//  arrives already canonical — the fire gate's exemption shape). The comparison is per tile and
//  slot, never per SSA — the handoff (`to_ktir_emit::lower`) owns its own numbering.
// ══════════════════════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod uniform_corners_bridge {
    use super::*;
    use ktir_superdsc::ktir_node::Elementwise;
    use triton_frontend::target::Target;
    use triton_frontend::{codegen, opt};

    /// The pass's own minting witness, from `uniform_grid_corners`'s tests: a sibling crate cannot
    /// import another's test fixture, and the assertions below re-derive the pass's own, so if
    /// either statement of the text moves, a test here fails rather than the two drifting apart.
    /// TWO deliberate differences from the pass's copy, both demanded by the road to the door: the
    /// pointer argument is stated as `index` — the form `to_ktir`'s own pointer rewrite leaves it
    /// in, because the handoff refuses a surviving pointer — and the affine sets/maps are stated
    /// as the parser's `#set`/`#map` aliases, its documented spelling for an attribute dictionary
    /// (an inline `affine_set` carries `>=`, which the dictionary's depth counter reads as a
    /// closing bracket).
    const AFFINE: &str = "\
#set0 = affine_set<(d0, d1) : (d0 >= 0, d1 >= 0)>
#map0 = affine_map<(d0, d1) -> (d0, d1)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, d1 >= 0)>
module {
  func.func @k(%q: index) attributes {grid = [16 : index]} {
    %tid = ktdp.get_compute_tile_id : index
    %c4 = arith.constant 4 : index
    %xm = arith.remui %tid, %c4 : index
    %x = arith.index_cast %xm : index to i32
    %yd = arith.divui %tid, %c4 : index
    %y = arith.index_cast %yd : index to i32
    %c64 = arith.constant 64 : i32
    %c256 = arith.constant 256 : i32
    %m = arith.muli %x, %c64 : i32
    %h = arith.muli %y, %c256 : i32
    %corner = arith.addi %h, %m : i32
    %c0 = arith.constant 0 : i32
    %v = ktdp.construct_memory_view %q, sizes: [1024, 64], strides: [64, 1] {coordinate_set = #set0, memory_space = #ktdp.spyre_memory_space<HBM>} : memref<1024x64xf16>
    %t = ktdp.construct_access_tile %v[%corner, %c0] {access_tile_order = #map0, access_tile_set = #set1} : memref<1024x64xf16> -> !ktdp.access_tile<64x64xindex>
    return
  }
}
";

    /// Both recognizers over one module; the per-tile corner forms must AGREE. Returns the
    /// pass-side forms, per tile and per corner slot (slot 0 is the view), so each witness can pin
    /// its own specifics. `None` on both sides is a constant corner — agreed absence is agreement.
    /// The comparison is per tile and slot, never per SSA — the handoff (`to_ktir_emit::lower`)
    /// owns its own numbering.
    fn assert_the_forms_agree(
        m: &triton_ktir::ir::Module,
        program: Program,
    ) -> Vec<Option<(i64, i64)>> {
        // ── THE PASS'S HALF — over the module as the pass left it ──
        let kernel = m.kernel().expect("one kernel");
        let body = kernel.regions[0].ops.clone();
        let landmark = body
            .iter()
            .find(|o| o.kind == triton_ktir::ir::OpKind::KtdpGetComputeTileId)
            .and_then(|o| o.result())
            .expect("the launch states its position");
        let index = m.def_index();
        let shipped =
            triton_ktir::passes::uniform_grid_corners::uniform_corners(&body, &index, landmark);

        // ── THE DOOR'S HALF — over the node the door actually receives ──
        let node = node_for(m, program).expect("handoff");
        let consts = ktir_superdsc::emit::lower_ktir_to_superdsc::index_constants(&node.func);
        let door =
            ktir_superdsc::emit::lower_ktir_to_superdsc::uniform_corners(&node.func, &consts);

        let mut pass_corners: Vec<Option<(i64, i64)>> = Vec::new();
        for o in body.iter() {
            if o.kind == triton_ktir::ir::OpKind::KtdpConstructAccessTile {
                for operand in &o.operands[1..] {
                    pass_corners.push(shipped.get(operand).map(|u| (u.stride, u.base)));
                }
            }
        }
        let mut door_corners: Vec<Option<(i64, i64)>> = Vec::new();
        for o in node.func.operations.iter() {
            if o.op_type == ktir_core::opkind::OpKind::KtdpConstructAccessTile {
                for operand in &o.operands[1..] {
                    door_corners.push(door.get(operand).map(|u| (u.stride, u.base)));
                }
            }
        }
        assert_eq!(
            pass_corners, door_corners,
            "the pass's recognizer and the door's twin disagree about this module's tile corners"
        );
        // NON-VACUOUS: something is claimed — else the equality above is `None == None` over an
        // empty contract.
        assert!(
            pass_corners.iter().any(|c| c.is_some()),
            "no tile corner is uniform — the recognizers agreed over nothing"
        );
        pass_corners
    }

    /// THE MINTED SPELLING. The `AFFINE` witness: the [4,4] Q/O corner arithmetic
    /// (`start_m = ctid % 4`, `off_hz = ctid / 4`, corner `= off_hz·256 + start_m·64`) lands on
    /// `ctid·64`, so the pass rewrites it to the canonical `muli(index_cast(landmark), 64)`. The
    /// module goes through `to_ktir` — the pipeline that owns the pointer rewrite and runs the
    /// corner pass — because that is the only road to the handoff, and the handoff is the road to
    /// the door. The door's twin must claim exactly what the pass minted — and the mint's
    /// `index_cast` is UNARY, the operand the twin once unpacked as two-operand and skipped, which
    /// is the drift this bridge exists to hold shut. `Elementwise(Mul)` is a TAG ONLY: nothing is
    /// emitted here, and neither recognizer reads it.
    #[test]
    fn the_door_reads_what_the_pass_mints() {
        let mut m = triton_ktir::text::parse::parse(AFFINE).expect("parse the witness");
        triton_ktir::passes::to_ktir::run(&mut m, &[4, 4]).expect("to_ktir mints the corner");

        // The pass's own chain assertion, restated: the tile's row corner IS the mint — a `muli`
        // over a UNARY `index_cast` of the landmark.
        let body = m.kernel().unwrap().regions[0].ops.clone();
        let tile = body
            .iter()
            .find(|o| o.kind == triton_ktir::ir::OpKind::KtdpConstructAccessTile)
            .expect("one tile");
        let row = tile.operands[1];
        let index = m.def_index();
        let head = index.def_of(row).expect("the corner is computed");
        assert_eq!(head.kind, triton_ktir::ir::OpKind::ArithMuli);
        let cast = index
            .def_of(head.operands[0])
            .expect("the stride's operand");
        assert_eq!(cast.kind, triton_ktir::ir::OpKind::ArithIndexCast);
        assert_eq!(cast.operands.len(), 1, "the mint's cast is unary");

        let forms = assert_the_forms_agree(&m, Program::Elementwise(Elementwise::Mul));
        assert_eq!(
            forms,
            vec![Some((64, 0)), None],
            "row corner minted as ctid·64, column corner constant"
        );
    }

    /// THE SHIPPED SPELLING. `mul_scale_small` compiles from the real fixture with its corner
    /// ALREADY canonical (`index_cast(muli(index_cast(landmark), BLOCK))` — the fire gate's own
    /// exemption shape, casts all the way down): no rewrite happens, the launch stays, and the
    /// door still has to resolve what shipped. This is the spelling production modules carry and
    /// the whole-function door actually bakes, so the bridge runs on the chain as the door
    /// receives it, not only as the pass writes it.
    #[test]
    fn the_door_reads_the_shipped_spelling() {
        let (kspec, grid, program) =
            cases::case("mul_scale_small").expect("the case table states the configuration");
        // This bridge drives the DOOR (`assert_the_forms_agree` reads the kind); the case
        // table states `mul_scale_small` as `Elementwise(Mul)` — the kind this path takes.
        let src = std::fs::read_to_string(&kspec.file).expect("read the fixture");
        let mut tt = codegen::compile(&src, &kspec, Target::spyre()).expect("codegen");
        opt::make_ttir(&mut tt).expect("make_ttir");
        let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
        triton_ktir::make_ktir(&mut m, &grid).expect("make_ktir");
        triton_ktir::passes::to_ktir::run(&mut m, &grid).expect("to_ktir");

        let forms = assert_the_forms_agree(&m, program);
        // The module's tiles: two with constant corners (the `None`s — agreed absence on both
        // sides) and two whose corner is the per-core uniform one. Whatever is CLAIMED is the
        // shipped form, and something is.
        assert!(
            !forms.is_empty()
                && forms.iter().flatten().all(|f| *f == (64, 0))
                && forms.contains(&Some((64, 0))),
            "mul_scale's claimed corners are pid·BLOCK = pid·64 — got {forms:?}"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE ROPE PATH, DRIVEN FROM THE FIXTURE — the measurement `examples/bake_py` cannot make.
//
//  `bake_py` dispatches on the runtime `Program`, so a rope stops at the model-geometry const door
//  ([`emit_regions`]) and never reaches [`drive_rope`]. Everything past that door — whether the
//  layout now serves `rope_at` (its rotate matrix P is placed, so `resolve_seg_base` has a name to
//  find rather than a panic to raise) and whether the ROW ORDER is the wall that remains — is
//  therefore only reachable from a test that crosses the door itself, with the fixture's own
//  `tl.constexpr` values.
// ══════════════════════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod rope_from_the_fixture {
    use super::*;

    /// `test/fixtures/rope.py` at `rope_kv8`'s configuration (H=8, N_TOK=256, HEAD_DIM=128,
    /// BLOCK_M=64, HALF=64, grid [4, 8]) — the same values `examples/bake_py`'s `rope_kv8` case and
    /// `pure_rust_ktir.rs`'s `rope_ce` state, so the three cannot drift about what the configuration
    /// is.
    fn rope_kv8() -> ktir_superdsc::ktir_node::KtirNode {
        use triton_frontend::codegen::{ArgSpec, KernelSpec};
        use triton_frontend::semantic::Val;
        use triton_frontend::target::Target;
        let mut signature = std::collections::HashMap::new();
        for p in ["desc_x", "desc_cos", "desc_sin", "desc_o"] {
            signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("signature"));
        }
        let mut constexprs = std::collections::HashMap::new();
        for (k, v) in [
            ("H", Val::Int(8)),
            ("N_TOK", Val::Int(256)),
            ("HEAD_DIM", Val::Int(128)),
            ("BLOCK_M", Val::Int(64)),
            ("HALF", Val::Int(64)),
        ] {
            signature.insert(
                k.to_string(),
                ArgSpec::parse("constexpr").expect("constexpr"),
            );
            constexprs.insert(k.to_string(), v);
        }
        let file = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crate sits one level under backends/spyre/crates/triton")
            .join("test-fixtures/rope.py");
        let kspec = KernelSpec {
            kernel: "rope_fwd".to_string(),
            signature,
            constexprs,
            file: file.to_string_lossy().to_string(),
        };
        let src = std::fs::read_to_string(&file).expect("read rope.py");
        let mut tt =
            triton_frontend::codegen::compile(&src, &kspec, Target::spyre()).expect("codegen");
        triton_frontend::opt::make_ttir(&mut tt).expect("make_ttir");
        let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
        let grid = vec![4, 8];
        triton_ktir::make_ktir(&mut m, &grid).expect("make_ktir");
        triton_ktir::passes::to_ktir::run(&mut m, &grid).expect("to_ktir");
        node_for(&m, Program::Rope).expect("node_for")
    }

    /// ⭐ A WHOLE-STICK-HALF ROPE PLACES NO ROTATE MATRIX. `rope_kv8`'s head is 128 wide — its half
    /// one whole stick — so `rope_at` rotates it by two stick moves and names no P table
    /// (`RotateHalf`'s lane factor is the identity at this width). The layout therefore registers
    /// no rope-P class and places nothing at `ROPE_P_TID`: a placement here would be a table nothing
    /// reads, staged every launch. (The one-stick head's positive case — P placed, and the lowering
    /// resolving its tid off the registry — is `spliced_rope_lowers_through_the_door` at hd 64.)
    #[test]
    fn a_whole_stick_half_rope_places_no_rotate_matrix() {
        let node = rope_kv8();
        let l = layout::for_node(&node).expect("the layout must serve a rope");
        assert!(
            l.rope_class_hds.is_empty(),
            "a 128-wide head reads no P table, so it takes no class: {:?}",
            l.rope_class_hds
        );
        assert!(
            !l.placements
                .contains_key(&ktir_superdsc::reserved_tids::ROPE_P_TID),
            "nothing reads a P at hd 128, so none is placed"
        );
        assert!(
            l.id_of(&ktir_superdsc::place::act_name(
                ktir_superdsc::reserved_tids::ROPE_P_TID
            ))
            .is_none(),
            "and no name for one is minted"
        );
    }

    /// ⛔ AND THE WALL THAT REMAINS IS THE ROW ORDER — refused, by name, for the reason
    /// [`RopeRows`] settles: `KtirFunc::rope` is TOKEN-major and `rope.py`'s plane is HEAD-major.
    ///
    /// This is the test that a HEAD-major plane cannot reach a descriptor. It is the
    /// silent-wrong-answer case (same view shape, same footprint, `addr_eq` admits the reshape), so
    /// the only thing standing between it and a bake that reports success is this refusal.
    #[test]
    fn a_head_major_plane_is_refused_by_name() {
        let node = rope_kv8();
        let l = layout::for_node(&node).expect("layout");
        // `EmittedOp` has no `Debug`, so the Ok arm says what it emitted rather than dumping it.
        let e = match drive_rope::<ktir_superdsc::collective::TpWorld<1>>(
            &node,
            128,
            256,
            1024,
            RopeRows::HeadMajor,
            Some(&l),
        ) {
            Err(e) => e,
            Ok(ops) => panic!(
                "a head-major plane reached {} descriptor(s) instead of being refused",
                ops.len()
            ),
        };
        assert_eq!(e.stage, "geometry");
        assert!(e.message.contains("HEAD-MAJOR"), "{}", e.message);
        assert!(e.message.contains("TOKEN-major"), "{}", e.message);
    }

    /// ⭐⭐ THE WALL AFTER THE ROW ORDER, MEASURED AND FAILING CLOSED: an angle table bound
    /// NARROWER than the plane that reads it, caught by the footprint guard in bytes.
    ///
    /// Told the plane is token-major (the order [`RopeRows`] settles as the right one), the drive
    /// crosses the geometry door and `rope_at` reads its angle tables at the roped plane's OWN
    /// extent — `[mq·heads, hd]`, because the worker "pre-tiles the cos/sin tables to the rope's full
    /// width" (`KtirFunc::rope`'s own words) and every head's slice of a row is identical. A table
    /// bound at HALF that width is not a saving, it is an OUT-OF-BOUNDS READ, and the guard states it
    /// in bytes rather than computing it as garbage:
    ///
    /// ```text
    ///   t1: access offset 0B + 524288B exceeds its placement footprint 32768B (seg3)
    /// ```
    ///
    /// 524288 B is `mq·total·2` (the whole plane, `256·1024·2`) and 32768 B is `N_TOK·HALF·2`
    /// (`256·64·2`). The same guard was reached at 2097152 B on `rope_q32`, whose 32 heads make the
    /// plane four times as wide against the same table.
    ///
    /// ⛔⛔⛔ THE HALF-WIDTH BINDING IS CONSTRUCTED HERE AND NO LONGER BORROWED FROM THE FIXTURE, AND
    /// THAT IS THE WHOLE POINT OF THIS EDIT. This test used to get its input by calling
    /// [`layout::for_node`] on `rope_kv8()` and relying on `test/fixtures/rope.py` binding its tables
    /// at `[N_TOK, HALF]` — its then-delta 2, "a full-width table would be two identical sticks per
    /// row … halving it is deleting a duplicate". Commit `bad6820b5` made that fixture TOKEN-MAJOR
    /// with both tables at `x`'s own extent (`shape=[y_dim, HEAD_DIM]`), which is the CORRECT
    /// binding — so the fixture stopped being a witness for the defect and this test silently stopped
    /// testing anything, failing as a `should_panic` that no longer panics.
    ///
    /// A test that takes its INPUT from a file whose job is to change was always going to rot that
    /// way. So the narrow binding is stated here, in the one place that needs it: the regions are read
    /// from the program and parameters 1 and 2 — `desc_cos` and `desc_sin`, by `rope_fwd`'s own
    /// parameter order — are re-bound at the extent the fixture used to declare.
    /// [`layout::for_regions`] sizes a placement from `v_rows × v_cols`, so that is the whole of it;
    /// the NODE is untouched, so `rope_at` still reads the plane at its real extent. Narrow
    /// placement, wide reader, which is exactly the defect — and it is now reachable no matter what
    /// any fixture declares.
    ///
    /// ⭐ AND THE PREMISE IS ASSERTED BEFORE THE DRIVE, so this cannot pass on someone else's panic: a
    /// `should_panic` test whose input is silently well-formed is the failure mode being repaired
    /// here, and an assert that fires first panics with the wrong message and fails.
    ///
    /// ⭐ THE REFUSAL IS AN `Err`. This was a `should_panic` while rope's pointwise leg went through an
    /// `assemble_pointwise_broadcast` that unwrapped this guard's `Err`; the assembler family now
    /// returns it, so the door hands it back and the test reads it — the change this note asked for.
    #[test]
    fn a_half_width_angle_table_is_caught_in_bytes() {
        let node = rope_kv8();
        let mut r = emit::lower_ktir_to_superdsc::regions(&node).expect("regions");
        // `rope_fwd`'s parameters are `desc_x, desc_cos, desc_sin, desc_o` and `regions()` pairs them
        // BY POSITION with the bindings, so 1 and 2 are the two angle tables. `[N_TOK, HALF]` =
        // `[256, 64]` is the extent `rope.py` declared before `bad6820b5` widened it.
        assert_eq!(
            r.len(),
            4,
            "four parameters, or 1 and 2 are not cos and sin"
        );
        r[1].v_rows = ktir_superdsc::extent::Extent::lit(256);
        r[1].v_cols = ktir_superdsc::extent::Extent::lit(64);
        r[2].v_rows = ktir_superdsc::extent::Extent::lit(256);
        r[2].v_cols = ktir_superdsc::extent::Extent::lit(64);
        let l = layout::for_regions(&node, &r).expect("layout");
        // THE PREMISE, ASSERTED: the table really is bound at 32768 B, and the plane that reads it
        // really is wider. Without these the test could pass on any panic at all, which is how it
        // came to be green against a fixture that no longer produced the defect.
        let cos = l.placements.get(&1).expect("cos is placed");
        assert_eq!(
            cos.size, 32768,
            "the narrow binding must be N_TOK*HALF*2 = 32768 B, or this test is not the defect"
        );
        let x = l.placements.get(&0).expect("the roped plane is placed");
        assert!(
            x.size > cos.size,
            "the plane ({} B) must be wider than its angle table ({} B), or there is no over-read",
            x.size,
            cos.size
        );
        let Err(e) = drive_rope::<ktir_superdsc::collective::TpWorld<1>>(
            &node,
            128,
            256,
            1024,
            RopeRows::TokenMajor,
            Some(&l),
        ) else {
            panic!("the narrow angle table must be refused");
        };
        assert!(
            format!("{e:?}").contains("exceeds its placement footprint"),
            "names the footprint the read overruns: {e:?}"
        );
    }

    /// THE GEOMETRY CROSS-CHECK, from the other side: a geometry that does not belong to this
    /// program is a refusal and not an address. `mq` and `total` cannot both be read off a
    /// `[mq·heads, hd]` view, so they are crossed — and a wrong `H` would silently rescale every
    /// per-(row, head) offset if this check were not here.
    #[test]
    fn a_geometry_that_is_not_this_programs_is_refused() {
        let node = rope_kv8();
        let l = layout::for_node(&node).expect("layout");
        // H=4 instead of 8: `total` says 4 heads, so the view would have to be `[1024, 128]` and it
        // states `[2048, 128]`.
        let e = match drive_rope::<ktir_superdsc::collective::TpWorld<1>>(
            &node,
            128,
            256,
            512,
            RopeRows::TokenMajor,
            Some(&l),
        ) {
            Err(e) => e,
            Ok(ops) => panic!(
                "a 4-head geometry over an 8-head program reached {} descriptor(s)",
                ops.len()
            ),
        };
        assert_eq!(e.stage, "geometry");
        assert!(
            e.message.contains("does not belong to this program"),
            "{}",
            e.message
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE 7-SEGMENT WALL, GONE — a 14-parameter function is not a 14-segment demand.
//
//  This is the test for [`layout::for_regions`]'s packing, and it does not depend on any door past
//  the layout: `decoder_layer_one_flat` used to be refused at `layout` for wanting 14 of 7 HBM
//  segments, which put the whole decoder block behind an arithmetic of ours rather than a limit of
//  the device's (`wire::SEGMENT_OFFSETS` states its 7 PER OP — per emitted descriptor's operand
//  list, three or four tensors here).
// ══════════════════════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod decoder_from_the_fixture {
    use super::*;

    /// `test/fixtures/decoder_block.py`'s `decoder_layer_fwd` at `decoder_layer_one_flat`'s
    /// configuration — `examples/bake_py`'s own `dec_ptrs_one()` order and `dec_ce(256)` values.
    fn decoder_layer_one_flat() -> ktir_superdsc::ktir_node::KtirNode {
        use triton_frontend::codegen::{ArgSpec, KernelSpec};
        use triton_frontend::semantic::Val;
        use triton_frontend::target::Target;
        let mut signature = std::collections::HashMap::new();
        for p in [
            "desc_x",
            "desc_o",
            "desc_n1",
            "desc_wq",
            "desc_wk",
            "desc_wv",
            "desc_wo",
            "desc_mask",
            "desc_cos",
            "desc_sin",
            "desc_n2",
            "desc_wg",
            "desc_wu",
            "desc_wd",
        ] {
            signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("signature"));
        }
        let mut constexprs = std::collections::HashMap::new();
        for (k, v) in [
            ("M", Val::Int(64)),
            ("D_MODEL", Val::Int(128)),
            ("D_FF", Val::Int(256)),
            ("BLOCK_N", Val::Int(256)),
            ("HALF", Val::Int(64)),
            ("EPS", Val::Float(1e-05)),
            ("INV_D", Val::Float(1.0 / 128.0)),
            ("QK_SCALE", Val::Float(0.011271055)), // 0.0078125 * 1.44269504, folded (Python's literal, bit-identical; do NOT substitute std's LOG2_E — its f64 spelling differs)
            ("RM", Val::Float(0.22)),
        ] {
            signature.insert(
                k.to_string(),
                ArgSpec::parse("constexpr").expect("constexpr"),
            );
            constexprs.insert(k.to_string(), v);
        }
        let file = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crate sits one level under backends/spyre/crates/triton")
            .join("test-fixtures/decoder_block.py");
        let kspec = KernelSpec {
            kernel: "decoder_layer_fwd".to_string(),
            signature,
            constexprs,
            file: file.to_string_lossy().to_string(),
        };
        let src = std::fs::read_to_string(&file).expect("read decoder_block.py");
        let mut tt =
            triton_frontend::codegen::compile(&src, &kspec, Target::spyre()).expect("codegen");
        triton_frontend::opt::make_ttir(&mut tt).expect("make_ttir");
        let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
        let grid = vec![1];
        triton_ktir::make_ktir(&mut m, &grid).expect("make_ktir");
        triton_ktir::passes::to_ktir::run(&mut m, &grid).expect("to_ktir");
        // The kind is stated because the signature demands one; the whole-function door never reads
        // it, and neither does the layout.
        node_for(&m, Program::Matmul).expect("node_for")
    }

    #[test]
    fn fourteen_parameters_pack_into_two_segments_without_overlapping() {
        let node = decoder_layer_one_flat();
        let l = layout::for_node(&node).expect("14 parameters must not be a refusal");
        // ONE PLACEMENT PER PARAMETER **PLUS ONE PER REGISTRY SCALE**, and the second half is new:
        // this used to be a bare `== 14` because a decoder's `scalarmul_scales` was EMPTY — `scales_for`
        // is keyed on the stated `Program` and returns nothing for `Matmul`, which is what a
        // whole-kernel bake states. The whole-function door now populates the registry from the
        // program's own shape (its epsilons and its genuine scalar multipliers, NOT the rmsnorm
        // divisors), and each of those needs a placement or `resolve_seg_base` panics on it. So the
        // invariant is stated as the two parts it has, and the PARAMETER half is checked by tid rather
        // than by count — a count alone would pass if a parameter were dropped and a scale added.
        for (i, tid) in node.bindings.iter().enumerate() {
            assert!(
                l.placements.contains_key(&tid.get()),
                "parameter {i} (t{}) has no placement",
                tid.get()
            );
        }
        assert_eq!(
            l.placements.len(),
            14 + l.scalarmul_scales.len(),
            "one placement per parameter plus one per registry scale (14 parameters, {} scale(s))",
            l.scalarmul_scales.len()
        );
        // TWO segments, whatever the parameter count: reads in `Activation`, stores in `Logits`.
        let mut segs: Vec<usize> = l.placements.values().map(|p| p.segment).collect();
        segs.sort();
        segs.dedup();
        let mut want = vec![
            ktir_superdsc::placement::SegRole::Activation.segment(),
            ktir_superdsc::placement::SegRole::Logits.segment(),
        ];
        want.sort();
        assert_eq!(
            segs, want,
            "reads pack into one segment, stores into another"
        );
        // AND THE PROOF THAT MAKES PACKING SAFE, re-stated as a test rather than trusted of the
        // arithmetic: no two placements share a 128-B granule of one segment. `for_regions` runs
        // `overlaps_none` itself, so this asserts the same fact the other way round — from the
        // placements it produced.
        let mut spans: Vec<(usize, u64, u64, u32)> = l
            .placements
            .values()
            .map(|p| {
                (
                    p.segment,
                    p.offset,
                    p.offset + ktir_superdsc::placement::align128(p.size).max(128),
                    p.tid,
                )
            })
            .collect();
        spans.sort();
        for w in spans.windows(2) {
            let (s0, _, e0, t0) = w[0];
            let (s1, b1, _, t1) = w[1];
            assert!(
                s0 != s1 || b1 >= e0,
                "t{t1} starts at {b1}B of seg{s1} while t{t0} still occupies it through {e0}B"
            );
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE SEGMENT-TAIL FAULT — a gather's index buffer may not end flush at its segment's
//  high-water, because the leg's HBM FETCH over-reads the ids by up to one 128-B granule and a
//  segment boundary is not a place that over-read can land.
//
//  MEASURED ON CARD (`paged_score_small`, rung 4): the ids were the segment's last placement,
//  ended exactly at `segment_bytes[3]`, and the fetch of the final 128-B stick faulted
//  (`HMI=FETCH addr=0xc00004480`, `run_prefix_only sync rc=-1`). ONE GRANULE of slack past the
//  high-water (17664→17792) made the identical bundle run clean with byte-identical output, and
//  the fault is scoped, not general: the embedding configs run card-verified with their ids at
//  offset 0 (never flush — a neighbour above absorbs the over-read), and attention's flush-at-end
//  OUTPUT writes clean — it is the gather's fetch path alone that pays this.
// ══════════════════════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod paged_score_from_the_fixture {
    use super::*;

    /// `test/fixtures/paged_score.py` at `paged_score_small`'s configuration — the same values
    /// `examples/bake_py`'s own case table states, so the two cannot drift about what the
    /// configuration is.
    fn paged_score_small() -> ktir_superdsc::ktir_node::KtirNode {
        use triton_frontend::codegen::{ArgSpec, KernelSpec};
        use triton_frontend::semantic::Val;
        use triton_frontend::target::Target;
        let mut signature = std::collections::HashMap::new();
        for (p, ty) in [
            ("desc_p", "*fp16"),
            ("desc_v", "*fp16"),
            ("desc_ids", "*i32"),
            ("desc_o", "*fp16"),
        ] {
            signature.insert(p.to_string(), ArgSpec::parse(ty).expect("signature"));
        }
        let mut constexprs = std::collections::HashMap::new();
        for (k, v) in [
            ("M", Val::Int(8)),
            ("K", Val::Int(64)),
            ("V", Val::Int(128)),
            ("BLOCK_M", Val::Int(8)),
            ("HEAD_DIM", Val::Int(64)),
        ] {
            signature.insert(
                k.to_string(),
                ArgSpec::parse("constexpr").expect("constexpr"),
            );
            constexprs.insert(k.to_string(), v);
        }
        let file = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crate sits one level under backends/spyre/crates/triton")
            .join("test-fixtures/paged_score.py");
        let kspec = KernelSpec {
            kernel: "paged_vmatmul_fwd".to_string(),
            signature,
            constexprs,
            file: file.to_string_lossy().to_string(),
        };
        let src = std::fs::read_to_string(&file).expect("read paged_score.py");
        let mut tt =
            triton_frontend::codegen::compile(&src, &kspec, Target::spyre()).expect("codegen");
        triton_frontend::opt::make_ttir(&mut tt).expect("make_ttir");
        let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
        let grid = vec![1];
        triton_ktir::make_ktir(&mut m, &grid).expect("make_ktir");
        triton_ktir::passes::to_ktir::run(&mut m, &grid).expect("to_ktir");
        node_for(&m, Program::Matmul).expect("node_for")
    }

    /// ⛔ THE FAULT'S OWN PREMISE, ASSERTED FIRST: the fixture's ids really are the segment's
    /// last placement, ending flush at the pre-fix high-water. Without this the slack test below
    /// could pass against any layout at all — which is how the card run came to fault while every
    /// value-level test stayed green.
    #[test]
    fn the_ids_end_flush_at_their_segment_high_water() {
        let node = paged_score_small();
        let l = layout::for_node(&node).expect("the layout must serve a gather");
        let ids = l.placements.get(&2).expect("the ids parameter is t2");
        // 64 i32 entries = 256 B, and `pack`'s alignment keeps 256 a whole number of granules.
        assert_eq!(ids.size, 256, "64 i32 ids, or this test is not the defect");
        // THE PREMISE: the ids' granule span IS the segment's high-water — p [8,64] at 0, table
        // [128,64] at 1024, ids at 17408, so the pre-fix `segment_bytes[3]` was 17664 exactly.
        assert_eq!(
            ids.offset + ktir_superdsc::placement::align128(ids.size).max(128),
            17664,
            "the ids' span must end at the pre-fix high-water 17664 B, or the slack test is \
             not measuring this defect"
        );
        assert_eq!(
            ids.segment,
            ktir_superdsc::placement::SegRole::Activation.segment()
        );
    }

    /// ⭐ THE FIX: the same layout now advances the high-water ONE GRANULE past the ids' span —
    /// the measured slack that made the identical bundle run clean on card with byte-identical
    /// output. The slack is added ONLY for a flush-at-high-water ids (an ids packed anywhere
    /// else has a neighbour above it to absorb the over-read), so the twelve card-verified
    /// configs' `segment_bytes` do not move.
    #[test]
    fn the_layout_leaves_one_granule_of_slack_past_a_flush_ids() {
        let node = paged_score_small();
        let l = layout::for_node(&node).expect("the layout must serve a gather");
        let ids = l.placements.get(&2).expect("the ids parameter is t2");
        assert_eq!(
            l.segment_bytes[ids.segment],
            17664 + 128,
            "seg{} must carry one 128-B granule of slack past the ids' span ({} B), because the \
             gather leg's HBM fetch over-reads the ids by up to one granule and faults on a \
             flush segment boundary — measured on card, rung 4",
            ids.segment,
            ids.offset + ids.size
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  THE MoE KERNEL'S ARRANGEMENTS, SOLVED FROM THE SHIPPED SOURCE.
// ══════════════════════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod moe_arrangements {
    use super::*;
    use ktir_superdsc::element_arrangement::ElementArrangement;
    use triton_frontend::target::Target;
    use triton_frontend::{codegen, opt};

    /// `moe_gathered` at the 26B prompt chunk's geometry, its twelve constant tables (parameters
    /// 7..=18) the bake's to stage: the router's widen → softmax → narrow composes to the
    /// identity, so its lane tables stay standard, and each entry order's spread, mask and offsets
    /// — a dot, a mask and an add carried down the tokens into a widen whose entries are stored —
    /// come out in the widen's inverse, so the stored entries are standard.
    #[test]
    fn the_gathered_moe_stages_its_entry_tables_in_the_widens_inverse() {
        let (kspec, grid, program) =
            cases::case("moe_gathered_prompt").expect("the case table states the configuration");
        let src = std::fs::read_to_string(&kspec.file).expect("read the kernel");
        let mut tt = codegen::compile(&src, &kspec, Target::spyre()).expect("codegen");
        opt::make_ttir(&mut tt).expect("make_ttir");
        let mut m = triton_ktir::from_ttir::convert(&tt).expect("from_ttir");
        triton_ktir::make_ktir(&mut m, &grid).expect("make_ktir");
        triton_ktir::passes::to_ktir::run(&mut m, &grid).expect("to_ktir");
        let node = node_for(&m, program).expect("the MoE node");
        let tables: std::collections::BTreeSet<u32> = (7..=18).collect();
        let solved = ktir_superdsc::emit::whole_function::staggered_sources::<
            ktir_core::ddl_binds::Baked,
        >(&node, &tables)
        .expect("the MoE kernel's arrangements solve");
        // spread_g, mask_g, off_g, spread_d, mask_d, off_d.
        let want: std::collections::BTreeMap<u32, ElementArrangement> = (9..=14)
            .map(|t| (t, ElementArrangement::Fp32ToDl16))
            .collect();
        assert_eq!(solved, want);
    }
}
