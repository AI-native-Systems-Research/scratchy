// SPDX-License-Identifier: Apache-2.0

//! `Vec<EmittedOp>` -> the DIRECTORY `dxp_standalone -d <dir>` reads.
//!
//! # WHY THIS EXISTS
//!
//! `emit_node` returns descriptors as VALUES. SuperDSC is a JSON format and the validation gate
//! reads it off disk, so the only thing between an `EMITTED ops=6` and a verdict from the scheduler
//! is a serializer. `SdscOp` is `ktir-superdsc`'s own `#[derive(Serialize)]` wire type, so nothing
//! here builds a descriptor — it writes the ones the vendored emitter already built.
//!
//! # THE CONTRACT, COPIED FROM THE SHIPPED ARTIFACTS AND FROM THE PRODUCER THAT PASSES ON SILICON
//!
//! Not invented. Two sources, and every rule below is cited to one of them:
//!
//! * `deeptools/dxp/test/test_scatter_1core/` — the whole all-concrete form, in nine lines:
//!   ```text
//!   module {
//!       func.func @sdsc_bundle() {
//!           sdscbundle.sdsc_execute () {sdsc_filename="sdsc_0.json"}
//!           sdscbundle.sdsc_execute () {sdsc_filename="sdsc_1.json"}
//!           return
//!       }
//!   }
//!   ```
//!   No signature, no operands, NO `symbol_ids` attribute at all — and its `sdsc_N.json` carry
//!   absolute addresses (`startAddressCoreCorelet_.data_["[0, 0, 0]"] = "51539607552"`) with no
//!   `isStartAddrSymbolic_` and no `symbolDefinitions_`. That is exactly the shape our emission has:
//!   `resolve_seg_base` resolves every operand to `SEGMENT_OFFSETS[seg] + intra`, a number, so there
//!   is nothing for the host to bind and nothing to give a symbol id to.
//! * `scratchy`'s `lower_subtile_tape_to_superdsc.rs` (`bundle_mlir`, `emit_bundle_mlir`,
//!   `concrete_trips`, `render_dxp_input`) — the same form, from the producer whose bundles are
//!   proven on card. [`dxp_input`] is that function's core with the group walk removed, because one
//!   Triton kernel is one node.
//!
//! ⛔ THE TOP-LEVEL JSON KEY IS `{idx}_{op_name}`, AND THE INDEX IS LOAD-BEARING. scratchy's comment
//! at that site records what dropping it costs: "so dxp's ModuleStitcher can order it — without it:
//! `DtException: expecting a valid entry in core schedule` (ModuleStitcher.cpp:216)". The shipped
//! fixtures agree (`0_identity`, `1_identity`). `idx` is the position in `bundle.mlir`'s execute
//! list, so the key and the filename cannot disagree about which program this is.
//!
//! ⛔ AND A `time > 1` OP IS PRE-UNROLLED, NOT WRAPPED IN AN `scf.for`. [`concrete_trips`] is
//! scratchy's, and its reason is a measured defect: dxp's always-on `LoopUnroll` clones an in-loop
//! `sdsc_execute` with IDENTICAL `symbol_ids` and double-reserves them (`DtException "Symbol already
//! reserved"`, `VariableDefinition.cpp:629`). So trip `t` is a copy with every tiled tensor's start
//! addresses bumped by `t · affine_strides[ti]["out"]`, and the bundle lists N flat executes.
//!
//! ⛔ NO `manifest.json`. The shipped fixtures have none and are accepted; our other bake writes one,
//! and copying that would be cargo-culting a file this consumer never reads.
//!
//! # WHAT A PASS LOOKS LIKE, AND WHY THE SMALL PLAN IS THE POINT
//!
//! MEASURED on the pod (`dxp_standalone -d <dir> -b sentient`, `SENARCH=MPW4`), 2026-09-16:
//!
//! ```text
//!   test_gather_1core      exit 0   spyreCodeDir/   spyrecode.json 11864 B   (has symbols)
//!   test_scatter_1core     exit 0   spyreCodeDir/   spyrecode.json   479 B   (all-concrete)
//!   rmsnorm_granite (this) exit 0   spyreCodeDir/   spyrecode.json   481 B   init_binary 114688 B
//!   test_softmax_1core     exit 1   (none)   "symbol -19 … cannot read back as a definition"
//!   test_loop_exec_1core   exit 1   (none)   "symbol -4 … cannot read back as a definition"
//! ```
//!
//! ⭐ THE 481-BYTE PLAN IS NOT A SHORT COMPILE. An all-concrete bundle has nothing runtime-supplied,
//! so its `JobExecPlan` is one `ComputeOnDevice` with no `DataTransfer … progCorr` step — and
//! `test_scatter_1core`, shipped and accepted, produces the same shape at 479 B. The 11864-byte
//! gather plan is large because it HAS a symbol to correct. Reading our small plan as a failure, or
//! the exit 0 as vacuous, is the mistake this table exists to prevent.
//!
//! ⭐ AND THE GATE DISCRIMINATES, which is the other half. Two shipped fixtures FAIL it, so exit 0 is
//! a verdict rather than a default. Two gap tests on our own output confirm the compile is really
//! reading it: deleting `sdsc_5.json` (still named by `bundle.mlir`) fails with
//! `DtException: std::filesystem::exists(fullPath)` at `SDSCLoading.cpp:61`, so every program is
//! loaded; and perturbing ONE start address in `sdsc_5.json` changes `init_binary.bin`'s md5 at the
//! same byte length, so the job binary is a function of our descriptors and not a canned artifact.

use std::collections::HashMap;

use dxp_frontend::stage::ChunkStages;
use ktir_superdsc::emit::EmittedOp;
use ktir_superdsc::tape::DscIx;
use ktir_superdsc::wire::{Dsc, SdscOp};

use crate::Error;

/// Every op's trips in sequence, flat in execute order, each with its op.
fn flat_trips<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
) -> Result<Vec<(&EmittedOp<T>, SdscOp)>, Error> {
    // ⛔ REFUSE A KTIR-ONLY OP RATHER THAN REACH ITS DESCRIPTOR. `EmittedOp::op` is `None` for one
    // and `dsc()` PANICS on it ("a KTIR op has no SuperDSC descriptor"). Nothing our bodies emit is
    // KTIR-only today, and a bundle short a program is the failure to see, not to skip past.
    if let Some(e) = ops.iter().find(|e| e.op.is_none()) {
        return Err(Error {
            stage: "bake",
            message: format!(
                "{}: this op carries only its KTIR program and no SuperDSC descriptor, so there is \
                 nothing to write as `sdsc_N.json`. A bundle missing one program is not a bundle \
                 with fewer steps — every `sdsc_execute` the scheduler orders has to exist.",
                e.op_name
            ),
        });
    }
    // Flat, in execute order: every op's trips in sequence. The index is the position here, which is
    // both the filename's number and the json key's prefix, so the two cannot disagree.
    // ⛔ THE TRIP AXIS, STATED PER OP WHEN ASKED. `trips` bumps by the `"out"` stride only, so an op
    // whose tiling advances a DIFFERENT axis would emit N descriptors all pointing at tile 0 — which
    // reads on the card as "the first tile is exact and the rest is wrong". `KTIR_TRIPS=1` prints each
    // op's `time` and the AXES its stride maps actually name, so that is checked rather than assumed.
    if std::env::var_os("KTIR_TRIPS").is_some() {
        for e in ops.iter() {
            let axes: Vec<String> = e
                .affine_strides
                .iter()
                .enumerate()
                .filter(|(_, m)| !m.is_empty())
                .map(|(ti, m)| {
                    let kv: Vec<String> = m.iter().map(|(k, v)| format!("{k}={v}")).collect();
                    format!("t{ti}:[{}]", kv.join(","))
                })
                .collect();
            eprintln!(
                "TRIPS   {:24} time={} tiled={}",
                e.op_name,
                e.time,
                if axes.is_empty() {
                    "-".to_string()
                } else {
                    axes.join(" ")
                }
            );
        }
    }
    let flat: Vec<(&EmittedOp<T>, SdscOp)> = ops
        .iter()
        .flat_map(|e| trips(e).into_iter().map(move |t| (e, t)))
        .collect();
    if flat.is_empty() {
        return Err(Error {
            stage: "bake",
            message:
                "no descriptors to bake — a bundle with no `sdsc_execute` has nothing for the \
                      scheduler to read, and an empty directory would look like a pass"
                    .to_string(),
        });
    }
    Ok(flat)
}

/// `flat` as the frontend takes a group: each trip under its op's name. `{idx}_{op_name}` keys each
/// program, and `idx` is its position in the execute list — see the module doc on
/// ModuleStitcher.cpp:216.
fn programs<'a, T: ktir_superdsc::collective::Tp>(
    flat: &'a [(&'a EmittedOp<T>, SdscOp)],
) -> Vec<(&'a str, &'a SdscOp)> {
    flat.iter()
        .map(|(e, trip)| (e.op_name.as_str(), trip))
        .collect()
}

/// Each trip's descriptor's place among the group's distinct descriptors, in first-met order: the
/// tape's [`DscIx`], for a group compiled on its own.
fn dscs(group: &[(&str, &SdscOp)]) -> Vec<DscIx> {
    let mut seen: HashMap<&Dsc, DscIx> = HashMap::new();
    group
        .iter()
        .map(|&(_, op)| {
            let next = DscIx::new(u32::try_from(seen.len()).expect("a group's program count"));
            *seen.entry(op.dscs_.dsc()).or_insert(next)
        })
        .collect()
}

/// Each program's chunk stages, as the front decides them, for a group compiled on its own.
fn stages(group: &[(&str, &SdscOp)]) -> Vec<ChunkStages> {
    type Chip = ktir_core::ddl_binds::Baked;
    group
        .iter()
        .map(|&(_, op)| {
            ChunkStages::of::<Chip, { <Chip as ktir_core::ddl_binds::DeviceGen>::CORELETS as usize }>(op)
        })
        .collect()
}

/// The files `dxp_standalone --resume <dir> -d <dir>` reads, as `(filename, contents)`
/// ([`dxp_frontend::input::files`] at [`dxp_frontend::input::Boundary::Lowered`]): dxp's scheduled
/// boundary of the trips, `scheduled.json` then `scheduled.mlir`, flat.
pub fn dxp_input<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
) -> Result<Vec<(String, String)>, Error> {
    let flat = flat_trips(ops)?;
    Ok(dxp_frontend::baked_input(
        &programs(&flat),
        dxp_frontend::input::Boundary::Lowered,
    ))
}

/// The trips compiled — dxp's whole pipeline on them, in Rust (`dxp_frontend::input::compile`, the
/// bake's own compile) — writing `<dir>/spyreCodeDir/{init_binary.bin, spyrecode.json}`.
pub fn compile<T: ktir_superdsc::collective::Tp>(
    dir: &std::path::Path,
    ops: &[EmittedOp<T>],
) -> Result<(), Error> {
    let flat = flat_trips(ops)?;
    let group = programs(&flat);
    let memo = dxp_frontend::BakedDccMemo::new();
    let stages = stages(&group);
    let stages: Vec<&ChunkStages> = stages.iter().collect();
    let emitted = dxp_frontend::baked_compile_group(&group, &dscs(&group), &stages, &memo)
        .map_err(|outcome| Error {
            stage: "bake",
            message: format!(
                "codegen refused {}: {:?}",
                dir.display(),
                outcome.diagnostics
            ),
        })?;
    emitted.write(dir).map_err(|e| Error {
        stage: "bake",
        message: format!("cannot write under {}: {e}", dir.display()),
    })
}

/// Write [`dxp_input`] into `dir`, creating it. FLAT — no subdirectory.
pub fn write_dir<T: ktir_superdsc::collective::Tp>(
    dir: &std::path::Path,
    ops: &[EmittedOp<T>],
) -> Result<Vec<String>, Error> {
    let files = dxp_input(ops)?;
    std::fs::create_dir_all(dir).map_err(|e| Error {
        stage: "bake",
        message: format!("cannot create {}: {e}", dir.display()),
    })?;
    for (name, contents) in &files {
        std::fs::write(dir.join(name), contents).map_err(|e| Error {
            stage: "bake",
            message: format!("cannot write {}: {e}", dir.join(name).display()),
        })?;
    }
    Ok(files.into_iter().map(|(n, _)| n).collect())
}

/// One [`EmittedOp`]'s CONCRETE per-trip descriptors — scratchy's `concrete_trips`.
///
/// A `time == 1` op yields its descriptor. A `time == N` op yields N copies, trip `t` with every
/// TILED tensor's start addresses bumped by `t · affine_strides[ti]["out"]` (the per-trip HBM
/// advance) and every non-tiled tensor's left alone. Addresses stay concrete, which is what keeps
/// the bundle free of the `scf.for` that would make dxp's `LoopUnroll` double-reserve symbols.
fn trips<T: ktir_superdsc::collective::Tp>(e: &EmittedOp<T>) -> Vec<SdscOp> {
    if e.time <= 1 {
        return vec![e.dsc().clone()];
    }
    (0..e.time)
        .map(|t| {
            let mut op = e.dsc().clone();
            for mut node in op.edit() {
                let ti = node.operand();
                let Some(stride) = e.affine_strides.get(ti).and_then(|m| m.get("out")) else {
                    continue; // non-tiled tensor — base address unchanged.
                };
                let bump = t as i64 * *stride;
                let base = node.start_base();
                *base = base
                    .checked_add_signed(bump)
                    .expect("a trip's address is an address");
            }
            op
        })
        .collect()
}

// ⭐ THE LAUNCH MAP (`placements.json`) is written by `launch_map::write_placements` — the ONE
// writer of the format, ungated beside this module so every consumer of it (the sweep test, the
// card's replay path) shares it without linking dxp.
