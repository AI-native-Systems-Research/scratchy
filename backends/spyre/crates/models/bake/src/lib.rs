// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE DEVICE COMPILE — dxp over the op tape, in the models crate's build path and nowhere else.
//!
//! The front (`scratchy-target-spyre`, run once in the op tape crate's build script) writes every
//! launch group down as typed statics ([`ktir_superdsc::tape`]); this crate compiles them
//! ([`compile`]). It is its own crate so that the build graph holds dxp exactly where dxp is read:
//! the tape crate's build script never links it, so an edit to dxp reruns this compile and the glue
//! fill, never the front, and an edit to the lowering reruns both.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

pub use dxp_frontend::ChunkExplore;
pub use ktir_superdsc::tape::{BakedTape, TapeShards};
use ktir_superdsc::tape::{CompiledGroup, TapeGroupIx};

/// ⭐ HOW MANY COMPILERS THIS BUILD RUNS: one per CPU the process may use.
///
/// A group's compile is one CPU-bound thread, and more of them than CPUs buys no throughput — it only
/// TIME-SLICES them, which is fatal to the one group that matters most: the bake's longest group (the
/// widest rung's per-page fold, minutes alone) ran at a third of a core among 32 compiles on a 10-CPU
/// Mac and set the build's end. `available_parallelism` follows affinity AND the Linux cgroup quota —
/// the CPUs the process really has.
pub fn compile_width() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// ⭐ EVERY GROUP OF THE BUILD'S TAPE `T` COMPILED — dxp's whole pipeline on each, in Rust
/// (`dxp_frontend::input::compile`), [`compile_width`] at once, the heaviest first; the programs
/// of the whole bake lowered through one [`dxp_frontend::BakedDccMemo`]. Each group's program, at
/// its index; `Err` names the first group dxp refused and why.
///
/// ⛔ A REFUSAL THE COMPILE PANICS WITH IS THAT GROUP'S `Err`, NOT A DEAD WORKER. The scheduling
/// half refuses as dxp's `DT_CHECK`s do, by panicking (DDC finding no op mapping, a failed
/// `checkProgramValidity`).
pub fn compile<T: BakedTape>() -> Result<Vec<CompiledGroup>, String> {
    let groups = T::SHARDS.group_count();
    let mut order: Vec<usize> = (0..groups).collect();
    order.sort_by_key(|&g| {
        std::cmp::Reverse(T::group(TapeGroupIx::new(g as u32)).weight(&T::SHARDS))
    });
    // The compile's packed programs: they serve its groups, and go with the compile.
    let memo = dxp_frontend::BakedDccMemo::new();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error: Mutex<Option<String>> = Mutex::new(None);
    let results: Vec<Mutex<Option<CompiledGroup>>> =
        (0..groups).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..compile_width().min(groups.max(1)) {
            s.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let Some(&g) = order.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        return;
                    };
                    let ix = TapeGroupIx::new(g as u32);
                    match compile_group::<T>(ix, &memo) {
                        Ok(c) => {
                            *results[g].lock().unwrap_or_else(PoisonError::into_inner) = Some(c);
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            first_error
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = first_error
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(e);
    }
    let programs = memo.stats();
    let compiled: Vec<CompiledGroup> = results
        .into_iter()
        .enumerate()
        .map(|(g, r)| {
            r.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .ok_or_else(|| format!("{}: never compiled", TapeGroupIx::new(g as u32)))
        })
        .collect::<Result<_, _>>()?;
    eprintln!(
        "[spyre] the device compiler built {} launch group(s) ({:.1} MB of device code); of their \
         programs {} lowered, {} took an earlier program's lowering of the same input",
        compiled.len(),
        compiled.iter().map(|c| c.init_binary.len()).sum::<usize>() as f64 / 1048576.0,
        programs.compiled,
        programs.replayed,
    );
    Ok(compiled)
}

/// Group `ix` of the build's tape `T` through dxp, its program in memory ([`of_emitted`]).
fn compile_group<T: BakedTape>(
    ix: TapeGroupIx,
    memo: &dxp_frontend::BakedDccMemo,
) -> Result<CompiledGroup, String> {
    let emitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dxp_frontend::baked_compile::<T>(ix, memo)
    }))
    .map_err(|panic| {
        let why = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("a panic with no message");
        format!("codegen refused {ix}: {why}")
    })?
    .map_err(|outcome| format!("codegen refused {ix}: {:?}", outcome.diagnostics))?;
    of_emitted(ix, emitted)
}

/// ⭐ THE PROGRAM, FROM THE PLAN AND PACKETS THE COMPILE HANDED BACK — no file between them.
///
/// `job_bin_ptr` is the exec plan's (last) `ComputeOnDevice`; the image is the first packet. The
/// preparation plan is CHECKED against them, not obeyed separately: everything the launch needs
/// about placement is in `job_bin_ptr`, so what an `InitTransfer` or `Allocate` can do is
/// DISAGREE with it, and a disagreement is a build failure naming the group rather than a device
/// that starts executing somewhere the image is not. The Rust plan has no `ComputeOnHost`
/// command, so no program carries a correction.
pub fn of_emitted(
    id: TapeGroupIx,
    emitted: dxp_frontend::lower::tail::emit_spyre_code::Emitted,
) -> Result<CompiledGroup, String> {
    use dxp_frontend::lower::tail::spyrecode::JobCommand;
    let dxp_frontend::lower::tail::emit_spyre_code::Emitted { plan, packets } = emitted;
    let mut job_bin_ptr = 0u64;
    for c in &plan.job_exec_plan {
        if let JobCommand::ComputeOnDevice(c) = c {
            job_bin_ptr = c.job_bin_ptr as u64;
        }
    }
    let (mut alloc_bytes, mut transfer_bytes) = (None, None);
    for c in &plan.job_preparation_plan {
        match c {
            JobCommand::Allocate(a) => alloc_bytes = Some(a.size as u64),
            JobCommand::InitTransfer(t) => {
                if t.dev_ptr as u64 != job_bin_ptr {
                    return Err(format!(
                        "{id}: dxp puts the image at {:#x} but starts execution at \
                         {job_bin_ptr:#x} — the launch derives ONE offset from `job_bin_ptr` and \
                         uses it for both, so a plan that separates them is not expressible",
                        t.dev_ptr as u64
                    ));
                }
                transfer_bytes = Some(t.size as u64);
            }
            JobCommand::ComputeOnDevice(_) => {}
        }
    }
    if let (Some(a), Some(t)) = (alloc_bytes, transfer_bytes)
        && a < t
    {
        return Err(format!(
            "{id}: dxp asks to allocate {a} B and then transfer {t} B into it — the image does \
             not fit the allocation it declared"
        ));
    }
    // An absent image is legitimate: a group can compile to a job plan alone.
    let init_binary = packets.into_iter().next().unwrap_or_default();
    // ⛔ THE PACKET IS THE UPLOAD, so the plan's own statement of how many bytes it means to
    // transfer has to match it.
    if let Some(t) = transfer_bytes
        && t != init_binary.len() as u64
    {
        return Err(format!(
            "{id}: the plan declares an InitTransfer of {t} B but the compile produced a {} B \
             image",
            init_binary.len()
        ));
    }
    Ok(CompiledGroup {
        init_binary,
        job_bin_ptr,
        correction: Vec::new(),
    })
}
