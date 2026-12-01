// SPDX-License-Identifier: Apache-2.0
//! Laws of the device compile's width (`scratchy_target_spyre_bake::compile`).

use scratchy_target_spyre_bake::compile_width;

/// ⭐ ONE COMPILER PER CPU THE PROCESS MAY USE.
///
/// Each compile runs on one thread, so more compiles than CPUs buys no throughput and only
/// time-slices the bake's longest group.
#[test]
fn the_compile_width_is_the_cpus() {
    let w = compile_width();
    assert!(w >= 1, "at least one compiler");
    if let Ok(n) = std::thread::available_parallelism() {
        assert_eq!(w, n.get(), "one compiler per available CPU");
    }
}
