// SPDX-License-Identifier: Apache-2.0
//! The copies each baked model's tapes run (the purity metric's `copies-tape-moves` leaf): every
//! bucket's every rung's commands, each counted as a move when its kernel only moves values
//! ([`KernelWork::Moves`]), pinned per model in `tape_moves.txt` as
//! `<model>  <commands> <kernel>:<moves> … ~<kernel> …`: each moving kernel with its commands, then
//! each kernel the tapes run that computes. A kernel the base pinned as moving that the change pins
//! as computing is a reclassification the purity report refuses, however the commands move.
//!
//! The golden is held by [`scratchy_golden_hash::assert_pinned_hashes`], as `tape_hashes.txt` is: on
//! a mismatch it writes `tape_moves.txt.new` beside it and fails, and a change that means to move
//! the count renames `.new` over the golden. The purity metric reads the golden as the leaf's
//! sites, and its report fails a change whose golden holds more moves than its base's.

use std::collections::{BTreeMap, BTreeSet};

use scratchy_target_metal::interpreter::metal::MetalBucketSpec;
use scratchy_target_metal::tape::lowered::KernelWork;
use scratchy_target_metal_models::METAL_MODELS;

/// `buckets`' commands, every bucket's every rung, each moving kernel's commands, by name, and
/// every computing kernel they run.
fn moves(buckets: &[MetalBucketSpec]) -> String {
    let mut commands = 0usize;
    let mut moves: BTreeMap<String, usize> = BTreeMap::new();
    let mut computes: BTreeSet<String> = BTreeSet::new();
    for spec in buckets {
        for classed in spec.tapes {
            for c in classed.tape.commands_expanded() {
                commands += 1;
                if let Some(kernel) = c.command.kernel() {
                    match kernel.work() {
                        KernelWork::Moves => *moves.entry(format!("{kernel:?}")).or_default() += 1,
                        KernelWork::Computes => {
                            computes.insert(format!("{kernel:?}"));
                        }
                    }
                }
            }
        }
    }
    let mut row = commands.to_string();
    for (kernel, n) in moves {
        row.push_str(&format!(" {kernel}:{n}"));
    }
    for kernel in computes {
        row.push_str(&format!(" ~{kernel}"));
    }
    row
}

#[test]
fn every_baked_models_moves_are_pinned() {
    let rows: Vec<(&str, String)> = (METAL_MODELS.iter())
        .map(|(model, buckets)| (*model, moves(buckets)))
        .collect();
    scratchy_golden_hash::assert_pinned_hashes(env!("CARGO_MANIFEST_DIR"), "tape_moves.txt", &rows);
}
