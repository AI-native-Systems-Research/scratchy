// SPDX-License-Identifier: Apache-2.0
//! ⭐ WHAT LETS ONE COMPILE SERVE MANY GROUPS — the group's identity on the op tape.
//!
//! A group's program is a function of its ops IN ORDER, so two groups holding the same ops must be
//! one tape group no matter where in their bundle they start.

use ktir_superdsc::emit;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulCounts;
use ktir_superdsc::sdsc_abstract::{KernelTag, Stk};
use scratchy_target_spyre::lower_subtile_tape_to_superdsc as superdsc;
use scratchy_target_spyre::superdsc_bake::Tape;

/// `n` copies of one fitting matmul — one Pure trip each, so they fill groups back to back.
fn identical_matmuls(
    n: usize,
) -> Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> {
    identical_matmuls_named("rep_mm", n)
}

/// `n` copies of one fitting matmul named `name`.
fn identical_matmuls_named(
    name: &str,
    n: usize,
) -> Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> {
    (0..n)
        .map(|_| {
            superdsc::assemble_matmul(
                name,
                MatmulCounts {
                    m: 64,
                    n: 64,
                    k: 64,
                    batch: 1,
                },
                &emit::rb("rep_a", 64, 64),
                &Stk::<KernelTag>::kernel(64_usize, 64_usize, "rep_w"),
                &emit::rb("rep_o", 64, 64),
                None,
            )
            .expect("assemble_matmul builds")
        })
        .collect()
}

/// Two groups of identical ops at different offsets are one tape group. Mutation: put the bundle
/// offset into the trips and the second group is another.
#[test]
fn identical_groups_at_different_offsets_are_one_tape_group() {
    let ops = identical_matmuls(3 * superdsc::group_size());
    let groups = superdsc::render_dxp_input(&ops, superdsc::FoldGrouping::Split);
    assert!(groups.len() >= 3, "three groups' worth of trips");
    let (a, b) = (&groups[0], &groups[1]);
    assert_eq!(
        a.trips.len(),
        b.trips.len(),
        "two full groups of the same op"
    );
    assert_eq!(a.trips, b.trips, "and hold the same trips");
    let tape = Tape::default();
    assert_eq!(
        tape.group(a.trips.clone()),
        tape.group(b.trips.clone()),
        "identical ops at different offsets are one compile"
    );
}

/// ⛔ A TAPE GROUP IS ITS PROGRAMS UNDER THEIR NAMES, IN ORDER. Renaming a program, or reordering
/// two, is different compiler input, and must be a different tape group even when the programs
/// agree.
#[test]
fn a_tape_group_is_its_programs_under_their_names_in_order() {
    let ops = identical_matmuls(2);
    let [g] = &superdsc::render_dxp_input(&ops, superdsc::FoldGrouping::Split)[..] else {
        panic!("two small matmuls are one group")
    };
    let trips = g.trips.clone();
    assert_eq!(trips.len(), 2);
    let tape = Tape::default();
    let base = tape.group(trips.clone());
    assert_eq!(base, tape.group(trips.clone()));
    let mut renamed = trips.clone();
    renamed[1].0.push('x');
    assert_ne!(base, tape.group(renamed), "a renamed program");
    let mut moved = trips.clone();
    moved.truncate(1);
    assert_ne!(base, tape.group(moved), "a dropped program");
    let other = identical_matmuls_named("other_mm", 1);
    let [o] = &superdsc::render_dxp_input(&other, superdsc::FoldGrouping::Split)[..] else {
        panic!("one matmul is one group")
    };
    let mut reordered = vec![o.trips[0].clone(), trips[0].clone()];
    let forward = tape.group(reordered.clone());
    reordered.reverse();
    assert_ne!(forward, tape.group(reordered), "a reordered pair");
}
