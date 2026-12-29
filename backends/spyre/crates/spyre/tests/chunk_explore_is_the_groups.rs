// SPDX-License-Identifier: Apache-2.0
//! ⭐⭐⭐ WHETHER dxp's CHUNK-PARAMETER EXPLORER RUNS IS THE GROUP'S, AND ONLY ONE SHAPE TURNS IT OFF.
//!
//! `DISABLE_ABOVE_LX_CHUNK_EXPLORE=1` is not set on every `dxp_standalone` child, even though the
//! token-plane gathered expert gemm (gemma-4's MoE, `GatherIndex::of_expert_planes`) only schedules
//! with the explorer off: every other group would then compile without the LX chunking the explorer picks.
//! MEASURED, granite-3.1-2b fp16, knob dropped vs set on every group: TTFT 18100.6 → 8846.3 ms at a
//! 35300-token prompt; granite-3.1-8b fp16 decode at 10,086 tokens: ITL p50 305.9 → 233.1 ms. Same
//! descriptors both ways.
//!
//! These tests read the [`GroupInput`] `render_dxp_input` produces, which is what the op tape records
//! and dxp compiles — the explorer setting a group compiles under is its trips' own
//! (`ChunkExplore::of_group` over each trip's `SdscOp::explore`, which the emitter decides where it
//! admits the gathered KERNEL), and comes from nowhere else.

use ktir_superdsc::emit;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulCounts;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulDims;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::NamedOperands;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::gather_copy_opspec;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::matmul::{
    SharedKernelBmmForm, matmul_opspec_off_operands_phys_gathered,
};
use ktir_superdsc::sdsc_abstract::{KernelTag, Stk};
use ktir_superdsc::sdsc_abstract::{MatK, MatM, MatN, MatY, QueryRowCount};
use ktir_superdsc::superdsc_opspec::{
    DataFormat, Df, EntryBase, Fp8, Fp16, GatherIndex, GatherRun, KernelAxis, PageExtent, Role,
    SdscFoldSet,
};
use ktir_superdsc::wire::ChunkExplore;
use scratchy_target_spyre::lower_subtile_tape_to_superdsc as superdsc;
use scratchy_target_spyre::superdsc_bake::Tape;

/// A dense projection as every granite layer emits it: an unbatched fp16 matmul, no gather.
fn dense_matmul() -> emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>> {
    superdsc::assemble_matmul(
        "matmul_o7",
        MatmulCounts {
            m: 256,
            n: 2048,
            k: 2048,
            batch: 1,
        },
        &emit::rb("a", 256, 2048),
        &Stk::<KernelTag>::kernel(2048_usize, 2048_usize, "w"),
        &emit::rb("o", 256, 2048),
        None,
    )
    .expect("assemble_matmul builds")
}

/// The token-plane gathered expert gemm, built the way the MoE door builds it: fp16 geometry, every
/// operand but the output and the index painted fp8, gathered through `of_expert_planes`.
fn gathered_expert_matmul() -> emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>> {
    let mut spec = matmul_opspec_off_operands_phys_gathered::<Fp16>(
        MatmulDims {
            m: MatM::of_token_rows(32),
            n: MatN::of_out_features(64),
            k: MatK::of_in_features(2816),
        },
        MatY::unbatched(),
        SharedKernelBmmForm::of_attn_rows(false, QueryRowCount::of_mq(1)),
        NamedOperands {
            a_name: "Tensor0",
            w_name: "Tensor1",
            o_name: "Tensor3",
            a_off: 0,
            w_off: 0,
            o_off: 0,
        },
        <Fp8 as DataFormat>::DF,
        None,
        Some(GatherIndex::of_expert_planes(
            "Tensor2".to_string(),
            EntryBase::ZERO,
        )),
    )
    .expect("the gathered expert matmul builds");
    for arg in spec.args_mut() {
        if !matches!(arg.view().role, Role::Output | Role::Index) {
            arg.set_df(<Fp8 as DataFormat>::DF)
                .expect("an operand with no stick pitch takes its df");
        }
    }
    let folds = SdscFoldSet::new(spec.iter.cores_used());
    emit::emit_sdsc_tiled("emmm_s0_o9", &spec, &folds, &mut 0, None)
        .expect("the gathered expert matmul emits")
}

/// A KERNEL-LESS gather — the vendor's `identity` copy, roles `{OUTPUT, KERNEL_IDX}`. It reads
/// through an index too, but it is not the shape the explorer refuses.
fn gather_copy() -> emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>> {
    let spec = gather_copy_opspec(
        "KtPool",
        "KtScratch",
        GatherIndex {
            name: "BlockTable".to_string(),
            entry_dim: KernelAxis::Batch,
            page: PageExtent::single_position(),
            per_position: None,
            first_entry: EntryBase::ZERO,
        },
        ktir_superdsc::sdsc_abstract::GatherCopySpec {
            rows: 8,
            cols: ktir_superdsc::sdsc_abstract::POOL_STICK,
            df: Df::Fp16,
            run: GatherRun::CONTIGUOUS,
            // The destination's own law: the copy's `mb × out` = 512-element window at entry 0, exact.
            dest: ktir_superdsc::sdsc_abstract::GatherDest::Scratch {
                rows: 8,
                cols: ktir_superdsc::sdsc_abstract::POOL_STICK,
            },
        },
    )
    .expect("the gather copy builds");
    let folds = SdscFoldSet::new(spec.iter.cores_used());
    emit::emit_sdsc_tiled("gather_o3", &spec, &folds, &mut 0, None).expect("the gather copy emits")
}

fn groups(
    ops: &[emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>],
) -> Vec<superdsc::GroupInput> {
    superdsc::render_dxp_input(ops, superdsc::FoldGrouping::Split)
}

/// The explorer setting each group compiles under: dxp's own reading of the group's trips.
fn explore(g: &superdsc::GroupInput) -> ChunkExplore {
    ChunkExplore::of_group(g.trips.iter().map(|(_, trip)| trip))
}

/// The explorer setting each group of `ops` compiles under.
fn submitted(ops: &[emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>]) -> Vec<ChunkExplore> {
    groups(ops).iter().map(explore).collect()
}

#[test]
fn a_dense_group_runs_the_explorer() {
    let jobs = submitted(&[dense_matmul()]);
    assert!(!jobs.is_empty());
    assert!(
        jobs.iter().all(|e| *e == ChunkExplore::Run),
        "a dense matmul has no gathered kernel, so dxp must keep its chunk explorer: {jobs:?}"
    );
}

#[test]
fn a_group_carrying_the_gathered_expert_gemm_skips_the_explorer() {
    assert_eq!(
        submitted(&[gathered_expert_matmul()]),
        [ChunkExplore::Skip],
        "a KERNEL read through a gather index only schedules with the explorer off \
         (`Expect LX in labeledDs memOrg_.`, L3DlOpsScheduler.cpp:2498)"
    );
}

#[test]
fn a_kernel_less_gather_runs_the_explorer() {
    let jobs = submitted(&[gather_copy()]);
    assert!(!jobs.is_empty());
    assert!(
        jobs.iter().all(|e| *e == ChunkExplore::Run),
        "an `identity` copy carries no KERNEL, so the explorer's LX demand never meets an index \
         and the group keeps it: {jobs:?}"
    );
}

/// ⛔ THE SETTING IS COMPILER INPUT, SO IT IS THE GROUP'S: a group's identity on the op tape is its
/// trips, and the setting is a function of them, so two groups that compile under different
/// settings are different trips — different tape groups — and one tape group cannot be handed a
/// program compiled under the other setting.
#[test]
fn the_explorer_setting_is_part_of_the_groups_identity() {
    let [run] = &groups(&[dense_matmul()])[..] else {
        panic!("one dense matmul is one group")
    };
    let [skip] = &groups(&[gathered_expert_matmul()])[..] else {
        panic!("one gathered matmul is one group")
    };
    assert_eq!(explore(run), ChunkExplore::Run);
    assert_eq!(explore(skip), ChunkExplore::Skip);
    let tape = Tape::default();
    let (a, b) = (
        tape.group(run.trips.clone()),
        tape.group(skip.trips.clone()),
    );
    assert_ne!(
        a, b,
        "groups of different settings are different tape groups"
    );
    let [again] = &groups(&[dense_matmul()])[..] else {
        panic!("one dense matmul is one group")
    };
    assert_eq!(
        tape.group(again.trips.clone()),
        a,
        "the same trips are the same tape group, under the same setting"
    );
}

/// A group is ONE compile, so one gathered-kernel trip anywhere in it decides for the group —
/// and only the group holding it skips.
#[test]
fn one_gathered_trip_turns_its_group_off_and_no_other() {
    let rendered = groups(&[dense_matmul(), gathered_expert_matmul(), dense_matmul()]);
    for g in rendered {
        let holds_the_gather = g
            .trips
            .iter()
            .any(|(_, trip)| trip.dscs_.name().contains("emmm_s0_o9"));
        let want = if holds_the_gather {
            ChunkExplore::Skip
        } else {
            ChunkExplore::Run
        };
        let group = g.group;
        assert_eq!(
            explore(&g),
            want,
            "group {group} (holds the gathered matmul: {holds_the_gather})",
        );
    }
}
