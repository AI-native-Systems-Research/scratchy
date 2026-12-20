// SPDX-License-Identifier: Apache-2.0
//! `kernels/moe.py`'s two entry points as the splice binds them ([`routed_block_kernel`]), from
//! Triton source to SuperDSC through the whole-function door, their banks allocated as the bake
//! allocates them ([`allocate_routed_block_banks`]).

use scratchy_subtile::subtile_ir::{NumExperts, TopK};
use scratchy_triton_splice::{
    ExpertGroup, RoutedBanks, RoutedBlockGeometry, lower_routed_block_alone, routed_block_kernel,
};

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

fn nz(n: u32) -> std::num::NonZeroU32 {
    std::num::NonZeroU32::new(n).unwrap()
}

/// The emulator tests' small geometry, with whole-stick expert lanes, at `tokens` rows.
fn small(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: nz(128),
        inter: nz(64),
        experts: NumExperts::new(nz(64)),
        top_k: TopK::new(nz(8)),
        route_scale: 0.25,
        group: ExpertGroup::ONE,
        banks: RoutedBanks::DENSE,
    }
}

/// gemma-4-26b-a4b's own (`configs/gemma4-moe/gemma-4-26b-a4b-it.json`: hidden 2816, moe
/// intermediate 704, 128 experts, top-8), at `tokens` rows.
fn gemma_4_26b(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: nz(2816),
        inter: nz(704),
        experts: NumExperts::new(nz(128)),
        top_k: TopK::new(nz(8)),
        route_scale: 0.25,
        group: ExpertGroup::ONE,
        banks: RoutedBanks::DENSE,
    }
}

fn lowered(g: RoutedBlockGeometry) -> Result<Vec<Op>, String> {
    lower_routed_block_alone(g).map(|(ops, _)| ops)
}

/// Each device op's descriptor count, the price's first term.
fn histogram(ops: &[Op]) -> std::collections::BTreeMap<String, usize> {
    let mut h = std::collections::BTreeMap::new();
    for o in ops {
        for c in o.dsc().dscs_.dsc().computeOp_.iter() {
            *h.entry(c.opFuncName.to_string()).or_insert(0) += 1;
        }
    }
    h
}

/// gemma-4-26b's expert group at each persistent row count its prefill rungs bake: of the groups
/// that divide the cores and the experts, the one whose whole block the device runs soonest, the
/// fewer trips on a tie ([`RoutedBlockGeometry::grouped`]). The picks below 512 rows win by under
/// 1.5% (16 over 8 at 64 rows, 8 over 16 at 128, 8 over 4 at 256), inside the device rates' own fit
/// error: this test moves with a firmer measurement of those rates, never the rates with it. At 512
/// rows four experts a trip hold every value of the trip on-chip once each result is written over
/// the operand it reads last ([`ktir_superdsc::placement::ResultPlacement`]), and win over two by 3%.
#[test]
fn gemma_4_26b_groups_its_experts_by_the_blocks_device_time() {
    let grouped: Vec<(u32, u32)> = [64, 128, 256, 512]
        .into_iter()
        .map(|tokens| {
            let g = gemma_4_26b(tokens)
                .grouped()
                .unwrap_or_else(|e| panic!("gemma-4-26b at {tokens} rows: {e}"));
            (tokens, g.group.get())
        })
        .collect();
    assert_eq!(
        grouped,
        [(64, 16), (128, 8), (256, 8), (512, 4)],
        "gemma-4-26b's (rows, experts a trip)"
    );
}

#[test]
fn the_gathered_entry_point_lowers_to_superdsc() {
    let ops = lowered(small(1)).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    let h = histogram(&ops);
    eprintln!("moe_gathered: {} descriptors {h:?}", ops.len());
    assert!(!ops.is_empty(), "moe_gathered emitted no ops");
}

/// `fp8-per-channel-dynamic`'s own facts (e4m3 codes, one scale a `[1, K]` block, the activation
/// quantized per row at forward time — a fact the routed bank's door does not read).
mod per_channel {
    use scratchy_subtile::lower::ExpertWeight;
    use scratchy_subtile::lower::facts::{
        ActQuant, ActScale, Axis, Block, CodesElem, Extent, Number, ScaleElem, Scheme,
    };
    use scratchy_triton_splice::{RoutedBankForm, RoutedBanks};
    const E4M3: Number = Number::Float {
        signed: true,
        exp: 4,
        man: 3,
    };
    const PER_ROW: [Extent; 2] = [Extent::Count(1), Extent::Whole(Axis::K)];
    const PER_CHANNEL: Scheme = Scheme {
        codes: CodesElem::Stated {
            elem: E4M3,
            word: E4M3,
        },
        scale: Some(Block {
            elem: ScaleElem::Checkpoint,
            block: PER_ROW,
        }),
        offset: None,
        act: Some(ActQuant {
            elem: E4M3,
            block: PER_ROW,
            scale: ActScale::Computed,
        }),
    };

    /// Every bank at the scheme, at a block's `[hidden, inter]` extents.
    pub fn banks(hidden: u32, inter: u32) -> RoutedBanks {
        let bank = || {
            RoutedBankForm::of(
                ExpertWeight::mint(PER_CHANNEL, hidden, inter).expect("the block tiles"),
            )
            .expect("a stated bank form")
        };
        RoutedBanks {
            gate: bank(),
            up: bank(),
            down: bank(),
        }
    }
}

/// Every bank at `fp8-per-channel-dynamic`'s own facts: the small geometry.
fn small_fp8(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        banks: per_channel::banks(128, 64),
        ..small(tokens)
    }
}

/// A bank whose scheme states one scale per output channel is taken as its codes with that
/// scale, a run of its projection's contraction width along the expert's row: `hidden` for the
/// gate and up, the bound intermediate for the down; an operand that is no bank as `*fp16`.
#[test]
fn a_scaled_bank_is_taken_as_codes_with_a_scale_per_output_channel() {
    use triton_frontend::codegen::ArgSpec;
    use triton_frontend::ttir::{FloatKind, GroupScaled};
    let g = small_fp8(1);
    let k = routed_block_kernel(g).unwrap_or_else(|e| panic!("{e}"));
    let scaled = |group: std::num::NonZeroU32| {
        ArgSpec::Scaled(GroupScaled {
            codes: FloatKind::F8E4M3FN,
            value: FloatKind::F16,
            group,
        })
    };
    for (p, want) in [
        ("gate", scaled(g.hidden)),
        ("up", scaled(g.hidden)),
        (
            "down",
            scaled(g.bound_inter().unwrap_or_else(|e| panic!("{e}"))),
        ),
        ("x", ArgSpec::parse("*fp16").expect("a signature spelling")),
    ] {
        assert_eq!(k.spec.signature.get(p), Some(&want), "`{p}`");
    }
}

/// Both entry points lower to SuperDSC with scaled banks.
#[test]
fn both_entry_points_lower_with_scaled_banks() {
    for tokens in [1, 64] {
        let ops = lowered(small_fp8(tokens))
            .unwrap_or_else(|e| panic!("moe.py at {tokens} rows, scaled banks: {e}"));
        assert!(!ops.is_empty());
    }
}

/// The persistent form with scaled banks at gemma-4-26b's geometry, at every experts-a-trip the
/// reference's fit admits ([`ExpertGroup::new`]) — the groups the bake prices
/// ([`RoutedBlockGeometry::grouped`]): a trip reads `GROUP` experts' codes and their scales as one
/// window of each bank.
#[test]
fn the_persistent_form_lowers_scaled_banks_at_every_group() {
    let at = RoutedBlockGeometry {
        banks: per_channel::banks(2816, 704),
        ..gemma_4_26b(64)
    };
    let cores = ktir_superdsc::device_gen::BUILD_CORES;
    let failed: Vec<String> = std::iter::once(ExpertGroup::ONE)
        .chain((2..=cores).filter_map(|w| ExpertGroup::new(w, at.experts.get(), cores)))
        .filter_map(|group| {
            let g = RoutedBlockGeometry { group, ..at };
            match lowered(g) {
                Ok(ops) if !ops.is_empty() => None,
                Ok(_) => Some(format!("{} a trip: no ops", group.get())),
                Err(e) => Some(format!("{} a trip: {e}", group.get())),
            }
        })
        .collect();
    assert!(
        failed.is_empty(),
        "scaled-bank routed block:\n{}",
        failed.join("\n")
    );
}

#[test]
fn the_persistent_entry_point_lowers_to_superdsc() {
    // The persistent form runs past the gathered form's tokens (R:1155), at a whole stick of them:
    // its route is stored expert-major through a transpose, which the device states over whole
    // sticks of both extents.
    let ops = lowered(small(64)).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    assert!(!ops.is_empty(), "moe_persistent emitted no ops");
}

#[test]
fn the_gathered_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops = lowered(gemma_4_26b(1)).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    eprintln!(
        "moe_gathered at gemma-4-26b: {} descriptors {:?}",
        ops.len(),
        histogram(&ops)
    );
    assert!(!ops.is_empty());
}

/// ⭐ THE GATHERED FORM READS ITS EXPERTS WHERE THEY LIE — each token's gate, up and down are one
/// contraction each, its kernel read through the token's expert index, and no selected block is
/// copied out of its bank (a landing copy is an indirect `identity`).
#[test]
fn the_gathered_form_reads_its_experts_where_they_lie() {
    for tokens in [1usize, 2, 4, 8, 16] {
        let ops = lowered(gemma_4_26b(tokens as u32))
            .unwrap_or_else(|e| panic!("moe_gathered at {tokens} tokens: {e}"));
        let calls: Vec<(String, bool)> = ops
            .iter()
            .flat_map(|o| {
                o.dsc().dscs_.dsc().computeOp_.iter().map(|c| {
                    (
                        c.opFuncName.to_string(),
                        !c.indirectAccessIndexLabeledDs.is_empty(),
                    )
                })
            })
            .collect();
        let count = |func: &str, indirect: bool| {
            calls
                .iter()
                .filter(|(f, i)| f == func && *i == indirect)
                .count()
        };
        assert_eq!(
            (count("batchmatmul", true), count("batchmatmul", false)),
            (3 * tokens, 0),
            "{tokens} tokens: one gathered contraction a projection a token: {calls:?}"
        );
        assert_eq!(
            count("identity", true),
            0,
            "{tokens} tokens: a selected expert's block copied out of its bank: {calls:?}"
        );
        // Gate, up and down gather by the same experts at the same column blocks, so a token
        // states its index twice and no more: the experts themselves, and the widened rows all
        // three contractions read.
        assert_eq!(
            count("fp32toint32", false),
            2 * tokens,
            "{tokens} tokens: one widened index a token, read by all three contractions: {calls:?}"
        );
    }
}

/// ⭐ A TOKEN'S ROW IS SPRAYED IN MOVES THAT DO NOT GROW WITH ITS WIDTH. Past one token the row is
/// one row of the multi-row `x`, its sticks a row-block apart: it is copied out whole and sprayed
/// from the copy, never moved a stick at a time — so the copies of a batch are the same at any
/// hidden width the down blocks split alike (2816 and 1536 are 44 and 24 sticks, both read in 4
/// column blocks).
#[test]
fn a_tokens_spray_does_not_grow_with_the_hidden_width() {
    let copies = |hidden: u32| {
        let ops = lowered(RoutedBlockGeometry {
            hidden: nz(hidden),
            ..gemma_4_26b(4)
        })
        .unwrap_or_else(|e| panic!("moe_gathered at hidden {hidden}: {e}"));
        ops.iter()
            .flat_map(|o| o.dsc().dscs_.dsc().computeOp_.iter())
            .filter(|c| {
                c.opFuncName.to_string() == "identity" && c.indirectAccessIndexLabeledDs.is_empty()
            })
            .count()
    };
    assert_eq!(
        copies(2816),
        copies(1536),
        "4 tokens' copies, at hidden 2816 and 1536"
    );
}

/// Each gathered contraction's `[entries, 1, n]` result, in program order.
fn contractions(g: RoutedBlockGeometry) -> Vec<Vec<i64>> {
    let node = routed_block_kernel(g)
        .and_then(|k| k.program())
        .unwrap_or_else(|e| panic!("routed block: {e}"));
    node.func
        .ops_deep()
        .into_iter()
        .filter(|o| o.op_type == ktir_core::opkind::OpKind::LinalgBatchMatmul)
        .filter_map(|o| o.result_type.and_then(|t| t.dims()).map(<[i64]>::to_vec))
        .collect()
}

/// ⭐ A GATHERED BLOCK IS READ IN THE COLUMN BLOCKS THE CORES HOLD — at gemma-4-26b the block binds
/// its intermediate at 768 (704 is 11 sticks, no division 8 entries leave room for; 768 is 12), so
/// one token's 8 gate and up blocks `[2816, 768]` are 32 `[2816, 192]` column blocks and its 8 down
/// blocks `[768, 2816]` (44 sticks) 32 `[768, 704]`. Both forms bind the same 768.
#[test]
fn a_gathered_down_block_is_read_in_column_blocks() {
    assert_eq!(
        contractions(gemma_4_26b(1)),
        [vec![32, 1, 192], vec![32, 1, 192], vec![32, 1, 704]]
    );
    for tokens in [1, 16, 17, 64] {
        assert_eq!(
            gemma_4_26b(tokens).bound_inter(),
            Ok(nz(768)),
            "{tokens} tokens"
        );
    }
}

/// An intermediate already in whole-stick column blocks binds as it is: the small geometry's 64
/// (one stick) and a 768.
#[test]
fn an_intermediate_the_cores_divide_binds_as_it_is() {
    assert_eq!(small(1).bound_inter(), Ok(nz(64)));
    let g = RoutedBlockGeometry {
        inter: nz(768),
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(nz(768)));
    assert_eq!(
        contractions(g),
        [vec![32, 1, 192], vec![32, 1, 192], vec![32, 1, 704]]
    );
}

/// The near-miss: the widened index carries `E·s` rows through fp16, exact only up to 2^11, so
/// 1024 experts read in 4 column blocks (4096 rows) leave every contraction whole — and the block,
/// whose gate the bound width would read no differently, binds at its own 704.
#[test]
fn a_gathered_block_past_fp16_exact_rows_is_read_whole() {
    let g = RoutedBlockGeometry {
        experts: NumExperts::new(nz(1024)),
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(nz(704)));
    assert_eq!(
        contractions(g),
        [vec![8, 1, 704], vec![8, 1, 704], vec![8, 1, 2816]]
    );
}

/// Every decode batch and prompt chunk the bake's ladder asks for lowers in the form its token
/// count takes (`RoutedBlockGeometry`'s form by the expert bytes it moves): the gathered form one
/// token after another; the persistent form past it, its route transposed through the padded copy.
#[test]
fn every_batch_lowers_at_gemma_4_26b_geometry() {
    let failed: Vec<String> = [2, 4, 8, 16, 25, 32, 35, 64, 71, 80, 88, 96, 112, 128]
        .into_iter()
        .filter_map(|tokens| match lowered(gemma_4_26b(tokens)) {
            Ok(ops) if !ops.is_empty() => None,
            Ok(_) => Some(format!("{tokens} tokens: no ops")),
            Err(e) => Some(format!("{tokens} tokens: {e}")),
        })
        .collect();
    assert!(failed.is_empty(), "routed block:\n{}", failed.join("\n"));
}

#[test]
fn the_persistent_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops = lowered(gemma_4_26b(64)).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    eprintln!(
        "moe_persistent at gemma-4-26b: {} descriptors {:?}",
        ops.len(),
        histogram(&ops)
    );
    assert!(!ops.is_empty());
}
