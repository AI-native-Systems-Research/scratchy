// SPDX-License-Identifier: Apache-2.0
//! `kernels/moe.py`'s two entry points as the splice binds them ([`routed_block_kernel`]), from
//! Triton source to SuperDSC through the whole-function door, their banks allocated as the bake
//! allocates them ([`allocate_routed_block_banks`]).

use scratchy_triton_splice::{
    ROUTED_BLOCK_OPERANDS, RoutedBlockGeometry, RoutedOperand, allocate_routed_block_banks,
    routed_block_kernel,
};

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

/// The emulator tests' small geometry, with whole-stick expert lanes, at `tokens` rows.
fn small(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: 128,
        inter: 64,
        experts: 64,
        top_k: 8,
        route_scale: 0.25,
    }
}

/// gemma-4-26b-a4b's own (`configs/gemma4-moe/gemma-4-26b-a4b-it.json`: hidden 2816, moe
/// intermediate 704, 128 experts, top-8), at `tokens` rows.
fn gemma_4_26b(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: 2816,
        inter: 704,
        experts: 128,
        top_k: 8,
        route_scale: 0.25,
    }
}

fn lowered(g: RoutedBlockGeometry) -> Result<Vec<Op>, String> {
    let node = routed_block_kernel(g)?.program()?;
    // The bake's arrangement propagation over the same program (`graph_wiring`).
    ktir_superdsc::emit::whole_function::staggered_sources::<ktir_core::ddl_binds::Baked>(&node)
        .map_err(|e| format!("arrangement: {}", e.message))?;
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let flat =
        ktir_superdsc::emit::loop_fold::flatten(&node).map_err(|e| format!("flatten: {e:?}"))?;
    let at_trip0 = flat.as_ref().map_or(&node, |f| &f.node);
    let regions = lk::regions(at_trip0).map_err(|e| format!("regions: {e:?}"))?;
    let layout = triton_ktir_superdsc::layout::for_regions(&node, &regions)
        .map_err(|e| format!("layout: {e}"))?;
    let tid_of = |op: RoutedOperand| {
        ROUTED_BLOCK_OPERANDS
            .iter()
            .position(|&o| o == op)
            .and_then(|i| node.bindings.get(i))
            .map(|b| b.get())
            .ok_or_else(|| format!("no binding for `{}`", op.name()))
    };
    allocate_routed_block_banks(&node, g, tid_of, &layout)?;
    triton_ktir_superdsc::emit_whole(&node, Some(&layout)).map_err(|e| format!("door: {e:?}"))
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

#[test]
fn the_gathered_entry_point_lowers_to_superdsc() {
    let ops = lowered(small(1)).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    let h = histogram(&ops);
    eprintln!("moe_gathered: {} descriptors {h:?}", ops.len());
    assert!(!ops.is_empty(), "moe_gathered emitted no ops");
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
            hidden,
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
            Ok(768),
            "{tokens} tokens"
        );
    }
}

/// An intermediate already in whole-stick column blocks binds as it is: the small geometry's 64
/// (one stick) and a 768.
#[test]
fn an_intermediate_the_cores_divide_binds_as_it_is() {
    assert_eq!(small(1).bound_inter(), Ok(64));
    let g = RoutedBlockGeometry {
        inter: 768,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(768));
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
        experts: 1024,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(704));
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
