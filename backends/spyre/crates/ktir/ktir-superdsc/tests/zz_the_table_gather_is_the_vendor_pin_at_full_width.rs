// SPDX-License-Identifier: Apache-2.0
//! ⭐⭐⭐⭐⭐ AN EMBEDDING-TABLE GATHER IS THE VENDOR'S OWN DECLARATION AT FULL ROW WIDTH.
//!
//! `table[ids[row], :]` is a row lookup: one index entry IS one table row. That is
//! `entry_dim: KernelAxis::Batch` with `PageExtent::single_position()` and no second paged axis —
//! the SAME pair `zz_the_gather_op_is_kernel_less.rs` names `VENDOR_DECL`, because
//! `dxp/test/test_gather_1core/sdsc_1.json`'s value tensor is `["mb","out","x"]` with
//! `maxDimSizes_ [1,-1,-1]` and its op is an `identity`, not an attention. So the marking a table
//! lookup needs is not an extension of the paged-KV gather; it is the narrower of the two cases the
//! one door already spans.
//!
//! ## What this file adds over that one
//! The GEOMETRY. `gather_copy_opspec` refuses `out != 64` because ITS destination must be contiguous
//! for a matmul kernel to read per-batch at a dxp-derived stride. An embedding's destination is an
//! ordinary activation — written stick-major, read stick-major — and its row is `d_model` wide:
//! granite's is 4096, i.e. 64 sticks. These assertions are at that width, against the descriptor the
//! pod bakes, so "the pin still means one row at 64 sticks" is measured rather than reasoned.
//!
//! ## ⛔ AND THE TWO FIELDS THAT ARE **NOT** THE SAME AS THE KV GATHER'S
//! * `primaryDsInfo_` is `{KERNEL_IDX, OUTPUT}` with NO `KERNEL` — `pointwise_broadcast_opspec_from_tile`
//!   types every operand `Role::Output`, which is what lets `emit_sdsc`'s KERNEL refusal pass. A
//!   pointwise gather is legal for exactly the reason a gathered matmul is not.
//! * The op has THREE data operands, not two, so the index's position is load-bearing in a way the
//!   2-operand fixtures cannot show. See `the_gathered_operand_must_be_the_last_input`.
//!
//! ## AND AT `ROWS = 256` THE DOOR NOW EMITS **EIGHT LEGS**, ONE PER 32-ENTRY INDEX STICK
//! One gather op's index is ONE `SenUint32` stick, so a 256-entry node is CUT. Every assertion below
//! is a property of ONE leg's descriptor and is read off leg 0; the leg count is asserted as a
//! function of [`CopyDims::ENTRIES_PER_OP`] rather than as a literal, so a change to that constant
//! moves the expectation instead of breaking the file. `mod gather_cut` in `emit/mod.rs` owns the
//! cut's OWN properties (the row window, the per-leg entry base, the residency `N_`).

use ktir_superdsc::emit as superdsc;
use ktir_superdsc::emit::{In, PointwiseGather, assemble_pointwise_broadcast_gather};
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::EwOutput;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::TiledRows;
use ktir_superdsc::ir::island::tile_op::{TileOp, TileOpKind};
use ktir_superdsc::sdsc_abstract::{CopyDims, RowBlockedTag, StickLayout, Stk};
use ktir_superdsc::superdsc_opspec::{Df, ItDim};

/// Granite's embedding geometry, read off the descriptor the pod bakes
/// (`/work/bake_revendor/embedding_granite`, `N_ { out_: 4096, mb_: 256, y_: 1 }`).
const ROWS: u32 = 256;
const COLS: u32 = 4096;
/// `COLS` in fp16 sticks — the number `gather_copy_opspec` would refuse, stated so the refusal this
/// file is the counter-case to is a NUMBER here rather than a remark.
const COLS_STICKS: u32 = COLS / 64;

fn dim(dim: ktir_superdsc::wire::Dim, size: u32, is_stick: bool) -> ItDim {
    ItDim {
        dim,
        size: ktir_superdsc::extent::Extent::lit(size),
        is_reduction: false,
        is_stick,
        df: Df::Fp16,
    }
}

fn tile(rows: u32, cols: u32) -> TileOp {
    // The scalar rides as an operand, so three live tensors: scalar, table, output.
    TileOp::new(
        TileOpKind::PointwiseOrReduce { n_operands: 3 },
        &[
            dim(ktir_superdsc::wire::Dim::Mb, rows, false),
            dim(ktir_superdsc::wire::Dim::Out, cols, true),
            dim(ktir_superdsc::wire::Dim::Y, 1, false),
        ],
        Df::Fp16,
    )
}

fn h(name: &str, rows: u32, cols: u32) -> Stk<RowBlockedTag> {
    Stk::new(name, StickLayout::row_blocked(rows as usize, cols as usize)).expect("row-blocked")
}

/// The embedding op exactly as `scalarmul_at`'s gathered branch builds it: `[scalar, table]` with the
/// TABLE LAST, `multiply`, a row-blocked output. ONE LEG PER INDEX STICK. The run is built as the
/// walk builds it ([`ktir_superdsc::superdsc_opspec::StickRun::covering`]) from the program's own
/// anchor in entries, so a run starting past the index buffer's first word can be stated — and one
/// starting between sticks is refused by the constructor itself (issue 201 item 1).
fn emit_legs_at(
    rows: u32,
    cols: u32,
    first_entry: u32,
) -> Result<Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>>, String> {
    let table = h("EmbTable", rows, cols);
    let scale = h("EmbScale", rows, cols);
    let out = h("EmbOut", rows, cols);
    let t = tile(rows, cols);
    let inputs = [In::scalar(&scale).ew(), In::full(&table).ew()];
    let mut sym = 0i64;
    assemble_pointwise_broadcast_gather(
        PointwiseGather {
            op_name: "scalarmul_o2",
            tile_op: &t,
            op_func: "multiply",
            rows,
            cols,
            inputs: &inputs,
            gathered_input: 1,
            index_name: "EmbIds",
            // The typed run: `covering` IS the start-alignment check (its start half goes through
            // `EntryBase::of_entries`), so the unaligned-start tests exercise the constructor's own
            // refusal, and the span half states the whole sticks this node's entries occupy.
            run: ktir_superdsc::superdsc_opspec::StickRun::covering(first_entry, rows)?,
            o: &out,
        },
        &mut sym,
        None,
    )
    .map_err(|e| e.get().to_owned())
}

fn emit_legs(
    rows: u32,
    cols: u32,
) -> Result<Vec<ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>>, String> {
    emit_legs_at(rows, cols, 0)
}

/// LEG 0's descriptor, with the LEG COUNT checked on the way past — so no assertion below can be
/// reading a node the door silently stopped cutting.
fn emit(rows: u32, cols: u32) -> Result<serde_json::Value, String> {
    let legs = emit_legs(rows, cols)?;
    let cap = CopyDims::ENTRIES_PER_OP;
    assert_eq!(
        legs.len() as u32,
        rows.div_ceil(cap.min(rows)),
        "a {rows}-entry gather is one op per {cap}-entry index stick"
    );
    // `EmittedOp` carries the descriptor in `op`; a KTIR-only op would have `None` there, and this one
    // is not that, so an absent descriptor is a failure rather than something to tolerate.
    let d = legs[0]
        .op
        .as_ref()
        .expect("a gathered pointwise has a descriptor");
    Ok(serde_json::to_value(d).expect("serializes"))
}

/// The one `{name: dsc}` entry of a leg. Keyed by POSITION rather than by name: a cut leg is named
/// `scalarmul_o2_g0` and an uncut op `scalarmul_o2`, and this file's claims are about neither
/// spelling.
fn body(j: &serde_json::Value) -> &serde_json::Value {
    let m = j["dscs_"][0].as_object().expect("one dsc per leg");
    assert_eq!(m.len(), 1, "one op per descriptor");
    m.values().next().expect("the leg's body")
}

fn alloc(j: &serde_json::Value, i: usize) -> &serde_json::Value {
    &body(j)["scheduleTree_"][i]
}

/// ⭐⭐⭐ THE PIN IS `[1, -1]` AT 64 STICKS — one entry is ONE ROW, whatever the row's width.
///
/// This is the whole claim. `getPageSize` erases the negative entries, so the pinned dim IS the paged
/// dim; `getBufferCapacityForNodePerDim` clamps it to the pin and multiplies the rest, so
/// `skip_addr = 1 x cols` = one table row. A `-1` there would make one entry the op's whole `mb` tile,
/// i.e. 256x too far for every index.
#[test]
fn the_value_tensor_pins_its_row_axis_to_one_position() {
    let j = emit(ROWS, COLS).expect("the embedding op emits");
    assert_eq!(
        COLS_STICKS, 64,
        "the width this file exists to cover is 64 sticks; `gather_copy_opspec` refuses anything but 1"
    );
    // The table is input 1, so lds 1 — `[scalar, table, index, output]`.
    let v = alloc(&j, 1);
    assert_eq!(
        v["indirectAllocType_"], "value_tensor",
        "the gathered table must be the value side of the pair"
    );
    assert_eq!(
        v["layoutDimOrder_"],
        serde_json::json!(["mb", "out"]),
        "a row-blocked activation is `[mb, out]`, and the pin below is resolved against THIS list"
    );
    assert_eq!(
        v["maxDimSizes_"],
        serde_json::json!([1, -1]),
        "`mb` pinned to ONE POSITION and `out` left whole — the vendor's `[1,-1,-1]` at this rank. A \
         pin on `out` instead would make an entry a single element; no pin at all would make it the \
         whole tile."
    );
}

/// ⭐ THE INDEX IS THE VENDOR'S OWN OPERAND: `KERNEL_IDX`, `SENUINT32`, 4 bytes, HBM-ONLY, rank 1
/// over the pinned dim. Every one of those is `attach_gather_index`'s, not this caller's.
#[test]
fn the_index_operand_is_the_vendors_own() {
    let j = emit(ROWS, COLS).expect("emits");
    let lds: Vec<&serde_json::Value> = body(&j)["labeledDs_"]
        .as_array()
        .expect("a list")
        .iter()
        .collect();
    let idx = lds
        .iter()
        .find(|l| l["dsType_"] == "KERNEL_IDX")
        .expect("exactly one KERNEL_IDX operand");
    assert_eq!(idx["dataFormat_"], "SENUINT32");
    assert_eq!(idx["wordLength"], 4, "SENUINT32 is 4 bytes");
    let mem = idx["memOrg_"].as_object().expect("a memOrg");
    assert!(
        mem.contains_key("hbm") && !mem.contains_key("lx"),
        "an index is read into the IBR, never staged — `allocAllMem` gives it no LX chunk, and \
         declaring one leaves `calculateFlopPerByte` a null node (L3DlOpsScheduler.cpp:2337). Got {mem:?}"
    );
    // The index sits immediately before the output: `[scalar, table, index, output]`.
    let n = alloc(&j, 2);
    assert_eq!(n["indirectAllocType_"], "index_tensor");
    assert_eq!(
        n["indexTensorType_"], "index",
        "only the INDEX side is typed"
    );
    assert_eq!(
        n["layoutDimOrder_"],
        serde_json::json!(["mb"]),
        "the index's dims are the value's PINNED dims — one pin, so rank 1"
    );
    // The pair CROSS-LINKS: neither node alone is a gather.
    assert_eq!(n["relatedIndirectAccessAlloc_"], alloc(&j, 1)["name_"]);
    assert_eq!(alloc(&j, 1)["relatedIndirectAccessAlloc_"], n["name_"]);
    assert_eq!(
        body(&j)["computeOp_"][0]["indirectAccessIndexLabeledDs"],
        serde_json::json!(["Tensor2-idx2"]),
        "the op names the INDEX side, at the index's own operand position"
    );
}

/// ⛔⛔⛔ NO `KERNEL` IN `primaryDsInfo_`, WHICH IS WHY A POINTWISE GATHER IS SCHEDULABLE AT ALL.
///
/// `hasDimensionReuse` is `primaryDsInfo_.size() > 1 && count(KERNEL)`, and a reuse op runs the
/// arithmetic-intensity explorer that demands an LX allocate node for every HBM-pinned labeledDs —
/// which an index never gets. `emit_sdsc` refuses a gather on a KERNEL-bearing op outright, so this
/// asserts the reason this op is NOT refused rather than merely that it emitted.
#[test]
fn a_pointwise_gather_carries_no_kernel() {
    let j = emit(ROWS, COLS).expect("emits");
    let p = body(&j)["primaryDsInfo_"].as_object().expect("a map");
    assert!(
        !p.contains_key("KERNEL"),
        "every operand of a pointwise is typed OUTPUT, so a gather is schedulable on it. Got {:?}",
        p.keys().collect::<Vec<_>>()
    );
    assert!(
        p.contains_key("KERNEL_IDX"),
        "the index gets its OWN role, or its layout is dropped"
    );
    assert_eq!(
        body(&j)["computeOp_"][0]["inputLabeledDs"],
        serde_json::json!(["Tensor0-idx0", "Tensor1-idx1"]),
        "the index is NOT an arithmetic input — it appears in exactly one list and this is not it"
    );
}

/// ⛔ THE GATHERED OPERAND MUST BE THE **LAST** INPUT, and a 3-operand op is what makes that visible.
///
/// `attach_gather_index` inserts the index immediately before the OUTPUT; dbo needs it NEXT TO the
/// tensor it indexes (`operand #1 does not dominate this use`, `DSC2ToDataflowIR.cpp:51`). Those are
/// the same slot only for the last input. With two inputs there are two candidate positions and this
/// refusal is the one that keeps us in the vendor's.
///
/// ⛔ ONE-SIDED ON PURPOSE: the passing arm is every other test in this file, so this asserts only the
/// refusal. A swapped-arm version would be covered by whichever arm happened to run.
#[test]
fn the_gathered_operand_must_be_the_last_input() {
    let table = h("EmbTable", ROWS, COLS);
    let scale = h("EmbScale", ROWS, COLS);
    let out = h("EmbOut", ROWS, COLS);
    let t = tile(ROWS, COLS);
    // The UNGATHERED order — table first. Gathering input 0 leaves the index at position 2, two
    // operands away from the table at 0.
    let inputs = [In::full(&table).ew(), In::scalar(&scale).ew()];
    let mut sym = 0i64;
    // `EmittedOp` is not `Debug`, so `expect_err` cannot be used — matched instead, which also names
    // what an unexpected success WOULD be.
    let msg = match assemble_pointwise_broadcast_gather::<ktir_superdsc::collective::TpWorld<1>, _>(
        PointwiseGather {
            op_name: "scalarmul_o2",
            tile_op: &t,
            op_func: "multiply",
            rows: ROWS,
            cols: COLS,
            inputs: &inputs,
            gathered_input: 0,
            index_name: "EmbIds",
            // The whole-buffer run, 256 entries over 8 sticks — valid on purpose, so the refusal
            // under test is the DOMINANCE one and only that one.
            run: ktir_superdsc::superdsc_opspec::StickRun::covering(0, ROWS)
                .expect("the whole-buffer run covers the vendor pin's 256 rows"),
            o: &out,
        },
        &mut sym,
        None,
    ) {
        Err(e) => e.get().to_owned(),
        Ok(_) => panic!(
            "a gather on input 0 of 2 EMITTED — the index would sit two operands from the table it \
             indexes, which is the dominance failure this refusal exists for"
        ),
    };
    assert!(
        msg.contains("dominate"),
        "the refusal must name the dbo rule it protects, not merely decline. Got: {msg}"
    );
}

/// ⭐ A ONE-ROW LOOKUP IS THE VENDOR'S OWN ONE-CORE GATHER — `dxp/test/test_gather_1core`'s
/// shape (`maxDimSizes_ [1,-1,-1]`), the same one this file's header cites as the narrower of
/// the door's two cases.
///
/// `skip_addr` is `page x the PER-CORE extents of the unpinned dims`, so a split `out` divides
/// the entry — the wrong-byte shape. At one row there are no `mb` positions to spend cores on,
/// and the ruling (10-20) is that the cores the entries cannot take are LEFT IDLE, never
/// filled by that split: the mint runs on `min(entries, cores)` cores over `mb` alone, so a
/// 1-entry lookup emits on ONE core with `out` whole. What this file refused twice before
/// (first by inspecting the emitted division, then at the mint as "fewer entries than cores")
/// was the fill policy, not a byte law — the KV copy and the gathered matmul are card-proven
/// at fewer cores than the machine.
#[test]
fn a_one_row_lookup_is_the_vendors_own_one_core_gather() {
    let legs = emit_legs(1, COLS).expect("a 1-row lookup emits — one entry, one core");
    assert_eq!(
        legs.len(),
        1,
        "one entry is one leg, under the 32-entry cap"
    );
    let op = legs[0]
        .op
        .as_ref()
        .expect("a gathered pointwise has a descriptor");
    assert_eq!(
        op.work.cores(),
        1,
        "one entry runs on one core — the other 31 idle, never filled by a split"
    );
    assert!(
        op.work.dims().all(|(_, s)| s == 1),
        "`out` is never the filler: whole, all {COLS_STICKS} sticks, and `mb`'s one entry unsplit — \
         every dim's split is 1. Got {:?}",
        op.work
    );
}

/// ⭐ THE DESCRIPTOR, WRITTEN OUT for the pod's `dxp_standalone` acceptance run — the same
/// `{name: dsc}` envelope `/work/bake_revendor/embedding_granite/sdsc_0.json` carries, so the bundle
/// dir's `bundle.mlir` (a stub that names only the filename) needs no change.
///
/// A test rather than a binary because the emission it dumps is the emission the assertions above
/// check: one build, one artifact, no second path that could drift from it.
#[test]
fn dump_the_descriptor_for_the_pod_bake() {
    // EVERY LEG, because the bundle the pod runs is all eight of them — dumping only leg 0 would hand
    // `dxp_standalone` a bundle that gathers 32 of the node's 256 rows.
    for (k, leg) in emit_legs(ROWS, COLS).expect("emits").iter().enumerate() {
        let d = leg.op.as_ref().expect("a descriptor");
        let key = format!("{k}_{}", leg.op_name);
        let wrapped = serde_json::json!({ key: serde_json::to_value(d).expect("json") });
        let p = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("embedding_gather_sdsc_{k}.json"));
        std::fs::write(&p, serde_json::to_string_pretty(&wrapped).expect("json"))
            .unwrap_or_else(|e| panic!("writing {}: {e}", p.display()));
        eprintln!("WROTE {}", p.display());
    }
}

/// ⭐ AND THE UNGATHERED OP AT THE SAME GEOMETRY DECLARES **NO INDIRECTION ANYWHERE** — the control
/// for "this PR moves no non-gathering op".
///
/// Emitted through the sibling assembler the ungathered `scalarmul` branch uses, so it is the shipped
/// path rather than a stand-in.
#[test]
fn the_same_op_without_a_gather_declares_none() {
    let table = h("EmbTable", ROWS, COLS);
    let scale = h("EmbScale", ROWS, COLS);
    let out = h("EmbOut", ROWS, COLS);
    let t = tile(ROWS, COLS);
    let inputs = [In::full(&table).ew(), In::scalar(&scale).ew()];
    let op = ktir_superdsc::ir::bridge::tiled_op_sdsc_op::pointwise_broadcast_opspec_from_tile(
        TiledRows {
            tile_op: &t,
            rows: ROWS,
            cols: COLS,
        },
        superdsc::op_func_from_str("multiply"),
        &inputs,
        EwOutput {
            o_name: out.name(),
            out_offset: ktir_superdsc::addr::OutCorner::ZERO,
            head_major: false,
        },
        None,
        ktir_superdsc::work::CoreDivision::Ew(ktir_superdsc::work::EwDivision::Law),
    )
    .expect("the ungathered op builds");
    assert!(
        op.indirect().is_none(),
        "no declaration without a call to the door"
    );
    let folds = ktir_superdsc::superdsc_opspec::SdscFoldSet::new(op.iter.cores_used());
    let e = superdsc::emit_sdsc("scalarmul_o2", &op, &folds, None).expect("emits");
    let j = serde_json::to_value(&e).unwrap();
    for i in 0..op.args().len() {
        assert_eq!(
            alloc(&j, i)["indirectAllocType_"],
            "no_indirection",
            "operand {i} must stay directly addressed"
        );
    }
    assert!(
        body(&j)["computeOp_"][0]["indirectAccessIndexLabeledDs"]
            .as_array()
            .is_none_or(|a| a.is_empty()),
        "an op that declares no gather names no index"
    );
}

// ── ISSUE 201 ITEM 1: the anchor's stick alignment is the CONSTRUCTOR's to check ──────────────
//
// Both the ≤32-entry arm and the >32-entry CUT arm build the run's `first_entry` through
// `EntryBase::of_entries`. Before the fix, only the uncut arm checked alignment (and by calling a
// separate `assert_stick_aligned`); the cut arm ran `of_entries(first_entry + k · cap)` unchecked,
// so an unaligned program anchor (an unrolled sweep's trip starting mid-stick — BLOCK_N = 48)
// gathered another run's rows from a clean bake. These tests pin BOTH arms.

/// The control: an unaligned start on the UNCUT arm (≤32 entries, one stick) must be refused, and
/// the refusal must name the entry and the stick size.
#[test]
fn an_unaligned_first_entry_is_refused_uncut() {
    let msg = match emit_legs_at(32, COLS, 48) {
        Err(e) => e,
        Ok(_) => panic!("a run starting at entry 48 is 1.5 sticks in — refused, not emitted"),
    };
    assert!(
        msg.contains("48") && msg.contains("stick"),
        "the refusal must name the entry and the stick. Got: {msg}"
    );
}

/// THE GAP ITSELF: the same unaligned start on the CUT arm (>32 entries, several legs). Trip 1 of
/// a BLOCK_N = 48 sweep starts at entry 48 with 48 entries; before the fix this arm emitted
/// silently. Now leg 0's `of_entries(48 + 0·cap)` must refuse at build time.
#[test]
fn an_unaligned_first_entry_is_refused_on_the_cut_arm() {
    let msg = match emit_legs_at(48, COLS, 48) {
        Err(e) => e,
        Ok(_) => {
            panic!("a 48-entry run starting at entry 48 spans sticks 1.5–3 — refused, not emitted")
        }
    };
    assert!(
        msg.contains("48") && msg.contains("stick"),
        "the refusal must name the entry and the stick. Got: {msg}"
    );
}

/// An ALIGNED start on the cut arm still emits, and every leg's index `allocate` steps one stick
/// further on — the measured multi-block shape (leg k starts `first_entry + k·cap` words in).
#[test]
fn an_aligned_start_on_the_cut_arm_emits_legs_one_stick_apart() {
    let legs = emit_legs_at(64, COLS, 64).expect("64 entries starting at entry 64: whole sticks");
    assert_eq!(legs.len(), 2, "a 64-entry run is two 32-entry legs");
    let d0 = serde_json::to_value(legs[0].op.as_ref().expect("leg 0 has a descriptor")).unwrap();
    let d1 = serde_json::to_value(legs[1].op.as_ref().expect("leg 1 has a descriptor")).unwrap();
    // The INDEX operand's `allocate` node carries the run base in its start address (the
    // `offset_elems` the gather declaration set, × the `SenUint32` word length, on top of the
    // buffer's seg base): leg 1's must be leg 0's + 32 words = one whole `SenUint32` stick, with
    // the program's 64-entry anchor under both. `KERNEL_IDX` is the index's `indirectAllocType_`.
    let index_addr = |j: &serde_json::Value| -> u64 {
        for i in 0.. {
            let a = &body(j)["scheduleTree_"][i];
            if a.is_null() {
                break;
            }
            if a["indirectAllocType_"] == "index_tensor" {
                return a["startAddressCoreCorelet_"]["data_"]["[0, 0, 0]"]
                    .as_str()
                    .and_then(|s| s.parse().ok())
                    .expect("the index alloc carries a concrete start address");
            }
        }
        panic!("no index_tensor alloc in the descriptor");
    };
    let a0 = index_addr(&d0);
    let a1 = index_addr(&d1);
    assert_eq!(a0 % 4, 0, "the index base is word-aligned");
    assert_eq!(
        (a1 - a0) / 4,
        32,
        "leg 1's index start is one 32-entry (128 B) stick past leg 0's"
    );
}

/// And the leg stride itself: a `cap` that is not a whole stick cannot shift the base by it. The
/// stride is `CopyDims::ENTRIES_PER_OP`; pinning it here means a change to that constant breaks
/// this file instead of the card.
#[test]
fn the_leg_stride_is_a_whole_stick() {
    assert!(
        CopyDims::ENTRIES_PER_OP.is_multiple_of(
            <ktir_superdsc::superdsc_opspec::SenUint32 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
        ),
        "the cut's leg stride must be a whole index stick"
    );
}
