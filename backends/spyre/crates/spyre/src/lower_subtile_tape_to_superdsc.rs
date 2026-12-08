// SPDX-License-Identifier: Apache-2.0
//! Lower a [`SubtileIR`] to an **IBM Spyre SuperDSC (SDSC) bundle** — the
//! TILE-LEVEL, work-divided IR that DeepTools' backend (`dxp_standalone
//! --bundle`) compiles into a device program. This is the PERFORMANCE path:
//! unlike the high-level sengraph emitter ([`lower_subtile_tape_to_sengraph`]),
//! which hands DeepTools an op-graph and lets `CompileGraph` derive the
//! per-core split automatically (on-card PROVEN to leave the 32 cores idle —
//! `SENCORES 1→14.4ms vs 32→9.9ms`, only 1.45×), the SuperDSC emitter OWNS the
//! 32-core work-division itself (exactly what torch-spyre's Inductor front-end
//! does). SubtileIR is already tile-level, so this is a tile→tile lowering.
//!
//! GROUND TRUTH: the DeepTools scheduler test fixtures
//! `/project_src/deeptools/dcg/dcg_fe/scheduler/test/sdsc_{add,bmm_autoBuffer,
//! …}.json` (on the pod) are real, valid SuperDSC; this module mirrors them
//! field-for-field. Ingest PROVEN on-card 2026-06-25: `L3DlOpsScheduler_standalone
//! -s <sdsc>.json` → "Success!" EXIT 0. See memory `superdsc-emitter-design.md`.
//!
//! NAMED ITERATION DIMS (NOT generic c0/c1): the SuperDSC iteration space uses
//! fixed slots `in_/out_/mb_/x_/y_/i_/j_/ij_` (-1 = unused).
//! For a matmul A[mb,in] · W[in,out] → O[mb,out]: `in_`=K (reduction), `out_`=N,
//! `mb_`=M, `x_`=tiling factor. Pointwise add over [mb,out] uses `i_`/`j_`/`ij_`.
//!
//! HARDWARE: 32 cores, 2 corelets/core; STICK = 128 B = 64 fp16 elems; per-core
//! span limit 256 MiB. fp16 everywhere → dataFormat_ "SEN169_FP16", wordLength 2,
//! stickSize_ 64.

// The SuperDSC struct fields mirror the DeepTools fixture JSON keys VERBATIM
// (trailing-underscore / camelCase, e.g. `coreFoldProp_`, `numWkSlicesPerDim_`),
// so the serde field name IS the JSON key. snake_case renaming would break the
// wire format — silence the lint for the whole module.
#![allow(non_snake_case)]

pub use crate::ir::bridge::tiled_op_sdsc_op::matmul_opspec_off;
// Re-exports: external crates reference these matmul-family functions directly through this
// module's path (`scratchy-forward-compiler-macro`'s codegen: `superdsc::assemble_matmul`;
// `scratchy-sdsc`'s emit.rs: `mono::assemble_matmul_split`) — keep those paths resolving after
// the matmul family's real home moved to `ir::bridge::tiled_op_sdsc_op::matmul`.
//
// `assemble_matmul_seeded` / `assemble_matmul_off` moved from the private `use` above to this
// `pub use` (2026-07-28): tests/element_torchspyre_parity.rs calls both through this module path,
// so a private import made that ENTIRE test target fail to compile with E0603 — it has not built
// since 57dfac42 (07-26), silently killing 6 tests. One of them,
// `per_core_start_derives_from_spyre_layout`, is the ONLY thing that pins mb-split per-core start
// bytes against torch-spyre, i.e. exactly the machinery under suspicion for the composite-m
// garble. Nothing caught it because CI never builds this crate with `--features superdsc`.
pub use crate::ir::bridge::tiled_op_sdsc_op::{
    assemble_matmul, assemble_matmul_off, assemble_matmul_seeded, assemble_matmul_split,
};
use ktir_core::attrkey::AttrKey;
use ktir_core::ir::Attr;
use ktir_core::opkind::OpKind;
/// ⭐ THE BAKED BUNDLE'S TYPES. This lowering's OUTPUT is a `bundle::BundleCode` — the value the
/// `#[forward]` macro puts in the binary and the runtime reads back.
pub use scratchy_spyre_bundle as bundle;
// The PRODUCER half's surface, re-exported so external callers (`scratchy-forward-compiler-macro`'s
// codegen: `superdsc::graph_wiring`, `superdsc::unroll_layers`) keep resolving through this module's
// path after the SubtileIR → KTIR construction moved to its own file.
pub use crate::lower_subtile_tape_to_ktir::{
    BundleWiring, NodeArgs, graph_wiring, lower_graph_to_ktir, lower_graph_to_superdsc,
    lower_subtile_tape_to_ktir,
};
// ⭐⭐⭐ THE REQUEST TYPE LIVES IN `ktir_superdsc::ktir_node` — `KtirNode` and the decode ladder rung
// `ActiveCap`. Not a device fact and not the caller's own plan: what a KTIR producer hands in.
//
// ⚠️ `ActiveCap` IS RE-EXPORTED, AND IT IS THE ONE NAME IN THIS MOVE THAT HAS TO BE. Every other
// caller was re-pointed at the crate; this one cannot be, because its call sites are TOKENS the
// `#[forward]` macro emits (`codegen.rs`, 9 sites) which expand inside `scratchy-models` and the other
// crates that run the spyre bake — and none of them depends on `ktir-superdsc`, only on this crate. So
// the generated path must resolve through here. `KtirNode` is NOT re-exported: its only callers are in
// this crate and they name the leaf directly.
pub use ktir_superdsc::ktir_node::ActiveCap;
use ktir_superdsc::superdsc_opspec::{Component, DataFormat};
use scratchy_subtile::subtile_ir::{RopeForm, SubOp, SubtileIR};
use std::collections::BTreeMap;

// Re-export the hardware constants from the typed core so the whole emitter
// shares ONE source of truth (the typed witnesses live in `superdsc_opspec`).
// (`DataFormat` itself is brought into scope by the main `use` block above.)
pub use ktir_superdsc::superdsc_opspec::ACTIVE_CORELETS;
/// fp16 data format alias (the default). `Fp32` is used only by the fp32-SFP-merge split-K path;
/// `SenInt8` only by the packed-int8 (SENINT8) quant weight path.
pub use ktir_superdsc::superdsc_opspec::{Df, Fp8, Fp16, Fp32, SenInt8};

// Per-tensor dtype (`wordLength` / `stickSize_` / `dataFormat_`) is now the arg's typed [`Df`]
// (`ArgView::df`), NOT a `_fp8`/`_fp32`/`_senint8` name substring. The old `word_length_for` /
// `stick_elems_for` / `dataformat_for` string-sniffers are DELETED — see `Df` in superdsc_opspec.

// ⭐ THE WORK DIVISION LIVES IN `ktir_superdsc::work` — the card constants, `core_split`,
// `CoreSplit`, `DeviceWidth`, `distribute_cores` and the matmul cost search.
// Re-exported so every in-file call site and every
// `crate::lower_subtile_tape_to_superdsc::{core_split, …}` path in the tree resolves unchanged.
pub use ktir_superdsc::work::{
    CORELETS_PER_CORE, CoreSplit, DeviceWidth, FP16_ELEMS_PER_STICK, MAX_SPAN_BYTES, MatmulSplit,
    STICK_BYTES, bump_sticks_to_splittable, core_split, distribute_cores, fp8_k_pad,
    matmul_cost_split, matmul_split_plan, row_footprint_bytes, row_stick_bytes, stick_count,
};

// ⭐ THE DXP-GROUP DESCRIPTOR CEILING LIVES IN THE LEAF CRATE — in `sdsc_abstract`, beside the
// emitter's window-chunk split that targets it — so the split decision and the bake-side
// oversized-group guard (in `ktir_groups_via_superdsc` below) cannot each grow their own
// constant. Re-exported here under the leaf's own name: a second divergent value would have to
// be a NEW name in a file that already resolves this one. See `DxGroupCeiling`'s own doc for
// the measured pedigree of 4204.
pub use ktir_superdsc::sdsc_abstract::DxGroupCeiling;

// ── EMIT-TIME CONSTANTS THAT USED TO BE ENVIRONMENT READS ───────────────────
//
// ⛔⛔⛔ THE EMITTER MUST NOT READ THE SHELL. `#[forward]` compiles
// `(config.json, math DSL)` into an artifact. An `env::var` in here makes it
// `(config.json, math DSL, whoever's shell ran cargo)` — two builds of identical
// source emit different bundles, and nothing downstream can be called a constant.
//
// ⛔ THE COST IS ON THE RECORD, in `spyre_load.rs`'s own comment: a bundle baked
// WITHOUT a K-split flag and served by a worker that read the flag staged blocks
// the bundle had no room for — every completion came back EMPTY, RC=0, no error,
// and it "cost four runs and one wrong conclusion". The WORKER was then fixed to
// ask the bundle instead of the environment. The EMITTER was not, so the same
// two-processes-agreeing-by-convention hazard survived one level up.
//
// ⭐ EACH VALUE BELOW IS WHAT THE UNSET VARIABLE PRODUCED. None of these is set
// by the canonical pod env or its build wrapper, so the unset case IS the
// production case and this is a pure constant-ification: the bundle fingerprints
// do not move. Changing one is now a source edit that recompiles, which is what
// makes it a constant rather than a configuration.
//
// ✅ `SCRATCHY_SUPERDSC_GROUP_SIZE` IS NOW HERE TOO — see [`GroupSize`]. It was held
// back "until someone settles it on a card" because two authorities looked like they
// disagreed on throughput; they did not. The "it tanks throughput" warning is about
// 2048, while 128-vs-512 is the same speed in three independent measurements. What
// the card DID settle is worse than a throughput question: the two values give
// DIFFERENT OUTPUT at width 8, so the partition can never be ambient.

// ⭐⭐⭐ THE WIRE LAYER LIVES IN `ktir_superdsc::wire` — `Dsc`, `SdscOp` and the whole
// `#[derive(Serialize)]` family, the three fp8 nested-fold generators, and the HBM segment
// constants. The extraction plan claimed these could only move WITH `emit_sdsc`; they could not,
// because every one is pure data with `pub` fields and the generators take extents plus a
// `StickLayout`. So the crate owns the SuperDSC TYPE while `emit_sdsc` is still on this side
// constructing it. Re-exported so every in-file and cross-crate path resolves unchanged.
pub use ktir_superdsc::wire::{
    AddrFold, AllocNode, ComputeAttrs, ComputeOp, Dsc, FoldFunc, FoldProp, LabeledDs, LayoutInfo,
    MemOrg, MemPresence, SEGMENT_OFFSETS, SEGMENT_SIZE, SdscFolds, SdscOp, build_coordinates,
    hbm_seg_off, segment_base,
};
// `ex_unit` was in the list above and is GONE from the crate, not moved: a stringly `&str -> &str`
// helper with no caller anywhere, a silent `_ => "sfp"` default, and an answer that CONTRADICTED the
// typed `OpFunc::ex_unit` on `Transpose`. The re-export is why a grep for callers found none while the
// name still resolved — it was reachable, just never called. `OpFunc::ex_unit` is the sole producer.

// ⛔⛔⛔ AND IT IS THE SAME 16 GiB THE ALLOCATOR CAPS A REGION AT — for two INDEPENDENT reasons, which
// is why an over-size segment is worse than a failed allocation.
//
//   * flex serves a segment's allocation from ONE region, capped at `MAX_REGION_BYTES` ⇒ it fails.
//   * this ADDRESSING scheme puts segment `s` at `s · SEGMENT_SIZE` and `hbm_seg_off` recovers
//     `(s, intra)` by dividing — which is exact ONLY while `intra < SEGMENT_SIZE`. A placement past
//     that decomposes into the NEXT segment: granite-3.1-8b-fp16's tied embedding starts at
//     16,945,651,712 in seg1, so `SEGMENT_OFFSETS[1] + off` lands beyond `SEGMENT_OFFSETS[2]` and the
//     lm_head weight would have been addressed inside the KV segment. Not a fault — wrong logits.
//
// So the `audit_layout_addresses` ceiling check is an ADDRESSING guard as much as an allocation one,
// and this assert is what keeps the number it uses tied to this scheme.
const _: () = assert!(bundle::MAX_SEGMENT_BYTES == SEGMENT_SIZE);

// ───────────────────────────────────────────────────────────────────────────
// GLOBAL bundle memory layout (task #55) — the fix for the multi-op address bug.
//
// The per-op `segment_base(arg_index)` above places each op's args in segments by
// their PER-OP-LOCAL position (arg 0→seg0, arg 1→seg1, …). That is correct for a
// SINGLE op but WRONG for the 697-op fused bundle: every op reuses seg0..6, so
// op-5's weight and op-300's activation both bake to seg1 and ALIAS. The fix is a
// GLOBAL layout the emitter owns: every distinct tensor (by SubtileIR id) gets ONE
// (segment, byte-offset) for the whole bundle, keyed by ROLE not arg position. A
// single fused program then addresses (segment, offset); the executor binds ≤7
// segment regions (one per role) — defeating the 7-tensor-segment HW cap by packing
// many tensors into one region at interior offsets (flex `defines.hpp` segment_id =
// top 3 bits of the operand DMVA; one region = one segment_id).
// ───────────────────────────────────────────────────────────────────────────

// ⭐⭐⭐ THE RESERVED TID SPACE LIVES IN `ktir_superdsc::reserved_tids` — every `*_TID` sentinel, the
// `TidRegion`/`RESERVED_REGIONS` table with both of its compile-time disjointness proofs,
// `scalarmul_scale_tid` and `kct_resident_tid`.
//
// ⭐ IT IS THE PRODUCER↔LOWERING ABI, not scratchy's plan: each id names a tensor the LOWERING
// invents or requires and the caller binds, so a third-party KTIR producer has to agree with these
// numbers to bind anything at all. Re-exported so every path in the tree resolves unchanged.
pub use ktir_superdsc::reserved_tids::{
    ATTN_CAUSAL_TID, ATTN_MASK_TID, ATTN_SCALE_TID, ATTN_ZERO_TID, FP8_INV448_TID, FP8_NEG448_TID,
    FP8_POS448_TID, IDENTITY_TID, KCT_RESIDENT_BASE, KV_BLOCK_INDEX_TID, KernelTableFamily,
    LAST_HIDDEN_TID, NEW_V_PROBE_TID, ONES_REDUCE_TID, OPROJ_HEADMAJOR_BASE, PAGED_WRITE_ROWS_TID,
    RESERVED_REGIONS, RESERVED_REGIONS_ARE_DISJOINT, RMS_HALF_TID, RMS_INVCOLS_TID,
    RMS_RSQRT_PROBE_TID, RMS_SEED_TID, RMS_VAR_PROBE_TID, ROPE_P_TID, Region, SCALARMUL_SCALE_BASE,
    SEL_HEADMAJOR_TID, SEL_KV_HEADMAJOR_TID, SELT_HEADMAJOR_TID, SENTINELS_ARE_INSIDE_THEIR_REGION,
    TidRegion, identity_class_tid, kct_resident_tid, oproj_headmajor_tid, rope_p_class_hds,
    rope_p_class_tid, scalarmul_scale_tid,
};

// ⭐⭐⭐ THE MEMORY PLAN LIVES IN `ktir_superdsc::placement` — `SegRole`, `TensorPlacement`,
// `RetileDescriptor`, `BundleLayout` and its whole impl, `SynthAlloc`, `align128`, `syn`.
//
// ⛔ IT IS A STRUCT, NOT A TRAIT, AND THE EXTRACTION PLAN WAS WRONG THAT IT SHOULD BE ONE. A
// `BundleLayout` is a DEVICE memory plan; the only scratchy-shaped names the whole region touched
// were `bundle::PlaceId` and `sdsc_abstract::StickLayout`, and both were already in that crate. What
// is scratchy's is the CONSTRUCTION — `compute_bundle_layout` (SubtileIR liveness),
// `audit_layout_addresses` (audits `bundle::Placement`) and `bake_layout` — all three of which
// stayed right here. That is the seam: a third-party producer builds the same struct from its own
// facts.
pub use ktir_superdsc::placement::{
    BundleLayout, FlitOffset, KvBank, RetileDescriptor, SegRole, SynthAlloc, TensorPlacement,
    WEIGHT_SPILL_SEGS, WeightTail, align128, syn, synth_footprint_bytes,
};
// ⭐⭐⭐ AND THE EMITTER ITSELF NOW LIVES IN `ktir_superdsc::emit` — `emit_sdsc`/`emit_sdsc_tiled`, the
// whole `assemble_*` family, `pw1`/`pw2`, `ArgBinding`/`EmittedOp`, `bmm_site` and the SFP constant
// table. What is left in THIS file is the half that reads a `SubtileIR`: `compute_bundle_layout`
// (liveness → a `BundleLayout`), `audit_layout_addresses`, `bake_layout`, the tape walk, the group
// classifier and the bake queue.
//
// ⚠️ A PRIVATE `use`, NOT A `pub use`. Every other caller in the tree was RE-POINTED at
// `ktir_superdsc::emit::…` rather than kept resolving through here — a re-export would have hidden
// which of them still believe the emitter is in this crate. (`ActiveCap` above is the one exception,
// and only because its call sites are tokens the `#[forward]` macro emits.)
use ktir_superdsc::emit::EmittedOp;
/// ⛔⛔⛔ THE ADDRESS AUDIT — A LAYOUT THAT COULD FAULT MAY NOT COMPILE.
///
/// Everything up to the SuperDSC emission runs in the `#[forward]` procmacro, so every placement,
/// every segment extent and therefore every DMA window this bundle will ever generate is a
/// COMPILE-TIME CONSTANT. There is no reason for the card to be the thing that discovers a bad
/// address: it discovers them as `0xa35e RAS::PCI::BusFence`, which arrives with no host stack, no
/// statement of which transfer caused it, and a bus that needs resetting.
///
/// I had been asserting these at CB-build time, on the card, against numbers the bake computed —
/// checking at runtime a fact that was constant. This is the same audit, moved to where the
/// constants are, where the failure is a `cargo build` error naming the tensor.
///
/// Each check is a fault mechanism, not a tidiness rule:
///
///  * **Flit alignment.** A device address is written in FLITS (`>> 7`). An offset that is not a
///    multiple of 128 truncates DOWNWARD, so the transfer addresses a different location than its
///    length field describes. IBM's own validator for this is commented out in `qg.h`.
///  * **Inside its segment.** A placement running past `segment_bytes[seg]` addresses memory the
///    segment does not own — I1's inner half, which the device checks only on one path.
///  * **No overlap** is not checked here: synthetics are disjoint by construction
///    (`SynthAlloc::take`), and colored activations share slots by design.
///  * **Non-empty.** A zero-length field is read by the device as `1 << 27` flits = 16 GiB, in both
///    `handleHostDMA` and `handleXLATentry`. Zero does not mean nothing.
///  * **Allocatable.** A segment is ONE `FlexAllocator` allocation, served from ONE region, so it
///    cannot exceed [`bundle::MAX_SEGMENT_BYTES`] — see that constant for the granite-3.1-8b-fp16
///    weight segment this catches.
fn audit_layout_addresses(
    places: &[bundle::Placement],
    segment_bytes: &[u64; 7],
    // Extents of the weight and KV segments' banks 1..N (empty ⇒ one bank). A banked placement is
    // bounded by ITS OWN bank, not by the segment total — see [`bundle::Placement::bank`].
    weight_bank_bytes: &[u64],
    kv_bank_bytes: &[u64],
    fp: &str,
) {
    let mut fail: Vec<String> = Vec::new();
    let w_seg = SegRole::Weight.segment();
    let kv_seg = SegRole::Kv.segment();
    // The extent a placement is checked against: its bank's, which for bank 0 (everything in an
    // unbanked bundle) is the segment's own total.
    let extent = |seg: usize, bank: u32| -> Option<u64> {
        let extra = (bank as usize).checked_sub(1);
        match extra {
            None => segment_bytes.get(seg).copied(),
            Some(b) if seg == w_seg => weight_bank_bytes.get(b).copied(),
            Some(b) if seg == kv_seg => kv_bank_bytes.get(b).copied(),
            Some(_) => None,
        }
    };

    // ── ALLOCATABLE: each segment is one device region, and a region is capped ──
    //
    // ⛔ THIS WAS THE CARD'S JOB AND THE CARD IS BAD AT IT. `prepare` allocates a segment with
    // `DevAddr::alloc(segment_bytes[i])`, and flex serves that from a single region: over the cap it
    // returns an OOM whose numbers deny each other (`requested_bytes` well under `free_space_bytes`),
    // because the free bytes are in the regions the request cannot reach. Nothing in that message
    // names a segment, a tensor, or a model. All of it is decided here, by constants.
    // A BANK is a device region like any other, so it is bound by the same cap; checking the banks
    // here is what stops banking from trading one over-size allocation for another.
    for (what, banks) in [("weight", weight_bank_bytes), ("KV", kv_bank_bytes)] {
        for (b, &bytes) in banks.iter().enumerate() {
            if bytes > bundle::MAX_SEGMENT_BYTES {
                fail.push(format!(
                    "{what} bank {} packs {bytes} B, {} B past the {} B a single device region can \
                     hold",
                    b + 1,
                    bytes - bundle::MAX_SEGMENT_BYTES,
                    bundle::MAX_SEGMENT_BYTES,
                ));
            }
        }
    }
    for (seg, &bytes) in segment_bytes.iter().enumerate() {
        if bytes > bundle::MAX_SEGMENT_BYTES {
            let (biggest, share) = places
                .iter()
                .filter(|p| p.segment as usize == seg)
                .fold((0u64, 0u64), |(mx, sum), p| (mx.max(p.size), sum + p.size));
            fail.push(format!(
                "seg{seg} packs {bytes} B, which is {} B past the {} B a single device region — and \
                 therefore a single segment — can hold. A segment is ONE allocation; the other \
                 regions' free space cannot be reached from it. ({} placement(s) totalling {share} \
                 B, largest {biggest} B.) Shrink the segment: split it, or drop the device padding \
                 that grew it",
                bytes - bundle::MAX_SEGMENT_BYTES,
                bundle::MAX_SEGMENT_BYTES,
                places.iter().filter(|p| p.segment as usize == seg).count(),
            ));
        }
    }

    for p in places {
        let seg = p.segment as usize;
        if seg >= segment_bytes.len() {
            fail.push(format!("{}: segment {seg} does not exist", p.id));
            continue;
        }
        // A placement's offset is a `FlitOffset` — on the device's flit grid by the mint that
        // made it — so the alignment law needs no check here: the type states it once.
        if p.size == 0 {
            fail.push(format!(
                "{} has size 0 in seg{seg} — the device reads a zero length as 2^27 flits (16 GiB)",
                p.id
            ));
        }
        let Some(cap) = extent(seg, p.bank) else {
            fail.push(format!(
                "{} is in seg{seg} bank {}, which this bundle does not have ({} weight bank(s), \
                 {} KV bank(s))",
                p.id,
                p.bank,
                1 + weight_bank_bytes.len(),
                1 + kv_bank_bytes.len(),
            ));
            continue;
        };
        if p.offset.get() + p.size > cap {
            fail.push(format!(
                "{} spans [{}, {}) of seg{seg} bank {}, which is only {cap} B",
                p.id,
                p.offset.get(),
                p.offset.get() + p.size,
                p.bank,
            ));
        }
    }

    // ── overlap: not checked here ──
    //
    // Colored activations overlap ON PURPOSE (two tensors whose lifetimes are disjoint share a slot:
    // the slot-coloring pass's optimisation, a fact this function does not have). Synthetics cannot:
    // `SynthAlloc::take` is their one writer and hands out disjoint ranges by construction.

    if !fail.is_empty() {
        let shown = fail.len().min(12);
        panic!(
            "\n⛔ [superdsc-layout] bundle {fp}: {} ADDRESS DEFECT(S). Refusing to bake.\n\n{}\n{}\n             Every number here is a compile-time constant, so this cannot be left for the card to \
             find — it finds them as `0xa35e RAS::PCI::BusFence`, with no host stack and no \
             statement of which transfer was responsible.\n",
            fail.len(),
            fail[..shown]
                .iter()
                .map(|f| format!("  • {f}"))
                .collect::<Vec<_>>()
                .join("\n"),
            if fail.len() > shown {
                format!("  … and {} more\n", fail.len() - shown)
            } else {
                String::new()
            },
        );
    }
}

/// ⛔⛔⛔ ONE SESSION STAGES ONE LAYOUT — every ladder rung must place every host-staged ACTIVATION
/// exactly where the ceiling does, the gather's own index excepted.
///
/// A decode session's host binds each step at the CEILING bundle's placements, whichever rung body it
/// then launches, while that body's descriptors were emitted against its OWN layout. A tensor the two
/// place apart is read by the body from bytes the host never wrote there — a clean bake, no fault, a
/// wrong constant. The one tensor allowed to differ is [`KV_BLOCK_INDEX_TID`]: only a gathering body
/// places it, only a gathering step stages it, and [`compute_bundle_layout`] places it LAST so it moves
/// nothing else. The macro calls this on every rung it bakes, so a disagreement is a build failure.
pub fn ladder_stages_one_layout(ceiling: &BundleLayout, rung: &BundleLayout) -> Result<(), String> {
    let staged = |l: &BundleLayout| -> Vec<(u32, usize, u64, u64)> {
        l.placements
            .values()
            .filter(|p| matches!(p.role, SegRole::Activation) && p.tid != KV_BLOCK_INDEX_TID)
            .map(|p| (p.tid, p.segment, p.offset.get(), p.size))
            .collect()
    };
    let (c, r) = (staged(ceiling), staged(rung));
    if c == r {
        return Ok(());
    }
    let first = c
        .iter()
        .zip(&r)
        .find(|(a, b)| a != b)
        .map(|(a, b)| {
            format!("first difference (tid, seg, offset, size): ceiling {a:?} vs rung {b:?}")
        })
        .unwrap_or_else(|| format!("{} vs {} staged activation(s)", c.len(), r.len()));
    Err(format!(
        "a ladder rung places a host-staged activation apart from its ceiling — the host stages the \
         ceiling's placements, so the rung would read bytes nobody wrote: {first}"
    ))
}

/// ⭐⭐⭐ ONE MODEL PACKS ONE RESIDENT WEIGHT SEGMENT — this bundle's packed size for it, as the
/// runtime's own alias guard reads it: bank 0's bytes ([`BundleLayout::segment_bytes`] at the
/// weight segment) plus the extra banks ([`BundleLayout::weight_bank_bytes`]).
///
/// The sessions a model serves share the weight segment OUTRIGHT (`Executor::alias_seg_from`
/// points a borrowing session's descriptor at the owner's region), and that guard refuses on a
/// packed-size mismatch BEFORE it ever compares a placement — so a bundle that reserves bytes a
/// sibling does not is a card-load refusal waiting to happen, whatever the bake thought it was
/// doing. This is the record the expansion's parity ledger ([`weight_segment_parity`]) holds one
/// of per baked bundle; factored so the macro never spells a segment index. The SHIPPED side's
/// twin — `BundleLayout::weight_seg_record` in `scratchy-spyre-bundle` — reads the same numbers
/// off the artifact the runtime loads, and the model-side test compares that one.
pub fn weight_seg_record(layout: &BundleLayout) -> (u64, Vec<u64>) {
    (
        layout.segment_bytes[SegRole::Weight.segment()],
        layout.weight_bank_bytes.clone(),
    )
}

/// ⛔⛔⛔ THE WEIGHT-SEGMENT PARITY LEDGER'S LAW — every bundle one model bakes must report the
/// SAME [`weight_seg_record`], or the build refuses naming both bundles.
///
/// The expansion records one entry per superdsc bundle it lowers — the decode ceiling, every
/// ladder rung, every batch rung, every prefill width — and calls this once, after the last
/// bake. The first entry is the reference; any later entry that disagrees is a BUILD error,
/// never a card failure: the runtime's alias guard compares exactly these numbers when a
/// session takes another's resident weights, so a skew here is a load-time refusal there.
/// This ledger is the guard that keeps the NEXT skew a build error instead of a card
/// failure.
///
/// An empty ledger is `Ok` — a bake that recorded nothing (KTIR-only, no superdsc section)
/// has no bundles to disagree.
pub fn weight_segment_parity(ledger: &[(String, u64, Vec<u64>)]) -> Result<(), String> {
    let Some((first_base, first_bank0, first_banks)) = ledger.first() else {
        return Ok(());
    };
    for (base, bank0, banks) in ledger.iter().skip(1) {
        if bank0 != first_bank0 || banks != first_banks {
            return Err(format!(
                "two bundles of one model pack different resident weight segments — every bundle \
                 shares ONE weight segment (the sessions alias it outright, and the alias guard \
                 refuses on these very numbers at card load): {first_base} packs bank0 {first_bank0} \
                 B + {} bank(s) {:?}, {base} packs bank0 {bank0} B + {} bank(s) {:?}",
                first_banks.len(),
                first_banks,
                banks.len(),
                banks,
            ));
        }
    }
    Ok(())
}

/// ⭐ THE SCALAR REGISTRY, factored out of [`compute_bundle_layout`] so a pass that needs only
/// the registry can build it WITHOUT a placement: the distinct config-derived on-device scalar
/// VALUES, content-dedup'd by BITS, in node-walk order. Index `i` ↔ reserved const TID
/// `scalarmul_scale_tid(i)` — the registry IS the address law, which is why the bake and the
/// wiring must both compute it from THIS function and never from two walks that can drift.
///
/// ⛔ A PURE FUNCTION OF `ir.nodes`, AND ONLY THAT. [`graph_wiring`] builds a registry-only
/// [`BundleLayout`] from this because the placement pass [`compute_bundle_layout`] would be a
/// THROWAWAY there (the shipped layout is the re-rolled bake's), and it is the CARD's budget
/// pass: it refuses a weight segment past one 16 GiB region with no layer classes to bank on.
/// MEASURED on the old ladder: the 26b MoE under the fp8 preset wired fine through the banked
/// re-rolled bake and then panicked in the wiring on a layout nobody reads. Any fact this
/// needs must stay a pure walk — a placement-derived input would rebuild that refusal one
/// field at a time.
pub(crate) fn scalar_registry<F: RopeForm>(ir: &SubtileIR<F>) -> Vec<f32> {
    let weight_scale_folds = crate::lower_subtile_tape_to_ktir::weight_scale_folds(ir);
    // ⭐ EXCEPT THE WEIGHT-FOLDED ONES: a multiplier that commutes into its matmul's weight
    //    never becomes a device op, so its scale never enters this registry either — the
    //    worker applies it to the staged weight bytes instead. The skip is by NODE, not by
    //    value: the same VALUE pushed by an `AttnDecode` or `RmsNorm` below still lands (the
    //    registry is content-dedup'd, and its consumers look values up BY BITS), so a shared
    //    value keeps its slot and the registry stays the one list both the bake and the bind
    //    read.
    let folded_node = |id: scratchy_subtile::subtile_ir::SubtileId| {
        weight_scale_folds
            .iter()
            .any(|(fold_id, _, _)| *fold_id == id)
    };
    let mut scalarmul_scales: Vec<f32> = Vec::new();
    let push_scale = |scale: f32, scalarmul_scales: &mut Vec<f32>| {
        if !scalarmul_scales
            .iter()
            .any(|s| s.to_bits() == scale.to_bits())
        {
            scalarmul_scales.push(scale);
        }
    };
    // ⛔ NOTHING IS SEEDED HERE. This registry holds exactly the model's own multipliers, in exactly
    // the order the node walk below registers them — the same contents and the same indices
    // `subtile→superdsc` produces, because the index IS the device tid
    // (`SCALARMUL_SCALE_BASE - i`). Two algebraic identities (`0.0`, `1.0`) were once pushed FIRST
    // for the KTIR construction's `linalg.*` `outs` seeds, which shifted every model scale by two
    // slots and so changed the address every constant reaches the card at. Those seeds are
    // immediates in the KTIR now and never reach a descriptor,
    // because the ported bodies fold the accumulator seed into the contraction exactly as
    // `subtile→superdsc` does.
    for node in &ir.nodes {
        // EVERY config-derived on-device scalar flows through this ONE registry → a `[1,1]` worker-bound
        // const: the muP ScalarMul multipliers (embedding/residual/logits) AND the attention softmax scale
        // (`AttnDecode.scale` == config `attention_multiplier`, set by `attention_scale_for`). NO recompute
        // (the worker must never invent `1/sqrt(hd)` — that ignored the model's real attention_multiplier).
        match &node.op {
            SubOp::ScalarMul { scale } => {
                if !folded_node(node.id) {
                    push_scale(*scale, &mut scalarmul_scales);
                }
            }
            // ⭐ THE PAGE WALK'S CONSTANTS (spyre-inference's `page_attn_head_major_decode` /
            // `_prefill`, `kernels/page_attn_head_major_*.py`) — the three values their program
            // states as splats, each a `[1,1]` const the card fills a buffer from or sprays as a
            // scalar: the score multiplier (`scores * scale`), the online softmax's seed and `relu`
            // floor `0.0` (the running sum and output start at it, and `-relu(scores_max -
            // tile_max)` floors at it), and its max seed `-inf`. A weight-folded attention runs at `SCALE = 1.0` (its √scale rides
            // W_q/W_k) and still states the multiply, so its 1.0 is the value it reads.
            SubOp::AttnDecode { attention, .. } => {
                // The model's scale at the site the fold decided: 1.0 when the node's √scale
                // rides W_q/W_k, the model's own multiplier otherwise.
                let multiplier = if folded_node(node.id) {
                    scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights.scale(*attention)
                } else {
                    scratchy_subtile::subtile_ir::AttnScaleSite::InKernel.scale(*attention)
                };
                for v in [multiplier, 0.0, f32::NEG_INFINITY] {
                    push_scale(v, &mut scalarmul_scales);
                }
            }
            // RMSNorm epsilon (config `rms_norm_eps`) flows through the SAME registry — a `[1,1]`
            // worker-bound const the rmsnorm adds to the mean-of-squares (config value, not dropped).
            // ⛔ THE EPSILON ONLY — the mean-of-squares divisor is NOT a registry scale. `1/cols` is
            // bound at the reserved `RMS_INVCOLS_TID` as a `[1, stick]` row with its own placement,
            // which is where `subtile→superdsc` reads it from; pushing it here as well added one
            // registry slot per rmsnorm node, shifting the tid of every constant registered after it.
            //
            // ⭐ THE (1+w) CONVENTION'S OFFSET RIDES THE SAME LAW: a OnePlusScale norm's gain row
            // needs 1.0 as a bound `[1,1]` const (the door's `rmga_` add reads it exactly like the
            // epsilon), so the census collects `GainConvention::offset()` — 1.0, the convention's
            // own constant, never a second spelling. Pushed ONLY when a real node states the
            // convention, so models without OnePlusScale norms keep the byte-identical registry
            // (the NOTHING-IS-SEEDED law above is a content-dedup'd push of a value a node needs,
            // not a seed: a Scale-only model pushes no 1.0 here at all).
            SubOp::RmsNorm { eps, gain } => {
                push_scale(*eps, &mut scalarmul_scales);
                if matches!(
                    gain,
                    scratchy_subtile::subtile_ir::GainConvention::OnePlusScale
                ) {
                    push_scale(gain.offset(), &mut scalarmul_scales);
                }
            }
            // The gemma-4 vocabulary registers through the SAME registry, each a `[1,1]`
            // worker-bound const its door reads by `scale_slot` exactly like the arms above:
            // RmsNormUnit's epsilon, TanhSoftCap's cap.
            SubOp::RmsNormUnit { eps } => push_scale(*eps, &mut scalarmul_scales),
            SubOp::TanhSoftCap { cap } => push_scale(*cap, &mut scalarmul_scales),
            _ => {}
        }
    }
    scalarmul_scales
}

/// ⭐⭐⭐ THE BUNDLE'S SCALAR REGISTRY — the graph's own multipliers ([`scalar_registry`]), then
/// every constant a program reads through the registry that the graph does not state
/// (`triton_ktir_superdsc::layout::registry_constants`), in node order, each once. A program
/// states constants of its own that no node's config names — the batched decode's
/// `finfo(f16).min` clamp, the float8 quantize's `±FMAX` saturation — and the door looks every one
/// up by value ("registry desync" otherwise).
///
/// EVERY PROGRAM, walking or straight-line: `registry_constants` is each program's own reading of
/// the values its lowering looks up (a per-`Program` body's by its node's config, a whole-function
/// body's off its program), so a program whose constants the graph already states adds nothing,
/// and one that states its own adds them here.
///
/// ONE derivation for the two lists that must agree index for index: the placement's
/// ([`compute_bundle_layout`], which the door looks values up in) and the wiring's
/// ([`crate::lower_subtile_tape_to_ktir::graph_wiring`], which the worker binds). Appended, never
/// interleaved: a bundle whose programs read only graph constants keeps every index it had.
///
/// ⛔ TAKEN AT THE FULL WALK, NOT AT A RUNG'S. One session stages one layout — its ceiling's
/// ([`ladder_stages_one_layout`]) — and every rung of its ladder reads it. A rung that walks fewer
/// blocks reads a subset of the full walk's constants (a one-trip program does not walk, and its
/// carried seeds are not read), so a registry taken at the rung was SHORTER: it moved every host
/// source placed after it, and the rung read the paged step 128 B away from where the host staged
/// it (llama-3.2-1b, `active_cap=128`). A constant a rung reads that the full walk does not is the
/// door's refusal, never a silent slot.
pub fn bundle_registry<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    // The routed blocks the fold took whole: each node is read through the walk's own lowering,
    // so a block's program states its constants here as the walk emits it.
    blocks: &crate::routed_block::RoutedBlocks,
    paged_rows: scratchy_triton_splice::PagedRows,
    // The graph's query extents, minted by the bake — threaded, never re-derived here:
    // a registry walk that minted its own pair from graph rows would agree with the
    // graph yet state the wrong per-request width the day a packed prefill arrives.
    query_rows: scratchy_triton_splice::GraphExtent,
) -> Result<Vec<f32>, SuperDscError> {
    use crate::lower_subtile_tape_to_ktir::{NodeLowering, WeightFolds, lower_walked_node};
    let mut registry = scalar_registry(ir);
    let rows_are_requests = paged_rows == scratchy_triton_splice::PagedRows::Batch;
    let folds = WeightFolds::of(ir);
    for node in &ir.nodes {
        let NodeLowering::Ops(ops) = lower_walked_node::<T, F>(
            node,
            ir,
            &folds,
            blocks,
            ActiveCap::FULL,
            rows_are_requests,
            query_rows,
        ) else {
            continue;
        };
        for k in ops.iter().filter_map(|e| e.ktir.as_ref()) {
            let values = triton_ktir_superdsc::layout::registry_constants(k)
                .map_err(|e| SuperDscError(format!("{}: {}", k.func.name, e.message)))?;
            for v in values {
                if !registry.iter().any(|x| x.to_bits() == v.to_bits()) {
                    registry.push(v);
                }
            }
        }
    }
    Ok(registry)
}

/// ⭐⭐ THE CENSUS'S STAGING TWIN — the golden's statement of the registry's own
/// binding fact, arm-for-arm with the census above. Every scalar the census routes
/// to the worker-bound `[1,1]` registry is bound as ONE IEEE fp16 per slot
/// (`SCALE_BYTES=2`), and the H2D codec's IEEE→SEN conversion re-normalizes an f16
/// subnormal EXACTLY into a DLF16 normal — so the VALUE the card applies is `f16(v)`,
/// never `v` itself. The spliced programs state the same scalars as f16-typed
/// constexpr multiplies (`qk * SCALE`, `ms + EPS`, `x * SCALE`), and LegalizeTypes
/// collapses those splats onto the f16 grid, so the EMULATOR applies `f16(v)` too —
/// staging the golden puts the reference on the card's side of both bindings at once.
/// The staging is a real precision fact, not a modelling convenience: at gemma-4's
/// `eps=1e-6`, `f16(1e-6) = 17·2⁻²⁴` is an IEEE SUBNORMAL (6% relative steps), and
/// the +1.33% it costs the reciprocal is the card's own loss from binding a
/// subnormal scalar through an f16 slot (a registry slot written in SEN bits
/// directly would keep it ≤0.1%). On real weights the mean-of-squares is O(1) —
/// four orders above eps — and the staging never surfaces (measured on the card
/// dump: meps − mean = 0.0 exactly at O(1) means).
///
/// ARM-FOR-ARM WITH THE CENSUS, and that is the law: a variant the census
/// registers is staged here; a variant it does not is left exact. Two omissions
/// are the census's own: the OnePlusScale offset is 1.0 (f16-exact — staging it is
/// the identity), and the page walk's softmax constants `0.0` and `-inf` are
/// f16-exact too, so its arm stages only the score multiplier — the card's walk
/// multiplies the score tile by `f16(s)` once, exactly as the emulator's program
/// (`qk · SCALE` on the f16 dot) does. The SPLIT norm pair
/// (`RmsNormReduce`/`RmsNormApply`) is absent for the same reason it is absent
/// from the census: it is host-routed on spyre (the GPU target's `decompose_rmsnorm` is the
/// only producer), and a host-routed eps never becomes a device scalar — staging
/// it would mis-model host-exact glue.
///
/// ⛔ THE CALLER'S WALK MUST HAVE SKIPPED THE WEIGHT-FOLDED NODES (as
/// `eval_golden_buffers` does): a folded multiplier reaches the card inside the
/// staged weight bytes as `f16(ws·s)`, and staging its node on top would apply the
/// f16 image twice.
///
/// Returns whether anything was staged — `false` leaves the caller free to use the
/// original node.
fn stage_registry_scalars<F: RopeForm>(op: &mut SubOp<F>) -> bool {
    let stage = |v: &mut f32| *v = half::f16::from_f32(*v).to_f32();
    match op {
        SubOp::ScalarMul { scale } => {
            stage(scale);
            true
        }
        // AttnDecode carries no scale of its own (the model's facts hold it, and the program
        // states it as its SCALE constexpr) — there is no field here to stage.
        SubOp::RmsNorm { eps, .. } => {
            stage(eps);
            true
        }
        SubOp::RmsNormUnit { eps } => {
            stage(eps);
            true
        }
        SubOp::TanhSoftCap { cap } => {
            stage(cap);
            true
        }
        _ => false,
    }
}

/// Build the GLOBAL [`BundleLayout`] for one fused SuperDSC bundle (task #55).
///
/// Classification by liveness over `ir.nodes` (already a valid eval order):
/// - a SOURCE tensor (`id < num_sources`) in `weight_ids` → [`SegRole::Weight`]
///   (seg1, packed contiguously, resident — all weights are simultaneously live so
///   no reuse, just dense packing);
/// - a SOURCE not in `weight_ids` → [`SegRole::Activation`] (seg0, per-step input);
/// - `ir.result` → [`SegRole::Logits`] (seg4);
/// - every other tensor (produced by some op AND consumed) → [`SegRole::Intermediate`]
///   (seg3), assigned by a lifetime-aware linear scan that REUSES the byte range of an
///   intermediate whose `last_use` precedes the new tensor's `first_def`.
///
/// All sizes are f16 bytes (`rows*cols*2`), 128 B aligned. A build-time disjointness
/// guard ([`bundle_layout_aliases`]) asserts no two SIMULTANEOUSLY-LIVE tensors in a
/// segment overlap — a silent on-card aliasing write is a `cargo build` Err.
/// THE KV POOLS — every attention's K and V cache tensors, each once, in layer order: what a card
/// bake places in the KV segment ([`compute_bundle_layout`]) and an emulator bake leaves to the
/// emulator, which holds them as the KTIR's own buffers.
/// ⭐ THE EMITTER'S ROW PAD — `mq` rows padded up to whole fp16 sticks. THE one
/// home of the pad every row-count statement takes: the emitter's own placement
/// of the attention zero tensor (`compute_bundle_layout`, `mq_pad` off the
/// widest `AttnDecode`), and the worker's launch (`spyre_forward`'s
/// stick-padded row count for the constants' tables, `spyre_load`'s load-time
/// tape check). The stick is [`Fp16`]'s own — a row count that is not whole
/// fp16 sticks is not a shape this ladder places, and the launch's whole-stick
/// refusal on `hidden` checks the same fact.
pub fn mq_pad(mq: usize) -> usize {
    mq.div_ceil(Fp16::ELEMS_PER_STICK as usize) * Fp16::ELEMS_PER_STICK as usize
}

pub fn kv_pool_tids<F: RopeForm>(ir: &SubtileIR<F>) -> Vec<u32> {
    let mut pools: Vec<u32> = Vec::new();
    for n in &ir.nodes {
        if let SubOp::AttnDecode { layout: kv, .. } = &n.op {
            for t in [kv.cache_tensor(), kv.v_cache_tensor()] {
                let tid = t.index() as u32;
                if !pools.contains(&tid) {
                    pools.push(tid);
                }
            }
        }
    }
    pools
}

/// ⭐ EVERY KV POOL, AS THE TAPE STATES IT — each pool [`kv_pool_tids`] names, in the same order, at
/// its columns and the format its writer fills it at ([`scratchy_triton_splice::kv_pool_formats`]).
pub fn kv_pools<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<Vec<crate::wiring::KvPool>, SuperDscError> {
    Ok(scratchy_triton_splice::kv_pool_formats(ir)
        .map_err(SuperDscError)?
        .into_iter()
        .map(|(tid, format)| crate::wiring::KvPool {
            tid,
            cols: ir.tensors[tid as usize].cols.len(),
            format,
        })
        .collect())
}

/// The rope-P and identity table classes a bundle stages, one per distinct head dim, widest first:
/// `rope` (the ropes that read a P table) and `attn` (every attention's head dim). The layout
/// places them and the wiring bakes them from this one value.
pub(crate) struct KernelTableClasses {
    pub(crate) rope: Vec<u32>,
    pub(crate) attn: Vec<u32>,
}

impl KernelTableClasses {
    pub(crate) fn of<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        Self {
            rope: ktir_superdsc::reserved_tids::rope_p_table_class_hds(
                ir.nodes
                    .iter()
                    .filter_map(|n| n.op.rope_head_dim().map(|d| d.get())),
            ),
            attn: ktir_superdsc::reserved_tids::rope_p_class_hds(ir.nodes.iter().filter_map(|n| {
                match &n.op {
                    SubOp::AttnDecode {
                        mask, attention, ..
                    } => Some(attention.class(mask.class()).head_dim().get()),
                    _ => None,
                }
            })),
        }
    }
}

pub fn compute_bundle_layout<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    // The routed blocks the fold took whole: their minted buffers are load constants, resident
    // like the graph's own ([`crate::lower_subtile_tape_to_ktir::load_consts_of_ir`]).
    blocks: &crate::routed_block::RoutedBlocks,
    weight_ids: &std::collections::HashSet<u32>,
    // ⭐ THE LAYER STRUCTURE, so the weight segment can be split into BANKS at a LAYER boundary —
    // see [`bank_weight_segment`]. ONE MAP PER ATTENTION CLASS (a hybrid model's classes have
    // different layer counts, and banking needs the class boundaries), from
    // [`per_layer_external_tids`], a pre-pass over the re-rolled tape; EMPTY for an unrolled
    // bundle, which has no layer boundary and therefore cannot bank. A uniform model is one class,
    // so a one-element slice is exactly the pre-class single map.
    // ⭐ WHAT THE ROWS ARE — one sequence's, or a decode batch's: the paged step's sources differ.
    paged_rows: scratchy_triton_splice::PagedRows,
    per_layer_ext: &[std::collections::BTreeMap<u32, Vec<u32>>],
    // ⭐ A ROLLED BODY'S PER-LAYER TWINS ([`per_layer_output_twins`]), each placed at its
    // representative's bytes; EMPTY for an unrolled bundle.
    twins: &std::collections::BTreeMap<u32, u32>,
    // The graph's query extents, minted by the bake — threaded to the registry walk below,
    // never re-derived from graph rows (see [`bundle_registry`]'s own parameter note).
    query_rows: scratchy_triton_splice::GraphExtent,
) -> Result<BundleLayout, SuperDscError> {
    // ⭐ THE GRAPH'S OWN TIDS SIT BELOW THE RESERVED HALF — the one place real tensors are placed
    // beside the reserved regions, so the partition `reserved_tids::RESERVED_ID_HALF` states is
    // proven here for the graph being baked.
    if !ktir_superdsc::reserved_tids::real_tids_fit(ir.tensors.len()) {
        return Err(SuperDscError(format!(
            "the graph states {} tensors — its ids reach the reserved half of the tid space \
             (RESERVED_ID_HALF = {}), where every reserved region lives",
            ir.tensors.len(),
            ktir_superdsc::reserved_tids::RESERVED_ID_HALF
        )));
    }
    // fp8 W8A8 weights (SEN143_FP8: 1-byte / 128-elem stick) are the graph's fp8 payloads
    // (`SubtileIR::fp8_weight_payloads`). Their device footprint is HALF the fp16 weight — this is
    // the unfakeable 1-byte-read proxy: it is what shrinks `seg_bytes[1]` (the weight segment). A
    // dequant-to-f16 transient would NOT shrink it.
    let fp8_weight_tids: std::collections::HashSet<u32> = ir
        .fp8_weight_payloads()
        .into_iter()
        .map(|t| t.index() as u32)
        .collect();
    // ⭐ THE PER-TENSOR DEVICE FORMAT, FROM THE KERNEL SIGNATURES — a tensor whose
    // consumer is a spliced kernel is sized at the format that kernel's signature
    // states for it ([`scratchy_triton_splice::operand_dfs`], the registry's own
    // operand order), never at a per-op width census: a `[1, 64]` f32 table or an
    // i32 idx stick states its own element width in the kernel that reads it, and
    // a placement sized at the fp16 default would under-reserve by half and the
    // footprint guard would refuse the CORRECT descriptor (the `[1,64]` f32
    // island reads 256 B against a 128 B fp16 placement). A kind that is not a
    // `lower_one` kernel states no formats here (`None`), leaving its tensors to
    // the fp8/fp16 rules below — the fp8 weight set keeps its own structural law
    // (it also feeds the k-pad rows), and the two agree wherever they overlap.
    // ⛔ AND A SEAT THAT REFUSES CONTRIBUTES NO WIDTHS — the refusal is the
    // LOWERING's to raise: `lower_one_node` compiles this same seat and fails
    // loudly there on every real bake, while THIS walk never compiles nodes, so
    // a graph whose scope leaves a seat unlowered (measured: the door fixtures'
    // K-side `rope_append`, whose hand-declared cos source is the whole q-width
    // table — a shape #720's windowing law refuses and no production tape
    // carries; granite's full graph passes this census strictly) must not fail
    // the LAYOUT for a program it never mints. The refusing node's tensors keep
    // the fp8/fp16 rules below — exactly the widths the pre-census layout gave
    // them, and a node with no program states no kernel formats to honor.
    let kernel_dfs: std::collections::BTreeMap<u32, Df> = {
        let mut m: std::collections::BTreeMap<u32, Df> = Default::default();
        for n in &ir.nodes {
            let Some(dfs) = scratchy_triton_splice::operand_dfs(n, ir).ok().flatten() else {
                continue;
            };
            for &(tid, df) in &dfs {
                if df != Df::Fp16 {
                    m.insert(tid, df);
                }
            }
        }
        m
    };
    // ⭐ THE KV POOLS AT THEIR FORMAT — the tape's own statement
    // ([`scratchy_triton_splice::kv_pool_formats`]), the one every paged kernel's pool pointers are
    // stated from: the pools keep fp16's geometry and take the format's bytes.
    let kv_pools = scratchy_triton_splice::kv_pool_formats(ir).map_err(SuperDscError)?;
    // ⭐⭐⭐ THE SEAT'S GATE TABLE (the quadruple's fourth word, the `SubOp::Sample` node's
    // `inputs[4]`) IS RESERVED AT THE CONVERT'S OWN DEVICE WIDTH — the β ruling
    // (front-b-noise, auditor 2026-10-27). The gate's chain crosses the i32→f32 convert
    // (`sgate.to(tl.float32)`, every sampler's own spelling), and the convert door's β
    // admission sweeps [`DeviceWidth::for_convert`] — 64 elements — over BOTH its operands:
    // the minted `[rows, 1]` result (reserved by the whole-function mint's own `dev_dims`
    // arm, the matmul precedent) AND this table, so the placement must hold the sweep or
    // `resolve_seg_base` refuses the op for addressing past its tensor. TOLERANT like the
    // kernel-dfs census above: a graph with no `Sample` node reserves nothing wide, and a
    // graph the seat derivation would refuse (two mints) keeps these rules — the refusal is
    // the lowering's to raise, never the layout's. The OTHER three seed tables and `invt`
    // keep the one-stick `[rows, 1]` reservation: their chains cross no convert, and the
    // Col operand mode reads the stick head alone.
    let gate_tid: Option<u32> = {
        let mut samples = ir
            .nodes
            .iter()
            .filter(|n| matches!(n.op, SubOp::Sample { .. }));
        match (samples.next(), samples.next()) {
            (Some(n), None) if n.inputs.len() == scratchy_subtile::subtile_ir::SAMPLE_ARITY => {
                Some(n.inputs[4].tensor.index() as u32)
            }
            _ => None,
        }
    };
    // ⭐ A BANK ALLOCATED AS ROWS OF KERNEL BLOCKS RESERVES ITS TRUE ROW BYTES — its rows sit one
    // after another and are never core-split ([`row_stick_bytes`]' flat-buffer law, the KV page's),
    // so the streamed-width occupancy pad of [`row_footprint_bytes`] would only make the buffer a
    // count of elements no whole number of its blocks fills. The rows are the STAGED ones
    // ([`scratchy_triton_splice::BankRows`]): the blocks its kernel binds, every expert's.
    let banks = blocks.banks(ir).map_err(SuperDscError)?;
    let nbytes = |tid: u32| -> u64 {
        let s = ir.tensors[tid as usize];
        // Reserve the DEVICE footprint: a stick-last tensor pads its innermost stick dim up to a whole
        // stick on-device — fp16 is a 64-elem / 2-byte stick, fp8 is a 128-elem / 1-byte stick (HALF the
        // bytes). Width is DERIVED from the operand's `Df` (rung 1), never hardcoded. (granite lm_head
        // vocab 49159 → 49216 padding stays in-bounds for the on-card write / weight staging.)
        let df = if let Some(wide) = kernel_dfs.get(&tid) {
            *wide
        } else if fp8_weight_tids.contains(&tid) {
            Df::Fp8
        } else if let Some(&(_, format)) = kv_pools.iter().find(|(p, _)| *p == tid) {
            format.df()
        } else {
            Df::Fp16
        };
        // ⭐ THE fp8 K-PAD (`work::fp8_k_pad`), PRODUCER-KEYED by the same set above (an arity-3
        // MatmulTile's `inputs[1]`, never a width census): a dense fp8 weight whose logical k is
        // not a whole 128-elem stick (gemma-4-26b's dense GeGLU DOWN: k=2112 = 16.5 sticks) must
        // reserve `fp8_k_pad(k)` ROWS — the packed retile and the worker's staged rebuild both
        // widen to k_pad (the whole-stick law the activation quantize's own tail takes), so a
        // raw-`rows` placement is smaller than the bytes the matmul addresses and the footprint
        // guard refuses the op (26b decode t35: access 6,127,616 B vs placement 5,947,392 B —
        // the pad stick would alias whatever is placed next). Over-reserved is safe (the retile's
        // staging guard reads the WORKER's bytes); under-reserved aliases. Inert at every
        // 128-aligned k (granite, g8b, g12b — byte-identical placement).
        let rows = if fp8_weight_tids.contains(&tid) {
            fp8_k_pad(s.rows.len()).max(s.rows.len())
        } else {
            s.rows.len()
        };
        // ⭐ THE GATE TABLE'S OWN RESERVATION — the convert's device sweep in THIS table's own
        // element width (NOT `row_footprint_bytes`: its fp16 pad bumps a one-stick sweep to
        // 8-splittable, 2048 B/row, for no device reason — `for_convert`'s own doc). The gate
        // lands at row r's stick HEAD, the same byte the one-stick law ever stated; the widened
        // words are the sweep's own padding.
        if Some(tid) == gate_tid {
            return rows as u64
                * DeviceWidth::for_convert(s.cols.len()).get() as u64
                * df.word_length() as u64;
        }
        if let Some(bank) = banks.get(&tid) {
            let (rows, cols) = bank.staged_shape();
            return rows * row_stick_bytes(cols.get(), df);
        }
        rows as u64 * row_footprint_bytes(s.cols.len(), df)
    };
    // ── Liveness: first def (output of node i) and last use (input of node j). A
    //    source has no def (def = 0, live from the start); the result has no use
    //    (use = nodes.len(), live to the end). ──
    // ⭐ THE SCALARMUL WEIGHT FOLDS COME FIRST — every liveness and placement fact below must
    //    already know them. A folded ScalarMul emits NO op, so its output tensor is written by
    //    nobody and every reader of it is re-pointed at the PRODUCER's bytes (the placement
    //    alias in the intermediate scan). Computing the folds before liveness is what lets the
    //    producer's bytes stay live for the folded node's readers instead of being reclaimed
    //    under them.
    //
    // ⛔ TWO LISTS, BECAUSE THE TWO FOLD KINDS DIFFER IN WHAT HAPPENS TO THE NODE. The union
    // (`weight_scale_folds`) is everything the worker applies to staged bytes at load — the
    // ScalarMul folds AND the attention-scale folds — and it is what the census skips and the
    // layout carries. The ScalarMul folds ALONE leave the tape: their node is host-routed and
    // their output placement aliases the producer's bytes, which is why the liveness extension
    // and the placement alias below key on `scalarmul_folds` (through `read_through`) and never
    // on the union — an attention fold's node STAYS (at scale 1.0), its output is a real
    // intermediate, and aliasing it to the query's bytes would hand every attention consumer the
    // query buffer.
    let weight_scale_folds = crate::lower_subtile_tape_to_ktir::weight_scale_folds(ir);
    let scalarmul_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    // The nodes that leave the tape as their operand's bytes: the folded ScalarMuls and every
    // reshape that changes no extent, one list for the liveness extension, the scan's skip and
    // the placement alias below.
    let read_through = crate::lower_subtile_tape_to_ktir::read_through_nodes(ir, &scalarmul_folds);
    let n_nodes = ir.nodes.len();
    let mut first_def: std::collections::BTreeMap<u32, usize> = Default::default();
    let mut last_use: std::collections::BTreeMap<u32, usize> = Default::default();
    for (i, node) in ir.nodes.iter().enumerate() {
        let o = node.output.tensor.index() as u32;
        first_def.entry(o).or_insert(i);
        for inp in &node.inputs {
            last_use.insert(inp.tensor.index() as u32, i);
        }
    }
    // ⛔ A FOLDED SCALARMUL'S READERS READ THE PRODUCER'S BYTES. The layout aliases the folded
    //    node's output placement to its producer's (in the intermediate scan below), so the
    //    producer's byte range must stay un-reused for as long as the FOLD'S OUTPUT is live —
    //    the scan would otherwise reclaim those bytes the moment the (now op-less) ScalarMul
    //    "consumes" the product, and the alias would surface as silent corruption: the fold's
    //    readers would read a later intermediate that the scan moved into the reclaimed range.
    //    Last node first, so a run of them carries its last output's readers back to the bytes
    //    the run began on.
    for fold_id in read_through.iter().rev() {
        let node = &ir.nodes[fold_id.index()];
        let producer_out = node.inputs[0].tensor.index() as u32;
        let fold_out = node.output.tensor.index() as u32;
        if let Some(&exp) = last_use.get(&fold_out)
            && exp > *last_use.get(&producer_out).unwrap_or(&0)
        {
            last_use.insert(producer_out, exp);
        }
    }

    let mut placements: std::collections::BTreeMap<u32, TensorPlacement> = Default::default();
    let mut seg_bytes = [0u64; 7];
    // Set by the paged-KV placement below, from the SAME `PagedKvPool` that sized the placement, so the
    // stride the runtime shifts by and the stride the addresses were baked with are one value.
    let kv_request_stride_bytes: u64 = 0;

    // ── Pack WEIGHTS (seg1) + ACTIVATIONS (seg0) + LOGITS (seg4): all simultaneously
    //    live within their role (weights resident the whole program; the single
    //    logits row lives to the end), so dense contiguous packing by tensor id. ──
    // ⭐ A WEIGHT BEGINS ON AN ODD PAGE: every weight region begins on one (`weight_window`), and a
    // weight tensor begins a whole number of page pairs into its region
    // (`bundle::WEIGHT_TENSOR_ALIGN_BYTES`), so every weight tensor of every model begins on one.
    let pack = |tid: u32,
                role: SegRole,
                seg_bytes: &mut [u64; 7],
                place: &mut std::collections::BTreeMap<u32, TensorPlacement>| {
        let seg = role.segment();
        let off = match role {
            SegRole::Weight => seg_bytes[seg].next_multiple_of(bundle::WEIGHT_TENSOR_ALIGN_BYTES),
            _ => seg_bytes[seg],
        };
        let sz = nbytes(tid);
        place.insert(
            tid,
            TensorPlacement {
                tid,
                role,
                segment: seg,
                // Bank 0 — every placement is packed into one region here, and `bank_weight_segment`
                // is the ONE pass that ever moves a weight to another bank.
                bank: 0,
                offset: FlitOffset::mint(off),
                size: sz,
            },
        );
        seg_bytes[seg] = align128(off + sz);
    };

    // The AttnDecode K/V cache tensors are SOURCES, but they are the KV POOLS, placed in seg2
    // (SegRole::Kv) below (search "THE KV POOLS"). If the source loop ALSO packs them into the
    // Activation segment, that Activation slot is never used — a DEAD HOLE that the per-step
    // whole-Activation-segment H2D re-ships every decode step (the O(cap) decode preamble cliff,
    // measured: 50 ms @cap=4096 vs 8 ms @cap=256). Skip them here; their only placement is seg2.
    let prefix_kv_tids: std::collections::HashSet<u32> = ir
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            SubOp::AttnDecode { layout: kv, .. } => Some([
                kv.cache_tensor().index() as u32,
                kv.v_cache_tensor().index() as u32,
            ]),
            _ => None,
        })
        .flatten()
        .collect();

    // Sources first (deterministic id order): weights → seg1, activations → seg3 (Activation role).
    for tid in 0..ir.num_sources {
        if prefix_kv_tids.contains(&tid) {
            continue; // re-placed into seg2 (Kv) below — no dead Activation slot / no per-step re-H2D
        }
        let role = if weight_ids.contains(&tid) {
            SegRole::Weight
        } else {
            SegRole::Activation
        };
        pack(tid, role, &mut seg_bytes, &mut placements);
    }
    // ── KSPLIT block WEIGHTS (seg1) ── the lm_head split's B block weights `ksplit_block_tid(b)` are added by
    // the `kernel0` loop (RetileDescriptors) + the worker (bytes), but NOT by the source loop above (they are
    // not manifest sources). Without a placement they get NO HBM address → staged to a default/aliased spot →
    // GARBAGE logits (on-card-observed: KSPLIT output empty/EOS while the bundle loaded fine). Place each in
    // seg1 (Weight) here — same condition as the emit branch + kernel0 (n_dev>16384 lm_head). Size = the
    // staged `[KB, n_dev]` f16 buffer (KB·n_dev·2, the retiled `[n_dev/64,KB,64]` footprint).
    // ── THE KV POOLS (seg2) ── every attention's K and V cache tensors, the pools the paged step's KV
    //    write scatters into and its walk gathers from, resident across steps — ONE DEVICE REGION PER
    //    LAYER ([`place_kv_pools`]). On a CARD build only: the emulator runs the paged step as KTIR
    //    over the cache tensors bound by tid, and never places them.
    let pools = if cfg!(feature = "spyre-lower") {
        kv_pool_tids(ir)
    } else {
        Vec::new()
    };
    let (kv_bank_bytes, kv_block_banks) = place_kv_pools(
        &pools,
        per_layer_ext,
        |tid| Ok(nbytes(tid)),
        &mut seg_bytes,
        &mut placements,
    )?;
    // Logits (seg4) — the graph result (it is also produced by an op, but its role
    // is OUTPUT; classify it before intermediates so it is not pool-coalesced).
    let result = ir.result.index() as u32;
    if result >= ir.num_sources {
        pack(result, SegRole::Logits, &mut seg_bytes, &mut placements);
    }
    // ⭐ THE SEGMENT BUDGET — every weight is packed by now, so this is the first point that knows
    //    whether seg1 fits one device region, and it runs BEFORE the intermediate coloring so a
    //    spilled tail lands at offset 0 of its slot. That offset is not cosmetic: the spill slot is
    //    NOT aliasable (it also holds mq-dependent intermediates, so its extent differs per rung),
    //    so every borrowing session has to be handed the tail's own device image — and an image is
    //    only portable between bundles of different seg6 extents if the tail starts at 0 in all of
    //    them. See `spill_weight_tail`.
    //
    // ⭐ THE PROVEN LEVER FIRST, AND BANKING ONLY WHERE THE SPILL CANNOT REACH. Two passes can bring
    //    an over-size weight segment under the cap, and they are NOT interchangeable — one of them
    //    keeps a segment number naming exactly one region and the other does not:
    //
    //    * [`spill_weight_tail`] moves the NON-PER-LAYER tail to a DISTINCT segment number. Every
    //      address it emits stays unambiguous, because `SEGMENT_OFFSETS[seg] + offset` still resolves
    //      to one region per segment. MEASURED on the card, granite-3.1-8b-instruct at fp16: coherent
    //      prose, TTFT 206.9 ms, ITL 189.2 ms, 5.3 tok/s, 0 WARN/SKIPPED/REFUSED.
    //    * [`bank_weight_segment`] backs ONE segment number with SEVERAL regions. It is the only lever
    //      on the PER-LAYER block (which the spill cannot touch) and its banks are aliasable where the
    //      spill slot is not — but it makes two regions share a segment number, and with it EVERY
    //      forward faulted `CB tag=ResponseTag(7341) state=Succeeded status=Error locator=0x2`,
    //      unchanged across three fixes that MOVED the addresses. An unchanged fault across an address
    //      change says the addresses are not what is wrong: dxp wires producer→consumer BY SEGMENT, so
    //      a shared segment number is suspected to be structurally inexpressible.
    //
    //    So take the spill wherever it has a lever at all — i.e. wherever the PER-LAYER BLOCK ALONE
    //    fits one region, which is the only part the spill cannot move — and fall back to banking only
    //    for a model whose per-layer block is itself over the cap (13B/30B/70B dense fp16), where the
    //    spill is powerless and banking is the only expressible answer. Both are no-ops for the
    //    overwhelming case of a weight segment that fits one region.
    //
    //    ⛔ Do NOT reorder these on the grounds that banking is more general. It is more general and
    //    it does not work yet; the spill is narrower and it is measured. Settle the stitcher question
    //    (`ModuleStitcher` in deeptools) before promoting banking.
    let per_layer_tids: std::collections::BTreeSet<u32> = per_layer_ext
        .iter()
        .flat_map(|m| m.values())
        .flatten()
        .copied()
        .collect();
    let per_layer_block_end = placements
        .values()
        .filter(|p| {
            p.segment == SegRole::Weight.segment()
                && matches!(p.role, SegRole::Weight)
                && per_layer_tids.contains(&p.tid)
        })
        .map(|p| align128(p.offset.get() + p.size))
        .max()
        .unwrap_or(0);
    let (weight_bank_bytes, weight_tail) = if per_layer_block_end <= bundle::MAX_SEGMENT_BYTES {
        let tail = spill_weight_tail(&mut placements, &mut seg_bytes, &per_layer_tids)?;
        (Vec::new(), tail)
    } else {
        // A bank holds the tail like any other weight, so nothing is spilled.
        (
            bank_weight_segment(&mut placements, &mut seg_bytes, per_layer_ext)?,
            WeightTail::InPlace,
        )
    };
    // ⭐ THE TENSOR-PARALLEL RECEIVE WINDOW — placed iff the forward carries a collective, in the
    // weight segment's base region (bank 0) directly above the packed weights: `WINDOW_CUTS`
    // adjacent cuts, each one block per sending rank of the forward's world, each block
    // `RecvWindow::block_for` the forward's collective operands (`tp_plan::collective_operand`),
    // one placement per block's tid (`WindowCut::block_tid`) — collective `k` lands in cut
    // `WindowCut::of_collective(k)`.
    //
    // ⛔ UNIFORM BY CONSTRUCTION, NOT BY COORDINATION. Every bundle of a forward (prefix, rolled
    // body, suffix) is baked over THIS one layout, and `weight_segment_parity` holds every layout
    // of a session to one weight extent — so `(seg1, align128(extent), size)` is the same triple
    // wherever a send is baked and wherever its consume reads. The size reads only each operand's
    // kind of rows and its COLUMNS, never this bundle's row count, which is what keeps a decode
    // layout and every prefill rung's equal; and `consume_fragments` cuts at the same operands, so
    // no fragment can exceed it.
    //
    // A collective in a world of one is a forward the analysis never mints (its identity at
    // `W = 1`), so the window is placed for exactly the sharded worlds that carry collectives.
    let operands = ir
        .nodes
        .iter()
        .filter(|n| {
            matches!(
                n.op,
                SubOp::AllReduce | SubOp::AllGather { .. } | SubOp::ReduceScatter { .. }
            )
        })
        .filter(|_| <T as ktir_superdsc::collective::World>::SHARDED)
        .map(|n| crate::tp_plan::collective_operand(n, ir));
    let block =
        ktir_superdsc::collective::RecvWindow::<T>::block_for(operands).map_err(|widest| {
            SuperDscError(format!(
                "a collective's operand ({:?} rows, {} columns) is {} bytes a block — no receive \
             window of a {}-rank world holds it",
                widest.rows(),
                widest.cols(),
                widest.block_bytes(),
                <T as ktir_superdsc::collective::World>::RANKS
            ))
        })?;
    if let Some(block) = block {
        let w = SegRole::Weight.segment();
        let window = ktir_superdsc::collective::RecvWindow::<T>::new(align128(seg_bytes[w]), block)
            .ok_or_else(|| SuperDscError("an align128 offset is flit-aligned".to_string()))?;
        if window.end() > bundle::MAX_SEGMENT_BYTES {
            return Err(SuperDscError(format!(
                "the tensor-parallel receive window [{}, {}) does not fit the weight segment's \
                 {}-byte base region above the packed weights",
                window.offset(),
                window.end(),
                bundle::MAX_SEGMENT_BYTES,
            )));
        }
        // One placement per (cut, sending rank): rank `s`'s block of cut `c`, where `s`'s sends
        // into `c` land on every card and where every consume reads `s`'s share.
        for cut in (0..ktir_superdsc::collective::WINDOW_CUTS)
            .map(ktir_superdsc::collective::WindowCut::of_collective)
        {
            for from in ktir_superdsc::collective::ranks::<T>() {
                let tid = cut.block_tid(from);
                placements.insert(
                    tid,
                    TensorPlacement {
                        tid,
                        role: SegRole::Weight,
                        segment: w,
                        bank: 0,
                        offset: FlitOffset::mint(window.block_offset(cut, from)),
                        size: window.block().get(),
                    },
                );
            }
        }
        seg_bytes[w] = window.end();
    }
    // The rope permutation matrix P: a one-stick head's rotate is one matmul against it. It is a
    // synthetic table each session binds once at load into its own activation segment (seg0); in
    // seg1, the weights a borrowing session aliases, it would never be staged and RoPE would lose
    // its sin term.
    //
    // One P per class, and only the one-stick head has one: a head whose half is whole sticks
    // rotates by stick moves and reads no table. A shared P across classes is impossible: a wide
    // class's contraction would read a narrow class's block. The class set is
    // `rope_p_table_class_hds`, the same list the wiring bakes and the worker binds from.
    let KernelTableClasses {
        rope: rope_class_hds,
        attn: attn_class_hds,
    } = KernelTableClasses::of(ir);
    for (class, &hd) in rope_class_hds.iter().enumerate() {
        let tid = ktir_superdsc::reserved_tids::rope_p_class_tid(class);
        let seg = SegRole::Activation.segment();
        let off = seg_bytes[seg];
        let sz = hd as u64 * hd as u64 * 2; // [hd,hd] fp16
        placements.insert(
            tid,
            TensorPlacement {
                tid,
                bank: 0,
                role: SegRole::Activation,
                segment: seg,
                offset: FlitOffset::mint(off),
                size: sz,
            },
        );
        seg_bytes[seg] = align128(off + sz);
    }

    // ── DEAD seg0 CONSTS REMOVED (2026-07-28, TTFT) ── This block used to place, for every mq>1
    // (batched-prefill) bundle: the head-major one-hot selectors Sel_q [nqh·nqh·hd,hd],
    // Sel_kv [nkvh·nkvh·hd,hd], SelT [nqh·hd,nqh·hd], and the matmul-by-ones row-sum weight
    // ONES_REDUCE [max(hidden, max fp8-K), stick]. NOTHING reads any of them any more: the unified
    // emitter (ir::bridge::tiled_op_sdsc_op::attn) is head-contiguous and needs no selector matmul,
    // and rmsnorm/fp8-amax both use NATIVE reduces (assemble_reduce_seeded "mean"/"max"), not the
    // matmul-by-ones substitute. Verified: no op anywhere names these tids; only the const decls,
    // this placement, and doc comments referenced them.
    // They were not free. The shim re-uploads the whole dirty seg0 every forward, so each prefill
    // chunk was paying ~18.3 MB of H2D for never-written, never-read bytes:
    //   Sel_q 8.4 MB + SelT 8.4 MB + Sel_kv 0.5 MB + ONES_REDUCE 1.0 MB.
    // With the op count already cut 5x (RoPE row-batching), TTFT was dominated by a ~218 ms FIXED
    // cost that op-count work cannot touch; this dead H2D is the bulk of it.
    // The ONES_REDUCE placement is also what the worker's constant set reads (`synthetic_constants`
    // binds a constant exactly when its tid is placed), so unplacing it also stops the worker from
    // staging the all-ones buffer.
    // Its qk-norm build guard (cols==hidden assert) went with it: that guard existed only to protect
    // the matmul-by-ones reduce's reuse of RMS_INVCOLS=1/hidden as a 1/cols scale, and the native
    // reduce it was replaced by folds 1/N itself, so the constraint no longer applies.
    // ── KV-cache-write / GQA-replicate MATMUL-BY-IDENTITY weight (#3, SCRATCHY_SUPERDSC_KV_MATMUL) ──
    // A [hd,hd] identity fp16 seg0 ACTIVATION, worker-bound flat: for hd==64 the retile is
    // row-major identity (single stick) ⇒ NO RetileDescriptor (like the all-ones). The mq>1 cachewr
    // becomes matmul(kh[mqu,hd], I[hd,hd]) = kh, replacing the mqu·nqh·2 SlotSolo copies.
    //
    // BUG #1 (found via a real pod trace, 20cf993a): `assemble_attn`'s GQA new_k/new_v replication
    // (ir::bridge::tiled_op_sdsc_op::attn.rs, `attn_krep{h}`/`attn_vrep{h}`) references this SAME
    // `ident` tensor UNCONDITIONALLY — every model with attention, every mq, no env-var check at
    // all (the on-card multi-row plain copy is proven broken, so this IS the copy mechanism, not
    // an optional #3 optimization for it). But this placement was gated ONLY on the opt-in
    // SCRATCHY_SUPERDSC_KV_MATMUL env var — unset in a normal build, IDENTITY_TID was never placed
    // at all, so the always-referenced `ident` fell through to an unrelated synthetic offset with
    // whatever garbage happened to be there.
    //
    // BUG #2 (found via a real pod HARD-FAIL, 2026-07-27): the fix for BUG #1 was placed INSIDE the
    // `if let Some((nqh,nkvh,hd)) = ir.nodes.find_map(... n.output.region.rows.len() > 1)` block right
    // above — an mq>1-ONLY guard (the batched-prefill selector/ones-reduce consts). Decode's tape only
    // ever has mq=1 AttnDecode nodes, so that ENTIRE enclosing block — including this placement — never
    // ran for decode's own bundle at all. Confirmed by the worker's own hard-fail: decode's baked
    // bundle_layout.json genuinely never had IDENTITY_TID, exactly as this predicts. Moved OUTSIDE that
    // mq>1 guard so it runs for ANY AttnDecode node regardless of mq, matching the consumer's real,
    // unconditional need (assemble_attn_head references `ident` at every mq, decode included).
    // ⭐⭐ ONE IDENTITY PER DISTINCT ATTENTION HEAD DIM, NOT ONE AT THE MAX. The max-fold this
    // replaced sized the placement at the widest `AttnDecode` head dim while the VALUE was staged at
    // the base head dim — so on gemma-4 tiny-allglobal a `[64,64]` identity sat in a `[128,128]`
    // placement and the global class's GQA krep/vrep matmuls read slab 1 as ALL ZERO (dump-proven:
    // `newkrep` lanes 64..127 zero, lanes 0..63 exactly the roped K). Each class gets its OWN
    // `[hd,hd]` table, OWN placement, OWN tid (`identity_class_tid`); class 0 (the widest, set
    // sorted descending) keeps `IDENTITY_TID`, so a uniform model's bundle is byte-identical.
    // `attn_class_hds` is the SHARED registry the door resolves a program's class through and the
    // worker's load-time bind builds each class's table from.
    if let Some((&hd_max, _)) = attn_class_hds.split_first() {
        for (class, &hd) in attn_class_hds.iter().enumerate() {
            let tid = ktir_superdsc::reserved_tids::identity_class_tid(class);
            let seg = SegRole::Activation.segment();
            let off = seg_bytes[seg];
            let sz = hd as u64 * hd as u64 * 2; // [hd,hd] fp16 identity
            placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    bank: 0,
                    role: SegRole::Activation,
                    segment: seg,
                    offset: FlitOffset::mint(off),
                    size: sz,
                },
            );
            seg_bytes[seg] = align128(off + sz);
        }
        // `hd` below (ATTN_ZERO's per-row width) is the WIDEST class's, matching the max-fold this
        // block's placement used to make: ATTN_ZERO is one zero buffer shared by every class's
        // pad-row zero-copies, and `synthetic_constants` fills this whole placement with zeros —
        // unchanged by the class split.
        let hd = hd_max as u64;
        let seg = SegRole::Activation.segment();

        // ATTN_ZERO (BUG #3, same class as #1/#2 above, found by re-auditing this exact area 2026-07-28):
        // `new_k`/`new_v` (AttnDecode's step segment) are declared "[mq_pad, nkvh·hd] (worker zero-pads
        // rows)" — but nothing ever actually zeroed rows [mq..mq_pad) at ANY mq. This tid's placement was
        // ALSO stuck inside the old mq>1-only selector guard (moved out alongside IDENTITY_TID above), and
        // even there it was placed but never CONSUMED anywhere in this file — dead. `new_k`/`new_v` are a
        // lifetime-reused seg3 intermediate (compute_bundle_layout's linear-scan reuse), never explicitly
        // re-zeroed between steps/layers, so the padding rows can alias whatever UNRELATED tensor last
        // lived at that byte range — potentially large magnitude, not bounded "stale K-vector" data. The
        // causal mask (mask_neg, a moderate ~-32752 fp16 constant) only reliably neutralizes BOUNDED
        // garbage; it does not guarantee correctness against arbitrary aliased memory. Placed here
        // (unconditional, any mq with attention) so main's `lower_attn_node` can emit a real zero-copy into the
        // padding rows before GQA-replicate ever reads them, instead of relying on masking alone.
        // SIZE IS `mq_pad`, NOT ONE STICK (2026-07-29). The worker binds this as `[mq_pad, hd]` zeros
        // (`vec![0.0f32; mq_pad*hd]`, narrowed to 2-byte f16), and `mq_pad = mq.div_ceil(64)*64` — so a
        // hardcoded one-stick reservation matched the bind ONLY while every chunk fit in 64 query rows.
        // At mq_pad=128 the bind is 16384 B into an 8192 B placement and spills 8192 B into the seg3
        // tensors that follow. Nothing catches it: the shim's refill only checks the bind against the
        // whole SEGMENT size, never against `p.size` (see the `src.bytes.size() > p.size` guard added
        // alongside this in sdsc_shim.cpp).
        //
        // WHICH NEIGHBOURS ACTUALLY STAY CORRUPTED is decided by bind ORDER, because the shim refills
        // `std::map<std::string, HostBuf> bound` in LEXICOGRAPHIC tid order. Reserved tids are
        // `u32::MAX - k`, so a LARGER k sorts EARLIER and is overwritten by this tensor's spill with no
        // chance to be rewritten. Measured at mq=127 (spill `[1845248, 1853440)`):
        //   MAX-11 RMS_INVCOLS, MAX-13 FP8_POS448, MAX-14 FP8_NEG448, MAX-15 FP8_INV448 → sort BEFORE
        //     ATTN_ZERO (MAX-10) ⇒ left ZEROED.
        //   MAX-6 RMS_HALF and MAX-3 pmask → sort AFTER ⇒ rebound, harmless.
        // So the fp8 activation-quant clamp constants are the real victims. `inv448 = 0` makes
        // `ascale = amaxfl · inv448 = 0`, and `fq_dqa = mul(raw, col(ascale))` is then exactly 0, so all
        // seven fp8 projections emit zeros in all 40 layers: prefill writes an ALL-ZERO KV cache while
        // the residual carries the embedding through untouched. Decode (its own seg3 is not aliased,
        // and its mq_pad is 64, so its own bind fits) stays numerically healthy but attends a zero
        // prefix — leaving it conditioned on the last prompt token alone. On hardware that read as
        // FLUENT, on-grammar output about entirely the wrong subject (asked about the history of
        // France, answered about fractions of an inch).
        // ⚠ An earlier version of this comment blamed pmask being zeroed to "valid". That is WRONG —
        // pmask is rebound after this tensor, and the only pmask bytes any op reads are the 512 B its
        // own bind restores. Recorded because that false story invites a "fix" that merely reorders
        // binds, which would leave the over-bind in place.
        //
        // Derive the extent from the WIDEST AttnDecode in the tape, through the emitter's own
        // ONE pad home ([`mq_pad`]). `div_ceil` keeps it at exactly one
        // stick for every mq<=64 (decode's mq=1 included), so previously-baked bundles are unchanged.
        let mqp_z = ir
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                SubOp::AttnDecode { .. } => Some(n.output.region.rows.len() as usize),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let mqp_z = mq_pad(mqp_z) as u64;
        let off = seg_bytes[seg];
        let sz = mqp_z * hd * 2;
        placements.insert(
            ATTN_ZERO_TID,
            TensorPlacement {
                tid: ATTN_ZERO_TID,
                bank: 0,
                role: SegRole::Activation,
                segment: seg,
                offset: FlitOffset::mint(off),
                size: sz,
            },
        );
        seg_bytes[seg] = align128(off + sz);
    }
    // (No AttnDecode node at all means no consumer ever references `ident`/ATTN_ZERO, so
    // SCRATCHY_SUPERDSC_KV_MATMUL has nothing to do for such a model — already a no-op, not a case that
    // needs handling here.)

    // ── RMSNorm Newton const [1,stick] ── If the tape has any RmsNorm, place `RMS_HALF_TID` in seg0
    // (ACTIVATION, the session's own segment, bound once at load — never the aliased seg1 weights).
    // The worker binds 0.5 (EXACT in fp16); the rmsnorm derives 1.0/1.5/−1.0 on-card from it. The old
    // RMS_SEED_TID seed-floor placement was REMOVED: the amax-normalized reciprocal seed never
    // underflows, so no floor const is needed. See [`RMS_HALF_TID`].
    if ir
        .nodes
        .iter()
        .any(|n| matches!(n.op, SubOp::RmsNorm { .. }))
    {
        let a = SegRole::Activation.segment();
        // Bind as a [1, stick] row (64 copies) so every derived-constant op is a uniform [1, stick]
        // elementwise op (no [1,1]→stick broadcast bookkeeping).
        let sz = Fp16::ELEMS_PER_STICK as u64 * 2;
        let hoff = seg_bytes[a];
        placements.insert(
            RMS_HALF_TID,
            TensorPlacement {
                tid: RMS_HALF_TID,
                bank: 0,
                role: SegRole::Activation,
                segment: a,
                offset: FlitOffset::mint(hoff),
                size: sz,
            },
        );
        seg_bytes[a] = align128(hoff + sz);
        // RMS_INVCOLS `[1,stick]` = 1/cols (worker-bound), for the mq>1 sum-based amax pre-scale + un-scale.
        let ioff = seg_bytes[a];
        placements.insert(
            RMS_INVCOLS_TID,
            TensorPlacement {
                tid: RMS_INVCOLS_TID,
                bank: 0,
                role: SegRole::Activation,
                segment: a,
                offset: FlitOffset::mint(ioff),
                size: sz,
            },
        );
        seg_bytes[a] = align128(ioff + sz);
    }

    // ── fp8 W8A8 activation-quant consts [1,stick] (seg0, worker-bound like RMS_HALF) ── E4M3 clamp
    // bounds ±448 + 1/448 for `qfp8ch` (per-token amax → a_scale). Placed iff the tape has an fp8
    // MatmulTile (its layout states a scale). Unplaced (and thus value-0) was the "clamp consts
    // default 0 → wrong quant" gap; placing them here + binding in the worker gives the real E4M3
    // bounds.
    if ir
        .nodes
        .iter()
        .any(|n| matches!(n.op, SubOp::MatmulTile { .. }) && n.inputs.len() == 3)
    {
        let a = SegRole::Activation.segment();
        let sz = Fp16::ELEMS_PER_STICK as u64 * 2; // [1, stick] fp16
        for tid in [FP8_POS448_TID, FP8_NEG448_TID, FP8_INV448_TID] {
            let off = seg_bytes[a];
            placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role: SegRole::Activation,
                    segment: a,
                    bank: 0,
                    offset: FlitOffset::mint(off),
                    size: sz,
                },
            );
            seg_bytes[a] = align128(off + sz);
        }
    }

    // ── INTERMEDIATES (seg3): lifetime-aware linear scan with byte-range reuse. ──
    // Collect every produced tensor that is NOT a source and NOT the logits, sorted
    // by first_def (def order == node order). Maintain `live` = currently-assigned
    // (offset, size, expiry=last_use) and `free` = reclaimed (offset, size) holes.
    // A FOLDED ScalarMul's output, and a no-extent reshape's, is placed by the ALIAS below, not by
    // this pool — a colored slot of its own would be a dead hole beside the producer's bytes its
    // readers are re-pointed at. (An attention-scale fold's node keeps running, so its output is
    // an ordinary intermediate and colors normally.)
    let folded_out: std::collections::HashSet<u32> = read_through
        .iter()
        .map(|id| ir.nodes[id.index()].output.tensor.index() as u32)
        .collect();
    let is_intermediate = |t: u32| t >= ir.num_sources && t != result;
    let mut inter: Vec<u32> = first_def
        .keys()
        .copied()
        .filter(|&t| is_intermediate(t) && !folded_out.contains(&t) && !twins.contains_key(&t))
        .collect();
    inter.sort_by_key(|t| (first_def[t], *t));
    // ── SEGMENT COLORING (the multi-op stitching fix): dxp's ModuleStitcher connects
    //    producer→consumer by SEGMENT (the dxp ref test_softmax_1core puts each
    //    inter-op tensor in its OWN segment: sub→seg2, exp reads seg2). scratchy used
    //    to cram ALL intermediates into seg3 (offset-distinguished) — but the stitcher
    //    can't tell t337 from t338 (both seg3) ⇒ the PT matmul's output is mis-wired
    //    (single-op MatMul_49 works; multi-op all-seg3 orphans). FIX: spread
    //    intermediates across the free segments {3,5,6} (lifetime-aware reuse) so no
    //    two SIMULTANEOUSLY-LIVE intermediates share a segment. ≤3 live fits; on
    //    overflow we fall back to seg3 offset-packing (the old behavior) for that tid.
    let inter_segs = [
        SegRole::Intermediate.segment(),
        ktir_superdsc::placement::HELD_SEGMENT,
        6usize,
    ];
    // Per-segment: the live tensor's expiry (usize::MAX = free) + the running offset.
    let mut seg_live_exp = [0usize; 3]; // 0 = free (no live tensor)
    for &tid in &inter {
        let def = first_def[&tid];
        let exp = *last_use.get(&tid).unwrap_or(&n_nodes);
        let sz = align128(nbytes(tid));
        // Free any segment whose live tensor expired before this def.
        for exp in &mut seg_live_exp {
            if *exp != 0 && *exp < def {
                *exp = 0;
            }
        }
        // Pick the first free segment in {3,5,6}; else overflow into seg3 (offset-packed).
        let pick = (0..3).find(|&s| seg_live_exp[s] == 0);
        let seg = match pick {
            Some(s) => {
                seg_live_exp[s] = exp;
                inter_segs[s]
            }
            None => inter_segs[0], // overflow: reuse seg3 (offset-packed, may alias)
        };
        let off = seg_bytes[seg];
        seg_bytes[seg] = off + sz;
        placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Intermediate,
                segment: seg,
                bank: 0,
                offset: FlitOffset::mint(off),
                size: nbytes(tid),
            },
        );
    }

    // ⭐ A ROLLED BODY'S PER-LAYER TWINS ARE THEIR REPRESENTATIVE'S BYTES ([`per_layer_output_twins`]):
    //    no launch addresses a twin — every launch of a body reads and writes its representative's
    //    placements, which no launch shifts — so a twin's placement is its representative's, at its
    //    own size, which is the representative's (the same op in every layer). A twin the alias
    //    below places (its node a read-through node, as its representative's is) takes the
    //    alias's placement. A twin that is a source (a per-layer weight or cache) or the result
    //    keeps its own placement: only intermediates are the body's to share.
    for (&twin, &rep) in twins {
        if !is_intermediate(twin) || folded_out.contains(&twin) {
            continue;
        }
        let p = placements.get(&rep).copied().ok_or_else(|| {
            SuperDscError(format!(
                "t{twin}: a per-layer twin of t{rep}, which this layout never placed"
            ))
        })?;
        if nbytes(twin) != p.size {
            return Err(SuperDscError(format!(
                "t{twin}: a per-layer twin of t{rep} holds {} B, its representative {} B — a twin \
                 is the same op in another layer, so the two must be one size",
                nbytes(twin),
                p.size
            )));
        }
        placements.insert(twin, TensorPlacement { tid: twin, ..p });
    }

    // ⭐ THE READ-THROUGH PLACEMENT ALIAS. A read-through node ([`read_through_nodes`]) writes
    //    nothing, so its output tensor's readers are pointed at its OPERAND's bytes: same
    //    segment, same offset, same size. A folded ScalarMul's output region MIRRORS its input,
    //    and its input IS the producer's whole output, so the window is byte-for-byte the window
    //    the matmul wrote (which holds `x·(W·s)` once the worker scales the staged weight); a
    //    reshape that changes no extent has its operand's rows, cols and layout. The scan above
    //    skipped these tids; this is their single placement, after every operand's own (a twin's
    //    included), in node order so a run of them lands on the bytes it began on. Same mechanism
    //    as the on-card residual threading (`hidden_out` ← `hidden_in`), and safe for the same
    //    reason the liveness extension above is: the operand's range is not reclaimable while the
    //    output's readers live.
    //
    //    [`read_through_nodes`]: crate::lower_subtile_tape_to_ktir::read_through_nodes
    for fold_id in &read_through {
        let node = &ir.nodes[fold_id.index()];
        let producer_out = node.inputs[0].tensor.index() as u32;
        let fold_out = node.output.tensor.index() as u32;
        let p = placements[&producer_out];
        placements.insert(fold_out, TensorPlacement { tid: fold_out, ..p });
    }

    // ⛔ BUILD GUARD (guard-every-crash-at-build-time, structural class): every RESERVED
    // synthetic constant (ROPE_P / ATTN_SCALE / ATTN_MASK / ATTN_CAUSAL / RMS_SEED /
    // RMS_HALF) is bound by the worker PER STEP via `acts`, so it MUST be placed in seg0
    // (ACTIVATION). A reserved tid placed in seg1 (WEIGHT) is only H2D'd at PrepareModel —
    // which binds ONLY the manifest's model weights — so it would stay ZERO on-card,
    // producing silent wrong numerics with NO crash to trace (this is exactly the RoPE-P
    // bug: P in seg1 ⇒ rot=matmul(x,0)=0 ⇒ RoPE collapsed to x·cos). A misplacement is a
    // pure-data emitter mistake; turn it into a `cargo build` panic instead of garbage out.
    {
        let act_seg = SegRole::Activation.segment();
        // NOTE: ATTN_SCALE_TID is intentionally absent — the attention scale is no longer a reserved
        // per-step const; it flows through `scalarmul_scales` (config attention_multiplier) whose
        // placements are proven seg0 by the scale loop above.
        // `ROPE_P_TID` is rope class 0's tid, so the class loop below checks it whenever it is placed.
        let mut checked: Vec<u32> = vec![
            ATTN_MASK_TID,
            ATTN_CAUSAL_TID,
            RMS_HALF_TID,
            RMS_INVCOLS_TID,
            ONES_REDUCE_TID,
        ];
        // The rope-P and identity CLASS tids ride the same check: every class table is worker-bound
        // per step exactly like the class-0 sentinels, so a class tid in seg1 is the same silent-zero
        // defect. (The class lists are the registries this same pass built, so the tids here are the
        // ones the door and the load-time bind resolve.)
        checked
            .extend((0..rope_class_hds.len()).map(ktir_superdsc::reserved_tids::rope_p_class_tid));
        checked.extend(
            (0..attn_class_hds.len()).map(ktir_superdsc::reserved_tids::identity_class_tid),
        );
        for &rtid in &checked {
            if let Some(pl) = placements.get(&rtid) {
                assert!(
                    pl.segment == act_seg && matches!(pl.role, SegRole::Activation),
                    "reserved synthetic tid t{rtid} placed in segment {} (role {:?}) — it MUST be \
                     seg{act_seg} ACTIVATION: the worker binds it PER STEP via `acts`, so a \
                     WEIGHT-segment reserved tid is never bound (PrepareModel binds only manifest \
                     weights) ⇒ stays ZERO ⇒ silent wrong numerics",
                    pl.segment,
                    pl.role,
                );
            }
        }
    }

    // ── granite ScalarMul scale constants ── the registry itself is [`scalar_registry`] above
    //    (the factored pure walk — the same function the wiring pass builds its registry-only
    //    layout from, so the bake's list and the wiring's cannot drift); what stays HERE is
    //    only the placement: a `[1,1]` worker-bound const per scale in seg0 (ACTIVATION,
    //    exactly like ATTN_SCALE). The pointwise `mul` the door lowers reads the index here →
    //    the const TID it multiplies by; the worker binds each `t{tid}=[scale]`.
    let scalarmul_scales = bundle_registry::<T, F>(ir, blocks, paged_rows, query_rows)?;
    for i in 0..scalarmul_scales.len() {
        let a = SegRole::Activation.segment();
        let off = seg_bytes[a];
        let tid = scalarmul_scale_tid(i);
        placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Activation,
                segment: a,
                bank: 0,
                offset: FlitOffset::mint(off),
                size: 2,
            },
        );
        seg_bytes[a] = align128(off + 2);
    }

    // The paged steps' host-staged tables, one step per attention class: page table, mask stack, KV
    // write index and query rows in the activation segment; `kv_row_pool` and the int32 zero in the
    // held segment, which no launch shifts and no other session writes. `PagedStep::card_placements`
    // states their sizes.
    for step in crate::lower_subtile_tape_to_ktir::paged_step_of_ir(
        ir,
        ActiveCap::FULL,
        paged_rows,
        query_rows,
    )? {
        for (tid, seat, size) in step.card_placements() {
            let (role, seg) = match seat {
                crate::wiring::CardSeat::Step => {
                    (SegRole::Activation, SegRole::Activation.segment())
                }
                crate::wiring::CardSeat::Static => (
                    SegRole::Intermediate,
                    ktir_superdsc::placement::HELD_SEGMENT,
                ),
            };
            let off = seg_bytes[seg];
            placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role,
                    segment: seg,
                    bank: 0,
                    offset: FlitOffset::mint(off),
                    size,
                },
            );
            seg_bytes[seg] = align128(off + size);
        }
    }

    // Synthetic intermediates (declared during lowering) start ABOVE the colored intermediates,
    // and held placements above the held segment's colours and static seats, so neither shares a
    // byte with a packed placement.
    let [synth, held] = ktir_superdsc::placement::minted_allocators(&seg_bytes);
    // Every placed tensor's spelling, registered at the one site that knows the whole set.
    let ids = std::cell::RefCell::new(
        placements
            .keys()
            .map(|&tid| {
                (
                    ktir_superdsc::place::act_name(tid),
                    bundle::PlaceId::Act(tid),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>(),
    );
    let layout = BundleLayout {
        placements,
        ids,
        // The intermediate-tid cursor seeds LAZILY, on the first mint, above the highest
        // non-reserved placement of the whole bundle — the placement map is complete here,
        // so the seed sees every tensor (see `BundleLayout::take_inter_tid`).
        inter_cursor: Default::default(),
        segment_bytes: seg_bytes,
        weight_bank_bytes,
        kv_bank_bytes,
        kv_block_banks,
        weight_tail,
        // Placed in no world yet: the bake's pool placement stamps the world's arena when it
        // places the session's pools, and the token emission proves the bundle fits it.
        world_scratch: Default::default(),
        kernel_weights: std::collections::BTreeMap::new(),
        scalarmul_scales,
        weight_scale_folds: weight_scale_folds
            .into_iter()
            .map(|(_, tid, scale)| (tid, scale))
            .collect(),
        synth,
        held,
        // Pinned-LX registry starts empty (stick 1024 base): it fills only when a
        // decomposition declares an intermediate via `BundleLayout::synth_lx_op_local` (the
        // exx2 rmsnorm `rinv` stick) — every other bundle leaves it untouched.
        lx: Default::default(),
        lx_planned: Default::default(),
        lx_probe: Default::default(),
        lx_division: Default::default(),
        lx_writers: Default::default(),
        result_placement: Default::default(),
        arrangements: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        row_orders: Default::default(),
        kv_request_stride_bytes,
        // ⛔ THE CLASS REGISTRIES, filled where their tables are placed above — the door resolves
        // a rope/attention program's class off these lists and the worker's load-time bind builds
        // each class's table from the same lists the macro bakes into the wiring, so this is the
        // ONE source of truth for all three. Empty for a tape with no rope/attention nodes.
        rope_class_hds,
        attn_class_hds,
        // ⭐ THE GRAPH'S OWN WIRING FACTS, STAMPED WHERE THE MINT'S RENUMBERING CANNOT REACH THEM
        // (#813 review). `num_sources` and the resident source ids are GRAPH-LOCAL: the sample
        // mint's seats (the per-row seed and temperature plus the staged tables) sit past
        // `num_sources` of the unminted graph, in the MINTED graph, so the minted wiring's numbers
        // name different tensors — or none — in an unminted rung, and a rung handed them walks
        // ids past its own graph that its resident list happens to excuse. Each bundle states
        // its own, the `SegRole::Logits` law: the runtime reads the facts off the bundle it
        // actually runs, never off another graph's wiring.
        num_sources: ir.num_sources,
        resident_source_tids: {
            // Prefix-KV (the set the wiring's `layers` derives its prefix_k/prefix_v from — the
            // same `cache_tensor`/`v_cache_tensor` walk) plus the load-const tables (the one
            // `load_consts_of_ir` derivation the wiring and the numeric gate read). Sorted and
            // deduped so the stamp is a set, whatever order the walks found.
            let mut tids: Vec<u32> = prefix_kv_tids.iter().copied().collect();
            tids.extend(
                // The ARRANGEMENT is irrelevant here — this stamp is the tid SET alone — so the
                // empty map states no arrangement fact and changes no tid.
                crate::lower_subtile_tape_to_ktir::load_consts_of_ir(
                    ir,
                    &Default::default(),
                    blocks,
                )?
                .into_iter()
                .map(|(tid, _)| tid),
            );
            // ⭐ THE CHAIN'S REPLACED ROW — the same `replaces` id `chain_of_ir` reads off the
            // gather's own payload (the one derivation: the wiring's chain fact, the binding
            // check, and this stamp all name the same row). A chained decode writes the row's
            // slot ON CARD — the ChainStage's gather owns those bytes the moment the seeds land
            // — so the host has no filler for it, exactly like a prefix-KV page: without the
            // excuse the executor's completeness gate refuses the launch ("caller-filled
            // source(s) were never written this step"). `Unchained` adds nothing.
            if let crate::wiring::ChainFact::Chained { chain } =
                crate::lower_subtile_tape_to_ktir::chain_of_ir(ir)
            {
                tids.push(chain.replaces);
            }
            tids.sort_unstable();
            tids.dedup();
            // ⛔ EVERY STAMPED ID IS A SOURCE OF THIS GRAPH. The runtime's completeness check
            // excuses exactly these ids from its per-step bind walk, so an id at or past the
            // source count would excuse a REAL source and turn a refused launch into a silent
            // read of memory nobody filled.
            assert!(
                tids.iter().all(|&t| t < ir.num_sources),
                "resident source ids {tids:?} reach past the graph's own source count {} — the \
                 stamp would excuse a real source from the per-step bind walk",
                ir.num_sources
            );
            tids
        },
        // ⭐ EVERY GRAPH TENSOR'S OWN FRAME, from the graph that placed it — the shape its producer
        // writes, which a program's own view of the tensor need not be (`BundleLayout::frames`).
        frames: ir
            .tensors
            .iter()
            .enumerate()
            .map(|(tid, t)| (tid as u32, [t.rows.len(), t.cols.len()]))
            .collect(),
    };
    // ⭐ EVERY FOLDED BLOCK'S BANKS ARE ALLOCATED ROW-OUTERMOST — its kernel reads each by whole-row
    // gathers — before any op addresses them.
    blocks.allocate_banks(ir, &layout).map_err(SuperDscError)?;
    // ⭐ THE CACHE IS ALLOCATED ROW-OUTERMOST, as spyre-inference's `allocate_pages` allocates it
    // (`head_major_kv_layout`) — before any op addresses it.
    for &(tid, format) in kv_pools.iter().filter(|(p, _)| pools.contains(p)) {
        match format {
            scratchy_triton_splice::KvPoolFormat::Fp16 => {
                layout.allocate_row_outermost::<ktir_superdsc::superdsc_opspec::Fp16>(tid)?
            }
            scratchy_triton_splice::KvPoolFormat::Fp8(_) => {
                layout.allocate_row_outermost::<ktir_superdsc::superdsc_opspec::Fp8>(tid)?
            }
        }
    }
    Ok(layout)
}

/// ⭐ THE SEGMENT BUDGET: give the weight segment's TRAILING placements to [`WEIGHT_SPILL_SEGS`]
/// until what is left fits one device region.
///
/// A segment is one `FlexAllocator` allocation served from ONE 16 GiB region, and the same 16 GiB is
/// the addressing stride (`SEGMENT_OFFSETS`), so over the cap a bundle both fails to allocate AND
/// decomposes its own addresses into the next segment. Both are decided by constants here, which is
/// why this is a `cargo build` pass and not a load-time fallback.
///
/// 🛑 MEASURED, granite-3.1-8b at fp16 — and the arithmetic is the whole design:
///
/// ```text
///   40 layers × 423,641,088 = 16,945,643,520   the PER-LAYER block   ⎫ 15.78 GiB — FITS,
///                    + 8,192 =      final norm                       ⎬ with 223 MiB spare
///              + 419,430,400 = the tied embedding (51200 × 4096 × 2) ⎭
///                            = 17,365,082,112   177 MiB PAST the cap
/// ```
///
/// The overflow is caused ENTIRELY by the non-per-layer tail, and the per-layer block alone clears
/// the cap with 223 MiB to spare. So the fix is not to split the per-layer block (which the rolled
/// body could not address — see below) but to move the tail, which nothing strides.
///
/// ⛔ FROM THE END, AND ONLY THE END. Weights are packed in tid order and the non-per-layer ones
/// (final norm, then the tied embedding) sort LAST, so taking a trailing suffix leaves every
/// remaining weight at the offset it already had — which is what keeps `weight_stride` uniform, keeps
/// every model whose weights already fit BYTE-IDENTICAL, and keeps seg1's measurably load-bearing
/// placement untouched. Taking from the front, or repacking, would move all 362 of them.
///
/// ⛔ THIS DOES NOT RAISE THE CEILING ON THE PER-LAYER BLOCK, and it is worth being exact about why.
/// The rolled body reaches layer `v` by advancing ONE segment's base (`off[SEG_WEIGHT] = v·wstride`
/// in `superdsc_exec::launch_forward`), so every per-layer weight must sit in one strided segment.
/// Splitting the per-layer block IS expressible without touching any SDSC — `tensor_allocs` is
/// positional per launch and `DevAddr::shifted` exists, so layer `v` could be handed a different
/// region's base in slot 1 — but it needs the weight segment to become a *bank* of regions (staging,
/// H2D and `alias_seg_from` all per bank), and it is NOT built here. Dense fp16 therefore still tops
/// out where 40 layers of weights top out; this is what unblocks the tail, not a 30B.
///
/// ⭐ THE VERDICT IS RETURNED, AND BAKED — and [`weight_tail_of_placements`] is its proof. [`WeightTail::Spilled`] names the slot and the tail's
/// extent, which is the runtime's whole copy work list — so the decision travels in the bundle as a
/// typed fact instead of being re-derived from where the placements sit.
fn spill_weight_tail(
    placements: &mut std::collections::BTreeMap<u32, TensorPlacement>,
    seg_bytes: &mut [u64; 7],
    per_layer_tids: &std::collections::BTreeSet<u32>,
) -> Result<WeightTail, SuperDscError> {
    let w_seg = SegRole::Weight.segment();
    if seg_bytes[w_seg] <= bundle::MAX_SEGMENT_BYTES {
        return Ok(WeightTail::InPlace); // the overwhelming case: nothing moves, nothing is re-offset.
    }
    // ⛔ ONE SLOT, BY THE ARRAY'S TYPE. `WeightTail::Spilled` names one segment; a second declared
    // slot would let the tail split across two, which that verdict cannot state. This pattern is
    // irrefutable only while the table has exactly one row, so growing it is a compile error here.
    let [spill_slot] = WEIGHT_SPILL_SEGS;
    // The weight segment's own high-water, recomputed from what REMAINS after each move. The
    // original packing bumped `seg_bytes` cumulatively, so the high-water is the max end — taking
    // the trailing placement lowers it to the next one's end and never leaves a hole.
    let high_water = |pl: &std::collections::BTreeMap<u32, TensorPlacement>| -> u64 {
        pl.values()
            .filter(|p| p.segment == w_seg)
            .map(|p| align128(p.offset.get() + p.size))
            .max()
            .unwrap_or(0)
    };
    // Trailing first. Only `Weight`-role placements are movable: seg1 also carries a tiny attention
    // `scale` const, and moving a non-weight would take it away from the role that binds it.
    let mut tail: Vec<u32> = placements
        .values()
        .filter(|p| p.segment == w_seg && matches!(p.role, SegRole::Weight))
        .map(|p| p.tid)
        .collect();
    tail.sort_by_key(|t| std::cmp::Reverse(placements[t].offset));

    let mut moved: Vec<(u32, usize, u64)> = Vec::new();
    for tid in tail {
        if seg_bytes[w_seg] <= bundle::MAX_SEGMENT_BYTES {
            break;
        }
        // ⛔⛔⛔ ROLE, NOT POSITION: A PER-LAYER WEIGHT MAY NEVER LEAVE THE STRIDED SEGMENT.
        // The rolled body reaches layer `v` by advancing ONE segment's base
        // (`off[SEG_WEIGHT] = v·weight_stride` in `superdsc_exec::launch_forward`), so a per-layer
        // weight moved out of `w_seg` is no longer strided by `v` — every layer would read LAYER 0's
        // copy of it. That is FLUENT GARBAGE: the model generates confident, well-formed text from
        // the wrong weights, and no load, no bake and no on-card fault reports it. It has to die at
        // `cargo build`.
        //
        // This holds today by CONSTRUCTION and not by luck — weights pack in tid order and the
        // non-per-layer ones (final norm, tied embedding) sort LAST, so a trailing suffix is exactly
        // the non-per-layer tail — but "by construction" is a fact about the CURRENT packing of the
        // CURRENT configs, not an invariant. A config whose last-packed weight is per-layer would
        // otherwise be silently mis-emitted, so the guard is keyed on the tensor's ROLE.
        //
        // ⚠️ And note what is NOT refused: a per-layer INTERMEDIATE coloured into a spill slot is
        // perfectly legal — intermediates are re-bound per launch and carry no `v·stride`. Refusing
        // on "is in a spill segment" instead of "is a per-layer WEIGHT" is what broke an earlier
        // attempt at this guard.
        if per_layer_tids.contains(&tid) {
            return Err(SuperDscError(format!(
                "seg{w_seg} packs {} B, {} B past the {} B one device region can hold, and the next \
                 tensor the tail spill would move (t{tid}) is a PER-LAYER weight. Moving it out of \
                 the strided weight segment would leave every layer reading layer 0's copy — fluent \
                 garbage that nothing downstream can detect — so this is a build refusal. The \
                 non-per-layer tail is already spilled; what remains over the cap is the per-layer \
                 block itself, and splitting THAT needs the weight segment to become a bank of \
                 regions (see `bank_weight_segment`).",
                seg_bytes[w_seg],
                seg_bytes[w_seg] - bundle::MAX_SEGMENT_BYTES,
                bundle::MAX_SEGMENT_BYTES,
            )));
        }
        let sz = placements[&tid].size;
        let spill = spill_slot;
        // Land above whatever the slot already holds — which is NOTHING, because this runs before
        // the intermediate coloring, so the first spilled tensor sits at offset 0 and the colored
        // intermediates pack above it. That is deliberate and load-bearing: the runtime hands each
        // borrowing session a COPY of `[0, tail_len)` of this segment (the slot cannot be aliased),
        // and one image is only portable to a bundle of a different extent if the tail starts at 0.
        // A spilled weight is a weight: it begins a whole number of page pairs into its slot, as in
        // the weight segment (`bundle::WEIGHT_TENSOR_ALIGN_BYTES`), so the first still sits at 0.
        let off = seg_bytes[spill].next_multiple_of(bundle::WEIGHT_TENSOR_ALIGN_BYTES);
        // The slot must have room for it where it lands. `MAX_SEGMENT_BYTES` binds the spill slot
        // too — it is a device region like any other — so this cannot trade one over-size segment
        // for another.
        if off + sz > bundle::MAX_SEGMENT_BYTES {
            return Err(SuperDscError(format!(
                "seg{w_seg} packs {} B, {} B past the {} B one device region can hold, and the \
                 spill slot seg{spill} is too full to take t{tid} ({sz} B). The tail that CAN move \
                 is already moved: what is left is the per-layer block, and the rolled body \
                 advances exactly one segment's base per layer, so it cannot be split without \
                 making the weight segment a bank of regions (see `spill_weight_tail`).",
                seg_bytes[w_seg],
                seg_bytes[w_seg] - bundle::MAX_SEGMENT_BYTES,
                bundle::MAX_SEGMENT_BYTES,
            )));
        }
        let p = placements.get_mut(&tid).expect("tid came from this map");
        p.segment = spill;
        p.offset = FlitOffset::mint(off);
        seg_bytes[spill] = align128(off + sz);
        seg_bytes[w_seg] = high_water(placements);
        moved.push((tid, spill, sz));
    }
    // Emit runs at cargo-build, so the spill is visible in the build log rather than inferred from a
    // segment total. Not gated: a bundle that had to re-budget its segments should say so once.
    eprintln!(
        "[superdsc-layout] SEGMENT BUDGET: spilled {} weight tensor(s) out of seg{w_seg}, leaving \
         {} B of the {} B cap; {}",
        moved.len(),
        seg_bytes[w_seg],
        bundle::MAX_SEGMENT_BYTES,
        moved
            .iter()
            .map(|(t, s, sz)| format!("t{t} → seg{s} ({sz} B)"))
            .collect::<Vec<_>>()
            .join(", "),
    );
    // The slot held nothing before the first move (this runs before the intermediate coloring), so
    // its high-water now is exactly the tail's extent `[0, bytes)`.
    Ok(WeightTail::Spilled {
        segment: spill_slot as u32,
        bytes: seg_bytes[spill_slot],
    })
}

/// The weight-tail verdict as the PLACEMENTS state it: the spill slot some WEIGHT sits in, and the
/// high-water of the weights there. What [`spill_weight_tail`] returned must equal this once every
/// placement is final, which `bake_layout` proves before the verdict is baked.
fn weight_tail_of_placements(
    placements: &std::collections::BTreeMap<u32, TensorPlacement>,
) -> WeightTail {
    let [spill_slot] = WEIGHT_SPILL_SEGS;
    placements
        .values()
        .filter(|p| p.segment == spill_slot && matches!(p.role, SegRole::Weight))
        .map(|p| align128(p.offset.get() + p.size))
        .max()
        .map_or(WeightTail::InPlace, |bytes| WeightTail::Spilled {
            segment: spill_slot as u32,
            bytes,
        })
}

#[cfg(test)]
mod weight_tail_tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// granite-3.1-8b's weight segment as the layout packs it: 40 per-layer blocks, then the final
    /// norm, then the 51200-wide tied embedding, in tid order.
    fn granite_8b(
        per_layer_block: u64,
    ) -> (BTreeMap<u32, TensorPlacement>, [u64; 7], BTreeSet<u32>) {
        let w = SegRole::Weight.segment();
        let mut placements = BTreeMap::new();
        let mut seg_bytes = [0u64; 7];
        let mut per_layer = BTreeSet::new();
        let sizes = (0..40u32)
            .map(|t| (t, per_layer_block))
            .chain([(40, 8_192), (41, 51_200 * 4_096 * 2)]);
        for (tid, size) in sizes {
            let offset = align128(seg_bytes[w]);
            placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role: SegRole::Weight,
                    segment: w,
                    bank: 0,
                    offset: FlitOffset::mint(offset),
                    size,
                },
            );
            seg_bytes[w] = align128(offset + size);
            if tid < 40 {
                per_layer.insert(tid);
            }
        }
        (placements, seg_bytes, per_layer)
    }

    /// The padded 8b (gate/up at 14336) packs 177 MiB past one region: the embedding spills, and the
    /// verdict names the slot and the tail's extent — which the placements state too.
    #[test]
    fn the_padded_8b_spills_its_embedding_and_the_verdict_says_so() {
        let (mut placements, mut seg_bytes, per_layer) = granite_8b(423_641_088);
        assert!(seg_bytes[SegRole::Weight.segment()] > bundle::MAX_SEGMENT_BYTES);
        let tail = spill_weight_tail(&mut placements, &mut seg_bytes, &per_layer).unwrap();
        assert_eq!(
            tail,
            WeightTail::Spilled {
                segment: 6,
                bytes: 419_430_400
            }
        );
        assert_eq!(
            (placements[&41].segment, placements[&41].offset.get()),
            (6, 0)
        );
        assert_eq!(placements[&40].segment, SegRole::Weight.segment());
        assert_eq!(weight_tail_of_placements(&placements), tail);
    }

    /// Unpadded (gate/up at 12800), the same model fits one region and nothing moves.
    #[test]
    fn the_unpadded_8b_keeps_its_tail_in_place() {
        let (mut placements, mut seg_bytes, per_layer) =
            granite_8b(423_641_088 - 2 * 4_096 * 1_536 * 2);
        let before = placements.clone();
        let tail = spill_weight_tail(&mut placements, &mut seg_bytes, &per_layer).unwrap();
        assert_eq!(tail, WeightTail::InPlace);
        assert_eq!(weight_tail_of_placements(&placements), WeightTail::InPlace);
        assert!(
            placements
                .iter()
                .all(|(t, p)| (p.segment, p.offset) == (before[t].segment, before[t].offset))
        );
    }
}

#[cfg(test)]
mod bank_seat_tests {
    use super::*;
    use std::collections::BTreeMap;

    const GIB: u64 = 1 << 30;

    /// A packed weight segment and its two classes' launches, as `bank_weight_segment` takes them.
    struct Packed {
        placements: BTreeMap<u32, TensorPlacement>,
        seg_bytes: [u64; 7],
        classes: Vec<BTreeMap<u32, Vec<u32>>>,
    }

    /// A weight segment packed in tid order: class A's `a` layers of `a_size`, class B's `b` layers
    /// of `b_size`, then one non-per-layer `tail` weight.
    fn packed(a: u32, a_size: u64, b: u32, b_size: u64, tail: u64) -> Packed {
        let w = SegRole::Weight.segment();
        let mut placements = BTreeMap::new();
        let mut seg_bytes = [0u64; 7];
        let sizes = (0..a)
            .map(|t| (t, a_size))
            .chain((0..b).map(|t| (100 + t, b_size)))
            .chain([(200, tail)]);
        for (tid, size) in sizes {
            let offset = align128(seg_bytes[w]);
            placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role: SegRole::Weight,
                    segment: w,
                    bank: 0,
                    offset: FlitOffset::mint(offset),
                    size,
                },
            );
            seg_bytes[w] = align128(offset + size);
        }
        let classes = vec![
            BTreeMap::from([(0, (0..a).collect())]),
            BTreeMap::from([(100, (100..100 + b).collect())]),
        ];
        Packed {
            placements,
            seg_bytes,
            classes,
        }
    }

    fn seat(p: &BTreeMap<u32, TensorPlacement>, t: u32) -> (u32, u64) {
        (p[&t].bank, p[&t].offset.get())
    }

    /// A class that does not fit the rest of the bank its predecessor leaves begins a fresh bank:
    /// seated greedily, B's third layer would open bank 1 at 0, below B's layer 0 at 6 GiB in bank
    /// 0, where no launch shift reaches.
    #[test]
    fn a_class_past_the_rest_of_its_bank_begins_a_fresh_one() {
        let Packed {
            mut placements,
            mut seg_bytes,
            classes,
        } = packed(2, 3 * GIB, 3, 4 * GIB, GIB);
        let banks = bank_weight_segment(&mut placements, &mut seg_bytes, &classes).unwrap();
        assert_eq!(seat(&placements, 0), (0, 0));
        assert_eq!(seat(&placements, 1), (0, 3 * GIB));
        assert_eq!(seat(&placements, 100), (1, 0));
        assert_eq!(seat(&placements, 101), (1, 4 * GIB));
        assert_eq!(seat(&placements, 102), (1, 8 * GIB));
        assert_eq!(seg_bytes[SegRole::Weight.segment()], 6 * GIB);
        assert_eq!(banks, vec![13 * GIB]);
    }

    /// A class that fits the rest of its bank is seated where greedy packing puts it.
    #[test]
    fn a_class_that_fits_the_rest_of_its_bank_follows_its_predecessor() {
        let Packed {
            mut placements,
            mut seg_bytes,
            classes,
        } = packed(2, 3 * GIB, 2, 4 * GIB, 4 * GIB);
        let banks = bank_weight_segment(&mut placements, &mut seg_bytes, &classes).unwrap();
        assert_eq!(seat(&placements, 100), (0, 6 * GIB));
        assert_eq!(seat(&placements, 101), (0, 10 * GIB));
        assert_eq!(seat(&placements, 200), (1, 0));
        assert_eq!(banks, vec![4 * GIB]);
    }

    /// A class past one whole bank begins a fresh one and fills the banks after it from 0, every
    /// seat at or above its layer 0's.
    #[test]
    fn a_class_past_a_whole_bank_fills_fresh_banks_from_0() {
        let Packed {
            mut placements,
            mut seg_bytes,
            classes,
        } = packed(1, 2 * GIB, 5, 5 * GIB, GIB);
        let banks = bank_weight_segment(&mut placements, &mut seg_bytes, &classes).unwrap();
        assert_eq!(seat(&placements, 100), (1, 0));
        assert_eq!(seat(&placements, 102), (1, 10 * GIB));
        assert_eq!(seat(&placements, 103), (2, 0));
        assert_eq!(seat(&placements, 104), (2, 5 * GIB));
        assert_eq!(banks, vec![15 * GIB, 11 * GIB]);
    }
}

/// ⭐⭐ THE KV POOLS, ONE DEVICE REGION PER LAYER — every (class, iteration) launch block's pools
/// are their own bank of the KV segment ([`KvBank`]), at the SAME intra-block offsets for every
/// iteration of the class: each table of the class, in the map's own order, at the running sum of
/// the widest of its layers' aligned sizes. A layer's launch therefore re-bases the KV slot by
/// handing it that layer's region alone — the body bakes the class's intra-block offsets once —
/// and the pool is the model's whole context whatever its total, with no packing against a region
/// size: the largest allocation is one layer's pools.
///
/// The blocks are numbered class-major (bank 0 is the first class's first layer). Every table's
/// layers are placed through the table's own list, which `per_layer_external_tids` files only at
/// its loop's layer count. A pool no per-layer table names goes in bank 0 after that block, where
/// the unshifted prefix and suffix launches read it. Off the card `pools` is empty and nothing is
/// placed.
///
/// Returns the extra banks' bytes (banks `1..N`; bank 0's are written to `seg_bytes`) and each
/// pool table's bank per iteration, keyed by the table's layer-0 tid.
type KvPoolBanks = (Vec<u64>, std::collections::BTreeMap<u32, Vec<KvBank>>);

/// ⭐ ONE SLOT OF A KV BANK — an offset and the bytes it owns, minted ONLY by [`KvCarve::take`]. A
/// KV placement takes its offset from a slot ([`place_kv_pools`]' `place`), never from a bare
/// integer, so two caches sharing a byte of a bank is unrepresentable: every slot a carve hands out
/// starts where the one before it ended. No public constructor; the fields are private.
#[derive(Clone, Copy, Debug)]
struct KvSlot {
    offset: FlitOffset,
}

/// ⭐ A KV BANK CARVED FRONT TO BACK — the one writer of KV offsets, the KV twin of `SynthAlloc`:
/// each [`Self::take`] hands out the next `bytes` past the last slot (flit-aligned), so the slots of
/// one carve are pairwise disjoint by construction and [`Self::end`] is exactly the bank's extent.
struct KvCarve {
    next: u64,
}

impl KvCarve {
    /// A carve of a bank whose first `start` bytes are already owned.
    const fn from(start: u64) -> Self {
        Self { next: start }
    }

    /// The next slot: `bytes` wide, starting where the last one ended.
    fn take(&mut self, bytes: u64) -> KvSlot {
        let slot = KvSlot {
            offset: FlitOffset::mint(self.next),
        };
        self.next = align128(self.next + bytes);
        slot
    }

    /// The bank's extent: every slot carved, flit-aligned.
    const fn end(&self) -> u64 {
        self.next
    }
}

fn place_kv_pools(
    pools: &[u32],
    per_layer_ext: &[std::collections::BTreeMap<u32, Vec<u32>>],
    size_of: impl Fn(u32) -> Result<u64, SuperDscError>,
    seg_bytes: &mut [u64; 7],
    placements: &mut std::collections::BTreeMap<u32, TensorPlacement>,
) -> Result<KvPoolBanks, SuperDscError> {
    let kv_seg = SegRole::Kv.segment();
    let is_pool: std::collections::BTreeSet<u32> = pools.iter().copied().collect();
    // ⭐ A KV PLACEMENT IS A SLOT'S — its offset is the slot's, never a bare integer. The slot is
    // carved at its table's widest layer (below), so every tensor placed in it fits whole.
    let mut place = |tid: u32, bank: KvBank, slot: KvSlot| -> Result<(), SuperDscError> {
        placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Kv,
                segment: kv_seg,
                bank: bank.get(),
                offset: slot.offset,
                size: size_of(tid)?,
            },
        );
        Ok(())
    };
    let mut bank_bytes: Vec<u64> = Vec::new();
    let mut table_banks: std::collections::BTreeMap<u32, Vec<KvBank>> = Default::default();
    for class in per_layer_ext {
        let tables: Vec<(u32, &Vec<u32>)> = class
            .iter()
            .filter(|(t0, _)| is_pool.contains(t0))
            .map(|(&t0, tids)| (t0, tids))
            .collect();
        let Some(&(_, first)) = tables.first() else {
            continue;
        };
        // Each table's slot is as wide as its widest layer, so no layer's tensor reaches into
        // the next table's slot. ONE carve states the class's block — every bank of the class
        // (one per layer) is that block, so its slots are the same in every bank.
        let mut carve = KvCarve::from(0);
        let mut intra: Vec<KvSlot> = Vec::with_capacity(tables.len());
        for (_, tids) in &tables {
            let widest = tids
                .iter()
                .try_fold(0u64, |w, &t| size_of(t).map(|s| w.max(s)))?;
            intra.push(carve.take(widest));
        }
        let block = carve.end();
        let banks: Vec<KvBank> = (0..first.len())
            .map(|j| KvBank::of_placement((bank_bytes.len() + j) as u32))
            .collect();
        bank_bytes.extend(std::iter::repeat_n(block, banks.len()));
        for ((t0, tids), &slot) in tables.iter().zip(&intra) {
            for (&tid, &bank) in tids.iter().zip(&banks) {
                place(tid, bank, slot)?;
            }
            table_banks.insert(*t0, banks.clone());
        }
    }
    if bank_bytes.is_empty() {
        bank_bytes.push(0);
    }
    let owned: std::collections::BTreeSet<u32> = per_layer_ext
        .iter()
        .flat_map(|class| class.values().flatten().copied())
        .collect();
    // Bank 0's tail continues bank 0's carve: past its block, one slot per unowned pool.
    let mut tail = KvCarve::from(bank_bytes[0]);
    for &tid in pools.iter().filter(|t| !owned.contains(t)) {
        let slot = tail.take(size_of(tid)?);
        place(tid, KvBank::BASE, slot)?;
    }
    bank_bytes[0] = tail.end();
    seg_bytes[kv_seg] = bank_bytes[0];
    Ok((bank_bytes.split_off(1), table_banks))
}

/// ⭐ THE SESSION'S POOLS AT THE BAKE'S PAGES — every pool the layout placed, re-placed by [`place_kv_pools`] at `pages` pages of each pool's own page ([`crate::wiring::KvPool::page_bytes`], its format's), with the KV segment's banks and each table's banks. Each pool's row-outermost arrangement is re-sized with it ([`BundleLayout::resize_row_outermost`]). The row pool (`step`'s, at the bake's pages) is the LAST placement of its segment, so it grows in place at that segment's end; a row pool something sits after is refused. The pools are the KV segment's only tenants, so nothing else moves; a layout that placed no pool (every off-card bake) places none.
pub fn place_kv_pools_at<T: ktir_superdsc::collective::Tp>(
    rolled: &mut RolledSuperDsc<T>,
    // ⭐ EVERY ATTENTION CLASS'S STEP — the pools are the session's, placed ONCE; each class's step
    // brings only its own facts: its batch rule and its own row pool.
    steps: &[crate::wiring::PagedStep],
    pages: crate::pool_pages::PoolPages,
) -> Result<(), SuperDscError> {
    // ⭐ THE BATCH RULE AT THE POOL THE CARD IS GIVEN ([`scratchy_triton_splice::chunk_fits_pool`]),
    // for every class's step: the splice states the rule at the context's pool and the bake's pool
    // may hold fewer pages, so the pool the card is given is the one it is stated over here.
    for step in steps {
        if let Some(chunking) = step.batch()
            && !scratchy_triton_splice::chunk_fits_pool(&chunking, pages.get())
        {
            return Err(SuperDscError(format!(
                "a {}-sequence decode batch gathers {} page(s) a chunk, and the bake's KV pool \
                 holds {} — a gather of the whole pool faults the card (torch-spyre#4033)",
                step.rows(),
                chunking.entries(),
                pages.get()
            )));
        }
    }
    let RolledSuperDsc {
        layout,
        per_layer_ext,
        kv_pools,
        ..
    } = rolled;
    let placed: Vec<crate::wiring::KvPool> = kv_pools
        .iter()
        .copied()
        .filter(|p| {
            layout
                .placements
                .get(&p.tid)
                .is_some_and(|pl| matches!(pl.role, SegRole::Kv))
        })
        .collect();
    let tids: Vec<u32> = placed.iter().map(|p| p.tid).collect();
    let (kv_bank_bytes, kv_block_banks) = place_kv_pools(
        &tids,
        per_layer_ext,
        |tid| {
            placed
                .iter()
                .find(|p| p.tid == tid)
                .map(|p| u64::from(pages.get()) * p.page_bytes())
                .ok_or_else(|| {
                    SuperDscError(format!(
                        "t{tid}: a KV pool table names it at a layer, but the tape states no pool of it"
                    ))
                })
        },
        &mut layout.segment_bytes,
        &mut layout.placements,
    )?;
    layout.kv_bank_bytes = kv_bank_bytes;
    layout.kv_block_banks = kv_block_banks;
    for &tid in &tids {
        layout.resize_row_outermost(tid)?;
    }
    // Each class's own row pool, grown to the bake's pages where its attention reads one.
    for step in steps.iter().filter(|s| s.reads_kv_row_pool()) {
        let Some(p) = layout.placements.get_mut(&step.kv_row_pool()) else {
            continue;
        };
        if align128(p.offset.get() + p.size) != layout.segment_bytes[p.segment] {
            return Err(SuperDscError(format!(
                "t{}: the row pool ends at {} of seg{}, which runs to {} — it grows in place only as \
                 its segment's last placement",
                p.tid,
                align128(p.offset.get() + p.size),
                p.segment,
                layout.segment_bytes[p.segment]
            )));
        }
        p.size = step.card_kv_row_pool_bytes();
        layout.segment_bytes[p.segment] = align128(p.offset.get() + p.size);
    }
    Ok(())
}

/// ⭐ A ROLLED BODY'S PER-LAYER TWINS — `twin tid → representative tid`: for every body `Compute`
/// of the re-rolled tape, the output tensor of each of its per-layer copies
/// (`Compute::per_layer_out[v]`, `v ≥ 1`) mapped to the output of copy 0 (the representative the body
/// is lowered from). A launch of a rolled body shifts only the weight and KV segments, so every
/// launch reads and writes its representative's intermediates; a twin is never addressed, and its
/// placement IS its representative's ([`compute_bundle_layout`]). Empty for a tape with no layer loop.
pub(crate) fn per_layer_output_twins<F: RopeForm>(
    tape: &scratchy_subtile::subtile_tape::SubtileTape,
    ir: &SubtileIR<F>,
) -> std::collections::BTreeMap<u32, u32> {
    use scratchy_subtile::subtile_tape::Instr;
    let out = |n: &scratchy_subtile::subtile_ir::SubtileId| {
        ir.nodes[n.index()].output.tensor.index() as u32
    };
    let mut twins = std::collections::BTreeMap::new();
    for instr in tape.instrs() {
        if let Instr::Compute {
            node,
            per_layer_out,
            ..
        } = instr
        {
            let rep = out(node);
            for copy in per_layer_out.iter().skip(1) {
                let twin = out(copy);
                if twin != rep {
                    twins.insert(twin, rep);
                }
            }
        }
    }
    twins
}

/// ⭐ THE PER-LAYER EXTERNAL TID CLASSES, READ OFF THE RE-ROLLED TAPE **BEFORE** ANY PLACEMENT
/// EXISTS — one `Vec<u32>` per repeating weight/KV tensor, indexed by layer.
///
/// ⛔ THIS IS WHY IT IS A PRE-PASS AND NOT PART OF THE WALK. The walk that emits the body collects
/// the same fact (`ComputeInput::External::per_layer`), but it collects it while BAKING addresses —
/// far too late for the layout to use it. And the layout is exactly what needs it: a weight BANK
/// boundary may only fall on a LAYER boundary (a launch has one base per segment, so a launch that
/// straddled two banks would be inexpressible), so `compute_bundle_layout` cannot decide banks
/// without knowing which tids are the same tensor in different layers.
///
/// The walk is fed FROM here rather than re-deriving it, so the fact is collected once: the
/// `External` arm downstream extends this map, it does not rebuild it.
/// `pub(crate)` for the SPLIT and nothing else: the caller is the rolled entry point, which now
/// lives in [`crate::lower_subtile_tape_to_ktir`]. Same visibility widening `lower_one_node` took.
pub(crate) fn per_layer_external_tids(
    tape: &scratchy_subtile::subtile_tape::SubtileTape,
) -> Vec<std::collections::BTreeMap<u32, Vec<u32>>> {
    use scratchy_subtile::subtile_tape::{ComputeInput, Instr, LoopBound};
    // ── ONE MAP PER LOOP (attention class), with the loop's OWN iteration count ──
    // A class-split roll's sibling loops carry different-length per-layer tables: gemma-4's
    // sliding body and its global body carry different layer counts, so a table's LENGTH names
    // the only loop it can belong to. Keying on ONE `iters` (the single-class shape this
    // pre-pass had before classes existed) drops every table of the "wrong" length — the layout
    // would then pack those layers as unshared weights, silently. The loop ranges are re-derived
    // here exactly as the lowering walk derives them, so the two never disagree about a class's
    // extent.
    let instrs = tape.instrs();
    let mut loops: Vec<(std::ops::Range<usize>, u32)> = Vec::new();
    {
        let mut open: Option<(usize, u32)> = None;
        for (i, instr) in instrs.iter().enumerate() {
            match instr {
                Instr::OpenLoop { bound, .. } => {
                    debug_assert!(
                        open.is_none(),
                        "the TapeBuilder typestate forbids nested loops"
                    );
                    if let LoopBound::Const(it) = bound {
                        open = Some((i, *it));
                    }
                }
                Instr::CloseLoop { .. } => {
                    if let Some((o, it)) = open.take() {
                        loops.push((o + 1..i, it));
                    }
                }
                _ => {}
            }
        }
    }
    let any_iters: u32 = loops.iter().map(|(_, it)| *it).max().unwrap_or(0);
    if any_iters < 2 {
        return Vec::new(); // nothing repeats: no layer structure, so no banking is expressible
    }
    // A loop's instrs may be indices into the WHOLE tape, so walk instrs once and file each
    // External table under the loop whose `iters` its length names — the only loop it can belong
    // to. (Two sibling loops of the SAME iters share per-layer tables by `tensor` id; the entry is
    // first-wins keyed on that id, and a table's owning body is re-derived downstream from the
    // walk's own body ranges, not from this map.)
    let mut out: Vec<std::collections::BTreeMap<u32, Vec<u32>>> =
        vec![Default::default(); loops.len()];
    for (li, (range, iters)) in loops.iter().enumerate() {
        if *iters < 2 {
            continue;
        }
        for instr in &instrs[range.clone()] {
            if let Instr::Compute { inputs, .. } = instr {
                for ci in inputs.iter() {
                    if let ComputeInput::External {
                        tensor,
                        per_layer: pl,
                        ..
                    } = ci
                        && pl.len() as u32 == *iters
                    {
                        out[li]
                            .entry(tensor.index() as u32)
                            .or_insert_with(|| pl.iter().map(|t| t.index() as u32).collect());
                    }
                }
            }
        }
    }
    out
}

/// ⭐⭐⭐ THE WEIGHT SEGMENT AS A **BANK** OF DEVICE REGIONS — what lifts the 16 GiB ceiling on a
/// model's weights, and the one pass that ever sets [`TensorPlacement::bank`].
///
/// A segment is ONE `FlexAllocator` allocation served from ONE region, and a region is
/// [`bundle::MAX_SEGMENT_BYTES`]; the same 16 GiB is the addressing stride (`SEGMENT_OFFSETS`). That
/// bounded the WEIGHTS of any model at 16 GiB — fp16 dense topped out near 8B — and no segment slot
/// is free to take a second one (0 intermediates, 1 weights, 2 KV, 3 activations, 4 logits, 5+6
/// intermediate COLORS, all occupied; taking a colour is what the `WeightOverflow = 5` attempt got
/// wrong).
///
/// ⭐ BUT 16 GiB IS A LIMIT ON BYTES PER REGION, NOT ON ADDRESSES PER SEGMENT. The rolled body bakes
/// only LAYER 0's offsets and reaches layer `v` by advancing the base it is handed
/// (`off[SEG_WEIGHT] = v·weight_stride`), and `tensor_allocs` is positional per launch with no
/// segment identity in a `DevAddr`. So layer `v` can be handed a DIFFERENT REGION in slot 1 with the
/// same descriptors — the weight segment becomes N regions, and the ceiling becomes N × 16 GiB.
///
/// ⛔ THREE RULES, EACH ONE A FAILURE MODE THAT IS SILENT IF IT IS NOT CHECKED HERE:
///
///  1. **A launch has ONE base per segment**, so a bank boundary may only fall on a LAYER boundary —
///     `lpb` whole layers per bank. A launch straddling two banks cannot be expressed at all.
///  2. **Every layer must keep the SAME intra-layer offsets**, because ONE baked body serves all of
///     them. This pass therefore only ever SUBTRACTS a whole number of layer strides from an
///     existing offset; it never repacks a layer, so `weight_stride` and every relative address
///     survive untouched.
///  3. **The non-per-layer weights go in ONE bank together.** The suffix reads the final norm AND
///     the lm_head; if those two landed in different banks the suffix would be inexpressible. That
///     is the defect the seg6 tail spill hid: it moved only as many trailing tensors as it took to
///     fit, which for granite-3.1-8b-fp16 was the embedding alone, leaving the final norm behind.
///
/// A bank is ALIASABLE, which is the second half of the payoff: it holds only weights, placed
/// identically in every bundle, so `alias_seg_from`'s size + placement equality checks pass and every
/// borrowing session SHARES the owner's regions. The spill slot could not be aliased (its co-tenant
/// intermediate colour is m-dependent), so each of granite-3.1-8b-fp16's 27–28 sessions needed its
/// own 419,430,400 B COPY of the tail — 10.5 GiB of device memory and ~7.6 s of the 25.2 s load.
///
/// Returns the extents of banks `1..N` (empty ⇒ one bank ⇒ nothing moved, and every model whose
/// weights already fit is byte-identical, including its `seg_bytes`).
fn bank_weight_segment(
    placements: &mut std::collections::BTreeMap<u32, TensorPlacement>,
    seg_bytes: &mut [u64; 7],
    per_layer_ext: &[std::collections::BTreeMap<u32, Vec<u32>>],
) -> Result<Vec<u64>, SuperDscError> {
    let w_seg = SegRole::Weight.segment();
    if seg_bytes[w_seg] <= bundle::MAX_SEGMENT_BYTES {
        return Ok(Vec::new()); // the overwhelming case: one region holds every weight.
    }
    // ── The per-layer WEIGHT classes, ONE LIST PER ATTENTION CLASS ──
    // Only classes whose layer-0 tid is a WEIGHT in this segment: `per_layer_ext` also carries the
    // KV caches (seg2), which have their own stride and their own segment.
    //
    // ⭐ THE LISTS KEEP THEIR CLASS BOUNDARIES. A hybrid model's classes have different layer
    // counts AND different per-layer strides (gemma-4's sliding and global layers pack different
    // weight blocks), so the old "every class agrees on the layer count / one stride" preconditions
    // are exactly what a hybrid model violates. The unit of banking is the (class, iteration)
    // launch, not the bare layer index: a bank boundary must fall on one, because one launch has
    // one base per segment. The launch-table proof downstream (`lower_subtile_tape_to_ktir`) holds
    // every placement to the table this pass produces, so a wrong split dies at cargo build.
    let classes: Vec<Vec<Vec<u32>>> = per_layer_ext
        .iter()
        .map(|m| {
            m.values()
                .filter(|tids| {
                    tids.first().is_some_and(|t0| {
                        placements.get(t0).is_some_and(|p| {
                            p.segment == w_seg && matches!(p.role, SegRole::Weight)
                        })
                    })
                })
                .cloned()
                .collect()
        })
        .collect();
    if classes.iter().all(|c| c.is_empty()) {
        return Err(SuperDscError(format!(
            "seg{w_seg} packs {} B, {} B past the {} B one device region can hold, and the tape has \
             NO per-layer weight classes — so there is no layer boundary to split the segment on. \
             Banking a weight segment needs the re-rolled layer loop; an unrolled bundle this large \
             cannot be addressed.",
            seg_bytes[w_seg],
            seg_bytes[w_seg] - bundle::MAX_SEGMENT_BYTES,
            bundle::MAX_SEGMENT_BYTES,
        )));
    }
    // ⭐ THE PACKING ORDER IS THE TRUE LAYER ORDER — classes were packed CONSECUTIVELY, class by
    // class, by the source loop. Banking walks every class's every layer in OFFSET order of that
    // class's layer-0 placements, packs banks greedily to just under the cap, and RE-BASES each
    // (class, iteration) so the launch table's per-launch shifts stay small. One constraint only:
    // all of a launch's weights land in ONE bank, which greedy whole-launch packing guarantees and
    // the launch-table proof re-checks.
    // ⭐ SPAN FACTS TAKE THE MAP AS A PARAMETER, not a capture: a capturing closure would hold the
    // immutable borrow across the re-placement's `get_mut`, and pre-copying every launch's span into
    // a side table would duplicate the walk. The map is threaded explicitly instead.
    let off_of = |m: &std::collections::BTreeMap<u32, TensorPlacement>, t: &u32| -> Option<u64> {
        m.get(t).map(|p| p.offset.get())
    };
    // Every launch, as the tid list it must keep together: one per (class, iteration), in the
    // class's own iteration order — each class's launches together.
    let mut class_launches: Vec<Vec<Vec<u32>>> = Vec::new();
    for class in &classes {
        let iters = class.iter().map(|c| c.len()).max().unwrap_or(0);
        if class.iter().any(|c| c.len() != iters) {
            return Err(SuperDscError(
                "bank_weight_segment: one class's per-layer weights disagree on that class's \
                 layer count — the class's own layer boundary is not well defined"
                    .into(),
            ));
        }
        class_launches.push(
            (0..iters)
                .map(|v| class.iter().map(|c| c[v]).collect())
                .collect(),
        );
    }
    let launches: Vec<&[u32]> = class_launches.iter().flatten().map(Vec::as_slice).collect();
    // ⭐ THE REAL PRECONDITION IS *SHIFT AGREEMENT*, NOT A UNIFORM STRIDE. The baked body bakes
    // iteration-0 addresses and the launch table carries ONE `(bank, offset)` per launch, so what
    // must hold is: within a class, `placement_i(t) − placement_0(t)` is the SAME number for every
    // table `t` — every tensor of the class moves by the one shift the launch entry names. A hybrid
    // model's source pack interleaves the classes (gemma-4 packs each 6-layer cell as sliding block
    // + global block, so the GLOBAL class's inter-iteration stride alternates 473,992,192 /
    // 985,470,976 B), which is FINE: the stride varying across iterations is exactly what the
    // per-launch table absorbs. What is NOT fine — and is refused here — is two tables of one class
    // disagreeing about iteration i's shift, because no single launch entry could name both.
    for class in &classes {
        let Some(first) = class.first() else { continue };
        let shifts: Vec<u64> = first
            .iter()
            .map(|t| off_of(placements, t))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                SuperDscError("bank_weight_segment: a per-layer weight has no placement".into())
            })?;
        // `shifts[i] − shifts[0]` is iteration i's shift as the FIRST table lives it; every other
        // table must move its OWN layer-0 offset by exactly that same shift.
        for c in class {
            let Some(base) = off_of(placements, &c[0]) else {
                return Err(SuperDscError(
                    "bank_weight_segment: a per-layer weight has no placement".into(),
                ));
            };
            for (i, t) in c.iter().enumerate() {
                let Some(o) = off_of(placements, t) else {
                    return Err(SuperDscError(
                        "bank_weight_segment: a per-layer weight has no placement".into(),
                    ));
                };
                let want = shifts[i].wrapping_sub(shifts[0]);
                let got = o.wrapping_sub(base);
                if got != want {
                    return Err(SuperDscError(format!(
                        "bank_weight_segment: two tables of one weight class disagree on layer \
                         {i}'s shift ({want} vs {got} B). The baked body carries iteration-0 \
                         addresses and the launch table carries ONE shift per launch, so a class \
                         whose tables shift differently cannot be addressed by any launch table."
                    )));
                }
            }
        }
    }
    // ── Re-place: greedy whole-launch packing into banks, everything else into the tail bank ──
    // Each launch is a RIGID BLOCK: it keeps its intra-launch relative offsets (the baked body's
    // addresses are those relatives plus the launch entry's base) and is re-seated at `cur_end` of
    // the current bank, contiguously with the launches before it — no holes, so a bank's byte total
    // is just where `cur_end` stops.
    //
    // ⭐ A LAUNCH SHIFT IS A NON-NEGATIVE OFFSET INTO ITS BANK. The baked body addresses iteration 0's
    // seats and a launch hands the slot its bank's base advanced by `seat_j − seat_0`
    // (`lower_subtile_tape_to_ktir`'s launch table), a window that must begin inside the bank's own
    // region — so every launch of a class sits at or above the class's iteration-0 seat. A class
    // that fits the rest of the current bank does, seated in order; one that does not begins a
    // fresh bank at 0, so its iteration 0 is the lowest seat of every bank it fills. A bank's bytes
    // are what it holds, so the fresh bank costs no device memory.
    //
    // Read every offset BEFORE any mutation: the reads borrow the map immutably and the
    // re-placement below needs it mutably.
    let mut bank_bytes: Vec<u64> = vec![0u64];
    let mut cur_bank = 0usize;
    let mut cur_end = 0u64;
    for class in &class_launches {
        let class_seats = class
            .iter()
            .map(|launch| LaunchSeats::of(placements, launch))
            .collect::<Result<Vec<_>, _>>()?;
        let class_span: u64 = class_seats.iter().map(|s| s.span).sum();
        if cur_end > 0 && cur_end + class_span > bundle::MAX_SEGMENT_BYTES {
            bank_bytes.push(0);
            cur_bank += 1;
            cur_end = 0;
        }
        for LaunchSeats { offs, lo, span } in class_seats {
            if cur_end + span > bundle::MAX_SEGMENT_BYTES {
                // Open the next bank at 0 — a launch never straddles.
                bank_bytes.push(0);
                cur_bank += 1;
                cur_end = 0;
            }
            for (t, o) in &offs {
                let p = placements.get_mut(t).expect("tid came from this map");
                p.bank = cur_bank as u32;
                p.offset = FlitOffset::mint(*o - lo + cur_end);
            }
            cur_end += span;
            bank_bytes[cur_bank] = cur_end;
        }
    }
    // The non-per-layer weights (the head that sorted before layer 0, the final norm, the lm_head /
    // tied embedding) share ONE bank: the last layer bank if they fit in it, else a bank of their
    // own. Sharing costs nothing and saves a region; what matters is that they are TOGETHER, so the
    // suffix — which reads the norm and the lm_head in one launch — needs exactly one base.
    let launched: std::collections::BTreeSet<u32> =
        launches.iter().flat_map(|l| l.iter()).copied().collect();
    let mut tail: Vec<u32> = placements
        .values()
        .filter(|p| {
            p.segment == w_seg && matches!(p.role, SegRole::Weight) && !launched.contains(&p.tid)
        })
        .map(|p| p.tid)
        .collect();
    tail.sort_by_key(|t| placements[t].offset); // keep the packed order the tape produced
    let tail_len: u64 = tail
        .iter()
        .fold(0u64, |acc, t| align128(acc + placements[t].size));
    // An empty tail needs no room, so it "fits" the last layer bank trivially — one condition, not
    // two arms that happen to agree.
    let tail_bank = if tail.is_empty()
        || align128(bank_bytes[bank_bytes.len() - 1]) + tail_len <= bundle::MAX_SEGMENT_BYTES
    {
        bank_bytes.len() - 1
    } else {
        bank_bytes.push(0);
        bank_bytes.len() - 1
    };
    let mut cur = align128(bank_bytes[tail_bank]);
    for tid in &tail {
        let p = placements.get_mut(tid).expect("tid came from this map");
        p.bank = tail_bank as u32;
        p.offset = FlitOffset::mint(cur);
        cur = align128(cur + p.size);
        bank_bytes[tail_bank] = cur;
    }
    // ── Prove every bank is allocatable BEFORE anything is baked ──
    for (b, &bytes) in bank_bytes.iter().enumerate() {
        if bytes > bundle::MAX_SEGMENT_BYTES {
            return Err(SuperDscError(format!(
                "bank_weight_segment: weight bank {b} packs {bytes} B, {} B past the {} B one \
                 device region can hold ({} launch(es), {} bank(s)).",
                bytes - bundle::MAX_SEGMENT_BYTES,
                bundle::MAX_SEGMENT_BYTES,
                launches.len(),
                bank_bytes.len(),
            )));
        }
    }
    seg_bytes[w_seg] = bank_bytes[0];
    Ok(bank_bytes[1..].to_vec())
}

/// One launch's weights as packed before it is re-seated: each tid's offset, the lowest of them and
/// the flit-aligned span from it to the end of the highest.
struct LaunchSeats {
    offs: Vec<(u32, u64)>,
    lo: u64,
    span: u64,
}

impl LaunchSeats {
    fn of(
        m: &std::collections::BTreeMap<u32, TensorPlacement>,
        launch: &[u32],
    ) -> Result<LaunchSeats, SuperDscError> {
        let offs: Vec<(u32, u64, u64)> = launch
            .iter()
            .map(|&t| {
                let p = m.get(&t).expect("tid came from this map");
                (t, p.offset.get(), p.size)
            })
            .collect();
        let lo = offs.iter().map(|(_, o, _)| *o).min().unwrap_or(0);
        let hi = offs
            .iter()
            .map(|(_, o, s)| align128(o + s))
            .max()
            .unwrap_or(0);
        let span = align128(hi.saturating_sub(lo));
        if span > bundle::MAX_SEGMENT_BYTES {
            return Err(SuperDscError(format!(
                "bank_weight_segment: ONE layer's weights span {span} B, past the {} B a single \
                 device region can hold. A bank boundary can only fall on a layer boundary, so \
                 this model cannot be addressed by advancing a per-layer base — it needs the layer \
                 itself split, which the rolled body cannot express.",
                bundle::MAX_SEGMENT_BYTES,
            )));
        }
        Ok(LaunchSeats {
            offs: offs.iter().map(|&(t, o, _)| (t, o)).collect(),
            lo,
            span,
        })
    }
}

/// The deterministic synthetic source value for BOTH legs of the numeric gate — the golden
/// buffers and the probe sources stage through this ONE function, so the two legs cannot
/// drift. `id` = source tid, `j` = element index.
///
/// ⭐ A HASH, NOT MODULUS ARITHMETIC — the probe network's RANK is the gate's own
/// signal-to-noise, and the old law had none. `((id·131 + j·7) % 197)/197 − 0.5` is a
/// phase-shifted period-197 sawtooth down every row (7 is invertible mod 197), so EVERY
/// weight it synthesizes has rank ≤ 197 — including the 3840×15360 MLP projections — and a
/// zero-mean sawtooth's branch outputs cancel toward zero, leaving rounding noise to
/// dominate what a sandwich-norm arch (gemma-4's post-attention / post-feedforward
/// layernorms) then renormalizes back to unit RMS before the residual add: the probe
/// amplifies its own rounding, measured on gemma-4-12b as a 0.02 floor doubling per layer
/// to O(1) by L23 while granite (pre-norm only) stays flat at 0.0152. A splitmix-style
/// avalanche over `(id, j)` holds no linear recurrence across rows or columns — the
/// synthesized weights are full-rank w.h.p., branch outputs keep real-activation magnitudes,
/// and the floor the gate measures is the EMULATOR's, not the probe's. The output range is
/// the old law's own ±0.05, so every magnitude-calibrated consumer (FP8_SYNTH_SCALE, the
/// payload normalizer, the fold scales) keeps its meaning; the rope sources still stage at
/// their period-`half` contract by calling with `j % half`, which this law satisfies
/// exactly (same `j % half` ⇒ same value).
#[inline]
pub fn dbg_synth_val(id: usize, j: usize) -> f32 {
    let mut z = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // 24 bits — f32's own mantissa width — mapped to [−0.05, 0.05), the old law's range.
    ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
}

/// ⭐ THE ROPE COS/SIN SOURCES' STAGING PERIOD — the runtime contract BOTH legs of
/// the numeric gate must stage identically, or the gate convicts its own probe.
/// The bridge tiles the model's `[m, hd]` table across heads into the `[m, total]`
/// source (the splice kernel reads per-head rows `src[h·hd + d]`), and real tables
/// are half-duplicated (`cos[d+half] == cos[d]`, the reference's own second-half
/// read) — together a PERIOD-`head_dim/2` table, under which the reference's flat
/// read `src[d]` and the kernel's per-head read see the SAME values. Flat synth
/// noise breaks that equality: the first rope op then diverges over its whole
/// tensor (heads ≥ 1 read different entries) and every downstream observable
/// inherits it — measured on gemma-4-12b as 716/738 observables refusing at rel
/// 1.2-1.9, head 0's first half the only agreeing run (`h·hd + d == d` at h=0,
/// d<half — an index collision, not a pass). Keyed by source tid; a tid shared by
/// rope nodes of different `head_dim` would be an IR inconsistency (the bridge
/// memoizes tables by `(cols, local)`, so one tid is one `(width, hd)` table).
pub fn rope_table_periods<F: RopeForm>(ir: &SubtileIR<F>) -> std::collections::HashMap<u32, usize> {
    ir.nodes
        .iter()
        .filter_map(|n| n.op.rope_head_dim().map(|d| (n, d.get() as usize / 2)))
        .flat_map(|(n, half)| {
            n.inputs[1..3]
                .iter()
                .map(move |inp| (inp.tensor.index() as u32, half))
        })
        .collect()
}

/// Each rope sin source's device form, keyed by its tid: the table its rotate reads
/// (`RotateHalf::sin_table`). The device leg stages this form; the golden reads the logical table;
/// `SinTable::sign_heads` is the only transform between them.
pub fn rope_sin_tables<F: RopeForm>(
    ir: &SubtileIR<F>,
) -> Result<std::collections::HashMap<u32, RopeSinTable>, String> {
    use ktir_superdsc::sdsc_abstract::{HeadWidth, Lanes, RotateHalf};
    ir.nodes
        .iter()
        .filter_map(|n| n.op.rope_head_dim().map(|d| (n, d.get())))
        .map(|(n, hd)| {
            let table = HeadWidth::try_whole_sticks(hd)
                .and_then(|w| RotateHalf::of(w, Lanes::FP16))
                .map(|r| r.sin_table())
                .ok_or_else(|| {
                    format!(
                        "numeric gate: a rope at head_dim {hd} has no factored rotate-half form, \
                         so no device table exists for its sin source"
                    )
                })?;
            Ok((n.inputs[2].tensor.index() as u32, table))
        })
        .collect()
}

/// A rope sin source's derived table form ([`rope_sin_tables`]).
pub type RopeSinTable =
    ktir_superdsc::sdsc_abstract::SinTable<Vec<ktir_superdsc::sdsc_abstract::RotSign>>;

/// The fp8 payload's synth normalizer — see the payload arm of the gate's weights
/// loop: codes at `synth × C` (e4m3 normals), the magnitude `1/C` riding the
/// ws row, so the dequant meets the reference product at the grid's own ~3%
/// floor instead of the 10-25% subnormal one. File scope because BOTH halves
/// state it: the gate's staging bytes and the golden's e4m3 round trip.
const FP8_SYNTH_SCALE: f32 = 512.0;

/// The prefill rope rows, by the runtime's own law: row r is position r's
/// table — `rope_cos_sin_kind((start + r))` at start == 0, the first chunk
/// this rung exists for — tiled across heads to the source's full width, the
/// same two calls the worker's emu forward binds (`forward_chunk`). ⭐ ONE
/// LAW, BOTH LEGS: `numeric_gate` feeds this product to the emulator's probe
/// binds AND to the golden's source buffers (`eval_golden_buffers`), so a
/// staging defect cannot hide on one side only (measured: staging real rows
/// into the emulator alone refused EVERY layer's RopeRotate/RopeAppend at
/// local ~25 — the golden was still rotating by the period-half synth while
/// the emulator rotated by the real tables). Real per-position rows are what
/// make a row-misaligned kernel DIVERGE; the periodic synth both legs share
/// at decode (one-row tables, where the two laws agree by construction)
/// would hide it on both sides.
pub fn staged_rope_rows<F: RopeForm>(
    ir: &SubtileIR<F>,
    rotary_cos: &[(u32, crate::wiring::RotaryKind)],
    rotary_sin: &[(u32, crate::wiring::RotaryKind)],
    // Row `r` rotates at position `start + r` (`StepRows::pos`); the pad clamp is chunk-relative
    // (`StepRows::live`).
    start: u32,
) -> Result<std::collections::HashMap<u32, Vec<f32>>, String> {
    let rope_table_half = rope_table_periods(ir);
    let mut out = std::collections::HashMap::new();
    for (classes, want_cos) in [(rotary_cos, true), (rotary_sin, false)] {
        for &(tid, kind) in classes {
            // The class the WIRING names must be the class the tape's rope ops
            // read, or the staged table is the wrong law entirely.
            if let Some(&half) = rope_table_half.get(&tid)
                && kind.head_dim() as usize != 2 * half
            {
                return Err(format!(
                    "prefill gate: cos/sin source t{tid} carries rotary class hd {} but the \
                     rope ops reading it state head_dim {} — the wiring and the tape disagree",
                    kind.head_dim(),
                    2 * half
                ));
            }
            let t = ir.tensors[tid as usize];
            let (rows, cols) = (t.rows.len() as usize, t.cols.len() as usize);
            let chd = kind.head_dim() as usize;
            let mut buf = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let (c, s) = crate::manifest::rope_cos_sin_kind(start + r as u32, kind);
                let row =
                    crate::forward_tape::tile_rotary_row(if want_cos { &c } else { &s }, cols, chd);
                buf[r * cols..(r + 1) * cols].copy_from_slice(&row);
            }
            out.insert(tid, buf);
        }
    }
    Ok(out)
}

/// The synth weight staging — ONE product, THREE consumers: the emulator's
/// resident bytes (`new_multi` moves them in) and the reference legs' per-node
/// materialization ([`StagedWeightView`]). The staged bytes ARE the round trip
/// the reference used to re-derive per node — an fp8 payload's codes are
/// `e4m3(synth · FP8_SYNTH_SCALE)`, so decoding a code through the e4m3 table
/// is bit-identical to round-tripping the synth value it was minted from; an
/// f16 weight's bytes are its folded image — so a staging defect cannot hide
/// on one leg only. `only` filters the staged set (the covering-depth slice
/// stages just the weights the kept launches read); `None` stages everything.
pub(crate) struct StagedWeights {
    pub bytes: Vec<(usize, Vec<u8>, scratchy_tensors::DType, Vec<usize>)>,
    /// The GEMM weights — staged in the on-disk `[cols, rows]` order the
    /// kernel's transpose-B indexing maps read (the manifest's own
    /// `gemm_weight` law; see `numeric_gate`'s staging block for the
    /// measured cost of binding the logical order instead).
    pub gemm: std::collections::HashSet<u32>,
    /// The fp8 scale rows — never materialized by the reference (`eval_node`
    /// ignores the ws row; its multiplier rides the fold lists' `ws_eff`).
    pub scale_rows: std::collections::HashSet<u32>,
}

impl StagedWeights {
    /// The reference legs' zero-copy window over this staging. The window owns
    /// no load-consts (`&[]`): the synth-weight staging never minted any, and
    /// the gate's own view — the one that judges a bundle with load-consts —
    /// states them separately (see [`StagedWeightView::load_consts`]).
    pub(crate) fn view(&self) -> StagedWeightView<'_> {
        StagedWeightView {
            bytes: &self.bytes,
            gemm: &self.gemm,
            scale_rows: &self.scale_rows,
            load_consts: &[],
        }
    }
}

/// The reference legs' window over the staged bytes: the golden and the
/// teacher-forced walk materialize a node's weight operands from the SAME
/// product the emulator binds, per node and transiently — each weight is read
/// by exactly one node, so the reference holds no weight f32 beyond the node
/// it is evaluating (the full-depth staging of every weight as f32 was the
/// gate's memory bomb: ~96 GB for the 12b).
pub(crate) struct StagedWeightView<'a> {
    pub bytes: &'a [(usize, Vec<u8>, scratchy_tensors::DType, Vec<usize>)],
    pub gemm: &'a std::collections::HashSet<u32>,
    pub scale_rows: &'a std::collections::HashSet<u32>,
    /// The load-time constants — the SAME `(tid, kind)` list the worker's
    /// `bind_load_consts` stages. ⛔ DELIBERATELY NOT part of `bytes`: a weight
    /// is a source whose bytes ARE its value (the per-node `materialize`
    /// substitutes them at every read), while a load-const whose tid is a
    /// graph OUTPUT stages that output's INITIAL bytes — the ops overwrite
    /// them wherever they compute — so the reference legs take them through
    /// [`Self::stage_load_consts`] at buffer init instead, never through the
    /// read-time channel. Each entry is already BUILT (`LoadConst::build`) for
    /// the rank the probe stages — a chained head's tables are its rank's
    /// vocabulary block — so the view carries no rank of its own.
    pub load_consts: &'a [BuiltConst],
}

/// One load-time constant, built for its staging rank: `(tid, bytes, dtype)`.
pub(crate) type BuiltConst = (u32, Vec<u8>, scratchy_tensors::DType);

impl StagedWeightView<'_> {
    /// The f32 image of staged weight `tid` in the LOGICAL `[rows, cols]`
    /// order `eval_node` reads — `None` for anything the reference does not
    /// materialize: a non-weight, a weight the covering filter dropped, or a
    /// scale row (never read; the fold lists carry its multiplier).
    fn materialize(&self, tid: usize, rows: usize, cols: usize) -> Option<Vec<f32>> {
        if self.scale_rows.contains(&(tid as u32)) {
            return None;
        }
        let (_, bytes, dt, _) = self.bytes.iter().find(|(t, ..)| *t == tid)?;
        let gemm = self.gemm.contains(&(tid as u32));
        let n = rows * cols;
        let fp8 = matches!(dt, scratchy_tensors::DType::Fp8E4m3);
        let decode = |e: usize| {
            if fp8 {
                ktir_core::codec::e4m3_to_f32(bytes[e])
            } else {
                ktir_core::codec::f16_bits_to_f32(u16::from_le_bytes([
                    bytes[e * 2],
                    bytes[e * 2 + 1],
                ]))
            }
        };
        // The image in row ranges, one per core: the reference is otherwise single-threaded,
        // and a weight's decode is its largest cost. A GEMM weight's `[cols, rows]` →
        // `[rows, cols]` transpose goes in square blocks within each range: a row-by-row walk
        // reads the source at a stride of `rows` elements, a cache miss per element.
        const BLOCK: usize = 64;
        let mut out = vec![0f32; n];
        if n == 0 {
            return Some(out);
        }
        let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
        let range_rows = rows.div_ceil(cores);
        let decode = &decode;
        std::thread::scope(|scope| {
            for (r, range) in out.chunks_mut(range_rows * cols).enumerate() {
                let row0 = r * range_rows;
                scope.spawn(move || {
                    let range_len = range.len() / cols;
                    if !gemm {
                        for (e, v) in range.iter_mut().enumerate() {
                            *v = decode(row0 * cols + e);
                        }
                        return;
                    }
                    for j0 in (0..cols).step_by(BLOCK) {
                        for l0 in (0..range_len).step_by(BLOCK) {
                            for j in j0..(j0 + BLOCK).min(cols) {
                                for l in l0..(l0 + BLOCK).min(range_len) {
                                    range[l * cols + j] = decode(j * rows + row0 + l);
                                }
                            }
                        }
                    }
                });
            }
        });
        Some(out)
    }

    /// ⭐ THE LOAD-CONSTS, STATED AS INITIAL BYTES — the reference legs'
    /// statement of the worker's own `bind_load_consts` staging: the worker
    /// writes each entry's built bytes at its tid's stick BEFORE the programs
    /// run, and the programs overwrite whatever they compute, so the reference
    /// writes the f32 image of the SAME builder's bytes (`LoadConst::build`,
    /// the one derivation both legs call) into `bufs[tid]` once at buffer init
    /// and lets the node walk overwrite it the same way. ⛔ NOT the
    /// `bytes`/`materialize` channel — that substitutes a weight's bytes at
    /// every READ, and an OUTPUT-tid entry reaching it would replace the
    /// computed product with its own initial bytes at every consumer
    /// (measured: the argmax mint's widened row read back as its staged
    /// zeros, golden idx 0 against a true argmax of 12358 on both legs).
    /// `floor` skips entries below it: the teacher-forced walk relays its
    /// source slots from the golden per node, so only its non-source buffers
    /// take initial bytes here; the golden passes 0. An entry whose buffer the
    /// covering slice left unallocated is skipped with it — nothing bound
    /// reads it.
    pub(crate) fn stage_load_consts(&self, bufs: &mut [Vec<f32>], floor: usize) {
        for (tid, bytes, dt) in self.load_consts {
            let (tid, dt) = (*tid, *dt);
            let i = tid as usize;
            if i < floor || i >= bufs.len() || bufs[i].is_empty() {
                continue;
            }
            let vals: Vec<f32> = match dt {
                scratchy_tensors::DType::F16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| half::f16::from_le_bytes(*p).to_f32())
                    .collect(),
                scratchy_tensors::DType::F32 => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| f32::from_le_bytes(*p))
                    .collect(),
                // The i32 hash/fold constants, as value images. INEXACT past
                // 2^24 by construction (f32 cannot hold the spellings) and
                // INERT: the host reference's Sample arm states its own
                // constants and reads only the row, the seed and the inv_t,
                // so nothing on a host leg consumes these images — the card
                // leg reads the verbatim LE words through `emu_weights`.
                scratchy_tensors::DType::I32 => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| i32::from_le_bytes(*p) as f32)
                    .collect(),
                other => panic!(
                    "the reference legs have no f32 image for the load-const at t{tid} \
                     staged as {other:?} — extend `stage_load_consts` with that dtype's decode"
                ),
            };
            assert_eq!(
                vals.len(),
                bufs[i].len(),
                "the load-const at t{tid} builds {} values against an IR shape of {} — \
                 the builder and the mint disagree",
                vals.len(),
                bufs[i].len()
            );
            bufs[i] = vals;
        }
    }
}

/// Stage the synth weights (the loop `numeric_gate` ran inline before the
/// truncation rework, extracted so the DBG oracle's golden states the SAME
/// law). `only` = the tids to stage (the covering bound set); `None` = all of
/// `weight_ids`.
fn stage_synth_weights<F: RopeForm>(
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    only: Option<&std::collections::HashSet<u64>>,
    // Each weight's synth stream (`dbg_synth_val`'s first argument) — its own tid, except where a
    // sharded gate gives a rank's slice of a sharded weight a stream of its own.
    seed: &dyn Fn(u32) -> usize,
) -> StagedWeights {
    // ── The fp8 operand classification, off the IR the lowering itself read ──
    let mut fp8_payloads: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut scale_rows: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for node in &ir.nodes {
        match &node.op {
            SubOp::MatmulTile { weight, .. }
                if matches!(weight, scratchy_subtile::lower::GemmWeight::Fp8Dynamic)
                    && node.inputs.len() == 3 =>
            {
                fp8_payloads.insert(node.inputs[1].tensor.index() as u32);
                scale_rows.insert(node.inputs[2].tensor.index() as u32);
            }
            // `[rows, over, weight(, w_scale)]` — same law for the all-rows form.
            SubOp::AllRowsMatmul if node.inputs.len() == 4 => {
                fp8_payloads.insert(node.inputs[2].tensor.index() as u32);
                scale_rows.insert(node.inputs[3].tensor.index() as u32);
            }
            _ => {}
        }
    }
    // ── The fold pre-scales: the same lists the staging states ──
    let sm_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    let attn_folds = crate::lower_subtile_tape_to_ktir::attn_scale_weight_folds(ir);
    let fold_scale = |tid: u32| -> f32 {
        sm_folds
            .iter()
            .find(|(_, w, _)| *w == tid)
            .map(|(_, _, s)| *s)
            .or_else(|| {
                attn_folds
                    .iter()
                    .find(|(_, wq, wk, _)| *wq == tid || *wk == tid)
                    .map(|(_, _, _, s)| *s)
            })
            .unwrap_or(1.0)
    };
    // ── The GEMM weight classification — the SAME law the manifest's
    //    `gemm_weight` set stamps (`codegen.rs`: the source a MatmulTile binds
    //    as `inputs[1]`) and
    //    `spyre_load.rs`'s emulator branch stages by: a GEMM weight's Arg is
    //    bound with the SWAPPED shape `[cols, rows]` and bytes in the on-disk
    //    `[n, k]` order the kernel's transpose-B indexing maps read ("the KTIR
    //    emulator path keeps the buffer VERBATIM as `[n, k]`"); every other
    //    weight — norms, the fp8 scale rows — is verbatim at its own
    //    `[rows, cols]`. Binding the logical order instead is not a small
    //    error: the transpose-B maps resolve a DIFFERENT matrix and every GEMM
    //    output diverges at rel ~1 (measured: 518 of 522 granite tensors, all
    //    fp8-chained, the clean prefix passing). ──
    let mut gemm_weights: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for node in &ir.nodes {
        match &node.op {
            SubOp::MatmulTile { .. } => {
                gemm_weights.insert(node.inputs[1].tensor.index() as u32);
            }
            SubOp::AllRowsMatmul => {
                gemm_weights.insert(node.inputs[2].tensor.index() as u32);
            }
            _ => {}
        }
    }
    let mut bytes: Vec<(usize, Vec<u8>, scratchy_tensors::DType, Vec<usize>)> =
        Vec::with_capacity(weight_ids.len());
    for &tid in weight_ids {
        if let Some(only) = only
            && !only.contains(&(tid as u64))
        {
            continue;
        }
        let t = ir.tensors[tid as usize];
        let (rows, cols) = (t.rows.len() as usize, t.cols.len() as usize);
        let n = rows * cols;
        let gemm = gemm_weights.contains(&tid);
        let shape = if gemm {
            vec![cols, rows]
        } else {
            vec![rows, cols]
        };
        // The golden's flat order is the LOGICAL `[rows, cols]` row-major
        // (`eval_node` reads `w[l * n + j]`); a GEMM weight's device bytes are the
        // ON-DISK `[cols, rows]` order — `buffer[j * rows + l]` holds `W[l, j]` —
        // so the GEMM arms below walk `l` inner over `j` outer and everything else
        // walks the flat order straight through. The ws rows are ones
        // (permutation-invariant) and keep the verbatim shape, matching the
        // loader's non-GEMM branch.
        let b = if scale_rows.contains(&tid) {
            // fold / FP8_SYNTH_SCALE — the payload's normalizing constant comes
            // back out here (see the payload arm below): the golden never reads
            // this row, the emulator's dequant multiplies by it, so
            // (synth × C) × (fold / C) = the folded ideal. C = 512 keeps BOTH
            // sides out of subnormal range: the payload's smallest nonzero synth
            // value (0.1/197 ≈ 5.1e-4) lands at 0.26 in e4m3 normals, and
            // fold/C stays above f16's normal floor (6.1e-5) for every fold scale
            // the models ship.
            let s = half::f16::from_f32(fold_scale(tid) / FP8_SYNTH_SCALE);
            let mut b = Vec::with_capacity(n * 2);
            for _ in 0..n {
                b.extend_from_slice(&s.to_le_bytes());
            }
            b
        } else if fp8_payloads.contains(&tid) {
            // fp8 folds ride the ws row (a payload cannot absorb a scale — that is
            // a requantize), so the payload carries no fold factor. The codes are
            // the logical values × FP8_SYNTH_SCALE: at C=1 the ±0.05 synth values
            // are e4m3 SUBNORMAL (normals start at 2^-6 = 0.0156 — half the synth
            // range falls below), quantizing at 10-25% rel error instead of the
            // ~3% the 3-bit mantissa gives. The real path never hits that trap:
            // its codes are per-channel scaled into normal range with the
            // magnitude riding the ws row — C restores that shape for the probe,
            // and the ws arm above divides it back out.
            let mut b = Vec::with_capacity(n);
            if gemm {
                for j in 0..cols {
                    for l in 0..rows {
                        b.push(ktir_core::codec::f32_to_e4m3(
                            dbg_synth_val(seed(tid), l * cols + j) * FP8_SYNTH_SCALE,
                        ));
                    }
                }
            } else {
                for e in 0..n {
                    b.push(ktir_core::codec::f32_to_e4m3(
                        dbg_synth_val(seed(tid), e) * FP8_SYNTH_SCALE,
                    ));
                }
            }
            b
        } else {
            let mut b = Vec::with_capacity(n * 2);
            let push = |b: &mut Vec<u8>, v: f32| {
                let f = half::f16::from_f32(v);
                b.extend_from_slice(&f.to_le_bytes());
            };
            if gemm {
                for j in 0..cols {
                    for l in 0..rows {
                        push(
                            &mut b,
                            dbg_synth_val(seed(tid), l * cols + j) * fold_scale(tid),
                        );
                    }
                }
            } else {
                for e in 0..n {
                    push(&mut b, dbg_synth_val(seed(tid), e) * fold_scale(tid));
                }
            }
            b
        };
        let dt = if fp8_payloads.contains(&tid) {
            scratchy_tensors::DType::Fp8E4m3
        } else {
            scratchy_tensors::DType::F16
        };
        bytes.push((tid as usize, b, dt, shape));
    }
    StagedWeights {
        bytes,
        gemm: gemm_weights,
        scale_rows,
    }
}

/// DEBUG-ONLY numeric bisection oracle (codegen gates on `SCRATCHY_SUPERDSC_DBG`).
/// Runs `eval_dag` on the SAME deterministic synthetic sources the worker
/// self-test will bind, and writes, into `<body_bundle_dir>/dbg/`:
///   • `golden/t{tid}.bin` — eval_dag's f32 value for every produced tid,
///   • `order.json`        — `[{i,tid,op,rows,cols}]` in node order (so the
///                            self-test reports the FIRST op that diverges),
///   • `source_shapes.json`— `[{tid,rows,cols}]` for every source (the worker
///                            regenerates the synthetic value via `dbg_synth_val`),
///   • `weight_tids.json`  — the weight tids (the worker routes these into a
///                            synthetic SuperDscSession; the rest are activations).
/// Pre-attention tids (rmsnorm/qkv/rope) depend only on hidden+weights, so the
/// comparison needs NO mask/cache alignment — the bug localizes to one op.
/// A gated run's readback, as the teacher-forced walk restarts from it: the run's own tensors, and —
/// for one rank of a sharded gate — the world whose emulated operands its collectives read.
#[cfg(feature = "spyre-emu")]
#[derive(Clone, Copy)]
struct EmuReadback<'a> {
    own: &'a std::collections::HashMap<u64, Vec<f32>>,
    peer: Option<GatePeer<'a>>,
    /// The real rows this run was staged at (`None`: all). A padded run is graded only on the rows
    /// the runtime reads.
    real: Option<u32>,
    /// ⭐ THE PACKED WINDOW FRAME THIS RUN WAS STAGED AT — `(per-request width, requests)`,
    /// `None` for a rung with no frame (a decode bundle, rows-are-requests). The walk's
    /// per-request attention products and fold rows state the same law the golden's do
    /// ([`eval_attn_packed`], [`folded_answer_rows`]).
    packed: Option<(u32, u32)>,
}

/// Whether `op` reads across ranks — the nodes a rank's reference evaluates against its peer, and
/// the nodes the window's cuts number and a stopped forward's cut law counts ([`LaunchEnds`]).
pub(crate) fn is_collective<F: RopeForm>(op: &SubOp<F>) -> bool {
    collective_kind(op).is_some()
}

/// The collective `op` is, if it is one.
fn collective_kind<F: RopeForm>(
    op: &SubOp<F>,
) -> Option<ktir_superdsc::collective::CollectiveKind> {
    use ktir_superdsc::collective::CollectiveKind;
    match op {
        SubOp::AllReduce => Some(CollectiveKind::AllReduce),
        SubOp::AllGather { .. } => Some(CollectiveKind::AllGather),
        SubOp::ReduceScatter { .. } => Some(CollectiveKind::ReduceScatter),
        _ => None,
    }
}

/// THE WORLD of a sharded gate, as one rank's reference reads it: which rank THIS one is and every
/// rank's buffers, indexed by rank then tid like the rank's own, that its collectives read every
/// operand from (in absolute rank order — `eval_collective`'s law). An empty rank's buffers stand
/// for a rank not yet evaluated — the first pass of the lockstep golden, whose collectives the
/// later passes correct — and read as this rank's own.
#[derive(Clone, Copy)]
pub(crate) struct GatePeer<'a> {
    pub rank: u32,
    pub ranks: &'a [Vec<Vec<f32>>],
}

impl GatePeer<'_> {
    fn collective<F: RopeForm>(
        self,
        node: &scratchy_subtile::subtile_ir::SubtileNode<F>,
        ir: &SubtileIR<F>,
        own: &[Vec<f32>],
    ) -> Vec<f32> {
        let ranks: Vec<&[Vec<f32>]> = self
            .ranks
            .iter()
            .enumerate()
            .map(|(r, b)| {
                if r as u32 == self.rank || b.is_empty() {
                    own
                } else {
                    b.as_slice()
                }
            })
            .collect();
        // THIS RANK'S bytes of the collective — the same value everywhere for an all-reduce or
        // an all-gather, its own column block for a reduce-scatter
        // (`tensor_parallel::eval_collective_ranks`'s law).
        scratchy_subtile::tensor_parallel::eval_collective_ranks(node, ir, &ranks)
            .into_iter()
            .nth(self.rank as usize)
            .expect("the peer's rank is one of the ranks it read")
    }
}

/// ⭐ THE IN-MEMORY HALF OF THE GOLDEN — the reference semantics of the same
/// `dsl_math`, computed independently of the spyre lowering: every tensor's f32
/// values under the synthetic source law (`dbg_synth_val`), with the fold's WHOLE
/// contract stated (pre-scaled fold targets, skipped folded nodes, the reader-half
/// alias, attention folds at scale 1.0) and the fp8 matmul's QUANT MODEL stated
/// too (the e4m3 round trip and the ws mulf the bundle's own program computes —
/// see the closures inside), and the F16 STICK every exchanged value lives on
/// (sources and node outputs both, the fp8 payload excepted — see the staging
/// block). [`write_eval_golden`] writes these to disk
/// for the worker-side reader; the bake-time numeric gate
/// ([`numeric_gate`]) compares them against the emulator's own run IN-PROCESS —
/// the same values, no files — so the gate needs no environment variable and
/// cannot be skipped by forgetting to set one.
///
/// One rank of a sharded forward evaluates its collectives against its `peer`
/// ([`GatePeer`]): the reference walks the rank's own graph, and only a collective
/// reads across ranks.
/// The packed window view: request `r` owns graph rows `r·w .. r·w+w`. The golden evaluates each
/// request on its own rows (query and new K/V re-sliced; the pool prefix stays whole) and
/// concatenates the results, so requests never attend each other's keys, as on the card. `None` for
/// a graph that is not a packed prefill.
fn eval_attn_packed<F: RopeForm>(
    node: &scratchy_subtile::subtile_ir::SubtileNode<F>,
    ir: &SubtileIR<F>,
    scale_site: scratchy_subtile::subtile_ir::AttnScaleSite,
    bufs: &[Vec<f32>],
    packed: Option<(u32, u32)>,
) -> Vec<f32> {
    use scratchy_subtile::subtile_ir as sir;
    let (Some((w, requests)), sir::SubOp::AttnDecode { .. }) = (packed, &node.op) else {
        return sir::eval_node(node, ir, scale_site, bufs);
    };
    // `[q, (k, v)…, sinks?]`: an even input count carries the trailing sinks weight.
    let segments_end = node.inputs.len() - usize::from(node.inputs.len().is_multiple_of(2));
    let g = w * requests;
    // A region on the graph's row frame: the whole rows of a tensor whose row count IS the
    // graph's. Anything else an attention's Q / new-KV / output might name has no staging law
    // to view by — panic rather than silently misread (the rope eval's own precedent).
    let graph_framed = |r: &sir::TensorRegion| {
        r.region.rows.start == 0
            && r.region.rows.len() == g
            && ir.tensors[r.tensor.index()].rows.len() == g
    };
    let reslice = |r: &sir::TensorRegion, req: u32| sir::TensorRegion {
        region: sir::Region {
            rows: sir::Range::new(req * w, scratchy_subtile::extent::Extent::lit(w)),
            cols: r.region.cols,
        },
        tensor: r.tensor,
    };
    let mut out = Vec::new();
    for req in 0..requests {
        let mut viewed = node.clone();
        // Q — the graph's rows.
        let q = 0;
        assert!(
            graph_framed(&viewed.inputs[q]),
            "a packed attention's query region is not the graph's whole rows — no staging law \
             to view it by"
        );
        viewed.inputs[q] = reslice(&viewed.inputs[q], req);
        // The (K,V) segments (the layout's — the sinks weight is none of them): an op-output is
        // the request's NEW rows; a source is the pool prefix every request reads, whole.
        for inp in &mut viewed.inputs[1..segments_end] {
            if ir.is_source(inp.tensor) {
                continue;
            }
            assert!(
                graph_framed(inp),
                "a packed attention's new K/V region is not the graph's whole rows — no \
                 staging law to view it by"
            );
            let framed = reslice(inp, req);
            *inp = framed;
        }
        assert!(
            graph_framed(&viewed.output),
            "a packed attention's output region is not the graph's whole rows — no staging law \
             to view it by"
        );
        viewed.output = reslice(&viewed.output, req);
        out.extend(sir::eval_node(&viewed, ir, scale_site, bufs));
    }
    out
}

/// ⭐⭐ THE READ-THROUGH NODES, STATED FOR THE GOLDEN — the walk the bundle runs, both halves. A
/// read-through node ([`read_through_nodes`]) has no device op, so the golden SKIPS it (what
/// `lower_one_node`'s HostRouted arm does to the tape); and a reader of its output reads its
/// operand's bytes (the alias the card door's layout states and the bundle's programs bind
/// directly, through the consumer rewrite in `lower_one_node`), so every writer of the bytes a
/// run of them began on scatters its product into each of their output tids too, at the region it
/// wrote. Skipping the node alone leaves its output buffer at the zero-init, and every comparison
/// at its readers diverges — a golden that models the bundle's bug as its contract.
///
/// The returned map is keyed by that writer's tensor, and lists the read-through outputs it holds.
///
/// [`read_through_nodes`]: crate::lower_subtile_tape_to_ktir::read_through_nodes
fn read_through_golden<F: RopeForm>(
    ir: &SubtileIR<F>,
    scalarmul_folds: &[(scratchy_subtile::subtile_ir::SubtileId, u32, f32)],
) -> (
    impl Fn(scratchy_subtile::subtile_ir::SubtileId) -> bool,
    std::collections::HashMap<
        scratchy_subtile::subtile_ir::TensorId,
        Vec<scratchy_subtile::subtile_ir::TensorId>,
    >,
) {
    use scratchy_subtile::subtile_ir::TensorId;
    let read_through = crate::lower_subtile_tape_to_ktir::read_through_nodes(ir, scalarmul_folds);
    let mut alias: std::collections::HashMap<TensorId, Vec<TensorId>> = Default::default();
    for (out, root) in crate::lower_subtile_tape_to_ktir::read_through_sources(ir, &read_through) {
        alias.entry(root).or_default().push(out);
    }
    let skipped: std::collections::BTreeSet<_> = read_through.into_iter().collect();
    (move |id| skipped.contains(&id), alias)
}

pub(crate) fn eval_golden_buffers<F: RopeForm>(
    ir: &SubtileIR<F>,
    staged_rope: &std::collections::HashMap<u32, Vec<f32>>,
    // The staged bytes the per-node materialization decodes — the SAME
    // product the emulator binds (see [`StagedWeightView`]). The fold
    // pre-scales the reference used to apply to weight sources live in the
    // bytes now (they were minted with them), so there is no weight f32 in
    // `src_vals` at all: each node materializes its own operands, evals, and
    // drops them.
    weights: &StagedWeightView<'_>,
    // The covering bound set — `None` evaluates the whole graph (the DBG
    // oracle's full-depth golden); `Some` skips every node whose output the
    // truncated bundle does not bind, and leaves every non-bound tensor's
    // buffer unallocated.
    covering: Option<&std::collections::HashSet<u64>>,
    // One rank of a sharded forward: the peer whose buffers its collectives read. `None` for a
    // forward with no collective, where meeting one panics (`eval_node`'s own refusal).
    peer: Option<GatePeer<'_>>,
    // Each synth source's stream — `stage_gate_probe`'s own `seed`, so the reference reads exactly
    // the values the session was handed.
    seed: &dyn Fn(u32) -> usize,
    // ⭐ THE PACKED WINDOW FRAME — `(per-request width, requests)` for a packed prefill's graph
    // (each attention viewed per request, [`eval_attn_packed`]); `None` for every graph whose
    // rows are one sequence's.
    packed: Option<(u32, u32)>,
) -> Vec<Vec<f32>> {
    let nsrc = ir.num_sources as usize;
    // ⭐ THE FOLD, STATED FOR THE GOLDEN TOO — BOTH KINDS. A weight-folded ScalarMul has no
    // device op, so the bundle under test never applies its multiplier as a node — the scale
    // enters through the staged weight bytes. The golden must model exactly that or every
    // comparison diverges at the first folded node: the bytes carry the pre-scaled product
    // (what `stage_bound_weights` does to the real bytes) and the eval walk SKIPS the folded
    // nodes (what `lower_one_node`'s HostRouted arm does to the tape). An attention-scale
    // fold's node is NOT skipped — it still runs, at the scale the splice's rewrite gave the
    // real program (1.0) — so the golden evaluates it at 1.0 over the pre-scaled W_q/W_k
    // (in the staged bytes), which is bit-for-bit the folded bundle's contract.
    let scalarmul_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    let attn_folds = crate::lower_subtile_tape_to_ktir::attn_scale_weight_folds(ir);
    // Every node that leaves the tape as its operand's bytes is skipped alike: a folded ScalarMul,
    // and a reshape that changes no extent.
    let (folded_node, fold_alias) = read_through_golden(ir, &scalarmul_folds);
    // The rope cos/sin sources stage at their runtime contract: a PREFILL
    // rung gets the REAL per-position rows (`staged_rope` — the same product
    // the probe binds, so the two legs cannot drift; see that fn's doc), and
    // decode keeps the period-`half` pattern per [`rope_table_periods`] —
    // there the tables are one row and the pattern agrees with the run-time
    // staging by construction.
    let rope_table_half = rope_table_periods(ir);
    // ⭐ WEIGHT SOURCES STAY EMPTY — materialized per node from the staged
    // bytes (see `weights`), never held as f32 beyond the node reading them;
    // a source the covering slice does not bind stays empty with its readers
    // skipped below. The fold pre-scales the reference used to apply to
    // weight sources live in the bytes now (they were minted with them), so
    // there is nothing to pre-scale here.
    let staged_weight = |id: usize| {
        weights.scale_rows.contains(&(id as u32)) || weights.bytes.iter().any(|(t, ..)| *t == id)
    };
    // ⭐ THE SEAT'S OWN STAGING — THE GREEDY LAW, stated for the golden the
    // way `staged_rope` states the rope rows: the seed quadruple
    // `(0, 0, step, 0)` — one word per `[rows, 1]` table, the GATE lane
    // 0 and inv_t 1.0, so the reference's draw is the plain first-max
    // (`g·0 = 0` exact) — the gate's own coverage decision, stated here
    // where it lives: the emulator's f32 tiles cannot hold the bit-exact
    // i32 hash (products past 2^24 lose bits), so a noise-decided draw is
    // NOT this gate's to check — that fidelity is the card probe's verdict
    // (FB-NOISE-DONE). The step word is a small constant (7, f16-exact), so
    // the f16-stick rounding hop below leaves every seat image exact; the
    // row word is GONE from the key (the P3 localization ruling,
    // 2026-10-27 — the noise is request-owned alone).
    let sample_seat = crate::lower_subtile_tape_to_ktir::sample_seat_of_ir(ir)
        .expect("the golden's seat derivation — the graph is validated, one mint at most");
    let staged_seat: std::collections::HashMap<u32, Vec<f32>> = match &sample_seat {
        None => Default::default(),
        Some(seat) => {
            let mut seat_vals = std::collections::HashMap::new();
            // The greedy quadruple, one word per table in the quadruple's
            // own order — request-owned, identical in every row.
            const GREEDY_QUAD: [f32; 4] = [0.0, 0.0, 7.0, 0.0];
            for (k, &tid) in seat.seed_words.iter().enumerate() {
                let word: Vec<f32> = (0..seat.rows).map(|_| GREEDY_QUAD[k]).collect();
                seat_vals.insert(tid, word);
            }
            seat_vals.insert(seat.invt, vec![1.0; seat.rows as usize]);
            seat_vals
        }
    };
    // ⭐ A SOURCE IS MATERIALIZED AS FAR AS ANY NODE READS IT. A paged KV pool is the model's whole
    // context, and the step under test reads a few pages of it; the rows past the last one any
    // node's region reaches are no reader's (`gather` addresses by region), so they are not built.
    let mut read_rows: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    for n in &ir.nodes {
        for r in &n.inputs {
            let end = r.region.rows.start + r.region.rows.len();
            let e = read_rows.entry(r.tensor.index()).or_insert(0);
            *e = (*e).max(end);
        }
    }
    let mut src_vals: Vec<Vec<f32>> = (0..nsrc)
        .map(|id| {
            if staged_weight(id) || covering.is_some_and(|c| !c.contains(&(id as u64))) {
                Vec::new()
            } else if let Some(v) = staged_rope.get(&(id as u32)) {
                v.clone()
            } else if let Some(v) = staged_seat.get(&(id as u32)) {
                v.clone()
            } else {
                let t = ir.tensors[id];
                let rows = read_rows
                    .get(&id)
                    .copied()
                    .unwrap_or(t.rows.len())
                    .min(t.rows.len());
                let n = (rows as usize) * (t.cols.len() as usize);
                match rope_table_half.get(&(id as u32)) {
                    Some(&half) => (0..n)
                        .map(|j| dbg_synth_val(seed(id as u32), j % half))
                        .collect(),
                    None => (0..n).map(|j| dbg_synth_val(seed(id as u32), j)).collect(),
                }
            }
        })
        .collect();
    // ⭐⭐ THE F16 STICK, STATED FOR THE GOLDEN TOO. Every value the bundle's
    // programs exchange lives on an f16 stick — `run_step` binds each source
    // as `DType::F16` and every intermediate's segment is f16 — so the
    // emulator's arithmetic is f32 over f16-grid operands with an f16-grid
    // result. The golden walks f32 buffers, and the per-hop half-ulp residue
    // (~1.4e-4 relative) is invisible on any single tensor but ACCUMULATES
    // down the residual chain onto near-zero streams, where it lands as rel
    // ~1e-2 — measured on granite decode after the mask law: the last 10 of
    // 522 sat just over the fp8 floor with g and e equal to every printed
    // digit. Rounding the sources (the sticks the probe binds) and every
    // node output (the stick the program stores) puts the golden on the same
    // grid hop by hop. The fp8 payloads are EXEMPT: their stick is e4m3, and
    // the quant model's round trip below already states exactly that grid —
    // pre-rounding here would round-trip the wrong value.
    let fp8_payloads: std::collections::HashSet<usize> = ir
        .fp8_weight_payloads()
        .into_iter()
        .map(|t| t.index())
        .collect();
    // A float8 KV pool's rows are e4m3: the value its readers see is the stimulus through the
    // saturating round trip, never an f16 hop first. The format is the writer's codec
    // (`kv_pool_formats`).
    let fp8_pools: std::collections::HashSet<u32> = scratchy_triton_splice::kv_pool_formats(ir)
        .unwrap_or_else(|e| panic!("the golden's pool format law: {e} — the graph is validated"))
        .into_iter()
        .filter_map(|(t, f)| matches!(f, scratchy_triton_splice::KvPoolFormat::Fp8(_)).then_some(t))
        .collect();
    for (id, vals) in src_vals.iter_mut().enumerate() {
        if fp8_pools.contains(&(id as u32)) {
            for v in vals.iter_mut() {
                *v = scratchy_tensors::fp8::e4m3_saturating_round_trip(*v);
            }
        } else if !fp8_payloads.contains(&id) {
            for v in vals.iter_mut() {
                *v = half::f16::from_f32(*v).to_f32();
            }
        }
    }
    let src_refs: Vec<&[f32]> = src_vals.iter().map(|v| v.as_slice()).collect();
    // ⭐⭐ THE fp8 MATMUL'S QUANT MODEL — the emulator's own arithmetic, stated once so
    // the golden and the bundle agree at the GRID's precision instead of at a guessed
    // floor. The program computes `o[m,n] = (Σ_k a[m,k] · e4m3(w[n,k])) · ws[n]` — the
    // fp8 kernel's own law (`matmul_fp8.py`: the widened code read, the F32
    // wider-accumulate dot, the spelled `p * ws` epilogue; the emulator executes
    // exactly that — the CARD's per-token activation quantize is a door chain the
    // program never states, so the model needs no activation half). The probe stages
    // the codes as `e4m3(synth · FP8_SYNTH_SCALE)` and the ws row as
    // `f16(fold / FP8_SYNTH_SCALE)`, so the model is two round trips — the payload
    // through the e4m3 grid, the ws through f16 — and the FOLD rides the same mulf the
    // bundle's dequant applies (an sm-fold's residual scale, an attention fold's √s).
    // That is also what makes the PRODUCER's own tid carry the folded product: the
    // reader-half alias below then scatters it verbatim, matching the rewritten
    // consumer the bundle binds. `ws` is per output COLUMN; the probe's rows are one
    // constant, so the mulf is a scalar here.
    let ws_fold = |tid: u32| -> f32 {
        scalarmul_folds
            .iter()
            .find(|(_, w, _)| *w == tid)
            .map(|(_, _, s)| *s)
            .or_else(|| {
                attn_folds
                    .iter()
                    .find(|(_, wq, wk, _)| *wq == tid || *wk == tid)
                    .map(|(_, _, _, s)| *s)
            })
            .unwrap_or(1.0)
    };
    let e4m3_rt =
        |v: f32| ktir_core::codec::e4m3_to_f32(ktir_core::codec::f32_to_e4m3(v * FP8_SYNTH_SCALE));
    // eval_dag minus the folded nodes — the same per-node `eval_node`/`scatter` pair it runs,
    // with the fold's nodes skipped so the golden describes the FOLDED bundle's semantics.
    // A tensor the covering slice does not bind keeps NO buffer (its readers
    // are skipped with it); an empty source slot stays empty.
    let mut bufs: Vec<Vec<f32>> = ir
        .tensors
        .iter()
        .enumerate()
        .map(|(t, meta)| {
            if covering.is_some_and(|c| !c.contains(&(t as u64))) {
                Vec::new()
            } else {
                vec![0f32; (meta.rows.len() * meta.cols.len()) as usize]
            }
        })
        .collect();
    for (s, src) in src_refs.iter().enumerate() {
        if src.is_empty() {
            bufs[s] = Vec::new();
        } else {
            bufs[s].copy_from_slice(src);
        }
    }
    // ⭐ THE LOAD-CONSTS' INITIAL BYTES — the same pre-program staging the
    // resident performs (`stage_load_consts`' doc is the law): written once
    // at buffer init, overwritten by the node walk wherever ops compute. A
    // source-tid entry (the staged tables) lands here over its synth slot —
    // its bytes are its value, and no op ever writes it.
    weights.stage_load_consts(&mut bufs, 0);
    // ⭐ THE OFF-f16 STICKS — the outputs whose writer's own kernel signature
    // states a non-f16 stick (the argmax mint's i32 idx): the rounding hop
    // below is the F16 STICK's law, and pushing a whole-number index through
    // the f16 grid MOVES the value itself (12358 → 12360 at the grid's
    // spacing 8 in [8192, 16384) — measured). Stated once here so the loop's
    // guard is a set lookup, never a per-node signature read.
    let off_f16_sticks: std::collections::HashSet<u64> = ir
        .nodes
        .iter()
        .filter(|n| !crate::lower_subtile_tape_to_ktir::node_output_on_f16_stick(n, ir))
        .map(|n| n.output.tensor.index() as u64)
        .collect();
    for node in &ir.nodes {
        if folded_node(node.id) {
            continue;
        }
        // The covering slice: a node whose output the truncated bundle does
        // not bind is not part of the graph under test — skip it (its inputs
        // and outputs stay unallocated; nothing bound reads them).
        if covering.is_some_and(|c| !c.contains(&(node.output.tensor.index() as u64))) {
            continue;
        }
        // ⭐ THE PER-NODE WEIGHT MATERIALIZATION — the node's weight operands
        // decoded from the staged bytes (the emulator's own product) for
        // exactly this eval, then dropped: each weight is read by exactly one
        // node, so the reference never holds a weight's f32 beyond the node
        // it is evaluating. A staged weight's slot is empty by construction
        // (weights never enter the source staging), and `materialize` is
        // `None` for everything else — non-weights keep their staged values.
        let mut saved_weights: Vec<(usize, Vec<f32>)> = Vec::new();
        for r in &node.inputs {
            let w = r.tensor.index();
            let (rows, cols) = {
                let t = ir.tensors[w];
                (t.rows.len() as usize, t.cols.len() as usize)
            };
            if let Some(vals) = weights.materialize(w, rows, cols)
                && saved_weights.iter().all(|(t, _)| *t != w)
            {
                saved_weights.push((w, std::mem::take(&mut bufs[w])));
                bufs[w] = vals;
            }
        }
        // An attention-folded node evaluates at the REWRITTEN scale (1.0): the real program
        // the golden must track was minted from the rewritten node, and evaluating the
        // original scale over the pre-scaled sources would double-apply the multiplier.
        //
        // ⭐⭐ EVERY OTHER REGISTRY SCALAR IS STAGED AT ITS f16 IMAGE — one law with the
        // census, stated once in [`stage_registry_scalars`] (its doc is the law's own):
        // the eps, the ScalarMul multipliers, the attention score scale, the softcap,
        // the router's eps and route scale. The mean and meps stay exact f32 here — the
        // card's own DLF16 landings for those sticks are the EMULATOR's model
        // (`comm_sched::rmsnorm_scalar_sticks` → `Tile::compute_dlf16`), never the
        // reference's.
        let mut staged_node;
        // ⭐ THE SCALE AT ITS STATED SITE, the same typed [`AttnScaleSite`] the splice's SCALE
        // constexpr and the scalar registry read: a weight-folded attention evaluates at
        // 1.0 in-kernel (its √scale rides the staged W_q/W_k), and evaluating the model's
        // own scale over the pre-scaled sources would double-apply the multiplier. The
        // model's own `Attention` is passed through untouched.
        let (node_ref, scale_site) = if let SubOp::AttnDecode { .. } = &node.op
            && attn_folds.iter().any(|(id, ..)| *id == node.id)
        {
            (
                node,
                scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights,
            )
        } else {
            staged_node = node.clone();
            if stage_registry_scalars(&mut staged_node.op) {
                (
                    &staged_node,
                    scratchy_subtile::subtile_ir::AttnScaleSite::InKernel,
                )
            } else {
                (node, scratchy_subtile::subtile_ir::AttnScaleSite::InKernel)
            }
        };
        let mut out = match peer {
            Some(p) if is_collective(&node_ref.op) => p.collective(node_ref, ir, &bufs),
            _ => eval_attn_packed(node_ref, ir, scale_site, &bufs, packed),
        };
        // The fp8 matmul's quant model (see the closures above): the ideal product over
        // the ROUND-TRIPPED payload, then the ws mulf — fold included — on the result.
        // The payload swap is temporary and per node: `eval_node` reads `inputs[1]` and
        // ignores the ws row, so the round trip is the only change it can see. A payload
        // materialized above IS the round trip already (the staged codes are
        // `e4m3(synth·C)`; decoding one through the table is bit-identical to
        // `e4m3_rt` on the raw synth) — re-tripping it would quantize the decoded
        // value a second time at the same scale, so only an UNstaged payload (one
        // the byte staging does not own) takes the round-trip re-eval.
        if let SubOp::MatmulTile {
            weight: scratchy_subtile::lower::GemmWeight::Fp8Dynamic,
            ..
        } = &node_ref.op
            && node_ref.inputs.len() == 3
        {
            let w_tid = node_ref.inputs[1].tensor.index();
            if !saved_weights.iter().any(|(t, _)| *t == w_tid) {
                let saved = std::mem::take(&mut bufs[w_tid]);
                bufs[w_tid] = saved.iter().map(|v| e4m3_rt(*v)).collect();
                out = scratchy_subtile::subtile_ir::eval_node(node_ref, ir, scale_site, &bufs);
                bufs[w_tid] = saved;
            }
            let ws_eff = half::f16::from_f32(
                ws_fold(node_ref.inputs[2].tensor.index() as u32) / FP8_SYNTH_SCALE,
            )
            .to_f32();
            for v in out.iter_mut() {
                *v *= ws_eff;
            }
        }
        // The f16 stick the program stores this node's output through (see
        // the staging block above for the law) — EXCEPT an output whose own
        // signature states a non-f16 stick (`off_f16_sticks`): the idx stick
        // is the kernel's i32 buffer, and its whole numbers are exact; the
        // f16 hop would MOVE them (12358 → 12360, measured). The fold's
        // reader-half alias below scatters the SAME product — the folded tid
        // holds the producer's stick, grid included.
        if !off_f16_sticks.contains(&(node.output.tensor.index() as u64)) {
            for v in out.iter_mut() {
                *v = half::f16::from_f32(*v).to_f32();
            }
        }
        let shape = ir.shape(node.output.tensor);
        scratchy_subtile::subtile_ir::scatter(
            &mut bufs,
            node.output.tensor,
            node.output.region,
            &out,
            shape,
        );
        // The writer of a read-through node's operand: its product ALSO lands in that node's
        // output tid, at the region it wrote, the reader half of the alias (`fold_alias` above).
        for folded_tid in fold_alias.get(&node.output.tensor).into_iter().flatten() {
            // Verbatim: the producer's product already carries the fold (the dense
            // pre-scale on its weight, the quant model's `ws_eff` mulf on its output),
            // so the folded tid holds exactly the value the rewritten consumer binds.
            scratchy_subtile::subtile_ir::scatter(
                &mut bufs,
                *folded_tid,
                node.output.region,
                &out,
                shape,
            );
        }
        // The materialized weight slots go back to empty — the reference holds
        // no weight f32 past the node that read it.
        for (w, saved) in saved_weights {
            bufs[w] = saved;
        }
    }
    bufs
}

/// One row of the teacher-forced split the gate judges and a refusal dumps:
/// how much of a tensor's divergence its PRODUCING OP added itself, versus
/// what its inputs' drift alone predicts.
#[cfg(feature = "spyre-emu")]
pub(crate) struct TeacherForcedRow {
    pub tid: u64,
    /// The producing node's index in `ir.nodes` — a tid the reroll writes
    /// through several nodes carries one row per writer.
    pub node: usize,
    pub op: &'static str,
    pub fp8: bool,
    /// `rel(e_out, golden_op(e_in))` — the error this op's own execution
    /// added, its inputs pinned to the emulator's readbacks. An op class
    /// whose local error sits at its chain's floor while the TOTAL rel grows
    /// is propagating, not defecting.
    pub local: f32,
    /// `rel(golden_op(e_in), g_out)` — the divergence the inputs' drift
    /// alone predicts: what the op would have produced had it executed
    /// exactly. `local ≈ 0 ∧ inherited ≈ total` is the pure-propagation
    /// signature; anything else names a suspect.
    pub inherited: f32,
}

/// One restart verdict: the emulator's state is overlaid up to a boundary
/// (a fraction of the compare order), then the GOLDEN's semantics propagate
/// to the end untouched. `track` is the restart's distance from the emu at
/// the deep tail — small means the emu's later arithmetic is faithful and
/// the network itself amplifies the boundary difference; `contract` is its
/// distance from the plain golden — a restart that contracts back toward
/// the golden indicts the emu's later ops as the divergence's source.
#[cfg(feature = "spyre-emu")]
pub(crate) struct RestartVerdict {
    pub from_frac: f32,
    pub from_tid: u64,
    pub tail_n: usize,
    pub track_med: f32,
    pub contract_med: f32,
    pub track_last: f32,
    pub contract_last: f32,
    /// `rel(e, g)` at the last compared tid — the observed divergence the
    /// track/contract numbers are read against.
    pub direct_last: f32,
}

/// The split evidence a refusal carries, bundled so the dump writer takes
/// one argument for all of it: the per-op local/inherited rows and the
/// restart verdicts.
#[cfg(feature = "spyre-emu")]
pub(crate) struct RefusalEvidence<'a> {
    pub split: &'a [TeacherForcedRow],
    pub restarts: &'a [RestartVerdict],
}

/// The gate's own rel, stated once for the split: L1 over L1, identical to
/// the comparison loop's arithmetic so the split's numbers join the
/// verdicts' without a conversion.
#[cfg(feature = "spyre-emu")]
fn rel_l1(e: &[f32], g: &[f32]) -> f32 {
    let n = e.len().min(g.len());
    let dsum: f32 = e
        .iter()
        .zip(g.iter())
        .take(n)
        .map(|(a, b)| (a - b).abs())
        .sum();
    let gsum: f32 = g.iter().take(n).map(|x| x.abs()).sum();
    dsum / gsum.max(1e-6)
}

/// The region-ordered slice of a full-tensor readback — [`scatter`]'s own
/// indexing, read instead of written, so an emulator readback (a whole
/// tensor) can stand in for a region-sized product at the same offsets.
#[cfg(feature = "spyre-emu")]
fn region_slice(
    full: &[f32],
    region: scratchy_subtile::subtile_ir::Region,
    shape: scratchy_subtile::subtile_ir::TensorShape,
) -> Vec<f32> {
    let (r, c) = (region.rows.len() as usize, region.cols.len() as usize);
    let mut out = Vec::with_capacity(r * c);
    for i in 0..r {
        let base = (region.rows.start as usize + i) * shape.cols.len() as usize
            + region.cols.start as usize;
        out.extend_from_slice(&full[base..base + c]);
    }
    out
}

/// ⭐⭐ THE GOLDEN WALK'S TEACHER-FORCED TWIN — the gate's verdict instrument
/// (every gate, pass or refuse), run at the golden's OWN memory cost: the
/// walk holds no copy
/// of any source and recomputes no golden product. Each compared tensor's
/// producing op is evaluated over a buffer array (`tf`) whose every
/// teacher-forced tensor holds the EMULATOR'S readback instead of the
/// golden's product, and the split falls out against the golden's OWN
/// stored slots: `local` = the op's own error on the emulator's inputs,
/// `inherited` = the divergence the inputs' drift alone predicts, read
/// straight from `eval_golden_buffers`'s product for that node's region —
/// the plain side IS the golden, by construction, so the split cannot
/// drift from the values the gate judged. The sources are the golden's own
/// staged values, SHARED zero-copy: each node's eval pointer-swaps the
/// whole source block golden → tf → golden, so no second weight copy ever
/// exists — the 12b's base gate peaks near 111 GiB, and a walk that
/// regenerated or cloned its sources would push the card pod past its
/// 200 GiB container limit mid-refusal (the 31b's first gate run died
/// exactly there).
///
/// ⛔ KEEP IN STEP with `eval_golden_buffers`' walk: everything downstream
/// of the sources — the staging arms, the fold's skip and reader-half
/// alias, the fp8 quant model, the f16 stick — must stay its twin, because
/// the `inherited` column reads the golden's slots as this node's plain
/// product. The overlay applies per node AFTER the row is recorded, so the
/// row's `tf_out` is always the golden's semantics over the emulator's
/// PRIOR state — never over the emulator's own output for this tid.
#[cfg(feature = "spyre-emu")]
fn teacher_forced_walk<F: RopeForm>(
    ir: &SubtileIR<F>,
    golden: &mut [Vec<f32>],
    run: EmuReadback<'_>,
    tainted: &std::collections::HashSet<u32>,
    // The lm-head tail fold's tids (`is_prefill_lm_head_tail` — the splice's
    // own predicate): their program product is ONE row (row 0 of a stick the
    // IR sizes at [mq, cols] and the program never fills past row 0), so
    // their row states the fold's law — the walk's LAST row against the
    // emulator's row 0 — never the full-stick plain law.
    lm_head_folded: &std::collections::HashSet<u64>,
    // The staged bytes the walk materializes each node's weight operands
    // from (same view, same law as `eval_golden_buffers`), and the covering
    // slice — a node whose output the truncated bundle does not bind is not
    // part of the graph under test.
    weights: &StagedWeightView<'_>,
    covering: Option<&std::collections::HashSet<u64>>,
) -> (Vec<Vec<f32>>, Vec<TeacherForcedRow>) {
    let EmuReadback {
        own: emu,
        peer,
        real,
        packed,
    } = run;
    let nsrc = ir.num_sources as usize;
    let scalarmul_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    let attn_folds = crate::lower_subtile_tape_to_ktir::attn_scale_weight_folds(ir);
    let (folded_node, fold_alias) = read_through_golden(ir, &scalarmul_folds);
    let ws_fold = |tid: u32| -> f32 {
        scalarmul_folds
            .iter()
            .find(|(_, w, _)| *w == tid)
            .map(|(_, _, s)| *s)
            .or_else(|| {
                attn_folds
                    .iter()
                    .find(|(_, wq, wk, _)| *wq == tid || *wk == tid)
                    .map(|(_, _, _, s)| *s)
            })
            .unwrap_or(1.0)
    };
    let e4m3_rt =
        |v: f32| ktir_core::codec::e4m3_to_f32(ktir_core::codec::f32_to_e4m3(v * FP8_SYNTH_SCALE));
    // The walk's own array holds ONLY the walk's products: every source slot
    // stays EMPTY and is pointer-swapped in from `golden` per node (see the
    // loop), and the golden's own products are read from `golden` itself. A
    // tensor the covering slice does not bind keeps no buffer either — its
    // producers are skipped below.
    let mut tf: Vec<Vec<f32>> = ir
        .tensors
        .iter()
        .enumerate()
        .map(|(t, meta)| {
            if t < nsrc || covering.is_some_and(|c| !c.contains(&(t as u64))) {
                Vec::new()
            } else {
                vec![0f32; (meta.rows.len() * meta.cols.len()) as usize]
            }
        })
        .collect();
    // The load-consts' initial bytes, same law as the golden's init call —
    // floored at `nsrc`: this walk's source slots are relayed from the golden
    // per node (they already carry their staged bytes there), so only its
    // non-source buffers take initial bytes here.
    weights.stage_load_consts(&mut tf, nsrc);
    // The off-f16 sticks, the golden's own law verbatim (`eval_golden_buffers`'s
    // set above is the statement): the rounding hop below must skip an output
    // whose signature states a non-f16 stick, or the walk's OWN local leg lies
    // about the op (the idx stick measured 12358 → 12360 through the grid).
    let off_f16_sticks: std::collections::HashSet<u64> = ir
        .nodes
        .iter()
        .filter(|n| !crate::lower_subtile_tape_to_ktir::node_output_on_f16_stick(n, ir))
        .map(|n| n.output.tensor.index() as u64)
        .collect();
    let mut rows: Vec<TeacherForcedRow> = Vec::new();
    for (ni, node) in ir.nodes.iter().enumerate() {
        if folded_node(node.id) {
            continue;
        }
        // The covering slice, same law as the golden's walk: a node whose
        // output the truncated bundle does not bind is not part of the graph
        // under test.
        if covering.is_some_and(|c| !c.contains(&(node.output.tensor.index() as u64))) {
            continue;
        }
        let mut staged_node;
        // A weight-folded attention evaluates at its stated site (1.0), the same typed law
        // the golden's own walk above states.
        let (node_ref, scale_site) = if let SubOp::AttnDecode { .. } = &node.op
            && attn_folds.iter().any(|(id, ..)| *id == node.id)
        {
            (
                node,
                scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights,
            )
        } else {
            staged_node = node.clone();
            if stage_registry_scalars(&mut staged_node.op) {
                (
                    &staged_node,
                    scratchy_subtile::subtile_ir::AttnScaleSite::InKernel,
                )
            } else {
                (node, scratchy_subtile::subtile_ir::AttnScaleSite::InKernel)
            }
        };
        // The source relay: the golden's staged sources move into `tf` for
        // this node's eval and move back before anything else can read
        // `golden` — pointer swaps, never copies, so the walk's weight
        // footprint is zero. The golden's WEIGHT slots arrive empty (its own
        // walk materialized per node and dropped), so this node's weight
        // operands materialize here the same way — the same staged bytes,
        // the same per-node transience.
        for s in 0..nsrc {
            std::mem::swap(&mut golden[s], &mut tf[s]);
        }
        let mut saved_weights: Vec<(usize, Vec<f32>)> = Vec::new();
        for r in &node.inputs {
            let w = r.tensor.index();
            let (rows, cols) = {
                let t = ir.tensors[w];
                (t.rows.len() as usize, t.cols.len() as usize)
            };
            if let Some(vals) = weights.materialize(w, rows, cols)
                && saved_weights.iter().all(|(t, _)| *t != w)
            {
                saved_weights.push((w, std::mem::take(&mut tf[w])));
                tf[w] = vals;
            }
        }
        let mut tf_out = match peer {
            Some(p) if is_collective(&node_ref.op) => p.collective(node_ref, ir, &tf),
            _ => eval_attn_packed(node_ref, ir, scale_site, &tf, packed),
        };
        if let SubOp::MatmulTile {
            weight: scratchy_subtile::lower::GemmWeight::Fp8Dynamic,
            ..
        } = &node_ref.op
            && node_ref.inputs.len() == 3
        {
            let w_tid = node_ref.inputs[1].tensor.index();
            // Same law as the golden's arm: a materialized payload IS the
            // round trip already; only an unstaged payload re-evaluates.
            if !saved_weights.iter().any(|(t, _)| *t == w_tid) {
                let saved = std::mem::take(&mut tf[w_tid]);
                tf[w_tid] = saved.iter().map(|v| e4m3_rt(*v)).collect();
                tf_out = scratchy_subtile::subtile_ir::eval_node(node_ref, ir, scale_site, &tf);
                tf[w_tid] = saved;
            }
            let ws_eff = half::f16::from_f32(
                ws_fold(node_ref.inputs[2].tensor.index() as u32) / FP8_SYNTH_SCALE,
            )
            .to_f32();
            for v in tf_out.iter_mut() {
                *v *= ws_eff;
            }
        }
        // The materialized slots drop BEFORE the relay-out, so the swap moves
        // empty ↔ empty and no weight f32 outlives the node that read it.
        for (w, saved) in saved_weights {
            tf[w] = saved;
        }
        for s in 0..nsrc {
            std::mem::swap(&mut golden[s], &mut tf[s]);
        }
        // The f16 stick law, the golden's own hop verbatim — and the same
        // exemption: a non-f16 output stick skips the grid (the idx stick's
        // whole numbers are exact; the hop would move them).
        if !off_f16_sticks.contains(&(node.output.tensor.index() as u64)) {
            for v in tf_out.iter_mut() {
                *v = half::f16::from_f32(*v).to_f32();
            }
        }
        let shape = ir.shape(node.output.tensor);
        scratchy_subtile::subtile_ir::scatter(
            &mut tf,
            node.output.tensor,
            node.output.region,
            &tf_out,
            shape,
        );
        let tid = node.output.tensor.index() as u64;
        // A readback shorter than the full tensor (a truncated dump row) has no
        // region-true slice to offer — skip the row and the overlay rather than
        // panic on the region math.
        let full_len = shape.rows.len() as usize * shape.cols.len() as usize;
        if let Some(e) = emu.get(&tid)
            && e.len() == full_len
        {
            let e_region = region_slice(e, node.output.region, shape);
            if e_region.len() == tf_out.len() {
                // The golden's OWN product for this node's region — the plain
                // side of the split, read from the slots the gate judged.
                let g_region = region_slice(
                    &golden[node.output.tensor.index()],
                    node.output.region,
                    shape,
                );
                // ⭐ A FOLDED tail tid states the FOLD'S OWN LAW here too: the
                // program's product is S rows (rows 0..S of the readback —
                // the stick above them is sized by the IR and never written;
                // every golden today is one request, so S = 1 and the product
                // is row 0 alone), so the row compares the emulator's row 0
                // against this walk's LAST
                // row (the `selector_lastrow_col` extraction the lowering
                // pins). The teacher still pins — the fold's own pin: the
                // program wrote S rows starting at row 0, the rows the fold's
                // consumers read (the Sample's `SampleRows::Folded` region is
                // rows 0..S), so the emulator's row 0 is pinned there and rows
                // 1.. stay as the walk computed them (the program never wrote
                // them, and the fold law of every downstream folded tid reads
                // the walk's LAST row). Without this pin the walk's Sample
                // re-drew from the WALK's row 0 — the FIRST prompt
                // position's logits, not the fold's product — and the draw's
                // local read golden-draw-vs-emu-draw (measured: granite
                // 1771-vs-12660 = 6.1485, llama 113360-vs-67129 = 0.4078,
                // both exactly |g−e|/g).
                let rcols = node.output.region.cols.len() as usize;
                if lm_head_folded.contains(&tid)
                    && rcols > 0
                    && tf_out.len() % rcols == 0
                    && e_region.len() >= rcols
                {
                    // The fold produces one answer row per request (S = 1 for one request): request
                    // `r`'s is its window's last real row (`folded_answer_rows`), clamped to the
                    // product's rows. The emulator's answer rows are pinned at rows `0..S`, the
                    // rows the fold's consumers read; without the pin the walk's Sample would
                    // re-draw from row 0. A decode bundle never folds.
                    let (w, requests) =
                        packed.expect("a folded tail tid outside a prefill rung's packed frame");
                    let answers = folded_answer_rows(w, requests, real);
                    // A folded tid's product is framed by its own tensor's rows: graph-row framed
                    // (the logits) holds request `r`'s answer at `answers[r]`; S-framed (the idx
                    // stick) at row `r`. Anything else is refused.
                    let out_rows_declared =
                        ir.tensors[node.output.tensor.index()].rows.len() as usize;
                    let s_framed = out_rows_declared == requests as usize;
                    assert!(
                        s_framed || out_rows_declared == w as usize * requests as usize,
                        "a folded tail tid whose product frame is neither the graph's \
                         rows nor the fold's S rows"
                    );
                    let tf_rows = tf_out.len() / rcols;
                    let g_rows = g_region.len().checked_div(rcols).unwrap_or(0);
                    let e_avail = e_region.len() / rcols;
                    let mut e_sel = Vec::new();
                    let mut tf_sel = Vec::new();
                    let mut g_sel = Vec::new();
                    for r in 0..requests as usize {
                        if r >= e_avail {
                            break;
                        }
                        let at = if s_framed { r } else { answers[r] as usize };
                        e_sel.extend_from_slice(&e_region[r * rcols..][..rcols]);
                        let tf_at = at.min(tf_rows.saturating_sub(1));
                        tf_sel.extend_from_slice(&tf_out[tf_at * rcols..][..rcols]);
                        let g_at = at.min(g_rows.saturating_sub(1));
                        g_sel.extend_from_slice(&g_region[g_at * rcols..][..rcols]);
                    }
                    rows.push(TeacherForcedRow {
                        tid,
                        node: ni,
                        op: node.op.name(),
                        fp8: tainted.contains(&(tid as u32)),
                        local: rel_l1(&e_sel, &tf_sel),
                        inherited: rel_l1(&tf_sel, &g_sel),
                    });
                    let pinned = scratchy_subtile::subtile_ir::Region {
                        rows: scratchy_subtile::subtile_ir::Range::new(
                            0,
                            scratchy_subtile::extent::Extent::lit((e_sel.len() / rcols) as u32),
                        ),
                        cols: node.output.region.cols,
                    };
                    scratchy_subtile::subtile_ir::scatter(
                        &mut tf,
                        node.output.tensor,
                        pinned,
                        &e_sel,
                        shape,
                    );
                } else {
                    // A padded run grades only live rows: each request's first `real` rows of a
                    // graph-row-framed region, the first `real` of any other. The teacher pin still
                    // scatters the whole region.
                    let region = node.output.region;
                    let (local, inherited) = match real {
                        // A full-rows probe grades the WHOLE region (the law as
                        // it has always read — the golden's unclamped view).
                        None => (rel_l1(&e_region, &tf_out), rel_l1(&tf_out, &g_region)),
                        Some(rz) => {
                            let rz = rz as usize;
                            // `real` rides a prefill pad probe, whose rung always
                            // states the packed frame.
                            let (w, reqs) = packed.expect(
                                "a padded probe rides a prefill rung, which states the packed frame",
                            );
                            let g = w * reqs;
                            let framed = ir.tensors[node.output.tensor.index()].rows.len() == g
                                && region.rows.start == 0
                                && region.rows.len() == g;
                            if !framed || reqs == 1 {
                                // The PREFIX law as it has always read (at one
                                // request the framed law IS that prefix): the
                                // region's first `real` rows; a zero-width one
                                // grades the whole region, as it always has.
                                let live = rz
                                    .saturating_sub(region.rows.start as usize)
                                    .min(region.rows.len() as usize);
                                let m = live * rcols;
                                if m > 0 {
                                    (
                                        rel_l1(
                                            &e_region[..m.min(e_region.len())],
                                            &tf_out[..m.min(tf_out.len())],
                                        ),
                                        rel_l1(
                                            &tf_out[..m.min(tf_out.len())],
                                            &g_region[..m.min(g_region.len())],
                                        ),
                                    )
                                } else {
                                    (rel_l1(&e_region, &tf_out), rel_l1(&tf_out, &g_region))
                                }
                            } else {
                                // The framed packed law: each request's first
                                // `real` rows — its window's rows `r·w .. r·w+real`.
                                let keep: Vec<usize> = (0..region.rows.len() as usize)
                                    .filter(|l| l % (w as usize) < rz)
                                    .collect();
                                let sel = |buf: &[f32]| -> Vec<f32> {
                                    let mut out = Vec::with_capacity(keep.len() * rcols);
                                    for l in &keep {
                                        let at = l * rcols;
                                        if at + rcols <= buf.len() {
                                            out.extend_from_slice(&buf[at..at + rcols]);
                                        }
                                    }
                                    out
                                };
                                let (e_j, tf_j, g_j) =
                                    (sel(&e_region), sel(&tf_out), sel(&g_region));
                                (rel_l1(&e_j, &tf_j), rel_l1(&tf_j, &g_j))
                            }
                        }
                    };
                    rows.push(TeacherForcedRow {
                        tid,
                        node: ni,
                        op: node.op.name(),
                        fp8: tainted.contains(&(tid as u32)),
                        local,
                        inherited,
                    });
                    // The teacher's pin: downstream nodes see the EMULATOR's
                    // value, not the golden's product.
                    scratchy_subtile::subtile_ir::scatter(
                        &mut tf,
                        node.output.tensor,
                        node.output.region,
                        &e_region,
                        shape,
                    );
                }
            }
        }
        for &folded_tid in fold_alias.get(&node.output.tensor).into_iter().flatten() {
            let folded_region = node.output.region;
            scratchy_subtile::subtile_ir::scatter(
                &mut tf,
                folded_tid,
                folded_region,
                &tf_out,
                shape,
            );
            if let Some(e) = emu.get(&(folded_tid.index() as u64))
                && e.len() == full_len
            {
                let e_region = region_slice(e, folded_region, shape);
                if e_region.len() == tf_out.len() {
                    scratchy_subtile::subtile_ir::scatter(
                        &mut tf,
                        folded_tid,
                        folded_region,
                        &e_region,
                        shape,
                    );
                }
            }
        }
    }
    (tf, rows)
}

pub fn write_eval_golden<F: RopeForm>(
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    dir: &std::path::Path,
    staged_rope: &std::collections::HashMap<u32, Vec<f32>>,
) -> std::io::Result<()> {
    let dbg = dir.join("dbg");
    std::fs::create_dir_all(dbg.join("golden"))?;
    let nsrc = ir.num_sources as usize;
    // The full-depth staging (`None` — the DBG oracle states the whole
    // graph's law), with the golden materializing each node's weights from
    // it per node: the same product, the same values, no all-weights f32.
    let staged = stage_synth_weights(ir, weight_ids, None, &|tid| tid as usize);
    let view = staged.view();
    // No packed frame: the DBG oracle states the whole graph's law at one
    // sequence, as it always has.
    let bufs = eval_golden_buffers(
        ir,
        staged_rope,
        &view,
        None,
        None,
        &|tid| tid as usize,
        None,
    );
    // The scales manifest's skip set — the same folded-node predicate the walk used.
    let scalarmul_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    let folded_node = |id: scratchy_subtile::subtile_ir::SubtileId| {
        scalarmul_folds.iter().any(|(fold_id, _, _)| *fold_id == id)
    };
    let mut order = String::from("[");
    let mut seen = std::collections::HashSet::new();
    for (ni, node) in ir.nodes.iter().enumerate() {
        let tid = node.output.tensor.index() as u32 as usize;
        if ni > 0 {
            order.push(',');
        }
        let oplabel: String = format!("{:?}", node.op).chars().take(48).collect();
        let ins: Vec<String> = node
            .inputs
            .iter()
            .map(|i| i.tensor.index().to_string())
            .collect();
        order.push_str(&format!(
            "{{\"i\":{ni},\"tid\":{tid},\"op\":{:?},\"rows\":{},\"cols\":{},\"ins\":[{}]}}",
            oplabel,
            ir.tensors[tid].rows.len(),
            ir.tensors[tid].cols.len(),
            ins.join(",")
        ));
        if seen.insert(tid) {
            let b: Vec<u8> = bufs[tid].iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(dbg.join(format!("golden/t{tid}.bin")), b)?;
        }
    }
    order.push(']');
    std::fs::write(dbg.join("order.json"), order)?;
    let mut shapes = String::from("[");
    for (id, t) in ir.tensors[..nsrc].iter().enumerate() {
        if id > 0 {
            shapes.push(',');
        }
        shapes.push_str(&format!(
            "{{\"tid\":{id},\"rows\":{},\"cols\":{}}}",
            t.rows.len(),
            t.cols.len()
        ));
    }
    shapes.push(']');
    std::fs::write(dbg.join("source_shapes.json"), shapes)?;
    let mut wt: Vec<u32> = weight_ids.iter().copied().collect();
    wt.sort_unstable();
    let wtj: Vec<String> = wt.iter().map(|w| w.to_string()).collect();
    std::fs::write(dbg.join("weight_tids.json"), format!("[{}]", wtj.join(",")))?;
    // granite ScalarMul scale VALUES (index i ↔ `scalarmul_scale_tid(i)`). SAME first-seen walk order as
    // `compute_bundle_layout` (both iterate `ir.nodes`, dedup by bits) ⇒ index↔TID consistent — including
    // the WEIGHT-FOLDED SKIP: a folded multiplier never enters the registry, so it must not enter this
    // list either, or every scale after it would bind one slot off. The reader binds each
    // `t{scalarmul_scale_tid(i)} = [scale_i]` so the on-device pointwise `mul` gets the real value
    // (unbound = 0 = wrong). Written alongside source_shapes.json (the run reads both).
    let mut sm: Vec<f32> = Vec::new();
    for node in &ir.nodes {
        if let SubOp::ScalarMul { scale } = &node.op
            && !folded_node(node.id)
            && !sm.iter().any(|s| s.to_bits() == scale.to_bits())
        {
            sm.push(*scale);
        }
    }
    let smj: Vec<String> = sm.iter().map(|s| format!("{s}")).collect();
    std::fs::write(
        dbg.join("scalarmul_scales.json"),
        format!("[{}]", smj.join(",")),
    )?;
    Ok(())
}

/// ⭐ THE GATE'S PROBE — everything one gated session binds and its reference reads: the staged
/// synth weights (the session's resident bytes, and the clone the reference view decodes), the
/// load-time constants, the seat, and every probe source (synth at the IR shape, scales as ones,
/// the rope rows, the compile-time scalars, the length mask). ONE staging for every gate: the
/// one-rank gate stages it once; the sharded gate once per rank, with `seed` naming each source's
/// synth stream — a rank's slice of a sharded source is its own, a replicated source the same on
/// every rank.
#[cfg(feature = "spyre-emu")]
struct GateProbe {
    emu_weights: Vec<(usize, Vec<u8>, scratchy_tensors::DType, Vec<usize>)>,
    view_bytes: Vec<(usize, Vec<u8>, scratchy_tensors::DType, Vec<usize>)>,
    gemm: std::collections::HashSet<u32>,
    scale_rows: std::collections::HashSet<u32>,
    load_consts: Vec<BuiltConst>,
    staged_rope: std::collections::HashMap<u32, Vec<f32>>,
    sources: Vec<(u64, Vec<f32>, Vec<usize>)>,
    /// Float8 pool stimulus: page-laid e4m3 bytes, staged through the typed channel
    /// (`set_typed_sources`), since the f16 channel would write f16 bytes into an fp8 view. The
    /// golden reads the same stimulus through the saturating round trip.
    fp8_pool_bytes: Vec<(usize, Vec<u8>, Vec<usize>)>,
    /// The pool's token slots per page — the step's own `PagedStep::page_slots`, `None` when
    /// the bundle stages no paged step. The continuation probe's position origin: the card's
    /// earliest second chunk begins at exactly one page boundary, so the gate restates the
    /// rung at `start = page_slots` — the first cell that exercises a resident prefix.
    page_slots: Option<u32>,
}

/// Stage a probe's float8 pool stimulus verbatim through the typed channel (a float8 pool's view
/// widens each byte on read). No-op when the probe staged no float8 pool.
#[cfg(feature = "spyre-emu")]
fn stage_fp8_pools(
    session: &mut crate::runner::SpyreSession,
    pools: Vec<(usize, Vec<u8>, Vec<usize>)>,
) -> Result<(), String> {
    if pools.is_empty() {
        return Ok(());
    }
    let typed = pools
        .into_iter()
        .map(|(id, bytes, shape)| (id, bytes, scratchy_tensors::DType::Fp8E4m3, shape))
        .collect();
    session
        .set_typed_sources(typed)
        .map_err(|e| format!("the gate's float8 pool staging: {e}"))
}

#[cfg(feature = "spyre-emu")]
fn stage_gate_probe<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    covering: Option<&std::collections::HashSet<u64>>,
    prefill: Option<&PrefillGate>,
    // The rung under test, whole — its sweep AND its query extents, one fact (clippy's
    // argument budget is the forcing function, but the rung was already the unit every
    // gate message names; the probe reads `rung.active_cap` / `rung.query_rows`).
    rung: &GateRung<'_>,
    seed: &dyn Fn(u32) -> usize,
    // The rank this probe stages — `None` for the one-rank gate. A chained head's decompose
    // tables are this rank's vocabulary block (`LoadConst::build`).
    seat: Option<crate::bundle_code::collective::Rank<T>>,
) -> Result<GateProbe, String> {
    // ── The fold list the scales manifest's skip set states ──
    let sm_folds = crate::lower_subtile_tape_to_ktir::scalar_mul_weight_folds(ir);
    // ── Synth weights: staged ONCE for both legs — the emulator's resident
    //    bytes (moved into the session's HBM below) and the reference legs'
    //    per-node materialization (the clone the view borrows: `new_multi`
    //    moves the staging's own bytes, and the golden and the walk both
    //    outlive the session). The covering filter stages just the weights
    //    the kept launches read (measured shape: the 12b's full staging is
    //    ~12 GB of codes, its 7-of-48 covering slice ~1.75 GB); the clone is
    //    the one transient double, and the slice keeps both sides small. ──
    let StagedWeights {
        bytes: mut emu_weights,
        gemm,
        scale_rows,
    } = stage_synth_weights(ir, weight_ids, covering, seed);
    // ⭐ THE LOAD-TIME CONSTANTS — resident bytes at their TRUE dtypes, staged
    // into the session exactly as the worker stages them at load: each entry's
    // kind names the ONE builder (`LoadConst::build`) both legs call, so a
    // staging defect cannot hide on one leg only. A source the list names is
    // minted below the `LoweredDecode` binding layer (no `SourceBinding`,
    // absent from `weight_ids`), so the source loop below would otherwise hand
    // it to `run_step`'s f16-only source channel — and an fp32 table would
    // encode into half the bytes its f32 view spans. ⛔ THE REFERENCE LEGS TAKE
    // THEM THROUGH THE VIEW'S OWN `stage_load_consts`, NOT `bytes`: the clone
    // crosses BEFORE the entries join the session's staging, because
    // `materialize` substitutes at every READ (a weight's bytes are its value)
    // and an OUTPUT-tid entry reaching it would replace the computed product
    // with its own initial bytes at every consumer (measured: the argmax
    // mint's widened row read back as its staged zeros, golden idx 0 against
    // a true argmax of 12358 on both legs).
    // The ARRANGEMENT FACTS the worker's staging carries — the gate-side twin of the wiring's
    // merged map (see `staggered_of_ir`'s doc for why lowering the Sample node alone states
    // it), so the bytes this gate stages into the emulator are the worker's bytes: a table the
    // propagation marked is staged ALREADY PERMUTED by the same builder both legs call.
    let staggered = crate::lower_subtile_tape_to_ktir::staggered_of_ir::<T, F>(ir, rung.query_rows)
        .map_err(|e| e.0)?;
    let load_consts =
        crate::lower_subtile_tape_to_ktir::load_consts_of_ir(ir, &staggered, rung.blocks)
            .map_err(|e| e.0)?;
    let load_const_tids: std::collections::HashSet<u32> =
        load_consts.iter().map(|&(tid, _)| tid).collect();
    let weights_ref = emu_weights.clone();
    let mut built: Vec<BuiltConst> = Vec::with_capacity(load_consts.len());
    for &(tid, kind) in &load_consts {
        let (bytes, dt, shape) = kind.build(seat);
        built.push((tid, bytes.clone(), dt));
        emu_weights.push((tid as usize, bytes, dt, shape.to_vec()));
    }
    let load_consts = built;
    // ⭐ THE SEAT'S OWN STAGING, TYPED — the same greedy law the golden
    // states (`eval_golden_buffers`' seat block), staged into the session at
    // the operands' TRUE dtypes so neither rides `run_step`'s f16-only
    // source channel: the four seed word tables as i32 LE words (each view
    // is si32, so `set_source_bytes` lands them verbatim through
    // `weight_arg`'s I32 arm), the inv_t as f32 bytes at [rows, 1] (verbatim
    // at its own view — the f16 channel would encode it into half the bytes
    // its f32 view spans, the load-consts comment's own failure mode, and
    // the gate would compare a golden against a channel-mangled operand).
    // The emulator is memref-faithful, so each word table stages PACKED at
    // [rows, 1] — not at the card seat's reservation stride (the worker's
    // own law, `seed_row_words`).
    let sample_seat = crate::lower_subtile_tape_to_ktir::sample_seat_of_ir(ir).map_err(|e| e.0)?;
    if let Some(seat) = &sample_seat {
        // The greedy law's quadruple `(0, 0, 7, 0)` — one word per table,
        // in the quadruple's own order (the GATE table's 0 IS the law); the
        // row word is gone from the key (the P3 localization ruling).
        const GREEDY_QUAD: [i32; 4] = [0, 0, 7, 0];
        for (k, &tid) in seat.seed_words.iter().enumerate() {
            let word_bytes: Vec<u8> = (0..seat.rows)
                .map(|_| GREEDY_QUAD[k])
                .flat_map(i32::to_le_bytes)
                .collect();
            emu_weights.push((
                tid as usize,
                word_bytes,
                scratchy_tensors::DType::I32,
                vec![seat.rows as usize, 1],
            ));
        }
        let invt_bytes: Vec<u8> = (0..seat.rows).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        emu_weights.push((
            seat.invt as usize,
            invt_bytes,
            scratchy_tensors::DType::F32,
            vec![seat.rows as usize, 1],
        ));
    }
    // ── The probe sources: synth at the IR shape, scales as ones, the mask
    //    keeping the prefix region's rows valid (the reference's own key set) ──
    // The rope cos/sin sources stage at their runtime contract — period-`half`,
    // per [`rope_table_periods`] — not as flat noise.
    let rope_table_half = rope_table_periods(ir);
    let rope_sin = rope_sin_tables(ir)?;
    // ⭐ THE PROBE'S REAL-ROW COUNT — [`PrefillGate::pad`]: the staging fact this probe's tables
    // follow, `None` for the rung's full rows.
    let pad = prefill.and_then(|p| p.pad);
    // ⭐ THE PREFILL ROPE ROWS — ONE LAW, BOTH LEGS (`staged_rope_rows`'s doc):
    // this product feeds the emulator's probe binds below AND the golden's
    // source buffers (`eval_golden_buffers`), so a staging defect cannot hide
    // on one side only. Decode stages nothing here and keeps the period-half
    // synth below — its tables are one row, where the periodic pattern and
    // the run-time staging agree by construction.
    let mut staged_rope: std::collections::HashMap<u32, Vec<f32>> = match prefill {
        Some(pg) => staged_rope_rows(ir, &pg.rotary_cos, &pg.rotary_sin, pg.start)?,
        None => Default::default(),
    };
    // ⭐ THE PAGED STEP, STAGED BY THE WORKER'S OWN LAW (`crate::paged_step`). The gate's one step
    // is the reference's own: at decode, the rope-append prefix's rows cached and the new token at
    // the next position; at a first prompt chunk, nothing cached and `mq` rows from position 0. The
    // request's blocks run the pool's pages in REVERSE, so the walk reads every page through the
    // table rather than at its block's own index. The reference attends the cache's token-major
    // rows; the pools the paged walk reads are those SAME values laid into their pages
    // (`pool_of_rows`), so the two read one set of keys.
    // The rung's whole step: a decode bundle's rows are one token of each of its requests — the
    // solo rung's one row and a batch rung's (`PagedKvPool::BATCH_RUNGS`) every request alike,
    // both baked and both gated whenever `spyre-lower` and `spyre-emu` are on together — and a
    // prompt chunk's rows are one sequence's (the bake's `rows_are_requests`).
    let paged = crate::lower_subtile_tape_to_ktir::paged_step_of_ir(
        ir,
        rung.active_cap,
        scratchy_triton_splice::PagedRows::of_requests(prefill.is_none()),
        rung.query_rows,
    )
    .map_err(|e| e.0)?;
    // Each pool lays its stimulus by its own class's step and head dim (gemma-4: 256 sliding, 512
    // global), matched by pool tid to the attention that reads it. The classes share one pool
    // extent, so `blocks` and `step_rows` are any step's.
    let pool_class: std::collections::HashMap<u32, (crate::wiring::PagedStep, usize)> = ir
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            SubOp::AttnDecode {
                mask, attention, ..
            } if n.inputs.len() >= 3 => {
                let g = attention.class(mask.class());
                // The node's class by the splice's one classifier; its step is that class's.
                let class =
                    scratchy_triton_splice::AttnStepKey::of_attention(mask, attention).class();
                let step = paged.iter().find(|p| p.class.index() == class)?;
                let hd = g.head_dim().get() as usize;
                // The pools are the resident prefix — inputs 1 and 2.
                Some([
                    (n.inputs[1].tensor.index() as u32, (*step, hd)),
                    (n.inputs[2].tensor.index() as u32, (*step, hd)),
                ])
            }
            _ => None,
        })
        .flatten()
        .collect();
    let pool_tids: std::collections::HashSet<u32> = ir
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            SubOp::AttnDecode { .. } if n.inputs.len() >= 3 => Some([
                n.inputs[1].tensor.index() as u32,
                n.inputs[2].tensor.index() as u32,
            ]),
            _ => None,
        })
        .flatten()
        .collect();
    let step_rows = match (prefill, paged.first()) {
        (Some(pg), _) => crate::paged_step::StepRows::new(
            // The rung's own row count ([`PrefillGate::mq`]) is the chunk's width — the bound
            // `check` used to validate at every call, now the mint's fact: `real ≤ width` is
            // carried by the type, and a step wider than its rung does not exist to stage.
            pg.mq as usize,
            // The chunk's position origin ([`PrefillGate::start`]) — the pool stimulus, the
            // block walk and every derived index below read it through the type's own law.
            pg.start as usize,
            pad.map(|real| real as usize).unwrap_or(pg.mq as usize),
        )
        .expect("the prefill wiring's rung holds no query rows — the bake cannot stage its step"),
        (None, Some(p)) => {
            let cached = ir
                .nodes
                .iter()
                .filter_map(|n| match &n.op {
                    // The cached rows: the resident prefix of an attention with a step segment.
                    SubOp::AttnDecode { .. } if n.inputs.len() >= 5 => {
                        Some(n.inputs[1].region.rows.len() as usize)
                    }
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            // The rung's own rows: one for a solo rung, one token of each request for a batch rung.
            // Row `r` sits at `start + r`, the golden's `own_pos = seq_len − mq + qi`, so each
            // request's window reads the reference's keys.
            let rows = rung.query_rows.graph_rows().get() as usize;
            crate::paged_step::StepRows::new(rows, cached.min(p.capacity().saturating_sub(1)), rows)
                .expect("the rung's query rows are its step's — a zero-row rung cannot bake")
        }
        (None, None) => crate::paged_step::StepRows::one_at(0),
    };
    // The request's blocks name the pages ONE ON — block `i` is page `i + 1` — so the walk reads
    // every page through the table rather than at its block's own index, and the pages the step
    // touches stay at the pool's start (the staging below writes only that prefix).
    let blocks: Vec<crate::paged_step::PoolPage> = paged
        .first()
        .map(|p| {
            let need = step_rows.end().div_ceil(p.page_slots as usize) as u32;
            if need < p.pages.get() {
                (0..need)
                    .map(crate::paged_step::PoolPage::of_block)
                    .collect()
            } else {
                // ⛔ A PROBE POOL WITH NO PAGE TO SPARE STAGES THE REQUEST ON THE NULL PAGE — the
                // one page no request may hold. Spelled with `PoolPage::NULL` so the law it breaks
                // is visible here, byte-identical to the pages it always staged (0..need); the fix
                // is a probe pool one page past the request's (gemma4's gate, flagged).
                std::iter::once(crate::paged_step::PoolPage::NULL)
                    .chain((0..need.saturating_sub(1)).map(crate::paged_step::PoolPage::of_block))
                    .collect()
            }
        })
        .unwrap_or_default();
    // Each request of a packed sequence rung gets its own pages (request `r`'s block `i` is page
    // `r·need + i + 1`), disjoint so no request reads another's cache. A pool too small for that
    // refuses. One request is the solo `blocks` above; a decode batch stages no windows (its arm
    // below).
    let requests: u32 = paged
        .first()
        .and_then(|p| match p.kind() {
            crate::wiring::StepKind::Sequence(_) => Some(p.extent.requests().get()),
            crate::wiring::StepKind::Batch(_) => None,
        })
        .unwrap_or(1);
    let req_blocks: Vec<Vec<crate::paged_step::PoolPage>> = if requests > 1 {
        let need = paged
            .first()
            .map(|p| step_rows.end().div_ceil(p.page_slots as usize) as u32)
            .unwrap_or(0);
        let pages = paged.first().map(|p| p.pages.get()).unwrap_or(0);
        if requests * need >= pages {
            return Err(format!(
                "the gate's packed probe: {} request(s) of {} block(s) each need {} distinct \
                 pages of a {}-page pool — the probe pool is sized for one request",
                requests,
                need,
                requests * need,
                pages
            ));
        }
        (0..requests)
            .map(|r| {
                (0..need)
                    .map(|i| crate::paged_step::PoolPage::of_block(r * need + i))
                    .collect()
            })
            .collect()
    } else {
        vec![blocks.clone()]
    };
    // A pad row rotates at its request's last real position (`StepRows::live`): row `q` of a packed
    // rung reads `(q / w)·w + live(q % w)`. The source row is always real, so no clamp reads an
    // already-clamped row.
    if pad.is_some() {
        let w = step_rows.width();
        for (tid, buf) in staged_rope.iter_mut() {
            let cols = ir.tensors[*tid as usize].cols.len() as usize;
            if cols == 0 || buf.len() % cols != 0 {
                continue;
            }
            for q in 0..(buf.len() / cols) {
                let src = ((q / w) * w + step_rows.live(q % w)) * cols;
                let dst = q * cols;
                if dst != src && dst + cols <= buf.len() && src + cols <= buf.len() {
                    buf.copy_within(src..src + cols, dst);
                }
            }
        }
    }
    let mut sources: Vec<(u64, Vec<f32>, Vec<usize>)> = Vec::new();
    // ⭐ THE FLOAT8 POOLS, by the splice's ONE format law — which tids the typed channel below
    // takes (a pool's format is the WRITER's codec, `kv_pool_formats`; the graph is validated and
    // the lowering already consumed this law, so its refusal here is a bug, stated loudly).
    let fp8_pool_tids: std::collections::HashSet<u32> = scratchy_triton_splice::kv_pool_formats(ir)
        .map_err(|e| format!("the gate's pool formats: {e}"))?
        .into_iter()
        .filter_map(|(t, f)| matches!(f, scratchy_triton_splice::KvPoolFormat::Fp8(_)).then_some(t))
        .collect();
    let mut fp8_pool_bytes: Vec<(usize, Vec<u8>, Vec<usize>)> = Vec::new();
    for tid in 0..ir.num_sources {
        // The covering slice: a source only the dropped launches read is not
        // part of the graph under test. The reserved-tid sources appended
        // below (the scalars, the mask) stay UNfiltered — the twin's programs
        // bind them exactly as the full bundle does.
        if weight_ids.contains(&tid)
            || load_const_tids.contains(&tid)
            || sample_seat.is_some_and(|s| s.seed_words.contains(&tid) || s.invt == tid)
            || covering.is_some_and(|c| !c.contains(&(tid as u64)))
        {
            continue;
        }
        let t = ir.tensors[tid as usize];
        // A pool's stimulus is its cached rows alone: the rows past them are no step's, and the
        // session's own allocation holds them at zero.
        let n = if pool_tids.contains(&tid) {
            step_rows.start() * t.cols.len() as usize
        } else {
            (t.rows.len() as usize) * (t.cols.len() as usize)
        };
        let mut vals = if scale_rows.contains(&tid) {
            vec![1.0; n]
        } else if let Some(v) = staged_rope.get(&tid) {
            v.clone()
        } else if let Some(&half) = rope_table_half.get(&tid) {
            // The SAME stream the reference reads (`eval_golden_buffers`: `seed(id)`) — a rank's
            // slice of a column-split table is its own, so the stream is the rank's.
            (0..n).map(|j| dbg_synth_val(seed(tid), j % half)).collect()
        } else {
            (0..n).map(|j| dbg_synth_val(seed(tid), j)).collect()
        };
        // ⭐ THE DEVICE FORM: a rope sin source the kernel reads SIGNED is staged signed — the
        // worker's own transform (`SinTable::sign_heads`) over the same logical table the golden
        // reads, so the two legs differ by exactly the device representation and nothing else.
        if let Some(table) = rope_sin.get(&tid) {
            table.sign_heads(&mut vals);
        }
        match pool_class.get(&tid) {
            Some((p, hd)) => {
                // Every request's pages hold the same cached rows (the golden's pool is one prefix
                // all requests read). The pages are disjoint, so merging the per-request layouts is
                // an exact overlay.
                let mut pool: Vec<f32> = Vec::new();
                for b in &req_blocks {
                    let laid = crate::paged_step::pool_of_rows(p, *hd, b, &vals, step_rows.start())
                        .map_err(|e| format!("the gate's pool t{tid}: {e}"))?;
                    if pool.len() < laid.len() {
                        pool.resize(laid.len(), 0.0);
                    }
                    for (d, s) in pool.iter_mut().zip(laid) {
                        *d += s;
                    }
                }
                if !pool.is_empty() {
                    let rows = pool.len() / t.cols.len() as usize;
                    if fp8_pool_tids.contains(&tid) {
                        // The float8 pool's stimulus as the pools hold it — the saturating e4m3
                        // encode (the quantize kernel's own clamp + cast, ONE law:
                        // `scratchy_tensors::fp8`), page-laid by the same `pool_of_rows` the
                        // dense pools take. The golden reads the round trip of the SAME values.
                        fp8_pool_bytes.push((
                            tid as usize,
                            pool.iter()
                                .map(|&v| scratchy_tensors::fp8::e4m3_saturating_encode(v))
                                .collect(),
                            vec![rows, t.cols.len() as usize],
                        ));
                    } else {
                        sources.push((tid as u64, pool, vec![rows, t.cols.len() as usize]));
                    }
                }
            }
            None => {
                // A pad row carries the last real row's values (`StepRows::live`) on both legs; the
                // rope tables are clamped above.
                let mut vals = vals;
                // The pad law's rows are the REQUEST's own (see the rope clamp above): global
                // row `q` repeats ITS request's live row.
                if pad.is_some() {
                    let (cols, w) = (t.cols.len() as usize, step_rows.width());
                    if cols > 0 {
                        for q in 0..(t.rows.len() as usize) {
                            let src = ((q / w) * w + step_rows.live(q % w)) * cols;
                            let dst = q * cols;
                            if dst != src && dst + cols <= vals.len() && src + cols <= vals.len() {
                                vals.copy_within(src..src + cols, dst);
                            }
                        }
                    }
                }
                sources.push((
                    tid as u64,
                    vals,
                    vec![t.rows.len() as usize, t.cols.len() as usize],
                ));
            }
        }
    }
    // The compile-time scalars, at their reserved tids — the reader-side law
    // `scalarmul_scales.json` states (same first-seen non-folded walk).
    let folded =
        |id: scratchy_subtile::subtile_ir::SubtileId| sm_folds.iter().any(|(fid, _, _)| *fid == id);
    let mut sm: Vec<f32> = Vec::new();
    for node in &ir.nodes {
        if let SubOp::ScalarMul { scale } = &node.op
            && !folded(node.id)
            && !sm.iter().any(|s| s.to_bits() == scale.to_bits())
        {
            sm.push(*scale);
        }
    }
    for (i, v) in sm.iter().enumerate() {
        sources.push((u64::from(scalarmul_scale_tid(i)), vec![*v], vec![1, 1]));
    }
    // Every class's paged step sources, by the worker's law: the mask stacks f16 sources like
    // any other, the page tables and the write rows int32 words on the typed channel (the f16
    // source channel would encode them into half the bytes their views span). The classes
    // share one pool — the launch's request blocks below serve every class.
    for p in &paged {
        // Stage the rung's whole step, every request: a sequence rung by `step_sources` (each
        // request's window tables at its own tids), a decode batch by `batch_sources` (request `r`
        // at `start + r`), the same cores the card stagers call.
        let staged = match p.kind() {
            crate::wiring::StepKind::Sequence(sequence) => {
                let reqs: Vec<crate::paged_step::RequestStep<'_>> = req_blocks
                    .iter()
                    .map(|b| crate::paged_step::RequestStep {
                        blocks: b,
                        rows: step_rows,
                    })
                    .collect();
                crate::paged_step::step_sources(&sequence, &reqs)
            }
            crate::wiring::StepKind::Batch(batch) => {
                let seqs: Vec<crate::paged_step::BatchSeq<'_>> = (0..step_rows.real())
                    .map(|r| crate::paged_step::BatchSeq {
                        blocks: &blocks,
                        pos: step_rows.pos(r),
                    })
                    .collect();
                crate::paged_step::batch_sources(&batch, &seqs)
            }
        };
        let srcs = staged.map_err(|e| format!("the gate's paged step: {e}"))?;
        for (tid, bytes, shape) in srcs.int32 {
            emu_weights.push((tid as usize, bytes, scratchy_tensors::DType::I32, shape));
        }
        for (mask_tid, mask, mask_shape) in srcs.masks {
            sources.push((u64::from(mask_tid), mask, mask_shape));
        }
    }
    Ok(GateProbe {
        emu_weights,
        view_bytes: weights_ref,
        gemm,
        scale_rows,
        load_consts,
        staged_rope,
        sources,
        fp8_pool_bytes,
        page_slots: paged.first().map(|p| p.page_slots),
    })
}

/// ⭐⭐⭐ THE BAKE-TIME NUMERIC GATE — "if there is garbage, it cannot compile."
///
/// Runs the JUST-BAKED bundle on the emulator with the synthetic probe (every
/// source at `dbg_synth_val`, the length mask keeping exactly the prefix
/// region's rows valid — the one state under which the emu's masked attention
/// equals the reference's own key set) and compares every OBSERVABLE tensor
/// against
/// [`eval_golden_buffers`] — the reference semantics of the same `dsl_math`,
/// computed independently of the spyre lowering. Divergence beyond the quant
/// floor is returned as `Err`, and the bake site panics on it: a divergent
/// bundle is a BUILD FAILURE, not an on-card discovery.
///
/// ⛔ WHY THE COMPARE SET IS THE OBSERVABLE SET: a tid fused away inside a
/// segment has a stick (it is referenced pre-fusion) but is never stored
/// post-fusion, so it reads the zero-init — comparing all golden tids would
/// false-positive on every bundle, and "emu exactly zero vs golden nonzero"
/// also conflates that skip class with the never-stored DEFECT class (a folded
/// tid nobody writes is exactly that shape). The sound set is the executor's
/// own dump law: fused boundary outputs ∪ native output bindings
/// ([`crate::runner::SpyreSession::observable_tids`]).
///
/// ⛔ THE fp8 FLOOR IS MODELED, NOT GUESSED. The reference states the program's
/// own quantization: for every fp8 matmul the golden round-trips the payload
/// through the e4m3 grid and multiplies the product by the ws row the bundle's
/// dequant applies — fold included — so the e4m3 noise is COMMON to both sides
/// and what remains is arithmetic-order and f16-stick residue. The probe binds
/// every fp8 payload as the e4m3 encoding of the same synthetic values × a
/// normalizer (`FP8_SYNTH_SCALE`) and every fp8 scale row as
/// `fold / FP8_SYNTH_SCALE` — the only binding under which the emulator's
/// dequant meets the model at the grid's own precision: the ±0.05 synth values
/// are e4m3 subnormal at unit scale, and the real path never quantizes them
/// there (its codes are per-channel scaled into normal range with the
/// magnitude riding the ws row — the probe restores that shape). `FP8_TOL`
/// is then a slack factor over `CLEAN_TOL` for the longer fp8 chains'
/// kernels-internal f16 islands — MEASURED at 0.0124 over granite's full
/// honest program (see the constant's own comment), not an order-of-magnitude
/// guess at a floor (the pre-model 8e-2 was: it let real 5% defects through
/// on granite).
///
/// SCOPE (v3): DECODE bundles (the m=1 probe) and PREFIX-FREE prefill rungs
/// (ActiveCap::NONE, the first-chunk programs): the gate stages the run-time
/// forward's OWN first-chunk law — the `[mq, mq]` clamped causal triangle and
/// the per-position rotary rows — and compares against the golden with the
/// rope tables read row-aligned and the lm-head tail's m=S fold stated as the
/// last-row law. A PREFIX-CAPABLE prefill bundle (ActiveCap::FULL — the
/// continuation chunks) is still refused by the CALLER with a loud skip line:
/// its resident-prefix mask law is the next rung. Graphs containing ops
/// `eval_node` has no host reference for (the MoE router/expert family, the KV
/// codec) are SKIPPED with a line naming the first such op and the fingerprint
/// — the reference for those families is the next rung, and a silent skip
/// would be a hole; a panicking one would break every MoE bake that works
/// today.
/// The context the gate's decode step attends: past ten page boundaries, ending mid-page — every
/// page-walk law a decode step reads (a table lookup per page, fully valid pages, a partly valid
/// one, masked pages past it) at a position a request reaches, and at least the 640 keys the
/// gate's softmax has always summed. See the decode golden's view in [`numeric_gate`].
#[cfg(feature = "spyre-emu")]
pub const GATE_DECODE_CONTEXT: u32 = 10
    * scratchy_triton_splice::SchedulerBlockTokens::REFERENCE.get()
    + scratchy_triton_splice::SchedulerBlockTokens::REFERENCE.get() / 2;

#[cfg(feature = "spyre-emu")]
#[derive(Clone)]
pub struct PrefillGate {
    /// The bundle's query-row count — the rung it was baked at.
    pub mq: u32,
    /// The resident prefix this probe stages: the chunk runs at positions `start..start+real` and
    /// the pool holds `start` stimulus rows. `0` is a first chunk; a positive `start` is a
    /// continuation chunk (the continuation probe uses one page boundary).
    pub start: u32,
    /// The real rows this probe stages (`None`: the rung's full rows). The pad probe states
    /// `Some(mq − 1)`, the widest pad, so the pad law's duplicate KV write and clamped mask are
    /// under test.
    pub pad: Option<u32>,
    /// `(tid, kind)` for every cos source the tape declares, then every sin
    /// source — the wiring's own rotary-class law (a hybrid arch's sliding and
    /// global classes carry different tables), so the gate stages exactly the
    /// tables the wiring names.
    pub rotary_cos: Vec<(u32, crate::wiring::RotaryKind)>,
    pub rotary_sin: Vec<(u32, crate::wiring::RotaryKind)>,
}

/// ⭐ THE RUNG UNDER TEST — the bundle's fingerprint and its KV capacity, ONE
/// param because they are one fact: every gate message names the rung by both,
/// and the refusal dump's own directory is `{fp}_cap{cap}` (the pair
/// [`write_refusal_dump`]'s signature already states). The gate sits at
/// clippy's argument budget, so the rung's identity crosses as this struct,
/// not as two loose parameters.
#[cfg(feature = "spyre-emu")]
pub struct GateRung<'a> {
    /// The bundle's fingerprint — the message half of the rung's identity.
    pub fp: &'a str,
    /// The rung's KV capacity — the decode length mask's width, and the dump's
    /// directory half.
    pub cap: u32,
    /// The rung's sweep — its paged walk ([`crate::lower_subtile_tape_to_ktir::paged_step_of_ir`]),
    /// so the gate stages the step against the reach the bundle was baked with.
    pub active_cap: ActiveCap,
    /// The rung's query extents — the pair the bake minted for the graph under test, proven
    /// against it ([`scratchy_triton_splice::GraphExtent`]), so the gate lowers the graph's nodes
    /// under the SAME extents the bundle was baked with.
    pub query_rows: scratchy_triton_splice::GraphExtent,
    /// The slice law of every source, when the rung was baked for a sharded world (the analysis's
    /// `ShardedForward::sources`) — `None` for a world of one. A sharded rung is gated on both
    /// ranks at once ([`numeric_gate_sharded`]).
    pub shards: Option<&'a [scratchy_subtile::tensor_parallel::SourceShard]>,
    /// The routed blocks the fold took whole in the graph under test, so the gate stages their
    /// minted buffers as the bake does ([`crate::lower_subtile_tape_to_ktir::load_consts_of_ir`]).
    pub blocks: &'a crate::routed_block::RoutedBlocks,
}

#[cfg(feature = "spyre-emu")]
impl GateRung<'_> {
    /// The context the gate's decode step attends on this rung: `GATE_DECODE_CONTEXT`, or the rung
    /// walk's last page mid-page when the walk ends short of it.
    pub fn decode_context(&self) -> u32 {
        let page = scratchy_triton_splice::SchedulerBlockTokens::REFERENCE.get();
        let walk = self
            .active_cap
            .resolve(self.cap, ktir_superdsc::sdsc_abstract::POOL_STICK);
        GATE_DECODE_CONTEXT.min(walk.saturating_sub(page) + page / 2)
    }
}

/// The gate's prefix view: the attention's resident prefix segment re-sliced to `min(len, bound)`
/// rows. `0` is the dead prefix of a prefix-free rung; a positive bound is a live prefix (a
/// continuation chunk). A view over a clone: other consumers keep the original IR.
#[cfg(feature = "spyre-emu")]
fn reslice_attn_prefix<F: RopeForm>(ir: &mut SubtileIR<F>, bound: u32) {
    for n in &mut ir.nodes {
        if let SubOp::AttnDecode {
            producer: scratchy_subtile::subtile_ir::KvCacheProducer::SameForwardRopeAppend { .. },
            ..
        } = &n.op
        {
            // The resident prefix — inputs 1 and 2.
            for idx in [1, 2] {
                let r = &mut n.inputs[idx];
                r.region.rows = scratchy_subtile::subtile_ir::Range::new(
                    r.region.rows.start,
                    scratchy_subtile::extent::Extent::lit(r.region.rows.len().min(bound)),
                );
            }
        }
    }
}

/// The gate's view of the IR — [`reslice_attn_prefix`]'s law at `prefix_bound` (`None` leaves
/// the regions whole), then the truncation twin's suffix retarget (the tail seam: the truncated
/// bundle's suffix reads the KEPT prefix's last hidden-out, `unroll_layers`' own suffix
/// binding). Every gate-local IR rewrite stated in this one place.
#[cfg(feature = "spyre-emu")]
fn gate_view<F: RopeForm>(
    ir: &SubtileIR<F>,
    prefix_bound: Option<u32>,
    trunc: Option<&GateTrunc>,
) -> SubtileIR<F> {
    let mut g = ir.clone();
    if let Some(bound) = prefix_bound {
        reslice_attn_prefix(&mut g, bound);
    }
    if let Some(t) = trunc {
        for n in &mut g.nodes {
            for r in &mut n.inputs {
                if r.tensor.index() as u32 == t.suffix_rebind.0 {
                    r.tensor = scratchy_subtile::subtile_ir::TensorId::from_index(
                        t.suffix_rebind.1 as usize,
                    );
                }
            }
        }
    }
    g
}

#[cfg(feature = "spyre-emu")]
pub fn numeric_gate<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    groups: &[bundle::LaunchGroup<'static, T>],
    ir: &SubtileIR<F>,
    weight_ids: &std::collections::HashSet<u32>,
    // ⭐ THE RUNG UNDER TEST — see [`GateRung`]: the fingerprint every message
    // names and the capacity the decode mask stages, one fact.
    rung: &GateRung,
    prefill: Option<&PrefillGate>,
    // The class-covering truncation this gate run judges (`None` = full
    // depth). `groups` must already BE the truncated bundle's groups when
    // this is `Some` — the twin `covering_twin_groups` mints.
    trunc: Option<&GateTrunc>,
) -> Result<(), String> {
    use scratchy_subtile::lower::GemmWeight;
    // The rung's identity, named for the body: the messages say `{fp}`, the
    // decode mask stages `cap` — both off the ONE param that carried them in.
    let (fp, cap) = (rung.fp, rung.cap);
    // The packed window frame, the rung's `QueryExtent` pair, for every prefill rung (`R = 1`
    // solo); `None` for decode.
    let packed: Option<(u32, u32)> = prefill.map(|_| {
        (
            rung.query_rows.per_request().get(),
            rung.query_rows.requests().get(),
        )
    });
    // ⛔ A SHARDED FORWARD HAS NO ONE-RANK RUN. Its consumes read the receive window the peer's
    // send fills, and its collectives have no one-rank reference, so it is gated on every rank at
    // once — below, once the covering slice is known. Which gate runs is the rung's WORLD, its
    // type; a sharded rung with no slice laws to stage its ranks by is a bake defect, refused by
    // name.
    use ktir_superdsc::collective::World;
    let sharded = match (<T as World>::SHARDED, rung.shards) {
        (false, _) => None,
        (true, Some(shards)) => Some(shards),
        (true, None) => {
            return Err(format!(
                "a {}-rank rung reached the gate with no slice laws to stage its ranks by",
                <T as World>::RANKS
            ));
        }
    };
    // ⛔ KEEP IN STEP with `eval_node`'s no-host-reference arms: an op listed
    // here that gains a reference makes the gate skip a graph it could check;
    // one missing here PANICS inside `eval_golden_buffers` with eval's own
    // message naming the op — both failures are loud, neither is silent.
    let unref_op = ir.nodes.iter().find(|n| {
        matches!(
            &n.op,
            SubOp::GateSplit { .. }
                | SubOp::LoadRows { .. }
                | SubOp::EmbeddingGather { .. }
                | SubOp::VisionRope
                | SubOp::VarlenAttention { .. }
                | SubOp::GatedDeltaNet
                | SubOp::Mamba2 { .. }
                | SubOp::MlaRopeQ { .. }
                | SubOp::MlaAppend { .. }
                | SubOp::MlaAttend { .. }
                | SubOp::KvEncode { .. }
                | SubOp::KvStage { .. }
                | SubOp::AttnPackedKv
                | SubOp::SampleRowsGather
                | SubOp::SampleRowsScatter
        )
    });
    if let Some(n) = unref_op {
        eprintln!(
            "[spyre-superdsc] NUMERIC GATE SKIP {fp}: t{} is {} — eval_node has no host \
             reference for that family yet (the KV-codec reference arms are the next \
             rung); this bundle's numbers are UNCHECKED",
            n.output.tensor.index(),
            n.op.name()
        );
        return Ok(());
    }
    // ── The prefill golden: the splice's DEAD-PREFIX law, restated for eval ──
    // A prefix-free rung (ActiveCap::NONE) lowers its AttnDecode with SWEPT == 0:
    // the prefix segment "keeps its VIEW and drops its compute" (`lower_attn`),
    // so the program attends only the chunk's own new block through the one-pass
    // arm. eval_node derives the query positions from the CONCATENATED input
    // region rows, and `lower_region` pins a SameForwardRopeAppend prefix at
    // `valid_len - 1` rows (>= 1) — the DECODE contract, where the runtime length
    // mask bounds the sweep to that same extent. The rung consumes no length mask
    // for the prefix (the one-pass arm reads only the `[mq, mq]` triangle), so the
    // The golden sees the prefix as the splice does: dead. `reslice_attn_prefix` re-slices those
    // inputs to `min(len, bound)` rows; the continuation probe below states a live bound.
    // ── The decode golden: a step at a REAL position, not the cache's last ──
    // `lower_region` pins a SameForwardRopeAppend prefix at `valid_len - 1` rows, and a paged
    // bundle's `valid_len` is its pool: the model's whole context. A step there attends every
    // slot of the pool, which no request reaches before its last token — and which the paged
    // walk's model-dtype softmax state cannot hold anyway when the keys score alike (the
    // denominator passes f16's 65504 past that many keys; spyre-inference's own state is the
    // model dtype too). The gate's decode step is at [`GATE_DECODE_CONTEXT`] instead — past ten
    // page boundaries, ending mid-page — the same kind of gate-local VIEW of the IR as the
    // prefill's dead prefix: the prefix regions are re-sliced, and the staging follows.
    let decode_reslice = prefill.is_none()
        && ir.nodes.iter().any(|n| {
            matches!(
                &n.op,
                SubOp::AttnDecode {
                    producer:
                        scratchy_subtile::subtile_ir::KvCacheProducer::SameForwardRopeAppend { .. },
                    ..
                }
            ) && n
                .inputs
                .get(1)
                .is_some_and(|r| r.region.rows.len() > rung.decode_context())
        });
    // The original IR, kept for the continuation probe below — its re-slice bounds the
    // ORIGINAL region lens, so it must clone from the un-viewed graph, never this view.
    let ir_in = ir;
    let ir_owned;
    let ir: &SubtileIR<F> = if prefill.is_some() || trunc.is_some() || decode_reslice {
        // The view's prefix bound — [`reslice_attn_prefix`]'s ONE law: a prompt chunk's
        // resident prefix ([`PrefillGate::start`] — 0 for the bake's own first-chunk
        // fixtures, the dead-prefix view a prefix-free rung lowers), or the decode gate's
        // bounded cache view.
        let bound = if let Some(pg) = prefill {
            Some(pg.start)
        } else if decode_reslice {
            Some(rung.decode_context())
        } else {
            None
        };
        ir_owned = gate_view(ir_in, bound, trunc);
        &ir_owned
    } else {
        ir
    };
    // ── The taint map: which tensors' values cross an fp8 payload's grid ──
    let mut tainted: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for node in &ir.nodes {
        let crosses = matches!(&node.op,
            SubOp::MatmulTile { weight, .. } if matches!(weight, GemmWeight::Fp8Dynamic))
            || matches!(&node.op,
            SubOp::AllRowsMatmul if node.inputs.len() == 4)
            || node
                .inputs
                .iter()
                .any(|r| tainted.contains(&(r.tensor.index() as u32)));
        if crosses {
            tainted.insert(node.output.tensor.index() as u32);
        }
    }
    // ⭐ THE COVERING SLICE'S BOUND SET — every tid the (possibly truncated)
    // bundle's programs READ OR WRITE at the PLACE-ID level (`groups` here IS
    // the truncated twin's own groups when truncating; the full bundle's
    // otherwise). The readback declaration below filters the golden tids on
    // this set — a stick demands a shape derivable from the launch IR
    // (`resident::build`'s `ids` walk), but the golden set can name tensors
    // the reroll folded out of every launch (measured: parity-tiny states
    // 142 golden tids against 130 launch output bindings), and those ghosts
    // have no view anywhere, so declaring them refuses the session at
    // construction. They were never observable and stay uncompared, exactly
    // as before — `build_spec`'s own produced/consumed sets are computed
    // from the same bindings this filter reads.
    let bound: std::collections::HashSet<u64> = groups
        .iter()
        .flat_map(|g| g.programs.iter())
        .flat_map(|p| p.args.iter())
        .map(|(_, id)| u64::from(id.tid()))
        .collect();
    // ⭐⭐ AND THE NODE-LEVEL COVERING = THE BOUND SET'S BACKWARD CLOSURE over
    //    the (tail-retargeted) IR. The bound set alone is NOT closed at the
    //    node level: a value the fusion SSA-forwards inside a segment has no
    //    PlaceId anywhere (measured: the tiny's t149, a RmsNorm output whose
    //    only consumer is a Reshape — the reshape is pure addressing, so the
    //    norm's product rides SSA into the next program and t149 never
    //    becomes a stick), yet the reference MUST still compute it — the
    //    kept consumer gathers the slot. One reverse pass over the
    //    topologically ordered nodes closes it transitively: a consumer is
    //    visited before every one of its producers, so keeping an output
    //    keeps its inputs, all the way back to the sources. The staging, the
    //    probe sources and the golden/walk node skips all filter on this one
    //    set — a node the closure does not hold is not an ancestor of
    //    anything the twin can observe, and nothing kept reads it.
    let covering_owned: Option<std::collections::HashSet<u64>> = trunc.map(|_| {
        let mut keep = bound.clone();
        for node in ir.nodes.iter().rev() {
            if keep.contains(&(node.output.tensor.index() as u64)) {
                for r in &node.inputs {
                    keep.insert(r.tensor.index() as u64);
                }
            }
        }
        keep
    });
    let covering: Option<&std::collections::HashSet<u64>> = covering_owned.as_ref();
    // ⭐ A SHARDED RUNG IS GATED ON EVERY RANK AT ONCE — see [`numeric_gate_sharded`]: its
    // consumes read the window the peers' sends fill, so the ranks step collective by collective.
    if let Some(shards) = sharded {
        let mut scope = String::new();
        if let Some(p) = prefill {
            scope.push_str(&format!(" [prefill mq={}]", p.mq));
        }
        if let Some(t) = trunc {
            scope.push_str(&format!(
                " [class-covering {}/{} layers]",
                t.layers.0, t.layers.1
            ));
        }
        return numeric_gate_sharded(ShardedGate {
            groups,
            ir,
            weight_ids,
            covering,
            tainted: &tainted,
            prefill,
            fp,
            cap,
            active_cap: rung.active_cap,
            query_rows: rung.query_rows,
            shards,
            blocks: rung.blocks,
            scope,
        });
    }
    // ── The probe: ONE staging for every gate (`stage_gate_probe`) — the one-rank gate's sources
    //    each draw their own tid's synth stream. ──
    let GateProbe {
        emu_weights,
        view_bytes,
        gemm,
        scale_rows,
        load_consts,
        staged_rope,
        sources,
        fp8_pool_bytes,
        page_slots,
    } = stage_gate_probe::<T, F>(
        ir,
        weight_ids,
        covering,
        prefill,
        rung,
        &|tid| tid as usize,
        None,
    )?;
    let view = StagedWeightView {
        bytes: &view_bytes,
        gemm: &gemm,
        scale_rows: &scale_rows,
        load_consts: &load_consts,
    };
    // ── Run the bundle on the emulator ──
    // The golden tids, in the writer's own first-seen order — each with the
    // registry name of the op that first produces it (`SubOp::name`, so no
    // parallel string table can drift) and that node's INPUT tids, carried
    // into every verdict row: a refusal then names the CLASSES that diverge
    // and hands the reader the input buffers to judge magnitude-dependent
    // mechanisms (a reduce's landing grid is a function of its input scale).
    let GoldenIndex {
        tids: golden_tids,
        op: golden_op,
        ins: golden_ins,
    } = GoldenIndex::of(ir);
    // ⭐ THE GATE DECLARES ITS OWN READBACK SET — the golden tids are the program's
    // RESULTS, not just the compare list. `observable_tids` is the honest set of
    // what a run leaves in observable state, and a tensor only earns that by being
    // consumed OUTSIDE its fused segment or by being a declared result; a bundle
    // small enough to fuse into ONE segment (measured: gemma-4-12b parity-tiny —
    // 130 launch nodes, all 142 golden tids, 1 fused segment, 0 outputs) has no
    // boundaries to cross, so an empty results list starves the gate to zero
    // observables and the "no overlap" refusal fires on a bundle nothing is wrong
    // with. Declaring the golden tids as results keeps every produced golden tensor
    // an HBM edge (`fuse_program`'s `is_intermediate` excludes results, so the store
    // is never SSA-forwarded away and every consumer LOADS the stored tile) — read
    // back and threaded. ⚠ THAT IS AN EXCHANGE-MODELLING CHANGE, NOT PURE READBACK:
    // a cross-launch golden edge the fusion would have forwarded as raw f32 SSA now
    // rounds through the storage dtype at its store — the same rounding the per-node
    // golden reference applies at every node exchange (and every card descriptor's
    // DLF16 store), where the forwarded edge applied none. The gated emu and the
    // reference now agree on WHERE values round, instead of the emu under-rounding
    // forwarded edges; a value pair straddling an f16 grid boundary can still move
    // apart by up to one ulp, so this is stated as a modelling change and the
    // granite calibration is its control — leg 5 (granite-3.1-8b dense under
    // the worker's spyre-emu feature) must stay green under the
    // declared-results instrument. It also makes the compare set
    // COMPLETE for every bundle,
    // not just the ones the emulator's LX live-set budget happens to split into
    // segments. `run_step`'s per-pass `outputs` stays the real readback mechanism;
    // `results` here only states what this session exists to observe.
    //
    // ⚔ AND ONLY THE GOLDEN TIDS THE LAUNCHES ACTUALLY BIND — the `bound`
    // set computed above the staging (the covering slice's own filter).
    let results: Vec<u64> = golden_tids
        .iter()
        .copied()
        .filter(|t| bound.contains(t))
        .collect();
    let refs: Vec<(&[bundle::LaunchGroup<'static, T>], &[u64])> = vec![(groups, &results)];
    // ⭐ THE SHAPE FLOOR — the krg's own tensor shapes, the tape's statement
    // the resident sticks allocate at LEAST. The emulator's view walk derives a
    // tid's extent only from views its arg→tid mappings reach, and a widened
    // reader whose view sits on an interior edge of a fused function is
    // invisible to it (measured: the argmax mint's PAD_V-wide logits row over
    // the lm-head matmul's narrower device-width out view). The floor is the
    // same authority `compute_bundle_layout` reserves from — the minted krg —
    // and it is a MAX, so it can only raise an allocation.
    let shape_floor: std::collections::HashMap<u64, usize> = ir
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (i as u64, t.rows.len() as usize * t.cols.len() as usize))
        .collect();
    // The gate's weights are SYNTHESIZED bytes (random draws, built tables, word rows) —
    // built, so owned; stated by wrapping at the boundary the session's provenance type
    // demands.
    let emu_weights = emu_weights
        .into_iter()
        .map(|(id, b, dt, s)| (id, crate::allocator::HostBytes::Owned(b), dt, s))
        .collect::<Vec<_>>();
    let mut session =
        crate::runner::SpyreSession::new_multi_floored(&refs, emu_weights, &shape_floor)
            .map_err(|e| format!("gate session: {e}"))?;
    stage_fp8_pools(&mut session, fp8_pool_bytes)?;
    let observables = session.observable_tids(0);
    let compare: Vec<(u64, usize)> = golden_tids
        .iter()
        .filter(|t| observables.contains(t))
        .map(|t| (*t, 0))
        .collect();
    if compare.is_empty() {
        return Err(format!(
            "the numeric gate found no observable tensors to compare for {fp} — \
             {} golden tids, {} observable tids, no overlap: the bundle and the \
             reference disagree about what this program even is",
            golden_tids.len(),
            observables.len()
        ));
    }
    // ── Compare at the floor, against the in-memory reference ──
    // The reference reads nothing the emulator run writes, so it evaluates on its own thread
    // while the session runs; both live until the judge either way.
    // `mut` in the judge: the teacher-forced walk borrows the golden's staged sources through it
    // (pointer-swapped per node, restored before return). The golden's rows below `real` are
    // clamp-invariant (a row's own position is its index while it is real), so ONE golden
    // serves both the full-rows probe and the pad probe below.
    let (out, mut eval_bufs) = std::thread::scope(|scope| {
        let golden = scope.spawn(|| {
            eval_golden_buffers(
                ir,
                &staged_rope,
                &view,
                covering,
                None,
                &|tid| tid as usize,
                packed,
            )
        });
        let out = session.run_step(0, sources, &compare);
        let golden = golden
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (out, golden)
    });
    let out = out.map_err(|e| format!("gate run: {e}"))?;
    let GateWorst {
        local_clean: worst_local_clean,
        local_fp8: worst_local_fp8,
        total_clean: worst_clean,
        total_fp8: worst_fp8,
    } = judge_gate_run(
        GateRun {
            ir,
            prefill,
            compare: &compare,
            out: &out,
            tainted: &tainted,
            golden_op: &golden_op,
            golden_ins: &golden_ins,
            view: &view,
            covering,
            fp,
            cap,
            peer: None,
            real: None,
            packed,
        },
        &mut eval_bufs,
    )?;
    let mut scope = String::new();
    if let Some(p) = prefill {
        scope.push_str(&format!(" [prefill mq={}]", p.mq));
    }
    if let Some(t) = trunc {
        scope.push_str(&format!(
            " [class-covering {}/{} layers]",
            t.layers.0, t.layers.1
        ));
    }
    // ⭐ THE RESIDENCY HIGH-WATER MARK, STATED ON EVERY PASS — a bundle that
    // fits must leave headroom, not fit by zero (the wall-5 law), and the
    // peak is the number that says so: the maximum live LX charge any core
    // reached across this gate's runs, over the per-core capacity.
    let (lx_peak, lx_cap) = (session.lx_peak_used(), session.lx_capacity());
    eprintln!(
        "[spyre-superdsc] NUMERIC GATE PASS {fp}: {} tensors at the floor (worst local \
         clean {worst_local_clean:.4}, worst local fp8-chained {worst_local_fp8:.4}; worst \
         total clean {worst_clean:.4}, worst total fp8-chained {worst_fp8:.4}; LX peak \
         {lx_peak} of {lx_cap} bytes, {:.1}% of capacity){scope}",
        compare.len(),
        if lx_cap > 0 {
            lx_peak as f64 * 100.0 / lx_cap as f64
        } else {
            f64::NAN
        }
    );
    // The pad probe: a prompt chunk shorter than its rung runs at `real < mq`, where the pad law's
    // duplicate KV write, clamped mask and clamped rope rows are live. Stage the rung at `real = mq
    // − 1` in a fresh session and judge the first `real` rows and the fold's answer row at `real −
    // 1`. The full-rows golden serves both: rows below `real` are clamp-invariant.
    if let Some(pg) = prefill
        && pg.mq > 1
    {
        let real = pg.mq - 1;
        // The SAME rung's gate, restated at the pad law — one staging fact changed
        // ([`PrefillGate::pad`]), every table the probe reads following it.
        let pad_gate = PrefillGate {
            pad: Some(real),
            ..pg.clone()
        };
        let GateProbe {
            emu_weights,
            view_bytes: _,
            gemm: _,
            scale_rows: _,
            load_consts: _,
            staged_rope: _,
            sources: pad_sources,
            fp8_pool_bytes: pad_fp8_pools,
            page_slots: _,
        } = stage_gate_probe::<T, F>(
            ir,
            weight_ids,
            covering,
            Some(&pad_gate),
            rung,
            &|tid| tid as usize,
            None,
        )?;
        let emu_weights = emu_weights
            .into_iter()
            .map(|(id, b, dt, s)| (id, crate::allocator::HostBytes::Owned(b), dt, s))
            .collect::<Vec<_>>();
        let mut session =
            crate::runner::SpyreSession::new_multi_floored(&refs, emu_weights, &shape_floor)
                .map_err(|e| format!("gate session (pad real={real}): {e}"))?;
        stage_fp8_pools(&mut session, pad_fp8_pools)?;
        let out = session
            .run_step(0, pad_sources, &compare)
            .map_err(|e| format!("gate run (pad real={real}): {e}"))?;
        let GateWorst {
            local_clean,
            local_fp8,
            total_clean,
            total_fp8,
        } = judge_gate_run(
            GateRun {
                ir,
                prefill,
                compare: &compare,
                out: &out,
                tainted: &tainted,
                golden_op: &golden_op,
                golden_ins: &golden_ins,
                view: &view,
                covering,
                fp,
                cap,
                peer: None,
                real: Some(real),
                packed,
            },
            &mut eval_bufs,
        )?;
        let (lx_peak, lx_cap) = (session.lx_peak_used(), session.lx_capacity());
        eprintln!(
            "[spyre-superdsc] NUMERIC GATE PASS {fp} [pad real={real}]: {} tensors at the floor \
             (worst local clean {local_clean:.4}, worst local fp8-chained {local_fp8:.4}; worst \
             total clean {total_clean:.4}, worst total fp8-chained {total_fp8:.4}; LX peak \
             {lx_peak} of {lx_cap} bytes, {:.1}% of capacity)",
            compare.len(),
            if lx_cap > 0 {
                lx_peak as f64 * 100.0 / lx_cap as f64
            } else {
                f64::NAN
            }
        );
    }
    // The continuation probe: a prefix-capable rung serves chunks past a resident prefix. Restate
    // the gate at one page boundary (`start = page_slots`): prefix regions live at `min(len,
    // start)` rows, rope rows and KV writes at `start..start+real`, the walk reading two pages.
    // Full rows first, then the widest pad.
    if let Some(pg) = prefill
        && rung.active_cap == ActiveCap::FULL
    {
        match page_slots {
            None => eprintln!(
                "[spyre-superdsc] NUMERIC GATE SKIP {fp}: the rung is prefix-capable \
                 (ActiveCap::FULL) but stages no paged step — no page boundary mints its \
                 continuation chunk; this bundle's continuation law is UNCHECKED"
            ),
            Some(slots) => {
                let cont_ir = gate_view(ir_in, Some(slots), trunc);
                // The pad law's own bisection: the full-rows chunk, then the widest pad the
                // rung admits (`mq > 1` — a one-row rung has no pad row to stage).
                let reals: Vec<Option<u32>> = if pg.mq > 1 {
                    vec![None, Some(pg.mq - 1)]
                } else {
                    vec![None]
                };
                for real in reals {
                    // The SAME rung's gate, restated at the boundary — one staging fact
                    // changed ([`PrefillGate::start`]), every table the probe reads
                    // following it through the type's own laws.
                    let cont_gate = PrefillGate {
                        start: slots,
                        pad: real,
                        ..pg.clone()
                    };
                    let GateProbe {
                        emu_weights,
                        view_bytes: _,
                        gemm: _,
                        scale_rows: _,
                        load_consts: _,
                        staged_rope: cont_rope,
                        sources: cont_sources,
                        fp8_pool_bytes: cont_fp8_pools,
                        page_slots: _,
                    } = stage_gate_probe::<T, F>(
                        &cont_ir,
                        weight_ids,
                        covering,
                        Some(&cont_gate),
                        rung,
                        &|tid| tid as usize,
                        None,
                    )?;
                    let emu_weights = emu_weights
                        .into_iter()
                        .map(|(id, b, dt, s)| (id, crate::allocator::HostBytes::Owned(b), dt, s))
                        .collect::<Vec<_>>();
                    let mut session = crate::runner::SpyreSession::new_multi_floored(
                        &refs,
                        emu_weights,
                        &shape_floor,
                    )
                    .map_err(|e| format!("gate session (continuation start={slots}): {e}"))?;
                    stage_fp8_pools(&mut session, cont_fp8_pools)?;
                    let out = session
                        .run_step(0, cont_sources, &compare)
                        .map_err(|e| format!("gate run (continuation start={slots}): {e}"))?;
                    // The continuation's OWN golden — the live prefix changes every
                    // attention product, so the main probe's buffers do not serve it.
                    let mut cont_bufs = eval_golden_buffers(
                        &cont_ir,
                        &cont_rope,
                        &view,
                        covering,
                        None,
                        &|tid| tid as usize,
                        packed,
                    );
                    let GateWorst {
                        local_clean,
                        local_fp8,
                        total_clean,
                        total_fp8,
                    } = judge_gate_run(
                        GateRun {
                            ir: &cont_ir,
                            prefill: Some(&cont_gate),
                            compare: &compare,
                            out: &out,
                            tainted: &tainted,
                            golden_op: &golden_op,
                            golden_ins: &golden_ins,
                            view: &view,
                            covering,
                            fp,
                            cap,
                            peer: None,
                            real,
                            packed,
                        },
                        &mut cont_bufs,
                    )?;
                    let (lx_peak, lx_cap) = (session.lx_peak_used(), session.lx_capacity());
                    let pad_tag = real.map(|r| format!(" pad real={r}")).unwrap_or_default();
                    eprintln!(
                        "[spyre-superdsc] NUMERIC GATE PASS {fp} [continuation \
                         start={slots}{pad_tag}]: {} tensors at the floor (worst local clean \
                         {local_clean:.4}, worst local fp8-chained {local_fp8:.4}; worst total \
                         clean {total_clean:.4}, worst total fp8-chained {total_fp8:.4}; LX peak \
                         {lx_peak} of {lx_cap} bytes, {:.1}% of capacity)",
                        compare.len(),
                        if lx_cap > 0 {
                            lx_peak as f64 * 100.0 / lx_cap as f64
                        } else {
                            f64::NAN
                        }
                    );
                }
            }
        }
    }
    Ok(())
}

/// One gated run, judged: its readback against its reference — the run's own inputs. One rank's
/// run of a sharded gate carries its world, whose buffers the reference's collectives read.
#[cfg(feature = "spyre-emu")]
struct GateRun<'a, F: RopeForm> {
    ir: &'a SubtileIR<F>,
    prefill: Option<&'a PrefillGate>,
    compare: &'a [(u64, usize)],
    out: &'a std::collections::HashMap<u64, Vec<f32>>,
    tainted: &'a std::collections::HashSet<u32>,
    golden_op: &'a std::collections::HashMap<u64, &'static str>,
    golden_ins: &'a std::collections::HashMap<u64, Vec<u32>>,
    view: &'a StagedWeightView<'a>,
    covering: Option<&'a std::collections::HashSet<u64>>,
    fp: &'a str,
    cap: u32,
    peer: Option<GatePeer<'a>>,
    /// The real rows this run was staged at (`None`: all). A padded run is judged on the first
    /// `real` rows of every per-token tensor and the fold's answer row at `real − 1`.
    real: Option<u32>,
    /// The packed window frame `(per-request width, requests)` for a prefill graph (`R = 1` solo);
    /// `None` for decode.
    packed: Option<(u32, u32)>,
}

/// A passing run's worst errors: each compared tensor's producing op's own execution (`local`) and
/// the chain's accumulation (`total`), clean and fp8-chained.
#[cfg(feature = "spyre-emu")]
struct GateWorst {
    local_clean: f32,
    local_fp8: f32,
    total_clean: f32,
    total_fp8: f32,
}

/// ⭐ THE GATE'S VERDICT ON ONE RUN — every compared tensor at its floor, judged on its producing
/// op's own execution (the teacher-forced walk), the refusal carrying its evidence. The one-rank
/// gate judges its one run here; the sharded gate each rank's.
#[cfg(feature = "spyre-emu")]
/// The fold's answer rows: request `r`'s is its window's last real row (`r·w + real − 1` padded,
/// `r·w + w − 1` full). The one statement every compare and the draw relocation read.
fn folded_answer_rows(w: u32, requests: u32, real: Option<u32>) -> Vec<u32> {
    let offset = real
        .map(|rz| rz.saturating_sub(1))
        .unwrap_or(w.saturating_sub(1));
    (0..requests).map(|r| r * w + offset).collect()
}

#[cfg(feature = "spyre-emu")]
fn judge_gate_run<F: RopeForm>(
    run: GateRun<'_, F>,
    eval_bufs: &mut [Vec<f32>],
) -> Result<GateWorst, String> {
    let GateRun {
        ir,
        prefill,
        compare,
        out,
        tainted,
        golden_op,
        golden_ins,
        view,
        covering,
        fp,
        cap,
        peer,
        real,
        packed,
    } = run;
    // ── Compare at the floor, against the in-memory reference ──
    const CLEAN_TOL: f32 = 5e-3;
    // The fp8 chains' slack over CLEAN_TOL: the quant model makes the e4m3 grid and
    // the ws mulf COMMON to both sides and the f16-stick model puts every exchanged
    // value on the stick grid, so what is left is the kernels' INTERNAL f16 islands
    // (rmsnorm's f16 inv-rms and pre-sum squares, rope's per-op muls, the attention's
    // f16 softmax tiles) — per-hop half-ulp terms that random-walk down forty-layer
    // chains onto collapsed streams. MEASURED, not guessed: after all three models
    // landed, granite's honest program tops out at rel 0.0124 over 522 tensors (the
    // six stragglers carry e == g to every printed digit), while the smallest defect
    // class the gate has convicted sits at 0.13 (the attention's o_proj consumers) —
    // 2e-2 holds 1.6x over the measured floor and 6.5x under the smallest garbage.
    // Transcribing each kernel's op order into the golden instead would couple the
    // reference to every kernel's internals — the wrong direction for a shared
    // `eval_node` law — so the slack IS the instrument for this class.
    const FP8_TOL: f32 = 2e-2;

    /// The tolerance one compared tensor grades at. ⭐ THE INDEX LAW IS ASKED
    /// FIRST (#813 review, item 3): the re-pointed result is an i32 stick read
    /// RAW, never fp8-quantized, so a stick that lands in a TAINTED (fp8)
    /// graph still grades at 0 — asking `is_fp8` first graded the stick at
    /// FP8_TOL on granite fp8-dynamic, where one whole wrong token is a
    /// 1-in-vocab rel that passes the fp8 bucket. Any divergence on the stick
    /// is a wrong token, whichever graph holds it.
    fn compare_tol(is_result_stick: bool, is_fp8: bool) -> f32 {
        if is_result_stick {
            0.0
        } else if is_fp8 {
            FP8_TOL
        } else {
            CLEAN_TOL
        }
    }

    let mut failures: Vec<String> = Vec::new();
    let mut worst_clean = 0f32;
    let mut worst_fp8 = 0f32;
    // The first divergences' opening elements — a refusal carries the SHAPE of
    // its garbage, not just the size: a constant g→e ratio indicts a scale law,
    // same-magnitude uncorrelated values indicts a layout, structured zeros
    // indict a binding that never landed.
    let mut first_fails: Vec<(u64, Vec<f32>, Vec<f32>)> = Vec::new();
    // Every judged tensor's verdict, kept for the refusal dump — the numbers the
    // loop already computed, so a refusal can carry its full per-layer curve.
    let mut verdicts: Vec<ComparedVerdict> = Vec::with_capacity(compare.len());
    // ⭐ THE LM-HEAD TAIL FOLD'S TIDS — by the splice's own predicate, the same
    // four conjuncts the lowering read (`is_prefill_lm_head_tail`), so the gate
    // states the fold the program actually carries, not a re-derived guess.
    // Prefill only: a decode bundle (rows-are-requests, m=1) never folds.
    let mut folded: std::collections::HashSet<u64> = if prefill.is_some() {
        ir.nodes
            .iter()
            .filter(|n| scratchy_triton_splice::is_prefill_lm_head_tail(n, ir, false))
            .map(|n| n.output.tensor.index() as u64)
            .collect()
    } else {
        Default::default()
    };
    // ⭐ EVERY TID ON THE ROW-LOCAL PATH FROM A FOLDED OUTPUT TO THE RESULT
    // RIDES THE FOLD — a forward closure to a fixpoint, keyed on the
    // structural facts, not set membership: a tid joins iff its producer is
    // one of the splice's own row-local tail ops (`row_local_tail_op` — the
    // same classifier that admits the fold), it consumes a fold-family
    // tensor, and it feeds the result through the same row-local walk
    // (`tensor_feeds_result_through_row_local_ops`) — so nothing un-folded
    // can ride in. The front end column-chunks a wide pointwise tail op past
    // the predicate's width conjunct (`n_blocks(out_cols, nb)` chunks
    // Silu/Mul/Add/ScalarMul/SiluMul — measured: granite's 49155-wide logits
    // ScalarMul is 7 region-slice nodes of 8192 cols, so none matches and the
    // tail op stays un-folded, the splice's documented cost-only shape:
    // "row 0 is still right ... the device pays mq−1 rows of reads of
    // unwritten logits for nothing"). Those chunks still scale the folded
    // matmul's row-0 (= LAST-row) product — row-locally, guaranteed by this
    // same walk — so each path tid's row 0 is the fold's product and its
    // rows 1+ are the dead stick: it takes the same last-row-vs-row-0 law
    // (measured on the granite refusal dump: last-row rel 0.00049 at the fp8
    // floor, rows 1-30 exactly zero; the plain law reads 1.0136). The
    // sampler mint re-points the rung's RESULT to the idx stick, so the
    // scaled logits between the fold and the draw are a compared
    // INTERMEDIATE, not the result — without the closure they took the
    // plain law and refused (measured: bundle 55d6eadfdf521a5c, t1155's
    // seven chunk locals 1.008-1.014). A no-op when the tail's own op
    // matched whole-region (gemma's TanhSoftCap already put the result in
    // the set). The result itself rides when its own producer walks in, and
    // the idx stick's compare stays EXACT (`result_is_index`, tolerance 0):
    // the idx readback is one row, `tail_fold`'s shape conjunct turns it
    // down and it falls to the plain exact compare below.
    loop {
        let mut grew = false;
        for n in &ir.nodes {
            let out = n.output.tensor.index() as u64;
            if folded.contains(&out) {
                continue;
            }
            if n.inputs
                .iter()
                .any(|i| folded.contains(&(i.tensor.index() as u64)))
                && scratchy_triton_splice::row_local_tail_op(&n.op)
                && scratchy_triton_splice::tensor_feeds_result_through_row_local_ops(
                    ir,
                    n.output.tensor,
                )
            {
                folded.insert(out);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    // ⭐ THE RESULT'S OWN DTYPE — the same fact the wiring ships
    // (`result_dtype_of_ir`). An INTEGER result is an INDEX stick, and a
    // tolerance over indices is a category error: one lane off is a WRONG
    // TOKEN, not accumulation noise, and its rel (1/40017 ≈ 2.5e-5 on
    // granite) sails under CLEAN_TOL — the gate would certify an argmax that
    // picked the wrong word. The numeric legs already pin the fixture's idx
    // exactly (64/64 lanes); this states the same law for the rung's ANSWER,
    // post-re-point: the result compares EXACTLY (tolerance 0).
    let result_is_index = matches!(
        crate::lower_subtile_tape_to_ktir::result_dtype_of_ir(ir),
        Ok(scratchy_tensors::DType::I32) | Ok(scratchy_tensors::DType::U32)
    );
    // The fold's frame, derived once: a prefill rung's rows are one window per request (`w·R`); a
    // decode bundle has none.
    let mq_rows = prefill.map(|p| p.mq as usize).unwrap_or(1);
    let (w, requests, graph_rows) = match packed {
        Some((w, r)) => {
            let (w, r) = (w as usize, r as usize);
            (w, r, w * r)
        }
        None => (mq_rows, 1, mq_rows),
    };
    let answers = folded_answer_rows(w as u32, requests as u32, real);
    let real_rows = real.map(|rz| rz as usize);
    // The draw's golden is per probe: the answer row is the one golden product that is not
    // clamp-invariant. Relocate the folded root's answer rows to rows `0..S` (the write law the
    // walk's pin states), evaluate the Sample over them, then restore the root's window. Prefill
    // only.
    if let Some(sample) = ir
        .nodes
        .iter()
        .find(|n| matches!(n.op, SubOp::Sample { .. }))
        && let Some(&logits_in) = sample.inputs.first()
        && folded.contains(&(logits_in.tensor.index() as u64))
        && ir.tensors[logits_in.tensor.index()].rows.len() as usize == graph_rows
    {
        let t = logits_in.tensor.index();
        let region = &logits_in.region;
        let stride = ir.tensors[t].cols.len() as usize;
        assert_eq!(
            (
                region.rows.start as usize,
                region.rows.len() as usize,
                region.cols.start as usize,
                region.cols.len() as usize
            ),
            (0, requests, 0, stride),
            "the folded Sample's input region is the stick's rows 0..S, full width"
        );
        let buf_len = eval_bufs[t].len();
        assert_eq!(
            buf_len,
            graph_rows * stride,
            "the folded Sample's root is a compared whole stick"
        );
        let save: Vec<f32> = eval_bufs[t][..requests * stride].to_vec();
        for (r, &a) in answers.iter().enumerate() {
            let (from, to) = (a as usize * stride, r * stride);
            eval_bufs[t].copy_within(from..from + stride, to);
        }
        let draws = scratchy_subtile::subtile_ir::eval_node(
            sample,
            ir,
            scratchy_subtile::subtile_ir::AttnScaleSite::InKernel,
            eval_bufs,
        );
        eval_bufs[t][..save.len()].copy_from_slice(&save);
        let idx_t = sample.output.tensor.index();
        assert_eq!(
            eval_bufs[idx_t].len(),
            draws.len(),
            "the idx stick's golden buffer is the Sample's own product size"
        );
        eval_bufs[idx_t].copy_from_slice(&draws);
    }
    for &(tid, _) in compare {
        let g_full = &eval_bufs[tid as usize];
        let e = match out.get(&tid) {
            Some(v) => v,
            None => {
                failures.push(format!("t{tid}: no readback"));
                continue;
            }
        };
        // The fold is a documented transform, not a defect: the splice lowers
        // the result-width tail to m=S over the requests' answer rows (the
        // last-row extraction feeding the re-lowered ops; this golden's rung
        // is one request, so S = 1), so those tids' program product is S
        // rows — rows 0..S of a readback whose STICK the IR still sizes at
        // [mq, cols] (the program never writes past row S; measured: t302's
        // stick read back 19 rows with rows 1-18 all zero). The compare
        // states the fold's own
        // law — the golden's LAST row against the emu's row 0 (the
        // `selector_lastrow_col` extraction the lowering pins) — so a fold
        // that grabs the WRONG row still diverges. A tid that comes back
        // shorter than one row without matching the predicate takes the plain
        // law below, which refuses.
        let tail_fold = folded.contains(&tid)
            && !g_full.is_empty()
            && !e.is_empty()
            && g_full.len().is_multiple_of(graph_rows)
            && g_full.len() / graph_rows <= e.len()
            // Only a graph-row-framed folded tid (rows `w·R`, the logits) takes the per-request
            // last-row compare; an S-framed one (the idx stick) is compared exactly below.
            && ir.tensors[tid as usize].rows.len() as usize == graph_rows;
        // A run staged at `real` rows is judged on each request's first `real` rows of a
        // graph-row-framed tensor, and the fold's answer rows at `real − 1`, never on pad rows.
        let owned: Option<(Vec<f32>, Vec<f32>)> = if tail_fold {
            // The fold's S answer rows (`folded_answer_rows`) compare against the emulator's rows
            // `0..S` in request order.
            let cols = g_full.len() / graph_rows;
            let mut gs = Vec::with_capacity(requests * cols);
            let mut es = Vec::with_capacity(requests * cols);
            for r in 0..requests {
                let at = answers[r] as usize * cols;
                gs.extend_from_slice(&g_full[at..at + cols]);
                if r * cols < e.len() {
                    es.extend_from_slice(&e[r * cols..(r * cols + cols).min(e.len())]);
                }
            }
            Some((gs, es))
        } else if let (Some(rz), true) = (
            real_rows,
            graph_rows > 1 && ir.tensors[tid as usize].rows.len() as usize == graph_rows,
        ) {
            let cols = g_full.len() / graph_rows;
            let mut gs = Vec::new();
            let mut es = Vec::new();
            for q in 0..graph_rows {
                if q % w >= rz {
                    continue;
                }
                let at = q * cols;
                if at < g_full.len() {
                    gs.extend_from_slice(&g_full[at..(at + cols).min(g_full.len())]);
                }
                if at < e.len() {
                    es.extend_from_slice(&e[at..(at + cols).min(e.len())]);
                }
            }
            Some((gs, es))
        } else {
            None
        };
        let (g, e): (&[f32], &[f32]) = match &owned {
            Some((gs, es)) => (gs, es),
            None => (g_full, e),
        };
        let n = g.len().min(e.len());
        if n == 0 {
            continue;
        }
        let gsum: f32 = g.iter().take(n).map(|x| x.abs()).sum();
        let esum: f32 = e.iter().take(n).map(|x| x.abs()).sum();
        if gsum < 1e-6 && esum < 1e-6 {
            continue; // both dead — nothing to state
        }
        let dsum: f32 = g
            .iter()
            .zip(e.iter())
            .take(n)
            .map(|(a, b)| (a - b).abs())
            .sum();
        let rel = dsum / gsum.max(1e-6);
        let is_fp8 = tainted.contains(&(tid as u32));
        // The index stick's exact law above — and the index law is asked FIRST
        // (#813 review, item 3): see [`compare_tol`].
        let tol = compare_tol(result_is_index && tid == ir.result.index() as u64, is_fp8);
        verdicts.push(ComparedVerdict {
            tid,
            n,
            rel,
            tol,
            fp8: is_fp8,
            op: golden_op.get(&tid).copied().unwrap_or("?"),
            ins: golden_ins.get(&tid).cloned().unwrap_or_default(),
        });
        if is_fp8 {
            worst_fp8 = worst_fp8.max(rel);
        } else {
            worst_clean = worst_clean.max(rel);
        }
    }
    // ⭐ THE VERDICT IS THE OP'S OWN EXECUTION, NOT THE CHAIN'S ACCUMULATION —
    //    the teacher-forced walk runs on EVERY gate now (pass or refuse), and
    //    the gate refuses on each compared tensor's `local`: its producing
    //    op's own error over the EMULATOR'S OWN inputs, at the same
    //    tolerances. MEASURED (gemma-4-12b): every class's local sits at its
    //    floor with depth (worst clean 0.0009, worst fp8 0.016, matmuls
    //    bit-exact) while the total rel grows to 0.29 at the logits — the
    //    fp8 chain's floor noise amplified by the network itself (a golden
    //    restarted from the emu's state at 75% depth tracks the emu to 3% of
    //    the divergence), which the model's conditioning owns, not the
    //    emulator's execution; judging the total refused that model forever.
    //    The local still convicts every execution defect the total ever did
    //    — staging, wiring and readback position each show local ≈ the
    //    corruption at their site (smallest convicted class: rel 0.13; a
    //    wrong bind: local ≈ 1) — 8x and 60x over the 12b's worst local.
    //    The total stays a REPORTED statistic beside the verdict; a compared
    //    tensor with no split row (a folded-only producer, or a readback too
    //    short to region-slice) falls back to the total at the same
    //    tolerance — the pre-split rule — so no compared tensor escapes
    //    judgment.
    let (walk_tf, split) = teacher_forced_walk(
        ir,
        eval_bufs,
        EmuReadback {
            own: out,
            peer,
            real,
            packed,
        },
        tainted,
        &folded,
        view,
        covering,
    );
    drop(walk_tf);
    let mut local_by_tid: std::collections::HashMap<u64, f32> =
        std::collections::HashMap::with_capacity(split.len());
    for row in &split {
        let worst = local_by_tid.entry(row.tid).or_insert(0f32);
        *worst = (*worst).max(row.local);
    }
    let mut worst_local_clean = 0f32;
    let mut worst_local_fp8 = 0f32;
    for v in &verdicts {
        let local = local_by_tid.get(&v.tid).copied();
        if let Some(l) = local {
            if v.fp8 {
                worst_local_fp8 = worst_local_fp8.max(l);
            } else {
                worst_local_clean = worst_local_clean.max(l);
            }
        }
        let judged = local.unwrap_or(v.rel);
        if judged > v.tol {
            let g = &eval_bufs[v.tid as usize];
            if first_fails.len() < 4
                && let Some(e) = out.get(&v.tid)
            {
                first_fails.push((
                    v.tid,
                    g.iter().take(8).copied().collect(),
                    e.iter().take(8).copied().collect(),
                ));
            }
            let gsum: f32 = g.iter().take(v.n).map(|x| x.abs()).sum();
            failures.push(format!(
                "t{}: {} {judged:.4} > {} ({}), total rel {:.4}, mean|g| {:.4}, {} elems",
                v.tid,
                if local.is_some() {
                    "local"
                } else {
                    "total, no split row"
                },
                v.tol,
                if v.fp8 { "fp8-chained" } else { "clean chain" },
                v.rel,
                gsum / v.n as f32,
                v.n
            ));
        }
    }
    if !failures.is_empty() {
        let samples: Vec<String> = first_fails
            .iter()
            .map(|(t, g, e)| {
                let gs: Vec<String> = g.iter().map(|v| format!("{v:.5}")).collect();
                let es: Vec<String> = e.iter().map(|v| format!("{v:.5}")).collect();
                format!("t{t}: g=[{}] e=[{}]", gs.join(","), es.join(","))
            })
            .collect();
        let mut restarts: Vec<RestartVerdict> = Vec::new();
        for frac in [0.25f32, 0.5, 0.75] {
            let cutoff = ((compare.len() as f32 * frac) as usize).clamp(1, compare.len());
            let overlay: std::collections::HashMap<u64, Vec<f32>> = compare[..cutoff]
                .iter()
                .filter_map(|(t, _)| out.get(t).map(|v| (*t, v.clone())))
                .collect();
            let (tf, _rows) = teacher_forced_walk(
                ir,
                eval_bufs,
                EmuReadback {
                    own: &overlay,
                    peer,
                    real,
                    packed,
                },
                tainted,
                &folded,
                view,
                covering,
            );
            let tail = compare.len() - (compare.len() / 10).clamp(1, compare.len() / 2);
            let mut tracks: Vec<f32> = Vec::new();
            let mut contracts: Vec<f32> = Vec::new();
            for (t, _) in &compare[tail..] {
                if let (Some(e), Some(g), Some(tv)) =
                    (out.get(t), eval_bufs.get(*t as usize), tf.get(*t as usize))
                {
                    tracks.push(rel_l1(tv, e));
                    contracts.push(rel_l1(tv, g));
                }
            }
            tracks.sort_by(|a, b| a.total_cmp(b));
            contracts.sort_by(|a, b| a.total_cmp(b));
            let med = |v: &[f32]| v[v.len() / 2];
            let (lt, _) = compare[compare.len() - 1];
            let (track_last, contract_last, direct_last) = match (
                out.get(&lt),
                eval_bufs.get(lt as usize),
                tf.get(lt as usize),
            ) {
                (Some(e), Some(g), Some(tv)) => (rel_l1(tv, e), rel_l1(tv, g), rel_l1(e, g)),
                (Some(e), Some(g), None) => (f32::NAN, f32::NAN, rel_l1(e, g)),
                _ => (f32::NAN, f32::NAN, f32::NAN),
            };
            restarts.push(RestartVerdict {
                from_frac: frac,
                from_tid: compare[cutoff - 1].0,
                tail_n: tracks.len(),
                track_med: if tracks.is_empty() {
                    f32::NAN
                } else {
                    med(&tracks)
                },
                contract_med: if contracts.is_empty() {
                    f32::NAN
                } else {
                    med(&contracts)
                },
                track_last,
                contract_last,
                direct_last,
            });
        }
        // ⭐ THE REFUSAL DUMPS ITS EVIDENCE — [`write_refusal_dump`]'s law. The note
        // names the dir when the write landed and the error when it did not; either
        // way the refusal itself is the same verdict it always was.
        let evidence = RefusalEvidence {
            split: &split,
            restarts: &restarts,
        };
        let dump_note =
            match write_refusal_dump(fp, cap, &failures, &verdicts, eval_bufs, out, &evidence) {
                Ok(dir) => format!(" — full dump: {}", dir.display()),
                Err(e) => format!(" — dump failed: {e}"),
            };
        return Err(format!(
            "{} of {} compared tensors diverge beyond the quant floor in their producing \
             op's OWN execution: [{}] — first divergences: {}{dump_note}",
            failures.len(),
            compare.len(),
            failures.join("; "),
            samples.join(" | ")
        ));
    }
    Ok(GateWorst {
        local_clean: worst_local_clean,
        local_fp8: worst_local_fp8,
        total_clean: worst_clean,
        total_fp8: worst_fp8,
    })
}

/// Every tensor the reference computes, in the writer's own first-seen order — each with the
/// registry name of the op that first produces it (`SubOp::name`, so no parallel string table can
/// drift) and that node's INPUT tids, carried into every verdict row: a refusal then names the
/// CLASSES that diverge and hands the reader the input buffers to judge magnitude-dependent
/// mechanisms (a reduce's landing grid is a function of its input scale).
#[cfg(feature = "spyre-emu")]
struct GoldenIndex {
    tids: Vec<u64>,
    op: std::collections::HashMap<u64, &'static str>,
    ins: std::collections::HashMap<u64, Vec<u32>>,
}

#[cfg(feature = "spyre-emu")]
impl GoldenIndex {
    fn of<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        let mut seen = std::collections::HashSet::new();
        let mut index = Self {
            tids: Vec::new(),
            op: std::collections::HashMap::new(),
            ins: std::collections::HashMap::new(),
        };
        for n in &ir.nodes {
            let t = n.output.tensor.index() as u64;
            if seen.insert(t) {
                index.tids.push(t);
                index.op.insert(t, n.op.name());
                index.ins.insert(
                    t,
                    n.inputs.iter().map(|r| r.tensor.index() as u32).collect(),
                );
            }
        }
        index
    }
}

/// A sharded rung under the sharded gate — what [`numeric_gate`] hands [`numeric_gate_sharded`]
/// once its covering slice and taint map are known.
#[cfg(feature = "spyre-emu")]
struct ShardedGate<'a, T: ktir_superdsc::collective::Tp, F: RopeForm> {
    groups: &'a [bundle::LaunchGroup<'static, T>],
    ir: &'a SubtileIR<F>,
    weight_ids: &'a std::collections::HashSet<u32>,
    covering: Option<&'a std::collections::HashSet<u64>>,
    tainted: &'a std::collections::HashSet<u32>,
    prefill: Option<&'a PrefillGate>,
    // The rung's own facts, carried loose — fp, cap, the sweep, the query extents — plus
    // the shard law as its OWN typed field: `shards: &[SourceShard]`, not an Option to
    // recover from the rung. The sharded gate cannot be BUILT without its shards, so
    // nothing on this path unwraps.
    fp: &'a str,
    cap: u32,
    active_cap: ActiveCap,
    query_rows: scratchy_triton_splice::GraphExtent,
    shards: &'a [scratchy_subtile::tensor_parallel::SourceShard],
    blocks: &'a crate::routed_block::RoutedBlocks,
    scope: String,
}

/// ⭐⭐ THE SHARDED GATE — a sharded rung, run on EVERY rank at once and judged against the
/// sharded reference. The review's law (#1009, item 3): the bundle's own consumes read the window
/// the peer's send filled, so the gate steps the ranks' emulator sessions collective by collective,
/// exactly as the cards step: each rank runs up to its next consume, the PEER's operand fragment —
/// what the peer's F-send would land — is staged into this rank's receive window, and the consume
/// runs over it. Then:
///
/// - each rank's run is judged against its OWN reference ([`judge_gate_run`], the one-rank gate's
///   verdict) — the rank's graph evaluated with its collectives read across ranks
///   ([`GatePeer`], `tensor_parallel::eval_collective`'s law), the lockstep golden settled to a
///   fixed point (each pass resolves one more collective);
/// - every value the reference holds bit-identical on every rank — a REPLICATED value — must come
///   back bit-identical from every emulated rank (the canonical reduction order's promise).
///
/// A rank's slice of a sharded source draws its own synth stream, so the ranks' partials differ
/// and a consume that read its own operand twice, or the window at the wrong offset, diverges;
/// replicated sources are the same on every rank, as they are on the cards.
#[cfg(feature = "spyre-emu")]
fn numeric_gate_sharded<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    gate: ShardedGate<'_, T, F>,
) -> Result<(), String> {
    use crate::bundle_code::collective::{Rank, plays_on, ranks as all_ranks};
    use scratchy_subtile::tensor_parallel::SourceShard;
    let ShardedGate {
        groups,
        ir,
        weight_ids,
        covering,
        tainted,
        prefill,
        fp,
        cap,
        active_cap,
        query_rows,
        shards,
        blocks,
        scope,
    } = gate;
    // The world the bake sharded the rung for is the rung's type.
    let ranks: Vec<Rank<T>> = all_ranks::<T>().collect();
    // ── Each rank's probe: its slices of the sharded sources on a stream of their own (ONE seed,
    //    read by the session's staging and by the reference alike) ──
    const RANK_STREAM: usize = 1 << 28;
    let seed = |r: usize| {
        move |tid: u32| match shards.get(tid as usize) {
            Some(SourceShard::Whole) | None => tid as usize,
            Some(_) => tid as usize + r * RANK_STREAM,
        }
    };
    // The probe lowers under the rung's sweep and query extents — the same GateRung
    // shape the one-rank gate hands it, wrapped (never unwrapped) with this gate's own
    // typed shard slice.
    let probe_rung = GateRung {
        fp,
        cap,
        active_cap,
        query_rows,
        shards: Some(shards),
        blocks,
    };
    // ⭐ THE PACKED WINDOW FRAME — the rung's own `QueryExtent` pair for every
    // prefill rung (`R = 1` at a solo chunk, where the frame is the identity);
    // `None` for decode, whose rows-are-requests law stands as it has always
    // read. The one-rank gate's own law, stated from this gate's `query_rows`.
    let packed: Option<(u32, u32)> =
        prefill.map(|_| (query_rows.per_request().get(), query_rows.requests().get()));
    let mut probes: Vec<GateProbe> = Vec::with_capacity(ranks.len());
    for me in &ranks {
        probes.push(stage_gate_probe::<T, F>(
            ir,
            weight_ids,
            covering,
            prefill,
            &probe_rung,
            &seed(me.get() as usize),
            Some(*me),
        )?);
    }
    let golden_index = GoldenIndex::of(ir);
    let shape_floor: std::collections::HashMap<u64, usize> = ir
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (i as u64, t.rows.len() as usize * t.cols.len() as usize))
        .collect();
    // ── Each rank's session: its played groups, cut before every consume ──
    let segments = |me: Rank<T>| -> Vec<Vec<bundle::LaunchGroup<'static, T>>> {
        let mut segs: Vec<Vec<bundle::LaunchGroup<'static, T>>> = vec![Vec::new()];
        for g in groups.iter().filter(|g| plays_on(g.kv.tp, me)) {
            if g.kv.tp.is_some() && segs.last().is_some_and(|s| !s.is_empty()) {
                segs.push(Vec::new());
            }
            if let Some(s) = segs.last_mut() {
                s.push(g.clone());
            }
        }
        segs
    };
    let segs: Vec<Vec<Vec<bundle::LaunchGroup<'static, T>>>> =
        ranks.iter().map(|&me| segments(me)).collect();
    let nseg = segs[0].len();
    if segs.iter().any(|s| s.len() != nseg) {
        return Err(format!(
            "the ranks cut into {:?} segments — every rank meets every collective",
            segs.iter().map(Vec::len).collect::<Vec<_>>()
        ));
    }
    let mut sessions = Vec::with_capacity(ranks.len());
    let mut observables: Vec<Vec<Vec<u64>>> = Vec::with_capacity(ranks.len());
    for (r, rank_segs) in segs.iter().enumerate() {
        let results: Vec<Vec<u64>> = rank_segs
            .iter()
            .map(|seg| {
                let bound: std::collections::HashSet<u64> = seg
                    .iter()
                    .flat_map(|g| g.programs.iter())
                    .flat_map(|p| p.args.iter())
                    .map(|(_, id)| u64::from(id.tid()))
                    .collect();
                golden_index
                    .tids
                    .iter()
                    .copied()
                    .filter(|t| bound.contains(t))
                    .collect()
            })
            .collect();
        let refs: Vec<(&[bundle::LaunchGroup<'static, T>], &[u64])> = rank_segs
            .iter()
            .zip(&results)
            .map(|(seg, res)| (seg.as_slice(), res.as_slice()))
            .collect();
        let mut session = crate::runner::SpyreSession::new_multi_floored(
            &refs,
            std::mem::take(&mut probes[r].emu_weights)
                .into_iter()
                .map(|(id, b, dt, s)| (id, crate::allocator::HostBytes::Owned(b), dt, s))
                .collect::<Vec<_>>(),
            &shape_floor,
        )
        .map_err(|e| format!("rank {r}'s gate session: {e}"))?;
        stage_fp8_pools(&mut session, std::mem::take(&mut probes[r].fp8_pool_bytes))?;
        observables.push((0..nseg).map(|k| session.observable_tids(k)).collect());
        sessions.push(session);
    }
    // ── The lockstep run: segment k on every rank, then every peer's block of the window cut each
    //    rank's next consume reads gets that peer's fragment of the operand it names — what the
    //    peer's F-send lands ──
    // ⛔ THE OPERAND IS THE IR NODE'S, NOT THE BAKED CONSUME'S. A rolled body bakes ONE consume per
    // class and replays it per layer; its `TpConsume::operand` names the class's tid, and the card's
    // send reaches layer `l`'s copy through the launch's layer shift. The gate has no shift to
    // apply, so it reads each segment's collective off the graph it lowered: segment `k + 1` opens
    // with the consume of the `k`-th collective node, whose input IS that layer's operand.
    // The covering slice's own: a truncated bundle carries only the kept layers' consumes.
    let collective_nodes: Vec<&scratchy_subtile::subtile_ir::SubtileNode<F>> = ir
        .nodes
        .iter()
        .filter(|n| {
            is_collective(&n.op)
                && covering.is_none_or(|c| c.contains(&(n.output.tensor.index() as u64)))
        })
        .collect();
    // ⭐ ONE EXCHANGE PER CONSUME — the law the lowering emits by: an all-gather one, an
    // all-reduce one per pairwise round, a reduce-scatter its one scatter, each opening its own
    // segment. A step names its collective node and its exchange; what it sends is the node's
    // operand, or for a later round the running sum the round before wrote
    // (`lower_subtile_tape_to_ktir::exchange_operand`, the emitter's own law). A scatter's
    // exchange is the operand's own — rank 0's block, a fact the node does not carry — so it is
    // read off the baked consume that opens its segment.
    type Step<'n, F, T> = (
        &'n scratchy_subtile::subtile_ir::SubtileNode<F>,
        crate::bundle_code::collective::Exchange<T>,
    );
    let mut steps: Vec<Step<'_, F, T>> = Vec::new();
    // Each step's consume opens the segment after the last: segment 0 runs before any
    // collective, and every step opens exactly one segment.
    let mut next_seg = 1usize;
    for n in &collective_nodes {
        match &n.op {
            SubOp::AllReduce => {
                for round in crate::bundle_code::collective::pairwise_rounds::<T>() {
                    steps.push((
                        *n,
                        crate::bundle_code::collective::Exchange::Pairwise(round),
                    ));
                    next_seg += 1;
                }
            }
            SubOp::AllGather { .. } => {
                steps.push((*n, crate::bundle_code::collective::Exchange::EveryPeer));
                next_seg += 1;
            }
            SubOp::ReduceScatter { .. } => {
                let exchange = segs[0]
                    .get(next_seg)
                    .and_then(|s| s.first())
                    .and_then(|g| g.kv.tp)
                    .map(|c| c.exchange)
                    .ok_or_else(|| {
                        format!("segment {next_seg} does not open with a reduce-scatter consume")
                    })?;
                steps.push((*n, exchange));
                next_seg += 1;
            }
            // `collective_nodes` holds only the ops `is_collective` passes.
            _ => unreachable!("a collective node that is no collective"),
        }
    }
    let sent = |(n, exchange): Step<'_, F, T>| {
        crate::lower_subtile_tape_to_ktir::exchange_operand(n, exchange)
    };
    if steps.len() + 1 != nseg {
        return Err(format!(
            "{} segment(s) for {} collective exchange(s) of {} collective node(s) — a consume per \
             exchange",
            nseg,
            steps.len(),
            collective_nodes.len()
        ));
    }
    let mut outs: Vec<std::collections::HashMap<u64, Vec<f32>>> =
        vec![std::collections::HashMap::new(); ranks.len()];
    // A staged window block: `run_step`'s source — the block's tid, its values, their shape.
    type StagedWindow = (u64, Vec<f32>, Vec<usize>);
    let mut windows: Vec<Vec<StagedWindow>> = vec![Vec::new(); ranks.len()];
    for k in 0..nseg {
        for (r, session) in sessions.iter_mut().enumerate() {
            let sources = if k == 0 {
                std::mem::take(&mut probes[r].sources)
            } else {
                let staged = std::mem::take(&mut windows[r]);
                let peers = segs[r][k]
                    .first()
                    .and_then(|g| g.kv.tp)
                    .map_or(0, |c| c.peers().count());
                if staged.len() != peers {
                    return Err(format!(
                        "rank {r} reached segment {k} with {} of its exchange's {peers} peers' \
                         blocks staged",
                        staged.len(),
                    ));
                }
                staged
            };
            let mut want: Vec<(u64, usize)> = golden_index
                .tids
                .iter()
                .filter(|t| observables[r][k].contains(t))
                .map(|t| (*t, 0))
                .collect();
            if let Some(&step) = steps.get(k) {
                let t = sent(step).tensor.index() as u64;
                if !want.iter().any(|(w, _)| *w == t) {
                    want.push((t, 0));
                }
            }
            let o = session
                .run_step(k, sources, &want)
                .map_err(|e| format!("rank {r} segment {k}: {e}"))?;
            outs[r].extend(o);
        }
        if k + 1 == nseg {
            break;
        }
        for (r, window) in windows.iter_mut().enumerate() {
            // The cut is the RECEIVER's consume's — the one its programs read.
            let Some(mine) = segs[r][k + 1].first().and_then(|g| g.kv.tp) else {
                return Err(format!(
                    "rank {r}'s segment {} does not open with a consume",
                    k + 1
                ));
            };
            // The peers the receiver's consume waits on — every peer for an all-gather, the
            // round's partner for an all-reduce round — each landing what it sends.
            for peer in mine.peers() {
                let p = peer.get() as usize;
                let Some(c) = segs[p][k + 1].first().and_then(|g| g.kv.tp) else {
                    return Err(format!(
                        "rank {p}'s segment {} does not open with a consume",
                        k + 1
                    ));
                };
                let x = sent(steps[k]);
                let tid = x.tensor.index();
                let t = ir.tensors[tid];
                let (rows, cols) = (t.rows.len() as usize, t.cols.len() as usize);
                let v = outs[p].get(&(tid as u64)).ok_or_else(|| {
                    format!(
                        "rank {p}'s operand t{tid} for consume {} was not read back",
                        k + 1
                    )
                })?;
                // The fragment's columns are the operand REGION's (`send_fragment` cuts the
                // region) — and it is the block THIS RECEIVER is sent: a scatter's every peer
                // lands the receiver's own column block of its operand, not one payload for all
                // (`TpConsume::send_fragment`); every other exchange's one fragment.
                let f = c.send_fragment(mine.plays_at);
                let (r0, fr) = (x.region.rows.start as usize, f.rows() as usize);
                let (c0, fc) = (
                    (x.region.cols.start + f.first_col()) as usize,
                    f.cols() as usize,
                );
                if r0 + fr > rows || c0 + fc > cols || v.len() < rows * cols {
                    return Err(format!(
                        "rank {p}'s operand t{tid} [{rows}, {cols}] ({} read back) cannot hold \
                         the fragment rows {fr} cols [{c0}, {})",
                        v.len(),
                        c0 + fc
                    ));
                }
                let mut win = Vec::with_capacity(fr * fc);
                for i in r0..r0 + fr {
                    win.extend_from_slice(&v[i * cols + c0..i * cols + c0 + fc]);
                }
                window.push((u64::from(mine.cut.block_tid(peer)), win, vec![fr, fc]));
            }
        }
    }
    // ── The lockstep reference, to its fixed point ──
    let views: Vec<StagedWeightView<'_>> = probes
        .iter()
        .map(|p| StagedWeightView {
            bytes: &p.view_bytes,
            gemm: &p.gemm,
            scale_rows: &p.scale_rows,
            load_consts: &p.load_consts,
        })
        .collect();
    let collectives = ir.nodes.iter().filter(|n| is_collective(&n.op)).count();
    let mut golden: Vec<Vec<Vec<f32>>> = vec![Vec::new(); ranks.len()];
    let mut settled = false;
    for _ in 0..=collectives + 1 {
        let next: Vec<Vec<Vec<f32>>> = ranks
            .iter()
            .enumerate()
            .map(|(r, me)| {
                eval_golden_buffers(
                    ir,
                    &probes[r].staged_rope,
                    &views[r],
                    covering,
                    Some(GatePeer {
                        rank: me.get(),
                        ranks: &golden,
                    }),
                    &seed(r),
                    packed,
                )
            })
            .collect();
        settled = next == golden;
        golden = next;
        if settled {
            break;
        }
    }
    if !settled {
        return Err(format!(
            "the {}-rank reference did not settle in {} passes over {collectives} collective(s)",
            ranks.len(),
            collectives + 2
        ));
    }
    // ── Each rank judged against its own reference ──
    let mut worst: Vec<GateWorst> = Vec::with_capacity(ranks.len());
    let mut compared = 0;
    for (r, me) in ranks.iter().enumerate() {
        let compare: Vec<(u64, usize)> = golden_index
            .tids
            .iter()
            .filter(|t| observables[r].iter().any(|o| o.contains(t)))
            .map(|t| (*t, 0))
            .collect();
        compared += compare.len();
        let rank_bufs: Vec<Vec<Vec<f32>>> = outs
            .iter()
            .map(|o| {
                let mut b: Vec<Vec<f32>> = vec![Vec::new(); ir.tensors.len()];
                for (t, v) in o {
                    if let Some(slot) = b.get_mut(*t as usize) {
                        slot.clone_from(v);
                    }
                }
                b
            })
            .collect();
        worst.push(
            judge_gate_run(
                GateRun {
                    ir,
                    prefill,
                    compare: &compare,
                    out: &outs[r],
                    tainted,
                    golden_op: &golden_index.op,
                    golden_ins: &golden_index.ins,
                    view: &views[r],
                    covering,
                    fp,
                    cap,
                    peer: Some(GatePeer {
                        rank: me.get(),
                        ranks: &rank_bufs,
                    }),
                    real: None,
                    packed,
                },
                &mut golden[r],
            )
            .map_err(|e| format!("rank {r}: {e}"))?,
        );
    }
    // ── Replicated values: bit-identical on every emulated rank ──
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let mut replicated = 0;
    let mut split: Vec<String> = Vec::new();
    for &t in &golden_index.tids {
        let g0 = &golden[0][t as usize];
        if g0.is_empty() || !golden.iter().all(|g| same(g0, &g[t as usize])) {
            continue;
        }
        let emitted: Option<Vec<&Vec<f32>>> = outs.iter().map(|o| o.get(&t)).collect();
        if let Some(emitted) = emitted {
            replicated += 1;
            if !emitted.iter().all(|e| same(emitted[0], e)) {
                split.push(format!(
                    "t{t} ({})",
                    golden_index.op.get(&t).copied().unwrap_or("?")
                ));
            }
        }
    }
    if !split.is_empty() {
        return Err(format!(
            "{} of {replicated} replicated tensor(s) differ between the emulated ranks — every \
             rank must compute a replicated value bit-identically: [{}]",
            split.len(),
            split.join(", ")
        ));
    }
    let (lx_peak, lx_cap) = sessions
        .iter()
        .map(|s| (s.lx_peak_used(), s.lx_capacity()))
        .max()
        .unwrap_or((0, 0));
    let w = |f: fn(&GateWorst) -> f32| worst.iter().map(f).fold(0f32, f32::max);
    eprintln!(
        "[spyre-superdsc] NUMERIC GATE PASS {fp} ({} ranks, {} gated collective(s) of \
         {collectives}): {compared} rank-tensors at the floor, {replicated} replicated tensors \
         bit-identical across ranks (worst local clean {:.4}, worst local fp8-chained {:.4}; \
         worst total clean {:.4}, worst total fp8-chained {:.4}; LX peak {lx_peak} of {lx_cap} \
         bytes){scope}",
        ranks.len(),
        collective_nodes.len(),
        w(|g| g.local_clean),
        w(|g| g.local_fp8),
        w(|g| g.total_clean),
        w(|g| g.total_fp8),
    );
    // Not yet built: the sharded gate has no continuation probe, so a sharded prefix-capable rung's
    // continuation chunk is unchecked here. First chunks are covered.
    if active_cap == ActiveCap::FULL && prefill.is_some() {
        eprintln!(
            "[spyre-superdsc] NUMERIC GATE SKIP {fp}: the SHARDED gate holds no continuation \
             probe yet — this prefix-capable rung's resident-prefix law is staged at first \
             chunks only; its continuation chunk is UNCHECKED"
        );
    }
    Ok(())
}

/// One compared tensor's verdict, as the refusal dump states it — the numbers the
/// comparison loop already held, kept beside the buffers they judged so the dump is
/// one self-describing artifact.
#[cfg(feature = "spyre-emu")]
struct ComparedVerdict {
    tid: u64,
    n: usize,
    rel: f32,
    tol: f32,
    fp8: bool,
    /// The registry name of the op that first produced this tensor — a refusal
    /// names the CLASSES that diverge, not just their tids.
    op: &'static str,
    /// The producing node's input tids — a magnitude-dependent mechanism (a
    /// reduce's landing grid is a function of its input scale) is judged from
    /// the input buffers, which the dump already holds whenever the inputs are
    /// themselves compared tids.
    ins: Vec<u32>,
}

/// ⭐ A REFUSAL CARRIES ITS EVIDENCE. The emu and golden buffers the numeric gate
/// holds in process at the moment it refuses are the bisection material — the
/// per-layer rel curve, the onset, the garbage's shape — and a panic alone loses
/// them. So the refusal writes them out before returning: every judged tensor's
/// golden (`g_t{tid}.bin`) and emu (`e_t{tid}.bin`) values as LE f32, plus an
/// `order.json` (the verdicts with their tolerances, the failure lines, the worst
/// floors per class) that joins them, under the system temp dir. Best effort by
/// necessity: a directory that cannot be written must not mask the refusal it was going to document, so an IO
/// failure degrades to a note in the message, never a different error.
#[cfg(feature = "spyre-emu")]
fn write_refusal_dump(
    fp: &str,
    cap: u32,
    failures: &[String],
    verdicts: &[ComparedVerdict],
    golden: &[Vec<f32>],
    emu: &std::collections::HashMap<u64, Vec<f32>>,
    evidence: &RefusalEvidence<'_>,
) -> std::io::Result<std::path::PathBuf> {
    let dir = std::env::temp_dir()
        .join(format!("superdsc-{}", std::process::id()))
        .join("gate_refusal")
        .join(format!("{fp}_cap{cap}"));
    std::fs::create_dir_all(&dir)?;
    let le = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    for v in verdicts {
        std::fs::write(
            dir.join(format!("g_t{}.bin", v.tid)),
            le(&golden[v.tid as usize]),
        )?;
        if let Some(e) = emu.get(&v.tid) {
            std::fs::write(dir.join(format!("e_t{}.bin", v.tid)), le(e))?;
        }
    }
    let worst = |fp8: bool| {
        verdicts
            .iter()
            .filter(|v| v.fp8 == fp8)
            .map(|v| v.rel)
            .fold(0f32, f32::max)
    };
    let order = serde_json::json!({
        "fp": fp,
        "cap": cap,
        "judged": verdicts.len(),
        "worst_clean": worst(false),
        "worst_fp8": worst(true),
        "failures": failures,
        "verdicts": verdicts
            .iter()
            .map(|v| serde_json::json!({
                "tid": v.tid, "op": v.op, "ins": v.ins, "n": v.n, "rel": v.rel, "tol": v.tol,
                "fp8": v.fp8, "failed": v.rel > v.tol,
            }))
            .collect::<Vec<_>>(),
        // The teacher-forced split: local = the producing op's own error over
        // the emulator's inputs; inherited = what the inputs' drift alone
        // predicts — read from the golden's own slots, shared not copied.
        "split": evidence.split
            .iter()
            .map(|r| serde_json::json!({
                "tid": r.tid, "node": r.node, "op": r.op, "fp8": r.fp8,
                "local": r.local, "inherited": r.inherited,
            }))
            .collect::<Vec<_>>(),
        "restarts": evidence.restarts
            .iter()
            .map(|r| serde_json::json!({
                "from_frac": r.from_frac, "from_tid": r.from_tid, "tail_n": r.tail_n,
                "track_med": r.track_med, "contract_med": r.contract_med,
                "track_last": r.track_last, "contract_last": r.contract_last,
                "direct_last": r.direct_last,
            }))
            .collect::<Vec<_>>(),
    });
    std::fs::write(
        dir.join("order.json"),
        serde_json::to_string_pretty(&order).map_err(std::io::Error::other)?,
    )?;
    Ok(dir)
}

/// Op kind for MEDIUM-GRAIN fusion grouping (torch-spyre's Inductor-kernel
/// granularity, mirrored SDSC-native): a run of `Pure` ops (rmsnorm/matmul/
/// elementwise — no per-entry shim interception) FUSES into ONE concrete dxp
/// bundle of up to `g` trips; ops the shim intercepts per-manifest-entry must
/// stay SINGLETON so the interception lands on the right entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind<T: ktir_superdsc::collective::Tp> {
    /// Fusable on-card trip (no per-entry shim handling).
    Pure,
    /// PAGE FOLD (`kv_page_fold`): folds one page of resident prefix. Consecutive fold trips FUSE
    /// (they share a page base) but must never fuse with anything else — the shim re-launches this
    /// group per page, and a stray op swept in would re-run per page too, re-seeding the new-token
    /// block or re-adding the residual once per page.
    ///
    /// ⭐⭐⭐⭐⭐ `gathered` IS THE OP'S OWN [`EmittedOp::kv_gathered`], AND IT DECIDES THE SIZE CAP —
    /// see [`GroupKind::run_may_be_chunked`]. It lives in the KIND because the chunking rule is a
    /// property of the kind and must stay in ONE place; a gathered fold's passes communicate through a
    /// scratch they rewrite, an ungathered fold's do not, and that is the whole difference.
    PageFold { gathered: bool },
    /// A GATHERED read outside any fold — the split-KV chunk's copies (`attn.rs`'s
    /// `assemble_attn_chunk`), which pull every resident page through the index ONCE per launch.
    /// Consecutive `Gathered` trips FUSE, but never with anything else: the group's `KvShifts::gathered`
    /// is what zeroes its KV page shift (the entries are absolute) and what tells the host this body
    /// needs its index staged, so a `Pure` op swept in would lose its page base, and a copy swept into
    /// a `Pure` group would gain one.
    Gathered,
    /// A COLLECTIVE'S CONSUME ([`EmittedOp::tp_consume`]) — ONE launch group per consume, holding
    /// every descriptor op its program lowered to and nothing else. The bundle's CB pipeline puts
    /// this rank's send (the F-send the consume names) and the wait for the peer's in front of
    /// exactly this launch: a neighbour fused in would run before its operand's exchange, and a
    /// consume split across two groups would send twice. So trips fuse iff they carry the SAME
    /// consume, and the run is never chunked by the group size ([`GroupKind::run_may_be_chunked`]).
    TpConsume(ktir_superdsc::collective::TpConsume<T>),
}

/// One body trip: the launch-group KIND its op takes. A group is one launch, so the kind decides
/// which trips may share one ([`GroupKind::fusable_kind_with`]) and how long a run may grow
/// ([`GroupKind::run_may_be_chunked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trip<T: ktir_superdsc::collective::Tp> {
    pub kind: GroupKind<T>,
}

impl<T: ktir_superdsc::collective::Tp> GroupKind<T> {
    /// Whether two trips of these kinds may share one concrete bundle. A run is `[start, start+1)`
    /// unless the kind opts in.
    fn fusable_kind_with(self, other: GroupKind<T>) -> bool {
        match (self, other) {
            (GroupKind::Pure, GroupKind::Pure) => true,
            (GroupKind::Gathered, GroupKind::Gathered) => true,
            // AND THE SAME GATHER STATE. They move together in today's emitter (one `gather` decision
            // serves a whole attention block), so this arm is `true` in practice — but a group takes
            // its SIZE CAP from its first trip's kind, so a run mixing the two would silently give one
            // half the other's cap. Breaking at that boundary can only cost a launch.
            (GroupKind::PageFold { gathered: a }, GroupKind::PageFold { gathered: b }) => a == b,
            // One consume's descriptor ops are one launch; two consumes never share one.
            (GroupKind::TpConsume(a), GroupKind::TpConsume(b)) => a == b,
            _ => false,
        }
    }

    /// ⭐⭐⭐⭐⭐ WHETHER A RUN OF THIS KIND MAY BE **CHUNKED BY THE GROUP SIZE** — false for
    /// `PageFold { gathered: true }` ALONE, and that is a CORRECTNESS law, not a tuning choice.
    ///
    /// ⛔⛔⛔ A GROUP IS THE UNIT OF THE `reps` RELAUNCH, AND THE LOOP IS GROUP-MAJOR.
    /// `superdsc_exec::launch_ops_inner` enumerates `fold_plan::launches` — at one request exactly
    /// `for op in ops { for rep in 0..reps(op) { … } }` — so a fold
    /// cut into groups A then B runs **A(pass 0..n), then B(pass 0..n)** — never A(0),B(0),A(1),B(1).
    /// Every op inside one pass therefore has to be inside one group.
    ///
    /// For an UNGATHERED fold the split is survivable by accident: each pass reads the pool through its
    /// own KV segment shift, and the online softmax's running max/sum/output is accumulate-only, so
    /// applying the (window, pass) contributions group-major gives the same answer. **For a GATHERED
    /// fold it is wrong**, because the passes communicate through a buffer they REWRITE: group A's copy
    /// leaves the gathered scratch holding page `n-1`, and every one of group B's passes then reads page
    /// `n-1`. With one pass that is invisible — A writes page 0, B reads page 0 — which is exactly why
    /// this survived every single-page test and broke at the first page crossing, at ANY batch width
    /// (MEASURED on granite-3.1-2b fp8: first divergence at absolute slot 256, offset 0 into page 1, at
    /// width 2 and width 8 alike; `SCRATCHY_SDSC_PEROP_SYNC=1` does not move it, because the order is
    /// semantically wrong rather than racy).
    ///
    /// ⭐ AND [`GroupSize`]'s OWN DOC ALREADY RECORDED THE SYMPTOM WITHOUT NAMING IT: `solo_diff` is
    /// 8,8,8,8,8 at `g = 128` and 7,6,7 at `g = 512`, "so the partition into compile groups is the only
    /// variable, and it changes the answer". A partition that changes the answer is this: at 512 more of
    /// the fold fits one group. The fix is not a bigger `g` — a bigger `g` only moves which contexts are
    /// wrong — it is that this run is never cut.
    ///
    /// ⛔⛔⛔⛔⛔ AND IT IS THE **GATHERED** FOLD ONLY — "one rule for both folds" WAS SHIPPED AND IS A
    /// MEASURED 8b REGRESSION.
    ///
    /// What stood here claimed two things, and both were false. It said gating on the gather "would put
    /// the decision in a second place (the trip carries no gather bit, so it would have to be threaded)":
    /// [`EmittedOp::kv_gathered`] already exists, `attn.rs` already sets it from the same `gather` the
    /// fold's own [`GatheredFold`] is built from, and [`launch_index`] already reads it one function
    /// away — so the bit was never absent, and carrying it in the KIND keeps the rule in exactly the one
    /// place that comment wanted. It also said "the ungathered fold loses nothing by it: fewer groups is
    /// fewer launches". That is the assumption granite-3.1-8b falsifies.
    ///
    /// ⛔ MEASURED, `RedHatAI/granite-3.1-8b-instruct-FP8-dynamic` (hd = 128) **AT A TREE WHERE
    /// [`PageScratch::of_pass`] STILL REFUSED TWO SLABS** — confirmed with `SCRATCHY_GATHER_DIAG=1` SET
    /// and 0 gather steps, against 421 at 2b — so that model's fold was UNGATHERED and these three rows
    /// are three partitions of the SAME ungathered fold. That refusal is gone and the 8b's fold is now
    /// gathered (419 diag steps, `own_bad 0,0,0`, `solo_diff 0,0,0`, N=3), so the table below is evidence
    /// about the UNGATHERED fold — which is what the rule is about. 420-token `c` probe at width 8, each
    /// binary scored against its OWN `--max-num-seqs 1` run, N = 3:
    /// ```text
    ///   origin/main  (cap = g)     own_bad 8,7,7  degen 4,5,3  first divergence 87-118 chars (term 14-19)
    ///   cap lifted for BOTH folds  own_bad 8,8,8  degen 1,1,2  first divergence 1-4 chars (term 0):
    ///                                                          " 11111111…", " / / / / /…"
    ///   THIS RULE (gathered only)  own_bad 7,8,8  degen 3,2,1  first divergence 87-118 chars (term 14-19)
    /// ```
    /// Every 8b width-8 cell is broken — that defect predates all of this and is not what changed — but
    /// lifting the cap on the ungathered fold turns a prefix coherent for fifteen terms into garbage from
    /// the first token, and restoring the cap restores main's per-row divergence offsets EXACTLY
    /// (99/106/118/93/106/112/87 chars, row for row, on both trees).
    ///
    /// ⛔ WHY it damages the ungathered fold is NOT established, and this comment does not guess: the
    /// only thing measured is that the partition is the variable. Which is the same shape as the bug the
    /// exemption exists for, and the reason the exemption is now no wider than its evidence.
    ///
    /// ⭐ THE NECESSITY ARGUMENT ONLY EVER COVERED THE GATHERED FOLD. Its passes read a scratch the
    /// gather REWRITES per pass, so group-major execution makes group B read the page group A left. An
    /// ungathered pass rebases the KV segment instead and holds no state between groups — the online
    /// softmax is accumulate-only — so it needs no exemption and is not given one.
    fn run_may_be_chunked(self) -> bool {
        // ⭐ A CONSUME IS NEVER CHUNKED EITHER: each group of a chunked run would be a launch the CB
        // pipeline puts a send and a wait in front of — two sends of one fragment, and a wait for a
        // second peer send that never comes.
        !matches!(
            self,
            GroupKind::PageFold { gathered: true } | GroupKind::TpConsume(_)
        )
    }
}

impl<T: ktir_superdsc::collective::Tp> Trip<T> {
    pub fn new(kind: GroupKind<T>) -> Trip<T> {
        Trip { kind }
    }

    /// THE ONE RULE THAT DECIDES EVERY GROUP BOUNDARY: kinds that fuse.
    fn fusable_with(&self, other: &Trip<T>) -> bool {
        self.kind.fusable_kind_with(other.kind)
    }
}

/// Partition trip indices `0..kinds.len()` into CONTIGUOUS groups for medium-grain
/// fusion. Contiguous ⇒ emission (dataflow) order preserved ⇒ every producer
/// precedes its consumer, so cross-group edges thread through the shared global
/// HBM placement (addresses are grouping-invariant — baked at lowering, not here).
/// A run of fusable trips is chunked ≤ its kind's cap. `g==1` reproduces the per-op
/// partition EXACTLY. PURE (no env/IO) so Kani verifies the covering-partition
/// invariant (no trip dropped or double-emitted → no dropped/duplicated compute).
pub fn group_ranges<T: ktir_superdsc::collective::Tp>(
    trips: &[Trip<T>],
    g: usize,
) -> Vec<core::ops::Range<usize>> {
    let g = if g == 0 { 1 } else { g };
    let n = trips.len();
    let mut groups: Vec<core::ops::Range<usize>> = Vec::new();
    let mut i = 0usize;
    while i < n {
        // Every kind takes the same walk. `end` starts one past `start`, so the walk always advances
        // (termination is structural, not a special case).
        let start = i;
        let mut end = start + 1;
        let mut cnt = 1usize;
        // ⛔ THE CAP IS PER KIND — see [`GroupKind::run_may_be_chunked`]. A GATHERED `PageFold` run is ONE
        // group however long it is, because a group is the unit of the `reps` relaunch and the launch loop
        // is group-major: cutting it makes every pass of the second group read the scratch the first group
        // left at its LAST pass. An UNGATHERED fold holds no such state, so it chunks like everything
        // else — exempting it too is a measured 8b regression.
        let cap = if trips[start].kind.run_may_be_chunked() {
            g
        } else {
            usize::MAX
        };
        while end < n && cnt < cap && trips[start].fusable_with(&trips[end]) {
            end += 1;
            cnt += 1;
        }
        groups.push(start..end);
        i = end;
    }
    groups
}

/// CBMC-tractable SCALAR twin of [`group_ranges`]'s partition walk (a `Vec<Range>`
/// is CBMC-hostile — dynamic alloc over symbolic control flow blows up). Runs the
/// IDENTICAL i-advancing control flow but tracks only scalars: the covered-prefix
/// end and whether every emitted group is contiguous + within its kind's cap. Returns `(covered_end, ok)`. Because it shares
/// [`group_ranges`]'s exact walk, proving `(covered_end==n && ok)` proves the Vec
/// version is an EXACT covering partition (no trip dropped/double-emitted) with the
/// size/singleton invariant. Keep byte-identical to `group_ranges`'s match arms.
pub fn group_ranges_cover_ok<T: ktir_superdsc::collective::Tp>(
    trips: &[Trip<T>],
    g: usize,
) -> (usize, bool) {
    let g = if g == 0 { 1 } else { g };
    let n = trips.len();
    let mut i = 0usize;
    let mut expect = 0usize; // start of the next group must equal the covered-prefix end
    let mut ok = true;
    while i < n {
        let start = i;
        let mut end = start + 1;
        let mut cnt = 1usize;
        // Byte-identical to `group_ranges`: the cap is per kind.
        let cap = if trips[start].kind.run_may_be_chunked() {
            g
        } else {
            usize::MAX
        };
        while end < n && cnt < cap && trips[start].fusable_with(&trips[end]) {
            end += 1;
            cnt += 1;
        }
        ok &= start == expect;
        // ⛔ THE SIZE INVARIANT IS NOW PER KIND TOO, and a GATHERED `PageFold` run has NO size bound — it
        // must be one group at any length (`GroupKind::run_may_be_chunked`). Keeping `<= g` here would make
        // the proof contradict the walk it is the twin of.
        ok &= (end - start) <= cap; // group ≤ its kind's cap
        ok &= end > start; // non-empty ⇒ the walk advances ⇒ terminates
        expect = end;
        i = end;
    }
    (expect, ok)
}

/// ⭐⭐⭐⭐⭐ TRIPS PER CONCRETE dxp BUNDLE, AS A COMPILE-TIME CONSTANT — and the reason it stopped
/// being an env read is that **the knob moves CORRECTNESS, which no authority had measured.**
///
/// ⛔ WHAT THE ENV READ COST: three rounds of control experiments that never controlled anything.
/// `SCRATCHY_SUPERDSC_GROUP_SIZE` was read by `std::env::var` at macro-expansion time and forwarded by
/// NO `build.rs`, so changing it did not invalidate a single cargo unit. MEASURED: a build wrapper
/// exporting 512 against a tree last built at the default finished in 5.20 s with the binary's md5 and
/// mtime UNCHANGED — forcing the re-emit needs `cargo clean --release -p scratchy-models` (456 s), and
/// `cargo clean -p` alone cleans the dev profile and does nothing. The pod's build wrappers export 512
/// while a bare `cargo build` gets 128, so a "restored file-by-file to md5 equality, rebuilt" control
/// compared a 128 bundle against 512 headline numbers and read the difference as nondeterminism.
///
/// ⭐ THE TWO VALUES ARE FREE IN SPEED AND NOT FREE IN OUTPUT. Three separate measurements agree that
/// 128 and 512 cost the same: `spyre_exec.rs`'s 420-token probe (avg ITL 87.5 vs 87.5 ms, wall 45.5 vs
/// 45.4 s), the 8b TTFT/ITL comparison below, and a w8 ladder (ITL med 62.8–63.1 vs 62.6–62.8 ms). But
/// on granite-3.1-2b fp8 at width 8 against its own solo oracle, `solo_diff` is **8,8,8,8,8** at 128
/// (N=5) and **7,6,7** at 512 (N=3) — and the SURVIVING row moves between identical trials. The 8b
/// descriptor multiset is byte-identical across a 128 and a 512 bake (134 bundles, 94 distinct
/// descriptor md5s, multisets equal), and `dxp_standalone` is bit-deterministic on a fixed partition
/// (N=14 bakes across thread counts, `taskset` and `DT_PARALLEL_THREADS`, every output md5-identical).
/// **So the partition into compile groups is the only variable, and it changes the answer.** A quantity
/// like that cannot live in the environment of whoever happened to run the build.
///
/// The `2048` the canonical pod env sets is a THIRD value and the "it tanks throughput" warning attached
/// to it is about 2048, not about 512 — conflating the two is what kept this a read.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct GroupSize(usize);

impl GroupSize {
    /// The largest partition measured to bake. It was set by `dxp_standalone`'s per-process thread
    /// limit; the in-process compile has no such limit, and nothing past 512 has been measured.
    const CEILING: usize = 512;

    /// The ONE value the emission uses. 128 is what an unset variable produced, so this is a pure
    /// constant-ification of a bare `cargo build` and of CI — no bundle fingerprint moves for them.
    /// ⛔ It is NOT what the pod wrappers were exporting, so pod headline numbers taken at 512 do not
    /// describe this build and must be re-measured, not carried over.
    pub const PRODUCTION: Self = Self::new(128);

    /// Const-evaluated, so an out-of-range group is `error[E0080]` at build time rather than a
    /// part-way dxp death or a silently different partition.
    const fn new(trips: usize) -> Self {
        assert!(trips >= 1, "a launch group holds at least one trip");
        assert!(
            trips <= Self::CEILING,
            "group size exceeds the largest partition measured to bake, see GroupSize::CEILING"
        );
        Self(trips)
    }

    /// Trips in one group. `1` = the historical per-op path (each trip its own program), which is the
    /// fault-isolation end of the range.
    pub const fn trips(self) -> usize {
        self.0
    }
}

/// ⛔⭐ THIS LINE IS WHAT MAKES THE CEILING A LOCK, AND WITHOUT IT THERE IS NO LOCK AT ALL.
/// `new`'s asserts alone do NOT fire for [`GroupSize::PRODUCTION`]: an associated const in an inherent
/// impl is evaluated ON DEMAND, and a read from a runtime expression (`group_size()`) does not demand it
/// — MEASURED, `Self::new(513)` passed `cargo check` clean and recompiled in 0.40 s with no diagnostic.
/// A module-level `const _: ()` is a required-const context, so it forces the evaluation and turns an
/// out-of-range group into `error[E0080]`. Mutation-checked in both directions: 513 is E0080 here, 128 is
/// clean. Same defect class as [`an-unused-associated-const-is-not-a-static-assert`] — do not remove
/// this in the belief that the `const fn` covers it.
const _: () = {
    assert!(GroupSize::PRODUCTION.trips() >= 1);
    assert!(GroupSize::PRODUCTION.trips() <= GroupSize::CEILING);
};

/// Medium-grain fusion group size (trips per concrete dxp bundle) — [`GroupSize::PRODUCTION`].
/// Stays a function so the pure `group_ranges` takes it as an argument and CBMC keeps its bound
/// (see `plan_capped`); it no longer reads the environment.
pub fn group_size() -> usize {
    // Decode is ~100% launch-count bound (measured ~3640 launches/tok @ ~41µs); fusing consecutive ops
    // into ≤g groups collapses that. 2048 was too aggressive — a fp8-dynamic granite prefill body fused
    // 512-trip groups fine but a dxp_standalone `vector::_M_range_check` crash surfaced once fusion pushed
    // past that. `GroupSize::new(1)` is the per-op fault-isolation end, reached by a source edit.
    //
    // ⛔ THE CLAIM THAT STOOD HERE — "forwarded by each arch build.rs (rerun-if-env-changed +
    // rustc-env) so a change recompiles" — WAS FALSE. No build.rs mentioned the variable; nothing
    // invalidated a cargo unit; the emitted bundle and the source went out of sync silently. See
    // `GroupSize`.
    //
    // ⭐ DEFAULT = 128, DOWN FROM 512: chosen under `dxp_standalone`'s per-process thread limit, which
    // the in-process compile does not have. The partition changes the artifacts, so it is a deliberate
    // choice, not a tuning knob.
    //
    // ⭐ AND IT IS FREE AT RUNTIME. MEASURED on granite-3.1-8b fp8: neither TTFT nor ITL moves between
    // 512 and 128 — consistent with the recorded bs=1 result that a launch is essentially free, and with
    // the earlier 128-vs-512 comparison that found slow-mode ITL identical to within 0.1 ms.
    GroupSize::PRODUCTION.trips()
}

/// Expand one [`EmittedOp`] into its CONCRETE per-trip [`SdscOp`]s. A time=1 op
/// yields `[op.clone()]`. A time=N op yields N copies: in trip `t`, every tiled
/// tensor's AllocNode start addresses are bumped by `t · stride_bytes` (the
/// `affine_strides[ti]["out"]` advance); addresses stay CONCRETE. This PRE-UNROLL
/// replaces a symbolic `scf.for` — dxp's always-on `LoopUnroll` would otherwise
/// clone an in-loop `sdsc_execute` with IDENTICAL `symbol_ids` and double-reserve
/// them (DtException "Symbol already reserved", VariableDefinition.cpp:629; #53).
pub fn concrete_trips<T: ktir_superdsc::collective::Tp>(e: &EmittedOp<T>) -> Vec<SdscOp> {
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

/// The `bundle.mlir` orchestration `dxp_standalone --bundle -d <dir>` consumes:
/// one FLAT `sdscbundle.sdsc_execute () {sdsc_filename="sdsc_{i}.json"}` per
/// EXPANDED trip — concrete addresses baked into each json, NO `scf.for`, NO
/// symbols. A tiled op (time=N) contributes N consecutive flat executes (its
/// pre-unrolled trips from [`concrete_trips`]); a time=1 op contributes one. The
/// trip ordering is `ops` in order, trips `0..time` — IDENTICAL to [`write_bundle`]
/// so `sdsc_{i}.json` names line up. Delegates to [`dxp_frontend::input::bundle_mlir`].
#[cfg(feature = "superdsc-dump")]
pub fn emit_bundle_mlir<T: ktir_superdsc::collective::Tp>(ops: &[EmittedOp<T>]) -> String {
    let total: usize = ops.iter().map(|e| e.time.max(1) as usize).sum();
    let filenames: Vec<String> = (0..total).map(|i| format!("sdsc_{i}.json")).collect();
    dxp_frontend::input::bundle_mlir(&filenames)
}

/// Write a SuperDSC bundle directory: one `sdsc_{idx}.json` per op (serialized
/// `{ "{op_name}": SdscOp }`) + `bundle.mlir`. This is the artifact the
/// in-scratchy AoT bake feeds to `dxp_standalone --bundle -d <dir>` (driven by
/// `scr chat`, never a hand CLI — see the design memory). `ops` = [`EmittedOp`]
/// in topological order. Every op's HBM start addresses are SYMBOLIZED (see
/// [`symbolize_op`]) and the segment-base VALUES passed via `bundle.mlir`
/// symbol_ids so dxp's ModuleStitcher wires the multi-op dataflow.
/// Build the per-op manifest entries (idx/subdir/op_name/slot_stride_bytes + the `host_kv_write`
/// metadata) in the SAME idx/trip order [`write_bundle`] lays out the `op_{idx}/` subdirs. Factored
/// out so [`write_bundle_cached`] can refresh `op_manifest.json` UNCONDITIONALLY (even on a
/// device-artifact cache hit) — the manifest is a runtime-read artifact (like `bundle_layout.json`)
/// and MUST always reflect the current emitter, else a host-routing change (e.g. `host_kv_write`) is
/// silently dropped when the `sdsc_*.json` device ops are byte-identical (the cache reuses the old
/// dir, so the old manifest survives). Pure: no file IO; mirrors `write_bundle`'s trip iteration.
/// Per-trip [`GroupKind`] + owning-op index for the body's flat trip sequence.
/// `write_bundle` and `launch_index` BOTH call this so their grouping is IDENTICAL (same partition,
/// same subdir names).
fn trip_kinds_and_owner<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
) -> (Vec<Trip<T>>, Vec<usize>) {
    let mut kinds = Vec::new();
    let mut owner = Vec::new();
    for (oi, e) in ops.iter().enumerate() {
        let nt = (e.time.max(1)) as usize; // == concrete_trips(e).len()
        for _ in 0..nt {
            let k = if let Some(consume) = e.tp_consume {
                GroupKind::TpConsume(consume)
            } else if e.kv_page_fold {
                // ⛔ THE GATHER STATE TRAVELS IN THE KIND, TAKEN FROM THE OP THAT DECLARED IT — the same
                // field `launch_index` puts on the group's `KvShifts`, so the size cap and the runtime's
                // `gathered` flag cannot come to disagree about which fold this is.
                GroupKind::PageFold {
                    gathered: e.kv_gathered,
                }
            } else if e.kv_gathered {
                GroupKind::Gathered
            } else {
                GroupKind::Pure
            };
            kinds.push(Trip::new(k));
            owner.push(oi);
        }
    }
    (kinds, owner)
}

/// Whether the per-page fold gets a group of its own.
///
/// Splitting it costs ONE EXTRA LAUNCH PER LAYER, and this path is launch-bound: measured, the split
/// body is 5 groups where the baseline is 4, which is 40 more launches per token. That is only worth
/// paying when the fold is actually re-launched — i.e. when the context spans more than one page.
/// So the body is emitted BOTH ways and the runtime picks: `Fused` is the baseline's launch count
/// for any context that fits a page, `Split` is what makes longer contexts expressible at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FoldGrouping {
    /// Fold fused into the surrounding body — baseline launch count, single-page contexts only.
    Fused,
    /// Fold in its own re-launchable group — one extra launch per layer, any context length.
    Split,
}

// The FOLD-ROW REGIME a bundle declares travels as `bundle::FoldRows` on every `bundle::OpEntry`, and
// `bundle::BundleCode::fold_rows()` is its one reader — including the "fold groups disagree" refusal,
// since a session carries ONE intermediate stride.

/// Trip kinds under a fold grouping: `Fused` folds the per-page fold back into the ordinary work so
/// it merges with the neighbouring run. THE one place the two variants differ.
/// The ops a bundle variant actually contains. `Fused` serves single-page contexts, which have no
/// FULL pages at all, so their zero-masked fold is dropped outright — keeping it would add back the
/// very launches this variant exists to avoid.
pub fn ops_for_grouping<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    _fold: FoldGrouping,
) -> Vec<&EmittedOp<T>> {
    ops.iter().collect()
}

fn trip_kinds_for<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> (Vec<Trip<T>>, Vec<usize>) {
    let (mut kinds, owner) = trip_kinds_and_owner(ops);
    if fold == FoldGrouping::Fused {
        for (t, &o) in kinds.iter_mut().zip(&owner) {
            if fuses_away(t, &ops[o]) {
                // Reclassified, but it KEEPS ITS REQUEST — so it still cannot fuse across requests.
                t.kind = GroupKind::Pure;
            }
        }
    }
    (kinds, owner)
}

/// The one trip [`FoldGrouping::Fused`] regroups: a per-page fold. ⛔ A WALK'S BODY IS NEVER FUSED
/// AWAY: its relaunch count is the walk's own, baked with the rung, and running it once would attend
/// one block.
fn fuses_away<T: ktir_superdsc::collective::Tp>(t: &Trip<T>, op: &EmittedOp<T>) -> bool {
    matches!(t.kind, GroupKind::PageFold { .. }) && op.walk.is_none()
}

/// ⭐ WHETHER `ops` HAS A FOLD-FUSED TWIN TO BAKE — whether [`FoldGrouping::Fused`] groups them
/// differently from [`FoldGrouping::Split`] at all. Where no trip fuses away, the "twin" is the split
/// bundle's program again under a second fingerprint: a second dxp compile and a second copy in the
/// image, which the selector would then prefer over the split body it equals.
pub fn has_fused_twin<T: ktir_superdsc::collective::Tp>(ops: &[EmittedOp<T>]) -> bool {
    let (kinds, owner) = trip_kinds_and_owner(ops);
    kinds
        .iter()
        .zip(&owner)
        .any(|(t, &o)| fuses_away(t, &ops[o]))
}

/// This op's own single `Dsc` (every `EmittedOp` wraps exactly one `dscs_` entry — `emit_sdsc`/
/// `emit_sdsc_tiled` always produce ONE `Dsc` keyed by `op_name`) and its primary `ComputeOp` (index
/// 0 — the matmul/pointwise itself; a fused epilogue's own 2nd entry is looked at separately by
/// `print_fusion_candidates`, which is exactly the case a scan for NEW candidates must not double
/// count as still-unfused).
fn primary_compute_op<T: ktir_superdsc::collective::Tp>(
    e: &EmittedOp<T>,
) -> Option<(&Dsc, &ComputeOp)> {
    let dsc = e.dsc().dscs_.dsc();
    let cop = dsc.computeOp_.first()?;
    Some((dsc, cop))
}

/// FUSION CANDIDATES, measured from the real emitted tape (`SCRATCHY_SDSC_FUSION_SCAN=1`).
/// For every adjacent `(ops[i], ops[i+1])` where `ops[i]` is a matmul,
/// reports whether `ops[i+1]` reads `ops[i]`'s own output buffer (a real producer/consumer link, via
/// `arg_bindings` — the SAME buffer-identity mechanism the runtime uses, not a name-string guess) and
/// whether it writes BACK to that same buffer (the in-place "epilogue" shape this codebase's fusion
/// mechanism can already express). For each of `ops[i+1]`'s OTHER inputs (the epilogue's would-be
/// extra operand), prints that buffer's own `scale_` from `labeledDs_` — a `-1`/non-1 entry is this
/// codebase's existing broadcast marker (see `Scale`), the signal that decides admissibility,
/// not an assumption made without looking.
fn print_fusion_candidates<T: ktir_superdsc::collective::Tp>(ops: &[EmittedOp<T>]) {
    let mut n = 0usize;
    for i in 0..ops.len().saturating_sub(1) {
        let (a, b) = (&ops[i], &ops[i + 1]);
        let Some((_, a_cop)) = primary_compute_op(a) else {
            continue;
        };
        if !matches!(
            a_cop.opFuncName.op(),
            Some(
                ktir_superdsc::superdsc_opspec::OpFunc::Matmul
                    | ktir_superdsc::superdsc_opspec::OpFunc::BatchMatmul
            )
        ) {
            continue;
        }
        let Some((b_dsc, b_cop)) = primary_compute_op(b) else {
            continue;
        };
        let a_outputs: Vec<&str> = a
            .arg_bindings
            .iter()
            .filter(|ab| !ab.is_input)
            .map(|ab| ab.buffer.as_str())
            .collect();
        let b_inputs: Vec<&str> = b
            .arg_bindings
            .iter()
            .filter(|ab| ab.is_input)
            .map(|ab| ab.buffer.as_str())
            .collect();
        let b_outputs: Vec<&str> = b
            .arg_bindings
            .iter()
            .filter(|ab| !ab.is_input)
            .map(|ab| ab.buffer.as_str())
            .collect();
        let Some(&shared) = a_outputs.iter().find(|o| b_inputs.contains(o)) else {
            continue;
        };
        let in_place = b_outputs.contains(&shared);
        n += 1;
        eprintln!(
            "[fusion-scan] {:>3}. {} (matmul:{}) -> {} ({}:{}) shares '{shared}', in_place={in_place}",
            n,
            a.op_name,
            a_cop.opFuncName,
            b.op_name,
            b_cop.exUnit.as_str(),
            b_cop.opFuncName,
        );
        for extra in b_inputs.iter().filter(|&&x| x != shared) {
            // `labeledDs_`/`arg_bindings` are BOTH parallel to `op.args` (ldsIdx_ == position ==
            // arg_bindings index — see `emit_sdsc`'s `labeled.push` loop), so the extra operand's
            // OWN position in `b.arg_bindings` is its index into `b_dsc.labeledDs_` too. `dsName_`
            // there is the generic `"Tensor{i}"` placeholder, never the real buffer name, so
            // matching by NAME (as opposed to by shared position) would silently find nothing.
            let idx = b.arg_bindings.iter().position(|ab| ab.buffer == *extra);
            let scale = idx
                .and_then(|i| b_dsc.labeledDs_.get(i))
                .map(|l| l.scale_.clone());
            eprintln!("[fusion-scan]      extra operand '{extra}' scale_={scale:?}");
        }
    }
    eprintln!("[fusion-scan] {n} candidate(s) found");
}

/// THE PER-GROUP ADDRESS SHIFTS: one [`bundle::KvShifts`] per launch group, in launch order.
///
/// The partition here MUST match [`render_dxp_input`]'s exactly — shifts partitioned one way against
/// programs partitioned another shift the wrong program. Both call `trip_kinds_for` + `group_ranges`
/// with the same `group_size()`, and `group_ranges` is Kani-proven an exact covering partition; the two
/// are then ZIPPED into one [`bundle::LaunchGroup`] each, so the pairing exists at one site instead of
/// being an index the reader has to trust.
pub fn launch_index<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> Vec<bundle::KvShifts<T>> {
    // MEDIUM-GRAIN: one launch group per fusion GROUP (a contiguous run of fusable trips = one
    // concrete dxp bundle). g==1 reproduces the per-trip partition exactly.
    let (kinds, owner) = trip_kinds_for(ops, fold);
    let groups = group_ranges(&kinds, group_size());
    // LAUNCHES, not ops. A group IS a launch, and fusion means the two numbers are far apart — the
    // decode body is ~271 ops in 5 groups. An op-count gate therefore cannot see a fusion regression:
    // marking each batched cache write as its own singleton left the op count untouched (+16 per
    // request, as designed) while multiplying launches ~26x, which ran a batch of 8 twenty times
    // slower than a single request. Print it so the emit fingerprint can carry it.
    //
    // ⛔⛔⛔ AND YET AT bs=1 A LAUNCH IS ESSENTIALLY FREE — MEASURED 2026-08-16, granite-8b fp8, by
    // baking the SAME tree at two group sizes and interleaving them run-for-run:
    //   GROUP_SIZE=128 → 5 groups/layer = 200 launches/token → slow-mode ITL 82.2-83.0 ms
    //   GROUP_SIZE=512 → 3 groups/layer = 120 launches/token → slow-mode ITL 82.3-83.1 ms
    // +80 launches a token moved the slow mode by NOTHING, so the per-launch overhead is <= ~0.02 ms
    // and the 0.134 ms/launch that `SCRATCHY_SDSC_GROUP_TIME` reports at GROUP_SIZE=1 is almost all the
    // per-op DRAIN that timer needs, not launch cost.
    //
    // ⚖️ BOTH FACTS ARE TRUE AND THEY ARE ABOUT DIFFERENT THINGS: the bs=8 regression above was
    // launches that each carry a SLOT/PAGE SHIFT and serialize the fold, while these are Pure groups
    // over one row. So do not price a bs=1 launch reduction (merging the Slot/PageFold kinds, i.e. the
    // host-routing project) as an ITL win — at bs=1 the decode critical path is the WEIGHT STREAM
    // (8.477 GB/token at ~103 GB/s against IBM's own 150 GB/s measured peak), and op count and launch
    // count have now BOTH been measured not to move it.
    eprintln!(
        "[spyre-superdsc] GROUPS — {} launch group(s) for {} trip(s)",
        groups.len(),
        kinds.len(),
    );
    // WHAT THE OPS ACTUALLY ARE. A transformer layer is ~7 matmuls, 2 norms, RoPE and attention; the
    // decode body emits 271 at ONE row. Counting them by family says where that number comes from,
    // which no other diagnostic here reports — op_manifest.json has the names but is only written on
    // a forge run, so it cannot be read from a local bake.
    if std::env::var_os("SCRATCHY_SDSC_OPHIST").is_some() {
        let mut hist: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for e in ops.iter() {
            // Collapse the indices a family varies over (head, block, request, tensor id).
            let fam: String = e
                .op_name
                .chars()
                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                .collect();
            let fam = fam.replace("##", "#").replace("##", "#").replace("##", "#");
            *hist.entry(fam).or_default() += 1;
        }
        let mut v: Vec<_> = hist.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        eprintln!("[sdsc-ophist] {} ops:", ops.len());
        for (k, n) in v.iter().take(24) {
            eprintln!("[sdsc-ophist]   {n:5}  {k}");
        }
        // ⭐⭐⭐ TRIPS, NOT OPS — and the two are FAR apart, which is why every op-count reading of this
        // backend's cost has been wrong. An op with `time = t` streams its weight tile `t` times, so
        // TRIPS are what the weight stream is billed in: the decode body's 635 trips at granite-8b are
        // 4 launch groups, and one group holds 512 of them. MEASURED against the card:
        //   2b  248 trips/layer x 40 layers = 9,920/token, wstride 60.9 MB/layer => 246 KB/trip, ITL 26.0 ms
        //   8b  635 trips/layer x 40 layers = 25,400/token, wstride 211.9 MB/layer => 389 KB/trip, ITL 82.5 ms
        // i.e. 93.6 vs 102.7 GB/s of achieved weight bandwidth — the two models sit on ONE line, and
        // 8b is NOT over-split relative to 2b. Fitting the pair as `fixed + bytes/bw` gives ~227 GB/s
        // marginal and ~1.5 us FIXED per trip, so roughly half of a trip's time is overhead that a
        // BIGGER TILE would amortize. This histogram is where that per-family tile size is read off.
        let mut trips: std::collections::BTreeMap<String, (usize, u32)> = Default::default();
        for e in ops.iter() {
            let fam: String = e
                .op_name
                .chars()
                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                .collect();
            let fam = fam.replace("##", "#").replace("##", "#").replace("##", "#");
            let slot = trips.entry(fam).or_default();
            slot.0 += 1;
            slot.1 += e.time;
        }
        let mut tv: Vec<_> = trips.into_iter().collect();
        tv.sort_by_key(|e| std::cmp::Reverse(e.1.1));
        let total: u32 = tv.iter().map(|(_, (_, t))| *t).sum();
        eprintln!(
            "[sdsc-trips] {total} trips over {} ops (trips = ops x time):",
            ops.len()
        );
        for (k, (n, t)) in tv.iter().take(24) {
            eprintln!(
                "[sdsc-trips]   {t:6} trips  {n:5} ops  time={:<4} {k}",
                *t as usize / n.max(&1)
            );
        }
    }
    // FUSION CANDIDATES, MEASURED, not guessed from reading `attn.rs`. Every prior candidate list
    // came from reading model-arch source; this walks the ACTUAL emitted
    // tape for whatever model/config is baking, generic across architectures (no attention-specific or
    // granite-specific logic below) — a `(matmul, next-op)` pair is a candidate iff they share a buffer
    // name via `arg_bindings` (the SAME mechanism the runtime uses to know which buffer is which), with
    // no assumption about which op families exist upstream.
    if std::env::var_os("SCRATCHY_SDSC_FUSION_SCAN").is_some() {
        print_fusion_candidates(ops);
    }
    // WHICH GROUP IS WHICH. The shim's per-group timer (`SCRATCHY_SDSC_GROUP_TIME`) reports by group
    // INDEX, because a launched group has no name on the runtime side — so its histogram is a list of
    // anonymous numbers unless the emitter says what index `gi` holds. It is the same index here and
    // there (both walk `group_ranges` output in order), so printing owner+extent+kind here is what
    // turns "op 19 is 24% of compute" into a statement about a specific matmul.
    if std::env::var_os("SCRATCHY_SDSC_OPHIST").is_some() {
        eprintln!(
            "[sdsc-groups] {} groups (index = the shim's `op N`):",
            groups.len()
        );
        for (gi, r) in groups.iter().enumerate() {
            let e = &ops[owner[r.start]];
            eprintln!(
                "[sdsc-groups]   op {gi:<3} {:3} trip(s)  {:?}  {}",
                r.end - r.start,
                kinds[r.start].kind,
                e.op_name,
            );
        }
    }
    let mut shifts: Vec<bundle::KvShifts<T>> = Vec::new();
    for (gi, r) in groups.iter().enumerate() {
        // The group's first trip's owning op supplies any per-group metadata.
        let e = &ops[owner[r.start]];
        let fold_group = matches!(kinds[r.start].kind, GroupKind::PageFold { .. });
        // ⭐ A WALK'S BODY GROUP relaunches as its walk says — ONE walk per group, since the group is
        // one launch and one relaunch count. A group mixing a walk's body with anything else (another
        // walk, or ops run once) would run them all `trips` times or the body once.
        let walk = e.walk;
        for t in r.clone() {
            let o = &ops[owner[t]];
            assert!(
                o.walk == walk,
                "group {gi}: op '{}' relaunches as {:?} but the group as {walk:?} — a group is one \
                 launch, so a walk's body must not share one with any op outside it",
                o.op_name,
                o.walk
            );
        }
        // ⭐ A PAGE-FOLD GROUP IS A WALK'S BODY, AND ONLY ONE IS — the group's kind and its ops'
        // relaunch are two statements of one fact, so the record carries the walk alone
        // (`KvShifts::page_fold` reads it) and the two must agree here, at the one mint.
        assert!(
            fold_group == walk.is_some(),
            "group {gi}: a {} group whose ops relaunch as {walk:?} — a page-fold group is exactly \
             a walk's body",
            if fold_group { "page-fold" } else { "non-fold" }
        );
        shifts.push(bundle::KvShifts {
            // ⭐ WHETHER THE GROUP READS THROUGH A GATHERED SCRATCH — what sends its KV shift to zero.
            // A non-fold group gathers only as a `Gathered` run (the split-KV chunk's copies), which
            // takes the same zero shift and the same staged index.
            gathered: (fold_group && e.kv_gathered)
                || matches!(kinds[r.start].kind, GroupKind::Gathered),
            walk: walk.map(|w| bundle::Walk {
                trips: w.trips,
                step_bytes: w.step_bytes,
            }),
            // A consume group holds exactly one consume's trips, so its kind names it.
            tp: match kinds[r.start].kind {
                GroupKind::TpConsume(consume) => Some(consume),
                _ => None,
            },
        });
    }
    shifts
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The op-local LX pin ledger — #645's report on sharing (the sharing is sound by construction)
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// One op-local pin's row in the pin ledger — what the dump's `bundle_id.json`
/// carries beside the descriptors, and what a same-class pair hunt reads to name a bundle's
/// independent norms.
#[derive(Clone, Debug)]
pub struct LxSlotRow {
    /// The pin's synth name (`{tensor}_{role}`, minted by `BundleLayout::synth_lx_op_local`).
    pub name: String,
    /// The pin's footprint class in bytes — the class key, so two rows of one class share a slot.
    pub class_bytes: u64,
    /// The shared slot's start address (top-down from `LX_PIN_END`).
    pub slot: u64,
    /// Every program that touches the pin, in walk order: `(program name, read or wrote)`.
    /// The owner is the first `false` (a write) — the op whose decomposition minted the pin.
    pub touched_by: Vec<(String, bool)>,
}

/// ⭐ THE OP-LOCAL PIN LEDGER — which programs touch each op-local LX pin, in walk order: the row the
/// dump's `bundle_id.json` carries beside the descriptors, read by the #645 same-class pair hunts.
///
/// A REPORT, NOT A GUARD. The three facts the alternation walk used to check after lowering are the
/// shape of the code now: [`ktir_superdsc::emit::lx_op_local_pair`] is the only door to an op-local pin, and
/// it takes the pin's writer and reader as ONE construction (a pin with no reader cannot be built),
/// keeps the pin's handle inside that construction (no touch after its scope), and takes the
/// program's `&mut LxScope` (a nested pair is a borrow error; a second same-class pin in one program
/// is refused at the pair, by name). So this walks the emitted order only to WRITE DOWN what those
/// constructions produced.
///
/// ⛔ ONE PREMISE NO TYPE CARRIES: that the device runs a launch group's programs complete-before-start
/// in declaration order (the #645 citation pack). The card leg measures it.
pub fn lx_slot_ledger<T: ktir_superdsc::collective::Tp>(
    // Every lowered program in walk order, WITH its own descriptors — one list, so an op's program
    // is the pair it sits in, never an index into a parallel table.
    programs: &[(&str, &[EmittedOp<T>])],
    layout: Option<&BundleLayout>,
) -> Vec<LxSlotRow> {
    let Some(layout) = layout else {
        return Vec::new();
    };
    // One row per pin in the table, its touches filled in below; a pin this bundle never touches
    // keeps its empty run list.
    let mut rows: std::collections::BTreeMap<String, LxSlotRow> = layout
        .lx_op_local_pins()
        .into_iter()
        .map(|(name, class_bytes, slot)| {
            let row = LxSlotRow {
                name: name.clone(),
                class_bytes,
                slot,
                touched_by: Vec::new(),
            };
            (name, row)
        })
        .collect();
    for &(prog, ops) in programs {
        for e in ops {
            for b in &e.arg_bindings {
                let Some(row) = rows.get_mut(b.buffer.as_str()) else {
                    continue; // not an op-local pin — the ledger records only those
                };
                // One entry per (program, direction) run, as the dump has always written it.
                let v = &mut row.touched_by;
                if !v.last().is_some_and(|(q, i)| q == prog && *i == b.is_input) {
                    v.push((prog.to_string(), b.is_input));
                }
            }
        }
    }
    rows.into_values().collect()
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  dxp's INPUT — the only files this emitter still writes, and they outlive one compile by nothing
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// One launch group's compile input: its trips.
///
/// What the op tape records ([`crate::superdsc_bake::Tape::group`]) for dxp to compile
/// (`dxp_frontend::input::compile`), and what [`write_dxp_input`] renders for feeding dxp by hand.
/// Its identity is its trips: two groups of equal trips are one compile, and whether dxp's chunk
/// explorer runs is the trips' own fact (each trip's `SdscOp::explore`, the emitter's;
/// `ChunkExplore::of_group`).
pub struct GroupInput {
    /// Launch order — the `group` of the [`bundle::OpEntry`] that names this program.
    pub group: u32,
    /// The group's SDSCs, each under its op's name, in launch order.
    pub trips: Vec<(String, SdscOp)>,
}

/// Every launch group's trips, in launch order: each op unrolled into its concrete trips (in `ops`
/// order, then trip order), partitioned into groups exactly as [`render_dxp_input`] renders them and
/// [`launch_index`] launches them (`trip_kinds_for` + `group_ranges` at `group_size()`). Each trip
/// carries its op's name, which keys it in the rendered json.
pub fn group_trips<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> Vec<Vec<(&str, SdscOp)>> {
    let mut trips = ops.iter().flat_map(|e| {
        concrete_trips(e)
            .into_iter()
            .map(move |t| (e.op_name.as_str(), t))
    });
    let (kinds, _owner) = trip_kinds_for(ops, fold);
    group_ranges(&kinds, group_size())
        .iter()
        .map(|r| trips.by_ref().take(r.end - r.start).collect())
        .collect()
}

/// Render every launch group's dxp input.
///
/// MEDIUM-GRAIN FUSION (the torch-spyre per-kernel model, mirrored SDSC-native): the flat trip
/// sequence is partitioned into contiguous GROUPS (≤ `group_size()` Pure trips; each
/// host_kv_write/slot trip a singleton) and each group is ONE flat multi-op bundle — the same shape
/// dxp compiles for the whole model, just smaller, so it compiles to ONE program. dxp wires the
/// intra-group dataflow by shared byte address (the addresses are the SAME global placements,
/// grouping-invariant — producer-out == consumer-in by construction).
///
/// The partition here MUST match [`build_manifest_ops_grouped`]'s exactly: a manifest partitioned one
/// way against programs partitioned another launches a different set of groups than the index
/// describes, silently dropping whole groups of every layer. Both call `trip_kinds_for` +
/// `group_ranges` with the same `group_size()`, and `group_ranges` is Kani-proven an exact covering
/// partition (`group_ranges_is_exact_covering_partition`).
pub fn render_dxp_input<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> Vec<GroupInput> {
    // ⭐ THE INDEX IS THE WITHIN-GROUP POSITION, NOT THE BUNDLE'S GLOBAL ONE. A group is the whole
    // compile unit, so the within-group order is the complete ordering information (the frontend
    // keys each program `{li}_{op_name}` by it, dxp's ModuleStitcher order) — MEASURED: renumbering
    // a group's keys to 0-based compiles to BYTE-IDENTICAL `init_binary.bin`/`spyrecode.json`
    // (group sizes 1/24/128/331, same pod, same compiler). So groups of equal trips at different
    // positions of their bundles are one tape group (MEASURED on gemma-4-26b-a4b-it-parity-tiny: 783
    // groups, 357 distinct this way, 431 under the global index).
    group_trips(ops, fold)
        .into_iter()
        .enumerate()
        .map(|(gi, group)| GroupInput {
            group: gi as u32,
            trips: group
                .into_iter()
                .map(|(name, trip)| (name.to_owned(), trip))
                .collect(),
        })
        .collect()
}

/// Write each launch group's dxp input into `dir/group_{gi}/` — the ARTIFACT DUMP: dxp's scheduled
/// boundary of the group, `scheduled.json` then `scheduled.mlir` ([`dxp_frontend::input::files`] at
/// [`dxp_frontend::input::Boundary::Lowered`]).
///
/// Not part of the build (the bake compiles the trips itself): this is for handing a group to
/// `dxp_standalone --resume <dir> -d <dir>` by hand, which is how a divergence from dxp's own
/// codegen gets localized.
#[cfg(feature = "superdsc-dump")]
pub fn write_dxp_input<T: ktir_superdsc::collective::Tp>(
    dir: &std::path::Path,
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> std::io::Result<()> {
    write_rendered_dxp_input(dir, &render_dxp_input(ops, fold))
}

/// Write, beside each group's rendered directory `dir/group_{gi}/` (the `1-split` boundary the bake
/// compiles), what holds the Rust frontend and corelet split it was rendered with against dxp's own:
/// `scratchy/`, the group's programs as scratchy wrote them (the bundle dxp's own frontend takes:
/// `dxp_standalone --bundle -d scratchy --capture <cap>`), `frontend/`, the frontend's result before
/// the split (for `--check-frontend`), `split/`, each program as the corelet split leaves it (for
/// `--check-boundary 1-split`), and `steps.txt`, the group's steps in dxp's order, one file per line
/// (what a tracker's `_step<n>` names).
#[cfg(feature = "superdsc-dump")]
fn write_frontend_check(
    dir: &std::path::Path,
    groups: &[Vec<(&str, SdscOp)>],
) -> std::io::Result<()> {
    type Chip = ktir_core::ddl_binds::Baked;
    const CORELETS: usize = <Chip as ktir_core::ddl_binds::DeviceGen>::CORELETS as usize;
    for (gi, group) in groups.iter().enumerate() {
        let gdir = dir.join(format!("group_{gi}"));
        let (scratchy, split) = (gdir.join("scratchy"), gdir.join("split"));
        std::fs::create_dir_all(&scratchy)?;
        std::fs::create_dir_all(&split)?;
        let unsplit = gdir.join("frontend");
        std::fs::create_dir_all(&unsplit)?;
        let trips: Vec<(&str, &SdscOp)> = group.iter().map(|(name, trip)| (*name, trip)).collect();
        for (name, contents) in
            dxp_frontend::baked_input(&trips, dxp_frontend::input::Boundary::Frontend)
        {
            std::fs::write(unsplit.join(name), contents)?;
        }
        let programs = dxp_frontend::view::programs(group.iter().map(|(_, trip)| trip));
        let frontend: dxp_frontend::Baked<'_, '_> = dxp_frontend::frontend(&programs);
        let mut names = Vec::with_capacity(group.len());
        for (program, (op_name, trip)) in programs.iter().zip(group) {
            let file = dxp_frontend::input::FileName::Program(program.id);
            let key = dxp_frontend::input::ProgramKey {
                id: program.id,
                op_name,
            };
            let as_written = dxp_frontend::input::ProgramFile { key, op: trip };
            std::fs::write(
                scratchy.join(file.to_string()),
                serde_json::to_string(&as_written).map_err(std::io::Error::other)?,
            )?;
            let corelets = dxp_frontend::split::corelet_split::<Chip, CORELETS>(
                &dxp_frontend::split::Shape::of_program(program),
            );
            std::fs::write(
                split.join(file.to_string()),
                dxp_frontend::gate::program::<Chip, CORELETS>(
                    key,
                    program,
                    &frontend.conversions,
                    corelets,
                ),
            )?;
            names.push(file);
        }
        std::fs::write(
            scratchy.join(dxp_frontend::input::FileName::Bundle.to_string()),
            dxp_frontend::input::bundle_mlir(&names),
        )?;
        for c in &frontend.conversions {
            std::fs::write(
                split.join(dxp_frontend::input::FileName::Conversion(c.id()).to_string()),
                dxp_frontend::gate::conversion::<Chip, CORELETS>(
                    c,
                    dxp_frontend::split::of_conversion::<Chip, CORELETS>(c),
                ),
            )?;
        }
        let steps: String = frontend
            .steps
            .iter()
            .map(|step| format!("{}\n", dxp_frontend::input::step_file(step)))
            .collect();
        std::fs::write(gdir.join("steps.txt"), steps)?;
    }
    Ok(())
}

/// Write ALREADY-RENDERED groups' dxp input into `dir/group_{gi}/` — the write half of
/// [`write_dxp_input`], for the emitter's artifact dump, which holds the bundle's render already.
#[cfg(feature = "superdsc-dump")]
pub fn write_rendered_dxp_input(
    dir: &std::path::Path,
    rendered: &[GroupInput],
) -> std::io::Result<()> {
    for g in rendered {
        let gdir = dir.join(format!("group_{}", g.group));
        std::fs::create_dir_all(&gdir)?;
        let trips: Vec<(&str, &SdscOp)> = g
            .trips
            .iter()
            .map(|(name, trip)| (name.as_str(), trip))
            .collect();
        for (name, contents) in
            dxp_frontend::baked_input(&trips, dxp_frontend::input::Boundary::Lowered)
        {
            std::fs::write(gdir.join(name), contents)?;
        }
    }
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  Emitting a bundle
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ THE MEMORY PLAN, PROJECTED INTO THE BAKED ARTIFACT.
///
/// ⛔ THE EXHAUSTIVE DESTRUCTURE IS THE GUARD, and it is the whole reason this is one function. There
/// is no `..` below: adding a field to [`BundleLayout`] fails to compile HERE until it is either baked
/// or explicitly named as emit-only.
fn bake_layout(l: &BundleLayout) -> bundle::BundleLayout<'static> {
    let BundleLayout {
        ids,
        placements,
        // Read through `BundleLayout::segment_extents`, which covers every synthetic.
        segment_bytes: _,
        weight_bank_bytes,
        kv_bank_bytes,
        // Read by the launch table (`lower_subtile_tape_to_ktir`), which carries each layer's bank
        // as its own column; the placements below already name every pool's bank.
        kv_block_banks: _,
        weight_tail,
        // ⭐ THE WORLD'S SCRATCH ARENA — stamped by the pool's placement, carried verbatim: what
        // a session that allocates the scratch allocates it at.
        world_scratch,
        kernel_weights,
        scalarmul_scales,
        weight_scale_folds,
        // Read through `BundleLayout::minted_places`, which places each in its own segment.
        synth: _,
        held: _,
        // EMIT-ONLY, deliberately not baked: the arrangement authority is the build-time check that a
        // tensor has ONE device layout (`declare_arrangement` returns a build `Err` naming the tensor
        // otherwise). Its verdict is that the bundle compiled; there is nothing for the runtime to do
        // with the table.
        arrangements: _,
        // EMIT-ONLY: a row-outermost buffer's row order is what the lowering reads its rows by; a
        // bank of kernel blocks reaches the runtime as its re-tile (`kernel_weights` above), which
        // the manifest states from the same order (`lower_subtile_tape_to_ktir`).
        row_orders: _,
        // EMIT-ONLY, deliberately not baked AS PLACEMENTS: pinned-LX intermediates have no HBM
        // placement by construction (their `memOrg_` is lx-only and no L3 movement is generated for
        // them), so there is no address for the runtime to stage — the pin lives in the compiled
        // sdsc allocates. The pin SUMS are different facts and ARE baked (`lx_op_local_bytes` and
        // `lx_pin_window_bytes` below): they are the host's and the emulator's terms of the one
        // `lx_window_fits` budget, and neither can re-derive them — the slot map is this layout's,
        // gone when the bake returns.
        lx,
        kv_request_stride_bytes,
        // ⭐ THE GRAPH'S OWN WIRING FACTS — carried verbatim: the source count and the resident
        // ids are facts of the graph this layout packed, stated once here so every session built
        // on this bundle reads them off the bundle (never off another graph's wiring).
        num_sources,
        resident_source_tids,
        // EMIT-ONLY: a tensor's own frame is what the lowering relays out from; the baked
        // placements carry everything the runtime addresses.
        frames: _,
        // EMIT-ONLY too: the class registries are build-time facts the door and the load-time bind
        // resolve through; the baked artifact carries each class's PLACEMENT (in `places` above),
        // which is all the runtime needs.
        rope_class_hds: _,
        attn_class_hds: _,
        // EMIT-ONLY: the intermediate-tid cursor is spent by the time any bundle bakes — its whole
        // job is done at mint time (bundle-unique tids, above every placement). The baked artifact
        // carries the minted RESULTS (the synth placements above), not the minter.
        inter_cursor: _,
        // EMIT-ONLY: the scratchpad plan's effect is the core-local pins it declared (in `lx` above,
        // and in the compiled allocates); the plan itself, its probe log and its division and
        // placement are spent at lowering.
        lx_planned: _,
        lx_probe: _,
        lx_division: _,
        lx_writers: _,
        result_placement: _,
    } = l;

    let mut places: Vec<bundle::Placement> = placements
        .iter()
        .map(|(tid, p)| bundle::Placement {
            id: bundle::PlaceId::Act(*tid),
            segment: p.segment as u32,
            bank: p.bank,
            offset: p.offset,
            size: p.size,
            is_logits: p.role == SegRole::Logits,
        })
        .collect();
    // MINTED tensors — the synthetics and the held placements — are not SubtileIR tensors, so they
    // have no `t{id}`: they are named directly, each in the segment its allocator fills
    // (`BundleLayout::minted_places`, the scratch's and the held segment's).
    places.extend(l.minted_places().into_iter().map(|(name, m)| {
        bundle::Placement {
            // ⛔ REFUSES rather than defaulting. Every minted tensor is declared through its id
            // (`PlaceId::synth`, `PlaceId::held`), which records it; a name in an allocator with no
            // id means something allocated a tensor by SPELLING it, which is the round-trip this
            // replaced. A fabricated id here would place a real tensor under a wrong identity and
            // the host would bind past it.
            id: *ids
                .borrow()
                .get(&name)
                .unwrap_or_else(|| panic!("minted '{name}' was allocated without an identity")),
            segment: m.segment as u32,
            // Minted tensors are never weights; only the WEIGHT segment is ever banked.
            bank: 0,
            offset: m.offset,
            // The allocator reserves a name's size with its offset (`SynthAlloc::take`), and never
            // zero: a zero-length field is read by the device as `1 << 27` flits — 16 GiB.
            size: m.bytes,
            is_logits: false,
        }
    }));

    // ⛔ EVERY PLACE ONE ID — the bake-time twin of the runtime Executor::load's own refusal, fired
    // here so the defect is a `cargo build` panic rather than a card incident one hour later. The
    // runtime's check (same text, same numbers) was the ONLY guard until 2026-10-20, when granite-2b
    // fp16 hit it at `load_model`: `1310 placements collapse to 1214 distinct ids` — an intermediate
    // minted per NODE from that node's own bindings had landed on other nodes' placements, 96 of
    // them. Duplicates are worse than a count mismatch: the map keeps ONE entry per id, so the other
    // tensor has NO placement at all — the host binds nothing past it and the device reads whatever
    // shares its address. `BundleLayout::take_inter_tid` makes the mint bundle-unique so this cannot
    // fire from a mint again; this check stands for any other route onto a used id.
    {
        let mut seen = std::collections::BTreeSet::new();
        let dupes: Vec<String> = places
            .iter()
            .filter(|p| !seen.insert(p.id))
            .map(|p| p.id.to_string())
            .collect();
        assert!(
            dupes.is_empty(),
            "{} placements collapse to {} distinct ids — {:?} appear more than once. Two \
             tensors share an identity, so one of them has no placement. An intermediate was \
             minted onto a bound tensor's tid — the mint is BundleLayout::take_inter_tid's to \
             make impossible, and the runtime's load check is the same refusal one hour later.",
            places.len(),
            places.len() - dupes.len(),
            dupes
        );
    }

    // ⛔ THE INTERMEDIATE SEGMENT MUST COVER EVERY SYNTH, WHENEVER IT WAS DECLARED. A synth can be
    // minted by `ktir_to_superdsc::lower` running inside `emit_bundle_inner`, long after the
    // SubtileIR walk returned and its `segment_bytes` were final; such an intermediate sits past the
    // packed segment's end, an address defect (MEASURED: 1777 of them, `t0_kt0 spans
    // [6799360, 6803456) of seg0, which is only 6799360 B`). The layout's own extents
    // (`BundleLayout::segment_extents`) cover the allocator's high-water mark, and the session's
    // residency reads the same extents.
    let segment_bytes = l.segment_extents();

    // ⭐ EVERY ADDRESS THIS BUNDLE WILL USE IS NOW DECIDED. Prove them before emitting.
    audit_layout_addresses(
        &places,
        &segment_bytes,
        weight_bank_bytes,
        kv_bank_bytes,
        "<layout>",
    );
    // ⭐ AND THE TAIL VERDICT IS THE PLACEMENTS' OWN. The runtime copies `[0, bytes)` of the named
    // slot into every borrowing session and nothing else, so a verdict that disagreed with where the
    // weights actually sit would hand a session a zero-filled embedding (argmax 0 every token) or
    // copy scratch over its own. Both come from this one pass; this is the proof they agree.
    let placed_tail = weight_tail_of_placements(placements);
    assert_eq!(
        *weight_tail, placed_tail,
        "the segment budget's weight-tail verdict disagrees with the weight placements"
    );

    bundle::BundleLayout {
        segment_bytes,
        weight_bank_bytes: std::borrow::Cow::Owned(weight_bank_bytes.clone()),
        kv_bank_bytes: std::borrow::Cow::Owned(kv_bank_bytes.clone()),
        weight_tail: *weight_tail,
        world_scratch: *world_scratch,
        places: bundle::Places::from(places),
        kernel_weights: std::borrow::Cow::Owned(
            kernel_weights
                .iter()
                .map(|(tid, k)| {
                    // ⭐ ONE (EXTENT, STRIDE) SLICE, PAIRED HERE — a device axis's extent and
                    // its stride are ONE fact, and two separate lists could disagree in length.
                    // The bake refuses a descriptor that does, or one that states no axes at
                    // all, instead of letting the boot find out one walk later.
                    assert_eq!(
                        k.device_size.len(),
                        k.stride_map.len(),
                        "a retile's device_size and stride_map disagree in length"
                    );
                    assert!(
                        !k.device_size.is_empty(),
                        "a rank-0 retile has no axes to stage"
                    );
                    let axes: Vec<(u64, u64)> = k
                        .device_size
                        .iter()
                        .copied()
                        .zip(k.stride_map.iter().copied())
                        .collect();
                    bundle::KernelWeight {
                        id: bundle::PlaceId::Act(*tid),
                        axes: std::borrow::Cow::Owned(axes),
                        stick_size: k.stick_size,
                        word_length: k.word_length,
                    }
                })
                .collect(),
        ),
        scalarmul_scales: std::borrow::Cow::Owned(scalarmul_scales.clone()),
        weight_scale_folds: std::borrow::Cow::Owned(weight_scale_folds.clone()),
        kv_request_stride_bytes: *kv_request_stride_bytes,
        // The rung's op-local pin slots — final by now (the declare pass minted every pin before
        // any bundle was emitted), and shared by every bundle of the rung, so whichever bundle the
        // host reads it from carries the same budget.
        lx_op_local_bytes: lx.borrow().op_local_bytes,
        // The probability-part pins the chunk form minted beside its gathers — the witness's
        // second core-local term, recorded at the chunk's admission. The host's
        // `chunk_gather_index_table` read passes it beside `lx_op_local_bytes`, so it refuses
        // exactly what the bake refused.
        lx_prob_pin_bytes: lx.borrow().prob_pin_bytes,
        // ⭐ THE WHOLE PIN WINDOW — the layout's own `lx_window_bytes()` (core-local pins +
        // op-local slot classes, the two `lx_window_fits` terms via one accessor), read from
        // the layout being baked rather than recomputed here. The emulator's resident fused
        // path charges exactly this per segment (auditor ruling 2026-10-27), so its LX guard
        // and the bake's guard prove one budget. `Some` by construction: this function runs
        // only for a computed layout, and the window is that layout's own proven budget.
        lx_pin_window_bytes: Some(l.lx_window_bytes()),
        // The graph's own wiring facts — see the destructure above.
        num_sources: *num_sources,
        resident_source_tids: std::borrow::Cow::Owned(resident_source_tids.clone()),
        // ⭐ THE SEGMENTS A STEP WRITES FROM THE HOST — the layout's own fold over its final
        // placements (synthetics included: emission has finished by the time this bakes), stated
        // once at the bake and read by the card as the shadow law. The runtime never re-derives
        // it — the deleted load-time walk reconstructed this same verdict from the session's bind
        // history and a reserved-tid predicate.
        step_bound_segs: l.step_bound_segs(),
    }
}

/// One emitted bundle, awaiting the device code its groups are still being compiled into.
///
/// ⛔ WHY THE TWO HALVES ARE SEPARATE. The bake queue is deliberately ASYNCHRONOUS — group N of this
/// bundle compiles while the NEXT bundle is being written, which is what keeps the compilers running
/// [`crate::superdsc_bake::compile_width`] wide across bundle boundaries instead of winding down to one at each of them. So the
/// metadata is finished here and the programs are collected by [`Self::into_code`], after the ONE drain
/// at the end of the emit.
pub struct EmittedBundle<T: ktir_superdsc::collective::Tp> {
    /// Content fingerprint — this bundle's identity, and how a sibling names it.
    pub fp: String,
    /// The memory plan. Empty (`Default`) when the caller supplied no layout.
    pub layout: bundle::BundleLayout<'static>,
    pub groups: PendingGroups<T>,
}

/// A bundle's launches, either already complete or waiting on the device compiler.
pub enum PendingGroups<T: ktir_superdsc::collective::Tp> {
    /// ⭐ EVERY LAUNCH, IN LAUNCH ORDER, COMPLETE — the `-Fspyre-emu` shape.
    ///
    /// A launch group carries the PROGRAMS it runs, so there is nothing left to resolve later:
    /// no compiler to wait on, no id to look a device image up by. A constructed program is
    /// finished the moment it is constructed.
    Ready(Vec<bundle::LaunchGroup<'static, T>>),
    /// `-Fspyre-hw`'s shape: each group is on the op tape ([`ktir_groups_via_superdsc`]), and its
    /// `(KvShifts, TapeGroupIx)` is all the emission needs: its compiled program is the models
    /// crate's, which fills the glue's holes for it.
    Staged(Vec<(bundle::KvShifts<T>, crate::superdsc_bake::TapeGroupIx)>),
}

/// Every `scf.for` in `body` (recursing through nested regions) as `(which, lower, upper, step)`,
/// resolving each bound through the `arith.constant` that defines it. Bounds are compile-time
/// constants on this path — the tiling computes them — so a bound with no constant definition is
/// not a loop this audit can speak about, and is skipped rather than guessed at.
fn loop_bounds(body: &[ktir_core::ir::Operation<'_>]) -> Vec<(String, i64, i64, i64)> {
    fn walk(
        ops: &[ktir_core::ir::Operation<'_>],
        consts: &mut BTreeMap<u32, i64>,
        out: &mut Vec<(String, i64, i64, i64)>,
    ) {
        for op in ops {
            if op.op_type == OpKind::ArithConstant
                && let Some(r) = op.result
                && let Some((_, Attr::Int(v))) =
                    op.attributes.iter().find(|(k, _)| *k == AttrKey::Value)
            {
                consts.insert(r.0, *v);
            }
            if op.op_type == OpKind::ScfFor && op.operands.len() >= 3 {
                let g = |i: usize| consts.get(&op.operands[i].0).copied();
                if let (Some(lo), Some(hi), Some(st)) = (g(0), g(1), g(2)) {
                    let which = op.result.map_or_else(
                        || "an scf.for".to_string(),
                        |r| format!("the scf.for defining %{}", r.0),
                    );
                    out.push((which, lo, hi, st));
                }
            }
            for r in op.regions {
                walk(r, consts, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(body, &mut BTreeMap::new(), &mut out);
    out
}

/// ⛔⛔⛔ THE WORK AUDIT — A PROGRAM THAT COULD WAIT FOREVER MAY NOT COMPILE.
///
/// Every count in an emitted op is a COMPILE-TIME CONSTANT: the trip count, the grid, and every
/// `scf.for` bound are decided by the `#[forward]` procmacro before a single byte reaches the card.
/// So "will this program terminate, and will it do work" is a question the bake can answer, and the
/// card should never be the thing that discovers the answer is no — it discovers it by waiting,
/// with no host stack and no statement of which op is spinning.
///
/// ⛔ ZERO MEANS MAXIMUM ON THIS HARDWARE, NOT NOTHING. The device's own DMA and XLAT paths both
/// read `if (length == 0) length = 1 << 27` — a zero length field transfers 16 GiB. A zero count is
/// either a loop that runs never (silently wrong) or one that runs to a maximum nobody intended.
///
/// Checked per op:
///   * `time`, the trip count, is `> 0`
///   * the func's own grid names at least one core, and — on `spyre-hw` only, where the limit
///     exists — no more than the generation's `CORES`
///   * every `scf.for` in the program runs a non-empty range with a positive step
fn audit_op_work<T: ktir_superdsc::collective::Tp>(ops: &[EmittedOp<T>], fp: &str) {
    let mut fail: Vec<String> = Vec::new();

    for op in ops {
        let name = &op.op_name;
        if op.time == 0 {
            fail.push(format!("{name}: time (trip count) is 0"));
        }
        // ⭐ THE PROGRAM'S OWN GRID IS THE CORE COUNT. `numCoresUsed_` was the descriptor's answer
        // to the same question — how many units run this op — and reading a core count off a
        // descriptor has no KTIR counterpart. The func STATES its division, so the guard asks it
        // there: zero cores is an op no unit will ever run, and more than the machine has is a
        // schedule the hardware cannot satisfy.
        let cores = op.ktir.as_ref().map_or(1, |k| {
            let (gx, gy, gz) = k.func.grid;
            (gx * gy * gz) as u32
        });
        if cores == 0 {
            fail.push(format!(
                "{name}: its grid names 0 cores — no unit will ever run this op"
            ));
        }
        // ⭐ THE CORE COUNT IS A CARD FACT — the build's generation's `DeviceGen::CORES`
        // (`ktir_superdsc::device_gen::Baked`). A grid wider than the card is a
        // schedule no card can satisfy, so on hardware it is fatal here rather than at submit. The
        // emulator has no such ceiling: it runs the tile grid the func declares, which is how a
        // prefill of more than 32 tokens gets one core per token, so this is checked where the
        // limit exists and nowhere else.
        #[cfg(feature = "spyre-lower")]
        if cores > ktir_superdsc::device_gen::BUILD_CORES {
            fail.push(format!(
                "{name}: its grid names {cores} cores but the card has {}",
                ktir_superdsc::device_gen::BUILD_CORES
            ));
        }
        // ⭐ EVERY LOOP BOUND THE PROGRAM STATES. The sdsc/core/corelet fold factors were the
        // descriptor's loop counts; KTIR states its counts as the `scf.for` bounds themselves, so
        // the SAME law is checked where KTIR keeps it. The law is unchanged: a count must be
        // positive, because a zero-valued count field on this device reads as its MAXIMUM — the op
        // does not fail, it runs never or it runs forever, and either way the host waits for a
        // completion that is not coming.
        if let Some(k) = op.ktir.as_ref() {
            for (which, lo, hi, step) in loop_bounds(k.func.operations) {
                if hi <= lo {
                    fail.push(format!(
                        "{name}: {which} runs [{lo}, {hi}) — an empty loop, so the op does no work"
                    ));
                }
                if step <= 0 {
                    fail.push(format!(
                        "{name}: {which} has step {step} — a loop count must be positive, and a \
                         zero-valued count field on this device reads as its MAXIMUM"
                    ));
                }
            }
        }
    }

    if !fail.is_empty() {
        let shown = fail.len().min(12);
        panic!(
            "\n⛔ [superdsc-work] bundle {fp}: {} OP(S) WITH NO PROVABLE WORK. Refusing to bake.\n\n{}\n{}\n             Every count here is a compile-time constant. A program whose loop bound is zero does \
             not fail on the card — it runs never, or it runs to a maximum, and either way the \
             host waits for a completion that is not coming.\n",
            fail.len(),
            fail[..shown]
                .iter()
                .map(|f| format!("  • {f}"))
                .collect::<Vec<_>>()
                .join("\n"),
            if fail.len() > shown {
                format!("  … and {} more\n", fail.len() - shown)
            } else {
                String::new()
            },
        );
    }
}

/// ⭐ EMIT ONE BUNDLE: audit its ops, then build its launch index and memory plan.
///
/// ⛔ NOTHING PERSISTS AND NOTHING IS SUBMITTED — see [`emit_bundle_inner`]. The bundle is collected
/// in memory for the macro to bake, because a launch group now carries its own KTIR instead of an
/// id naming device code a compiler still owes us.
///
/// Returns the bundle's FINGERPRINT, which is its identity everywhere downstream: a sibling names
/// it, [`attach_reroll`] addresses it, and [`drain_emitted_bundles`] hands it to the macro. It is
/// content-addressed, so emitting the same ops at the same grouping twice (the ladder's ceiling
/// rung IS the body) does nothing the second time.
pub fn emit_bundle<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    layout: Option<&BundleLayout>,
    fold: FoldGrouping,
    dump: DumpRoot<'_>,
) -> std::io::Result<String> {
    // ⭐ EVERY LOOP COUNT IN THESE OPS IS DECIDED. Prove they terminate and do work before emitting.
    {
        let _pc = crate::pc::Pc::start("audit");
        audit_op_work(ops, "<bundle>");
    }
    // Content-addressed: the same ops at the same grouping ARE the same bundle, so the second emit has
    // nothing to do. The ladder's ceiling rung IS the body, so this fires on every rolled model.
    let fp = {
        let _pc = crate::pc::Pc::start("fp");
        bundle_fp(ops, layout, fold)
    };
    // ⛔ THE CHECK AND THE EMIT ARE ONE STEP PER FINGERPRINT. Ladder rungs bake in parallel, and two
    // rungs can be one program: a decode batch pads its walk to whole chunks, so at two sequences
    // the 64-, 128- and 256-slot rungs are all one chunk of four block slots. Both emits passed the
    // check before either inserted, both staged the same group directory, and the second's cleanup
    // deleted it under the first's compile (dxp: `no bundle to compile`). The second now waits for
    // the first and takes its fingerprint.
    //
    // ⛔ AND THE CROSS-WORLD TWIN OF THAT RACE IS CLOSED IN THE STAGING NAMESPACE, NOT HERE (#1209).
    // A DIFFERENT world's emit of this same fp re-emits BY DESIGN — the collector is per world — and
    // its groups render world-different digests (the layout is world-typed), so `adopt` misses and it
    // stages while this emit's dxp children still compile. The fp gate orders the two passes; it
    // cannot dedup them, and it no longer needs to: each stages under its own `EmitNs`, so neither
    // ever deletes a directory the other is compiling from.
    let gate = emitting(&fp);
    let _one_emit = gate
        .lock()
        .map_err(|_| std::io::Error::other("a bundle emit panicked holding its fingerprint"))?;
    if emitted::<T>().lock().is_ok_and(|c| c.contains_key(&fp)) {
        return Ok(fp);
    }
    let b = {
        let _pc = crate::pc::Pc::start("inner");
        emit_bundle_inner(fp.clone(), ops, layout, fold, dump)?
    };
    if let Ok(mut c) = emitted::<T>().lock() {
        c.entry(fp.clone()).or_insert((b, None));
    }
    {
        let _pc = crate::pc::Pc::start("registry");
        crate::pc::count("registry", ops.len() as u64);
    }
    Ok(fp)
}

/// This bundle's fingerprint — the SPLIT hash plus the LAYOUT digest, with an `f` suffix marking the
/// fused variant.
///
/// ⛔ THE FUSED TWIN'S NAME KEYS OFF THE UNFILTERED OPS. The runtime finds a body's fused twin as
/// `<split fp>f`, so the base hash must be the split body's, computed before `ops_for_grouping` drops
/// anything. Hashing the trimmed list is what made the twin unfindable.
///
/// ⛔⛔⛔ AND IT DIGESTS THE LAYOUT, BECAUSE THE OPS CANNOT. Two rungs can lower to BIT-IDENTICAL ops
/// while their layouts differ: a packed prefill's seam bundles (embed, lm-head) are the same programs a
/// solo rung of the same row-product bakes, but their Activation segments stage a different number of
/// window tables; a chunk rung's programs sweep one page whatever the chunk width, which is a placement
/// fact, not an op. Hashed on the ops alone, such rungs fingerprint alike, the content-addressed
/// early-out in [`emit_bundle`] returns whichever baked FIRST for both, and that bundle's
/// `bundle_layout.json` — its placements, its segment extents — answers for a bundle it never described:
/// a clean bake, no fault, and every staged table past the first window's silently misaddressed
/// (MEASURED, the packed seam races of 16bf65a14a). The digest is over the layout's SERIALIZED form —
/// placements, segment bytes, weight banks and tail, kernel weights, scale folds, synth reservations —
/// which is exactly the artifact the fp names, so one fingerprint names one (program set, layout).
/// Appended only when a layout was given (`None` is the emulator's program-only emit), so a bundle
/// without one keeps its fingerprint byte for byte.
fn bundle_fp<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    layout: Option<&BundleLayout>,
    fold: FoldGrouping,
) -> String {
    let base = bundle_fingerprint_grouped(ops, FoldGrouping::Split);
    let stamped = match layout {
        Some(l) => {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // ⭐ THE WHOLE PLAN, AS ITS TYPES — `BundleLayout`'s own `Hash`, whose exhaustive
            // destructure names every field, so no field two same-ops bundles can differ by is left
            // out.
            l.hash(&mut h);
            format!("{base}l{:016x}", h.finish())
        }
        None => base,
    };
    match fold {
        FoldGrouping::Split => stamped,
        FoldGrouping::Fused => format!("{stamped}f"),
    }
}

/// Attach the layer-loop parameters to the re-rolled BODY named by `fp`.
///
/// Separate from [`emit_bundle`] because a body's meta names its prefix, suffix, fused twin and every
/// ladder rung — none of which exist yet when the body itself is emitted.
pub fn attach_reroll<T: ktir_superdsc::collective::Tp>(
    fp: &str,
    meta: bundle::RerollMeta<'static>,
) {
    if let Ok(mut c) = emitted::<T>().lock()
        && let Some(slot) = c.get_mut(fp)
    {
        slot.1 = Some(meta);
    }
}

/// ⛔⛔⛔ ONE SESSION ALLOCATES ONE MEMORY PLAN, AND THAT PLAN MUST HOLD EVERY BODY THE SESSION LAUNCHES.
///
/// A re-rolled body's session allocates each segment ONCE, at the extent ITS OWN bundle declares
/// (`Executor::load` reads `code.layout.segment_bytes`), and then launches every sibling against those
/// regions: the prefix, the suffix, the fused twin, and every ladder rung's body. Each sibling was
/// emitted against its OWN layout. [`ladder_stages_one_layout`] holds a rung's host-staged activations
/// to the ceiling's, but nothing held a rung's SEGMENT EXTENTS to the session's. They fit only because
/// the ceiling was the widest chunk, and the widest chunk had the widest HBM scratches.
///
/// ⛔ MEASURED ON CARD, granite-3.1-2b fp16 (pod nickm), when that stopped being true. With the split-KV
/// chunk's Kᵗ and V gathered into LX (the chunk's LX form in `ktir_superdsc::sdsc_abstract`), the
/// 64-page ceiling keeps NO gather scratch in HBM, while a rung with a tail keeps HBM scratches the
/// ceiling lacks:
///   * with Kᵗ whole in HBM at the 12-page rung, its first step faults `RAS::PCI::BusFence` (0xa35e,
///     "PCIe bus master fence"). The rung's dxp input was byte-identical, op by op, to the V-only
///     build's, which runs that rung. Only the session's extents had changed.
///   * with only Kᵗ's and V's 4-page tails in HBM, the 12- and 20-page rungs faulted `HMI=STORE` at
///     `0x8dbf00`, `0x8dfb00` (12 pages) and `0x8ddb00` (20 pages). Those rungs lack the same extent;
///     that form has not been re-run under this law.
///
/// So the session's extent is the high-water mark of everything it launches, segment by segment
/// ([`session_segment_bytes`]), and it is decided here, at bake. A segment that would then outgrow one
/// device region is a build `Err`. Over-allocating a segment is inert for every body that addresses
/// less of it; under-allocating it is an address. Under this law the first case's 12-page rung runs,
/// with replies byte-identical to the V-only build's: a 2,413-token prompt that decodes in that rung
/// from its first step, and a 1,987-token one that crosses into it from the 8-page rung.
pub fn cover_ladder_allocation<T: ktir_superdsc::collective::Tp>(fp: &str) -> Result<(), String> {
    let mut c = emitted::<T>()
        .lock()
        .map_err(|_| "the emit collector was poisoned by a panic".to_string())?;
    let siblings: Vec<String> = c
        .get(fp)
        .ok_or_else(|| format!("bundle {fp} was never emitted"))?
        .1
        .as_ref()
        .ok_or_else(|| format!("bundle {fp} has no layer loop attached, so no siblings to cover"))?
        .siblings()
        .map(str::to_string)
        .collect();
    let bodies = siblings
        .iter()
        .map(|s| {
            c.get(s.as_str())
                .map(|(b, _)| b.layout.segment_bytes)
                .ok_or_else(|| format!("bundle {fp} names sibling {s}, which was never emitted"))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let slot = c
        .get_mut(fp)
        .ok_or_else(|| format!("bundle {fp} was never emitted"))?;
    let covered = session_segment_bytes(slot.0.layout.segment_bytes, bodies);
    if let Some((seg, &bytes)) = covered
        .iter()
        .enumerate()
        .find(|(_, b)| **b > bundle::MAX_SEGMENT_BYTES)
    {
        return Err(format!(
            "bundle {fp}: covering its {} sibling(s) grows seg{seg} to {bytes} B, past the {} B one \
             device region can hold",
            siblings.len(),
            bundle::MAX_SEGMENT_BYTES
        ));
    }
    slot.0.layout.segment_bytes = covered;
    Ok(())
}

/// The extents one session must allocate: each segment at the largest extent the session's own bundle
/// or any body it launches declares. See [`cover_ladder_allocation`].
pub fn session_segment_bytes<const N: usize>(
    session: [u64; N],
    bodies: impl IntoIterator<Item = [u64; N]>,
) -> [u64; N] {
    bodies.into_iter().fold(session, |mut acc, b| {
        for (a, x) in acc.iter_mut().zip(b) {
            *a = (*a).max(x);
        }
        acc
    })
}

#[cfg(test)]
mod session_allocation_tests {
    use super::session_segment_bytes;

    /// The card's case: the 64-page ceiling keeps its chunk gather in LX, so its intermediate segment
    /// is SMALLER than a tail rung's, which keeps Kᵗ in HBM. The session must allocate the rung's.
    #[test]
    fn a_session_allocates_every_segment_at_the_widest_body_it_launches() {
        let mib = 1u64 << 20;
        let ceiling = [9 * mib, 2_500 * mib, 128, 800 * 1024, 100 * 1024, 0, 0];
        let tail_rung = [12 * mib, 2_500 * mib, 128, 790 * 1024, 100 * 1024, 0, 0];
        let narrow_rung = [8 * mib, 2_500 * mib, 128, 780 * 1024, 100 * 1024, 0, 4096];
        let s = session_segment_bytes(ceiling, [tail_rung, narrow_rung]);
        assert_eq!(
            s,
            [12 * mib, 2_500 * mib, 128, 800 * 1024, 100 * 1024, 0, 4096]
        );
        for body in [ceiling, tail_rung, narrow_rung] {
            assert!(
                body.iter().zip(&s).all(|(b, a)| b <= a),
                "a body addresses past its session's allocation"
            );
        }
    }

    #[test]
    fn a_session_with_no_siblings_allocates_its_own_extents() {
        let own = [1u64, 2, 3, 4, 5, 6, 7];
        assert_eq!(session_segment_bytes(own, []), own);
    }
}

/// Whether the EMITTED bundle `fp` carries a page-fold launch group — the very `KvShifts::page_fold`
/// the runtime loads. Asked of the emitted bundle, not of the program it was emitted from: the
/// attention expands inside [`emit_bundle`], and the fold flag is set by that expansion. `None` when
/// no bundle by that fingerprint was emitted.
pub fn emitted_bundle_folds<T: ktir_superdsc::collective::Tp>(fp: &str) -> Option<bool> {
    let c = emitted::<T>().lock().ok()?;
    let (b, _) = c.get(fp)?;
    Some(match &b.groups {
        PendingGroups::Ready(groups) => groups.iter().any(|g| g.kv.page_fold()),
        PendingGroups::Staged(groups) => groups.iter().any(|(kv, _)| kv.page_fold()),
    })
}

/// Borrow the launch groups of the ALREADY-EMITTED bundle named `fp` — the
/// same groups [`drain_emitted_bundles`] will hand the macro's emission, run
/// under the registry lock so nothing is copied or taken. The bake-time
/// [`numeric_gate`] uses this to run the just-baked program; `None` when the
/// fp has no bundle (not emitted, or emitted but still waiting on a device
/// compiler — the `-Fspyre-hw` shape, where there is nothing to gate).
pub fn with_emitted_groups<T: ktir_superdsc::collective::Tp, R>(
    fp: &str,
    f: impl FnOnce(&[bundle::LaunchGroup<'static, T>]) -> R,
) -> Option<R> {
    let c = emitted::<T>().lock().ok()?;
    let (b, _) = c.get(fp)?;
    match &b.groups {
        PendingGroups::Ready(groups) => Some(f(groups)),
        PendingGroups::Staged(_) => None,
    }
}

/// ⭐ THE LX PIN WINDOW OF THE EMITTED BUNDLE NAMED `fp` — its baked layout's
/// `lx_pin_window_bytes`, the `lx_window_fits` budget the bake proved. The
/// gate reads this to stamp the covering twin's minted programs with the SAME
/// window the shipped bundle's programs carry. `None` when the fp has no
/// bundle or its layout stated no window — the twin then mints programs the
/// resident fused path will refuse at load, naming them, rather than passing
/// the LX guard on a silent zero.
pub fn emitted_lx_pin_window_bytes<T: ktir_superdsc::collective::Tp>(fp: &str) -> Option<u64> {
    let c = emitted::<T>().lock().ok()?;
    let (b, _) = c.get(fp)?;
    b.layout.lx_pin_window_bytes
}

/// EVERY BUNDLE THIS EMIT PRODUCED, by fingerprint — the channel the macro drains.
///
/// ⛔ A REGISTRATION, NOT A SEARCH. A bundle is in here because [`emit_bundle`] put it here, so
/// [`drain_emitted_bundles`] cannot silently return fewer bundles than were emitted.
///
/// ⭐ ONE COLLECTOR PER WORLD. A bundle's world is its type, so each world's bundles are collected
/// apart, keyed by the world's own `TypeId` — the macro drains the world it bakes
/// (`drain_emitted_bundles::<T>`), and a bundle of one world is never handed to another's drain.
fn emitted<T: ktir_superdsc::collective::Tp>() -> &'static Collector<T> {
    use std::any::{Any, TypeId};
    type Worlds = std::sync::Mutex<BTreeMap<TypeId, &'static (dyn Any + Send + Sync)>>;
    static WORLDS: std::sync::OnceLock<Worlds> = std::sync::OnceLock::new();
    let mut worlds = WORLDS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry: &'static (dyn Any + Send + Sync) = *worlds
        .entry(TypeId::of::<T>())
        .or_insert_with(|| Box::leak(Box::new(Collector::<T>::default())));
    // The entry under `TypeId::of::<T>()` is only ever this arm's own `Collector<T>`.
    match entry.downcast_ref::<Collector<T>>() {
        Some(c) => c,
        None => unreachable!("the collector keyed by T's TypeId is a Collector<T>"),
    }
}

/// One world's emitted bundles, by fingerprint.
type Collector<T> =
    std::sync::Mutex<BTreeMap<String, (EmittedBundle<T>, Option<bundle::RerollMeta<'static>>)>>;

/// The lock [`emit_bundle`] holds for one fingerprint while it checks [`emitted`] and emits.
fn emitting(fp: &str) -> std::sync::Arc<std::sync::Mutex<()>> {
    static L: std::sync::OnceLock<
        std::sync::Mutex<BTreeMap<String, std::sync::Arc<std::sync::Mutex<()>>>>,
    > = std::sync::OnceLock::new();
    let mut gates = L
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::sync::Arc::clone(gates.entry(fp.to_string()).or_default())
}

/// Take every emitted bundle — what the macro bakes, each launch with the tape group it runs.
pub fn drain_emitted_bundles<T: ktir_superdsc::collective::Tp>()
-> Result<Vec<TapedBundle<T>>, String> {
    let taken = match emitted::<T>().lock() {
        Ok(mut c) => std::mem::take(&mut *c),
        Err(_) => return Err("the emit collector was poisoned by a panic".to_string()),
    };
    taken
        .into_values()
        .map(|(b, reroll)| b.into_code(reroll))
        .collect()
}

fn emit_bundle_inner<T: ktir_superdsc::collective::Tp>(
    fp: String,
    ops: &[EmittedOp<T>],
    layout: Option<&BundleLayout>,
    fold: FoldGrouping,
    dump: DumpRoot<'_>,
) -> std::io::Result<EmittedBundle<T>> {
    // ── GUARD #14 (a VERIFICATION since task #50, not a refusal of time-tiling): across an op's
    //    trips, no two writes to the SAME OUTPUT tensor may land on the same byte address. With real
    //    per-core HBM segment addressing each tiled tensor's trips advance from a real per-core base,
    //    so they cannot alias by construction — a residual stride bug would be silently wrong, so it
    //    is checked rather than assumed. ──
    if let Some(e) = ops.iter().find(|e| e.time > 1 && tiled_trips_alias(e)) {
        return Err(std::io::Error::other(format!(
            "[spyre-superdsc] time-tiled op '{}' (time={}) emits ALIASING per-trip OUTPUT addresses \
             — two trips would write the same HBM byte (silently-wrong). The #50 per-core stride must \
             advance each trip past the previous; this is an internal stride/segment bug. Refusing to \
             bake.",
            e.op_name, e.time
        )));
    }

    let kept: Vec<&EmittedOp<T>> = ops_for_grouping(ops, fold);
    let filtered: Vec<EmittedOp<T>>;
    let ops: &[EmittedOp<T>] = if kept.len() == ops.len() {
        ops
    } else {
        // Rebuild the trimmed list by value only when something was actually dropped.
        filtered = kept.into_iter().map(EmittedOp::shallow_copy).collect();
        &filtered
    };

    // ⭐ ONE SHARED KTIR, TWO CONSUMERS. `-Fspyre-emu` runs the group's own programs directly, so
    // the group IS the result — nothing is staged and nothing is submitted. `-Fspyre-lower` (and so
    // `-Fspyre-hw`) lowers that SAME KTIR to a real SuperDSC directory, and a card build stages +
    // submits it to the device compiler:
    // this is the write-files/reserve-disk/pair-with-an-id step `emit_bundle_inner` used to do
    // directly from SubtileIR, revived here over KTIR instead (`ktir_groups_via_superdsc`).
    let groups = if cfg!(feature = "spyre-lower") {
        PendingGroups::Staged(
            ktir_groups_via_superdsc(ops, &fp, fold, layout, dump)
                .map_err(|e| std::io::Error::other(e.0))?,
        )
    } else {
        PendingGroups::Ready(
            ktir_groups(ops, fold, layout.map(|l| l.lx_window_bytes()))
                .map_err(|e| std::io::Error::other(e.0))?,
        )
    };

    Ok(EmittedBundle {
        fp,
        layout: layout.map(bake_layout).unwrap_or_default(),
        groups,
    })
}

impl<T: ktir_superdsc::collective::Tp> EmittedBundle<T> {
    /// The value the macro bakes, and per launch the tape group whose compiled program the glue's
    /// holes name (`None` for a launch that carries its programs itself, the emulator's).
    pub fn into_code(
        self,
        reroll: Option<bundle::RerollMeta<'static>>,
    ) -> Result<TapedBundle<T>, String> {
        let (groups, taped) = match self.groups {
            PendingGroups::Ready(g) => {
                let n = g.len();
                (g, vec![None; n])
            }
            PendingGroups::Staged(staged) => staged
                .into_iter()
                .map(|(kv, ix)| {
                    (
                        bundle::LaunchGroup {
                            kv,
                            // The hw runtime never reads `programs` — it executes the compiled
                            // image, not the KTIR that was lowered FROM. See
                            // `bundle::LaunchGroup::programs`'s own doc: "on a card the device
                            // image is compiled FROM these, and is their artifact rather than a
                            // second source of truth."
                            programs: std::borrow::Cow::Borrowed(&[]),
                            // The image and `job_bin_ptr` are the compiled group's: holes in the
                            // glue, filled from the tape group `ix` by the models crate.
                            init_binary: bundle::BakedImage::Raw(std::borrow::Cow::Borrowed(&[])),
                            job_bin_ptr: 0,
                            // The Rust plan has no `ComputeOnHost` command, so no program carries
                            // a correction.
                            correction: std::borrow::Cow::Borrowed(&[]),
                        },
                        Some(ix),
                    )
                })
                .unzip(),
        };
        // ⭐ EVERY SEND NAMES BAKED BYTES, OR THE BUNDLE DOES NOT BAKE. A consume's send reads its
        // operand's placement and lands at the receive window's; the loader reads them through this
        // same resolution, so a bundle that passes here never meets an unplaced send at load.
        bundle::collective::sends(&self.layout, &groups).map_err(|u| {
            format!(
                "{}: group {}'s collective send names no baked bytes: {:?}",
                self.fp, u.group, u.why
            )
        })?;
        Ok(TapedBundle {
            code: bundle::BundleCode {
                fp: std::borrow::Cow::Owned(self.fp),
                layout: self.layout,
                groups: std::borrow::Cow::Owned(groups),
                reroll,
            },
            taped,
        })
    }
}

/// A drained bundle: the value the macro bakes, and per launch group (in launch order) the tape
/// group whose compiled program its `job_bin_ptr` and image are — `None` for a launch that carries
/// its programs itself.
pub struct TapedBundle<T: ktir_superdsc::collective::Tp> {
    pub code: bundle::BundleCode<'static, T>,
    pub taped: Vec<Option<crate::superdsc_bake::TapeGroupIx>>,
}

/// Deterministic content fingerprint of a SuperDSC bundle — its identity everywhere downstream, and
/// the bake queue's cue that a bundle it has already emitted is this one again.
///
/// Stable across builds (`DefaultHasher` has a fixed seed). Hashes the launch grouping, and per op its
/// name, `time`, KTIR program and bindings, and its lowered SuperDSC descriptor: everything dxp is
/// handed for it.
pub fn bundle_fingerprint<T: ktir_superdsc::collective::Tp>(ops: &[EmittedOp<T>]) -> String {
    bundle_fingerprint_grouped(ops, FoldGrouping::Split)
}

/// As [`bundle_fingerprint`], keyed by the fold grouping as well — the two variants share their ops and
/// differ only in group boundaries.
pub fn bundle_fingerprint_grouped<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fold: FoldGrouping,
) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    // MEDIUM-GRAIN: fold the group size in, since flipping G repartitions the body into different
    // launch groups and therefore different dxp programs.
    group_size().hash(&mut h);
    // ⛔ AND THE ACTUAL PARTITION, NOT JUST G. A `GroupKind` change (e.g. distinct-slot cachewr
    // Slot→SlotSolo) repartitions the body into a DIFFERENT set of groups even when every per-op json
    // and G are unchanged, so two bundles that launch differently would otherwise share a fingerprint —
    // and one would silently answer for the other.
    {
        let (kinds, _owner) = trip_kinds_for(ops, fold);
        for r in group_ranges(&kinds, group_size()) {
            (r.start, r.end).hash(&mut h);
        }
    }
    // ⭐ THE FINGERPRINT IS OVER WHAT GETS BAKED, AND WHAT GETS BAKED IS THE KTIR. Hashing the
    // per-trip SuperDSC descriptors said nothing about a program whose ops, tiling or grid changed
    // while its descriptors happened to agree. `Operation` hashes structurally — kind, operands,
    // attributes, result type, nested regions — so any edit to the emitted program is an edit to
    // the fingerprint, and a bundle can never silently answer for a different one.
    //
    // ⛔ AND THE DESCRIPTOR. The same KTIR lowers to different descriptors under a different layout
    // or scratchpad plan (`emit::lx_plan`): granite-3.1-2b's decode walk kept its fingerprint when its
    // trip went to one kv head a core in LX. The fingerprint is the bake's dedup key, so a bundle
    // whose descriptors changed must not answer to the old one's name.
    for e in ops {
        e.op_name.hash(&mut h);
        e.time.hash(&mut h);
        if let Some(k) = e.ktir.as_ref() {
            k.func.hash(&mut h);
            k.bindings.hash(&mut h);
        }
        // The descriptor as the typed value it is: every program is a fact of its types, so the
        // walk over them is the descriptor (no serialization between).
        e.op.hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

/// Build-time aliasing check for a TIME-TILED op (#50 verification, GUARD #14):
/// expand the op's concrete trips and assert that no two trips write the SAME
/// HBM byte address for the SAME OUTPUT tensor (ldsIdx). Returns `true` if any
/// alias is found (→ a build `Err` in [`write_bundle_cached`]). A time=1 op never
/// aliases (one trip). Only OUTPUT/non-input HBM allocate nodes are checked —
/// inputs/LX legitimately repeat addresses (they are read, never written).
fn tiled_trips_alias<T: ktir_superdsc::collective::Tp>(e: &EmittedOp<T>) -> bool {
    if e.time <= 1 {
        return false;
    }
    // The write tensors are the bindings with `!is_input`, never `dsType_ == "OUTPUT"`: the
    // pointwise family labels every operand OUTPUT, so a broadcast read operand (address-stable
    // across trips by design) would count as a per-trip write. A missing binding stays in the write
    // set.
    //
    // A K-SPLIT (reduction/`in`-dim) matmul legitimately has MULTIPLE cores accumulate a partial
    // product into the SAME shared output address WITHIN one trip (dxp PSUM-accumulates them) —
    // the exact case the #50 disjoint-output guard already relaxes elsewhere (`reduction_split` at
    // line ~4082: `op.iter.split_of("in") > 1 && !v.layout.contains(&"in")`). Comparing addresses
    // GLOBALLY across every trip (the old `seen` set spanning all trips) flagged those intra-trip,
    // same-address accumulation writes as if they were a cross-TRIP collision — a false positive:
    // matmul_o325-class ops (m=31, K-split, time=2) legitimately repeat an address several times
    // within trip 0 (one per K-split core) and AGAIN within trip 1 (bumped by exactly one trip's
    // stride) — never actually reusing a byte a DIFFERENT trip already wrote. The real invariant is
    // per-trip: dedupe addresses WITHIN each trip first (collapsing the expected K-split repeats),
    // THEN check that address does not ALSO appear in a DIFFERENT trip's deduped set — that is the
    // only condition GUARD #14 is meant to catch (trip N re-writing a byte trip M already wrote).
    let trips = concrete_trips(e);
    let mut seen_by_trip: Vec<std::collections::BTreeSet<(u32, u64)>> =
        Vec::with_capacity(trips.len());
    for trip in &trips {
        let mut this_trip: std::collections::BTreeSet<(u32, u64)> =
            std::collections::BTreeSet::new();
        for node in trip.placed() {
            if node.component_ != Component::Hbm
                || e.arg_bindings
                    .get(node.ldsIdx_ as usize)
                    .is_some_and(|b| b.is_input)
            {
                continue;
            }
            for a in node.per_core(trip.work) {
                this_trip.insert((node.ldsIdx_, a));
            }
        }
        seen_by_trip.push(this_trip);
    }
    for i in 0..seen_by_trip.len() {
        for j in (i + 1)..seen_by_trip.len() {
            if !seen_by_trip[i].is_disjoint(&seen_by_trip[j]) {
                return true; // trip j re-writes a byte trip i already wrote.
            }
        }
    }
    false
}

// ───────────────────────────────────────────────────────────────────────────
// The SubtileIR walk — the integration that turns the model's fused tape into a
// SuperDSC bundle. Peer of the sengraph lowering off the SAME `SubtileIR`, but
// tile→tile (SubtileIR is ALREADY tile-level) into the work-divided IR. Driven
// from `scr chat` via the AoT bake — never a hand CLI.
// ───────────────────────────────────────────────────────────────────────────

// `SuperDscError` now lives in the shared leaf module [`ktir_superdsc::superdsc_error`]
// so the typed core (`superdsc_opspec::WorkPlan::time_tile_for_lx`) and this wire
// module raise the SAME build-time error without a module cycle. Re-exported here
// so every existing `superdsc::SuperDscError` path keeps resolving.
pub use ktir_superdsc::superdsc_error::SuperDscError;

// ⛔ `ds_name` IS GONE, AND ITS ABSENCE IS THE ONE-PATH INVARIANT MADE VISIBLE. It was the stable
// per-tensor SuperDSC dataspace name taken from a `TensorRegion` (`t{id}`, collapsing the region), and
// the only thing that ever needed it was a body naming a SubtileIR region as a device operand — i.e.
// a node lowered straight to a descriptor. Every operand name now comes from
// `crate::wiring::act_name(tid)` off `KtirNode::args`, which is the same spelling; nothing in the
// producer names a device operand at all. If this function comes back, a side path came back with it.

/// ONE ATTENTION CLASS'S ROLLED BODY — its ops, its layer count, and its share of the
/// per-layer tid map.
///
/// A class-split roll (`reroll_layer_classes`) emits one of these per distinct layer shape; a
/// single-class roll (every model but the hybrid-attention ones) emits exactly one, which is the
/// case `RolledSuperDsc` was before classes existed. MEASURED on this ladder: the 26b MoE under
/// the WELDED single-body roll (the re-host's stopgap, since reverted) ran the whole model as 5
/// iterations of the 6-layer cell with the launch shifts derived from ONE class's placements —
/// 25 of 30 layers addressed through the wrong class's KV stride, faulting the card at the first
/// decode step. The class split is not an optimization; it is the only shape whose launch table
/// can address a hybrid model.
#[derive(Clone)]
pub struct RolledBody<T: ktir_superdsc::collective::Tp> {
    /// ONE layer's ops, baked at the class's layer-0 offsets.
    pub ops: Vec<EmittedOp<T>>,
    /// How many layers of THIS class the body serves.
    pub iters: u32,
    /// The ABSOLUTE layer ids this body serves, in class order — `[ids[iter]]` is the true
    /// layer run by iteration `iter`. Derived from the body's own `per_layer_out` rope table
    /// (`layer_index()`), so the true order cannot drift from what the tape says.
    pub layer_ids: Vec<u32>,
    /// This body's residual-stream INPUT/OUTPUT tids (first/last body node) — see
    /// [`RolledSuperDsc`] for the threading.
    pub hidden_in_tid: u32,
    pub hidden_out_tid: u32,
}

impl<T: ktir_superdsc::collective::Tp> RolledBody<T> {
    /// The absolute layer run at class-relative `iter`, or `None` past the end. Used by
    /// the executor's launch sequence derivation; `unroll_layers` reads `layer_ids` directly.
    pub fn layer_at(&self, iter: u32) -> Option<u32> {
        self.layer_ids.get(iter as usize).copied()
    }
}

/// One RE-ROLLED SuperDSC decode — the layer loop stays ROLLED (not 30× unrolled).
/// `prefix` = pre-loop ops (embed), `bodies[c]` = ONE layer's ops of attention class
/// `c` (the executor runs each for that class's layers, in [`Self::launches`] order),
/// `suffix` = post-loop ops (final norm + lm_head). `per_layer[t0]` = `[t0, t1, …]` —
/// the layer-v tensor id for each tensor a body references by its class's layer-0 id
/// `t0` (the node outputs + per-layer weights/KV). dxp then compiles SMALL bundles
/// (seconds) instead of one 2047-op unrolled monster (40 min). `layout` places EVERY
/// layer's tensors (the full resident set), so each `per_layer[t][v]` has a real
/// address.
///
/// ⭐ THE RESIDUAL THREADS IN-PLACE across EVERY body: the layout aliases each body's
/// `hidden_out_tid` and the next body's `hidden_in_tid` onto the prefix's hidden buffer,
/// so the host neither copies nor addresses them (see the pre-pass in
/// `lower_subtile_tape_to_ktir`).
#[derive(Clone)]
pub struct RolledSuperDsc<T: ktir_superdsc::collective::Tp> {
    pub prefix: Vec<EmittedOp<T>>,
    /// ONE entry per attention class, in the order [`bundle::RerollMeta::bodies`] bakes.
    pub bodies: Vec<RolledBody<T>>,
    pub suffix: Vec<EmittedOp<T>>,
    pub layout: BundleLayout,
    /// Per-layer tid map, keyed by each class's representative (layer-0-of-class) tid.
    /// A table's length is ITS class's `iters` — two classes of different layer counts
    /// carry different-length tables under the same map.
    pub per_layer: std::collections::BTreeMap<u32, Vec<u32>>,
    /// ⭐ THE PER-CLASS EXTERNAL TABLES THE LAYOUT WAS PLACED BY — [`per_layer_external_tids`]' one
    /// map per attention class, the shape [`place_kv_pools`] reads, so a pool re-placed at the
    /// bake's pages ([`place_kv_pools_at`]) is banked as the layout first banked it.
    pub per_layer_ext: Vec<std::collections::BTreeMap<u32, Vec<u32>>>,
    /// ⭐ THE SESSION'S POOLS AS THE TAPE STATES THEM ([`kv_pools`]) — what its residency charges a
    /// page by and the bake's pool re-places ([`place_kv_pools_at`]).
    pub kv_pools: Vec<crate::wiring::KvPool>,
    /// ⭐ THE LAYER SEQUENCE, IN TRUE ORDER — one entry per layer of the whole model,
    /// naming its body (index into `bodies`) and its class-relative iteration. The
    /// executor runs exactly this; a single-class roll degenerates to
    /// `[(0, 0), (0, 1), …]`, which is the sequence the old `for v in 0..iters` ran.
    pub launches: Vec<(u8, u32)>,
    /// Per-launch weight-segment `(bank, offset)` — `launches`' addressing half, proven
    /// against the placements at cargo-build (see [`bundle::LayerLaunch`]).
    pub launch_w: Vec<(u8, u64)>,
    /// Per-launch KV region — the layout's own bank for the launch's block
    /// ([`BundleLayout::kv_block_banks`]).
    pub launch_kv: Vec<KvBank>,
    /// The weight bank the PREFIX's weight operands live in, and the SUFFIX's — proven to be a single
    /// bank each (a launch has ONE base per segment). 0 when the group reads no weights.
    pub prefix_weight_bank: u32,
    pub suffix_weight_bank: u32,
    /// Bytes between two REQUESTS' KV within one page+layer — 0 (no request dimension in
    /// a page any more; kept for the wire shape `RerollMeta` does not carry).
    pub kv_request_stride: u64,
    /// The suffix's residual INPUT tensor id (the first suffix node's input[0], e.g.
    /// the last layer's post-attn residual t780). The rerolled body writes its output
    /// to its own `hidden_out_tid` (the representative-iteration tid), which differs from
    /// `suffix_in_tid`, so the placement aliases them — the body→suffix seam threads
    /// in place like the per-iter residual. `u32::MAX` if there is no suffix.
    pub suffix_in_tid: u32,
    /// How the program's launches end, minted where the walk numbers its collectives.
    pub ends: LaunchEnds,
}

/// ⭐ HOW A PROGRAM'S LAUNCHES END. A program whose rows are requests picks at every launch; a prompt
/// chunk's program has launches that do not finish their prompt, and the cut law
/// ([`ktir_superdsc::collective::StoppedEnd::of`]) over its own collective counts says how those
/// end. The wiring carries it on its phase (`ForwardPhase::Prefill`), and the worker launches such
/// a chunk by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchEnds {
    /// Every launch picks: its rows are requests (a decode step, a decode batch).
    Pick,
    /// A prompt chunk's: a launch that does not finish its prompt ends as the law minted.
    Chunk(ktir_superdsc::collective::StoppedEnd),
}

impl<T: ktir_superdsc::collective::Tp> RolledSuperDsc<T> {
    /// The total layer count — the sum over classes.
    pub fn iters(&self) -> u32 {
        self.bodies.iter().map(|b| b.iters).sum()
    }
}

/// ⭐⭐⭐ THE LAYER LOOP, UNROLLED INTO TENSOR IDS — the KTIR form of the executor's per-iteration
/// address bind.
///
/// ⛔ `RerollMeta`'S LAUNCH OFFSETS HAVE NO KTIR COUNTERPART. They are byte shifts into the
/// resident weight and KV SEGMENTS: at layer `v` the card's executor binds
/// `seg_base + launch.w_off` so one baked body addresses every layer. A KTIR launch binds no
/// segment base — it binds a TENSOR, and the emulator threads one buffer per tensor id — so there
/// is no offset to advance.
///
/// ⭐ BUT THE FACT ITSELF SURVIVES, BECAUSE IT WAS NEVER REALLY AN OFFSET. `per_layer[t0][v]` is
/// "the layer-`v` tensor that the body names by its class's layer-0 `t0`", and the offset is only
/// how the card reaches it. So the loop unrolls by REBINDING: launch `(c, j)` runs class `c`'s
/// programs against `per_layer[t][j]`. The layout already places every layer's tensors (see
/// [`RolledSuperDsc`]), so each rebound id has a real address.
///
/// ⭐ AND IT COSTS ALMOST NOTHING TO EMIT. A KTIR function is tensor-id-AGNOSTIC — its parameters
/// are `Ssa` indices and the tensor a parameter points at lives in `LaunchProgram::args` — so
/// `iters` copies of a body are `iters` copies of the ARGS over ONE shared program. That is why
/// unrolling here does not reintroduce the unrolled-bundle compile blowup the reroll was built to
/// avoid: the programs are interned once (`ktir_tokens::ProgramInterner`).
pub fn unroll_layers<T: ktir_superdsc::collective::Tp>(
    rolled: &RolledSuperDsc<T>,
) -> Vec<EmittedOp<T>> {
    let mut ops = rolled.prefix.clone();
    // ⭐⭐ THE LOOP-CARRIED RESIDUAL IS **NOT** IN `per_layer`, AND IT IS NOT AN OVERSIGHT.
    // [`RolledBody::hidden_in_tid`] documents the card's arrangement: the layout aliases every
    // body's hidden-out onto one resident buffer, so the residual threads in place. Aliasing is
    // addressing, so it has no KTIR counterpart — and its absence is not benign. Without the
    // rebinding below, every unrolled layer reads the SAME hidden-in (the prefix's output) and
    // only the last layer's write is ever read: the layers do not chain, and the model returns
    // one layer applied to the embedding.
    //
    // The KTIR form is a BINDING: launch `(c, j)` reads the PREVIOUS launch's hidden-out (as a
    // tensor id, `per_layer[body_c.hidden_out_tid][j]` — the same value the card's alias writes
    // in place), launch 0 reads the prefix's own output, and the suffix reads the last launch's.
    let hidden_of = |body: usize, iter: usize| -> Option<u32> {
        rolled
            .bodies
            .get(body)
            .and_then(|b| rolled.per_layer.get(&b.hidden_out_tid))
            .and_then(|ids| ids.get(iter))
            .copied()
    };
    for (li, &(body, iter)) in rolled.launches.iter().enumerate() {
        let (body, iter) = (body as usize, iter as usize);
        let prev_hidden = if li == 0 {
            None
        } else {
            let &(pb, pi) = &rolled.launches[li - 1];
            hidden_of(pb as usize, pi as usize)
        };
        let hidden_in = rolled.bodies[body].hidden_in_tid;
        for op in &rolled.bodies[body].ops {
            let mut op = op.clone();
            if let Some(k) = op.ktir.as_mut() {
                for b in k.bindings.iter_mut() {
                    if b.get() == hidden_in {
                        // Launch 0's hidden-in is the prefix's own output; every later one is the
                        // previous launch's hidden-out.
                        if let Some(prev) = prev_hidden {
                            *b = ktir_superdsc::ktir_node::BufferId::new(prev);
                        }
                        continue;
                    }
                    // A tensor with no per-layer list is layer-INVARIANT (a shared constant, the
                    // mask, a source): the body names the one tensor there is, at every iteration.
                    if let Some(ids) = rolled.per_layer.get(&b.get())
                        && let Some(id) = ids.get(iter)
                    {
                        *b = ktir_superdsc::ktir_node::BufferId::new(*id);
                    }
                }
            }
            ops.push(op);
        }
    }
    let last_hidden = rolled
        .launches
        .last()
        .and_then(|&(b, i)| hidden_of(b as usize, i as usize));
    for op in &rolled.suffix {
        let mut op = op.clone();
        if let Some(k) = op.ktir.as_mut()
            && let Some(last) = last_hidden
        {
            for b in k.bindings.iter_mut() {
                if b.get() == rolled.suffix_in_tid {
                    *b = ktir_superdsc::ktir_node::BufferId::new(last);
                }
            }
        }
        ops.push(op);
    }
    ops
}

/// The gate's truncation law: how deep a slice of the roll the numeric gate
/// runs, and the one edge the slice retargets. `layers` = (kept, total) — the
/// PASS line names it. `suffix_rebind` = (the IR tid the full-depth suffix
/// reads as its residual input, the truncated graph's last kept hidden tid) —
/// the golden's IR clone rewires exactly this pair, mirroring the rebind
/// `unroll_layers` applied to the twin's own suffix bindings.
#[derive(Clone, Copy, Debug)]
pub struct GateTrunc {
    pub layers: (u32, u32),
    pub suffix_rebind: (u32, u32),
}

/// ⭐ THE CLASS-COVERING DEPTH — the smallest prefix of the launch sequence
/// that sees every body class AND every class transition the full sequence
/// contains, floored at 2 so a single-class roll still exercises the
/// body→body residual rebind seam, and capped at the sequence itself: a
/// transition the prefix cannot cover (measured: the parity-tiny's six
/// launches s,s,s,s,s,g never see g→s) runs at FULL depth — the identity
/// rebind, and a built-in equivalence test for the truncation machinery.
///
/// The residual seam is why transitions count at all: launch `li`'s
/// hidden-in binds launch `li-1`'s hidden-out (`unroll_layers`), and the
/// suffix binds the last kept launch's — a slice that never crosses a class
/// boundary would leave that rebinding law untested for every shape the
/// model actually runs. MEASURED anchors: gemma-4-12b (s×5,g repeating)
/// covers at 7/48; a single-class granite at 2/40; the parity-tiny at 6/6.
pub fn class_covering_depth(launches: &[(u8, u32)]) -> usize {
    let total = launches.len();
    if total <= 2 {
        return total;
    }
    let mut classes = std::collections::HashSet::new();
    let mut transitions = std::collections::HashSet::new();
    for (i, &(b, _)) in launches.iter().enumerate() {
        classes.insert(b);
        if i + 1 < launches.len() {
            transitions.insert((b, launches[i + 1].0));
        }
    }
    let mut seen_classes = std::collections::HashSet::new();
    let mut seen_transitions = std::collections::HashSet::new();
    for (i, &(b, _)) in launches.iter().enumerate() {
        seen_classes.insert(b);
        if i > 0 {
            seen_transitions.insert((launches[i - 1].0, b));
        }
        if seen_classes.len() == classes.len() && seen_transitions.len() == transitions.len() {
            return (i + 1).max(2).min(total);
        }
    }
    total
}

/// The class-covering twin's launch groups, and where its truncation stops ([`covering_twin_groups`]).
pub type CoveringTwin<T> = (Vec<bundle::LaunchGroup<'static, T>>, GateTrunc);

/// ⭐ THE CLASS-COVERING TWIN — the shipped bundle's per-op groups sliced to
/// the covering depth: the SAME roll, the SAME unroll law, the SAME grouping
/// (`FoldGrouping::Split`, the spelling every bake in `codegen.rs` uses), with
/// only the launch sequence truncated. The suffix rebind falls out of
/// `unroll_layers`' own loop — the twin's last kept launch IS its `last()` —
/// so the slice cannot drift from how the shipped bundle was constructed.
/// `None` when the roll is already covering at full depth: the caller runs
/// the shipped groups with no truncation (the identity rebind).
///
/// The twin is cheap by construction: the programs are interned
/// (`ktir_tokens::ProgramInterner`), so re-unrolling K launches is K copies
/// of the ARGS over one shared program per op — the same cost shape the bake
/// itself pays, at K/total of the depth.
///
/// `lx_pin_window_bytes` is the shipped bundle's own window (read from its
/// emitted layout, [`emitted_lx_pin_window_bytes`]) — the twin runs the SAME
/// bundle's first K launches under the SAME budget the bake proved, stamped
/// onto every program it mints.
pub fn covering_twin_groups<T: ktir_superdsc::collective::Tp>(
    rolled: &RolledSuperDsc<T>,
    lx_pin_window_bytes: Option<u64>,
) -> Result<Option<CoveringTwin<T>>, SuperDscError> {
    let total = rolled.launches.len();
    let k = class_covering_depth(&rolled.launches);
    if k >= total {
        return Ok(None);
    }
    // The rebind pair, in the FULL IR's own tid domain — the domain the
    // golden's IR clone rewires. The full-depth suffix reads the LAST
    // launch's hidden-out (`unroll_layers`' own suffix rewrite, a per-layer
    // tid — not the rolled domain's abstract `suffix_in_tid`); the twin's
    // suffix reads the k-1'th launch's. Every launch's hidden-out shares
    // one shape, so the clone swaps the tid and carries the region.
    let hidden_of = |li: usize| -> Option<u32> {
        let &(body, iter) = rolled.launches.get(li)?;
        rolled
            .bodies
            .get(body as usize)
            .and_then(|b| rolled.per_layer.get(&b.hidden_out_tid))
            .and_then(|ids| ids.get(iter as usize))
            .copied()
    };
    let trunc = GateTrunc {
        layers: (k as u32, total as u32),
        suffix_rebind: (
            hidden_of(total - 1).unwrap_or(rolled.suffix_in_tid),
            hidden_of(k - 1).unwrap_or(rolled.suffix_in_tid),
        ),
    };
    let mut twin = rolled.clone();
    // The layout, per-layer map and body tables stay FULL — the kept
    // launches' lookups hit their real entries, and nothing in the twin
    // reads a launch past the cut. Only the sequence truncates.
    twin.launches.truncate(k);
    twin.launch_w.truncate(k);
    twin.launch_kv.truncate(k);
    let ops = unroll_layers(&twin);
    let groups = ktir_groups(&ops, FoldGrouping::Split, lx_pin_window_bytes)?;
    Ok(Some((groups, trunc)))
}

/// ⭐⭐⭐ THIS BUNDLE'S LAUNCH GROUPS: ITS PROGRAMS, IN LAUNCH ORDER.
///
/// One node is one program and one program is one launch. Nothing here partitions by trip kind or
/// carries a shift, and that is not a simplification — it is what is left once the parts with no
/// counterpart are removed.
///
/// ⛔ `KvShifts` HAS NO KTIR COUNTERPART. Every field of it is baked KV addressing or a fold:
/// `slot_stride_bytes` and `slab_stride_bytes` are seg2 shifts, `page_slots` the paged write
/// modulus, `request` the batched request axis, and `page_fold` / `batched_requests` / `fold_rows`
/// describe the fold pass (`bundle/src/lib.rs:384-403`). The KTIR path threads KV through the
/// graph's OWN tensors — the prefix cache is a source and the new K/V a result — so there is no
/// device-side slot to shift to.
///
/// ⛔ AND NEITHER DOES THE TRIP PARTITION. `GroupKind::HostKv` exists so the shim can host-scatter
/// and then skip the on-card copies it replaced; `GroupKind::Slot` fuses cache writes sharing one
/// baked slot. Both describe the shim's fold machinery, not the program.
/// `lx_pin_window_bytes` is the bundle's own LX pin window (its layout's `lx_window_fits`
/// budget) stamped onto every program minted here — the number the resident fused path
/// charges per segment (auditor ruling 2026-10-27). `None` when no placement layout was
/// computed for this emission: the program then carries no window, and the resident
/// fused path REFUSES it at load rather than passing the LX guard on a silent zero.
pub fn ktir_groups<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    _fold: FoldGrouping,
    lx_pin_window_bytes: Option<u64>,
) -> Result<Vec<bundle::LaunchGroup<'static, T>>, SuperDscError> {
    let mut out: Vec<bundle::LaunchGroup<'static, T>> = Vec::with_capacity(ops.len());
    for e in ops {
        let k = e.ktir.as_ref().ok_or_else(|| {
            SuperDscError(format!(
                "{}: no KTIR program — the node lowering declined this op, and a bundle short a \
                 program computes something else",
                e.op_name
            ))
        })?;
        // ⭐ THE BINDING IS A ZIP, NOT A LOOKUP. `KtirNode::bindings` is the buffer each parameter
        // addresses, in parameter order, recorded by the construction that minted the parameter — so
        // pairing it with the func's own argument list is the whole binding. On THIS side of the door
        // a buffer number is a SubtileIR tensor index, which is exactly what `PlaceId::Act` names.
        if k.func.arguments.len() != k.bindings.len() {
            return Err(SuperDscError(format!(
                "{}: {} parameters against {} bound buffers — a launch binds one address per \
                 parameter, so the two must be the same length and in the same order",
                e.op_name,
                k.func.arguments.len(),
                k.bindings.len()
            )));
        }
        let args: Vec<(ktir_core::ir::Ssa, bundle::PlaceId)> = k
            .func
            .arguments
            .iter()
            .zip(k.bindings.iter())
            .map(|((ssa, _), b)| (*ssa, bundle::PlaceId::Act(b.get())))
            .collect();
        let program = bundle::LaunchProgram {
            func: k.func,
            program: k.program,
            args: std::borrow::Cow::Owned(args),
            lx_pin_window_bytes,
        };
        // ⭐ ONE GROUP PER OP — EXCEPT A COLLECTIVE'S CONSUME, whose ops are ONE group: the CB
        // pipeline puts the send and the wait in front of a consume group, so a consume split
        // over two groups would send twice and wait for a second send that never comes (the
        // descriptor path's `GroupKind::TpConsume` fuses them the same way).
        if let Some(last) = out.last_mut()
            && e.tp_consume.is_some()
            && last.kv.tp == e.tp_consume
        {
            last.programs.to_mut().push(program);
            continue;
        }
        out.push(bundle::LaunchGroup {
            kv: bundle::KvShifts {
                tp: e.tp_consume,
                ..bundle::KvShifts::default()
            },
            programs: std::borrow::Cow::Owned(vec![program]),
            init_binary: bundle::BakedImage::Raw(std::borrow::Cow::Borrowed(&[])),
            job_bin_ptr: 0,
            correction: std::borrow::Cow::Borrowed(&[]),
        });
    }
    Ok(out)
}

/// Where a bake writes each bundle's dxp input, when the build asks it to — the directory the BUILD
/// passes in (the build script's own `OUT_DIR`, the one place that knows it: `compile_carrier`'s
/// caller), never a path this crate reads from the environment. `None`: write nothing (every caller
/// outside a build script, and every build without the `superdsc-dump` feature).
#[derive(Clone, Copy, Debug)]
pub struct DumpRoot<'a>(Option<&'a std::path::Path>);

impl<'a> DumpRoot<'a> {
    /// No dump.
    pub const NONE: DumpRoot<'static> = DumpRoot(None);

    /// Dump under `<dir>/superdsc-dump/<fp>/` — `dir` is the build's own output directory.
    pub fn under(dir: &'a std::path::Path) -> Self {
        DumpRoot(Some(dir))
    }

    fn bundle_dir(self, fp: &str) -> Option<std::path::PathBuf> {
        self.0.map(|d| d.join("superdsc-dump").join(fp))
    }
}

/// The card's counterpart to [`ktir_groups`] (`-Fspyre-lower`, and so `-Fspyre-hw`): the SAME per-op
/// KTIR, lowered to real SuperDSC descriptors and handed to the bake queue — which a `spyre-lower`
/// build without `spyre-hw` does not have, so every group is lowered, guarded and rendered and none
/// is compiled.
///
/// ⛔⛔⛔ THIS RENDERS NOTHING AND WRITES NOTHING OF ITS OWN. `lower_ktir_to_superdsc::lower` returns
/// [`EmittedOp`]s carrying in-memory [`SdscOp`]s — built by `pw1`/`pw2`/`assemble_matmul`, the SAME
/// builders the SubtileIR path uses — and everything after that is main's mechanism, unchanged:
/// [`render_dxp_input`] renders, [`launch_index`] partitions, and the `superdsc_bake` queue stages,
/// seals and compiles. The chain is `SubtileIR (memory) → KTIR (memory) → SuperDSC (memory) → this
/// bake → inventory::submit → this launch`.
///
/// ⛔ AND THAT IS A CORRECTION. This function used to call a SECOND emitter — a vendored port of the
/// sibling repo's `triton-superdsc-lower`, with its own `Dsc` model, its own JSON writer, its own
/// `bundle.mlir` writer — and `std::fs::write` the bytes itself. Two emitters for one format meant
/// every layout decision was made twice and the copy got them wrong (a 64-element stick declared on
/// an axis of extent 1, which dxp refuses from inside its scheduler). The copy is deleted; the law
/// lives once, where it is proven on the card.
///
/// Returns the identity each group's compiled artifact will be found under — nothing here reads a
/// compiled result back; that happens once for the whole emit, in [`EmittedBundle::into_code`], after
/// `superdsc_bake::finish_global()` has drained the queue.
fn ktir_groups_via_superdsc<T: ktir_superdsc::collective::Tp>(
    ops: &[EmittedOp<T>],
    fp: &str,
    fold: FoldGrouping,
    layout: Option<&BundleLayout>,
    dump: DumpRoot<'_>,
) -> Result<Vec<(bundle::KvShifts<T>, crate::superdsc_bake::TapeGroupIx)>, SuperDscError> {
    // KTIR → SuperDSC, in memory. One symbol counter for the WHOLE bundle, exactly as the SubtileIR
    // walk threads it: a per-op restart would alias addresses across ops in one bundle.
    let mut sym_id_base: i64 = 0;
    let mut sdsc_ops: Vec<EmittedOp<T>> = Vec::new();
    // fp8 activation-quantize dedup, per BUNDLE — threaded the way main's tape walk threaded it:
    // q/k/v share one rms output and gate/up another, so each distinct activation is quantized ONCE
    // and the later matmuls emit only `matmulfp8` + dequant.
    let mut fp8_quantized = ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default();
    // (program name, descriptors) — written into the dump's `bundle_id.json`, since the eprintln below
    // is invisible on a successful build.
    // Each program and its descriptors' place in `sdsc_ops` — recorded by the push that places
    // them, so a reader takes a program's ops as its own range, never by re-cutting the list.
    let mut per_prog: Vec<(String, std::ops::Range<usize>)> = Vec::new();
    let _pc_mint = crate::pc::Pc::start("mint");
    for e in ops {
        // ⛔ ONE PATH, AND IT IS CHECKED HERE. An op arriving with a descriptor ALREADY BUILT means
        // some producer arm lowered a `SubtileNode` straight to SuperDSC, which is the `*_sdsc`
        // side-path class. There used to be a pass-through here for exactly one such arm
        // (`lower_sumreduce_node`); that arm is deleted, so the pass-through is a refusal now — the
        // only way to SuperDSC is through a KTIR program.
        if e.op.is_some() {
            return Err(SuperDscError(format!(
                "{}: arrived carrying a SuperDSC descriptor built by the PRODUCER. The only path to \
                 SuperDSC is `SubtileIR → KTIR → SuperDSC`; a node lowered straight to a descriptor \
                 is a second path to the same format. Build its KTIR in \
                 `lower_subtile_tape_to_ktir` and port main's body in `lower_ktir_to_superdsc`.",
                e.op_name
            )));
        }
        if e.ktir.is_none() {
            return Err(SuperDscError(format!(
                "{}: no KTIR program — the node lowering declined this op, and a bundle short a \
                 program computes something else",
                e.op_name
            )));
        }
        let _pc_cls = crate::pc::Pc::start(crate::pc::mint_class(&e.op_name));
        // ⭐ `lower_op`: a collective's consume carries its `tp_consume` onto every op it lowers to.
        let lowered =
            crate::ktir_superdsc_door::lower_op(e, &mut sym_id_base, layout, &mut fp8_quantized)
                .map_err(|err| {
                    SuperDscError(format!("{}: KTIR -> SuperDSC: {}", e.op_name, err.message))
                })?;
        // A walk's trips, as many as one launch group holds, in each launch (as dxp unrolls
        // torch-spyre's walk into its one).
        let lowered =
            ktir_superdsc::emit::loop_fold::unroll_walk(lowered, GroupSize::PRODUCTION.trips());
        drop(_pc_cls);
        crate::pc::count(crate::pc::mint_class(&e.op_name), lowered.len() as u64);
        // ⭐ PER-PROGRAM ATTRIBUTION, because a TRIP IS NOT A DESCRIPTOR. `render_dxp_input`
        // pre-unrolls each op into `concrete_trips(e)` — `EmittedOp::time` trips, set by
        // `WorkPlan::time_tile_for_lx` when a per-core tile does not fit the scratchpad. So a bundle's
        // trip total is `sum(descriptors × time)`, and a handful of descriptors with a large `time` is
        // indistinguishable from many descriptors in the `GROUPS` line alone. Printed per program so
        // the two causes can be told apart — a body of 17 nodes reporting 8748 trips is one or the
        // other, and only this says which.
        let trips: u32 = lowered.iter().map(|o| o.time.max(1)).sum();
        if lowered.len() as u32 != trips {
            eprintln!(
                "  [ktir->sdsc] {}: {} descriptor(s), {trips} trip(s) — TIME-TILED",
                e.op_name,
                lowered.len(),
            );
        } else {
            eprintln!(
                "  [ktir->sdsc] {}: {} descriptor(s)",
                e.op_name,
                lowered.len()
            );
        }
        let at = sdsc_ops.len();
        sdsc_ops.extend(lowered);
        per_prog.push((e.op_name.clone(), at..sdsc_ops.len()));
    }

    // ⛔⛔⛔ A WALK'S BODY READS THE SHIFTED SEGMENT ONLY THROUGH THE STEP'S SOURCES. The relaunch moves
    // the ACTIVATION segment one step per trip (`fold_plan::seg_deltas`' walk arm), so every tensor the
    // body addresses there is read `trip · step` past its placement: right for the page table and the
    // mask stack, whose pitch IS the step, and a wrong address for anything else — a registry
    // constant, a staged input. The walk's lowering fills its constants before the body for exactly
    // this reason; this is the bake's proof that nothing else slipped in.
    if let Some(l) = layout {
        let act = SegRole::Activation.segment();
        for e in sdsc_ops.iter().filter(|e| e.walk.is_some()) {
            for b in &e.arg_bindings {
                let Some(ktir_superdsc::place::PlaceId::Act(tid)) = l.id_of(&b.buffer) else {
                    continue;
                };
                let in_act = l.placements.get(&tid).is_some_and(|p| p.segment == act);
                // The sources a trip walks: a class's page table and mask stack (one per window on
                // a packed rung) or a decode batch's chunk tables
                // (`PagedStepTids::walked_sources`), the class decoded from the tid.
                if in_act && !scratchy_triton_splice::PagedStepTids::is_walked_source(tid) {
                    return Err(SuperDscError(format!(
                        "[spyre-superdsc] walk body op '{}' reads t{tid} from the activation \
                         segment, which its relaunch shifts one step per trip — only the step's \
                         page ids and masks (a sequence's page table and mask stack, a decode \
                         batch's chunk page ids and chunk masks) move with the trip",
                        e.op_name
                    )));
                }
            }
        }
    }

    // ⛔⛔⛔ main's POST-LOWERING ALIASING GUARD, AT THE GRAIN WHERE THE DESCRIPTORS NOW EXIST.
    //
    // It is `lower_graph_to_superdsc`/`emit_bundle_inner`'s own text, and it (with three dxp-shape
    // guards since made unwritable by the wire types) went SILENT
    // when the lowering moved here: they read `EmittedOp::op` and `EmittedOp::time`, which main's walk
    // had already filled by the time they ran. On this path the ops reaching `emit_bundle_inner` carry
    // a KTIR program and NOTHING ELSE — `EmittedOp::bare` sets `op: None` and `time: 1` — so the
    // aliasing check's `e.time > 1` was false for every op in every bundle, and the three dxp guards
    // had no `dscs_` to walk at all. A guard that cannot fire is not a guard; `sdsc_ops` below is the
    // list main's guards were written against.
    {
        let _pc = crate::pc::Pc::start("guards");
        if let Some(e) = sdsc_ops.iter().find(|e| e.time > 1 && tiled_trips_alias(e)) {
            return Err(SuperDscError(format!(
                "[spyre-superdsc] time-tiled op '{}' (time={}) emits ALIASING per-trip OUTPUT addresses \
             — two trips would write the same HBM byte (silently-wrong). The #50 per-core stride must \
             advance each trip past the previous; this is an internal stride/segment bug. Refusing to \
             bake.",
                e.op_name, e.time
            )));
        }
        // The three dxp-shape guards that followed (an empty `scheduleTree_`, an empty `coordInfo`,
        // and start-fold factors that disagree with `coreFoldProp_`/`coreletFoldProp_`) are now
        // unwritable: `wire::ScheduleTree` is built one node per operand of an op that always has an
        // output, `wire::Coordinates` only by `build_coordinates` over an operand, and both the nodes'
        // start folds and the op's fold props come from the tree's one fold set.
    } // pc:guards

    // ⭐ THE OP-LOCAL PIN LEDGER — written into the dump beside the descriptors for the #645
    //    same-class pair hunts. A report: the sharing it records is sound by construction
    //    (`emit::lx_op_local_pair`), see `lx_slot_ledger`.
    let lx_ledger = {
        let programs: Vec<(&str, &[EmittedOp<T>])> = per_prog
            .iter()
            .map(|(name, range)| (name.as_str(), &sdsc_ops[range.clone()]))
            .collect();
        lx_slot_ledger(&programs, layout)
    };

    // ── THE BAKE BUDGET, PER BUNDLE (`BakeBudget::bundle_verdict`) ─────────────────────────
    //    A bundle is the unit the emitter fans out, so its counts bound BOTH the wave's critical
    //    path and every serial path's per-bundle cost. Refused here, after the correctness guards
    //    but before the render: a bundle past the budget costs nothing to refuse, and a bundle
    //    that is also incorrect should name the correctness defect, not the size.
    {
        let trips: u64 = sdsc_ops.iter().map(|o| o.time.max(1) as u64).sum();
        crate::superdsc_bake::BakeBudget::bundle_verdict(fp, sdsc_ops.len(), trips)
            .map_err(SuperDscError)?;
    }

    // ⭐ ONE RENDER, TWO CONSUMERS: the bake queue and the artifact dump take this one pass over
    // the bundle's trips.
    let rendered = {
        let _pc = crate::pc::Pc::start("render");
        render_dxp_input(&sdsc_ops, fold)
    };

    // ── THE BAKE BUDGET, PER GROUP (`BakeBudget::group_verdict`) ── the bake-side
    //    oversized-dxp-group guard the leaf crate's `DxGroupCeiling` doc promises for THIS
    //    function. A group is what dxp compiles and its cost is superlinear in size (8,300
    //    descriptors ≈ 2.5 h, 4,183 ≈ 57 min), the emitter's window-chunk split already
    //    re-partitions over-ceiling gathered folds, and the granite-8b baseline's own largest
    //    group (4,204) sits AT the ceiling — so a group past it here is either a non-fold kind
    //    the split cannot touch or a split that stopped short, and the bake refuses instead of
    //    compiling for hours behind a build that looks hung. Counted in scratchy's programs, one
    //    `sdsc_{li}.json` per trip ([`GroupInput::programs`]).
    for g in &rendered {
        let descriptors = g.trips.len();
        crate::superdsc_bake::BakeBudget::group_verdict(fp, g.group, descriptors)
            .map_err(SuperDscError)?;
    }

    // ⭐ WHICH BUNDLE THE NEXT `GROUPS` LINE BELONGS TO. `launch_index` prints the group/trip totals
    // but takes no bundle identity, so six `GROUPS` lines in a build log are unattributable on their
    // own — and the question that matters is which of them main bakes too. Printed here, immediately
    // before that call, so the pairing is adjacent in the log rather than inferred from order.
    // ⛔ NO DESCRIPTOR-FOOTPRINT AUDIT HERE, AND THAT IS DELIBERATE. One lived here and refused
    // layouts `subtile→superdsc` BAKES AND RUNS: it flagged every `scalarmul` whose bound `[1,1]`
    // scale placement is 2 B while the descriptor reads a stick-collapsed 128 B, which is fine on the
    // card because `align128(off + 2)` pads the cursor to 128 B and the read lands on mapped padding.
    // Same class as our `StickExtent` guard being stronger than the vendor's own baking fixtures.
    // It also never caught the failure it was written for — it was SILENT while the card refused the
    // submission — so it bought a false negative and a false positive and no diagnosis. An addressing
    // invariant belongs in the TYPES that mint addresses, never in a check beside the emitter.
    // ⭐ THE BUNDLE AS dxp SEES IT, ON DISK — for DIFFING AGAINST A KNOWN-GOOD DUMP. `write_dxp_input`
    // exists for exactly this ("how a scheduler refusal gets diagnosed"), and the comparison it enables
    // is the only fence-free way to answer what differs between our prefill descriptors and main's,
    // which run on this same card. Byte-equality against a known-good dump is what localised a layout
    // defect in this repo before; reasoning about paged addressing is what has not.
    //
    // ⭐ AN OUTPUT A BUILD ASKS FOR BY NAME — `dump` ([`DumpRoot`]), passed in by the build: the
    // `superdsc-dump` feature makes the build script hand its own `OUT_DIR` here (never `/tmp`,
    // never an environment read). It is not a behaviour toggle: what the bake lowers and refuses is
    // the same with it on or off; it only decides whether the descriptors the bake already rendered
    // are also written where a person can diff them. A CI lowering check (`spyre-lower`) writes
    // nothing.
    // ⛔ `fold`, NOT A HARDCODED `Split`. This read `FoldGrouping::Split` unconditionally, so a FUSED
    // twin's dump directory was its split's partition under the twin's name — the one thing about a
    // twin that differs (where the group boundaries fall) was the one thing the dump could not show,
    // and a diff of the two dirs came back "identical" no matter what the bake actually did.
    if let Some(dump) = dump.bundle_dir(fp) {
        let _pc = crate::pc::Pc::start("dump");
        // dxp's input boundaries, rendered by dxp itself: what makes the dump the one build of the front
        // that links dxp (`superdsc-dump`).
        #[cfg(feature = "superdsc-dump")]
        {
            if let Err(e) = write_rendered_dxp_input(&dump, &rendered) {
                eprintln!(
                    "  [superdsc-dump] {fp}: could not write {}: {e}",
                    dump.display()
                );
            }
            // ⭐ AND WHAT HOLDS THE RUST FRONTEND AGAINST dxp's OWN, beside each group: scratchy's
            // programs as written (what dxp's own frontend takes, for a `--capture`), the corelet split's
            // result, and the steps ([`write_frontend_check`]).
            if let Err(e) = write_frontend_check(&dump, &group_trips(&sdsc_ops, fold)) {
                eprintln!(
                    "  [superdsc-dump] {fp}: could not write the frontend check under {}: {e}",
                    dump.display()
                );
            }
        }
        // ⛔ THE IDENTITY GOES IN THE DUMP, BECAUSE THE LOG DOES NOT SURVIVE. cargo swallows a build
        // script's stderr on SUCCESS, so every `BUNDLE`/`GROUPS` line this file prints is visible only when
        // the build FAILS — which means a green build produces 106 dump directories named by fingerprint
        // and nothing anywhere says which is the `mq=19, start=0` prefill the card refuses. Correlating a
        // dump against a log that was never printed is not a comparison; writing the identity beside the
        // descriptors is.
        //
        // `mq` is the discriminator that names the rung, and it is READ FROM THE PROGRAM: the attention
        // program's q view is built first and is `[mq, nqh·hd]`, so its row count is `mq` — the same fact
        // `recognize_attn` recovers, not a new one threaded in.
        let mut progs: Vec<(String, usize)> = Vec::new();
        for (name, range) in &per_prog {
            progs.push((name.clone(), range.len()));
        }
        let mq = ops
            .iter()
            .filter(|e| e.op_name.starts_with("attn"))
            .find_map(|e| {
                let k = e.ktir.as_ref()?;
                k.func
                    .operations
                    .iter()
                    .find(|o| o.op_type == OpKind::KtdpConstructMemoryView)
                    .and_then(|o| {
                        o.attributes
                            .iter()
                            .find(|(key, _)| *key == AttrKey::Shape)
                            .and_then(|(_, v)| match v {
                                Attr::IntList(l) if l.len() == 2 => l.first().copied(),
                                _ => None,
                            })
                    })
            })
            .unwrap_or(-1);
        // The segment budget's verdict rides the identity for the same reason `mq` does: on a green
        // build the bake's own SEGMENT BUDGET line is never printed, and a spilled tail is a load-time
        // and device-memory cost that nothing else at build time names.
        let weight_tail = match layout.map(|l| l.weight_tail).unwrap_or_default() {
            WeightTail::InPlace => "\"in_place\"".to_string(),
            WeightTail::Spilled { segment, bytes } => {
                format!("{{\"spilled\":{{\"segment\":{segment},\"bytes\":{bytes}}}}}")
            }
        };
        // ⭐ THE OP-LOCAL PIN LEDGER rides the identity for the same reason everything above does:
        // a green build prints nothing, and the #645 same-class pair hunts (which bundle holds two
        // independent same-class norms, and which programs touch them) have nowhere else to read
        // the walk's view from. One row per op-local pin — name, class bytes, slot address, and
        // the programs touching it with their direction — straight off the pin ledger's
        // ledger, so the dump cannot disagree with the guard that ran.
        let lx_pins = lx_ledger
            .iter()
            .map(|r| {
                format!(
                    "{{\"name\":\"{}\",\"class_bytes\":{},\"slot\":{},\"touched_by\":[{}]}}",
                    r.name,
                    r.class_bytes,
                    r.slot,
                    r.touched_by
                        .iter()
                        .map(|(p, i)| format!("{{\"program\":\"{p}\",\"input\":{i}}}"))
                        .collect::<Vec<_>>()
                        .join(","),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let id_json = format!(
            "{{\"fp\":\"{fp}\",\"mq\":{mq},\"weight_tail\":{weight_tail},\"programs\":{},\
             \"descriptors\":{},\"per_program\":[{}],\"lx_pins\":[{}]}}\n",
            ops.len(),
            sdsc_ops.len(),
            progs
                .iter()
                .map(|(n, c)| format!("{{\"op\":\"{n}\",\"descriptors\":{c}}}"))
                .collect::<Vec<_>>()
                .join(","),
            lx_pins,
        );
        if let Err(e) = std::fs::write(dump.join("bundle_id.json"), &id_json) {
            eprintln!("  [superdsc-dump] {fp}: could not write bundle_id.json: {e}");
        }
    } // pc:dump
    eprintln!(
        "[ktir->sdsc] BUNDLE {fp}: {} KTIR program(s) -> {} descriptor(s)",
        ops.len(),
        sdsc_ops.len(),
    );

    // ── from here down this is main's block, verbatim ──
    let shifts = {
        let _pc = crate::pc::Pc::start("launch");
        launch_index(&sdsc_ops, fold)
    };
    let mut groups: Vec<(bundle::KvShifts<T>, crate::superdsc_bake::TapeGroupIx)> = Vec::new();
    let mut staged: u64 = 0;
    // No card (a `spyre-lower` check) ⇒ no device image to compile, and no tape to write it on.
    if let Some(tape) = crate::superdsc_bake::tape() {
        for g in rendered {
            let kv = *shifts.get(g.group as usize).ok_or_else(|| {
                SuperDscError(format!(
                    "{fp}: group {} has dxp input but no entry in the launch index ({} entries) — \
                     `render_dxp_input` and `launch_index` disagree about the group partition",
                    g.group,
                    shifts.len(),
                ))
            })?;
            staged += g.trips.len() as u64;
            // ⭐ ONE TAPE GROUP PER DISTINCT GROUP: an identical group (another rung's same
            // projection, the fused twin) is the one already written, so it compiles once.
            groups.push((kv, tape.group(g.trips)));
        }
    }
    crate::pc::bundle_line(fp, ops.len(), sdsc_ops.len(), staged);
    Ok(groups)
}

/// RE-ROLLED tape-driven SuperDSC lowering — `SubtileIR → KTIR → SuperDSC`, and nothing but the
/// composition of its three steps:
///
///   1. [`lower_subtile_tape_to_ktir`] walks the rerolled tape and builds ONE KTIR program per node
///      (the producer half, in its own file — nothing there emits a descriptor);
///   2. [`crate::ktir_superdsc_door::lower`] turns each of those programs into the real SuperDSC
///      descriptors, reached from [`ktir_groups_via_superdsc`] below (the consumer half, in its own
///      file — main's proven bodies with their input door changed);
///   3. the bake — [`render_dxp_input`] + `superdsc_bake`'s stage/seal/submit, also in
///      [`ktir_groups_via_superdsc`] — compiles them and `inventory::submit`s the result.
///
/// Steps 2 and 3 run per BUNDLE, from [`emit_bundle`], because the tape walk's three segments
/// (prefix / body / suffix) are baked as three bundles over one layout; this entry is step 1 plus
/// the layout they share.
///
/// [`lower_subtile_tape_to_ktir`]: crate::lower_subtile_tape_to_ktir::lower_subtile_tape_to_ktir
pub fn lower_subtile_tape_to_superdsc<T: ktir_superdsc::collective::Tp, F: RopeForm>(
    tape: &scratchy_subtile::subtile_tape::SubtileTape,
    graph: crate::routed_block::FoldedGraph<'_, F>,
    weight_ids: &std::collections::HashSet<u32>,
    active_cap: ActiveCap,
    rows_are_requests: bool,
    query_rows: scratchy_triton_splice::GraphExtent,
    model: crate::superdsc_bake::ModelName<'_>,
) -> Result<RolledSuperDsc<T>, SuperDscError> {
    crate::lower_subtile_tape_to_ktir::lower_subtile_tape_to_ktir(
        tape,
        graph,
        weight_ids,
        active_cap,
        rows_are_requests,
        query_rows,
        model,
    )
}

// NOTE — STILL TO MIRROR FROM THE FIXTURE (the dsc tile-schedule internals, the
// hard tail of the emitter): the per-`dscs_` entry fields T_/Tel_/P_/Pel_/B_/
// ChipD_/CoreD_/CoreletD_/loopOrder_/loopProperties_/dataStageParam_/
// scheduleTree_ (per-core HBM start addresses via affine folds)/primaryDsInfo_/
// labeledDs_ (memOrg_ hbm/lx/l0)/computeOp_/pdsRelation_/pcfg_/target_. These
// come from torch-spyre scheduler.py + scratchpad planning; emitted next,
// matmul-first (mirror sdsc_bmm_autoBuffer.json), then add/mul/silu/rmsnorm/
// softmax, then the SubtileIR walk. Each on-card dxp failure during the in-
// scratchy AoT bake becomes a build-time guard (guard_superdsc_crash_patterns).

#[cfg(test)]
mod tests {
    use scratchy_subtile::extent::Dims;
    // `KernelTag` names a WEIGHT-tile stick layout, which only the SuperDSC assemblers take — and
    // after the retarget those assemblers are reached from tests alone, so the import belongs here
    // rather than in the lowering's own prelude.
    use ktir_superdsc::sdsc_abstract::{KernelTag, Stk};

    /// The extent pair the lowering calls below state for their graphs: one request of
    /// the graph's own row count — the S=1 prefill pair. None of these fixtures carries
    /// an `AttnDecode`; the pair still must describe the graph it is handed, and it does.
    fn one_request_of<F: RopeForm>(
        ir: &SubtileIR<F>,
        rows: u32,
    ) -> scratchy_triton_splice::GraphExtent {
        scratchy_triton_splice::GraphExtent::of(ir, one_request_pair(rows), false)
            .unwrap_or_else(|e| panic!("one request of {rows} row(s) describes the fixture: {e}"))
    }

    /// The bare S=1 pair [`one_request_of`] proves against its graph.
    fn one_request_pair(rows: u32) -> ktir_superdsc::sdsc_abstract::QueryExtent {
        ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung(
            ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(rows)
                .expect("the fixture's row count is nonzero"),
            ktir_superdsc::sdsc_abstract::RungCap::ONE,
        )
        .expect("one request's rows fit a u32")
    }

    // ⭐ SAME REASON, WIDER: the whole SuperDSC EMITTER is now `ktir_superdsc::emit`, so every name
    // below is reached from these tests alone and none of them belongs in the lowering's prelude.
    // The tests stayed here deliberately — they pin laws of the emitter as this crate CALLS it (the
    // bundle layout it hands in, the folds it asks for), and moving them would have moved two test
    // rosters at once.
    use ktir_superdsc::emit::{emit_sdsc, rb, scaling_factor_const_fp32, sen169_bits};
    use ktir_superdsc::superdsc_opspec::{
        ItDim, OpFunc, OpInfo, Role, Scale, SdscFoldSet, StickExtent, WorkPlan,
    };
    use ktir_superdsc::wire::ConstantInfo;

    /// ⭐⭐⭐ THE PROBE'S WEIGHTS ARE FULL ROW RANK — the gate measures the EMULATOR's rounding
    /// floor, and a rank-deficient probe would measure its own. The old law
    /// (`(id·131 + j·7) % 197`) is a period-197 sawtooth in the FLAT index `j = r·cols + c`,
    /// so every synthesized weight — the 3840×15360 MLP projections included — had rank ≤ 197:
    /// branch outputs cancelled toward zero, and a sandwich-norm arch (gemma-4's
    /// post-feedforward layernorm) renormalized the rounding-dominated remainder back to unit
    /// RMS before the residual add, doubling a 0.02 floor per layer to O(1) by L23 while
    /// granite (pre-norm) stayed flat at 0.0152 — the probe amplifying the very error it
    /// exists to measure. 256 rows is past the old law's 197-row ceiling, so this test fails
    /// under any modulus-arithmetic regression and passes under the splitmix avalanche.
    #[test]
    fn the_probe_synthesizes_full_row_rank_weights() {
        let rows = 256usize; // > 197: the old law's rank ceiling
        let cols = 512usize;
        let tid = 7usize; // any source id; the law must not depend on it
        let mut m: Vec<Vec<f64>> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| dbg_synth_val(tid, r * cols + c) as f64)
                    .collect()
            })
            .collect();
        // Rank by Gaussian elimination with partial pivoting.
        let mut rank = 0usize;
        for c in 0..cols {
            let piv = (rank..rows)
                .max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs()))
                .expect("rank < rows inside the loop, so the range is non-empty");
            if m[piv][c].abs() < 1e-9 {
                continue;
            }
            m.swap(rank, piv);
            let (head, tail) = m.split_at_mut(rank + 1);
            let pivot = &head[rank];
            for row in tail {
                let f = row[c] / pivot[c];
                for (d, s) in row[c..].iter_mut().zip(&pivot[c..]) {
                    *d -= f * s;
                }
            }
            rank += 1;
            if rank == rows {
                break;
            }
        }
        assert_eq!(
            rank, rows,
            "the probe weight is rank {rank} of {rows} — a rank-deficient probe cancels its own \
             branch outputs and the gate measures the probe, not the emulator"
        );
    }

    /// ⭐⭐⭐ AN INDEX PAST ITS REGION IS A REFUSAL, NOT AN ALIAS. Every reserved tid used to be
    /// raw `u32` subtraction from a base — `SCALARMUL_SCALE_BASE - idx`, unchecked — so the 100th
    /// scale silently took `ksplit_block_tid(0)`'s slot. Two tensors, one tid, one placement: the
    /// second producer overwrites the first's bytes and the first's consumer reads them. On a
    /// device with no stack to attach to that is wrong output or a hang, reported by nothing.
    #[test]
    #[should_panic(expected = "reserved tid region overflow")]
    fn an_index_past_its_region_refuses_instead_of_aliasing_the_next_one() {
        // The scale past the registry's last slot is past the wide region's floor. Asked BY NAME —
        // see `the_declared_bases_are_the_regions_bases` for what a positional index cost here.
        let _ = scalarmul_scale_tid(
            (Region::ScalarmulScale.tids().slots + Region::ScalarmulScaleWide.tids().slots)
                as usize,
        );
    }

    /// ⛔⛔⛔ EVERY DECLARED BASE IS ITS OWN **NAMED** REGION'S BASE — and this test previously
    /// asserted the opposite, which is why the defect it now catches was invisible.
    ///
    /// It read `assert_eq!(KCT_RESIDENT_BASE, RESERVED_REGIONS[2].base)`. Both sides were the same
    /// POSITION, so inserting the `kv_block_index` region at 2 moved the constant AND the expectation
    /// together and the test stayed green — while `kct_resident_tid(0)` had begun answering
    /// `KV_BLOCK_INDEX_TID`, i.e. layer 0's resident Kᵗ kernel and the gather's index table sharing one
    /// placement. A test whose expectation is derived the same wrong way as the code cannot see the
    /// code being wrong (`a-green-test-can-pin-a-port-divergence-as-correct`).
    ///
    /// The bake DID fail — `slots: 1` made `k_id >= 1` overflow — so nothing was silently shipped. That
    /// was luck, not this test.
    #[test]
    fn the_declared_bases_are_the_regions_bases() {
        assert_eq!(SCALARMUL_SCALE_BASE, Region::ScalarmulScale.tids().base);
        assert_eq!(KCT_RESIDENT_BASE, Region::KctResident.tids().base);
        // ⭐ AND THE TWO DOORS THAT SHARE A NEIGHBOURHOOD MUST NOT MEET. This is the assertion the
        // positional form could not make: it compares two INDEPENDENTLY derived tids rather than one
        // constant against its own definition.
        assert_ne!(
            kct_resident_tid(0),
            KV_BLOCK_INDEX_TID,
            "the resident Kᵗ kernel of layer 0 and the gather's index tensor are ONE tid"
        );
        // Each region sits strictly below the one before it. They need NOT abut: the K-split
        // regions were removed and their span is deliberately left as a hole, because a reserved
        // id is a number that has been baked into artifacts and sliding one up to close a gap
        // would silently repoint it.
        for w in RESERVED_REGIONS.windows(2) {
            assert!(
                w[1].base < w[0].floor(),
                "{:?} overlaps {:?} or sits above it",
                w[1].name,
                w[0].name
            );
        }
    }

    /// The last slot of each region is still ITS OWN, and the first slot of the next is not.
    #[test]
    fn a_regions_last_slot_belongs_to_it_and_the_next_tid_does_not() {
        for r in RESERVED_REGIONS {
            assert_eq!(r.at(r.slots - 1), r.floor(), "{:?}", r.name);
        }
        assert_eq!(
            scalarmul_scale_tid(99),
            Region::ScalarmulScale.tids().floor()
        );
    }

    /// ⭐⭐⭐ THE ARGUMENT ORDER OF `for_output` IS LOAD-BEARING, AND THIS IS THE MODEL THAT PROVES
    /// IT. granite-3.x-2b: lm_head is `[n=49155, k=2048]` on disk. Padding the OUTPUT axis `n` is
    /// the whole point — 49155 rounds to 769 sticks, which is PRIME, so the full-occupancy bump
    /// takes it to 800 sticks = 51200. Padding `k` instead is a NO-OP, because 2048 is already 32
    /// sticks and fills the machine.
    ///
    /// So a caller that passes `(k, n)` where `(n, k)` is meant gets a PLAUSIBLE answer — the
    /// weight's own contraction width, unpadded — and stages 49155 columns into a placement sized
    /// for 51200. The executor catches it as
    /// `host size 201338880 B != prod(device_size)*word_length (209715200 B)`, which is exactly
    /// `2048 * 49155 * 2` against `2048 * 51200 * 2`. That is a real failure this repo shipped:
    /// the staged `[rows, cols]` pair moved from a JSON manifest (which recorded the LOGICAL
    /// `[k, n]`) to `BoundWeight::staged_shape` (which returned the ON-DISK `[n, k]`) under the
    /// same field names, so every downstream use read `n` where it meant `k`.
    #[test]
    fn the_output_axis_is_what_gets_padded_and_swapping_k_and_n_is_silent() {
        const N: u32 = 49155; // granite vocab
        const K: u32 = 2048; // granite hidden
        let right = DeviceWidth::for_output(1, N, K).get();
        assert_eq!(right, 51200, "the output axis pads to full occupancy");
        assert_eq!(right % 64, 0);
        assert_eq!(
            right / 64
                % <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
            0,
            "800 sticks = 25 per core on 32 cores"
        );

        // The swapped call is not an ERROR — it is a different, plausible number.
        let swapped = DeviceWidth::for_output(1, K, N).get();
        assert_eq!(
            swapped, K,
            "k is already core-splittable, so padding it is a no-op"
        );
        assert_ne!(swapped, right);

        // And the byte sizes are the two in the failure message: the host staged the weight
        // UNPADDED (`n * k`, because the no-op bump left the width alone) into a placement the
        // emitter had sized at the padded width (`k * n_dev`).
        assert_eq!(
            N as usize * K as usize * 2,
            201_338_880,
            "what the host staged"
        );
        assert_eq!(
            K as usize * right as usize * 2,
            209_715_200,
            "what the device wanted"
        );
    }
    use super::*;
    use scratchy_subtile::lower::GemmWeight;
    // ⛔ THIS WHOLE MODULE WAS DEAD. `matmul_opspec`/`matmul_dims`/`matmul_split_map`/
    // `reduce_opspec_df` moved out of this file into `ir::bridge::tiled_op_sdsc_op::{matmul,reduce}`
    // and the `use super::*` no longer reached them, so `cargo test -p scratchy-subtile --lib` failed
    // to COMPILE — which means every assertion below has been reporting nothing, including the three
    // fused-epilogue tests, while two epilogue fusions were built on that mechanism.
    //
    // ⭐ AN UNCOMPILABLE TEST TARGET IS INDISTINGUISHABLE FROM A PASSING ONE unless you read past the
    // integration-test results, and this crate's `tests/` directory is green — so `cargo test -p …`
    // printed dozens of `ok` lines with this target's `error:` above them. Same shape as the
    // `#![cfg(kani)]` proofs that were vacuous for ~100 commits.
    use crate::ir::bridge::tiled_op_sdsc_op::matmul::dims::{matmul_dims, matmul_split_map};
    use crate::ir::bridge::tiled_op_sdsc_op::matmul::opspec::matmul_opspec;
    use crate::ir::bridge::tiled_op_sdsc_op::reduce::reduce_opspec_df;

    /// Guard the SEN169_FP16 (1-6-9) encoding the reduce `scaling_factor` const needs.
    /// The bit patterns are pinned against the SFP-constant table (`plus1=0x3E00`,
    /// `minus1=0xBE00`, `fastSigmoidConst=0x3C00`=0.5) — those are SEN169, NOT IEEE f16.
    /// A regression here re-introduces the silent reduce mis-scale (mean 4600× too small,
    /// sum halved) that produced inf attention scores / garbage output on-card.
    #[test]
    fn sen169_encoding_pinned_to_sfp_table() {
        assert_eq!(sen169_bits(1.0), 0x3E00, "SEN169 1.0 (cf. SFP plus1)");
        assert_eq!(sen169_bits(-1.0), 0xBE00, "SEN169 -1.0 (cf. SFP minus1)");
        assert_eq!(
            sen169_bits(0.5),
            0x3C00,
            "SEN169 0.5 (cf. SFP fastSigmoidConst)"
        );
        assert_eq!(sen169_bits(0.0), 0x0000, "SEN169 +0");
        // The reserved exponent field 63: ±inf with a zero mantissa (`topk.ddl:51`, host -inf is
        // 0xFE00; the keep's -inf fill, card-measured by `keep_probe`), NaN with a non-zero one.
        assert_eq!(sen169_bits(f32::NEG_INFINITY), 0xFE00, "SEN169 -inf");
        assert_eq!(sen169_bits(f32::INFINITY), 0x7E00, "SEN169 +inf");
        assert_eq!(sen169_bits(f32::NAN) & 0x7FFF, 0x7FFF, "SEN169 NaN");
        // The reduce scale that was the bug: must NOT equal the IEEE f16 bits.
        let inv576 = 1.0f32 / 576.0;
        assert_ne!(
            sen169_bits(inv576),
            half::f16::from_f32(inv576).to_bits(),
            "1/576 SEN169 must differ from IEEE f16 (the on-card mis-read)"
        );
        // Decode-round-trip within fp16 precision (1-6-9, bias 31).
        for v in [1.0f32 / 576.0, 1.0 / 9.0, 1.0 / 256.0, 1.0 / 2048.0] {
            let b = sen169_bits(v);
            let exp = ((b >> 9) & 0x3F) as i32 - 31;
            let mant = (b & 0x1FF) as f32 / 512.0;
            let decoded = (1.0 + mant) * 2f32.powi(exp);
            assert!(
                (decoded - v).abs() / v < 0.005,
                "SEN169 round-trip {v} → {decoded}"
            );
        }
    }

    /// The fp32 reduce (mq>1 rmsnorm mean(x²)) must encode its `scaling_factor`
    /// external const in the OP's data_format — IEEE_FP32 with the RAW f32 bits,
    /// NOT a SEN169_FP16 word. A fp16 const feeding an fp32 op is a mixed
    /// [fp16,fp32] op → DD2 "Unsupported result precision conversion"
    /// (SentientToProgIR/Utils.cpp:34). Mirrors torch-spyre `encodeConstant` →
    /// `BinaryConvert<uint32_t>(float)` for IEEE_FP32 (module.cpp:126). The fp16
    /// reduce path (`sen169_encoding_pinned_to_sfp_table`) is unchanged.
    #[test]
    fn fp32_reduce_scale_const_is_ieee_fp32() {
        // fp32 reduce → ReduceScalingFp32 with raw f32 bits of 1/N.
        let f32_spec = reduce_opspec_df(OpFunc::Mean, 64, 576, "r_x", "r_acc", true, Df::Fp32)
            .expect("fp32 mean reduce opspec");
        assert_eq!(
            f32_spec.op_info(),
            OpInfo::ReduceScalingFp32((1.0f32 / 576.0).to_bits()),
            "fp32 reduce const must be raw IEEE f32 bits of 1/N"
        );
        // The serialized const carries dataFormat_ = IEEE_FP32 and the 32-bit word, whose value
        // lands in its fold manager at `["[0, 0, 0]"][0]` as a DECIMAL STRING (the FoldManager
        // deque dtype).
        let folds = SdscFoldSet::new(f32_spec.iter.cores_used());
        let ci = ConstantInfo::new(
            OpFunc::Mean,
            scaling_factor_const_fp32((1.0f32 / 576.0).to_bits()),
        );
        let ci = serde_json::to_value(ci.written(folds)).expect("constants serialize");
        assert_eq!(ci["0"]["dataFormat_"], "IEEE_FP32");
        let got = ci["0"]["data_"]["data_"]["[0, 0, 0]"][0]
            .as_str()
            .and_then(|s| s.parse::<u64>().ok())
            .expect("the fold manager holds the word as a decimal string");
        assert_eq!(got, (1.0f32 / 576.0).to_bits() as u64);
        assert!(
            got > 0xFFFF,
            "a true fp32 word exceeds 16 bits; got {got:#x}"
        );

        // fp16 reduce path is untouched: still SEN169_FP16, 16-bit word.
        let f16_spec = reduce_opspec_df(OpFunc::Mean, 64, 576, "r_x", "r_acc", true, Df::Fp16)
            .expect("fp16 mean reduce opspec");
        assert_eq!(
            f16_spec.op_info(),
            OpInfo::ReduceScaling(sen169_bits(1.0f32 / 576.0) as u32),
            "fp16 reduce const must stay SEN169_FP16"
        );
    }

    #[test]
    fn core_split_matches_fixture() {
        assert_eq!(core_split(384, 32), 32); // 384=2^7·3 → 32 (÷12)
        assert_eq!(core_split(320, 32), 32); // 320=2^6·5 → 32 (÷10)
        assert_eq!(core_split(64, 32), 32);
        assert_eq!(core_split(320, 9), 8); // not ÷9; largest divisor ≤9 is 8
        assert_eq!(core_split(48, 32), 24); // not ÷32; 48=16·3, largest ≤32 is 24
        assert_eq!(core_split(7, 32), 7); // prime ≤ max
        assert_eq!(core_split(13, 32), 13);
    }

    #[test]
    fn distribute_beats_single_core() {
        // The bmm case: out=384, mb=384 (outputs), in=64 (reduction).
        let dims = vec![
            ItDim {
                dim: ktir_superdsc::wire::Dim::Mb,
                size: ktir_superdsc::extent::Extent::lit(384),
                is_reduction: false,
                is_stick: false,
                df: Df::Fp16,
            },
            ItDim {
                dim: ktir_superdsc::wire::Dim::Out,
                size: ktir_superdsc::extent::Extent::lit(384),
                is_reduction: false,
                is_stick: true,
                df: Df::Fp16,
            },
            ItDim {
                dim: ktir_superdsc::wire::Dim::In,
                size: ktir_superdsc::extent::Extent::lit(64),
                is_reduction: true,
                is_stick: true,
                df: Df::Fp16,
            },
        ];
        let splits = distribute_cores(
            &dims,
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
        );
        let cores: u32 = splits.product();
        // Must use all 32 cores — the entire point (sengraph auto-split wastes 31).
        assert_eq!(
            cores, 32,
            "work-division must fill all 32 cores: {splits:?}"
        );
        // And the validated WorkPlan accepts it (≤32 by type).
        let plan = WorkPlan::divide(
            &dims,
            ktir_superdsc::superdsc_opspec::CoreBudget::whole(),
            distribute_cores,
        )
        .unwrap();
        assert_eq!(plan.cores_used().get(), 32);
    }

    #[test]
    fn bundle_layout_roles_and_packing() {
        // GLOBAL layout (task #55): weight source → seg1, activation source → seg0,
        // result → seg4 (logits), all 128 B aligned. A two-op chain produces one
        // seg3 intermediate; with a third op consuming nothing of the first, the
        // freed slot is REUSED (lifetime coloring).
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        let tensors = vec![
            TensorShape::lit(4, 8),  // t0 = activation source
            TensorShape::lit(8, 16), // t1 = weight source
            TensorShape::lit(4, 16), // t2 = result (logits)
        ];
        let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
            tensor: TensorId::from_index(t),
            region: ts[t].whole(),
        };
        let nodes = vec![SubtileNode {
            id: SubtileId::from_index(0),
            op: SubOp::MatmulTile {
                n: 16,
                weight: GemmWeight::Dense,
            },
            inputs: vec![whole(0, &tensors), whole(1, &tensors)],
            output: whole(2, &tensors),
        }];
        let ir: SubtileIR = SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 2,
            nodes,
            result: TensorId::from_index(2),
            // Hand-authored fixture: there is no source op list to be the
            // provenance of, so the map is empty.
            op_output: Vec::new(),
        };
        let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        let layout = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&ir, 4),
        )
        .expect("a layout for a plain matmul bundle");

        // ⭐ ROLES AND PACKING, ASSERTED AS THE RULES — not as magic numbers. This test pinned
        // `(Activation, seg 0, off 0, 64 B)` and both of those had since changed BY DESIGN, silently,
        // because the target would not compile:
        //   · seg 0 → 3: the dated `Activation = 3` / `Intermediate = 0` diagnostic swap (see `SegRole`),
        //     so a segment INDEX literal here restates a decision that already moved once.
        //   · 64 B → 4096 B: `nbytes` reserves the DEVICE footprint, and
        //     `bump_sticks_to_splittable` pads a 1-stick width up to 8 sticks so the work division can
        //     split it — 4 rows x 512 elems x 2 B.
        // So the segment comes from the role itself, and the size is checked against the invariants the
        // rule guarantees (at least the flat footprint, a whole number of sticks) rather than one
        // padding policy's current output. A role mix-up or an aliasing regression still fails; a
        // deliberate re-tune of the padding no longer reports a defect that is not there.
        let flat = |rows: u64, cols: u64| rows * cols * 2;
        for (tid, role, rows, cols) in [
            (0u32, SegRole::Activation, 4u64, 8u64),
            (1, SegRole::Weight, 8, 16),
            (2, SegRole::Logits, 4, 16),
        ] {
            let p = layout.placements[&tid];
            assert_eq!(p.role, role, "t{tid}'s role");
            assert_eq!(
                p.segment,
                role.segment(),
                "t{tid} lands in ITS ROLE's segment"
            );
            assert_eq!(
                p.offset.get(),
                0,
                "t{tid} is the only tensor in that segment, so it packs at 0"
            );
            assert!(
                p.size >= flat(rows, cols),
                "t{tid}'s reservation ({}) covers its flat footprint ({})",
                p.size,
                flat(rows, cols)
            );
            assert_eq!(
                p.size % (64 * 2),
                0,
                "t{tid}'s reservation is whole 64-elem fp16 sticks"
            );
            assert_eq!(
                layout.segment_bytes[p.segment],
                align128(p.offset.get() + p.size),
                "segment {} is sized to its packed contents, 128 B aligned",
                p.segment
            );
        }
        // No intermediates in a single-op bundle — whichever segment that role currently owns.
        assert_eq!(layout.segment_bytes[SegRole::Intermediate.segment()], 0);

        // No two placements in the SAME segment overlap (build-time safety twin).
        let mut by_seg: std::collections::BTreeMap<usize, Vec<(u64, u64)>> = Default::default();
        for p in layout.placements.values() {
            by_seg
                .entry(p.segment)
                .or_default()
                .push((p.offset.get(), p.size));
        }
        for ranges in by_seg.values() {
            for (i, &(o1, s1)) in ranges.iter().enumerate() {
                for &(o2, s2) in &ranges[i + 1..] {
                    assert!(
                        o1 + s1 <= o2 || o2 + s2 <= o1,
                        "segment alias {o1}+{s1} vs {o2}+{s2}"
                    );
                }
            }
        }
    }

    /// ⭐ THE BUNDLE STATES ITS OWN WIRING FACTS (#813 review) — `num_sources` and the resident
    /// source ids are GRAPH-LOCAL, and the mint is the graph that proves it: its seats (the
    /// per-row seed and temperature plus the staged tables) sit past the unminted graph's
    /// `num_sources` in the ONE-REQUEST graph, so a minted bundle's stamp and an unminted
    /// bundle's stamp differ by exactly those seats. A rung handed another graph's numbers
    /// would walk ids past its own graph, excused by table ids that cancel only by
    /// coincidence. Pinned from both sides of the mint, plus the one-derivation law: the stamp's resident
    /// list IS [`load_consts_of_ir`]'s, the same derivation the wiring's `load_consts` reads,
    /// so the layout's list and the wiring's cannot disagree.
    #[test]
    fn the_bundle_states_its_own_source_facts_across_the_mint() {
        use scratchy_subtile::lower::{GemmWeight, InputRef, OpDesc};
        use scratchy_subtile::subtile_ir::{
            SampleRows, SourceShape, SubOp, lower_region, mint_sample,
        };
        // K=1, vocab 5 — the one-request lm-head shape the mint admits, the same fixture
        // `argmax_mint_lower` pins the splice seat with.
        let input = scratchy_subtile::lower::LoweringInput {
            dims: Dims::default(),
            exported: None,
            sources: vec![SourceShape::lit(1, 1), SourceShape::lit(1, 5)],
            ops: vec![OpDesc::literal(
                SubOp::MatmulTile {
                    n: 5,
                    weight: GemmWeight::Dense,
                },
                1,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            )],
            result: 0,
        };
        let nz = std::num::NonZeroU32::new(64).unwrap();
        let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        let plain = lower_region(&input, nz);
        let mut minted = lower_region(&input, nz);
        mint_sample(&mut minted, SampleRows::All);
        let l_plain = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &plain,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&plain, 1),
        )
        .expect("plain lays out");
        let l_minted = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &minted,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&minted, 1),
        )
        .expect("the minted graph lays out");

        // Each stamp names ITS OWN graph's count — the whole point of the fix.
        assert_eq!(l_plain.num_sources, plain.num_sources);
        assert_eq!(l_minted.num_sources, minted.num_sources);
        // The mint's seats: every input of the Sample node but the logits row it reads.
        let seats = scratchy_subtile::subtile_ir::SAMPLE_ARITY as u32 - 1;
        let per_step = scratchy_subtile::subtile_ir::SAMPLE_TABLES_AT as u32 - 1;
        assert_eq!(
            l_minted.num_sources,
            l_plain.num_sources + seats,
            "the mint's seats (the per-row seed quadruple's four word tables, the temperature, \
             and the staged tables) are the whole difference between the two graphs' source \
             counts — the ids an unminted rung was handed and did not have"
        );
        // The unminted graph has no resident source (no prefix-KV, no load-const tables), and
        // the minted graph's resident list is EXACTLY the staged tables, past the seat's per-row
        // word tables and inv_t, which the worker binds fresh every step and never stages at
        // load.
        assert!(
            l_plain.resident_source_tids.is_empty(),
            "an unminted graph's layout stamps no resident source"
        );
        let tables: Vec<u32> = (l_plain.num_sources + per_step..l_minted.num_sources).collect();
        assert_eq!(
            tables.len(),
            scratchy_subtile::subtile_ir::SampleTable::ALL.len()
        );
        assert_eq!(
            l_minted.resident_source_tids, tables,
            "the minted graph's resident stamp is its staged tables and nothing else"
        );
        // ⛔ AND EVERY STAMPED ID IS A SOURCE OF ITS OWN GRAPH — the bake asserts this where it
        // stamps (an id at or past the count would excuse a REAL source from the runtime's
        // per-step bind walk); pinned here so the law has a test face too.
        assert!(
            l_minted
                .resident_source_tids
                .iter()
                .all(|&t| t < l_minted.num_sources),
            "a resident id past the source count would excuse a real source"
        );
        // ⭐ THE ONE-DERIVATION LAW: the stamp's list is `load_consts_of_ir`'s — the same
        // derivation `graph_wiring` reads for the wiring's `load_consts` — so a layout that
        // disagrees with the wiring is a build error here, not a card incident later.
        let wiring_tids: Vec<u32> = crate::lower_subtile_tape_to_ktir::load_consts_of_ir(
            &minted,
            &Default::default(),
            &crate::routed_block::RoutedBlocks::default(),
        )
        .expect("the minted graph's load-const list derives")
        .into_iter()
        .map(|(tid, _)| tid)
        .collect();
        assert_eq!(
            l_minted.resident_source_tids, wiring_tids,
            "the layout's resident stamp and the wiring's load-const list are one derivation"
        );
    }

    /// ⭐ THE MINT'S inv_t RESERVES ITS TRUE fp32 STICK BYTES, UNPADDED — the run-7 wall's
    /// test face ("t728 has size 0 in seg3"). inv_t is the mint's second staged source, a
    /// `[rows, 1]` f32 per-row scalar: its width rounds to ONE 32-element fp32 stick, which is
    /// NOT a whole fp16 stick, so the occupancy pad is not its to take (a per-row scalar
    /// column is never core-split) and the layout reserves the stick's own 128 B per row.
    /// Before the `Fp16Sticks` law, the pad's fp16-basis arithmetic floored that width to ZERO
    /// fp16 sticks and the audit refused the 0-byte placement. The EXACT reservation (not ≥)
    /// is the pin that matters: `size / rows` IS the row stride the SampleSeat staging must
    /// write at — one 128 B fp32 stick per row, never `size / rows` recomputed from a padded
    /// reservation.
    #[test]
    fn the_minted_inv_t_reserves_its_true_bytes_unpadded() {
        use scratchy_subtile::lower::{GemmWeight, InputRef, OpDesc};
        use scratchy_subtile::subtile_ir::{
            SampleRows, SourceShape, SubOp, lower_region, mint_sample,
        };

        // Four request rows over the K=1, vocab-5 lm-head shape the mint admits, so the
        // per-row stride is pinned by DIVISION at a batched row count, not by one row's total.
        let input = scratchy_subtile::lower::LoweringInput {
            dims: Dims::default(),
            exported: None,
            sources: vec![SourceShape::lit(4, 1), SourceShape::lit(1, 5)],
            ops: vec![OpDesc::literal(
                SubOp::MatmulTile {
                    n: 5,
                    weight: GemmWeight::Dense,
                },
                4,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            )],
            result: 0,
        };
        let nz = std::num::NonZeroU32::new(64).unwrap();
        let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        let plain = lower_region(&input, nz);
        let mut minted = lower_region(&input, nz);
        mint_sample(&mut minted, SampleRows::All);
        let layout = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &minted,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&minted, 4),
        )
        .expect("the minted graph lays out");

        // inv_t is the mint's fifth staged source (the seed quadruple's four word
        // tables first, at n_src), so its tid is four past the PRE-mint source
        // count — `plain`'s, the graph the mint spliced into.
        let invt = plain.num_sources + 4;
        let p = layout.placements[&invt];
        assert_eq!(
            p.size,
            4 * 128,
            "inv_t reserves one 128 B fp32 stick per row — its TRUE bytes, unpadded"
        );
        assert_eq!(
            p.size / 4,
            128,
            "the reservation IS the descriptor's own row stride (the SampleSeat staging law)"
        );
        // ⭐ AND EVERY SEED WORD TABLE RESERVES THE SAME — each is a `[rows, 1]`
        // i32 table, invt's own class, and the stick head the Col operand mode
        // reads is the word's only address: the auditor's wall-4 ruling (a)
        // spelled the seed as four such tables (the row word dropped from
        // the key by the P3 localization ruling), so each must reserve one
        // whole
        // 32-word u32 stick per row (128 B), the stride the worker writes at.
        // ⭐⭐ EXCEPT THE GATE (k=3) — the β ruling (front-b-noise, auditor
        // 2026-10-27): its chain crosses the i32→f32 convert, whose sweep is
        // the 64-element device width (`DeviceWidth::for_convert`), so the gate
        // table alone reserves TWO sticks per row (256 B) — the convert's
        // `resolve_seg_base` window — with the gate still at row r's stick
        // HEAD, the same byte the one-stick law ever stated.
        for k in 0..4u32 {
            let word = layout.placements[&(plain.num_sources + k)];
            let want = if k == 3 {
                (
                    4 * 256,
                    "the gate table reserves the convert's 64-element device sweep — two u32 sticks per row",
                )
            } else {
                (
                    4 * 128,
                    "seed word table {k} reserves one 128 B u32 stick per row — invt's own class",
                )
            };
            assert_eq!(word.size, want.0, "{}", want.1);
            if k == 3 {
                assert_eq!(
                    word.size / 4,
                    256,
                    "the gate's reservation IS the seat's own `gate_row_words` stride, never a \
                     padded recomputation"
                );
            } else {
                assert_eq!(
                    word.size / 4,
                    128,
                    "the reservation IS the seat's own row stride (`seed_row_words`), never a \
                     padded recomputation"
                );
            }
        }
    }

    #[test]
    fn emit_sdsc_matmul_minimal_fields() {
        // The matmul OpSpec lowers to the frontend-minimal field set.
        let op = matmul_opspec(384, 384, 64, 16, "Tensor0", "Tensor1", "Tensor2").unwrap();
        let folds = SdscFoldSet::new(op.iter.cores_used());
        let sdsc = emit_sdsc("MatMul_0", &op, &folds, None).unwrap();
        let j = serde_json::to_string(&sdsc).unwrap();
        // Frontend-minimal memOrg: hbm+lx only, NO register file.
        assert!(j.contains("\"memOrg_\":{\"hbm\":{\"isPresent\":1},\"lx\":{\"isPresent\":1}}"));
        assert!(!j.contains("pelrf") && !j.contains("ptxrf"));
        // startAddr data keys carry SPACES "[c, 0, 0]".
        assert!(j.contains("[0, 0, 0]"));
        // Dropped scheduler fields are absent.
        assert!(!j.contains("gtrIdsUsed_") && !j.contains("pdsRelation_"));
        assert!(!j.contains("hbmStartAddress_") && !j.contains("lxBufferSize_"));
        assert!(!j.contains("stickRepl_") && !j.contains("unpadN_"));
        // exUnit is pt (sealed from OpFunc), and the fold factors agree.
        assert_eq!(sdsc.dscs_["MatMul_0"].computeOp_[0].exUnit.as_str(), "pt");
        assert_eq!(sdsc.core_fold().factor_, 32);
        assert_eq!(sdsc.corelet_fold().factor_, 1);
    }

    #[test]
    fn emit_sdsc_matmul_fused_epilogue_broadcast_batch_scale_correct() {
        // The bug this test exists to pin: the pmask fusion's FIRST landing marked only "mb"
        // broadcast and forgot "y" (the GQA-group batch axis a batched score matmul ALSO needs
        // broadcast for a head-independent mask) — `set_scale_for_dim` silently no-op'd on the
        // missing marker at the time, so the emitter built a plausible-looking WRONG SdscOp with no
        // signal, and garbled generation on the card was the first anyone noticed. `broadcast_batch`
        // exists so the CALLER never has to name "y" (or re-derive whether it exists) at all — this
        // asserts a batched (`batch>1`, so `batch_dim_name()` returns `Some("y")`) matmul's fused
        // epilogue operand shows RedNonStick on BOTH "mb" and "y", Active on "out".
        let mut op = matmul_opspec(384, 384, 64, 16, "Tensor0", "Tensor1", "Tensor2").unwrap();
        assert_eq!(op.time(), 1);
        assert_eq!(
            op.batch_dim_name(),
            Some("y"),
            "a batch=16 matmul must carry a real y dim"
        );
        op.attach_fused_epilogue(ktir_superdsc::superdsc_opspec::EpilogueSpecs {
            one: ktir_superdsc::superdsc_opspec::EpilogueSpec {
                operand_name: "mask".to_string(),
                offset_elems: 0,
                op_func: ktir_superdsc::superdsc_opspec::EpilogueOpFunc::StridedAdd,
                broadcast_dims: &[("mb", ktir_superdsc::superdsc_opspec::Scale::RedNonStick)],
                broadcast_batch: true,
            },
        });
        // The epilogue operand is the one inserted BEFORE the real output (see
        // `attach_fused_epilogue`'s own doc) — for this 3-arg-input matmul (a,w,o) that is index 2.
        let epi_idx = 2;
        let view = op.args()[epi_idx].view();
        // ⭐ ASSERTED BY DIM NAME, NOT BY POSITION. This test asserted `layout == ["mb","out","y"]` and
        // a scale array indexed against it; the emitter's order is `["mb","y","out"]` (the
        // on-hardware-proven batch-inner walk `batched_decode_walk_order.rs` pins), so the positional
        // form went stale the moment the walk work landed — and, because this whole test target failed
        // to COMPILE, said nothing about it for as long as it was wrong. The SUBJECT is which dims are
        // broadcast, which does not depend on their order, so it is now stated that way.
        let scale_of = |d: &str| {
            view.layout
                .iter()
                .position(|&l| l == d)
                .map(|i| view.scale[i])
                .unwrap_or_else(|| panic!("epilogue operand has no `{d}` dim: {:?}", view.layout))
        };
        assert_eq!(scale_of("mb"), Scale::RedNonStick, "mb must be broadcast");
        assert_eq!(
            scale_of("y"),
            Scale::RedNonStick,
            "the GQA-group batch axis must be broadcast too"
        );
        assert_eq!(scale_of("out"), Scale::Active, "out must stay Active");

        // And the FULL emit succeeds (would have panicked pre-fix if "y" were absent from this
        // shape's layout, or produced a silently-wrong scale_ if the marker were dropped).
        let folds = SdscFoldSet::new(op.iter.cores_used());
        let sdsc = emit_sdsc("MatMul_0", &op, &folds, None).unwrap();
        let labeled = &sdsc.dscs_["MatMul_0"].labeledDs_;
        let mask_lds = labeled
            .get(epi_idx)
            .expect("mask labeledDs_ entry (`Tensor<epi_idx>`)");
        // Wire `scale_` is parallel to the operand's own layout, so it is read the same way: -1 for a
        // broadcast dim, 1 for an active one. Two broadcast dims and one active, whatever the order.
        let wire = |d: &str| {
            view.layout
                .iter()
                .position(|&l| l == d)
                .map(|i| mask_lds.scale_[i].to_i64())
                .expect("dim")
        };
        assert_eq!(wire("mb"), -1, "wire scale_ mb: {:?}", mask_lds.scale_);
        assert_eq!(wire("y"), -1, "wire scale_ y: {:?}", mask_lds.scale_);
        assert_eq!(wire("out"), 1, "wire scale_ out: {:?}", mask_lds.scale_);
    }

    #[test]
    fn emit_sdsc_matmul_fused_epilogue_broadcast_batch_is_noop_when_unbatched() {
        // The other half of the SAME fix: `broadcast_batch=true` on an UNBATCHED (batch==1) matmul
        // must be a genuine no-op, never a panic — `matmul_dims` omits "y" entirely at batch==1, and
        // `batch_dim_name()` reporting `None` there is exactly what lets `attach_fused_epilogue` skip
        // marking it instead of reaching for a dim that does not exist (the caller-side bug class
        // this mechanism replaces: attn.rs no longer computes "is this op batched" itself to decide
        // whether "y" is safe to name).
        let mut op = matmul_opspec(384, 384, 64, 1, "Tensor0", "Tensor1", "Tensor2").unwrap();
        assert_eq!(
            op.batch_dim_name(),
            None,
            "a batch=1 matmul must carry no y dim at all"
        );
        // broadcast_batch: true must NOT panic despite there being no "y" to mark.
        op.attach_fused_epilogue(ktir_superdsc::superdsc_opspec::EpilogueSpecs {
            one: ktir_superdsc::superdsc_opspec::EpilogueSpec {
                operand_name: "mask".to_string(),
                offset_elems: 0,
                op_func: ktir_superdsc::superdsc_opspec::EpilogueOpFunc::StridedAdd,
                broadcast_dims: &[("mb", ktir_superdsc::superdsc_opspec::Scale::RedNonStick)],
                broadcast_batch: true,
            },
        });
        let epi_idx = 2;
        let view = op.args()[epi_idx].view();
        assert_eq!(
            view.layout,
            ["mb", "out"],
            "unbatched output stays rank-2: {:?}",
            view.layout
        );
        assert_eq!(view.scale, [Scale::RedNonStick, Scale::Active]);
    }

    #[test]
    fn emit_sdsc_matmul_fused_epilogue_matches_golden_shape() {
        // Mirrors `ddc/ddl_templates/test/sdsc_bmm_lxopt.json`'s `MatMul_122`: computeOp_ is a
        // 2-element array — the matmul (unchanged inputLabeledDs, no mention of the epilogue operand),
        // then a second entry whose inputLabeledDs/outputLabeledDs both alias the MATMUL'S OWN output
        // by name (in place), with the epilogue's extra tensor as its second input.
        let mut op = matmul_opspec(384, 384, 64, 16, "Tensor0", "Tensor1", "Tensor2").unwrap();
        assert_eq!(
            op.time(),
            1,
            "test assumes an untiled matmul (attach_fused_epilogue's precondition)"
        );
        op.attach_fused_epilogue(ktir_superdsc::superdsc_opspec::EpilogueSpecs {
            one: ktir_superdsc::superdsc_opspec::EpilogueSpec {
                operand_name: "mask".to_string(),
                offset_elems: 0,
                op_func: ktir_superdsc::superdsc_opspec::EpilogueOpFunc::StridedAdd,
                broadcast_dims: &[],
                broadcast_batch: false,
            },
        });
        let folds = SdscFoldSet::new(op.iter.cores_used());
        let sdsc = emit_sdsc("MatMul_0", &op, &folds, None).unwrap();
        let ops = &sdsc.dscs_["MatMul_0"].computeOp_;
        assert_eq!(
            ops.len(),
            2,
            "fused epilogue must add exactly one computeOp_ entry: {ops:?}"
        );

        // computeOp_[0]: the matmul itself, UNCHANGED — no trace of the mask operand.
        assert_eq!(ops[0].opFuncName.to_string(), "batchmatmul");
        assert_eq!(
            ops[0].inputLabeledDs[..],
            [
                ktir_superdsc::wire::LdsRef(0),
                ktir_superdsc::wire::LdsRef(1)
            ]
        );
        assert_eq!(ops[0].outputLabeledDs[..], [ktir_superdsc::wire::LdsRef(3)]);

        // computeOp_[1]: the epilogue, reading+writing the MATMUL'S OWN output in place, plus the
        // mask as its second input — exactly the golden's `biasadd` shape.
        assert_eq!(ops[1].exUnit.as_str(), "sfp");
        assert_eq!(ops[1].opFuncName.to_string(), "stridedadd");
        assert_eq!(
            ops[1].inputLabeledDs[..],
            [
                ktir_superdsc::wire::LdsRef(3),
                ktir_superdsc::wire::LdsRef(2)
            ]
        );
        assert_eq!(ops[1].outputLabeledDs[..], [ktir_superdsc::wire::LdsRef(3)]);

        // The mask tensor still gets its OWN labeledDs_ entry (the on-card walk must address it), typed
        // OUTPUT to match `bmm.ddl`'s bias/resadd convention (same layout bucket as the real
        // output, not INPUT).
        let labeled = &sdsc.dscs_["MatMul_0"].labeledDs_;
        assert_eq!(
            labeled.len(),
            4,
            "activation, kernel, mask, output: {labeled:?}"
        );
        let mask_lds = labeled.get(2).expect("mask labeledDs_ entry (`Tensor2`)");
        assert_eq!(mask_lds.dsType_, Role::Output);
    }

    #[test]
    fn sub_stick_matmul_is_rejected() {
        // N=65 is not a multiple of the 64-fp16 stick → builder Err (witness a).
        assert!(matmul_opspec(384, 65, 64, 1, "a", "w", "o").is_err());
    }

    #[test]
    fn prefill_m_gt_1_lm_head_folds_to_m1_decode_unchanged() {
        // The mq>1 (prefill) bundle CANNOT run the vocab-wide lm_head at m=mq (it time-tiles, and
        // per-row time-tiling is design-risk-4). It runs it at m=S over the requests' answer rows
        // instead, which is what lets prefill produce every request's first generated token's
        // logits itself.
        //
        // ⭐ THE PRODUCER HALF IS THE SPLICE'S, AND IT HAS LANDED: `lower_all` routes an m>1
        // vocab-wide MatmulTile through the Triton `lmlast.py` extraction + the re-lowered m=S
        // matmul. This test pins three things: (1) the m>1 tail LOWERS to the fold's two programs
        // (an extraction named `lmlast_s{id}` and the m=S matmul after it — never a silent m=mq
        // lowering of a vocab-wide matmul); (2) the m=1 DECODE bundle stays a single bare matmul —
        // the fold never fires at m=1; (3) the CONSUMER half of the fold
        // (`lower_ktir_to_superdsc::lmlast`, main's copy loop verbatim) still refuses a nameless
        // extraction — pinned through the splice's own fold program below.
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        // hidden[m, H] @ W_lmhead[H, vocab] -> logits[m, vocab] (t2 = the result). Stick-aligned
        // H=128, vocab=256 so the m=1 path is a clean single matmul (no time-tile).
        let (h, vocab) = (128u32, 256u32);
        let build = |m: u32| {
            let tensors = vec![
                TensorShape::lit(m, h),     // t0 = hidden (activation source)
                TensorShape::lit(h, vocab), // t1 = lm_head weight source
                TensorShape::lit(m, vocab), // t2 = logits (result)
            ];
            let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
                tensor: TensorId::from_index(t),
                region: ts[t].whole(),
            };
            let node = SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile {
                    n: vocab,
                    weight: GemmWeight::Dense,
                },
                inputs: vec![whole(0, &tensors), whole(1, &tensors)],
                output: whole(2, &tensors),
            };
            let ir: SubtileIR = SubtileIR {
                dims: Dims::default(),
                tensors,
                num_sources: 2,
                nodes: vec![node.clone()],
                result: TensorId::from_index(2),
                // Hand-authored fixture: there is no source op list to be the
                // provenance of, so the map is empty.
                op_output: Vec::new(),
            };
            (node, ir)
        };
        let lower_at = |extent: ktir_superdsc::sdsc_abstract::QueryExtent| {
            let m = extent.graph_rows().get();
            let (_, ir) = build(m);
            // t1 is the lm_head weight; t0 is the activation source.
            let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
            let graph = scratchy_triton_splice::GraphExtent::of(&ir, extent, false)
                .map_err(SuperDscError)?;
            lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                graph,
                crate::superdsc_bake::ModelName("fixture"),
            )
            .map(|(ops, _)| ops.into_iter().map(|e| e.op_name).collect::<Vec<_>>())
        };
        let lower = |m: u32| lower_at(one_request_pair(m));
        let packed_rung_of = |w: u32, s: u32| {
            ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung(
                ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(w)
                    .expect("the fixture's width is nonzero"),
                ktir_superdsc::sdsc_abstract::RungCap::of_baked_seqs(s)
                    .expect("the fixture's request count fits a u32"),
            )
            .expect("the pair's product fits a u32")
        };
        // m>1 (prefill): the tail FOLDS — the splice's `lmlast.py` extraction (its own program,
        // over the reserved `LAST_HIDDEN_TID` staging) plus the re-lowered m=S matmul, never a
        // silent m=mq lowering of a vocab-wide matmul (the wrong-token defect the fold exists to
        // prevent). Through the door the extraction is `hidden/64` per-stick copies named after
        // the tail's own output tid (`lmlast{j}_o2`), then the m=S matmul `matmul_o2`.
        let mq = 8u32;
        let names = lower(mq).expect("the m>1 lm-head tail folds to m=S");
        assert_eq!(
            names.len() as u32,
            h / 64 + 1,
            "the fold is the per-stick copies plus the m=S matmul: {names:?}"
        );
        for (j, name) in names.iter().take(h as usize / 64).enumerate() {
            assert_eq!(
                name,
                &format!("lmlast{j}_o2"),
                "copy {j} is named after the tail's own output tid"
            );
        }
        assert_eq!(
            names.last().map(String::as_str),
            Some("matmul_o2"),
            "the fold's last program is the m=S matmul"
        );
        // ⭐ AND THE PACKED RUNG'S FOLD IS THE SAME LAW PER REQUEST — k = 2 and 3 (3 is
        // not a power of two), each at w = 4: `S · hidden/64` copies named after the
        // stick-plane row they write (`j·S + r` of the `[S, hidden]` staging), then the
        // m=S matmul. No count is special-cased: the S=1 block above is this same
        // assertion at `S = 1`, where `j·S + r` is `j` alone.
        for s in [2u32, 3] {
            let names = lower_at(packed_rung_of(4, s))
                .unwrap_or_else(|e| panic!("the packed lm-head tail folds at S = {s}: {e}"));
            let sticks = h as usize / 64;
            assert_eq!(
                names.len(),
                s as usize * sticks + 1,
                "the fold is S · hidden/64 per-stick copies plus the m=S matmul at S = {s}: {names:?}"
            );
            for (r, name) in names.iter().take(s as usize * sticks).enumerate() {
                let req = r / sticks;
                let j = r % sticks;
                assert_eq!(
                    name,
                    &format!("lmlast{}_o2", j * s as usize + req),
                    "request {req}'s copy {j} is named after the stick-plane row it writes"
                );
            }
            assert_eq!(
                names.last().map(String::as_str),
                Some("matmul_o2"),
                "the packed fold's last program is still the m=S matmul at S = {s}"
            );
        }
        // m==1 (decode): the SAME node lowers to exactly one bare matmul — the fold never fires, so
        // the decode bundle is byte-identical to the pre-fold emitter.
        assert_eq!(
            lower(1).expect("the m=1 decode lm_head lowers"),
            vec!["matmul_o2".to_string()]
        );

        // ⛔ NEGATIVE CONTROL FOR THE NAME'S OWN FACT, through the splice's own fold.
        // `lmlast` names its copies from `KtirNode::node_out_tid`, and a MISSING one must
        // REFUSE — not fall back to the program's own output, which is the reserved
        // `LAST_HIDDEN_TID` and is exactly the wrong name this test pins. Strip the fact off
        // the extraction program and the door must Err naming it.
        let (node, ir) = build(mq);
        let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        let layout = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&ir, mq),
        )
        .expect("the tail's layout mints");
        let mut programs = scratchy_triton_splice::lower_all::<
            ktir_superdsc::collective::TpWorld<1>,
            _,
        >(&node, &ir, false, one_request_of(&ir, mq))
        .expect("the splice's fold mints the tail");
        let extract = programs
            .iter_mut()
            .find(|e| e.op_name.starts_with("lmlast"))
            .expect("the tail emits an extraction program");
        extract.ktir.as_mut().expect("its KTIR").node_out_tid = None;
        let mut sym = 0i64;
        let stripped = crate::ktir_superdsc_door::lower::<ktir_superdsc::collective::TpWorld<1>>(
            extract.ktir.as_ref().unwrap(),
            &mut sym,
            Some(&layout),
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        );
        let why = match stripped {
            Err(e) => e.message,
            Ok(_) => panic!("a nameless extraction must refuse"),
        };
        assert!(
            why.contains("node_out_tid"),
            "the refusal must name the missing fact, got {why:?}"
        );

        // ⛔ NEGATIVE CONTROL FOR THE ROWS' OWN FACT, the same shape: the door takes each
        // request's answer row from `KtirNode::answer_rows` — the ONE statement — and a
        // MISSING one must REFUSE rather than re-derive `r·w + (w−1)` from the view
        // extents by dividing `mq` back apart.
        let mut programs = scratchy_triton_splice::lower_all::<
            ktir_superdsc::collective::TpWorld<1>,
            _,
        >(&node, &ir, false, one_request_of(&ir, mq))
        .expect("the splice's fold mints the tail");
        let extract = programs
            .iter_mut()
            .find(|e| e.op_name.starts_with("lmlast"))
            .expect("the tail emits an extraction program");
        extract.ktir.as_mut().expect("its KTIR").answer_rows = None;
        let mut sym = 0i64;
        let stripped = crate::ktir_superdsc_door::lower::<ktir_superdsc::collective::TpWorld<1>>(
            extract.ktir.as_ref().unwrap(),
            &mut sym,
            Some(&layout),
            &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
        );
        let why = match stripped {
            Err(e) => e.message,
            Ok(_) => panic!("a rowless extraction must refuse"),
        };
        assert!(
            why.contains("answer_rows"),
            "the refusal must name the missing fact, got {why:?}"
        );
    }

    /// ⭐ THE fp8 K-PAD RESERVES THE PADDED ROWS IN THE WEIGHT PLACEMENT. A dense fp8 weight
    /// whose logical k is not a whole 128-elem stick (gemma-4-26b's dense GeGLU DOWN: k=2112 =
    /// 16.5 sticks) has its packed retile and its worker-staged rebuild both widened to
    /// k_pad=2176 — the placement must reserve the SAME rows or the matmul's k_pad-wide tile
    /// read overruns it into the next tensor's bytes. This is the 26b decode bake's first
    /// refusal, verbatim: `t35: access offset 0B + 6127616B exceeds its placement footprint
    /// 5947392B (seg1)` — the access IS the padded extent; the footprint was the raw one.
    /// An fp16 weight of the same shape stays raw (2112 = 33 whole fp16 sticks — the pad is
    /// fp8-keyed by the producing arity-3 MatmulTile, never a width census).
    #[test]
    fn fp8_half_stick_weight_placement_reserves_the_k_pad() {
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        // The 26b dense GeGLU DOWN's own geometry: k=2112 (16.5 fp8 sticks → k_pad=2176), n=2816
        // (22 sticks, `bump_sticks_to_splittable`-inert: core_split(44,32)=22 ≥ the util floor).
        let (m, k, n) = (1u32, 2112, 2816);
        let build = |weight: GemmWeight| -> SubtileIR {
            let tensors = vec![
                TensorShape::lit(m, k), // t0 = activation
                TensorShape::lit(k, n), // t1 = W
                TensorShape::lit(1, n), // t2 = w_scale (fp8 arity-3 only)
                TensorShape::lit(m, n), // t3 = out
            ];
            let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
                tensor: TensorId::from_index(t),
                region: ts[t].whole(),
            };
            let mut inputs = vec![whole(0, &tensors), whole(1, &tensors)];
            if matches!(weight, GemmWeight::Fp8Dynamic) {
                inputs.push(whole(2, &tensors));
            }
            let node = SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile { n, weight },
                inputs,
                output: whole(3, &tensors),
            };
            SubtileIR {
                dims: Dims::default(),
                tensors,
                num_sources: 3,
                nodes: vec![node],
                result: TensorId::from_index(3),
                // Hand-authored fixture: there is no source op list to be the
                // provenance of, so the map is empty.
                op_output: Vec::new(),
            }
        };
        let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        // fp8 (arity-3): the placement reserves the PADDED extent — 2176·2816·1 B, the exact
        // bytes the matmul's tile read addresses (the refusal's access side).
        let ir = build(GemmWeight::Fp8Dynamic);
        let layout = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&ir, 1),
        )
        .expect("the fp8 layout mints");
        let p = layout.placements.get(&1).expect("the fp8 weight is placed");
        assert_eq!(
            p.size, 6_127_616,
            "k=2112 fp8 reserves k_pad=2176 rows × 2816 cols × 1 B"
        );
        // fp16 (arity-2), SAME shape: raw rows — 2112 = 33 whole fp16 sticks, no pad.
        let ir = build(GemmWeight::Dense);
        let layout = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&ir, 1),
        )
        .expect("the fp16 layout mints");
        let p = layout
            .placements
            .get(&1)
            .expect("the fp16 weight is placed");
        assert_eq!(
            p.size, 11_894_784,
            "the same shape at fp16 stays raw: 2112 rows × 2816 cols × 2 B"
        );
    }

    #[test]
    fn fp8_shared_activation_quantizes_once() {
        // granite decode emits q/k/v = gemm(normed, ·) — THREE arity-3 fp8 matmuls reading the SAME
        // activation (and gate/up = gemm(normed2, ·) — two more). The per-token activation quantize
        // (abs→amax→scale→clamp→qfp8ch) is a PURE function of the activation, independent of the
        // weight, so it is emitted ONCE and shared — the bundle's `QuantizedActivations`, threaded
        // through every program the door lowers. Two fp8 matmuls sharing t0 emit exactly ONE chain
        // (`fq_afp8_op`/`fq_qspt_op`/`fq_clip_op`) yet still TWO `fq_mm` (per-matmul matmulfp8),
        // each chain op still the FUSED form its name states — a silent revert to the unfused
        // 4-op/2-op forms must still fail below.
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        // ⛔ `n` WAS 64, WHICH IS SUB-STICK FOR fp8. An fp8 stick is 128 elems (fp16's is 64), and the
        // dxp scheduler rejects a sub-stick tile — a guard this crate enforces by construction, so the
        // lowering `Err`s before it can emit anything and this test asserted nothing about its actual
        // subject. That guard landed after the test was written, and the dead target hid it. The subject
        // — ONE shared activation quantize across two matmuls — does not depend on `n`, so `n` becomes a
        // legal fp8 width and the test measures what it is named for.
        let (k, n) = (128u32, 128u32);
        let tensors = vec![
            TensorShape::lit(1, k), // t0 = activation (m=1 decode)
            TensorShape::lit(k, n), // t1 = W1 (fp8)
            TensorShape::lit(1, n), // t2 = w_scale1
            TensorShape::lit(k, n), // t3 = W2 (fp8)
            TensorShape::lit(1, n), // t4 = w_scale2
            TensorShape::lit(1, n), // t5 = out1
            TensorShape::lit(1, n), // t6 = out2
        ];
        let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
            tensor: TensorId::from_index(t),
            region: ts[t].whole(),
        };
        let nodes = vec![
            SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile {
                    n,
                    weight: GemmWeight::Fp8Dynamic,
                },
                inputs: vec![whole(0, &tensors), whole(1, &tensors), whole(2, &tensors)],
                output: whole(5, &tensors),
            },
            SubtileNode {
                id: SubtileId::from_index(1),
                op: SubOp::MatmulTile {
                    n,
                    weight: GemmWeight::Fp8Dynamic,
                },
                // SAME activation t0, DIFFERENT weight/scale/out → the quantize of t0 must be reused.
                inputs: vec![whole(0, &tensors), whole(3, &tensors), whole(4, &tensors)],
                output: whole(6, &tensors),
            },
        ];
        let ir: SubtileIR = SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 5, // t0 activation + t1..t4 (weights + w_scales)
            nodes,
            result: TensorId::from_index(6),
            // Hand-authored fixture: there is no source op list to be the
            // provenance of, so the map is empty.
            op_output: Vec::new(),
        };
        let weight_ids: std::collections::HashSet<u32> = [1u32, 3u32].into_iter().collect();
        let (ops, _layout) = lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &weight_ids,
            ActiveCap::FULL,
            false,
            one_request_of(&ir, 1),
            crate::superdsc_bake::ModelName("fixture"),
        )
        .expect("two-fp8-matmul lowering");
        let quantizes = ops
            .iter()
            .filter(|o| o.op_name.ends_with("fq_afp8_op"))
            .count();
        assert_eq!(
            quantizes, 1,
            "the two matmuls on t0 share ONE activation quantize, got {quantizes}"
        );
        let matmuls = ops.iter().filter(|o| o.op_name.ends_with("fq_mm")).count();
        assert_eq!(
            matmuls, 2,
            "each fp8 matmul still emits its OWN matmulfp8 (weight differs), got {matmuls}"
        );
        // The FIRST chain op is shared likewise: the fused per-token scale (`fq_qspt_op` —
        // `quantscalepertokenfp8`), which subsumed the `abs` (`fq_absx_op`) that subsumed the
        // `square` (`fq_sq_op`) this test originally named.
        //
        // ⛔ AN OUT-OF-DATE NAME MAKES THIS ASSERT VACUOUS IN THE PASSING DIRECTION — it would be
        // counting zero of something that no longer exists, which is exactly how the `fq_sq_op`
        // spelling survived. So it is pinned to the op the chain ACTUALLY starts with.
        let first_chain_op = ops
            .iter()
            .filter(|o| o.op_name.ends_with("fq_qspt_op"))
            .count();
        assert_eq!(
            first_chain_op, 1,
            "the fused per-token activation scale is emitted once for the shared t0, got \
             {first_chain_op}"
        );
        // ⭐ AND THE OP IT REPLACED MUST BE GONE, so a silent revert to the 4-op chain cannot leave this
        // test green: `fq_absx_op` counting 1 and `fq_qspt_op` counting 1 would both hold if BOTH were
        // emitted, and the assert above cannot see that.
        let replaced = ops
            .iter()
            .filter(|o| {
                o.op_name.ends_with("fq_absx_op")
                    || o.op_name.ends_with("fq_amax_op")
                    || o.op_name.ends_with("fq_amaxfl_op")
                    || o.op_name.ends_with("fq_ascale_op")
            })
            .count();
        assert_eq!(
            replaced, 0,
            "the 4 ops `quantscalepertokenfp8` subsumes must no longer be emitted, got {replaced}"
        );
        // ⭐ SAME LAW FOR THE CLAMP TAIL: the fused `clip` is emitted once for the shared t0, and the `minimum`/`maximum` pair it subsumes must be gone —
        // the same vacuous-green trap, so a silent revert to the 2-op clamp cannot leave this green
        // either.
        let clip = ops
            .iter()
            .filter(|o| o.op_name.ends_with("fq_clip_op"))
            .count();
        assert_eq!(
            clip, 1,
            "the fused ±448 clamp is emitted once for the shared t0, got {clip}"
        );
        let clamp_pair = ops
            .iter()
            .filter(|o| o.op_name.ends_with("fq_chi_op") || o.op_name.ends_with("fq_cl_op"))
            .count();
        assert_eq!(
            clamp_pair, 0,
            "the 2 ops `clip` subsumes must no longer be emitted, got {clamp_pair}"
        );
    }

    /// ⭐ THE SCALARMUL WEIGHT FOLD, END TO END through the real walk — granite's own residual
    /// shape (`add(oproj · residual_multiplier, hidden)`), at the decode dims that shape runs,
    /// at an UP-multiplier: the one class the f16 floor gate permits, because `|s| >= 1` can
    /// only move a staged value away from the subnormal floor (the companion test below pins
    /// the refusal side). One lowering answers four questions at once:
    ///   * the ScalarMul is GONE from the tape (no `scalarmul` program, no registry slot);
    ///   * the fold names the PRODUCER MATMUL'S WEIGHT (t1), the recognition's own target;
    ///   * the folded node's output placement ALIASES the producer's bytes — the reader of the
    ///     scaled product reads the matmul's output buffer, which is the whole mechanism by
    ///     which an op-less node's consumers still find their data;
    ///   * the two matmuls themselves are untouched (the fold deletes exactly one program).
    #[test]
    fn the_residual_scalarmul_folds_into_the_weight_and_off_the_tape() {
        let scale = 2.0f32; // an UP-multiplier — the f16 floor gate's permitted class
        let (ir, weight_ids) = residual_chain_fixture(scale);
        let (ops, layout) = lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &weight_ids,
            ActiveCap::FULL,
            false,
            one_request_of(&ir, 1),
            crate::superdsc_bake::ModelName("fixture"),
        )
        .expect("the folded residual shape lowers");

        // (a) the ScalarMul is GONE — no program carries its name, and the walk emitted the two
        // matmuls and nothing else. ⛔ THE COUNT IS THE ANTI-VACUOUS HALF: a name filter alone
        // stays green if the splice renames the op; the total pins that exactly one program was
        // deleted by the fold.
        let scalarmul_programs = ops
            .iter()
            .filter(|o| o.op_name.contains("scalarmul"))
            .count();
        assert_eq!(
            scalarmul_programs,
            0,
            "the folded ScalarMul must not become a device program: {:?}",
            ops.iter().map(|o| &o.op_name).collect::<Vec<_>>()
        );
        assert_eq!(
            ops.len(),
            2,
            "the fold deletes exactly the ScalarMul's program — two matmuls remain: {:?}",
            ops.iter().map(|o| &o.op_name).collect::<Vec<_>>()
        );

        // (b) the fold is in the LAYOUT, naming the producer's weight (t1).
        assert_eq!(
            layout.weight_scale_folds,
            vec![(1u32, scale)],
            "the fold targets W (t1), the producer matmul's last input"
        );

        // (c) the folded node's output placement ALIASES the producer's bytes — same segment,
        // same offset, same size — which is how the consumer of the scaled product reads data
        // no op wrote. The producer placement itself is what the alias must equal, read from
        // the layout rather than restated here.
        let producer = &layout.placements[&3u32];
        let folded = &layout.placements[&4u32];
        assert_eq!(
            (folded.segment, folded.offset, folded.size),
            (producer.segment, producer.offset, producer.size),
            "the folded node's output (t3) must read the producer's bytes (t2)"
        );

        // (d) the folded scale LEFT the registry — no `[1,1]` const bind exists for it, so the
        // registry this graph's programs read holds nothing for a program that no longer is.
        assert!(
            !layout
                .scalarmul_scales
                .iter()
                .any(|s| s.to_bits() == scale.to_bits()),
            "the folded multiplier must not occupy a registry slot: {:?}",
            layout.scalarmul_scales
        );
    }

    /// ⛔ THE F16 FLOOR GATE — the SAME graph at granite's actual DOWN-multiplier refuses the
    /// fold and keeps the multiplier on the tape. The landing `f16(ws·s)` is unprovable at
    /// bake (staged ws is checkpoint data, unbounded below), and a subnormal landing sheds
    /// mantissa bits the device codec does not restore — measured on granite fp8 as a 0.29%
    /// o-side seed amplifying to 10.2% at the logits and a different answer. The refusal is
    /// the mirror of every assertion the folded test above makes:
    ///   * the ScalarMul STAYS a program — three ops, one of them the pointwise mul;
    ///   * the fold list is EMPTY — no fold the staged bytes cannot carry at full precision;
    ///   * the node's output placement is its OWN — no alias onto the producer's bytes, so
    ///     the op that exists writes the buffer its reader reads;
    ///   * the multiplier is BACK in the registry — the surviving program reads its const.
    #[test]
    fn a_downscale_fold_refuses_at_the_f16_floor_and_stays_on_the_tape() {
        let scale = 0.130_417_02f32; // granite's residual_multiplier, as it appears in the dsl
        let (ir, weight_ids) = residual_chain_fixture(scale);
        let (ops, layout) = lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &weight_ids,
            ActiveCap::FULL,
            false,
            one_request_of(&ir, 1),
            crate::superdsc_bake::ModelName("fixture"),
        )
        .expect("the refused residual shape still lowers");

        // (a) the ScalarMul STAYS — three programs, exactly one of them the pointwise mul.
        // ⛔ THE COUNT IS THE ANTI-VACUOUS HALF, same law as the folded test's.
        let scalarmul_programs = ops
            .iter()
            .filter(|o| o.op_name.contains("scalarmul"))
            .count();
        assert_eq!(
            scalarmul_programs,
            1,
            "the refused fold keeps the ScalarMul program: {:?}",
            ops.iter().map(|o| &o.op_name).collect::<Vec<_>>()
        );
        assert_eq!(
            ops.len(),
            3,
            "nothing else is deleted by a refused fold: {:?}",
            ops.iter().map(|o| &o.op_name).collect::<Vec<_>>()
        );

        // (b) the fold list is EMPTY — the gate refused the only candidate.
        assert_eq!(
            layout.weight_scale_folds,
            Vec::<(u32, f32)>::new(),
            "a down-scale fold is not admitted: {:?}",
            layout.weight_scale_folds
        );

        // (c) the node's output placement is its OWN — the reader reads the op's buffer, not
        // an alias of the producer's (the producer placement read from the layout, not
        // restated, same law as the folded test's alias assertion).
        let producer = &layout.placements[&3u32];
        let scaled = &layout.placements[&4u32];
        assert_ne!(
            (scaled.segment, scaled.offset),
            (producer.segment, producer.offset),
            "an unfolded ScalarMul must own its output placement — no alias onto the \
             producer's bytes"
        );

        // (d) the multiplier is BACK in the registry — the surviving program reads its const.
        assert!(
            layout
                .scalarmul_scales
                .iter()
                .any(|s| s.to_bits() == scale.to_bits()),
            "the refused fold's multiplier must occupy a registry slot: {:?}",
            layout.scalarmul_scales
        );
    }

    /// granite's residual chain at decode dims, at whatever multiplier the caller pins:
    /// `t5 = (t0·t1)·s + …` — a matmul into a ScalarMul into a second matmul, with the two
    /// weights as sources. Both f16-floor tests lower this one fixture; only the scale
    /// differs, so the folded and refused shapes cannot drift apart.
    fn residual_chain_fixture(
        scale: f32,
    ) -> (
        scratchy_subtile::subtile_ir::SubtileIR,
        std::collections::HashSet<u32>,
    ) {
        use scratchy_subtile::lower::GemmWeight;
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        // granite-3.1-2b decode: hidden 2048, o_proj [2048, 2048] at m=1.
        let (m, k, n) = (1u32, 2048u32, 2048u32);
        // ⛔ SOURCES ARE `0..num_sources` — the caller-filled prefix, so the two weights sit at
        // t1/t2 and every produced tensor follows them.
        let tensors = vec![
            TensorShape::lit(m, k), // t0 = x (activation source)
            TensorShape::lit(k, n), // t1 = W (weight source)
            TensorShape::lit(k, n), // t2 = W2 (the consumer's own weight)
            TensorShape::lit(m, n), // t3 = x·W
            TensorShape::lit(m, n), // t4 = (x·W)·s — folded away, or kept by the gate
            TensorShape::lit(m, n), // t5 = the residual add's output
        ];
        let whole = |t: usize| TensorRegion {
            tensor: TensorId::from_index(t),
            region: tensors[t].whole(),
        };
        let nodes = vec![
            SubtileNode {
                id: SubtileId::from_index(0),
                op: SubOp::MatmulTile {
                    n,
                    weight: GemmWeight::Dense,
                },
                inputs: vec![whole(0), whole(1)],
                output: whole(3),
            },
            SubtileNode {
                id: SubtileId::from_index(1),
                op: SubOp::ScalarMul { scale },
                inputs: vec![whole(3)],
                output: whole(4),
            },
            SubtileNode {
                id: SubtileId::from_index(2),
                op: SubOp::MatmulTile {
                    n,
                    weight: GemmWeight::Dense,
                },
                inputs: vec![whole(4), whole(2)],
                output: whole(5),
            },
        ];
        let ir = scratchy_subtile::subtile_ir::SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 3,
            nodes,
            result: TensorId::from_index(5),
            // Hand-authored fixture: there is no source op list to be the provenance of.
            op_output: Vec::new(),
        };
        (ir, [1u32, 2u32].into_iter().collect())
    }

    /// A projection into a per-head view of `heads` heads, read by a pointwise op as a per-head
    /// norm reads it: `t4 = silu(view(t0·t1))`, the view `[2, 256] → [2·heads, 256/heads]`, the
    /// weight a source. With `view` false, the same program with the view deleted: the pointwise
    /// op reads the projection, into a result of the projection's own extents, and t3 is declared
    /// and never written.
    fn per_head_view_fixture(
        heads: u32,
        view: bool,
    ) -> (
        scratchy_subtile::subtile_ir::SubtileIR,
        std::collections::HashSet<u32>,
    ) {
        use scratchy_subtile::lower::GemmWeight;
        use scratchy_subtile::subtile_ir::{
            EwKind, RowScale, SubOp, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        let (m, k, n) = (2u32, 256u32, 256u32);
        let hd = n / heads;
        let tensors = vec![
            TensorShape::lit(m, k),          // t0 = x
            TensorShape::lit(k, n),          // t1 = W
            TensorShape::lit(m, n),          // t2 = x·W
            TensorShape::lit(m * heads, hd), // t3 = the per-head view of t2
            TensorShape::lit(m * heads, hd), // t4 = silu of the view
        ];
        let whole = |t: usize| TensorRegion {
            tensor: TensorId::from_index(t),
            region: tensors[t].whole(),
        };
        let projection = SubtileNode {
            id: SubtileId::from_index(0),
            op: SubOp::MatmulTile {
                n,
                weight: GemmWeight::Dense,
            },
            inputs: vec![whole(0), whole(1)],
            output: whole(2),
        };
        let reader = |id: usize, operand: usize| SubtileNode {
            id: SubtileId::from_index(id),
            op: SubOp::Elementwise(EwKind::Silu),
            inputs: vec![whole(operand)],
            output: whole(4),
        };
        let nodes = match view {
            true => vec![
                projection,
                SubtileNode {
                    id: SubtileId::from_index(1),
                    op: SubOp::Reshape {
                        rows: RowScale::Times(std::num::NonZeroU32::new(heads).expect("a head")),
                        cols: hd,
                    },
                    inputs: vec![whole(2)],
                    output: whole(3),
                },
                reader(2, 3),
            ],
            false => vec![projection, reader(1, 2)],
        };
        let ir = scratchy_subtile::subtile_ir::SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 2,
            nodes,
            result: TensorId::from_index(4),
            // Hand-authored fixture: there is no source op list to be the provenance of.
            op_output: Vec::new(),
        };
        (ir, [1u32].into_iter().collect())
    }

    /// ⭐ A RESHAPE THAT CHANGES NO EXTENT EMITS NO COPY, through the real walk. A per-head view
    /// of ONE head keeps its operand's rows and cols, so it is no program: the walk emits exactly
    /// the programs of the same IR with the view deleted, and the view's output placement IS the
    /// projection's bytes, which the pointwise op reads. Its neighbour, the same view of TWO
    /// heads, changes the rows: it stays the RESTICKIFY program, over a placement of its own.
    #[test]
    fn a_reshape_that_changes_no_extent_is_no_program_and_its_operands_bytes() {
        let lower = |heads: u32, view: bool| {
            let (ir, weight_ids) = per_head_view_fixture(heads, view);
            lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_request_of(&ir, 2),
                crate::superdsc_bake::ModelName("fixture"),
            )
            .expect("a per-head view lowers")
        };
        let names = |ops: &[EmittedOp<ktir_superdsc::collective::TpWorld<1>>]| {
            ops.iter().map(|o| o.op_name.clone()).collect::<Vec<_>>()
        };
        let bytes = |layout: &BundleLayout, t: u32| {
            let p = &layout.placements[&t];
            (p.segment, p.offset, p.size)
        };

        let (ops, layout) = lower(1, true);
        let (deleted, _) = lower(1, false);
        assert_eq!(
            names(&ops),
            names(&deleted),
            "one head: the view is no program, so the walk is the walk without it"
        );
        assert_eq!(
            bytes(&layout, 3),
            bytes(&layout, 2),
            "one head: the view's output (t3) is the projection's bytes (t2)"
        );

        let (ops, layout) = lower(2, true);
        assert!(
            ops.len() > deleted.len(),
            "two heads: the view re-lays its rows, so it is programs of its own: {:?}",
            names(&ops)
        );
        let at = |t: u32| {
            let (segment, offset, _) = bytes(&layout, t);
            (segment, offset)
        };
        assert_ne!(at(3), at(2), "two heads: the view writes bytes of its own");
    }

    #[test]
    fn matmul_cost_split_fills_cores() {
        // sdsc_bmm_autoBuffer.json: M=384, N=384, K=64, batch=16 → must use 32 cores.
        let s = matmul_cost_split(16, 384, 384, 64, 32);
        assert_eq!(s.cores(), 32, "matmul split must fill 32 cores: {s:?}");
    }

    #[test]
    fn assemble_matmul_serializes_and_fills_cores() {
        // bmm 384×384×64 batch16 fits LX (576 KiB < 1.6 MiB) → time=1 EmittedOp.
        let emitted = assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
            "MatMul_0",
            384,
            384,
            64,
            16,
            &rb("act", 384, 64),
            &Stk::<KernelTag>::kernel(64, 384, "wt"),
            &rb("out", 384, 384),
            None,
        )
        .expect("assemble_matmul builds");
        assert_eq!(emitted.time, 1, "bmm must NOT time-tile (fits LX)");
        let op = emitted.dsc();
        // numWkSlices product = 32 cores.
        let prod: u32 = op.work.dims().map(|(_, s)| s).product();
        assert_eq!(prod, 32, "matmul must use 32 cores: {:?}", op.work);
        // serializes to JSON with the mandatory trailing-underscore keys.
        let j = serde_json::to_string(op).expect("SuperDSC serializes");
        assert!(j.contains("\"coreFoldProp_\""), "coreFoldProp_ present");
        assert!(j.contains("\"numWkSlicesPerDim_\""));
        assert!(j.contains("\"batchmatmul\""), "batch>1 → batchmatmul");
        assert!(j.contains("\"SEN169_FP16\""));
        // time=1 op is NOT symbolic — no isStartAddrSymbolic_, addresses concrete.
        assert!(
            !j.contains("isStartAddrSymbolic_"),
            "time=1 op stays concrete-addr"
        );
        // per-core stage dims = full / split.
        let dsc = &op.dscs_["MatMul_0"];
        assert_eq!(op.work.cores(), 32);
        assert_eq!(dsc.computeOp_[0].exUnit.as_str(), "pt");
    }

    // dxp's bundle renderer: the dump's (`superdsc-dump`), which links deeptools-rs.
    #[cfg(feature = "superdsc-dump")]
    #[test]
    fn bundle_mlir_emits_execute() {
        // The flat (all-time=1) bundle.mlir is byte-identical to the historical form.
        let b = dxp_frontend::input::bundle_mlir(&["sdsc_0.json".to_string()]);
        assert!(b.contains("func.func @sdsc_bundle()"));
        assert!(b.contains("sdscbundle.sdsc_execute () {sdsc_filename=\"sdsc_0.json\"}"));
        // A time=1 EmittedOp routes through emit_bundle_mlir → the SAME flat body.
        let emitted = assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
            "MatMul_0",
            384,
            384,
            64,
            16,
            &rb("act", 384, 64),
            &Stk::<KernelTag>::kernel(64, 384, "wt"),
            &rb("out", 384, 384),
            None,
        )
        .expect("assemble_matmul builds");
        let via_emitted = emit_bundle_mlir(&[emitted]);
        assert_eq!(
            via_emitted,
            dxp_frontend::input::bundle_mlir(&["sdsc_0.json".to_string()]),
            "an all-time=1 bundle.mlir must be byte-identical to the historical flat form"
        );
        assert!(!via_emitted.contains("scf.for"));
    }

    // Renders through `emit_bundle_mlir`, the dump's (`superdsc-dump`), which links deeptools-rs.
    #[cfg(feature = "superdsc-dump")]
    #[test]
    fn tiled_matmul_concrete_unrolls() {
        // A `y`-batched matmul keeps the frontend's LX-fit time trips, and the
        // only one the build admits contracts ONE stick (`matmul_opspec_split`'s refusal). So this is
        // the card-validated batched form of the (ii) bmm, `in = 64` at 16 kernel batches, widened in N
        // until its per-core kernel slab (`in · out · batch`) overflows LX: at most 32 cores leave
        // every core ≥ 1024 `out` columns, 2 MiB of kernel. The same shape UNBATCHED is handed to dxp
        // whole, in one descriptor, which this asserts first.
        let (m, n, k, batch) = (64, 32768, 64, 16);
        let whole = assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
            "matmul_o7",
            m,
            n,
            k,
            1,
            &rb("a", m, k),
            &Stk::<KernelTag>::kernel(k as usize, n as usize, "w"),
            &rb("o", m, n),
            None,
        )
        .expect("assemble_matmul builds");
        assert_eq!(whole.time, 1, "an unbatched fp16 matmul is staged by dxp");
        // The shape this test drove before the refusal, 64×16384×2048 at two kernel batches: a
        // 32-stick contraction under a `y` batch, the form measured incoherent on granite-3.1-8b.
        // It is a build error now, and the error names why.
        let refused = ktir_superdsc::ir::bridge::tiled_op_sdsc_op::try_assemble_matmul_seeded::<
            ktir_superdsc::collective::TpWorld<1>,
        >(
            "matmul_o7",
            ktir_superdsc::sdsc_abstract::MatM::of_token_rows(64),
            ktir_superdsc::sdsc_abstract::MatN::of_out_features(16384),
            ktir_superdsc::sdsc_abstract::MatK::of_in_features(2048),
            2,
            &rb("a", 64, 2048),
            &Stk::<KernelTag>::kernel(2048, 16384, "w"),
            &rb("o", 64, 16384),
            &mut 0,
            None,
        )
        .err()
        .expect("a y-batched multi-stick contraction must be refused");
        assert!(
            refused.contains(
                "a y-batched (batch 2) shared-kernel matmul contracts 2048 elements, 32 sticks"
            ) && refused.contains("card-validated only at a one-stick contraction"),
            "the refusal names the shape and the reason: {refused}"
        );
        let emitted = assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
            "matmul_o7",
            m,
            n,
            k,
            batch,
            &rb("a", m, k),
            &Stk::<KernelTag>::kernel(k as usize, n as usize, "w"),
            &rb("o", m, n),
            None,
        )
        .expect("assemble_matmul builds");
        let n = emitted.time;
        assert!(n > 1, "this matmul must time-tile, got time={n}");
        // (ii) the divided per-time `out` shows up in N_ / ss_ (per-core out_per_time).
        let split_out = emitted
            .dsc()
            .work
            .slices(ktir_superdsc::wire::Dim::Out)
            .unwrap_or(1);
        let per_core_out_per_time = emitted
            .dsc()
            .n()
            .get(ktir_superdsc::wire::Dim::Out)
            .expect("a matmul's out")
            / split_out;
        assert_eq!(
            per_core_out_per_time % 64,
            0,
            "per-time per-core out must be 64-aligned"
        );
        // (iv) CONCRETE-UNROLL: bundle.mlir has N flat executes, NO scf.for / symbols;
        //      the SdscOp JSON is concrete (NOT isStartAddrSymbolic_), and trips differ.
        let mlir = emit_bundle_mlir(&[emitted.shallow_copy()]);
        assert!(
            !mlir.contains("scf.for"),
            "concrete-unroll has no scf.for:\n{mlir}"
        );
        assert!(
            !mlir.contains("affine.apply"),
            "concrete-unroll has no affine.apply"
        );
        assert!(
            !mlir.contains("symbol_ids"),
            "concrete-unroll has no symbol_ids"
        );
        assert_eq!(
            mlir.matches("sdscbundle.sdsc_execute").count() as u32,
            n,
            "one flat execute per trip"
        );
        let trips = concrete_trips(&emitted);
        assert_eq!(trips.len() as u32, n);
        let j0 = serde_json::to_string(&trips[0]).unwrap();
        assert!(
            !j0.contains("isStartAddrSymbolic_"),
            "trip json is concrete, not symbolic"
        );
        assert!(
            j0.contains("{\"factor_\":1,\"label_\":\"time\"}"),
            "sdscFoldProps_ time stays 1"
        );
        assert_ne!(
            j0,
            serde_json::to_string(&trips[1]).unwrap(),
            "trips differ (bumped addrs)"
        );
    }

    #[test]
    fn stick_count_ceils() {
        assert_eq!(stick_count(64), 1);
        assert_eq!(stick_count(65), 2);
        assert_eq!(stick_count(384), 6);
    }

    // ── RUNG-2 LOCK: the matmul work-division is df-aware. An fp8 (128-lane) matmul
    // MUST split its N/K by the 128-stick basis, NOT fp16's 64 — a 64-granular split
    // hands a core a sub-128 slice, the exact `L3DlOpsScheduler:1070 multiple-of-stick`
    // DtException the fp8 bake used to hit. This guard is fail-first: reverting
    // `stick_basis`/`matmul_split_map` to a hardcoded 64 makes it RED. ──
    #[test]
    fn matmul_split_is_df_aware_fp8_128() {
        // N=512: fp16 ⇒ 512/64 = 8 sticks (can split ≤8 ways); fp8 ⇒ 512/128 = 4 sticks.
        // The fp8 split must therefore be COARSER (≤4), never the fp16 8. The `::<Fp8>` type
        // param — not a runtime flag — is what sources the 128 basis onto the dims.
        let dims_f16 = matmul_dims::<Fp16>(
            ktir_superdsc::extent::Extent::lit(1),
            &StickExtent::<Fp16>::new(512).unwrap(),
            &StickExtent::<Fp16>::new(256).unwrap(),
            1,
        );
        let dims_f8 = matmul_dims::<Fp8>(
            ktir_superdsc::extent::Extent::lit(1),
            &StickExtent::<Fp8>::new(512).unwrap(),
            &StickExtent::<Fp8>::new(256).unwrap(),
            1,
        );
        let s_f16 = matmul_split_map(
            &dims_f16,
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
        );
        let s_f8 = matmul_split_map(
            &dims_f8,
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
        );
        let out16 = s_f16.of_dim(ktir_superdsc::wire::Dim::Out);
        let out8 = s_f8.of_dim(ktir_superdsc::wire::Dim::Out);
        assert!(
            out16 <= 8,
            "fp16 out split bounded by 8 sticks, got {out16}"
        );
        assert!(
            out8 <= 4,
            "fp8 out split MUST be bounded by 4 (128-)sticks, got {out8}"
        );
        // The fp8 per-core `out` extent is a whole 128-stick multiple (never sub-stick).
        assert_eq!(
            512u32 / out8.max(1) % 128,
            0,
            "fp8 per-core out must be 128-aligned"
        );
    }

    #[test]
    fn workplan_rejects_substick_fp8_split() {
        // A hand-crafted over-split of an fp8 stick dim (2 sticks, split 4 ways) must be a
        // typed `Err` at emit (WorkPlan::divide stick clause, stick_basis=128), NOT an
        // on-card DtException. The SAME split of a fp16 dim (more 64-sticks) is legal.
        let over = |dim: ktir_superdsc::wire::Dim, _: u32| {
            ktir_superdsc::work_split::Splits::NONE.with(dim, 4)
        };
        let fp8_dim = vec![ItDim {
            dim: ktir_superdsc::wire::Dim::Out,
            size: ktir_superdsc::extent::Extent::lit(256),
            is_reduction: false,
            is_stick: true,
            df: Df::Fp8,
        }];
        let err = WorkPlan::divide(
            &fp8_dim,
            ktir_superdsc::superdsc_opspec::CoreBudget::whole(),
            |d, c| over(d[0].dim, c),
        );
        assert!(
            err.is_err(),
            "fp8 256 (=2×128 sticks) split 4 ways must be Err (sub-stick), got {err:?}"
        );
        // fp16 256 = 4×64 sticks ⇒ split 4 ways is exactly 1 stick/core ⇒ Ok.
        let fp16_dim = vec![ItDim {
            dim: ktir_superdsc::wire::Dim::Out,
            size: ktir_superdsc::extent::Extent::lit(256),
            is_reduction: false,
            is_stick: true,
            df: Df::Fp16,
        }];
        let ok = WorkPlan::divide(
            &fp16_dim,
            ktir_superdsc::superdsc_opspec::CoreBudget::whole(),
            |d, c| over(d[0].dim, c),
        );
        assert!(
            ok.is_ok(),
            "fp16 256 (=4×64 sticks) split 4 ways is 1 stick/core, must be Ok, got {ok:?}"
        );
    }

    #[test]
    fn matmul_split_fp16_byte_identical_to_stick_count() {
        // The dense (fp16) path must be UNCHANGED by the df-aware refactor: for any N the
        // `out` split equals the pre-refactor `stick_count`(÷64)-based split. (Inert-at-fp16
        // is the rung invariant — only fp8 emission changes.)
        for &n in &[64u32, 128, 256, 384, 512, 2048, 5504] {
            let dims = matmul_dims::<Fp16>(
                ktir_superdsc::extent::Extent::lit(1),
                &StickExtent::<Fp16>::new(n).unwrap(),
                &StickExtent::<Fp16>::new(64).unwrap(),
                1,
            );
            let split = matmul_split_map(
                &dims,
                <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
            )
            .of_dim(ktir_superdsc::wire::Dim::Out);
            let expected = core_split(
                stick_count(n),
                <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
            );
            assert_eq!(
                split, expected,
                "fp16 out split for N={n} must match stick_count-based split"
            );
        }
    }

    // SEN169_FP16 (1-6-9, bias 31) encode — the device's NATIVE fp16, NOT IEEE (1-5-10). Feeding IEEE
    // bits is silently mis-read by the device (1.0→IEEE 0x3C00→SEN169 0.5; 1/576→SEN169 ≈1e-6) — the
    // ~14× rmsnorm scale bug. Anchored to the SFP const table's ground truth (plus1=0x3E00,
    // minus1=0xBE00) + the exp-field/bias/packing points that were wrong in that bug. Concrete
    // machine-check (the float encoder is the ALU leaf; Kani/CBMC over-approximates its libm log2).
    #[test]
    fn sen169_encode_anchors() {
        assert_eq!(sen169_bits(1.0), 0x3E00); // 2^0 ⇒ exp field 31 (bias-31), mantissa 0
        assert_eq!(sen169_bits(-1.0), 0xBE00); // sign bit + plus1
        assert_eq!(sen169_bits(2.0), 0x4000); // 2^1 ⇒ exp field 32
        assert_eq!(sen169_bits(0.5), 0x3C00); // 2^-1 ⇒ exp field 30
        assert_eq!(sen169_bits(0.0), 0); // zero
        assert_ne!(sen169_bits(1.0), 0x3C00); // NOT IEEE-f16 1.0 (0x3C00) — the mismatch that WAS the bug
    }

    // ⭐ THE WIRING IS A REGISTRY, NOT A PLACEMENT. The old ladder MEASURED this exact wall: the
    // 26b MoE under the fp8 preset wired fine through the BANKED re-rolled bake, then panicked in
    // `graph_wiring` on a throwaway `compute_bundle_layout(&[])` layout nobody read — the unrolled
    // graph has no layer classes, so its budget pass can only refuse any weight segment past one
    // 16 GiB region. This pins BOTH sides of the law on one fixture: the placement pass REFUSES
    // (the budget law lives there and stays), and the wiring SUCCEEDS with the registry intact.
    #[test]
    fn the_wiring_is_a_registry_not_a_placement() {
        use scratchy_subtile::subtile_ir::{
            SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
        };
        // One weight at 32 GiB — 2× the one-region cap, un-movable by the tail spill (no slot is
        // 16 GiB wide): 268,435,456 rows × 64 cols × 2 B = 34,359,738,368 B.
        let tensors = vec![
            TensorShape::lit(268_435_456, 64), // t0 = the over-cap weight (an unused source still packs)
            TensorShape::lit(1, 64),           // t1 = activation
            TensorShape::lit(1, 64),           // t2 = out
        ];
        let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
            tensor: TensorId::from_index(t),
            region: ts[t].whole(),
        };
        let node = SubtileNode {
            id: SubtileId::from_index(0),
            op: SubOp::ScalarMul { scale: 2.0 },
            inputs: vec![whole(1, &tensors)],
            output: whole(2, &tensors),
        };
        let ir: SubtileIR = SubtileIR {
            dims: Dims::default(),
            tensors,
            num_sources: 2,
            nodes: vec![node],
            result: TensorId::from_index(2),
            op_output: Vec::new(),
        };
        let weight_ids: std::collections::HashSet<u32> = [0u32].into_iter().collect();
        // The budget pass refuses the same fixture the wiring accepts — on the UNROLLED graph,
        // with no layer classes, an over-cap weight segment is un-bankable and un-spillable.
        let err = compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            scratchy_triton_splice::PagedRows::Sequence,
            &[],
            &Default::default(),
            one_request_of(&ir, 1),
        )
        .expect_err("the placement pass is the budget law and must refuse 32 GiB in seg1");
        assert!(
            err.0.contains("one device region can hold"),
            "the refusal is the region-cap law, not some other defect: {err:?}"
        );
        // The wiring builds NO placement — it reads only the registries — so the same fixture
        // wires, and the scalar registry it carries is the pure walk's content.
        let wiring = crate::lower_subtile_tape_to_ktir::graph_wiring::<
            ktir_superdsc::collective::TpWorld<1>,
            _,
        >(
            &ir,
            &crate::routed_block::RoutedBlocks::default(),
            &weight_ids,
            ActiveCap::FULL,
            scratchy_triton_splice::PagedRows::Sequence,
            one_request_of(&ir, 1),
        )
        .expect("the wiring is a registry and never runs the budget pass");
        assert_eq!(
            wiring.scalarmul_scales,
            vec![2.0],
            "the registry-only layout carries the node walk's scales"
        );
        assert_eq!(wiring.nodes.len(), 1, "the ScalarMul node still lowers");
    }

    /// ⭐ THE MINTING BODY, hand-stated — the walk-unit miniature of the spliced bodies that
    /// mint: two parameter loads, one UNSTORED `arith.addf` whose result the terminal consumes
    /// (an intermediate by the walk's own definition — this is exactly mint site 1's shape),
    /// and one stored `arith.mulf` terminal.
    ///
    /// Hand-stated rather than spliced because no family the splice lowers at main leaves an
    /// unstored classified result: the fused chains (silu, gelu, rmsnorm) fold their interiors
    /// into one terminal, so their door arms mint nothing. The mint is reached by the bodies
    /// that carry cross-op results — #717's attention through the whole-function door, and the
    /// parked rope program that hit this on the card — and this body is their two-op
    /// miniature, stated from the same op kinds the walk really reads (the `zz_` roster's law).
    fn minting_program(
        a: u32,
        b: u32,
        out: u32,
        name: &'static str,
    ) -> ktir_superdsc::ktir_node::KtirNode {
        use ktir_core::arena::Arena;
        use ktir_core::attrkey::AttrKey;
        use ktir_core::dtypes::DType;
        use ktir_core::ir::{Attr, IRFunction, Operation, Ssa};
        use ktir_core::irtype::IrType;
        use ktir_core::opkind::OpKind;
        use ktir_superdsc::ktir_node::{BufferId, Elementwise, KtirNode, Program};
        let arena: &'static Arena = Arena::global();
        let shape = |op: Operation<'static>, r: i64, c: i64| {
            op.with_attr(arena, AttrKey::Shape, Attr::IntList(arena.ints(vec![r, c])))
                .with_attr(arena, AttrKey::Dtype, Attr::Dtype(DType::F16))
        };
        // The unstored add's result is a MINTED intermediate, so it states a 2-D tensor
        // type — the footprint the walk's minted buffer is sized from (the same law the
        // `zz_` roster's unstored matmuls follow).
        let ty = |r: i64, c: i64| {
            Some(IrType::Tensor {
                dims: arena.ints(vec![r, c]),
                elem: DType::F16,
            })
        };
        // Parameters: a, b, out — the node's operand prefix, output LAST (the splice's own
        // `default_bindings` law, so the fixture states the real binding order).
        let (p_a, p_b, p_out) = (Ssa(0), Ssa(1), Ssa(2));
        let zero = Ssa(3);
        let (v_a, t_a, val_a) = (Ssa(4), Ssa(5), Ssa(6));
        let (v_b, t_b, val_b) = (Ssa(7), Ssa(8), Ssa(9));
        let (sum, prod, v_o, t_o) = (Ssa(10), Ssa(11), Ssa(12), Ssa(13));
        let ops = vec![
            Operation::new(arena, Some(zero), OpKind::ArithConstant, &[]).with_attr(
                arena,
                AttrKey::Value,
                Attr::Int(0),
            ),
            shape(
                Operation::new(arena, Some(v_a), OpKind::KtdpConstructMemoryView, &[p_a]),
                8,
                64,
            ),
            shape(
                Operation::new(
                    arena,
                    Some(t_a),
                    OpKind::KtdpConstructAccessTile,
                    &[v_a, zero, zero],
                ),
                8,
                64,
            ),
            shape(
                Operation::new(arena, Some(val_a), OpKind::KtdpLoad, &[t_a]),
                8,
                64,
            ),
            shape(
                Operation::new(arena, Some(v_b), OpKind::KtdpConstructMemoryView, &[p_b]),
                8,
                64,
            ),
            shape(
                Operation::new(
                    arena,
                    Some(t_b),
                    OpKind::KtdpConstructAccessTile,
                    &[v_b, zero, zero],
                ),
                8,
                64,
            ),
            shape(
                Operation::new(arena, Some(val_b), OpKind::KtdpLoad, &[t_b]),
                8,
                64,
            ),
            // ⭐ THE INTERMEDIATE: `a + b` is consumed by the mul below and stored NOWHERE.
            {
                let mut op = shape(
                    Operation::new(arena, Some(sum), OpKind::ArithAddf, &[val_a, val_b]),
                    8,
                    64,
                );
                op.result_type = ty(8, 64);
                op
            },
            shape(
                Operation::new(arena, Some(v_o), OpKind::KtdpConstructMemoryView, &[p_out]),
                8,
                64,
            ),
            shape(
                Operation::new(
                    arena,
                    Some(t_o),
                    OpKind::KtdpConstructAccessTile,
                    &[v_o, zero, zero],
                ),
                8,
                64,
            ),
            shape(
                Operation::new(arena, Some(prod), OpKind::ArithMulf, &[sum, val_b]),
                8,
                64,
            ),
            Operation::new(arena, None, OpKind::KtdpStore, &[prod, t_o]),
        ];
        KtirNode {
            func: IRFunction {
                name,
                arguments: arena.args(vec![
                    (p_a, IrType::Index),
                    (p_b, IrType::Index),
                    (p_out, IrType::Index),
                ]),
                operations: arena.ops(ops),
                grid: (1, 1, 1),
                return_type: None,
            },
            program: Program::Elementwise(Elementwise::Mul),
            bindings: vec![BufferId::new(a), BufferId::new(b), BufferId::new(out)],
            mask: None,
            node_out_tid: None,
            answer_rows: None,
            values: None,
            minted: Default::default(),
            lx_plan: Default::default(),
        }
    }

    /// The two-node bundle's shared layout: six placements `t0..t5` — node A binds
    /// `t0, t1` and writes `t4`, node B binds `t2, t3` and writes `t5`. The `ids` row per
    /// placement is what `compute_bundle_layout` derives; stated here the same way so the
    /// bake's synthetic-identity lookup sees the same table the real layout builds.
    fn two_node_layout() -> ktir_superdsc::placement::BundleLayout {
        use ktir_superdsc::placement::{BundleLayout, SegRole, TensorPlacement};
        let mut l = BundleLayout::default();
        for tid in 0..6u32 {
            l.ids.borrow_mut().insert(
                ktir_superdsc::place::act_name(tid),
                ktir_superdsc::place::PlaceId::Act(tid),
            );
            l.placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role: SegRole::Activation,
                    segment: 0,
                    bank: 0,
                    offset: FlitOffset::mint(u64::from(tid) * 0x10000),
                    size: 8 * 64 * 2,
                },
            );
        }
        // The placement high-water of seg0, as `compute_bundle_layout` states it — the bake's
        // address check reads this, so a hand-stated layout states it too.
        l.segment_bytes[0] = 6 * 0x10000;
        l
    }

    /// ⭐⭐ THE CARD P0 OF 2026-10-20, AS A TEST — two whole-function nodes in ONE bundle, and
    /// every intermediate mint must stay above every placement in it.
    ///
    /// The mint used to be seeded per NODE off that node's own bindings. Node A below
    /// (bindings `t0, t1, t4`) therefore minted from `t5` — node B's output, a real placement —
    /// and on the card, granite-2b fp16 refused at `load_model` with "1310 placements collapse
    /// to 1214 distinct ids — t454 … t549 appear more than once" (96 silent aliases per rope
    /// program, each landing on another node's placement exactly as node A's first mint lands
    /// on `t5` here). The bundle-unique cursor (`BundleLayout::take_inter_tid`) mints strictly
    /// above every placement instead, and this is the two-node shape that made the per-node
    /// seed collide.
    ///
    /// ⛔ FAILS WITHOUT THE FIX BY CONSTRUCTION: node A's first mint lands on `t5` — a real
    /// placement — so `bake_layout`'s duplicate-id refusal fires (and the distinctness assert
    /// below would fire even without it).
    #[test]
    fn two_whole_function_nodes_in_one_bundle_mint_above_every_placement() {
        let layout = two_node_layout();
        // The seed's own filter: reserved tids (the const tables sit near `u32::MAX`) are
        // skipped by the max, never walked into.
        let max_real = layout
            .placements
            .keys()
            .copied()
            .filter(|t| !ktir_superdsc::reserved_tids::is_reserved(*t))
            .max()
            .expect("the layout places its tensors");

        // THE NODES the walk lowers — one instance each, because each pass borrows the same
        // emitted program's KTIR (the splice-runs-once shape; a fresh instance per pass is
        // the defect the replay assert below refuses).
        let programs = [
            minting_program(0, 1, 4, "mint_a"),
            minting_program(2, 3, 5, "mint_b"),
        ];
        // One full walk pass over the shared layout, in node order — the declare pass's own
        // shape, which the real pass repeats verbatim.
        let pass = |layout: &ktir_superdsc::placement::BundleLayout| {
            for k in &programs {
                let mut syms = 0i64;
                ktir_superdsc::emit::whole_function::lower_function::<
                    ktir_superdsc::collective::TpWorld<1>,
                >(
                    k,
                    Some(layout),
                    &mut syms,
                    None,
                    &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
                )
                .expect("the walk lowers the minting program");
            }
        };

        // THE DECLARE PASS, then the real one — the same two lowerings every rung runs over
        // the ONE shared plan.
        pass(&layout);
        let synth_before = layout.synth.borrow().len();
        assert!(
            synth_before >= 2,
            "each node minted at least one intermediate — the fixture no longer exercises \
             the mint ({} minted)",
            synth_before
        );
        // THE REAL PASS REPLAYS: no fresh synthetics, or the body's snapshot would lack them
        // (the DMA-past-the-segment defect the declare pass exists to prevent). This is the
        // replay record's own law — a mint keyed on the SSA value, confirmed by the layout
        // before it is trusted — without which the second pass would mint beside the first
        // pass's buffers instead of on them.
        pass(&layout);
        assert_eq!(
            layout.synth.borrow().len(),
            synth_before,
            "the second lowering minted fresh synthetics — the declare/real name agreement broke"
        );
        // And every mint sat strictly above every real placement (max_real = t5 here): the
        // cursor moved past the placements, never through them.
        assert!(
            layout.inter_cursor.get().is_some_and(|c| c > max_real),
            "the mint cursor {:?} did not advance past the highest placement t{max_real}",
            layout.inter_cursor.get()
        );

        // THE BAKE — the runtime's own law (`Executor::load`'s duplicate refusal), at build
        // time: all place ids distinct.
        let baked = bake_layout(&layout);
        let mut seen = std::collections::BTreeSet::new();
        assert!(
            baked.places.iter().all(|p| seen.insert(p.id)),
            "two placements share an identity — the exact card refusal this test pins"
        );
    }

    /// A sharded bundle's sends, as the loader reads them off the BAKED layout, at every world and
    /// under BOTH settles: one consume (and its send) per (collective, rank). At the prefill settle
    /// the splitting width's forward is a reduce-scatter and its gather — the scatter's send reads
    /// the partial, one peer's block of it per peer (`TpConsume::send_fragment`, all peers
    /// equal-sized), at the operand's placement into the SENDER'S OWN block of the window, cut 0;
    /// the gather's send reads the scatter's output whole, into the sender's own block of cut 1.
    /// At the decode settle it is one all-reduce — the send reads the partial whole into the
    /// sender's own block of cut 0. A layout that lost the window refuses by name, the bake's gate.
    #[test]
    fn a_baked_send_reads_the_partial_into_its_senders_block() {
        use crate::bundle_code::collective::{CollectiveKind, Rank, Tp, TpWorld, WindowCut, World};
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use crate::tp_plan::{SPYRE_DECODE_SETTLE, SPYRE_PREFILL_SETTLE, tp_bake};
        use ktir_superdsc::ktir_node::ActiveCap;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::lower_region;
        use scratchy_subtile::tensor_parallel::PartialSettle;

        fn check<T: Tp>(settle: PartialSettle) {
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), settle).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_request_of(&ir, 1),
                crate::superdsc_bake::ModelName("fixture"),
            )
            .unwrap();
            // The card path's groups: one per `launch_index` entry, as `into_code` assembles them.
            let groups: Vec<bundle::LaunchGroup<'static, T>> =
                launch_index(&ops, FoldGrouping::Split)
                    .into_iter()
                    .map(|kv| bundle::LaunchGroup {
                        kv,
                        ..Default::default()
                    })
                    .collect();
            let baked = bake_layout(&layout);
            let sends = bundle::collective::sends(&baked, &groups).unwrap();
            let expected = match settle {
                PartialSettle::ScatterGather => 2 * <T as World>::RANKS as usize,
                // The all-reduce's sends follow its pairwise rounds: one per (rank, round).
                PartialSettle::AllReduce => {
                    <T as World>::RANKS as usize * T::PAIRWISE_ROUNDS as usize
                }
            };
            assert_eq!(
                sends.len(),
                expected,
                "one consume (and its send) per (collective, rank) at {settle:?}"
            );
            for s in &sends {
                let consume = groups[s.group].kv.tp.unwrap();
                let me = consume.plays_at;
                let operand = layout.placements[&consume.operand.tid()];
                let block = layout.placements[&consume.cut.block_tid(me)];
                let bytes = match consume.exchange.kind() {
                    // A scatter's peers tile inside its operand: one peer's block per message.
                    CollectiveKind::ReduceScatter => consume.send_fragment(me).bytes(),
                    CollectiveKind::AllGather => consume.fragment.bytes(),
                    CollectiveKind::AllReduce => consume.fragment.bytes(),
                };
                assert_eq!(
                    s.send,
                    bundle::collective::TpSend {
                        consume,
                        source_segment: operand.segment as u8,
                        source_offset: operand.offset.get(),
                        window_offset: block.offset.get(),
                        bytes: bundle::collective::CutPayload::new(bytes).unwrap(),
                        cut: consume.cut,
                    },
                    "rank {}'s {} send",
                    me.get(),
                    match consume.exchange.kind() {
                        CollectiveKind::ReduceScatter => "scatter",
                        CollectiveKind::AllGather => "gather",
                        CollectiveKind::AllReduce => "reduce",
                    }
                );
            }
            // The scatter's W sends at cut 0, the gather's W at cut 1 — the two-cut law's own
            // order; at the decode settle the all-reduce's W sends all sit at cut 0.
            let scatters = sends
                .iter()
                .filter(|s| {
                    groups[s.group].kv.tp.unwrap().exchange.kind() == CollectiveKind::ReduceScatter
                })
                .count();
            assert_eq!(
                scatters,
                match settle {
                    PartialSettle::ScatterGather => <T as World>::RANKS as usize,
                    PartialSettle::AllReduce => 0,
                }
            );
            for s in &sends {
                let consume = groups[s.group].kv.tp.unwrap();
                assert_eq!(
                    consume.cut,
                    match consume.exchange.kind() {
                        CollectiveKind::ReduceScatter => WindowCut::of_collective(0),
                        CollectiveKind::AllGather => WindowCut::of_collective(1),
                        CollectiveKind::AllReduce => WindowCut::of_collective(0),
                    }
                );
            }
            let first = groups[sends[0].group].kv.tp.unwrap();
            let rank0 = Rank::<T>::of::<0>();
            let windowless = bundle::BundleLayout {
                places: baked
                    .places
                    .iter()
                    .filter(|p| p.id != bundle::PlaceId::Act(first.cut.block_tid(rank0)))
                    .cloned()
                    .collect::<Vec<_>>()
                    .into(),
                ..baked.clone()
            };
            assert_eq!(
                bundle::collective::sends(&windowless, &groups),
                Err(bundle::collective::UnplacedGroup {
                    group: sends[0].group,
                    why: bundle::collective::SendUnplaced::Window
                })
            );
        }
        for settle in [SPYRE_PREFILL_SETTLE, SPYRE_DECODE_SETTLE] {
            check::<TpWorld<2>>(settle);
            check::<TpWorld<4>>(settle);
            check::<TpWorld<8>>(settle);
        }
    }

    /// ⛔ THE REFUSAL ITSELF: a layout whose synthetics collide with a real placement is a BUILD
    /// failure, not a card one. The duplicate is injected by hand — declaring a synthetic at an
    /// already-placed tid, exactly what a colliding mint does — because the mint path that used
    /// to produce it is the one the test above pins as fixed.
    #[test]
    #[should_panic(expected = "collapse to")]
    fn bake_layout_refuses_duplicate_placement_ids() {
        let layout = two_node_layout();
        // A synthetic at a REAL placement's tid — t5, node B's output, the tid the per-node
        // seed minted first for node A (A's bindings max at t4, so the old seed was t5).
        let victim = 5u32;
        assert!(
            layout.placements.contains_key(&victim),
            "t{victim} must be a real placement for the collision to be the card's shape"
        );
        layout.synth(ktir_superdsc::place::SynthId::Act(victim), &[1, 64]);
        let _ = bake_layout(&layout);
    }

    /// ⭐ A ROLLED BODY'S TWINS ARE ITS REPRESENTATIVE'S BYTES: a four-layer stack re-rolled into one
    /// body places every per-layer INTERMEDIATE twin at its representative's segment and offset,
    /// and its intermediate segments hold less than the same layout with every twin given bytes of
    /// its own. A twin that is a source (a per-layer weight or cache) or the forward's result keeps
    /// its own placement: only intermediates are the body's to share.
    #[test]
    fn a_rolled_bodys_twins_share_their_representatives_bytes() {
        use scratchy_subtile::subtile_ir::{ValidatedGraph, lower_region};
        use scratchy_subtile::subtile_tape::{lower_dag_to_tape, reroll_subtile_tape};
        let input = scratchy_subtile::fixtures::mlp_chain_distinct_m(4, 2048, 1);
        let ir = lower_region(
            &input,
            std::num::NonZeroU32::new(8192).expect("8192 is nonzero"),
        );
        let unrolled = lower_dag_to_tape(&ValidatedGraph::new(&ir).expect("the stack validates"));
        let rolled = reroll_subtile_tape(&unrolled, &ir);
        let twins = per_layer_output_twins(&rolled, &ir);
        assert!(!twins.is_empty(), "a four-layer roll has twins");
        let per_layer_ext = per_layer_external_tids(&rolled);
        let at = |twins: &std::collections::BTreeMap<u32, u32>| {
            compute_bundle_layout::<ktir_superdsc::collective::TpWorld<1>, _>(
                &ir,
                &crate::routed_block::RoutedBlocks::default(),
                &Default::default(),
                scratchy_triton_splice::PagedRows::Sequence,
                &per_layer_ext,
                twins,
                one_request_of(&ir, 1),
            )
            .expect("the stack lays out")
        };
        let (shared, apart) = (at(&twins), at(&Default::default()));
        let result = ir.result.index() as u32;
        for (twin, rep) in &twins {
            let (t, r) = (shared.placements[twin], shared.placements[rep]);
            if *twin >= ir.num_sources && *twin != result {
                assert_eq!(
                    (t.segment, t.offset),
                    (r.segment, r.offset),
                    "t{twin} sits on t{rep}"
                );
            } else {
                let own = apart.placements[twin];
                assert_eq!(
                    (t.segment, t.offset),
                    (own.segment, own.offset),
                    "t{twin} keeps its own placement"
                );
            }
        }
        let inter = |l: &BundleLayout| {
            [SegRole::Intermediate.segment(), 5, 6]
                .map(|s| l.segment_bytes[s])
                .iter()
                .sum::<u64>()
        };
        assert!(
            inter(&shared) < inter(&apart),
            "{} B shared vs {} B apart",
            inter(&shared),
            inter(&apart)
        );
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use super::*;
    use ktir_superdsc::emit::rb;
    use ktir_superdsc::sdsc_abstract::{KernelTag, Stk};

    /// ⭐ A BUNDLE IS ITS DESCRIPTORS. Two ops alike in every field the fingerprint hashed before —
    /// name, `time`, KTIR program and bindings (here none) — but lowered to different descriptors are
    /// different bundles, as the same KTIR under a different scratchpad plan is.
    #[test]
    fn a_changed_descriptor_changes_the_fingerprint() {
        let at = |m: u32| {
            assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
                "MatMul_0",
                m,
                384,
                64,
                16,
                &rb("act", m, 64),
                &Stk::<KernelTag>::kernel(64, 384, "wt"),
                &rb("out", m, 384),
                None,
            )
            .expect("assemble_matmul builds")
        };
        let (a, b) = (at(384), at(192));
        assert_eq!((&a.op_name, a.time), (&b.op_name, b.time));
        assert_ne!(
            bundle_fingerprint(&[a]),
            bundle_fingerprint(&[b]),
            "the descriptors differ, so the bundles do"
        );
    }
}

#[cfg(test)]
mod kv_pool_placement_tests {
    use super::*;

    /// One class of `layers` iterations with a K and a V table, the tids `1000 + v` and `2000 + v`,
    /// every pool `pool` bytes — the `per_layer_ext` shape [`place_kv_pools`] reads.
    fn one_class(layers: u32) -> Vec<std::collections::BTreeMap<u32, Vec<u32>>> {
        let mut class = std::collections::BTreeMap::new();
        class.insert(1000, (0..layers).map(|v| 1000 + v).collect());
        class.insert(2000, (0..layers).map(|v| 2000 + v).collect());
        vec![class]
    }

    /// ⭐ EVERY LAYER OWNS ITS REGION: each launch block is its own bank, every bank holds the
    /// same intra-block offsets (one baked body serves every layer), and bank 0's bytes are the
    /// segment's own.
    #[test]
    fn every_layer_owns_its_region_at_the_same_offsets() {
        let (layers, pool) = (4u32, 3 * 1024u64);
        let per_layer_ext = one_class(layers);
        let pools: Vec<u32> = (0..layers).flat_map(|v| [1000 + v, 2000 + v]).collect();
        let (mut seg_bytes, mut placements) = ([0u64; 7], Default::default());
        let (extra, banks) = place_kv_pools(
            &pools,
            &per_layer_ext,
            |_| Ok(pool),
            &mut seg_bytes,
            &mut placements,
        )
        .expect("the pools place");
        let kv = SegRole::Kv.segment();
        assert_eq!(seg_bytes[kv], 2 * pool, "bank 0 holds one layer's K and V");
        assert_eq!(
            extra,
            vec![2 * pool; layers as usize - 1],
            "one bank per further layer"
        );
        let per_layer_banks: Vec<KvBank> = (0..layers).map(KvBank::of_placement).collect();
        assert_eq!(
            banks,
            [(1000, per_layer_banks.clone()), (2000, per_layer_banks)]
                .into_iter()
                .collect(),
            "both of the class's tables put layer v in bank v"
        );
        for v in 0..layers {
            let (k, val) = (placements[&(1000 + v)], placements[&(2000 + v)]);
            assert_eq!((k.bank, k.offset.get()), (v, 0), "layer {v}'s K");
            assert_eq!((val.bank, val.offset.get()), (v, pool), "layer {v}'s V");
        }
    }

    /// A table whose later layer is wider than layer 0 gets a slot as wide as that layer, so the
    /// next table never starts inside it.
    #[test]
    fn a_wider_later_layer_widens_its_tables_slot() {
        let per_layer_ext = one_class(2);
        let pools = vec![1000, 1001, 2000, 2001];
        let (mut seg_bytes, mut placements) = ([0u64; 7], Default::default());
        let size_of = |t: u32| Ok(if t == 1001 { 2048 } else { 1024 });
        place_kv_pools(
            &pools,
            &per_layer_ext,
            size_of,
            &mut seg_bytes,
            &mut placements,
        )
        .expect("the pools place");
        assert_eq!(
            placements[&2000].offset.get(),
            2048,
            "V starts past the widest K"
        );
        assert_eq!(placements[&2001].offset.get(), 2048);
    }

    /// A pool no per-layer table names sits in bank 0, after that bank's block — where the
    /// unshifted prefix and suffix launches read it.
    #[test]
    fn a_pool_no_layer_owns_sits_in_bank_0_after_its_block() {
        let (layers, pool) = (3u32, 1024u64);
        let per_layer_ext = one_class(layers);
        let mut pools: Vec<u32> = (0..layers).flat_map(|v| [1000 + v, 2000 + v]).collect();
        pools.push(9000);
        let (mut seg_bytes, mut placements) = ([0u64; 7], Default::default());
        let (extra, _) = place_kv_pools(
            &pools,
            &per_layer_ext,
            |_| Ok(pool),
            &mut seg_bytes,
            &mut placements,
        )
        .expect("the pools place");
        let lone = placements[&9000];
        assert_eq!((lone.bank, lone.offset.get()), (0, 2 * pool));
        assert_eq!(seg_bytes[SegRole::Kv.segment()], 3 * pool);
        assert_eq!(
            extra,
            vec![2 * pool; layers as usize - 1],
            "the other banks are unchanged"
        );
    }
}
