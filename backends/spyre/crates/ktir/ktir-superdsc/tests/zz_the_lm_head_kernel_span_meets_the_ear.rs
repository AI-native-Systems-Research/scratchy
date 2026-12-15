// SPDX-License-Identifier: Apache-2.0
//! ⭐⭐⭐⭐⭐ THE WHOLE-DXP EAR LAW, WIRED AT THE LM HEADS.
//!
//! dxp refuses a whole-dxp descriptor whose kernel load's mutable span passes the L3 units' EAR
//! register (`DtException: EAR overflow detected`, `MutableAddrSplitting.cpp`
//! `hasMutableAddrOverflow`): `max_mutable > 2^EAR · bytesPerStick · 8 / elem_bits`, with EAR = 21
//! bits. The span is the core's `out` extent times the whole `in`
//! ([`KernelSpan`](ktir_superdsc::superdsc_opspec::KernelSpan)), so the line is the chip's, not a
//! model's: at fp16, `2^21 · 64 = 134,217,728` elements. The gemma-4 12b's two-row head
//! (`{in:2, mb:2, out:8}`: `32768 · 3840 = 125,829,120`) fits and stays whole-dxp, card-proven
//! coherent; the 31b's (`32768 · 5376 = 176,160,768`) does not, and takes the frontend's `out` time
//! trips — the staging that baked the 31b RC=0 and ran it coherent on card.
//!
//! The batch-decode rungs mint the heads the law exists for: the m=7 rung (`{mb:7, out:4}`) spans
//! `65536 · 3840 = 251,658,240` elements, 1.9× the EAR, and takes the trips; granite-3.1-8b's
//! one-row head (`1536 · 4096 = 6,291,456`) is far inside it. This file pins the wiring: the heads
//! past the EAR take the trips, the heads inside it stay whole-dxp byte-identically, and every
//! staging still covers the whole vocabulary.
//!
//! Run locally:
//!
//! ```sh
//! cargo test -p ktir-superdsc --test zz_the_lm_head_kernel_span_meets_the_ear
//! ```

use ktir_superdsc::addr::{col_of, rc_of};
use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::{EmittedOp, rb};
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulDims;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulHandles;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulOperands;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::{
    assemble_matmul_seeded, assemble_matmul_windowed,
};
use ktir_superdsc::sdsc_abstract::{KernelTag, MatK, MatM, MatN, Stk};
use ktir_superdsc::superdsc_opspec::Df;
use ktir_superdsc::wire::Dim;

/// The refused op's own geometry, read off the 2026-11-17 bake (`sdsc_41.json`):
/// `N_ {in: 3840, out: 262144, mb: 7}`, `numWkSlicesPerDim {in: 1, mb: 7, out: 4}`,
/// per-core `dataStageParam_.ss_ {in: 3840, out: 65536, mb: 1}` — a kernel span of
/// `65536 · 3840 = 251,658,240` elements, 1.9× the EAR's 134,217,728.
const M: u32 = 7;
const K: u32 = 3840;
const N: u32 = 262144;
const OUT_SPLIT: u32 = 4;
const PER_CORE_OUT: u32 = N / OUT_SPLIT;

/// granite-3.1-8b's lm_head — the under-line control: hidden 4096, vocab 49152,
/// kernel span at one row `1536 · 4096 = 6,291,456` elements, 21× inside the EAR.
const GRANITE_K: u32 = 4096;
const GRANITE_N: u32 = 49152;

type Op = EmittedOp<TpWorld<1>>;

/// The op's wire name, derived from its typed geometry — every form names itself,
/// so the dump's keys cannot collide and no caller threads a string.
fn op_name(m: MatM, k: MatK, n: MatN) -> String {
    format!("matmul_o_m{}_k{}_n{}", m.get(), k.get(), n.get())
}

/// The whole-tensor form the bake's `MatmulTile` door emits for a head: one plain
/// fp16 matmul `[m, k]·[k, n] -> [m, n]` at batch 1. The extents arrive as the
/// typed [`MatM`]/[`MatK`]/[`MatN`] the windowed door takes; the seeded door's raw
/// parameters are unwrapped once, here at its own boundary.
fn whole_form(m: MatM, k: MatK, n: MatN) -> Op {
    let (mu, ku, nu) = (m.get(), k.get(), n.get());
    assemble_matmul_seeded(
        &op_name(m, k, n),
        MatmulDims { m, n, k },
        1,
        MatmulHandles {
            a: &rb("a", mu, ku),
            w: &Stk::<KernelTag>::kernel(ku as usize, nu as usize, "w"),
            o: &rb("o", mu, nu),
        },
        &mut 0,
        None,
    )
    .expect("a head matmul emits")
}

/// One OUT-SLICE of the head at `slice` columns starting at column `col_start`,
/// through the shipped WINDOWED door — the per-trip shape the time tiler produces.
/// The corner arrives as a column index and is wrapped by the door's own typed
/// address constructors ([`rc_of`]/[`col_of`]), exactly as the `MatmulTile` door
/// wraps a region's corner.
fn slice_form(m: MatM, k: MatK, n: MatN, slice: MatN, col_start: u32) -> Op {
    let (mu, ku, nu, su) = (m.get(), k.get(), n.get(), slice.get());
    assemble_matmul_windowed(
        &format!("{}_c{col_start}", op_name(m, k, slice)),
        MatmulDims { m, n: slice, k },
        MatmulOperands {
            a: &rb("a", mu, ku),
            a_at: rc_of(mu, ku, 0, 0, Df::Fp16),
            w: &Stk::<KernelTag>::kernel(ku as usize, su as usize, "w"),
            w_off: rc_of(ku, nu, 0, col_start, Df::Fp16),
            o: &rb("o", mu, su),
            o_at: col_of(mu, nu, col_start, Df::Fp16),
        },
        ku,
        &mut 0,
        None,
    )
    .expect("an out-slice of the head emits — the windowed door's own form")
}

/// The refused form's facts, restated as numbers so a drift in the cost model moves
/// this file rather than silently pinning a different op.
#[test]
fn the_whole_form_is_the_refused_op() {
    let op = whole_form(
        MatM::of_token_rows(M),
        MatK::of_in_features(K),
        MatN::of_out_features(N),
    );
    // ⛔ THE OVER-LINE FORM TAKES THE TRIPS — time > 1, and the trips sum to the
    // whole vocabulary across the per-core extent.
    assert!(
        op.time > 1,
        "the m={M} head (kernel span {} elements, past the EAR) must take the frontend \
         trips, not a whole-dxp descriptor dxp refuses",
        PER_CORE_OUT as u64 * K as u64
    );
    let sp = op.op.as_ref().expect("a descriptor");
    assert_eq!(
        sp.work.slices(Dim::Mb).expect("a split mb"),
        M,
        "mb splits per the bake"
    );
    assert_eq!(
        sp.work.slices(Dim::Out).expect("a split out"),
        OUT_SPLIT,
        "out splits per the bake"
    );
    assert_eq!(sp.work.slices(Dim::In).unwrap_or(1), 1);
    let dsc = op.op.as_ref().expect("a descriptor");
    // The trips divide BOTH the iteration extent and the per-core stage — the
    // per-trip form `rewrite_op_for_time_tile` writes — and they must COVER the
    // vocabulary exactly: `time · N_.out_ == n`.
    assert_eq!(
        op.time as i64 * i64::from(dsc.n().get(Dim::Out).expect("N_ out")),
        N as i64,
        "the {} trips of N_.out_ {} must sum to the whole vocabulary",
        op.time,
        i64::from(dsc.n().get(Dim::Out).expect("N_ out"))
    );
    assert_eq!(
        op.time as i64 * i64::from(dsc.per_core().get(Dim::Out).expect("per-core out")),
        PER_CORE_OUT as i64,
        "the trips divide the per-core out extent exactly"
    );
    // The per-trip kernel span — the trip's per-core `out` times the whole `in` — fits the EAR.
    let per_trip = i64::from(dsc.per_core().get(Dim::Out).expect("per-core out")) * K as i64;
    assert!(
        per_trip as u64 <= (1u64 << 21) * 64,
        "the per-trip kernel span {per_trip} elements must fit the EAR"
    );
    eprintln!(
        "M7 HEAD: {} trips, N_.out_ {}, per-core ss_ {{in: {}, out: {}}} — per-trip span \
         {per_trip} elements",
        op.time,
        i64::from(dsc.n().get(Dim::Out).expect("N_ out")),
        i64::from(dsc.per_core().get(Dim::In).expect("per-core in")),
        i64::from(dsc.per_core().get(Dim::Out).expect("per-core out")),
    );
}

/// The one-row 12b head — span `8192 · 3840 = 31,457,280`, inside the EAR — stays whole-dxp:
/// ONE descriptor, no trips, byte-identical to the form that has always shipped.
#[test]
fn the_one_row_head_stays_whole_dxp() {
    let op = whole_form(
        MatM::of_token_rows(1),
        MatK::of_in_features(K),
        MatN::of_out_features(N),
    );
    assert_eq!(
        op.time, 1,
        "the one-row 12b head (span 31,457,280) fits the EAR — whole-dxp"
    );
    let sp = op.op.as_ref().expect("a descriptor");
    assert_eq!(
        sp.work.slices(Dim::Out).expect("a split out"),
        32,
        "the one-row fill split"
    );
    let dsc = op.op.as_ref().expect("a descriptor");
    assert_eq!(i64::from(dsc.n().get(Dim::Out).expect("N_ out")), N as i64);
    assert_eq!(
        i64::from(dsc.per_core().get(Dim::Out).expect("per-core out")),
        (N / 32) as i64
    );
}

/// granite's head — 21× inside the EAR, whole-dxp, unchanged.
#[test]
fn the_granite_head_stays_whole_dxp() {
    let op = whole_form(
        MatM::of_token_rows(1),
        MatK::of_in_features(GRANITE_K),
        MatN::of_out_features(GRANITE_N),
    );
    assert_eq!(op.time, 1, "granite's head is far inside the EAR");
}

/// The gemma-4 12b's two-row form — span `32768 · 3840 = 125,829,120`, the closest of the shipped
/// heads to the EAR's 134,217,728 (dxp's own `max_mutable` for it is 124,927,872) — stays whole-dxp.
#[test]
fn the_12b_two_row_head_stays_whole_dxp() {
    let op = whole_form(
        MatM::of_token_rows(2),
        MatK::of_in_features(K),
        MatN::of_out_features(N),
    );
    assert_eq!(op.time, 1, "the 12b two-row head fits the EAR — whole-dxp");
    // The span bounds dxp's own sum for this descriptor (read off its `initMASData` and the
    // time term `hasMutableAddrOverflow` compares: 124,927,872), so a span that fits is one dxp
    // accepts — the law is never looser than dxp's own.
    let sp = op.op.as_ref().expect("a descriptor");
    let span = (N / sp.work.slices(Dim::Out).expect("a split out")) as u64 * K as u64;
    assert_eq!(
        span, 125_829_120,
        "the division dxp was run on: {{in:2, mb:2, out:8}}"
    );
    assert!(span >= 124_927_872, "the span bounds dxp's max_mutable");
}

/// ⭐ THE LINE ITSELF — two two-row heads whose spans land just inside and just past the EAR's
/// 134,217,728 elements (6% above the 12b's 125,829,120, so the near miss sits here, not at a
/// fitted constant): each takes the form its own division's span says — whole-dxp inside, trips past.
#[test]
fn the_heads_at_the_ear_take_the_form_their_span_says() {
    const LIMIT: u64 = (1 << 21) * 64;
    let mut sides = (false, false);
    for k in [4096u32, 4160] {
        let op = whole_form(
            MatM::of_token_rows(2),
            MatK::of_in_features(k),
            MatN::of_out_features(N),
        );
        let dsc = op.op.as_ref().expect("a descriptor");
        // The whole-dxp division's per-core `out`: the trips divide it, so undo them.
        let per_core_out =
            op.time as u64 * i64::from(dsc.per_core().get(Dim::Out).expect("per-core out")) as u64;
        let span = per_core_out * k as u64;
        assert!(
            span.abs_diff(LIMIT) * 20 < LIMIT,
            "k={k}: the span {span} sits within 5% of the EAR, the line this test pins"
        );
        assert_eq!(
            op.time == 1,
            span <= LIMIT,
            "k={k}: span {span} against the EAR's {LIMIT} — whole-dxp iff it fits"
        );
        if span <= LIMIT {
            sides.0 = true;
        } else {
            sides.1 = true;
        }
    }
    assert_eq!(sides, (true, true), "one head on each side of the line");
}

/// The gemma-4 31b's two-row form — span `32768 · 5376 = 176,160,768`, past the EAR (dxp refuses it
/// whole) — takes the trips.
#[test]
fn the_31b_two_row_head_takes_the_trips() {
    let op = whole_form(
        MatM::of_token_rows(2),
        MatK::of_in_features(5376),
        MatN::of_out_features(N),
    );
    assert!(
        op.time > 1,
        "the 31b two-row head (span 176,160,768) is past the EAR — trips"
    );
    let dsc = op.op.as_ref().expect("a descriptor");
    assert_eq!(
        op.time as i64 * i64::from(dsc.n().get(Dim::Out).expect("N_ out")),
        N as i64,
        "the trips cover the vocabulary exactly"
    );
}

/// Every trip-shaped form, written out for the pod's `dxp_standalone` acceptance run
/// — the `{name: dsc}` envelope the bundle stub reads, one json per form under
/// `$CARGO_TARGET_TMPDIR/lm_head_ear/`. The per-trip descriptor is what dxp compiles
/// (`concrete_trips` bakes exactly this shape per trip), so a green dxp run here is
/// the per-op half of the bake's proof.
#[test]
fn dump_the_trip_forms_for_the_pod_dxp_run() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("lm_head_ear");
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir {}: {e}", dir.display()));
    let (m7, k, n) = (
        MatM::of_token_rows(M),
        MatK::of_in_features(K),
        MatN::of_out_features(N),
    );
    let forms: Vec<Op> = vec![
        whole_form(m7, k, n),
        whole_form(MatM::of_token_rows(1), k, n),
        whole_form(MatM::of_token_rows(2), MatK::of_in_features(5376), n),
        slice_form(m7, k, n, MatN::of_out_features(N / 32), 0),
        slice_form(m7, k, n, MatN::of_out_features(N / 32), N - N / 32),
    ];
    for (i, op) in forms.iter().enumerate() {
        let d = op.op.as_ref().expect("a descriptor");
        let wrapped = serde_json::json!({ &op.op_name: serde_json::to_value(d).expect("json") });
        let p = dir.join(format!("sdsc_{i}.json"));
        std::fs::write(&p, serde_json::to_string_pretty(&wrapped).expect("json"))
            .unwrap_or_else(|e| panic!("writing {}: {e}", p.display()));
        eprintln!("WROTE {} (time {})", p.display(), op.time);
    }
}
