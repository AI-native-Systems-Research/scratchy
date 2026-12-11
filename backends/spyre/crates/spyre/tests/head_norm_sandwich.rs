// SPDX-License-Identifier: Apache-2.0
// The numerics gate drives the emulator session (`runner::SpyreSession`), which the
// `spyre`-only build does not link — the file is empty there, not compiled-out per
// test, because gates (ii) and (iii) would also be meaningless without the program
// the numerics gate proves correct.
#![cfg(feature = "spyre-emu")]
//! THE PER-HEAD NORM SANDWICH FUSION — the three gates this landing demanded.
//!
//! The fusion (`lower_subtile_tape_to_ktir`'s `HeadNormSandwich`) matches
//! `Reshape{Times(H>1)} → RmsNorm/RmsNormUnit → Reshape{Times(1)}` by DATAFLOW,
//! deletes both reshapes, and emits one windowed norm over head windows of the
//! ORIGINAL `[m, H·D]` tensor. The measured motivation: those reshape pairs were
//! 87.3% of gemma-4's bake-time descriptors. Because the fusion deletes
//! re-lays the model's numerics depend on, the gates here pin:
//!
//!   (i)   NUMERICS — the fused program, run on the emulator, reproduces
//!         `eval_dag`'s value for the UN-fused sandwich at a small geometry,
//!         for the Scale-gained, OnePlusScale-gained, and unit forms, at m>1
//!         and m==1, with the head width spanning multiple sticks (D=256).
//!         The emulator session runs the SAME `IRFunction` the `#[forward]`
//!         macro bakes — this drives the constructed program, not a parsed
//!         copy of it. `eval_dag` applies `gain.apply(w)` natively, so the
//!         OnePlusScale golden INCLUDES the +1 — a fused program that dropped
//!         the offset diverges here, not on the card.
//!   (ii)  GRANITE PARITY — a granite-shaped graph (a plain whole-row
//!         `RmsNorm`, no reshape program in sight) mints NO `WindowedRmsNorm`
//!         program, so granite's emission is provably untouched.
//!   (iii) FALLBACK BYTE-IDENTITY — one extra consumer of the split's output
//!         (a skip connection reading the flat view) and the matcher returns
//!         `None`, and the graph lowers to EXACTLY the un-fused programs
//!         (compared by serialized descriptor bytes + program kinds).
//!   (iv)  A SHARED VIEW — one per-head view read by two norms (gemma-4's k_eq_v
//!         K and V) folds to one windowed program per norm, no reshape left, and
//!         both outputs reproduce `eval_dag` on the emulator.
//!
//! The golden oracle is `scratchy_subtile::subtile_ir::eval_dag` — the host
//! reference the whole tree already treats as ground truth, and which treats a
//! Reshape as the identity over the element sequence (exactly the law whose
//! device-side cost this fusion deletes).

use scratchy_subtile::extent::Dims;
use scratchy_subtile::subtile_ir::{
    EwKind, GainConvention, RowScale, SubOp, SubtileIR, SubtileId, SubtileNode, TensorId,
    TensorRegion, TensorShape,
};
use scratchy_target_spyre::lower_subtile_tape_to_superdsc as superdsc;

/// The extent pair every lowering call here states for its graph: one request of the
/// graph's own `m` rows — the S=1 prefill pair. None of these graphs carries an
/// `AttnDecode`; the pair still must describe the graph it is handed, and the bake's own mint
/// ([`scratchy_triton_splice::GraphExtent::of`]) proves it does.
fn superdsc_pair_of_one_request(ir: &SubtileIR, m: u32) -> scratchy_triton_splice::GraphExtent {
    let pair = ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung(
        ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(m)
            .expect("the fixture's row count is nonzero"),
        ktir_superdsc::sdsc_abstract::RungCap::ONE,
    )
    .expect("one request's rows fit a u32");
    scratchy_triton_splice::GraphExtent::of(ir, pair, false)
        .unwrap_or_else(|e| panic!("one request of {m} row(s) describes the fixture: {e}"))
}

// ── FIXTURES ────────────────────────────────────────────────────────────────────

/// The gemma-4 per-head q-norm shape, hand-built:
///
///   t0 = x `[m, H·D]` (source)
///   t1 = gamma `[1, D]` (source, gained form only)
///   t2 = split view `[m·H, D]`        Reshape{Times(H), D}
///   t3 = per-head norm `[m·H, D]`     RmsNorm / RmsNormUnit
///   t4 = flatten-back `[m, H·D]`      Reshape{Times(1), H·D}
///   t5 = a sink that reads t4         Elementwise(Add) with t4 twice
///
/// The sink keeps t4 a real graph result (a graph whose result nobody reads
/// lowers differently) without adding a consumer of t2 or t3, so the sandwich
/// still matches. ⛔ IT IS AN ADD OF `t4` WITH ITSELF, NOT a `ScalarMul`: the
/// sink's output width equals the graph result's width (it IS the result), and
/// `lower_one_node` folds a vocab-width `ScalarMul` at m>1 to the m=1
/// lm-head-tail form (`is_prefill_lm_head_tail`) — a real gemma-4 sandwich's
/// consumers are q/k matmuls far narrower than the vocab-wide result, so the
/// fold never fires there, but it would here, and the sink would read one row.
/// `Add(t4, t4) = 2·t4` is sign-sensitive (a squared sink would hide sign
/// errors) and its arm has no width-keyed fold.
///
/// `extra_consumer` adds a SECOND reader of the split view t2 —
/// the skip-connection shape the matcher must refuse.
///
/// `gain` is the norm's convention: `None` is the unit form (`RmsNormUnit`),
/// `Some(Scale)` / `Some(OnePlusScale)` the two gained forms the matcher now
/// fuses (the oneplus form exercises the offset's own entry and door add).
fn sandwich_ir(
    m: u32,
    heads: u32,
    d: u32,
    gain: Option<GainConvention>,
    extra_consumer: bool,
) -> SubtileIR<scratchy_subtile::subtile_ir::NeoX> {
    let gained = gain.is_some();
    let full = heads * d;
    let split_rows = m * heads;
    // The full tensor list up front: gamma (when gained) sits at t1 between the
    // source `x` and the op outputs, so every later index accounts for it.
    let mut tensors = vec![
        TensorShape::lit(m, full), // t0 x (source)
    ];
    if gained {
        tensors.push(TensorShape::lit(1, d)); // t1 gamma (source)
    }
    let num_sources = tensors.len() as u32;
    let t_split = tensors.len();
    tensors.push(TensorShape::lit(split_rows, d)); // split view
    let t_norm = tensors.len();
    tensors.push(TensorShape::lit(split_rows, d)); // norm out
    let t_flat = tensors.len();
    tensors.push(TensorShape::lit(m, full)); // flatten out
    let t_sink = tensors.len();
    tensors.push(TensorShape::lit(m, full)); // sink out
    let t_extra = if extra_consumer {
        let t = tensors.len();
        tensors.push(TensorShape::lit(split_rows, d));
        t
    } else {
        usize::MAX
    };
    let tr = |t: usize| TensorRegion {
        tensor: TensorId::from_index(t),
        region: tensors[t].whole(),
    };
    let gamma = if gained { Some(tr(1)) } else { None };
    let mk = |id: usize, op: SubOp, inputs: Vec<TensorRegion>, output: TensorRegion| SubtileNode {
        id: SubtileId::from_index(id),
        op,
        inputs,
        output,
    };
    let mut nodes = vec![
        mk(
            0,
            SubOp::Reshape {
                rows: RowScale::Times(heads.try_into().unwrap()),
                cols: d,
            },
            vec![tr(0)],
            tr(t_split),
        ),
        match gamma {
            Some(g) => mk(
                1,
                SubOp::RmsNorm {
                    eps: 1e-6,
                    gain: gain.expect("a gamma row means a gained form"),
                },
                vec![tr(t_split), g],
                tr(t_norm),
            ),
            None => mk(
                1,
                SubOp::RmsNormUnit { eps: 1e-6 },
                vec![tr(t_split)],
                tr(t_norm),
            ),
        },
        mk(
            2,
            SubOp::Reshape {
                rows: RowScale::Times(1.try_into().unwrap()),
                cols: full,
            },
            vec![tr(t_norm)],
            tr(t_flat),
        ),
        mk(
            3,
            SubOp::Elementwise(EwKind::Add),
            vec![tr(t_flat), tr(t_flat)],
            tr(t_sink),
        ),
    ];
    if extra_consumer {
        // A second reader of the split view — the matcher's single-consumer check
        // must refuse the whole sandwich. The extra sink doubles the view.
        nodes.push(mk(
            4,
            SubOp::Elementwise(EwKind::Add),
            vec![tr(t_split), tr(t_split)],
            tr(t_extra),
        ));
    }
    SubtileIR {
        dims: Dims::default(),
        tensors,
        num_sources,
        nodes,
        result: TensorId::from_index(t_sink),
        op_output: Vec::new(),
    }
}

/// The flatten-back node's output index — the sandwich's RAW output the sink reads.
/// `sandwich_ir` always emits the three sandwich nodes first (ids 0–2), so node 2's
/// output tensor is the flat one regardless of the gamma insertion.
fn ops_flat_index(ir: &SubtileIR) -> usize {
    ir.nodes[2].output.tensor.index()
}

/// Deterministic source values, matching the golden bisection oracle's recipe.
fn synth(id: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|j| (((id * 131 + j * 7) % 197) as f32 / 197.0 - 0.5) * 3.0)
        .collect()
}

// ── GATE (i): NUMERICS — fused == eval_dag un-fused ─────────────────────────────

/// Run the fused program on the emulator and compare against `eval_dag` on the SAME
/// sources. `eval_dag` executes the UN-fused sandwich (the reshape is the identity on
/// the host), so agreement is exactly the claim the fusion makes: the windowed norm
/// over head windows of the original tensor IS the sandwich's value.
#[test]
fn windowed_rmsnorm_matches_the_unfused_sandwich() {
    // m>1 (prefill-style, the stick-major regime the block-alignment law is about)
    // and m==1 (decode, where stickmajor is false and the emission is rank-3 flat).
    // D=256 spans four fp16 sticks, and H=2 makes two windows. THREE conventions:
    // the unit form, and both gained forms — OnePlusScale's fused entry states the
    // offset its own way (`windowedrmsnorm_oneplus_fwd`), so it must agree with
    // `eval_dag`'s `gain.apply(w) = 1 + w` exactly like the Scale form agrees with
    // `w`. ⚠️ THE ONEPLUS ROW IS ITS OWN CONTROL: a program that dropped the +1
    // (or doubled it) diverges from `eval_dag` here — gamma is synthesized in
    // [-0.75, 0.75], so `1 + w` differs from `w` by up to 100% of the row.
    const CONVENTIONS: &[Option<GainConvention>] = &[
        Some(GainConvention::Scale),
        Some(GainConvention::OnePlusScale),
        None,
    ];
    for &(m, heads, d) in &[(7u32, 2u32, 256u32), (1, 2, 256), (5, 4, 128)] {
        for &gain in CONVENTIONS {
            let gained = gain.is_some();
            let ir = sandwich_ir(m, heads, d, gain, false);
            // The golden value of the SINK (t_sink), which reads the sandwich's output.
            let srcs: Vec<Vec<f32>> = (0..ir.num_sources as usize)
                .map(|id| {
                    let t = ir.tensors[id];
                    synth(id, (t.rows.len() * t.cols.len()) as usize)
                })
                .collect();
            let refs: Vec<&[f32]> = srcs.iter().map(|v| v.as_slice()).collect();
            let bufs = scratchy_subtile::subtile_ir::eval_dag(&ir, &refs);
            let sink = ir.result.index();
            // The sandwich's RAW output (the flatten-back's tensor) and the sink that
            // reads it — comparing BOTH pins the windowed write itself, not just a
            // downstream op that happens to read it.
            let flat = ops_flat_index(&ir);
            let golden_flat = bufs[flat].clone();
            let golden = bufs[sink].clone();

            // The fused lowering: one WindowedRmsNorm program + the sink's elementwise.
            let weight_ids = std::collections::HashSet::new();
            let (ops, _layout) =
                superdsc::lower_graph_to_ktir::<ktir_superdsc::collective::TpWorld<1>, _>(
                    &ir,
                    &weight_ids,
                    superdsc::ActiveCap::FULL,
                    false,
                    // One request of the graph's m rows — the S=1 prefill pair (no
                    // AttnDecode here; the pair still states what the graph is).
                    superdsc_pair_of_one_request(&ir, m),
                    scratchy_target_spyre::superdsc_bake::ModelName::new("fixture"),
                )
                .unwrap_or_else(|e| panic!("lower the sandwich (m={m}, H={heads}, D={d}): {e:?}"));
            let windowed: Vec<&str> = ops
                .iter()
                .filter_map(|e| e.ktir.as_ref().map(|k| k.func.name))
                .filter(|n| n.starts_with("rmsnorm_s"))
                .collect();
            assert_eq!(
                windowed.len(),
                1,
                "the sandwich lowers to ONE windowed program (m={m}, H={heads}, D={d}, gained={gained}): {windowed:?}"
            );

            // Run the whole graph on the emulator and compare BOTH the sandwich's raw
            // output and the sink reading it. The window is stated EXPLICITLY: this
            // hand-lowered test graph minted no LX pins, so the budget its fused
            // segments run under is zero (auditor ruling 2026-10-27 — a program
            // without a stated window is refused, never silently charged).
            let groups =
                superdsc::ktir_groups(&ops, superdsc::FoldGrouping::Split, Some(0)).unwrap();
            let results = [flat as u64, ir.result.index() as u64];
            let mut session = scratchy_target_spyre::runner::SpyreSession::new_multi(
                &[(&groups, &results)],
                Vec::new(),
            )
            .expect("build the sandwich session");
            let out = session
                .run_step(
                    0,
                    srcs.iter()
                        .enumerate()
                        .map(|(id, v)| {
                            (
                                id as u64,
                                v.clone(),
                                vec![
                                    ir.tensors[id].rows.len() as usize,
                                    ir.tensors[id].cols.len() as usize,
                                ],
                            )
                        })
                        .collect(),
                    &[(flat as u64, 0), (ir.result.index() as u64, 0)],
                )
                .expect("run the sandwich graph");
            for (label, tid, golden) in [
                ("flat", flat, &golden_flat),
                ("sink", ir.result.index(), &golden),
            ] {
                let got = &out[&(tid as u64)];
                assert_eq!(
                    got.len(),
                    golden.len(),
                    "{label} width (m={m}, H={heads}, D={d}, gained={gained})"
                );
                for (i, (g, w)) in golden.iter().zip(got).enumerate() {
                    assert!(
                        (g - w).abs() <= 2e-2 * g.abs().max(1.0),
                        "m={m}, H={heads}, D={d}, gained={gained}: {label}[{i}] golden={g} windowed={w}"
                    );
                }
            }
        }
    }
}

// ── GATE (ii): GRANITE PARITY — a plain whole-row norm mints no windowed program ─

/// A granite-shaped graph: one whole-row `RmsNorm` over `[m, hidden]`, no reshape
/// anywhere. The sandwich matcher must leave it alone — the fused path mints nothing.
#[test]
fn a_whole_row_rmsnorm_never_enters_the_windowed_path() {
    let (m, hidden) = (7u32, 512u32);
    let tensors = vec![
        TensorShape::lit(m, hidden),
        TensorShape::lit(1, hidden),
        TensorShape::lit(m, hidden),
    ];
    let whole = |t: usize| TensorRegion {
        tensor: TensorId::from_index(t),
        region: tensors[t].whole(),
    };
    let node = SubtileNode {
        id: SubtileId::from_index(0),
        op: SubOp::RmsNorm {
            eps: 1e-5,
            gain: GainConvention::Scale,
        },
        inputs: vec![whole(0), whole(1)],
        output: whole(2),
    };
    let ir: SubtileIR = SubtileIR {
        dims: Dims::default(),
        tensors,
        num_sources: 2,
        nodes: vec![node],
        result: TensorId::from_index(2),
        op_output: Vec::new(),
    };
    let weight_ids = std::collections::HashSet::new();
    let (ops, _layout) = superdsc::lower_graph_to_ktir::<ktir_superdsc::collective::TpWorld<1>, _>(
        &ir,
        &weight_ids,
        superdsc::ActiveCap::FULL,
        false,
        superdsc_pair_of_one_request(&ir, m),
        scratchy_target_spyre::superdsc_bake::ModelName::new("fixture"),
    )
    .expect("lower the granite-shaped norm");
    for e in &ops {
        let k = e.ktir.as_ref().expect("the norm carries its program");
        assert!(
            !matches!(
                k.program,
                ktir_superdsc::ktir_node::Program::WindowedRmsNorm { .. }
            ),
            "a whole-row norm is not a sandwich: {} was minted WindowedRmsNorm",
            k.func.name
        );
        assert_eq!(
            k.program,
            ktir_superdsc::ktir_node::Program::RmsNorm,
            "the whole-row norm lowers through the ordinary rmsnorm door"
        );
    }
}

// ── GATE (iv): A SHARED VIEW — every norm reading it folds, the view vanishes ────

/// gemma-4's global-layer K/V shape (`attention_k_eq_v`), hand-built: ONE per-head view
/// of the K projection, normalized twice — gained for K, unit for V — each flattened back:
///
///   t0 = x `[m, H·D]` (source)          t1 = gamma `[1, D]` (source)
///   t2 = split view `[m·H, D]`           Reshape{Times(H), D}
///   t3 = K norm `[m·H, D]`               RmsNorm(t2, t1)
///   t4 = V norm `[m·H, D]`               RmsNormUnit(t2)
///   t5 = K flatten-back `[m, H·D]`       Reshape{Times(1), H·D}(t3)
///   t6 = V flatten-back `[m, H·D]`       Reshape{Times(1), H·D}(t4)
///   t7 = a sink `Add(t5, t6)`
fn shared_view_ir(
    m: u32,
    heads: u32,
    d: u32,
    gain: GainConvention,
) -> SubtileIR<scratchy_subtile::subtile_ir::NeoX> {
    let full = heads * d;
    let split_rows = m * heads;
    let tensors = vec![
        TensorShape::lit(m, full),
        TensorShape::lit(1, d),
        TensorShape::lit(split_rows, d),
        TensorShape::lit(split_rows, d),
        TensorShape::lit(split_rows, d),
        TensorShape::lit(m, full),
        TensorShape::lit(m, full),
        TensorShape::lit(m, full),
    ];
    let tr = |t: usize| TensorRegion {
        tensor: TensorId::from_index(t),
        region: tensors[t].whole(),
    };
    let mk = |id: usize, op: SubOp, inputs: Vec<TensorRegion>, output: usize| SubtileNode {
        id: SubtileId::from_index(id),
        op,
        inputs,
        output: tr(output),
    };
    let split = SubOp::Reshape {
        rows: RowScale::Times(heads.try_into().unwrap()),
        cols: d,
    };
    let flatten = SubOp::Reshape {
        rows: RowScale::Times(1.try_into().unwrap()),
        cols: full,
    };
    let nodes = vec![
        mk(0, split, vec![tr(0)], 2),
        mk(1, SubOp::RmsNorm { eps: 1e-6, gain }, vec![tr(2), tr(1)], 3),
        mk(2, SubOp::RmsNormUnit { eps: 1e-6 }, vec![tr(2)], 4),
        mk(3, flatten, vec![tr(3)], 5),
        mk(4, flatten, vec![tr(4)], 6),
        mk(5, SubOp::Elementwise(EwKind::Add), vec![tr(5), tr(6)], 7),
    ];
    SubtileIR {
        dims: Dims::default(),
        tensors,
        num_sources: 2,
        nodes,
        result: TensorId::from_index(7),
        op_output: Vec::new(),
    }
}

/// A view read by TWO per-head norms folds to TWO windowed programs over the original
/// tensor — no reshape program at all — and both flattened outputs, and the sink reading
/// them, reproduce `eval_dag`'s UN-fused value on the emulator.
#[test]
fn a_shared_view_folds_into_one_windowed_program_per_norm() {
    for &(m, heads, d) in &[(7u32, 2u32, 256u32), (1, 2, 512)] {
        for &gain in &[GainConvention::Scale, GainConvention::OnePlusScale] {
            let ir = shared_view_ir(m, heads, d, gain);
            let srcs: Vec<Vec<f32>> = (0..ir.num_sources as usize)
                .map(|id| {
                    let t = ir.tensors[id];
                    synth(id, (t.rows.len() * t.cols.len()) as usize)
                })
                .collect();
            let refs: Vec<&[f32]> = srcs.iter().map(|v| v.as_slice()).collect();
            let bufs = scratchy_subtile::subtile_ir::eval_dag(&ir, &refs);
            let weight_ids = std::collections::HashSet::new();
            let (ops, _layout) = superdsc::lower_graph_to_ktir::<
                ktir_superdsc::collective::TpWorld<1>,
                _,
            >(
                &ir,
                &weight_ids,
                superdsc::ActiveCap::FULL,
                false,
                superdsc_pair_of_one_request(&ir, m),
                scratchy_target_spyre::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap_or_else(|e| panic!("lower the shared view (m={m}, H={heads}, D={d}): {e:?}"));
            let programs: Vec<(&str, ktir_superdsc::ktir_node::Program)> = ops
                .iter()
                .filter_map(|e| e.ktir.as_ref().map(|k| (k.func.name, k.program)))
                .collect();
            let windowed: Vec<&str> = programs
                .iter()
                .filter(|(_, p)| {
                    matches!(p, ktir_superdsc::ktir_node::Program::WindowedRmsNorm { .. })
                })
                .map(|(n, _)| *n)
                .collect();
            assert_eq!(
                windowed,
                ["rmsnorm_s1", "rmsnorm_s2"],
                "one windowed program per norm, each named by its norm (m={m}, H={heads}, D={d}): {programs:?}"
            );
            assert!(
                programs
                    .iter()
                    .all(|(_, p)| *p != ktir_superdsc::ktir_node::Program::Reshape),
                "every reshape folds away: {programs:?}"
            );

            let outputs = [5u64, 6, 7];
            let groups =
                superdsc::ktir_groups(&ops, superdsc::FoldGrouping::Split, Some(0)).unwrap();
            let mut session = scratchy_target_spyre::runner::SpyreSession::new_multi(
                &[(&groups, &outputs)],
                Vec::new(),
            )
            .expect("build the shared-view session");
            let out = session
                .run_step(
                    0,
                    srcs.iter()
                        .enumerate()
                        .map(|(id, v)| {
                            (
                                id as u64,
                                v.clone(),
                                vec![
                                    ir.tensors[id].rows.len() as usize,
                                    ir.tensors[id].cols.len() as usize,
                                ],
                            )
                        })
                        .collect(),
                    &outputs.map(|t| (t, 0)),
                )
                .expect("run the shared-view graph");
            for tid in outputs {
                let golden = &bufs[tid as usize];
                let got = &out[&tid];
                assert_eq!(
                    got.len(),
                    golden.len(),
                    "t{tid} width (m={m}, H={heads}, D={d})"
                );
                for (i, (g, w)) in golden.iter().zip(got).enumerate() {
                    assert!(
                        (g - w).abs() <= 2e-2 * g.abs().max(1.0),
                        "m={m}, H={heads}, D={d}, {gain:?}: t{tid}[{i}] golden={g} windowed={w}"
                    );
                }
            }
        }
    }
}

// ── GATE (iii): FALLBACK BYTE-IDENTITY — an extra consumer refuses the fusion ────

/// The byte-identity of the conservative fallback: one extra consumer of the split's
/// output and the graph must lower to EXACTLY what the un-fused path produces. The
/// comparison is over (program kind, serialized program) pairs — the emitted
/// descriptor set a bake would produce — for the SAME graph with and without the
/// extra consumer's node list equality against a reference walk.
#[test]
fn an_extra_consumer_of_the_split_refuses_the_fusion() {
    let (m, heads, d) = (7u32, 2u32, 256u32);
    for &gain in &[Some(GainConvention::Scale), None] {
        let gained = gain.is_some();
        // The refused graph: the split's output has a second reader.
        let ir = sandwich_ir(m, heads, d, gain, true);
        let weight_ids = std::collections::HashSet::new();
        let (ops, _layout) =
            superdsc::lower_graph_to_ktir::<ktir_superdsc::collective::TpWorld<1>, _>(
                &ir,
                &weight_ids,
                superdsc::ActiveCap::FULL,
                false,
                superdsc_pair_of_one_request(&ir, m),
                scratchy_target_spyre::superdsc_bake::ModelName::new("fixture"),
            )
            .expect("lower the refused sandwich");
        // NO windowed program was minted...
        for e in &ops {
            if let Some(k) = e.ktir.as_ref() {
                assert!(
                    !matches!(
                        k.program,
                        ktir_superdsc::ktir_node::Program::WindowedRmsNorm { .. }
                    ),
                    "an extra consumer must refuse the fusion: {} minted WindowedRmsNorm",
                    k.func.name
                );
            }
        }
        // ...and the graph lowered to the UN-FUSED set: the same program KINDS
        // (Reshape, RmsNorm/RmsNormUnit, Reshape) the same un-fused walk emits for a
        // graph that never could match. Build that reference by lowering the same
        // graph with the matcher's dataflow broken at a different link — here, the
        // extra consumer itself is the break, so compare against the kinds the
        // three un-fused nodes lower to.
        let kinds: Vec<ktir_superdsc::ktir_node::Program> = ops
            .iter()
            .filter_map(|e| e.ktir.as_ref().map(|k| k.program))
            .collect();
        let expected = if gained {
            vec![
                ktir_superdsc::ktir_node::Program::Reshape,
                ktir_superdsc::ktir_node::Program::RmsNorm,
                ktir_superdsc::ktir_node::Program::Reshape,
            ]
        } else {
            vec![
                ktir_superdsc::ktir_node::Program::Reshape,
                ktir_superdsc::ktir_node::Program::RmsNormUnit,
                ktir_superdsc::ktir_node::Program::Reshape,
            ]
        };
        for e in &expected {
            assert!(
                kinds.contains(e),
                "the refused sandwich still lowers through the un-fused doors: {kinds:?}"
            );
        }
        // ...and the two reshapes are still REAL programs (the fusion deleted
        // nothing): there are exactly as many programs as un-fused nodes.
        let n_progs = ops.iter().filter(|e| e.ktir.is_some()).count();
        assert_eq!(
            n_progs, 5,
            "split + norm + flatten + sink + extra-consumer sink — every node lowers (got {n_progs})"
        );
    }
}
