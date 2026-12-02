// SPDX-License-Identifier: Apache-2.0

//! THE MoE KERNELS, through the ladder: `kernels/moe.py`'s `moe_gathered` (the reference's
//! `_moe_gathered`) and `moe_persistent` (its `_moe_persistent`), both at their gemma-4 recipe,
//! from Python to the emulator, against one f64 model of the reference's own math.
//!
//! ```text
//!   triton_frontend      .py -> TTIR       (include_str!'d from the spyre target: the file
//!                                           the splice splices, not a test-local copy)
//!   triton_ktir          TTIR -> KTIR      (the routed ids -> indirect slab tiles)
//!   to_ktir_emit         KTIR -> IRFunction
//!   ktir_emulator        the executed output
//! ```

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use ktir_emulator::interpreter::Arg;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

const SRC: &str = include_str!("../../../../kernels/moe.py");

/// A small geometry with the real one's structure: 64 experts (a whole number of f16 sticks,
/// so the softmax is the f32 island), top-8, the hidden axis in two chunks of one stick each.
const H: usize = 128;
const I: usize = 64;
const E: usize = 64;
const TOP_K: usize = 8;
const CHUNKS: usize = 2;
const S: usize = H / CHUNKS;
/// The gathered kernel's slot tile: `TOP_K` in whole 64-lane sticks.
const SLOTS: usize = TOP_K.div_ceil(64) * 64;

/// The gathered kernel's geometry at `tokens` tokens — the splice's one statement of its tables,
/// scratch and constexprs, read here rather than restated.
fn gathered(tokens: usize) -> scratchy_triton_splice::moe::MoeGeometry {
    scratchy_triton_splice::moe::MoeGeometry::of_literals(
        tokens as u32,
        (H / 64) as u32,
        I as u32,
        E as u32,
        TOP_K as u32,
        logit_scale() as f32,
    )
}

/// The operands both kernels share, in order.
const SHARED: &[(&str, &str)] = &[
    ("x", "*fp16"),
    ("router_logits", "*fp16"),
    ("gate", "*fp16"),
    ("up", "*fp16"),
    ("down", "*fp16"),
    ("out", "*fp16"),
    ("expert_scale", "*fp16"),
];

/// The router's temperature, gemma-4's own law over the hidden width.
fn logit_scale() -> f64 {
    (H as f64).powf(-0.5)
}

/// `moe_gathered`'s constants, then its scratch, by the splice's own names.
fn gathered_extra(g: &scratchy_triton_splice::moe::MoeGeometry) -> Vec<(&'static str, &'static str)> {
    use scratchy_triton_splice::moe::MoeTableValues;
    let ty = |int32: bool| if int32 { "*i32" } else { "*fp16" };
    (g.tables().iter())
        .map(|t| (t.name, ty(matches!(t.values, MoeTableValues::I32(_)))))
        .chain(g.scratch().iter().map(|s| (s.name, ty(s.int32))))
        .collect()
}

/// `moe_persistent`'s constants: its lanes, its expert eye, and the walk's row table.
const PERSISTENT_EXTRA: &[(&str, &str)] = &[
    ("lanes", "*fp16"),
    ("expert_eye", "*fp16"),
    ("expert_rows", "*i32"),
];

/// `kernel`'s spec: the shared operands then `scratch`, the shared constexprs then `extra`.
fn spec(
    kernel: &str,
    scratch: &[(&str, &str)],
    tokens: usize,
    extra: &[(&'static str, usize)],
) -> KernelSpec {
    let mut signature = HashMap::new();
    for (k, v) in SHARED.iter().chain(scratch) {
        signature.insert(k.to_string(), ArgSpec::parse(v).expect("pointer spec"));
    }
    let ces = [
        ("TOKENS", tokens),
        ("H", H),
        ("I", I),
        ("E", E),
        ("TOP_K", TOP_K),
        ("CHUNKS", CHUNKS),
    ]
    .into_iter()
    .chain(extra.iter().copied())
    .map(|(k, v)| (k, Val::Int(v as i128)))
    .chain(std::iter::once(("LOGIT_SCALE", Val::Float(logit_scale()))));
    let mut constexprs = HashMap::new();
    for (k, v) in ces {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), v);
    }
    KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: "moe.py".to_string(),
    }
}

fn lowered(spec: &KernelSpec) -> IRFunction<'static> {
    let mut tt = codegen::compile(SRC, spec, Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused the kernel: {e}"));
    let mut m = triton_ktir::from_ttir::convert(&tt)
        .unwrap_or_else(|e| panic!("from_ttir refused the kernel: {e}"));
    triton_ktir::make_ktir(&mut m, &[1])
        .unwrap_or_else(|e| panic!("make_ktir refused the kernel: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("to_ktir refused the kernel: {e}"));
    triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused the kernel: {e}"))
}

// ── the reference ────────────────────────────────────────────────────────────────────────

/// Round to f16 (RTNE), the card's compute width — through the emulator's own codec, so the
/// reference and the executor share one f16.
fn f16(v: f64) -> f64 {
    let b = ktir_core::codec::encode(&[v as f32], DType::F16);
    ktir_core::codec::decode(&b, 1, DType::F16)[0] as f64
}

/// `F.gelu(x, approximate="tanh")` as the kernel spells it: the cubic and the exp in f32, the
/// sum and divide in f16.
fn gelu(g: f64) -> f64 {
    let g32 = g as f32;
    let v = 1.595_769_2_f32 * (g32 + 0.044_715_f32 * g32 * g32 * g32);
    let e = f16((-v).exp() as f64);
    f16(g / f16(1.0 + e))
}

struct Inputs {
    tokens: usize,
    x: Vec<f64>,
    logits: Vec<f64>,
    /// `[E * CHUNKS, S, I]`.
    gate: Vec<f64>,
    up: Vec<f64>,
    /// `[E * CHUNKS, I, S]`.
    down: Vec<f64>,
    /// `[E]`, each expert's `per_expert_scale`.
    scale: Vec<f64>,
}

/// A deterministic draw. Each token's logits are a permutation of evenly spaced values, so its
/// probabilities are distinct at f16 and the top-k has no tie.
fn inputs(tokens: usize) -> Inputs {
    struct Draw(u64);
    impl Draw {
        fn u(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
        }
        fn sym(&mut self, scale: f64) -> f64 {
            (2.0 * self.u() - 1.0) * scale
        }
    }
    let mut d = Draw(0x5eed_c0de);
    let x: Vec<f64> = (0..tokens * H).map(|_| f16(d.sym(1.0))).collect();
    let mut logits = Vec::with_capacity(tokens * E);
    for _ in 0..tokens {
        let mut perm: Vec<usize> = (0..E).collect();
        for i in (1..E).rev() {
            let j = (d.u() * (i + 1) as f64) as usize % (i + 1);
            perm.swap(i, j);
        }
        logits.extend(perm.iter().map(|&p| f16(4.0 * p as f64 / E as f64 - 2.0)));
    }
    let w = |d: &mut Draw, n: usize| -> Vec<f64> { (0..n).map(|_| f16(d.sym(0.125))).collect() };
    let gate = w(&mut d, E * CHUNKS * S * I);
    let up = w(&mut d, E * CHUNKS * S * I);
    let down = w(&mut d, E * CHUNKS * I * S);
    let scale = (0..E).map(|_| f16(1.0 + d.sym(0.5))).collect();
    Inputs {
        tokens,
        x,
        logits,
        gate,
        up,
        down,
        scale,
    }
}

/// `_routing_weights(router_logits, top_k, "full_softmax", float32)` over the logits at the
/// router's temperature: the f32 softmax narrowed to f16, its top-k (descending), each weight its
/// value over the selected sum, at its expert's `per_expert_scale`.
fn route(x: &Inputs, t: usize) -> (Vec<usize>, Vec<f64>) {
    let row: Vec<f64> = x.logits[t * E..(t + 1) * E]
        .iter()
        .map(|&v| ((v as f32) * (logit_scale() as f32)) as f64)
        .collect();
    let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = row.iter().map(|v| ((v - mx) as f32).exp() as f64).collect();
    let sum: f64 = ex.iter().sum();
    let mut probs: Vec<f64> = ex.iter().map(|v| f16(v / sum)).collect();
    let mut ids = Vec::with_capacity(TOP_K);
    let mut vals = Vec::with_capacity(TOP_K);
    for _ in 0..TOP_K {
        let m = probs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let id = (0..E).rev().find(|&e| probs[e] == m).expect("a max lane");
        ids.push(id);
        vals.push(m);
        probs[id] = f64::NEG_INFINITY;
    }
    let total = f16(vals.iter().sum());
    let w = vals
        .iter()
        .zip(&ids)
        .map(|(v, &e)| f16(f16(v / total) * x.scale[e]))
        .collect();
    (ids, w)
}

/// Expert `e`'s activated row for token `t`: its gate/up entries' dots summed over the chunks.
fn activated(x: &Inputs, t: usize, e: usize) -> Vec<f64> {
    let xt = &x.x[t * H..(t + 1) * H];
    let proj = |pool: &[f64]| -> Vec<f64> {
        let mut acc = vec![0.0f64; I];
        for c in 0..CHUNKS {
            let entry = &pool[(e * CHUNKS + c) * S * I..(e * CHUNKS + c + 1) * S * I];
            for (i, a) in acc.iter_mut().enumerate() {
                let dot: f64 = (0..S).map(|s| xt[c * S + s] * entry[s * I + i]).sum();
                *a = f16(*a + f16(dot));
            }
        }
        acc
    };
    let (g, u) = (proj(&x.gate), proj(&x.up));
    (0..I).map(|i| f16(gelu(g[i]) * u[i])).collect()
}

/// `out[t]`: `pairs` (expert, weight) in the order the kernel sums them, chunk by chunk of the
/// hidden axis, at f16 between the steps.
fn combine(x: &Inputs, t: usize, pairs: &[(usize, f64)], out: &mut [f64]) {
    let acts: Vec<Vec<f64>> = pairs.iter().map(|&(e, _)| activated(x, t, e)).collect();
    for c in 0..CHUNKS {
        let mut acc = vec![0.0f64; S];
        for (j, &(e, w)) in pairs.iter().enumerate() {
            let entry = &x.down[(e * CHUNKS + c) * I * S..(e * CHUNKS + c + 1) * I * S];
            for (s, a) in acc.iter_mut().enumerate() {
                let part = f16((0..I).map(|i| acts[j][i] * entry[i * S + s]).sum());
                *a = f16(*a + f16(part * w));
            }
        }
        out[t * H + c * S..t * H + (c + 1) * S].copy_from_slice(&acc);
    }
}

/// The reference output. `GATHERED` sums each token's routed experts in slot order; the
/// persistent form sums every expert in id order, at its dense weight (zero off the top-k).
/// `shift` moves every routed id to its neighbour: the control.
fn reference(x: &Inputs, gathered: bool, shift: bool) -> Vec<f64> {
    let mut out = vec![0.0; x.tokens * H];
    for t in 0..x.tokens {
        let (ids, w) = route(x, t);
        let ids: Vec<usize> = ids
            .iter()
            .map(|&e| if shift { (e + 1) % E } else { e })
            .collect();
        let pairs: Vec<(usize, f64)> = if gathered {
            ids.into_iter().zip(w).collect()
        } else {
            (0..E)
                .map(|e| (e, ids.iter().position(|&i| i == e).map_or(0.0, |j| w[j])))
                .collect()
        };
        combine(x, t, &pairs, &mut out);
    }
    out
}

fn f16b(v: &[f64]) -> Vec<u8> {
    ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
}

/// One bound parameter after the shared operands: a constant's values, or scratch (zeros).
enum Extra {
    Const(Vec<f64>, Vec<usize>),
    ConstI32(Vec<i32>, Vec<usize>),
    Scratch(Vec<usize>, DType),
}

/// The kernels' constant inputs (`kernels/moe.py`'s module doc), each `(values, shape)`.
fn lanes() -> Extra {
    Extra::Const((1..=E).map(|e| e as f64).collect(), vec![1, E])
}

/// The gathered kernel's bound parameters past the shared operands: the splice's tables (an
/// index table bound 1-D, as the kernel reads it), then its scratch (zeros).
fn gathered_extras(g: &scratchy_triton_splice::moe::MoeGeometry) -> Vec<Extra> {
    use scratchy_triton_splice::moe::MoeTableValues;
    (g.tables().into_iter())
        .map(|t| match t.values {
            MoeTableValues::F16(v) => Extra::Const(
                v.into_iter().map(f64::from).collect(),
                t.shape.to_vec(),
            ),
            MoeTableValues::I32(v) => Extra::ConstI32(v, vec![t.shape[0] * t.shape[1]]),
        })
        .chain(g.scratch().into_iter().map(|s| {
            Extra::Scratch(
                s.shape.to_vec(),
                if s.int32 { DType::I32 } else { DType::F16 },
            )
        }))
        .collect()
}

/// Run `f` on `x` with `extra` bound after the shared operands.
fn execute(f: &IRFunction<'static>, x: &Inputs, extra: Vec<Extra>) -> HashMap<usize, Vec<f64>> {
    use ktir_emulator::latency::HardwareConfig;
    let t = x.tokens;
    let mut bound: Vec<(Vec<u8>, Vec<usize>, DType)> = vec![
        (f16b(&x.x), vec![t, H], DType::F16),
        (f16b(&x.logits), vec![t, E], DType::F16),
        (f16b(&x.gate), vec![E * CHUNKS, S, I], DType::F16),
        (f16b(&x.up), vec![E * CHUNKS, S, I], DType::F16),
        (f16b(&x.down), vec![E * CHUNKS, I, S], DType::F16),
        (f16b(&vec![0.0; t * H]), vec![t, H], DType::F16),
        (f16b(&x.scale), vec![1, E], DType::F16),
    ];
    for e in extra {
        bound.push(match e {
            Extra::Const(v, shape) => (f16b(&v), shape, DType::F16),
            Extra::ConstI32(v, shape) => (
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                shape,
                DType::I32,
            ),
            Extra::Scratch(shape, dtype) => {
                let n: usize = shape.iter().product();
                let width = if dtype == DType::I32 { 4 } else { 2 };
                (vec![0u8; n * width], shape, dtype)
            }
        });
    }
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    assert_eq!(
        params.len(),
        bound.len(),
        "one argument per pointer parameter"
    );
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            raw.get(p)
                .map(|t| (i, t.data.iter().map(|&v| v as f64).collect()))
        })
        .collect()
}

/// `got` against the reference, and against the CONTROL: the same reference with every routed
/// id moved to its neighbour must be visibly different from what ran, or the comparison could
/// not see which experts the kernel read.
fn compare(name: &str, x: &Inputs, got: &[f64], gathered: bool) {
    let truth = reference(x, gathered, false);
    let scale = truth.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-3);
    let err = |r: &[f64]| {
        got.iter()
            .zip(r)
            .map(|(g, t)| (g - t).abs() / scale)
            .fold(0.0f64, f64::max)
    };
    let worst = err(&truth);
    println!(
        "{name}  n={}  worst err {worst:.3e} (of the output's max {scale:.3})",
        got.len()
    );
    assert!(
        worst < 2e-2,
        "the executed {name} differs from the reference by {worst:.3e} of the output scale"
    );
    let control_err = err(&reference(x, gathered, true));
    assert!(
        control_err > 1e-1,
        "the shifted-expert model agrees with {name} to {control_err:.3e}, so this comparison \
         cannot see which experts the kernel read"
    );
}

#[test]
fn the_executed_gathered_kernel_computes_the_references_gathered_moe() {
    const TOKENS: usize = 3;
    let g = gathered(TOKENS);
    assert_eq!(g.chunks().get() as usize, CHUNKS, "the chunk law's count at this geometry");
    let f = lowered(&spec(
        "moe_gathered",
        &gathered_extra(&g),
        TOKENS,
        &[("SLOTS", SLOTS), ("ENT", g.ent() as usize)],
    ));
    let x = inputs(TOKENS);
    let read = execute(&f, &x, gathered_extras(&g));
    // The routing first: the ids the kernel stored in each token's first `TOP_K` slots must be
    // the reference's top-k. `ids` is the first scratch, past the shared operands and tables.
    let ids_at = SHARED.len() + scratchy_triton_splice::moe::GATHERED_TABLES;
    let got_ids: Vec<usize> = read[&ids_at]
        .chunks(SLOTS)
        .flat_map(|row| row[..TOP_K].iter().map(|&v| v as usize))
        .collect();
    let want_ids: Vec<usize> = (0..TOKENS).flat_map(|t| route(&x, t).0).collect();
    assert_eq!(got_ids, want_ids, "the kernel routed to different experts");
    compare("moe_gathered", &x, &read[&5], true);
}

#[test]
fn the_executed_persistent_kernel_computes_the_references_persistent_moe() {
    const TOKENS: usize = 4;
    let f = lowered(&spec("moe_persistent", PERSISTENT_EXTRA, TOKENS, &[]));
    let x = inputs(TOKENS);
    let mut eye = vec![0.0; E * E];
    for e in 0..E {
        eye[e * E + e] = 1.0;
    }
    // The walk's row table: expert `e`'s row `e`, one entry a 32-word stick (the page table's own
    // layout), bound 1-D as the kernel reads it.
    let row = 32;
    let mut rows = vec![0i32; E * row];
    for e in 0..E {
        rows[e * row] = e as i32;
    }
    let read = execute(
        &f,
        &x,
        vec![
            lanes(),
            Extra::Const(eye, vec![E, E]),
            Extra::ConstI32(rows, vec![E * row]),
        ],
    );
    compare("moe_persistent", &x, &read[&5], false);
}
