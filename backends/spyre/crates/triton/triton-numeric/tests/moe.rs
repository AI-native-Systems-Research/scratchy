// SPDX-License-Identifier: Apache-2.0

//! THE GATHERED MoE KERNEL, through the ladder: `kernels/moe.py` (`moe_gathered`, the reference's
//! `_moe_gathered` at its gemma-4 recipe) from Python to the emulator, against an f64 model of the
//! reference's own math.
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
use ktir_core::ir::IRFunction;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

const SRC: &str = include_str!("../../../../kernels/moe.py");

/// A small geometry with the real one's structure: two tokens, 64 experts (a whole number of
/// f16 sticks, so the softmax is the f32 island), top-8, the hidden axis in two chunks of one
/// stick each.
const TOKENS: usize = 2;
const H: usize = 128;
const I: usize = 64;
const E: usize = 64;
const TOP_K: usize = 8;
const CHUNKS: usize = 2;
const S: usize = H / CHUNKS;

const PTRS: &[(&str, &str)] = &[
    ("x", "*fp16"),
    ("router_logits", "*fp16"),
    ("gate", "*fp16"),
    ("up", "*fp16"),
    ("down", "*fp16"),
    ("out", "*fp16"),
    ("ids", "*i32"),
    ("wts", "*fp16"),
    ("act", "*fp16"),
];

fn spec() -> KernelSpec {
    let mut signature = HashMap::new();
    for (k, v) in PTRS {
        signature.insert(k.to_string(), ArgSpec::parse(v).expect("pointer spec"));
    }
    let ces: [(&str, Val); 6] = [
        ("TOKENS", Val::Int(TOKENS as i128)),
        ("H", Val::Int(H as i128)),
        ("I", Val::Int(I as i128)),
        ("E", Val::Int(E as i128)),
        ("TOP_K", Val::Int(TOP_K as i128)),
        ("CHUNKS", Val::Int(CHUNKS as i128)),
    ];
    let mut constexprs = HashMap::new();
    for (k, v) in ces {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), v);
    }
    KernelSpec {
        kernel: "moe_gathered".to_string(),
        signature,
        constexprs,
        file: "moe.py".to_string(),
    }
}

fn lowered() -> IRFunction<'static> {
    let mut tt = codegen::compile(SRC, &spec(), Target::spyre())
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
    let b = ktir_core::codec::encode(&[v as f32], ktir_core::dtypes::DType::F16);
    ktir_core::codec::decode(&b, 1, ktir_core::dtypes::DType::F16)[0] as f64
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
    x: Vec<f64>,
    logits: Vec<f64>,
    /// `[E * CHUNKS, S, I]`.
    gate: Vec<f64>,
    up: Vec<f64>,
    /// `[E * CHUNKS, I, S]`.
    down: Vec<f64>,
}

/// A deterministic draw. Each token's logits are a permutation of evenly spaced values, so its
/// probabilities are distinct at f16 and the top-k has no tie.
fn inputs() -> Inputs {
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
    let x: Vec<f64> = (0..TOKENS * H).map(|_| f16(d.sym(1.0))).collect();
    let mut logits = Vec::with_capacity(TOKENS * E);
    for _ in 0..TOKENS {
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
    Inputs {
        x,
        logits,
        gate,
        up,
        down,
    }
}

/// `_routing_weights(router_logits, top_k, "full_softmax", float32)`: the f32 softmax narrowed to
/// f16, its top-k (descending), each weight its value over the selected sum.
fn route(x: &Inputs, t: usize) -> (Vec<usize>, Vec<f64>) {
    let row = &x.logits[t * E..(t + 1) * E];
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
    let w = vals.iter().map(|v| f16(v / total)).collect();
    (ids, w)
}

/// `out[t]`: their gathered experts, chunk by chunk, at f16 between the steps.
fn reference(x: &Inputs, ids_override: Option<&[Vec<usize>]>) -> Vec<f64> {
    let mut out = vec![0.0; TOKENS * H];
    for t in 0..TOKENS {
        let (mut ids, w) = route(x, t);
        if let Some(o) = ids_override {
            ids = o[t].clone();
        }
        let xt = &x.x[t * H..(t + 1) * H];
        let acts: Vec<Vec<f64>> = ids
            .iter()
            .map(|&e| {
                let proj = |pool: &[f64]| -> Vec<f64> {
                    let mut acc = vec![0.0f64; I];
                    for c in 0..CHUNKS {
                        let entry = &pool[(e * CHUNKS + c) * S * I..(e * CHUNKS + c + 1) * S * I];
                        for (i, a) in acc.iter_mut().enumerate() {
                            let dot: f64 =
                                (0..S).map(|s| xt[c * S + s] * entry[s * I + i]).sum();
                            *a = f16(*a + f16(dot));
                        }
                    }
                    acc
                };
                let (g, u) = (proj(&x.gate), proj(&x.up));
                (0..I).map(|i| f16(gelu(g[i]) * u[i])).collect()
            })
            .collect();
        for c in 0..CHUNKS {
            let mut acc = vec![0.0f64; S];
            for (j, &e) in ids.iter().enumerate() {
                let entry = &x.down[(e * CHUNKS + c) * I * S..(e * CHUNKS + c + 1) * I * S];
                for (s, a) in acc.iter_mut().enumerate() {
                    let part = f16((0..I).map(|i| acts[j][i] * entry[i * S + s]).sum());
                    *a = f16(*a + f16(part * w[j]));
                }
            }
            out[t * H + c * S..t * H + (c + 1) * S].copy_from_slice(&acc);
        }
    }
    out
}

/// THE EXECUTED KERNEL against the reference, with a CONTROL: the same reference with every
/// routed id moved to its neighbour must be visibly different from what ran, or the comparison
/// could not see which experts the kernel read.
#[test]
fn the_executed_kernel_computes_the_references_gathered_moe() {
    use ktir_core::dtypes::DType;
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    let f = lowered();
    let x = inputs();
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    assert_eq!(params.len(), PTRS.len(), "one argument per pointer parameter");
    let bound: Vec<(Vec<u8>, Vec<usize>, DType)> = vec![
        (f16b(&x.x), vec![TOKENS, H], DType::F16),
        (f16b(&x.logits), vec![TOKENS, E], DType::F16),
        (f16b(&x.gate), vec![E * CHUNKS, S, I], DType::F16),
        (f16b(&x.up), vec![E * CHUNKS, S, I], DType::F16),
        (f16b(&x.down), vec![E * CHUNKS, I, S], DType::F16),
        (f16b(&[0.0; TOKENS * H]), vec![TOKENS, H], DType::F16),
        (vec![0u8; TOKENS * TOP_K * 4], vec![TOKENS, TOP_K], DType::I32),
        (f16b(&[0.0; TOKENS * TOP_K]), vec![TOKENS, TOP_K], DType::F16),
        (f16b(&[0.0; TOKENS * TOP_K * I]), vec![TOKENS * TOP_K, I], DType::F16),
    ];
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        &f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    let read = |i: usize| -> Vec<f64> {
        raw.get(&params[i])
            .unwrap_or_else(|| panic!("parameter {i} is written and read back"))
            .data
            .iter()
            .map(|&v| v as f64)
            .collect()
    };

    // The routing first: the ids the kernel stored must be the reference's top-k.
    let got_ids: Vec<usize> = read(6).iter().map(|&v| v as usize).collect();
    let want: Vec<(Vec<usize>, Vec<f64>)> = (0..TOKENS).map(|t| route(&x, t)).collect();
    let want_ids: Vec<usize> = want.iter().flat_map(|(ids, _)| ids.clone()).collect();
    assert_eq!(got_ids, want_ids, "the kernel routed to different experts");

    let got = read(5);
    let truth = reference(&x, None);
    let scale = truth.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-3);
    let worst = got
        .iter()
        .zip(&truth)
        .map(|(g, t)| (g - t).abs() / scale)
        .fold(0.0f64, f64::max);
    println!("moe_gathered  n={}  worst err {worst:.3e} (of the output's max {scale:.3})", TOKENS * H);
    assert!(
        worst < 2e-2,
        "the executed MoE differs from the reference by {worst:.3e} of the output scale"
    );

    let shifted: Vec<Vec<usize>> = want
        .iter()
        .map(|(ids, _)| ids.iter().map(|&e| (e + 1) % E).collect())
        .collect();
    let control = reference(&x, Some(&shifted));
    let control_err = got
        .iter()
        .zip(&control)
        .map(|(g, c)| (g - c).abs() / scale)
        .fold(0.0f64, f64::max);
    assert!(
        control_err > 1e-1,
        "the shifted-expert model agrees with the kernel to {control_err:.3e}, so this \
         comparison cannot see which experts the kernel read"
    );
}
