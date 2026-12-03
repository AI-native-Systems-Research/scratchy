// SPDX-License-Identifier: Apache-2.0

//! THE MoE KERNEL THROUGH THE FRONT END AND THE EMULATOR: `kernels/moe.py`'s `moe_gathered`
//! against an f64 model of the reference's math (`spyre_inference/moe.py` R:394-431).
//!
//! The weights are drawn in CHECKPOINT order (`gate_up_proj [E, 2I, H]`, `down_proj [E, H, I]`,
//! `per_expert_scale [E]`) and staged by the permutation `kernels/moe.py`'s docstring states; the
//! f64 model reads the checkpoint arrays directly, so the staging is checked with the kernel.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

const SRC: &str = include_str!("../../../../kernels/moe.py");

/// The device stick in fp16 elements: the kernel's `STICK`.
const STICK: usize = 64;

#[derive(Clone, Copy)]
struct Geometry {
    tokens: usize,
    h: usize,
    i: usize,
    e: usize,
    k: usize,
}

const PTRS: [&str; 6] = ["x", "router_logits", "gate_w", "up_w", "down_w", "out"];

/// Each entry point's pointer parameters, in order: the persistent one adds its route buffer.
fn ptrs(kernel: &str) -> Vec<&'static str> {
    let mut p = PTRS.to_vec();
    if kernel == "moe_persistent" {
        p.push("route_buf");
    }
    p
}

fn spec(kernel: &str, g: Geometry) -> KernelSpec {
    let mut signature = HashMap::new();
    for p in ptrs(kernel) {
        signature.insert(p.to_string(), ArgSpec::parse("*fp16").expect("pointer spec"));
    }
    let mut constexprs = HashMap::new();
    for (k, v) in [
        ("TOKENS", g.tokens),
        ("H", g.h),
        ("I", g.i),
        ("E", g.e),
        ("TOP_K", g.k),
        ("STICK", STICK),
    ] {
        signature.insert(k.to_string(), ArgSpec::parse("constexpr").expect("constexpr"));
        constexprs.insert(k.to_string(), Val::Int(v as i128));
    }
    KernelSpec { kernel: kernel.to_string(), signature, constexprs, file: "moe.py".to_string() }
}

/// The lowered kernel and the buffers the compiler appended to its parameters.
fn lowered(kernel: &str, g: Geometry) -> (IRFunction<'static>, Vec<triton_ktir::ir::CompilerBuffer>) {
    let mut tt = codegen::compile(SRC, &spec(kernel, g), Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused: {e}"));
    let mut m =
        triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("from_ttir refused: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("make_ktir refused: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1]).unwrap_or_else(|e| panic!("to_ktir refused: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused: {e}"));
    (f, m.compiler_buffers.clone())
}

/// Round to f16 through the emulator's own codec.
fn f16(v: f64) -> f64 {
    let b = ktir_core::codec::encode(&[v as f32], DType::F16);
    ktir_core::codec::decode(&b, 1, DType::F16)[0] as f64
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, scale: f64) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 11) as f64) / ((1u64 << 53) as f64);
        f16((2.0 * u - 1.0) * scale)
    }
    fn fill(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

/// One draw, in checkpoint order.
struct Checkpoint {
    g: Geometry,
    x: Vec<f64>,
    logits: Vec<f64>,
    gate_up_proj: Vec<f64>,
    down_proj: Vec<f64>,
    per_expert_scale: Vec<f64>,
}

impl Checkpoint {
    fn draw(g: Geometry, seed: u64) -> Self {
        let mut r = Lcg(seed);
        Self {
            g,
            x: r.fill(g.tokens * g.h, 1.0),
            logits: r.fill(g.tokens * g.e, 3.0),
            gate_up_proj: r.fill(g.e * 2 * g.i * g.h, 1.0 / (g.h as f64).sqrt()),
            down_proj: r.fill(g.e * g.h * g.i, 1.0 / (g.i as f64).sqrt()),
            per_expert_scale: (0..g.e).map(|_| r.next(1.0).abs() + 0.5).collect(),
        }
    }

    /// The staged pools, by `kernels/moe.py`'s docstring.
    fn staged(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let Geometry { h, i, e, .. } = self.g;
        let (mut gate, mut up, mut down) = (vec![0.0; e * h * i], vec![0.0; e * h * i], vec![0.0; e * i * h]);
        for ex in 0..e {
            for hh in 0..h {
                for ii in 0..i {
                    gate[(ex * h + hh) * i + ii] = self.gate_up_proj[(ex * 2 * i + ii) * h + hh];
                    up[(ex * h + hh) * i + ii] = self.gate_up_proj[(ex * 2 * i + i + ii) * h + hh];
                    down[(ex * i + ii) * h + hh] =
                        f16(self.per_expert_scale[ex] * self.down_proj[(ex * h + hh) * i + ii]);
                }
            }
        }
        (gate, up, down)
    }
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// The f64 model off the CHECKPOINT arrays: softmax, top-k (lowest lane on a tie), renormalized
/// weights, Σ_k w_k · down_e(gelu(x·gate_e) ⊙ (x·up_e)). `shift` moves every selected expert to its
/// neighbour: the control.
fn reference(c: &Checkpoint, shift: usize) -> Vec<f64> {
    let Geometry { tokens, h, i, e, k } = c.g;
    let mut out = vec![0.0; tokens * h];
    for t in 0..tokens {
        let l = &c.logits[t * e..(t + 1) * e];
        let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = l.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = ex.iter().sum();
        let probs: Vec<f64> = ex.iter().map(|v| v / s).collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).expect("finite").then(a.cmp(&b)));
        let chosen = &order[..k];
        let total: f64 = chosen.iter().map(|&x| probs[x]).sum();
        let xr = &c.x[t * h..(t + 1) * h];
        for &sel in chosen {
            let w = probs[sel] / total;
            let ex = (sel + shift) % e;
            let mut act = vec![0.0; i];
            for (ii, a) in act.iter_mut().enumerate() {
                let (mut gs, mut us) = (0.0, 0.0);
                for (hh, xv) in xr.iter().enumerate() {
                    gs += xv * c.gate_up_proj[(ex * 2 * i + ii) * h + hh];
                    us += xv * c.gate_up_proj[(ex * 2 * i + i + ii) * h + hh];
                }
                *a = gelu_tanh(gs) * us;
            }
            for hh in 0..h {
                let d: f64 = act
                    .iter()
                    .enumerate()
                    .map(|(ii, a)| a * c.per_expert_scale[ex] * c.down_proj[(ex * h + hh) * i + ii])
                    .sum();
                out[t * h + hh] += w * d;
            }
        }
    }
    out
}

fn executed(kernel: &str, c: &Checkpoint) -> Vec<f64> {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    let g = c.g;
    let (f, compiler_buffers) = lowered(kernel, g);
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    let f16b =
        |v: &[f64]| ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16);
    let (gate, up, down) = c.staged();
    let mut bound: Vec<(Vec<u8>, Vec<usize>, DType)> = vec![
        (f16b(&c.x), vec![g.tokens, g.h], DType::F16),
        (f16b(&c.logits), vec![g.tokens, g.e], DType::F16),
        (f16b(&gate), vec![g.e, g.h * g.i], DType::F16),
        (f16b(&up), vec![g.e, g.h * g.i], DType::F16),
        (f16b(&down), vec![g.e, g.i * g.h], DType::F16),
        (f16b(&vec![0.0; g.tokens * g.h]), vec![g.tokens, g.h], DType::F16),
    ];
    if kernel == "moe_persistent" {
        bound.push((f16b(&vec![0.0; g.e * g.tokens]), vec![g.e, g.tokens], DType::F16));
    }
    // The compiler's own index buffers (`spill_gather_indices`), from its list.
    for b in &compiler_buffers {
        let v = b.contents().initial_i32();
        let n = v.len();
        bound.push((v.iter().flat_map(|w| w.to_le_bytes()).collect(), vec![n], DType::I32));
    }
    assert_eq!(bound.len(), params.len(), "every parameter is bound, each exactly once");
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) =
        ktir_emulator::interpreter::execute_function_with_latency(&f, &args, HardwareConfig::default())
            .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    raw.get(&params[5]).expect("`out` is written").data.iter().map(|&v| v as f64).collect()
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-3);
    got.iter().zip(want).map(|(g, w)| (g - w).abs() / scale).fold(0.0, f64::max)
}

/// THE TOLERANCE, from the kernel's arithmetic: products, contraction results and the gelu are
/// rounded to f16 (relative step 2^-11) through about four roundings in sequence, so a few 1e-3 of
/// the output scale is the expected error; 2e-2 is an order of magnitude over it and an order of
/// magnitude under the control's distance (asserted ≥ 10×).
const TOLERANCE: f64 = 2e-2;

fn check(kernel: &str, g: Geometry, seed: u64) {
    let c = Checkpoint::draw(g, seed);
    let got = executed(kernel, &c);
    let err = worst(&got, &reference(&c, 0));
    let control = worst(&got, &reference(&c, 1));
    println!(
        "{kernel} T={} H={} I={} E={} K={}: worst {err:.3e}, control {control:.3e}",
        g.tokens, g.h, g.i, g.e, g.k
    );
    assert!(err < TOLERANCE, "differs from the reference by {err:.3e} of the output scale");
    assert!(control > 10.0 * TOLERANCE, "the control is only {control:.3e} away");
}

/// The small geometry: TOP_K = 8 is Triton's gather floor.
const SMALL: Geometry = Geometry { tokens: 1, h: 128, i: 64, e: 16, k: 8 };

#[test]
fn gathered_one_token() {
    check("moe_gathered", SMALL, 1);
}

#[test]
fn gathered_two_tokens() {
    check("moe_gathered", Geometry { tokens: 2, ..SMALL }, 2);
}

/// Every axis several sticks (H = 3, I = 2), within the emulator's per-core LX budget: it holds each
/// op's whole tile on one core, and the three gathered `[8, H, I]` blocks are resident together.
#[test]
fn gathered_multi_stick() {
    check("moe_gathered", Geometry { tokens: 1, h: 192, i: 128, e: 16, k: 8 }, 3);
}

/// The persistent form's fewest tokens: its expert-major route row is `TOKENS * 2` bytes against
/// Triton's 16-byte descriptor floor (it runs only past the gathered form's 8 tokens).
#[test]
fn persistent_eight_tokens() {
    check("moe_persistent", Geometry { tokens: 8, ..SMALL }, 4);
}

#[test]
fn persistent_sixteen_tokens() {
    check("moe_persistent", Geometry { tokens: 16, ..SMALL }, 5);
}

#[test]
fn persistent_multi_stick() {
    check("moe_persistent", Geometry { tokens: 8, h: 192, i: 128, e: 16, k: 8 }, 6);
}
