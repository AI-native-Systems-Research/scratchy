// SPDX-License-Identifier: Apache-2.0

//! The routed-experts block on the card: the splice's own `moe.py` program at `<tokens>` rows — the
//! gathered form at one, the persistent past it — run as a bundle in production's launch groups and
//! checked against the block's f64 reference.
//!
//! ```bash
//! cargo --config patches/oco.toml run --release -p scratchy-target-spyre-card \
//!   --example moe_probe -- <work-dir> [<tokens>]
//! ```
//!
//! The program is the bake's (`routed_block_kernel`, then `program`), its banks allocated as rows
//! of kernel blocks (`allocate_routed_block_banks`) and staged as the dense kernel those rows are,
//! its compiler buffers staged in the frame its parameters' regions state through
//! `LoadConst::CompilerBuffer` (production's `routed_block.rs`), and its registry constants from
//! `wiring::synthetic_constants`. The reference ranks the logits the card holds (`card_held`) in
//! `torch.topk`'s order, scales them, softmaxes the `TOP_K` picks and weights each pick's gelu MLP
//! by its expert's scale. A control with every expert shifted to its neighbour must land far away,
//! or the check proves nothing.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::EmittedOp;
use ktir_superdsc::ktir_node::KtirNode;
use ktir_superdsc::placement::BundleLayout;
use ktir_superdsc::reserved_tids::RESERVED_TID_FLOOR;
use scratchy_triton_splice::{
    ROUTED_BLOCK_OPERANDS, RoutedBlockGeometry, RoutedOperand, allocate_routed_block_banks,
    routed_block_compiler_buffers, routed_block_kernel,
};

type W1 = TpWorld<1>;

// Three different extents, so a `[T, I]` intermediate is never mistaken for a `[T, E]` one.
const H: u32 = 256;
const I: u32 = 128;
const E: u32 = 64;
const TOP_K: u32 = 8;
const ROUTE_SCALE: f32 = 0.25;

/// The block's deterministic draw (the triton-numeric leg's generator).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, scale: f64) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale
    }
    fn fill(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

/// `v` as the f16 the card holds, back as f64.
fn f16(v: f64) -> f64 {
    f64::from(half::f16::from_f64(v).to_f32())
}

/// One draw, every value already at f16: `x [T, H]`, `logits [T, E]`, the `[E·I, H]` gate and up
/// banks, the `[E·H, I]` down bank, `per_expert_scale [E]`.
struct Draw {
    tokens: usize,
    x: Vec<f64>,
    logits: Vec<f64>,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
    pes: Vec<f64>,
}

impl Draw {
    fn of(seed: u64, tokens: usize) -> Self {
        let mut r = Lcg(seed);
        let q = |v: Vec<f64>| v.into_iter().map(f16).collect::<Vec<_>>();
        let (h, i, e) = (H as usize, I as usize, E as usize);
        Draw {
            tokens,
            x: q(r.fill(tokens * h, 1.0)),
            logits: q(r.fill(tokens * e, 3.0)),
            gate: q(r.fill(e * i * h, 1.0 / (h as f64).sqrt())),
            up: q(r.fill(e * i * h, 1.0 / (h as f64).sqrt())),
            down: q(r.fill(e * h * i, 1.0 / (i as f64).sqrt())),
            pes: q((0..e).map(|_| r.next(1.0).abs() + 0.5).collect()),
        }
    }
}

/// The values the card holds for the f16 values `v`: the staging re-encodes IEEE half as SEN169,
/// one mantissa bit fewer (`sen_convert::ieee_to_sen_slice`), so two values one IEEE ulp apart can be
/// one device value — which the device's top-k breaks to the lower lane, `torch.topk`'s rule over
/// the values it is handed. MEASURED at 48 tokens: both missed picks were such one-ulp pairs.
fn card_held(v: &[f64]) -> Vec<f64> {
    let ieee: Vec<u16> = v.iter().map(|&x| half::f16::from_f64(x).to_bits()).collect();
    let (mut sen, mut back) = (vec![0u16; ieee.len()], vec![0u16; ieee.len()]);
    scratchy_target_spyre::sen_convert::ieee_to_sen_slice(&ieee, &mut sen);
    scratchy_target_spyre::sen_convert::sen_to_ieee_slice(&sen, &mut back);
    back.iter().map(|&b| half::f16::from_bits(b).to_f64()).collect()
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// The batched form's dense route, expert-major `[E, T]`: each token's softmax over its `TOP_K`
/// picks at the picked experts, times each expert's scale; 0 elsewhere.
fn reference_route(d: &Draw) -> Vec<f64> {
    let (e, k) = (E as usize, TOP_K as usize);
    let mut route = vec![0.0; e * d.tokens];
    let held = card_held(&d.logits);
    for t in 0..d.tokens {
        let logits = &held[t * e..(t + 1) * e];
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let chosen = &order[..k];
        let s: Vec<f64> = chosen.iter().map(|&c| logits[c] * f64::from(ROUTE_SCALE)).collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = s.iter().map(|v| (v - m).exp()).sum();
        for (slot, &c) in chosen.iter().enumerate() {
            route[c * d.tokens + t] = (s[slot] - m).exp() / total * d.pes[c];
        }
    }
    route
}

/// The block in f64, token by token, every selected expert moved by `shift` (the control at 1).
fn reference(d: &Draw, shift: usize) -> Vec<f64> {
    let (h, i, e, k) = (H as usize, I as usize, E as usize, TOP_K as usize);
    let mut out = vec![0.0; d.tokens * h];
    let held = card_held(&d.logits);
    for t in 0..d.tokens {
        let logits = &held[t * e..(t + 1) * e];
        let x = &d.x[t * h..(t + 1) * h];
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let chosen = &order[..k];
        let s: Vec<f64> = chosen.iter().map(|&c| logits[c] * f64::from(ROUTE_SCALE)).collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
        let total: f64 = ex.iter().sum();
        for (slot, &sel) in chosen.iter().enumerate() {
            let w = ex[slot] / total * d.pes[sel];
            let ex_i = (sel + shift) % e;
            let act: Vec<f64> = (0..i)
                .map(|ii| {
                    let row = (ex_i * i + ii) * h;
                    let g: f64 = (0..h).map(|hh| x[hh] * d.gate[row + hh]).sum();
                    let u: f64 = (0..h).map(|hh| x[hh] * d.up[row + hh]).sum();
                    gelu_tanh(g) * u
                })
                .collect();
            for hh in 0..h {
                let row = (ex_i * h + hh) * i;
                out[t * h + hh] += w * (0..i).map(|ii| act[ii] * d.down[row + ii]).sum::<f64>();
            }
        }
    }
    out
}

fn f16_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| half::f16::from_f64(*v).to_le_bytes())
        .collect()
}

/// `bytes` written as `dir/name`; the path, as `bundle_run` takes it.
fn put(dir: &Path, name: &str, bytes: &[u8]) -> Result<String> {
    let p = dir.join(name);
    std::fs::write(&p, bytes).with_context(|| format!("write {}", p.display()))?;
    Ok(p.display().to_string())
}

/// The bake's placement and lowering of the block's program at `g`, its banks rows of kernel
/// blocks.
fn lowered(node: &KtirNode, g: RoutedBlockGeometry) -> Result<(BundleLayout, Vec<EmittedOp<W1>>)> {
    let layout = triton_ktir_superdsc::layout::for_node(node).map_err(|e| anyhow!("{e}"))?;
    allocate_routed_block_banks(
        node,
        g,
        |op| {
            let at = ROUTED_BLOCK_OPERANDS
                .iter()
                .position(|&o| o == op)
                .ok_or_else(|| format!("{op:?} is not a stated operand"))?;
            node.bindings
                .get(at)
                .map(|b| b.get())
                .ok_or_else(|| format!("no parameter {at}"))
        },
        &layout,
    )
    .map_err(|e| anyhow!("{e}"))?;
    let mut sym = 0i64;
    let ops = ktir_superdsc::emit::whole_function::lower_walk::<W1>(
        node,
        Some(&layout),
        &mut sym,
        &mut ktir_superdsc::emit::ktir_matmul_fp8::QuantizedActivations::default(),
    )
    .map_err(|e| anyhow!("{}", e.message))?;
    Ok((layout, ops))
}

/// The reserved tensors the layout placed, staged with production's values (`synthetic_constants`,
/// the registry slots this program's own `registry_constants`). Any other reserved placement is
/// refused by name: this leg would not know what to stage there.
fn reserved_inputs(dir: &Path, node: &KtirNode, layout: &BundleLayout) -> Result<Vec<String>> {
    let scales: &'static [f32] = Box::leak(
        triton_ktir_superdsc::layout::registry_constants(node)
            .map_err(|e| anyhow!("{e}"))?
            .into_boxed_slice(),
    );
    let synthetic = scratchy_target_spyre::wiring::synthetic_constants(
        &scratchy_target_spyre::wiring::ConstantEnv {
            hidden: H as usize,
            head_dim: H as usize,
            mq_pad: 1,
            uses_ones_reduce: false,
            ones_reduce_len: None,
            uses_identity: false,
            rope_class_hds: &[],
            attn_class_hds: &[],
            rms_invcols: &[],
            rows: 1,
            scalarmul_scales: scales,
        },
    );
    let mut out = Vec::new();
    for (&tid, p) in layout
        .placements
        .iter()
        .filter(|(t, _)| **t >= RESERVED_TID_FLOOR)
    {
        let size = p.size as usize;
        let Some((_, values)) = synthetic.iter().find(|(t, _)| *t == tid) else {
            bail!("t{tid}: a reserved placement this leg does not stage");
        };
        let mut b: Vec<u8> = values
            .to_vec()
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        if b.len() > size {
            bail!("t{tid}: production stages {} B into a {size} B placement", b.len());
        }
        b.resize(size, 0);
        out.push(format!("t{tid}={}", put(dir, &format!("reserved_{tid}.bin"), &b)?));
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root: PathBuf = args
        .get(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("usage: moe_probe <work-dir> [<tokens>]"))?;
    let tokens: u32 = args.get(2).map_or(Ok(1), |s| {
        s.parse().with_context(|| format!("{s:?} is not a token count"))
    })?;
    let g = RoutedBlockGeometry {
        tokens,
        hidden: H,
        inter: I,
        experts: E,
        top_k: TOP_K,
        route_scale: ROUTE_SCALE,
    };
    let node = routed_block_kernel(g)
        .and_then(|k| k.program())
        .map_err(|e| anyhow!("{e}"))?;
    let (layout, ops) = lowered(&node, g)?;
    let mut histogram = std::collections::BTreeMap::<String, usize>::new();
    for o in &ops {
        for c in o.dsc().dscs_.dsc().computeOp_.iter() {
            *histogram.entry(c.opFuncName.to_string()).or_default() += 1;
        }
    }
    println!("moe_probe: {tokens} token(s), {} descriptors {histogram:?}", ops.len());
    let dir = root.join(format!("moe_t{tokens}"));
    let _ = std::fs::remove_dir_all(&dir);
    triton_ktir_superdsc::bake::write_placements(&dir, &layout)
        .map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    // The program in production's launch groups (`group_size()`, `GroupSize::PRODUCTION`
    // descriptors a group), each compiled into its own `group_<i>/`, which the runner launches in
    // order — as the bake partitions a list. One whole-program group is not what production runs:
    // MEASURED, a single image past ~4 MiB computes a wrong route on the card while reading back
    // byte-identical (`SCRATCHY_SDSC_PROG_VERIFY`).
    for (i, group) in ops
        .chunks(scratchy_target_spyre::lower_subtile_tape_to_superdsc::group_size())
        .enumerate()
    {
        let g_dir = dir.join(format!("group_{i}"));
        triton_ktir_superdsc::bake::compile(&g_dir, group)
            .map_err(|e| anyhow!("{}: {e}", g_dir.display()))?;
    }

    let d = Draw::of(1, tokens as usize);
    let tid = |param: usize| -> Result<u32> {
        node.bindings
            .get(param)
            .map(|b| b.get())
            .ok_or_else(|| anyhow!("the program has no parameter {param}"))
    };
    // The stated operands. The token rows of `x` and the logits are stick-major rows, the one-row
    // scale its bytes in order. A bank is rows of its projection's `[k, n]` kernel blocks
    // (`RoutedBlockGeometry::bank_block`, the allocation the door reads): its `[E·n, k]` weights,
    // `W [n, k]` an expert, are a dense `[k, E·n]` kernel's bytes — its transpose staged
    // stick-major at `k` rows, the map `stick:` states (`forward_tape::stick_scatter`).
    let mut inputs = Vec::new();
    for (param, (op, vals)) in [
        (RoutedOperand::X, &d.x),
        (RoutedOperand::RouterLogits, &d.logits),
        (RoutedOperand::Gate, &d.gate),
        (RoutedOperand::Up, &d.up),
        (RoutedOperand::Down, &d.down),
        (RoutedOperand::PerExpertScale, &d.pes),
    ]
    .into_iter()
    .enumerate()
    {
        let t = tid(param)?;
        let (staged, rows) = match g.bank_block(op) {
            Some((k, n)) => {
                let (k, rows_n) = (k.get() as usize, (E * n.get()) as usize);
                let mut kn = vec![0.0f64; k * rows_n];
                for r in 0..rows_n {
                    for c in 0..k {
                        kn[c * rows_n + r] = vals[r * k + c];
                    }
                }
                (kn, k as u32)
            }
            None if matches!(op, RoutedOperand::X | RoutedOperand::RouterLogits) => {
                (vals.clone(), tokens)
            }
            None => (vals.clone(), 1),
        };
        let file = format!("{}.bin", op.name());
        inputs.push(format!("t{t}={}", put(&dir, &file, &f16_bytes(&staged))?));
        inputs.push(format!("stick:t{t}={rows}"));
    }
    // The compiler's buffers, each in the frame its parameter's region states, as production lays
    // them (`routed_block.rs`): a float buffer re-encoded at staging, an integer one verbatim.
    let regions = ktir_superdsc::emit::lower_ktir_to_superdsc::regions(&node)
        .map_err(|e| anyhow!("{e:?}"))?;
    let frame = |t: u32| -> Result<(u32, u32)> {
        regions
            .iter()
            .find(|r| r.tid == t)
            .map(|r| (r.v_rows.get(), r.v_cols.get()))
            .ok_or_else(|| anyhow!("t{t} states no region"))
    };
    let mut first = ROUTED_BLOCK_OPERANDS.len();
    // The batched form's expert-major route scratch: zeros, as production stages it.
    if g.takes_route_scratch() {
        let t = tid(first)?;
        let (rows, cols) = frame(t)?;
        let (bytes, _, _) =
            scratchy_target_spyre::wiring::LoadConst::KernelScratch { rows, cols }.card_bytes::<W1>(None);
        inputs.push(format!("t{t}={}", put(&dir, "route_buf.bin", &bytes)?));
        inputs.push(format!("stick:t{t}=1"));
        first += 1;
    }
    for (i, b) in routed_block_compiler_buffers(g)
        .map_err(|e| anyhow!("{e}"))?
        .iter()
        .enumerate()
    {
        let t = tid(first + i)?;
        let (rows, cols) = frame(t)?;
        let (bytes, dt, _) = scratchy_target_spyre::wiring::LoadConst::CompilerBuffer {
            contents: b.contents(),
            rows,
            cols,
        }
        .card_bytes::<W1>(None);
        inputs.push(format!("t{t}={}", put(&dir, &format!("buffer_{t}.bin"), &bytes)?));
        if dt == scratchy_tensors::DType::F16 {
            inputs.push(format!("stick:t{t}=1"));
        } else {
            inputs.push(format!("raw:t{t}"));
        }
    }
    inputs.extend(reserved_inputs(&dir, &node, &layout)?);
    let out_t = tid(ROUTED_BLOCK_OPERANDS.len() - 1)?;
    inputs.push(format!("stick:t{out_t}={tokens}"));
    let out = dir.join("out.bin");
    let route_out = dir.join("route_out.bin");
    let route_t = tid(ROUTED_BLOCK_OPERANDS.len())?;
    let mut outputs = vec![format!("t{out_t}={}", out.display())];
    if g.takes_route_scratch() {
        outputs.push(format!("t{route_t}={}", route_out.display()));
    }
    scratchy_target_spyre_card::bundle_run::run(&dir, &inputs, &outputs)
        .with_context(|| format!("bundle_run {}", dir.display()))?;
    // The batched form's route, read back: the routing half of the block, on its own.
    if g.takes_route_scratch() {
        let rb = std::fs::read(&route_out).with_context(|| format!("read {}", route_out.display()))?;
        let words: Vec<f64> = rb
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f64::from(half::f16::from_le_bytes(*b).to_f32()))
            .collect();
        // `[E, T]` stick-major, its rows at whole sticks of tokens: element `(e, t)` at
        // `(t/64)·E·64 + e·64 + t%64` (`StickLayout::dev_off` over the padded `[E, ⌈T⌉]`).
        let at = ktir_superdsc::sdsc_abstract::StickLayout::row_blocked(
            E as usize,
            tokens.next_multiple_of(64) as usize,
        );
        let route: Vec<f64> = (0..E as usize)
            .flat_map(|e| (0..tokens as usize).map(move |t| (e, t)))
            .map(|(e, t)| words[at.dev_off(e, t)])
            .collect();
        let want = reference_route(&d);
        let (mut worst, mut at) = (0f64, 0usize);
        for (n, (g, w)) in route.iter().zip(&want).enumerate() {
            if (g - w).abs() > worst {
                (worst, at) = ((g - w).abs(), n);
            }
        }
        println!(
            "moe_probe: route worst |card - host| {worst:.3e} at expert {} token {} (card {}, host {})",
            at / tokens as usize,
            at % tokens as usize,
            route[at],
            want[at]
        );
    }
    let bytes = std::fs::read(&out).with_context(|| format!("read {}", out.display()))?;
    let got: Vec<f64> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .take((tokens * H) as usize)
        .map(|b| f64::from(half::f16::from_le_bytes(*b).to_f32()))
        .collect();
    let worst = |want: &[f64]| {
        let scale = want.iter().fold(0f64, |a, v| a.max(v.abs())).max(1e-6);
        got.iter()
            .zip(want)
            .fold(0f64, |a, (g, w)| a.max((g - w).abs()))
            / scale
    };
    let want = reference(&d, 0);
    let scale = want.iter().fold(0f64, |a, v| a.max(v.abs())).max(1e-6);
    let per_token: Vec<String> = (0..tokens as usize)
        .map(|t| {
            let r = t * H as usize..(t + 1) * H as usize;
            let w = got[r.clone()]
                .iter()
                .zip(&want[r])
                .fold(0f64, |a, (g, w)| a.max((g - w).abs()));
            format!("{:.2e}", w / scale)
        })
        .collect();
    println!("moe_probe: worst by token {per_token:?}");
    println!(
        "moe_probe: token 0, card {:?} host {:?}",
        &got[..6],
        want[..6].iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>()
    );
    let (err, control) = (worst(&want), worst(&reference(&d, 1)));
    println!("moe_probe: worst {err:.3e} of the output scale, control {control:.3e}");
    if err >= 2e-2 || control <= 2e-1 {
        bail!("moe_probe: the card's block is {err:.3e} from the reference (control {control:.3e})");
    }
    println!("moe_probe: the routed block matches its reference on the card");
    Ok(())
}
