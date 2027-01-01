// SPDX-License-Identifier: Apache-2.0

//! The card's top-k pair: its slot order and its tie rule, measured.
//!
//! ```bash
//! cargo --config patches/senlib.toml --config patches/oco.toml run --release \
//!   -p scratchy-target-spyre-card --example topk_probe -- <work-dir> [<candidates> <slots>]
//! ```
//!
//! Two one-kernel bundles over one `[candidates, TOKENS]` fp16 input sticked on the tokens
//! (`emit::assemble_topk`'s own form): `topkindex` and `topkvalue` at `slots` slots (the
//! fixtures' `[64, 8]` by default). Every token column holds heavily tied values, so the indices
//! the card returns name its tie rule: the host's `torch.topk` order (descending, ties to the
//! LOWER index) or the later scan position. The leg prints which, and exits non-zero when the
//! card matches neither.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::{EmittedOp, TopKGeom};
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement};
use ktir_superdsc::superdsc_opspec::OpFunc;

type W1 = TpWorld<1>;

const TOKENS: u32 = 64;

/// The probe's `[candidates, slots]`.
#[derive(Clone, Copy)]
struct Geom {
    candidates: u32,
    slots: u32,
}

/// Candidate `r`'s value for token `c`: sixteen distinct values, each held by `candidates / 16`
/// candidates.
fn value(r: u32, c: u32) -> f32 {
    ((r * 5 + c) % 16) as f32
}

/// The host's top-k of token `c`: the `slots` best `(value, index)`, descending, ties broken by
/// `lower_first` (the lower index first) or the reverse.
fn host_topk(g: Geom, c: u32, lower_first: bool) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> = (0..g.candidates).map(|r| (value(r, c), r)).collect();
    all.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then(if lower_first {
            a.1.cmp(&b.1)
        } else {
            b.1.cmp(&a.1)
        })
    });
    all.truncate(g.slots as usize);
    all
}

/// The bundle's layout: the input, then one `[slots, TOKENS]` output.
fn layout(g: Geom, src: u32, dst: u32) -> BundleLayout {
    let seg = SegRole::Activation.segment();
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for (tid, rows, role) in [
        (src, g.candidates, SegRole::Activation),
        (dst, g.slots, SegRole::Logits),
    ] {
        let size = u64::from(rows) * u64::from(TOKENS) * 2;
        l.ids.borrow_mut().insert(act_name(tid), PlaceId::Act(tid));
        l.placements.insert(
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
        off += size;
    }
    l.segment_bytes[seg] = off;
    l
}

fn bake(dir: &Path, ops: &[EmittedOp<W1>], l: &BundleLayout) -> Result<()> {
    let _ = std::fs::remove_dir_all(dir);
    triton_ktir_superdsc::launch_map::write_placements(dir, l)
        .map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    triton_ktir_superdsc::bake::compile(dir, ops).map_err(|e| anyhow!("{}: {e}", dir.display()))
}

/// Run `member` over the input and read its `[slots, TOKENS]` output back as fp16 magnitudes.
fn run_member(root: &Path, g: Geom, member: OpFunc, input: &[u8]) -> Result<Vec<f32>> {
    let (src, dst) = (0u32, 1u32);
    let l = layout(g, src, dst);
    let mut sym = 0i64;
    let geom = TopKGeom {
        candidates: g.candidates,
        slots: g.slots,
        tokens: TOKENS,
    };
    let op = ktir_superdsc::emit::assemble_topk::<W1>(
        &format!("{member:?}"),
        member,
        geom,
        &act_name(src),
        &act_name(dst),
        &mut sym,
        Some(&l),
    )
    .map_err(|e| anyhow!("{e}"))?;
    let dir = root.join(format!("{member:?}"));
    bake(&dir, &[op], &l)?;
    let x = dir.join("input.bin");
    std::fs::write(&x, input).with_context(|| format!("write {}", x.display()))?;
    let out = dir.join("output.bin");
    scratchy_target_spyre_card::bundle_run::run(
        &dir,
        &[
            format!("t{src}={}", x.display()),
            format!("stick:t{src}={}", g.candidates),
            format!("stick:t{dst}={}", g.slots),
        ],
        &[format!("t{dst}={}", out.display())],
    )
    .with_context(|| format!("bundle_run {}", dir.display()))?;
    let bytes = std::fs::read(&out).with_context(|| format!("read {}", out.display()))?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .take((g.slots * TOKENS) as usize)
        .map(|b| half::f16::from_le_bytes(*b).to_f32())
        .collect())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root: PathBuf = args
        .get(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("usage: topk_probe <work-dir> [<candidates> <slots>]"))?;
    let num = |i: usize, default: u32| -> Result<u32> {
        args.get(i).map_or(Ok(default), |s| {
            s.parse()
                .with_context(|| format!("argument {i}: {s:?} is not a count"))
        })
    };
    let g = Geom {
        candidates: num(2, 64)?,
        slots: num(3, 8)?,
    };
    println!(
        "topk_probe: {} candidates, {} slots, {TOKENS} tokens",
        g.candidates, g.slots
    );
    // Row-major `[candidates, TOKENS]`: candidate `r`, token `c` at `r · TOKENS + c`.
    let input: Vec<u8> = (0..g.candidates)
        .flat_map(|r| (0..TOKENS).map(move |c| value(r, c)))
        .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let idx = run_member(&root, g, OpFunc::TopKIndex, &input)?;
    let val = run_member(&root, g, OpFunc::TopKValue, &input)?;
    // Output `[slots, TOKENS]`: slot `s`, token `c` at `s · TOKENS + c`.
    let at = |v: &[f32], s: u32, c: u32| v[(s * TOKENS + c) as usize];
    let matches = |lower_first: bool| {
        (0..TOKENS).all(|c| {
            host_topk(g, c, lower_first)
                .iter()
                .enumerate()
                .all(|(s, &(v, r))| at(&val, s as u32, c) == v && at(&idx, s as u32, c) == r as f32)
        })
    };
    let card0: Vec<(f32, f32)> = (0..g.slots.min(8))
        .map(|s| (at(&val, s, 0), at(&idx, s, 0)))
        .collect();
    println!("token 0, card (value, index) by slot: {card0:?}");
    println!(
        "token 0, host lower-first: {:?}",
        &host_topk(g, 0, true)[..g.slots.min(8) as usize]
    );
    match (matches(true), matches(false)) {
        (true, _) => println!("topk_probe: descending, ties to the LOWER index (torch.topk)"),
        (false, true) => println!("topk_probe: descending, ties to the LATER index"),
        (false, false) => bail!("topk_probe: the card matches neither tie rule"),
    }
    Ok(())
}
