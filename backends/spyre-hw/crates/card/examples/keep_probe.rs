// SPDX-License-Identifier: Apache-2.0

//! The card's by-index keep over the top-k pair's indices: what it keeps and what it fills.
//!
//! ```bash
//! cargo --config patches/senlib.toml --config patches/oco.toml run --release \
//!   -p scratchy-target-spyre-card --example keep_probe -- <work-dir>
//! ```
//!
//! One bundle per fill: `topkindex` at `SLOTS` slots over a `[CANDIDATES, TOKENS]` fp16 input
//! sticked on the tokens, then `keepbyindex` of the same input at those indices. Every token
//! column holds heavily tied values. The host's answer is `torch.topk`'s indices (descending,
//! ties to the lower index, the pair's measured order) and each candidate kept where one names
//! it, the fill everywhere else. The leg exits non-zero when the card differs at any element.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::{EmittedOp, KeepByIndexTensors, TopKGeom};
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement};
use ktir_superdsc::superdsc_opspec::OpFunc;

type W1 = TpWorld<1>;

const CANDIDATES: u32 = 128;
const TOKENS: u32 = 64;
const SLOTS: u32 = 8;

/// Candidate `r`'s value for token `c`: sixteen distinct values, each held by eight candidates.
fn value(r: u32, c: u32) -> f32 {
    ((r * 5 + c) % 16) as f32
}

/// The host's kept column for token `c`: the candidates `torch.topk` takes keep their value, every
/// other candidate is `fill`.
fn host_kept(c: u32, fill: f32) -> Vec<f32> {
    let mut order: Vec<u32> = (0..CANDIDATES).collect();
    order.sort_by(|&a, &b| value(b, c).total_cmp(&value(a, c)).then(a.cmp(&b)));
    let chosen = &order[..SLOTS as usize];
    (0..CANDIDATES)
        .map(|r| {
            if chosen.contains(&r) {
                value(r, c)
            } else {
                fill
            }
        })
        .collect()
}

/// The bundle's layout: the input, the indices, the kept values.
fn layout(tids: [u32; 3]) -> BundleLayout {
    let seg = SegRole::Activation.segment();
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for (tid, rows, role) in [
        (tids[0], CANDIDATES, SegRole::Activation),
        (tids[1], SLOTS, SegRole::Activation),
        (tids[2], CANDIDATES, SegRole::Logits),
    ] {
        let size = u64::from(rows.next_multiple_of(64)) * u64::from(TOKENS) * 2;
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

/// Run the pair then the keep over the input at `fill`, and read the kept `[CANDIDATES, TOKENS]`
/// back as fp16 values.
fn run_keep(root: &Path, name: &str, fill: f32, input: &[u8]) -> Result<Vec<f32>> {
    let (src, idx, dst) = (0u32, 1u32, 2u32);
    let l = layout([src, idx, dst]);
    let mut sym = 0i64;
    let geom = TopKGeom {
        candidates: CANDIDATES,
        slots: SLOTS,
        tokens: TOKENS,
    };
    let pair = ktir_superdsc::emit::assemble_topk::<W1>(
        "topkindex",
        OpFunc::TopKIndex,
        geom,
        &act_name(src),
        &act_name(idx),
        &mut sym,
        Some(&l),
    )
    .map_err(|e| anyhow!("{e}"))?;
    let keep = ktir_superdsc::emit::try_assemble_keepbyindex::<W1>(
        "keepbyindex",
        geom,
        KeepByIndexTensors {
            values: &act_name(src),
            indices: &act_name(idx),
            out: &act_name(dst),
        },
        fill,
        &mut sym,
        Some(&l),
    )
    .map_err(|e| anyhow!("{e}"))?;
    let dir = root.join(name);
    bake(&dir, &[pair, keep], &l)?;
    let x = dir.join("input.bin");
    std::fs::write(&x, input).with_context(|| format!("write {}", x.display()))?;
    let out = dir.join("output.bin");
    scratchy_target_spyre_card::bundle_run::run(
        &dir,
        &[
            format!("t{src}={}", x.display()),
            format!("stick:t{src}={CANDIDATES}"),
            format!("stick:t{dst}={CANDIDATES}"),
        ],
        &[format!("t{dst}={}", out.display())],
    )
    .with_context(|| format!("bundle_run {}", dir.display()))?;
    let bytes = std::fs::read(&out).with_context(|| format!("read {}", out.display()))?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .take((CANDIDATES * TOKENS) as usize)
        .map(|b| half::f16::from_le_bytes(*b).to_f32())
        .collect())
}

fn main() -> Result<()> {
    let root: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("usage: keep_probe <work-dir>"))?;
    // Row-major `[CANDIDATES, TOKENS]`: candidate `r`, token `c` at `r · TOKENS + c`.
    let input: Vec<u8> = (0..CANDIDATES)
        .flat_map(|r| (0..TOKENS).map(move |c| value(r, c)))
        .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let mut wrong = 0usize;
    for (name, fill) in [("keep_zero", 0.0f32), ("keep_ninf", f32::NEG_INFINITY)] {
        let kept = run_keep(&root, name, fill, &input)?;
        let at = |r: u32, c: u32| kept[(r * TOKENS + c) as usize];
        let mut bad = 0usize;
        for c in 0..TOKENS {
            let want = host_kept(c, fill);
            for r in 0..CANDIDATES {
                let got = at(r, c);
                if got.to_bits() != want[r as usize].to_bits() && !(got == want[r as usize]) {
                    if bad < 4 {
                        println!(
                            "{name}: token {c} candidate {r}: card {got}, host {}",
                            want[r as usize]
                        );
                    }
                    bad += 1;
                }
            }
        }
        let kept0: Vec<(u32, f32)> = (0..CANDIDATES)
            .filter(|&r| at(r, 0) != fill)
            .map(|r| (r, at(r, 0)))
            .collect();
        println!("{name}: token 0, card kept {kept0:?}; {bad} element(s) differ");
        wrong += bad;
    }
    if wrong > 0 {
        bail!("keep_probe: {wrong} element(s) differ from torch.topk then keep");
    }
    println!("keep_probe: keepbyindex keeps the pair's indices and fills the rest, element-exact");
    Ok(())
}
