// SPDX-License-Identifier: Apache-2.0

//! The card's convert lanes: where each convert puts each element, measured.
//!
//! ```bash
//! cargo --config patches/oco.toml run --release -p scratchy-target-spyre-card \
//!   --example convert_lanes_probe -- <work-dir>
//! ```
//!
//! Three one-kernel bundles over a `[ROWS, 64]` pattern whose every element is its own logical
//! index (`row · 64 + lane`, exact in fp16), so each output buffer position names the logical lane
//! it holds:
//!
//! * `widen` — `dl16tofp32` over the fp16 pattern: the stagger
//!   (`ktir_core::ddl_binds::ElementArrangement::Dl16ToFp32`), re-measured as the control;
//! * `widen_int` — `dl16tofp32` then `fp32toint32`: whether the int convert keeps the widen's lanes;
//! * `int` — `fp32toint32` over the fp32 pattern staged standard: whether the int convert, alone,
//!   keeps lanes;
//! * `fp8_widen` — `fp8todl16` over one float8 stick whose 128 lanes each hold a code no other lane
//!   holds: whether the widen keeps lanes, or moves each 8-lane octile `o` of its two f16 sticks to
//!   the input's octile `rol1(o)` (the even octiles into the first stick, the odd into the second).
//!
//! Each prints the permutation it measured, block by block, and whether it is the identity or the
//! widen's stagger. The leg exits non-zero when any output is not a permutation of its input.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ktir_superdsc::collective::TpWorld;
use ktir_superdsc::emit::EmittedOp;
use ktir_superdsc::extent::Extent;
use ktir_superdsc::place::{PlaceId, act_name};
use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement};
use ktir_superdsc::superdsc_opspec::Df;

type W1 = TpWorld<1>;

/// The pattern's rows; its columns are one fp16 stick.
const ROWS: u32 = 2;
const COLS: u32 = 64;

/// Logical lane `i` of the pattern holds `i`.
fn pattern() -> Vec<f32> {
    (0..ROWS * COLS).map(|i| i as f32).collect()
}

/// A tensor of the bundle: its tid, its format and its role.
#[derive(Clone, Copy)]
struct Tensor {
    tid: u32,
    df: Df,
    role: SegRole,
}

/// The bundle's layout: every tensor `[ROWS, COLS]` at its format's bytes, one after another.
fn layout(tensors: &[Tensor]) -> BundleLayout {
    layout_of(tensors, ROWS * COLS)
}

/// [`layout`] at `elems` elements a tensor.
fn layout_of(tensors: &[Tensor], elems: u32) -> BundleLayout {
    let seg = SegRole::Activation.segment();
    let mut l = BundleLayout::default();
    let mut off = 0u64;
    for t in tensors {
        let size = u64::from(elems) * u64::from(t.df.word_length());
        l.ids
            .borrow_mut()
            .insert(act_name(t.tid), PlaceId::Act(t.tid));
        l.placements.insert(
            t.tid,
            TensorPlacement {
                tid: t.tid,
                role: t.role,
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

/// One convert `op_func` from `src` to `dst`, at the pattern's extents.
fn convert(
    op_func: &str,
    src: &Tensor,
    dst: &Tensor,
    sym: &mut i64,
    l: &BundleLayout,
) -> Result<EmittedOp<W1>> {
    convert_at(op_func, src, dst, [ROWS, COLS], sym, l)
}

/// [`convert`] at `[rows, cols]`.
fn convert_at(
    op_func: &str,
    src: &Tensor,
    dst: &Tensor,
    [rows, cols]: [u32; 2],
    sym: &mut i64,
    l: &BundleLayout,
) -> Result<EmittedOp<W1>> {
    ktir_superdsc::emit::assemble_convert::<W1>(
        &format!("{op_func}_t{}", dst.tid),
        op_func,
        Extent::lit(rows),
        Extent::lit(cols),
        &ktir_superdsc::emit::rb_df(&act_name(src.tid), rows, cols, src.df),
        &ktir_superdsc::emit::rb_df(&act_name(dst.tid), rows, cols, dst.df),
        sym,
        Some(l),
    )
    .map_err(|e| anyhow!("{op_func}: {e}"))
}

/// The float8 widen's pattern: one stick, lane `i` holding a code no other lane holds — every
/// positive NORMAL e4m3 code below the NaN `0x7f`, then the least negative normals — each exact in
/// f16. Normal codes only: the card's widen reads an exponent-zero code as a normal (`0x01` lands
/// `1.125 · 2^-7`, not e4m3's `2^-9`), so a subnormal code names no lane by its e4m3 value.
const FP8_LANES: u32 = 128;

fn fp8_code(lane: u32) -> u8 {
    match lane {
        0..119 => 0x08 + lane as u8,
        _ => 0x88 + (lane - 119) as u8,
    }
}

/// The lane each f16 position of the widen's output holds: the SEN169 bytes decoded, each value
/// the e4m3 code of exactly one lane.
fn fp8_lanes_held(bytes: &[u8]) -> Result<Vec<u32>> {
    let n = FP8_LANES as usize;
    let mut ieee = vec![0u8; 2 * n];
    scratchy_target_spyre::sen_convert::sen_to_ieee_bytes(&bytes[..2 * n], &mut ieee);
    let value = |code: u8| ktir_core::codec::e4m3_to_f32(code).to_bits();
    let held = ieee
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| {
            let v = half::f16::from_le_bytes(*b).to_f32().to_bits();
            (0..FP8_LANES)
                .find(|&lane| value(fp8_code(lane)) == v)
                .ok_or_else(|| anyhow!("{v:#x} is no lane's code: {ieee:?}"))
        })
        .collect::<Result<Vec<u32>>>()?;
    let mut seen = held.clone();
    seen.sort_unstable();
    if seen != (0..FP8_LANES).collect::<Vec<_>>() {
        bail!("the widen's output is not a permutation of the pattern: {held:?}");
    }
    Ok(held)
}

/// The input lane the octile law puts at output position `p`: octile `o` of the two f16 sticks
/// holds the input's octile `rol1(o)` on the 4-bit octile index.
fn octile(p: u32) -> u32 {
    let o = p / 8;
    8 * (((o << 1) | (o >> 3)) & 0xF) + p % 8
}

fn fp8_verdict(held: &[u32]) -> &'static str {
    println!("fp8_widen: buffer → logical lane {held:?}");
    let at = |law: fn(u32) -> u32| held.iter().enumerate().all(|(p, &l)| law(p as u32) == l);
    match (at(|p| p), at(octile)) {
        (true, _) => "standard",
        (false, true) => "the octile rol1",
        (false, false) => "ANOTHER permutation",
    }
}

fn bake(dir: &Path, ops: &[EmittedOp<W1>], l: &BundleLayout) -> Result<()> {
    let _ = std::fs::remove_dir_all(dir);
    triton_ktir_superdsc::launch_map::write_placements(dir, l)
        .map_err(|e| anyhow!("{}: {e}", dir.display()))?;
    triton_ktir_superdsc::bake::compile(dir, ops).map_err(|e| anyhow!("{}: {e}", dir.display()))
}

/// Bake `ops`, run them over `input` staged at `src`, and read `dst` back.
fn run_bundle(
    dir: &Path,
    ops: &[EmittedOp<W1>],
    l: &BundleLayout,
    src: &Tensor,
    input: &[u8],
    dst: &Tensor,
) -> Result<Vec<u8>> {
    bake(dir, ops, l)?;
    let x = dir.join("input.bin");
    std::fs::write(&x, input).with_context(|| format!("write {}", x.display()))?;
    let out = dir.join("output.bin");
    // An fp16 input is an IEEE magnitude `bundle_run` re-encodes and sticks; any other is raw
    // device bytes, already in the stick-major frame (`raw:t<id>`, the marker beside its binding).
    let staged = match src.df {
        Df::Fp16 => vec![
            format!("t{}={}", src.tid, x.display()),
            format!("stick:t{}={ROWS}", src.tid),
        ],
        _ => vec![
            format!("t{}={}", src.tid, x.display()),
            format!("raw:t{}", src.tid),
        ],
    };
    scratchy_target_spyre_card::bundle_run::run(
        dir,
        &staged,
        &[format!("raw:t{}={}", dst.tid, out.display())],
    )
    .with_context(|| format!("bundle_run {}", dir.display()))?;
    std::fs::read(&out).with_context(|| format!("read {}", out.display()))
}

/// The logical lane each buffer position holds, read out of `bytes` as `df` values.
fn lanes_held(bytes: &[u8], df: Df) -> Result<Vec<u32>> {
    let n = (ROWS * COLS) as usize;
    let vals: Vec<f64> = match df {
        Df::Fp32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(n)
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        Df::SenUint32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(n)
            .map(|b| f64::from(u32::from_le_bytes(*b)))
            .collect(),
        other => bail!("no reading of {other:?}"),
    };
    let held: Vec<u32> = vals.iter().map(|v| *v as u32).collect();
    let mut seen = held.clone();
    seen.sort_unstable();
    if seen != (0..n as u32).collect::<Vec<_>>() || vals.iter().any(|v| v.fract() != 0.0) {
        bail!("the output is not a permutation of the pattern: {held:?}");
    }
    Ok(held)
}

/// The logical lane a STANDARD `[ROWS, COLS]` fp32 buffer holds at `position`: stick-major, a
/// 32-element stick column `s` holding every row's columns `[32·s, 32·s + 32)`, row after row.
fn standard(position: u32) -> u32 {
    let (stick, within) = (position / (32 * ROWS), position % (32 * ROWS));
    let (row, lane) = (within / 32, within % 32);
    row * COLS + stick * 32 + lane
}

/// The widen's measured stagger over [`standard`]'s frame: a row's logical 4-lane group `g` sits
/// at the row's group position `ror(g)` (`ktir_core::ddl_binds::ElementArrangement::Dl16ToFp32`).
fn stagger(position: u32) -> u32 {
    let held = standard(position);
    let (row, col) = (held / COLS, held % COLS);
    let (g_at, r) = (col / 4, col % 4);
    // The position's group is ror(g), so g is its left rotation.
    let g = ((g_at << 1) | (g_at >> 3)) & 0xF;
    row * COLS + 4 * g + r
}

fn verdict(name: &str, held: &[u32]) -> &'static str {
    let identity = held
        .iter()
        .enumerate()
        .all(|(p, &l)| standard(p as u32) == l);
    let staggered = held
        .iter()
        .enumerate()
        .all(|(p, &l)| stagger(p as u32) == l);
    println!("{name}: buffer → logical lane {held:?}");
    match (identity, staggered) {
        (true, _) => "standard",
        (false, true) => "the widen's stagger",
        (false, false) => "ANOTHER permutation",
    }
}

fn main() -> Result<()> {
    let root: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("usage: convert_lanes_probe <work-dir>"))?;
    let fp16 = |tid| Tensor {
        tid,
        df: Df::Fp16,
        role: SegRole::Activation,
    };
    let f16_pattern: Vec<u8> = pattern()
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect();
    // The fp32 pattern as raw device bytes: each buffer position holds its standard logical lane.
    let f32_pattern: Vec<u8> = (0..ROWS * COLS)
        .flat_map(|p| (standard(p) as f32).to_le_bytes())
        .collect();

    // ── widen ──
    let (src, dst) = (
        fp16(0),
        Tensor {
            tid: 1,
            df: Df::Fp32,
            role: SegRole::Logits,
        },
    );
    let l = layout(&[src, dst]);
    let mut sym = 0i64;
    let ops = vec![convert("dl16tofp32", &src, &dst, &mut sym, &l)?];
    let widen = lanes_held(
        &run_bundle(&root.join("widen"), &ops, &l, &src, &f16_pattern, &dst)?,
        dst.df,
    )?;
    let w = verdict("widen", &widen);

    // ── widen_int ──
    let (src, mid, dst) = (
        fp16(0),
        Tensor {
            tid: 1,
            df: Df::Fp32,
            role: SegRole::Activation,
        },
        Tensor {
            tid: 2,
            df: Df::SenUint32,
            role: SegRole::Logits,
        },
    );
    let l = layout(&[src, mid, dst]);
    let mut sym = 0i64;
    let ops = vec![
        convert("dl16tofp32", &src, &mid, &mut sym, &l)?,
        convert("fp32toint32", &mid, &dst, &mut sym, &l)?,
    ];
    let widen_int = lanes_held(
        &run_bundle(&root.join("widen_int"), &ops, &l, &src, &f16_pattern, &dst)?,
        dst.df,
    )?;
    let wi = verdict("widen_int", &widen_int);

    // ── int ──
    let (src, dst) = (
        Tensor {
            tid: 0,
            df: Df::Fp32,
            role: SegRole::Activation,
        },
        Tensor {
            tid: 1,
            df: Df::SenUint32,
            role: SegRole::Logits,
        },
    );
    let l = layout(&[src, dst]);
    let mut sym = 0i64;
    let ops = vec![convert("fp32toint32", &src, &dst, &mut sym, &l)?];
    let int = lanes_held(
        &run_bundle(&root.join("int"), &ops, &l, &src, &f32_pattern, &dst)?,
        dst.df,
    )?;
    let i = verdict("int", &int);

    // ── fp8_widen ──
    let (src, dst) = (
        Tensor {
            tid: 0,
            df: Df::Fp8,
            role: SegRole::Activation,
        },
        Tensor {
            tid: 1,
            df: Df::Fp16,
            role: SegRole::Logits,
        },
    );
    let l = layout_of(&[src, dst], FP8_LANES);
    let mut sym = 0i64;
    let ops = vec![convert_at(
        "fp8todl16",
        &src,
        &dst,
        [1, FP8_LANES],
        &mut sym,
        &l,
    )?];
    let codes: Vec<u8> = (0..FP8_LANES).map(fp8_code).collect();
    let fp8 = fp8_lanes_held(&run_bundle(
        &root.join("fp8_widen"),
        &ops,
        &l,
        &src,
        &codes,
        &dst,
    )?)?;
    let f = fp8_verdict(&fp8);

    println!("convert_lanes_probe: widen {w}; widen_int {wi}; int {i}; fp8_widen {f}");
    Ok(())
}
