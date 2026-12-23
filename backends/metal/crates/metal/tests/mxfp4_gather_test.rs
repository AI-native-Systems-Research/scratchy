// SPDX-License-Identifier: Apache-2.0
//! The MXFP4 expert kernels (`scratchy_target_metal::tape::codes::CodesFormat::Mxfp4`: E2M1 codes two a byte, the
//! even input in the low nibble, one E8M0 exponent byte a group of 32 inputs, no bias) compute
//! each chosen expert's rows as MLX dequantizes them — `2^(e - 127) · e2m1(q)` (`fp_quantized.h`)
//! — in the decode gather matvec (both its whole-block and its tail bodies) and the grouped
//! prefill GEMM (the simdgroup tile and, on a NAX chip, the matrix unit's).

use half::bf16;
use objc2_metal::{MTLBuffer as _, MTLSize};
use scratchy_target_metal::aot::baked_build;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::mtl4_dispatch::{
    Buffer, Device, Mtl4DispatchBatch, ThreadgroupGrid, shared_slice,
};
use scratchy_target_metal::specialized_pipeline_cache::{
    ConstantValue, PipelineKey, SpecializedPipelineCache,
};
use scratchy_target_metal::tape::ids::{KDimI32, NDimI32, TopK};
use scratchy_target_metal::tape::kernel_constants::{
    CodesLayout, GatherRows, PackedGatherQmvConstants, PackedQmvConstants,
};

const GROUP: usize = 32;

/// MLX's E2M1 values (`fp4.h`), by code: bit 3 the sign.
fn e2m1(code: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = MAG[usize::from(code & 7)];
    if code & 8 != 0 { -m } else { m }
}

/// MLX's E8M0 scale (`fp8.h`): `2^(e - 127)`, `e == 0` reading 2^-127.
fn e8m0(e: u8) -> f32 {
    f32::from_bits(if e == 0 {
        0x40_0000
    } else {
        u32::from(e) << 23
    })
}

/// An expert bank stored MXFP4: `experts` matrices of `n` rows by `k` inputs.
struct Bank {
    n: usize,
    k: usize,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

impl Bank {
    /// Every code (both signs, both zeros) and exponents around the ones gpt-oss's experts carry,
    /// the denormal `e == 0` among them.
    fn new(experts: usize, n: usize, k: usize) -> Self {
        let code = |i: usize| ((i * 7 + i / 5) % 16) as u8;
        let codes = (0..experts * n * k / 2)
            .map(|i| code(2 * i) | code(2 * i + 1) << 4)
            .collect();
        let scales = (0..experts * n * k / GROUP)
            .map(|g| {
                if g % 97 == 13 {
                    0
                } else {
                    118 + (g * 5 % 8) as u8
                }
            })
            .collect();
        Self {
            n,
            k,
            codes,
            scales,
        }
    }

    fn weight(&self, e: usize, r: usize, kk: usize) -> f32 {
        let i = (e * self.n + r) * self.k + kk;
        let byte = self.codes[i / 2];
        let q = if i.is_multiple_of(2) {
            byte & 0xf
        } else {
            byte >> 4
        };
        e8m0(self.scales[i / GROUP]) * e2m1(q)
    }

    /// Row `r` of expert `e` dotted with `x`, in f32.
    fn dot(&self, e: usize, r: usize, x: &[f32]) -> f32 {
        (0..self.k).map(|kk| self.weight(e, r, kk) * x[kk]).sum()
    }
}

fn activations(rows: usize, k: usize) -> Vec<f32> {
    (0..rows * k)
        .map(|i| bf16::from_f32(((i * 31 + i / k * 17) % 23) as f32 * 0.05 - 0.5).to_f32())
        .collect()
}

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&f| bf16::from_f32(f).to_bits()).collect()
}

fn read_bf16(y: &Buffer, n: usize) -> Vec<f32> {
    let bits = unsafe { std::slice::from_raw_parts(y.contents().as_ptr() as *const u16, n) };
    bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 0.01 * w.abs().max(1.0),
            "{what}: element {i}: got {g}, want {w}"
        );
    }
}

/// One dispatch of `symbol` over `bindings`, waited on.
fn run(
    device: &Device,
    (library, symbol, constants): (&'static str, String, Vec<ConstantValue>),
    bindings: &[(&Buffer, usize)],
    grid: (usize, usize, usize),
    threads: (usize, usize, usize),
) {
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("pipeline cache");
    let symbol: &'static str = Box::leak(symbol.into_boxed_str());
    let pso = baked_build(&cache, &PipelineKey::new(library, symbol, constants)).expect(symbol);
    let mut batch = Mtl4DispatchBatch::begin(device).expect("mtl4");
    let size = |(width, height, depth)| MTLSize {
        width,
        height,
        depth,
    };
    let grid = ThreadgroupGrid {
        threadgroups: size(grid),
        threads_per_threadgroup: size(threads),
    };
    batch.encode(&pso, bindings, &[], &[], &[], grid);
    batch.commit(true);
}

/// Decode: each token's `top_k` chosen experts, the gather matvec — its fast body (whole
/// 512-input blocks, then whole lane chunks) at K = 2880 (gpt-oss's hidden) and its generic one
/// (a 4-row output tail block over a 1-of-8-row matrix) at 36 rows.
#[test]
fn the_gather_matvec_dequantizes_as_mlx() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let (experts, tokens, top_k) = (4usize, 2usize, 2usize);
    for (n, k) in [(64usize, 2880usize), (36, 256)] {
        let fast = scratchy_target_metal::tape::quantized::qmv_fast_covers(n as u32, k as u32);
        let bank = Bank::new(experts, n, k);
        let x = activations(tokens, k);
        let picks: Vec<u32> = vec![3, 0, 1, 3];
        let constants = PackedGatherQmvConstants {
            qmv: PackedQmvConstants {
                k: KDimI32::new(k as i32),
                n: NDimI32::new(n as i32),
                codes: CodesLayout::AsWritten,
            },
            rows: GatherRows::Tokens(TopK::new(top_k as u32)),
        };
        let stem = if fast {
            "gather_qmv_fast"
        } else {
            "gather_qmv"
        };
        let symbol = format!("mxfp4_{stem}_bf16_s_bf16_gs_{GROUP}_b_4");
        let (w, s) = (
            shared_slice(&device, &bank.codes),
            shared_slice(&device, &bank.scales),
        );
        let xb = shared_slice(&device, &bf16_bits(&x));
        let ix = shared_slice(&device, &picks);
        let y = shared_slice(&device, &vec![0x7fc0u16; tokens * top_k * n]);
        run(
            &device,
            ("quantized_qmv", symbol.clone(), constants.into()),
            &[(&w, 0), (&s, 1), (&xb, 3), (&ix, 4), (&y, 5)],
            (1, n.div_ceil(8), tokens * top_k),
            (32, 2, 1),
        );
        let want: Vec<f32> = (0..tokens * top_k)
            .flat_map(|p| {
                let (e, row) = (picks[p] as usize, &x[p / top_k * k..][..k]);
                (0..n).map(move |r| (e, r, row))
            })
            .map(|(e, r, row)| bank.dot(e, r, row))
            .collect();
        assert_close(&symbol, &read_bf16(&y, tokens * top_k * n), &want);
    }
}

/// Prefill: a grouped bake's expert GEMM over rows sorted by expert, each expert's run padded to
/// the tile — the simdgroup tile's (32 rows) and, on a NAX chip, the matrix unit's (64) under the
/// producer schedule.
#[test]
fn the_grouped_gemm_dequantizes_as_mlx() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let nax = scratchy_target_metal::tape::targets::is_nax_capable(di.profile.generation);
    let (experts, n, k) = (3usize, 128usize, 2880usize);
    let bank = Bank::new(experts, n, k);
    let w = shared_slice(&device, &bank.codes);
    let s = shared_slice(&device, &bank.scales);
    let kernels = [
        (
            "quantized_qmm",
            "mxfp4_gather_qmm_t",
            32usize,
            (32usize, 2usize, 2usize),
        ),
        (
            "quantized_qmm_nax",
            "mxfp4_gather_qmm_t_nax_producer",
            64,
            (32, 5, 1),
        ),
    ];
    for (library, stem, tile, threads) in kernels.into_iter().filter(|k| nax || k.2 == 32) {
        // Expert 2's run, then expert 0's — each a tile and a part, padded — then a sentinel tile.
        let counts = [(2usize, tile + 5), (0, 3)];
        let runs: Vec<usize> = counts.iter().map(|c| c.1.div_ceil(tile) * tile).collect();
        let m = runs.iter().sum::<usize>() + tile;
        let mut indices = vec![experts as u32; m];
        let mut live = Vec::new();
        let mut at = 0;
        for (&(e, c), &run) in counts.iter().zip(&runs) {
            indices[at..at + c].fill(e as u32);
            live.extend(at..at + c);
            at += run;
        }
        let x = activations(m, k);
        let xb = shared_slice(&device, &bf16_bits(&x));
        let ix = shared_slice(&device, &indices);
        let y = shared_slice(&device, &vec![0x7fc0u16; m * n]);
        let symbol = format!("{stem}_bf16_s_e8m0_gs_{GROUP}_b_4_alN_true_batch_0");
        let constants = vec![
            ConstantValue::int(0, k as i32),
            ConstantValue::int(1, n as i32),
            ConstantValue::int(2, m as i32),
            ConstantValue::int(4, experts as i32),
        ];
        run(
            &device,
            (library, symbol.clone(), constants),
            &[(&w, 0), (&s, 1), (&xb, 3), (&y, 4), (&ix, 5)],
            (n / tile, m / tile, 1),
            threads,
        );
        let got = read_bf16(&y, m * n);
        let (got, want): (Vec<f32>, Vec<f32>) = live
            .iter()
            .flat_map(|&r| (0..n).map(move |c| (r, c)))
            .map(|(r, c)| {
                let row = &x[r * k..][..k];
                (got[r * n + c], bank.dot(indices[r] as usize, c, row))
            })
            .unzip();
        assert_close(&symbol, &got, &want);
    }
}
