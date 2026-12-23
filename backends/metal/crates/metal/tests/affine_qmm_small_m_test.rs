// SPDX-License-Identifier: Apache-2.0
//! The NAX MLX-affine 4-bit GEMMs that feed the matrix unit the offset-8
//! codes directly — `affine_qmm_small_m_*` (decode batches) and the
//! `affine_w4a8_quant_*` + `affine_qmm_w4a8_*` pair (int8 activations), and
//! its MoE grouped twin — against a host f32 reference of `y = x · (s·q + b)ᵀ`, launched as the
//! tape launches them (M baked at the bucket, the grid scaled to the live
//! rows), for every activation / scale dtype and group size the lowering
//! routes to them.
//!
//! GPU tests (NAX hardware only; skipped elsewhere) — run with
//! `--test-threads=1` (standing rule).

use half::{bf16, f16};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions, MTLSize};
use scratchy_target_metal::aot::baked_build;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::mtl4_dispatch::{Mtl4DispatchBatch, ThreadgroupGrid};
use scratchy_target_metal::quantized::{
    DequantDtype, MXFP4_SPLITK_COLS, SMALL_M_TILE_COLS, ScaleDtype, SmallMTile, W4A8_GROUPED_TILE,
    W4A8_SPLIT_K_COLS, W4A8_TILE_ROWS, W4a8Act, W4a8Gemm, W4a8Rows, W4a8SplitK, W4a8Tile,
    mxfp4_gather_qmm_w4a8_splitk_static_name, qmm_w4a8_static_name, qmm_w8a8_splitk_static_name,
    small_m_kernel_static_name, w4a8_act_quant_static_name, w4a8_quant_static_name,
    w4a8_scratch_bytes,
};
use scratchy_target_metal::specialized_pipeline_cache::{
    ConstantValue, PipelineKey, SpecializedPipelineCache,
};
use scratchy_target_metal::tape::codes::CodesFormat;
use scratchy_target_metal::tape::targets::is_nax_capable;

type Device = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLDevice>>;
type Buffer = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLBuffer>>;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Dtype {
    F16,
    Bf16,
}

impl Dtype {
    fn bits(self, x: f32) -> u16 {
        match self {
            Dtype::F16 => f16::from_f32(x).to_bits(),
            Dtype::Bf16 => bf16::from_f32(x).to_bits(),
        }
    }
    fn value(self, b: u16) -> f32 {
        match self {
            Dtype::F16 => f16::from_bits(b).to_f32(),
            Dtype::Bf16 => bf16::from_bits(b).to_f32(),
        }
    }
    fn act(self) -> DequantDtype {
        match self {
            Dtype::F16 => DequantDtype::F16,
            Dtype::Bf16 => DequantDtype::Bf16,
        }
    }
    fn scale(self) -> ScaleDtype {
        match self {
            Dtype::F16 => ScaleDtype::F16,
            Dtype::Bf16 => ScaleDtype::Bf16,
        }
    }
    fn eps(self) -> f32 {
        match self {
            Dtype::F16 => 1.0 / 1024.0,
            Dtype::Bf16 => 1.0 / 128.0,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn shared<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data);
    let buf = device
        .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u8,
            buf.contents().as_ptr() as *mut u8,
            bytes,
        );
    }
    buf
}

/// One GEMM: `y[m, n] = Σ_k x[m, k] · (s[n, g]·q[n, k] + b[n, g])` over the
/// first `m` rows of a `bucket_m`-row activation.
struct Gemm {
    act: Dtype,
    scale: Dtype,
    group_size: usize,
    m: usize,
    bucket_m: usize,
    n: usize,
    k: usize,
    kernel: Kernel,
}

#[derive(Clone, Copy)]
enum Kernel {
    SmallM(SmallMTile),
    W4a8(W4a8Gemm),
    /// The 8-bit W8A8 GEMM split over K: 8-bit codes against the W4A8 pre-pass's int8 rows.
    W8a8(W4a8SplitK),
}

/// The activation the W4A8 pre-pass hands the GEMM: each (row, 64-chunk)
/// rounded to int8 at its own scale `amax / 127`, as the kernel computes it.
fn int8_chunks(x: &[f32]) -> Vec<f32> {
    x.chunks(64)
        .flat_map(|c| {
            let amax = c.iter().fold(0f32, |a, v| a.max(v.abs()));
            let (inv, a) = if amax > 0.0 {
                (127.0 / amax, amax / 127.0)
            } else {
                (0.0, 0.0)
            };
            c.iter().map(move |v| (v * inv).round_ties_even() * a)
        })
        .collect()
}

/// The GEMM's output rows, checked against the host reference.
/// The W4A8 pre-pass of `g`'s rows into a fresh scratch, a barrier after it. A bucket short of the
/// GEMM's row tile (the 8-row bucket's 16-row tile) runs its pre-pass at the tile's rows, as the
/// tape bakes it: the scratch's layout is the tile's. The scratch starts as garbage, so rows past
/// the step's are whatever it held.
fn w4a8_prepass(
    device: &Device,
    cache: &SpecializedPipelineCache,
    g: &Gemm,
    x_buf: &Buffer,
    tile_rows: u32,
    batch: &mut Mtl4DispatchBatch,
) -> Buffer {
    let k = g.k;
    let scratch_rows = (g.bucket_m as u32).max(tile_rows);
    let scratch = shared(
        device,
        &vec![0xa5u8; w4a8_scratch_bytes(scratch_rows, k as u32) as usize],
    );
    let quant_consts = vec![
        ConstantValue::int(0, k as i32),
        ConstantValue::int(1, g.n as i32),
        ConstantValue::int(2, scratch_rows as i32),
    ];
    let quant = baked_build(
        cache,
        &PipelineKey::new(
            "quantized_qmm_nax",
            w4a8_quant_static_name(W4a8Rows::Dense, g.act.act()),
            quant_consts,
        ),
    )
    .expect("pipeline");
    batch.encode(
        &quant,
        &[(x_buf, 0), (&scratch, 1)],
        &[],
        &[],
        &[],
        ThreadgroupGrid {
            threadgroups: MTLSize {
                width: (k / 64).div_ceil(16),
                height: g.m,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        },
    );
    batch.barrier();
    scratch
}

fn run(device: &Device, cache: &SpecializedPipelineCache, g: &Gemm) -> Vec<f32> {
    let (m, n, k, gs) = (g.m, g.n, g.k, g.group_size);
    let mut rng = Rng(0x5eed ^ (m * 7919 + n * 31 + k) as u64);
    // MLX affine 4-bit: 8 codes per u32, the low nibble first, stored offset-8 (q XOR 8, the
    // signed q - 8) as the matrix unit reads them. 8-bit: a code a byte, as written.
    let eight = matches!(g.kernel, Kernel::W8a8(_));
    let code_mask = if eight { 0xff } else { 0xf };
    let codes: Vec<u8> = (0..n * k).map(|_| (rng.next() & code_mask) as u8).collect();
    let packed: Vec<u32> = match eight {
        true => codes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        false => codes
            .chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |w, (i, &q)| w | ((q ^ 8) as u32) << (4 * i))
            })
            .collect(),
    };
    let groups = n * k / gs;
    let scales: Vec<f32> = (0..groups).map(|_| 0.01 + 0.04 * rng.unit()).collect();
    let biases: Vec<f32> = (0..groups).map(|_| rng.unit() - 0.5).collect();
    let x: Vec<f32> = (0..g.bucket_m * k)
        .map(|_| 2.0 * rng.unit() - 1.0)
        .collect();
    let round = |d: Dtype, v: &[f32]| -> Vec<u16> { v.iter().map(|&e| d.bits(e)).collect() };
    let (scales_h, biases_h, x_h) = (
        round(g.scale, &scales),
        round(g.scale, &biases),
        round(g.act, &x),
    );

    let x_used: Vec<f32> = x_h.iter().map(|&b| g.act.value(b)).collect();
    let x_used = match g.kernel {
        Kernel::SmallM(_) => x_used,
        Kernel::W4a8(_) | Kernel::W8a8(_) => int8_chunks(&x_used),
    };
    let kg = k / gs;
    let mut want = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0f64;
            for kk in 0..k {
                let grp = c * kg + kk / gs;
                let w = g.scale.value(scales_h[grp]) * codes[c * k + kk] as f32
                    + g.scale.value(biases_h[grp]);
                acc += (x_used[r * k + kk] * w) as f64;
            }
            want[r * n + c] = acc as f32;
        }
    }

    let consts = vec![
        ConstantValue::int(0, k as i32),
        ConstantValue::int(1, n as i32),
        ConstantValue::int(2, g.bucket_m as i32),
    ];
    let pipeline = |name: &'static str| {
        baked_build(
            cache,
            &PipelineKey::new("quantized_qmm_nax", name, consts.clone()),
        )
        .expect("pipeline")
    };
    let size = |width: usize, height: usize| MTLSize {
        width,
        height,
        depth: 1,
    };
    let (w_buf, s_buf, b_buf, x_buf) = (
        shared(device, &packed),
        shared(device, &scales_h),
        shared(device, &biases_h),
        shared(device, &x_h),
    );
    // The bucket's rows, then sentinel rows out to a 16-row tile: a kernel stores none of them.
    const SENTINEL: u16 = 0x7fc1;
    let y_rows = g.bucket_m.max(16);
    let y_buf = shared(
        device,
        &(0..y_rows * n)
            .map(|i| if i < g.bucket_m * n { 0 } else { SENTINEL })
            .collect::<Vec<u16>>(),
    );
    let mut batch = Mtl4DispatchBatch::begin(device).expect("mtl4");
    let name = match g.kernel {
        Kernel::SmallM(tile) => {
            let name = small_m_kernel_static_name(g.act.act(), g.scale.scale(), gs as u32, tile);
            batch.encode(
                &pipeline(name),
                &[
                    (&w_buf, 0),
                    (&s_buf, 1),
                    (&b_buf, 2),
                    (&x_buf, 3),
                    (&y_buf, 4),
                ],
                &[],
                &[],
                &[],
                ThreadgroupGrid {
                    threadgroups: size(
                        n / SMALL_M_TILE_COLS as usize,
                        m.div_ceil(tile.rows() as usize),
                    ),
                    threads_per_threadgroup: size(
                        32 * scratchy_target_metal::quantized::SMALL_M_SIMDGROUPS as usize,
                        1,
                    ),
                },
            );
            name
        }
        Kernel::W4a8(kernel) => {
            let scratch = w4a8_prepass(device, cache, g, &x_buf, kernel.rows(), &mut batch);
            let name = kernel.static_name(g.act.act(), g.scale.scale(), gs as u32);
            batch.encode(
                &pipeline(name),
                &[
                    (&w_buf, 0),
                    (&s_buf, 1),
                    (&b_buf, 2),
                    (&scratch, 3),
                    (&y_buf, 4),
                ],
                &[],
                &[],
                &[],
                ThreadgroupGrid {
                    threadgroups: size(
                        n / kernel.cols() as usize,
                        m.div_ceil(kernel.rows() as usize),
                    ),
                    threads_per_threadgroup: size(32 * kernel.simdgroups() as usize, 1),
                },
            );
            name
        }
        Kernel::W8a8(split) => {
            let scratch = w4a8_prepass(device, cache, g, &x_buf, W4A8_TILE_ROWS, &mut batch);
            let name = qmm_w8a8_splitk_static_name(g.act.act(), g.scale.scale(), gs as u32, split);
            batch.encode(
                &pipeline(name),
                &[
                    (&w_buf, 0),
                    (&s_buf, 1),
                    (&b_buf, 2),
                    (&scratch, 3),
                    (&y_buf, 4),
                ],
                &[],
                &[],
                &[],
                ThreadgroupGrid {
                    threadgroups: size(n / W4A8_SPLIT_K_COLS as usize, m / W4A8_TILE_ROWS as usize),
                    threads_per_threadgroup: size(32 * split.ways() as usize, 1),
                },
            );
            name
        }
    };
    batch.commit(true);
    let all =
        unsafe { std::slice::from_raw_parts(y_buf.contents().as_ptr() as *const u16, y_rows * n) };
    assert!(
        all[g.bucket_m * n..].iter().all(|&b| b == SENTINEL),
        "{name} m={m} n={n} k={k}: stored past the bucket's {} rows",
        g.bucket_m
    );
    let got: Vec<f32> = all[..m * n].iter().map(|&b| g.act.value(b)).collect();

    // f32 accumulation over K products of magnitude ≲ 1, then one rounding
    // to the activation dtype.
    let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    let (worst, at) = got
        .iter()
        .zip(&want)
        .enumerate()
        .map(|(i, (a, b))| ((a - b).abs(), i))
        .fold((0f32, 0), |w, e| if e.0 > w.0 { e } else { w });
    let tol = peak * g.act.eps() + 1e-3 * peak;
    assert!(
        worst <= tol,
        "{name} m={m} n={n} k={k}: |err| {worst} at {at} (got {}, want {}) > {tol}",
        got[at],
        want[at]
    );
    got
}

fn with_nax(body: impl FnOnce(&Device, &SpecializedPipelineCache)) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    if !is_nax_capable(di.profile.generation) {
        eprintln!("skipping: no NAX matrix unit");
        return;
    }
    let cache = SpecializedPipelineCache::new(di.device.clone(), &[]).expect("shaders");
    body(&di.device, &cache);
}

/// The 8-row tile in the 8-token bucket, for every dtype pairing and group
/// size, at the batch sizes it serves.
#[test]
fn small_m_eight_row_tile_across_dtypes_and_group_sizes() {
    with_nax(|device, cache| {
        for (act, scale) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F16, Dtype::Bf16),
        ] {
            for group_size in [32, 64, 128] {
                for m in [4, 8] {
                    run(
                        device,
                        cache,
                        &Gemm {
                            act,
                            scale,
                            group_size,
                            m,
                            bucket_m: 8,
                            n: 256,
                            k: 1024,
                            kernel: Kernel::SmallM(SmallMTile::Rows8),
                        },
                    );
                }
            }
        }
    });
}

/// The 16-row tile in the 64-token bucket: a partial tile and a full one
/// (the routed range), and two tiles. K = 896 (Qwen2.5-0.5B's hidden size)
/// is 14 groups of 64, which the tile's simdgroups split unevenly.
#[test]
fn small_m_sixteen_row_tile() {
    with_nax(|device, cache| {
        for (m, k) in [(9, 3072), (13, 3072), (16, 3072), (32, 3072), (13, 896)] {
            run(
                device,
                cache,
                &Gemm {
                    act: Dtype::Bf16,
                    scale: Dtype::Bf16,
                    group_size: 64,
                    m,
                    bucket_m: 64,
                    n: 512,
                    k,
                    kernel: Kernel::SmallM(SmallMTile::Rows16),
                },
            );
        }
    });
}

/// W4A8 in the 64-token bucket, for every dtype pairing, both group sizes
/// and both tiles: a partial row tile, a full bucket, and a live batch
/// short of the bucket.
#[test]
fn w4a8_across_dtypes_group_sizes_and_tiles() {
    with_nax(|device, cache| {
        for (act, scale) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F16, Dtype::Bf16),
        ] {
            for group_size in [64, 128] {
                for (n, tile) in [(384, W4a8Tile::Cols128), (192, W4a8Tile::Cols64)] {
                    for m in [13, 45, 64] {
                        run(
                            device,
                            cache,
                            &Gemm {
                                act,
                                scale,
                                group_size,
                                m,
                                bucket_m: 64,
                                n,
                                k: 1024,
                                kernel: Kernel::W4a8(W4a8Gemm::Tiled(tile)),
                            },
                        );
                    }
                }
            }
        }
    });
}

/// The split-K W4A8 GEMM (`affine_qmm_w4a8_splitk_*`) at every split, both group sizes and every
/// dtype pairing, against the host reference and against the tiled GEMM over the same inputs: a
/// partial row tile, a full bucket, and K = 1088 (17 chunks, which no split divides). Each output
/// is the tiled GEMM's f32 chunk sum reassociated — each of the `ways` simdgroups sums its own
/// chunks, then the partial tiles pairwise — so the two agree to the f32 sum's rounding (a few
/// f32 ulp of the outputs' peak), which the one rounding to the activation dtype can turn into
/// one ulp of the output (`eps` of it), never more.
#[test]
fn w4a8_split_k_matches_the_tiled_gemm() {
    with_nax(|device, cache| {
        for (act, scale) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F16, Dtype::Bf16),
        ] {
            for group_size in [64, 128] {
                for split in W4a8SplitK::ALL {
                    for (m, k) in [(13, 1024usize), (64, 1024), (45, 1088)] {
                        if !k.is_multiple_of(group_size) {
                            continue;
                        }
                        let gemm = |kernel| Gemm {
                            act,
                            scale,
                            group_size,
                            m,
                            bucket_m: 64,
                            n: 192,
                            k,
                            kernel: Kernel::W4a8(kernel),
                        };
                        let split_k = run(device, cache, &gemm(W4a8Gemm::SplitK(split)));
                        let tiled = run(device, cache, &gemm(W4a8Gemm::Tiled(W4a8Tile::Cols64)));
                        // f32 reassociation: a few ulp of f32 at the outputs' scale.
                        let peak = tiled.iter().fold(0f32, |p, v| p.max(v.abs()));
                        for (i, (a, b)) in split_k.iter().zip(&tiled).enumerate() {
                            assert!(
                                (a - b).abs() <= b.abs().max(a.abs()) * act.eps() + peak * 1e-6,
                                "{split:?} gs {group_size} m {m} k {k} {act:?}/{scale:?} at {i}: \
                                 split {a} tiled {b}"
                            );
                        }
                    }
                }
            }
        }
    });
}

/// The small-M step's 16-row W4A8 GEMM (`W4a8Gemm::SmallM`, `affine_qmm_w4a8_splitk_*_tm_16_*`)
/// at every split, both group sizes and every dtype pairing, at the small-M steps' live rows in
/// the 64-row bucket and K = 1088 that no split divides: against the host reference, and BIT FOR
/// BIT against the 32-row split-K GEMM of the same split over the same pre-pass. An element's sum
/// is the same at either tile (each simdgroup's chunks in order, then the pairwise reduction), so
/// the rows both cover agree exactly.
#[test]
fn w4a8_small_m_tile_is_the_split_k_gemm_bits() {
    with_nax(|device, cache| {
        for (act, scale) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F16, Dtype::Bf16),
        ] {
            for group_size in [64, 128] {
                for split in W4a8SplitK::ALL {
                    for (m, k) in [(4, 1024usize), (9, 1024), (16, 1024), (13, 1088)] {
                        if !k.is_multiple_of(group_size) {
                            continue;
                        }
                        let gemm = |kernel| Gemm {
                            act,
                            scale,
                            group_size,
                            m,
                            bucket_m: 64,
                            n: 192,
                            k,
                            kernel: Kernel::W4a8(kernel),
                        };
                        let small = run(device, cache, &gemm(W4a8Gemm::SmallM(split)));
                        let bucket = run(device, cache, &gemm(W4a8Gemm::SplitK(split)));
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(
                            bits(&small),
                            bits(&bucket),
                            "{split:?} gs {group_size} m {m} k {k} {act:?}/{scale:?}"
                        );
                    }
                }
            }
        }
    });
}

/// The small-M step's 16-row W4A8 GEMM in the 8-row bucket (`W4a8Gemm::SmallM`, `M` = 8 < the
/// tile's 16): its pre-pass baked at the tile's 16 rows, the scratch's rows past the step's left
/// as garbage, the GEMM storing the bucket's rows alone. Every split, both group sizes, every
/// dtype pairing, the small-M steps' 4 to 8 rows and K = 1088 that no split divides: against the
/// host reference, and BIT FOR BIT against the same GEMM in the 64-row bucket over the same
/// rows. A row's sum reads its own int8 row and chunk scales alone, so the rows the tile
/// multiplies past the step's change none of it; the 8 rows past the bucket's it never stores
/// (the output buffer is the bucket's).
#[test]
fn w4a8_small_m_tile_in_the_eight_row_bucket_is_the_tile_bits() {
    with_nax(|device, cache| {
        for (act, scale) in [
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F16),
            (Dtype::F16, Dtype::F16),
            (Dtype::F16, Dtype::Bf16),
        ] {
            for group_size in [64, 128] {
                for split in W4a8SplitK::ALL {
                    for (m, k) in [(4, 1024usize), (7, 1024), (8, 1024), (8, 1088)] {
                        if !k.is_multiple_of(group_size) {
                            continue;
                        }
                        let gemm = |bucket_m| Gemm {
                            act,
                            scale,
                            group_size,
                            m,
                            bucket_m,
                            n: 192,
                            k,
                            kernel: Kernel::W4a8(W4a8Gemm::SmallM(split)),
                        };
                        let eight = run(device, cache, &gemm(8));
                        let wide = run(device, cache, &gemm(64));
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(
                            bits(&eight),
                            bits(&wide),
                            "{split:?} gs {group_size} m {m} k {k} {act:?}/{scale:?}"
                        );
                    }
                }
            }
        }
    });
}

/// The 8-bit W8A8 GEMM split over K (`affine_w4a8_quant_*` + `affine_qmm_w8a8_splitk_*`): 8-bit
/// codes as written against the pre-pass's int8 rows, across dtypes, both groups and every split,
/// at a bucket of one and of two 32-row tiles.
#[test]
fn w8a8_split_k_across_dtypes_group_sizes_and_splits() {
    with_nax(|device, cache| {
        for (act, scale) in [(Dtype::Bf16, Dtype::Bf16), (Dtype::F16, Dtype::Bf16)] {
            for group_size in [64, 128] {
                for split in W4a8SplitK::ALL {
                    for bucket_m in [32, 64] {
                        let gemm = Gemm {
                            act,
                            scale,
                            group_size,
                            m: bucket_m,
                            bucket_m,
                            n: 256,
                            k: 1024,
                            kernel: Kernel::W8a8(split),
                        };
                        run(device, cache, &gemm);
                    }
                }
            }
        }
    });
}

/// The MoE grouped W4A8 pair (`affine_gather_w4a8_quant_*` + `affine_gather_qmm_w4a8_*`) at the
/// grouped tile, over the sort's layout: each expert's run padded to 64 rows, the dead rows
/// sentinel and holding garbage. Runs end inside a tile's first half (a 16-row tile), past it,
/// and in a second tile; one expert has none. Every real row against its expert's reference.
#[test]
fn w4a8_grouped_expert_runs() {
    with_nax(|device, cache| {
        for (act, scale) in [(Dtype::Bf16, Dtype::Bf16), (Dtype::F16, Dtype::Bf16)] {
            for group_size in [64, 128] {
                let affine = (CodesFormat::Affine, group_size);
                run_grouped(device, cache, act, scale, affine, &[5, 16, 17, 40, 0]);
            }
        }
    });
}

/// The MXFP4 grouped W4A8 GEMM (`mxfp4_gather_qmm_w4a8_*`): the same pre-pass and expert runs,
/// the experts' E2M1 codes (every code, both signs) under E8M0 byte scales in groups of 32 — the
/// denormal `e == 0` among them — and no bias, against MLX's dequantization.
#[test]
fn w4a8_grouped_mxfp4_expert_runs() {
    with_nax(|device, cache| {
        for act in [Dtype::Bf16, Dtype::F16] {
            let mxfp4 = (CodesFormat::Mxfp4, 32);
            for split in [W4a8SplitK::Ways4, W4a8SplitK::Ways8] {
                let runs = &[5, 16, 17, 40, 0];
                run_grouped_at(device, cache, act, Dtype::Bf16, mxfp4, runs, Some(split));
            }
        }
    });
}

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

/// The fused act+quant (`affine_gather_w4a8_quant_<act>_<dtype>`) produces the SAME scratch the
/// separated pair produces — the `silu_mul`-family act over the gate/up rows (gpt-oss's with its
/// gate/up LINEAR biases), an ungated expert's relu² the `relu2` kernel, then
/// `affine_gather_w4a8_quant` over the act's output — byte for byte, sentinel rows left untouched
/// by both: the fusion's claim is that it skips the bf16 intermediate's MEMORY, not its rounding,
/// so anything but an identical scratch is a divergence.
#[test]
fn w4a8_act_quant_matches_the_separated_pair() {
    with_nax(|device, cache| {
        for dtype in [Dtype::Bf16, Dtype::F16] {
            // Every act the fused pre-pass serves, plus gpt-oss's bias case.
            for (act, bias) in [
                (W4a8Act::Silu, false),
                (W4a8Act::Gelu, false),
                (W4a8Act::SwigluOai, false),
                (W4a8Act::SwigluOai, true),
                (W4a8Act::Relu2, false),
            ] {
                let (k, experts, run) = (512, 5, 64);
                let m = experts * run;
                let counts = [5, 16, 17, 40, 0];
                let mut rng = Rng(0xa17 ^ dtype as u64 ^ (act as u64) << 8 ^ (bias as u64) << 16);
                let gate: Vec<u16> = (0..m * k)
                    .map(|_| dtype.bits(4.0 * rng.unit() - 2.0))
                    .collect();
                let up: Vec<u16> = (0..m * k)
                    .map(|_| dtype.bits(4.0 * rng.unit() - 2.0))
                    .collect();
                // Each [E, k]: the expert's gate and up biases.
                let mut linear_bias = || -> Vec<u16> {
                    (0..experts * k)
                        .map(|_| dtype.bits(rng.unit() - 0.5))
                        .collect()
                };
                let (gate_bias, up_bias) = (linear_bias(), linear_bias());
                let indices: Vec<u32> = (0..m)
                    .map(|r| match r % run < counts[r / run] {
                        true => (r / run) as u32,
                        false => experts as u32,
                    })
                    .collect();
                let (g_buf, u_buf, i_buf, gb_buf, ub_buf) = (
                    shared(device, &gate),
                    shared(device, &up),
                    shared(device, &indices),
                    shared(device, &gate_bias),
                    shared(device, &up_bias),
                );
                let scratch_bytes = w4a8_scratch_bytes(m as u32, k as u32) as usize;
                let quant_consts = vec![
                    ConstantValue::int(0, k as i32),
                    ConstantValue::int(2, m as i32),
                    ConstantValue::int(4, experts as i32),
                ];
                let size = |width: usize, height: usize| MTLSize {
                    width,
                    height,
                    depth: 1,
                };
                let read = |b: &Buffer, len: usize| unsafe {
                    std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, len).to_vec()
                };
                // The separated pair's elementwise half: the `silu_mul`-family kernel over the
                // gate/up rows (`relu2` over the up rows alone, no sentinel skip), gpt-oss's
                // adding the pair's LINEAR biases first.
                let gated = !matches!(act, W4a8Act::Relu2);
                let (lib, symbol) = match (act, dtype) {
                    (W4a8Act::Silu, Dtype::F16) => ("silu_mul", "silu_mul_f16"),
                    (W4a8Act::Silu, Dtype::Bf16) => ("silu_mul", "silu_mul_bf16"),
                    (W4a8Act::Gelu, Dtype::F16) => ("silu_mul", "gelu_mul_f16"),
                    (W4a8Act::Gelu, Dtype::Bf16) => ("silu_mul", "gelu_mul_bf16"),
                    (W4a8Act::SwigluOai, Dtype::F16) => ("silu_mul", "swiglu_oai_mul_f16"),
                    (W4a8Act::SwigluOai, Dtype::Bf16) => ("silu_mul", "swiglu_oai_mul_bf16"),
                    (W4a8Act::Relu2, Dtype::F16) => ("activation", "relu2_f16"),
                    (W4a8Act::Relu2, Dtype::Bf16) => ("activation", "relu2_bf16"),
                };
                let y_buf = shared(device, if gated { &gate } else { &up });
                let mut elem_bindings: Vec<(&Buffer, usize)> = vec![(&y_buf, 0)];
                let mut elem_consts = vec![ConstantValue::uint(0, (m * k) as u32)];
                if gated {
                    elem_bindings.extend([(&g_buf, 1usize), (&u_buf, 2), (&i_buf, 3)]);
                    elem_consts.extend([
                        ConstantValue::uint(1, k as u32),
                        ConstantValue::uint(2, experts as u32),
                    ]);
                    if bias {
                        elem_bindings.extend([(&gb_buf, 4), (&ub_buf, 5)]);
                        elem_consts.push(ConstantValue::boolean(3, true));
                    }
                } else {
                    elem_bindings.push((&u_buf, 1));
                }
                let elem = baked_build(cache, &PipelineKey::new(lib, symbol, elem_consts))
                    .expect("elementwise act pipeline");

                let mut batch = Mtl4DispatchBatch::begin(device).expect("mtl4");
                let n = m * k;
                batch.encode(
                    &elem,
                    &elem_bindings,
                    &[],
                    &[],
                    &[],
                    ThreadgroupGrid {
                        threadgroups: size(n.div_ceil(256), 1),
                        threads_per_threadgroup: size(256, 1),
                    },
                );
                batch.barrier();
                let pair = shared(device, &vec![0xffu8; scratch_bytes]);
                let quant = PipelineKey::new(
                    "quantized_qmm_nax",
                    w4a8_quant_static_name(W4a8Rows::Grouped, dtype.act()),
                    quant_consts.clone(),
                );
                let quant = baked_build(cache, &quant).expect("quant pipeline");
                batch.encode(
                    &quant,
                    &[(&y_buf, 0), (&pair, 1), (&i_buf, 2)],
                    &[],
                    &[],
                    &[],
                    ThreadgroupGrid {
                        threadgroups: size((k / 64).div_ceil(16), m),
                        threads_per_threadgroup: size(128, 1),
                    },
                );
                batch.commit(true);
                let want = read(&pair, scratch_bytes);

                // The fusion: one kernel, the act's rows straight to the int8 scratch — an
                // ungated expert's up rows at the gate slot (its up binding never loaded).
                let fused_buf = shared(device, &vec![0xffu8; scratch_bytes]);
                let mut fused_bindings: Vec<(&Buffer, usize)> = vec![
                    (if gated { &g_buf } else { &u_buf }, 0),
                    (&u_buf, 1),
                    (&fused_buf, 2),
                    (&i_buf, 3),
                ];
                let mut fused_consts = quant_consts;
                if bias {
                    fused_bindings.extend([(&gb_buf, 4), (&ub_buf, 5)]);
                    fused_consts.push(ConstantValue::boolean(7, true));
                }
                let fused = PipelineKey::new(
                    "quantized_qmm_nax",
                    w4a8_act_quant_static_name(act, dtype.act()),
                    fused_consts,
                );
                let fused = baked_build(cache, &fused).expect("fused act+quant pipeline");
                let mut batch = Mtl4DispatchBatch::begin(device).expect("mtl4");
                batch.encode(
                    &fused,
                    &fused_bindings,
                    &[],
                    &[],
                    &[],
                    ThreadgroupGrid {
                        threadgroups: size((k / 64).div_ceil(16), m),
                        threads_per_threadgroup: size(128, 1),
                    },
                );
                batch.commit(true);
                let got = read(&fused_buf, scratch_bytes);

                assert_eq!(
                    want, got,
                    "{act:?} bias={bias} {dtype:?}: the fused act+quant must match the separated pair byte for byte"
                );
            }
        }
    });
}

/// The grouped W4A8 pair over experts stored `format` in groups of `gs`: MLX-affine's codes stored
/// offset-8 (`q ^ 8`, as the matrix unit reads them) under float scales and biases, or MXFP4's
/// E2M1 codes as written under E8M0 byte scales, no biases.
fn run_grouped(
    device: &Device,
    cache: &SpecializedPipelineCache,
    act: Dtype,
    scale: Dtype,
    codes: (CodesFormat, usize),
    counts: &[usize],
) {
    run_grouped_at(device, cache, act, scale, codes, counts, None)
}

/// [`run_grouped`] through the affine tiled GEMM (`split: None`), or MXFP4's split-K one at
/// `split`'s simdgroups.
fn run_grouped_at(
    device: &Device,
    cache: &SpecializedPipelineCache,
    act: Dtype,
    scale: Dtype,
    (format, gs): (CodesFormat, usize),
    counts: &[usize],
    split: Option<W4a8SplitK>,
) {
    let (n, k, experts, run) = (192, 512, counts.len(), 64);
    let m = experts * run;
    let mut rng = Rng(0x9e0 ^ gs as u64);
    let codes: Vec<u8> = (0..experts * n * k)
        .map(|_| (rng.next() & 0xf) as u8)
        .collect();
    let stored = |q: u8| match format {
        CodesFormat::Affine => q ^ 8,
        CodesFormat::Mxfp4 => q,
    };
    let packed: Vec<u32> = codes
        .chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u32, |w, (i, &q)| w | (stored(q) as u32) << (4 * i))
        })
        .collect();
    let groups = experts * n * k / gs;
    let scales: Vec<u16> = (0..groups)
        .map(|_| scale.bits(0.01 + 0.04 * rng.unit()))
        .collect();
    let biases: Vec<u16> = (0..groups).map(|_| scale.bits(rng.unit() - 0.5)).collect();
    let exponents: Vec<u8> = (0..groups)
        .map(|g| {
            if g % 97 == 13 {
                0
            } else {
                118 + (rng.next() % 8) as u8
            }
        })
        .collect();
    // A group-`g` weight's value, as MLX dequantizes it.
    let weight = |g: usize, q: u8| match format {
        CodesFormat::Affine => scale.value(scales[g]) * q as f32 + scale.value(biases[g]),
        CodesFormat::Mxfp4 => e8m0(exponents[g]) * e2m1(q),
    };
    let x: Vec<u16> = (0..m * k)
        .map(|_| act.bits(2.0 * rng.unit() - 1.0))
        .collect();
    let indices: Vec<u32> = (0..m)
        .map(|r| match r % run < counts[r / run] {
            true => (r / run) as u32,
            false => experts as u32,
        })
        .collect();
    let consts = vec![
        ConstantValue::int(0, k as i32),
        ConstantValue::int(1, n as i32),
        ConstantValue::int(2, m as i32),
        ConstantValue::int(4, experts as i32),
    ];
    let pipeline = |name: &'static str| {
        let key = PipelineKey::new("quantized_qmm_nax", name, consts.clone());
        baked_build(cache, &key).expect("pipeline")
    };
    let size = |width: usize, height: usize| MTLSize {
        width,
        height,
        depth: 1,
    };
    let scratch_bytes = w4a8_scratch_bytes(m as u32, k as u32) as usize;
    let (w_buf, b_buf) = (shared(device, &packed), shared(device, &biases));
    let s_buf = match format {
        CodesFormat::Affine => shared(device, &scales),
        CodesFormat::Mxfp4 => shared(device, &exponents),
    };
    let (x_buf, i_buf) = (shared(device, &x), shared(device, &indices));
    let scratch = shared(device, &vec![0xffu8; scratch_bytes]);
    let y_buf = shared(device, &vec![0u16; m * n]);
    let tile = W4A8_GROUPED_TILE;
    let (name, cols, threads) = match split {
        None => (
            qmm_w4a8_static_name(W4a8Rows::Grouped, act.act(), scale.scale(), gs as u32, tile),
            tile.cols(),
            32 * tile.simdgroups(),
        ),
        Some(split) => (
            mxfp4_gather_qmm_w4a8_splitk_static_name(
                act.act(),
                scale.scale(),
                (format.row().only())
                    .and_then(|scheme| format.instantiate(&scheme))
                    .filter(|codes| codes.group().get() as usize == gs)
                    .expect("the family's one scheme, at this group"),
                split,
            ),
            MXFP4_SPLITK_COLS,
            32 * split.ways(),
        ),
    };
    let mut batch = Mtl4DispatchBatch::begin(device).expect("mtl4");
    batch.encode(
        &pipeline(w4a8_quant_static_name(W4a8Rows::Grouped, act.act())),
        &[(&x_buf, 0), (&scratch, 1), (&i_buf, 2)],
        &[],
        &[],
        &[],
        ThreadgroupGrid {
            threadgroups: size((k / 64).div_ceil(16), m),
            threads_per_threadgroup: size(128, 1),
        },
    );
    batch.barrier();
    // A format without biases binds none, as the lowering binds it.
    let biased = format.has_biases().then_some((&b_buf, 2));
    let bindings: Vec<_> = [(&w_buf, 0), (&s_buf, 1)]
        .into_iter()
        .chain(biased)
        .chain([(&scratch, 3), (&y_buf, 4), (&i_buf, 5)])
        .collect();
    batch.encode(
        &pipeline(name),
        &bindings,
        &[],
        &[],
        &[],
        ThreadgroupGrid {
            threadgroups: size(n / cols as usize, m / W4A8_TILE_ROWS as usize),
            threads_per_threadgroup: size(threads as usize, 1),
        },
    );
    batch.commit(true);
    let got: Vec<u16> =
        unsafe { std::slice::from_raw_parts(y_buf.contents().as_ptr() as *const u16, m * n) }
            .to_vec();
    let x_used = int8_chunks(&x.iter().map(|&b| act.value(b)).collect::<Vec<_>>());
    for (r, &e) in indices
        .iter()
        .enumerate()
        .filter(|(_, e)| (**e as usize) < experts)
    {
        let e = e as usize;
        let want: Vec<f32> = (0..n)
            .map(|c| {
                let row = (e * n + c) * k;
                let acc = (0..k).fold(0f64, |acc, kk| {
                    let w = weight((row + kk) / gs, codes[row + kk]);
                    acc + (x_used[r * k + kk] * w) as f64
                });
                acc as f32
            })
            .collect();
        let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let tol = peak * act.eps() + 1e-3 * peak;
        for (c, w) in want.iter().enumerate() {
            let g = act.value(got[r * n + c]);
            assert!(
                (g - w).abs() <= tol,
                "{name} expert {e} row {r} col {c}: got {g}, want {w} (tol {tol})"
            );
        }
    }
}
