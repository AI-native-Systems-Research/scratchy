// SPDX-License-Identifier: Apache-2.0
//! P1 kernel parity tests for the Gemma4 port:
//!   * `gelu_mul_f16` (decomposed GeGLU q-MLP tail) vs CPU gelu_tanh.
//!   * `tanh_soft_cap_f16_specialized` (final logit softcap, cap as
//!     function constant 1) vs CPU.
//!   * `ATTN_WINDOW` sliding-window mask in the paged SDPA prefill and
//!     decode kernels vs a CPU softmax-attention reference (window 0 ≡
//!     causal; window W masks `q_abs - k >= W`).
//!
//! GPU tests — run with `--test-threads=1` (standing rule).

mod common;
mod kernel_inputs;

use half::f16;
use kernel_inputs::{build_cos_sin, pseudo};
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLDevice, MTLResourceOptions, MTLSize};
use scratchy_target_metal::aot::{baked_build, baked_pipeline};
use scratchy_target_metal::detect_device;
use scratchy_target_metal::specialized_pipeline_cache::{
    ConstantValue, PipelineKey, SpecializedPipelineCache,
};
use scratchy_target_metal::tape::ids::{BucketM, ElementCount, QSize, RmsNormEps};
use scratchy_target_metal::tape::kernel_constants::{RmsNormConstants, ScalarMulConstants};

type Device = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLDevice>>;
type Buffer = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLBuffer>>;

/// A Metal 4 device with NAX matrix units, or `None` (with a note) on anything
/// else. The NAX tests gate on this, so on NAX hardware a pipeline that fails
/// to build fails the test instead of reading as "not a NAX GPU".
fn detect_nax_device() -> Option<scratchy_target_metal::MetalDevice> {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal 4 device");
        return None;
    };
    if !scratchy_target_metal::targets::is_nax_capable(di.profile.generation) {
        eprintln!("skipping: non-NAX GPU ({:?})", di.profile.generation);
        return None;
    }
    Some(di)
}

fn buf_f16(device: &Device, data: &[f32]) -> Buffer {
    let h: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
    let bytes = (h.len() * 2).max(4);
    let buf = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::copy_nonoverlapping(
            h.as_ptr() as *const u8,
            buf.contents().as_ptr() as *mut u8,
            h.len() * 2,
        );
    }
    buf
}

fn buf_u32(device: &Device, data: &[u32]) -> Buffer {
    let bytes = std::mem::size_of_val(data).max(4);
    let buf = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u8,
            buf.contents().as_ptr() as *mut u8,
            std::mem::size_of_val(data),
        );
    }
    buf
}

fn buf_u64(device: &Device, data: &[u64]) -> Buffer {
    let bytes = std::mem::size_of_val(data).max(8);
    let buf = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr() as *const u8,
            buf.contents().as_ptr() as *mut u8,
            std::mem::size_of_val(data),
        );
    }
    buf
}

fn buf_zero(device: &Device, bytes: usize) -> Buffer {
    let buf = device
        .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe { std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes) };
    buf
}

fn read_f16(buf: &Buffer, n: usize) -> Vec<f32> {
    unsafe {
        std::slice::from_raw_parts(buf.contents().as_ptr() as *const f16, n)
            .iter()
            .map(|h| h.to_f32())
            .collect()
    }
}

fn gelu_tanh_ref(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

/// 1-D elementwise dispatch on the production MTL4 path (256-wide
/// threadgroups). `bufs[i]` binds at argument-table index `i`.
fn dispatch_1d(device: &Device, pipeline: &common::Pipeline, bufs: &[&Buffer], threads: usize) {
    let tg = 256usize;
    common::dispatch_threadgroups(
        device,
        pipeline,
        bufs,
        MTLSize {
            width: threads.div_ceil(tg),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
}

#[test]
fn gelu_mul_f16_matches_cpu() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let n = 4096usize;
    let gate = pseudo(7, n, 4.0);
    let up = pseudo(11, n, 2.0);

    let key = PipelineKey::new(
        "silu_mul",
        "gelu_mul_f16",
        vec![ConstantValue::uint(0, n as u32)],
    );
    let pipeline = baked_build(&cache, &key).expect("gelu_mul pipeline");

    let gate_buf = buf_f16(&device, &gate);
    let up_buf = buf_f16(&device, &up);
    let out_buf = buf_zero(&device, n * 2);
    dispatch_1d(&device, &pipeline, &[&out_buf, &gate_buf, &up_buf], n);

    let got = read_f16(&out_buf, n);
    let mut max_err = 0f32;
    for i in 0..n {
        // reference uses the f16-rounded inputs the kernel actually read
        let g = f16::from_f32(gate[i]).to_f32();
        let u = f16::from_f32(up[i]).to_f32();
        let want = gelu_tanh_ref(g) * u;
        max_err = max_err.max((got[i] - want).abs());
    }
    assert!(max_err < 5e-3, "gelu_mul max_err {max_err}");
}

#[test]
fn tanh_soft_cap_f16_specialized_matches_cpu() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();

    let n = 2048usize;
    let cap = 30.0f32;
    let x = pseudo(13, n, 80.0); // exercises the saturating tail

    let pipeline = baked_pipeline(
        &device,
        "elementwise",
        "tanh_soft_cap_f16_specialized",
        // slot 1: slot 0 is BIAS_ADD_NUM_COLS (file-scoped indices).
        vec![ConstantValue::float(1, cap)],
    )
    .expect("tanh_soft_cap pipeline");

    let in_buf = buf_f16(&device, &x);
    let out_buf = buf_zero(&device, n * 2);
    dispatch_1d(&device, &pipeline, &[&in_buf, &out_buf], n);

    let got = read_f16(&out_buf, n);
    let mut max_err = 0f32;
    for i in 0..n {
        let xi = f16::from_f32(x[i]).to_f32();
        let want = cap * (xi / cap).tanh();
        max_err = max_err.max((got[i] - want).abs());
    }
    assert!(max_err < 0.05, "tanh_soft_cap max_err {max_err}");
}

/// The logit tail over a step's sampled rows — the soft cap, the scale — runs over the rows at the
/// buffer's front, one a grid row, in place as the tape runs it: each of them gets the bits the
/// every-row op gives it, and every row past them stays as it was.
#[test]
fn the_sampled_logit_tail_runs_over_the_front_rows_alone() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    // Four sampled rows of twelve; a width no multiple of the threadgroup's 256.
    let (width, rows, sampled) = (1000usize, 12usize, 4usize);
    let padded = (rows * width).next_multiple_of(256);
    let x = pseudo(17, padded, 80.0);
    let width_constant = ConstantValue::uint(6, width as u32);
    let cases = [
        (
            "tanh_soft_cap_f16_specialized",
            vec![ConstantValue::float(1, 30.0)],
            "tanh_soft_cap_sampled_f16",
            vec![ConstantValue::float(1, 30.0), width_constant],
        ),
        (
            "scalar_mul_f16_specialized",
            vec![
                ConstantValue::float(2, 0.25),
                ConstantValue::uint(3, padded as u32),
            ],
            "scalar_mul_sampled_f16",
            vec![ConstantValue::float(2, 0.25), width_constant],
        ),
    ];
    for (every_row, every_constants, front_rows, front_constants) in cases {
        let all = baked_pipeline(&device, "elementwise", every_row, every_constants)
            .expect("every-row pipeline");
        let front = baked_pipeline(&device, "elementwise", front_rows, front_constants)
            .expect("sampled-rows pipeline");
        let (every, some) = (buf_f16(&device, &x), buf_f16(&device, &x));
        dispatch_1d(&device, &all, &[&every, &every], padded);
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let mut groups = size(width.div_ceil(256));
        groups.height = sampled;
        if !common::dispatch_threadgroups(&device, &front, &[&some, &some], groups, size(256)) {
            return;
        }
        let bits = |b: &Buffer| {
            read_f16(b, rows * width)
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let (every, some): (Vec<u32>, Vec<u32>) = (bits(&every), bits(&some));
        let input: Vec<u32> = x[..rows * width]
            .iter()
            .map(|&v| f16::from_f32(v).to_f32().to_bits())
            .collect();
        for r in 0..rows {
            let row = r * width..(r + 1) * width;
            let want = match r < sampled {
                true => &every[row.clone()],
                false => &input[row.clone()],
            };
            assert_eq!(&some[row], want, "{front_rows}: row {r}");
        }
    }
}

/// The two soft cap kernels compile apart, and a backend may lower one function's fast math
/// differently in two kernels: over every input of the activation type — all 65536 16-bit
/// patterns, one sampled row each — the sampled-rows cap gives the every-row cap's bits.
#[test]
fn tanh_soft_cap_sampled_is_the_every_row_cap_at_every_input() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let (width, rows) = (1024usize, 64usize);
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let raw = |data: &[u16]| {
        let buf = device
            .newBufferWithLength_options(data.len() * 2, MTLResourceOptions::StorageModeShared)
            .expect("newBuffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buf.contents().as_ptr() as *mut u8,
                data.len() * 2,
            )
        };
        buf
    };
    let read = |buf: &Buffer| unsafe {
        std::slice::from_raw_parts(buf.contents().as_ptr() as *const u16, rows * width).to_vec()
    };
    for (act, nan) in [("f16", 0x7c00u16), ("bf16", 0x7f80)] {
        let cap = vec![ConstantValue::float(1, 30.0)];
        let every_row = format!("tanh_soft_cap_{act}_specialized");
        let all = baked_pipeline(&device, "elementwise", &every_row, cap.clone()).expect(act);
        let sampled = [cap, vec![ConstantValue::uint(6, width as u32)]].concat();
        let symbol = format!("tanh_soft_cap_sampled_{act}");
        let sampled = baked_pipeline(&device, "elementwise", &symbol, sampled).expect(act);
        let (every, some) = (raw(&patterns), raw(&patterns));
        dispatch_1d(&device, &all, &[&every, &every], rows * width);
        let groups = MTLSize {
            width: width / 256,
            height: rows,
            depth: 1,
        };
        let threads = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let buffers = [&some, &some];
        if !common::dispatch_threadgroups(&device, &sampled, &buffers, groups, threads) {
            return;
        }
        let (every, some) = (read(&every), read(&some));
        // NaN inputs (all-ones exponent, nonzero mantissa) map to a NaN either way.
        let finite = |p: u16| p & nan != nan || p & !(nan | 0x8000) == 0;
        let differ = (0..rows * width)
            .filter(|&i| finite(patterns[i]) && every[i] != some[i])
            .count();
        assert_eq!(differ, 0, "{act}: {differ} inputs cap differently");
    }
}

// ── Sliding-window attention parity ─────────────────────────────────

struct AttnCase {
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    window: i32,
}

/// CPU reference: causal (+ optional window) softmax attention over a
/// contiguous K/V laid out `[block, kv_head, tok_in_block, head_dim]`
/// (the paged layout with an identity block table).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
fn attn_ref(
    q: &[f32], // [num_q, num_q_heads, head_dim] (one row per query token)
    k: &[f32], // paged layout, f16-rounded
    v: &[f32],
    case: &AttnCase,
    block_size: usize,
    q_positions: &[usize], // absolute K-axis position per query row
    scale: f32,
) -> Vec<f32> {
    let &AttnCase {
        num_q_heads,
        num_kv_heads,
        head_dim,
        kv_len,
        window,
    } = case;
    let group = num_q_heads / num_kv_heads;
    let kv_at = |tok: usize, kvh: usize, d: usize| -> f32 {
        let blk = tok / block_size;
        let tib = tok % block_size;
        let idx = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim + d;
        k[idx]
    };
    let vv_at = |tok: usize, kvh: usize, d: usize| -> f32 {
        let blk = tok / block_size;
        let tib = tok % block_size;
        let idx = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim + d;
        v[idx]
    };
    let mut out = vec![0f32; q_positions.len() * num_q_heads * head_dim];
    for (qi, &q_abs) in q_positions.iter().enumerate() {
        for h in 0..num_q_heads {
            let kvh = h / group;
            let qrow = &q[(qi * num_q_heads + h) * head_dim..][..head_dim];
            let mut scores = Vec::with_capacity(kv_len);
            for t in 0..kv_len {
                if t > q_abs {
                    scores.push(f32::NEG_INFINITY);
                    continue;
                }
                if window > 0 && (q_abs - t) as i64 >= window as i64 {
                    scores.push(f32::NEG_INFINITY);
                    continue;
                }
                let mut s = 0f32;
                for d in 0..head_dim {
                    s += qrow[d] * kv_at(t, kvh, d);
                }
                scores.push(s * scale);
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
            let denom: f32 = exps.iter().sum();
            let orow = &mut out[(qi * num_q_heads + h) * head_dim..][..head_dim];
            for t in 0..kv_len {
                if exps[t] == 0.0 {
                    continue;
                }
                let w = exps[t] / denom;
                for d in 0..head_dim {
                    orow[d] += w * vv_at(t, kvh, d);
                }
            }
        }
    }
    out
}

fn attn_constants(case: &AttnCase, block_size: usize, max_blocks: usize) -> Vec<ConstantValue> {
    vec![
        ConstantValue::uint(0, case.head_dim as u32),
        ConstantValue::uint(1, case.num_q_heads as u32),
        ConstantValue::uint(2, case.num_kv_heads as u32),
        ConstantValue::float(3, 1.0 / (case.head_dim as f32).sqrt()),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, max_blocks as u32),
        ConstantValue::uint(6, 0), // BPC=0 single-buffer fast path
        ConstantValue::int(7, case.window),
    ]
}

fn run_window_case(case: AttnCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let block_size = 16usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;

    let k_host = pseudo(101, kv_elems, 1.0);
    let v_host = pseudo(103, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    // f16-rounded copies for the CPU reference
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // chunk-address tables (BPC=0: entry 0 = buffer base)
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);

    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let scale = 1.0 / (case.head_dim as f32).sqrt();

    // ── decode: 1 query at q_abs = kv_len-1 ──
    {
        let q_host = pseudo(107, case.num_q_heads * case.head_dim, 1.0);
        let q_buf = buf_f16(&device, &q_host);
        let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let out_buf = buf_zero(&device, case.num_q_heads * case.head_dim * 2);
        let seq_used = buf_u32(&device, &[case.kv_len as u32]);

        let key = PipelineKey::new(
            "attention",
            "attention_via_cache_v2_f16_specialized",
            attn_constants(&case, block_size, num_blocks),
        );
        let pipeline = baked_build(&cache, &key).expect("decode pipeline");

        // K/V are reached via raw gpuAddress through the chunk table, so
        // they must be resident even though the kernel never binds them at
        // an argument index — append them to the dispatch slice (residency
        // set covers every buffer; the extra trailing bindings are unread).
        if !common::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &out_buf, &q_buf, &seq_used, &bt_buf, &k_tab, &v_tab, &k_buf, &v_buf,
            ],
            MTLSize {
                width: 1,
                height: case.num_q_heads,
                depth: 1,
            },
            MTLSize {
                width: 1024,
                height: 1,
                depth: 1,
            },
        ) {
            return;
        }

        let got = read_f16(&out_buf, case.num_q_heads * case.head_dim);
        let want = attn_ref(
            &q_r,
            &k_r,
            &v_r,
            &case,
            block_size,
            &[case.kv_len - 1],
            scale,
        );
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "decode window={} max_err {max_err}",
            case.window
        );
    }

    // ── prefill: all kv_len queries, q_abs = row index ──
    {
        let total_q = case.kv_len;
        let q_host = pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0);
        let q_buf = buf_f16(&device, &q_host);
        let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
        let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
        let seq_used = buf_u32(&device, &[case.kv_len as u32]);

        let key = PipelineKey::new(
            "attention",
            "attention_prefill_sdpa_v2_paged_f16_specialized",
            attn_constants(&case, block_size, num_blocks),
        );
        let pipeline = baked_build(&cache, &key).expect("prefill pipeline");

        if !common::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &out_buf,
                &q_buf,
                &cu_seqlens,
                &seq_used,
                &bt_buf,
                &k_tab,
                &v_tab,
                &k_buf,
                &v_buf,
            ],
            MTLSize {
                width: case.num_q_heads,
                height: total_q,
                depth: 1,
            },
            MTLSize {
                width: 1024,
                height: 1,
                depth: 1,
            },
        ) {
            return;
        }

        let positions: Vec<usize> = (0..total_q).collect();
        let want = attn_ref(&q_r, &k_r, &v_r, &case, block_size, &positions, scale);
        let got = read_f16(&out_buf, total_q * case.num_q_heads * case.head_dim);
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "prefill window={} max_err {max_err}",
            case.window
        );
    }
}

/// Direct correctness probe for the steel PAGED prefill kernel at BK=32,
/// head_dim 128 (multi-page K-tiles) vs the CPU reference. Fast (no model).
#[test]
fn steel_paged_bk32_bd128_matches_ref() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let case = AttnCase {
        num_q_heads: 8,
        num_kv_heads: 8,
        head_dim: 128,
        kv_len: 40, // partial tail (kv_rem=8): 2 BK=32 tiles, last partial
        window: 0,
    };
    let block_size = 16usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;

    let k_host = pseudo(101, kv_elems, 1.0);
    let v_host = pseudo(103, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let scale = 1.0 / (case.head_dim as f32).sqrt();

    let total_q = case.kv_len;
    let q_host = pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    // Steel resolve() does chunk = physical / blocks_per_chunk; attn_constants
    // uses BPC=0 (SDPA single-buffer fast path) which would divide by zero.
    // BPC >= num_blocks keeps every block in chunk 0 (chunk_table has one entry).
    consts[6] = ConstantValue::uint(6, 128);
    consts.push(ConstantValue::uint(99, 0)); // DEBUG_MODE

    let key = PipelineKey::new(
        "attention_steel_paged",
        "attention_steel_paged_f16_bq32_bk32_bd128_wm4_wn1_bs16",
        consts,
    );
    let pipeline = baked_build(&cache, &key).expect("steel paged pipeline");

    let nq_blocks = total_q.div_ceil(32);
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &k_buf,
            &v_buf,
        ],
        MTLSize {
            width: nq_blocks,
            height: case.num_q_heads,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_r, &v_r, &case, block_size, &positions, scale);
    let got = read_f16(&out_buf, total_q * case.num_q_heads * case.head_dim);
    let mut max_err = 0f32;
    let mut worst = 0usize;
    for i in 0..got.len() {
        let e = (got[i] - want[i]).abs();
        if e > max_err {
            max_err = e;
            worst = i;
        }
    }
    let hd = case.head_dim;
    let nqh = case.num_q_heads;
    eprintln!(
        "steel bk32: max_err={max_err} at idx={worst} (q={}, h={}, d={}) got={} want={}",
        worst / (nqh * hd),
        (worst / hd) % nqh,
        worst % hd,
        got[worst],
        want[worst]
    );
    assert!(max_err < 2e-2, "steel bk32 bd128 max_err {max_err}");
}

/// Correctness probe for the NAX (matrix-accelerator) PAGED attention
/// kernel at BQ=64, BK=32, head_dim 128 vs the CPU reference. M5-only;
/// skips with a note on non-NAX GPUs.
#[test]
fn steel_nax_paged_bd128_matches_ref() {
    let Some(di) = detect_nax_device() else {
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let case = AttnCase {
        num_q_heads: 8,
        num_kv_heads: 8,
        head_dim: 128,
        // 70 keys: 3 BK=32 tiles (32,32,6) — exercises multi-tile +
        // partial-tail (kv_rem=6) + multi-page-per-tile (2 pages/tile).
        kv_len: 70,
        window: 0,
    };
    let block_size = 16usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;

    let k_host = pseudo(101, kv_elems, 1.0);
    let v_host = pseudo(103, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let scale = 1.0 / (case.head_dim as f32).sqrt();

    let total_q = case.kv_len;
    let q_host = pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    consts[6] = ConstantValue::uint(6, 128); // BLOCKS_PER_CHUNK >= num_blocks
    consts.push(ConstantValue::uint(99, 0)); // (unused by nax kernel)

    let tile = scratchy_target_metal::steel_paged::NaxTile::of(128, 16).expect("NAX bd128");
    let key = PipelineKey::of(
        tile.kernel(scratchy_target_metal::tape::lowered::MetalDtype::F16)
            .symbol(),
        [consts.clone(), tile.constants().to_vec()].concat(),
    );
    let pipeline = baked_build(&cache, &key).expect("steel_nax_paged pipeline");

    let nq_blocks = total_q.div_ceil(64);
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &k_buf,
            &v_buf,
        ],
        MTLSize {
            width: nq_blocks,
            height: case.num_q_heads,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_r, &v_r, &case, block_size, &positions, scale);
    let got = read_f16(&out_buf, total_q * case.num_q_heads * case.head_dim);
    let mut max_err = 0f32;
    let mut worst = 0usize;
    for i in 0..got.len() {
        let e = (got[i] - want[i]).abs();
        if e > max_err {
            max_err = e;
            worst = i;
        }
    }
    let hd = case.head_dim;
    let nqh = case.num_q_heads;
    eprintln!(
        "steel nax paged: max_err={max_err} at idx={worst} (q={}, h={}, d={}) got={} want={}",
        worst / (nqh * hd),
        (worst / hd) % nqh,
        worst % hd,
        got[worst],
        want[worst]
    );
    assert!(max_err < 2e-2, "steel nax paged bd128 max_err {max_err}");
}

/// Limiter probe for the NAX paged attention kernel at the same shape as
/// `steel_paged_limiter_bench` (24 q / 8 kv, head_dim 128, m=4096) so the
/// TFLOP/s is directly comparable to the simdgroup baseline (~3.3). Skips
/// on non-NAX GPUs.
#[test]
fn steel_nax_paged_limiter_bench() {
    let Some(detected) = detect_nax_device() else {
        return;
    };
    let device = detected.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("cache");

    let case = AttnCase {
        num_q_heads: 24,
        num_kv_heads: 8,
        head_dim: 128,
        kv_len: 4096,
        window: 0,
    };
    let block_size = 16usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;
    let k_buf = buf_f16(&device, &pseudo(101, kv_elems, 1.0));
    let v_buf = buf_f16(&device, &pseudo(103, kv_elems, 1.0));
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let total_q = case.kv_len;
    let q_buf = buf_f16(
        &device,
        &pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0),
    );
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    consts[6] = ConstantValue::uint(6, 128);
    consts.push(ConstantValue::uint(99, 0));
    let tile = scratchy_target_metal::steel_paged::NaxTile::of(128, 16).expect("NAX bd128");
    let key = PipelineKey::of(
        tile.kernel(scratchy_target_metal::tape::lowered::MetalDtype::F16)
            .symbol(),
        [consts.clone(), tile.constants().to_vec()].concat(),
    );
    let pipeline = baked_build(&cache, &key).expect("steel_nax_paged pipeline");

    let max_threads = pipeline.maxTotalThreadsPerThreadgroup();
    let tew = pipeline.threadExecutionWidth();
    let smem = pipeline.staticThreadgroupMemoryLength();
    eprintln!(
        "OCCUPANCY(nax): maxTotalThreadsPerThreadgroup={max_threads} threadExecutionWidth={tew} \
         staticThreadgroupMemoryLength={smem}B (kernel launches 128 threads / 4 simdgroups)"
    );

    let nq_blocks = total_q.div_ceil(64);
    let run = |iters: usize| -> bool {
        for _ in 0..iters {
            if !common::dispatch_threadgroups(
                &device,
                &pipeline,
                &[
                    &out_buf,
                    &q_buf,
                    &cu_seqlens,
                    &seq_used,
                    &bt_buf,
                    &k_tab,
                    &v_tab,
                    &k_buf,
                    &v_buf,
                ],
                MTLSize {
                    width: nq_blocks,
                    height: case.num_q_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            ) {
                return false;
            }
        }
        true
    };

    if !run(3) {
        return;
    } // warmup
    let iters = 50usize;
    let t = std::time::Instant::now();
    run(iters);
    let secs = t.elapsed().as_secs_f64();

    let m = case.kv_len as f64;
    let flop_per_call = 2.0 * 2.0 * (m * m / 2.0) * case.head_dim as f64 * case.num_q_heads as f64;
    let tflops = flop_per_call * iters as f64 / secs / 1e12;
    let ms = secs * 1000.0 / iters as f64;
    eprintln!(
        "BENCH steel NAX paged bd128 m={} {}q/{}kv: {ms:.3} ms/call, {tflops:.2} TFLOP/s  [simdgroup baseline ~3.3]",
        case.kv_len, case.num_q_heads, case.num_kv_heads
    );
}

// ── NAX (matrix-accelerator) rope-on-read parity ────────────────────
//
// Spans on the M5: hd128 prefill selects the NAX kernel
// (`attention_steel_nax_paged`), which runs Q@K^T / P@V on the matrix
// accelerator. Rope-on-read stages each K-tile in threadgroup memory and
// re-ropes it on the ALU (per-row unrotated-flag lookup) before the NAX
// K-frag load. This test stores K UNROTATED (block_table bit 31 set) and
// asserts the kernel output bit-matches a CPU reference that rotates K to
// each key's absolute position then does attention — the same correctness
// oracle the simdgroup steel kernel's `rope_on_read_steel_*` tests use.
struct NaxRopeCase {
    name: &'static str,
    head_dim: usize, // a NAX instantiation's: 64, 128, 256 (16-token pages) or 512 (32)
    rot_dim: usize,
    pairs: Pairs,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_len: usize,
    block_size: usize,
}

/// Run the NAX paged attention kernel at hd128 with rope-on-read ON
/// (block_table bit 31 set, cos_sin bound) and check elementwise against a
/// CPU reference that rotates K to its absolute position. Returns the
/// observed max_err so the caller can assert. block_size is fixed at 16
/// (the bs16 NAX instantiation); BQ=64 → 128 threads / 4 simdgroups.
fn run_rope_on_read_nax_case(case: NaxRopeCase) {
    let Some(di) = detect_nax_device() else {
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let NaxRopeCase {
        name,
        head_dim,
        rot_dim,
        pairs,
        num_q_heads,
        num_kv_heads,
        kv_len,
        block_size: block_size_case,
    } = case;
    let block_size = block_size_case;
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_kv_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_host = pseudo(511, kv_elems, 1.0);
    let v_host = pseudo(513, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → bit 31 in block_table.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let total_q = kv_len;
    let q_host = pseudo(517, total_q * num_q_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * num_q_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);

    // Rope-once scratch (dense by logical block, same per-block strides as the
    // cache). The rope-once kernel ropes the cache's K into this; the attention
    // then reads PRE-ROPED K from here at buffer(7) (no per-tile rotation).
    let scratch_buf = buf_zero(&device, kv_elems * 2);

    // BPC >= num_blocks → all blocks in chunk 0 (nax_resolve divides by BPC).
    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_q_heads as u32),
        ConstantValue::uint(2, num_kv_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 128),
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
        ConstantValue::uint(99, 0),
    ];
    // Rope-once kernel reads constants 1,2,5,6,8,9 + the cache; instantiated
    // per (dtype, head_dim) like the attention kernel.
    let rope_symbol = scratchy_target_metal::steel_paged::NaxTile::rope_once_kernel(
        scratchy_target_metal::tape::lowered::MetalDtype::F16,
    )
    .symbol();
    let rope_pipe = baked_build(&cache, &PipelineKey::of(rope_symbol, consts.clone()))
        .expect("rope_once_nax pipeline");
    let nax = scratchy_target_metal::steel_paged::NaxTile::of(head_dim as u32, block_size as u32)
        .expect("NAX tile");
    let key = PipelineKey::of(
        nax.kernel(scratchy_target_metal::tape::lowered::MetalDtype::F16)
            .symbol(),
        [consts, nax.constants().to_vec()].concat(),
    );
    let pipeline = baked_build(&cache, &key).expect("steel_nax_paged pipeline");

    // ── Pass 1: rope K ONCE into the scratch (k_buf read via k_tab). ──
    // Grid: x = num_kv_heads * block_size * (rot_dim/2), y = num_blocks.
    if !common::dispatch_threadgroups(
        &device,
        &rope_pipe,
        &[
            &scratch_buf,
            &bt_buf,
            &k_tab,
            &seq_used,
            &cos_sin_buf,
            &k_buf,
        ],
        MTLSize {
            width: (num_kv_heads * block_size * (rot_dim / 2)).div_ceil(64),
            height: num_blocks,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    // ── Pass 2: attention reads PRE-ROPED K from the scratch (v_buf via
    // v_tab). A prior dispatch fully completes before the next, so the
    // roped scratch is visible to this pass.
    let nq_blocks = total_q.div_ceil(nax.bq() as usize);
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &scratch_buf,
            &v_buf,
        ],
        MTLSize {
            width: nq_blocks,
            height: num_q_heads,
            depth: 1,
        },
        MTLSize {
            width: nax.threads() as usize,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, total_q * num_q_heads * head_dim);

    // CPU reference: rotate every K vector to its absolute position, then
    // run the same causal attention.
    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_kv_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads,
        num_kv_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    eprintln!("rope-on-read NAX {name}: max_err={max_err}");
    assert!(max_err < 2e-2, "rope-on-read nax {name} max_err {max_err}");
}

#[test]
fn rope_on_read_nax_full_neox_hd128() {
    // Llama-3.x-class: hd128 full NeoX, num_q==num_kv (group 1). kv_len 70
    // → 3 BK=32 tiles (32,32,6): multi-tile + partial-tail + 2-pages/tile,
    // matching `steel_nax_paged_bd128_matches_ref`'s geometry.
    run_rope_on_read_nax_case(NaxRopeCase {
        name: "full-neox-hd128",
        head_dim: 128,
        rot_dim: 128,
        pairs: halves(64),
        num_q_heads: 8,
        num_kv_heads: 8,
        kv_len: 70,
        block_size: 16,
    });
}

/// Adjacent lanes roped once into the NAX scratch.
#[test]
fn rope_on_read_nax_adjacent_hd128() {
    run_rope_on_read_nax_case(NaxRopeCase {
        name: "adjacent-hd128",
        head_dim: 128,
        rot_dim: 128,
        pairs: ADJACENT,
        num_q_heads: 8,
        num_kv_heads: 8,
        kv_len: 70,
        block_size: 16,
    });
}

/// A trailing rot window roped once into the NAX scratch, the halves and adjacent lanes.
#[test]
fn rope_on_read_nax_trailing_window_hd128() {
    for pairs in [halves(32).at(64), ADJACENT.at(64)] {
        run_rope_on_read_nax_case(NaxRopeCase {
            name: "trailing-window-hd128",
            head_dim: 128,
            rot_dim: 64,
            pairs,
            num_q_heads: 8,
            num_kv_heads: 8,
            kv_len: 70,
            block_size: 16,
        });
    }
}

/// Qwen3.6's full attention: head_dim 256 over two warps a Q-row block, 64 rotary dims, pairs 32
/// apart, 8 query heads a KV head.
#[test]
fn rope_on_read_nax_qwen36_hd256() {
    run_rope_on_read_nax_case(NaxRopeCase {
        name: "qwen36-hd256",
        head_dim: 256,
        rot_dim: 64,
        pairs: halves(32),
        num_q_heads: 16,
        num_kv_heads: 2,
        kv_len: 70,
        block_size: 16,
    });
}

/// Gemma 4's global layers: head_dim 512 over four warps a Q-row block, 32-token pages (two NAX
/// fragments a page), proportional rope (128 rotary dims, pairs 256 apart), 8 query heads a KV
/// head; one partial step of K-tiles, and two whole steps and a partial one.
#[test]
fn rope_on_read_nax_gemma4_global_hd512() {
    for kv_len in [70, 300] {
        run_rope_on_read_nax_case(NaxRopeCase {
            name: "gemma4-global-hd512",
            head_dim: 512,
            rot_dim: 128,
            pairs: halves(256),
            num_q_heads: 16,
            num_kv_heads: 2,
            kv_len,
            block_size: 32,
        });
    }
}

#[test]
fn rope_on_read_nax_gqa4_hd128() {
    // Llama-3.x GQA (8 q / 2 kv = 4:1). Exercises kv_head_idx routing in
    // the staged-K resolve under rope-on-read.
    run_rope_on_read_nax_case(NaxRopeCase {
        name: "gqa4-hd128",
        head_dim: 128,
        rot_dim: 128,
        pairs: halves(64),
        num_q_heads: 8,
        num_kv_heads: 2,
        kv_len: 70,
        block_size: 16,
    });
}

/// Correctness probe for the simdgroup WIDE paged prefill kernel — the
/// pre-NAX port of `attention_nax_paged_wide` — at Gemma 4's global-layer
/// shape (head_dim 512, gqa 4, 32-token pages, BQ=64/BK=32/WM=4/WN=4,
/// 512 threads). kv_len 300 exercises two whole 128-key steps plus a
/// partial one, a 12-of-32-key tail page, a 44-of-64-row last Q block
/// (one 16-row warp-block fully past the tile's rows) — vs the CPU
/// reference. Also runs the rope-on-read source swap (K from the dense
/// pre-roped scratch, span_ids all zero) and requires it to reproduce the
/// cache-source run exactly.
#[test]
fn steel_wide_paged_bd512_matches_ref() {
    for block_size in [16, 32] {
        steel_wide_paged_bd512_case(block_size);
    }
}

fn steel_wide_paged_bd512_case(block_size: usize) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let case = AttnCase {
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 512,
        kv_len: 300,
        window: 0,
    };
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;

    let k_host = pseudo(101, kv_elems, 1.0);
    let v_host = pseudo(103, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let scale = 1.0 / (case.head_dim as f32).sqrt();

    let total_q = case.kv_len;
    let q_host = pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    consts[6] = ConstantValue::uint(6, 128); // BPC: keep every block in chunk 0
    consts.push(ConstantValue::uint(99, 0)); // DEBUG_MODE (classic header's slot)

    let ror_consts = {
        let mut c = consts.clone();
        c.push(ConstantValue::uint(8, 512)); // ATTN_ROT_DIM (rope twin's)
        c.push(ConstantValue::uint(9, 256)); // ATTN_PAIR_OFF
        c.push(ConstantValue::uint(10, 1)); // ATTN_ROPE_ON_READ: K from scratch
        c
    };

    let run = |consts: Vec<ConstantValue>, extra: &[&Buffer]| -> Option<Vec<f32>> {
        let tile = scratchy_target_metal::steel_paged::SteelWideTile::of(512, block_size as u32)
            .expect("wide bd512");
        let key = PipelineKey::of(
            scratchy_target_metal::steel_paged::SteelWideTile::kernel(
                scratchy_target_metal::tape::lowered::MetalDtype::F16,
            )
            .symbol(),
            [consts, tile.constants().to_vec()].concat(),
        );
        let pipeline = baked_build(&cache, &key).expect("steel wide paged pipeline");
        let nq_blocks = total_q.div_ceil(32);
        let mut bufs = vec![
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
        ];
        bufs.extend_from_slice(extra);
        if !common::dispatch_threadgroups(
            &device,
            &pipeline,
            &bufs,
            MTLSize {
                width: nq_blocks,
                height: case.num_q_heads,
                depth: 1,
            },
            MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
        ) {
            return None;
        }
        Some(read_f16(
            &out_buf,
            total_q * case.num_q_heads * case.head_dim,
        ))
    };

    // Cache-source run.
    let Some(got) = run(consts, &[&k_buf, &v_buf]) else {
        return;
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_r, &v_r, &case, block_size, &positions, scale);
    let mut max_err = 0f32;
    let mut worst = 0usize;
    for i in 0..got.len() {
        let e = (got[i] - want[i]).abs();
        if e > max_err {
            max_err = e;
            worst = i;
        }
    }
    let hd = case.head_dim;
    let nqh = case.num_q_heads;
    eprintln!(
        "steel wide bd512: max_err={max_err} at idx={worst} (q={}, h={}, d={}) got={} want={}",
        worst / (nqh * hd),
        (worst / hd) % nqh,
        worst % hd,
        got[worst],
        want[worst]
    );
    assert!(max_err < 2e-2, "steel wide bd512 max_err {max_err}");

    // Rope-on-read source swap: the scratch holds the same K in the same
    // dense logical-block layout, span_ids all zero (no spans) — the run
    // must reproduce the cache-source run exactly (same loads, same math).
    let k_scratch = buf_f16(&device, &k_host);
    let span_ids = buf_u32(&device, &vec![0u32; case.kv_len]);
    let Some(got_ror) = run(ror_consts, &[&k_scratch, &span_ids, &k_buf, &v_buf]) else {
        return;
    };
    let ror_err = got_ror
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert_eq!(ror_err, 0.0, "ROR source swap must be bit-identical");
}

/// Limiter probe for the simdgroup WIDE paged prefill kernel at Gemma 4's
/// global-layer shape (8 q / 2 kv heads, head_dim 512, m=4096, 32-token
/// pages). Prints achieved TFLOP/s plus the pipeline's occupancy facts —
/// the shape the unfused per-head path ran at ~0.55 TFLOP/s on M1 Max and
/// the hd256 classic steel kernel at ~3.
#[test]
fn steel_wide_paged_limiter_bench() {
    let Some(detected) = detect_device() else {
        eprintln!("skip steel_wide_paged_limiter_bench: no metal device");
        return;
    };
    let device = detected.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("cache");

    let case = AttnCase {
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 512,
        kv_len: 4096,
        window: 0,
    };
    let block_size = 32usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;
    let k_buf = buf_f16(&device, &pseudo(101, kv_elems, 1.0));
    let v_buf = buf_f16(&device, &pseudo(103, kv_elems, 1.0));
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let total_q = case.kv_len;
    let q_buf = buf_f16(
        &device,
        &pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0),
    );
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    consts[6] = ConstantValue::uint(6, 128);
    consts.push(ConstantValue::uint(99, 0));
    let tile = scratchy_target_metal::steel_paged::SteelWideTile::of(512, 32).expect("wide bd512");
    let key = PipelineKey::of(
        scratchy_target_metal::steel_paged::SteelWideTile::kernel(
            scratchy_target_metal::tape::lowered::MetalDtype::F16,
        )
        .symbol(),
        [consts.clone(), tile.constants().to_vec()].concat(),
    );
    let pipeline = baked_build(&cache, &key).expect("pipeline");

    let max_threads = pipeline.maxTotalThreadsPerThreadgroup();
    let tew = pipeline.threadExecutionWidth();
    let smem = pipeline.staticThreadgroupMemoryLength();
    eprintln!(
        "OCCUPANCY: maxTotalThreadsPerThreadgroup={max_threads} threadExecutionWidth={tew} \
         staticThreadgroupMemoryLength={smem}B (kernel launches 512 threads / 16 simdgroups)"
    );

    let nq_blocks = total_q.div_ceil(32);
    let run = |iters: usize| -> bool {
        for _ in 0..iters {
            if !common::dispatch_threadgroups(
                &device,
                &pipeline,
                &[
                    &out_buf,
                    &q_buf,
                    &cu_seqlens,
                    &seq_used,
                    &bt_buf,
                    &k_tab,
                    &v_tab,
                    &k_buf,
                    &v_buf,
                ],
                MTLSize {
                    width: nq_blocks,
                    height: case.num_q_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 512,
                    height: 1,
                    depth: 1,
                },
            ) {
                return false;
            }
        }
        true
    };

    if !run(3) {
        return;
    } // warmup
    let iters = 20usize;
    let t = std::time::Instant::now();
    run(iters);
    let secs = t.elapsed().as_secs_f64();

    // causal self-attention, one layer, all heads:
    // QK^T and A·V each do (m*m/2) causal pairs * head_dim MACs; 2 matmuls, 2 flop/MAC.
    let m = case.kv_len as f64;
    let flop_per_call = 2.0 * 2.0 * (m * m / 2.0) * case.head_dim as f64 * case.num_q_heads as f64;
    let tflops = flop_per_call * iters as f64 / secs / 1e12;
    let ms = secs * 1000.0 / iters as f64;
    eprintln!(
        "BENCH steel wide bd512 m={} {}q/{}kv: {ms:.3} ms/call, {tflops:.2} TFLOP/s  \
         [unfused hd512 path ~0.55, classic steel paged 0.81 at hd128 on M1 Max]",
        case.kv_len, case.num_q_heads, case.num_kv_heads
    );
}

/// Limiter probe for the steel paged prefill kernel at a realistic Llama-3.2-3B
/// shape (24 q / 8 kv heads, head_dim 128, m=4096). Prints achieved TFLOP/s
/// (vs the ~9 the 4-bit GEMM gets on the same GPU) plus the compiled pipeline's
/// occupancy facts (max threads, smem) so we can tell saturation from starvation.
#[test]
fn steel_paged_limiter_bench() {
    let Some(detected) = detect_device() else {
        eprintln!("skip steel_paged_limiter_bench: no metal device");
        return;
    };
    let device = detected.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("cache");

    let case = AttnCase {
        num_q_heads: 24,
        num_kv_heads: 8,
        head_dim: 128,
        kv_len: 4096,
        window: 0,
    };
    let block_size = 16usize;
    let num_blocks = case.kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;
    let k_buf = buf_f16(&device, &pseudo(101, kv_elems, 1.0));
    let v_buf = buf_f16(&device, &pseudo(103, kv_elems, 1.0));
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let block_table: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let total_q = case.kv_len;
    let q_buf = buf_f16(
        &device,
        &pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0),
    );
    let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[case.kv_len as u32]);

    let mut consts = attn_constants(&case, block_size, num_blocks);
    consts[6] = ConstantValue::uint(6, 128);
    consts.push(ConstantValue::uint(99, 0));
    let key = PipelineKey::new(
        "attention_steel_paged",
        "attention_steel_paged_f16_bq32_bk32_bd128_wm4_wn1_bs16",
        consts,
    );
    let pipeline = baked_build(&cache, &key).expect("pipeline");

    let max_threads = pipeline.maxTotalThreadsPerThreadgroup();
    let tew = pipeline.threadExecutionWidth();
    let smem = pipeline.staticThreadgroupMemoryLength();
    eprintln!(
        "OCCUPANCY: maxTotalThreadsPerThreadgroup={max_threads} threadExecutionWidth={tew} \
         staticThreadgroupMemoryLength={smem}B (kernel launches 128 threads / 4 simdgroups)"
    );

    let nq_blocks = total_q.div_ceil(32);
    let run = |iters: usize| -> bool {
        for _ in 0..iters {
            if !common::dispatch_threadgroups(
                &device,
                &pipeline,
                &[
                    &out_buf,
                    &q_buf,
                    &cu_seqlens,
                    &seq_used,
                    &bt_buf,
                    &k_tab,
                    &v_tab,
                    &k_buf,
                    &v_buf,
                ],
                MTLSize {
                    width: nq_blocks,
                    height: case.num_q_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            ) {
                return false;
            }
        }
        true
    };

    if !run(3) {
        return;
    } // warmup
    let iters = 50usize;
    let t = std::time::Instant::now();
    run(iters);
    let secs = t.elapsed().as_secs_f64();

    // causal self-attention, one layer, all heads:
    // QK^T and A·V each do (m*m/2) causal pairs * head_dim MACs; 2 matmuls, 2 flop/MAC.
    let m = case.kv_len as f64;
    let flop_per_call = 2.0 * 2.0 * (m * m / 2.0) * case.head_dim as f64 * case.num_q_heads as f64;
    let tflops = flop_per_call * iters as f64 / secs / 1e12;
    let ms = secs * 1000.0 / iters as f64;
    eprintln!(
        "BENCH steel bk32 bd128 m={} {}q/{}kv: {ms:.3} ms/call, {tflops:.2} TFLOP/s  [4-bit GEMM ~9 on this GPU]",
        case.kv_len, case.num_q_heads, case.num_kv_heads
    );
}

/// Steel prefill rope-on-read overhead: times the steel paged prefill at a
/// SmolLM-135M-like shape (head_dim 64, gqa 3) in two (+1 optional) configs —
///   (a) ROR OFF              : steel, no re-rope (the baseline)
///   (b) ROR ON (pipelined)   : steel re-ropes each staged K tile on read.
///                              For bd64 this takes the SOFTWARE-PIPELINED
///                              path (double-buffered K, next-block rope
///                              issued before the current block's PV so the
///                              cos_sin loads + rotate overlap the matmul).
///   (c) ROR ON, GQA-folded   : per-kv-head grid re-ropes each K tile ONCE
///                              and fans across the group. OPTIONAL — only
///                              built when STEEL_BENCH_FOLD=1 (the folded
///                              kernel variant is a separate, unbuilt feature;
///                              `get_or_build` on a missing symbol aborts).
/// The ratio (b)/(a) is the spans prefill TTFT overhead this change targets.
/// Every block is flagged unrotated so the full re-rope cost is exercised.
#[test]
fn steel_prefill_rope_on_read_fold_bench() {
    let Some(detected) = detect_device() else {
        eprintln!("skip steel_prefill_rope_on_read_fold_bench: no metal device");
        return;
    };
    let device = detected.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("cache");

    let head_dim = 64usize;
    let num_q_heads = 9usize;
    let num_kv_heads = 3usize;
    let gqa = num_q_heads / num_kv_heads;
    let kv_len = std::env::var("STEEL_BENCH_M")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096usize);
    let rot_dim = 64usize;
    let pair_off = 32usize;
    let block_size = 16usize;
    let num_blocks = kv_len.div_ceil(block_size);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let kv_elems = num_blocks * num_kv_heads * block_size * head_dim;

    let k_buf = buf_f16(&device, &pseudo(401, kv_elems, 1.0));
    let v_buf = buf_f16(&device, &pseudo(403, kv_elems, 1.0));
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    // Flagged (bit 31 set) → every block re-roped on read = the real span cost.
    let bt_flagged: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &bt_flagged);
    let total_q = kv_len;
    let q_buf = buf_f16(&device, &pseudo(409, total_q * num_q_heads * head_dim, 1.0));
    let out_buf = buf_zero(&device, total_q * num_q_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);
    let cos_sin = buf_f16(&device, &build_cos_sin(kv_len, rot_dim));

    let base_consts = || {
        vec![
            ConstantValue::uint(0, head_dim as u32),
            ConstantValue::uint(1, num_q_heads as u32),
            ConstantValue::uint(2, num_kv_heads as u32),
            ConstantValue::float(3, scale),
            ConstantValue::uint(4, block_size as u32),
            ConstantValue::uint(5, num_blocks as u32),
            ConstantValue::uint(6, 128),
            ConstantValue::int(7, 0),
            ConstantValue::uint(99, 0),
        ]
    };
    let ror_consts = || {
        let mut c = base_consts();
        c.push(ConstantValue::uint(8, rot_dim as u32));
        c.push(ConstantValue::uint(9, pair_off as u32));
        c.push(ConstantValue::uint(10, 1));
        c
    };
    let off_pipe = baked_build(
        &cache,
        &PipelineKey::new(
            "attention_steel_paged",
            "attention_steel_paged_f16_bq32_bk16_bd64_wm4_wn1_bs16",
            base_consts(),
        ),
    )
    .expect("off pipe");
    let on_unfolded_pipe = baked_build(
        &cache,
        &PipelineKey::new(
            "attention_steel_paged",
            "attention_steel_paged_f16_bq32_bk16_bd64_wm4_wn1_bs16",
            ror_consts(),
        ),
    )
    .expect("on unfolded pipe");
    // GQA-folded variant is a separate, not-yet-built kernel; building a
    // missing symbol aborts inside Metal, so this is opt-in.
    let on_folded_pipe = if std::env::var("STEEL_BENCH_FOLD").is_ok() {
        Some(
            baked_build(
                &cache,
                &PipelineKey::new(
                    "attention_steel_paged",
                    "attention_steel_paged_ror_fold_f16_bq32_bk16_bd64_wm4_wn1_bs16",
                    ror_consts(),
                ),
            )
            .expect("on folded pipe"),
        )
    } else {
        None
    };

    let nq_blocks = total_q.div_ceil(32);
    let run = |pipeline: &common::Pipeline, grid_y: usize, iters: usize| -> bool {
        for _ in 0..iters {
            if !common::dispatch_threadgroups(
                &device,
                pipeline,
                &[
                    &out_buf,
                    &q_buf,
                    &cu_seqlens,
                    &seq_used,
                    &bt_buf,
                    &k_tab,
                    &v_tab,
                    &cos_sin,
                    &k_buf,
                    &v_buf,
                ],
                MTLSize {
                    width: nq_blocks,
                    height: grid_y,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            ) {
                return false;
            }
        }
        true
    };

    // Warmup.
    if !run(&off_pipe, num_q_heads, 3) {
        return;
    }
    run(&on_unfolded_pipe, num_q_heads, 3);
    if let Some(p) = &on_folded_pipe {
        run(p, num_kv_heads, 3);
    }

    let iters = 50usize;
    let time = |pipe: &common::Pipeline, grid_y: usize| {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            run(pipe, grid_y, iters);
            best = best.min(t.elapsed().as_secs_f64() / iters as f64);
        }
        best
    };
    let off = time(&off_pipe, num_q_heads);
    let on_unf = time(&on_unfolded_pipe, num_q_heads);
    let on_fold = on_folded_pipe.as_ref().map(|p| time(p, num_kv_heads));
    eprintln!(
        "BENCH steel prefill ROR hd{head_dim} {num_q_heads}q/{num_kv_heads}kv (gqa{gqa}) m={kv_len}:\n\
         \x20  OFF (baseline)         {:.3} ms/call\n\
         \x20  ON pipelined           {:.3} ms/call  ratio {:.4}x\n\
         \x20  ON gqa-folded          {}",
        off * 1e3,
        on_unf * 1e3,
        on_unf / off,
        match on_fold {
            Some(f) => format!("{:.3} ms/call  ratio {:.4}x", f * 1e3, f / off),
            None => "(set STEEL_BENCH_FOLD=1; folded kernel not built)".to_string(),
        },
    );
}

#[test]
fn attention_window_disabled_matches_causal_ref() {
    run_window_case(AttnCase {
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        kv_len: 50,
        window: 0,
    });
}

#[test]
fn attention_window_masks_old_keys() {
    // window smaller than kv_len: the mask actively drops keys.
    run_window_case(AttnCase {
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        kv_len: 50,
        window: 8,
    });
}

#[test]
fn attention_window_gemma4_sliding_geometry() {
    // Gemma4 sliding-layer geometry: 16 q-heads, 8 kv-heads, head_dim
    // 256, window 1024 — with kv_len > window so the mask is active.
    run_window_case(AttnCase {
        num_q_heads: 16,
        num_kv_heads: 8,
        head_dim: 256,
        kv_len: 1100,
        window: 1024,
    });
}

#[test]
fn rmsnorm_unit_f16_matches_cpu() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();

    // Gemma4 v_norm shapes: rows = T*kv_heads, width = head_dim.
    let (rows, width) = (24usize, 256usize);
    let eps = 1e-6f32;
    let x = pseudo(31, rows * width, 2.0);

    let constants = RmsNormConstants {
        bucket_m: BucketM(rows as u32),
        q_size: QSize(width as u32),
        rms_norm_eps: RmsNormEps(eps),
        weight_offset: 0.0,
    };
    let pipeline = baked_pipeline(
        &device,
        "rmsnorm",
        "rmsnorm_unit_f16_specialized",
        constants.into(),
    )
    .expect("rmsnorm_unit pipeline");
    let in_buf = buf_f16(&device, &x);
    let out_buf = buf_zero(&device, rows * width * 2);

    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[&out_buf, &in_buf],
        MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: scratchy_target_metal::tape::kernel_constants::norm_threads(QSize(width as u32))
                as usize,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    let got = read_f16(&out_buf, rows * width);
    let mut max_err = 0f32;
    for r in 0..rows {
        let row: Vec<f32> = (0..width)
            .map(|i| f16::from_f32(x[r * width + i]).to_f32())
            .collect();
        let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let rms = (ms + eps).sqrt();
        for i in 0..width {
            let want = row[i] / rms;
            max_err = max_err.max((got[r * width + i] - want).abs());
        }
    }
    assert!(max_err < 5e-3, "rmsnorm_unit max_err {max_err}");
}

/// A per-head norm's rows, narrower than [`NORM_THREADS`], run on `norm_threads(width)` threads:
/// every count covering the row sums it in the same order (a thread holds at most one element,
/// the extra tree levels add zeros), so the outputs are the 1024-thread ones bit for bit, in both
/// activation types. A sub-covering count sums its share sequentially in a thread, which reorders
/// the sum — but WHETHER that shows in the f16 bits is codegen, not a kernel property: on M1 Max
/// the unit kernel's ragged ≤3-element share compiles to the tree's own association (nothing
/// differs below covering/8 at width 80), while the weighted symbol's does not. So the
/// demonstration asserts that a sub-covering count reorders the sum SOMEWHERE for each symbol —
/// the covering invariance above is not vacuous — not that it does at every width.
#[test]
fn rmsnorm_narrow_rows_sum_alike_at_every_covering_threadgroup() {
    use scratchy_target_metal::tape::kernel_constants::{NORM_THREADS, norm_threads};
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let raw = |data: &[u16]| {
        let buf = device
            .newBufferWithLength_options(data.len() * 2, MTLResourceOptions::StorageModeShared)
            .expect("newBuffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buf.contents().as_ptr() as *mut u8,
                data.len() * 2,
            )
        };
        buf
    };
    let f16_bits = |v: f32| f16::from_f32(v).to_bits();
    let bf16_bits = |v: f32| half::bf16::from_f32(v).to_bits();
    for (act, bits) in [
        ("f16", &f16_bits as &dyn Fn(f32) -> u16),
        ("bf16", &bf16_bits),
    ] {
        let symbols = [
            format!("rmsnorm_{act}_s_{act}_specialized"),
            format!("rmsnorm_unit_{act}_specialized"),
        ];
        // Whether a sub-covering count's reordered sum shows in the f16 bits, per symbol,
        // across every width — see the test's doc.
        let mut saw_reordered_sum = [false; 2];
        for width in [256usize, 128, 80] {
            // Enough rows that a different sum order shows through the outputs' rounding.
            let rows = 4096;
            let x: Vec<u16> = pseudo(43 + width as u64, rows * width, 3.0)
                .into_iter()
                .map(bits)
                .collect();
            let gain: Vec<u16> = pseudo(47, width, 0.5).into_iter().map(bits).collect();
            let (in_buf, gain_buf) = (raw(&x), raw(&gain));
            let run = |symbol: &str, threads: u32| {
                let constants = RmsNormConstants {
                    bucket_m: BucketM(rows as u32),
                    q_size: QSize(width as u32),
                    rms_norm_eps: RmsNormEps(1e-6),
                    weight_offset: 1.0,
                };
                let mut constants: Vec<ConstantValue> = constants.into();
                constants.retain(|c| c.index != 4);
                constants.push(ConstantValue::uint(4, threads));
                let pipeline = baked_pipeline(&device, "rmsnorm", symbol, constants).expect(symbol);
                let out_buf = buf_zero(&device, rows * width * 2);
                let size = |width| MTLSize {
                    width,
                    height: 1,
                    depth: 1,
                };
                let buffers = [&out_buf, &in_buf, &gain_buf];
                let ran = common::dispatch_threadgroups(
                    &device,
                    &pipeline,
                    &buffers,
                    size(rows),
                    size(threads as usize),
                );
                let out = out_buf.contents().as_ptr() as *const u16;
                ran.then(|| unsafe { std::slice::from_raw_parts(out, rows * width) }.to_vec())
            };
            for (sym_i, symbol) in symbols.iter().enumerate() {
                let Some(want) = run(symbol, NORM_THREADS) else {
                    return;
                };
                let covering = norm_threads(QSize(width as u32));
                for threads in [covering, 2 * covering, 512] {
                    let got = run(symbol, threads).expect("ran");
                    assert_eq!(got, want, "{symbol} width {width} at {threads} threads");
                }
                // f16's 10 mantissa bits show a reordered sum; bf16's 7 hide nearly all of it.
                if act == "f16" {
                    for div in [2u32, 4, 8] {
                        let sub = run(symbol, covering / div).expect("ran");
                        if sub.iter().zip(&want).any(|(a, b)| a != b) {
                            saw_reordered_sum[sym_i] = true;
                        }
                    }
                }
            }
        }
        if act == "f16" {
            for (sym_i, symbol) in symbols.iter().enumerate() {
                assert!(
                    saw_reordered_sum[sym_i],
                    "{symbol}: no sub-covering thread count reordered any f16 sum — \
                     the covering invariance above would be vacuous"
                );
            }
        }
    }
}

#[test]
fn scalar_weight_mul_f16_matches_cpu() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();

    let n = 3840usize;
    let scalar = 0.937f32; // a plausible layer_scalar value
    let x = pseudo(37, n, 3.0);
    let pipeline = baked_pipeline(
        &device,
        "elementwise",
        "scalar_weight_mul_f16_specialized",
        Vec::new(),
    )
    .expect("scalar_weight_mul pipeline");
    let in_buf = buf_f16(&device, &x);
    let w_buf = buf_f16(&device, &[scalar]);
    let out_buf = buf_zero(&device, n * 2);
    dispatch_1d(&device, &pipeline, &[&out_buf, &in_buf, &w_buf], n);

    let got = read_f16(&out_buf, n);
    let w = f16::from_f32(scalar).to_f32();
    let mut max_err = 0f32;
    for i in 0..n {
        let want = f16::from_f32(x[i]).to_f32() * w;
        max_err = max_err.max((got[i] - want).abs());
    }
    assert!(max_err < 5e-3, "scalar_weight_mul max_err {max_err}");
}

/// The rest of `elementwise.metal`'s f16 kernels (the O2 models run them bf16): the in-place
/// residual add, the projection bias, and the scalar multiply, which writes nothing past the
/// elements it bakes.
#[test]
fn elementwise_f16_kernels_match_cpu() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let half = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| f16::from_f32(x).to_f32()).collect() };
    let check = |what: &str, got: &[f32], want: &[f32]| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 2e-3 * w.abs().max(1.0),
                "{what}[{i}]: {g} vs {w}"
            );
        }
    };
    let (n, cols) = (3072usize, 768usize);
    let (x, y) = (pseudo(41, n, 4.0), pseudo(43, n, 4.0));

    let add = baked_pipeline(
        &device,
        "elementwise",
        "residual_add_f16_specialized",
        Vec::new(),
    )
    .expect("residual_add pipeline");
    let (res, delta) = (buf_f16(&device, &x), buf_f16(&device, &y));
    dispatch_1d(&device, &add, &[&res, &delta], n);
    let want: Vec<f32> = half(&x).iter().zip(half(&y)).map(|(a, b)| a + b).collect();
    check("residual_add", &read_f16(&res, n), &half(&want));

    let bias_add = baked_pipeline(
        &device,
        "elementwise",
        "bias_add_f16_specialized",
        vec![ConstantValue::uint(0, cols as u32)],
    )
    .expect("bias_add pipeline");
    let (input, bias, out) = (
        buf_f16(&device, &x),
        buf_f16(&device, &y[..cols]),
        buf_zero(&device, n * 2),
    );
    dispatch_1d(&device, &bias_add, &[&input, &bias, &out], n);
    let (hx, hb) = (half(&x), half(&y[..cols]));
    let want: Vec<f32> = (0..n).map(|i| hx[i] + hb[i % cols]).collect();
    check("bias_add", &read_f16(&out, n), &half(&want));

    let (elements, scale) = (1000usize, 0.0625f32);
    let constants = ScalarMulConstants {
        scale,
        elements: ElementCount(elements as u32),
    };
    let scalar_mul = baked_pipeline(
        &device,
        "elementwise",
        "scalar_mul_f16_specialized",
        constants.into(),
    )
    .expect("scalar_mul pipeline");
    let (input, out) = (buf_f16(&device, &x), buf_f16(&device, &vec![9.0; 1024]));
    dispatch_1d(&device, &scalar_mul, &[&out, &input], elements);
    let got = read_f16(&out, 1024);
    let want: Vec<f32> = half(&x[..elements]).iter().map(|v| v * scale).collect();
    check("scalar_mul", &got[..elements], &half(&want));
    assert!(
        got[elements..].iter().all(|&g| g == 9.0),
        "scalar_mul wrote past its elements"
    );
}

// ── Rope-on-read (spans / position-independent KV) parity ────────────
//
// Span (relocatable) K is stored UNROTATED; the decode kernel re-ropes
// each cached K to the reader's own position on read. This proves the
// read-path rotation in the REAL kernel == a fresh CPU rope at the same
// position — the only correctness oracle the spans handoff trusts (a
// mocked rotation can't catch a fn-const / shuffle-pairing bug).
// Parameterized over the rope pairings:
//   * full NeoX   (sliding hd256): the halves, off = rot_dim/2, every dim rotates
//   * proportional (global hd512): the halves, off = head_dim/2 > rot_dim/2, only
//     the first rot_dim/2 of each half rotate; the rest pass through.
//   * adjacent lanes (interleaved, Command R): pairs (2i, 2i+1).

struct RopeCase {
    name: &'static str,
    head_dim: usize,
    rot_dim: usize,
    pairs: Pairs,
    num_heads: usize,
    kv_len: usize,
}

/// A rope's lane pairing as the kernels take it (`rope_pairs.h`): pair `i`, `i` below half the
/// rotary width, is lanes `at + i · step` and `at + i · step + off`, `at` the lane its rot window
/// starts at.
#[derive(Clone, Copy)]
struct Pairs {
    step: usize,
    off: usize,
    at: usize,
}

impl Pairs {
    /// This pairing over a rot window starting at lane `at`.
    const fn at(self, at: usize) -> Self {
        Self { at, ..self }
    }
}

/// The halves (NeoX): lane `i` with lane `i + off`.
const fn halves(off: usize) -> Pairs {
    Pairs {
        step: 1,
        off,
        at: 0,
    }
}

/// Adjacent lanes `(2i, 2i + 1)` (interleaved).
const ADJACENT: Pairs = Pairs {
    step: 2,
    off: 1,
    at: 0,
};

/// CPU rope on one K vector at `pos`, matching `rope_append` and the
/// kernels' rope on read EXACTLY: pair `i` (rotary index `i` in `[0, half)`)
/// rotates lanes `at + i·step` and `at + i·step + off`; every other lane passes through
/// (proportional rope, a partial rot window, the lanes before a window's start).
fn cpu_rope_k(k: &mut [f32], rot_dim: usize, pairs: Pairs, pos: usize, cos_sin: &[f32]) {
    let half = rot_dim / 2;
    let base = pos * rot_dim;
    for i in 0..half {
        let c = cos_sin[base + i];
        let s = cos_sin[base + half + i];
        let a = pairs.at + i * pairs.step;
        let b = a + pairs.off;
        let (x0, x1) = (k[a], k[b]);
        k[a] = x0 * c - x1 * s;
        k[b] = x1 * c + x0 * s;
    }
}

fn run_rope_on_read_case(case: RopeCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let RopeCase {
        name,
        head_dim,
        rot_dim,
        pairs,
        num_heads,
        kv_len,
    } = case;
    let block_size = 16usize;
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Stored (UNROTATED) K + V, plus f16-rounded host copies for the ref.
    let k_host = pseudo(101, kv_elems, 1.0);
    let v_host = pseudo(103, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // cos_sin (f16-rounded so the CPU rope matches the kernel's reads).
    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → rope-on-read for every key. The
    // flag rides in block_table bit 31 (identity ids | 0x8000_0000).
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_heads as u32),
        ConstantValue::uint(2, num_heads as u32), // group=1 (rotation is per-KV-head)
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32), // max_blocks_per_seq
        ConstantValue::uint(6, 0),                 // BPC=0 single-buffer fast path
        ConstantValue::int(7, 0),                  // window disabled
        ConstantValue::uint(8, rot_dim as u32),    // ATTN_ROT_DIM
        ConstantValue::uint(9, pairs.off as u32),  // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32),  // ATTN_ROT_AT
        ConstantValue::uint(10, 1),                // ATTN_ROPE_ON_READ
    ];
    let key = PipelineKey::new(
        "attention",
        "attention_via_cache_v2_f16_specialized",
        consts,
    );
    let pipeline = baked_build(&cache, &key).expect("decode rope-on-read pipeline");

    // Decode: one query at q_abs = kv_len-1.
    let q_host = pseudo(107, num_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, num_heads * head_dim * 2);
    let seq_used = buf_u32(&device, &[kv_len as u32]);

    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &cos_sin_buf,
            &k_buf,
            &v_buf,
        ],
        MTLSize {
            width: 1,
            height: num_heads,
            depth: 1,
        },
        MTLSize {
            width: 1024,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, num_heads * head_dim);

    // Reference: rope each cached K at its position (= token index), then
    // run plain causal attention — the "fresh rope at the reuse position".
    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let want = attn_ref(
        &q_r,
        &k_rot,
        &v_r,
        &case_ref,
        block_size,
        &[kv_len - 1],
        scale,
    );

    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "rope-on-read {name} decode max_err {max_err}"
    );

    // ── prefill (register-path): all kv_len queries at q_abs = row ──
    // Same unrotated cache + flags; the register prefill kernel must
    // rope-on-read identically to decode.
    {
        let total_q = kv_len;
        let pf_consts = vec![
            ConstantValue::uint(0, head_dim as u32),
            ConstantValue::uint(1, num_heads as u32),
            ConstantValue::uint(2, num_heads as u32),
            ConstantValue::float(3, scale),
            ConstantValue::uint(4, block_size as u32),
            ConstantValue::uint(5, num_blocks as u32),
            ConstantValue::uint(6, 0),
            ConstantValue::int(7, 0),
            ConstantValue::uint(8, rot_dim as u32),
            ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
            ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
            ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
            ConstantValue::uint(10, 1),
        ];
        let pf_key = PipelineKey::new(
            "attention",
            "attention_prefill_sdpa_v2_paged_f16_specialized",
            pf_consts,
        );
        let pf_pipeline = baked_build(&cache, &pf_key).expect("prefill rope-on-read pipeline");

        let q_pf = pseudo(109, total_q * num_heads * head_dim, 1.0);
        let q_pf_buf = buf_f16(&device, &q_pf);
        let q_pf_r: Vec<f32> = q_pf.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let out_pf = buf_zero(&device, total_q * num_heads * head_dim * 2);
        let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
        let seq_used_pf = buf_u32(&device, &[kv_len as u32]);
        // Per-token span labels at buffer(8): the kernel reads span_ids under
        // ATTN_ROR. All-zero = no span (attend everything); without it the
        // kernel reads whatever is bound there as labels and empties its
        // attention loop (all-zero output).
        let span_ids_pf = buf_u32(&device, &vec![0u32; kv_len]);

        if !common::dispatch_threadgroups(
            &device,
            &pf_pipeline,
            &[
                &out_pf,
                &q_pf_buf,
                &cu_seqlens,
                &seq_used_pf,
                &bt_buf,
                &k_tab,
                &v_tab,
                &cos_sin_buf,
                &span_ids_pf,
                &k_buf,
                &v_buf,
            ],
            MTLSize {
                width: num_heads,
                height: total_q,
                depth: 1,
            },
            MTLSize {
                width: 1024,
                height: 1,
                depth: 1,
            },
        ) {
            return;
        }
        let got_pf = read_f16(&out_pf, total_q * num_heads * head_dim);

        let positions: Vec<usize> = (0..total_q).collect();
        let want_pf = attn_ref(
            &q_pf_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale,
        );
        let max_err_pf = got_pf
            .iter()
            .zip(&want_pf)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err_pf < 2e-2,
            "rope-on-read {name} prefill max_err {max_err_pf}"
        );
    }
}

#[test]
fn rope_on_read_decode_full_neox_hd256() {
    // gemma4 sliding-layer geometry: full NeoX, pair_off = rot_dim/2.
    run_rope_on_read_case(RopeCase {
        name: "full-neox-hd256",
        head_dim: 256,
        rot_dim: 256,
        pairs: halves(128),
        num_heads: 2,
        kv_len: 40,
    });
}

#[test]
fn rope_on_read_decode_proportional_hd512() {
    // gemma4 global-layer geometry: proportional rope, pair_off =
    // head_dim/2 > rot_dim/2; dims [64,256) and [320,512) pass through.
    run_rope_on_read_case(RopeCase {
        name: "proportional-hd512",
        head_dim: 512,
        rot_dim: 128,
        pairs: halves(256),
        num_heads: 2,
        kv_len: 40,
    });
}

#[test]
fn rope_on_read_decode_full_neox_hd128() {
    // Llama-class full rope; kv_len 33 spans 3 blocks (non-aligned tail).
    run_rope_on_read_case(RopeCase {
        name: "full-neox-hd128",
        head_dim: 128,
        rot_dim: 128,
        pairs: halves(64),
        num_heads: 4,
        kv_len: 33,
    });
}

/// Command R's interleaved rope: adjacent lanes `(2i, 2i+1)`. Every lane rotated, each pair in
/// one lane's slice (hd 128: 4 lanes a slice), or straddling two slices (hd 32 and 96: 1 and 3),
/// and a partial rot window whose upper lanes pass through.
#[test]
fn rope_on_read_decode_adjacent() {
    for (head_dim, rot_dim) in [(128, 128), (128, 64), (32, 32), (96, 96)] {
        run_rope_on_read_case(RopeCase {
            name: "adjacent",
            head_dim,
            rot_dim,
            pairs: ADJACENT,
            num_heads: 4,
            kv_len: 33,
        });
    }
}

/// A rot window of the head's trailing lanes (a latent row's rotated key): the decode re-ropes the
/// lanes from its start, the halves a slice's whole side (hd 128: 4 lanes a slice), adjacent lanes
/// in one slice, or straddling two (hd 96: 3 a slice), and passes the leading lanes through.
#[test]
fn rope_on_read_decode_trailing_window() {
    for (head_dim, rot_dim, pairs) in [
        (128, 64, halves(32).at(64)),
        (128, 64, ADJACENT.at(64)),
        (96, 32, ADJACENT.at(64)),
    ] {
        run_rope_on_read_case(RopeCase {
            name: "trailing-window",
            head_dim,
            rot_dim,
            pairs,
            num_heads: 4,
            kv_len: 33,
        });
    }
}

/// gqa_shared (global-prefill) rope-on-read: K is staged through smem and
/// rotated IN smem (not the register/shuffle path). Needs real GQA
/// (2 <= gqa <= 32). Proves the in-smem rotation == fresh CPU rope.
struct GqaRopeCase {
    name: &'static str,
    head_dim: usize,
    rot_dim: usize,
    pairs: Pairs,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_len: usize,
}

fn run_rope_on_read_gqa_shared_case(case: GqaRopeCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let GqaRopeCase {
        name,
        head_dim,
        rot_dim,
        pairs,
        num_q_heads,
        num_kv_heads,
        kv_len,
    } = case;
    let block_size = 16usize; // gqa_shared: one sub-stage (block_size <= 16)
    let gqa = num_q_heads / num_kv_heads;
    assert!((2..=32).contains(&gqa), "gqa_shared needs 2..=32");
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_kv_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_host = pseudo(211, kv_elems, 1.0);
    let v_host = pseudo(213, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → flag in block_table bit 31.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let total_q = kv_len;
    let q_host = pseudo(217, total_q * num_q_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * num_q_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);

    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_q_heads as u32),
        ConstantValue::uint(2, num_kv_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 0),
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
    ];
    let key = PipelineKey::new(
        "attention",
        "attention_prefill_sdpa_gqa_shared_f16_specialized",
        consts,
    );
    let pipeline = baked_build(&cache, &key).expect("gqa_shared rope-on-read pipeline");

    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &cos_sin_buf,
            &k_buf,
            &v_buf,
        ],
        MTLSize {
            width: num_kv_heads,
            height: total_q,
            depth: 1,
        },
        MTLSize {
            width: 32 * gqa,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, total_q * num_q_heads * head_dim);

    // Reference: rope each cached K (per kv-head) at its position.
    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_kv_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads,
        num_kv_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "rope-on-read gqa_shared {name} max_err {max_err}"
    );
}

#[test]
fn rope_on_read_gqa_shared_full_neox_hd256() {
    run_rope_on_read_gqa_shared_case(GqaRopeCase {
        name: "full-neox-hd256",
        head_dim: 256,
        rot_dim: 256,
        pairs: halves(128),
        num_q_heads: 8,
        num_kv_heads: 4,
        kv_len: 40,
    });
}

#[test]
fn rope_on_read_gqa_shared_proportional_hd512() {
    // gemma4 global-prefill geometry: 16:1 GQA, proportional rope.
    run_rope_on_read_gqa_shared_case(GqaRopeCase {
        name: "proportional-hd512",
        head_dim: 512,
        rot_dim: 128,
        pairs: halves(256),
        num_q_heads: 16,
        num_kv_heads: 1,
        kv_len: 40,
    });
}

/// Adjacent lanes rotated in smem.
#[test]
fn rope_on_read_gqa_shared_adjacent_hd256() {
    run_rope_on_read_gqa_shared_case(GqaRopeCase {
        name: "adjacent-hd256",
        head_dim: 256,
        rot_dim: 256,
        pairs: ADJACENT,
        num_q_heads: 8,
        num_kv_heads: 4,
        kv_len: 40,
    });
}

/// A trailing rot window rotated in smem, the halves and adjacent lanes.
#[test]
fn rope_on_read_gqa_shared_trailing_window_hd256() {
    for pairs in [halves(32).at(192), ADJACENT.at(192)] {
        run_rope_on_read_gqa_shared_case(GqaRopeCase {
            name: "trailing-window-hd256",
            head_dim: 256,
            rot_dim: 64,
            pairs,
            num_q_heads: 8,
            num_kv_heads: 4,
            kv_len: 40,
        });
    }
}

/// gqa_shared ROPE-ONCE-TO-SCRATCH rope-on-read: K is roped ONCE into a dense
/// logical-block-indexed scratch by `rope_once_gqa_shared_*` (pass 1), then the
/// gqa_shared attention reads PRE-ROPED K from the scratch at buffer 7 with
/// ATTN_K_SCRATCH (slot 11) set and NO per-tile smem rotation (pass 2). This is
/// the gqa_shared twin of `run_rope_on_read_steel_gqa_case`. Proves the two-pass
/// flow == fresh CPU rope, at the gemma4 global geometry (hd 512, gqa 16,
/// proportional rope, page-unified block_size 32).
struct GqaScratchRopeCase {
    name: &'static str,
    head_dim: usize,
    rot_dim: usize,
    pairs: Pairs,
    num_q_heads: usize,
    num_kv_heads: usize,
    block_size: usize,
    kv_len: usize,
}

fn run_rope_once_gqa_shared_case(case: GqaScratchRopeCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let GqaScratchRopeCase {
        name,
        head_dim,
        rot_dim,
        pairs,
        num_q_heads,
        num_kv_heads,
        block_size,
        kv_len,
    } = case;
    let gqa = num_q_heads / num_kv_heads;
    assert!((8..=32).contains(&gqa), "gqa_shared rope-once needs 8..=32");
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_kv_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_host = pseudo(311, kv_elems, 1.0);
    let v_host = pseudo(313, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → bit 31 in block_table.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let total_q = kv_len;
    let q_host = pseudo(317, total_q * num_q_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * num_q_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);
    // Dense pre-roped K scratch, logical-block indexed (same per-block strides
    // as the cache). f16 → 2 B/elem.
    let scratch_buf = buf_zero(&device, kv_elems * 2);

    // BLOCKS_PER_CHUNK 0 (single chunk) — the kernel's `== 0` fast path.
    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_q_heads as u32),
        ConstantValue::uint(2, num_kv_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 0),
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
        ConstantValue::uint(11, 1), // ATTN_K_SCRATCH
    ];
    let rope_key = PipelineKey::new(
        "attention",
        "rope_once_gqa_shared_f16_specialized",
        consts.clone(),
    );
    let attn_key = PipelineKey::new(
        "attention",
        "attention_prefill_sdpa_gqa_shared_f16_specialized",
        consts,
    );
    let rope_pipe = baked_build(&cache, &rope_key).expect("rope_once_gqa_shared");
    let attn_pipe = baked_build(&cache, &attn_key).expect("gqa_shared scratch attn");

    // ── Pass 1: rope K ONCE into the scratch (k_buf read via k_tab). ──
    // Grid: x = num_kv_heads * block_size * (rot_dim/2), y = num_blocks.
    if !common::dispatch_threadgroups(
        &device,
        &rope_pipe,
        &[
            &scratch_buf,
            &bt_buf,
            &k_tab,
            &seq_used,
            &cos_sin_buf,
            &k_buf,
        ],
        MTLSize {
            width: (num_kv_heads * block_size * (rot_dim / 2)).div_ceil(64),
            height: num_blocks,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    // ── Pass 2: gqa_shared attention reads PRE-ROPED K from the scratch
    // (v_buf via v_tab); pass 1 has fully completed.
    if !common::dispatch_threadgroups(
        &device,
        &attn_pipe,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &scratch_buf,
            &v_buf,
        ],
        MTLSize {
            width: num_kv_heads,
            height: total_q,
            depth: 1,
        },
        MTLSize {
            width: 32 * gqa,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, total_q * num_q_heads * head_dim);

    // Reference: rope each cached K (per kv-head) at its position, then GQA attn.
    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_kv_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads,
        num_kv_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "rope-once gqa_shared {name} max_err {max_err}"
    );
}

#[test]
fn rope_once_gqa_shared_proportional_hd512_gemma4() {
    // gemma4 global-prefill geometry: 16:1 GQA, proportional rope (rot_dim
    // 128, pair_off head_dim/2 = 256), page-unified block_size 32.
    run_rope_once_gqa_shared_case(GqaScratchRopeCase {
        name: "proportional-hd512-bs32",
        head_dim: 512,
        rot_dim: 128,
        pairs: halves(256),
        num_q_heads: 16,
        num_kv_heads: 1,
        block_size: 32,
        kv_len: 70, // spans 3 blocks of 32 (last partial) — exercises the tail
    });
}

#[test]
fn rope_once_gqa_shared_full_neox_hd256() {
    // Full NeoX (rot_dim == head_dim, pair_off = rot_dim/2), block_size 16.
    run_rope_once_gqa_shared_case(GqaScratchRopeCase {
        name: "full-neox-hd256-bs16",
        head_dim: 256,
        rot_dim: 256,
        pairs: halves(128),
        num_q_heads: 8,
        num_kv_heads: 1,
        block_size: 16,
        kv_len: 40,
    });
}

/// Adjacent lanes roped once into the scratch.
#[test]
fn rope_once_gqa_shared_adjacent_hd256() {
    run_rope_once_gqa_shared_case(GqaScratchRopeCase {
        name: "adjacent-hd256-bs16",
        head_dim: 256,
        rot_dim: 256,
        pairs: ADJACENT,
        num_q_heads: 8,
        num_kv_heads: 1,
        block_size: 16,
        kv_len: 40,
    });
}

/// A trailing rot window roped once into the scratch, the halves and adjacent lanes.
#[test]
fn rope_once_gqa_shared_trailing_window_hd256() {
    for pairs in [halves(32).at(192), ADJACENT.at(192)] {
        run_rope_once_gqa_shared_case(GqaScratchRopeCase {
            name: "trailing-window-hd256-bs16",
            head_dim: 256,
            rot_dim: 64,
            pairs,
            num_q_heads: 8,
            num_kv_heads: 1,
            block_size: 16,
            kv_len: 40,
        });
    }
}

/// steel (FA-2 tiled prefill) rope-on-read: K is staged into smem in a
/// transposed tile (K(r,d)=Ks[r+d*LDK]) before the MMA, and a BK-wide
/// tile can span >1 paged block (bk=32, block_size=16) — so the test
/// exercises the kernel's PER-ROW unrotated-flag lookup. block_size is
/// fixed at 16 (the bs16 instantiation). Full NeoX only (steel is not
/// instantiated for hd 512 / proportional).
struct SteelRopeCase {
    name: &'static str,
    head_dim: usize,
    bk: usize,
    rot_dim: usize,
    pairs: Pairs,
    num_heads: usize,
    kv_len: usize,
}

fn run_rope_on_read_steel_case(case: SteelRopeCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let SteelRopeCase {
        name,
        head_dim,
        bk,
        rot_dim,
        pairs,
        num_heads,
        kv_len,
    } = case;
    let block_size = 16usize; // steel bs16 instantiation
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_host = pseudo(311, kv_elems, 1.0);
    let v_host = pseudo(313, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → flag in block_table bit 31.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let total_q = kv_len;
    let q_host = pseudo(317, total_q * num_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * num_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);

    // Rope-once scratch (dense by logical block, same per-block strides as the
    // cache). `rope_once_steel` ropes the cache's K into this; the attention
    // then reads PRE-ROPED K from here at buffer(7) (no per-tile rotation).
    let scratch_buf = buf_zero(&device, kv_elems * 2);

    // BPC >= num_blocks → all blocks in chunk 0 (steel divides by BPC).
    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_heads as u32),
        ConstantValue::uint(2, num_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 128),
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
        ConstantValue::uint(99, 0), // DEBUG_MODE
    ];
    let symbol: &'static str = match (head_dim, bk) {
        (64, 16) => "attention_steel_paged_f16_bq32_bk16_bd64_wm4_wn1_bs16",
        (128, 32) => "attention_steel_paged_f16_bq32_bk32_bd128_wm4_wn1_bs16",
        (256, 16) => "attention_steel_paged_f16_bq32_bk16_bd256_wm4_wn1_bs16",
        _ => panic!("no steel instantiation for hd={head_dim} bk={bk}"),
    };
    // rope-once kernel (same library, head-dim-instantiated alongside the body).
    let rope_sym: &'static str = match head_dim {
        64 => "rope_once_steel_f16_bd64_bs16",
        96 => "rope_once_steel_f16_bd96_bs16",
        128 => "rope_once_steel_f16_bd128_bs16",
        256 => "rope_once_steel_f16_bd256_bs16",
        _ => panic!("no rope_once_steel instantiation for hd={head_dim}"),
    };
    let rope_pipe = baked_build(
        &cache,
        &PipelineKey::new("attention_steel_paged", rope_sym, consts.clone()),
    )
    .expect("rope_once_steel pipeline");
    let key = PipelineKey::new("attention_steel_paged", symbol, consts);
    let pipeline = baked_build(&cache, &key).expect("steel rope-on-read pipeline");

    // ── Pass 1: rope K ONCE into the scratch (k_buf read via k_tab). ──
    // Grid: x = num_heads * block_size * (rot_dim/2), y = num_blocks.
    if !common::dispatch_threadgroups(
        &device,
        &rope_pipe,
        &[
            &scratch_buf,
            &bt_buf,
            &k_tab,
            &seq_used,
            &cos_sin_buf,
            &k_buf,
        ],
        MTLSize {
            width: (num_heads * block_size * (rot_dim / 2)).div_ceil(64),
            height: num_blocks,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    // ── Pass 2: attention reads PRE-ROPED K from the scratch (v_buf via
    // v_tab); pass 1 has fully completed.
    let nq_blocks = total_q.div_ceil(32);
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &scratch_buf,
            &v_buf,
        ],
        MTLSize {
            width: nq_blocks,
            height: num_heads,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, total_q * num_heads * head_dim);

    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "rope-on-read steel {name} max_err {max_err}"
    );
}

#[test]
fn rope_on_read_steel_full_neox_hd128_bk32() {
    // bk=32 spans 2 paged blocks per tile → exercises per-row flag lookup.
    run_rope_on_read_steel_case(SteelRopeCase {
        name: "full-neox-hd128-bk32",
        head_dim: 128,
        bk: 32,
        rot_dim: 128,
        pairs: halves(64),
        num_heads: 8,
        kv_len: 40,
    });
}

/// Adjacent lanes roped once into the steel scratch.
#[test]
fn rope_on_read_steel_adjacent_hd128_bk32() {
    run_rope_on_read_steel_case(SteelRopeCase {
        name: "adjacent-hd128-bk32",
        head_dim: 128,
        bk: 32,
        rot_dim: 128,
        pairs: ADJACENT,
        num_heads: 8,
        kv_len: 40,
    });
}

/// A trailing rot window roped once into the steel scratch, the halves and adjacent lanes.
#[test]
fn rope_on_read_steel_trailing_window_hd128_bk32() {
    for pairs in [halves(32).at(64), ADJACENT.at(64)] {
        run_rope_on_read_steel_case(SteelRopeCase {
            name: "trailing-window-hd128-bk32",
            head_dim: 128,
            bk: 32,
            rot_dim: 64,
            pairs,
            num_heads: 8,
            kv_len: 40,
        });
    }
}

#[test]
fn rope_on_read_steel_full_neox_hd256_bk16() {
    // gemma4 sliding-prefill geometry (hd256 full NeoX), bk=16.
    run_rope_on_read_steel_case(SteelRopeCase {
        name: "full-neox-hd256-bk16",
        head_dim: 256,
        bk: 16,
        rot_dim: 256,
        pairs: halves(128),
        num_heads: 8,
        kv_len: 40,
    });
}

#[test]
fn rope_on_read_steel_full_neox_hd64_bk16() {
    // SmolLM hd64 — the geometry whose double-buffered K footprint fits the
    // 32 KiB threadgroup budget, so this exercises the SOFTWARE-PIPELINED
    // rope path (Ks[2] + next-block rope overlapping the PV matmul).
    // kv_len 40 spans 3 blocks → multi-iteration pipeline + partial tail.
    run_rope_on_read_steel_case(SteelRopeCase {
        name: "full-neox-hd64-bk16",
        head_dim: 64,
        bk: 16,
        rot_dim: 64,
        pairs: halves(32),
        num_heads: 3,
        kv_len: 40,
    });
}

/// steel GQA rope-on-read (rope-once-to-scratch): exercises REAL GQA
/// (2 <= gqa <= 8) through the production simdgroup steel path. With
/// rope-once-to-scratch the GQA fan-out is transparent — `rope_once_steel`
/// ropes K once PER KV-HEAD into the scratch, and the attention reads it for
/// every q-head in the group via `kv_head_idx = q_head_idx / gqa`. A gqa=1
/// test (the cases above) cannot catch a per-kv-head scratch-offset bug; this
/// validates the q→kv head mapping against a fresh CPU rope.
struct SteelGqaRopeCase {
    name: &'static str,
    head_dim: usize,
    bk: usize,
    rot_dim: usize,
    pairs: Pairs,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_len: usize,
}

fn run_rope_on_read_steel_gqa_case(case: SteelGqaRopeCase) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let SteelGqaRopeCase {
        name,
        head_dim,
        bk,
        rot_dim,
        pairs,
        num_q_heads,
        num_kv_heads,
        kv_len,
    } = case;
    let block_size = 16usize; // steel bs16 instantiation
    let gqa = num_q_heads / num_kv_heads;
    assert!((2..=8).contains(&gqa), "steel fold needs 2..=8");
    let num_blocks = kv_len.div_ceil(block_size);
    let kv_elems = num_blocks * num_kv_heads * block_size * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let k_host = pseudo(331, kv_elems, 1.0);
    let v_host = pseudo(337, kv_elems, 1.0);
    let k_buf = buf_f16(&device, &k_host);
    let v_buf = buf_f16(&device, &v_host);
    let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
    let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
    let k_r: Vec<f32> = k_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_r: Vec<f32> = v_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    // Every block flagged unrotated → flag in block_table bit 31.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);

    let total_q = kv_len;
    let q_host = pseudo(339, total_q * num_q_heads * head_dim, 1.0);
    let q_buf = buf_f16(&device, &q_host);
    let q_r: Vec<f32> = q_host.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, total_q * num_q_heads * head_dim * 2);
    let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
    let seq_used = buf_u32(&device, &[kv_len as u32]);

    // Rope-once scratch (dense by logical block; mirrors the cache's per-block
    // strides INCLUDING the num_kv_heads dimension, so a q-head reads its
    // group's roped K via kv_head_idx = q_head_idx / gqa).
    let scratch_buf = buf_zero(&device, kv_elems * 2);

    // BPC >= num_blocks → all blocks in chunk 0 (steel divides by BPC).
    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_q_heads as u32),
        ConstantValue::uint(2, num_kv_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 128),
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32), // ATTN_PAIR_OFF
        ConstantValue::uint(15, pairs.step as u32), // ATTN_PAIR_STEP
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
        ConstantValue::uint(99, 0), // DEBUG_MODE
    ];
    let symbol: &'static str = match (head_dim, bk) {
        (64, 16) => "attention_steel_paged_f16_bq32_bk16_bd64_wm4_wn1_bs16",
        (128, 32) => "attention_steel_paged_f16_bq32_bk32_bd128_wm4_wn1_bs16",
        (256, 16) => "attention_steel_paged_f16_bq32_bk16_bd256_wm4_wn1_bs16",
        _ => panic!("no steel instantiation for hd={head_dim} bk={bk}"),
    };
    let rope_sym: &'static str = match head_dim {
        64 => "rope_once_steel_f16_bd64_bs16",
        96 => "rope_once_steel_f16_bd96_bs16",
        128 => "rope_once_steel_f16_bd128_bs16",
        256 => "rope_once_steel_f16_bd256_bs16",
        _ => panic!("no rope_once_steel instantiation for hd={head_dim}"),
    };
    let rope_pipe = baked_build(
        &cache,
        &PipelineKey::new("attention_steel_paged", rope_sym, consts.clone()),
    )
    .expect("rope_once_steel pipeline");
    let key = PipelineKey::new("attention_steel_paged", symbol, consts);
    let pipeline = baked_build(&cache, &key).expect("steel gqa rope-on-read pipeline");

    // ── Pass 1: rope K ONCE into the scratch (per kv-head; k_buf via k_tab). ──
    if !common::dispatch_threadgroups(
        &device,
        &rope_pipe,
        &[
            &scratch_buf,
            &bt_buf,
            &k_tab,
            &seq_used,
            &cos_sin_buf,
            &k_buf,
        ],
        MTLSize {
            width: (num_kv_heads * block_size * (rot_dim / 2)).div_ceil(64),
            height: num_blocks,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    // ── Pass 2: GQA attention reads PRE-ROPED K from the scratch (v_buf via
    // v_tab); pass 1 has fully completed. Steel grid Y axis is PER-Q-HEAD;
    // the kernel maps kv_head = q_head / gqa.
    let nq_blocks = total_q.div_ceil(32);
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &scratch_buf,
            &v_buf,
        ],
        MTLSize {
            width: nq_blocks,
            height: num_q_heads,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, total_q * num_q_heads * head_dim);

    // Reference: rope each cached K (per kv-head) at its position, then run
    // GQA causal softmax attention (each q_head h attends kv_head h/gqa).
    let mut k_rot = k_r.clone();
    for blk in 0..num_blocks {
        for kvh in 0..num_kv_heads {
            for tib in 0..block_size {
                let tok = blk * block_size + tib;
                if tok >= kv_len {
                    continue;
                }
                let off = ((blk * num_kv_heads + kvh) * block_size + tib) * head_dim;
                cpu_rope_k(
                    &mut k_rot[off..off + head_dim],
                    rot_dim,
                    pairs,
                    tok,
                    &cos_sin_r,
                );
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads,
        num_kv_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let positions: Vec<usize> = (0..total_q).collect();
    let want = attn_ref(&q_r, &k_rot, &v_r, &case_ref, block_size, &positions, scale);
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        max_err < 2e-2,
        "rope-on-read steel-fold {name} max_err {max_err}"
    );
}

#[test]
fn rope_on_read_steel_gqa3_hd64_bk16() {
    // SmolLM-135M geometry: head_dim 64, gqa 3 (the actual spans target).
    // kv_len 40 spans 3 blocks → exercises the partial-tail K-tile too.
    run_rope_on_read_steel_gqa_case(SteelGqaRopeCase {
        name: "gqa3-hd64-bk16",
        head_dim: 64,
        bk: 16,
        rot_dim: 64,
        pairs: halves(32),
        num_q_heads: 9,
        num_kv_heads: 3,
        kv_len: 40,
    });
}

#[test]
fn rope_on_read_steel_gqa4_hd128_bk32() {
    // Llama-3.x-class: head_dim 128, gqa 4, bk=32 (K-tile spans 2 blocks →
    // per-row unrotated-flag lookup inside the once-per-kb rope).
    run_rope_on_read_steel_gqa_case(SteelGqaRopeCase {
        name: "gqa4-hd128-bk32",
        head_dim: 128,
        bk: 32,
        rot_dim: 128,
        pairs: halves(64),
        num_q_heads: 8,
        num_kv_heads: 2,
        kv_len: 40,
    });
}

// ── Write-path (rope_append store-unrotated) round-trip ──────────────
//
// The keystone the read-only tests leave open: prove that rope_append
// actually STORES relocatable K unrotated, and that feeding that exact
// GPU cache through the rope-on-read attention kernel reproduces a fresh
// rope at the reuse position. Also asserts the DEFAULT write path (no
// ROPE_ON_READ const) is byte-correct (still rotates) — the non-spans
// parity guard. hd128, single sequence, identity slot/block; full NeoX, and
// adjacent lanes (the writer and the reader pairing alike).
#[test]
fn rope_append_store_unrotated_then_read_roundtrip() {
    rope_append_roundtrip(128, halves(64));
}

#[test]
fn rope_append_store_unrotated_then_read_roundtrip_adjacent() {
    rope_append_roundtrip(128, ADJACENT);
}

/// A rot window of the head's trailing 64 lanes (a latent row's rotated key), the halves and
/// adjacent lanes: the writer and the reader count the pairs from its start alike.
#[test]
fn rope_append_store_unrotated_then_read_roundtrip_trailing_window() {
    rope_append_roundtrip(64, halves(32).at(64));
    rope_append_roundtrip(64, ADJACENT.at(64));
}

fn rope_append_roundtrip(rot_dim: usize, pairs: Pairs) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let head_dim = 128usize;
    let num_heads = 4usize; // num_q == num_kv (group 1) for rope_append + decode
    let block_size = 16usize;
    let kv_len = 33usize; // 3 blocks, non-aligned tail
    let num_blocks = kv_len.div_ceil(block_size);
    let bpc = 128u32; // chunk 0 (rope_append divides by BPC)

    // Raw (pre-rope) K + V, [token, kv_head, head_dim].
    let k_in = pseudo(401, kv_len * num_heads * head_dim, 1.0);
    let v_in = pseudo(403, kv_len * num_heads * head_dim, 1.0);
    let q_in = pseudo(405, kv_len * num_heads * head_dim, 1.0); // rope_append rotates this in place (unused by us)
    let k_in_r: Vec<f32> = k_in.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let v_in_r: Vec<f32> = v_in.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let cos_sin = build_cos_sin(kv_len, rot_dim);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let cos_sin_r: Vec<f32> = cos_sin.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let positions: Vec<u32> = (0..kv_len as u32).collect();
    let pos_buf = buf_u32(&device, &positions);
    let slot_mapping: Vec<u32> = (0..kv_len as u32).collect(); // identity (plain)
    let slot_buf = buf_u32(&device, &slot_mapping);
    // Spans: slot_mapping with bit 31 set = store K unrotated (write path).
    let slot_flagged: Vec<u32> = (0..kv_len as u32).map(|s| s | 0x8000_0000).collect();
    let slot_buf_flagged = buf_u32(&device, &slot_flagged);

    let cache_elems = num_blocks * num_heads * block_size * head_dim;

    // Dispatch rope_append_f16 into a fresh KV cache. `ror`: Some(1) sets
    // the spans const (store unrotated for slot_mapping bit-31 slots);
    // None omits slot 9 (default rotate-on-write). `slot` carries the
    // bit-31 flags. Returns the stored K cache (f16->f32).
    let run_rope_append = |ror: Option<u32>, slot: &Buffer| -> Vec<f32> {
        let kv_k = buf_zero(&device, cache_elems * 2);
        let kv_v = buf_zero(&device, cache_elems * 2);
        let kv_k_tab = buf_u64(&device, &[kv_k.gpuAddress()]);
        let kv_v_tab = buf_u64(&device, &[kv_v.gpuAddress()]);
        let q_buf = buf_f16(&device, &q_in);
        let k_buf = buf_f16(&device, &k_in);
        let v_buf = buf_f16(&device, &v_in);

        let mut consts = vec![
            ConstantValue::uint(0, head_dim as u32),
            ConstantValue::uint(1, num_heads as u32),
            ConstantValue::uint(2, num_heads as u32),
            ConstantValue::uint(3, rot_dim as u32),
            ConstantValue::uint(4, block_size as u32),
            ConstantValue::uint(5, bpc),
            ConstantValue::uint(6, pairs.off as u32),
            ConstantValue::uint(11, pairs.step as u32),
            ConstantValue::uint(12, pairs.at as u32), // ROPE_ROT_AT
        ];
        if let Some(v) = ror {
            consts.push(ConstantValue::uint(9, v)); // ROPE_ROPE_ON_READ
        }
        let key = PipelineKey::new("rope", "rope_append_f16_specialized", consts);
        let pipeline = baked_build(&cache, &key).expect("rope_append pipeline");

        // kv_k/kv_v are WRITTEN via raw gpuAddress through the chunk tables,
        // so they ride in the dispatch slice to be made resident.
        common::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &cos_sin_buf,
                &pos_buf,
                slot,
                &kv_k_tab,
                &kv_v_tab,
                &kv_k,
                &kv_v,
            ],
            MTLSize {
                width: kv_len,
                height: num_heads,
                depth: 1,
            },
            MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            },
        );
        read_f16(&kv_k, cache_elems)
    };

    // Paged cache index for (token, kv_head, d).
    let cache_idx = |tok: usize, kvh: usize, d: usize| -> usize {
        let blk = tok / block_size;
        let off = tok % block_size;
        ((blk * num_heads + kvh) * block_size + off) * head_dim + d
    };
    // Raw input index for (token, kv_head, d).
    let in_idx =
        |tok: usize, kvh: usize, d: usize| -> usize { (tok * num_heads + kvh) * head_dim + d };

    // (A) store-unrotated: stored cache K == raw input K (no rotation).
    let stored_unrot = run_rope_append(Some(1), &slot_buf_flagged);
    let mut max_a = 0f32;
    for tok in 0..kv_len {
        for kvh in 0..num_heads {
            for d in 0..head_dim {
                let got = stored_unrot[cache_idx(tok, kvh, d)];
                let want = k_in_r[in_idx(tok, kvh, d)];
                max_a = max_a.max((got - want).abs());
            }
        }
    }
    assert!(
        max_a < 1e-3,
        "store-unrotated: cache K != raw input K (max {max_a})"
    );

    // (C) parity: default write (no ROPE_ON_READ const) still ROTATES,
    // byte-correct vs CPU rope at the write position. Plain slot_mapping.
    let stored_rot = run_rope_append(None, &slot_buf);
    let mut max_c = 0f32;
    for tok in 0..kv_len {
        for kvh in 0..num_heads {
            let mut krow: Vec<f32> = (0..head_dim).map(|d| k_in_r[in_idx(tok, kvh, d)]).collect();
            cpu_rope_k(&mut krow, rot_dim, pairs, tok, &cos_sin_r);
            for d in 0..head_dim {
                let got = stored_rot[cache_idx(tok, kvh, d)];
                max_c = max_c.max((got - krow[d]).abs());
            }
        }
    }
    assert!(
        max_c < 2e-2,
        "default rope_append drifted from rotate-on-write (max {max_c})"
    );

    // (B) round-trip: feed the UNROTATED cache through rope-on-read decode
    // attention; must match attn_ref over CPU-re-roped raw K at pos = key.
    let kv_k = buf_zero(&device, cache_elems * 2);
    let kv_v = buf_zero(&device, cache_elems * 2);
    let kv_k_tab = buf_u64(&device, &[kv_k.gpuAddress()]);
    let kv_v_tab = buf_u64(&device, &[kv_v.gpuAddress()]);
    {
        // Re-run rope_append (unrotated) into THIS cache (the closure used
        // its own buffers; here we need the persistent kv_k for attention).
        let q_buf = buf_f16(&device, &q_in);
        let k_buf = buf_f16(&device, &k_in);
        let v_buf = buf_f16(&device, &v_in);
        let consts = vec![
            ConstantValue::uint(0, head_dim as u32),
            ConstantValue::uint(1, num_heads as u32),
            ConstantValue::uint(2, num_heads as u32),
            ConstantValue::uint(3, rot_dim as u32),
            ConstantValue::uint(4, block_size as u32),
            ConstantValue::uint(5, bpc),
            ConstantValue::uint(6, pairs.off as u32),
            ConstantValue::uint(11, pairs.step as u32),
            ConstantValue::uint(12, pairs.at as u32), // ROPE_ROT_AT
            ConstantValue::uint(9, 1),
        ];
        let key = PipelineKey::new("rope", "rope_append_f16_specialized", consts);
        let pipeline = baked_build(&cache, &key).expect("rope_append pipeline");
        if !common::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &q_buf,
                &k_buf,
                &v_buf,
                &cos_sin_buf,
                &pos_buf,
                &slot_buf_flagged,
                &kv_k_tab,
                &kv_v_tab,
                &kv_k,
                &kv_v,
            ],
            MTLSize {
                width: kv_len,
                height: num_heads,
                depth: 1,
            },
            MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            },
        ) {
            return;
        }
    }

    // Decode attention (rope-on-read) over the unrotated cache.
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_dec = pseudo(407, num_heads * head_dim, 1.0);
    let q_dec_buf = buf_f16(&device, &q_dec);
    let q_dec_r: Vec<f32> = q_dec.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    let out_buf = buf_zero(&device, num_heads * head_dim * 2);
    let seq_used = buf_u32(&device, &[kv_len as u32]);
    // Attention reads with bit-31 flag set (all blocks unrotated) so it
    // re-ropes the cache rope_append wrote unrotated.
    let block_table: Vec<u32> = (0..num_blocks as u32).map(|b| b | 0x8000_0000).collect();
    let bt_buf = buf_u32(&device, &block_table);
    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_heads as u32),
        ConstantValue::uint(2, num_heads as u32),
        ConstantValue::float(3, scale),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, num_blocks as u32),
        ConstantValue::uint(6, 0), // BPC=0 single-buffer fast path (attention)
        ConstantValue::int(7, 0),
        ConstantValue::uint(8, rot_dim as u32),
        ConstantValue::uint(9, pairs.off as u32),
        ConstantValue::uint(15, pairs.step as u32),
        ConstantValue::uint(17, pairs.at as u32), // ATTN_ROT_AT
        ConstantValue::uint(10, 1),
    ];
    let key = PipelineKey::new(
        "attention",
        "attention_via_cache_v2_f16_specialized",
        consts,
    );
    let pipeline = baked_build(&cache, &key).expect("decode pipeline");
    // attention BPC=0 expects k_cache[0] = layer base; bind the cache buffer
    // directly via a 1-entry chunk table whose entry is the buffer base.
    // kv_k/kv_v are read via raw gpuAddress through the chunk tables → ride
    // in the dispatch slice for residency.
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &out_buf,
            &q_dec_buf,
            &seq_used,
            &bt_buf,
            &kv_k_tab,
            &kv_v_tab,
            &cos_sin_buf,
            &kv_k,
            &kv_v,
        ],
        MTLSize {
            width: 1,
            height: num_heads,
            depth: 1,
        },
        MTLSize {
            width: 1024,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }
    let got = read_f16(&out_buf, num_heads * head_dim);

    // Reference: paged K with each token's raw K roped at pos = token idx.
    let mut k_paged = vec![0f32; cache_elems];
    for tok in 0..kv_len {
        for kvh in 0..num_heads {
            let mut krow: Vec<f32> = (0..head_dim).map(|d| k_in_r[in_idx(tok, kvh, d)]).collect();
            cpu_rope_k(&mut krow, rot_dim, pairs, tok, &cos_sin_r);
            for d in 0..head_dim {
                k_paged[cache_idx(tok, kvh, d)] = krow[d];
            }
        }
    }
    let mut v_paged = vec![0f32; cache_elems];
    for tok in 0..kv_len {
        for kvh in 0..num_heads {
            for d in 0..head_dim {
                v_paged[cache_idx(tok, kvh, d)] = v_in_r[in_idx(tok, kvh, d)];
            }
        }
    }
    let case_ref = AttnCase {
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        kv_len,
        window: 0,
    };
    let want = attn_ref(
        &q_dec_r,
        &k_paged,
        &v_paged,
        &case_ref,
        block_size,
        &[kv_len - 1],
        scale,
    );
    let max_b = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(max_b < 2e-2, "write->read round-trip drifted (max {max_b})");
}

/// The NAX paged attention at head_dim 256 (Qwen3.6's full attention: 16 query / 2 KV heads):
/// against the CPU reference over 70 keys (multi-tile, a partial tail, GQA 8:1), then timed
/// against the simdgroup steel kernel at a 4096-token prefill. `--nocapture` for the timing.
#[test]
fn steel_nax_paged_bd256_matches_ref_and_vs_steel() {
    let Some(di) = detect_nax_device() else {
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");
    let block_size = 16usize;
    // `symbol` over `case`'s whole prompt: its output, seconds a call over `reps` calls, and the
    // inputs rounded to f16.
    let run = |case: &AttnCase,
               kernel: scratchy_target_metal::tape::kernels::Kernel,
               (bq, width): (usize, usize),
               reps: usize| {
        let num_blocks = case.kv_len.div_ceil(block_size);
        let kv_elems = num_blocks * case.num_kv_heads * block_size * case.head_dim;
        let (k_host, v_host) = (pseudo(101, kv_elems, 1.0), pseudo(103, kv_elems, 1.0));
        let (k_buf, v_buf) = (buf_f16(&device, &k_host), buf_f16(&device, &v_host));
        let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
        let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
        let bt_buf = buf_u32(&device, &(0..num_blocks as u32).collect::<Vec<_>>());
        let total_q = case.kv_len;
        let q_host = pseudo(109, total_q * case.num_q_heads * case.head_dim, 1.0);
        let q_buf = buf_f16(&device, &q_host);
        let out_buf = buf_zero(&device, total_q * case.num_q_heads * case.head_dim * 2);
        let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
        let seq_used = buf_u32(&device, &[case.kv_len as u32]);
        let mut consts = attn_constants(case, block_size, num_blocks);
        consts[6] = ConstantValue::uint(6, num_blocks.next_power_of_two() as u32);
        // The NAX kernel's tile (the steel kernel reads none of its slots).
        consts.extend(
            scratchy_target_metal::steel_paged::NaxTile::of(256, 16)
                .expect("NAX bd256")
                .constants(),
        );
        let pipeline =
            baked_build(&cache, &PipelineKey::of(kernel.symbol(), consts)).expect("pipeline");
        let bufs = [
            &out_buf,
            &q_buf,
            &cu_seqlens,
            &seq_used,
            &bt_buf,
            &k_tab,
            &v_tab,
            &k_buf,
            &v_buf,
        ];
        let grid = MTLSize {
            width: total_q.div_ceil(bq),
            height: case.num_q_heads,
            depth: 1,
        };
        let threads = MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        assert!(common::dispatch_threadgroups(
            &device, &pipeline, &bufs, grid, threads
        ));
        let t = std::time::Instant::now();
        for _ in 0..reps {
            common::dispatch_threadgroups(&device, &pipeline, &bufs, grid, threads);
        }
        let secs = t.elapsed().as_secs_f64() / reps.max(1) as f64;
        let out = read_f16(&out_buf, total_q * case.num_q_heads * case.head_dim);
        let r = |h: &[f32]| {
            h.iter()
                .map(|&x| f16::from_f32(x).to_f32())
                .collect::<Vec<_>>()
        };
        (out, secs, r(&q_host), r(&k_host), r(&v_host))
    };
    let nax = scratchy_target_metal::steel_paged::NaxTile::of(256, 16)
        .expect("NAX bd256")
        .kernel(scratchy_target_metal::tape::lowered::MetalDtype::F16);
    let steel = scratchy_target_metal::steel_paged::steel_paged_kernel(
        scratchy_target_metal::tape::lowered::MetalDtype::F16,
        scratchy_ir::model_facts::HeadDim::new(256),
    )
    .expect("steel bd256");

    let small = AttnCase {
        num_q_heads: 16,
        num_kv_heads: 2,
        head_dim: 256,
        kv_len: 70,
        window: 0,
    };
    let (got, _, q_r, k_r, v_r) = run(&small, nax, (64, 256), 0);
    let positions: Vec<usize> = (0..small.kv_len).collect();
    let scale = 1.0 / (small.head_dim as f32).sqrt();
    let want = attn_ref(&q_r, &k_r, &v_r, &small, block_size, &positions, scale);
    let max_err = (got.iter().zip(&want))
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    eprintln!("steel nax paged bd256: max_err {max_err}");
    assert!(max_err < 2e-2, "steel nax paged bd256 max_err {max_err}");
    // A sliding window (Gemma 4's local layers): the warps of a Q-row block start at the block's
    // first row, so at 200 keys rows 112.. start a K-tile early and mask it whole.
    let windowed = AttnCase {
        window: 24,
        kv_len: 200,
        ..small
    };
    let (got, _, q_r, k_r, v_r) = run(&windowed, nax, (64, 256), 0);
    let positions: Vec<usize> = (0..windowed.kv_len).collect();
    let want = attn_ref(&q_r, &k_r, &v_r, &windowed, block_size, &positions, scale);
    let max_err = (got.iter().zip(&want))
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    eprintln!("steel nax paged bd256 window 24: max_err {max_err}");
    assert!(
        max_err < 2e-2,
        "steel nax paged bd256 window max_err {max_err}"
    );

    let big = AttnCase {
        kv_len: 4096,
        ..small
    };
    let flop = 2.0 * 2.0 * (4096f64 * 4096.0 / 2.0) * 256.0 * 16.0;
    for (name, kernel, bq) in [("steel", steel, (32, 128)), ("nax", nax, (64, 256))] {
        let (_, secs, ..) = run(&big, kernel, bq, 20);
        eprintln!(
            "BENCH {name} paged bd256 m=4096 16q/2kv: {:.3} ms/call, {:.2} TFLOP/s",
            secs * 1e3,
            flop / secs / 1e12
        );
    }
}

/// The NAX paged attention bounds every page it reads by the keys present, at head_dim 256 (the
/// fragment kernel) and 512 (`attention_nax_paged_wide`, whose `matmul2d`s read pages whole): K
/// and V rows past the last key hold NaN here, and the output must still match the CPU reference
/// (one P @ V reading such a row unbounded turns its rows NaN). 70 keys end mid-page and
/// mid-K-tile; the 70 query rows end mid Q-tile.
#[test]
fn steel_nax_paged_ignores_rows_past_kv_len() {
    let Some(di) = detect_nax_device() else {
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");
    for (head_dim, block_size) in [(256usize, 16usize), (512, 16), (512, 32)] {
        let case = AttnCase {
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim,
            kv_len: 70,
            window: 0,
        };
        let num_blocks = case.kv_len.div_ceil(block_size);
        let page = case.num_kv_heads * block_size * head_dim;
        // Layout [page][kv head][row][head dim]: element i's key is its page's first + its row.
        let poison_past_kv_len = |mut x: Vec<f32>| {
            for (i, v) in x.iter_mut().enumerate() {
                if (i / page) * block_size + (i / head_dim) % block_size >= case.kv_len {
                    *v = f32::NAN;
                }
            }
            x
        };
        let k_host = poison_past_kv_len(pseudo(101, num_blocks * page, 1.0));
        let v_host = poison_past_kv_len(pseudo(103, num_blocks * page, 1.0));
        let (k_buf, v_buf) = (buf_f16(&device, &k_host), buf_f16(&device, &v_host));
        let k_tab = buf_u64(&device, &[k_buf.gpuAddress()]);
        let v_tab = buf_u64(&device, &[v_buf.gpuAddress()]);
        let bt_buf = buf_u32(&device, &(0..num_blocks as u32).collect::<Vec<_>>());
        let total_q = case.kv_len;
        let q_host = pseudo(109, total_q * case.num_q_heads * head_dim, 1.0);
        let q_buf = buf_f16(&device, &q_host);
        let out_buf = buf_zero(&device, total_q * case.num_q_heads * head_dim * 2);
        let cu_seqlens = buf_u32(&device, &[0, total_q as u32, 0, 0]);
        let seq_used = buf_u32(&device, &[case.kv_len as u32]);
        let mut consts = attn_constants(&case, block_size, num_blocks);
        consts[6] = ConstantValue::uint(6, num_blocks.next_power_of_two() as u32);
        let nax =
            scratchy_target_metal::steel_paged::NaxTile::of(head_dim as u32, block_size as u32)
                .expect("NAX tile");
        let key = PipelineKey::of(
            nax.kernel(scratchy_target_metal::tape::lowered::MetalDtype::F16)
                .symbol(),
            [consts, nax.constants().to_vec()].concat(),
        );
        let pipeline = baked_build(&cache, &key).expect("NAX pipeline");
        assert!(common::dispatch_threadgroups(
            &device,
            &pipeline,
            &[
                &out_buf,
                &q_buf,
                &cu_seqlens,
                &seq_used,
                &bt_buf,
                &k_tab,
                &v_tab,
                &k_buf,
                &v_buf,
            ],
            MTLSize {
                width: total_q.div_ceil(nax.bq() as usize),
                height: case.num_q_heads,
                depth: 1,
            },
            MTLSize {
                width: nax.threads() as usize,
                height: 1,
                depth: 1,
            },
        ));
        let r = |h: &[f32]| {
            (h.iter())
                .map(|&x| f16::from_f32(x).to_f32())
                .collect::<Vec<_>>()
        };
        let positions: Vec<usize> = (0..total_q).collect();
        let scale = 1.0 / (head_dim as f32).sqrt();
        let want = attn_ref(
            &r(&q_host),
            &r(&k_host),
            &r(&v_host),
            &case,
            block_size,
            &positions,
            scale,
        );
        let got = read_f16(&out_buf, total_q * case.num_q_heads * head_dim);
        let max_err = (got.iter().zip(&want))
            .map(|(g, w)| (g - w).abs())
            .fold(
                0f32,
                |m, e| if e.is_nan() { f32::INFINITY } else { m.max(e) },
            );
        eprintln!("steel nax paged hd{head_dim}, NaN past kv_len: max_err {max_err}");
        assert!(max_err < 2e-2, "hd{head_dim} max_err {max_err}");
    }
}

// ── The normed writer (`rope_append_normed`) against a host norm + rope ──

/// `rope_append_normed_f16_s_f16` leaves, for every token, the query normed (gains + offset) then
/// roped over its rot window, every lane outside the window the normed value; the cache's K normed
/// then roped, its V unit-normed. A lane the kernel leaves raw (a missed pass-through) differs from
/// its normed value by the row's rms and its gain, so the comparison is not vacuous.
#[test]
fn rope_append_normed_matches_host_norm_then_rope() {
    rope_append_normed_case(128, halves(64));
    rope_append_normed_case(64, halves(32));
    rope_append_normed_case(128, ADJACENT);
}

/// The same with a rot window trailing its head: the lanes before the window pass through.
#[test]
fn rope_append_normed_matches_host_norm_then_rope_trailing_window() {
    rope_append_normed_case(64, halves(32).at(64));
    rope_append_normed_case(64, ADJACENT.at(64));
    rope_append_normed_case(32, halves(16).at(48));
}

fn rope_append_normed_case(rot_dim: usize, pairs: Pairs) {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("shaders");

    let head_dim = 128usize;
    let num_q = 4usize;
    let num_kv = 2usize;
    let block_size = 16usize;
    let bpc = 128u32;
    let eps = 1e-6f32;
    let gain_offset = 1.0f32;
    let positions: Vec<u32> = vec![0, 5, 2, 9, 13];
    let m = positions.len();
    let num_blocks = m.div_ceil(block_size);

    let round =
        |v: Vec<f32>| -> Vec<f32> { v.iter().map(|&x| f16::from_f32(x).to_f32()).collect() };
    let q_in = round(pseudo(501, m * num_q * head_dim, 1.0));
    let k_in = round(pseudo(503, m * num_kv * head_dim, 1.0));
    let v_in = round(pseudo(505, m * num_kv * head_dim, 1.0));
    let q_gains = round(pseudo(507, head_dim, 0.5));
    let k_gains = round(pseudo(509, head_dim, 0.5));
    let cos_sin = round(build_cos_sin(16, rot_dim));

    let q_buf = buf_f16(&device, &q_in);
    let k_buf = buf_f16(&device, &k_in);
    let v_buf = buf_f16(&device, &v_in);
    let cos_sin_buf = buf_f16(&device, &cos_sin);
    let pos_buf = buf_u32(&device, &positions);
    let slot_buf = buf_u32(&device, &(0..m as u32).collect::<Vec<_>>());
    let q_gains_buf = buf_f16(&device, &q_gains);
    let k_gains_buf = buf_f16(&device, &k_gains);
    let cache_elems = num_blocks * num_kv * block_size * head_dim;
    let kv_k = buf_zero(&device, cache_elems * 2);
    let kv_v = buf_zero(&device, cache_elems * 2);
    let kv_k_tab = buf_u64(&device, &[kv_k.gpuAddress()]);
    let kv_v_tab = buf_u64(&device, &[kv_v.gpuAddress()]);

    let consts = vec![
        ConstantValue::uint(0, head_dim as u32),
        ConstantValue::uint(1, num_q as u32),
        ConstantValue::uint(2, num_kv as u32),
        ConstantValue::uint(3, rot_dim as u32),
        ConstantValue::uint(4, block_size as u32),
        ConstantValue::uint(5, bpc),
        ConstantValue::uint(6, pairs.off as u32),
        ConstantValue::float(7, eps),
        ConstantValue::float(8, gain_offset),
        ConstantValue::uint(11, pairs.step as u32),
        ConstantValue::uint(12, pairs.at as u32),
    ];
    let key = PipelineKey::new("rope", "rope_append_normed_f16_s_f16_specialized", consts);
    let pipeline = baked_build(&cache, &key).expect("rope_append_normed pipeline");
    common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[
            &q_buf,
            &k_buf,
            &v_buf,
            &cos_sin_buf,
            &pos_buf,
            &slot_buf,
            &kv_k_tab,
            &kv_v_tab,
            &q_gains_buf,
            &k_gains_buf,
            &kv_k,
            &kv_v,
        ],
        MTLSize {
            width: m,
            height: num_q,
            depth: 1,
        },
        MTLSize {
            width: head_dim,
            height: 1,
            depth: 1,
        },
    );
    let q_out = read_f16(&q_buf, m * num_q * head_dim);
    let k_cache = read_f16(&kv_k, cache_elems);
    let v_cache = read_f16(&kv_v, cache_elems);

    // One head's row normed: x / sqrt(mean(x²) + eps) · (gain + offset), rounded to f16.
    let norm = |row: &[f32], gains: Option<&[f32]>| -> Vec<f32> {
        let rms = (row.iter().map(|x| x * x).sum::<f32>() / head_dim as f32 + eps).sqrt();
        row.iter()
            .enumerate()
            .map(|(d, &x)| {
                let w = gains.map_or(1.0, |g| g[d] + gain_offset);
                f16::from_f32(x / rms * w).to_f32()
            })
            .collect()
    };
    let cache_idx = |tok: usize, kvh: usize, d: usize| -> usize {
        ((tok / block_size * num_kv + kvh) * block_size + tok % block_size) * head_dim + d
    };
    let what = format!(
        "rot {rot_dim}, at {}, step {}, off {}",
        pairs.at, pairs.step, pairs.off
    );
    let mut max_q = 0f32;
    for t in 0..m {
        let pos = positions[t] as usize;
        for h in 0..num_q {
            let row = &q_in[(t * num_q + h) * head_dim..][..head_dim];
            let mut want = norm(row, Some(&q_gains));
            cpu_rope_k(&mut want, rot_dim, pairs, pos, &cos_sin);
            for d in 0..head_dim {
                max_q = max_q.max((q_out[(t * num_q + h) * head_dim + d] - want[d]).abs());
            }
        }
    }
    let (mut max_k, mut max_v) = (0f32, 0f32);
    for t in 0..m {
        let pos = positions[t] as usize;
        for kvh in 0..num_kv {
            let at = (t * num_kv + kvh) * head_dim;
            let mut want_k = norm(&k_in[at..][..head_dim], Some(&k_gains));
            cpu_rope_k(&mut want_k, rot_dim, pairs, pos, &cos_sin);
            let want_v = norm(&v_in[at..][..head_dim], None);
            for d in 0..head_dim {
                max_k = max_k.max((k_cache[cache_idx(t, kvh, d)] - want_k[d]).abs());
                max_v = max_v.max((v_cache[cache_idx(t, kvh, d)] - want_v[d]).abs());
            }
        }
    }
    eprintln!("rope_append_normed ({what}): max q {max_q}, k {max_k}, v {max_v}");
    assert!(
        max_q < 5e-3,
        "{what}: roped query off the host's (max {max_q})"
    );
    assert!(
        max_k < 5e-3,
        "{what}: cached K off the host's (max {max_k})"
    );
    assert!(
        max_v < 5e-3,
        "{what}: cached V off the host's (max {max_v})"
    );
}
