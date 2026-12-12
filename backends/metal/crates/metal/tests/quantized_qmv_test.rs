// SPDX-License-Identifier: Apache-2.0
//
// `affine_qmv_*_<dtype>_gs_<gs>_b_4_*` parity test: kernel ≡ CPU reference.
//
// Mirrors the slow-reference math: dequantize the packed int4 weight per
// MLX `affine_dequantize` (`quantized.h:2536` — also covered by the
// pre-existing `quantized_dequantize_test`), then do a row-major matmul
// with f32 accumulator and bf16/f16 cast on the way out. That reference
// matches the qmv kernel's algebra: `result = scale * sum(x * nibble) +
// sum_of_x * bias`, which simplifies to `sum(x * (scale * nibble + bias))`.
//
// Three tests, one per dispatched kernel:
//   - qmv_quad:    K∈{64, 128} ∧ pow2 bits → tested with K=128 (Llama-style head_dim)
//   - qmv_fast:    N%8==0 ∧ K%512==0       → tested with N=64, K=512
//   - qmv generic: neither                  → tested with N=12, K=384

mod common;

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions, MTLSize};
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::cpu_reference::AffineMatmul;
use scratchy_target_metal::cpu_reference::affine_qmv_b4_bf16 as cpu_qmv_bf16;
use scratchy_target_metal::device::detect_device;
use scratchy_target_metal::quantized::{
    DequantDtype, QmvKernel, ScaleDtype, pick_qmv_kernel, pick_qmv_kernel_wide, qmv_dispatch_shape,
    qmv_kernel_name,
};
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;
use scratchy_target_metal::tape::kernel_constants::AffineCodes;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Device = Retained<ProtocolObject<dyn MTLDevice>>;

/// The buffers a qmv dispatch binds: the packed weight, its scales and biases, the input and the
/// output.
struct QmvBuffers<'a> {
    packed_buf: &'a Buffer,
    scales_buf: &'a Buffer,
    biases_buf: &'a Buffer,
    x_buf: &'a Buffer,
    y_buf: &'a Buffer,
}

/// Build the qmv pipeline for `(m, n, k, group_size, scale_dtype)` and
/// dispatch it on the production MTL4 path. Replicates the bindings of
/// `MetalAffineQmv::execute_with_kernel` (buffer 0=packed_w, 1=scales,
/// 2=biases, 3=x, 4=y; K/N are baked constants 0/1, not buffers)
/// and the `qmv_dispatch_shape` grid. Returns `false` if the host has no
/// MTL4 queue. bits is fixed at 4 and B at 1 (decode-only), matching the
/// original test's `execute(.., 1 /* B */, group_size, 4, ..)` call.
/// M ≥ 2 picks the small-M band (`qmv_wide`) when `wide_ok` passes, as an
/// M5 target does; without it the buckets take the fast kernel's fold twin.
/// M is baked at slot 7 (`AffineQmvWideConstants`) for the wide pick.
fn dispatch_qmv(
    device: &Device,
    bufs: QmvBuffers<'_>,
    (m, n, k): (usize, usize, usize),
    group_size: u32,
    scale_dtype: ScaleDtype,
    codes: AffineCodes,
    wide_ok: bool,
) -> bool {
    let QmvBuffers {
        packed_buf,
        scales_buf,
        biases_buf,
        x_buf,
        y_buf,
    } = bufs;
    let kernel = pick_qmv_kernel_wide(n as u32, k as u32, 4, m as u32, wide_ok);
    let kernel_name = qmv_kernel_name(
        kernel,
        DequantDtype::Bf16,
        scale_dtype,
        group_size,
        4,
        false,
    );
    let wide_m = matches!(kernel, QmvKernel::Wide { .. }).then(|| ConstantValue::int(7, m as i32));
    let constants: Vec<ConstantValue> = [
        ConstantValue::int(0, k as i32),
        ConstantValue::int(1, n as i32),
    ]
    .into_iter()
    .chain(wide_m)
    .chain(codes.constant())
    .collect();
    let pipeline =
        baked_pipeline(device, "quantized_qmv", &kernel_name, constants).expect("qmv pipeline");
    let (tg, tpg) = qmv_dispatch_shape(kernel, m as u32, n as u32, 1);
    common::dispatch_threadgroups(
        device,
        &pipeline,
        &[packed_buf, scales_buf, biases_buf, x_buf, y_buf],
        MTLSize {
            width: tg.0 as usize,
            height: tg.1 as usize,
            depth: tg.2 as usize,
        },
        MTLSize {
            width: tpg.0 as usize,
            height: tpg.1 as usize,
            depth: tpg.2 as usize,
        },
    )
}

// ─────────────────────────────────────────────────────────────────
// Test helpers
// ─────────────────────────────────────────────────────────────────

fn buffer_from_bytes(device: &Device, bytes: &[u8]) -> Buffer {
    unsafe {
        device
            .newBufferWithBytes_length_options(
                NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
            .expect("newBufferWithBytes returned nil")
    }
}

fn zeroed_buffer(device: &Device, n_bytes: usize) -> Buffer {
    device
        .newBufferWithLength_options(n_bytes, MTLResourceOptions::StorageModeShared)
        .expect("newBufferWithLength returned nil")
}

fn read_buffer_bf16(buf: &Buffer, n_elements: usize) -> Vec<half::bf16> {
    let ptr = buf.contents().as_ptr() as *const half::bf16;
    unsafe { std::slice::from_raw_parts(ptr, n_elements) }.to_vec()
}

/// SplitMix64 — deterministic per-shape PRNG so failures reproduce.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_byte(&mut self) -> u8 {
        (self.next() & 0xff) as u8
    }
    fn next_unit_f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Generate `(packed, scales, biases, x)` for a `(N, K)` weight + `(M, K)`
/// activation in bf16. Random nibbles, scales in [0.01, 0.05] (small to
/// keep the dequantized weights close to MLX's typical scale range), and
/// biases in [-0.5, 0.5].
fn make_inputs_bf16(
    seed: u64,
    n: usize,
    k: usize,
    m: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<half::f16>, Vec<half::f16>, Vec<half::bf16>) {
    assert_eq!(k % group_size, 0);
    let n_bytes = n * k / 2; // pack_factor = 2 nibbles/byte
    let n_groups = n * k / group_size;

    let mut rng = SplitMix64(seed);
    let packed: Vec<u8> = (0..n_bytes).map(|_| rng.next_byte()).collect();
    // P10b: scales/biases ship F16 on disk (`T_scale = half`); the kernel
    // casts to T_act in-register.
    let scales: Vec<half::f16> = (0..n_groups)
        .map(|_| half::f16::from_f32(0.01 + 0.04 * rng.next_unit_f32()))
        .collect();
    let biases: Vec<half::f16> = (0..n_groups)
        .map(|_| half::f16::from_f32(rng.next_unit_f32() - 0.5))
        .collect();
    // Activations in [-1, 1) — typical residual-stream magnitude.
    let x: Vec<half::bf16> = (0..(m * k))
        .map(|_| half::bf16::from_f32(2.0 * rng.next_unit_f32() - 1.0))
        .collect();

    (packed, scales, biases, x)
}

fn run_qmv_bf16(mm: AffineMatmul<'_, half::bf16, half::f16>) -> Option<Vec<half::bf16>> {
    run_qmv_bf16_codes(mm, AffineCodes::AsWritten, /*wide_ok=*/ true)
}

fn run_qmv_bf16_codes(
    mm: AffineMatmul<'_, half::bf16, half::f16>,
    codes: AffineCodes,
    wide_ok: bool,
) -> Option<Vec<half::bf16>> {
    let AffineMatmul {
        packed,
        scales,
        biases,
        x,
        m,
        n,
        k,
        group_size,
    } = mm;
    let group_size = group_size as u32;
    let device = detect_device()?.device;

    let packed_buf = buffer_from_bytes(&device, packed);

    let scales_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
    };
    let biases_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(biases.as_ptr() as *const u8, std::mem::size_of_val(biases))
    };
    let x_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) };
    let scales_buf = buffer_from_bytes(&device, scales_bytes);
    let biases_buf = buffer_from_bytes(&device, biases_bytes);
    let x_buf = buffer_from_bytes(&device, x_bytes);

    let n_out = m * n;
    let y_buf = zeroed_buffer(&device, n_out * std::mem::size_of::<half::bf16>());

    if !dispatch_qmv(
        &device,
        QmvBuffers {
            packed_buf: &packed_buf,
            scales_buf: &scales_buf,
            biases_buf: &biases_buf,
            x_buf: &x_buf,
            y_buf: &y_buf,
        },
        (m, n, k),
        group_size,
        ScaleDtype::F16,
        codes,
        wide_ok,
    ) {
        return Some(Vec::new());
    }

    Some(read_buffer_bf16(&y_buf, n_out))
}

/// Worst per-element noise in f32 space. We compare against the expected
/// bf16 accumulation noise floor: with `K` terms summed in f32 and cast
/// to bf16 at the end, the per-output noise std is bounded by
/// `sqrt(K) * eps_bf16 * max(|x|) * max(|w|)` plus a single-step bf16
/// rounding (~`|y| * 2^-7`). The test bounds the per-element absolute
/// error against that noise floor with a 4× safety factor — tighter
/// would catch a real bug, looser would miss systematic drift.
///
/// Returns `(index, metal_value, cpu_value, abs_err, allowed)` for the
/// worst element so failure messages point at the actual mismatch.
// `per_elem_magnitude` is a bound on `|x| * |w_dequant|` per element.
// With x ∈ [-1, 1) and w_dequant magnitude ≲ 0.5 (scale ≲ 0.05,
// |nibble * scale + bias| ≲ 1.25), per-element product magnitude ≲ ~0.5.
fn worst_abs_error_vs_noise_floor(
    metal: &[half::bf16],
    expected: &[half::bf16],
    k_dim: usize,
    per_elem_magnitude: f32,
) -> (usize, f32, f32, f32, f32) {
    // bf16 mantissa eps ≈ 2^-7 ≈ 7.8e-3 (relative). Per-element rounding
    // bounded by half-eps * magnitude. Sum-of-K-terms noise std grows by
    // sqrt(K). Final bf16 cast adds another ~|y| * 2^-7.
    let bf16_eps: f32 = 1.0 / 128.0;
    let sum_noise_std = (k_dim as f32).sqrt() * 0.5 * bf16_eps * per_elem_magnitude;
    let safety = 4.0;
    let mut worst = (0usize, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (i, (m, e)) in metal.iter().zip(expected.iter()).enumerate() {
        let mf = m.to_f32();
        let ef = e.to_f32();
        let abs_err = (mf - ef).abs();
        let allowed = safety * (sum_noise_std + ef.abs() * bf16_eps);
        if abs_err > worst.3 {
            worst = (i, mf, ef, abs_err, allowed);
        }
    }
    worst
}

// ─────────────────────────────────────────────────────────────────
// Kernel-pick smoke: confirm the dispatcher routes our test shapes
// to the variant we're trying to exercise.
// ─────────────────────────────────────────────────────────────────

#[test]
fn qmv_dispatcher_routes_test_shapes_correctly() {
    // qmv_quad sample: K=128
    assert!(matches!(
        pick_qmv_kernel(64, 128, 4),
        QmvKernel::Quad { d: 128 }
    ));
    // qmv_fast sample: K=512, N=64
    assert_eq!(pick_qmv_kernel(64, 512, 4), QmvKernel::Fast);
    // and a row past its whole 512-value blocks: Gemma 4's 2816, 2112 and 704
    for k in [2816, 2112, 704] {
        assert_eq!(pick_qmv_kernel(64, k, 4), QmvKernel::Fast, "K={k}");
    }
    // qmv generic sample: K=384, N=12
    assert_eq!(pick_qmv_kernel(12, 384, 4), QmvKernel::Generic);
}

// ─────────────────────────────────────────────────────────────────
// qmv_quad parity
// ─────────────────────────────────────────────────────────────────

#[test]
fn affine_qmv_quad_b4_bf16_matches_cpu_reference() {
    // K=128 hits the qmv_quad path. N=64 covers a full quadgroup row
    // (8 outputs/quadgroup × 8 quads/simd = 64 outputs/threadgroup).
    let m = 1;
    let n = 64;
    let k = 128;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16(0xCAFE_u64 ^ group_size as u64, n, k, m, group_size);
        let expected = cpu_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        });
        let Some(metal) = run_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };

        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv_quad gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// qmv_fast parity
// ─────────────────────────────────────────────────────────────────

#[test]
fn affine_qmv_fast_b4_bf16_matches_cpu_reference() {
    // N%8==0 ∧ K%512==0 → qmv_fast. K=512 = 1 simd block.
    let m = 1;
    let n = 64;
    let k = 512;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16(0xBEEF_u64 ^ group_size as u64, n, k, m, group_size);
        let expected = cpu_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        });
        let Some(metal) = run_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };

        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv_fast gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// Pins the qmv_fast kernel against an unaligned packed-weight buffer
// offset, mimicking what `PooledBufferAllocator::alloc_and_copy_host`'s
// mmap-alias short-circuit does for the live forward: the safetensors
// header for mlx-community/Llama-3.2-1B-Instruct-4bit is 41161 bytes
// (so the data section starts at file pos 41169 ≡ 1 mod 4), which
// makes every packed u32 weight tensor land at an offset whose
// remainder mod 4 is 1 within the mmap-backed Metal buffer. Binding
// that as `device const uint32_t* w [[buffer(0)]]` with an unaligned
// offset is UB per the Metal spec; whether Apple's driver silently
// tolerates it or returns wrong values determines whether the live
// divergence ("first decoded token correct, subsequent tokens
// repetitive garbage") is alignment-driven.
//
// The test allocates a buffer with an extra prefix of `ALIGN_PREFIX`
// bytes, places the packed weight at offset `ALIGN_PREFIX` (= 1 byte,
// i.e. mod-4 = 1), and binds via `setBuffer:offset:atIndex:` with
// that offset. If the kernel produces wrong values, alignment is the
// root cause.
//
// FAILS → alignment is the bug.
// PASSES → alignment is silently tolerated, look elsewhere.
// ─────────────────────────────────────────────────────────────────

/// Variant of `run_qmv_bf16` whose packed-weight buffer is allocated
/// with `prefix_bytes` of slack at the start, mimicking the live
/// forward's mmap-alias short-circuit that hands the kernel an
/// unaligned offset into a registered safetensors mmap. `MetalAffineQmv`
/// itself binds at offset 0 (its `execute` always passes `offset=0`),
/// so the test pre-creates a new sub-buffer view at the offset we
/// want by calling `newBufferWithBytesNoCopy` against the parent
/// buffer's contents+prefix pointer. The driver then sees a buffer
/// whose CONTENT-BASE is shifted by `prefix_bytes` from its parent
/// allocation, which is exactly the same address arithmetic the
/// mmap-alias path produces.
fn buffer_from_bytes_offset_into_parent(
    device: &Device,
    bytes: &[u8],
    prefix_bytes: usize,
) -> (Buffer, Buffer) {
    // Parent: prefix_bytes of slack + the actual packed bytes,
    // page-padded so newBufferWithBytesNoCopy doesn't reject.
    let page_size: usize = 16384; // Apple Silicon page size
    let total_payload = prefix_bytes + bytes.len();
    let parent_bytes = total_payload.div_ceil(page_size) * page_size;
    let parent = device
        .newBufferWithLength_options(parent_bytes, MTLResourceOptions::StorageModeShared)
        .expect("parent newBufferWithLength returned nil");
    unsafe {
        let dst = parent.contents().as_ptr() as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(prefix_bytes), bytes.len());
    }
    // Sub-buffer view starting at +prefix_bytes from parent's content
    // base. The driver will internally compute byte offsets from THIS
    // buffer's base — which is the parent's base + prefix_bytes — so
    // a kernel that binds with offset=0 against `child` is equivalent
    // to binding with offset=prefix_bytes against `parent`. That is
    // the exact byte-pattern the mmap-alias short-circuit produces.
    let child = unsafe {
        let parent_ptr = parent.contents().as_ptr() as *mut u8;
        let child_ptr = parent_ptr.add(prefix_bytes);
        let len = bytes.len();
        // Page-align the view length so newBufferWithBytesNoCopy
        // accepts it (the driver requires the bytes pointer + length
        // to be page-aligned; we already over-allocate the parent so
        // there's slack at the tail).
        let view_len = len.div_ceil(page_size) * page_size;
        device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(child_ptr as *mut c_void).expect("non-null child ptr"),
                view_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .expect("child newBufferWithBytesNoCopy returned nil")
    };
    (parent, child)
}

fn run_qmv_bf16_with_packed_prefix(
    mm: AffineMatmul<'_, half::bf16, half::f16>,
    prefix_bytes: usize,
) -> Option<Vec<half::bf16>> {
    let AffineMatmul {
        packed,
        scales,
        biases,
        x,
        m,
        n,
        k,
        group_size,
    } = mm;
    let group_size = group_size as u32;
    let device = detect_device()?.device;

    // Parent must stay live through dispatch; the child is the
    // buffer bound to the kernel. On the MTL4 path the child's
    // `gpuAddress()` (= parent base + prefix_bytes) is what gets bound,
    // so the kernel still sees the same unaligned address the classic
    // `setBuffer(child, offset=0)` produced.
    let (_parent_keepalive, packed_buf) =
        buffer_from_bytes_offset_into_parent(&device, packed, prefix_bytes);

    let scales_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
    };
    let biases_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(biases.as_ptr() as *const u8, std::mem::size_of_val(biases))
    };
    let x_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) };
    let scales_buf = buffer_from_bytes(&device, scales_bytes);
    let biases_buf = buffer_from_bytes(&device, biases_bytes);
    let x_buf = buffer_from_bytes(&device, x_bytes);

    let n_out = m * n;
    let y_buf = zeroed_buffer(&device, n_out * std::mem::size_of::<half::bf16>());

    if !dispatch_qmv(
        &device,
        QmvBuffers {
            packed_buf: &packed_buf,
            scales_buf: &scales_buf,
            biases_buf: &biases_buf,
            x_buf: &x_buf,
            y_buf: &y_buf,
        },
        (m, n, k),
        group_size,
        ScaleDtype::F16,
        AffineCodes::AsWritten,
        /*wide_ok=*/ true,
    ) {
        return Some(Vec::new());
    }

    Some(read_buffer_bf16(&y_buf, n_out))
}

/// Reproduces the live forward's unaligned-binding scenario: packed
/// u32 weight at offset %4 = 1 within a Metal buffer. We expect this
/// to PANIC on the `assert!(abs_err <= allowed)` because Apple's
/// M-series Metal driver returns wrong values from unaligned u32
/// bindings. The kernel itself can't defend against this; the fix
/// lives in `PooledBufferAllocator::aligned_mmap_offset`, which refuses the
/// mmap-alias short-circuit when the safetensors offset isn't 16-byte
/// aligned. If this test ever STOPS panicking (e.g. Apple silently
/// fixes the driver), revisit whether the allocator gate is still
/// needed — but until then it is load-bearing for int4 correctness.
#[test]
#[should_panic(expected = "qmv_fast UNALIGNED packed offset")]
fn affine_qmv_fast_b4_bf16_unaligned_packed_offset_1_byte_prefix() {
    let m = 1;
    let n = 2048;
    let k = 2048;
    let group_size = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0xA11A_u64, n, k, m, group_size);
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    });
    let Some(metal) = run_qmv_bf16_with_packed_prefix(
        AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        },
        /*prefix_bytes=*/ 1,
    ) else {
        // No Metal 4 GPU (e.g. CI's paravirtual device): this #[should_panic]
        // test can't exercise the driver bug, so panic with the expected
        // message to keep it green (effectively skipped) rather than failing
        // "did not panic".
        panic!("qmv_fast UNALIGNED packed offset — skipped: no Metal 4 GPU");
    };

    let (idx, mv, ev, abs_err, allowed) = worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
    assert!(
        abs_err <= allowed,
        "qmv_fast UNALIGNED packed offset (prefix=1, q_proj shape M=1 N=2048 K=2048 gs=64): \
         worst abs_err={abs_err:.5} at idx {idx} (allowed {allowed:.5}; metal={mv}, cpu={ev}). \
         If this fails, the safetensors mmap-alias short-circuit in PooledBufferAllocator binds U32 \
         packed weights at an unaligned offset and Metal silently returns wrong values."
    );
}

// ─────────────────────────────────────────────────────────────────
// qmv_fast at the actual Llama-3.2-1B-4bit decode-time projection
// shapes. The standalone N=64/K=512 case passes but doesn't exercise
// the multi-simdgroup walk over a 2048-row out_vec, which is what
// the model actually hits. Pins the kernel against the live shapes.
// ─────────────────────────────────────────────────────────────────

#[test]
fn affine_qmv_fast_b4_bf16_llama_3_2_1b_q_proj_shape() {
    // q_proj / o_proj: hidden -> hidden = 2048 -> 2048, gs=64.
    let m = 1;
    let n = 2048;
    let k = 2048;
    let group_size = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0x11B_u64, n, k, m, group_size);
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    });
    let Some(metal) = run_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    }) else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };

    let (idx, mv, ev, abs_err, allowed) = worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
    assert!(
        abs_err <= allowed,
        "qmv_fast Llama-1B q_proj (M=1, N=2048, K=2048, gs=64): \
         worst abs_err={abs_err:.5} at idx {idx} \
         (allowed {allowed:.5}; metal={mv}, cpu={ev})"
    );
}

#[test]
fn affine_qmv_fast_b4_bf16_llama_3_2_1b_kv_proj_shape() {
    // k_proj / v_proj: hidden -> 8 * head_dim = 2048 -> 512, gs=64.
    let m = 1;
    let n = 512;
    let k = 2048;
    let group_size = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0x11C_u64, n, k, m, group_size);
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    });
    let Some(metal) = run_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    }) else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };

    let (idx, mv, ev, abs_err, allowed) = worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
    assert!(
        abs_err <= allowed,
        "qmv_fast Llama-1B kv_proj (M=1, N=512, K=2048, gs=64): \
         worst abs_err={abs_err:.5} at idx {idx} \
         (allowed {allowed:.5}; metal={mv}, cpu={ev})"
    );
}

#[test]
fn affine_qmv_fast_b4_bf16_llama_3_2_1b_gate_up_shape() {
    // gate_proj / up_proj: hidden -> intermediate = 2048 -> 8192, gs=64.
    let m = 1;
    let n = 8192;
    let k = 2048;
    let group_size = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0x11D_u64, n, k, m, group_size);
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    });
    let Some(metal) = run_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    }) else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };

    let (idx, mv, ev, abs_err, allowed) = worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
    assert!(
        abs_err <= allowed,
        "qmv_fast Llama-1B gate/up_proj (M=1, N=8192, K=2048, gs=64): \
         worst abs_err={abs_err:.5} at idx {idx} \
         (allowed {allowed:.5}; metal={mv}, cpu={ev})"
    );
}

#[test]
fn affine_qmv_fast_b4_bf16_llama_3_2_1b_down_proj_shape() {
    // down_proj: intermediate -> hidden = 8192 -> 2048, gs=64.
    // Largest K in the model: 8192. K%512==0, N%8==0 → fast.
    let m = 1;
    let n = 2048;
    let k = 8192;
    let group_size = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0x11E_u64, n, k, m, group_size);
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    });
    let Some(metal) = run_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m,
        n,
        k,
        group_size,
    }) else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };

    let (idx, mv, ev, abs_err, allowed) = worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
    assert!(
        abs_err <= allowed,
        "qmv_fast Llama-1B down_proj (M=1, N=2048, K=8192, gs=64): \
         worst abs_err={abs_err:.5} at idx {idx} \
         (allowed {allowed:.5}; metal={mv}, cpu={ev})"
    );
}

#[test]
fn affine_qmv_fast_b4_bf16_finishes_a_partial_block() {
    // N%8==0, K past its whole 512-value blocks by 256, 64 and 192 (Gemma 4's hidden, dense and
    // expert widths): the fast kernel's lanes below the remainder take one more chunk.
    let m = 1;
    let n = 64;
    for k in [2816usize, 2112, 704] {
        for &group_size in &[32usize, 64, 128] {
            if k % group_size != 0 {
                continue;
            }
            let seed = 0xF457_u64 ^ (k as u64) << 8 ^ group_size as u64;
            let (packed, scales, biases, x) = make_inputs_bf16(seed, n, k, m, group_size);
            let expected = cpu_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
            let Some(metal) = run_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            }) else {
                eprintln!("skipping: no Metal 4 GPU");
                return;
            };
            let (idx, mv, ev, abs_err, allowed) =
                worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
            assert!(
                abs_err <= allowed,
                "qmv_fast K={k} gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
                 (allowed {allowed:.5}; metal={mv}, cpu={ev})"
            );
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// qmv generic parity (unaligned tail path)
// ─────────────────────────────────────────────────────────────────

#[test]
fn affine_qmv_generic_b4_bf16_matches_cpu_reference() {
    // N=12 (not a multiple of 8) ∧ K=384 (not a multiple of 512) →
    // qmv generic with the bounds-checked tail load. K must still be a
    // multiple of group_size; 384 / {32,64,128} all divide.
    let m = 1;
    let n = 12;
    let k = 384;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16(0xFACE_u64 ^ group_size as u64, n, k, m, group_size);
        let expected = cpu_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        });
        let Some(metal) = run_qmv_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };

        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv generic gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
// qmv_tiny parity (sub-tile N)
// ─────────────────────────────────────────────────────────────────

#[test]
fn affine_qmv_tiny_b4_bf16_matches_cpu_reference() {
    // N<8 at one row → qmv_tiny (the pick routes it; the b8 production
    // shape, Qwen3.6's shared-expert gate, is covered in
    // quantized_b8_test::qwen_shared_expert_gate_b8_bf16_n1). Two shapes:
    // odd N=7 over two whole K passes, and N=1 over a partial second pass
    // (K = 1024 + 8 lane chunks — only 8 of 64 lanes take a second trip,
    // so the cross-simdgroup reduce must hold when one group contributes
    // nothing past the first pass).
    let m = 1;
    for &(n, k) in &[(7usize, 2048usize), (1, 1152)] {
        for &group_size in &[32usize, 64, 128] {
            if k % group_size != 0 {
                continue;
            }
            let seed = 0x71DE_u64 ^ (n as u64) << 12 ^ (k as u64) << 4 ^ group_size as u64;
            let (packed, scales, biases, x) = make_inputs_bf16(seed, n, k, m, group_size);
            let expected = cpu_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
            let Some(metal) = run_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            }) else {
                eprintln!("skipping: no Metal 4 GPU");
                return;
            };
            let (idx, mv, ev, abs_err, allowed) =
                worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
            assert!(
                abs_err <= allowed,
                "qmv_tiny n={n} K={k} gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
                 (allowed {allowed:.5}; metal={mv}, cpu={ev})"
            );
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// BF16 SCALES — Qwen3 mlx-community 4bit convention. Mirrors the
// three F16-scale tests above but loads scales/biases as `half::bf16`
// and dispatches the `_s_bf16_` kernel arms (instantiated via
// `INST_QMV_ALL(_, _, bf16, bfloat, …)` in `quantized_qmv.metal`).
// Validates `ScaleDtype::Bf16` end-to-end without needing a full
// Qwen3 model load (24 GiB-cap blocks Qwen3-30B-A3B end-to-end on
// this machine).
// ─────────────────────────────────────────────────────────────────

/// Same as `make_inputs_bf16` but with BF16 scales/biases.
fn make_inputs_bf16_s_bf16(
    seed: u64,
    n: usize,
    k: usize,
    m: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<half::bf16>, Vec<half::bf16>, Vec<half::bf16>) {
    assert_eq!(k % group_size, 0);
    let n_bytes = n * k / 2;
    let n_groups = n * k / group_size;
    let mut rng = SplitMix64(seed);
    let packed: Vec<u8> = (0..n_bytes).map(|_| rng.next_byte()).collect();
    let scales: Vec<half::bf16> = (0..n_groups)
        .map(|_| half::bf16::from_f32(0.01 + 0.04 * rng.next_unit_f32()))
        .collect();
    let biases: Vec<half::bf16> = (0..n_groups)
        .map(|_| half::bf16::from_f32(rng.next_unit_f32() - 0.5))
        .collect();
    let x: Vec<half::bf16> = (0..(m * k))
        .map(|_| half::bf16::from_f32(2.0 * rng.next_unit_f32() - 1.0))
        .collect();
    (packed, scales, biases, x)
}

fn run_qmv_bf16_s_bf16(mm: AffineMatmul<'_, half::bf16, half::bf16>) -> Option<Vec<half::bf16>> {
    let AffineMatmul {
        packed,
        scales,
        biases,
        x,
        m,
        n,
        k,
        group_size,
    } = mm;
    let group_size = group_size as u32;
    let device = detect_device()?.device;
    let packed_buf = buffer_from_bytes(&device, packed);
    let scales_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
    };
    let biases_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(biases.as_ptr() as *const u8, std::mem::size_of_val(biases))
    };
    let x_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) };
    let scales_buf = buffer_from_bytes(&device, scales_bytes);
    let biases_buf = buffer_from_bytes(&device, biases_bytes);
    let x_buf = buffer_from_bytes(&device, x_bytes);
    let n_out = m * n;
    let y_buf = zeroed_buffer(&device, n_out * std::mem::size_of::<half::bf16>());
    if !dispatch_qmv(
        &device,
        QmvBuffers {
            packed_buf: &packed_buf,
            scales_buf: &scales_buf,
            biases_buf: &biases_buf,
            x_buf: &x_buf,
            y_buf: &y_buf,
        },
        (m, n, k),
        group_size,
        ScaleDtype::Bf16,
        AffineCodes::AsWritten,
        /*wide_ok=*/ true,
    ) {
        return Some(Vec::new());
    }
    Some(read_buffer_bf16(&y_buf, n_out))
}

#[test]
fn affine_qmv_quad_b4_bf16_s_bf16_matches_cpu_reference() {
    // K=128 → qmv_quad with D=128.
    let m = 1;
    let n = 64;
    let k = 128;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16_s_bf16(0xC0DE_u64 ^ group_size as u64, n, k, m, group_size);
        let expected =
            scratchy_target_metal::cpu_reference::affine_qmv_b4_bf16_s_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
        let Some(metal) = run_qmv_bf16_s_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };
        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv_quad s_bf16 gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

#[test]
fn affine_qmv_fast_b4_bf16_s_bf16_matches_cpu_reference() {
    let m = 1;
    let n = 64;
    let k = 512;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16_s_bf16(0xBEEF_u64 ^ group_size as u64, n, k, m, group_size);
        let expected =
            scratchy_target_metal::cpu_reference::affine_qmv_b4_bf16_s_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
        let Some(metal) = run_qmv_bf16_s_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };
        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv_fast s_bf16 gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

#[test]
fn affine_qmv_generic_b4_bf16_s_bf16_matches_cpu_reference() {
    let m = 1;
    let n = 12;
    let k = 384;
    for &group_size in &[32usize, 64, 128] {
        let (packed, scales, biases, x) =
            make_inputs_bf16_s_bf16(0xFACE_u64 ^ group_size as u64, n, k, m, group_size);
        let expected =
            scratchy_target_metal::cpu_reference::affine_qmv_b4_bf16_s_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
        let Some(metal) = run_qmv_bf16_s_bf16(AffineMatmul {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            x: &x,
            m,
            n,
            k,
            group_size,
        }) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };
        let (idx, mv, ev, abs_err, allowed) =
            worst_abs_error_vs_noise_floor(&metal, &expected, k, 0.5);
        assert!(
            abs_err <= allowed,
            "qmv generic s_bf16 gs={group_size}: worst abs_err={abs_err:.5} at idx {idx} \
             (allowed {allowed:.5}; metal={mv}, cpu={ev})"
        );
    }
}

/// The small-M band kernel (`affine_qmv_wide`, `2 ≤ M < vector_limit`)
/// matches the CPU reference at every group size an MLX-affine preset
/// ships: Granite 4.1's mlx-community 4bit checkpoints are g32, and a g32
/// build failed at bake when only gs 64 was instantiated. Only an M5 picks
/// this kernel, and an M5 stores 4-bit codes offset-8, so each case also
/// runs on XOR-0x88 codes under `AffineCodes::Offset8` and must match the
/// as-written run exactly.
#[test]
fn affine_qmv_wide_b4_bf16_matches_cpu_reference_at_every_group_size() {
    let (n, k) = (64, 512);
    for group_size in [32usize, 64, 128] {
        for m in 2..=8 {
            assert!(
                matches!(
                    pick_qmv_kernel_wide(n as u32, k as u32, 4, m as u32, true),
                    QmvKernel::Wide { .. }
                ),
                "M={m} must pick qmv_wide"
            );
            let (packed, scales, biases, x) =
                make_inputs_bf16(0x51DE ^ (group_size * 16 + m) as u64, n, k, m, group_size);
            let expected = cpu_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
            let run = |packed: &[u8], codes| {
                run_qmv_bf16_codes(
                    AffineMatmul {
                        packed,
                        scales: &scales,
                        biases: &biases,
                        x: &x,
                        m,
                        n,
                        k,
                        group_size,
                    },
                    codes,
                    /*wide_ok=*/ true,
                )
            };
            let Some(as_written) = run(&packed, AffineCodes::AsWritten) else {
                eprintln!("skipping: no Metal 4 GPU");
                return;
            };
            assert!(!as_written.is_empty(), "no MTL4 queue");
            let (idx, mv, ev, abs_err, allowed) =
                worst_abs_error_vs_noise_floor(&as_written, &expected, k, 0.5);
            assert!(
                abs_err <= allowed,
                "qmv_wide gs={group_size} M={m}: worst abs_err={abs_err:.5} at idx {idx} \
                 (allowed {allowed:.5}; metal={mv}, cpu={ev})"
            );
            let offset8: Vec<u8> = packed.iter().map(|b| b ^ 0x88).collect();
            assert_eq!(
                run(&offset8, AffineCodes::Offset8),
                Some(as_written),
                "qmv_wide offset-8 gs={group_size} M={m}"
            );
        }
    }
}

/// The fast kernel's fold twin (`affine_qmv_fast_*_t8_batch_0`): the m≥2 buckets a
/// pre-gen-15 target decodes with — `wide_ok` false, the pick `qmv_kernel_wide` makes
/// there. The same `qmv_fast_impl` at MLX's 8-row threadgroups, so the parity bound is
/// the one-row test's. Each case also runs on XOR-0x88 codes under
/// `AffineCodes::Offset8` and must match the as-written run exactly.
#[test]
fn affine_qmv_fast_fold_b4_bf16_matches_cpu_reference() {
    let (n, k) = (64, 512);
    for group_size in [32usize, 64, 128] {
        for m in [2usize, 3, 4, 8] {
            assert_eq!(
                pick_qmv_kernel_wide(n as u32, k as u32, 4, m as u32, false),
                QmvKernel::FastFold,
                "M={m} must pick the fast fold twin"
            );
            let (packed, scales, biases, x) =
                make_inputs_bf16(0xF01D ^ (group_size * 16 + m) as u64, n, k, m, group_size);
            let expected = cpu_qmv_bf16(AffineMatmul {
                packed: &packed,
                scales: &scales,
                biases: &biases,
                x: &x,
                m,
                n,
                k,
                group_size,
            });
            let run = |packed: &[u8], codes| {
                run_qmv_bf16_codes(
                    AffineMatmul {
                        packed,
                        scales: &scales,
                        biases: &biases,
                        x: &x,
                        m,
                        n,
                        k,
                        group_size,
                    },
                    codes,
                    /*wide_ok=*/ false,
                )
            };
            let Some(as_written) = run(&packed, AffineCodes::AsWritten) else {
                eprintln!("skipping: no Metal 4 GPU");
                return;
            };
            assert!(!as_written.is_empty(), "no MTL4 queue");
            let (idx, mv, ev, abs_err, allowed) =
                worst_abs_error_vs_noise_floor(&as_written, &expected, k, 0.5);
            assert!(
                abs_err <= allowed,
                "qmv_fast fold twin gs={group_size} M={m}: worst abs_err={abs_err:.5} at idx {idx} \
                 (allowed {allowed:.5}; metal={mv}, cpu={ev})"
            );
            let offset8: Vec<u8> = packed.iter().map(|b| b ^ 0x88).collect();
            assert_eq!(
                run(&offset8, AffineCodes::Offset8),
                Some(as_written),
                "qmv_fast fold twin offset-8 gs={group_size} M={m}"
            );
        }
    }
}

/// Codes stored offset-8 (XOR 0x88, as an M5 target stores 4-bit codes)
/// read under `AFFINE_CODES_OFFSET8` give bit-identical output to the codes
/// as written, on every qmv kernel.
#[test]
fn affine_qmv_b4_offset8_codes_match_as_written() {
    // qmv_quad, qmv_fast, generic qmv, qmv_wide.
    for (m, n, k) in [(1, 64, 128), (1, 64, 512), (1, 12, 384), (4, 64, 512)] {
        let (packed, scales, biases, x) = make_inputs_bf16(0x0FF5E7 ^ k as u64, n, k, m, 64);
        let run = |packed: &[u8], codes| {
            run_qmv_bf16_codes(
                AffineMatmul {
                    packed,
                    scales: &scales,
                    biases: &biases,
                    x: &x,
                    m,
                    n,
                    k,
                    group_size: 64,
                },
                codes,
                /*wide_ok=*/ true,
            )
        };
        let Some(as_written) = run(&packed, AffineCodes::AsWritten) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };
        assert!(!as_written.is_empty(), "no MTL4 queue");
        let offset8: Vec<u8> = packed.iter().map(|b| b ^ 0x88).collect();
        assert_ne!(
            run(&offset8, AffineCodes::AsWritten).as_ref(),
            Some(&as_written)
        );
        assert_eq!(
            run(&offset8, AffineCodes::Offset8),
            Some(as_written),
            "m={m} n={n} k={k}"
        );
    }
}

/// A narrow projection at a bucket of up to 64 rows on NAX (`narrow_matvec`: Qwen3.8-27B's
/// Gated-DeltaNet `a` / `b`, 48 x 5120) runs the fast matvec over the bucket's rows, a threadgroup
/// row a row: each row is the bits the one-row matvec gives it alone, at every row count it serves
/// (2-64 rows), with the tape's offset-8 codes. Against the NAX GEMM those buckets ran before —
/// which sums K in 64-wide matrix-unit tiles, another order — and the CPU reference, every
/// element is within the qmv tests' bf16 accumulation noise floor.
#[test]
fn a_narrow_projection_fast_matvec_row_is_the_one_row_bits() {
    use scratchy_target_metal::quantized::{
        NaxDequant, QmmTKernel, narrow_matvec, qmm_t_dispatch_shape, qmm_t_kernel_name,
    };
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    if !scratchy_target_metal::tape::targets::is_nax_capable(dev.profile.generation) {
        eprintln!("skipping: no NAX matrix unit");
        return;
    }
    let device = dev.device;
    let (n, k, gs) = (48usize, 5120usize, 64usize);
    let m_max = 64usize;
    let (packed, scales, biases, x) = make_inputs_bf16(0x27BA_B5EED, n, k, m_max, gs);
    // The tape's codes on this chip: offset-8 (`AffineCodes::of`), stored XOR 0x88.
    let codes = AffineCodes::of(Some(&dev.profile), 4);
    let stored: Vec<u8> = match codes {
        AffineCodes::Offset8 => packed.iter().map(|b| b ^ 0x88).collect(),
        AffineCodes::AsWritten => packed.clone(),
        AffineCodes::Planes { .. } => unreachable!("`AffineCodes::of` never stores planes"),
    };
    let as_bytes =
        |v: &[half::f16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
    let w_buf = buffer_from_bytes(&device, &stored);
    let s_buf = buffer_from_bytes(&device, &as_bytes(&scales));
    let b_buf = buffer_from_bytes(&device, &as_bytes(&biases));
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let size = |t: (u32, u32, u32)| MTLSize {
        width: t.0 as usize,
        height: t.1 as usize,
        depth: t.2 as usize,
    };
    let fast_name = qmv_kernel_name(
        QmvKernel::Fast,
        DequantDtype::Bf16,
        ScaleDtype::F16,
        gs as u32,
        4,
        false,
    );
    let fast = baked_pipeline(
        &device,
        "quantized_qmv",
        &fast_name,
        [
            ConstantValue::int(0, k as i32),
            ConstantValue::int(1, n as i32),
        ]
        .into_iter()
        .chain(codes.constant())
        .collect(),
    )
    .expect("qmv_fast pipeline");
    // The fast matvec over `rows` rows of x from row `from`.
    let run_fast = |from: usize, rows: usize| -> Vec<u16> {
        let x_buf = buffer_from_bytes(&device, &x_bytes[from * k * 2..(from + rows) * k * 2]);
        let y_buf = zeroed_buffer(&device, rows * n * 2);
        let (tg, tpg) = qmv_dispatch_shape(QmvKernel::Fast, rows as u32, n as u32, 1);
        assert!(common::dispatch_threadgroups(
            &device,
            &fast,
            &[&w_buf, &s_buf, &b_buf, &x_buf, &y_buf],
            size(tg),
            size(tpg),
        ));
        read_buffer_bf16(&y_buf, rows * n)
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let alone: Vec<u16> = (0..m_max).flat_map(|r| run_fast(r, 1)).collect();
    let expected = cpu_qmv_bf16(AffineMatmul {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        x: &x,
        m: m_max,
        n,
        k,
        group_size: gs,
    });
    for m in [2usize, 4, 8, 13, 16, 27, 32, 45, 64] {
        assert!(
            narrow_matvec(n as u32, k as u32, 4, m as u32),
            "{m} rows: the fast matvec's"
        );
        assert_eq!(run_fast(0, m), alone[..m * n], "{m} rows: the one-row bits");
        let nax = QmmTKernel::Nax(NaxDequant::Loader);
        let nax_pso = baked_pipeline(
            &device,
            "quantized_qmm_nax",
            &qmm_t_kernel_name(
                nax,
                DequantDtype::Bf16,
                ScaleDtype::F16,
                gs as u32,
                4,
                false,
            ),
            [
                ConstantValue::int(0, k as i32),
                ConstantValue::int(1, n as i32),
                ConstantValue::int(2, m as i32),
            ]
            .into_iter()
            .chain(codes.constant())
            .collect(),
        )
        .expect("qmm_t nax pipeline");
        let x_buf = buffer_from_bytes(&device, &x_bytes[..m * k * 2]);
        let y_buf = zeroed_buffer(&device, m * n * 2);
        let (tg, tpg) = qmm_t_dispatch_shape(nax, m as u32, n as u32, 1);
        assert!(common::dispatch_threadgroups(
            &device,
            &nax_pso,
            &[&w_buf, &s_buf, &b_buf, &x_buf, &y_buf],
            size(tg),
            size(tpg),
        ));
        let gemm = read_buffer_bf16(&y_buf, m * n);
        let fast_rows: Vec<half::bf16> = alone[..m * n]
            .iter()
            .map(|&b| half::bf16::from_bits(b))
            .collect();
        for (tag, got) in [("fast", &fast_rows), ("nax", &gemm)] {
            let (idx, mv, ev, err, allowed) =
                worst_abs_error_vs_noise_floor(got, &expected[..m * n], k, 0.5);
            assert!(
                err <= allowed,
                "{m} rows, {tag}: abs_err={err:.5} at {idx} (allowed {allowed:.5}; metal={mv}, cpu={ev})"
            );
        }
        let (idx, mv, ev, err, allowed) = worst_abs_error_vs_noise_floor(&fast_rows, &gemm, k, 0.5);
        assert!(
            err <= allowed,
            "{m} rows, fast vs nax: abs_err={err:.5} at {idx} (allowed {allowed:.5}; fast={mv}, nax={ev})"
        );
    }
}
