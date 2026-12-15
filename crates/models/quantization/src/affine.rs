// SPDX-License-Identifier: Apache-2.0
//! Pure MLX-affine 4-bit dequantization math (backend-neutral).
//!
//! `affine_dequant_b4_to_dtype` turns the three on-disk MLX-affine int4
//! safetensors entries — packed weight nibbles (`U32`, two per byte), per-group
//! `scales` and `biases` (`F16`/`BF16`, 2 bytes each) — into a dense `[N, K]`
//! `F16`/`BF16` weight, as raw little-endian bytes. The dequant rule is
//! `w[i] = nibble[i] * scale[group(i)] + bias[group(i)]`, computed through an
//! `f32` intermediate so the single FMA rounding matches the kernel's
//! hardware fp16/bf16 FMA (see `cpu_golden::affine_dequantize_b4_*` in
//! scratchy-forward-compiler).
//!
//! No tensor store, no device, no backend — callers fetch the bytes (via the
//! neutral `WeightSource`) and pass them in. The numerics are byte-for-byte the
//! arithmetic that previously lived in `GpuWeights::take_affine_dequant_b4_bytes`.

use anyhow::Result;
use rayon::prelude::*;
use scratchy_tensors::DType;

/// A 2-byte float format: what the scales, biases and output may be.
#[derive(Clone, Copy)]
enum Half {
    F16,
    Bf16,
}

impl Half {
    fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::BF16 => Some(Self::Bf16),
            _ => None,
        }
    }

    fn decode(self, bits: u16) -> f32 {
        match self {
            Self::F16 => half::f16::from_bits(bits).to_f32(),
            Self::Bf16 => half::bf16::from_bits(bits).to_f32(),
        }
    }

    fn encode(self, v: f32) -> u16 {
        match self {
            Self::F16 => half::f16::from_f32(v).to_bits(),
            Self::Bf16 => half::bf16::from_f32(v).to_bits(),
        }
    }
}

/// One MLX-affine quantized weight as a checkpoint stores it: packed codes,
/// per-group scales and biases, and the geometry they decode at.
#[derive(Clone, Copy)]
pub struct AffineWeight<'a> {
    /// Packed codes, `n * k * bits / 8` bytes (low bits first).
    pub weight_bytes: &'a [u8],
    /// `n_groups` elements of `scale_dtype` (`F16` or `BF16`), 2 bytes each,
    /// where `n_groups = n * k / group_size`.
    pub scales_bytes: &'a [u8],
    /// Same layout as `scales_bytes`.
    pub biases_bytes: &'a [u8],
    /// Dequantized output rows.
    pub n: usize,
    /// Dequantized output columns, in elements (i.e. `packed_cols * 8`).
    pub k: usize,
    /// Affine group width along `k`.
    pub group_size: u32,
    /// 2, 3, 4 or 8.
    pub bits: u32,
    /// Dtype of the scales/biases (`F16` or `BF16`).
    pub scale_dtype: DType,
}

/// CPU-dequantize one MLX-affine weight to dense `[N, K]` bytes of
/// `dtype_out` (`F16` or `BF16`).
///
/// Returns the dequantized `[N, K]` weight as `n * k * 2` little-endian bytes.
pub fn affine_dequant_b4_to_dtype(weight: AffineWeight<'_>, dtype_out: DType) -> Result<Vec<u8>> {
    let AffineWeight {
        weight_bytes,
        scales_bytes,
        biases_bytes,
        n,
        k,
        group_size,
        bits,
        scale_dtype,
    } = weight;
    anyhow::ensure!(
        bits == 2 || bits == 3 || bits == 4 || bits == 8,
        "affine_dequant_b4_to_dtype: only bits=2, bits=3, bits=4 or bits=8 is supported, got bits={bits}"
    );
    let Some(out_half) = Half::of(dtype_out) else {
        anyhow::bail!("affine_dequant_b4_to_dtype: dtype_out must be F16 or BF16, got {dtype_out}");
    };
    let Some(scale_half) = Half::of(scale_dtype) else {
        anyhow::bail!(
            "affine_dequant_b4_to_dtype: scale_dtype must be F16 or BF16, got {scale_dtype}"
        );
    };
    anyhow::ensure!(
        k.is_multiple_of(group_size as usize),
        "affine_dequant_b4_to_dtype: K={k} not divisible by group_size={group_size}"
    );
    let n_groups = (n * k) / group_size as usize;

    // bits=4 packs two nibbles per byte (n*k/2 bytes); bits=8 stores one
    // element per byte (n*k bytes); bits=2 and bits=3 pack a continuous
    // LSB-first bitstream (n*k/4 and n*k*3/8 bytes — element i spans bits
    // [bits*i, bits*(i+1)) of the little-endian byte array, exactly MLX's
    // `qdot` layout). K is a multiple of group_size ∈ {32, 64, 128}, so the
    // row's bitstream never straddles a byte boundary mid-row: bits*K is a
    // multiple of 8.
    let n_packed_bytes = match bits {
        2 => n * k / 4,
        4 => n * k / 2,
        8 => n * k,
        _ => n * k * 3 / 8,
    };
    anyhow::ensure!(
        weight_bytes.len() == n_packed_bytes,
        "affine_dequant_b4_to_dtype: packed weight bytes {} != expected {}",
        weight_bytes.len(),
        n_packed_bytes,
    );
    anyhow::ensure!(
        scales_bytes.len() == n_groups * 2 && biases_bytes.len() == n_groups * 2,
        "affine_dequant_b4_to_dtype: scales/biases byte length mismatch \
         (scales={} biases={} expected={})",
        scales_bytes.len(),
        biases_bytes.len(),
        n_groups * 2,
    );
    let s_halves =
        unsafe { std::slice::from_raw_parts(scales_bytes.as_ptr() as *const u16, n_groups) };
    let b_halves =
        unsafe { std::slice::from_raw_parts(biases_bytes.as_ptr() as *const u16, n_groups) };

    // f32-intermediate FMA single-rounding matches the kernel's
    // hardware fp16/bf16 FMA — see the matching note on
    // `cpu_golden::affine_dequantize_b4_*` in scratchy-forward-compiler.
    let mut out_bytes = vec![0u8; n * k * 2];
    let gs = group_size as usize;
    let out_halves =
        unsafe { std::slice::from_raw_parts_mut(out_bytes.as_mut_ptr() as *mut u16, n * k) };
    // MLX casts F16 → BF16 inline at kernel time (`T scale = scales[gindex]`
    // with `T = bfloat`); we do the same here at dequant time. The f32
    // intermediate covers the cross-dtype expansion exactly (F16 fits in f32
    // mantissa).
    let store = |out_halves: &mut [u16], idx: usize, v: f32| out_halves[idx] = out_half.encode(v);
    // A run of whole rows: its codes, its groups' scales and biases, its outputs.
    let dequant =
        |weight_bytes: &[u8], s_halves: &[u16], b_halves: &[u16], out_halves: &mut [u16]| {
            if bits == 4 {
                for (offset, &byte) in weight_bytes.iter().enumerate() {
                    let oindex = offset * 2;
                    let gindex = oindex / gs;
                    let scale = scale_half.decode(s_halves[gindex]);
                    let bias = scale_half.decode(b_halves[gindex]);
                    let lo = (byte & 0x0f) as f32;
                    let hi = ((byte >> 4) & 0x0f) as f32;
                    store(out_halves, oindex, scale * lo + bias);
                    store(out_halves, oindex + 1, scale * hi + bias);
                }
            } else if bits == 2 {
                // Continuous LSB-first bitstream: element i's 2 code bits live at
                // bit offset 2*i of the (little-endian) byte array — 4 codes per
                // byte, none straddling (2 divides 8). group_size (32/64/128) is a
                // multiple of 4, so a byte's 4 codes all share one group. Mirrors
                // MLX's `qdot` bits==2 shifts.
                for (b, &byte) in weight_bytes.iter().enumerate() {
                    let gindex = (b * 4) / gs;
                    let scale = scale_half.decode(s_halves[gindex]);
                    let bias = scale_half.decode(b_halves[gindex]);
                    for j in 0..4 {
                        let code = ((byte >> (2 * j)) & 0x03) as f32;
                        store(out_halves, b * 4 + j, scale * code + bias);
                    }
                }
            } else if bits == 3 {
                // Continuous LSB-first bitstream: element i's 3 code bits live at
                // bit offset 3*i of the (little-endian) byte array. 8 elements span
                // bits [0, 24) — exactly 3 bytes — and since group_size (32/64/128)
                // is a multiple of 8, every 8-element run starts byte-aligned at
                // byte 3*(i/8). Mirrors MLX's `qdot` bits==3 shifts so a code that
                // straddles a byte boundary decodes identically to the GPU
                // kernels.
                let total = out_halves.len();
                let (packs, _rem) = weight_bytes.as_chunks::<3>();
                for (g, chunk) in packs.iter().enumerate() {
                    let triple =
                        (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                    for j in 0..8 {
                        let oindex = g * 8 + j;
                        if oindex >= total {
                            break;
                        }
                        let code = ((triple >> (3 * j)) & 0x07) as f32;
                        let gindex = oindex / gs;
                        let scale = scale_half.decode(s_halves[gindex]);
                        let bias = scale_half.decode(b_halves[gindex]);
                        store(out_halves, oindex, scale * code + bias);
                    }
                }
            } else {
                // bits == 8: one element per byte, value in 0..=255.
                for (oindex, &byte) in weight_bytes.iter().enumerate() {
                    let gindex = oindex / gs;
                    let scale = scale_half.decode(s_halves[gindex]);
                    let bias = scale_half.decode(b_halves[gindex]);
                    store(out_halves, oindex, scale * (byte as f32) + bias);
                }
            }
        };
    // Rows are independent — K is a whole number of groups and of packed bytes (`bits * K` is a
    // multiple of 8), so no group or byte spans two rows — and dequantize in parallel: serially this
    // was 31 ms of gemma-4-26b's load (its thirty routers).
    let rows = (1 << 16) / k + 1;
    let (row_bytes, row_groups) = (n_packed_bytes / n.max(1), k / gs);
    out_halves
        .par_chunks_mut(rows * k)
        .zip(weight_bytes.par_chunks(rows * row_bytes))
        .zip(s_halves.par_chunks(rows * row_groups))
        .zip(b_halves.par_chunks(rows * row_groups))
        .for_each(|(((out, w), s), b)| dequant(w, s, b, out));

    Ok(out_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack `codes` (each in 0..8) as MLX's continuous LSB-first 3-bit
    /// bitstream: code i occupies bits [3i, 3i+3) of the little-endian
    /// byte array. Independent of the dequant loop's byte-pair reads —
    /// written straight from the bit-offset definition so a wrong shift
    /// in either direction fails the round-trip.
    fn pack_b3(codes: &[u8]) -> Vec<u8> {
        let n_bytes = codes.len() * 3 / 8;
        let mut out = vec![0u8; n_bytes];
        for (i, &c) in codes.iter().enumerate() {
            let bit = 3 * i;
            let byte = bit / 8;
            let off = bit % 8;
            out[byte] |= c << off;
            if off + 3 > 8 {
                let spill = off + 3 - 8;
                out[byte + 1] |= c >> (3 - spill);
            }
        }
        out
    }

    /// 3-bit codes whose boundaries straddle bytes: element 2 starts at
    /// bit 6 (2 bits in byte 0, 1 in byte 1), element 8 at bit 24 (byte
    /// aligned). Codes chosen to exercise every shift residue of one
    /// byte-pair.
    #[test]
    fn affine_dequant_b3_bitstream_straddles_bytes() {
        let codes: Vec<u8> = vec![
            0b000, 0b111, 0b010, 0b101, 0b011, 0b110, 0b001, 0b100, 0b111, 0b000, 0b101, 0b010,
            0b110, 0b001, 0b100, 0b011,
        ];
        let (n, k) = (1usize, codes.len());
        // gs=16 keeps K=16 a multiple of the group; the bit math is
        // group-agnostic.
        let gs = 16u32;
        let packed = pack_b3(&codes);
        assert_eq!(packed.len(), codes.len() * 3 / 8);
        // One group covering the whole row.
        let scale_f = 0.5f32;
        let bias_f = -1.25f32;
        let scale = half::f16::from_f32(scale_f).to_bits().to_le_bytes();
        let bias = half::f16::from_f32(bias_f).to_bits().to_le_bytes();
        let out = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &packed,
                scales_bytes: &scale,
                biases_bytes: &bias,
                n,
                k,
                group_size: gs,
                bits: 3,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        let out_halves = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u16, n * k) };
        for (i, &c) in codes.iter().enumerate() {
            let want = half::f16::from_f32(scale_f * (c as f32) + bias_f).to_bits();
            assert_eq!(out_halves[i], want, "element {i} (code {c:03b})");
        }
    }

    /// Multi-group, multi-row: every element must pick its OWN group's
    /// scale/bias — a group-index off-by-one inside the straddling
    /// bitstream fails here.
    #[test]
    fn affine_dequant_b3_groups_and_rows() {
        let (n, k, gs) = (2usize, 64, 32);
        let codes: Vec<u8> = (0..n * k).map(|i| (i % 8) as u8).collect();
        let packed = pack_b3(&codes);
        let n_groups = n * k / gs;
        let scales: Vec<u8> = (0..n_groups)
            .flat_map(|g| {
                half::f16::from_f32(0.25 * (g as f32) + 0.5)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let biases: Vec<u8> = (0..n_groups)
            .flat_map(|g| {
                half::f16::from_f32(-0.125 * (g as f32))
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let out = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &packed,
                scales_bytes: &scales,
                biases_bytes: &biases,
                n,
                k,
                group_size: gs as u32,
                bits: 3,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        let out_halves = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u16, n * k) };
        for (i, &c) in codes.iter().enumerate() {
            let g = i / gs;
            let s = 0.25 * (g as f32) + 0.5;
            let b = -0.125 * (g as f32);
            let want = half::f16::from_f32(s * (c as f32) + b).to_bits();
            assert_eq!(out_halves[i], want, "element {i}");
        }
    }

    /// Pack `codes` (each in 0..4) as MLX's continuous LSB-first 2-bit
    /// bitstream: code i occupies bits [2i, 2i+2) of the little-endian
    /// byte array — 4 codes per byte, no straddle. Written straight from
    /// the bit-offset definition (independent of the dequant loop's shift
    /// direction) so a wrong shift in either direction fails the
    /// round-trip.
    fn pack_b2(codes: &[u8]) -> Vec<u8> {
        let n_bytes = codes.len() / 4;
        let mut out = vec![0u8; n_bytes];
        for (i, &c) in codes.iter().enumerate() {
            out[i / 4] |= c << (2 * (i % 4));
        }
        out
    }

    /// 2-bit codes across several bytes and groups: every element must pick
    /// its OWN group's scale/bias and its OWN 2-bit lane — a lane-order or
    /// group-index error fails here.
    #[test]
    fn affine_dequant_b2_lanes_and_groups() {
        let (n, k, gs) = (2usize, 64, 32);
        let codes: Vec<u8> = (0..n * k).map(|i| (i % 4) as u8).collect();
        let packed = pack_b2(&codes);
        assert_eq!(packed.len(), n * k / 4);
        let n_groups = n * k / gs;
        let scales: Vec<u8> = (0..n_groups)
            .flat_map(|g| {
                half::f16::from_f32(0.25 * (g as f32) + 0.5)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let biases: Vec<u8> = (0..n_groups)
            .flat_map(|g| {
                half::f16::from_f32(-0.125 * (g as f32))
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let out = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &packed,
                scales_bytes: &scales,
                biases_bytes: &biases,
                n,
                k,
                group_size: gs as u32,
                bits: 2,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        let out_halves = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u16, n * k) };
        for (i, &c) in codes.iter().enumerate() {
            let g = i / gs;
            let s = 0.25 * (g as f32) + 0.5;
            let b = -0.125 * (g as f32);
            let want = half::f16::from_f32(s * (c as f32) + b).to_bits();
            assert_eq!(out_halves[i], want, "element {i}");
        }
    }

    /// bits=4 and bits=8 must remain byte-identical to the pre-b3 shapes:
    /// the packed-byte count formula changed shape, so pin it. bits=2's
    /// count (n*k/4) is pinned here too.
    #[test]
    fn affine_dequant_b4_b8_shapes_unchanged() {
        let (n, k, gs) = (2usize, 64, 32);
        let w2 = vec![0x1bu8; n * k / 4];
        let w4 = vec![0x12u8; n * k / 2];
        let w8 = vec![0xabu8; n * k];
        let n_groups = n * k / gs;
        let scales: Vec<u8> = vec![0x00; n_groups * 2];
        let biases: Vec<u8> = vec![0x00; n_groups * 2];
        let out4 = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &w4,
                scales_bytes: &scales,
                biases_bytes: &biases,
                n,
                k,
                group_size: gs as u32,
                bits: 4,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        assert_eq!(out4.len(), n * k * 2);
        let out8 = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &w8,
                scales_bytes: &scales,
                biases_bytes: &biases,
                n,
                k,
                group_size: gs as u32,
                bits: 8,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        assert_eq!(out8.len(), n * k * 2);
        let out2 = affine_dequant_b4_to_dtype(
            AffineWeight {
                weight_bytes: &w2,
                scales_bytes: &scales,
                biases_bytes: &biases,
                n,
                k,
                group_size: gs as u32,
                bits: 2,
                scale_dtype: DType::F16,
            },
            DType::F16,
        )
        .unwrap();
        assert_eq!(out2.len(), n * k * 2);
    }
}
