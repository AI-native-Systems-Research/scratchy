// SPDX-License-Identifier: Apache-2.0
//! The one take of a stored weight's tensors ([`scratchy_tensors::stored`]): the loader
//! `#[forward]` generates for each storage calls it once per role, with the role's checkpoint
//! name and the element its storage states. It is the data→type door: the tensor's dtype and
//! extent are checked against the storage here, and nowhere after.

use anyhow::Result;
use scratchy_tensors::stored::Number;
use scratchy_tensors::{DType, DeviceAllocator, GpuTensor};

use crate::weights::GpuWeights;

/// How a role's element is stored, as its storage states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// A number format the storage names: the tensor is taken as stored, and must be this dtype.
    Stated(DType),
    /// Whatever dtype the checkpoint stores it in: taken as stored, and where the model pins its
    /// scale dtype (the dtype its kernels read scales as), it must be that one.
    Checkpoint,
    /// The model's activation dtype: the checkpoint's floats cast to it.
    Act,
    /// Whatever dtype the checkpoint stores it in, taken as stored: a tensor its op reads as
    /// the checkpoint holds it (a norm's gain, a router's input scale).
    AsStored,
    /// F32, the checkpoint's floats widened: a tensor its op computes with in f32 (a bias routing
    /// adds to its scores).
    F32,
}

/// A stored tensor that is not what its storage states.
#[derive(Debug)]
pub enum StoredError {
    Dtype {
        tensor: String,
        stored: DType,
        stated: DType,
    },
    Numel {
        tensor: String,
        stored: usize,
        stated: usize,
    },
    RowWidth {
        tensor: String,
        stored: Vec<usize>,
        stated: usize,
    },
    Shape {
        tensor: String,
        stored: Vec<usize>,
        stated: Vec<usize>,
    },
}

impl std::fmt::Display for StoredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dtype {
                tensor,
                stored,
                stated,
            } => write!(
                f,
                "`{tensor}` is {stored:?} in the checkpoint; its storage states {stated:?}"
            ),
            Self::Numel {
                tensor,
                stored,
                stated,
            } => write!(
                f,
                "`{tensor}` holds {stored} elements in the checkpoint; its storage states {stated}"
            ),
            Self::RowWidth {
                tensor,
                stored,
                stated,
            } => write!(
                f,
                "`{tensor}` is {stored:?} in the checkpoint; its storage states rows of {stated}"
            ),
            Self::Shape {
                tensor,
                stored,
                stated,
            } => write!(
                f,
                "`{tensor}` is {stored:?} in the checkpoint; its storage states {stated:?}"
            ),
        }
    }
}

impl std::error::Error for StoredError {}

impl Elem {
    /// The dtype it states, given the model's pinned scale dtype; `None` where it states none.
    pub(crate) fn dtype(self, pinned: Option<DType>) -> Option<DType> {
        match self {
            Self::Stated(d) => Some(d),
            Self::Checkpoint => pinned,
            Self::F32 => Some(DType::F32),
            Self::Act | Self::AsStored => None,
        }
    }
}

/// A stack of blocks `[H, R, C]` (a per-head matmul's, MLX's `MultiLinear`) as its `H·R` rows: a
/// block's scale and offset run along its row, so each row reads its own wherever it sits.
fn as_rows(t: GpuTensor) -> GpuTensor {
    match t.ndim() {
        3 => {
            let (blocks, rows, cols) = (t.dim(0), t.dim(1), t.dim(2));
            t.reshape(&[blocks * rows, cols])
        }
        _ => t,
    }
}

/// `dtype`, the tensor `name`'s, against the dtype `stated` (where one is).
fn check_dtype(name: &str, dtype: DType, stated: Option<DType>) -> Result<()> {
    match stated {
        Some(stated) if dtype != stated => Err(StoredError::Dtype {
            tensor: name.to_string(),
            stored: dtype,
            stated,
        }
        .into()),
        _ => Ok(()),
    }
}

/// The tensor `name`, stored as `elem` states: taken as stored, or cast to the activation dtype.
fn take_as<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
) -> Result<GpuTensor> {
    let t = match elem {
        Elem::Stated(_) | Elem::Checkpoint | Elem::AsStored => gw.take_keep_dtype(name)?,
        Elem::Act => gw.take(name)?,
        Elem::F32 => gw.take_as_dtype(name, DType::F32)?,
    };
    check_dtype(name, t.dtype(), elem.dtype(gw.rmsnorm_scale_dtype()))?;
    Ok(t)
}

/// The tensor `name`, stored as `elem` states, holding `numel` elements.
pub fn take<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
    numel: usize,
) -> Result<GpuTensor> {
    let t = take_as(gw, name, elem)?;
    if t.numel() != numel {
        return Err(StoredError::Numel {
            tensor: name.to_string(),
            stored: t.numel(),
            stated: numel,
        }
        .into());
    }
    Ok(as_rows(t))
}

/// One part of a manifest-packed weight: its bytes and rows, stored as `want` states (where it
/// states a dtype) in rows of `cols`.
fn part<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    want: Option<DType>,
    cols: usize,
) -> Result<(Vec<u8>, usize, DType)> {
    let (bytes, shape, dtype) = gw.copy_cpu(name)?;
    if let Some(stated) = want
        && dtype != stated
    {
        return Err(StoredError::Dtype {
            tensor: name.to_string(),
            stored: dtype,
            stated,
        }
        .into());
    }
    match shape[..] {
        [rows, c] if c == cols => Ok((bytes, rows, dtype)),
        _ => Err(StoredError::RowWidth {
            tensor: name.to_string(),
            stored: shape,
            stated: cols,
        }
        .into()),
    }
}

/// The tensors `names`, each stored as `elem` states in rows of `cols`, as one: their rows in
/// order, each part at the first's dtype. Each stays in the store, as another weight may be built
/// from it too.
pub fn take_rows<A: DeviceAllocator, const N: usize>(
    gw: &mut GpuWeights<A>,
    names: [&str; N],
    elem: Elem,
    cols: usize,
) -> Result<GpuTensor> {
    const {
        assert!(
            N > 1,
            "a manifest-packed weight concatenates two tensors or more"
        )
    };
    let stated = elem.dtype(gw.rmsnorm_scale_dtype());
    let (mut bytes, mut rows, dtype) = part(gw, names[0], stated, cols)?;
    for name in &names[1..] {
        let (b, r, _) = part(gw, name, Some(dtype), cols)?;
        bytes.extend_from_slice(&b);
        rows += r;
    }
    gw.alloc_packed_from_host(&bytes, &[rows, cols], dtype)
}

/// An expert bank's tensor `name`: every expert's `[N, W]`, stacked `[E, N, W]` (or the same rows,
/// `[E·N, W]`), stored as `elem` states. Taken whole, as stored.
pub fn take_bank<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
    [experts, rows, cols]: [usize; 3],
) -> Result<GpuTensor> {
    let t = take_as(gw, name, elem)?;
    match *t.shape() {
        [e, n, w] if [e, n, w].map(|d| d as usize) == [experts, rows, cols] => Ok(t),
        [r, w] if (r as usize, w as usize) == (experts * rows, cols) => {
            Ok(t.reshape(&[experts, rows, cols]))
        }
        _ => Err(StoredError::Shape {
            tensor: name.to_string(),
            stored: t.shape().iter().map(|&d| d as usize).collect(),
            stated: vec![experts, rows, cols],
        }
        .into()),
    }
}

/// An expert bank whose checkpoint holds each of its `E` experts' own `[N, W]` at
/// `{stem}.{e}.{leaf}`, stored as `elem` states, as one `[E, N, W]` tensor: one allocation, each
/// expert's copied into its slab.
pub fn take_experts<A: DeviceAllocator, const E: usize>(
    gw: &mut GpuWeights<A>,
    stem: &str,
    leaf: &str,
    elem: Elem,
    [rows, cols]: [usize; 2],
) -> Result<GpuTensor> {
    let names: [String; E] = std::array::from_fn(|e| format!("{stem}.{e}.{leaf}"));
    gw.take_stacked(&names, [rows, cols], elem)
}

/// The `P` expert banks a checkpoint fuses into the one tensor `name`, `[E, P·N, W]` (each
/// expert's rows the banks' rows in order), stored as `elem` states: each bank `[E, N, W]`. One
/// bank is the tensor itself, taken whole.
pub fn take_parts<A: DeviceAllocator, const P: usize>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
    [experts, rows, cols]: [usize; 3],
) -> Result<[GpuTensor; P]> {
    if P == 1 {
        return take_bank(gw, name, elem, [experts, rows, cols]).map(|t| [t; P]);
    }
    gw.take_split::<P>(name, [experts, rows, cols], elem)
}

/// The tensor `name`, of extents `shape` exactly, stored as `elem` states: taken whole.
pub fn take_shaped<A: DeviceAllocator, const R: usize>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
    shape: [usize; R],
) -> Result<GpuTensor> {
    let t = take_as(gw, name, elem)?;
    let stored: Vec<usize> = t.shape().iter().map(|&d| d as usize).collect();
    if stored != shape {
        return Err(StoredError::Shape {
            tensor: name.to_string(),
            stored,
            stated: shape.to_vec(),
        }
        .into());
    }
    Ok(t)
}

/// A number a dequant reads, and the dtype a tensor of it is held as.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub number: Number,
    pub dtype: DType,
}

/// A storage's codes as a dequant reads them: the tensor at `suffix`, each code a `code`, a row's
/// packed least-significant bit first into little-endian `word`s.
#[derive(Clone, Copy, Debug)]
pub struct Codes {
    pub suffix: &'static str,
    pub code: Number,
    pub word: Held,
}

/// A scale's or offset's element: a number its storage states, or the checkpoint's float.
#[derive(Clone, Copy, Debug)]
pub enum BlockElem {
    Stated(Held),
    Checkpoint,
}

/// A scale's or offset's tensor as a dequant reads it: one `elem` per block of the weight, each
/// `block` (`[rows, cols]`, `None` a whole axis).
#[derive(Clone, Copy, Debug)]
pub struct Blocks {
    pub suffix: &'static str,
    pub elem: BlockElem,
    pub block: [Option<usize>; 2],
}

/// The float format of a checkpoint's float dtype.
fn float_number(name: &str, dtype: DType) -> Result<Number> {
    let (exp, man) = match dtype {
        DType::F16 => (5, 10),
        DType::BF16 => (8, 7),
        DType::F32 => (8, 23),
        _ => anyhow::bail!("`{name}` is {dtype:?} in the checkpoint; its storage states a float"),
    };
    Ok(Number::Float {
        signed: true,
        exp,
        man,
    })
}

/// The value of the `number` whose bits are `raw`: an integer's, or a float's (a float of no
/// mantissa, `ue8m0`, a power of two at every exponent).
fn decode(number: Number, raw: u64) -> f32 {
    match number {
        Number::Uint(_) => raw as f32,
        Number::Int(n) => {
            let shift = 64 - u32::from(n);
            ((raw << shift) as i64 >> shift) as f32
        }
        Number::Float { signed, exp, man } => {
            let (exp, man) = (u32::from(exp), u32::from(man));
            let negative = signed && (raw >> (exp + man)) & 1 == 1;
            let e = ((raw >> man) & ((1 << exp) - 1)) as i32;
            let m = (raw & ((1 << man) - 1)) as f32 / (1u64 << man) as f32;
            let bias = (1i32 << (exp - 1)) - 1;
            let magnitude = match (man, e) {
                (0, _) => 2f32.powi(e - bias),
                (_, 0) => m * 2f32.powi(1 - bias),
                _ => (1.0 + m) * 2f32.powi(e - bias),
            };
            if negative { -magnitude } else { magnitude }
        }
    }
}

/// The `width`-bit field at bit `at` of `bytes`, least-significant bit first.
fn bits_at(bytes: &[u8], at: usize, width: u32) -> u64 {
    let first = at / 8;
    let mut window = [0u8; 8];
    let end = bytes.len().min(first + 8);
    window[..end - first].copy_from_slice(&bytes[first..end]);
    (u64::from_le_bytes(window) >> (at % 8)) & ((1u64 << width) - 1)
}

/// A scale's or offset's tensor of a weight `[rows, cols]`, removed from the store and decoded:
/// its values, its blocks' `[rows, cols]`, and its dtype.
fn take_blocks<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    stem: &str,
    blocks: Blocks,
    [rows, cols]: [usize; 2],
) -> Result<(Vec<f32>, [usize; 2], DType)> {
    use rayon::prelude::*;
    let name = format!("{stem}.{}", blocks.suffix);
    let block = [
        blocks.block[0].unwrap_or(rows),
        blocks.block[1].unwrap_or(cols),
    ];
    let elem = match blocks.elem {
        BlockElem::Stated(held) => Elem::Stated(held.dtype),
        BlockElem::Checkpoint => Elem::Checkpoint,
    };
    let part = gw.remove_part(&name, elem, &[rows / block[0], cols / block[1]], None)?;
    let number = match blocks.elem {
        BlockElem::Stated(held) => held.number,
        BlockElem::Checkpoint => float_number(&name, part.dtype())?,
    };
    let size = part.dtype().size_bytes();
    let values = (part.bytes().par_chunks_exact(size))
        .map(|b| decode(number, bits_at(b, 0, number.bits())))
        .collect();
    Ok((values, block, part.dtype()))
}

/// The weight at `stem`, `[rows, cols]`, stored as `codes` scaled by `scale` (and offset by
/// `offset`), as the dense weight its op reads: `w = decode(code) · scale[block] (+
/// offset[block])`, computed in `f32` and rounded once to the model's activation dtype (the
/// scale's own float where the model casts to none).
pub fn take_dequant<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    stem: &str,
    codes: Codes,
    scale: Blocks,
    offset: Option<Blocks>,
    [rows, cols]: [usize; 2],
) -> Result<GpuTensor> {
    use rayon::prelude::*;
    let width = codes.code.bits();
    let words = cols * width as usize / codes.word.number.bits() as usize;
    let name = format!("{stem}.{}", codes.suffix);
    let packed = gw.remove_part(&name, Elem::Stated(codes.word.dtype), &[rows, words], None)?;
    let (scales, scale_block, scale_dtype) = take_blocks(gw, stem, scale, [rows, cols])?;
    let offsets = match offset {
        Some(offset) => Some(take_blocks(gw, stem, offset, [rows, cols])?),
        None => None,
    };
    let out = match (gw.target_dtype(), scale.elem) {
        (Some(target), _) => target,
        (None, BlockElem::Checkpoint) => scale_dtype,
        (None, BlockElem::Stated(_)) => DType::F32,
    };
    float_number("the dequantized weight", out)?;
    let at = |values: &[f32], [bn, bk]: [usize; 2], r: usize, c: usize| {
        values[(r / bn) * (cols / bk) + c / bk]
    };
    let row_bytes = words * codes.word.dtype.size_bytes();
    let size = out.size_bytes();
    gw.alloc_packed_with(&[rows, cols], out, |dst| {
        (dst.par_chunks_exact_mut(cols * size).enumerate()).for_each(|(r, d)| {
            let row = &packed.bytes()[r * row_bytes..(r + 1) * row_bytes];
            for (c, d) in d.chunks_exact_mut(size).enumerate() {
                let code = decode(codes.code, bits_at(row, c * width as usize, width));
                let mut w = code * at(&scales, scale_block, r, c);
                if let Some((offsets, block, _)) = &offsets {
                    w += at(offsets, *block, r, c);
                }
                match out {
                    DType::F16 => d.copy_from_slice(&half::f16::from_f32(w).to_le_bytes()),
                    DType::BF16 => d.copy_from_slice(&half::bf16::from_f32(w).to_le_bytes()),
                    _ => d.copy_from_slice(&w.to_le_bytes()),
                }
            }
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::{bytes, store};

    /// An affine storage's codes, `bits` wide in `u32` words, scaled and offset per group of
    /// `group` along a row by the checkpoint's floats.
    fn affine(bits: u8, group: usize) -> (Codes, Blocks, Blocks) {
        let blocks = |suffix| Blocks {
            suffix,
            elem: BlockElem::Checkpoint,
            block: [Some(1), Some(group)],
        };
        (
            Codes {
                suffix: "weight",
                code: Number::Uint(bits),
                word: Held {
                    number: Number::Uint(32),
                    dtype: DType::U32,
                },
            },
            blocks("scales"),
            blocks("biases"),
        )
    }

    /// A pseudo-random byte stream (an LCG): the same on every run.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect()
    }

    /// Scales and offsets as finite `bf16`s of modest size.
    fn halves(len: usize, seed: u32) -> Vec<u8> {
        let noise = noise(len, seed);
        (noise.as_chunks::<2>().0.iter())
            .flat_map(|[b, _]| half::bf16::from_f32((f32::from(*b) - 128.0) / 64.0).to_le_bytes())
            .collect()
    }

    /// An affine weight dequantized from its storage is, byte for byte, MLX's affine dequant at
    /// every width it packs (a 3-bit row's codes straddling bytes included).
    #[test]
    fn an_affine_dequant_is_mlx_s() {
        let (rows, cols, group) = (4, 128, 64);
        for bits in [2u8, 3, 4, 8] {
            let words = cols * usize::from(bits) / 32;
            let codes = noise(rows * words * 4, u32::from(bits));
            let groups = rows * cols / group;
            let (scales, biases) = (halves(groups * 2, 7), halves(groups * 2, 11));
            let mut gw = store(&[
                ("w.weight", &[rows, words], DType::U32, codes.clone()),
                (
                    "w.scales",
                    &[rows, cols / group],
                    DType::BF16,
                    scales.clone(),
                ),
                (
                    "w.biases",
                    &[rows, cols / group],
                    DType::BF16,
                    biases.clone(),
                ),
            ]);
            let (c, s, o) = affine(bits, group);
            let t = take_dequant(&mut gw, "w", c, s, Some(o), [rows, cols]).expect("dequantizes");
            let mlx = scratchy_quantizations::affine::affine_dequant_b4_to_dtype(
                &codes,
                &scales,
                &biases,
                rows,
                cols,
                group as u32,
                u32::from(bits),
                DType::BF16,
                DType::BF16,
            )
            .expect("mlx dequantizes");
            assert_eq!((t.dtype(), bytes(t)), (DType::BF16, mlx), "{bits}-bit");
        }
    }

    /// An e4m3 weight scaled per row by an `f32` is each code's value times its row's scale; an
    /// `ue8m0`-scaled signed integer is its value times a power of two.
    #[test]
    fn a_float_or_integer_code_dequantizes_by_its_number() {
        let e4m3 = Number::Float {
            signed: true,
            exp: 4,
            man: 3,
        };
        // 0x38 = 1.0, 0xC0 = -2.0, 0x01 = 2^-9 (the least subnormal), 0x7E = 448.
        let mut gw = store(&[
            (
                "w.weight",
                &[2, 2],
                DType::Fp8E4m3,
                vec![0x38, 0xC0, 0x01, 0x7E],
            ),
            (
                "w.weight_scale",
                &[2, 1],
                DType::F32,
                [2f32, 0.5].map(f32::to_le_bytes).concat(),
            ),
        ]);
        let codes = Codes {
            suffix: "weight",
            code: e4m3,
            word: Held {
                number: e4m3,
                dtype: DType::Fp8E4m3,
            },
        };
        let scale = Blocks {
            suffix: "weight_scale",
            elem: BlockElem::Checkpoint,
            block: [Some(1), None],
        };
        let t = take_dequant(&mut gw, "w", codes, scale, None, [2, 2]).expect("dequantizes");
        let want = [2.0f32, -4.0, 2f32.powi(-10), 224.0];
        assert_eq!(bytes(t), want.map(f32::to_le_bytes).concat());
        // Signed 4-bit codes 7 and -8 (0x87), scaled by 2^(130-127) = 8.
        let ue8m0 = Number::Float {
            signed: false,
            exp: 8,
            man: 0,
        };
        let mut gw = store(&[
            ("w.weight", &[1, 1], DType::U8, vec![0x87]),
            ("w.scales", &[1, 1], DType::U8, vec![130]),
        ]);
        let codes = Codes {
            suffix: "weight",
            code: Number::Int(4),
            word: Held {
                number: Number::Uint(8),
                dtype: DType::U8,
            },
        };
        let scale = Blocks {
            suffix: "scales",
            elem: BlockElem::Stated(Held {
                number: ue8m0,
                dtype: DType::U8,
            }),
            block: [Some(1), Some(2)],
        };
        let t = take_dequant(&mut gw, "w", codes, scale, None, [1, 2]).expect("dequantizes");
        assert_eq!(bytes(t), [56f32, -64.0].map(f32::to_le_bytes).concat());
    }

    /// A per-expert bank is each expert's tensor at `{stem}.{e}.{leaf}`, stacked; one at another
    /// dtype than its storage states is refused by name.
    #[test]
    fn a_per_expert_bank_stacks_each_experts_tensor() {
        let mut gw = store(&[
            ("x.0.p.weight", &[1, 2], DType::Fp8E4m3, vec![0, 1]),
            ("x.1.p.weight", &[1, 2], DType::Fp8E4m3, vec![2, 3]),
        ]);
        let elem = Elem::Stated(DType::Fp8E4m3);
        let t = take_experts::<_, 2>(&mut gw, "x", "p.weight", elem, [1, 2]).expect("stacks");
        assert_eq!(t.shape(), [2, 1, 2]);
        assert_eq!(bytes(t), [0, 1, 2, 3]);
        let mut gw = store(&[
            ("x.0.p.weight", &[1, 2], DType::U8, vec![0, 1]),
            ("x.1.p.weight", &[1, 2], DType::U8, vec![2, 3]),
        ]);
        let err = take_experts::<_, 2>(&mut gw, "x", "p.weight", elem, [1, 2]).unwrap_err();
        assert!(err.to_string().contains("`x.0.p.weight` is U8"), "{err}");
    }

    /// A fused tensor's banks are each expert's rows in order; a lone bank is the tensor whole,
    /// held `[E, N, W]` though its checkpoint states the same rows `[E·N, W]`.
    #[test]
    fn a_fused_tensor_splits_into_its_banks() {
        let mut gw = store(&[("gu", &[2, 2, 1], DType::BF16, (0u8..8).collect())]);
        let [g, u] = take_parts::<_, 2>(&mut gw, "gu", Elem::Act, [2, 1, 1]).expect("splits");
        assert_eq!(bytes(g), [0, 1, 4, 5]);
        assert_eq!(bytes(u), [2, 3, 6, 7]);
        let mut gw = store(&[("d", &[4, 1], DType::BF16, vec![0; 8])]);
        let [d] = take_parts::<_, 1>(&mut gw, "d", Elem::Act, [2, 2, 1]).expect("takes");
        assert_eq!(d.shape(), [2, 2, 1]);
        let mut gw = store(&[("d", &[2, 2, 2], DType::BF16, vec![0; 16])]);
        assert!(take_parts::<_, 1>(&mut gw, "d", Elem::Act, [2, 2, 1]).is_err());
    }
}
