// SPDX-License-Identifier: Apache-2.0
//! The takes of a stored weight's tensors ([`scratchy_tensors::stored`]): the loader `#[forward]`
//! generates for each storage calls one per role, with the role's checkpoint name, its declared
//! extents and the rule its storage states the element by, a type per rule ([`Elem`]), so each
//! take is compiled to its rule. Each goes through the one door ([`GpuWeights::door`]): the
//! tensor's header is checked against the extents and the rule there, before any byte is read,
//! and nowhere after.

use std::marker::PhantomData;

use anyhow::Result;
use scratchy_tensors::stored::Number;
use scratchy_tensors::{DType, DeviceAllocator, GpuTensor, Home};

use crate::weights::GpuWeights;

/// A dtype a storage states, as a type.
pub trait Dtype {
    const DTYPE: DType;
}

/// Each [`DType`] as a [`Dtype`].
pub mod dtype {
    use super::{DType, Dtype};

    macro_rules! dtypes {
        ($($d:ident),+ $(,)?) => {$(
            #[doc = concat!("`DType::", stringify!($d), "`, as a [`Dtype`].")]
            pub enum $d {}
            impl Dtype for $d {
                const DTYPE: DType = DType::$d;
            }
        )+};
    }
    dtypes!(F16, BF16, F32, U32, I64, I32, U8, Fp8E4m3);
}

/// A float dtype, as a type: what a rule casts to, or a scale is stated at.
pub trait Float: Dtype {}

impl Float for dtype::F16 {}
impl Float for dtype::BF16 {}
impl Float for dtype::F32 {}

/// What a rule does to a tensor's bytes on their way from the checkpoint to the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// Its bytes as stored.
    AsStored,
    /// The checkpoint's floats cast to the dtype (as stored where they are it already).
    Cast(DType),
    /// The checkpoint's floats converted to the dtype through `f32` (as stored, at its
    /// element's alignment, where they are it already): a weight its op reads at that dtype.
    To(DType),
}

/// How a target's kernels read the model's numbers, as the rules its weights are taken by: each
/// target's facade implements it (`weights::Rules`), and the generated loads name the model's
/// dtypes through it.
pub trait Rules {
    /// A scale the checkpoint states in a float, `S` the model's scale dtype: what a kernel that
    /// binds scales typed reads, or the checkpoint's own float where it reads any.
    type Scale<S: Float>: Decoded + Default;
    /// A weight held at the model's activation dtype `A`: the checkpoint's floats cast to it, or
    /// taken as stored where the target's kernels read any.
    type Act<A: Float>: Elem + Default;
    /// A norm's gain, `S` the model's scale dtype: converted to it where the target's kernels
    /// bind gains typed, or taken as stored where they read any.
    type Gain<S: Float>: Elem + Default;
}

/// The rule a role's element is stored by, as its storage states it: a type per rule, passed
/// as its value (a unit), so every take is compiled to the one rule it follows.
pub trait Elem: Copy {
    /// What it does to the tensor's bytes.
    const HOLD: Hold;
    /// The dtype the checkpoint must store the tensor at; `None` where any is held (a float,
    /// where the rule casts or widens).
    const STATED: Option<DType>;
}

/// A number format the storage names: the tensor is taken as stored, and must be `D`.
pub struct Stated<D>(PhantomData<fn() -> D>);

impl<D> Clone for Stated<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Stated<D> {}

impl<D: Dtype> Stated<D> {
    /// The rule, as the value a take is passed.
    pub const RULE: Self = Self(PhantomData);
}

impl<D: Dtype> Default for Stated<D> {
    fn default() -> Self {
        Self::RULE
    }
}

impl<D: Dtype> Elem for Stated<D> {
    const HOLD: Hold = Hold::AsStored;
    const STATED: Option<DType> = Some(D::DTYPE);
}

/// The checkpoint's floats cast to `D`: a weight held at the model's activation dtype, where the
/// target's kernels read it at that dtype.
pub struct Cast<D>(PhantomData<fn() -> D>);

impl<D> Clone for Cast<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Cast<D> {}

impl<D: Float> Default for Cast<D> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Float> Elem for Cast<D> {
    const HOLD: Hold = Hold::Cast(D::DTYPE);
    const STATED: Option<DType> = None;
}

/// Whatever dtype the checkpoint stores it in, taken as stored: a tensor its op reads as the
/// checkpoint holds it (a norm's gain, a router's input scale).
#[derive(Clone, Copy, Debug, Default)]
pub struct AsStored;

impl Elem for AsStored {
    const HOLD: Hold = Hold::AsStored;
    const STATED: Option<DType> = None;
}

/// The checkpoint's floats converted to `D`: a tensor its op computes with at `D` (`f32`: a bias
/// routing adds to its scores; the model's scale dtype: a norm's gain its kernel binds typed).
pub struct To<D>(PhantomData<fn() -> D>);

impl<D> Clone for To<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for To<D> {}

impl<D: Float> Default for To<D> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Float> Elem for To<D> {
    const HOLD: Hold = Hold::To(D::DTYPE);
    const STATED: Option<DType> = None;
}

/// The extents a take declares its tensor at, which the door checks the header against.
pub(crate) trait Declared {
    /// Whether a tensor stored at `shape` is at them.
    fn admits(&self, shape: &[usize]) -> bool;
    /// The refusal of a tensor `name` stored at `shape`.
    fn refusal(&self, name: &str, shape: &[usize]) -> StoredError;
}

/// Extents `shape`, exactly.
pub(crate) struct Shape<'a>(&'a [usize]);

impl<'a> Shape<'a> {
    pub(crate) const fn new(v: &'a [usize]) -> Self {
        Self(v)
    }
}

impl Declared for Shape<'_> {
    fn admits(&self, shape: &[usize]) -> bool {
        shape == self.0
    }
    fn refusal(&self, name: &str, shape: &[usize]) -> StoredError {
        StoredError::Shape {
            tensor: name.to_string(),
            stored: shape.to_vec(),
            stated: self.0.to_vec(),
        }
    }
}

/// `numel` elements, of any extents: a weight whose checkpoint holds its rows as a matrix or
/// as a stack of blocks ([`as_rows`]).
pub(crate) struct Numel(usize);

impl Numel {
    pub(crate) const fn new(v: usize) -> Self {
        Self(v)
    }
}

impl Declared for Numel {
    fn admits(&self, shape: &[usize]) -> bool {
        shape.iter().product::<usize>() == self.0
    }
    fn refusal(&self, name: &str, shape: &[usize]) -> StoredError {
        StoredError::Numel {
            tensor: name.to_string(),
            stored: shape.iter().product(),
            stated: self.0,
        }
    }
}

/// Extents `shape` once each unit axis is dropped: a tensor its checkpoints store with a unit
/// axis where each places it (a depthwise conv's `[channels, 1, taps]`, MLX's
/// `[channels, taps, 1]`).
pub(crate) struct Squeezed<'a>(&'a [usize]);

impl<'a> Squeezed<'a> {
    pub(crate) const fn new(v: &'a [usize]) -> Self {
        Self(v)
    }
}

impl Declared for Squeezed<'_> {
    fn admits(&self, shape: &[usize]) -> bool {
        shape
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .eq(self.0.iter().copied())
    }
    fn refusal(&self, name: &str, shape: &[usize]) -> StoredError {
        StoredError::Shape {
            tensor: name.to_string(),
            stored: shape.to_vec(),
            stated: self.0.to_vec(),
        }
    }
}

/// Rows of extents `row`, any count of them: a part of a weight packed from several tensors'
/// rows.
pub(crate) struct RowsOf<'a>(&'a [usize]);

impl<'a> RowsOf<'a> {
    pub(crate) const fn new(v: &'a [usize]) -> Self {
        Self(v)
    }
}

impl Declared for RowsOf<'_> {
    fn admits(&self, shape: &[usize]) -> bool {
        shape.split_first().is_some_and(|(_, row)| row == self.0)
    }
    fn refusal(&self, name: &str, shape: &[usize]) -> StoredError {
        StoredError::RowWidth {
            tensor: name.to_string(),
            stored: shape.to_vec(),
            stated: self.0.to_vec(),
        }
    }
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
        stated: Vec<usize>,
    },
    Rows {
        tensors: Vec<String>,
        stored: usize,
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
                "`{tensor}` is {stored:?} in the checkpoint; its storage states rows of {stated:?}"
            ),
            Self::Rows {
                tensors,
                stored,
                stated,
            } => write!(
                f,
                "{tensors:?} hold {stored} rows in the checkpoint; their weight states {stated}"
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

/// A stack of blocks `[H, R, C]` (a per-head matmul's, MLX's `MultiLinear`) as its `H·R` rows: a
/// block's scale and offset run along its row, so each row reads its own wherever it sits.
fn as_rows<H: Home>(t: GpuTensor<H>) -> GpuTensor<H> {
    match t.ndim() {
        3 => {
            let (blocks, rows, cols) = (t.dim(0), t.dim(1), t.dim(2));
            t.reshape(&[blocks * rows, cols])
        }
        _ => t,
    }
}

/// The tensor `name`, stored by the rule `elem`, holding `numel` elements: taken whole, at its
/// stored extents (a parameter its checkpoints shape as they please, its op reading its elements).
pub fn take_elements<E: Elem, A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: E,
    numel: usize,
) -> Result<GpuTensor<A::Home>> {
    gw.take_whole(name, elem, Numel::new(numel))
}

/// The tensor `name`, stored by the rule `elem`, holding `numel` elements: taken whole, as its
/// rows.
pub fn take<E: Elem, A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: E,
    numel: usize,
) -> Result<GpuTensor<A::Home>> {
    gw.take_whole(name, elem, Numel::new(numel)).map(as_rows)
}

/// The tensor `name`, of extents `shape` exactly, stored by the rule `elem`: taken whole. An
/// expert bank's, every expert's `[N, W]` stacked, is `[E, N, W]`.
pub fn take_shaped<E: Elem, A: DeviceAllocator, const R: usize>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: E,
    shape: [usize; R],
) -> Result<GpuTensor<A::Home>> {
    gw.take_whole(name, elem, Shape::new(&shape))
}

/// The tensor `name`, stored by the rule `elem` at `shape` and any unit axes, whole, at its
/// stored extents.
pub fn take_squeezed<E: Elem, A: DeviceAllocator, const R: usize>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: E,
    shape: [usize; R],
) -> Result<GpuTensor<A::Home>> {
    gw.take_whole(name, elem, Squeezed::new(&shape))
}

/// The tensors `names`, each in rows of `row` (`[cols]` a matrix's, `[]` a vector's) stored by
/// the rule `elem`, as one tensor of their `rows` rows in order, each part at the first's dtype.
/// Each stays in the store, as another weight may be built from it too.
pub fn take_rows<E: Elem, A: DeviceAllocator, const N: usize, const R: usize>(
    gw: &mut GpuWeights<A>,
    names: [&str; N],
    elem: E,
    rows: usize,
    row: [usize; R],
) -> Result<GpuTensor<A::Home>> {
    const {
        assert!(
            N > 1,
            "a manifest-packed weight concatenates two tensors or more"
        )
    };
    gw.take_rows(names, elem, rows, &row)
}

/// An expert bank whose checkpoint holds each of its `E` experts' own `[N, W]` at `names`, in
/// order, stored by the rule `elem`, as one `[E, N, W]` tensor: one allocation, each expert's
/// copied into its slab.
pub fn take_experts<R: Elem, A: DeviceAllocator, const E: usize>(
    gw: &mut GpuWeights<A>,
    names: [&str; E],
    elem: R,
    [rows, cols]: [usize; 2],
) -> Result<GpuTensor<A::Home>> {
    gw.take_stacked(&names, [rows, cols], elem)
}

/// The `P` expert banks a checkpoint fuses into the one tensor `name`, `[E, P·N, W]` (each
/// expert's rows the banks' rows in order), stored by the rule `elem`: each bank `[E, N, W]`.
pub fn take_parts<R: Elem, A: DeviceAllocator, const P: usize>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: R,
    extents: [usize; 3],
) -> Result<[GpuTensor<A::Home>; P]> {
    const { assert!(P > 1, "a fused tensor holds two banks or more") };
    gw.take_split::<R, P>(name, extents, elem)
}

/// A number format a storage states, held as the dtype `D`: the rule [`Stated<D>`]'s, with the
/// number a dequant decodes each element as.
pub struct Numbered<D> {
    pub number: Number,
    held: PhantomData<fn() -> D>,
}

impl<D> Clone for Numbered<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Numbered<D> {}

impl<D: Dtype> Numbered<D> {
    pub const fn of(number: Number) -> Self {
        Self {
            number,
            held: PhantomData,
        }
    }
}

impl<D: Dtype> Elem for Numbered<D> {
    const HOLD: Hold = Hold::AsStored;
    const STATED: Option<DType> = Some(D::DTYPE);
}

/// A rule a dequant decodes a scale's or offset's elements by.
pub trait Decoded: Elem {
    /// The number each element of the tensor `name`, held as `held`, is.
    fn number(&self, name: &str, held: DType) -> Result<Number>;
    /// The dtype a weight it scales dequantizes to where the model casts to none: the scale's
    /// own float, or `f32`.
    fn dequantized(held: DType) -> DType;
}

impl<D: Dtype> Decoded for Numbered<D> {
    fn number(&self, _: &str, _: DType) -> Result<Number> {
        Ok(self.number)
    }
    fn dequantized(_: DType) -> DType {
        DType::F32
    }
}

/// A scale stated at the float `D`, decoded as that float.
impl<D: Float> Decoded for Stated<D> {
    fn number(&self, name: &str, held: DType) -> Result<Number> {
        float_number(name, held)
    }
    fn dequantized(held: DType) -> DType {
        held
    }
}

/// A scale in whatever float the checkpoint states, decoded as that float.
impl Decoded for AsStored {
    fn number(&self, name: &str, held: DType) -> Result<Number> {
        float_number(name, held)
    }
    fn dequantized(held: DType) -> DType {
        held
    }
}

/// A storage's codes as a dequant reads them: the tensor `name`, each code a `code`, a row's
/// packed least-significant bit first into little-endian `word`s.
pub struct Codes<W> {
    pub name: &'static str,
    pub code: Number,
    pub word: Numbered<W>,
}

/// A scale's or offset's tensor `name` as a dequant reads it: one element per block of the
/// weight, each `block` (`[rows, cols]`, `None` a whole axis), stored by the rule `elem`.
pub struct Blocks<E> {
    pub name: &'static str,
    pub elem: E,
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
fn take_blocks<E: Decoded, A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    blocks: &Blocks<E>,
    [rows, cols]: [usize; 2],
) -> Result<(Vec<f32>, [usize; 2], DType)> {
    use rayon::prelude::*;
    let name = blocks.name;
    let block = [
        blocks.block[0].unwrap_or(rows),
        blocks.block[1].unwrap_or(cols),
    ];
    let part = gw.remove_part(name, blocks.elem, &[rows / block[0], cols / block[1]], None)?;
    let number = blocks.elem.number(name, part.dtype())?;
    let size = part.dtype().size_bytes();
    let values = (part.bytes().par_chunks_exact(size))
        .map(|b| decode(number, bits_at(b, 0, number.bits())))
        .collect();
    Ok((values, block, part.dtype()))
}

/// The weight `[rows, cols]` stored as `codes` scaled by `scale` (and offset by
/// `offset`), as the dense weight its op reads: `w = decode(code) · scale[block] (+
/// offset[block])`, computed in `f32` and rounded once to the model's activation dtype (the
/// scale's own float where the model casts to none).
pub fn take_dequant<W: Dtype, S: Decoded, O: Decoded, H: Elem, A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    codes: Codes<W>,
    scale: Blocks<S>,
    offset: Option<Blocks<O>>,
    _: H,
    [rows, cols]: [usize; 2],
) -> Result<GpuTensor<A::Home>> {
    use rayon::prelude::*;
    let width = codes.code.bits();
    let words = cols * width as usize / codes.word.number.bits() as usize;
    let packed = gw.remove_part(codes.name, codes.word, &[rows, words], None)?;
    let (scales, scale_block, scale_dtype) = take_blocks(gw, &scale, [rows, cols])?;
    let offsets = match &offset {
        Some(offset) => Some(take_blocks(gw, offset, [rows, cols])?),
        None => None,
    };
    let out = match H::HOLD {
        Hold::Cast(out) | Hold::To(out) => out,
        Hold::AsStored => S::dequantized(scale_dtype),
    };
    float_number("the dequantized weight", out)?;
    let at = |values: &[f32], [bn, bk]: [usize; 2], r: usize, c: usize| {
        values[(r / bn) * (cols / bk) + c / bk]
    };
    let row_bytes = words * W::DTYPE.size_bytes();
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
    fn affine(bits: u8, group: usize) -> (Codes<dtype::U32>, Blocks<AsStored>, Blocks<AsStored>) {
        let blocks = |name| Blocks {
            name,
            elem: AsStored,
            block: [Some(1), Some(group)],
        };
        (
            Codes {
                name: "w.weight",
                code: Number::Uint(bits),
                word: Numbered::of(Number::Uint(32)),
            },
            blocks("w.scales"),
            blocks("w.biases"),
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
            let t =
                take_dequant(&mut gw, c, s, Some(o), AsStored, [rows, cols]).expect("dequantizes");
            let mlx = scratchy_quantizations::affine::affine_dequant_b4_to_dtype(
                scratchy_quantizations::affine::AffineWeight {
                    weight_bytes: &codes,
                    scales_bytes: &scales,
                    biases_bytes: &biases,
                    n: rows,
                    k: cols,
                    group_size: group as u32,
                    bits: u32::from(bits),
                    scale_dtype: DType::BF16,
                },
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
        let codes = Codes::<dtype::Fp8E4m3> {
            name: "w.weight",
            code: e4m3,
            word: Numbered::of(e4m3),
        };
        let scale = Blocks {
            name: "w.weight_scale",
            elem: AsStored,
            block: [Some(1), None],
        };
        let t = take_dequant(
            &mut gw,
            codes,
            scale,
            None::<Blocks<AsStored>>,
            AsStored,
            [2, 2],
        )
        .expect("dequantizes");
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
        let codes = Codes::<dtype::U8> {
            name: "w.weight",
            code: Number::Int(4),
            word: Numbered::of(Number::Uint(8)),
        };
        let scale = Blocks {
            name: "w.scales",
            elem: Numbered::<dtype::U8>::of(ue8m0),
            block: [Some(1), Some(2)],
        };
        let t = take_dequant(
            &mut gw,
            codes,
            scale,
            None::<Blocks<AsStored>>,
            AsStored,
            [1, 2],
        )
        .expect("dequantizes");
        assert_eq!(bytes(t), [56f32, -64.0].map(f32::to_le_bytes).concat());
    }

    /// A per-expert bank is each expert's tensor, stacked; one at another
    /// dtype than its storage states is refused by name.
    #[test]
    fn a_per_expert_bank_stacks_each_experts_tensor() {
        let mut gw = store(&[
            ("x.0.p.weight", &[1, 2], DType::Fp8E4m3, vec![0, 1]),
            ("x.1.p.weight", &[1, 2], DType::Fp8E4m3, vec![2, 3]),
        ]);
        let elem = Stated::<dtype::Fp8E4m3>::RULE;
        let names = ["x.0.p.weight", "x.1.p.weight"];
        let t = take_experts(&mut gw, names, elem, [1, 2]).expect("stacks");
        assert_eq!(t.shape(), [2, 1, 2]);
        assert_eq!(bytes(t), [0, 1, 2, 3]);
        let mut gw = store(&[
            ("x.0.p.weight", &[1, 2], DType::U8, vec![0, 1]),
            ("x.1.p.weight", &[1, 2], DType::U8, vec![2, 3]),
        ]);
        let err = take_experts(&mut gw, names, elem, [1, 2]).unwrap_err();
        assert!(err.to_string().contains("`x.0.p.weight` is U8"), "{err}");
    }

    /// A fused tensor's banks are each expert's rows in order; a bank is its declared extents
    /// exactly, the same elements at other extents refused before a byte is read.
    #[test]
    fn a_fused_tensor_splits_into_its_banks() {
        let mut gw = store(&[("gu", &[2, 2, 1], DType::BF16, (0u8..8).collect())]);
        let [g, u] =
            take_parts::<_, _, 2>(&mut gw, "gu", Cast::<dtype::BF16>::default(), [2, 1, 1])
                .expect("splits");
        assert_eq!(bytes(g), [0, 1, 4, 5]);
        assert_eq!(bytes(u), [2, 3, 6, 7]);
        let mut gw = store(&[("d", &[2, 2, 1], DType::BF16, vec![0; 8])]);
        let d =
            take_shaped(&mut gw, "d", Cast::<dtype::BF16>::default(), [2, 2, 1]).expect("takes");
        assert_eq!(d.shape(), [2, 2, 1]);
        let mut gw = store(&[("d", &[4, 1], DType::BF16, vec![0; 8])]);
        let err = take_shaped(&mut gw, "d", Cast::<dtype::BF16>::default(), [2, 2, 1]).unwrap_err();
        assert!(err.to_string().contains("`d` is [4, 1]"), "{err}");
    }
}
