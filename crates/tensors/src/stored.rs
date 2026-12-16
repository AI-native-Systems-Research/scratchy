// SPDX-License-Identifier: Apache-2.0
//! A stored weight's tensors, by the role its storage gives each.
//!
//! A quantized weight's storage (`crates/models/quantization/schemes.json`) states which tensors
//! it holds: its codes, a scale and an optional offset per block of the weight, a stored
//! activation scale. `#[forward]` generates one struct per storage a model uses, a field per
//! role it states, and implements [`Stored`] for it. A target binds the struct's tensors by
//! role, never by its format.

use crate::{DType, GpuTensor};

/// A number format, as a storage's `elem` / `word` states it: `e<E>m<M>` a signed float of `E`
/// exponent and `M` mantissa bits (`ue<E>m<M>` unsigned), `u<N>` / `i<N>` an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Number {
    Float { signed: bool, exp: u8, man: u8 },
    Uint(u8),
    Int(u8),
}

impl Number {
    /// Its width in bits.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Float { signed, exp, man } => signed as u32 + exp as u32 + man as u32,
            Self::Uint(n) | Self::Int(n) => n as u32,
        }
    }

    /// The dtype a tensor of this number is held as; `None` for one no dtype holds.
    pub const fn dtype(self) -> Option<DType> {
        Some(match self {
            Self::Uint(8)
            | Self::Float {
                signed: false,
                exp: 8,
                man: 0,
            } => DType::U8,
            Self::Uint(32) => DType::U32,
            Self::Int(32) => DType::I32,
            Self::Int(64) => DType::I64,
            Self::Float {
                signed: true,
                exp: 4,
                man: 3,
            } => DType::Fp8E4m3,
            Self::Float {
                signed: true,
                exp: 5,
                man: 10,
            } => DType::F16,
            Self::Float {
                signed: true,
                exp: 8,
                man: 7,
            } => DType::BF16,
            Self::Float {
                signed: true,
                exp: 8,
                man: 23,
            } => DType::F32,
            _ => return None,
        })
    }
}

/// A scale's or offset's element: a stated number format, or whatever dtype the checkpoint
/// stores it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScaleElem {
    Stated(Number),
    Checkpoint,
}

/// An operand axis a block names whole: a weight is `[N, K]`, an activation `[M, K]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Axis {
    M,
    N,
    K,
}

/// One side of a block: a count of rows or columns, or a whole axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Extent {
    Count(u32),
    Whole(Axis),
}

/// A code's element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CodesElem {
    /// A number format the storage names, packed into `word`s (the code's own width when it
    /// fills its word).
    Stated { elem: Number, word: Number },
    /// The model's activation dtype: a dense weight, its floats cast to it.
    Act,
}

/// One element per block of an operand: a scale or an offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block {
    pub elem: ScaleElem,
    /// `[rows, cols]` of the operand each element covers.
    pub block: [Extent; 2],
}

/// Where an activation quant's scale comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ActScale {
    /// Computed from the activation at forward time.
    Computed,
    /// Calibrated, a tensor of the checkpoint.
    Stored,
}

/// How a storage quantizes the activation a weight multiplies: to `elem`, one scale per `block`
/// of the `[M, K]` activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActQuant {
    pub elem: Number,
    pub block: [Extent; 2],
    pub scale: ActScale,
}

/// ⭐ WHAT A STORAGE STATES ABOUT A WEIGHT, AS FACTS: its codes' element, a scale and an offset per
/// block, and the activation's quant. `w = decode(codes) (· scale[block]) (+ offset[block])`.
///
/// No name and no suffix: two storages of the same facts are one scheme. A tape op holds it by
/// value; a pass or a kernel row reads the facts it needs, never a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Scheme {
    pub codes: CodesElem,
    pub scale: Option<Block>,
    pub offset: Option<Block>,
    pub act: Option<ActQuant>,
}

impl Scheme {
    /// A dense weight: its floats at the activation dtype, nothing else.
    pub const DENSE: Self = Self {
        codes: CodesElem::Act,
        scale: None,
        offset: None,
        act: None,
    };

    /// Whether its codes are packed several to a word.
    pub const fn packed_codes(&self) -> bool {
        self.packed().is_some()
    }

    /// Its codes' number, where several pack into a word; `None` for codes that fill theirs.
    pub const fn packed(&self) -> Option<Number> {
        match self.codes {
            CodesElem::Stated { elem, word } if elem.bits() != word.bits() => Some(elem),
            CodesElem::Stated { .. } | CodesElem::Act => None,
        }
    }

    /// ⭐ THE SCHEME'S ONE SHAPE LAW, at a weight of `n` rows and `k` columns: each counted side
    /// of a block divides the axis it tiles. `Err` names the side, its count and the extent.
    pub fn tiles(&self, n: u32, k: u32) -> Result<(), BlockLaw> {
        let blocks = (self.scale.iter().chain(&self.offset)).map(|b| b.block);
        let act = self.act.map(|a| a.block);
        for (block, of) in blocks
            .map(|b| (b, Operand::Weight))
            .chain(act.map(|b| (b, Operand::Act)))
        {
            let [rows, cols] = block;
            let sides = [(rows, of.rows(n)), (cols, Some(k))];
            for (side, extent) in sides {
                if let (Extent::Count(count), Some(extent)) = (side, extent)
                    && (count == 0 || !extent.is_multiple_of(count))
                {
                    return Err(BlockLaw { count, extent });
                }
            }
        }
        Ok(())
    }
}

/// The operand a block tiles: a weight's rows are its `n`, an activation's are its tokens, which
/// no block counts but whole or one at a time.
#[derive(Clone, Copy)]
enum Operand {
    Weight,
    Act,
}

impl Operand {
    const fn rows(self, n: u32) -> Option<u32> {
        match self {
            Self::Weight => Some(n),
            Self::Act => None,
        }
    }
}

/// A block whose counted side does not divide the extent it tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLaw {
    pub count: u32,
    pub extent: u32,
}

impl std::fmt::Display for BlockLaw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a block of {} does not tile the extent {} it covers",
            self.count, self.extent
        )
    }
}

/// ⭐ WHAT A KERNEL ROW ACCEPTS: the facts of the schemes it computes, each side the values it
/// takes. A target states its rows as data and a scheme runs on the first row that accepts it; a
/// scheme no row accepts is no kernel's.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub codes: CodesRow,
    pub scale: Option<BlockRow>,
    pub offset: Option<BlockRow>,
    pub act: Option<ActQuant>,
}

/// The codes a row accepts.
#[derive(Clone, Copy, Debug)]
pub enum CodesRow {
    /// A dense weight's.
    Act,
    /// Codes of one of `elem`, in `word`s.
    Stated {
        elem: &'static [Number],
        word: Number,
    },
}

/// The scale or offset a row accepts: of `elem`, each side of its block one of the extents listed.
#[derive(Clone, Copy, Debug)]
pub struct BlockRow {
    pub elem: ScaleElem,
    pub block: [&'static [Extent]; 2],
}

impl Row {
    /// The row a dense weight runs on.
    pub const DENSE: Self = Self {
        codes: CodesRow::Act,
        scale: None,
        offset: None,
        act: None,
    };

    /// The one scheme this row computes, where each of its sides lists one value; `None` for a
    /// row of several.
    pub fn only(&self) -> Option<Scheme> {
        let codes = match self.codes {
            CodesRow::Act => CodesElem::Act,
            CodesRow::Stated {
                elem: &[elem],
                word,
            } => CodesElem::Stated { elem, word },
            CodesRow::Stated { .. } => return None,
        };
        let block = |row: Option<BlockRow>| match row {
            None => Some(None),
            Some(BlockRow {
                elem,
                block: [&[rows], &[cols]],
            }) => Some(Some(Block {
                elem,
                block: [rows, cols],
            })),
            Some(_) => None,
        };
        Some(Scheme {
            codes,
            scale: block(self.scale)?,
            offset: block(self.offset)?,
            act: self.act,
        })
    }

    /// Whether this row computes `scheme`.
    pub fn accepts(&self, scheme: &Scheme) -> bool {
        let codes = match (self.codes, scheme.codes) {
            (CodesRow::Act, CodesElem::Act) => true,
            (CodesRow::Stated { elem, word }, CodesElem::Stated { elem: e, word: w }) => {
                elem.contains(&e) && word == w
            }
            _ => false,
        };
        let block = |row: Option<BlockRow>, b: Option<Block>| match (row, b) {
            (None, None) => true,
            (Some(r), Some(b)) => {
                r.elem == b.elem
                    && r.block[0].contains(&b.block[0])
                    && r.block[1].contains(&b.block[1])
            }
            _ => false,
        };
        codes
            && block(self.scale, scheme.scale)
            && block(self.offset, scheme.offset)
            && self.act == scheme.act
    }
}

/// A tensor a stored weight holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// Its codes: one per weight element, packed into words where the storage states a word
    /// wider than the code.
    Codes,
    /// One scale per block of the weight.
    Scale,
    /// One offset per block of the weight, added after the scale.
    Offset,
    /// The calibrated scale of the activation it multiplies.
    ActScale,
    /// The linear's own bias, added to its output.
    Bias,
}

/// A weight held as its storage's tensors.
pub trait Stored {
    /// Its tensor at `role`; `None` for a role its storage states no tensor for.
    fn tensor(&self, role: Role) -> Option<GpuTensor>;

    /// Whether its codes are packed several to a word.
    fn packed_codes(&self) -> bool;
}

/// A tensor a bundle holds as it is (a dense weight, a norm's gain, a router's correction): a
/// weight held as its codes alone.
impl Stored for GpuTensor {
    fn tensor(&self, role: Role) -> Option<GpuTensor> {
        (role == Role::Codes).then_some(*self)
    }

    fn packed_codes(&self) -> bool {
        false
    }
}

/// A weight bundle, each of its roles held as a weight: an expert projection as a bank at its
/// storage (every expert stacked `[E, N, K']`, one tensor per role its storage states), any other
/// role as the tensor its op reads.
pub trait Bundle {
    /// Its weight at `role`; `None` for a role it does not hold.
    fn role(&self, role: crate::bundle_roles::BundleRole) -> Option<&dyn Stored>;
}
