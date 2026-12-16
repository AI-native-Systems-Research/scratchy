// SPDX-License-Identifier: Apache-2.0
//! The one take of a stored weight's tensors ([`scratchy_tensors::stored`]): the loader
//! `#[forward]` generates for each storage calls it once per role, with the role's checkpoint
//! name and the element its storage states. It is the data→type door: the tensor's dtype and
//! extent are checked against the storage here, and nowhere after.

use anyhow::Result;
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
            Self::Act => None,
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
        Elem::Stated(_) | Elem::Checkpoint => gw.take_keep_dtype(name)?,
        Elem::Act => gw.take(name)?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::{bytes, store};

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
