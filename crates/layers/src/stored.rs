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
        }
    }
}

impl std::error::Error for StoredError {}

/// The dtype `elem` states, given the model's pinned scale dtype; `None` where it states none.
fn stated_dtype(elem: Elem, pinned: Option<DType>) -> Option<DType> {
    match elem {
        Elem::Stated(d) => Some(d),
        Elem::Checkpoint => pinned,
        Elem::Act => None,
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

/// The tensor `name`, stored as `elem` states, holding `numel` elements.
pub fn take<A: DeviceAllocator>(
    gw: &mut GpuWeights<A>,
    name: &str,
    elem: Elem,
    numel: usize,
) -> Result<GpuTensor> {
    let t = match elem {
        Elem::Stated(_) | Elem::Checkpoint => gw.take_keep_dtype(name)?,
        Elem::Act => gw.take(name)?,
    };
    if let Some(stated) = stated_dtype(elem, gw.rmsnorm_scale_dtype())
        && t.dtype() != stated
    {
        return Err(StoredError::Dtype {
            tensor: name.to_string(),
            stored: t.dtype(),
            stated,
        }
        .into());
    }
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
    let stated = stated_dtype(elem, gw.rmsnorm_scale_dtype());
    let (mut bytes, mut rows, dtype) = part(gw, names[0], stated, cols)?;
    for name in &names[1..] {
        let (b, r, _) = part(gw, name, Some(dtype), cols)?;
        bytes.extend_from_slice(&b);
        rows += r;
    }
    gw.alloc_packed_from_host(&bytes, &[rows, cols], dtype)
}
