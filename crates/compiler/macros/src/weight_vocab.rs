// SPDX-License-Identifier: Apache-2.0
//! The slot and weight VOCABULARY the shared tape path speaks.
//!
//! These types and helpers describe WHERE a weight lives and WHICH slot a
//! value occupies. They are consumed by `to_wavefront` (the shared front
//! end), a target's bridge and codegen.

use std::collections::BTreeMap;

use proc_macro2::TokenStream;

use crate::classified::{UnrollIndex, WeightId};
use crate::fuf::{Fuf, FufInput, FufNode};
use crate::quantization::Storage;
use crate::shape::{Dim, Shape};

/// Evaluate a `Dim` to a concrete integer using `bounds`.
pub fn eval_dim_with(dim: &Dim, bounds: &BTreeMap<String, u64>) -> Option<u64> {
    match dim {
        Dim::Lit(n) => Some(*n),
        Dim::Bound(name) => bounds.get(name).copied(),
        Dim::Mul(cs) => cs
            .iter()
            .map(|c| eval_dim_with(c, bounds))
            .try_fold(1u64, |acc, v| v.map(|x| acc.saturating_mul(x))),
        Dim::Add(ts) => ts
            .iter()
            .map(|t| eval_dim_with(t, bounds))
            .try_fold(0u64, |acc, v| v.map(|x| acc.saturating_add(x))),
        Dim::CeilDiv(num, den) => {
            let n = eval_dim_with(num, bounds)?;
            let d = eval_dim_with(den, bounds)?;
            n.checked_add(d.checked_sub(1)?)?.checked_div(d)
        }
        Dim::Min(a, b) => Some(eval_dim_with(a, bounds)?.min(eval_dim_with(b, bounds)?)),
        Dim::Div(num, den) | Dim::FloorDiv(num, den) => {
            let n = eval_dim_with(num, bounds)?;
            let d = eval_dim_with(den, bounds)?;
            n.checked_div(d)
        }
    }
}

pub fn eval_shape_with(shape: &Shape, bounds: &BTreeMap<String, u64>) -> Option<Vec<u64>> {
    shape.iter().map(|d| eval_dim_with(d, bounds)).collect()
}
/// One field of the emitted `Weights` struct, as derived from the
/// shared tape's weight bindings (`weight_bindings::from_tape`). A
/// fused accessor (e.g. `mlp_gate_up_0`, one linear packed from both
/// projections' rows) lists every DSL weight it stands in for.
#[derive(Clone)]
pub struct WeightAccessor {
    /// Accessor (field) name.
    pub name: syn::Ident,
    /// Return type, as emitted Rust tokens (e.g.
    /// `crate::__gpu::layers::RmsNorm`, or a linear's `__stored::<family>`).
    pub rust_type: TokenStream,
    /// The kind of weight it holds: what its typed handle wraps.
    pub kind: WeightKind,
    /// DSL weights that feed this accessor. One pair for a simple
    /// accessor, multiple for a fused one. Used for dedup and
    /// documentation; the user is responsible for providing a
    /// weight object with the declared `rust_type` that stands in
    /// for the listed sources.
    pub source_weights: Vec<(WeightId, Option<UnrollIndex>)>,
    /// How the checkpoint names its tensor from its prefix, as the op reading it states.
    pub leaf: Leaf,
}

/// How the checkpoint names a weight's tensor from its prefix: a module's `<prefix>.weight`, or
/// an `nn.Parameter`'s `<prefix>` itself (gemma-4's `layer_scalar`, gpt-oss's sinks, a DFlash2
/// drafter's base kernels and codebooks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Weight,
    Param,
}

impl Leaf {
    /// The tensor's name, from its `prefix`.
    pub fn name(self, prefix: &str) -> String {
        match self {
            Self::Weight => format!("{prefix}.weight"),
            Self::Param => prefix.to_string(),
        }
    }
}
pub use scratchy_subtile::handoff::WeightKind;

pub use scratchy_subtile::handoff::WeightSlot;

pub use scratchy_subtile::handoff::SlotMap;

/// The [`Storage`] of the first weight input of `node`, or `None` if the node has no weight
/// inputs. Every Gemm tile in the FUF carries exactly one `FufInput::Weight`; non-Gemm tiles
/// return `None`.
pub fn weight_storage_of(node: &FufNode) -> Option<&Storage> {
    node.inputs.iter().find_map(|i| match i {
        FufInput::Weight { storage, .. } => Some(&**storage),
        _ => None,
    })
}
/// The scheme the first weight input of `node` is stored at, or `None` if the node has no weight
/// inputs.
pub fn weight_scheme_of(node: &FufNode) -> Option<scratchy_tensors::stored::Scheme> {
    node.inputs.iter().find_map(|i| match i {
        FufInput::Weight { storage, .. } => Some(storage.scheme()),
        _ => None,
    })
}
/// Static (N, K) of a Gemm tile from its FUF node + variable bounds.
/// `N` is the tile's output last dim (out_features); `K` is the
/// input's last dim (in_features). Available to `fan_out` impls so
/// they can bake weight shape into the emitted `Instruction` for the
/// runtime shape-assert that guards against loader/codegen drift.
pub(crate) fn gemm_nk_from_fuf(
    fuf: &Fuf,
    node: &crate::fuf::FufNode,
    bounds: &BTreeMap<String, u64>,
) -> Option<(u32, u32)> {
    let out_shape = node
        .outputs
        .first()
        .and_then(|s| eval_shape_with(s, bounds))?;
    if out_shape.len() != 2 {
        return None;
    }
    let n = *out_shape.last()? as u32;
    let k = node.inputs.iter().find_map(|inp| match inp {
        FufInput::Tile { id, slot } => {
            let up = fuf.get(*id);
            up.outputs
                .get(*slot as usize)
                .and_then(|s| eval_shape_with(s, bounds))
                .and_then(|v| v.last().copied())
        }
        _ => None,
    })? as u32;
    Some((n, k))
}
