// SPDX-License-Identifier: Apache-2.0
//! Spyre layer runtime surface.
//!
//! Re-exports the backend-neutral layer TYPE DEFINITIONS from `scratchy-layers`, the
//! `crate::__gpu::layers::*` field-type surface (RmsNorm, LayerNorm, GpuTensor handles, …) the
//! `#[forward]`-emitted spyre `Weights` names. Every layer is built by the generated load,
//! through the neutral `scratchy_layers::stored` takes; a linear, an embedding table and a bundle
//! are held at the structs it generates (`__stored`).

pub use scratchy_layers::layers::*;
