// SPDX-License-Identifier: Apache-2.0
//! Metal layer runtime surface.
//!
//! Re-exports the backend-neutral layer TYPE DEFINITIONS from `scratchy-layers`
//! and provides the metal `GatedDeltaNetOps` load trait the `#[forward]`-emitted
//! metal `load` body calls as `crate::__gpu::layers::…`, delegating to the shared
//! `scratchy_layers::layers`. A norm, a linear and an embedding table are built
//! by the generated load itself, through the neutral `scratchy_layers::stored`
//! takes.

use anyhow::Result;

use crate::weights::GpuWeights;

// Neutral layer types + the shared neutral load free fns.
pub use scratchy_layers::layers::*;

/// Metal load surface for [`GatedDeltaNetLayer`].
pub trait GatedDeltaNetOps: Sized {
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self>;
}
impl GatedDeltaNetOps for GatedDeltaNetLayer<crate::MetalHome> {
    fn load(weights: &mut GpuWeights, prefix: &str) -> Result<Self> {
        scratchy_layers::layers::gated_delta_net_load(weights, prefix)
    }
}
