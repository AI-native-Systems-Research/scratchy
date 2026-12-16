// SPDX-License-Identifier: Apache-2.0
//! Metal-only `GpuWeights` operations: the metal device-memory accessor.
//!
//! The neutral `GpuWeights` struct lives in `scratchy-layers`; these methods
//! issue metal-specific work, so they ride this extension trait. Callers `use` it.

use scratchy_layers::weights::GpuWeights;

/// Metal-only `GpuWeights` operations. Implemented for the metal-allocator pool.
pub trait MetalWeightsExt {
    /// The underlying `MetalAllocator` (its residency set, its load stats).
    fn metal_allocator(&self) -> &crate::MetalAllocator;
}

impl MetalWeightsExt for GpuWeights<crate::MetalAllocator> {
    fn metal_allocator(&self) -> &crate::MetalAllocator {
        self.allocator()
    }
}
