// SPDX-License-Identifier: Apache-2.0
//! Spyre (KTIR) MoE layers: the cfg-free `scratchy-layers` definitions, re-exported so
//! `crate::__gpu::layers_moe::<T>` paths resolve. A routed MoE's weights are a generated bundle
//! (`#[forward]`'s `__stored`), loaded by no target code.

pub use scratchy_layers::layers_moe::*;
