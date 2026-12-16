// SPDX-License-Identifier: Apache-2.0
//! Shared quantization presets and the MLX-affine dequant math.
//!
//! Presets: the `#[forward]` macro discovers `presets/*.json` by walking
//! up from the consuming crate's manifest dir to the workspace root, then
//! into `crates/quantization/presets/`.
//!
//! The pure MLX-affine dequant math lives in [`affine`].

pub mod affine;
mod presets;

pub use presets::enabled_presets;

pub use affine::affine_dequant_b4_to_dtype;
