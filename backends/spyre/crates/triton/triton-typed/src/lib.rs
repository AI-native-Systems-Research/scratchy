// SPDX-License-Identifier: Apache-2.0
//! TRITON KERNELS AS TYPED RUST. The build script turns each kernel into a Rust function over the
//! `tl` signatures ([`tl`]) and this crate includes them, so compiling this crate type-checks every
//! kernel: a kernel that breaks an op's law does not build, and rustc's error names its `.py` line.

pub mod emit;
pub mod table;
pub mod tl;

/// The kernels, as typed Rust (`$OUT_DIR/typed_kernels.rs`).
pub mod kernels {
    use crate::tl;
    include!(concat!(env!("OUT_DIR"), "/typed_kernels.rs"));
}
