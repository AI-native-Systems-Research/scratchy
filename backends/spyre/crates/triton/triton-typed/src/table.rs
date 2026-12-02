// SPDX-License-Identifier: Apache-2.0
//! The kernels the typed-Rust emit pass types — one table, read by the build script and the crate.

/// One kernel: its file under `backends/spyre/kernels`, entry point, and pointer parameters'
/// signature types.
pub struct Kernel {
    pub file: &'static str,
    pub entry: &'static str,
    pub pointers: &'static [(&'static str, &'static str)],
}

/// The kernels this pass types.
pub const KERNELS: &[Kernel] = &[Kernel {
    file: "elementwise.py",
    entry: "gelu_fwd",
    pointers: &[("desc_x", "*fp16"), ("desc_o", "*fp16")],
}];
