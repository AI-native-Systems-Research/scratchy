// SPDX-License-Identifier: Apache-2.0
//! Publishes this crate's directory, which holds `dsl/` and `configs/`, as `links` metadata:
//! `DEP_SCRATCHY_MODELS_DATA_ROOT` in the build script of every crate that depends on this one
//! directly. In a checkout that is `crates/models/arch`; from crates.io, the unpacked package.

fn main() {
    let root = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    // An absolute path: a checkout that moves no longer has it, so cargo reruns this script and
    // the new root is published.
    println!("cargo::rerun-if-changed={root}/build.rs");
    println!("cargo::metadata=root={root}");
}
