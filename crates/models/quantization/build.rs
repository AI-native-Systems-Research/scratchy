// SPDX-License-Identifier: Apache-2.0
//! Publishes the enabled quant presets as `links` metadata, `DEP_SCRATCHY_QUANTIZATIONS_PRESETS`
//! in the build script of every crate that depends on this one directly. That is how
//! `scratchy-models`' build script learns the quant scope: a `quant/<preset>` feature a CLI turns
//! on through an ordinary dependency lands on this same build of the crate. The directory of the
//! preset files this crate ships goes with it, as `DEP_SCRATCHY_QUANTIZATIONS_PRESETS_DIR`.

include!("src/presets.rs");

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    // Absolute paths: a checkout that moves no longer has them, so cargo reruns this script and
    // the presets' new directory is published.
    println!("cargo::rerun-if-changed={manifest}/build.rs");
    println!("cargo::rerun-if-changed={manifest}/src/presets.rs");
    println!("cargo::metadata=presets={}", enabled_presets().join(","));
    println!("cargo::metadata=presets_dir={manifest}/presets");
}
