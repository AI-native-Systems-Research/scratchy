// SPDX-License-Identifier: Apache-2.0
//! Nothing to do at build time.
//!
//! The `#[forward]` emit compiles each launch group itself, the moment it is written
//! (`scratchy_target_spyre::superdsc_bake`), and submits the compiled bytes to
//! the binary as `scratchy_spyre_bundle::BundleCode` values — so the device code is `&'static` data and
//! the staged compiler input is reclaimed as it is consumed. There is no directory to walk, no
//! fingerprint table to generate, and nothing left for a later build to find, prune or stale out.
//!
//! So this crate does not build-depend on `scratchy-models`: such an edge would compile every model
//! TWICE, in two cargo units, doubling a ~13 GB emission.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}
