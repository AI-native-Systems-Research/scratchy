// SPDX-License-Identifier: Apache-2.0
//! One shard of the op tape: which file of the tape crate's output this shard compiles — its own,
//! `shard-<k>.rs`, `k` the number its package is named by (`scratchy-target-spyre-tape-shard-<k>`).

fn main() {
    let dir = std::env::var("DEP_SCRATCHY_SPYRE_TAPE_OUT_DIR")
        .expect("the tape crate publishes its output directory");
    let package = std::env::var("CARGO_PKG_NAME").expect("cargo names the package");
    let k: usize = package
        .rsplit_once("-shard-")
        .and_then(|(_, k)| k.parse().ok())
        .expect("a shard package is named `…-shard-<k>`");
    println!("cargo:rustc-env=SCRATCHY_TAPE_SHARD={dir}/shard-{k}.rs");
    println!("cargo:rerun-if-env-changed=DEP_SCRATCHY_SPYRE_TAPE_OUT_DIR");
}
