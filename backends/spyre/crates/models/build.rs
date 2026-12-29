// SPDX-License-Identifier: Apache-2.0
//! The selected models, compiled for spyre: the scope `scratchy-models` publishes, whose front the
//! op tape crate ran (`scratchy-target-spyre-tape`) — this script is compiled against its statics.
//! Each launch group on the tape is compiled by dxp, once, and the glue the front rendered is
//! filled with what the compiled groups make of it.
use scratchy_models_build::{Built, ScopeMetadata};
#[cfg(feature = "spyre-hw")]
use scratchy_target_spyre_bake::{BakedTape, TapeShards};
use scratchy_target_spyre_tape as tape;
use std::path::{Path, PathBuf};

/// ⭐ THE BUILD'S TAPE, AS THE TYPE THE DEVICE COMPILE IS SPECIALIZED FOR: its launch groups and
/// every program, in its shards — constants of this build, which this script is compiled against.
#[cfg(feature = "spyre-hw")]
struct Tape;

#[cfg(feature = "spyre-hw")]
impl BakedTape for Tape {
    const SHARDS: TapeShards = TapeShards::new(
        [
            &scratchy_target_spyre_tape_shard_0::SHARD,
            &scratchy_target_spyre_tape_shard_1::SHARD,
            &scratchy_target_spyre_tape_shard_2::SHARD,
            &scratchy_target_spyre_tape_shard_3::SHARD,
            &scratchy_target_spyre_tape_shard_4::SHARD,
            &scratchy_target_spyre_tape_shard_5::SHARD,
            &scratchy_target_spyre_tape_shard_6::SHARD,
            &scratchy_target_spyre_tape_shard_7::SHARD,
        ],
        tape::CHUNKS_PER_SHARD,
        tape::GROUPS_PER_SHARD,
    );
}

/// dxp runs inside this build script and allocates for every program it compiles.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    // Everything this script reads is the tape crate's, which cargo rebuilds — and so recompiles and
    // reruns this script — whenever its own inputs change.
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let metadata = ScopeMetadata::from_dep_env();
    Built::publish_cfgs(&tape::CFGS);
    // Every launch group of the tape, compiled by dxp. Only a `spyre-hw` build's front writes
    // launch groups onto the tape (`superdsc_bake::tape()`), so only it links the device compile;
    // a build without a card has none to compile.
    #[cfg(feature = "spyre-hw")]
    let compiled = match scratchy_target_spyre_bake::compile::<Tape>() {
        Ok(c) => c,
        Err(e) => panic!("[spyre] {e}"),
    };
    #[cfg(not(feature = "spyre-hw"))]
    let compiled = Vec::new();
    scratchy_target_spyre_compiler::fill_tape_glue(
        Path::new(tape::GLUE),
        &out_dir,
        &tape::HOLES,
        compiled,
    );
    write_baked_scope(&out_dir, &metadata);
}

/// `$OUT_DIR/baked_scope.rs`: what this build baked, as a `BakedScope` expression — the compiled
/// model variants (a quant preset's variant replaces its model's dense one), the arch modules
/// they were emitted into, the KV store the emitter baked them with, how far the bake lowered
/// (`spyre-hw`: to device images) and the models' root the emitted code names its configs under.
/// Read by the `bake_artifacts` test alone, which pins this scope's device artifacts and emitted
/// code; the tensor-parallel world and the chip it reads off the types the build names (`Build`,
/// `Baked`).
fn write_baked_scope(out_dir: &Path, metadata: &ScopeMetadata) {
    let kv = if scratchy_target_spyre_compiler::Spyre::of_kv_features(
        cfg!(feature = "kv-fp8"),
        cfg!(feature = "kv-dense"),
    )
    .kv_fp8()
    {
        "Fp8E4m3"
    } else {
        "Dense"
    };
    // The card lowering `spyre-hw` compiles device images on top of; `spyre-lower` alone lowers
    // the card's path and compiles none.
    let lowering = if cfg!(feature = "spyre-hw") {
        "Hw"
    } else if cfg!(feature = "spyre-lower") {
        "Lower"
    } else {
        "Host"
    };
    let scope = format!(
        "BakedScope {{\n    variants: &{:?},\n    arches: &{:?},\n    kv: KvStore::{kv},\n    \
         lowering: Lowering::{lowering},\n    models_root: {:?},\n}}\n",
        tape::VARIANTS,
        tape::ARCHES,
        metadata.root.display().to_string(),
    );
    scratchy_models_build::write_if_changed(&out_dir.join("baked_scope.rs"), &scope);
}
