// SPDX-License-Identifier: Apache-2.0
//! THE FRONT, ONCE: the selected models through the shared models build driver with spyre's
//! emitter — the pipeline and the Spyre lowering — every launch group written onto the op tape as
//! it is lowered (`superdsc_bake::Tape`), and the tape written out as Rust statics
//! (`$OUT_DIR/tape.rs`). The emitted modules (the glue) land in `$OUT_DIR/glue`, each value only
//! the device compile knows a hole the models crate fills.
use scratchy_models_build::{ModelsBuild, ScopeMetadata};
use scratchy_target_spyre::superdsc_bake::Tape;
use std::fmt::Write as _;
use std::path::PathBuf;

/// The front allocates for every op it lowers.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let glue = out_dir.join("glue");
    std::fs::create_dir_all(&glue).expect("the glue directory is made");
    let metadata = ScopeMetadata::from_dep_env();
    // A `superdsc-dump` build writes each baked bundle's dxp input under this crate's OUT_DIR,
    // where the front renders it; any other build writes no dump.
    let dump_dir = cfg!(feature = "superdsc-dump").then_some(out_dir.as_path());
    let built = scratchy_models_build::build(&ModelsBuild {
        metadata: &metadata,
        out_dir: &glue,
        emitter: &scratchy_target_spyre_compiler::Spyre::of_kv_features(
            cfg!(feature = "kv-fp8"),
            cfg!(feature = "kv-dense"),
        ),
        dump_dir,
        inspect: &|_| Vec::new(),
    });
    // A build without a card writes the empty tape through the same writer, so the two can never
    // disagree on which items a tape has.
    let files = match scratchy_target_spyre::superdsc_bake::tape() {
        Some(t) => t.write(),
        None => Tape::default().write(),
    };
    // ⭐ EACH SHARD CRATE'S PROGRAMS, beside the tape, where its build script finds them through
    // this crate's `links` metadata (`DEP_SCRATCHY_SPYRE_TAPE_OUT_DIR`).
    for (k, shard) in files.shards.iter().enumerate() {
        scratchy_models_build::write_if_changed(&out_dir.join(format!("shard-{k}.rs")), shard);
    }
    println!("cargo:out_dir={}", out_dir.display());
    let mut tape = files.tape;
    let list = |items: &[String]| {
        items
            .iter()
            .map(|i| format!("{i:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    writeln!(
        tape,
        "/// The `cfg`s the models build sets on the crate that compiles its output.\n\
         pub static CFGS: [&str; {}] = [{}];\n\
         /// The compiled model variants, `<arch>::<variant>`, sorted.\n\
         pub static VARIANTS: [&str; {}] = [{}];\n\
         /// The emitted arch modules, sorted.\n\
         pub static ARCHES: [&str; {}] = [{}];",
        built.cfgs.len(),
        list(&built.cfgs),
        built.variants.len(),
        list(&built.variants),
        built.arches.len(),
        list(&built.arches),
    )
    .expect("a string takes a write");
    scratchy_models_build::write_if_changed(&out_dir.join("tape.rs"), &tape);
}
