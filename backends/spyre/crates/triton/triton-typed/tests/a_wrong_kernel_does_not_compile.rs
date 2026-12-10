// SPDX-License-Identifier: Apache-2.0
//! A KERNEL THAT BREAKS AN OP'S LAW IS A RUSTC ERROR AT ITS `.py` LINE.
//!
//! `elementwise.py`'s `gelu_fwd`, emitted and compiled by rustc against `tl.rs`, compiles. The
//! same kernel with its output descriptor's block transposed (`[BLOCK_N, BLOCK_M]`) stores a
//! `[BLOCK_M, BLOCK_N]` tile into a `[BLOCK_N, BLOCK_M]` block: rustc refuses it, at the line of
//! the `store`, and the error names `elementwise.py` and that line.

use std::path::PathBuf;
use std::process::Command;

use triton_typed::emit::{KernelSource, emit};

/// gelu's pointer types, from the one table.
fn pointers() -> &'static [(&'static str, &'static str)] {
    triton_typed::table::KERNELS
        .iter()
        .find(|k| k.entry == "gelu_fwd")
        .expect("gelu_fwd is in the table")
        .pointers
}

fn kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../kernels")
}

/// Compile `emitted` as a library against `tl.rs`; returns rustc's success and its stderr.
fn rustc(name: &str, emitted: &str) -> (bool, String) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).expect("create the test dir");
    let tl = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tl.rs");
    let lib = dir.join("lib.rs");
    std::fs::write(
        &lib,
        format!(
            "#[path = {:?}]\npub mod tl;\n{emitted}",
            tl.display().to_string()
        ),
    )
    .expect("write the program");
    let out = Command::new(env!("TRITON_TYPED_RUSTC"))
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2024",
            "--emit",
            "metadata",
            "--crate-name",
        ])
        .arg(name)
        .arg("--out-dir")
        .arg(&dir)
        .arg(&lib)
        .output()
        .expect("run rustc");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn gelu_compiles_and_a_transposed_store_is_refused_at_its_line() {
    let src =
        std::fs::read_to_string(kernels_dir().join("elementwise.py")).expect("read the kernel");
    let kernel = |src: &str| {
        emit(&KernelSource {
            src,
            file: "elementwise.py",
            entry: "gelu_fwd",
            pointers: pointers(),
        })
        .expect("emit gelu_fwd")
    };

    let (ok, err) = rustc("gelu_as_written", &kernel(&src));
    assert!(ok, "the kernel as written must compile:\n{err}");

    // The output descriptor's block, transposed — inside `gelu_fwd` only.
    let def = src
        .find("def gelu_fwd")
        .expect("gelu_fwd is in elementwise.py");
    let o_desc = def
        + src[def..]
            .find("o_desc = tl.make_tensor_descriptor")
            .expect("its o_desc");
    let block = o_desc
        + src[o_desc..]
            .find("block_shape=[BLOCK_M, BLOCK_N]")
            .expect("its block");
    let mut broken = src.clone();
    broken.replace_range(
        block..block + "block_shape=[BLOCK_M, BLOCK_N]".len(),
        "block_shape=[BLOCK_N, BLOCK_M]",
    );
    let store = def + src[def..].find("o_desc.store(").expect("its store");
    let store_line = src[..store].matches('\n').count() + 1;

    let (ok, err) = rustc("gelu_transposed_store", &kernel(&broken));
    assert!(
        !ok,
        "a store of a [BLOCK_M, BLOCK_N] tile into a [BLOCK_N, BLOCK_M] block must not compile"
    );
    let tag = format!("elementwise.py:{store_line}");
    assert!(
        err.contains("mismatched types") && err.contains(&tag),
        "rustc must refuse the store at {tag}; it said:\n{err}"
    );
}
