// SPDX-License-Identifier: Apache-2.0
//! THE BAKE, END TO END — what this crate's build script baked for its scope, byte for byte.
//!
//! The build script runs the whole Spyre bake (the forward pipeline, the KTIR and SuperDSC
//! lowering, the device compile) and leaves its output in its `OUT_DIR`: the device images
//! (`superdsc-code/`) and the emitted Rust (`modules.rs` and one `<arch>.rs` per compiled arch).
//! This test hashes every one of them and compares the digests with the ones checked in for the
//! scope the build baked, `tests/bake_artifacts/<scope>.sha256` — first written from the all-C++
//! device compiler's output, which every step of its Rust port has reproduced.
//!
//! The scope is the build's own: the compiled model variants, the KV store and how far the bake
//! lowered, as the build script wrote them (`$OUT_DIR/baked_scope.rs`); the tensor-parallel world
//! and the chip, as the types this build names (`Build`, `Baked`). A scope with no checked-in
//! digests fails, naming the scope and listing what it built.
//!
//! The emitted Rust names the config files it reads by absolute path; the checkout's own path is
//! written as `<checkout>` before hashing, so the digests do not depend on where the tree is.
//! The compiled-in tokenizers are not hashed: they come from the Hub cache of the machine that builds.
//!
//! A change meant to move the artifacts updates the scope's file in the same commit, from the
//! built list this test prints on a mismatch.
//!
//! The digests pin the packing too: the order the images sit in `images.bin`, the fingerprints the
//! glue names its bundles by. The second test pins only what the card runs, independent of both:
//! every registered bundle's launches as a multiset of `(image, job_bin_ptr)` — each image
//! decompressed from its baked row and digested — the bundle as the digest of its sorted launches,
//! the build as the sorted bundle digests, compared with `tests/bake_artifacts/<scope>.content`. A
//! change that renames bundles or repacks images moves the first file and leaves this one alone.

extern crate scratchy_target_spyre_models as _;

use scratchy_target_spyre::bundle_code::collective::{Build, Tp, TpWorld, World};
use scratchy_target_spyre::bundle_code::{BakedImage, registered};
use scratchy_target_spyre::ktir::ddl_binds::{Baked, Gen1};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// What the build script baked (see its `write_baked_scope`).
pub struct BakedScope {
    /// The compiled model variants, `<arch>::<variant>`, sorted.
    pub variants: &'static [&'static str],
    /// The emitted arch modules, each written as `<arch>.rs`, sorted.
    pub arches: &'static [&'static str],
    pub kv: KvStore,
    pub lowering: Lowering,
    /// `scratchy-models`' root, under which the emitted Rust names its config files.
    pub models_root: &'static str,
}

/// The KV store the spyre emitter baked every model with.
pub enum KvStore {
    Dense,
    Fp8E4m3,
}

/// How far the bake lowered: `spyre-hw` compiles device images, `spyre-lower` stops at the card's
/// lowering, a host build lowers neither.
pub enum Lowering {
    Hw,
    Lower,
    Host,
}

const BAKED: BakedScope = include!(concat!(env!("OUT_DIR"), "/baked_scope.rs"));

/// A chip's name in a scope's file name.
trait ChipName {
    const NAME: &'static str;
}

impl ChipName for Gen1 {
    const NAME: &'static str = "snt1p0";
}

/// The scope as its digests file is named:
/// `<arch>.<variant>[+…].tp<ranks>.kv-<store>.<chip>.<lowering>`.
struct Scope;

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, variant) in BAKED.variants.iter().enumerate() {
            if i > 0 {
                f.write_str("+")?;
            }
            f.write_str(&variant.replace("::", "."))?;
        }
        let kv = match BAKED.kv {
            KvStore::Dense => "dense",
            KvStore::Fp8E4m3 => "fp8",
        };
        let lowering = match BAKED.lowering {
            Lowering::Hw => "spyre-hw",
            Lowering::Lower => "spyre-lower",
            Lowering::Host => "host",
        };
        let ranks = <Build as World>::RANKS;
        let chip = <Baked as ChipName>::NAME;
        write!(f, ".tp{ranks}.kv-{kv}.{chip}.{lowering}")
    }
}

/// One artifact's SHA-256.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    fn of(bytes: &[u8]) -> Sha256Digest {
        Sha256Digest(Sha256::digest(bytes).into())
    }

    /// THE PARSE BOUNDARY: 64 lowercase hex digits.
    fn parse(hex: &str) -> Option<Sha256Digest> {
        let nibble = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        };
        let (pairs, []) = hex.as_bytes().as_chunks::<2>() else {
            return None;
        };
        if pairs.len() != 32 {
            return None;
        }
        let mut out = [0u8; 32];
        for (byte, &[hi, lo]) in out.iter_mut().zip(pairs) {
            *byte = (nibble(hi)? << 4) | nibble(lo)?;
        }
        Some(Sha256Digest(out))
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// Every artifact by its path under `OUT_DIR` (`/`-separated), in path order.
type Digests = BTreeMap<String, Sha256Digest>;

/// The checkout this tree was built from: the deepest directory holding both this crate and
/// `scratchy-models`.
fn checkout() -> PathBuf {
    let models = Path::new(BAKED.models_root);
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|a| models.starts_with(a))
        .expect("this crate and scratchy-models share a checkout")
        .to_path_buf()
}

/// `bytes` with every occurrence of `from` written as `to`.
fn replaced(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut rest = bytes;
    while let Some(at) = rest.windows(from.len()).position(|w| w == from) {
        out.extend_from_slice(&rest[..at]);
        out.extend_from_slice(to);
        rest = &rest[at + from.len()..];
    }
    out.extend_from_slice(rest);
    out
}

/// Every file under `dir`, as `(path under OUT_DIR, file)`.
fn files_under(dir: &Path, under: &str, out: &mut Vec<(String, PathBuf)>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
        let name = entry
            .file_name()
            .into_string()
            .expect("artifact names are UTF-8");
        let path = entry.path();
        let key = format!("{under}/{name}");
        if path.is_dir() {
            files_under(&path, &key, out);
        } else {
            out.push((key, path));
        }
    }
}

/// What this build left in its `OUT_DIR`, digested.
fn built() -> Digests {
    let out = Path::new(env!("OUT_DIR"));
    let mut digests = Digests::new();
    let mut device = Vec::new();
    let images = out.join("superdsc-code");
    if images.is_dir() {
        files_under(&images, "superdsc-code", &mut device);
    }
    for (key, path) in device {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        digests.insert(key, Sha256Digest::of(&bytes));
    }
    let checkout = checkout();
    let checkout = checkout.as_os_str().as_encoded_bytes();
    let glue =
        std::iter::once("modules".to_string()).chain(BAKED.arches.iter().map(|a| a.to_string()));
    for module in glue {
        let key = format!("{module}.rs");
        let path = out.join(&key);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        digests.insert(
            key,
            Sha256Digest::of(&replaced(&bytes, checkout, b"<checkout>")),
        );
    }
    digests
}

/// A digests file: one `<sha256>  <path>` line per artifact (`shasum -a 256`'s format).
fn parse(text: &str, file: &Path) -> Digests {
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            let parsed = line
                .split_once("  ")
                .and_then(|(hex, path)| Some((path.to_string(), Sha256Digest::parse(hex)?)));
            parsed.unwrap_or_else(|| {
                panic!(
                    "{}:{}: not `<sha256>  <path>`: {line:?}",
                    file.display(),
                    i + 1
                )
            })
        })
        .collect()
}

fn listing(digests: &Digests) -> String {
    digests
        .iter()
        .map(|(path, d)| format!("{d}  {path}\n"))
        .collect()
}

#[test]
fn the_bake_reproduces_its_scopes_artifacts() {
    let scope = Scope.to_string();
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/bake_artifacts")
        .join(format!("{scope}.sha256"));
    let built = built();
    let Ok(text) = std::fs::read_to_string(&file) else {
        panic!(
            "no expected artifacts for the scope this build baked, `{scope}`: {} does not \
             exist. This build's artifacts:\n{}",
            file.display(),
            listing(&built)
        );
    };
    let expected = parse(&text, &file);
    let mut differ = Vec::new();
    for (path, want) in &expected {
        match built.get(path) {
            Some(got) if got == want => {}
            Some(got) => differ.push(format!("  {path}: expected {want}, built {got}")),
            None => differ.push(format!("  {path}: expected {want}, not built")),
        }
    }
    for (path, got) in &built {
        if !expected.contains_key(path) {
            differ.push(format!("  {path}: built {got}, not expected"));
        }
    }
    assert!(
        differ.is_empty(),
        "scope `{scope}`: {} of the bake's artifacts differ from {}:\n{}\nThis build's \
         artifacts:\n{}",
        differ.len(),
        file.display(),
        differ.join("\n"),
        listing(&built)
    );
}

/// One launch as the card runs it: its image's digest (`-` for a group compiled to a job plan
/// alone) at the device VA it starts at.
fn launch(image: &BakedImage<'_>, job_bin_ptr: u64) -> String {
    let bytes = match image {
        BakedImage::Raw(bytes) => bytes.to_vec(),
        BakedImage::Baked { images, row } => {
            let frame = &images.frames[*row as usize];
            let at = frame.offset as usize;
            let compressed = &images.blob[at..at + frame.frame_len as usize];
            let mut decompressor = zstd::bulk::Decompressor::with_dictionary(images.dictionary)
                .expect("the baked dictionary loads");
            let bytes = decompressor
                .decompress(compressed, frame.len as usize)
                .unwrap_or_else(|e| panic!("row {row}: {e}"));
            assert_eq!(
                bytes.len(),
                frame.len as usize,
                "row {row}: its baked length"
            );
            bytes
        }
    };
    if bytes.is_empty() {
        format!("-@{job_bin_ptr:#x}")
    } else {
        format!("{}@{job_bin_ptr:#x}", Sha256Digest::of(&bytes))
    }
}

/// Every registered bundle of world `T`, as the digest of its sorted launches.
fn bundles_of<T: Tp>(out: &mut Vec<String>) {
    for code in registered::<T>() {
        let mut launches: Vec<String> = code
            .groups
            .iter()
            .map(|g| launch(&g.init_binary, g.job_bin_ptr))
            .collect();
        launches.sort_unstable();
        let mut text = String::new();
        for l in &launches {
            text.push_str(l);
            text.push('\n');
        }
        out.push(format!(
            "{}  tp{} launches={}",
            Sha256Digest::of(text.as_bytes()),
            T::RANKS,
            launches.len()
        ));
    }
}

#[test]
fn the_bake_runs_its_scopes_launches() {
    let scope = Scope.to_string();
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/bake_artifacts")
        .join(format!("{scope}.content"));
    let mut built = Vec::new();
    bundles_of::<TpWorld<1>>(&mut built);
    if <Build as World>::RANKS != 1 {
        bundles_of::<Build>(&mut built);
    }
    built.sort_unstable();
    let listing: String = built.iter().map(|l| format!("{l}\n")).collect();
    let Ok(text) = std::fs::read_to_string(&file) else {
        panic!(
            "no expected launches for the scope this build baked, `{scope}`: {} does not exist. \
             This build's launches:\n{listing}",
            file.display()
        );
    };
    let mut expected: Vec<&str> = text.lines().collect();
    expected.sort_unstable();
    let built: Vec<&str> = built.iter().map(String::as_str).collect();
    let missing: Vec<&str> = expected
        .iter()
        .filter(|l| !built.contains(l))
        .copied()
        .collect();
    let extra: Vec<&str> = built
        .iter()
        .filter(|l| !expected.contains(l))
        .copied()
        .collect();
    assert!(
        expected == built,
        "scope `{scope}`: the registered bundles' launches differ from {} — expected, not \
         built:\n{}\nbuilt, not expected:\n{}\nThis build's launches:\n{listing}",
        file.display(),
        missing.join("\n"),
        extra.join("\n"),
    );
}
