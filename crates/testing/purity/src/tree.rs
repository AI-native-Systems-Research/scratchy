//! The files the metric reads: every Rust file, kernel source, manifest and override in the tree.

use std::path::{Path, PathBuf};

/// The directories the walk starts from, from the repository root. Each backend's workspace is
/// under `backends`.
pub(crate) const ROOTS: &[&str] = &["crates", "backends", "tools"];

/// Directory names the walk never enters: build output, and anything hidden.
const NOT_SOURCE: &[&str] = &["target", "node_modules"];

/// Directory names whose files are not library code.
const NOT_LIBRARY: &[&str] = &["tests", "benches", "examples"];

/// What a file is, which decides how it is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Rust,
    /// A Metal source or a C header beside one.
    Kernel,
    /// A `Cargo.toml`.
    Manifest,
    /// A model config's hand-written `*.overrides.json`.
    Overrides,
}

/// Where code sits: in the library, or in test code (under a `tests`/`benches`/`examples`
/// directory, a `#[test]` or `#[cfg(test)]` item, or a file a `#[cfg(test)] mod name;` declares).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    Library,
    Test,
}

/// One file to read.
#[derive(Debug)]
pub struct File {
    pub(crate) path: PathBuf,
    /// The path from the repository root, with `/` separators: the file half of every site key.
    pub(crate) rel: String,
    pub(crate) kind: Kind,
    pub(crate) place: Place,
}

/// Every file under [`ROOTS`] plus the root manifest, sorted by path.
pub fn files(repo: &Path) -> Vec<File> {
    let mut out = Vec::new();
    for root in ROOTS {
        let dir = repo.join(root);
        assert!(
            dir.is_dir(),
            "{root}: no such directory under {}",
            repo.display()
        );
        walk(repo, &dir, Place::Library, &mut out);
    }
    out.push(File {
        path: repo.join("Cargo.toml"),
        rel: "Cargo.toml".to_string(),
        kind: Kind::Manifest,
        place: Place::Library,
    });
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    out
}

fn walk(repo: &Path, dir: &Path, place: Place, out: &mut Vec<File>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if NOT_SOURCE.contains(&name.as_str()) {
                continue;
            }
            let inner = if NOT_LIBRARY.contains(&name.as_str()) {
                Place::Test
            } else {
                place
            };
            walk(repo, &path, inner, out);
            continue;
        }
        let kind = if name.ends_with(".rs") {
            Kind::Rust
        } else if name.ends_with(".metal") || name.ends_with(".h") {
            Kind::Kernel
        } else if name == "Cargo.toml" {
            Kind::Manifest
        } else if name.ends_with(".overrides.json") {
            Kind::Overrides
        } else {
            continue;
        };
        let rel = path
            .strip_prefix(repo)
            .unwrap_or(&path)
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        out.push(File {
            path,
            rel,
            kind,
            place,
        });
    }
}
