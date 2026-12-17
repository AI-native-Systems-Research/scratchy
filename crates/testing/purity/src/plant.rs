//! A scratch tree that a measurement reads like the repository: the scaffold, plus planted files.

use std::path::PathBuf;

use crate::leaves::Leaf;
use crate::{Measured, Measurement, measure};

/// What a measurement reads besides the planted files: the roots, a workspace with one member in a
/// neutral zone, a model config whose names the P7 meter looks for, and a target home.
const SCAFFOLD: &[File] = &[
    File {
        rel: "Cargo.toml",
        text: "[workspace]\nresolver = \"2\"\nmembers = [\"crates/core/fixture\"]\n",
    },
    File {
        rel: "crates/core/fixture/Cargo.toml",
        text: "[package]\nname = \"fixture\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
    },
    File {
        rel: "crates/core/fixture/src/lib.rs",
        text: "",
    },
    File {
        rel: "crates/models/arch/configs/fixturearch/fixture-model.json",
        text: "{\"model_type\": \"fixturemodel\"}\n",
    },
    File {
        rel: "backends/metal/crates/.keep",
        text: "",
    },
    File {
        rel: "tools/.keep",
        text: "",
    },
];

/// A file of the scaffold: its path from the tree's root, and its text.
struct File {
    rel: &'static str,
    text: &'static str,
}

/// A scratch tree, removed when the value drops.
pub(crate) struct Planted(PathBuf);

impl Planted {
    /// The scaffold and `files` (each a path from the tree's root and its text), under a scratch
    /// directory named for `label` and this process. No two files, nor a file and the scaffold,
    /// share a path.
    pub(crate) fn of<'a>(label: &str, files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        let root =
            std::env::temp_dir().join(format!("scratchy-purity-{label}-{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root).unwrap_or_else(|e| panic!("{}: {e}", root.display()));
        }
        let tree = Self(root);
        for f in SCAFFOLD {
            tree.write(f.rel, f.text);
        }
        for (rel, text) in files {
            assert!(
                !tree.0.join(rel).exists(),
                "{rel}: two planted files, or a planted file and the scaffold, share it"
            );
            tree.write(rel, text);
        }
        tree
    }

    fn write(&self, rel: &str, text: &str) {
        let path = self.0.join(rel);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        }
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    pub(crate) fn measure(&self) -> Measurement {
        measure(&self.0)
    }
}

impl Drop for Planted {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            eprintln!("{}: {e}", self.0.display());
        }
    }
}

/// How many of `leaf`'s sites `measured` has in the file `rel`.
pub(crate) fn sites_at(measured: &Measured, leaf: Leaf, rel: &str) -> usize {
    measured
        .get(&leaf)
        .into_iter()
        .flatten()
        .filter(|(key, _)| key.file == rel)
        .map(|(_, sites)| sites.len())
        .sum()
}
