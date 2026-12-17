//! Not-sites: planted text a leaf's meter must not count, the proof a change gives when its meter
//! stops seeing a site the base counted.
//!
//! A meter that sees less of the base is either a false positive fixed or a meter narrowed, and
//! the counts cannot tell them apart. So the report fails such a drop unless the change adds a
//! not-site for that leaf: the shape the meter used to count by mistake, which the fixture test
//! then holds at zero for good. A narrowed meter has no such shape to show.
//!
//! Each not-site is a file `<DIR>/<leaf stem>/<name>.txt`: its first line is the path, from the
//! tree's root, where the test plants it, and the rest is the planted text.

use std::path::{Path, PathBuf};

use crate::git;
use crate::leaves::Leaf;

/// Where the not-sites live, from the repository root.
pub(crate) const DIR: &str = "crates/testing/purity/not-sites";

/// One not-site.
pub(crate) struct NotSite {
    pub(crate) leaf: Leaf,
    /// Its file's name under its leaf's directory.
    pub(crate) name: String,
    /// Its file: the path to plant it at, on the first line, then the planted text.
    pub(crate) path: PathBuf,
}

/// The leaf whose stem names a directory under [`DIR`].
fn leaf_of(stem: &str) -> Leaf {
    Leaf::ALL
        .into_iter()
        .find(|l| l.spec().stem == stem)
        .unwrap_or_else(|| panic!("{DIR}/{stem}: no leaf has this stem"))
}

/// Every not-site in the tree at `repo`.
pub(crate) fn all(repo: &Path) -> Vec<NotSite> {
    let dir = repo.join(DIR);
    let Ok(stems) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for stem in stems.flatten() {
        let stem_name = stem.file_name().to_string_lossy().into_owned();
        let leaf = leaf_of(&stem_name);
        let files =
            std::fs::read_dir(stem.path()).unwrap_or_else(|e| panic!("{DIR}/{stem_name}: {e}"));
        for file in files.flatten() {
            out.push(NotSite {
                leaf,
                name: file.file_name().to_string_lossy().into_owned(),
                path: file.path(),
            });
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// The not-sites of `leaf` here that `base` does not have.
pub(crate) fn added(repo: &Path, base: &str, leaf: Leaf) -> Vec<String> {
    let stem = leaf.spec().stem;
    let at_base = git::ls(repo, base, &format!("{DIR}/{stem}"));
    all(repo)
        .into_iter()
        .filter(|n| n.leaf == leaf && !at_base.contains(&n.name))
        .map(|n| format!("`{DIR}/{stem}/{}`", n.name))
        .collect()
}
