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
use crate::plant::{Planted, sites_at};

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

impl NotSite {
    /// Its file's path to plant it at, from the tree's root, and its planted text.
    pub(crate) fn read(&self) -> (String, String) {
        let at = self.path.display();
        let content = std::fs::read_to_string(&self.path).unwrap_or_else(|e| panic!("{at}: {e}"));
        let Some((rel, text)) = content.split_once('\n') else {
            panic!("{at}: the first line is the path to plant it at, the rest its text");
        };
        (rel.trim().to_string(), text.to_string())
    }

    /// How many of its leaf's sites this tree's meter finds in it, planted alone.
    pub(crate) fn counted(&self) -> usize {
        let (rel, text) = self.read();
        let planted = Planted::of("not-site", [(rel.as_str(), text.as_str())]);
        sites_at(&planted.measure().sites, self.leaf, &rel)
    }

    /// The not-site in the file at `path`, under its leaf's directory.
    pub(crate) fn at(path: &Path) -> Self {
        let stem = path
            .parent()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| panic!("{}: not under a leaf's directory", path.display()));
        Self {
            leaf: leaf_of(&stem),
            name: path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path: path.to_path_buf(),
        }
    }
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
pub(crate) fn added(repo: &Path, base: &str, leaf: Leaf) -> Vec<NotSite> {
    let at_base = git::ls(repo, base, &format!("{DIR}/{}", leaf.spec().stem));
    all(repo)
        .into_iter()
        .filter(|n| n.leaf == leaf && !at_base.contains(&n.name))
        .collect()
}

/// How many of its leaf's sites the base's own meter finds in `not_site`: the base checkout at
/// `base_tree` builds its own `scratchy-purity`, in a target directory of its own, and counts it.
pub(crate) fn counted_at_base(base_tree: &Path, not_site: &NotSite) -> usize {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::process::Command::new(cargo)
        .args(["run", "-q", "-p", "scratchy-purity", "--manifest-path"])
        .arg(base_tree.join("Cargo.toml"))
        .args(["--", "count"])
        .arg(&not_site.path)
        .env("CARGO_TARGET_DIR", base_tree.join("target"))
        .output()
        .unwrap_or_else(|e| panic!("the base's scratchy-purity: {e}"));
    assert!(
        out.status.success(),
        "the base's scratchy-purity, counting {}: {}",
        not_site.path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().parse().unwrap_or_else(|e| {
        panic!(
            "the base's count of {}: {text:?}: {e}",
            not_site.path.display()
        )
    })
}
