//! The commits the metric reads besides the working tree: the base a change is judged against.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::tree;

/// `git show <rev>:<path>`, or `None` when `rev` has no such file.
pub(crate) fn show(repo: &Path, rev: &str, path: &str) -> Option<String> {
    let out = git(repo)
        .arg("show")
        .arg(format!("{rev}:{path}"))
        .output()
        .unwrap_or_else(|e| panic!("git show: {e}"));
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Where this tree's history forks from `base`'s: `git merge-base <base> HEAD`. A change is judged
/// against its fork point, never against wherever `base` has moved since, so what it states of its
/// effect stays true while the base merges others.
pub(crate) fn fork(repo: &Path, base: &str) -> String {
    let out = git(repo)
        .args(["merge-base", base, "HEAD"])
        .output()
        .unwrap_or_else(|e| panic!("git merge-base: {e}"));
    assert!(
        out.status.success(),
        "git merge-base {base} HEAD: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// The names of the files in `dir` at `rev`; empty when `rev` has no such directory.
pub(crate) fn ls(repo: &Path, rev: &str, dir: &str) -> Vec<String> {
    let out = git(repo)
        .args(["ls-tree", "--name-only", rev])
        .arg(format!("{dir}/"))
        .output()
        .unwrap_or_else(|e| panic!("git ls-tree: {e}"));
    assert!(
        out.status.success(),
        "git ls-tree {rev} {dir}/: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.rsplit('/').next())
        .map(str::to_string)
        .collect()
}

/// A commit's tree, the part the meters read, written out to a fresh directory. The directory is
/// removed when the value drops.
pub(crate) struct Checkout {
    pub(crate) dir: PathBuf,
}

impl Checkout {
    pub(crate) fn of(repo: &Path, rev: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("scratchy-purity-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        }
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let mut archive = git(repo)
            .args(["archive", "--format=tar", rev])
            .args(tree::Root::ALL.iter().map(|r| r.text()))
            .args(["Cargo.toml", "Cargo.lock"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("git archive: {e}"));
        let Some(tarball) = archive.stdout.take() else {
            panic!("git archive: no stdout");
        };
        let untar = Command::new("tar")
            .arg("-x")
            .arg("-C")
            .arg(&dir)
            .stdin(tarball)
            .status()
            .unwrap_or_else(|e| panic!("tar: {e}"));
        let archived = archive
            .wait()
            .unwrap_or_else(|e| panic!("git archive: {e}"));
        assert!(
            archived.success() && untar.success(),
            "git archive {rev} | tar -x: {archived}, {untar}"
        );
        Self { dir }
    }
}

impl Drop for Checkout {
    fn drop(&mut self) {
        // A leftover directory is only disk, and the next checkout clears it.
        if let Err(e) = std::fs::remove_dir_all(&self.dir) {
            eprintln!("{}: {e}", self.dir.display());
        }
    }
}

fn git(repo: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(repo);
    cmd
}
