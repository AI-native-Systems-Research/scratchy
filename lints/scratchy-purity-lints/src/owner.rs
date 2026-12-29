//! Which source files a crate's token walks read: one target per package reads them all.

use crate::comments;
use rustc_lint::{EarlyContext, LintContext};
use rustc_span::SourceFile;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Whether this crate is its package's owner target, the one that checks the whole package.
pub fn owns_package(sess: &rustc_session::Session, owner: &Option<PathBuf>, root: &Path) -> bool {
    !sess.opts.test && owner.as_deref() == Some(root)
}

/// The crate root, relative to its package's manifest directory where it is under it.
pub fn crate_root(sess: &rustc_session::Session, manifest_dir: &Path) -> Option<PathBuf> {
    let cwd = std::env::current_dir().unwrap_or_default();
    let root = cwd.join(sess.local_crate_source_file()?.local_path()?);
    Some(
        root.strip_prefix(manifest_dir)
            .map(Path::to_path_buf)
            .unwrap_or(root),
    )
}

/// The files this crate's token walks read. The package's owner target
/// (`comments::owner_target`) reads every file of the package, compiled or not; a loose
/// single-file crate reads the files it compiles; every other target of a package reads none,
/// since its owner already did.
pub fn checked_files(cx: &EarlyContext<'_>, manifest_dir: &Path) -> Vec<Arc<SourceFile>> {
    let sess = cx.sess();
    let cwd = std::env::current_dir().unwrap_or_default();
    let Some(root) = crate_root(sess, manifest_dir) else {
        return Vec::new();
    };
    let manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap_or_default();
    let owner = comments::owner_target(&manifest, |p| manifest_dir.join(p).exists());
    if owns_package(sess, &owner, &root) {
        comments::package_files(manifest_dir)
            .iter()
            .filter_map(|path| sess.source_map().load_file(path).ok())
            .collect()
    } else if comments::loose(&root) {
        sess.source_map()
            .files()
            .iter()
            .filter(|file| {
                let rustc_span::FileName::Real(real) = &file.name else {
                    return false;
                };
                !file.is_imported()
                    && real
                        .local_path()
                        .is_some_and(|p| comments::scanned(&cwd.join(p), manifest_dir))
            })
            .cloned()
            .collect()
    } else {
        Vec::new()
    }
}
