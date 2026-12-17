//! The pins: one file per leaf, `debt/<leaf>.txt`, a line per key: `count<TAB>file<TAB>owner`,
//! sorted. A leaf at zero has an empty file.

use std::collections::BTreeMap;
use std::path::Path;

use crate::leaves::Leaf;
use crate::{Key, Measured, Site};

/// The pins' directory, from the repository root.
pub(crate) const DIR: &str = "crates/testing/purity/debt";

/// One leaf's pinned count per key.
pub(crate) type Pins = BTreeMap<Key, usize>;

/// A leaf's measured sites as counts per key.
pub(crate) fn counts(by_key: &BTreeMap<Key, Vec<Site>>) -> Pins {
    by_key.iter().map(|(k, v)| (k.clone(), v.len())).collect()
}

/// A pin file's text.
pub(crate) fn render(pins: &Pins) -> String {
    pins.iter()
        .map(|(key, n)| format!("{n}\t{}\t{}\n", key.file, key.owner))
        .collect()
}

/// A pin file's counts. A line that does not parse is a broken pin, and fails loudly.
pub(crate) fn parse(text: &str, what: &str) -> Pins {
    text.lines()
        .map(|l| {
            let mut parts = l.splitn(3, '\t');
            let (Some(n), Some(file), Some(owner)) = (parts.next(), parts.next(), parts.next())
            else {
                panic!("{what}: `{l}` is not `count<TAB>file<TAB>owner`");
            };
            let n = n
                .parse()
                .unwrap_or_else(|e| panic!("{what}: `{l}`: the count does not parse: {e}"));
            (
                Key {
                    file: file.to_string(),
                    owner: owner.to_string(),
                },
                n,
            )
        })
        .collect()
}

/// A leaf's pins in the working tree; `None` when it has no pin file.
pub(crate) fn read(repo: &Path, leaf: Leaf) -> Option<Pins> {
    let path = repo.join(DIR).join(leaf.file_name());
    let text = std::fs::read_to_string(&path).ok()?;
    Some(parse(&text, &path.display().to_string()))
}

/// Pin every leaf at its measured sites.
pub(crate) fn write_all(repo: &Path, measured: &Measured) {
    let dir = repo.join(DIR);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for (leaf, by_key) in measured.iter().filter(|(l, _)| l.pinned_here()) {
        let path = dir.join(leaf.file_name());
        std::fs::write(&path, render(&counts(by_key)))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
}

/// A leaf's total count.
pub(crate) fn total(pins: &Pins) -> usize {
    pins.values().sum()
}
