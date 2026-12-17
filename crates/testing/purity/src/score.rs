//! The uber metric. A leaf's progress is `p = 1 − ln(1 + d) / ln(1 + a)`: `d` its count now,
//! `a` its count at the epoch commit, both under the current definition. A leaf above its anchor
//! reads below zero. A component is 100 × the mean progress of its leaves that had debt at the
//! epoch (100 when none had), and the uber metric is the mean of the 14 components.
//!
//! A leaf at zero at the epoch is a gate and nothing else: it has no progress to make, so it is in
//! no mean, and a meter that finds nothing never raises a score.
//!
//! No component is a share of a total, so progress in one never moves another; counts in
//! different units are never added; and a halving of any leaf's count is worth about the same.
//!
//! The anchors carry the definition that took them, a hash of this crate's source: a change to a
//! meter re-takes them at the same commit (`purity bless`), or the tests fail.

use std::collections::BTreeMap;
use std::path::Path;

use crate::leaves::{Component, Leaf};
use crate::{debt, git, measure};

/// The anchors' file, from the repository root: `commit<TAB>hash`, `definition<TAB>hash`, then
/// `total<TAB>pin file` per leaf.
pub(crate) const EPOCH: &str = "crates/testing/purity/epoch.txt";

/// This crate, whose source is the meters' definition, from the repository root.
const CRATE: &str = "crates/testing/purity";

/// The commit the anchors were taken at, the definition that took them, and each leaf's total
/// there by pin file name.
pub(crate) struct Epoch {
    pub(crate) commit: String,
    pub(crate) definition: Definition,
    pub(crate) anchors: BTreeMap<Leaf, usize>,
}

/// The hash of the meters' definition ([`definition`]), written in hex.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Definition(u64);

impl std::fmt::Display for Definition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// The uber metric and its components, each at most 100.
pub(crate) struct Uber {
    pub(crate) components: Vec<(Component, f64)>,
    pub(crate) total: f64,
}

/// The working tree's epoch, taken under the current definition: a stale one fails loudly.
pub(crate) fn current_epoch(repo: &Path) -> Epoch {
    let epoch = read_epoch(repo);
    let now = definition(repo);
    assert_eq!(
        epoch.definition, now,
        "{EPOCH}: the meters changed since the anchors were taken at {}; re-take them there under \
         the current definition: `cargo run -p scratchy-purity -- bless`",
        epoch.commit
    );
    epoch
}

/// The working tree's epoch, as written.
pub(crate) fn read_epoch(repo: &Path) -> Epoch {
    let path = repo.join(EPOCH);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines();
    let mut header = |key: &str| {
        let line = lines.next().unwrap_or_default();
        match line.split_once('\t') {
            Some((k, v)) if k == key => v.to_string(),
            _ => panic!("{EPOCH}: `{line}` is not `{key}<TAB>hash`"),
        }
    };
    let commit = header("commit");
    let definition = header("definition");
    let definition = u64::from_str_radix(&definition, 16)
        .map(Definition)
        .unwrap_or_else(|e| panic!("{EPOCH}: definition `{definition}`: {e}"));
    let anchors = lines
        .map(|l| {
            let (n, file) = l
                .split_once('\t')
                .unwrap_or_else(|| panic!("{EPOCH}: `{l}` is not `total<TAB>pin file`"));
            let n = n
                .parse()
                .unwrap_or_else(|e| panic!("{EPOCH}: `{l}`: the total does not parse: {e}"));
            let leaf = Leaf::ALL
                .into_iter()
                .find(|leaf| leaf.file_name() == file)
                .unwrap_or_else(|| panic!("{EPOCH}: `{file}` is no leaf's pin file"));
            (leaf, n)
        })
        .collect();
    Epoch {
        commit,
        definition,
        anchors,
    }
}

/// Anchor the metric at `rev`, measured under the current definition.
pub(crate) fn write_epoch(repo: &Path, rev: &str) {
    let commit = git::commit(repo, rev);
    let checkout = git::Checkout::of(repo, &commit);
    let measured = measure(&checkout.dir);
    let mut text = format!("commit\t{commit}\ndefinition\t{}\n", definition(repo));
    for (leaf, by_key) in &measured {
        let total = debt::total(&debt::counts(by_key));
        text.push_str(&format!("{total}\t{}\n", leaf.file_name()));
    }
    let path = repo.join(EPOCH);
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The hash of the meters' definition: this crate's manifest and source, as the working tree
/// holds them. FNV-1a, so the hash is the same on every toolchain.
pub(crate) fn definition(repo: &Path) -> Definition {
    let src = repo.join(CRATE).join("src");
    let mut files: Vec<_> = std::fs::read_dir(&src)
        .unwrap_or_else(|e| panic!("{}: {e}", src.display()))
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    files.insert(0, repo.join(CRATE).join("Cargo.toml"));
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for path in files {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for b in name.unwrap_or_default().bytes().chain([0]).chain(bytes) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Definition(h)
}

/// One leaf's progress since the epoch; `None` for a leaf that had no debt there.
fn progress(now: usize, anchor: usize) -> Option<f64> {
    (anchor > 0).then(|| 1.0 - (1.0 + now as f64).ln() / (1.0 + anchor as f64).ln())
}

/// The uber metric of the leaf totals `totals`, against `anchors`.
pub(crate) fn uber(totals: &BTreeMap<Leaf, usize>, anchors: &BTreeMap<Leaf, usize>) -> Uber {
    let components: Vec<(Component, f64)> = Component::ALL
        .iter()
        .map(|c| {
            let ps: Vec<f64> = totals
                .iter()
                .filter(|(leaf, _)| leaf.spec().component == *c)
                .filter_map(|(leaf, now)| {
                    let anchor = anchors.get(leaf).copied();
                    let anchor = anchor
                        .unwrap_or_else(|| panic!("{EPOCH}: no anchor for {}", leaf.file_name()));
                    progress(*now, anchor)
                })
                .collect();
            let mean = if ps.is_empty() {
                1.0
            } else {
                ps.iter().sum::<f64>() / ps.len() as f64
            };
            (*c, 100.0 * mean)
        })
        .collect();
    let total = components.iter().map(|(_, s)| s).sum::<f64>() / components.len() as f64;
    Uber { components, total }
}

/// The score's file, from the repository root: the purity a change claims. `bless` writes it and
/// the tests fail unless it is the measured one, so every change that moves purity carries its
/// score in its diff, and `git log -p` of the file is the metric's history.
pub(crate) const SCORE: &str = "crates/testing/purity/score.txt";

/// The score file's text for leaf totals `totals`: the uber metric, each component, and each
/// leaf's total.
pub(crate) fn render(totals: &BTreeMap<Leaf, usize>, anchors: &BTreeMap<Leaf, usize>) -> String {
    let u = uber(totals, anchors);
    let mut text = format!("{:.2}\tuber\n", u.total);
    for (c, s) in &u.components {
        text.push_str(&format!("{s:.2}\t{}\n", c.name()));
    }
    for (leaf, n) in totals {
        text.push_str(&format!("{n}\t{}\n", leaf.file_name()));
    }
    text
}

/// Write the score of the working tree's pins against its anchors.
pub(crate) fn write_score(repo: &Path) {
    let epoch = current_epoch(repo);
    let totals: BTreeMap<Leaf, usize> = Leaf::ALL
        .into_iter()
        .map(|leaf| {
            let pins = debt::read(repo, leaf)
                .unwrap_or_else(|| panic!("{}: no pin file", leaf.file_name()));
            (leaf, debt::total(&pins))
        })
        .collect();
    let path = repo.join(SCORE);
    std::fs::write(&path, render(&totals, &epoch.anchors))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}
