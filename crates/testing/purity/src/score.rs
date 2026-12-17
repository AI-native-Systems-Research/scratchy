//! The purity score: how pure the tree is, from 0 to 100, as the share of files that obey the
//! rules.
//!
//! - A leaf's score is the share of the files its meter reads (in its scope) that hold none of its
//!   sites: `100 × (1 − dirty / read)`.
//! - A component's score is the share of the files any of its leaves reads that hold no site of
//!   any of them, and the uber score is the share of the files any leaf reads that hold no site at
//!   all: a file is pure only if it obeys every metered rule that reads it.
//! - A clause nothing meters yet has no score: it is reported as coverage (the clauses metered, of
//!   all clauses), never counted as pure or impure.
//!
//! Every score is a share of files, so no count is ever added to a count of another unit, and a
//! file is counted once however many sites it holds.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::Measurement;
use crate::leaves::{BLIND, Clause, Component, Leaf, Meter, Scope};
use crate::tree::Place;

/// The score's file, from the repository root: the purity a change claims. `bless` writes it and
/// the tests fail unless it is the measured one, so every change that moves purity carries its
/// score in its diff, and `git log -p` of the file is the score's history.
pub(crate) const SCORE: &str = "crates/testing/purity/score.txt";

/// One counted leaf: its sites, the files holding them, and the files its meter read.
pub(crate) struct LeafScore {
    pub(crate) sites: usize,
    pub(crate) dirty: usize,
    pub(crate) read: usize,
}

impl LeafScore {
    /// The share of the files read that hold none of the leaf's sites, out of 100; `None` when
    /// the meter read no file.
    pub(crate) fn score(&self) -> Option<f64> {
        (self.read > 0).then(|| 100.0 * (1.0 - self.dirty as f64 / self.read as f64))
    }
}

/// The tree's score.
pub(crate) struct Score {
    pub(crate) leaves: BTreeMap<Leaf, LeafScore>,
    /// Each component's score; `None` for one with no counted leaf that read a file.
    pub(crate) components: Vec<(Component, Option<f64>)>,
    pub(crate) total: f64,
    /// The clauses some leaf meters, and all the clauses.
    pub(crate) metered: usize,
    pub(crate) clauses: usize,
}

/// One counted leaf's files: those its meter read, in its scope, and those holding its sites.
struct Files<'a> {
    read: BTreeSet<&'a String>,
    dirty: BTreeSet<&'a String>,
}

/// The share of `read` that is not in `dirty`, out of 100; `None` when nothing was read.
fn share<'a>(
    read: impl IntoIterator<Item = &'a String>,
    dirty: impl IntoIterator<Item = &'a String>,
) -> Option<f64> {
    let read: BTreeSet<&String> = read.into_iter().collect();
    let dirty: BTreeSet<&String> = dirty.into_iter().filter(|f| read.contains(f)).collect();
    (!read.is_empty()).then(|| 100.0 * (1.0 - dirty.len() as f64 / read.len() as f64))
}

/// The score of one measurement.
pub(crate) fn of(m: &Measurement) -> Score {
    let mut files: BTreeMap<Leaf, Files> = BTreeMap::new();
    let mut leaves = BTreeMap::new();
    for leaf in Leaf::ALL {
        let Meter::Counted(scope, readers) = leaf.spec().meter else {
            continue;
        };
        let in_scope = |place: &Place| match scope {
            Scope::Library => *place == Place::Library,
            Scope::All => true,
        };
        let read: BTreeSet<&String> = readers
            .iter()
            .filter_map(|r| m.read.get(r))
            .flatten()
            .filter(|(_, place)| in_scope(place))
            .map(|(file, _)| file)
            .collect();
        let by_key = &m.sites[&leaf];
        let dirty: BTreeSet<&String> = by_key.keys().map(|k| &k.file).collect();
        leaves.insert(
            leaf,
            LeafScore {
                sites: by_key.values().map(Vec::len).sum(),
                dirty: dirty.len(),
                read: read.len(),
            },
        );
        files.insert(leaf, Files { read, dirty });
    }
    let union = |pick: &dyn Fn(&Leaf) -> bool| {
        let chosen: Vec<&Files> = files
            .iter()
            .filter(|(l, _)| pick(l))
            .map(|(_, f)| f)
            .collect();
        share(
            chosen.iter().flat_map(|f| f.read.iter().copied()),
            chosen.iter().flat_map(|f| f.dirty.iter().copied()),
        )
    };
    let components: Vec<(Component, Option<f64>)> = Component::ALL
        .iter()
        .map(|c| (*c, union(&|l: &Leaf| l.spec().component == *c)))
        .collect();
    let total = union(&|_: &Leaf| true).unwrap_or(100.0);
    let metered: BTreeSet<Clause> = Leaf::ALL.iter().flat_map(|l| l.spec().clauses()).collect();
    Score {
        leaves,
        components,
        total,
        metered: metered.len(),
        clauses: metered.len() + BLIND.len(),
    }
}

/// A score as written: two decimals, or `unmetered`.
pub(crate) fn shown(score: Option<f64>) -> String {
    score.map_or_else(|| "unmetered".to_string(), |s| format!("{s:.2}"))
}

/// The score file's text: the uber score with its coverage, each component, and each counted
/// leaf with its sites and files.
pub(crate) fn render(score: &Score) -> String {
    let mut text = format!(
        "{:.2}\tuber ({} of {} clauses metered)\n",
        score.total, score.metered, score.clauses
    );
    for (c, s) in &score.components {
        text.push_str(&format!("{}\t{}\n", shown(*s), c.name()));
    }
    for (leaf, s) in &score.leaves {
        text.push_str(&format!(
            "{}\t{}\t{} sites in {} of {} files\n",
            shown(s.score()),
            leaf.spec().stem,
            s.sites,
            s.dirty,
            s.read
        ));
    }
    text
}

/// Write the score of `measurement`, the working tree's.
pub(crate) fn write(repo: &Path, measurement: &Measurement) {
    let path = repo.join(SCORE);
    std::fs::write(&path, render(&of(measurement)))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}
