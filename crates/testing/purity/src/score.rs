//! The purity score: how pure the tree is, from 0 to 100, as the share of what the rules read that
//! obeys them.
//!
//! - A unit is a file, or one model's baked tapes (a [`Meter::Golden`] leaf's). A file is clean of
//!   a leaf when it holds none of its sites; a model's tapes are as clean as their share of
//!   commands that are no site.
//! - A leaf's score is the clean share of the units it reads: `100 × (1 − dirty / read)` over files.
//! - A component's score is the clean share of the units any of its leaves reads, and the uber
//!   score of the units any leaf reads, each unit as clean as the least clean leaf that reads it: a
//!   file is pure only if it obeys every metered rule that reads it.
//! - A clause nothing meters yet has no score: it is reported as coverage (the clauses metered, of
//!   all clauses), never counted as pure or impure.
//!
//! Every score is a share of units, so no count is ever added to a count of another unit, and a
//! unit is counted once however many sites it holds.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::Measurement;
use crate::leaves::{BLIND, Clause, Component, Leaf, Meter, Scope};
use crate::tree::Place;

/// The score's file, from the repository root: the purity a change claims. `bless` writes it and
/// the tests fail unless it is the measured one, so every change that moves purity carries its
/// score in its diff, and `git log -p` of the file is the score's history.
pub(crate) const SCORE: &str = "crates/testing/purity/score.txt";

/// What a leaf scores over: files, or a golden's models.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Units {
    /// The files its meter read, `dirty` of them holding a site.
    Files { dirty: usize },
    /// Each model's baked tapes, `commands` commands in all, of which the sites are some.
    Tapes { commands: usize },
}

/// One counted leaf: its sites, what it scores over, how many of them, and how much of them is
/// clean (a whole file, or a model's share of commands that are no site).
pub(crate) struct LeafScore {
    pub(crate) sites: usize,
    pub(crate) units: Units,
    pub(crate) read: usize,
    clean: f64,
}

impl LeafScore {
    /// The clean share of what the leaf read, out of 100; `None` when it read nothing.
    pub(crate) fn score(&self) -> Option<f64> {
        (self.read > 0).then(|| 100.0 * self.clean / self.read as f64)
    }

    /// What it read and how much of it holds a site, as the effect block states it.
    pub(crate) fn extent(&self) -> String {
        match self.units {
            Units::Files { dirty } => format!("{dirty} of {} files", self.read),
            Units::Tapes { commands } => format!("{commands} commands of {} models", self.read),
        }
    }
}

/// The tree's score.
pub(crate) struct Score {
    pub(crate) leaves: BTreeMap<Leaf, LeafScore>,
    /// Each component's score; `None` for one with no counted leaf that read anything.
    pub(crate) components: Vec<(Component, Option<f64>)>,
    pub(crate) total: f64,
    /// The clauses some leaf meters, and all the clauses.
    pub(crate) metered: usize,
    pub(crate) clauses: usize,
}

/// One leaf's units, each with its clean share: 1 for a file with no site, 0 for one with any, and
/// a model's share of commands that are no site.
type Clean<'a> = BTreeMap<&'a str, f64>;

/// The clean share of the units any of `chosen` reads, out of 100, a unit counting as clean as
/// the least clean leaf that reads it says; `None` when none reads anything.
fn share<'a>(chosen: impl IntoIterator<Item = &'a Clean<'a>>) -> Option<f64> {
    let mut units: Clean = BTreeMap::new();
    for clean in chosen {
        for (unit, c) in clean {
            let least = units.entry(unit).or_insert(1.0);
            *least = least.min(*c);
        }
    }
    (!units.is_empty()).then(|| 100.0 * units.values().sum::<f64>() / units.len() as f64)
}

/// The score of one measurement.
pub(crate) fn of(m: &Measurement) -> Score {
    let mut cleans: BTreeMap<Leaf, Clean> = BTreeMap::new();
    let mut leaves = BTreeMap::new();
    for leaf in Leaf::ALL {
        let by_key = &m.sites[&leaf];
        let sites = by_key.values().map(Vec::len).sum();
        let (clean, units): (Clean, Units) = match leaf.spec().meter {
            Meter::Blind => continue,
            Meter::Counted(scope, readers) => {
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
                let dirty: BTreeSet<&String> = by_key
                    .keys()
                    .map(|k| &k.file)
                    .filter(|f| read.contains(f))
                    .collect();
                let clean = (read.iter())
                    .map(|f| (f.as_str(), if dirty.contains(f) { 0.0 } else { 1.0 }))
                    .collect();
                (clean, Units::Files { dirty: dirty.len() })
            }
            Meter::Golden(_) => {
                let models = m.goldens.get(&leaf);
                let clean = (models.into_iter().flatten())
                    .filter(|(_, t)| t.commands > 0)
                    .map(|(model, t)| (model.as_str(), 1.0 - t.sites as f64 / t.commands as f64))
                    .collect();
                let commands = models.into_iter().flatten().map(|(_, t)| t.commands).sum();
                (clean, Units::Tapes { commands })
            }
        };
        leaves.insert(
            leaf,
            LeafScore {
                sites,
                units,
                read: clean.len(),
                clean: clean.values().sum(),
            },
        );
        cleans.insert(leaf, clean);
    }
    let union = |pick: &dyn Fn(&Leaf) -> bool| {
        share(cleans.iter().filter(|(l, _)| pick(l)).map(|(_, c)| c))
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
            "{}\t{}\t{} sites in {}\n",
            shown(s.score()),
            leaf.spec().stem,
            s.sites,
            s.extent()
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
