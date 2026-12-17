//! `purity report <base-rev>`: this tree's pins against the base, the uber metric at both, and the
//! regressions, as markdown for a CI job summary. A regression fails it.
//!
//! A metered leaf compares under this tree's definition: the base's tree is measured again by
//! these meters, so a change to a meter moves the base with it. A regression is
//!
//! - a leaf whose total rose;
//! - a site at a key the base did not have (or had fewer of) that no fall at the same file or the
//!   same owner accounts for. A move or a rename keeps one of the two; a swap (one site fixed,
//!   another added elsewhere) keeps neither.
//!
//! The definition itself compares against the base's pins:
//!
//! - a leaf the base pinned that is gone is a meter removed;
//! - a clause blind here that the base metered is a meter dropped. Only a clause new to the skill
//!   may enter blind.
//!
//! A meter that sees less of the base than the base's own pins is listed, not failed: a fixed false
//! positive and a blinded meter look alike in counts, and the leaf's fixture tells them apart.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

use crate::debt::{self, Pins};
use crate::leaves::{BLIND, Clause, Leaf, Meter, SKILL, clause_tags};
use crate::{Key, git, measure, score};

pub(crate) fn run(repo: &Path, base: &str) -> ExitCode {
    let epoch = score::current_epoch(repo);
    let entering = git::show(repo, base, score::EPOCH).is_none();
    let measured = measure(&git::Checkout::of(repo, base).dir);
    let skill_path = repo.join(SKILL);
    let skill = std::fs::read_to_string(&skill_path)
        .unwrap_or_else(|e| panic!("{}: {e}", skill_path.display()));
    let tags = Tags {
        base: git::show(repo, base, SKILL)
            .map(|t| clause_tags(&t).iter().map(Clause::to_string).collect())
            .unwrap_or_default(),
        head: clause_tags(&skill).iter().map(Clause::to_string).collect(),
    };
    let mut head_totals = BTreeMap::new();
    let mut base_totals = BTreeMap::new();
    let mut regressions = Vec::new();
    let mut changes = Vec::new();
    let mut unseen = Vec::new();
    for (leaf, by_key) in &measured {
        let head = debt::read(repo, *leaf)
            .unwrap_or_else(|| panic!("{}: no pin file; run `purity bless`", leaf.file_name()));
        let path = format!("{}/{}", debt::DIR, leaf.file_name());
        let pinned_at_base = (!entering).then(|| {
            git::show(repo, base, &path)
                .map(|t| debt::parse(&t, &format!("{base}:{path}")))
                .unwrap_or_default()
        });
        let before = match (leaf.spec().meter, &pinned_at_base) {
            (Meter::Blind, Some(pinned)) => pinned.clone(),
            _ => debt::counts(by_key),
        };
        head_totals.insert(*leaf, debt::total(&head));
        base_totals.insert(*leaf, debt::total(&before));
        match (leaf.spec().meter, &pinned_at_base) {
            (Meter::Blind, _) => {
                blind(*leaf, &before, &head, &tags, &mut regressions, &mut changes)
            }
            (Meter::Counted(_), pinned) => {
                compare(*leaf, &before, &head, &mut regressions, &mut changes);
                if let Some(pinned) = pinned {
                    lost(*leaf, pinned, &before, &mut unseen);
                }
            }
        }
    }
    if !entering {
        removed(repo, base, &mut regressions);
    }
    let uber_base = score::uber(&base_totals, &epoch.anchors);
    let uber_head = score::uber(&head_totals, &epoch.anchors);
    let mut out = format!(
        "### Purity metric: {:.1} ({:+.1} against `{base}`)\n\n",
        uber_head.total,
        uber_head.total - uber_base.total
    );
    if entering {
        out.push_str(&format!(
            "`{base}` has no metric: it enters here, and its gate starts at the next change. \
             What would have failed it is listed below, and does not fail this one.\n\n"
        ));
    }
    if regressions.is_empty() {
        out.push_str("**0 regressions.**\n\n");
    } else {
        out.push_str(&format!("**{} regressions:**\n", regressions.len()));
        for r in &regressions {
            out.push_str(&format!("{r}\n"));
        }
        out.push('\n');
    }
    if !unseen.is_empty() {
        out.push_str(
            "**Meters that see less of the base.** A meter changed: each drop is a false positive \
             fixed or a meter blinded, and the leaf's fixture (`crates/testing/purity/src/fixtures.rs`) \
             says which.\n",
        );
        for u in &unseen {
            out.push_str(&format!("{u}\n"));
        }
        out.push('\n');
    }
    let metered: BTreeSet<Clause> = Leaf::ALL.iter().flat_map(|l| l.spec().clauses()).collect();
    out.push_str(&format!(
        "Clauses metered: {} · listed blind: {} (`crates/testing/purity/src/leaves.rs`, `BLIND`). \
         Anchored at `{}`.\n\n",
        metered.len(),
        BLIND.len(),
        &epoch.commit[..epoch.commit.len().min(10)]
    ));
    out.push_str("| component | base | head |\n|---|---:|---:|\n");
    for ((c, b), (_, h)) in uber_base.components.iter().zip(&uber_head.components) {
        out.push_str(&format!("| {} | {b:.1} | {h:.1} |\n", c.name()));
    }
    if !changes.is_empty() {
        out.push_str("\n<details><summary>Leaves that moved</summary>\n\n");
        for c in &changes {
            out.push_str(&format!("{c}\n"));
        }
        out.push_str("\n</details>\n");
    }
    println!("{out}");
    if regressions.is_empty() || entering {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// One metered leaf's regressions and its change, base against head.
fn compare(
    leaf: Leaf,
    base: &Pins,
    head: &Pins,
    regressions: &mut Vec<String>,
    changes: &mut Vec<String>,
) {
    let (b, h) = (debt::total(base), debt::total(head));
    let name = leaf.file_name();
    if h > b {
        regressions.push(format!("- `{name}` rose: {b} → {h} ({})", leaf.spec().site));
    }
    if h != b {
        changes.push(format!("- `{name}`: {b} → {h}"));
    }
    let mut falls = falls(base, head);
    for (key, n) in head {
        let mut rise = n.saturating_sub(base.get(key).copied().unwrap_or(0));
        for (other, room) in falls.iter_mut() {
            if rise == 0 {
                break;
            }
            if other.file == key.file || other.owner == key.owner {
                let taken = rise.min(*room);
                rise -= taken;
                *room -= taken;
            }
        }
        if rise > 0 && h <= b {
            regressions.push(format!(
                "- `{name}`: {rise} new at `{}` in {} that no fall at the same file or owner accounts for ({})",
                key.owner,
                key.file,
                leaf.spec().site
            ));
        }
    }
}

/// Every key `from` has more sites at than `to`, with how many more.
fn falls<'a>(from: &'a Pins, to: &Pins) -> Vec<(&'a Key, usize)> {
    from.iter()
        .filter_map(|(k, n)| {
            n.checked_sub(to.get(k).copied().unwrap_or(0))
                .filter(|d| *d > 0)
                .map(|d| (k, d))
        })
        .collect()
}

/// The base's sites one leaf's meter no longer sees: the base's pins, taken under its own
/// definition, against the base's tree measured by this one.
fn lost(leaf: Leaf, pinned: &Pins, now: &Pins, unseen: &mut Vec<String>) {
    let gone = falls(pinned, now);
    let Some((first, _)) = gone.first() else {
        return;
    };
    let total: usize = gone.iter().map(|(_, d)| d).sum();
    unseen.push(format!(
        "- `{}`: {total} at {} keys, `{}` in {} first",
        leaf.file_name(),
        gone.len(),
        first.owner,
        first.file
    ));
}

/// The skill's clause tags at the base and here, as the pins write them.
struct Tags {
    base: BTreeSet<String>,
    head: BTreeSet<String>,
}

/// One blind-spot leaf's regressions and its change: a clause blind here that the base had and did
/// not list blind.
fn blind(
    leaf: Leaf,
    base: &Pins,
    head: &Pins,
    tags: &Tags,
    regressions: &mut Vec<String>,
    changes: &mut Vec<String>,
) {
    let name = leaf.file_name();
    let (b, h) = (debt::total(base), debt::total(head));
    if h != b {
        changes.push(format!("- `{name}`: {b} → {h}"));
    }
    for key in head.keys().filter(|k| !base.contains_key(*k)) {
        let clause = &key.owner;
        let new_law = tags.head.contains(clause) && !tags.base.contains(clause);
        if !new_law {
            regressions.push(format!(
                "- `{name}`: `{clause}` is listed blind here and was not at the base: a meter was \
                 dropped (only a clause new to the skill may enter blind)"
            ));
        }
    }
}

/// A leaf the base pinned that no leaf here owns: a removed meter. A leaf keeps its pin file's
/// name for good.
fn removed(repo: &Path, base: &str, regressions: &mut Vec<String>) {
    let here: BTreeSet<String> = Leaf::ALL.iter().map(|l| l.file_name()).collect();
    for name in git::ls(repo, base, debt::DIR) {
        if !here.contains(&name) {
            regressions.push(format!(
                "- `{name}`: pinned at the base and owned by no leaf here: a meter was removed"
            ));
        }
    }
}
