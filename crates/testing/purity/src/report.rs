//! `purity report <base-rev>`: this tree's pins against the base, the score of both, and the
//! regressions, as markdown for a CI job summary. A regression fails it.
//!
//! The base is where this tree's history forks from `<base-rev>` ([`git::fork`]), so a change is
//! judged by what it does, and what its description states stays true while `<base-rev>` merges
//! others. What a merge does to the change's sites is Rust CI's: it runs `check` on the merged
//! tree, which fails on any leaf whose sites differ from its pin.
//!
//! A metered leaf compares under this tree's definition: the base's tree is measured again by
//! these meters, so a change to a meter moves the base with it. A regression is
//!
//! - a score that fell: the purity score, a component's or a leaf's. A file the change deleted
//!   counts as clean for this: deleting code breaks no rule;
//! - a leaf whose total rose;
//! - a site at a key the base did not have (or had fewer of) that no emptied key accounts for: one
//!   in the same file (an owner renamed) or one with the same owner in another file (an item
//!   moved), never the file-level owner every file has. A move or a rename empties the key it
//!   leaves; a swap (one site fixed, another added elsewhere) does not, unless it fixes every site
//!   of an owner and adds as many in the same file or under the same owner, which counts cannot
//!   tell from a rename.
//!
//! The definition itself compares against the base's pins:
//!
//! - a leaf the base pinned that is gone is a meter removed;
//! - a clause blind here that the base metered is a meter dropped. Only a clause new to the skill
//!   may enter blind.
//!
//! - a meter that sees less of the base than the base's own pins, unless the change adds a
//!   not-site for its leaf ([`crate::not_sites`]): a fixed false positive and a narrowed meter
//!   look alike in counts, and only the fixed one has a shape to show.
//!
//! With `--body <file>` (a pull request's description), the change states its effect on the
//! metric: a change that moves a leaf has to hold the [`effect`] block, verbatim, of what was
//! measured. A description that lacks it, or states any block other than the measured one, fails,
//! and the report prints the block to paste in. A change that moves no leaf may state nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

use crate::debt::{self, Pins};
use crate::leaves::{Clause, Leaf, Meter, SKILL, clause_tags};
use crate::{FILE_OWNER, Key, Measurement, git, measure, not_sites, score};

/// The base measured with this tree's meters, against this tree's pins.
struct Compared {
    regressions: Vec<String>,
    changes: Vec<String>,
    unseen: Vec<String>,
    base_score: score::Score,
    head_score: score::Score,
}

fn compared(repo: &Path, base: &str) -> Compared {
    let unpinned = git::ls(repo, base, debt::DIR).is_empty();
    let checkout = git::Checkout::of(repo, base);
    let base_measurement = measure(&checkout.dir);
    let measured = &base_measurement.sites;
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
    let head_measurement = measure(repo);
    for (leaf, by_key) in measured {
        let head = match leaf.spec().meter {
            Meter::Golden(_) => debt::counts(&head_measurement.sites[leaf]),
            Meter::Counted(..) | Meter::Blind => debt::read(repo, *leaf)
                .unwrap_or_else(|| panic!("{}: no pin file; run `purity bless`", leaf.file_name())),
        };
        let path = format!("{}/{}", debt::DIR, leaf.file_name());
        let pinned_at_base = (!unpinned).then(|| {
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
            // A golden the base has no line of is a meter new here: the base's tapes were never
            // counted, and the target's test holds the golden to every model in its scope.
            (Meter::Golden(path), _) if base_measurement.goldens[leaf].is_empty() => {
                changes.push(format!("- `{path}`: metered from here on"));
            }
            (Meter::Golden(path), _) => {
                compare(*leaf, &before, &head, &mut regressions, &mut changes);
                narrowed(
                    path,
                    *leaf,
                    &base_measurement.goldens[leaf],
                    &head_measurement.goldens[leaf],
                    by_key,
                    &mut regressions,
                );
            }
            (Meter::Counted(..), pinned) => {
                compare(*leaf, &before, &head, &mut regressions, &mut changes);
                if let Some(pinned) = pinned {
                    lost(
                        &Base {
                            repo,
                            rev: base,
                            tree: &checkout.dir,
                        },
                        *leaf,
                        pinned,
                        &before,
                        &mut regressions,
                        &mut unseen,
                    );
                }
            }
        }
    }
    if !unpinned {
        removed(repo, base, &mut regressions);
    }
    let base_score = score::of(&base_measurement);
    let head_score = score::of(&head_measurement);
    fell(
        &base_score,
        &score::of(&with_deleted(&base_measurement, &head_measurement)),
        &mut regressions,
    );
    Compared {
        regressions,
        changes,
        unseen,
        base_score,
        head_score,
    }
}

/// `purity effect <base-rev>`: the change's effect block, alone, for its description.
pub(crate) fn print_effect(repo: &Path, base: &str) -> ExitCode {
    let c = compared(repo, &git::fork(repo, base));
    print!("{}", effect(&c.base_score, &c.head_score));
    ExitCode::SUCCESS
}

pub(crate) fn run(repo: &Path, base: &str, body: Option<&Path>) -> ExitCode {
    let fork = git::fork(repo, base);
    let Compared {
        regressions,
        changes,
        unseen,
        base_score,
        head_score,
    } = compared(repo, &fork);
    let mut out = format!(
        "### Purity: {:.2} ({:+.2} against `{}`, where it forks from `{base}`), {} of {} clauses metered\n\n",
        head_score.total,
        head_score.total - base_score.total,
        &fork[..fork.len().min(10)],
        head_score.metered,
        head_score.clauses
    );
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
            "**Meters that see less of the base, each with the not-sites that show the false \
             positive it fixed.**\n",
        );
        for u in &unseen {
            out.push_str(&format!("{u}\n"));
        }
        out.push('\n');
    }
    out.push_str(
        "The blind clauses, with why nothing meters each yet: `crates/testing/purity/src/leaves.rs`, \
         `BLIND`.\n\n| component | base | head |\n|---|---:|---:|\n",
    );
    for ((c, b), (_, h)) in base_score.components.iter().zip(&head_score.components) {
        out.push_str(&format!(
            "| {} | {} | {} |\n",
            c.name(),
            score::shown(*b),
            score::shown(*h)
        ));
    }
    if !changes.is_empty() {
        out.push_str("\n<details><summary>Leaves that moved</summary>\n\n");
        for c in &changes {
            out.push_str(&format!("{c}\n"));
        }
        out.push_str("\n</details>\n");
    }
    let effect = effect(&base_score, &head_score);
    let moved = score::render(&base_score) != score::render(&head_score);
    let stated = body.map(|path| {
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let text = normalized(&text);
        match (
            text.contains(&normalized(&effect)),
            text.lines().any(|l| l.starts_with(EFFECT)),
            moved,
        ) {
            (true, _, _) => Statement::Stated,
            (false, false, false) => Statement::Silent,
            (false, false, true) => Statement::Missing,
            (false, true, _) => Statement::Wrong,
        }
    });
    let paste = format!("```markdown\n{effect}```\n");
    match stated {
        Some(Statement::Stated) => {
            out.push_str("\nThe description states this change's effect on the metric.\n")
        }
        Some(Statement::Silent) => out.push_str(
            "\nThis change moves no leaf, and its description states no effect on the metric.\n",
        ),
        Some(Statement::Missing) => out.push_str(&format!(
            "\n**This change moves the metric, and its description does not say so.** A pull \
             request that moves a leaf states the block below in its description, verbatim; paste \
             it in, or the output of `cargo run -p scratchy-purity -- effect <base>` (an edit \
             re-runs this check):\n\n{paste}"
        )),
        Some(Statement::Wrong) => out.push_str(&format!(
            "\n**The description states an effect on the metric other than the measured one.** \
             Replace its block with this one (an edit re-runs this check):\n\n{paste}"
        )),
        None => out.push_str(&format!("\n{effect}")),
    }
    println!("{out}");
    let described = !matches!(stated, Some(Statement::Missing | Statement::Wrong));
    if regressions.is_empty() && described {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// What a description says about the change's effect on the metric.
enum Statement {
    /// The measured block, verbatim.
    Stated,
    /// No block, from a change that moves no leaf: its silence is the claim of no effect.
    Silent,
    /// No block, from a change that moves a leaf.
    Missing,
    /// A block that is not the measured one.
    Wrong,
}

/// How the effect block opens, which is how a description's block is found, and how it closes.
const EFFECT: &str = "<!-- purity effect";
const EFFECT_END: &str = "<!-- /purity effect -->";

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
    // Only a key the change emptied can account for a new site: a move or a rename takes every
    // site of its owner with it. A partial fall beside a new site elsewhere is a swap.
    let mut falls: Vec<(&Key, usize)> = falls(base, head)
        .into_iter()
        .filter(|(k, _)| !head.contains_key(*k))
        .collect();
    for (key, n) in head {
        let mut rise = n.saturating_sub(base.get(key).copied().unwrap_or(0));
        for (other, room) in falls.iter_mut() {
            if rise == 0 {
                break;
            }
            if other.file == key.file || (other.owner == key.owner && key.owner != FILE_OWNER) {
                let taken = rise.min(*room);
                rise -= taken;
                *room -= taken;
            }
        }
        if rise > 0 && h <= b {
            regressions.push(format!(
                "- `{name}`: {rise} new at `{}` in {} that no emptied key at the same file or owner accounts for ({})",
                key.owner,
                key.file,
                leaf.spec().site
            ));
        }
    }
}

/// The head's measurement, with every file the change deleted read as it was at the base and
/// holding no site: deleting code breaks no rule, so a fall that only the deletion explains (a
/// clean file gone from a share) is no regression, while any other fall still is.
fn with_deleted(base: &Measurement, head: &Measurement) -> Measurement {
    let here: BTreeSet<&String> = head.read.values().flat_map(BTreeMap::keys).collect();
    let mut read = head.read.clone();
    for (reader, files) in &base.read {
        for (file, place) in files.iter().filter(|(f, _)| !here.contains(f)) {
            read.entry(*reader)
                .or_default()
                .insert(file.clone(), *place);
        }
    }
    let mut goldens = head.goldens.clone();
    for (leaf, models) in &base.goldens {
        let here = goldens.entry(*leaf).or_default();
        for (model, tapes) in models {
            here.entry(model.clone()).or_insert(crate::Tapes {
                commands: tapes.commands,
                ..crate::Tapes::default()
            });
        }
    }
    Measurement {
        sites: head.sites.clone(),
        read,
        goldens,
    }
}

/// Each model whose golden sites a narrowed meter lost: a kernel the base counted that the tapes
/// still run, now as no site (a reclassified kernel, whatever else the change fused away), or
/// sites that fell by more than the commands did (a fused-away move takes its command with it).
fn narrowed(
    path: &str,
    leaf: Leaf,
    base: &BTreeMap<String, crate::Tapes>,
    head: &BTreeMap<String, crate::Tapes>,
    base_sites: &BTreeMap<Key, Vec<crate::Site>>,
    regressions: &mut Vec<String>,
) {
    for (model, b) in base {
        let Some(h) = head.get(model) else {
            continue;
        };
        let prefix = format!("{model} ");
        for key in base_sites.keys() {
            let Some(kernel) = key.owner.strip_prefix(&prefix) else {
                continue;
            };
            if h.clean.contains(kernel) {
                regressions.push(format!(
                    "- `{path}`: {model} runs `{kernel}`, a site of `{}` at the base, as no site \
                     here: the meter narrowed",
                    leaf.file_name()
                ));
            }
        }
        let (fell, shed) = (
            b.sites.saturating_sub(h.sites),
            b.commands.saturating_sub(h.commands),
        );
        if fell > shed {
            regressions.push(format!(
                "- `{path}`: {model}'s sites fell by {fell} but its commands by {shed}: a site \
                 the tapes still run is no longer counted (the meter narrowed)"
            ));
        }
    }
}

/// Every score that fell from the base to here, at any level: the purity score, a component's, a
/// leaf's, with the files the change deleted read as clean ([`with_deleted`]). Each is a
/// regression: a change may not lower purity anywhere.
fn fell(base: &score::Score, head: &score::Score, regressions: &mut Vec<String>) {
    if head.total < base.total {
        regressions.push(format!(
            "- the purity score fell: {:.6} → {:.6}",
            base.total, head.total
        ));
    }
    for ((c, b), (_, h)) in base.components.iter().zip(&head.components) {
        if let (Some(b), Some(h)) = (b, h)
            && h < b
        {
            regressions.push(format!("- {} fell: {b:.6} → {h:.6}", c.name()));
        }
    }
    for (leaf, b) in &base.leaves {
        if let (Some(b), Some(h)) = (b.score(), head.leaves[leaf].score())
            && h < b
        {
            regressions.push(format!(
                "- `{}` fell: {b:.6} → {h:.6} ({})",
                leaf.spec().stem,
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

/// The base a change is compared with: the repository, the base's revision, and its tree checked
/// out.
struct Base<'a> {
    repo: &'a Path,
    rev: &'a str,
    tree: &'a Path,
}

/// A counted leaf whose meter sees less of the base than the base's own pins: a regression,
/// unless the change adds a not-site for the leaf ([`not_sites`]) that proves it: the base's own
/// meter (built from the base's tree) counts it, and this tree's does not.
fn lost(
    base: &Base,
    leaf: Leaf,
    pinned: &Pins,
    now: &Pins,
    regressions: &mut Vec<String>,
    unseen: &mut Vec<String>,
) {
    let gone = falls(pinned, now);
    let Some((first, _)) = gone.first() else {
        return;
    };
    let total: usize = gone.iter().map(|(_, d)| d).sum();
    let drop = format!(
        "- `{}`: sees {total} fewer of the base's sites, at {} keys, `{}` in {} first",
        leaf.file_name(),
        gone.len(),
        first.owner,
        first.file
    );
    let (proofs, vacuous): (Vec<_>, Vec<_>) = not_sites::added(base.repo, base.rev, leaf)
        .into_iter()
        .partition(|n| not_sites::counted_at_base(base.tree, n) > 0 && n.counted() == 0);
    let named = |ns: &[not_sites::NotSite]| {
        ns.iter()
            .map(|n| format!("`{}/{}/{}`", not_sites::DIR, leaf.spec().stem, n.name))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if proofs.is_empty() {
        let vacuous = if vacuous.is_empty() {
            String::new()
        } else {
            format!(
                " ({} added, but the base's meter does not count it either)",
                named(&vacuous)
            )
        };
        regressions.push(format!(
            "{drop}: a meter narrowed, unless a false positive was fixed, which adds the shape it \
             no longer counts, and the base's meter does, as a not-site under `{}/{}/`{vacuous}",
            not_sites::DIR,
            leaf.spec().stem
        ));
    } else {
        unseen.push(format!(
            "{drop}; proved by the not-sites {}",
            named(&proofs)
        ));
    }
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

/// The change's effect on the score, as its description states it: the uber score at the fork
/// point and here, each component whose score moved, and each leaf whose sites moved. A merge to
/// the base moves no number in it; a rebase moves the fork point, and `purity.yml` then fails until
/// the description states the block again, which the failure prints.
fn effect(base: &score::Score, head: &score::Score) -> String {
    let mut out = format!(
        "{EFFECT} — `cargo run -p scratchy-purity -- effect <base>`, verbatim; CI checks it -->\n\
         **Purity:** {:.2} → {:.2} ({:+.2}), {} of {} clauses metered\n",
        base.total,
        head.total,
        head.total - base.total,
        head.metered,
        head.clauses
    );
    for ((c, b), (_, h)) in base.components.iter().zip(&head.components) {
        let (b, h) = (score::shown(*b), score::shown(*h));
        if b != h {
            out.push_str(&format!("- {}: {b} → {h}\n", c.name()));
        }
    }
    let mut moved = false;
    for (leaf, b) in &base.leaves {
        let h = &head.leaves[leaf];
        let (bs, hs) = (score::shown(b.score()), score::shown(h.score()));
        if b.sites != h.sites {
            moved = true;
            out.push_str(&format!(
                "- `{}`: {bs} → {hs} ({} → {} sites; {} → {})\n",
                leaf.spec().stem,
                b.sites,
                h.sites,
                b.extent(),
                h.extent()
            ));
        }
    }
    if !moved {
        out.push_str("- no leaf's sites moved\n");
    }
    out.push_str(EFFECT_END);
    out.push('\n');
    out
}

/// Text as compared for the effect: `\n` line ends, no trailing spaces.
fn normalized(text: &str) -> String {
    text.lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
}
