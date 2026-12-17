//! The lockdown: every leaf at exactly its pin, every skill clause metered or listed blind, and the
//! epoch anchoring every leaf under the current definition.

use std::collections::BTreeSet;

use crate::debt;
use crate::leaves::{BLIND, Clause, Component, Leaf, SKILL, clause_tags};
use crate::{check, repo, score};

#[test]
fn every_leaf_holds_its_pin_and_the_score_is_the_measured_one() {
    let failures = check(&repo());
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn every_pin_file_is_a_leaf_s() {
    let dir = repo().join(debt::DIR);
    let known: BTreeSet<String> = Leaf::ALL.iter().map(|l| l.file_name()).collect();
    let stray: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| !known.contains(name))
        .collect();
    assert!(
        stray.is_empty(),
        "pin files no leaf owns, under {}: {stray:?}",
        debt::DIR
    );
}

#[test]
fn every_skill_clause_is_metered_or_listed_blind() {
    let path = repo().join(SKILL);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tags: BTreeSet<Clause> = clause_tags(&text).into_iter().collect();
    // The skill's rules; Allocs and Copies are the metric's own.
    let in_skill = |c: &Clause| !matches!(c.component, Component::Allocs | Component::Copies);
    let metered: BTreeSet<Clause> = Leaf::ALL.iter().flat_map(|l| l.spec().clauses()).collect();
    let blind: BTreeSet<Clause> = BLIND.iter().map(|b| b.clause).collect();
    let both: Vec<String> = metered
        .intersection(&blind)
        .map(Clause::to_string)
        .collect();
    assert!(
        both.is_empty(),
        "clauses both metered and listed blind: {both:?}"
    );
    let known: BTreeSet<Clause> = metered.union(&blind).copied().filter(in_skill).collect();
    let unmetered: Vec<String> = tags.difference(&known).map(Clause::to_string).collect();
    let untagged: Vec<String> = known.difference(&tags).map(Clause::to_string).collect();
    assert!(
        unmetered.is_empty() && untagged.is_empty(),
        "skill clauses with neither a leaf nor a BLIND entry: {unmetered:?}; leaf or BLIND clauses the skill does not tag: {untagged:?}"
    );
}

#[test]
fn the_epoch_anchors_every_leaf_under_the_current_definition() {
    let epoch = score::current_epoch(&repo());
    let missing: Vec<String> = Leaf::ALL
        .iter()
        .filter(|l| !epoch.anchors.contains_key(l))
        .map(|l| l.file_name())
        .collect();
    assert!(
        missing.is_empty(),
        "{}: no anchor for {missing:?}",
        score::EPOCH
    );
}
