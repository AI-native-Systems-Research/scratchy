//! The purity metric: every rule of the purity skill
//! (`.claude/skills/scratchy-purity-audit/SKILL.md`), plus host allocs and copies, as one tree.
//!
//! - **Leaves** (`Leaf`, `src/leaves.rs`) are meters, one unit each. A leaf's sites are keyed by file and
//!   *owner* (the item holding the site), never by line, and pinned exactly in `debt/<leaf>.txt`.
//! - **The gate** has two halves. The crate's tests fail when a leaf's measured sites differ
//!   from its pin in either direction: a new site is a regression, and a fixed one must lower the
//!   pin so no later change can add it back. They also fail unless `score.txt`, the score the
//!   change claims, is the score of what they measured. `purity report <base>` measures the base with the
//!   same meters and fails on a regression against it, so a pin cannot be raised to make the first
//!   half pass, and a sharper meter moves the base with it.
//! - **The score** (`src/score.rs`) is the share of files that obey the rules, out of 100: per
//!   leaf, of the files its meter reads; per component and overall, of the files any of their
//!   leaves reads, a file counting as pure only with no site of any of them. Clauses nothing meters
//!   yet are reported as coverage beside it.

mod debt;
mod git;
mod kernel;
mod leaves;
mod lex;
mod manifest;
mod neutral;
mod not_sites;
mod plant;
mod ratchet;
mod report;
mod rust;
mod score;
mod tree;
mod vocab;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use leaves::{BLIND, Leaf, Meter, Reader, Scope};
use tree::Place;

/// A fn body this long or longer, token for token another's, is a duplicated routine.
pub(crate) const DUPLICATE_MIN_TOKENS: usize = 64;

/// One site: what it is, where, and the item that holds it.
#[derive(Debug, Clone)]
pub(crate) struct Site {
    pub(crate) leaf: Leaf,
    pub(crate) file: String,
    pub(crate) owner: String,
    pub(crate) line: usize,
    pub(crate) note: String,
    pub(crate) place: Place,
}

/// A fn body, for the duplicate meter.
pub(crate) struct Body {
    pub(crate) file: String,
    pub(crate) owner: String,
    pub(crate) line: usize,
    pub(crate) text: String,
}

/// A site's key: its file and its owner, never its line.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct Key {
    /// The path from the repository root.
    pub(crate) file: String,
    /// The item holding the site.
    pub(crate) owner: String,
}

/// Every leaf's sites, by key.
pub(crate) type Measured = BTreeMap<Leaf, BTreeMap<Key, Vec<Site>>>;

/// The owner of a site outside every item: a file's own comments, a kernel's file-scope code.
pub(crate) const FILE_OWNER: &str = "(file)";

/// The repository root this crate sits in.
pub(crate) fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// The files each reader read, each with its place.
pub(crate) type Read = BTreeMap<Reader, BTreeMap<String, Place>>;

/// One model's baked tapes, as a [`Meter::Golden`] leaf's golden pins them: every command they
/// run, those that are the leaf's sites, and the kernels they run that are no site.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct Tapes {
    pub(crate) commands: usize,
    pub(crate) sites: usize,
    pub(crate) clean: std::collections::BTreeSet<String>,
}

/// Each [`Meter::Golden`] leaf's models, by name.
pub(crate) type Goldens = BTreeMap<Leaf, BTreeMap<String, Tapes>>;

/// One measurement of a tree: every leaf's sites, the files each reader read, and each golden
/// leaf's models.
pub(crate) struct Measurement {
    pub(crate) sites: Measured,
    pub(crate) read: Read,
    pub(crate) goldens: Goldens,
}

/// A golden leaf's models, each with its sites, from the golden's text: one
/// `<model>  <commands> <kernel>:<n> … ~<kernel> …` line per model, each `~` kernel one the tapes
/// run that is no site.
fn golden(leaf: Leaf, path: &str, text: &str, sites: &mut Vec<Site>) -> BTreeMap<String, Tapes> {
    let mut models = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let bad = || {
            panic!(
                "{path}:{}: not `<model>  <commands> <kernel>:<n> … ~<kernel> …`: {line}",
                i + 1
            )
        };
        let Some((model, row)) = line.split_once("  ") else {
            bad()
        };
        let mut words = row.split_whitespace();
        let Some(Ok(commands)) = words.next().map(str::parse::<usize>) else {
            bad()
        };
        let mut n_sites = 0;
        let mut clean = std::collections::BTreeSet::new();
        for word in words {
            if let Some(kernel) = word.strip_prefix('~') {
                clean.insert(kernel.to_string());
                continue;
            }
            let Some((kernel, Ok(n))) = word.split_once(':').map(|(k, n)| (k, n.parse::<usize>()))
            else {
                bad()
            };
            n_sites += n;
            for _ in 0..n {
                sites.push(Site {
                    leaf,
                    file: path.to_string(),
                    owner: format!("{model} {kernel}"),
                    line: i + 1,
                    note: format!("`{kernel}` in {model}'s tapes"),
                    place: Place::Library,
                });
            }
        }
        models.insert(
            model.to_string(),
            Tapes {
                commands,
                sites: n_sites,
                clean,
            },
        );
    }
    models
}

/// Every leaf's sites in the tree at `repo`, and the files each reader read.
pub(crate) fn measure(repo: &Path) -> Measurement {
    let names = rust::Names::of(repo);
    let targets = neutral::targets(repo);
    let mut sites = Vec::new();
    let mut bodies = Vec::new();
    let mut test_mods = Vec::new();
    let mut read: Read = BTreeMap::new();
    let mut reads = |reader: Reader, file: &tree::File| {
        read.entry(reader)
            .or_default()
            .insert(file.rel.clone(), file.place);
    };
    for file in tree::files(repo) {
        let text =
            std::fs::read_to_string(&file.path).unwrap_or_else(|e| panic!("{}: {e}", file.rel));
        match file.kind {
            tree::Kind::Rust => {
                let mut scanned = rust::scan(&file, &text, &names);
                sites.append(&mut scanned.sites);
                bodies.append(&mut scanned.bodies);
                test_mods.append(&mut scanned.test_mods);
                neutral::source(repo, &file, &text, &targets, &mut sites);
                reads(Reader::Rust, &file);
                if ratchet::reads(&file.rel) {
                    reads(Reader::Ratchet, &file);
                }
                if neutral::reads(repo, &file.rel, &targets) {
                    reads(Reader::NeutralSource, &file);
                }
            }
            tree::Kind::Kernel => {
                kernel::scan(&file, &text, &mut sites);
                reads(Reader::Kernel, &file);
            }
            tree::Kind::Manifest => {
                manifest::scan(&file, &text, &mut sites);
                reads(Reader::Manifest, &file);
            }
            tree::Kind::Overrides => {
                manifest::overrides(&file, &text, &mut sites);
                reads(Reader::Overrides, &file);
            }
        }
    }
    let workspace = read.entry(Reader::Workspace).or_default();
    for manifest in neutral::manifests(repo, &targets, &mut sites) {
        workspace.insert(manifest, Place::Library);
    }
    // A file a `#[cfg(test)] mod name;` declares is test code, and so is every file under it.
    let in_test_mod = |file: &str| {
        test_mods
            .iter()
            .any(|m| file == m || (m.ends_with('/') && file.starts_with(m.as_str())))
    };
    for s in &mut sites {
        if in_test_mod(&s.file) {
            s.place = Place::Test;
        }
    }
    for (file, place) in read.values_mut().flatten() {
        if in_test_mod(file) {
            *place = Place::Test;
        }
    }
    bodies.retain(|b| !in_test_mod(&b.file));
    let mut goldens = Goldens::new();
    for leaf in Leaf::ALL {
        if let Meter::Golden(path) = leaf.spec().meter {
            let text = std::fs::read_to_string(repo.join(path)).unwrap_or_default();
            goldens.insert(leaf, golden(leaf, path, &text, &mut sites));
        }
    }
    duplicates(bodies, &mut sites);
    for blind in BLIND {
        sites.push(Site {
            leaf: Leaf::Blind(blind.clause.component),
            file: "SKILL.md".to_string(),
            owner: blind.clause.to_string(),
            line: 0,
            note: blind.why.to_string(),
            place: Place::Library,
        });
    }
    let mut measured: Measured = Leaf::ALL.iter().map(|l| (*l, BTreeMap::new())).collect();
    for s in sites {
        let counted = match s.leaf.spec().meter {
            Meter::Counted(Scope::Library, _) => s.place == Place::Library,
            Meter::Counted(Scope::All, _) | Meter::Golden(_) | Meter::Blind => true,
        };
        if counted {
            let by_key = measured.entry(s.leaf).or_default();
            by_key
                .entry(Key {
                    file: s.file.clone(),
                    owner: s.owner.clone(),
                })
                .or_default()
                .push(s);
        }
    }
    Measurement {
        sites: measured,
        read,
        goldens,
    }
}

/// Every body that is token for token another's, each a site naming one other copy.
fn duplicates(bodies: Vec<Body>, sites: &mut Vec<Site>) {
    let mut groups: BTreeMap<&str, Vec<&Body>> = BTreeMap::new();
    for b in &bodies {
        groups.entry(b.text.as_str()).or_default().push(b);
    }
    for group in groups.values().filter(|g| g.len() > 1) {
        for (k, b) in group.iter().enumerate() {
            let other = group[if k == 0 { 1 } else { 0 }];
            sites.push(Site {
                leaf: Leaf::P10DuplicateFns,
                file: b.file.clone(),
                owner: b.owner.clone(),
                line: b.line,
                note: format!("the same body as `{}` in {}", other.owner, other.file),
                place: Place::Library,
            });
        }
    }
}

/// Every leaf whose measured sites differ from its pin, each described with the sites that differ.
pub(crate) fn check(repo: &Path) -> Vec<String> {
    let measurement = measure(repo);
    let mut failures = Vec::new();
    for (leaf, by_key) in measurement.sites.iter().filter(|(l, _)| l.pinned_here()) {
        let found = debt::counts(by_key);
        let Some(pinned) = debt::read(repo, *leaf) else {
            failures.push(format!("{}: no pin file", leaf.file_name()));
            continue;
        };
        if found == pinned {
            continue;
        }
        let mut msg = format!(
            "{} ({}): {} found, {} pinned.",
            leaf.file_name(),
            leaf.spec().site,
            debt::total(&found),
            debt::total(&pinned)
        );
        for (key, sites) in by_key {
            let pin = pinned.get(key).copied().unwrap_or(0);
            if sites.len() > pin {
                msg.push_str(&format!(
                    "\n  NEW at `{}` in {} ({} found, {pin} pinned): a change may not add one",
                    key.owner,
                    key.file,
                    sites.len()
                ));
                for s in sites {
                    msg.push_str(&format!("\n    {}:{} {}", s.file, s.line, s.note));
                }
            }
        }
        for (key, pin) in &pinned {
            let n = found.get(key).copied().unwrap_or(0);
            if n < *pin {
                msg.push_str(&format!(
                    "\n  FIXED at `{}` in {} ({n} found, {pin} pinned): lower the pin \
                     (`cargo run -p scratchy-purity -- bless`) so no later change can add it back",
                    key.owner, key.file
                ));
            }
        }
        failures.push(msg);
    }
    // The score the change claims is the score of what was measured.
    let scored = score::render(&score::of(&measurement));
    let path = repo.join(score::SCORE);
    let claimed = std::fs::read_to_string(&path).unwrap_or_default();
    if claimed != scored {
        failures.push(format!(
            "{}: claims\n{claimed}\nmeasured\n{scored}\nwrite it with `cargo run -p scratchy-purity -- bless`",
            score::SCORE
        ));
    }
    failures
}

/// The command line: `check`, `bless`, `report <base-rev> [--body <file>]`, `effect <base-rev>` or `count <not-site>`. Returns the process's exit
/// code.
pub fn cli(args: &[String]) -> std::process::ExitCode {
    let repo = repo();
    match args {
        [cmd] if cmd == "check" => {
            let failures = check(&repo);
            if failures.is_empty() {
                println!("every leaf holds its pin");
                return std::process::ExitCode::SUCCESS;
            }
            eprintln!("{}", failures.join("\n\n"));
            std::process::ExitCode::FAILURE
        }
        [cmd] if cmd == "bless" => {
            let measurement = measure(&repo);
            debt::write_all(&repo, &measurement.sites);
            score::write(&repo, &measurement);
            println!(
                "pinned {} leaves under {}, scored them in {}",
                measurement.sites.len(),
                debt::DIR,
                score::SCORE
            );
            std::process::ExitCode::SUCCESS
        }
        [cmd, base] if cmd == "report" => report::run(&repo, base, None),
        [cmd, base] if cmd == "effect" => report::print_effect(&repo, base),
        [cmd, not_site] if cmd == "count" => {
            println!("{}", not_sites::NotSite::at(Path::new(not_site)).counted());
            std::process::ExitCode::SUCCESS
        }
        [cmd, base, flag, body] if cmd == "report" && flag == "--body" => {
            report::run(&repo, base, Some(Path::new(body)))
        }
        _ => {
            eprintln!(
                "usage: cargo run -p scratchy-purity -- check | bless | report <base-rev> [--body <file>] | effect <base-rev> | count <not-site>\n\
                 check   fail when a leaf's measured sites differ from its pin, or the score from\n\
                         score.txt\n\
                 bless   pin every leaf at the tree's measured sites, and write the score\n\
                 report  compare the pins with <base-rev>, print both trees' scores, fail on a\n\
                         regression; with --body, also fail unless <file> (a pull request's\n\
                         description) states the measured effect on the score\n\
                 effect  print, alone, the markdown block a pull request's description holds\n\
                         verbatim: the change's measured effect on the score against <base-rev>\n\
                 count   how many of its leaf's sites this tree's meter finds in a not-site file\n\
                         (the report asks the base's own build)"
            );
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod gate;
