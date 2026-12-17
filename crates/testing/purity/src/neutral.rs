//! The target-neutrality meter (P8): target material outside the target homes.
//!
//! A backend is selected by which target crate the binary links, and dispatch goes through neutral
//! trait and registry seams, never through target `cfg` gates in neutral code or inside the target
//! crates (which are unconditionally their target). The same holds for the manifests: no neutral
//! crate has a feature named for a target or depends on one, and a crate named for a target lives
//! under `backends/<target>/`.
//!
//! The scans walk whole zones, so they keep working as files move: renaming a file or moving code
//! between crates cannot make a site invisible.

use std::path::Path;

use crate::Site;
use crate::leaves::Leaf;
use crate::tree::{File, Place};
use crate::vocab::vocab;

/// Where the targets live, from the repository root: the backends, each a workspace of its own.
const TARGET_HOME: &str = "backends";

vocab! {
    /// The neutral zones, from the repository root, whose source may neither gate on a target's
    /// `cfg` nor name a [`RemovedName`].
    enum Zone {
        Compiler => "crates/compiler",
        Serving => "crates/serving",
        Models => "crates/models",
        Core => "crates/core",
        Cli => "crates/cli",
        Layers => "crates/layers",
        Tensors => "crates/tensors",
    }
}

vocab! {
    /// The removed CUDA backend's crates and concepts (CUDA graphs), so they do not creep back in.
    enum RemovedName {
        TargetCrate => "scratchy_target_cuda",
        ServingCrate => "scratchy_serving_cuda",
        CudaGraph => "CudaGraph",
    }
}

/// The targets' names: each directory under [`TARGET_HOME`], read off the tree so a new target is
/// metered without a word here. A home that is gone fails here, rather than its targets silently
/// leaving the meter.
pub(crate) fn targets(repo: &Path) -> Vec<String> {
    let dir = repo.join(TARGET_HOME);
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .collect();
    names.sort();
    names
}

/// Every target `cfg` gate and every removed target name used as an identifier in one Rust file of a neutral zone, its tests
/// included. A target's own crate (a directory named for the target, with a `Cargo.toml`) is left
/// alone: one outside its home is the manifest meter's site.
pub(crate) fn source(
    repo: &Path,
    file: &File,
    text: &str,
    targets: &[String],
    sites: &mut Vec<Site>,
) {
    if !reads(repo, &file.rel, targets) {
        return;
    }
    let mut site = |owner: String, line: usize, note: &str| {
        sites.push(Site {
            leaf: Leaf::P8TargetMaterial,
            file: file.rel.clone(),
            owner,
            line,
            note: note.to_string(),
            place: file.place,
        });
    };
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if gates_on_target(line, targets) {
            site(format!("cfg {line}"), n + 1, line);
        }
    }
    let tokens: proc_macro2::TokenStream =
        text.parse().unwrap_or_else(|e| panic!("{}: {e}", file.rel));
    let lines: Vec<&str> = text.lines().collect();
    names(tokens, &mut |name, n| {
        let line = lines.get(n - 1).map_or("", |l| l.trim());
        site(format!("names {}", name.text()), n, line);
    });
}

/// Every identifier in `tokens`, at any depth, that holds a [`RemovedName`] (`CudaGraphPool`,
/// `scratchy_target_cuda_sys`), with its line. Only code names a crate or a type: the same word
/// in a string literal or a comment is prose about it.
fn names(tokens: proc_macro2::TokenStream, found: &mut impl FnMut(RemovedName, usize)) {
    for t in tokens {
        match t {
            proc_macro2::TokenTree::Ident(ident) => {
                let line = ident.span().start().line;
                let id = ident.to_string();
                if let Some(name) = RemovedName::ALL.iter().find(|n| id.contains(n.text())) {
                    found(*name, line);
                }
            }
            proc_macro2::TokenTree::Group(g) => names(g.stream(), found),
            _ => {}
        }
    }
}

/// Whether the source meter reads the Rust file at `rel`: in a neutral zone, outside every
/// target's own crate.
pub(crate) fn reads(repo: &Path, rel: &str, targets: &[String]) -> bool {
    Zone::ALL
        .iter()
        .any(|z| rel.starts_with(&format!("{}/", z.text())))
        && !in_target_crate(repo, rel, targets)
}

/// Every manifest site of the root workspace, read through `cargo metadata`: a neutral crate's
/// feature named for a target or enabling one, its dependency on a target's crate or one only some
/// platforms get, and a crate named for a target outside `backends/<target>/`.
/// Returns every manifest it read.
pub(crate) fn manifests(repo: &Path, targets: &[String], sites: &mut Vec<Site>) -> Vec<String> {
    let packages = packages(repo);
    for (manifest, owner) in manifest_sites(&packages, targets) {
        sites.push(Site {
            leaf: Leaf::P8TargetMaterial,
            file: manifest,
            owner: owner.clone(),
            line: 0,
            note: owner,
            place: Place::Library,
        });
    }
    packages.into_iter().map(|p| p.manifest).collect()
}

/// One root-workspace member, as `cargo metadata` reports it.
struct Package {
    name: String,
    /// Its manifest, relative to the workspace root.
    manifest: String,
    /// Each feature with what it enables.
    features: Vec<(String, Vec<String>)>,
    /// Each dependency: its name and, for a platform-specific one, the platform's cfg.
    deps: Vec<(String, Option<String>)>,
}

fn packages(repo: &Path) -> Vec<Package> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::process::Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
        ])
        .current_dir(repo)
        .output()
        .unwrap_or_else(|e| panic!("cargo metadata: {e}"));
    assert!(
        out.status.success(),
        "cargo metadata in {}:\n{}",
        repo.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("cargo metadata's output: {e}"));
    let root = std::path::absolute(repo)
        .unwrap_or_else(|e| panic!("{}: {e}", repo.display()))
        .canonicalize()
        .unwrap_or_else(|e| panic!("{}: {e}", repo.display()));
    let text = |v: &serde_json::Value| v.as_str().unwrap_or_default().to_string();
    let Some(listed) = meta["packages"].as_array() else {
        panic!("cargo metadata lists no packages");
    };
    let packages: Vec<Package> = listed
        .iter()
        .map(|p| Package {
            name: text(&p["name"]),
            manifest: Path::new(p["manifest_path"].as_str().unwrap_or_default())
                .strip_prefix(&root)
                .map(|m| m.display().to_string())
                .unwrap_or_else(|_| text(&p["manifest_path"])),
            features: (p["features"].as_object().into_iter().flatten())
                .map(|(f, on)| {
                    (
                        f.clone(),
                        on.as_array().into_iter().flatten().map(text).collect(),
                    )
                })
                .collect(),
            deps: (p["dependencies"].as_array().into_iter().flatten())
                .map(|d| (text(&d["name"]), d["target"].as_str().map(str::to_string)))
                .collect(),
        })
        .collect();
    assert!(!packages.is_empty(), "cargo metadata lists no packages");
    packages
}

/// Every manifest site, as (manifest, what).
fn manifest_sites(packages: &[Package], targets: &[String]) -> Vec<(String, String)> {
    let names_target = |name: &str| targets.iter().any(|t| has_word(name, t));
    let home = format!("{TARGET_HOME}/");
    let mut out = Vec::new();
    for p in packages {
        if !p.manifest.starts_with(&home) {
            for (feature, enables) in &p.features {
                if names_target(feature) {
                    out.push((p.manifest.clone(), format!("feature `{feature}`")));
                }
                for e in enables.iter().filter(|e| names_target(e)) {
                    out.push((
                        p.manifest.clone(),
                        format!("feature `{feature}` enables `{e}`"),
                    ));
                }
            }
            for (dep, platform) in &p.deps {
                if names_target(dep) {
                    out.push((p.manifest.clone(), format!("dependency `{dep}`")));
                }
                if let Some(platform) = platform {
                    out.push((
                        p.manifest.clone(),
                        format!("dependency `{dep}` only for `{platform}`"),
                    ));
                }
            }
        }
        for t in targets.iter().filter(|t| has_word(&p.name, t)) {
            let at = format!("{TARGET_HOME}/{t}/");
            if !p.manifest.starts_with(&at) {
                out.push((
                    p.manifest.clone(),
                    format!("`{}` is not under {at}", p.name),
                ));
            }
        }
    }
    out.sort();
    out
}

/// `needle` occurs in `hay` bounded by non-`[A-Za-z0-9_]` on both sides.
fn has_word(hay: &str, needle: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(|c| c == '_' || c.is_ascii_alphanumeric());
    hay.match_indices(needle).any(|(i, _)| {
        !word(hay[..i].chars().next_back()) && !word(hay[i + needle.len()..].chars().next())
    })
}

/// A source line that gates on a target's cfg: `feature = "<target>"`, a bare `cfg(<target>)`, and
/// their `any(...)`/`all(...)`/`not(...)` wrappers.
fn gates_on_target(line: &str, targets: &[String]) -> bool {
    line.match_indices("cfg(")
        .any(|(i, _)| targets.iter().any(|t| has_word(&line[i + 4..], t)))
}

/// Under a target's own crate: a directory named for a target that is itself a crate. A module
/// directory named for one has no `Cargo.toml`, so its neutral code is metered.
fn in_target_crate(repo: &Path, rel: &str, targets: &[String]) -> bool {
    let mut dir = repo.to_path_buf();
    for part in rel.split('/') {
        dir.push(part);
        if targets.iter().any(|t| t == part) && dir.join("Cargo.toml").exists() {
            return true;
        }
    }
    false
}

/// The manifest scans report what they should: a planted site of each kind is found, and a target's
/// own crate is left alone.
#[cfg(test)]
#[test]
fn manifest_scans_find_planted_sites() {
    let targets = vec!["cuda".to_string(), "metal".to_string(), "spyre".to_string()];
    let pkg = |name: &str, manifest: &str| Package {
        name: name.to_string(),
        manifest: manifest.to_string(),
        features: Vec::new(),
        deps: Vec::new(),
    };
    let mut engine = pkg(
        "scratchy-serving-engine",
        "crates/serving/engine/Cargo.toml",
    );
    engine.features = vec![
        ("metal".to_string(), Vec::new()),
        ("fast".to_string(), vec!["dep:objc2-metal".to_string()]),
        ("mlx-affine".to_string(), Vec::new()),
    ];
    engine.deps = vec![
        ("scratchy-target-spyre".to_string(), None),
        (
            "libc".to_string(),
            Some("cfg(target_os = \"macos\")".to_string()),
        ),
        ("serde".to_string(), None),
    ];
    let mut metal = pkg(
        "scratchy-target-metal",
        "backends/metal/crates/metal/Cargo.toml",
    );
    metal.features = vec![("metal4".to_string(), Vec::new())];
    metal.deps = vec![(
        "objc2".to_string(),
        Some("cfg(target_os = \"macos\")".to_string()),
    )];
    let stray = pkg("scratchy-cuda-kernels", "crates/kernels/Cargo.toml");
    // Another target's crate: its target's own, so neither neutral nor misplaced.
    let mut backend = pkg(
        "scratchy-spyre-runtime",
        "backends/spyre/crates/runtime/Cargo.toml",
    );
    backend.features = vec![("spyre-hw".to_string(), Vec::new())];
    backend.deps = vec![("scratchy-target-spyre".to_string(), None)];
    let found = manifest_sites(&[engine, metal, stray, backend], &targets);
    let engine = "crates/serving/engine/Cargo.toml".to_string();
    assert_eq!(
        found,
        [
            (
                "crates/kernels/Cargo.toml".to_string(),
                "`scratchy-cuda-kernels` is not under backends/cuda/".to_string()
            ),
            (
                engine.clone(),
                "dependency `libc` only for `cfg(target_os = \"macos\")`".to_string()
            ),
            (
                engine.clone(),
                "dependency `scratchy-target-spyre`".to_string()
            ),
            (
                engine.clone(),
                "feature `fast` enables `dep:objc2-metal`".to_string()
            ),
            (engine, "feature `metal`".to_string()),
        ]
    );
}

/// The source scan finds a target gate behind any wrapper, and a target name only as a word.
#[cfg(test)]
#[test]
fn source_scan_finds_target_gates_as_words() {
    let targets = vec!["metal".to_string(), "spyre".to_string()];
    assert!(gates_on_target(
        r#"#[cfg(any(feature = "metal", test))]"#,
        &targets
    ));
    assert!(gates_on_target("#[cfg(not(spyre))]", &targets));
    assert!(!gates_on_target(
        r#"#[cfg(feature = "metallic")]"#,
        &targets
    ));
    assert!(!gates_on_target("let metal = 1;", &targets));
}
