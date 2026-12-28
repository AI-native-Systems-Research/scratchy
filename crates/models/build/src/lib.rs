// SPDX-License-Identifier: Apache-2.0
//! THE build-time driver for every model arch, shared by every target's models crate.
//!
//! For each arch whose `arch-<name>` feature the scope selects, this reads that arch's DSL
//! carrier from `dsl/<name>.py`, runs the shared pipeline
//! (`scratchy_forward_compiler_macro::compile_carrier`) over it against that arch's own
//! `configs/<name>/` with the calling target's emitter, and writes the emitted modules to
//! `$OUT_DIR/<mod>.rs` — plus `$OUT_DIR/modules.rs` declaring each as `pub mod <mod>`, and the
//! tokenizers of the selected models (`$OUT_DIR/compiled_tokenizers.rs`).
//!
//! The scope (which models, heads and quant presets) is the model crate's (`scratchy-models`,
//! whose features name them): a target's models crate reads it from that crate's build metadata
//! ([`ScopeMetadata`]), so the selection is one set of features whichever target compiles it.

use proc_macro2::{Group, Ident, Punct, Spacing, Span, TokenStream, TokenTree};
use rayon::prelude::*;
use scratchy_core_model::compiled_tokenizer;
use scratchy_forward_compiler_macro::target::TargetEmitter;
use scratchy_forward_compiler_macro::{
    CarrierError, Scope, compile_carrier, parse_python_file, render_tokens,
};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

/// The model scope `scratchy-models` publishes to a target's models crate (its build script's
/// `cargo::metadata`, read back from `DEP_SCRATCHY_MODELS_*`): the models' root (`dsl/` and
/// `configs/`), its enabled features as cargo names them, the head flags, and the enabled quant
/// presets.
pub struct ScopeMetadata {
    pub root: PathBuf,
    pub features: Vec<String>,
    pub mtp: bool,
    pub mtp_heads: bool,
    pub presets: Vec<String>,
    /// Where `scratchy-models`' build put the tokenizer files of the checkpoints it fetched them
    /// for, a directory each, if it fetched any.
    pub tokenizers: Option<PathBuf>,
}

impl ScopeMetadata {
    /// Print it as `scratchy-models`' build metadata (its `links` key makes it visible to the
    /// build scripts of the crates that depend on it).
    pub fn publish(&self) {
        println!("cargo::metadata=root={}", self.root.display());
        println!("cargo::metadata=features={}", self.features.join(","));
        println!("cargo::metadata=mtp={}", self.mtp);
        println!("cargo::metadata=mtp_heads={}", self.mtp_heads);
        println!("cargo::metadata=presets={}", self.presets.join(","));
        let tokenizers = self
            .tokenizers
            .as_ref()
            .map(|dir| dir.display().to_string());
        println!(
            "cargo::metadata=tokenizers={}",
            tokenizers.unwrap_or_default()
        );
    }

    /// Read it back in the build script of a crate depending on `scratchy-models`.
    pub fn from_dep_env() -> ScopeMetadata {
        let var = |k: &str| {
            let name = format!("DEP_SCRATCHY_MODELS_{k}");
            println!("cargo:rerun-if-env-changed={name}");
            std::env::var(&name).unwrap_or_else(|_| {
                panic!("{name} unset: this build script's crate must depend on scratchy-models")
            })
        };
        let list = |s: String| -> Vec<String> {
            s.split(',')
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        };
        ScopeMetadata {
            root: PathBuf::from(var("ROOT")),
            features: list(var("FEATURES")),
            mtp: var("MTP") == "true",
            mtp_heads: var("MTP_HEADS") == "true",
            presets: list(var("PRESETS")),
            tokenizers: Some(var("TOKENIZERS"))
                .filter(|dir| !dir.is_empty())
                .map(PathBuf::from),
        }
    }

    /// The scope it states.
    pub fn scope(&self) -> Scope {
        Scope::from_feature_flags(self.features.iter().cloned(), self.mtp, self.mtp_heads)
    }
}

/// The model variants one arch's emission compiled, as `<arch>::<variant>` paths: its top-level
/// `pub mod`s, less the shared `__` items. Read off the emission itself, so it is exactly what a
/// path into the crate can name — a selected quant preset replaces a model's dense variant when its
/// target claims the preset, and only the pipeline knows which.
fn compiled_variants(tokens: &TokenStream, mod_name: &str) -> Vec<String> {
    let top: Vec<TokenTree> = tokens.clone().into_iter().collect();
    top.windows(3)
        .filter_map(|w| match w {
            [
                TokenTree::Ident(vis),
                TokenTree::Ident(kw),
                TokenTree::Ident(name),
            ] if *vis == "pub" && *kw == "mod" && !name.to_string().starts_with("__") => {
                Some(format!("{mod_name}::{name}"))
            }
            _ => None,
        })
        .collect()
}

/// One models build: the target, the scope, where its output goes.
pub struct ModelsBuild<'a> {
    pub metadata: &'a ScopeMetadata,
    pub out_dir: &'a Path,
    pub emitter: &'a dyn TargetEmitter,
    /// Where a bake writes its device inputs when the build asked for them; `None` writes none.
    pub dump_dir: Option<&'a Path>,
    /// Read off each arch's emitted tokens (before rendering) — what a target's own build
    /// tables need of them.
    pub inspect: &'a (dyn Fn(&TokenStream) -> Vec<String> + Sync),
}

/// What a models build emitted.
pub struct Built {
    /// The emitted arch modules (`<mod>`), sorted.
    pub arches: Vec<String>,
    /// The compiled model variants (`<mod>::<variant>`, the paths the `compiled_model` cfg names),
    /// sorted.
    pub variants: Vec<String>,
    /// `inspect`'s findings, each as `<mod>::<finding>`, sorted.
    pub inspected: Vec<String>,
    /// Every `cfg` the build set on the crate it built for (`cargo::rustc-cfg=<cfg>`), in the order
    /// it set them: what a crate whose own build script did not run the build, but compiles its
    /// output, sets for itself ([`Built::publish_cfgs`]).
    pub cfgs: Vec<String>,
}

impl Built {
    /// Set this build's `cfg`s (and declare their names, [`declare_cfgs`]) on the crate whose
    /// build script calls this — the crate that compiles the build's output.
    pub fn publish_cfgs(cfgs: &[&str]) {
        declare_cfgs();
        for cfg in cfgs {
            println!("cargo::rustc-cfg={cfg}");
        }
    }
}

/// The `cfg` names a models build sets, declared to rustc's cfg check. Their values are open: any
/// target, model, arch names itself.
pub fn declare_cfgs() {
    println!("cargo::rustc-check-cfg=cfg(scratchy_target, values(any()))");
    println!("cargo::rustc-check-cfg=cfg(compiled_model, values(any()))");
    println!("cargo::rustc-check-cfg=cfg(compiled_arch, values(any()))");
    println!("cargo::rustc-check-cfg=cfg(selected_model, values(any()))");
}

/// The emitted code roots its own items at `crate::` (each arch used to be its
/// own crate, so `crate::__gpu` / `crate::<Model>` meant "this arch's root").
/// In the consolidated crate every arch lives under `pub mod <mod>`, so rewrite
/// every path-root `crate ::` → `crate :: <mod> ::`. Leaves `pub(crate)` (a
/// `crate` not followed by `::`), absolute `::foo` paths and the crate-root modules every arch
/// shares (`shared`: the emitter's [`TargetEmitter::shared_root_modules`]) untouched.
fn reroot_crate(ts: TokenStream, mod_name: &str, shared: &[&str]) -> TokenStream {
    let mut out: Vec<TokenTree> = Vec::new();
    let mut it = ts.into_iter().peekable();
    while let Some(tt) = it.next() {
        match tt {
            TokenTree::Group(g) => {
                let ng = Group::new(g.delimiter(), reroot_crate(g.stream(), mod_name, shared));
                out.push(TokenTree::Group(ng));
            }
            TokenTree::Ident(id) if id == "crate" => {
                out.push(TokenTree::Ident(id));
                // Followed by `::` (first colon is Joint)? Then it's a path root.
                let is_path = matches!(it.peek(),
                    Some(TokenTree::Punct(p)) if p.as_char() == ':' && p.spacing() == Spacing::Joint);
                if is_path {
                    out.push(it.next().unwrap()); // ':'
                    out.push(it.next().unwrap()); // ':'
                    let at_root = matches!(it.peek(),
                        Some(TokenTree::Ident(id)) if shared.iter().any(|m| id == m));
                    if !at_root {
                        out.push(TokenTree::Ident(Ident::new(mod_name, Span::call_site())));
                        out.push(TokenTree::Punct(Punct::new(':', Spacing::Joint)));
                        out.push(TokenTree::Punct(Punct::new(':', Spacing::Alone)));
                    }
                }
            }
            other => out.push(other),
        }
    }
    out.into_iter().collect()
}

/// The quant presets enabled for one arch: its `quantizations.json` ∩ the enabled presets.
fn enabled_quants(qpath: &Path, enabled_presets: &HashSet<&str>) -> Vec<String> {
    // Only watch the file if it EXISTS. `rerun-if-changed` on a missing path
    // makes cargo rerun the build script on every build — and 6 arches (the
    // vision ones + modernbert) ship no quantizations.json. Adds/removes of the
    // file are still caught: emit_arch watches the whole `configs/<arch>/` dir.
    if qpath.is_file() {
        println!("cargo:rerun-if-changed={}", qpath.display());
    }
    let mut enabled: Vec<String> = Vec::new();
    if let Ok(text) = std::fs::read_to_string(qpath)
        && let Ok(json) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(arr) = json.get("quantizations").and_then(|v| v.as_array())
    {
        for entry in arr {
            let name = match entry {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Object(o) if o.len() == 1 => o.keys().next().unwrap().clone(),
                _ => continue,
            };
            if enabled_presets.contains(name.as_str()) {
                enabled.push(name);
            }
        }
    }
    enabled
}

/// Every selected arch: `(dsl path, mod name, configs dir)`, sorted, for the scope.
pub fn selected_arches(root: &Path, scope: &Scope) -> Vec<(PathBuf, String, PathBuf)> {
    let dsl_dir = root.join("dsl");
    println!("cargo:rerun-if-changed={}", dsl_dir.display());
    let mut dsl_files: Vec<PathBuf> = std::fs::read_dir(&dsl_dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dsl_dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".py"))
        })
        .collect();
    dsl_files.sort();
    dsl_files
        .iter()
        .filter_map(|dsl_path| {
            let arch = dsl_path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".py"))?
                .to_string();
            if !scope.arch_compiled(&arch) {
                return None;
            }
            let mod_name = arch.replace('-', "_");
            let configs_dir = root.join("configs").join(&arch);
            Some((dsl_path.clone(), mod_name, configs_dir))
        })
        .collect()
}

/// The union of the enabled presets across the selected arches' own `quantizations.json`s.
pub fn quant_union(arches: &[(PathBuf, String, PathBuf)], presets: &[String]) -> BTreeSet<String> {
    let presets: HashSet<&str> = presets.iter().map(String::as_str).collect();
    arches
        .iter()
        .flat_map(|(_, _, cfg)| enabled_quants(&cfg.join("quantizations.json"), &presets))
        .collect()
}

/// Emit one arch: parse its DSL carrier, run the pipeline against its configs, write
/// `$OUT_DIR/<mod>.rs`. Called concurrently across arches — must not mutate global state; the
/// scope is the one `&Scope` value stated before the fan-out, borrowed by every arch.
fn emit_arch(
    build: &ModelsBuild<'_>,
    dsl_path: &Path,
    configs_dir: &Path,
    mod_name: &str,
    scope: &Scope,
) -> (Vec<String>, Vec<String>) {
    println!("cargo:rerun-if-changed={}", dsl_path.display());
    // Watch the dir itself (its mtime bumps on add/remove) plus each file.
    println!("cargo:rerun-if-changed={}", configs_dir.display());
    if let Ok(rd) = std::fs::read_dir(configs_dir) {
        for e in rd.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }

    let dsl = std::fs::read_to_string(dsl_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", dsl_path.display()));
    let carrier =
        parse_python_file(&dsl).unwrap_or_else(|e| panic!("carrier {}: {e}", dsl_path.display()));
    // The stem arrives as a FIELD of the typed error (compile_carrier is called once per
    // arch, so the per-config stem can only enter there) — printed, never parsed.
    let tokens = compile_carrier(carrier, configs_dir, build.dump_dir, scope, build.emitter)
        .unwrap_or_else(|e| match e {
            CarrierError::Config { stem, source } => {
                panic!("forward pipeline ({mod_name}/{stem}): {source}")
            }
            CarrierError::Arch(source) => panic!("forward pipeline ({mod_name}): {source}"),
        });
    // The compiled variants, each a `cfg(compiled_model = ..)` of the build's (`build`).
    let variants = compiled_variants(&tokens, mod_name);
    // Re-root the emit under `pub mod <mod>` (see reroot_crate).
    let tokens = reroot_crate(tokens, mod_name, build.emitter.shared_root_modules());
    let found = ((build.inspect)(&tokens).into_iter())
        .map(|f| format!("{mod_name}::{f}"))
        .collect();
    let mut rendered = String::with_capacity(1 << 20);
    render_tokens(tokens, &mut rendered);
    write_if_changed(&build.out_dir.join(format!("{mod_name}.rs")), &rendered);
    (variants, found)
}

/// Run the build: every selected arch through the pipeline with the build's emitter, then the
/// selected models' tokenizers. Panics when the scope selects no model — a build naming zero
/// `<stem>`/`<arch>`/`all` features would otherwise silently link a binary with no models.
pub fn build(build: &ModelsBuild<'_>) -> Built {
    let root = &build.metadata.root;
    // The target the emitted code is compiled for, as the cfg it gates its target's own items on.
    // Its values are open: any target names itself.
    declare_cfgs();
    let mut cfgs = vec![format!("scratchy_target=\"{}\"", build.emitter.name())];
    println!("cargo:rerun-if-env-changed=HF_TOKEN");
    // A head that prefills at its target's chunk width must have every rung its target has, or a
    // chunk at a rung it lacks panics at runtime: refuse the build instead, before any expansion.
    // Every head is checked, selected or not, so every arch.json the check reads is watched (dsl/
    // already is, file by file), and an incremental build agrees with a clean one.
    for e in std::fs::read_dir(root.join("configs")).unwrap().flatten() {
        let arch_json = e.path().join("arch.json");
        if arch_json.is_file() {
            println!("cargo:rerun-if-changed={}", arch_json.display());
        }
    }
    scratchy_forward_compiler_macro::check_head_ladders(root)
        .unwrap_or_else(|e| panic!("head ladder: {e}"));

    let scope = build.metadata.scope();
    let arches = selected_arches(root, &scope);
    // The global union of enabled presets, computed once and stated IN the scope — config.rs
    // intersects it with each arch's own quantizations.json. A value, not an env var: the scope
    // is threaded through the rayon fan-out below.
    let scope = scope.with_quants(quant_union(&arches, &build.metadata.presets));

    // Emit arches in parallel. compile_carrier is itself rayon-parallel over models, so this is
    // nested (arch × model) work-stealing across all cores.
    let (variants, inspected): (Vec<Vec<String>>, Vec<Vec<String>>) = arches
        .par_iter()
        .map(|(dsl_path, mod_name, configs_dir)| {
            emit_arch(build, dsl_path, configs_dir, mod_name, &scope)
        })
        .unzip();
    // Each compiled variant as `cfg(compiled_model = "<arch>::<variant>")`, so code naming one
    // (a test pinning one model) gates on exactly that module existing.
    cfgs.extend((variants.iter().flatten()).map(|variant| format!("compiled_model=\"{variant}\"")));
    let mut variants: Vec<String> = variants.into_iter().flatten().collect();
    variants.sort();
    let mut inspected: Vec<String> = inspected.into_iter().flatten().collect();
    inspected.sort();
    let mut mods: Vec<String> = arches.iter().map(|(_, m, _)| m.clone()).collect();
    mods.sort();
    // Each emitted arch as `cfg(compiled_arch = "<mod>")`, for a crate that declares the arch
    // modules itself (beside items of its own) rather than including `modules.rs`.
    cfgs.extend(mods.iter().map(|m| format!("compiled_arch=\"{m}\"")));
    // Each model the scope selects as `cfg(selected_model = "<arch>/<stem>")` (its config's
    // place under `configs/`), whatever variants of it compiled: what a test of a model's
    // emission gates on, so that every variant missing fails it rather than skips it.
    for config in scratchy_forward_compiler_macro::selected_config_paths() {
        let stem = config.file_stem().and_then(|s| s.to_str());
        let arch = (config.parent().and_then(Path::file_name)).and_then(|a| a.to_str());
        if let (Some(arch), Some(stem)) = (arch, stem) {
            cfgs.push(format!("selected_model=\"{arch}/{stem}\""));
        }
    }
    let modules: String = (mods.iter())
        .map(|m| {
            format!("pub mod {m} {{\n    include!(concat!(env!(\"OUT_DIR\"), \"/{m}.rs\"));\n}}\n")
        })
        .collect();
    write_if_changed(&build.out_dir.join("modules.rs"), &modules);
    compile_tokenizers(build.out_dir, build.metadata.tokenizers.as_deref());

    if scratchy_forward_compiler_macro::total_models_emitted() == 0 {
        panic!(
            "no models selected — scratchy-models has no default model features. \
             Enable at least one, e.g. `model/granite-3.1-2b-instruct` \
             (or `model/<arch>` / `model/all` for a wider scope)."
        );
    }
    for cfg in &cfgs {
        println!("cargo::rustc-cfg={cfg}");
    }
    Built {
        arches: mods,
        variants,
        inspected,
        cfgs,
    }
}

/// Write `text` to `out` only when it changed, so a build-script rerun with identical output
/// doesn't bump the file's mtime and force rustc to recompile the crate.
pub fn write_if_changed(out: &Path, text: &str) {
    let unchanged = std::fs::read_to_string(out).is_ok_and(|old| old == text);
    if !unchanged {
        std::fs::write(out, text).unwrap_or_else(|e| panic!("write {}: {e}", out.display()));
    }
}

/// A checkpoint config's identity for matching: its architecture and shape (hidden size, layers,
/// vocab size; the text decoder's when `text_config` nests it).
fn config_shape(path: &Path) -> Option<(String, u64, u64, u64)> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let text = cfg
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(&cfg);
    let field = |k: &str| {
        text.get(k)
            .or_else(|| cfg.get(k))
            .and_then(serde_json::Value::as_u64)
    };
    Some((
        cfg["architectures"][0].as_str()?.to_string(),
        field("hidden_size")?,
        field("num_hidden_layers")?,
        field("vocab_size")?,
    ))
}

/// The snapshots of every repository in the Hub's cache on this machine.
pub fn cached_snapshots() -> Vec<PathBuf> {
    println!("cargo:rerun-if-env-changed=HF_HUB_CACHE");
    println!("cargo:rerun-if-env-changed=HF_HOME");
    let root = hf_hub_downloader::cache::default_root();
    if root.is_dir() {
        // A checkpoint pulled after this build is seen by the next.
        println!("cargo:rerun-if-changed={}", root.display());
    }
    let mut snapshots: Vec<PathBuf> = std::fs::read_dir(&root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|repo| std::fs::read_dir(repo.path().join("snapshots")).ok())
        .flatten()
        .flatten()
        .map(|snapshot| snapshot.path())
        .collect();
    snapshots.sort();
    snapshots
}

/// Write `$OUT_DIR/compiled_tokenizers.rs`: a `tokenizer!` of the `tokenizer.json` of every
/// checkpoint in the Hub's cache that is a model this build compiles (its `config.json` has a
/// selected config's architecture and shape), and of those `scratchy-models`' build fetched for
/// a model the cache has no checkpoint of; each registered as a
/// `scratchy_core_model::compiled_tokenizer::CompiledTokenizer`. A file `scratchy-tokenizer` has no
/// stage for does not compile, and the error names the stage.
fn compile_tokenizers(out_dir: &Path, fetched: Option<&Path>) {
    let mut wanted: BTreeMap<_, String> =
        scratchy_forward_compiler_macro::selected_text_config_paths()
            .iter()
            .filter_map(|config| {
                let stem = config.file_stem()?.to_string_lossy().into_owned();
                Some((config_shape(config)?, stem))
            })
            .collect();
    let compiled: BTreeSet<_> = wanted.keys().cloned().collect();
    let fetched = fetched.and_then(|dir| std::fs::read_dir(dir).ok());
    let mut checkpoints = cached_snapshots();
    checkpoints.extend(fetched.into_iter().flatten().flatten().map(|e| e.path()));

    let mut found = BTreeSet::new();
    let mut code = String::new();
    for dir in checkpoints {
        let shape = config_shape(&dir.join("config.json"));
        let Some(shape) = shape.filter(|shape| compiled.contains(shape)) else {
            continue;
        };
        // The file itself and not the link to it, which a later pull of the repository may move.
        let Ok(file) = dir.join(compiled_tokenizer::TOKENIZER).canonicalize() else {
            continue;
        };
        wanted.remove(&shape);
        let text = std::fs::read(&file).expect("read a checkpoint's tokenizer.json");
        let sha256 = compiled_tokenizer::hex(&Sha256::digest(&text));
        let registered = compiled_tokenizer::registered(&dir);
        let grammar = registering(&text, &registered);
        let added: &[String] = grammar.as_ref().map_or(&[], |(_, added)| added);
        if !found.insert((sha256.clone(), added.to_vec())) {
            continue;
        }
        let git_sha1 = compiled_tokenizer::hex(&{
            let mut hash = Sha1::new_with_prefix(format!("blob {}\0", text.len()));
            hash.update(&text);
            hash.finalize()
        });
        let name = format!("TOKENIZER_{}", found.len());
        let file = match &grammar {
            Some((grammar, _)) => {
                let file = out_dir.join(format!("{}.json", name.to_lowercase()));
                write_if_changed(&file, grammar);
                file
            }
            None => file,
        };
        code += &format!(
            "::scratchy_tokenizer::tokenizer!(static {name} = file({file:?}));\n\
             ::scratchy_forward_compiler::inventory::submit! {{\n    \
             ::scratchy_core_model::compiled_tokenizer::CompiledTokenizer {{\n        \
             sha256: {sha256:?},\n        \
             git_sha1: {git_sha1:?},\n        \
             registered: &{added:?},\n        \
             tokenizer: &{name},\n    \
             }}\n}}\n",
            file = file.display().to_string(),
        );
    }
    write_if_changed(&out_dir.join("compiled_tokenizers.rs"), &code);
    if !wanted.is_empty() {
        let models: Vec<String> = wanted.into_values().collect();
        println!(
            "cargo:warning=no checkpoint of {} is in the Hugging Face cache, so this binary has \
             no tokenizer for it and will refuse one: pull a checkpoint and build again",
            models.join(", ")
        );
    }
}

/// `tokenizer`, a `tokenizer.json`, with the special tokens among `wanted` that it has not, and
/// which those are; nothing if it has them all. A token the model's vocabulary has keeps its id,
/// and one it has not is given the next, as `transformers` gives it.
fn registering(tokenizer: &[u8], wanted: &[String]) -> Option<(String, Vec<String>)> {
    use serde_json::{Value, json};
    if wanted.is_empty() {
        return None;
    }
    let mut doc: Value = serde_json::from_slice(tokenizer).expect("a tokenizer.json is JSON");
    let special = |token: &Value| token["special"] == json!(true);
    let added = doc["added_tokens"].as_array().cloned().unwrap_or_default();
    let missing: Vec<String> = (wanted.iter())
        .filter(|name| {
            !added
                .iter()
                .any(|t| t["content"] == json!(name) && special(t))
        })
        .cloned()
        .collect();
    if missing.is_empty() {
        return None;
    }
    let vocab = doc["model"]["vocab"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let ids = (added.iter().map(|token| &token["id"])).chain(vocab.values());
    let mut next = ids.filter_map(Value::as_u64).max().map_or(0, |id| id + 1);
    let mut tokens = added;
    for name in &missing {
        let known = (tokens.iter().find(|t| t["content"] == json!(name)))
            .and_then(|t| t["id"].as_u64())
            .or_else(|| vocab.get(name).and_then(Value::as_u64));
        let id = known.unwrap_or_else(|| {
            next += 1;
            next - 1
        });
        tokens.retain(|token| token["content"] != json!(name));
        tokens.push(json!({
            "id": id, "content": name, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true,
        }));
    }
    doc["added_tokens"] = Value::Array(tokens);
    Some((doc.to_string(), missing))
}
