// SPDX-License-Identifier: Apache-2.0
//! Build-time HuggingFace Hub query: for every arch this build compiles in
//! (its scratchy arch identifier IS the Hub's own architecture-family tag
//! for the great majority of arches — `llama`, `granite`, `qwen2`, `qwen3`,
//! `mixtral`, `gemma3`, `deepseek_v3` all verified directly against
//! `huggingface.co/api/models?filter=<tag>`), AND-filtered by whichever
//! quantization family this build's enabled quant presets map to (`mlx`,
//! `fp8`; no filter added for a dense/bf16 build), ask
//! huggingface.co which repos match, and bake the union into
//! `$OUT_DIR/hf_registry.rs` as a `&'static [&'static str]`.
//!
//! This exists so `scr model names` (shell tab-completion candidates) never
//! makes a runtime network call and never reads the local hf-hub cache — the
//! candidate list is resolved ONCE, at build time, scoped to exactly the
//! `-Fmodel/<stem>` / `-Fquant/<preset>` scope this binary was built with,
//! the same "everything is a compile-time constant" invariant every other
//! `#[forward]` artifact follows.
//!
//! A handful of compound arch identifiers (e.g. `gemma4-moe`) don't match
//! the Hub's own tag verbatim (the Hub tags the whole family `gemma4`, MoE
//! and dense alike — `gemma4-moe/gemma-4-26b-a4b-it.json` and
//! `gemma4/gemma-4-31b-it.json` even share the identical HF `architectures`
//! class, `Gemma4ForConditionalGeneration`; the Hub has no facet for this
//! split at all). So after the tag query narrows to a family, each
//! candidate's own `config.json` is fetched and checked against the SHAPE
//! (`hidden_size` + `num_hidden_layers`) of the model(s) actually compiled
//! for this arch — the same numbers that make the compiled forward tape
//! what it is. A candidate whose shape doesn't match any compiled variant
//! is dropped, so `gemma4-moe` completes only the MoE checkpoints, not
//! gemma4's dense siblings.
//!
//! The Hub query result is cached under `<target-dir>/hf-registry-cache/` — a
//! build-time artifact shared by whoever builds this checkout, not a per-user
//! runtime completion cache — with a TTL, so repeated builds don't re-hit the
//! network. huggingface.co being unreachable must never fail the build: a miss
//! falls back to the last cached result, or an empty list.
//!
//! # This module only exists under `hf-completions`
//!
//! Everything here is network I/O, so the whole module is gated (see
//! `scratchy-forwards.rs`) and its only dependency, `ureq`, is an optional
//! build-dependency. The CLIs turn the feature ON by default (`scr`/`spyre`
//! builds bake the registry; `fetch` stays purely a runtime-network feature),
//! so the query is BOUNDED: short timeouts on the agent, and a one-strike
//! breaker — the first request to fail on the NETWORK (a transport failure,
//! never a status code: a 401/403 is a healthy Hub refusing a gated repo, a
//! 429 is one rate-limiting a big verify sweep) trips it and every later
//! request in this build returns immediately from the cache-or-empty fallback.
//! A build without internet therefore pays ONE connect timeout, not a stall
//! per request; measured at granite scope, its traffic sent to a black-hole
//! proxy with the registry cache deleted: a cold no-network `cargo check` of
//! `scratchy-models` finishes in 3.6 s against 1.5 s networked — the breaker
//! turns what was a 114 s stall into the one connect timeout. The deliberate air-gapped opt-out
//! (`--no-default-features --features chat,model/<stem>` on the CLI) skips the
//! module entirely and emits the registry empty.

use rayon::prelude::*;
use scratchy_models_build::tokenizers::{Hub, Repository, Store, Stored, Unanswered};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ureq::typestate::WithoutBody;

const CACHE_TTL: Duration = Duration::from_secs(7 * 24 * 3600);

/// A preset's Hub library/quant tag: its name's leading `-`-delimited token
/// (`fp8-dynamic-per-channel` → `fp8`, `mlx-affine-b4-g64` → `mlx`).
fn preset_hub_tag(preset: &str) -> &str {
    preset.split('-').next().unwrap_or(preset)
}

/// One compiled model's discriminating shape — enough to tell apart
/// siblings the Hub's own tags/architectures class conflate (MoE vs dense
/// gemma4, e.g.). Not a general fingerprint (that's the runtime
/// `HfFingerprint`'s job); just the two fields universally present and
/// almost always sufficient to separate genuinely different compiled
/// variants of the same Hub-tagged family.
// (hidden_size, num_hidden_layers, num_experts). `num_experts` is `None` for
// dense arches (absent from their config — comparable across dense
// candidates as long as neither side has it) and `Some` for MoE arches,
// where it's load-bearing: the expert-routing/dispatch tape is sized to the
// compiled expert count at macro-expansion time, not runtime-flexible, so an
// expert-pruned checkpoint (e.g. the REAP technique, which ships a REAL
// checkpoint with FEWER experts than its base — verified: a
// `gemma-4-26B-A4B` REAP repo declares `num_experts: 64` against the
// compiled model's `128`) is a genuinely different, unloadable shape that
// `hidden_size`/`num_hidden_layers` alone can't catch.
type Shape = (i64, i64, Option<i64>);

/// For every `((arch_name, configs_dir), enabled quant preset set)` this
/// build compiles, resolve Hub-matching repo ids (cache-first) and verify each
/// against this arch's own compiled shape(s) and quant preset(s).
///
/// Returns the deduped union in the Hub's popularity order: most downloads
/// first, ties by id, so the canonical checkpoint leads its fine-tunes; and
/// beside it the directories its repos' tokenizer files were put in
/// ([`scratchy_models_build::tokenizers::Store`]), for a binary has compiled in
/// the tokenizer of every repo it completes. The
/// caller (`scratchy-forwards.rs::write_hf_registry_file`) renders it — writing
/// happens on every build, resolving only under `hf-completions`, so both paths
/// share one renderer and `$OUT_DIR/hf_registry.rs` always exists.
///
/// A gated candidate (its `config.json` answers 401/403 without a token that
/// has accepted its license) can't be verified, so it is left out; the build
/// says how many with a `cargo:warning` rather than dropping them silently.
pub fn resolve_hf_registry(
    targets: &[(String, PathBuf)],
    enabled_quant_presets: &BTreeSet<String>,
    repo_root: &Path,
) -> (Vec<String>, Vec<PathBuf>) {
    let quant_tags: BTreeSet<&str> = enabled_quant_presets
        .iter()
        .map(|p| preset_hub_tag(p))
        .collect();
    let allowed_quants = compiled_quant_fingerprints(enabled_quant_presets, repo_root);

    let cache_dir = cache_dir();
    let _ = std::fs::create_dir_all(&cache_dir);
    let config_cache_dir = cache_dir.join("configs");
    let _ = std::fs::create_dir_all(&config_cache_dir);

    // Each verified id at its download count (the same id found by several queries
    // keeps one entry), and the gated ids that could not be verified.
    let mut ranked: BTreeMap<String, u64> = BTreeMap::new();
    let mut gated: BTreeMap<String, u64> = BTreeMap::new();
    for (arch, configs_dir) in targets {
        // One query per DISTINCT `model_type` among this arch's compiled
        // configs, not one per arch directory: the Hub tags by `model_type`, and
        // an arch dir can hold several (see `compiled_variants`).
        for (model_type, shapes) in compiled_variants(arch, configs_dir) {
            let tag = hub_tag_for(&model_type, arch, &cache_dir);

            let candidates: Vec<Ranked> = if quant_tags.is_empty() {
                resolve(&[&tag], &cache_dir)
            } else {
                let mut v = Vec::new();
                for quant_tag in &quant_tags {
                    v.extend(resolve(&[&tag, quant_tag], &cache_dir));
                }
                v
            };

            // Verification is one HTTPS GET per candidate (up to `limit=200` of
            // them), so this is the whole cost of the module and it is pure I/O
            // wait. Fanned out on the rayon pool the arch emit already uses;
            // each candidate touches its own cache file, so there is nothing to
            // serialize. Cache hits make repeat builds trivially fast either
            // way.
            let verdicts: Vec<(Ranked, Verdict)> = candidates
                .into_par_iter()
                .map(|c| {
                    let v = verify(&c.id, &shapes, &allowed_quants, &config_cache_dir);
                    (c, v)
                })
                .collect();
            for (c, verdict) in verdicts {
                match verdict {
                    Verdict::Loadable => {
                        let n = ranked.entry(c.id).or_default();
                        *n = (*n).max(c.downloads);
                    }
                    Verdict::Gated => {
                        let n = gated.entry(c.id).or_default();
                        *n = (*n).max(c.downloads);
                    }
                    Verdict::NotLoadable => {}
                }
            }
        }
    }
    gated.retain(|id, _| !ranked.contains_key(id));
    if !gated.is_empty() {
        let why = if std::env::var("HF_TOKEN").is_ok_and(|t| !t.is_empty()) {
            "the HF_TOKEN this build ran with has not been granted access to them"
        } else {
            "their config.json needs a Hugging Face token; set HF_TOKEN at build time to verify them"
        };
        let some: Vec<&str> = by_downloads(&gated).into_iter().take(3).collect();
        println!(
            "cargo:warning=hf-completions: {} gated repo(s) in this build's architecture \
             families are left out of tab completion ({}): {}{}",
            gated.len(),
            why,
            some.join(", "),
            if gated.len() > some.len() {
                ", ..."
            } else {
                ""
            }
        );
    }
    let ids: Vec<String> = by_downloads(&ranked)
        .into_iter()
        .map(str::to_string)
        .collect();
    let tokenizers = refresh_tokenizers(&ids, &cache_dir, &config_cache_dir);
    (ids, tokenizers)
}

/// The directories of the tokenizer files of `ids`, brought up to date with the
/// Hub. What it did not answer for is asked for again by the next build.
fn refresh_tokenizers(ids: &[String], cache_dir: &Path, configs: &Path) -> Vec<PathBuf> {
    let store = Store {
        root: cache_dir.join("tokenizers"),
        fresh: CACHE_TTL,
        cache: hf_hub_downloader::cache::default_root(),
    };
    let repositories: Vec<Repository> = ids
        .iter()
        .map(|id| Repository {
            id: id.clone(),
            config: configs.join(sanitize(id) + ".json"),
        })
        .collect();
    let (directories, unanswered) = store
        .refresh(&HuggingFace, &repositories)
        .unwrap_or_else(|e| panic!("write {}: {e}", store.root.display()));
    if let Some(first) = unanswered.first() {
        println!(
            "cargo:warning=hf-completions: the Hub did not answer for the tokenizers of {} repo(s) \
             ({first}, ...); the next build asks again",
            unanswered.len(),
        );
        // A file that is never there is always newer than this build.
        println!(
            "cargo:rerun-if-changed={}",
            store.root.join("unanswered").display()
        );
    }
    directories
}

/// huggingface.co, as the builds' tokenizers are asked of it.
struct HuggingFace;

impl Hub for HuggingFace {
    /// Of the first response alone: what a file is stored under is said there,
    /// whether it is then sent or its place is.
    fn stored(&self, id: &str, file: &str) -> Result<Option<Stored>, Unanswered> {
        let response = authorized(agent().head(resolve_url(id, file)))
            .config()
            .max_redirects(0)
            .http_status_as_error(false)
            .build();
        let response = call(response).map_err(|_| Unanswered)?;
        match response.status().as_u16() {
            404 => Ok(None),
            200..400 => {
                let says = |linked: &str, own: &str| {
                    let headers = response.headers();
                    let said = headers.get(linked).or_else(|| headers.get(own));
                    said.and_then(|said| said.to_str().ok()).ok_or(Unanswered)
                };
                let etag = says("x-linked-etag", "etag")?;
                let size = says("x-linked-size", "content-length")?;
                Stored::from_headers(etag, size).map(Some).ok_or(Unanswered)
            }
            _ => Err(Unanswered),
        }
    }

    fn read(&self, id: &str, file: &str) -> Result<Vec<u8>, Unanswered> {
        let text = fetch(id, file).map_err(|_| Unanswered)?;
        Ok(text.into_bytes())
    }
}

/// The ids of `counts` most downloaded first, ties by id.
fn by_downloads(counts: &BTreeMap<String, u64>) -> Vec<&str> {
    let mut ids: Vec<(&str, u64)> = counts.iter().map(|(id, &n)| (id.as_str(), n)).collect();
    ids.sort_by(|(a, x), (b, y)| y.cmp(x).then_with(|| a.cmp(b)));
    ids.into_iter().map(|(id, _)| id).collect()
}

/// One Hub search result: a repo id and its download count, the order the Hub
/// ranks by (`sort=downloads`).
struct Ranked {
    id: String,
    downloads: u64,
}

/// What verifying one candidate found.
enum Verdict {
    /// Its arch, shape and quantization are this build's: `scr` can load it.
    Loadable,
    /// It was read and isn't (another shape, quantization or none).
    NotLoadable,
    /// Its `config.json` refused this build (401/403: a gated repo whose license
    /// the build's token, if any, has not accepted), so it could not be read.
    Gated,
}

/// The Hub filter tag for one compiled group.
///
/// `model_type` is authoritative and free (it comes out of a local
/// `config.json`), so it is tried first and costs no extra request. It is also
/// the only thing that finds several arches at all: `configs/commandr/` declares
/// `cohere`, `configs/deepseek-v3-flat/` declares `deepseek_v3`, and
/// `configs/gemma4/gemma-4-12b-it.json` declares `gemma4_unified` — none of
/// which the directory name would ever produce.
///
/// The structural rewrites of the arch NAME are the fallback, and they are NOT
/// dead code: five checked-in configs declare no `model_type`, so
/// `compiled_variants` keys them by directory name, and `qwen2-5-vl` matches
/// zero repos while `qwen2_5_vl` matches plenty. Without this the `-`→`_`
/// rewrite that recovers them, that config's repos would silently vanish from
/// completion. The fallback costs up to three counting queries, so it only runs
/// when the free answer came back empty.
fn hub_tag_for(model_type: &str, arch: &str, cache_dir: &Path) -> String {
    if !resolve(&[model_type], cache_dir).is_empty() {
        return model_type.to_string();
    }
    resolve_arch_tag(arch, cache_dir)
}

/// `<target-dir>/hf-registry-cache` — derived from `OUT_DIR`
/// (`<target-dir>/<profile>/build/<pkg>-<hash>/out`, so four levels up), NOT by
/// climbing to the repo root and appending `target`: `CARGO_TARGET_DIR` and
/// `--target-dir` move the build directory out of the checkout entirely, and a
/// cache written to a stale guess is a cache nobody ever reads.
fn cache_dir() -> PathBuf {
    let out_dir =
        PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is set for build scripts"));
    out_dir
        .ancestors()
        .nth(4)
        .expect("OUT_DIR is <target>/<profile>/build/<pkg>/out")
        .join("hf-registry-cache")
}

/// Cargo's own feature-name → env-var transform (mirrors
/// `crates/compiler/macros/src/config.rs`'s `feature_env_var`).
fn feature_enabled(feature: &str) -> bool {
    std::env::var(format!(
        "CARGO_FEATURE_{}",
        feature.to_uppercase().replace('-', "_")
    ))
    .is_ok()
}

/// Whether this arch's `<stem>`-scoped config is actually part of THIS
/// build — a bare `<stem>` feature, this arch's own bare `<arch>` feature
/// (widens to every config in it), or the crate-wide `all`. Doesn't
/// reproduce the vision-arch stem/text-only collision table in
/// `config.rs` (a handful of shared-checkpoint vision stems) — those may
/// occasionally over/under-include here; every plain decoder arch (the
/// large majority) resolves exactly.
fn stem_compiled(stem: &str, arch: &str) -> bool {
    feature_enabled(stem) || feature_enabled(arch) || feature_enabled("all")
}

/// This arch's compiled configs grouped as `model_type -> {shape}` — scoped to
/// configs whose `<stem>` feature is actually part of THIS build, not every
/// config checked into the arch's directory (an arch dir holds every
/// size/variant; only some are compiled). Skips
/// `quantizations.json`/`weights.json` (not model configs).
///
/// Keyed by `model_type` because that field IS the Hub's own architecture-family
/// tag, and one scratchy arch directory can hold configs that declare different
/// ones: `configs/gemma4/` has `gemma-4-31b-it.json` (`model_type: gemma4`)
/// alongside `gemma-4-12b-it.json` (`model_type: gemma4_unified`), and the Hub
/// tags matching repos accordingly — `mlx-community/gemma-4-12B-it-4bit` carries
/// `gemma4_unified` and no `gemma4` tag at all. A single tag per arch therefore
/// cannot see every compiled variant's repos.
///
/// Grouping rather than unioning also keeps shapes from cross-matching: a
/// `gemma4_unified` candidate is checked only against `gemma4_unified` shapes,
/// never against the 31B's.
fn compiled_variants(arch: &str, configs_dir: &Path) -> BTreeMap<String, BTreeSet<Shape>> {
    let mut variants: BTreeMap<String, BTreeSet<Shape>> = BTreeMap::new();
    let Ok(rd) = std::fs::read_dir(configs_dir) else {
        return variants;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if matches!(file_name, "quantizations.json" | "weights.json") {
            continue;
        }
        let stem = file_name
            .strip_suffix(".overrides.json")
            .or_else(|| file_name.strip_suffix(".json"))
            .unwrap_or(file_name);
        if !stem_compiled(stem, arch) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(json): Result<serde_json::Value, _> = serde_json::from_str(&text) else {
            continue;
        };
        let Some(shape) = shape_of(&json) else {
            continue;
        };
        // `model_type` is the Hub's own tag vocabulary, so it is the key. Five
        // checked-in configs omit the field entirely (one each under `gemma3`,
        // `llama`, `qwen2`, `qwen2-5-vl`, `qwen2-vl`); those fall back to the
        // arch directory name, which is a GUESS at a tag rather than a declared
        // one — `qwen2-5-vl` matches no repo at all, and `hub_tag_for` is what
        // recovers it. Grouping them under the directory name is still correct
        // here: it keeps their shapes together and distinct from the shapes of
        // siblings that DO declare a type.
        let group = json
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(arch)
            .to_string();
        variants.entry(group).or_default().insert(shape);
    }
    variants
}

/// Whether a Hub candidate repo actually matches this build: its own
/// `config.json` shape (`hidden_size`/`num_hidden_layers`) must match one of
/// this arch's compiled shapes (skipped if extraction found no compiled
/// shape at all — an extraction gap, not grounds to reject everything), AND
/// its own quantization block (`quantization_config`, or MLX's `quantization`)
/// must state everything one compiled quant preset's `quantization_config`
/// states ([`states`]) — a dense build requires the candidate to have NO
/// quantization block at all. Fetches (cache-first,
/// same TTL as the search queries)
/// `https://huggingface.co/<id>/raw/main/config.json` once for both checks.
/// Network/parse failure degrades to `false` (excluded) — a candidate we
/// can't verify is not one we can promise `scr chat`/`scr serve` will load.
fn verify(
    id: &str,
    compiled_shapes: &BTreeSet<Shape>,
    allowed_quants: &[serde_json::Value],
    config_cache_dir: &Path,
) -> Verdict {
    let cache_path = config_cache_dir.join(format!("{}.json", sanitize(id)));

    let cached_text = std::fs::read_to_string(&cache_path).ok();
    let is_fresh = cached_text
        .as_deref()
        .and_then(|_| std::fs::metadata(&cache_path).ok())
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.elapsed().ok())
        .map(|age| age < CACHE_TTL)
        .unwrap_or(false);

    let text = if is_fresh {
        cached_text
    } else {
        match fetch(id, "config.json") {
            Ok(t) => {
                let _ = std::fs::write(&cache_path, &t);
                Some(t)
            }
            // Not cached either: a gated repo is never written to the cache, so a
            // later build with a token reads it afresh.
            Err(Fetch::Gated) if cached_text.is_none() => return Verdict::Gated,
            Err(_) => cached_text,
        }
    };

    let Some(text) = text else {
        return Verdict::NotLoadable;
    };
    let Ok(json): Result<serde_json::Value, _> = serde_json::from_str(&text) else {
        return Verdict::NotLoadable;
    };

    if !compiled_shapes.is_empty() && !shape_of(&json).is_some_and(|s| compiled_shapes.contains(&s))
    {
        return Verdict::NotLoadable;
    }

    let candidate = json
        .get("quantization_config")
        .or_else(|| json.get("quantization"));
    let loadable = match (candidate, allowed_quants.is_empty()) {
        // Dense build (no quant preset enabled): only a candidate with NO
        // quantization_config at all is something this build can load.
        (None, true) => true,
        (None, false) => false,
        (Some(_), true) => false,
        (Some(c), false) => allowed_quants.iter().any(|a| states(c, a)),
    };
    if loadable {
        Verdict::Loadable
    } else {
        Verdict::NotLoadable
    }
}

/// Each enabled quant preset's own `quantization_config`
/// (`crates/models/quantization/presets/<preset>.json` — the SAME file
/// `scratchy-quantizations` ships): the block a checkpoint of that preset states.
/// Empty for a dense/bf16 build (no quant preset enabled).
fn compiled_quant_fingerprints(
    enabled_quant_presets: &BTreeSet<String>,
    repo_root: &Path,
) -> Vec<serde_json::Value> {
    let presets_dir = repo_root
        .join("crates")
        .join("models")
        .join("quantization")
        .join("presets");
    enabled_quant_presets
        .iter()
        .filter_map(|preset| {
            let text = std::fs::read_to_string(presets_dir.join(format!("{preset}.json"))).ok()?;
            let json: serde_json::Value = serde_json::from_str(&text).ok()?;
            json.get("quantization_config").cloned()
        })
        .collect()
}

/// Whether `have` states everything `want` does: every key of an object `want`, at a value
/// `have` states in turn; any other value, equal.
fn states(have: &serde_json::Value, want: &serde_json::Value) -> bool {
    match (have, want) {
        (serde_json::Value::Object(have), serde_json::Value::Object(want)) => want
            .iter()
            .all(|(k, w)| have.get(k).is_some_and(|h| states(h, w))),
        _ => have == want,
    }
}

/// Why a repository's file could not be read.
enum Fetch {
    /// 401/403: a gated repo, whose license this build's token (if any) has not
    /// accepted.
    Gated,
    /// Anything else: the network, the Hub, or a body that isn't text.
    Failed,
}

/// The agents below take the tree's one client-TLS door (scratchy-tls): ureq
/// is built rustls-no-provider, so a bare `ureq::get` one-shot
/// would panic — it has no provider to fall back to.
///
/// Bounded, because this runs in a BUILD SCRIPT that default CLI builds
/// execute: a host that drops outgoing traffic must not stall the build —
/// ureq's own defaults are no timeouts at all, and a black-holed connect or a
/// connection that never answers would hang every one of the ~100+ requests a
/// scope resolves (measured: 114 s for a cold no-network granite check before
/// these timeouts existed). Three seconds to connect, ten per read; the
/// one-strike breaker ([`NETWORK_DOWN`]) is what keeps the TOTAL no-network
/// cost at one failed connect, not one per request.
///
/// One for the whole build, whose requests then share its connections.
fn agent() -> &'static ureq::Agent {
    static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
        scratchy_tls::agent_config()
            .timeout_connect(Some(Duration::from_secs(3)))
            .timeout_per_read(Some(Duration::from_secs(10)))
            .build()
            .into()
    });
    &AGENT
}

/// Set by the first request that fails on the network — a transport failure
/// ([`hub_unreachable`]), never a status code: a 401/403 is a healthy Hub
/// refusing a gated repo, a 429 is one rate-limiting a big verify sweep, and
/// neither says the network is down. Once tripped, every later request in
/// THIS build returns immediately and the callers'
/// fall-back-to-cache-or-empty degradation takes over: a build without
/// internet pays ONE connect timeout, not a stall per request.
static NETWORK_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn network_down() -> bool {
    NETWORK_DOWN.load(std::sync::atomic::Ordering::Relaxed)
}

fn mark_network_down() {
    NETWORK_DOWN.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the failure is the NETWORK's, not the Hub's: only a transport
/// failure — an I/O error, a hit timeout (`Error::Timeout`, which ureq
/// keeps apart from `Io`), or a hostname that won't resolve — trips the
/// breaker. A status code is a healthy Hub ANSWERING and must not: the
/// verify sweep's ~100 `config.json` requests are routinely rate-limited
/// (429), and a breaker that read those as a dead network silently emptied
/// the whole registry on a fully networked build.
fn hub_unreachable(e: &ureq::Error) -> bool {
    matches!(
        e,
        ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::HostNotFound
    )
}

/// Where `file` of a repo is had: `resolve` and not `raw`, which answers for a
/// large file with where it is kept.
fn resolve_url(id: &str, file: &str) -> String {
    format!("https://huggingface.co/{id}/resolve/main/{file}")
}

/// `request` as the builder, if `HF_TOKEN` says who that is.
fn authorized(request: ureq::RequestBuilder<WithoutBody>) -> ureq::RequestBuilder<WithoutBody> {
    match std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()) {
        Some(token) => request.header("Authorization", format!("Bearer {token}")),
        None => request,
    }
}

/// The response to `request`, or why there is none: nothing, if the network is
/// known to be down and it was not made.
fn call(
    request: ureq::RequestBuilder<WithoutBody>,
) -> Result<ureq::http::Response<ureq::Body>, Option<ureq::Error>> {
    if network_down() {
        return Err(None);
    }
    request.call().map_err(|e| {
        if hub_unreachable(&e) {
            mark_network_down();
        }
        Some(e)
    })
}

/// Fetches with `HF_TOKEN` (same env var `hf-hub-downloader` reads at
/// runtime) when set — without it, a gated repo (e.g. `meta-llama/*`, which
/// requires accepting a license) 401s and its shape can't be verified, so
/// it's excluded even though `scr chat`/`scr serve` would load it fine once
/// the user authenticates; [`resolve_hf_registry`] counts those aloud. With
/// the builder's own token (already required to download those checkpoints at
/// all), the same gate that's already been cleared for real usage is cleared
/// here too.
fn fetch(id: &str, file: &str) -> Result<String, Fetch> {
    let request = authorized(agent().get(resolve_url(id, file)));
    let res = call(request).map_err(|e| match e {
        Some(ureq::Error::StatusCode(401 | 403)) => Fetch::Gated,
        _ => Fetch::Failed,
    })?;
    let mut body = String::new();
    match std::io::Read::read_to_string(&mut res.into_body().into_reader(), &mut body) {
        Ok(_) => Ok(body),
        Err(_) => {
            mark_network_down();
            Err(Fetch::Failed)
        }
    }
}

/// The decoder's own shape.
///
/// Every field is read from ONE scope, resolved by [`decoder_scope`]. Reading
/// them independently with a whole-tree search is what the first version did,
/// and it silently mixed towers: `gemma-4-12b-it.json` has no top-level
/// `hidden_size`, and its sibling sub-configs sort `audio_config` (hidden 640,
/// no layers) before `text_config` (hidden 3840, 48 layers) — so the "shape"
/// came out as the audio encoder's width paired with the decoder's depth.
///
/// That was self-cancelling as long as candidate configs nested identically,
/// which is why it went unnoticed. It breaks the moment one side omits a tower —
/// a text-only MLX conversion of a multimodal checkpoint — and then a loadable
/// model is rejected for a shape neither side actually declares.
fn shape_of(json: &serde_json::Value) -> Option<Shape> {
    let scope = decoder_scope(json);
    Some((
        find_number(scope, "hidden_size")?,
        find_number(scope, "num_hidden_layers")?,
        find_number(scope, "num_experts").or_else(|| find_number(scope, "num_local_experts")),
    ))
}

/// The sub-object describing the text decoder: the top level when it carries the
/// decoder's own fields, else the conventional wrapper key that does.
///
/// Multimodal/unified configs put the decoder under `text_config` and put
/// unrelated encoders in siblings (`audio_config`, `vision_config`), so the
/// wrapper must be resolved BEFORE any field lookup. Falls back to the whole
/// document, which leaves [`find_number`]'s tree walk as the last resort for a
/// layout not covered here.
fn decoder_scope(json: &serde_json::Value) -> &serde_json::Value {
    if json.get("hidden_size").and_then(|v| v.as_i64()).is_some() {
        return json;
    }
    for key in ["text_config", "language_model", "llm_config", "decoder"] {
        if let Some(inner) = json.get(key) {
            // Only accept a wrapper that really holds the decoder's width;
            // otherwise keep looking rather than locking onto an empty stub.
            if find_number(inner, "hidden_size").is_some() {
                return inner;
            }
        }
    }
    json
}

/// Depth-first search for the first `key` anywhere in the JSON tree with an
/// integer value — text configs commonly nest the decoder's own fields
/// under `text_config` (multimodal wrapper configs), so a flat top-level
/// lookup misses exactly the models that need this check most.
fn find_number(json: &serde_json::Value, key: &str) -> Option<i64> {
    match json {
        serde_json::Value::Object(map) => {
            if let Some(v) = map.get(key).and_then(|v| v.as_i64()) {
                return Some(v);
            }
            map.values().find_map(|v| find_number(v, key))
        }
        serde_json::Value::Array(arr) => arr.iter().find_map(|v| find_number(v, key)),
        _ => None,
    }
}

/// The Hub's own tag vocabulary for a compound arch identifier is
/// inconsistent (`qwen2_moe` — underscore — matches hundreds of repos,
/// `qwen2-moe` matches one; `gemma4-moe` has no separate MoE tag at all —
/// the whole family is just tagged `gemma4`). Rather than hardcode each
/// arch's quirk, try purely STRUCTURAL rewrites of the identifier itself
/// (verbatim, `-`→`_`, trailing `-<suffix>` dropped) and keep whichever
/// candidate matches the MOST repos — a lone coincidental match (e.g.
/// `gemma4-moe` matching exactly one unrelated repo) must not shadow a
/// broader, more useful tag (`gemma4`). Falls back to the arch name
/// verbatim (an honest empty result) if every rewrite matches nothing.
fn resolve_arch_tag(arch: &str, cache_dir: &Path) -> String {
    let mut candidates = vec![arch.to_string(), arch.replace('-', "_")];
    if let Some((base, _suffix)) = arch.rsplit_once('-') {
        candidates.push(base.to_string());
    }
    candidates.dedup();

    candidates
        .into_iter()
        .max_by_key(|candidate| resolve(&[candidate], cache_dir).len())
        .unwrap_or_else(|| arch.to_string())
}

/// One `filter=` tag combination's ids with their download counts: fresh cache
/// hit, or a Hub query (falling back to stale cache, then to empty, on any
/// failure).
fn resolve(tags: &[&str], cache_dir: &Path) -> Vec<Ranked> {
    let cache_path = cache_dir.join(format!("{}.json", sanitize(&tags.join("+"))));

    let cached = std::fs::read_to_string(&cache_path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());

    if let Some(json) = &cached {
        let fresh = json
            .get("fetched_at")
            .and_then(|v| v.as_u64())
            .map(|t| now_secs().saturating_sub(t) < CACHE_TTL.as_secs())
            .unwrap_or(false);
        // A cache from before the counts were kept has no `ranked` list: stale.
        if fresh && json.get("ranked").is_some() {
            return ranked_from_cache_json(json);
        }
    }

    match query_hub(tags) {
        Some(ids) => {
            write_cache(&cache_path, &ids);
            ids
        }
        None => cached
            .as_ref()
            .map(ranked_from_cache_json)
            .unwrap_or_default(),
    }
}

/// The `ranked` `[id, downloads]` pairs a cache file holds, or, from a file
/// written before the counts were kept, its `ids` at no downloads.
fn ranked_from_cache_json(json: &serde_json::Value) -> Vec<Ranked> {
    if let Some(pairs) = json.get("ranked").and_then(|v| v.as_array()) {
        return pairs
            .iter()
            .filter_map(|p| {
                Some(Ranked {
                    id: p.get(0)?.as_str()?.to_string(),
                    downloads: p.get(1)?.as_u64()?,
                })
            })
            .collect();
    }
    json.get("ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(|id| Ranked {
                    id: id.to_string(),
                    downloads: 0,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn write_cache(cache_path: &Path, ranked: &[Ranked]) {
    let pairs: Vec<serde_json::Value> = (ranked.iter())
        .map(|r| serde_json::json!([r.id, r.downloads]))
        .collect();
    let json = serde_json::json!({
        "fetched_at": now_secs(),
        "ranked": pairs,
    });
    let _ = std::fs::write(cache_path, json.to_string());
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Filename-safes a tag combination for the cache path. Must be injective on
/// the inputs this module actually produces — critically, preserving `-` vs
/// `_` distinctly (they're DIFFERENT candidate tags in `resolve_arch_tag`;
/// collapsing both to one character makes two distinct queries collide on
/// one cache file, silently returning one candidate's stale result for the
/// other — exactly the bug this module used to have).
fn sanitize(tag: &str) -> String {
    tag.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '.'
            }
        })
        .collect()
}

/// `GET https://huggingface.co/api/models?filter=<tag1>&filter=<tag2>&...`,
/// returning the repo ids matching every given tag (the Hub ANDs repeated
/// `filter=` params) with their download counts, most downloaded first.
/// `None` on any network/parse failure — the caller falls back to cache.
fn query_hub(tags: &[&str]) -> Option<Vec<Ranked>> {
    let filters: String = tags
        .iter()
        .map(|t| format!("filter={}", urlencoding_minimal(t)))
        .collect::<Vec<_>>()
        .join("&");
    let url = format!(
        "https://huggingface.co/api/models?{filters}&sort=downloads&direction=-1&limit=200"
    );
    let res = call(agent().get(&url)).ok()?;
    let mut body = String::new();
    if std::io::Read::read_to_string(&mut res.into_body().into_reader(), &mut body).is_err() {
        mark_network_down();
        return None;
    }
    let json: serde_json::Value = serde_json::from_str(&body).ok()?;
    let arr = json.as_array()?;
    Some(
        arr.iter()
            .filter_map(|entry| {
                Some(Ranked {
                    id: entry.get("id")?.as_str()?.to_string(),
                    downloads: entry.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
                })
            })
            .collect(),
    )
}

/// Percent-encodes only what a Hub tag can actually contain (alphanumerics,
/// `-`/`_`/`.`) — not a general-purpose URL encoder, scoped to this call site.
fn urlencoding_minimal(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c.to_string()
            } else {
                format!("%{:02X}", c as u32)
            }
        })
        .collect()
}
