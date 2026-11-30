// SPDX-License-Identifier: Apache-2.0
//! A model from the HuggingFace Hub, as a local snapshot in the HF cache.
//!
//! [`Hub::resolve`] is the one routine for it — `scr model pull` and the engine's
//! `resolve_model_path` both call it. It answers from the cache first. With the `fetch` feature
//! it downloads what the cache lacks, so which files a model needs, the order they are fetched
//! in, and how their progress is drawn are decided once. Without `fetch` this crate compiles no
//! HTTP or TLS stack, and a model must already be in the cache.

#[cfg(feature = "fetch")]
mod bar;
#[cfg(feature = "fetch")]
mod fetch;

use std::path::{Path, PathBuf};
#[cfg(feature = "fetch")]
use std::sync::Arc;

#[cfg(not(feature = "fetch"))]
use hf_hub_downloader::{MAIN, cache};
use tracing::warn;

use scratchy_core_model::weight::{SafeTensorsIndex, unindexed_shards_in};

const CONFIG: &str = "config.json";
const SINGLE_FILE: &str = "model.safetensors";
const SHARD_INDEX: &str = "model.safetensors.index.json";

/// Quantisations picked, in this order, when a GGUF repo is fetched without
/// saying which of its files to take.
const DEFAULT_GGUF: [&str; 5] = ["Q4_K_M", "Q4_K_S", "Q4_K", "Q4_0", "Q8_0"];

/// Which `.gguf`, if any, is fetched in place of safetensors weights.
#[derive(Debug, Clone, Copy)]
pub enum Gguf<'a> {
    /// This file of the repo, by name.
    File(&'a str),
    /// The repo's `.gguf` whose name contains this quantisation
    /// (case-insensitive), or the default pick if none does.
    Matching(&'a str),
    /// The default pick, but only from a repo whose id says it is GGUF; any
    /// other repo is fetched as safetensors.
    Auto,
}

/// What fetching a model from the Hub takes besides its id: a token for gated repos, and where
/// weight-download progress is drawn. [`Hub::resolve`] resolves a model id with it.
///
/// Its fields exist only with `fetch`: a build with no network half takes no token, so none can
/// be given to it and quietly ignored.
#[derive(Debug, Clone, Default)]
pub struct Hub {
    /// HuggingFace token for gated repos.
    #[cfg(feature = "fetch")]
    pub token: Option<String>,
    /// Where weight-download progress goes: a caller that owns the terminal (the TUI) draws it
    /// itself; `None` draws stderr bars.
    #[cfg(feature = "fetch")]
    pub observer: Option<Arc<dyn DownloadObserver>>,
}

/// Sink for byte-level model-download progress, so a caller that owns the
/// terminal (the ratatui TUI) can render its own progress instead of letting
/// the default `indicatif` bars draw to stderr over its alt-screen.
///
/// Methods are called from the parallel download threads (up to eight files
/// at a time), keyed by filename — implementors must be internally
/// synchronized. The `Debug` supertrait lets one sit inside the `#[derive(Debug)]`
/// [`Hub`].
pub trait DownloadObserver: Send + Sync + std::fmt::Debug {
    /// A shard's download started; `total_bytes` is its full size.
    fn on_start(&self, shard: &str, total_bytes: usize);
    /// `delta_bytes` more bytes of `shard` have landed on disk.
    fn on_advance(&self, shard: &str, delta_bytes: usize);
    /// `shard` finished downloading.
    fn on_finish(&self, shard: &str);
}

/// Why a model could not be resolved.
#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    #[cfg(feature = "fetch")]
    #[error("failed to download {file} for {repo}: {source}")]
    Fetch {
        repo: String,
        file: String,
        #[source]
        source: Box<hf_hub_downloader::Error>,
    },

    #[cfg(feature = "fetch")]
    #[error("failed to parse the shard index of {repo}: {source}")]
    Index {
        repo: String,
        #[source]
        source: scratchy_core_model::ModelError,
    },

    #[cfg(feature = "fetch")]
    #[error("cannot download {repo}: {source}")]
    DiskSpace {
        repo: String,
        #[source]
        source: scratchy_core_model::weight::DiskSpaceError,
    },

    /// The Hub reported neither weights layout present.
    #[cfg(feature = "fetch")]
    #[error(
        "no safetensors weights found for {repo} \
         (no model.safetensors, model.safetensors.index.json or model-*-of-*.safetensors)"
    )]
    NoWeights { repo: String },

    /// The cache does not hold the model whole, and this build has no network half to fetch it.
    #[cfg(not(feature = "fetch"))]
    #[error(
        "{repo} is not wholly in the local HuggingFace cache, and this build cannot download it \
         (it was built without the `fetch` feature): pass a local path, or pull the model with a \
         `fetch` build"
    )]
    NotCached { repo: String },
}

#[cfg(not(feature = "fetch"))]
impl Hub {
    /// `repo_id`'s snapshot in the Hub cache: the snapshot directory for safetensors weights, or
    /// the `.gguf` itself — found without the network, since this build has none.
    pub fn resolve(&self, repo_id: &str, gguf: Gguf<'_>) -> Result<PathBuf, DownloadError> {
        cached(&cache::default_root(), repo_id, gguf).ok_or_else(|| DownloadError::NotCached {
            repo: repo_id.to_string(),
        })
    }
}

/// [`Hub::resolve`]'s answer from the cache under `root`, when it holds the model whole.
#[cfg(not(feature = "fetch"))]
fn cached(root: &Path, repo_id: &str, gguf: Gguf<'_>) -> Option<PathBuf> {
    match gguf_choice(repo_id, gguf) {
        GgufChoice::Safetensors => {
            cache::cached_path(root, repo_id, MAIN, CONFIG).and_then(|config| complete(&config))
        }
        GgufChoice::File(file) => cache::cached_path(root, repo_id, MAIN, file),
        GgufChoice::Pick(wanted) => cached_pick(root, repo_id, wanted),
    }
}

/// The `.gguf` among the cached snapshot's files that [`choose_gguf`] picks.
#[cfg(not(feature = "fetch"))]
fn cached_pick(root: &Path, repo_id: &str, wanted: Option<&str>) -> Option<PathBuf> {
    let repo = cache::repo_dir(root, repo_id);
    let commit = std::fs::read_to_string(cache::ref_path(&repo, MAIN)).ok()?;
    let files = std::fs::read_dir(cache::snapshot_path(&repo, commit.trim(), ""))
        .ok()?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect();
    let file = choose_gguf(files, wanted)?;
    cache::cached_path(root, repo_id, MAIN, &file)
}

/// What a [`Gguf`] asks of a repo.
enum GgufChoice<'a> {
    /// Its safetensors weights.
    Safetensors,
    /// This `.gguf`, by name.
    File(&'a str),
    /// The `.gguf` [`choose_gguf`] picks from its files, matching this quantisation if given.
    Pick(Option<&'a str>),
}

fn gguf_choice<'a>(repo_id: &str, gguf: Gguf<'a>) -> GgufChoice<'a> {
    match gguf {
        Gguf::File(file) => GgufChoice::File(file),
        Gguf::Matching(quant) => GgufChoice::Pick(Some(quant)),
        Gguf::Auto if repo_id.to_ascii_uppercase().contains("GGUF") => GgufChoice::Pick(None),
        Gguf::Auto => GgufChoice::Safetensors,
    }
}

/// The weight file the snapshot's `config.json` names beside its shards
/// ([`scratchy_core_model::weight::HfModelConfig::sidecar_file`]): the shard index does not list it, so a
/// model's weights are its shards and this file.
fn sidecar(dir: &Path) -> Option<String> {
    let config = scratchy_core_model::weight::HfModelConfig::from_dir(dir).ok()?;
    config.sidecar_file().map(str::to_string)
}

/// The snapshot directory a cached `config.json` sits in, when every weight file the model needs
/// is on disk beside it.
fn complete(config: &Path) -> Option<PathBuf> {
    let dir = config.parent()?.to_path_buf();
    weights_present(&dir).then_some(dir)
}

/// Returns true iff every safetensors weight file this model references
/// is present on disk in `dir`.
///
/// Safetensors-only by design — and that is the safe default for every
/// other format:
///   * The partial-cache crash is *structural* to multi-file safetensors
///     (config.json + index + N shards, where config can exist while some
///     shards are still missing). It is the only weights layout
///     `GpuWeights::from_dir` loads from a directory.
///   * GGUF is a single file that downloads to `.incomplete` and renames
///     atomically — it is wholly present or absent, never partial — and is
///     resolved as a file path, not via this dir fast path. Anything that
///     is not complete safetensors returns false here and falls through to
///     the cache-first, retrying download path. The only unsafe direction
///     would be a false *positive* (claiming complete when it is not), which
///     this never does for any format.
fn weights_present(dir: &Path) -> bool {
    let shards = dir.join(SINGLE_FILE).exists()
        || match SafeTensorsIndex::from_file(dir.join(SHARD_INDEX)) {
            Ok(index) => index
                .shard_files()
                .iter()
                .all(|shard| dir.join(shard).exists()),
            Err(_) => !unindexed_shards_in(dir).is_empty(),
        };
    shards && sidecar(dir).is_none_or(|file| dir.join(file).exists())
}

/// The `.gguf` among `files` to fetch: the one matching `wanted` if any
/// does, else the first of [`DEFAULT_GGUF`] present, else the first by name.
fn choose_gguf(files: Vec<String>, wanted: Option<&str>) -> Option<String> {
    let mut ggufs: Vec<String> = files.into_iter().filter(|f| f.ends_with(".gguf")).collect();
    if let Some(quant) = wanted {
        let upper = quant.to_ascii_uppercase();
        if let Some(file) = ggufs
            .iter()
            .find(|f| f.to_ascii_uppercase().contains(&upper))
        {
            return Some(file.clone());
        }
        if !ggufs.is_empty() {
            warn!("no GGUF file matching '{quant}' found, using default selection");
        }
    }
    for pattern in DEFAULT_GGUF {
        if let Some(file) = ggufs.iter().find(|f| f.contains(pattern)) {
            return Some(file.clone());
        }
    }
    ggufs.sort();
    (!ggufs.is_empty()).then(|| ggufs.swap_remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    /// `scr model pull --quantization` matched case-insensitively and the
    /// engine could not ask at all; both now come through here.
    #[test]
    fn a_named_quantisation_wins_over_the_default_pick() {
        let repo = files(&["m-Q4_K_M.gguf", "m-q8_0.gguf", "README.md"]);
        assert_eq!(
            choose_gguf(repo, Some("Q8_0")).as_deref(),
            Some("m-q8_0.gguf")
        );
    }

    #[test]
    fn an_unmatched_quantisation_falls_back_to_the_default_pick() {
        let repo = files(&["m-Q8_0.gguf", "m-Q4_K_S.gguf"]);
        assert_eq!(
            choose_gguf(repo, Some("IQ2_XS")).as_deref(),
            Some("m-Q4_K_S.gguf")
        );
    }

    #[test]
    fn the_default_pick_prefers_q4_k_m_then_the_first_by_name() {
        let preferred = files(&["m-Q8_0.gguf", "m-Q4_K_M.gguf"]);
        assert_eq!(
            choose_gguf(preferred, None).as_deref(),
            Some("m-Q4_K_M.gguf")
        );
        let unranked = files(&["m-F16.gguf", "m-BF16.gguf"]);
        assert_eq!(choose_gguf(unranked, None).as_deref(), Some("m-BF16.gguf"));
        assert_eq!(choose_gguf(files(&["config.json"]), Some("Q4_K_M")), None);
    }

    /// The fast path must never hand the loader a directory an interrupted
    /// pull left short of shards.
    #[test]
    fn a_cache_missing_a_shard_is_not_complete() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        assert!(!weights_present(path), "no weights at all");

        std::fs::write(
            path.join(SHARD_INDEX),
            r#"{"weight_map": {"a": "model-00001-of-00002.safetensors",
                               "b": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(path.join("model-00001-of-00002.safetensors"), b"").unwrap();
        assert!(!weights_present(path), "one of two shards");

        std::fs::write(path.join("model-00002-of-00002.safetensors"), b"").unwrap();
        assert!(weights_present(path), "both shards");
    }

    #[test]
    fn index_less_shards_are_complete_only_as_a_full_set() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model-00001-of-00002.safetensors"), b"").unwrap();
        assert!(!weights_present(dir.path()), "one of two shards");
        std::fs::write(dir.path().join("model-00002-of-00002.safetensors"), b"").unwrap();
        assert!(weights_present(dir.path()), "both shards");
    }

    #[test]
    fn a_single_file_model_is_complete_on_its_own() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(SINGLE_FILE), b"").unwrap();
        assert!(weights_present(dir.path()));
    }

    /// A cache laid out as the Hub client writes it: the `main` ref naming a commit, and a
    /// snapshot of `files` (empty) under it.
    #[cfg(not(feature = "fetch"))]
    fn snapshot(root: &Path, repo_id: &str, files: &[&str]) -> PathBuf {
        let repo = cache::repo_dir(root, repo_id);
        let main = cache::ref_path(&repo, MAIN);
        std::fs::create_dir_all(main.parent().unwrap()).unwrap();
        std::fs::write(main, "c0ffee").unwrap();
        let dir = cache::snapshot_path(&repo, "c0ffee", "");
        std::fs::create_dir_all(&dir).unwrap();
        for file in files {
            std::fs::write(dir.join(file), b"").unwrap();
        }
        dir
    }

    /// Without `fetch` a cached model still resolves, by the same rules the network half uses:
    /// safetensors only when complete, a GGUF by name or by the default pick.
    #[cfg(not(feature = "fetch"))]
    #[test]
    fn a_cached_model_resolves_without_the_network() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();

        let dir = snapshot(root, "org/model", &[CONFIG]);
        std::fs::write(
            dir.join(SHARD_INDEX),
            r#"{"weight_map": {"a": "model-00001-of-00002.safetensors",
                               "b": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), b"").unwrap();
        assert_eq!(
            cached(root, "org/model", Gguf::Auto),
            None,
            "one of two shards"
        );
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), b"").unwrap();
        assert_eq!(cached(root, "org/model", Gguf::Auto), Some(dir));

        let dir = snapshot(root, "org/model-GGUF", &["m-Q8_0.gguf", "m-Q4_K_M.gguf"]);
        assert_eq!(
            cached(root, "org/model-GGUF", Gguf::Auto),
            Some(dir.join("m-Q4_K_M.gguf"))
        );
        assert_eq!(
            cached(root, "org/model-GGUF", Gguf::Matching("q8_0")),
            Some(dir.join("m-Q8_0.gguf"))
        );
        assert_eq!(
            cached(root, "org/model-GGUF", Gguf::File("m-Q8_0.gguf")),
            Some(dir.join("m-Q8_0.gguf"))
        );
        assert_eq!(cached(root, "org/absent", Gguf::Auto), None);
    }

    /// A config naming a sidecar weight file (`mtp_file`) is complete only with it: its shards
    /// alone leave the head the file holds out, and serving would run the target without it.
    #[test]
    fn a_named_sidecar_is_part_of_the_weights() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(SINGLE_FILE), b"").unwrap();
        std::fs::write(
            dir.path().join(CONFIG),
            br#"{"mtp_file": "mtp.safetensors"}"#,
        )
        .unwrap();
        assert_eq!(sidecar(dir.path()).as_deref(), Some("mtp.safetensors"));
        assert!(
            !weights_present(dir.path()),
            "the shards without the sidecar"
        );
        std::fs::write(dir.path().join("mtp.safetensors"), b"").unwrap();
        assert!(weights_present(dir.path()), "the shards and the sidecar");
    }
}
