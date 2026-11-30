// SPDX-License-Identifier: Apache-2.0
//! The network half of [`Hub::resolve`]: what the cache lacks, fetched from the Hub, with
//! progress.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use hf_hub_downloader::{self as hfdl, Progress};
use tracing::info;

use scratchy_core_model::weight::{SafeTensorsIndex, unindexed_shards};

use crate::bar::{Bar, Bars};
use crate::{
    CONFIG, DownloadError, DownloadObserver, Gguf, GgufChoice, Hub, SHARD_INDEX, SINGLE_FILE,
    choose_gguf, complete, gguf_choice, sidecar,
};

/// Attempts per file before giving up, including the first.
///
/// The budget is per FILE, shared across every range that file is split
/// into, so this is five for the whole download rather than five each.
/// Retries are cheap: a range restarts from the offset its resume log
/// recorded, so a reset costs the bytes since the last checkpoint and never
/// re-fetches completed ones.
const RETRIES: usize = 5;

/// Shards downloading at once.
///
/// These MULTIPLY with the ranges each download splits itself into. The
/// client's own permit cap (`max_concurrency`, 8) bounds the product and
/// shares it round-robin between the shards asking, so eight shards move
/// together at a connection each rather than one at a time at eight — while
/// a single-file model spends the whole budget on ranges within that file.
const SHARDS_AT_ONCE: usize = 8;

/// Gemma-4 (HF transformers#45205) ships its chat template as a standalone
/// sibling file rather than inside `tokenizer_config.json`; most repos have
/// none.
const CHAT_TEMPLATE: &str = "chat_template.jinja";

impl Hub {
    /// Access with `token` for gated repos, drawing download progress as stderr bars.
    pub fn with_token(token: Option<String>) -> Self {
        Self {
            token,
            observer: None,
        }
    }

    /// Fetch `repo_id` into the Hub cache, and return where it landed: the
    /// snapshot directory for safetensors weights, or the `.gguf` itself.
    ///
    /// Cache-first throughout. A model whose every weight file is already on
    /// disk is answered without touching the network, and an interrupted one
    /// resumes. Weights report their progress — to `observer` when a caller owns
    /// the terminal, as stderr bars otherwise; config and tokenizer files are
    /// too small to report at all.
    pub fn resolve(&self, repo_id: &str, gguf: Gguf<'_>) -> Result<PathBuf, DownloadError> {
        let client = hfdl::Client::builder()
            .retries(RETRIES)
            .token(self.token.clone())
            .build();
        let repo = client.model(repo_id);
        let display = Display::new(self.observer.clone());

        if let Gguf::Auto = gguf
            && let Some(dir) = fully_cached(&repo)
        {
            // Backfills the template for caches pulled before it was part of the
            // download set. One network fetch, ever: after it the cache holds the
            // file or the Hub's 404 for it, and most repos have no such file.
            let _ = repo.get(CHAT_TEMPLATE);
            return Ok(dir);
        }

        info!("Downloading model from HuggingFace Hub: {repo_id}");

        if let Some(file) = gguf_to_fetch(&repo, repo_id, gguf) {
            info!("Downloading GGUF file: {file}");
            let path = repo
                .download(&file, &mut display.sink(&file))
                .map_err(failed(repo_id, &file))?;
            fetch_tokenizer(&repo);
            return Ok(path);
        }

        let config = repo.get(CONFIG).map_err(failed(repo_id, CONFIG))?;
        let dir = config
            .parent()
            .expect("a snapshot file sits in its snapshot directory")
            .to_path_buf();
        fetch_tokenizer(&repo);

        // "This repo has no single-file weights" and "the single-file download
        // failed" are different facts, and only the first means we should go
        // looking for shards. Branching on the typed `NotFound` keeps a network
        // error, a full disk or a bad digest from being reported as "no
        // safetensors weights found" — the one cause they are not.
        match repo.download(SINGLE_FILE, &mut display.sink(SINGLE_FILE)) {
            Ok(_) => {
                let files: Vec<String> = sidecar(&dir).into_iter().collect();
                download_shards(&repo, repo_id, &files, &dir, &display)?;
                return Ok(dir);
            }
            Err(e) if e.is_not_found() => {}
            Err(e) => return Err(failed(repo_id, SINGLE_FILE)(e)),
        }
        let shards = match repo.get(SHARD_INDEX) {
            Ok(index) => {
                let index =
                    SafeTensorsIndex::from_file(index).map_err(|source| DownloadError::Index {
                        repo: repo_id.to_string(),
                        source,
                    })?;
                // Fail fast on a full disk rather than starting a doomed multi-GB
                // download (and burning the downloader's retry budget on ENOSPC,
                // which never recovers). A disk-full download is what leaves the
                // partial cache `fully_cached` detects and resumes.
                index
                    .ensure_disk_space(&dir)
                    .map_err(|source| DownloadError::DiskSpace {
                        repo: repo_id.to_string(),
                        source,
                    })?;
                index.shard_files()
            }
            // Some repos (ibm-granite/granite-4.2-30b-q4-mlx) ship
            // `model-NNNNN-of-MMMMM.safetensors` shards with no index.
            Err(e) if e.is_not_found() => {
                let files = repo
                    .files()
                    .map_err(failed(repo_id, "the repo's file list"))?;
                let shards = unindexed_shards(files);
                if shards.is_empty() {
                    return Err(DownloadError::NoWeights {
                        repo: repo_id.to_string(),
                    });
                }
                shards
            }
            Err(e) => return Err(failed(repo_id, SHARD_INDEX)(e)),
        };
        let files: Vec<String> = shards.into_iter().chain(sidecar(&dir)).collect();
        download_shards(&repo, repo_id, &files, &dir, &display)?;
        Ok(dir)
    }
}

fn failed<'a>(repo: &'a str, file: &'a str) -> impl FnOnce(hfdl::Error) -> DownloadError + 'a {
    move |source| DownloadError::Fetch {
        repo: repo.to_string(),
        file: file.to_string(),
        source: Box::new(source),
    }
}

/// The snapshot directory, when the model is already wholly on disk — found
/// without any network I/O, which would otherwise spend ~100ms on a TLS
/// handshake and a probe for a model already here.
fn fully_cached(repo: &hfdl::Repo<'_>) -> Option<PathBuf> {
    let config = repo.cached(CONFIG)?;
    // `config.json` being present is NOT proof the model is: an interrupted
    // pull commonly leaves config and index on disk but only some shards.
    // Handed that directory, the weight loader dies deep in `mmap` with a
    // bare "No such file or directory" — so check, and resume if short.
    let Some(dir) = complete(&config) else {
        info!(
            "Cached model {} is incomplete (missing weight shards); resuming download",
            config.parent()?.display()
        );
        return None;
    };
    info!(
        "Using cached model: {} (HF cache, no network)",
        dir.display()
    );
    Some(dir)
}

fn gguf_to_fetch(repo: &hfdl::Repo<'_>, repo_id: &str, gguf: Gguf<'_>) -> Option<String> {
    match gguf_choice(repo_id, gguf) {
        GgufChoice::Safetensors => None,
        GgufChoice::File(file) => Some(file.to_string()),
        GgufChoice::Pick(wanted) => choose_gguf(repo.files().ok()?, wanted),
    }
}

/// Best effort: a model still loads without them.
fn fetch_tokenizer(repo: &hfdl::Repo<'_>) {
    let _ = repo.get("tokenizer.json");
    let _ = repo.get("tokenizer_config.json");
    let _ = repo.get(CHAT_TEMPLATE);
}

fn download_shards(
    repo: &hfdl::Repo<'_>,
    repo_id: &str,
    shards: &[String],
    dir: &Path,
    display: &Display,
) -> Result<(), DownloadError> {
    let needed: Vec<&String> = shards
        .iter()
        .filter(|shard| !dir.join(shard).exists())
        .collect();

    if needed.is_empty() {
        info!("All {} shard files already cached", shards.len());
        return Ok(());
    }
    info!(
        "Downloading {} of {} shard files (up to {SHARDS_AT_ONCE} in parallel)",
        needed.len(),
        shards.len()
    );

    // A window, not batches: the next shard starts as soon as any one
    // finishes, rather than when the slowest of the last eight does.
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let worker = || {
        while !stop.load(Ordering::Relaxed) {
            let Some(shard) = needed.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            if let Err(e) = repo.download(shard, &mut display.sink(shard)) {
                stop.store(true, Ordering::Relaxed);
                return Err(failed(repo_id, shard)(e));
            }
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let running: Vec<_> = (0..SHARDS_AT_ONCE.min(needed.len()))
            .map(|_| s.spawn(worker))
            .collect();
        running.into_iter().try_for_each(|worker| {
            worker
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    })
}

/// Where download progress is drawn.
enum Display {
    /// A caller that owns the terminal — the TUI — draws it from here, and
    /// nothing is written to stderr under its alt-screen.
    Observer(Arc<dyn DownloadObserver>),
    Bars(Bars),
}

impl Display {
    fn new(observer: Option<Arc<dyn DownloadObserver>>) -> Self {
        observer.map_or_else(|| Display::Bars(Bars::default()), Display::Observer)
    }

    fn sink(&self, file: &str) -> Sink {
        match self {
            Display::Observer(observer) => Sink::Observed {
                observer: observer.clone(),
                file: file.to_string(),
            },
            Display::Bars(bars) => Sink::Bar(bars.bar()),
        }
    }
}

/// One file's progress, wherever the [`Display`] sends it.
enum Sink {
    Bar(Bar),
    Observed {
        observer: Arc<dyn DownloadObserver>,
        file: String,
    },
}

impl Progress for Sink {
    fn init(&mut self, total: u64, filename: &str) {
        match self {
            Sink::Bar(bar) => bar.init(total, filename),
            Sink::Observed { observer, file } => observer.on_start(file, total as usize),
        }
    }

    fn resumed(&mut self, bytes: u64) {
        match self {
            Sink::Bar(bar) => bar.resumed(bytes),
            Sink::Observed { observer, file } => observer.on_advance(file, bytes as usize),
        }
    }

    fn update(&mut self, delta: u64) {
        match self {
            Sink::Bar(bar) => bar.update(delta),
            Sink::Observed { observer, file } => observer.on_advance(file, delta as usize),
        }
    }

    fn finish(&mut self) {
        match self {
            Sink::Bar(bar) => bar.finish(),
            Sink::Observed { observer, file } => observer.on_finish(file),
        }
    }
}
