// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `model cache clean` — reclaim disk space from on-disk model caches.
//!
//! Scans the HuggingFace Hub cache (`~/.cache/huggingface/hub`, downloaded
//! checkpoints) — one entry per `models--org--name` directory.
//!
//! By default it removes entries not used in the last 30 days (`--days N`
//! overrides). `--nuke` ignores the age filter and targets everything;
//! `--force` skips the interactive y/N confirmation. This is pure
//! filesystem work, so the command is available on every build regardless
//! of which backend produced the caches.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::model::{format_size, hf_cache_dir};
use crate::args::{CacheCleanArgs, CacheInspectArgs, ListSort};

/// Seconds in a day.
const DAY_SECS: u64 = 86_400;

/// One removable cache item: a HF model directory.
struct CacheEntry {
    /// Human-readable identity, e.g. `meta-llama/Llama-3.2-1B`.
    label: String,
    /// Every path to delete for this entry.
    paths: Vec<PathBuf>,
    /// Total bytes the entry occupies on disk.
    size: u64,
    /// Most recent access-or-modify time across the entry's files — our
    /// "last used" proxy. `UNIX_EPOCH` means unknown (treated as ancient).
    last_used: SystemTime,
}

pub async fn run_cache_clean(args: CacheCleanArgs) -> anyhow::Result<()> {
    let now = SystemTime::now();

    let hf_root = hf_cache_dir();
    let hf = select_stale(scan_hf_cache(&hf_root), args.nuke, args.days, now);

    let count = hf.len();
    if count == 0 {
        if args.nuke {
            println!("No caches found. Nothing to remove.");
        } else {
            println!(
                "Nothing to clean — no cached items unused for {}+ days. \
                 Use --nuke to remove everything.",
                args.days
            );
        }
        return Ok(());
    }

    print_section("HuggingFace Hub cache", &hf_root, &hf, now);

    let total: u64 = hf.iter().map(|e| e.size).sum();
    println!("\n{count} item(s) to remove, {} total.", format_size(total));

    if !args.force {
        let prompt = if args.nuke {
            format!(
                "Remove ALL {count} cached item(s) and free {}?",
                format_size(total)
            )
        } else {
            format!(
                "Remove these {count} item(s) and free {}?",
                format_size(total)
            )
        };
        if !confirm(&prompt) {
            println!("Aborted. Nothing was removed.");
            return Ok(());
        }
    }

    let mut freed = 0u64;
    let mut removed = 0usize;
    for entry in &hf {
        match remove_entry(entry) {
            Ok(()) => {
                freed += entry.size;
                removed += 1;
            }
            Err(e) => eprintln!("warning: failed to remove {}: {e}", entry.label),
        }
    }

    println!("Freed {} across {removed} item(s).", format_size(freed));
    Ok(())
}

/// `scr model cache inspect` — read-only disk-consumption breakdown of the
/// cache. Reuses the scan + formatting logic from `clean`, but never
/// filters by age, prompts, or removes anything.
pub async fn run_cache_inspect(args: CacheInspectArgs) -> anyhow::Result<()> {
    let now = SystemTime::now();

    let hf_root = hf_cache_dir();
    let mut hf = scan_hf_cache(&hf_root);
    sort_entries(&mut hf, &args.sort);

    if hf.is_empty() {
        println!("No caches found.");
        return Ok(());
    }

    print_section_breakdown("HuggingFace Hub cache", &hf_root, &hf, now);

    let total: u64 = hf.iter().map(|e| e.size).sum();
    let count = hf.len();
    println!("\nTotal: {count} item(s), {}", format_size(total));
    Ok(())
}

/// Delete every path backing an entry (directory or file).
fn remove_entry(entry: &CacheEntry) -> std::io::Result<()> {
    for p in &entry.paths {
        if p.is_dir() {
            std::fs::remove_dir_all(p)?;
        } else {
            std::fs::remove_file(p)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scanning
// ---------------------------------------------------------------------------

/// One entry per `models--org--name` directory under the HF hub cache.
fn scan_hf_cache(root: &Path) -> Vec<CacheEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return out;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_prefix("models--") else {
            continue;
        };
        let dir = e.path();
        if !dir.is_dir() {
            continue;
        }
        // "models--org--name" → "org/name".
        let model_id = stem.replace("--", "/");
        let mut size = 0u64;
        let mut last_used = SystemTime::UNIX_EPOCH;
        // Real bytes live in `blobs/`; `snapshots/` holds symlinks into
        // them. Walk the whole model dir but count regular files only and
        // never follow symlinks, so snapshot links don't double-count.
        walk_real_files(&dir, &mut size, &mut last_used);
        out.push(CacheEntry {
            label: model_id,
            paths: vec![dir],
            size,
            last_used,
        });
    }
    out
}

/// Recursively accumulate regular-file sizes and the newest last-used
/// time under `path`. Symlinks are skipped (HF snapshot links point into
/// `blobs/`, already counted).
fn walk_real_files(path: &Path, size: &mut u64, newest: &mut SystemTime) {
    let Ok(rd) = std::fs::read_dir(path) else {
        return;
    };
    for e in rd.flatten() {
        let Ok(ft) = e.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            walk_real_files(&e.path(), size, newest);
        } else if ft.is_file()
            && let Ok(md) = e.metadata()
        {
            *size += md.len();
            let lu = file_last_used(&md);
            if lu > *newest {
                *newest = lu;
            }
        }
    }
}

/// Most recent of a file's access and modify times.
fn file_last_used(md: &std::fs::Metadata) -> SystemTime {
    match (md.accessed().ok(), md.modified().ok()) {
        (Some(a), Some(m)) => a.max(m),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => SystemTime::UNIX_EPOCH,
    }
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

/// Keep entries eligible for removal, sorted largest-first. With `nuke`,
/// every entry qualifies; otherwise only those unused for `> days` days.
/// Unknown last-used (`UNIX_EPOCH`) counts as ancient → eligible; a
/// future timestamp (clock skew) is treated as fresh → kept.
fn select_stale(
    mut entries: Vec<CacheEntry>,
    nuke: bool,
    days: u64,
    now: SystemTime,
) -> Vec<CacheEntry> {
    if !nuke {
        let cutoff = Duration::from_secs(days.saturating_mul(DAY_SECS));
        entries.retain(|e| {
            now.duration_since(e.last_used)
                .map(|age| age > cutoff)
                .unwrap_or(false)
        });
    }
    entries.sort_by_key(|e| std::cmp::Reverse(e.size));
    entries
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

/// One aligned row: `<label>  <size>  <age>`.
fn format_entry_row(e: &CacheEntry, now: SystemTime) -> String {
    format!(
        "  {:<44}  {:>9}   {}",
        truncate(&e.label, 44),
        format_size(e.size),
        humanize_age(now, e.last_used),
    )
}

/// `clean`'s removal listing: header + rows, skipped entirely when empty.
fn print_section(title: &str, root: &Path, entries: &[CacheEntry], now: SystemTime) {
    if entries.is_empty() {
        return;
    }
    println!("\n{title}  ({})", root.display());
    for e in entries {
        println!("{}", format_entry_row(e, now));
    }
}

/// `inspect`'s breakdown: always prints the header (showing `(empty)`
/// when there's nothing) and a subtotal under the size column.
fn print_section_breakdown(title: &str, root: &Path, entries: &[CacheEntry], now: SystemTime) {
    println!("\n{title}  ({})", root.display());
    if entries.is_empty() {
        println!("  (empty)");
        return;
    }
    for e in entries {
        println!("{}", format_entry_row(e, now));
    }
    let subtotal: u64 = entries.iter().map(|e| e.size).sum();
    println!(
        "  {:<44}  {:>9}",
        format!("subtotal ({} item(s))", entries.len()),
        format_size(subtotal),
    );
}

/// Order entries for display: largest-first (`Size`) or alphabetical
/// (`Name`).
fn sort_entries(entries: &mut [CacheEntry], sort: &ListSort) {
    match sort {
        ListSort::Name => entries.sort_by(|a, b| a.label.cmp(&b.label)),
        ListSort::Size => entries.sort_by_key(|e| std::cmp::Reverse(e.size)),
    }
}

/// Truncate `s` to `max` columns with a trailing ellipsis when clipped.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let keep = max.saturating_sub(1);
    format!("{}…", s.chars().take(keep).collect::<String>())
}

/// "today" / "1 day ago" / "N days ago", or "unknown" for `UNIX_EPOCH`.
fn humanize_age(now: SystemTime, t: SystemTime) -> String {
    if t == SystemTime::UNIX_EPOCH {
        return "unknown".to_string();
    }
    let secs = now.duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    match secs / DAY_SECS {
        0 => "today".to_string(),
        1 => "1 day ago".to_string(),
        n => format!("{n} days ago"),
    }
}

/// Print a prompt and read a y/N answer. Non-interactive input (EOF /
/// closed stdin) defaults to "no" so a piped invocation never deletes
/// without `--force`.
fn confirm(prompt: &str) -> bool {
    use std::io::Write;
    print!("{prompt} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(0) | Err(_) => false,
        Ok(_) => matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn entry(label: &str, size: u64, last_used: SystemTime) -> CacheEntry {
        CacheEntry {
            label: label.to_string(),
            paths: Vec::new(),
            size,
            last_used,
        }
    }

    #[test]
    fn select_stale_filters_by_age_and_sorts_by_size() {
        let now = SystemTime::now();
        let fresh = now - Duration::from_secs(5 * DAY_SECS);
        let stale = now - Duration::from_secs(45 * DAY_SECS);
        let entries = vec![
            entry("small-stale", 100, stale),
            entry("fresh", 999, fresh),
            entry("big-stale", 5000, stale),
        ];
        let kept = select_stale(entries, false, 30, now);
        // Only stale entries survive, largest first.
        let labels: Vec<_> = kept.iter().map(|e| e.label.as_str()).collect();
        assert_eq!(labels, vec!["big-stale", "small-stale"]);
    }

    #[test]
    fn nuke_keeps_everything_sorted_by_size() {
        let now = SystemTime::now();
        let fresh = now - Duration::from_secs(DAY_SECS);
        let entries = vec![entry("a", 10, fresh), entry("b", 20, fresh)];
        let kept = select_stale(entries, true, 30, now);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].label, "b"); // larger first
    }

    #[test]
    fn unknown_last_used_is_eligible_future_is_kept() {
        let now = SystemTime::now();
        let unknown = entry("unknown", 1, SystemTime::UNIX_EPOCH);
        let future = entry("future", 1, now + Duration::from_secs(10 * DAY_SECS));
        let kept = select_stale(vec![unknown, future], false, 30, now);
        let labels: Vec<_> = kept.iter().map(|e| e.label.as_str()).collect();
        assert_eq!(labels, vec!["unknown"]);
    }

    #[test]
    fn scan_hf_cache_counts_blobs_not_snapshot_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let model = root.join("models--meta-llama--Llama-3.2-1B");
        let blobs = model.join("blobs");
        let snap = model.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        let blob = blobs.join("abc123");
        std::fs::write(&blob, vec![0u8; 2048]).unwrap();
        // Snapshot symlink into the blob must not double-count.
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob, snap.join("model.safetensors")).unwrap();
        // A non-model dir in the cache root is ignored.
        std::fs::create_dir(root.join("datasets--foo--bar")).unwrap();

        let entries = scan_hf_cache(root);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].label, "meta-llama/Llama-3.2-1B");
        assert_eq!(entries[0].size, 2048); // blob counted once
        assert_eq!(entries[0].paths, vec![model]);
    }

    #[test]
    fn humanize_age_buckets() {
        let now = SystemTime::now();
        assert_eq!(humanize_age(now, SystemTime::UNIX_EPOCH), "unknown");
        assert_eq!(humanize_age(now, now), "today");
        assert_eq!(
            humanize_age(now, now - Duration::from_secs(DAY_SECS)),
            "1 day ago"
        );
        assert_eq!(
            humanize_age(now, now - Duration::from_secs(45 * DAY_SECS)),
            "45 days ago"
        );
    }

    #[test]
    fn sort_entries_by_size_then_name() {
        let now = SystemTime::now();
        let mk = |label, size| entry(label, size, now);
        let mut e = vec![mk("bbb", 100), mk("aaa", 300), mk("ccc", 200)];

        sort_entries(&mut e, &ListSort::Size);
        assert_eq!(
            e.iter().map(|x| x.label.as_str()).collect::<Vec<_>>(),
            vec!["aaa", "ccc", "bbb"]
        );

        sort_entries(&mut e, &ListSort::Name);
        assert_eq!(
            e.iter().map(|x| x.label.as_str()).collect::<Vec<_>>(),
            vec!["aaa", "bbb", "ccc"]
        );
    }

    #[test]
    fn truncate_clips_long_labels() {
        assert_eq!(truncate("short", 44), "short");
        let long = "a".repeat(60);
        let out = truncate(&long, 44);
        assert_eq!(out.chars().count(), 44);
        assert!(out.ends_with('…'));
    }
}
