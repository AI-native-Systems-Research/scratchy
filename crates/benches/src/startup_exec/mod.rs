// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `scr bench startup --exec` — startup latency measured across a process
//! boundary, for any backend.
//!
//! The default (in-process) mode of `bench startup` times
//! `LLMBuilder::build()` inside this process. That cannot answer "how long from
//! launch until the user sees a word": it never execs, so it misses process
//! init, dynamic linking and first-touch page faults, and it never generates,
//! so it has no first token to stop a clock on.
//!
//! This mode holds the clock itself. It starts immediately before `fork`/`exec`
//! and stops on the first *content* byte of the first token — one span, not a
//! sum of two separately-measured ones. There is exactly ONE implementation of
//! that stopwatch and every backend goes through it, which is the fairness
//! guarantee: nothing is self-reported. The backend is named by
//! `--child-cmd "<command>"`, the same shell-words convention `scr sweep` uses
//! for `--serve-cmd`/`--bench-cmd`, so comparing against mlx-lm, vLLM or
//! anything else that speaks OpenAI-compatible HTTP needs no code here.
//!
//! THE CACHE LADDER, which is the whole point of the scenario flag:
//!
//! | surface                     | FROZEN   | COLD    | WARM              |
//! |-----------------------------|----------|---------|-------------------|
//! | OS page cache (weights/bin) | evicted  | warm    | warm              |
//! | derived on-disk caches      | removed  | present | present           |
//! | process                     | fresh    | fresh   | resident, ≥1 req  |
//!
//! A FROZEN rung has to prove its eviction actually happened or the run is
//! void, and the validity check at the end asserts that rather than leaving it
//! to a reader. Where the eviction can measure its own effect (a drop in
//! `/proc/meminfo` `Cached`) that is the evidence; `major_faults` is the
//! fallback for platforms without it, because readahead makes the fault count a
//! weak witness on Linux — a verified 500 MiB eviction was observed producing a
//! single major fault.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub(crate) mod args;

use crate::args::BenchStartupArgs;
use args::{Backend, Evict, Mode, Scenario};

// ---------------------------------------------------------------------------
// Prompt construction
// ---------------------------------------------------------------------------
// A seeded word salad. Two properties matter and neither is "realistic text":
//   1. DETERMINISTIC given the seed, so a rerun measures the same work.
//   2. UNIQUE per seed, so no prefix cache can serve a later request and
//      collapse TTFT to ~0. That failure mode is not hypothetical: a run of
//      `bench serve` against a shared-prefix dataset reported a 98% prefix
//      cache hit rate, which inflated throughput 1.84x and understated TTFT
//      11x before it was caught.
const WORDS: &str = "harbor lantern gravel meadow cinder quartz plateau bramble thicket ember \
     sparrow willow basalt cobalt drifting shallow ridge canyon tundra fjord \
     marble copper silent hollow amber jasper cedar frost pebble current \
     glacier summit orchard beacon compass anchor rudder mariner tempest \
     monsoon zephyr equinox solstice meridian latitude sextant almanac";

fn build_prompt(seed: u64, approx_tokens: usize) -> String {
    let words: Vec<&str> = WORDS.split_whitespace().collect();
    let mut rng = StdRng::seed_from_u64(seed);
    // ~2.2 tokens per word for this salad. Approximate by design: fairness
    // needs both backends to see byte-identical text, not an exact length.
    let n = ((approx_tokens as f64 / 2.2).round() as usize).max(4);
    (0..n)
        .map(|_| words[rng.random_range(0..words.len())])
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// CLI-mode stdout classification
// ---------------------------------------------------------------------------
// In CLI mode the first content byte is the first token, but every CLI prints
// a banner first. This decides "is this line still banner?" so the clock stops
// on a token rather than a header.
fn is_prelude(backend: Backend, line: &str) -> bool {
    let s = line.trim();
    if s.is_empty() {
        return true;
    }
    match backend {
        // mlx_lm.generate delimits its output with a rule of '=' characters.
        Backend::MlxLm => s.chars().all(|c| c == '='),
        // scratchy prints "Using model: ..." and, if RUST_LOG was not
        // silenced, ISO-8601 tracing lines. Vllm shares the arm only for
        // exhaustiveness — CLI mode rejects it before any child is spawned,
        // because it has no one-shot generate to time.
        Backend::Scratchy | Backend::Vllm => {
            s.starts_with("Using model:")
                || (s.len() > 20
                    && s.as_bytes()[..4].iter().all(u8::is_ascii_digit)
                    && s.as_bytes()[4] == b'-')
        }
    }
}

// ---------------------------------------------------------------------------
// Child resource accounting
// ---------------------------------------------------------------------------
/// One child's own resource usage, as reported when it was reaped.
pub(crate) struct ChildUsage {
    /// Peak resident set of THAT child.
    pub peak_rss_mib: f64,
    /// Major (disk-backed) faults that child took. The evidence an eviction
    /// actually happened.
    pub major_faults: i64,
    /// Whether it exited 0.
    pub ok: bool,
    /// How it ended, for an error message: `exit 3`, `signal 11`.
    pub status: String,
}

/// Reap `child` with `wait4(2)` so the usage belongs to *that* child.
///
/// `getrusage(RUSAGE_CHILDREN)` cannot do this, and the difference is not
/// academic: its `ru_maxrss` is a high-water mark over every child the process
/// has ever reaped, so a per-repetition delta silently breaks after the first
/// rep — one earlier, larger child hides every later one. A run on a Mac reported
/// a WARM server at 1 MiB for exactly that reason, because an earlier COLD rep
/// had already pushed the mark to ~270 MiB. `wait4` returns the usage of the
/// single child that exited, which is what the report claims to show, and it
/// makes the fault count per-rep rather than a difference of running totals.
///
/// `std::process::Child`'s `Drop` does not reap on Unix, so reaping here does
/// not collide with it — but nothing may call `Child::kill` afterwards, since
/// the pid is free to be recycled. Kill first, then reap.
fn wait4_child(child: &mut Child) -> Result<ChildUsage> {
    let pid = child.id() as libc::pid_t;
    let mut status: libc::c_int = 0;
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `pid` is a live (possibly already-exited but unreaped) child of
    // this process; `status` and `ru` are initialized locals that wait4 only
    // writes through and does not retain.
    let rc = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
    anyhow::ensure!(rc == pid, "wait4({pid}) returned {rc}");
    Ok(usage_of(status, ru))
}

/// The process group of the server child currently running, for the signal
/// handler. Zero when there is none.
static CHILD_GROUP: AtomicI32 = AtomicI32::new(0);

/// Spawn a server child in a process group of its own.
///
/// The group is established at spawn because it is the only handle that reaches
/// a child's *own* children, which `kill_group` needs and `Child` cannot give.
fn spawn_child(argv: &[String]) -> Result<Child> {
    install_group_killer();
    let child = Command::new(&argv[0])
        .args(&argv[1..])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .with_context(|| format!("failed to exec {}", argv[0]))?;
    CHILD_GROUP.store(child.id() as i32, Ordering::SeqCst);
    Ok(child)
}

/// Kill the child's whole process group, then reap the child itself.
///
/// How long `kill_group` waits after SIGTERM before it sends SIGKILL. Mirrors
/// a target's aligned-weights sidecar writer's own drain budget
/// (`DRAIN_BUDGET_SECS` in `join_sidecar_writers`): a server tearing down
/// gracefully flushes one-time on-disk caches, the sidecar's background writer
/// only persists its build through that drain, and the writer's own watchdog
/// cancels a wedged write at the same 300 s this waits — so a healthy drain is
/// never killed mid-write, and a stuck child never stalls the harness past the
/// deadline its own shutdown would have enforced anyway. A server with nothing
/// to flush exits on SIGTERM at once, so a launch that built nothing pays
/// nothing.
const KILL_GRACE: Duration = Duration::from_secs(300);

/// A server is not necessarily one process. vLLM's API server spawns
/// `VLLM::EngineCore` separately, so `Child::kill` — which signals exactly one
/// pid — left the engine orphaned to init still holding 72444 MiB of device
/// memory (measured: pid 39127, PPID 1, after a repetition that reported
/// 95.164 s), and the next repetition had nothing left to allocate. scratchy
/// never showed this, being a single process.
///
/// Kill before reap, as `wait4_child` explains: reaping frees the pid, and a
/// freed pid may be recycled into an unrelated process group.
///
/// SIGTERM first, SIGKILL only after [`KILL_GRACE`]. The order is
/// load-bearing, not politeness: the ladder's COLD/WARM rungs mean "the
/// derived on-disk caches are populated", and a cache that is only written by
/// a graceful shutdown never populates under a straight SIGKILL. A target's
/// aligned-weights sidecar is exactly that — its background writer
/// is detached, persists only through `join_sidecar_writers` at exit, and a
/// SIGKILL discards the build mid-write. Measured consequence: every primed
/// launch re-paid the realign copy (peak RSS ≈ 2× the weights, #411), so the
/// ladder's COLD/WARM reps measured the one-shot copy path instead of the
/// settled state their rung names.
fn kill_group(child: &mut Child) -> Result<ChildUsage> {
    let pid = child.id() as libc::pid_t;
    // A child that died during startup was already reaped by `wait_ready`'s
    // `try_wait`, so its pid is free and `-pid` could name a stranger's group.
    // std answers this from its cached status without touching the pid.
    if !matches!(child.try_wait(), Ok(Some(_))) {
        // SAFETY: `pid` is a live, unreaped child that `spawn_child` placed in
        // a new group of its own, so `-pid` names that group and nothing else.
        // The only failure is ESRCH, i.e. the tree is already gone.
        unsafe { libc::kill(-pid, libc::SIGTERM) };
        // Wait out the grace period with wait4(WNOHANG), not `try_wait`: the
        // reap must land here, with the rusage of *this* child attached —
        // `try_wait` would also reap, but its cached status leaves the
        // blocking wait4 below nothing to wait for (ECHILD).
        let deadline = Instant::now() + KILL_GRACE;
        loop {
            let mut status: libc::c_int = 0;
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: WNOHANG on our own live, unreaped child; `wait4` only
            // writes through the status and rusage pointers it is given.
            let rc = unsafe { libc::wait4(pid, &mut status, libc::WNOHANG, &mut ru) };
            anyhow::ensure!(rc != -1, "wait4(WNOHANG, {pid}) returned {rc}");
            if rc == pid {
                CHILD_GROUP.store(0, Ordering::SeqCst);
                return Ok(usage_of(status, ru));
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // Overran the grace — the hard stop the child's own shutdown watchdog
        // would have enforced by now.
        // SAFETY: as above; the child is still unreaped, so `-pid` still
        // names its group.
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        // A child that moved itself out of the group would escape the signal above;
        // this one cannot miss it, and is a no-op when the group kill worked.
        let _ = child.kill();
    }
    CHILD_GROUP.store(0, Ordering::SeqCst);
    wait4_child(child)
}

/// A reaped child's status and rusage as a [`ChildUsage`]. Shared by the
/// blocking reap in `wait4_child` and the WNOHANG reap inside `kill_group`'s
/// grace loop, so both report exit status and resource usage identically.
fn usage_of(status: libc::c_int, ru: libc::rusage) -> ChildUsage {
    let ok = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
    let how = if libc::WIFSIGNALED(status) {
        format!("signal {}", libc::WTERMSIG(status))
    } else {
        format!("exit {}", libc::WEXITSTATUS(status))
    };
    ChildUsage {
        // `rusage`'s counters are `i64` on every supported target (apple
        // spells them i64, linux `c_long` — i64 on the 64-bit targets CI
        // runs), so no cast is needed and one would trip
        // `unnecessary_cast` on apple.
        peak_rss_mib: rss_to_mib(ru.ru_maxrss),
        major_faults: ru.ru_majflt,
        ok,
        status: how,
    }
}

/// Make Ctrl-C tear the child's group down too.
///
/// `process_group(0)` takes the child *out* of this process's group, so the
/// terminal's SIGINT no longer reaches it. Without this, interrupting a run
/// would leave behind exactly the orphan holding the whole GPU that
/// `kill_group` exists to prevent, with nobody left to clean it up.
fn install_group_killer() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        for sig in [libc::SIGINT, libc::SIGTERM] {
            // SAFETY: `on_signal` only loads an atomic and calls `kill` and
            // `_exit`, all async-signal-safe.
            unsafe { libc::signal(sig, handler) };
        }
    });
}

extern "C" fn on_signal(sig: libc::c_int) {
    let pgid = CHILD_GROUP.load(Ordering::SeqCst);
    if pgid > 0 {
        // SAFETY: async-signal-safe, and `CHILD_GROUP` is only non-zero while
        // that group's leader is a live, unreaped child of ours.
        unsafe { libc::kill(-pgid, libc::SIGKILL) };
    }
    // SAFETY: `_exit` is async-signal-safe. 128 + signal is the conventional
    // status for death by that signal.
    unsafe { libc::_exit(128 + sig) };
}

// ---------------------------------------------------------------------------
// Cache-state control
// ---------------------------------------------------------------------------
/// Page-cache bytes currently held, from `/proc/meminfo`. `None` off Linux.
///
/// Sampled either side of an eviction so the eviction can prove its own effect.
/// That matters because the downstream proxy is unreliable: Linux readahead
/// plus fault-around can satisfy a scan of a *fully evicted* mmap'd file with a
/// single major fault (measured: `majflt=1` after a verified 500 MiB eviction,
/// against `majflt=0` warm). Gating a run on that difference would be gating on
/// noise, while a 511,560 kB drop in `Cached` for a 512,000 kB file is direct.
fn cached_kib() -> Option<i64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    meminfo.lines().find_map(|l| {
        // "Cached:" only — "SwapCached:" does not start with it.
        l.strip_prefix("Cached:")?
            .split_whitespace()
            .next()?
            .parse::<i64>()
            .ok()
    })
}

/// Evict the page cache so a FROZEN launch faults its weights back in, and
/// return how many KiB left the cache when that is measurable.
///
/// Two strategies, because the honest mechanism differs by platform:
///
/// * `purge` (macOS) drops the whole unified buffer cache. It is symmetric —
///   it evicts CPython and a framework's dylibs exactly as it evicts the
///   scratchy binary — which is what makes a cross-framework FROZEN fair.
/// * `fadvise` (Linux) calls `posix_fadvise(POSIX_FADV_DONTNEED)` on the named
///   paths only. Deliberately NOT `drop_caches`: that file is not namespaced,
///   so writing it from a container evicts the *host's* entire page cache and
///   would perturb every other workload on a shared node. fadvise is
///   unprivileged and surgical, and read-only mmap'd weight shards are exactly
///   the clean-page case where DONTNEED is reliable.
fn evict(strategy: Evict, paths: &[PathBuf]) -> Result<Option<i64>> {
    let before = cached_kib();
    let evicted = |after: Option<i64>| match (before, after) {
        (Some(b), Some(a)) => Some(b - a),
        _ => None,
    };
    match strategy {
        Evict::None => Ok(None),
        Evict::Purge => {
            // `purge` is root-only ("Unable to purge disk buffers: Operation not
            // permitted" otherwise), so it goes through sudo — and through
            // `-n`, so a missing credential fails immediately instead of
            // blocking a benchmark on a password prompt. `preflight_evict`
            // below checks for the credential before any measurement starts.
            let st = Command::new("sudo")
                .args(["-n", "purge"])
                .status()
                .context("failed to run `sudo -n purge`")?;
            anyhow::ensure!(
                st.success(),
                "`sudo -n purge` exited with {st}. purge needs root and macOS has no \
                 unprivileged equivalent — run `sudo -v` first to cache the credential, \
                 or pass `--evict none` (FROZEN then collapses toward COLD)"
            );
            Ok(evicted(cached_kib()))
        }
        Evict::Fadvise => {
            anyhow::ensure!(
                cfg!(target_os = "linux"),
                "--evict fadvise needs Linux (macOS has no posix_fadvise); use --evict purge"
            );
            anyhow::ensure!(
                !paths.is_empty(),
                "--evict fadvise needs --evict-path (the weight shards and the binary); \
                 without paths it would silently evict nothing and FROZEN would be a lie"
            );
            for p in paths {
                fadvise_dontneed(p)
                    .with_context(|| format!("fadvise DONTNEED failed for {}", p.display()))?;
            }
            Ok(evicted(cached_kib()))
        }
    }
}

/// Check the eviction mechanism will work *before* anything is measured.
///
/// A FROZEN run that discovers its eviction is unusable has already thrown away
/// the cache state it needed, so the failure has to come first. This mirrors the
/// "authorizing once up front" step in the shell harness this replaces.
fn preflight_evict(strategy: Evict, paths: &[PathBuf]) -> Result<()> {
    match strategy {
        Evict::None => Ok(()),
        Evict::Purge => {
            // Ask about purge itself, not `sudo -n true`: a sudoers rule letting
            // purge alone run without a password must pass, since a cached
            // `sudo -v` can expire partway through a multi-hour run.
            let ok = Command::new("sudo")
                .args(["-n", "-l", "/usr/sbin/purge"])
                .stdout(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            anyhow::ensure!(
                ok,
                "FROZEN with `--evict purge` needs `sudo purge` to run without a password: \
                 `purge` requires root and macOS has no unprivileged equivalent.\n  \
                 Add a sudoers rule for /usr/sbin/purge, or run `sudo -v` (which can \
                 expire mid-run), then re-run this command.\n  \
                 Or pass `--evict none` to skip eviction — FROZEN then collapses toward COLD \
                 and the frozen-vs-cold validity checks will not mean anything."
            );
            Ok(())
        }
        Evict::Fadvise => {
            anyhow::ensure!(
                cfg!(target_os = "linux"),
                "`--evict fadvise` needs Linux (macOS has no posix_fadvise); use `--evict purge`"
            );
            anyhow::ensure!(
                !paths.is_empty(),
                "`--evict fadvise` needs `--evict-path` (the weight shards and the binary)"
            );
            for p in paths {
                anyhow::ensure!(
                    p.exists(),
                    "--evict-path {} does not exist; it would evict nothing and FROZEN \
                     would silently be a COLD run",
                    p.display()
                );
            }
            Ok(())
        }
    }
}

/// Drop `path`'s pages from the page cache. Recurses into directories so
/// `--evict-path <snapshot-dir>` covers every shard without listing them.
fn fadvise_dontneed(path: &PathBuf) -> Result<()> {
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            fadvise_dontneed(&entry?.path())?;
        }
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path)?;
        // SAFETY: `f` owns a live fd for the duration of the call; len 0 means
        // "to end of file". POSIX_FADV_DONTNEED only drops clean pages.
        let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        anyhow::ensure!(rc == 0, "posix_fadvise returned {rc}");
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
    Ok(())
}

// ---------------------------------------------------------------------------
// Readiness
// ---------------------------------------------------------------------------
/// Wait until `GET /v1/models` answers 200, and return the instant it did.
///
/// Deliberately not `sweep::wait_for_server`, which polls with a TCP connect:
/// accept() succeeds as soon as the listener binds, which can precede the
/// model being resident. `t_ready` is defined as "model loaded and ready to
/// serve", so it has to be an HTTP 200 on a real endpoint. Poll granularity is
/// the only quantization in `t_ready` and is reported next to the number.
fn wait_ready(
    agent: &crate::http::Agent,
    base_url: &str,
    child: &mut Child,
    timeout: Duration,
    poll: Duration,
) -> Result<Instant> {
    let deadline = Instant::now() + timeout;
    let url = format!("{base_url}/v1/models");
    while Instant::now() < deadline {
        if let Ok(resp) = agent.get(&url).call()
            && resp.status().is_success()
        {
            return Ok(Instant::now());
        }
        if let Some(st) = child.try_wait()? {
            anyhow::bail!("server exited before becoming ready ({st})");
        }
        std::thread::sleep(poll);
    }
    anyhow::bail!("server not ready within {timeout:?}")
}

// ---------------------------------------------------------------------------
// One measured repetition
// ---------------------------------------------------------------------------
#[derive(Debug, Default, Clone, serde::Serialize)]
pub(crate) struct Rep {
    pub scenario: String,
    pub mode: String,
    pub rep: usize,
    /// exec -> first content byte of the first token. The headline.
    pub ttft_exec_s: Option<f64>,
    /// exec -> `/v1/models` answers 200 (server mode only).
    pub t_ready_s: Option<f64>,
    /// Request send -> first token, i.e. TTFT in the usual sense.
    pub ttft_from_send_s: Option<f64>,
    pub tpot_ms: Option<f64>,
    pub output_tokens: usize,
    pub peak_rss_mib: f64,
    pub major_faults: i64,
    /// KiB that left the page cache when this repetition's eviction ran. `None`
    /// when unmeasurable (no /proc/meminfo) or when nothing was evicted.
    pub evicted_kib: Option<i64>,
    pub text: String,
    /// CLI mode: how the child ended when it did not exit 0, with the end of
    /// its stderr. Not in the JSON; the parity gate reports it as a crash
    /// rather than comparing a half-written answer.
    #[serde(skip)]
    pub crash: Option<String>,
    /// CLI mode: the end of the child's stderr, however it exited. The parity gate reads
    /// scratchy's answer token ids from it (`[diag] token_ids=`).
    #[serde(skip)]
    pub stderr_tail: String,
}

/// How much of a CLI child's stderr an error message carries.
const STDERR_TAIL_BYTES: usize = 2048;

/// How long to wait for a reaped child's stderr to reach EOF. A process the
/// child started and left running can hold the pipe open indefinitely.
const STDERR_DRAIN: Duration = Duration::from_secs(2);

/// How long the stderr reader waits on the pipe before checking whether it
/// should stop: its exit comes at most this late after STDERR_DRAIN.
const STDERR_POLL_MS: libc::c_int = 100;

/// Spawn a one-shot CLI and stop the clock on its first content byte.
///
/// A line cannot be classified as banner or content until it ends, but the
/// arrival of its FIRST byte can be remembered — so every line's first byte is
/// a candidate and the candidate is committed once the line resolves as
/// content. Stopping on the newline instead would overstate TTFT by a whole
/// line of tokens.
fn run_cli(argv: &[String], backend: Backend) -> Result<Rep> {
    let t_zero = Instant::now();
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to exec {}", argv[0]))?;

    // Drained on its own thread so a chatty child never blocks on a full pipe.
    // Only the end is kept, a sliding STDERR_TAIL_BYTES, which is where a
    // traceback or panic lands. The thread waits on the pipe in short polls
    // and checks `stop` between them, so once the child is reaped and
    // STDERR_DRAIN has passed it ends within one poll, even when a process the
    // child started still holds the pipe open.
    let mut stderr = child.stderr.take().expect("piped");
    let tail = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    {
        let (tail, stop) = (tail.clone(), stop.clone());
        std::thread::spawn(move || {
            use std::os::fd::AsRawFd;
            let mut pfd = libc::pollfd {
                fd: stderr.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let mut chunk = [0u8; 4096];
            while !stop.load(Ordering::SeqCst) {
                // SAFETY: `pfd` is one initialized pollfd for a descriptor this
                // thread owns (through `stderr`) for the whole call.
                let ready = unsafe { libc::poll(&mut pfd, 1, STDERR_POLL_MS) };
                if ready <= 0 {
                    continue; // timed out (or interrupted): check `stop` again
                }
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break, // EOF: every writer has closed it
                    Ok(n) => {
                        let mut t = tail.lock().unwrap_or_else(|p| p.into_inner());
                        t.extend_from_slice(&chunk[..n]);
                        let over = t.len().saturating_sub(STDERR_TAIL_BYTES);
                        t.drain(..over);
                    }
                }
            }
            let _ = done_tx.send(());
        });
    }

    let mut stdout = child.stdout.take().expect("piped");
    let mut t_first: Option<Instant> = None;
    let mut line = String::new();
    let mut line_start: Option<Instant> = None;
    let mut text = String::new();
    let mut byte = [0u8; 1];

    loop {
        match stdout.read(&mut byte) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let now = Instant::now();
        let ch = byte[0] as char;
        text.push(ch);
        if line.is_empty() {
            line_start = Some(now);
        }
        if ch == '\n' {
            if t_first.is_none() && !is_prelude(backend, &line) {
                t_first = line_start;
            }
            line.clear();
            line_start = None;
            continue;
        }
        line.push(ch);
    }
    // Output may end without a trailing newline.
    if t_first.is_none() && !is_prelude(backend, &line) {
        t_first = line_start;
    }

    let usage = wait4_child(&mut child)?;
    // EOF, or STDERR_DRAIN: then stop the reader and keep what it has.
    let held = done_rx.recv_timeout(STDERR_DRAIN).is_err();
    stop.store(true, Ordering::SeqCst);
    let tail = {
        let t = tail.lock().unwrap_or_else(|p| p.into_inner());
        let text = String::from_utf8_lossy(&t).trim().to_string();
        match (held, text.is_empty()) {
            (true, true) => "(stderr still held open by a process the child started)".to_string(),
            _ => text,
        }
    };
    let crash = (!usage.ok).then(|| {
        if tail.is_empty() {
            format!("{}, nothing on stderr", usage.status)
        } else {
            format!("{}; its stderr ended:\n{tail}", usage.status)
        }
    });
    if let Some(ref why) = crash {
        anyhow::ensure!(
            t_first.is_some(),
            "child {why}\nIt exited without emitting a token."
        );
    }

    Ok(Rep {
        ttft_exec_s: t_first.map(|t| t.duration_since(t_zero).as_secs_f64()),
        peak_rss_mib: usage.peak_rss_mib,
        major_faults: usage.major_faults,
        text,
        crash,
        stderr_tail: tail,
        ..Default::default()
    })
}

/// Everything a repetition needs that does not vary between repetitions.
struct Ctx<'a> {
    agent: &'a crate::http::Agent,
    base_url: String,
    model: &'a str,
    input_len: usize,
    output_len: usize,
    ready_timeout: Duration,
    poll: Duration,
    settle: Duration,
}

/// Substitute `{prompt}` and `{output_len}` in a child command.
///
/// CLI mode has to pass the prompt on the child's command line, and every
/// framework spells that flag differently (`-q` for `scr chat`, `--prompt` for
/// `mlx_lm.generate`). Rather than carry a per-backend command table — which is
/// precisely what forced a match arm per framework in the script this replaces —
/// the caller writes whatever flags it wants and marks where the values go.
fn expand(argv: &[String], prompt: &str, output_len: usize) -> Vec<String> {
    let n = output_len.to_string();
    argv.iter()
        .map(|a| a.replace("{prompt}", prompt).replace("{output_len}", &n))
        .collect()
}

/// Spawn a server, wait for ready, then stream one completion whose clock
/// started before `exec`.
///
/// Request 0's `t_zero` is the pre-exec instant, so `ttft_exec` spans process
/// init, weight load, pipeline compile, KV allocation, warmup, prefill and the
/// first sample as ONE measured number.
fn run_server(
    ctx: &Ctx<'_>,
    argv: &[String],
    prompt: &str,
    warm_requests: usize,
    seed: u64,
) -> Result<Rep> {
    let (agent, base_url, model) = (ctx.agent, ctx.base_url.as_str(), ctx.model);
    let output_len = ctx.output_len;
    let t_zero = Instant::now();
    let mut child = spawn_child(argv)?;

    // Always reap the child, even on the error paths below: `ru_maxrss` for
    // children is only accounted once the child has been waited on.
    let result = (|| -> Result<Rep> {
        let t_ready = wait_ready(agent, base_url, &mut child, ctx.ready_timeout, ctx.poll)?;
        let first = stream_completion(agent, base_url, model, prompt, output_len, t_zero)?;

        let mut rep = Rep {
            ttft_exec_s: first.ttft_abs_s,
            t_ready_s: Some(t_ready.duration_since(t_zero).as_secs_f64()),
            ttft_from_send_s: first.ttft_from_send_s,
            tpot_ms: first.tpot_ms,
            output_tokens: first.output_tokens,
            text: first.text,
            ..Default::default()
        };

        if warm_requests > 0 {
            // Let post-ready background work drain before sampling steady
            // state; some backends finish lazy initialization after they
            // start answering.
            std::thread::sleep(ctx.settle);
            let mut ttfts = Vec::new();
            let mut tpots = Vec::new();
            for i in 0..warm_requests {
                // A UNIQUE prompt per request, or a prefix cache serves the
                // repeat and the number is meaningless.
                let p = build_prompt(seed + 1000 + i as u64, ctx.input_len);
                let t = Instant::now();
                let r = stream_completion(agent, base_url, model, &p, output_len, t)?;
                if let Some(v) = r.ttft_from_send_s {
                    ttfts.push(v * 1000.0);
                }
                if let Some(v) = r.tpot_ms {
                    tpots.push(v);
                }
            }
            ttfts.sort_by(f64::total_cmp);
            tpots.sort_by(f64::total_cmp);
            rep.ttft_from_send_s = median(&ttfts).map(|v| v / 1000.0);
            rep.tpot_ms = median(&tpots);
        }
        Ok(rep)
    })();

    let usage = kill_group(&mut child);

    // Report the measurement error BEFORE the reap error. `wait_ready` uses
    // `try_wait`, which reaps, so a child that dies during startup is already
    // gone by the time we get here and `wait4` fails with ECHILD. `?`-ing the
    // reap first therefore replaced the diagnosis with the symptom: a vLLM
    // engine that died on a missing build tool reported only
    // "wait4(27507) returned -1", and the "server exited before becoming ready
    // (exit status: 1)" that had already been constructed was dropped.
    let mut rep = result?;
    let usage = usage?;
    rep.peak_rss_mib = usage.peak_rss_mib;
    rep.major_faults = usage.major_faults;
    Ok(rep)
}

/// `ru_maxrss` units differ by platform: Linux reports KiB, macOS bytes.
fn rss_to_mib(raw: i64) -> f64 {
    if cfg!(target_os = "macos") {
        raw as f64 / 1_048_576.0
    } else {
        raw as f64 / 1024.0
    }
}

struct Streamed {
    /// First token, measured from the caller's `t_zero`.
    ttft_abs_s: Option<f64>,
    /// First token, measured from when the request was sent.
    ttft_from_send_s: Option<f64>,
    tpot_ms: Option<f64>,
    output_tokens: usize,
    text: String,
}

/// POST /v1/completions with `stream=true` and timestamp the first content
/// byte. Mirrors the SSE handling in `serve.rs` so both clients agree on what
/// "first token" means.
fn stream_completion(
    agent: &crate::http::Agent,
    base_url: &str,
    model: &str,
    prompt: &str,
    output_len: usize,
    t_zero: Instant,
) -> Result<Streamed> {
    let body = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        // Greedy, explicitly. Leaving temperature unset lets each SERVER apply
        // its own default, so two backends get timed on different sampling
        // paths — measured at 44.3 vs 71.2 ms TTFT, pure artifact. Greedy also
        // matches what the parity gate verifies, so what is timed is what was
        // checked.
        "temperature": 0.0,
        "stream": true,
        "ignore_eos": true,
    });

    let t_send = Instant::now();
    let resp = agent
        .post(format!("{base_url}/v1/completions"))
        .header("content-type", "application/json")
        .send(body.to_string().as_str())
        .context("completion request failed")?;
    anyhow::ensure!(
        resp.status().is_success(),
        "HTTP {} from /v1/completions: {}",
        resp.status(),
        resp.into_body().read_to_string().unwrap_or_default()
    );

    let mut reader = resp.into_body().into_reader();
    let mut chunk = [0u8; 8192];
    let mut buf = String::new();
    let mut t_first: Option<Instant> = None;
    let mut t_last = t_send;
    let mut n_tokens = 0usize;
    let mut text = String::new();

    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        buf.push_str(&String::from_utf8_lossy(&chunk[..n]));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf = buf[pos + 1..].to_string();
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            let piece = parsed["choices"][0]["text"].as_str().unwrap_or("");
            if piece.is_empty() {
                continue;
            }
            let now = Instant::now();
            if t_first.is_none() {
                t_first = Some(now);
            }
            t_last = now;
            n_tokens += 1;
            text.push_str(piece);
        }
    }

    // TPOT over N-1 intervals, matching serve.rs.
    let tpot_ms = match (t_first, n_tokens) {
        (Some(f), n) if n > 1 => {
            Some(t_last.duration_since(f).as_secs_f64() * 1000.0 / (n - 1) as f64)
        }
        _ => None,
    };
    Ok(Streamed {
        ttft_abs_s: t_first.map(|t| t.duration_since(t_zero).as_secs_f64()),
        ttft_from_send_s: t_first.map(|t| t.duration_since(t_send).as_secs_f64()),
        tpot_ms,
        output_tokens: n_tokens,
        text,
    })
}

// ---------------------------------------------------------------------------
// Statistics and reporting
// ---------------------------------------------------------------------------
fn median(sorted: &[f64]) -> Option<f64> {
    (!sorted.is_empty()).then(|| crate::serve::percentile(sorted, 50.0))
}

/// `median (p10-p90) xN` — the spread and the rep count travel with the number.
///
/// Never a bare mean: a mean hid a bimodal ITL distribution in this repo for a
/// week (see `crates/cli/scr/src/commands/chat.rs`).
fn cell(vals: &mut [f64]) -> String {
    if vals.is_empty() {
        return "—".to_string();
    }
    vals.sort_by(f64::total_cmp);
    if vals.len() == 1 {
        return format!("{:.3} x1", vals[0]);
    }
    format!(
        "{:.3} ({:.3}-{:.3}) x{}",
        crate::serve::percentile(vals, 50.0),
        crate::serve::percentile(vals, 10.0),
        crate::serve::percentile(vals, 90.0),
        vals.len()
    )
}

fn report(reps: &[Rep], poll_ms: u64) -> Vec<String> {
    let scenarios = ["frozen", "cold", "warm"];
    println!();
    println!("============================================================");
    println!("EXEC-BOUNDARY STARTUP BENCHMARK");
    println!("============================================================");
    println!(
        "ttft_exec = exec -> first token byte, one external stopwatch. \
         Cells are median (p10-p90) xreps. t_ready poll granularity {poll_ms} ms."
    );
    println!();
    println!(
        "{:<9} {:<7} {:>26} {:>26}",
        "scenario", "mode", "ttft_exec (s)", "t_ready (s)"
    );
    for sc in scenarios {
        for mode in ["cli", "server"] {
            let mut ttft: Vec<f64> = reps
                .iter()
                .filter(|r| r.scenario == sc && r.mode == mode)
                .filter_map(|r| r.ttft_exec_s)
                .collect();
            if ttft.is_empty() {
                continue;
            }
            let mut ready: Vec<f64> = reps
                .iter()
                .filter(|r| r.scenario == sc && r.mode == mode)
                .filter_map(|r| r.t_ready_s)
                .collect();
            println!(
                "{:<9} {:<7} {:>26} {:>26}",
                sc.to_uppercase(),
                mode,
                cell(&mut ttft),
                cell(&mut ready)
            );
        }
    }

    println!();
    println!(
        "{:<9} {:<7} {:>16} {:>14}",
        "scenario", "mode", "peak_rss (MiB)", "major_faults"
    );
    // `evicted` is the direct evidence column; see the validity note below for
    // why it outranks major_faults where both exist.
    for sc in scenarios {
        for mode in ["cli", "server"] {
            let group: Vec<&Rep> = reps
                .iter()
                .filter(|r| r.scenario == sc && r.mode == mode)
                .collect();
            if group.is_empty() {
                continue;
            }
            let mut rss: Vec<f64> = group.iter().map(|r| r.peak_rss_mib).collect();
            let mut flt: Vec<f64> = group.iter().map(|r| r.major_faults as f64).collect();
            rss.sort_by(f64::total_cmp);
            flt.sort_by(f64::total_cmp);
            let mut ev: Vec<f64> = group
                .iter()
                .filter_map(|r| r.evicted_kib.map(|k| k as f64 / 1024.0))
                .collect();
            ev.sort_by(f64::total_cmp);
            println!(
                "{:<9} {:<7} {:>16.0} {:>14.0}   {}",
                sc.to_uppercase(),
                mode,
                median(&rss).unwrap_or(0.0),
                median(&flt).unwrap_or(0.0),
                match median(&ev) {
                    Some(v) => format!("evicted {v:.0} MiB"),
                    None => String::new(),
                }
            );
        }
    }

    // ---- validity checks ---------------------------------------------------
    // A run that fails one of these is not a slow result, it is a void one.
    println!();
    println!("validity checks");
    let mut failures = Vec::new();
    let med_for = |sc: &str, mode: &str, f: &dyn Fn(&Rep) -> Option<f64>| -> Option<f64> {
        let mut v: Vec<f64> = reps
            .iter()
            .filter(|r| r.scenario == sc && r.mode == mode)
            .filter_map(f)
            .collect();
        v.sort_by(f64::total_cmp);
        median(&v)
    };
    let mut any = false;
    for mode in ["cli", "server"] {
        let faults_f = |r: &Rep| Some(r.major_faults as f64);
        let ttft_f = |r: &Rep| r.ttft_exec_s;
        let evicted_f = |r: &Rep| r.evicted_kib.map(|k| k as f64);

        // DID THE EVICTION HAPPEN? Prefer direct evidence over the downstream
        // proxy. Where the eviction measured its own effect (a drop in
        // /proc/meminfo Cached) that is proof the mechanism ran, and the fault
        // count must NOT be allowed to void the run: Linux readahead plus
        // fault-around can satisfy a scan of a fully evicted mmap'd file with a
        // single major fault. Measured on an H100 node, a verified 500 MiB
        // eviction produced majflt=1 against majflt=0 warm, so `1 > 0` passed
        // this gate on what is indistinguishable from noise. Only where no
        // direct measurement exists (macOS `purge`, no /proc/meminfo) does the
        // fault delta carry the argument, and there it is strong: 11,426 vs 0.
        match med_for("frozen", mode, &evicted_f) {
            Some(kib) => {
                any = true;
                let ok = kib > 0.0;
                println!(
                    "- {} — {mode}: eviction dropped {:.0} MiB from the page cache ({})",
                    if ok { "PASS" } else { "**FAIL**" },
                    kib / 1024.0,
                    if ok {
                        "measured directly; major_faults not gated on, readahead makes it weak"
                    } else {
                        "nothing left the page cache"
                    }
                );
                if !ok {
                    failures.push(format!("{mode} page-cache control"));
                }
            }
            None => {
                if let (Some(ff), Some(fc)) = (
                    med_for("frozen", mode, &faults_f),
                    med_for("cold", mode, &faults_f),
                ) {
                    any = true;
                    let ok = ff > fc;
                    println!(
                        "- {} — {mode}: FROZEN major faults {ff:.0} vs COLD {fc:.0} ({})",
                        if ok { "PASS" } else { "**FAIL**" },
                        if ok {
                            "eviction took effect; no direct measurement on this platform"
                        } else {
                            "eviction did NOT take effect"
                        }
                    );
                    if !ok {
                        failures.push(format!("{mode} page-cache control"));
                    }
                }
            }
        }
        if let (Some(tf), Some(tc)) = (
            med_for("frozen", mode, &ttft_f),
            med_for("cold", mode, &ttft_f),
        ) {
            any = true;
            let ok = tf > tc;
            println!(
                "- {} — {mode}: FROZEN ttft_exec {tf:.3}s vs COLD {tc:.3}s{}",
                if ok { "PASS" } else { "**FAIL**" },
                if ok {
                    ""
                } else {
                    "  (a frozen start should never be faster)"
                }
            );
            if !ok {
                failures.push(format!("{mode} frozen<cold"));
            }
        }
    }
    if !any {
        println!("- n/a — these compare FROZEN against COLD and this run has only one of them.");
    }
    if !failures.is_empty() {
        println!();
        println!(
            "{} check(s) failed: {}. Treat the affected rows as invalid.",
            failures.len(),
            failures.join(", ")
        );
    }
    println!("============================================================");
    failures
}

// ---------------------------------------------------------------------------
// Parity gate
// ---------------------------------------------------------------------------
/// Refuse to benchmark two backends that do not agree on output.
///
/// A broken dequant path can be *fast*, so timing a wrong computation is worse
/// than not timing at all. Enforced on short high-confidence prompts only:
/// greedy decoding follows argmax, so two different kernel stacks legitimately
/// split at near-ties deep inside a long open-ended generation, and gating on
/// that would block on ordinary floating-point noise.
///
/// The count prompt stays bare on purpose — no separator instruction. Priming
/// "separated by commas" makes the token after the final number a near-tie
/// between that comma and the closing period, and the one char that tie flips
/// is enough to fail the gate: it cost the apple-m5-max run at 29a7e7da its
/// granite numbers (#350's accumulation-order change flipped it on that chip
/// with every correctness test green). The e2e suite's bare "Count from 1 to
/// N." phrasing is the precedent.
const PARITY_PROMPTS: &[(&str, &str, usize)] = &[
    (
        "capital",
        "What is the capital of France? Answer in one word.",
        12,
    ),
    (
        "arith",
        "What is 17 plus 25? Reply with just the number.",
        12,
    ),
    ("count", "Count from 1 to 10.", 40),
];

/// GLM-4.5-Air-3bit swaps the count prompt for a third short factual one.
///
/// Its 3-bit thought preamble ties at 0.0–0.5 logits on every procedural
/// phrasing we measured (bare count, comma-instructed count, a months
/// listing), while `scr`'s default TurboQuant 4-bit KV cache —
/// which the mlx-lm reference does not share, it runs fp16 KV — shifts
/// logits past exactly those ties: the bare count flipped at a 0.25-margin
/// step, while capital's 0.5 and arith's 2.25 held. The load path is not in
/// question — a build without the turboquant feature is byte-identical to
/// mlx-lm on all 40 count tokens — so this is the gate asking a question the
/// codec difference can answer, not a load-path defect. "sky" holds a 1.25
/// top-2 margin, five times the flip, and the TurboQuant build agrees with
/// mlx-lm on it exactly. Any model added here gets its margins measured the
/// same way first (per-step top-2 gaps along the greedy path, both sides).
const PARITY_PROMPTS_GLM_4_5_AIR_3BIT: &[(&str, &str, usize)] = &[
    (
        "capital",
        "What is the capital of France? Answer in one word.",
        12,
    ),
    (
        "arith",
        "What is 17 plus 25? Reply with just the number.",
        12,
    ),
    (
        "sky",
        "What color is the sky on a clear day? Answer in one word.",
        12,
    ),
];

/// Qwen3.6-35B-A3B swaps capital and arith for two prompts with measured
/// headroom. Its template prefills the open think tag (`simd\n`), so the
/// 12-token budgets of the default set die inside the thinking preamble
/// before any deterministic answer exists — and the first preamble token is
/// a near-tie ('Here' 25.75 vs 'Thinking' 25.25 on capital, a 0.5-logit gap
/// that mlx-lm 0.32.0 and scratchy land on opposite sides of; both prompts
/// also pass the load path — `count` agrees on all 40 tokens). `week` holds
/// a 2.125 top-2 margin and `colors` a 2.75, and both agree with mlx-lm
/// exactly on all 40 tokens. The same measurement rule as GLM-4.5-Air-3bit
/// applies: per-step top-2 gaps along the greedy path, both sides.
const PARITY_PROMPTS_QWEN3_6_35B_A3B: &[(&str, &str, usize)] = &[
    (
        "week",
        "How many days are in a week? Answer with just the number.",
        40,
    ),
    ("colors", "List the primary colors.", 40),
    ("count", "Count from 1 to 10.", 40),
];

/// The gate's prompts for a model, by the `--model` id it was resolved from.
/// Models that cannot honestly pass the default set get their own, chosen by
/// measurement — never by loosening the comparison, which stays exact-match.
fn parity_prompts(model: &str) -> &'static [(&'static str, &'static str, usize)] {
    if model.contains("GLM-4.5-Air-3bit") {
        PARITY_PROMPTS_GLM_4_5_AIR_3BIT
    } else if model.contains("Qwen3.6-35B-A3B") {
        PARITY_PROMPTS_QWEN3_6_35B_A3B
    } else {
        PARITY_PROMPTS
    }
}

fn normalize(s: &str, backend: Backend) -> String {
    // Same line classifier the TTFT clock uses: scratchy's tracing goes to
    // stdout, and without this every scratchy answer carries its INFO lines
    // and the gate fails on outputs that agree exactly.
    s.lines()
        .filter(|l| !is_prelude(backend, l))
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// How far below the reference's own greedy answer scratchy's may score, in mean log-probability
/// per token under the reference, teacher-forced. A correct stack that breaks a near-tie
/// differently writes text the reference finds about as likely as its own; a wrong computation
/// writes text it finds far less likely, at nearly every token. Measured on granite-4.2-3b's
/// count answer (base M5, mlx-lm 0.31.4): the reference's greedy answer -0.079 a token,
/// scratchy's under TurboQuant 4-bit KV -0.141 (0.06 below, though one of its tokens sits 1.5
/// logits behind the reference's top), and the same answer with its ids shifted by one -12.17
/// (12.1 below). The bar sits about 8x above that noise and 24x below that defect. Judging the
/// whole answer, not its worst token, is what keeps a single drifted near-tie inside a thought
/// preamble from failing a model whose load path is exact.
const SCORE_NATS: f64 = 0.5;

/// What the score command found on one answer ([`SCORE_NATS`]).
#[derive(serde::Deserialize)]
struct Ties {
    tokens: usize,
    differ: Vec<Tie>,
    max_gap: f64,
    /// Scratchy's answer: mean log-probability per token under the reference, teacher-forced.
    mean_logprob: f64,
    /// The reference's own greedy answer of the same length, scored the same way.
    reference_mean_logprob: f64,
}

#[derive(serde::Deserialize)]
struct Tie {
    at: usize,
    scratchy: String,
    mlx_lm: String,
    gap: f64,
}

impl Ties {
    /// How far below the reference's own answer scratchy's scores, in nats a token.
    fn shortfall(&self) -> f64 {
        self.reference_mean_logprob - self.mean_logprob
    }

    /// None when the reference finds the answer about as likely as its own, else why not. No
    /// token differing is the reference's own greedy answer, whose text differs only in how the
    /// two print it (mlx_lm.generate shows gpt-oss's special tokens, `scr chat` drops them).
    fn defect(&self) -> Option<String> {
        (self.shortfall() > SCORE_NATS).then(|| {
            format!(
                "the reference scores it {:.3} nats a token below its own answer ({:.3} vs {:.3}; \
                 at most {SCORE_NATS})",
                self.shortfall(),
                self.mean_logprob,
                self.reference_mean_logprob
            )
        })
    }
}

/// The answer token ids `scr chat` prints with `VLLM_PRINT_TOKEN_IDS` set (`[diag] token_ids=[..]`).
fn diag_token_ids(stderr: &str) -> Option<Vec<u32>> {
    let line = stderr
        .lines()
        .rev()
        .find(|l| l.contains("[diag] token_ids="))?;
    let list = line.split("token_ids=").nth(1)?;
    let list = &list[..=list.find(']')?];
    serde_json::from_str(list).ok()
}

/// The reference side of the parity gate, one process for every prompt so it loads the model
/// once (scripts/parity_ties.py). It reads one JSON request a line on stdin and writes one JSON
/// reply a line on stdout: `{"prompt", "max_tokens"}` asks for its greedy answer (`{"text"}`),
/// `{"prompt", "tokens"}` for its score of the other side's answer ([`Ties`]).
struct Runner {
    child: Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    stderr: PathBuf,
    backend: Backend,
}

impl Runner {
    fn spawn(argv: &[String], backend: Backend) -> Result<Self> {
        // One file per runner: gates in one process (tests run as its threads) must not share it.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stderr =
            std::env::temp_dir().join(format!("parity-runner-{}-{n}.err", std::process::id()));
        let mut child = Command::new(&argv[0])
            .args(&argv[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&stderr)?)
            .spawn()
            .with_context(|| format!("failed to exec {}", argv[0]))?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = BufReader::new(child.stdout.take().expect("piped"));
        Ok(Self {
            child,
            stdin,
            stdout,
            stderr,
            backend,
        })
    }

    /// Send one request and read its reply, skipping any line that is not JSON (a library
    /// printing to stdout). A child that exits first crashed.
    fn ask<T: serde::de::DeserializeOwned>(
        &mut self,
        req: serde_json::Value,
        name: &str,
    ) -> Result<T> {
        let backend = self.backend;
        let mut line = String::new();
        if writeln!(self.stdin, "{req}").is_ok() {
            while matches!(self.stdout.read_line(&mut line), Ok(n) if n > 0) {
                if line.trim_start().starts_with('{') {
                    return serde_json::from_str(&line).with_context(|| {
                        format!("the {backend:?} child's reply on the {name} prompt: {line}")
                    });
                }
                line.clear();
            }
        }
        let status = self.child.wait().map(|s| s.to_string()).unwrap_or_default();
        let err = std::fs::read(&self.stderr).unwrap_or_default();
        let tail = String::from_utf8_lossy(&err[err.len().saturating_sub(STDERR_TAIL_BYTES)..]);
        anyhow::bail!(
            "the {backend:?} child crashed on the {name} prompt: {status}; its stderr ended:\n{}",
            tail.trim()
        )
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.stderr);
    }
}

#[derive(serde::Deserialize)]
struct Answer {
    text: String,
}

fn parity_gate(
    a_cmd: &[String],
    a_backend: Backend,
    b_cmd: &[String],
    b_backend: Backend,
    model: &str,
) -> Result<()> {
    println!("=== parity gate: same model, greedy, high-confidence prompts ===");
    let prompts = parity_prompts(model);
    // `scr chat` prints its answer's token ids with VLLM_PRINT_TOKEN_IDS set, which the score
    // reads; only that child gets it.
    let a_cmd: Vec<String> = ["/usr/bin/env", "VLLM_PRINT_TOKEN_IDS=1"]
        .iter()
        .map(|s| s.to_string())
        .chain(a_cmd.iter().cloned())
        .collect();
    // Every prompt on this side first, so the reference's copy of the weights is never
    // resident next to it. A side that crashes after printing part of an answer would
    // otherwise read as a mismatch, and send the reader hunting a dequant bug.
    let a_side = prompts
        .iter()
        .map(|(name, prompt, ntok)| {
            let rep = run_cli(&expand(&a_cmd, prompt, *ntok), a_backend)
                .with_context(|| format!("the {a_backend:?} child crashed on the {name} prompt"))?;
            if let Some(why) = rep.crash {
                anyhow::bail!("the {a_backend:?} child crashed on the {name} prompt: {why}");
            }
            Ok((normalize(&rep.text, a_backend), rep.stderr_tail))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut runner = Runner::spawn(b_cmd, b_backend)?;
    let b_side = prompts
        .iter()
        .map(|(name, prompt, ntok)| {
            let r: Answer = runner.ask(
                serde_json::json!({"prompt": prompt, "max_tokens": ntok}),
                name,
            )?;
            Ok(normalize(&r.text, b_backend))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut failures = Vec::new();
    for (((name, prompt, _), (a, a_err)), b) in prompts.iter().zip(&a_side).zip(&b_side) {
        let agree = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
        let common = a.chars().count().min(b.chars().count());
        let exact = common > 0 && agree == common;
        if exact {
            println!("  {name:<9} OK    agree {agree}/{common} chars");
            continue;
        }
        // Where the text differs, the reference judges each token scratchy picked: a near-tie
        // passes, anything else fails.
        let judged = diag_token_ids(a_err)
            .with_context(|| {
                format!("the {a_backend:?} child printed no token ids on the {name} prompt")
            })
            .and_then(|ids| {
                runner.ask::<Ties>(serde_json::json!({"prompt": prompt, "tokens": ids}), name)
            });
        let verdict = match judged {
            Ok(t) if t.differ.is_empty() => {
                println!(
                    "  {name:<9} OK    every one of its {} tokens is mlx-lm's top (the text differs \
                     only in how it prints)",
                    t.tokens
                );
                continue;
            }
            Err(e) => Err(format!("{e:#}")),
            Ok(t) => match t.defect() {
                None => Ok(t),
                Some(why) => {
                    print_ties(&t);
                    Err(why)
                }
            },
        };
        match verdict {
            Ok(t) => {
                println!(
                    "  {name:<9} TIE   agree {agree}/{common} chars; {:.3} nats a token below the \
                     reference's own answer; {} token(s) not its top, at most {:.3} logits",
                    t.shortfall(),
                    t.differ.len(),
                    t.max_gap
                );
                print_ties(&t);
            }
            Err(why) => {
                println!("  {name:<9} FAIL  agree {agree}/{common} chars ({why})");
                println!("      a: {a}");
                println!("      b: {b}");
                failures.push(*name);
            }
        }
    }
    anyhow::ensure!(
        failures.is_empty(),
        "parity gate failed on {}: these have deterministic answers, so a mismatch points at the \
         load path (wrong quant preset, group size, or dequant), not floating-point noise. \
         Every timing below would be measuring a different computation. Refusing to benchmark.",
        failures.join(", ")
    );
    println!("  PARITY OK — all high-confidence prompts match, up to near-ties.");
    Ok(())
}

fn print_ties(t: &Ties) {
    for d in &t.differ {
        println!(
            "      token {:>3}: scratchy {:?}, mlx-lm {:?}, {:.3} logits behind",
            d.at, d.scratchy, d.mlx_lm, d.gap
        );
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
pub(crate) fn run(args: &BenchStartupArgs) -> Result<()> {
    let ex = &args.exec_opts;
    // clap's `requires` already guarantees --child-cmd is present with --exec,
    // and ChildCommand's parser has split it and rejected an empty command.
    let child = ex
        .child_cmd
        .as_ref()
        .context("--exec needs --child-cmd (clap should have enforced this)")?;
    let argv = child.argv.clone();

    // Framework/mode combinations that cannot be measured are refused before a
    // child is spawned, rather than producing a number that means something
    // other than its label.
    if ex.mode == Mode::Cli
        && let Some(why) = ex.backend.rejects_cli_mode()
    {
        anyhow::bail!(
            "--backend {:?} cannot be used with --mode cli. {why}",
            ex.backend
        );
    }

    // CLI mode puts the prompt on the child's command line, so the caller has
    // to say where it goes — the flag differs per framework and this harness
    // deliberately knows nothing about any framework's flags.
    anyhow::ensure!(
        ex.mode != Mode::Cli || child.has_placeholder(),
        "--mode cli needs a {{prompt}} placeholder in --child-cmd, e.g.\n  \
         --child-cmd \"target/release/scr chat -m M -q {{prompt}} \
         --max-tokens {{output_len}}\""
    );
    // Server mode polls `--port` for readiness while the child listens on
    // whatever its own command line says. A disagreement is not a small
    // mistake: the harness waits out `--ready-timeout-s` (600 s by default)
    // against a port nobody is listening on, once per repetition, and then
    // reports it as the framework failing to start.
    if ex.mode == Mode::Server
        && let Some(child_port) = child.port()
    {
        anyhow::ensure!(
            child_port == ex.port,
            "--port {} but --child-cmd tells the child to listen on {child_port}. \
             The harness polls --port for readiness, so these must agree — pass \
             `--port {child_port}`.",
            ex.port
        );
    }
    anyhow::ensure!(
        ex.parity_cmd.is_none() || child.has_placeholder(),
        "the parity gate runs --child-cmd in CLI mode, so it needs a {{prompt}} placeholder"
    );

    let model = args.resolved_model().map_err(|e| anyhow::anyhow!(e))?;
    let agent = crate::http::agent(false);
    let ctx = Ctx {
        agent: &agent,
        base_url: format!("http://127.0.0.1:{}", ex.port),
        model: &model,
        input_len: ex.input_len,
        output_len: ex.output_len,
        ready_timeout: Duration::from_secs(ex.ready_timeout_s),
        poll: Duration::from_millis(ex.poll_interval_ms),
        settle: Duration::from_secs_f64(ex.settle_s),
    };

    if let Some(ref other) = ex.parity_cmd {
        parity_gate(&argv, ex.backend, &other.argv, Backend::MlxLm, &model)?;
    }

    // Provenance: a number without its machine state is not a result.
    println!("model    : {model}");
    println!("child    : {}", child.raw);
    println!("backend  : {:?}  mode: {:?}", ex.backend, ex.mode);
    println!("evict    : {:?}  scenarios: {:?}", ex.evict, ex.scenarios);
    println!(
        "os       : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    let scenarios = &ex.scenarios;

    // Fail before measuring, not after the first eviction attempt has already
    // destroyed the cache state a FROZEN rep needed.
    if scenarios.contains(&Scenario::Frozen) {
        preflight_evict(ex.evict, &ex.evict_path)?;
    }

    let mut reps: Vec<Rep> = Vec::new();
    // Has any child been launched yet in this run? COLD and WARM both mean
    // "the caches are populated", which is only true once something has run.
    let mut launched = false;
    for &sc in scenarios {
        let n = if sc == Scenario::Warm { 1 } else { ex.reps };
        for rep in 0..n {
            // FROZEN: remove derived on-disk caches first, then evict the page
            // cache, so the removals above cannot repopulate it.
            let mut evicted_kib = None;
            if sc == Scenario::Frozen {
                for p in &ex.remove_path {
                    let _ = std::fs::remove_dir_all(p);
                }
                evicted_kib = evict(ex.evict, &ex.evict_path)?;
            }

            // PRIME. A COLD rung means "you ran this before" — but the first
            // launch in a fresh run has never touched the binary or the
            // weights, so without this it silently measures FROZEN instead.
            // Observed on a Mac before this existed: COLD rep 0 took 7.935 s
            // with ~31,570 major faults while rep 1 took 1.218 s with ~0, so
            // the rung's own median averaged a frozen start with a cold one.
            // One throwaway launch, discarded, and only when nothing has run
            // yet: a FROZEN rep earlier in the list has already populated the
            // caches, so priming after one would be wasted work.
            if !launched && sc != Scenario::Frozen {
                eprintln!(
                    "--- priming ({sc:?} needs populated caches; this launch is discarded) ---"
                );
                let warmup_prompt = build_prompt(ex.seed, ex.input_len);
                match ex.mode {
                    Mode::Cli => {
                        run_cli(&expand(&argv, &warmup_prompt, ex.output_len), ex.backend)?;
                    }
                    Mode::Server => {
                        run_server(&ctx, &argv, &warmup_prompt, 0, ex.seed)?;
                    }
                }
                // `launched` is set below once the measured rep completes; no
                // need to set it here, and doing so reads as dead.
            }

            let seed = ex.seed + rep as u64 * 17;
            let prompt = build_prompt(seed, ex.input_len);
            eprintln!("--- {sc:?}/{:?} rep {rep} ---", ex.mode);

            let mut r = match ex.mode {
                Mode::Cli => run_cli(&expand(&argv, &prompt, ex.output_len), ex.backend)?,
                Mode::Server => run_server(
                    &ctx,
                    &argv,
                    &prompt,
                    if sc == Scenario::Warm {
                        ex.warm_requests
                    } else {
                        0
                    },
                    seed,
                )?,
            };
            r.scenario = format!("{sc:?}").to_lowercase();
            r.mode = format!("{:?}", ex.mode).to_lowercase();
            r.rep = rep;
            r.evicted_kib = evicted_kib;
            if let Some(t) = r.ttft_exec_s {
                eprintln!("    ttft_exec = {t:.3} s");
            }
            reps.push(r);
            launched = true;
        }
    }

    let failures = report(&reps, ex.poll_interval_ms);

    if let Some(ref path) = args.output_json {
        std::fs::write(path, serde_json::to_string_pretty(&reps)?)?;
        eprintln!("results written to {path}");
    }
    // A run that observed no first token measured nothing, and must not look
    // like success to a script. The report above is already empty in that case,
    // but an exit code of 0 would say otherwise — and the whole point of this
    // harness is that a measurement which did not happen fails loudly.
    anyhow::ensure!(
        reps.iter().any(|r| r.ttft_exec_s.is_some()),
        "no repetition observed a first token, so nothing was measured. Likely causes: \
         the child never wrote generated text to stdout (CLI mode reads stdout only), \
         every line it did write was classified as banner (see `--backend`), or the \
         server answered /v1/models but returned no streamed content."
    );
    anyhow::ensure!(
        failures.is_empty(),
        "validity checks failed; the run is void"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prelude_skips_banners_not_tokens() {
        assert!(is_prelude(Backend::Scratchy, "Using model: foo/bar"));
        assert!(is_prelude(Backend::Scratchy, "   "));
        assert!(is_prelude(
            Backend::Scratchy,
            "2026-09-23T12:00:00.000000Z  INFO thing happened"
        ));
        assert!(!is_prelude(Backend::Scratchy, "Speculative decoding is"));
        assert!(is_prelude(Backend::MlxLm, "=========="));
        assert!(!is_prelude(Backend::MlxLm, "The capital of France"));
        // A short numeric-looking token must not be mistaken for a tracing line.
        assert!(!is_prelude(Backend::Scratchy, "42"));
    }

    #[test]
    fn prompts_are_deterministic_and_unique_per_seed() {
        assert_eq!(build_prompt(7, 64), build_prompt(7, 64));
        assert_ne!(build_prompt(7, 64), build_prompt(8, 64));
    }

    #[test]
    fn cell_carries_spread_and_rep_count() {
        assert_eq!(cell(&mut []), "—");
        assert_eq!(cell(&mut [1.5]), "1.500 x1");
        let s = cell(&mut [3.0, 1.0, 2.0]);
        assert!(s.starts_with("2.000 ("), "got {s}");
        assert!(s.ends_with("x3"), "got {s}");
    }

    #[test]
    fn percentile_is_the_one_in_serve_rs() {
        // Guards against a second percentile implementation drifting in here:
        // numpy.percentile([1,2,3,4], 50, method='linear') == 2.5
        assert_eq!(crate::serve::percentile(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), Some(2.5));
    }

    #[test]
    fn exec_flags_parse_and_default_sanely() {
        use clap::Parser;
        let a = BenchStartupArgs::try_parse_from([
            "startup",
            "-m",
            "org/model",
            "--exec",
            "--child-cmd",
            "scr serve org/model --port 8731",
            "--scenarios",
            "frozen,cold,warm",
            "--reps",
            "5",
        ])
        .expect("exec flags should parse");
        assert!(a.exec_opts.exec);
        assert_eq!(a.exec_opts.reps, 5);
        assert_eq!(a.exec_opts.mode, Mode::Server);
        assert_eq!(a.exec_opts.port, 8731);
        // clap splits and validates the list; no hand-rolled parsing remains.
        assert_eq!(
            a.exec_opts.scenarios,
            vec![Scenario::Frozen, Scenario::Cold, Scenario::Warm]
        );
        assert_eq!(a.exec_opts.backend, Backend::Scratchy);
        // The default list is typed too, not a string to be re-split later.
        let dflt = BenchStartupArgs::try_parse_from([
            "startup",
            "-m",
            "org/model",
            "--exec",
            "--child-cmd",
            "scr serve org/model",
        ])
        .unwrap();
        assert_eq!(
            dflt.exec_opts.scenarios,
            vec![Scenario::Cold, Scenario::Warm]
        );
        // The in-process path must keep working untouched when --exec is absent.
        let plain = BenchStartupArgs::try_parse_from(["startup", "-m", "org/model"]).unwrap();
        assert!(!plain.exec_opts.exec);
        assert_eq!(plain.num_iters_cold, 3);
    }

    #[test]
    fn normalize_strips_scratchy_tracing_so_parity_compares_answers() {
        let scr = "2026-09-28T20:37:08.687348Z INFO Using cached model: /x\n\
                   Using model: org/m\n\
                   2026-09-28T20:37:11.104104Z INFO TurboQuant KV: auto-selected\n\
                   1, 2, 3, 4, 5, 6, 7, 8, 9, 10.\n";
        // The runner (parity_ties.py) replies with the answer alone.
        let mlx = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10.\n";
        assert_eq!(
            normalize(scr, Backend::Scratchy),
            normalize(mlx, Backend::MlxLm)
        );
        assert_eq!(
            normalize(scr, Backend::Scratchy),
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10."
        );
    }

    #[test]
    fn placeholders_expand_for_any_framework_flag_spelling() {
        // scratchy spells it -q; mlx_lm.generate spells it --prompt. Neither is
        // known to this module, which is the point.
        let scr = vec![
            "scr".into(),
            "-q".into(),
            "{prompt}".into(),
            "-n".into(),
            "{output_len}".into(),
        ];
        assert_eq!(
            expand(&scr, "hello world", 32),
            vec!["scr", "-q", "hello world", "-n", "32"]
        );
        let mlx = vec!["python".into(), "--prompt".into(), "{prompt}".into()];
        assert_eq!(expand(&mlx, "hi", 8), vec!["python", "--prompt", "hi"]);
    }

    /// Typos are rejected at argument-parse time, by the type.
    ///
    /// The point of enumerating these rather than taking strings: a misspelled
    /// `--backend` used to be accepted and silently fall through to scratchy's
    /// banner rules, so an mlx-lm run would stop its clock on the `==========`
    /// separator and report an impossibly fast TTFT with no error at all.
    #[test]
    fn typos_are_rejected_by_the_types_not_discovered_at_runtime() {
        use clap::Parser;
        let bad = |extra: [&str; 2]| {
            let mut argv = vec![
                "startup",
                "-m",
                "org/model",
                "--exec",
                "--child-cmd",
                "scr serve org/model",
            ];
            argv.extend_from_slice(&extra);
            BenchStartupArgs::try_parse_from(argv)
        };
        assert!(bad(["--scenarios", "lukewarm"]).is_err(), "bad scenario");
        assert!(bad(["--backend", "mlx_lm"]).is_err(), "underscore typo");
        assert!(bad(["--backend", "nonesuch"]).is_err(), "unknown backend");
        assert!(bad(["--evict", "drop_caches"]).is_err(), "unknown strategy");
        // And the spellings that should work, do.
        assert!(bad(["--backend", "mlx-lm"]).is_ok());
        assert!(bad(["--scenarios", "frozen,cold,warm"]).is_ok());
    }

    /// `--exec` without a child is refused by clap, not by a runtime check.
    #[test]
    fn exec_requires_a_child_command() {
        use clap::Parser;
        assert!(
            BenchStartupArgs::try_parse_from(["startup", "-m", "org/model", "--exec"]).is_err(),
            "--exec alone should be rejected: there is no such thing as this mode without a child"
        );
    }

    /// An unquotable command is rejected when parsed, not when spawned.
    #[test]
    fn child_command_is_validated_at_parse_time() {
        use clap::Parser;
        let unterminated = BenchStartupArgs::try_parse_from([
            "startup",
            "-m",
            "org/model",
            "--exec",
            "--child-cmd",
            "scr serve 'unterminated",
        ]);
        assert!(unterminated.is_err(), "unbalanced quote should not parse");

        let ok = BenchStartupArgs::try_parse_from([
            "startup",
            "-m",
            "org/model",
            "--exec",
            "--child-cmd",
            "scr chat -q {prompt} --max-tokens {output_len}",
        ])
        .unwrap();
        let child = ok.exec_opts.child_cmd.as_ref().unwrap();
        assert!(child.has_placeholder());
        // Split happens before expansion, so a multi-word prompt stays one argv
        // element — the property that makes {prompt} safe.
        assert_eq!(child.argv[0], "scr");
        assert_eq!(child.argv.len(), 6);
    }

    /// vLLM in CLI mode is refused, because there is nothing there to time.
    #[test]
    fn vllm_has_no_cli_mode_to_measure() {
        assert!(Backend::Vllm.rejects_cli_mode().is_some());
        assert!(Backend::Scratchy.rejects_cli_mode().is_none());
        assert!(Backend::MlxLm.rejects_cli_mode().is_none());
    }

    /// A child that dies after printing part of an answer is a crash, carried
    /// with its exit status and the end of its stderr, so the parity gate can
    /// say so instead of reporting the half answer as a mismatch.
    #[test]
    fn a_crashed_child_reports_its_status_and_stderr() {
        let rep = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "echo partial; echo 'Traceback: json.loads failed' >&2; exit 3".into(),
            ],
            Backend::Scratchy,
        )
        .expect("a child that emitted a token still returns its rep");
        let crash = rep.crash.expect("a non-zero exit is a crash");
        assert!(crash.contains("exit 3"), "{crash}");
        assert!(crash.contains("json.loads failed"), "{crash}");

        let err = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "echo boom >&2; exit 2".into(),
            ],
            Backend::Scratchy,
        )
        .expect_err("no token and a non-zero exit is an error");
        assert!(format!("{err:#}").contains("boom"), "{err:#}");

        let ok = run_cli(&["/bin/echo".into(), "hi".into()], Backend::Scratchy).unwrap();
        assert!(ok.crash.is_none());
    }

    /// A grandchild that inherits stderr and outlives the child must not hang
    /// the reap: the wait for stderr is bounded.
    #[test]
    fn a_grandchild_holding_stderr_does_not_hang_run_cli() {
        let t0 = Instant::now();
        let rep = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "(sleep 30 >/dev/null &) ; echo hi; exit 1".into(),
            ],
            Backend::Scratchy,
        )
        .expect("the child emitted a token");
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "run_cli waited {:?} on an inherited pipe",
            t0.elapsed()
        );
        assert!(rep.crash.expect("exit 1 is a crash").contains("exit 1"));
    }

    /// A child that floods stderr is reported by its end, not all of it: the
    /// reader keeps a sliding STDERR_TAIL_BYTES however much it reads.
    #[test]
    fn a_flood_of_stderr_keeps_only_its_tail() {
        let rep = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "echo partial; head -c 1048576 /dev/zero | tr '\\0' 'x' >&2; echo >&2; echo 'last line' >&2; exit 4".into(),
            ],
            Backend::Scratchy,
        )
        .expect("the child emitted a token");
        let crash = rep.crash.expect("exit 4 is a crash");
        assert!(
            crash.contains("exit 4") && crash.ends_with("last line"),
            "{crash}"
        );
        assert!(
            crash.len() < STDERR_TAIL_BYTES + 200,
            "kept {} bytes",
            crash.len()
        );
    }

    #[test]
    fn parity_gate_reports_a_crash_not_a_mismatch() {
        let good: Vec<String> = ["/bin/sh", "-c", "echo {prompt}"]
            .map(String::from)
            .to_vec();
        let crashing: Vec<String> = ["/bin/sh", "-c", "echo 'killed by OOM' >&2; exit 1"]
            .map(String::from)
            .to_vec();
        let err = parity_gate(
            &good,
            Backend::Scratchy,
            &crashing,
            Backend::Scratchy,
            "mlx-community/Qwen3.6-35B-A3B-4bit",
        )
        .expect_err("a crashing side fails the gate");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("crashed") && msg.contains("killed by OOM"),
            "{msg}"
        );
        assert!(!msg.contains("load path"), "reported as a mismatch: {msg}");
    }

    /// The token ids `scr chat` prints with VLLM_PRINT_TOKEN_IDS set, from the end of its stderr.
    #[test]
    fn the_gate_reads_scratchys_token_ids_from_its_stderr() {
        let err = "INFO loading\n[diag] token_ids=[200005, 35644, 976] text=\"x\" finish_reason=Some(Length)\n";
        assert_eq!(diag_token_ids(err), Some(vec![200005, 35644, 976]));
        assert_eq!(diag_token_ids("INFO nothing here"), None);
    }

    /// The answer passes when the reference scores it within SCORE_NATS of its own, whatever
    /// its single worst token; it fails when the reference finds it far less likely.
    #[test]
    fn an_answer_the_reference_finds_as_likely_passes_and_a_wrong_one_fails() {
        let tie = |at, gap| Tie {
            at,
            scratchy: " seems".into(),
            mlx_lm: "'s".into(),
            gap,
        };
        // granite-4.2-3b's count answer under TurboQuant KV, as mlx-lm scored it on the base M5:
        // one token 1.5 logits behind, the whole answer 0.06 nats a token below the reference's.
        let granite = Ties {
            tokens: 40,
            differ: vec![tie(17, 1.5), tie(26, 0.25), tie(31, 1.0)],
            max_gap: 1.5,
            mean_logprob: -0.141,
            reference_mean_logprob: -0.079,
        };
        assert!(granite.defect().is_none());
        // The same answer with its ids shifted by one.
        let shifted = Ties {
            tokens: 40,
            differ: (0..40).map(|i| tie(i, 28.0)).collect(),
            max_gap: 49.7,
            mean_logprob: -12.17,
            reference_mean_logprob: -0.079,
        };
        assert!(shifted.defect().unwrap().contains("12.091 nats"));
        let none = Ties {
            tokens: 12,
            differ: vec![],
            max_gap: 0.0,
            mean_logprob: -0.2,
            reference_mean_logprob: -0.2,
        };
        assert!(
            none.defect().is_none(),
            "no token differing is the reference's own answer"
        );
    }

    /// Text that differs passes when the reference's score calls every differing token a
    /// near-tie, and fails when it does not.
    #[test]
    fn the_gate_passes_a_near_tie_the_score_command_measured() {
        let sh = |cmd: &str| -> Vec<String> { ["/bin/sh", "-c", cmd].map(String::from).to_vec() };
        let scratchy = sh("echo We need {prompt}; echo '[diag] token_ids=[1, 2, 3]' >&2");
        let reference = |ties: &str| {
            sh(&format!(
                r#"while read -r l; do case "$l" in *'"tokens"'*) echo '{ties}' ;; *) echo '{{"text": "The user"}}' ;; esac; done"#
            ))
        };
        let model = "mlx-community/some-model-4bit";
        let near = reference(
            r#"{"tokens": 3, "differ": [{"at": 0, "scratchy": "We", "mlx_lm": "The", "gap": 1.5}], "max_gap": 1.5, "mean_logprob": -0.141, "reference_mean_logprob": -0.079}"#,
        );
        parity_gate(
            &scratchy,
            Backend::Scratchy,
            &near,
            Backend::Scratchy,
            model,
        )
        .expect("an answer the reference finds as likely as its own passes");
        let far = reference(
            r#"{"tokens": 3, "differ": [{"at": 0, "scratchy": "We", "mlx_lm": "The", "gap": 9.5}], "max_gap": 9.5, "mean_logprob": -6.2, "reference_mean_logprob": -0.1}"#,
        );
        let err = parity_gate(&scratchy, Backend::Scratchy, &far, Backend::Scratchy, model)
            .expect_err("an answer the reference finds far less likely fails");
        assert!(format!("{err:#}").contains("load path"));
    }

    /// The gate asks GLM-4.5-Air-3bit and Qwen3.6-35B-A3B questions their
    /// near-tied thought preambles cannot flip, and every other model keeps
    /// the stronger default set.
    #[test]
    fn glm_3bit_gates_on_sky_not_count() {
        let names = |p: &'static [(&'static str, &'static str, usize)]| -> Vec<&'static str> {
            p.iter().map(|(n, _, _)| *n).collect()
        };
        let glm = parity_prompts("mlx-community/GLM-4.5-Air-3bit");
        assert_eq!(names(glm), vec!["capital", "arith", "sky"]);
        assert_eq!(
            names(parity_prompts("mlx-community/Qwen3.6-35B-A3B-4bit")),
            vec!["week", "colors", "count"]
        );
        for other in [
            "mlx-community/gemma-4-26b-a4b-it",
            "mlx-community/qwen3.6-27b-4bit",
        ] {
            assert_eq!(
                names(parity_prompts(other)),
                vec!["capital", "arith", "count"]
            );
        }
    }

    /// Banner-only output must yield NO measurement, not a fast one.
    ///
    /// This is the other half of the first-content-byte contract: a child that
    /// prints only a prelude has not produced a token, so `ttft_exec` must stay
    /// `None` and the caller must be able to tell. Verified against a real child
    /// rather than a string, because the byte loop and the classifier have to
    /// agree — and a run of only such reps exits non-zero (see `run`).
    #[test]
    fn banner_only_child_measures_nothing() {
        let rep = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                "echo 'Using model: fake'; echo".into(),
            ],
            Backend::Scratchy,
        )
        .expect("child runs");
        assert!(
            rep.ttft_exec_s.is_none(),
            "a banner-only child reported ttft_exec = {:?}; the clock stopped on the banner",
            rep.ttft_exec_s
        );
    }

    /// The port the harness polls and the port the child binds must agree.
    ///
    /// Reading the child's own `--port` is the whole point: they are independent
    /// flags, and a mismatch costs one `--ready-timeout-s` per repetition —
    /// 600 s by default — polling a port nobody listens on, reported as the
    /// framework failing to start. A child that names no port is left alone,
    /// because the port may come from a config file or the environment.
    #[test]
    fn a_child_told_to_use_another_port_is_refused_not_polled() {
        use clap::Parser;
        // A child that cannot exist, so the agreeing case below cannot start a
        // real server on whatever machine runs the tests.
        let args = |cmd: &str, extra: &[&str]| {
            let mut v = vec!["startup", "-m", "org/model", "--exec", "--child-cmd", cmd];
            v.extend_from_slice(extra);
            BenchStartupArgs::try_parse_from(v).expect("flags parse")
        };
        let port_of = |cmd: &str| {
            args(cmd, &[])
                .exec_opts
                .child_cmd
                .as_ref()
                .expect("clap parsed the child command")
                .port()
        };
        assert_eq!(port_of("vllm serve M --port 8821"), Some(8821));
        assert_eq!(port_of("vllm serve M --port=8821"), Some(8821));
        assert_eq!(port_of("scr serve M"), None);

        let args = |extra: &[&str]| args("/nonexistent/vllm serve M --port 8821", extra);
        let msg = run(&args(&[]))
            .expect_err("the default port disagrees with the child's 8821")
            .to_string();
        assert!(
            msg.contains("8821") && msg.contains("must agree"),
            "the refusal must name the child's port: {msg:?}"
        );

        // Agreement gets past the guard. What fails afterwards is not this
        // test's business, only that this refusal is gone.
        let msg = run(&args(&["--port", "8821"]))
            .expect_err("/nonexistent/vllm cannot be spawned")
            .to_string();
        assert!(
            !msg.contains("must agree"),
            "agreeing ports were refused: {msg:?}"
        );
    }

    /// A server is not always one process: vLLM's API server spawns
    /// `VLLM::EngineCore` separately, and killing only the direct child left
    /// that engine holding the whole GPU. Liveness is checked here by watching
    /// a file the grandchild appends to, not by signalling its pid — an orphan
    /// stays signalable for as long as it is an unreaped zombie, and the CUDA
    /// pod's init is `sleep`, which never reaps.
    #[test]
    fn teardown_kills_the_processes_the_child_itself_spawned() {
        let f = std::env::temp_dir().join(format!("scr-group-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&f);
        let argv: Vec<String> = vec![
            "/bin/sh".into(),
            "-c".into(),
            // `exec` makes the grandchild the only writer, so the file can only
            // keep growing if the teardown missed it. The loop is bounded
            // because a grandchild that escapes has no parent left to stop it.
            format!(
                "(for _ in $(seq 100); do printf . >> {f}; sleep 0.05; done) & exec sleep 20",
                f = f.display()
            ),
        ];
        let mut child = spawn_child(&argv).expect("/bin/sh spawns");
        let len = || std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
        for _ in 0..200 {
            if len() > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(len() > 0, "the grandchild never started writing");

        let _ = kill_group(&mut child);
        let at_teardown = len();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(
            len(),
            at_teardown,
            "the grandchild outlived the teardown and kept writing"
        );
        let _ = std::fs::remove_file(&f);
    }

    /// A server that dies during startup must report WHY, not how it was reaped.
    ///
    /// `wait_ready` calls `try_wait`, which reaps the child, so the `wait4` in
    /// `run_server`'s cleanup then fails with ECHILD. While that reap was
    /// `?`-ed before the measurement error, every failed server start —
    /// bad flag, missing dependency, OOM — surfaced as `wait4(<pid>) returned
    /// -1` and the real diagnosis was discarded. Observed against vLLM, whose
    /// engine core died on a missing build tool: the message named neither vLLM
    /// nor an exit status, and the cause took a hand-run server to find.
    #[test]
    fn a_child_that_dies_before_ready_reports_why_not_how_it_was_reaped() {
        let agent = crate::http::agent(false);
        let ctx = Ctx {
            agent: &agent,
            // Nothing is listening here, and nothing will be: the child exits
            // immediately, so readiness polling must notice the death rather
            // than run out the timeout.
            base_url: "http://127.0.0.1:1".into(),
            model: "unused",
            input_len: 8,
            output_len: 4,
            ready_timeout: Duration::from_secs(10),
            poll: Duration::from_millis(20),
            settle: Duration::from_millis(0),
        };
        let err = run_server(
            &ctx,
            &["/bin/sh".into(), "-c".into(), "exit 3".into()],
            "hello",
            0,
            1,
        )
        .expect_err("a child that exits 3 cannot become ready");
        let msg = err.to_string();

        assert!(
            msg.contains("exited before becoming ready"),
            "expected the startup diagnosis, got {msg:?}"
        );
        assert!(
            !msg.contains("wait4"),
            "the reap error masked the real one again: {msg:?}"
        );
    }

    /// This test process's own peak RSS, in the units `rss_to_mib` reads.
    fn self_peak_rss_mib() -> f64 {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `ru` is an initialized local that getrusage only writes.
        assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) }, 0);
        rss_to_mib(ru.ru_maxrss)
    }

    /// A real child, reaped with wait4, must report ITS OWN usage.
    ///
    /// This is the regression guard for the bug a run on a Mac exposed: with
    /// `getrusage(RUSAGE_CHILDREN)` the second child's "peak RSS" was the amount
    /// by which it exceeded the first child's high-water mark, which reported a
    /// live server at 1 MiB. Run a big child then a small one; the small one
    /// must not inherit the big one's figure, and the fault count must not be a
    /// difference of running totals.
    #[test]
    fn wait4_attributes_usage_to_the_child_that_exited() {
        let big = run_cli(
            &[
                "/bin/sh".into(),
                "-c".into(),
                // Touch ~64 MiB so this child's peak RSS is unmistakable.
                "s=$(head -c 67108864 /dev/zero | tr '\\0' 'x'); echo ${#s}".into(),
            ],
            Backend::Scratchy,
        )
        .expect("big child runs");
        let small = run_cli(&["/bin/echo".into(), "hi".into()], Backend::Scratchy)
            .expect("small child runs");

        assert!(
            big.peak_rss_mib > small.peak_rss_mib,
            "the 64 MiB child ({:.1} MiB) should out-measure /bin/echo ({:.1} MiB); \
             if these are equal or inverted, usage is being read from the process-wide \
             high-water mark again",
            big.peak_rss_mib,
            small.peak_rss_mib
        );
        // The earlier, larger child must not leak into the later one. Linux's
        // exec records the old address space's high-water RSS into the child's
        // ru_maxrss, and std spawns with a vfork-style posix_spawn that shares
        // this process's, so /bin/echo's floor is this test process's own peak
        // (which grows with the binary), not a fixed figure. The 64 MiB child
        // leaking in would put it 64 MiB above that floor.
        let own = self_peak_rss_mib();
        assert!(
            small.peak_rss_mib < own + 16.0,
            "/bin/echo reported {:.1} MiB against this process's own {:.1} MiB",
            small.peak_rss_mib,
            own
        );
        // Per-child counters can be zero, never negative — a negative value is
        // the signature of subtracting two running totals.
        assert!(small.major_faults >= 0 && big.major_faults >= 0);
    }

    #[test]
    fn rss_units_differ_by_platform() {
        // Linux getrusage reports KiB, macOS bytes.
        let expect = if cfg!(target_os = "macos") {
            1.0
        } else {
            1024.0
        };
        assert_eq!(rss_to_mib(1_048_576), expect);
    }
}
