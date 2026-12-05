// SPDX-License-Identifier: Apache-2.0

//! #546's concurrency leg: two tracked `OP_ORDERING` streams, one cross-stream RAW
//! hazard, one shared card — correct ordering with NO host-side lock, carried by the
//! hazard tracker the rest of #546 ported.
//!
//! ```bash
//! cargo run --release --example hazard_concurrency --features spyre-hw
//! ```
//!
//! Two rounds over the same 512 MiB device buffer:
//!
//! - **Round 1 (tracked)**: stream A H2D-writes a new pattern; the moment A's launch
//!   returns — its op registered with the tracker and its DMA in flight — stream B, on
//!   its own thread, D2H-reads the SAME buffer. The tracker's RAW edge parks B inside
//!   its own launch until A's completion signals, so B's readback can only ever see
//!   A's pattern, and B's launch measurably waits out A's DMA. THAT is the ordering
//!   demo: concurrent submission, tracker-carried ordering, data integrity asserted.
//! - **Round 2 (control, untracked)**: identical shapes with `track_hazards = false` —
//!   B's launch returns immediately (no edge, no park; `runtime_stream.hpp:85-86`:
//!   unregistered streams are user-owned and never edged). Ordering is then the
//!   caller's obligation; the round only REPORTS what the racing read saw (old, new,
//!   or torn) — it cannot assert it, by design.
//!
//! What the park costs is RACY, not fixed: it is whatever of A's write is still in
//! flight when A's launch returns, which is a race between the host's per-chunk
//! submission and the card's drain during the launch. B's own submission varies by
//! several ms run to run, so a pair can come out noise-negative (`saturating_sub`
//! prints that as 0). The ORDERING the edge buys is the leg's claim, asserted on every
//! word; the park print is an observation of a race outcome, never asserted. The park
//! mechanism itself — park, wake, poison — is what the flex-rs `hazard_edge_tests` pin.
//!
//! Host buffers are page-aligned [`HostBuf`]s, lent to the stream's plain doors as
//! [`HostLead`] / [`HostLeadMut`], so every transfer DMAs the bytes in place: patterns are
//! laid as `u64` words through `as_chunks_mut::<8>()`, and the readback is compared
//! word-wise through `as_chunks::<8>()` — no pointer reinterpretation anywhere.

use std::time::{Duration, Instant};

use anyhow::anyhow;
use scratchy_target_spyre::host_buf::HostBuf;
use scratchy_target_spyre_card::pinned::{HostLead, HostLeadMut};
use scratchy_target_spyre_card::runtime::{CardRuntime as AnyCard, DevAddr, HwError, Stream};

/// A one-card probe: the card's runtime is a world of one's.
type CardRuntime<'a> = AnyCard<'a, scratchy_target_spyre::bundle_code::collective::TpWorld<1>>;

/// 512 MiB — see the module doc: the park B pays varies run to run with the
/// submission-vs-drain race, so the size buys assertion surface (67M words) and a B
/// submission that dwarfs the typical park.
const SIZE_BYTES: usize = 512 * 1024 * 1024;

/// A page-aligned host buffer holding the pattern of `xor`, word `i` = `pattern_word(i, xor)`.
fn pattern_buf(xor: u64) -> anyhow::Result<HostBuf> {
    let mut buf = HostBuf::zeroed(SIZE_BYTES).map_err(|e| anyhow!("pattern host buffer: {e}"))?;
    for (i, w) in buf.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *w = pattern_word(i, xor).to_le_bytes();
    }
    Ok(buf)
}

const OLD_XOR: u64 = 0xDEAD_BEEF_0000_0000;
const NEW_XOR: u64 = 0xC0FF_EE00_1111_1111;

fn words(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
}

/// The pattern word at index `i`, as `pattern_buf` lays it.
fn pattern_word(i: usize, xor: u64) -> u64 {
    (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ xor
}

/// One round: stage `old`, launch A's write of `new`, then race B's read on its own
/// thread. Returns (B's launch duration — the park, when tracked, B's readback).
fn run_round(
    card: &CardRuntime<'_>,
    track_hazards: bool,
    addr: &DevAddr,
) -> anyhow::Result<(Duration, Duration, HostBuf)> {
    let a = Stream::create_with(
        card,
        flex_rs::stream::RuntimeStreamPriority::Normal,
        flex_rs::stream::RuntimeStreamMode::OpOrdering,
        track_hazards,
    )
    .map_err(|e| anyhow!("stream A (track={track_hazards}): {e}"))?;
    let b = Stream::create_with(
        card,
        flex_rs::stream::RuntimeStreamPriority::Normal,
        flex_rs::stream::RuntimeStreamMode::OpOrdering,
        track_hazards,
    )
    .map_err(|e| anyhow!("stream B (track={track_hazards}): {e}"))?;

    // Start the buffer on a KNOWN old pattern so the readback can only be explained
    // by A's write landing (or not), never by stale device contents.
    let old = pattern_buf(OLD_XOR)?;
    a.h2d(HostLead::of(&old, SIZE_BYTES), addr)
        .map_err(|e| anyhow!("setup h2d: {e}"))?;
    a.synchronize().map_err(|e| anyhow!("setup sync: {e}"))?;
    drop(old);

    let new = pattern_buf(NEW_XOR)?;
    let mut readback =
        HostBuf::zeroed(SIZE_BYTES).map_err(|e| anyhow!("readback host buffer: {e}"))?;

    // A's launch returns with the op registered and its DMA in flight; B's thread
    // then races in. Tracked: B parks on A's outstanding write. Untracked: it
    // doesn't, and the read races the write.
    let t_write = Instant::now();
    let t_launch_a = {
        a.h2d(HostLead::of(&new, SIZE_BYTES), addr)
            .map_err(|e| anyhow!("A h2d: {e}"))?;
        t_write.elapsed()
    };

    // B races on a scoped thread — its stream borrows the card, so it cannot
    // leave this function's lifetime the way a 'static spawn demands.
    let (b_launch, readback) =
        std::thread::scope(|s| -> Result<(Duration, HostBuf), anyhow::Error> {
            let addr = addr.clone();
            let reader = s.spawn(move || -> Result<(Duration, HostBuf), HwError> {
                let t_b = Instant::now();
                b.d2h(HostLeadMut::of(&mut readback, SIZE_BYTES), &addr)?;
                let launch = t_b.elapsed();
                b.synchronize()?;
                Ok((launch, readback))
            });
            Ok(reader.join().map_err(|_| anyhow!("reader panicked"))??)
        })?;
    a.synchronize().map_err(|e| anyhow!("A sync: {e}"))?;
    let t_a = t_write.elapsed();
    println!(
        "[hazard-concurrency] track={track_hazards}: A launch {t_launch_a:?}, \
         A end-to-end {t_a:?}, B launch {b_launch:?}"
    );
    Ok((b_launch, t_a, readback))
}

fn main() -> anyhow::Result<()> {
    // ⭐ WITHOUT A SUBSCRIBER, flex's COMPLETION THREAD has nowhere to write its CB-error
    // lines — the `hmi_syndrome` / `qgi_syndrome` / `job_count` that name WHY a launch was
    // rejected (same lesson as `bundle_run_dev`).
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(std::io::stderr)
        .init();

    // ⭐ THE SERVE SPAN OF A ONE-SHOT PROBE IS THE PROBE ITSELF: the scope wraps every round,
    // so the card's completion thread lives exactly as long as the probe and joins at the
    // scope's close — plain locals, nothing leaked. The card is opened outside the scope (the
    // runtime built over it borrows it for longer than the scope's threads live), the rounds
    // run inside it.
    let table = scratchy_target_spyre_card::runtime::CardTable::enumerate()
        .map_err(|e| anyhow!("Spyre card table: {e}"))?;
    let world = scratchy_target_spyre_card::runtime::WorldCards::<
        scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
    >::claim(&table)
    .map_err(|e| anyhow!("{e}"))?;
    let cards = scratchy_target_spyre_card::runtime::WorldCards::join_opens(world.open_cards())
        .map_err(|e| anyhow!("{e}"))?;
    std::thread::scope(|scope| {
        let card = world
            .build_all(&cards, scope)
            .map_err(|e| anyhow!("{e}"))?
            .into_first();
        rounds(&card)
    })
}

/// The probe's body over its card — both rounds and the park report.
fn rounds(card: &CardRuntime<'_>) -> anyhow::Result<()> {
    let addr = DevAddr::alloc(
        card,
        flex_rs::address::ByteSize(SIZE_BYTES as u64),
        flex_rs::memory_region::MemoryType::Tensor,
    )
    .map_err(|e| anyhow!("alloc: {e}"))?;

    // ── Round 1: tracked OP_ORDERING streams — the RAW edge must order them. ──
    let (b_launch_tracked, _t_a, readback) = run_round(card, true, &addr)?;
    let mismatches: usize = words(&readback)
        .enumerate()
        .map(|(i, got)| usize::from(got != pattern_word(i, NEW_XOR)))
        .sum();
    anyhow::ensure!(
        mismatches == 0,
        "RAW edge FAILED: B's readback has {mismatches} words that are not A's pattern \
         — cross-stream ordering was not carried"
    );
    println!(
        "[hazard-concurrency] round 1 (tracked): readback == A's pattern \
         (every one of {} words)",
        SIZE_BYTES / 8
    );

    // ── Round 2 (control): untracked — same shapes, no edge, no park. ──
    let (b_launch_untracked, _t_a, readback) = run_round(card, false, &addr)?;
    // No assertion on WHAT the racing read saw — untracked means unordered, and a torn
    // read is a possible (not promised) outcome. Report it honestly.
    let matched_new = words(&readback)
        .enumerate()
        .all(|(i, w)| w == pattern_word(i, NEW_XOR));
    let matched_old = words(&readback)
        .enumerate()
        .all(|(i, w)| w == pattern_word(i, OLD_XOR));
    let saw = if matched_new {
        "A's new pattern (write had landed)"
    } else if matched_old {
        "the old pattern (write had not landed)"
    } else {
        "a TORN mix of both (the race the tracker exists to close)"
    };
    println!(
        "[hazard-concurrency] round 2 (control, untracked): B launch {b_launch_untracked:?} \
         (no park — submission only); the racing read saw {saw}"
    );

    // The number the leg exists to print: the tracked B's launch had to park out the
    // slice of A's write that was still in flight when A's launch returned, the
    // control B's launch did not — the difference IS the park, bounded by the pool
    // depth and racy run to run (the module doc's six-pair record). A single pair
    // can go noise-negative because B's own submission varies by several ms, which
    // `saturating_sub` reports as an honest zero rather than a panic. The pool depth
    // is printed as run configuration — it is the bound, and the knob the deep-pool
    // discriminator turned (FLEX_DATA_TRANSFER_BUFFER_COUNT), so an env override
    // shows up in the leg output instead of silently invalidating the framing.
    let park = b_launch_tracked.saturating_sub(b_launch_untracked);
    let pool_depth = flex_rs::flex_config::RuntimeConfig::data_transfer_buffer_count().value()
        * flex_rs::flex_config::RuntimeConfig::data_transfer_buffer_size().value();
    println!(
        "[hazard-concurrency] park delta: tracked B launch − control B launch = {park:?} \
         (A's still-in-flight slice at launch-return; bounded by the pool depth \
         {pool_depth} bytes — a staging-vs-drain race outcome, see the module doc)"
    );

    println!("[hazard-concurrency] LEG PASSED");
    Ok(())
}
