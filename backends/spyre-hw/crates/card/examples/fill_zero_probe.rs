// SPDX-License-Identifier: Apache-2.0

//! #1016's card leg: `Stream::fill_zero` on real hardware. The vendor's fill op
//! (`RuntimeOperationFill` / `SetHAFill`) had no caller anywhere in the tree before
//! #1016 — `zero_seg`'s card fill is its first use — so this is the proof the fill
//! control block actually writes zeros on a card, which no cardless test can show.
//! Cardless builds skip this example entirely via `required-features =
//! ["spyre-hw"]`.
//!
//! ```bash
//! cargo run --release --example fill_zero_probe --features spyre-hw
//! ```
//!
//! What it asserts, in order:
//!
//! 1. **Not-X first.** A non-zero pattern is H2D'd into a fresh region and read
//!    back — the readback must be non-zero, so a vacuous pass (a fill that
//!    no-ops against memory that happened to read zero) cannot clear the probe.
//! 2. **The fill zeroes every byte.** `fill_zero` over the region's
//!    `windows(WINDOW)` walk — the same single-chunk shapes `zero_seg` submits —
//!    then a D2H into a buffer pre-poisoned with `0xFF`: every byte must read 0.
//!    The region is one window plus a short tail (64 MiB + 4 KiB), so the walk
//!    and the fill both cross a window boundary.
//! 3. **The fill's rate is measured, not asserted** — printed for the record,
//!    since the load-time budget depends on it (the 16384 MB KV pool).

use std::time::Instant;

use anyhow::{Context, Result, anyhow};

use flex_rs::address::ByteSize;
use flex_rs::memory_region::MemoryType;
use scratchy_target_spyre::host_buf::HostBuf;
use scratchy_target_spyre_card::pinned::{HostLead, HostLeadMut};
use scratchy_target_spyre_card::runtime::{CardRuntime as AnyCard, DevAddr, Stream};

/// A one-card probe: the card's runtime is a world of one's.
type CardRuntime<'a> = AnyCard<'a, ktir_superdsc::collective::TpWorld<1>>;

/// The window step of `zero_seg`'s walk, mirrored here so the probe exercises
/// the same single-chunk shapes the loader submits.
const WINDOW: u64 = 64 << 20;
/// A short tail past one window, so the walk and the fill cross a boundary.
const TAIL: u64 = 4 << 12;

/// Deterministic pattern (xorshift64*) written over `out` — no `rand` dep, and a
/// fixed seed makes a mismatch reproducible byte for byte.
fn pattern_into(out: &mut [u8]) {
    let mut state = 0x1016u64;
    for chunk in out.chunks_mut(8) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let word = state.wrapping_mul(0x2545F4914F6CDD1D).to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
}

fn main() -> Result<()> {
    // ⭐ THE PROBE'S SERVE SPAN IS THE PROBE ITSELF: the card is opened outside the
    // scope (the runtime built over it borrows it for longer than the scope's threads
    // live), the probe runs inside it, and the card's completion thread joins at the
    // scope's close — plain locals, nothing leaked.
    let table = scratchy_target_spyre_card::runtime::CardTable::enumerate()
        .map_err(|e| anyhow!("Spyre card table: {e}"))?;
    let world = scratchy_target_spyre_card::runtime::WorldCards::<
        ktir_superdsc::collective::TpWorld<1>,
    >::claim(&table)
    .map_err(|e| anyhow!("{e}"))?;
    let cards = scratchy_target_spyre_card::runtime::WorldCards::join_opens(world.open_cards())
        .map_err(|e| anyhow!("{e}"))?;
    std::thread::scope(|scope| {
        let card = world
            .build_all(&cards, scope)
            .map_err(|e| anyhow!("{e}"))?
            .into_first();
        probe_body(&card)
    })
}

/// The probe's body over its card — poison, fill, verify.
fn probe_body(card: &CardRuntime<'_>) -> Result<()> {
    let stream = Stream::create(card).context("stream create")?;
    let total = WINDOW + TAIL;
    let dev =
        DevAddr::alloc(card, ByteSize(total), MemoryType::Tensor).context("device buffer alloc")?;

    // --- 1. not-X: the region really holds non-zero bytes before the fill ---
    let len = total as usize;
    let mut poison = HostBuf::zeroed(len).context("the pattern's host buffer")?;
    pattern_into(&mut poison);
    stream
        .h2d(HostLead::of(&poison, len), &dev)
        .context("H2D of the non-zero pattern")?;
    let mut before = HostBuf::zeroed(len).context("the readback's host buffer")?;
    stream
        .d2h(HostLeadMut::of(&mut before, len), &dev)
        .context("D2H of the poisoned region")?;
    stream.synchronize().context("synchronize")?;
    let nonzero = before.iter().filter(|&&b| b != 0).count();
    anyhow::ensure!(
        nonzero > 0,
        "the poisoned region read back all zero BEFORE the fill — the probe's \
         not-X arm failed, so its zero arm would prove nothing"
    );
    println!("poison: {nonzero} of {total} B read back non-zero before the fill");

    // --- 2. the fill zeroes every byte, across the window boundary ---
    let mut windows = 0usize;
    let t = Instant::now();
    for w in dev.windows(std::num::NonZeroU64::new(WINDOW).expect("a nonzero step")) {
        stream.fill_zero(&w).context("fill_zero over a window")?;
        windows += 1;
    }
    stream.synchronize().context("synchronize")?;
    let fill_secs = t.elapsed().as_secs_f64();
    println!(
        "fill: {windows} window(s), {total} B in {:.1} ms ({:.2} GB/s)",
        fill_secs * 1e3,
        total as f64 / fill_secs / 1e9
    );
    anyhow::ensure!(windows >= 2, "the walk must cross a window boundary");
    let mut after = HostBuf::zeroed(len).context("the fill's readback host buffer")?;
    after.fill(0xFF);
    stream
        .d2h(HostLeadMut::of(&mut after, len), &dev)
        .context("D2H of the filled region")?;
    stream.synchronize().context("synchronize")?;
    if let Some(off) = after.iter().position(|&b| b != 0) {
        return Err(anyhow!(
            "the fill left a non-zero byte at offset {off} (0x{off:x}) of {total}"
        ));
    }
    println!("fill_zero_probe: PASS");
    Ok(())
}
