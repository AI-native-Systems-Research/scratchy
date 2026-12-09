// SPDX-License-Identifier: Apache-2.0
//! ONE CARD, OPENED ALONE AND EXERCISED ONCE — the probe behind `spyre card info --probe`.
//!
//! The probe takes the path every serve takes, on one card: [`crate::runtime::Card`]'s open
//! (senlib's door), the card's runtime built over it (allocator, scheduler, launch stream), then
//! [`PROBE_ROUNDS`] host-to-device-to-host round trips on the card's launch stream, each read
//! back and compared byte for byte. Each step is reported as it lands ([`ProbeStep`]), so a
//! caller that stops hearing from the probe knows which step the card never finished: a card
//! that loses a completion leaves its round trip waiting in `synchronize`, and the caller's own
//! clock — not this module — is what names that.
//!
//! What it does NOT do: open a card another process holds (the caller reads that from sysfs
//! first and leaves such a card alone), launch compute, or keep anything on the card past its
//! own close.

use flex_rs::address::ByteSize;
use flex_rs::card::OpenRefusal;
use flex_rs::memory_region::MemoryType;
use scratchy_target_spyre::bundle_code::collective::TpWorld;

use scratchy_target_spyre::host_buf::HostBuf;

use crate::pinned::{HostLead, HostLeadMut};
use crate::runtime::{
    BringUpError, CardMemory, CardRuntime, DevAddr, EnumeratedCard, HwError, OpenFailure,
    WorldCards,
};

/// The bytes each round trip moves each way: 16 MiB, one device allocation reused by every
/// round.
pub const PROBE_BYTES: u64 = 16 << 20;

/// The round trips one probe runs — enough back-to-back completions that a card which drops
/// them under traffic drops one here, few enough that a healthy card finishes in well under a
/// second.
pub const PROBE_ROUNDS: u32 = 32;

/// One step of a probe, in the order the probe takes them. A probe ends with
/// [`ProbeStep::RoundTrips`], [`ProbeStep::Held`] or [`ProbeStep::Refused`]; a caller that hears
/// none of them within its own window has a card that stopped answering.
#[derive(Debug)]
pub enum ProbeStep {
    /// The card's open found its vfio group held by another open
    /// ([`flex_rs::card::OpenRefusal::Held`]): another process took the card. Nothing was probed,
    /// and nothing is wrong with the card.
    Held { group: flex_rs::card::GroupNo },
    /// The card opened through senlib's door.
    Opened,
    /// The card's runtime built over it, with the capacity the card reports.
    Built(CardMemory),
    /// Every round trip landed and read back byte-exact.
    RoundTrips { rounds: u32, bytes: u64 },
    /// A step refused, by name.
    Refused(ProbeRefusal),
}

/// Why a probe step refused.
#[derive(Debug)]
pub enum ProbeRefusal {
    /// The card would not open: the driver's own words.
    Open(String),
    /// The card opened, but its runtime would not build over it.
    Build(String),
    /// A round trip's allocation, transfer or synchronize refused.
    Transfer { round: u32, why: String },
    /// A round trip completed and read back different bytes than it sent.
    Mismatch { round: u32, offset: usize },
}

impl std::fmt::Display for ProbeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(why) => write!(f, "open: {why}"),
            Self::Build(why) => write!(f, "runtime bring-up: {why}"),
            Self::Transfer { round, why } => write!(f, "round trip {round}: {why}"),
            Self::Mismatch { round, offset } => write!(
                f,
                "round trip {round} read back a different byte at offset {offset:#x}"
            ),
        }
    }
}

/// Probe `card`, reporting each step to `step` as it lands. Returns when the probe ends — or
/// never, when the card never completes a transfer; the caller runs this on a thread of its own
/// and keeps the clock.
pub fn probe(card: EnumeratedCard, mut step: impl FnMut(ProbeStep)) {
    let world = match WorldCards::<TpWorld<1>>::one(&card) {
        Ok(world) => world,
        Err(OpenFailure::Refused {
            error: BringUpError::Open(OpenRefusal::Held { group }),
            ..
        }) => return step(ProbeStep::Held { group }),
        Err(why) => return step(ProbeStep::Refused(ProbeRefusal::Open(why.to_string()))),
    };
    step(ProbeStep::Opened);
    // The probe's serve span is the probe itself, as `examples/fill_zero_probe.rs`'s is: the
    // card's completion threads ride this scope and join at its close, before the card closes.
    std::thread::scope(|scope| {
        let runtime = match world.build_all(scope) {
            Ok(runtimes) => runtimes.into_first(),
            Err(why) => return step(ProbeStep::Refused(ProbeRefusal::Build(why))),
        };
        step(ProbeStep::Built(runtime.memory()));
        step(match round_trips(&runtime) {
            Ok(()) => ProbeStep::RoundTrips {
                rounds: PROBE_ROUNDS,
                bytes: PROBE_BYTES,
            },
            Err(refusal) => ProbeStep::Refused(refusal),
        });
    });
}

/// [`PROBE_ROUNDS`] round trips of a distinct pattern each, on the card's launch stream.
fn round_trips(runtime: &CardRuntime<'_, TpWorld<1>>) -> Result<(), ProbeRefusal> {
    let transfer = |round: u32| {
        move |e: crate::runtime::HwError| ProbeRefusal::Transfer {
            round,
            why: e.to_string(),
        }
    };
    // The probe's scratch is slotless (PF-concrete: it is `CardRuntime`, the card opened alone).
    let device = DevAddr::alloc(
        runtime,
        crate::plan::AllocSlot::Scratch,
        ByteSize(PROBE_BYTES),
        MemoryType::Tensor,
    )
    .map_err(transfer(0))?;
    let stream = runtime.launches();
    let len = PROBE_BYTES as usize;
    // Page-aligned host buffers, as every one-time transfer's host side is ([`HostLead`]).
    let buf = || HostBuf::zeroed(len).map_err(|e| transfer(0)(HwError::HostBuf(e)));
    let mut sent = buf()?;
    let mut back = buf()?;
    for round in 0..PROBE_ROUNDS {
        pattern(round, &mut sent);
        stream
            .h2d(HostLead::of(&sent, len), &device)
            .map_err(transfer(round))?;
        stream
            .d2h(HostLeadMut::of(&mut back, len), &device)
            .map_err(transfer(round))?;
        stream.synchronize().map_err(transfer(round))?;
        if let Some(offset) = sent.iter().zip(back.iter()).position(|(s, b)| s != b) {
            return Err(ProbeRefusal::Mismatch { round, offset });
        }
    }
    Ok(())
}

/// A deterministic pattern per round (xorshift64*, seeded by the round) written over `out`, so
/// consecutive rounds never send the bytes the buffer already holds and a stale readback cannot
/// pass.
fn pattern(round: u32, out: &mut [u8]) {
    let mut state = 0x5eed_0000_0000_0001u64 ^ (u64::from(round) << 32);
    for word in out.chunks_mut(8) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bytes = state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        word.copy_from_slice(&bytes[..word.len()]);
    }
}
