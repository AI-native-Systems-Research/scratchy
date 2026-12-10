// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE HOST SIDE OF EVERY CARD TRANSFER — bytes the card DMAs where they lie.
//!
//! The vendor's transfer path (`DmaBuf::setup_dma_buf`) takes a host buffer in one of three
//! shapes, and only two of them cost nothing past the transfer:
//!
//! * **a caller-supplied iova** — the bytes are already pinned and IOMMU-mapped, so the transfer
//!   DMAs them in place with no per-call setup at all (senlib-rs's
//!   [`PinnedHost`](flex_rs::pinned_host::PinnedHost), over this crate's [`HostPages`]:
//!   [`CardPinned`], [`WorldPinned`]);
//! * **a page-aligned pointer** — the path pins and maps the bytes for the one transfer and DMAs
//!   them in place ([`HostLead`] / [`HostLeadMut`], the leading bytes of a [`HostBuf`]);
//! * **anything else** — the path allocates a shadow of at least the backend's transfer-buffer
//!   size (4 MiB), copies through it, and keeps it in the backend's transfer pool (eight per card)
//!   for the life of the process.
//!
//! The stream's doors ([`crate::runtime::Stream`]) take only the first two types, so no transfer
//! can reach the third shape.

use std::num::NonZeroUsize;
use std::sync::Arc;

use flex_rs::pinned_host::{HostMapping, PinIova, PinnedHost};
use ktir_superdsc::collective::{PerRank, Tp};
use scratchy_target_spyre::host_buf::HostBuf;

use crate::runtime::HwError;

/// ⭐ A [`HostBuf`] A PIN CAN COVER — the one host mapping type, owned whole by a
/// [`PinnedHost`], so nothing can resize or free it while a pin maps it.
pub struct HostPages(HostBuf);

impl std::ops::Deref for HostPages {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for HostPages {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

// SAFETY: a `HostBuf` is one page-aligned anonymous mapping that moves or frees only through
// `resize` (`&mut HostBuf`) and its drop; `HostPages` exposes neither, and `Deref`/`DerefMut`
// lend the mapping's bytes in place. `mapped` is the mapping's whole page cover.
unsafe impl HostMapping for HostPages {
    fn mapped(&self) -> &[u8] {
        self.0.mapped()
    }
}

/// A host buffer pinned on one card — the pin's iova stated by its own mapping
/// ([`PinIova`]), whatever role's container made it. The readback ring's slot.
pub type CardPinned<'a> = PinnedHost<HostPages, Box<dyn PinIova + Send + Sync + 'a>>;

/// A host buffer pinned on every card of world `T` — the step stage's slot.
pub type WorldPinned<'a, T> =
    PinnedHost<HostPages, PerRank<T, Box<dyn PinIova + Send + Sync + 'a>>>;

/// ⭐ A CARD'S SOURCE OF PINS — a cheap clonable handle that pins a whole host mapping on
/// its card, stating the iova the mapping gives each byte (the PF's one IOMMU mapper; a VF's
/// feeder, the card behind its lock). [`CardSurface::pin_source`](crate::runtime::CardSurface::pin_source)
/// hands it out; the ring's slot, the stage's slot, and the selftest's pack all pin through
/// it — the bytes and their iova derive from one value, whatever container mapped them.
pub trait PinSource<'a>: Send + Sync + 'a {
    /// Pin `buf`'s whole mapping on this source's card. The pin is shareable by every card's
    /// submit thread (a stage's slot is `Sync`) while the mapping it holds stays linear.
    fn pin(&self, buf: &HostPages) -> Result<Box<dyn PinIova + Send + Sync + 'a>, HwError>;
}

/// A zero-filled buffer of `len` bytes, pinned on the card `pins` maps for.
pub fn card_pinned<'a>(
    len: NonZeroUsize,
    pins: &Arc<dyn PinSource<'a> + 'a>,
) -> Result<CardPinned<'a>, HwError> {
    PinnedHost::new(
        HostPages(HostBuf::zeroed(len.get()).map_err(HwError::HostBuf)?),
        |b| pins.pin(b),
    )
}

/// A zero-filled buffer of `len` bytes, pinned on every rank's card (`pins`, rank by rank).
pub fn world_pinned<'a, T: Tp>(
    len: NonZeroUsize,
    pins: &PerRank<T, Arc<dyn PinSource<'a> + 'a>>,
) -> Result<WorldPinned<'a, T>, HwError> {
    PinnedHost::new(
        HostPages(HostBuf::zeroed(len.get()).map_err(HwError::HostBuf)?),
        |b| PerRank::try_from_fn(|r| pins.get(r).pin(b)),
    )
}

/// ⭐ THE LEADING BYTES OF A HOST MAPPING, FOR A TRANSFER TO READ — a [`HostBuf`]'s first `len`
/// bytes. Its first byte is a page's first byte, so the vendor's path DMAs it in place, pinning it
/// for the one transfer: what a one-time send (a boot prefix, a probe) takes when pinning it ahead
/// would buy nothing.
#[derive(Clone, Copy)]
pub struct HostLead<'s>(&'s [u8]);

impl<'s> HostLead<'s> {
    /// The first `len` bytes of `buf` — past its end is out of bounds, as for any slice.
    pub fn of(buf: &'s HostBuf, len: usize) -> Self {
        Self(&buf[..len])
    }

    /// The bytes.
    pub(crate) fn bytes(self) -> &'s [u8] {
        self.0
    }
}

/// ⭐ THE LEADING BYTES OF A HOST MAPPING, FOR A TRANSFER TO WRITE — the [`HostLead`] a one-time
/// readback lands in.
pub struct HostLeadMut<'s>(&'s mut [u8]);

impl<'s> HostLeadMut<'s> {
    /// The first `len` bytes of `buf` — past its end is out of bounds, as for any slice.
    pub fn of(buf: &'s mut HostBuf, len: usize) -> Self {
        Self(&mut buf[..len])
    }

    /// The bytes.
    pub(crate) fn bytes(self) -> &'s mut [u8] {
        self.0
    }
}
