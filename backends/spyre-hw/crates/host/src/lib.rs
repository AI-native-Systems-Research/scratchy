// SPDX-License-Identifier: Apache-2.0
//! THE HOST'S SPYRE CARD FACTS — the machine's own statements about its cards, read without
//! opening one: a card's PCI address ([`pci::Bdf`]), its at-rest state as sysfs states it
//! ([`pci::AtRest`] — does it decode its memory, does a process hold it), and the device
//! plugin's topology file ([`topo::TopoFile`] — each card pair's switch-crossing count).
//!
//! ONE SOURCE, TWO CONSUMERS: the world's card claim (`scratchy-target-spyre-card`'s
//! `WorldCards::claim`, which picks the cards a tensor-parallel world runs on) and `spyre card
//! info` (which reports them) read these facts here, never re-derived. The crate is a leaf on
//! purpose: it links no card runtime and no SDK, so the card-free CLI builds it and its tests
//! run without a card.

/// A card's PCI facts: its address, and the at-rest state sysfs states for it.
pub mod pci;
/// The device plugin's topology file — a card pair's switch crossings.
pub mod topo;
