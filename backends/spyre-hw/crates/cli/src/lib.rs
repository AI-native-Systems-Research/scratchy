// SPDX-License-Identifier: Apache-2.0

//! How `spyre card info` renders a report: senlib-rs's report of every card
//! ([`flex_rs::card_info`]: facts, holders and health) beside the device plugin's topology file.
//! Nothing here reads a card or judges one, and its tests run without one; it builds with the
//! card runtime, under `spyre-hw`. The command (senlib's enumeration, the open probe) is the
//! binary's `card` module.

#[cfg(feature = "spyre-hw")]
pub mod card_info;
