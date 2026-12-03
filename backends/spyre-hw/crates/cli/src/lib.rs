// SPDX-License-Identifier: Apache-2.0

//! What `spyre card info` reads from sysfs and the device plugin's topology file, and how it
//! renders a report. Nothing here opens a card, and its tests run without one; its facts' types
//! and the health judgment are senlib-rs's ([`flex_rs::card_claim`]), so it builds with the card
//! runtime, under `spyre-hw`. The command (senlib's enumeration, the open probe) is the binary's
//! `card` module.

#[cfg(feature = "spyre-hw")]
pub mod card_info;
