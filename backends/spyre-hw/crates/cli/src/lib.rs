// SPDX-License-Identifier: Apache-2.0

//! The `spyre` binary's card-free half: what `spyre card info` reads from sysfs and the
//! device plugin's topology file, and how it renders a report. Nothing here opens a card or
//! links the card runtime, so every build compiles it and its tests run without one. The card
//! half (senlib's enumeration, the open probe) is the binary's `card` module, under `spyre-hw`.

pub mod card_info;
