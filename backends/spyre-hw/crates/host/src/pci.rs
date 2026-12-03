// SPDX-License-Identifier: Apache-2.0

//! A card's PCI facts: its address, and the at-rest state sysfs states for it — the ONE source
//! both the world's card claim ([`crate::runtime::WorldCards::claim`]) and `spyre card info`
//! read. The address type (`Bdf`) is the name sysfs files a card under, senlib enumerates it by,
//! and the device plugin's topology file keys it by; the at-rest judgment (`AtRest`) is the one
//! place "can a world take this card now" is answered without opening it.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

/// Where sysfs files PCI devices.
pub const PCI_DEVICES: &str = "/sys/bus/pci/devices";

/// A PCI bus/device/function address with its domain (`DDDD:BB:DD.F`, hex) — the name sysfs
/// files a card under, senlib enumerates it by, and the device plugin's topology file keys it
/// by. Parsed once at the edge; everything past it holds the four numbers, never the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bdf {
    domain: u16,
    bus: u8,
    device: u8,
    function: u8,
}

/// Why a text is not a PCI address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BdfError(String);

impl fmt::Display for BdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} is not a PCI address (DDDD:BB:DD.F)", self.0)
    }
}

impl std::error::Error for BdfError {}

impl Bdf {
    /// The bus number — the two hex digits a card is called by (`9d` for `0000:9d:00.0`).
    pub fn bus(self) -> u8 {
        self.bus
    }

    /// The short name a card goes by: its bus (`9d`) when it is function 0 of device 0 in
    /// domain 0 — every Spyre PF on the hosts this has met — and the whole address otherwise.
    pub fn short(self) -> String {
        if self.domain == 0 && self.device == 0 && self.function == 0 {
            format!("{:02x}", self.bus)
        } else {
            self.to_string()
        }
    }
}

impl FromStr for Bdf {
    type Err = BdfError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let refuse = || BdfError(text.to_string());
        // A field is exactly `width` hex digits, so `0000:9d:00.0` parses and `0:9d:0.0` does not.
        let hex = |field: &str, width: usize| {
            (field.len() == width && field.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| u16::from_str_radix(field, 16).ok())
                .flatten()
        };
        let (domain, rest) = text.split_once(':').ok_or_else(refuse)?;
        let (bus, rest) = rest.split_once(':').ok_or_else(refuse)?;
        let (device, function) = rest.split_once('.').ok_or_else(refuse)?;
        let domain = hex(domain, 4).ok_or_else(refuse)?;
        let bus = hex(bus, 2).ok_or_else(refuse)?;
        let device = hex(device, 2).ok_or_else(refuse)?;
        let function = hex(function, 1).ok_or_else(refuse)?;
        // PCI's own field widths: 5 bits of device, 3 of function.
        if device > 0x1f || function > 7 {
            return Err(refuse());
        }
        Ok(Bdf {
            domain,
            bus: bus as u8,
            device: device as u8,
            function: function as u8,
        })
    }
}

impl fmt::Display for Bdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

impl serde::Serialize for Bdf {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Bdf {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// The PCI command register (config space offset 0x04), as the kernel's `config` file holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciCommand(u16);

impl PciCommand {
    /// The command register's memory-space enable (bit 1): the card answers reads and writes to
    /// its memory BARs only while it is set.
    const MEMORY_SPACE: u16 = 1 << 1;
    /// The command register's bus-master enable (bit 2): set by whoever opened the card for DMA.
    const BUS_MASTER: u16 = 1 << 2;
    /// Its offset in config space.
    const OFFSET: usize = 0x04;

    /// The register out of the head of a `config` file: two little-endian bytes at 0x04.
    pub fn from_config(config: &[u8]) -> Option<Self> {
        let bytes = config.get(Self::OFFSET..Self::OFFSET + 2)?;
        Some(PciCommand(u16::from_le_bytes([bytes[0], bytes[1]])))
    }

    /// Does the card decode its memory BARs?
    pub fn memory_space(self) -> bool {
        self.0 & Self::MEMORY_SPACE != 0
    }

    /// Is the card a bus master — has whoever holds it enabled DMA?
    pub fn bus_master(self) -> bool {
        self.0 & Self::BUS_MASTER != 0
    }
}

impl fmt::Display for PciCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#06x}", self.0)
    }
}

impl serde::Serialize for PciCommand {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// A memory BAR's span, as the first line of the kernel's `resource` file states BAR0: start,
/// end, flags. A start of zero is a BAR the platform never assigned an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Bar {
    pub start: u64,
    pub end: u64,
}

impl Bar {
    /// BAR0, out of a `resource` file's text.
    pub fn bar0(resource: &str) -> Option<Self> {
        let mut fields = resource.lines().next()?.split_whitespace();
        let hex = |f: Option<&str>| u64::from_str_radix(f?.strip_prefix("0x")?, 16).ok();
        Some(Bar {
            start: hex(fields.next())?,
            end: hex(fields.next())?,
        })
    }

    /// Does the BAR have an address?
    pub fn assigned(self) -> bool {
        self.start != 0
    }

    /// The BAR's size in bytes (`end` is inclusive).
    pub fn bytes(self) -> u64 {
        if self.assigned() {
            self.end - self.start + 1
        } else {
            0
        }
    }
}

/// Why a card does not decode its memory, as its BAR0 and command register state it: a process
/// that opens such a card cannot reach its registers at all. A card that decodes has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeFault {
    /// BAR0 has no address: vfio has no region to map, and an open refuses
    /// `RegionNotMmapable`.
    Bar0Unassigned,
    /// BAR0 has an address but the command register's memory-space bit is clear: the card
    /// answers none of its registers.
    MemoryDecodeOff,
}

impl DecodeFault {
    /// The fault these two facts give, if any. BAR0's address is read first: a card with
    /// neither has no address to decode.
    pub fn of(bar0: Bar, command: PciCommand) -> Option<Self> {
        if !bar0.assigned() {
            Some(DecodeFault::Bar0Unassigned)
        } else if !command.memory_space() {
            Some(DecodeFault::MemoryDecodeOff)
        } else {
            None
        }
    }
}

impl fmt::Display for DecodeFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DecodeFault::Bar0Unassigned => "BAR0 unassigned (an open refuses RegionNotMmapable)",
            DecodeFault::MemoryDecodeOff => "memory decode off",
        })
    }
}

/// The at-rest facts a world's claim needs off a card: the command register, BAR0, and the
/// kernel's enable count — one read, shared by every consumer of the at-rest judgment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtRestFacts {
    pub command: PciCommand,
    pub bar0: Bar,
    pub enable_count: u32,
}

impl AtRestFacts {
    /// Read the card's three at-rest files under `devices` (sysfs' [`PCI_DEVICES`]).
    ///
    /// # Errors
    /// A file that cannot be read or does not parse, by path.
    pub fn read(devices: &Path, bdf: Bdf) -> Result<Self, PciFactsError> {
        let dir = devices.join(bdf.to_string());
        let refuse = |name: &str, why: String| PciFactsError {
            path: dir.join(name),
            why,
        };
        let config =
            std::fs::read(dir.join("config")).map_err(|e| refuse("config", e.to_string()))?;
        let command = PciCommand::from_config(&config).ok_or_else(|| {
            refuse(
                "config",
                format!("{} bytes, shorter than the command register", config.len()),
            )
        })?;
        let resource = std::fs::read_to_string(dir.join("resource"))
            .map_err(|e| refuse("resource", e.to_string()))?;
        let bar0 = Bar::bar0(resource.trim())
            .ok_or_else(|| refuse("resource", "does not parse".to_string()))?;
        let enable = std::fs::read_to_string(dir.join("enable"))
            .map_err(|e| refuse("enable", e.to_string()))?;
        let enable_count = enable
            .trim()
            .parse()
            .map_err(|_| refuse("enable", format!("does not parse: {:?}", enable.trim())))?;
        Ok(AtRestFacts {
            command,
            bar0,
            enable_count,
        })
    }
}

/// Why a card's at-rest facts could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciFactsError {
    pub path: std::path::PathBuf,
    pub why: String,
}

impl fmt::Display for PciFactsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.why)
    }
}

impl std::error::Error for PciFactsError {}

/// A card's at-rest state — the ONE judgment of "can a world take this card now" without
/// opening it. [`AtRest::Idle`] is the only state a world's claim takes; every other state is
/// a refusal a claim names.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AtRest {
    /// Its sysfs facts could not be read, so nothing is known.
    Unread { why: String },
    /// It does not decode its memory: no process can reach its registers, and an open refuses
    /// `RegionNotMmapable`.
    NoDecode { fault: DecodeFault },
    /// A process has it enabled.
    InUse,
    /// Nobody has it, and it decodes.
    Idle,
}

impl AtRest {
    /// The judgment the facts give.
    pub fn of(facts: &AtRestFacts) -> Self {
        match DecodeFault::of(facts.bar0, facts.command) {
            Some(fault) => AtRest::NoDecode { fault },
            None if facts.enable_count > 0 => AtRest::InUse,
            None => AtRest::Idle,
        }
    }

    /// Read the card's at-rest state under `devices` (sysfs' [`PCI_DEVICES`]) — the facts read
    /// and judged in one step, `Unread` when they cannot be read.
    pub fn read(devices: &Path, bdf: Bdf) -> Self {
        match AtRestFacts::read(devices, bdf) {
            Ok(facts) => AtRest::of(&facts),
            Err(e) => AtRest::Unread { why: e.to_string() },
        }
    }

    /// Can a world take this card now?
    pub fn claimable(&self) -> bool {
        matches!(self, AtRest::Idle)
    }

    /// Why not, in a sentence — the refusal's own words.
    pub fn refusal(&self) -> String {
        match self {
            AtRest::Unread { why } => format!("at-rest facts unread: {why}"),
            AtRest::NoDecode { fault } => fault.to_string(),
            AtRest::InUse => "in use by a process".to_string(),
            AtRest::Idle => "idle".to_string(),
        }
    }
}

impl fmt::Display for AtRest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.refusal())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_prints_the_sysfs_shape() {
        let bdf: Bdf = "0000:9D:00.0".parse().unwrap();
        assert_eq!(bdf.bus(), 0x9d);
        assert_eq!(bdf.to_string(), "0000:9d:00.0");
        assert_eq!(bdf.short(), "9d");
        let other: Bdf = "0001:9d:00.1".parse().unwrap();
        assert_eq!(other.short(), "0001:9d:00.1");
    }

    #[test]
    fn refuses_what_is_not_a_pci_address() {
        for text in [
            "",
            "0:9d:00.0",
            "0000:9d:00",
            "0000:9d:00.8",
            "0000:9d:20.0",
            "0000:zz:00.0",
            "AIU_UNDEFINED_PCIe_ADDRESS",
        ] {
            assert!(text.parse::<Bdf>().is_err(), "{text:?} parsed");
        }
    }

    #[test]
    fn orders_by_domain_then_bus() {
        let a: Bdf = "0000:21:00.0".parse().unwrap();
        let b: Bdf = "0000:9d:00.0".parse().unwrap();
        assert!(a < b);
    }

    #[test]
    fn round_trips_through_json_as_its_text() {
        let bdf: Bdf = "0000:be:00.0".parse().unwrap();
        let json = serde_json::to_string(&bdf).unwrap();
        assert_eq!(json, "\"0000:be:00.0\"");
        assert_eq!(serde_json::from_str::<Bdf>(&json).unwrap(), bdf);
    }

    fn facts(bar0_start: u64, memory_space: bool, enable_count: u32) -> AtRestFacts {
        let command = PciCommand(if memory_space { 0x2 } else { 0x0 });
        AtRestFacts {
            command,
            bar0: Bar {
                start: bar0_start,
                end: bar0_start + 4095,
            },
            enable_count,
        }
    }

    /// The at-rest judgment, fact by fact: BAR0's address first, then the command register's
    /// memory-space bit, then the enable count.
    #[test]
    fn the_at_rest_judgment_reads_the_facts_in_order() {
        assert_eq!(
            AtRest::of(&facts(0, true, 0)),
            AtRest::NoDecode {
                fault: DecodeFault::Bar0Unassigned
            }
        );
        assert_eq!(
            AtRest::of(&facts(0, false, 3)),
            AtRest::NoDecode {
                fault: DecodeFault::Bar0Unassigned
            }
        );
        assert_eq!(
            AtRest::of(&facts(0xfd000000, false, 0)),
            AtRest::NoDecode {
                fault: DecodeFault::MemoryDecodeOff
            }
        );
        assert_eq!(
            AtRest::of(&facts(0xfd000000, false, 5)),
            AtRest::NoDecode {
                fault: DecodeFault::MemoryDecodeOff
            }
        );
        assert_eq!(AtRest::of(&facts(0xfd000000, true, 1)), AtRest::InUse);
        assert_eq!(AtRest::of(&facts(0xfd000000, true, 0)), AtRest::Idle);
    }

    /// Only an idle card is claimable, and every refusal names its fact.
    #[test]
    fn only_an_idle_card_is_claimable() {
        assert!(AtRest::of(&facts(0xfd000000, true, 0)).claimable());
        for state in [
            AtRest::of(&facts(0, true, 0)),
            AtRest::of(&facts(0xfd000000, false, 0)),
            AtRest::of(&facts(0xfd000000, true, 2)),
            AtRest::Unread {
                why: "no such device".to_string(),
            },
        ] {
            assert!(!state.claimable(), "{state:?} is claimable");
            let text = state.refusal();
            assert!(!text.is_empty());
            assert_ne!(text, "idle");
        }
    }

    /// The at-rest read of a directory that is not sysfs is `Unread`, naming the path.
    #[test]
    fn an_unreadable_card_is_unread_not_an_error() {
        let nowhere = Path::new("/nonexistent-sysfs");
        let bdf: Bdf = "0000:9f:00.0".parse().unwrap();
        match AtRest::read(nowhere, bdf) {
            AtRest::Unread { why } => {
                assert!(why.contains("config"), "names the file: {why}");
            }
            other => panic!("an unreadable card read as {other:?}"),
        }
    }
}
