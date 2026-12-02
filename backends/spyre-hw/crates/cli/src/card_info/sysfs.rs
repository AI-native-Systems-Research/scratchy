// SPDX-License-Identifier: Apache-2.0

//! What the kernel says about a card, read from sysfs and `/proc` without touching the device:
//! its ids, IOMMU group, driver binding, command register and BAR0, enable count, PCIe link and
//! AER counters, and which processes hold its vfio group open. Every read here is a file read;
//! none reaches the card's BARs, so it is safe on a card another process is driving.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::bdf::Bdf;

/// Where sysfs files PCI devices: `/sys/bus/pci/devices`.
pub const PCI_DEVICES: &str = "/sys/bus/pci/devices";

/// Where the kernel lists processes: `/proc`.
pub const PROC: &str = "/proc";

/// A 16-bit PCI id (vendor or device), printed as the four hex digits `lspci -n` prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciId(pub u16);

impl fmt::Display for PciId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}", self.0)
    }
}

impl Serialize for PciId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// The PCI command register (config space offset 0x04), as the kernel's `config` file holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciCommand(pub u16);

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

impl Serialize for PciCommand {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// A memory BAR's span, as the first line of the kernel's `resource` file states BAR0: start,
/// end, flags. A start of zero is a BAR the platform never assigned an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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

/// A PCIe link's state: the speed text the kernel prints (`32.0 GT/s PCIe`) and the lane count.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LinkState {
    pub speed: String,
    pub width: u8,
}

impl fmt::Display for LinkState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let speed = self.speed.strip_suffix(" PCIe").unwrap_or(&self.speed);
        write!(f, "{speed} x{}", self.width)
    }
}

/// The card's PCIe link: what it trained to, and what it can train to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Link {
    pub current: LinkState,
    pub max: LinkState,
}

impl Link {
    /// Did the link train below what both ends can do?
    pub fn downtrained(&self) -> bool {
        self.current != self.max
    }
}

/// The device's AER error totals — the kernel's `TOTAL_ERR_*` lines of its three counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize)]
pub struct Aer {
    pub correctable: u64,
    pub nonfatal: u64,
    pub fatal: u64,
}

impl Aer {
    /// The `TOTAL_ERR_*` count out of one `aer_dev_*` file's text.
    pub fn total(text: &str) -> Option<u64> {
        text.lines().find_map(|line| {
            let (name, count) = line.split_once(' ')?;
            name.starts_with("TOTAL_ERR_")
                .then(|| count.trim().parse().ok())
                .flatten()
        })
    }
}

impl fmt::Display for Aer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}/{}", self.correctable, self.nonfatal, self.fatal)
    }
}

/// An IOMMU group — the number behind `/dev/vfio/<N>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct IommuGroup(pub u32);

impl IommuGroup {
    /// The group a `/dev/vfio/<N>` path names.
    pub fn of_vfio_path(path: &Path) -> Option<Self> {
        let n = path.strip_prefix("/dev/vfio").ok()?.to_str()?;
        n.parse().ok().map(IommuGroup)
    }
}

impl fmt::Display for IommuGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// What sysfs states about one card.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PciFacts {
    pub vendor: PciId,
    pub device: PciId,
    pub revision: u8,
    pub iommu_group: Option<IommuGroup>,
    /// The driver the card is bound to (`vfio-pci`), when it is bound.
    pub driver: Option<String>,
    pub command: PciCommand,
    pub bar0: Bar,
    /// Why the card does not decode its memory; `None` when it does.
    pub decode_fault: Option<DecodeFault>,
    /// The kernel's enable count: non-zero while some process has the device enabled.
    pub enable_count: u32,
    pub link: Option<Link>,
    pub aer: Option<Aer>,
    /// The device power state (`D0`), when the kernel names one.
    pub power_state: Option<String>,
}

/// Why a card's sysfs facts could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SysfsError {
    pub path: PathBuf,
    pub why: String,
}

impl fmt::Display for SysfsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.why)
    }
}

impl std::error::Error for SysfsError {}

impl PciFacts {
    /// Read the card at `bdf` under `devices` (sysfs' [`PCI_DEVICES`]). The ids, the command
    /// register, BAR0 and the enable count are required — without them there is no decode and
    /// no in-use answer; the link, AER counters, driver, group and power state are read when
    /// the kernel has them.
    ///
    /// # Errors
    /// A required file that cannot be read or does not parse, by path.
    pub fn read(devices: &Path, bdf: Bdf) -> Result<Self, SysfsError> {
        let dir = devices.join(bdf.to_string());
        let text =
            |name: &str| std::fs::read_to_string(dir.join(name)).map(|t| t.trim().to_string());
        let required = |name: &str| {
            text(name).map_err(|e| SysfsError {
                path: dir.join(name),
                why: e.to_string(),
            })
        };
        let unparsed = |name: &str, text: &str| SysfsError {
            path: dir.join(name),
            why: format!("does not parse: {text:?}"),
        };
        let hex = |name: &str| -> Result<u32, SysfsError> {
            let t = required(name)?;
            t.strip_prefix("0x")
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .ok_or_else(|| unparsed(name, &t))
        };
        let id = |name: &str| -> Result<PciId, SysfsError> {
            let v = hex(name)?;
            u16::try_from(v)
                .map(PciId)
                .map_err(|_| unparsed(name, &format!("{v:#x}")))
        };
        let config = std::fs::read(dir.join("config")).map_err(|e| SysfsError {
            path: dir.join("config"),
            why: e.to_string(),
        })?;
        let command = PciCommand::from_config(&config).ok_or_else(|| SysfsError {
            path: dir.join("config"),
            why: format!("{} bytes, shorter than the command register", config.len()),
        })?;
        let resource = required("resource")?;
        let bar0 = Bar::bar0(&resource).ok_or_else(|| unparsed("resource", &resource))?;
        let enable = required("enable")?;
        let enable_count = enable.parse().map_err(|_| unparsed("enable", &enable))?;
        let revision = hex("revision")?;
        let link_state = |speed: &str, width: &str| {
            Some(LinkState {
                speed: text(speed).ok()?,
                width: text(width).ok()?.parse().ok()?,
            })
        };
        let link = link_state("current_link_speed", "current_link_width")
            .zip(link_state("max_link_speed", "max_link_width"))
            .map(|(current, max)| Link { current, max });
        let aer_total = |name: &str| text(name).ok().and_then(|t| Aer::total(&t));
        let aer = aer_total("aer_dev_correctable")
            .zip(aer_total("aer_dev_nonfatal"))
            .zip(aer_total("aer_dev_fatal"))
            .map(|((correctable, nonfatal), fatal)| Aer {
                correctable,
                nonfatal,
                fatal,
            });
        let link_name = |name: &str| {
            std::fs::read_link(dir.join(name))
                .ok()
                .and_then(|p| p.file_name()?.to_str().map(str::to_string))
        };
        Ok(PciFacts {
            vendor: id("vendor")?,
            device: id("device")?,
            revision: u8::try_from(revision)
                .map_err(|_| unparsed("revision", &format!("{revision:#x}")))?,
            iommu_group: link_name("iommu_group")
                .and_then(|n| n.parse().ok())
                .map(IommuGroup),
            driver: link_name("driver"),
            command,
            bar0,
            decode_fault: DecodeFault::of(bar0, command),
            enable_count,
            link,
            aer,
            power_state: text("power_state").ok(),
        })
    }

    /// Does some process have the card enabled — is it in use?
    pub fn in_use(&self) -> bool {
        self.enable_count > 0
    }
}

/// A process holding a vfio group open.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Holder {
    pub pid: u32,
    /// The process's `comm` — its executable's name, as the kernel truncates it.
    pub command: String,
}

impl fmt::Display for Holder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pid {} ({})", self.pid, self.command)
    }
}

/// Which processes this host's `/proc` shows holding which vfio groups open. A process outside
/// this PID namespace (another pod on the node) is not listed; its card still reads as enabled.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VfioHolders(BTreeMap<IommuGroup, Vec<Holder>>);

impl VfioHolders {
    /// Scan `proc` (the kernel's [`PROC`]): every process's open files, for `/dev/vfio/<N>`.
    /// A process this one may not inspect, or one that exits mid-scan, is skipped: what it
    /// holds still shows as the card's enable count.
    pub fn scan(proc: &Path) -> Self {
        let mut held: BTreeMap<IommuGroup, Vec<Holder>> = BTreeMap::new();
        let Ok(entries) = std::fs::read_dir(proc) else {
            return Self(held);
        };
        for entry in entries.flatten() {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else {
                continue;
            };
            let mut groups: Vec<IommuGroup> = fds
                .flatten()
                .filter_map(|fd| IommuGroup::of_vfio_path(&std::fs::read_link(fd.path()).ok()?))
                .collect();
            groups.sort();
            groups.dedup();
            if groups.is_empty() {
                continue;
            }
            let command = std::fs::read_to_string(entry.path().join("comm"))
                .map(|c| c.trim().to_string())
                .unwrap_or_default();
            for group in groups {
                held.entry(group).or_default().push(Holder {
                    pid,
                    command: command.clone(),
                });
            }
        }
        Self(held)
    }

    /// The processes holding `group` open.
    pub fn of(&self, group: IommuGroup) -> &[Holder] {
        self.0.get(&group).map_or(&[], Vec::as_slice)
    }
}

/// The running kernel's release (`/proc/sys/kernel/osrelease`) — the vfio-pci driver is the
/// kernel's own, so this is its version too.
pub fn kernel_release(proc: &Path) -> Result<String, SysfsError> {
    let path = proc.join("sys/kernel/osrelease");
    std::fs::read_to_string(&path)
        .map(|t| t.trim().to_string())
        .map_err(|e| SysfsError {
            path,
            why: e.to_string(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The command register at its offset in a config-space head.
    fn config(command: u16) -> Vec<u8> {
        let mut head = vec![0u8; 64];
        head[4..6].copy_from_slice(&command.to_le_bytes());
        head
    }

    #[test]
    fn the_command_register_reads_little_endian_at_its_offset() {
        let cmd = PciCommand::from_config(&config(0x0146)).unwrap();
        assert_eq!(cmd, PciCommand(0x0146));
        assert!(cmd.memory_space() && cmd.bus_master());
        assert_eq!(cmd.to_string(), "0x0146");
        assert!(!PciCommand(0x0140).memory_space());
        assert!(PciCommand::from_config(&[0; 5]).is_none());
    }

    #[test]
    fn decode_names_each_way_an_open_cannot_map_the_card() {
        let assigned = Bar {
            start: 0x1eed_8200_0000,
            end: 0x1eed_823f_ffff,
        };
        let unassigned = Bar { start: 0, end: 0 };
        assert_eq!(DecodeFault::of(assigned, PciCommand(0x0142)), None);
        assert_eq!(DecodeFault::of(assigned, PciCommand(0x0146)), None);
        assert_eq!(
            DecodeFault::of(assigned, PciCommand(0x0000)),
            Some(DecodeFault::MemoryDecodeOff)
        );
        assert_eq!(
            DecodeFault::of(unassigned, PciCommand(0x0140)),
            Some(DecodeFault::Bar0Unassigned)
        );
        assert_eq!(assigned.bytes(), 4 << 20);
        assert_eq!(unassigned.bytes(), 0);
    }

    #[test]
    fn bar0_is_the_resource_files_first_line() {
        let bar = Bar::bar0(
            "0x00001eee82000000 0x00001eee823fffff 0x000000000014220c\n\
             0x0000000000000000 0x0000000000000000 0x0000000000000000\n",
        )
        .unwrap();
        assert!(bar.assigned());
        assert_eq!(bar.start, 0x1eee_8200_0000);
        assert!(Bar::bar0("").is_none());
        assert!(Bar::bar0("garbage").is_none());
    }

    #[test]
    fn aer_reads_the_total_line() {
        let text = "RxErr 0\nBadTLP 0\nTOTAL_ERR_COR 3\n";
        assert_eq!(Aer::total(text), Some(3));
        assert_eq!(Aer::total("RxErr 0\n"), None);
        let aer = Aer {
            correctable: 1,
            nonfatal: 0,
            fatal: 2,
        };
        assert_eq!(aer.to_string(), "1/0/2");
    }

    #[test]
    fn a_link_below_its_maximum_is_downtrained() {
        let state = |speed: &str, width| LinkState {
            speed: speed.to_string(),
            width,
        };
        let full = Link {
            current: state("32.0 GT/s PCIe", 16),
            max: state("32.0 GT/s PCIe", 16),
        };
        assert!(!full.downtrained());
        assert_eq!(full.current.to_string(), "32.0 GT/s x16");
        let narrow = Link {
            current: state("32.0 GT/s PCIe", 8),
            ..full
        };
        assert!(narrow.downtrained());
    }

    #[test]
    fn a_vfio_path_names_its_group() {
        assert_eq!(
            IommuGroup::of_vfio_path(Path::new("/dev/vfio/192")),
            Some(IommuGroup(192))
        );
        assert_eq!(IommuGroup::of_vfio_path(Path::new("/dev/vfio/vfio")), None);
        assert_eq!(IommuGroup::of_vfio_path(Path::new("/dev/null")), None);
    }
}
