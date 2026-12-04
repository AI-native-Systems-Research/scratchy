// SPDX-License-Identifier: Apache-2.0

//! ⭐ SENLIB-RS'S TYPES, AS `spyre card info --json` WRITES THEM. senlib-rs's types carry no
//! output format: the report states each one here, once, and its fields name these writers
//! (`#[serde(serialize_with = ...)]`). A compound type is written through a view built by
//! destructuring it whole, so a field senlib-rs adds is a build error here until it is written.

use serde::{Serialize, Serializer};

use flex_rs::card::GroupNo;
use flex_rs::card_claim::pci::{AtRest, Bar, Bdf, DecodeFault};
use flex_rs::card_claim::topo::{MemoryMeta, Metadata, PeerTier};
use flex_rs::card_info::sysfs::{Aer, Holder, Link, LinkState, PciFacts};

use super::report::Fact;

/// A card's PCI address, as its text (`0000:9f:00.0`).
pub fn bdf<S: Serializer>(bdf: &Bdf, s: S) -> Result<S::Ok, S::Error> {
    s.collect_str(bdf)
}

/// Cards' PCI addresses, each as its text.
pub fn bdfs<S: Serializer>(bdfs: &[Bdf], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(bdfs.iter().map(Bdf::to_string))
}

/// A vfio group, as its number.
pub fn group<S: Serializer>(group: &GroupNo, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_u32(group.get())
}

/// Why a card does not decode, by name (`bar0_unassigned`, `memory_decode_off`).
pub fn fault<S: Serializer>(fault: &DecodeFault, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(match fault {
        DecodeFault::Bar0Unassigned => "bar0_unassigned",
        DecodeFault::MemoryDecodeOff => "memory_decode_off",
    })
}

/// The processes holding a card: each one's pid and command.
pub fn holders<S: Serializer>(holders: &[Holder], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(holders.iter().map(HolderView::of))
}

/// A card's sysfs facts, or why they did not read.
pub fn pci_facts<S: Serializer>(facts: &Fact<PciFacts>, s: S) -> Result<S::Ok, S::Error> {
    match facts {
        Fact::Known(facts) => Fact::Known(PciFactsView::of(facts)).serialize(s),
        Fact::Unread { unread } => Fact::<PciFactsView<'_>>::Unread {
            unread: unread.clone(),
        }
        .serialize(s),
    }
}

/// What the device plugin probed off a card, in the plugin's own member names.
pub fn metadata<S: Serializer>(metadata: &Option<Metadata>, s: S) -> Result<S::Ok, S::Error> {
    metadata.as_ref().map(MetadataView::of).serialize(s)
}

/// A card's peers among the host's cards, tier by tier: each tier's index, and each peer's
/// address and distance.
pub fn peers<S: Serializer>(peers: &[PeerTier], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(peers.iter().map(PeerTierView::of))
}

#[derive(Serialize)]
struct HolderView<'a> {
    pid: u32,
    command: &'a str,
}

impl<'a> HolderView<'a> {
    fn of(holder: &'a Holder) -> Self {
        let Holder { pid, command } = holder;
        HolderView { pid: *pid, command }
    }
}

#[derive(Serialize)]
struct PciFactsView<'a> {
    vendor: String,
    device: String,
    revision: u8,
    #[serde(serialize_with = "self::option_group")]
    iommu_group: Option<GroupNo>,
    driver: Option<&'a str>,
    command: String,
    bar0: BarView,
    at_rest: AtRestView<'a>,
    link: Option<LinkView<'a>>,
    aer: Option<AerView>,
    power_state: Option<&'a str>,
}

impl<'a> PciFactsView<'a> {
    fn of(facts: &'a PciFacts) -> Self {
        let PciFacts {
            vendor,
            device,
            revision,
            iommu_group,
            driver,
            command,
            bar0,
            at_rest,
            link,
            aer,
            power_state,
        } = facts;
        PciFactsView {
            vendor: vendor.to_string(),
            device: device.to_string(),
            revision: *revision,
            iommu_group: *iommu_group,
            driver: driver.as_deref(),
            command: command.to_string(),
            bar0: BarView::of(bar0),
            at_rest: AtRestView::of(at_rest),
            link: link.as_ref().map(LinkView::of),
            aer: aer.as_ref().map(AerView::of),
            power_state: power_state.as_deref(),
        }
    }
}

fn option_group<S: Serializer>(group: &Option<GroupNo>, s: S) -> Result<S::Ok, S::Error> {
    group.map(GroupNo::get).serialize(s)
}

#[derive(Serialize)]
struct BarView {
    start: u64,
    end: u64,
}

impl BarView {
    fn of(bar: &Bar) -> Self {
        let Bar { start, end } = bar;
        BarView {
            start: *start,
            end: *end,
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum AtRestView<'a> {
    Unread {
        why: &'a str,
    },
    NoDecode {
        #[serde(serialize_with = "self::fault")]
        fault: DecodeFault,
    },
    InUse,
    Idle,
}

impl<'a> AtRestView<'a> {
    fn of(at_rest: &'a AtRest) -> Self {
        match at_rest {
            AtRest::Unread { why } => AtRestView::Unread { why },
            AtRest::NoDecode { fault } => AtRestView::NoDecode { fault: *fault },
            AtRest::InUse => AtRestView::InUse,
            AtRest::Idle => AtRestView::Idle,
        }
    }
}

#[derive(Serialize)]
struct LinkView<'a> {
    current: LinkStateView<'a>,
    max: LinkStateView<'a>,
}

impl<'a> LinkView<'a> {
    fn of(link: &'a Link) -> Self {
        let Link { current, max } = link;
        LinkView {
            current: LinkStateView::of(current),
            max: LinkStateView::of(max),
        }
    }
}

#[derive(Serialize)]
struct LinkStateView<'a> {
    speed: &'a str,
    width: u8,
}

impl<'a> LinkStateView<'a> {
    fn of(state: &'a LinkState) -> Self {
        let LinkState { speed, width } = state;
        LinkStateView {
            speed,
            width: *width,
        }
    }
}

#[derive(Serialize)]
struct AerView {
    correctable: u64,
    nonfatal: u64,
    fatal: u64,
}

impl AerView {
    fn of(aer: &Aer) -> Self {
        let Aer {
            correctable,
            nonfatal,
            fatal,
        } = aer;
        AerView {
            correctable: *correctable,
            nonfatal: *nonfatal,
            fatal: *fatal,
        }
    }
}

#[derive(Serialize)]
struct MetadataView<'a> {
    #[serde(rename = "Boot Version")]
    boot_version: Option<u32>,
    #[serde(rename = "Memory")]
    memory: Option<MemoryView<'a>>,
    #[serde(rename = "SerialID")]
    serial: Option<&'a str>,
    #[serde(rename = "MfgSN")]
    mfg_serial: Option<&'a str>,
}

impl<'a> MetadataView<'a> {
    fn of(metadata: &'a Metadata) -> Self {
        let Metadata {
            boot_version,
            memory,
            serial,
            mfg_serial,
        } = metadata;
        MetadataView {
            boot_version: *boot_version,
            memory: memory.as_ref().map(MemoryView::of),
            serial: serial.as_deref(),
            mfg_serial: mfg_serial.as_deref(),
        }
    }
}

#[derive(Serialize)]
struct MemoryView<'a> {
    #[serde(rename = "Make")]
    make: Option<&'a str>,
    #[serde(rename = "Size")]
    size: Option<&'a str>,
    #[serde(rename = "Speed")]
    speed: Option<&'a str>,
}

impl<'a> MemoryView<'a> {
    fn of(memory: &'a MemoryMeta) -> Self {
        let MemoryMeta { make, size, speed } = memory;
        MemoryView {
            make: make.as_deref(),
            size: size.as_deref(),
            speed: speed.as_deref(),
        }
    }
}

#[derive(Serialize)]
struct PeerTierView {
    tier: u8,
    peers: Vec<(String, u32)>,
}

impl PeerTierView {
    fn of(tier: &PeerTier) -> Self {
        let PeerTier { tier, peers } = tier;
        PeerTierView {
            tier: *tier,
            peers: peers
                .iter()
                .map(|(peer, distance)| (peer.to_string(), *distance))
                .collect(),
        }
    }
}
