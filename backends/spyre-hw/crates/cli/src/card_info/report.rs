// SPDX-License-Identifier: Apache-2.0

//! The report `spyre card info` prints: one entry per card (identity, topology, health, what
//! the device plugin probed), the host's versions and deployment environment, and the cards
//! grouped by PCIe root with the largest tensor-parallel world each root holds. Rendered as a
//! table for a person or as JSON for a script; the same value either way.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::path::Path;
use std::time::{Duration, Instant};

use serde::Serialize;

use flex_rs::card::{GroupNo, OpenRefusal};
use flex_rs::card_claim::pci::{Bdf, DecodeFault, Unclaimable};
use flex_rs::card_claim::topo::{Metadata, PeerTier, TopoError, TopoFile};
use flex_rs::card_claim::{Excluded, Health as Judged};
use flex_rs::card_info::CardInfo;
use flex_rs::card_info::sysfs::{Holder, PciFacts};

/// A fact that was read, or why it could not be. JSON carries the value itself, or
/// `{"unread": "<why>"}`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Fact<T> {
    Known(T),
    Unread { unread: String },
}

impl<T> Fact<T> {
    /// The fact a read gave.
    pub fn of<E: fmt::Display>(read: Result<T, E>) -> Self {
        match read {
            Ok(value) => Fact::Known(value),
            Err(why) => Fact::Unread {
                unread: why.to_string(),
            },
        }
    }

    /// The value, when it was read.
    pub fn known(&self) -> Option<&T> {
        match self {
            Fact::Known(value) => Some(value),
            Fact::Unread { .. } => None,
        }
    }
}

/// A PCIe root bridge as sysfs names it (`pci0000:94`). The name comes from flex-rs's
/// `PciRoot`, which states how a device path names its root; this type only carries it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Root(String);

impl Root {
    /// The root sysfs names `name`.
    pub fn named(name: &str) -> Self {
        Root(name.to_string())
    }
}

impl fmt::Display for Root {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A card's NUMA placement: its node and that node's CPUs this process may run on, or why it
/// has none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Numa {
    pub node: Option<u32>,
    pub cpus: Option<String>,
    pub no_node: Option<String>,
}

/// The step of a probe a card was in when it refused or went silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeStage {
    Open,
    Build,
    RoundTrips,
}

impl fmt::Display for ProbeStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ProbeStage::Open => "the open",
            ProbeStage::Build => "the runtime bring-up",
            ProbeStage::RoundTrips => "the round trips",
        })
    }
}

/// How a probe ended.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum ProbeEnd {
    /// Every round trip landed byte-exact.
    Passed { rounds: u32, bytes: u64 },
    /// A step refused, in the card layer's words.
    Refused { at: ProbeStage, why: String },
    /// A step never answered within the window: the card took the work and never reported it
    /// done.
    Silent { at: ProbeStage, after_s: f64 },
}

/// What a probe saw: each step's time, the card's capacity, and how it ended.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Probe {
    pub open_s: Option<f64>,
    pub build_s: Option<f64>,
    pub round_trips_s: Option<f64>,
    pub memory_bytes: Option<u64>,
    pub end: ProbeEnd,
}

/// A probe's record as its steps arrive, in order: the open, the bring-up, the round trips. It
/// knows which step it waits for, so a probe that ends early — refused or silent — names it.
#[derive(Debug)]
pub struct ProbeLog {
    last: Instant,
    stage: ProbeStage,
    open_s: Option<f64>,
    build_s: Option<f64>,
    memory_bytes: Option<u64>,
}

impl ProbeLog {
    /// A probe started at `at`, waiting for its open.
    pub fn start(at: Instant) -> Self {
        ProbeLog {
            last: at,
            stage: ProbeStage::Open,
            open_s: None,
            build_s: None,
            memory_bytes: None,
        }
    }

    /// When the step it waits for is late: `window` after the last step landed.
    pub fn deadline(&self, window: Duration) -> Instant {
        self.last + window
    }

    fn lap(&mut self, at: Instant, next: ProbeStage) -> f64 {
        let took = at.saturating_duration_since(self.last).as_secs_f64();
        self.last = at;
        self.stage = next;
        took
    }

    /// The card opened at `at`.
    pub fn opened(&mut self, at: Instant) {
        self.open_s = Some(self.lap(at, ProbeStage::Build));
    }

    /// The card's runtime built at `at`, over `memory_bytes` of card memory.
    pub fn built(&mut self, at: Instant, memory_bytes: u64) {
        self.build_s = Some(self.lap(at, ProbeStage::RoundTrips));
        self.memory_bytes = Some(memory_bytes);
    }

    fn end(self, round_trips_s: Option<f64>, end: ProbeEnd) -> Probe {
        Probe {
            open_s: self.open_s,
            build_s: self.build_s,
            round_trips_s,
            memory_bytes: self.memory_bytes,
            end,
        }
    }

    /// The round trips all landed, at `at`.
    pub fn passed(mut self, at: Instant, rounds: u32, bytes: u64) -> Probe {
        let took = self.lap(at, ProbeStage::RoundTrips);
        self.end(Some(took), ProbeEnd::Passed { rounds, bytes })
    }

    /// The step it waited for refused.
    pub fn refused(self, why: String) -> Probe {
        let at = self.stage;
        self.end(None, ProbeEnd::Refused { at, why })
    }

    /// The step it waited for said nothing within `window`.
    pub fn silent(self, window: Duration) -> Probe {
        let at = self.stage;
        self.end(
            None,
            ProbeEnd::Silent {
                at,
                after_s: window.as_secs_f64(),
            },
        )
    }
}

/// What a card's health comes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Probed, and every step passed.
    Ok,
    /// senlib-rs judged it healthy: idle at rest, and its open's DMA check answered.
    Healthy,
    /// Known bad: it does not decode its memory, its open's DMA check went unanswered, or a
    /// probe refused or went silent.
    Unhealthy,
    /// A process holds it — found at rest, or by its open — and nothing found it wrong.
    InUse,
    /// Its sysfs facts did not read.
    Unread,
}

impl Verdict {
    /// How the verdict reads on a terminal — the one place a verdict gets its colour.
    pub const fn style(self) -> Style {
        match self {
            Verdict::Ok => Style::Good,
            Verdict::Healthy => Style::Good,
            Verdict::Unhealthy => Style::Bad,
            Verdict::InUse => Style::Warn,
            Verdict::Unread => Style::Dim,
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Verdict::Ok => "ok",
            Verdict::Healthy => "healthy",
            Verdict::Unhealthy => "UNHEALTHY",
            Verdict::InUse => "in use",
            Verdict::Unread => "unread",
        })
    }
}

/// A card's health: senlib-rs's judgment ([`flex_rs::card_info::card_info`]), as this report
/// states it, or what `--probe` found on a card senlib-rs judged healthy.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Health {
    /// Its sysfs facts could not be read, so nothing is known and nothing opened it.
    Unread { why: String },
    /// It does not decode its memory: no process can reach its registers.
    NoDecode {
        #[serde(serialize_with = "super::json::fault")]
        fault: DecodeFault,
    },
    /// A process has it enabled. It is not opened: the static read is the whole answer.
    InUse {
        #[serde(serialize_with = "super::json::holders")]
        holders: Vec<Holder>,
    },
    /// It was idle, and its open found it held by another open: a process took it since it was
    /// read. Not opened, and nothing found it wrong.
    Taken {
        #[serde(serialize_with = "super::json::group")]
        group: GroupNo,
    },
    /// It was idle, and its open refused: the card never completed the open's DMA, or the open
    /// failed — the open's own words.
    NoDma { why: String },
    /// It was idle, and its open's DMA check answered.
    Healthy,
    /// It was healthy, and opened and exercised.
    Probed { probe: Probe },
}

impl Health {
    /// senlib-rs's judgment of the card, as this report states it — every judgment its own
    /// state, so a judgment senlib-rs adds is a build error here until it is stated.
    pub fn of(info: &CardInfo) -> Self {
        match &info.health {
            Judged::Healthy => Health::Healthy,
            Judged::Refused(Excluded::Open(refusal)) => Health::opened(refusal),
            Judged::Refused(Excluded::AtRest(refusal)) => match refusal {
                Unclaimable::Unread { why } => Health::Unread { why: why.clone() },
                Unclaimable::NoDecode { fault } => Health::NoDecode { fault: *fault },
                Unclaimable::InUse => Health::InUse {
                    holders: info.holders.clone(),
                },
            },
        }
    }

    /// A refused open of an idle card, as this report states it: a held card is taken, every
    /// other refusal is the open's words.
    pub fn opened(refusal: &OpenRefusal) -> Self {
        match refusal {
            OpenRefusal::Held { group } => Health::taken(*group),
            OpenRefusal::Door(why) => Health::NoDma { why: why.clone() },
        }
    }

    /// An idle card whose open found its vfio group `group` held: taken since it was read.
    pub fn taken(group: GroupNo) -> Self {
        Health::Taken { group }
    }

    /// Is the card one a probe may open — healthy by senlib-rs's judgment?
    pub fn probe_may_open(&self) -> bool {
        matches!(self, Health::Healthy)
    }

    /// The verdict — the one place a health state is judged.
    pub fn verdict(&self) -> Verdict {
        match self {
            Health::Unread { .. } => Verdict::Unread,
            Health::NoDecode { .. } => Verdict::Unhealthy,
            Health::InUse { .. } | Health::Taken { .. } => Verdict::InUse,
            Health::NoDma { .. } => Verdict::Unhealthy,
            Health::Healthy => Verdict::Healthy,
            Health::Probed { probe } => match probe.end {
                ProbeEnd::Passed { .. } => Verdict::Ok,
                ProbeEnd::Refused { .. } | ProbeEnd::Silent { .. } => Verdict::Unhealthy,
            },
        }
    }

    /// Is the card known bad?
    pub fn unhealthy(&self) -> bool {
        self.verdict() == Verdict::Unhealthy
    }

    /// The verdict in a sentence.
    fn detail(&self) -> String {
        match self {
            Health::Unread { why } => format!("sysfs unread, not opened: {why}"),
            Health::NoDecode { fault } => format!("{fault}; not opened"),
            Health::InUse { holders } if holders.is_empty() => {
                "enabled by a process outside this PID namespace; not opened".to_string()
            }
            Health::InUse { holders } => {
                let who: Vec<String> = holders.iter().map(Holder::to_string).collect();
                format!("held by {}; not opened", who.join(", "))
            }
            Health::Taken { group } => {
                format!(
                    "taken since it was read: its open found vfio group {group} held; not opened"
                )
            }
            Health::NoDma { why } => format!("its open refused: {why}"),
            Health::Healthy => {
                "opened, and its DMA check answered (--probe exercises it)".to_string()
            }
            Health::Probed { probe } => {
                let secs = |s: Option<f64>| s.map_or("-".to_string(), |s| format!("{s:.1} s"));
                let steps = format!(
                    "open {}, bring-up {}",
                    secs(probe.open_s),
                    secs(probe.build_s)
                );
                let memory = probe
                    .memory_bytes
                    .map_or(String::new(), |b| format!(", card memory {}", gib(b)));
                match &probe.end {
                    ProbeEnd::Passed { rounds, bytes } => format!(
                        "probe passed: {steps}{memory}, {rounds} round trips of {} in {}",
                        mib(*bytes),
                        secs(probe.round_trips_s)
                    ),
                    ProbeEnd::Refused { at, why } => {
                        format!("probe refused at {at}: {why} ({steps}{memory})")
                    }
                    ProbeEnd::Silent { at, after_s } => format!(
                        "probe heard nothing from {at} within {after_s:.0} s — the card took \
                         the work and never reported it done ({steps}{memory})"
                    ),
                }
            }
        }
    }
}

/// One card's entry.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CardReport {
    /// Its index in senlib's enumeration.
    pub index: u32,
    #[serde(serialize_with = "super::json::bdf")]
    pub bdf: Bdf,
    #[serde(serialize_with = "super::json::pci_facts")]
    pub pci: Fact<PciFacts>,
    pub root: Fact<Root>,
    pub numa: Fact<Numa>,
    pub health: Health,
    /// What the device plugin probed off the card (its topology file's `metadata`).
    #[serde(serialize_with = "super::json::metadata")]
    pub plugin: Option<Metadata>,
    /// The link bandwidth the plugin states.
    pub plugin_linkspeed: Option<String>,
    /// Its peers among this report's cards, tier by tier, from the plugin's file.
    #[serde(serialize_with = "super::json::peers")]
    pub peers: Vec<PeerTier>,
}

impl CardReport {
    /// A card's entry from what sysfs and flex-rs read; the plugin's facts are joined in by
    /// [`HostReport::new`].
    pub fn new(
        index: u32,
        bdf: Bdf,
        pci: Fact<PciFacts>,
        root: Fact<Root>,
        numa: Fact<Numa>,
        health: Health,
    ) -> Self {
        CardReport {
            index,
            bdf,
            pci,
            root,
            numa,
            health,
            plugin: None,
            plugin_linkspeed: None,
            peers: Vec::new(),
        }
    }
}

/// The cards under one PCIe root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RootGroup {
    pub root: Root,
    #[serde(serialize_with = "super::json::bdfs")]
    pub cards: Vec<Bdf>,
    /// The cards a world could take NOW: healthy by senlib-rs's judgment, or probed and passed.
    /// A card another process holds, or whose state did not read, is not counted.
    #[serde(serialize_with = "super::json::bdfs")]
    pub usable: Vec<Bdf>,
    /// The largest world a build can name ([`scratchy_tp_world::WORLDS`]) whose every rank fits
    /// on this root's usable cards; `None` when not even one card is usable.
    pub largest_world: Option<u32>,
}

impl Verdict {
    /// Can a world take this card now? The one place "usable" is judged.
    pub const fn usable(self) -> bool {
        matches!(self, Verdict::Ok | Verdict::Healthy)
    }
}

/// The largest world a build can name that `cards` usable cards hold.
pub fn largest_world(cards: usize) -> Option<u32> {
    scratchy_tp_world::WORLDS
        .into_iter()
        .rev()
        .find(|&w| w as usize <= cards)
}

/// The cards grouped by root, roots in name order, cards in report order. A card whose root is
/// unread joins no group.
pub fn roots(cards: &[CardReport]) -> Vec<RootGroup> {
    let mut by_root: BTreeMap<&Root, (Vec<Bdf>, Vec<Bdf>)> = BTreeMap::new();
    for card in cards {
        if let Some(root) = card.root.known() {
            let (all, usable) = by_root.entry(root).or_default();
            all.push(card.bdf);
            if card.health.verdict().usable() {
                usable.push(card.bdf);
            }
        }
    }
    by_root
        .into_iter()
        .map(|(root, (cards, usable))| RootGroup {
            root: root.clone(),
            largest_world: largest_world(usable.len()),
            cards,
            usable,
        })
        .collect()
}

/// The deployment's card-placement variables: `AIU_WORLD_RANK_*` and `AIU_TIER_*`, as set.
pub fn deployment_env(
    vars: impl IntoIterator<Item = (String, String)>,
) -> BTreeMap<String, String> {
    const PREFIXES: [&str; 2] = ["AIU_WORLD_RANK_", "AIU_TIER_"];
    vars.into_iter()
        .filter(|(name, _)| PREFIXES.iter().any(|p| name.starts_with(p)))
        .collect()
}

/// The topology file's header, as read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TopoHeader {
    pub version: Option<String>,
    pub server: Option<String>,
    pub timestamp: Option<String>,
    /// How many devices the file lists on the node.
    pub node_devices: usize,
}

/// Where the topology came from.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Topology {
    pub path: String,
    pub file: Fact<TopoHeader>,
}

/// The whole report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HostReport {
    /// This `spyre` binary's version.
    pub spyre_version: String,
    /// The kernel's release; vfio-pci is the kernel's own driver.
    pub kernel: Fact<String>,
    pub topology: Topology,
    pub env: BTreeMap<String, String>,
    pub cards: Vec<CardReport>,
    pub roots: Vec<RootGroup>,
    /// The largest world a build can name that one root's usable cards hold; `None` when no root
    /// holds even one usable card.
    pub largest_world_on_one_root: Option<u32>,
    /// The cards known bad, in report order.
    #[serde(serialize_with = "super::json::bdfs")]
    pub unhealthy: Vec<Bdf>,
}

impl HostReport {
    /// The report over `cards`, the plugin's facts joined in from `topo` when it read.
    pub fn new(
        spyre_version: &str,
        kernel: Fact<String>,
        topo_path: &Path,
        topo: Result<TopoFile, TopoError>,
        env: BTreeMap<String, String>,
        mut cards: Vec<CardReport>,
    ) -> Self {
        let ours: Vec<Bdf> = cards.iter().map(|c| c.bdf).collect();
        if let Ok(topo) = &topo {
            for card in &mut cards {
                card.plugin = topo.metadata(card.bdf).cloned();
                card.plugin_linkspeed = topo.linkspeed(card.bdf).map(str::to_string);
                card.peers = topo.peers_among(card.bdf, &ours);
            }
        }
        let roots = roots(&cards);
        HostReport {
            spyre_version: spyre_version.to_string(),
            kernel,
            topology: Topology {
                path: topo_path.display().to_string(),
                file: Fact::of(topo.map(|t| TopoHeader {
                    node_devices: t.devices.len(),
                    version: t.version.map(|v| v.to_string()),
                    server: t.server,
                    timestamp: t.timestamp,
                })),
            },
            env,
            largest_world_on_one_root: roots.iter().filter_map(|r| r.largest_world).max(),
            roots,
            unhealthy: cards
                .iter()
                .filter(|c| c.health.unhealthy())
                .map(|c| c.bdf)
                .collect(),
            cards,
        }
    }

    /// Write the report as JSON.
    ///
    /// # Errors
    /// The writer's.
    pub fn write_json(&self, out: impl std::io::Write) -> serde_json::Result<()> {
        serde_json::to_writer_pretty(out, self)
    }

    /// The report as tables for a person.
    /// The human report: plain, or with ANSI colour (`paint`). Both carry the same text.
    pub fn table(&self, paint: Paint) -> String {
        let mut out = String::new();
        let title = |t: &str| paint.span(Style::Head, t);
        // Each root's colour is its position in `self.roots`, so every table agrees on it.
        let root_style = |root: Option<&Root>| {
            root.and_then(|r| self.roots.iter().position(|g| &g.root == r))
                .map(Style::Root)
        };
        let shorts = |cards: &[Bdf]| {
            if cards.is_empty() {
                "-".to_string()
            } else {
                cards
                    .iter()
                    .map(|b| b.short())
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        };
        let unread = |why: &str| format!("unread ({why})");
        let _ = writeln!(
            out,
            "spyre {} · kernel {} · {} card(s), senlib order",
            self.spyre_version,
            match &self.kernel {
                Fact::Known(k) => k.clone(),
                Fact::Unread { unread: why } => unread(why),
            },
            self.cards.len()
        );
        let _ = match &self.topology.file {
            Fact::Known(h) => writeln!(
                out,
                "topology {} · v{} · {} · {} · {} device(s) on the node",
                self.topology.path,
                h.version.as_deref().unwrap_or("?"),
                h.server.as_deref().unwrap_or("?"),
                h.timestamp.as_deref().unwrap_or("?"),
                h.node_devices
            ),
            Fact::Unread { unread: why } => {
                writeln!(out, "topology {}", unread(why))
            }
        };
        let env: Vec<String> = self.env.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let _ = writeln!(
            out,
            "env AIU_WORLD_RANK_* / AIU_TIER_*: {}",
            if env.is_empty() {
                "none set".to_string()
            } else {
                env.join(" ")
            }
        );

        let mut cards = Table::new(&[
            "#",
            "CARD",
            "HEALTH",
            "ROOT",
            "NUMA",
            "CPUS",
            "GROUP",
            "LINK",
            "ID",
            "CMD",
            "BAR0",
            "AER c/nf/f",
            "BOOT",
            "MEMORY",
        ]);
        for card in &self.cards {
            let pci = card.pci.known();
            let opt = |s: Option<String>| s.unwrap_or_else(|| "-".to_string());
            let numa = card.numa.known();
            cards.row(vec![
                card.index.to_string(),
                card.bdf.to_string(),
                card.health.verdict().to_string(),
                card.root
                    .known()
                    .map_or_else(|| "?".to_string(), Root::to_string),
                opt(numa.and_then(|n| n.node).map(|n| n.to_string())),
                opt(numa.and_then(|n| n.cpus.clone())),
                opt(pci.and_then(|p| p.iommu_group).map(|g| g.to_string())),
                opt(pci.and_then(|p| p.link.as_ref()).map(|l| {
                    let down = if l.downtrained() { " (down)" } else { "" };
                    format!("{}{down}", l.current)
                })),
                opt(pci.map(|p| format!("{}:{} r{:02x}", p.vendor, p.device, p.revision))),
                opt(pci.map(|p| p.command.to_string())),
                opt(pci.map(|p| {
                    if p.bar0.assigned() {
                        mib(p.bar0.bytes())
                    } else {
                        "unassigned".to_string()
                    }
                })),
                opt(pci.and_then(|p| p.aer).map(|a| a.to_string())),
                opt(card
                    .plugin
                    .as_ref()
                    .and_then(|m| m.boot_version)
                    .map(|v| v.to_string())),
                opt(card
                    .plugin
                    .as_ref()
                    .and_then(|m| m.memory.as_ref())
                    .and_then(|m| m.size.clone())),
            ]);
            let verdict = card.health.verdict();
            cards.style_last(2, verdict.style());
            if let Some(style) = root_style(card.root.known()) {
                cards.style_last(1, style);
                cards.style_last(3, style);
            }
            // The register that IS the fault reads red; a sound register stays plain.
            match &card.health {
                Health::NoDecode {
                    fault: DecodeFault::MemoryDecodeOff,
                } => cards.style_last(9, Style::Bad),
                Health::NoDecode {
                    fault: DecodeFault::Bar0Unassigned,
                } => cards.style_last(10, Style::Bad),
                _ => {}
            }
        }
        let _ = write!(out, "\n{}", cards.render(paint));

        let _ = writeln!(out, "\n{}", title("health"));
        for card in &self.cards {
            let style = card.health.verdict().style();
            let _ = writeln!(
                out,
                "  {}  {}",
                card.bdf.short(),
                paint.span(style, &card.health.detail())
            );
        }

        let mut peers = Table::new(&["CARD", "TIER 0", "TIER 1", "TIER 2"]);
        for card in &self.cards {
            let mut tiers = vec!["-".to_string(); 3];
            for tier in &card.peers {
                let mut by_distance: BTreeMap<u32, Vec<Bdf>> = BTreeMap::new();
                for (peer, distance) in &tier.peers {
                    by_distance.entry(*distance).or_default().push(*peer);
                }
                tiers[usize::from(tier.tier)] = by_distance
                    .iter()
                    .map(|(d, ps)| format!("{} (d {d})", shorts(ps)))
                    .collect::<Vec<_>>()
                    .join(", ");
            }
            let mut row = vec![card.bdf.short()];
            row.extend(tiers);
            peers.row(row);
        }
        let _ = write!(
            out,
            "\n{}\n{}",
            title("peers among these cards (topology file)"),
            peers.render(paint)
        );

        let mut roots = Table::new(&["ROOT", "CARDS", "USABLE", "LARGEST TP WORLD"]);
        for (i, group) in self.roots.iter().enumerate() {
            roots.row(vec![
                group.root.to_string(),
                shorts(&group.cards),
                shorts(&group.usable),
                world_text(group.largest_world),
            ]);
            roots.style_last(0, Style::Root(i));
        }
        let _ = write!(out, "\n{}\n{}", title("roots"), roots.render(paint));
        let _ = writeln!(
            out,
            "\nlargest tp world on one root: {} · unhealthy: {}",
            paint.span(Style::Head, &world_text(self.largest_world_on_one_root)),
            if self.unhealthy.is_empty() {
                paint.span(Style::Good, "none")
            } else {
                paint.span(Style::Bad, &shorts(&self.unhealthy))
            }
        );
        out
    }
}

/// How a span of the table reads on a terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Plain,
    /// A column header or a section title.
    Head,
    /// A card that passed its probe.
    Good,
    /// A card known bad, and the fact that makes it so.
    Bad,
    /// A card a process holds.
    Warn,
    /// A fact that did not read.
    Dim,
    /// The `i`-th PCIe root of the report, in [`HostReport::roots`] order: cards under one root
    /// share a colour. The palette leaves out red, green and yellow, which carry health.
    Root(usize),
}

/// The root colours, cycled when a host has more roots than this.
const ROOT_SGR: [&str; 6] = ["36", "35", "34", "96", "95", "94"];

impl Style {
    /// The SGR parameters of the style; `None` for plain text.
    const fn sgr(self) -> Option<&'static str> {
        match self {
            Style::Plain => None,
            Style::Head => Some("1"),
            Style::Good => Some("32"),
            Style::Bad => Some("1;31"),
            Style::Warn => Some("33"),
            Style::Dim => Some("2"),
            Style::Root(i) => Some(ROOT_SGR[i % ROOT_SGR.len()]),
        }
    }
}

/// Whether the table is written with ANSI colour. Widths are always measured on the plain text,
/// so a painted table lines up exactly as the plain one does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Paint {
    Plain,
    Ansi,
}

impl Paint {
    /// `text` in `style`.
    fn span(self, style: Style, text: &str) -> String {
        match (self, style.sgr()) {
            (Paint::Ansi, Some(sgr)) => format!("\x1b[{sgr}m{text}\x1b[0m"),
            _ => text.to_string(),
        }
    }
}

/// A world as the build names it: `tp/N`, `1` for the one-rank world, `-` for none.
fn world_text(world: Option<u32>) -> String {
    match world {
        None => "-".to_string(),
        Some(1) => "1".to_string(),
        Some(n) => format!("tp/{n}"),
    }
}

/// Bytes as GiB, one decimal.
fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

/// Bytes as MiB, whole.
fn mib(bytes: u64) -> String {
    format!("{} MiB", bytes >> 20)
}

/// One table cell: its text and how it reads on a terminal.
struct Cell {
    text: String,
    style: Style,
}

impl From<String> for Cell {
    fn from(text: String) -> Self {
        Cell {
            text,
            style: Style::Plain,
        }
    }
}

/// Left-aligned columns, each as wide as its widest cell, two spaces apart.
struct Table {
    rows: Vec<Vec<Cell>>,
}

impl Table {
    fn new(header: &[&str]) -> Self {
        Table {
            rows: vec![
                header
                    .iter()
                    .map(|h| Cell {
                        text: h.to_string(),
                        style: Style::Head,
                    })
                    .collect(),
            ],
        }
    }

    fn row(&mut self, cells: Vec<String>) {
        self.rows.push(cells.into_iter().map(Cell::from).collect());
    }

    /// Restyle cell `column` of the row just added.
    fn style_last(&mut self, column: usize, style: Style) {
        if let Some(cell) = self.rows.last_mut().and_then(|r| r.get_mut(column)) {
            cell.style = style;
        }
    }

    fn render(&self, paint: Paint) -> String {
        let columns = self.rows[0].len();
        let widths: Vec<usize> = (0..columns)
            .map(|c| {
                self.rows
                    .iter()
                    .map(|r| r.get(c).map_or(0, |s| s.text.chars().count()))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let mut out = String::new();
        for row in &self.rows {
            // Pad on the plain text, then paint, so the escape codes never count as width; the
            // last cell is left unpadded, as the plain table trims its line.
            let last = row.len().saturating_sub(1);
            let line: Vec<String> = row
                .iter()
                .zip(&widths)
                .enumerate()
                .map(|(i, (cell, w))| {
                    let pad = if i == last {
                        0
                    } else {
                        w.saturating_sub(cell.text.chars().count())
                    };
                    format!("{}{}", paint.span(cell.style, &cell.text), " ".repeat(pad))
                })
                .collect();
            let _ = writeln!(out, "{}", line.join("  ").trim_end());
        }
        out
    }
}
