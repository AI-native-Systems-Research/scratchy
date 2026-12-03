// SPDX-License-Identifier: Apache-2.0

//! `spyre card <verb>` — the host's Spyre cards. `info` is an inspector: senlib's enumeration
//! (flex-rs's card table), each card's sysfs facts and placement, the device plugin's topology
//! file, and each card's health as senlib-rs's claim judges it ([`flex_rs::card_claim::health`]:
//! a card no process holds is opened once — the open boots a card it finds not booted, and
//! reads 4 KiB from the card, refusing one that never answers — and closed; a card a process
//! holds is never opened). With `--probe`, each healthy card also gets one more open and a
//! burst of DMA round trips through the card's own runtime
//! ([`scratchy_target_spyre_card::inspect`]).
//! Health is reported data: the command exits non-zero only when a card is known bad, after
//! printing the whole report.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use clap::{Parser, Subcommand};

use flex_rs::card_claim::pci::Bdf;
use flex_rs::card_claim::topo::{self, TopoFile};
use flex_rs::numa::{CardCpus, PciRoot};
use scratchy_target_spyre_card::inspect::{self, ProbeStep};
use scratchy_target_spyre_card::runtime::{CardTable, EnumeratedCard};
use scratchy_target_spyre_cli::card_info::report::{
    CardReport, Fact, Health, HostReport, Numa, Paint, Probe, ProbeLog, Root, deployment_env,
};
use scratchy_target_spyre_cli::card_info::sysfs::{self, PciFacts, VfioHolders};

/// `spyre card <subcommand>`.
#[derive(Parser, Debug)]
pub struct CardCommand {
    #[command(subcommand)]
    pub command: CardSubcommand,
}

#[derive(Subcommand, Debug)]
pub enum CardSubcommand {
    /// Every Spyre card this host exposes: identity, PCIe topology, health and versions.
    Info(InfoArgs),
}

/// Arguments for `spyre card info`.
#[derive(Parser, Debug)]
pub struct InfoArgs {
    /// Print the report as JSON instead of tables.
    #[arg(long)]
    pub json: bool,

    /// Open each healthy card again, build its runtime and run a burst of DMA round trips on it,
    /// one card after another. The open is senlib's own door, the one every serve takes. A card
    /// that goes silent stays open on its own thread until the command exits, while the next
    /// cards are probed. Without this a healthy card is opened only for senlib-rs's own check; a
    /// card some process holds is never opened.
    #[arg(long)]
    pub probe: bool,

    /// How long a probe step may go unanswered before the card is reported silent.
    #[arg(long, value_name = "SECS", default_value_t = 60)]
    pub probe_timeout: u64,

    /// The device plugin's topology file (`AIU_TOPO_FILE` is the deployment's own name for it).
    #[arg(long, value_name = "PATH", env = "AIU_TOPO_FILE", default_value = topo::DEFAULT_PATH)]
    pub topo: PathBuf,

    /// Colour the tables: `auto` colours only when stdout is a terminal. JSON is never coloured.
    #[arg(long, value_enum, default_value_t = ColorChoice::Auto)]
    pub color: ColorChoice,
}

/// `--color`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

impl ColorChoice {
    /// The paint for a table written to stdout.
    fn paint(self) -> Paint {
        use std::io::IsTerminal as _;
        match self {
            ColorChoice::Always => Paint::Ansi,
            ColorChoice::Never => Paint::Plain,
            ColorChoice::Auto if std::io::stdout().is_terminal() => Paint::Ansi,
            ColorChoice::Auto => Paint::Plain,
        }
    }
}

pub fn run(command: CardCommand) -> Result<()> {
    match command.command {
        CardSubcommand::Info(args) => info(&args),
    }
}

fn info(args: &InfoArgs) -> Result<()> {
    let table = CardTable::enumerate().map_err(|e| anyhow!("Spyre card table: {e}"))?;
    let proc = Path::new(sysfs::PROC);
    let devices = Path::new(sysfs::PCI_DEVICES);
    let holders = VfioHolders::scan(proc);
    // senlib-rs's own judgment, one per card: what its claim would make of each.
    let verdicts = flex_rs::card_claim::health(&table);
    let mut cards = table
        .cards()
        .iter()
        .zip(&verdicts)
        .map(|(entry, verdict)| {
            let bdf: Bdf = entry.pci().parse()?;
            let pci = Fact::of(PciFacts::read(devices, bdf));
            let root = Fact::of(PciRoot::read(entry.pci()).map(|r| Root::named(r.get())));
            let numa = Fact::of(CardCpus::read(entry.pci()).map(|c| Numa {
                node: c.node().map(|n| n.get()),
                cpus: c.cpus().map(|l| l.to_string()),
                no_node: c.no_node().map(|why| why.to_string()),
            }));
            let health = Health::at_rest(&pci, &holders).judged(verdict);
            Ok(CardReport::new(entry.index(), bdf, pci, root, numa, health))
        })
        .collect::<Result<Vec<_>>>()?;

    if args.probe {
        // flex-rs states what it reads at a card's open (the PCI RAS error mode) and at its
        // close (the final ECC counts) as log lines, in its own words: they go to stderr as
        // they are, beside the report. Probes run one card after another, each waiting for the
        // card before it to close, so each card's lines stand together. The one exception is a
        // card that went silent: its thread keeps it open (the process's exit closes it), and
        // the next card is probed while it does.
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_max_level(tracing_subscriber::filter::LevelFilter::INFO)
            .try_init()
            .map_err(|e| anyhow!("the probe's log subscriber: {e}"))?;
        let window = Duration::from_secs(args.probe_timeout);
        for ((card, entry), verdict) in cards.iter_mut().zip(table.cards()).zip(&verdicts) {
            // Read again just before the open: a process that took the card since the first
            // read is left alone.
            card.pci = Fact::of(PciFacts::read(devices, card.bdf));
            card.health = Health::at_rest(&card.pci, &VfioHolders::scan(proc)).judged(verdict);
            if card.health.probe_may_open() {
                card.health = Health::Probed {
                    probe: probe(entry, window),
                };
            }
        }
    }

    let report = HostReport::new(
        env!("CARGO_PKG_VERSION"),
        Fact::of(sysfs::kernel_release(proc)),
        &args.topo,
        TopoFile::read(&args.topo),
        deployment_env(std::env::vars()),
        cards,
    );
    if args.json {
        report.write_json(std::io::stdout().lock())?;
        println!();
    } else {
        print!("{}", report.table(args.color.paint()));
    }
    if !report.unhealthy.is_empty() {
        let names: Vec<String> = report.unhealthy.iter().map(|b| b.to_string()).collect();
        bail!(
            "{} of {} Spyre card(s) unhealthy: {}",
            report.unhealthy.len(),
            report.cards.len(),
            names.join(", ")
        );
    }
    Ok(())
}

/// What the probe thread says: a step, as it lands — then, once the probe has returned and
/// its card has closed, that it is done.
enum Heard {
    Step(Instant, ProbeStep),
    Closed,
}

/// Probe one card on a thread of its own and keep the clock: each step gets `window` to land.
/// A card that goes silent is left to its thread — the process's exit closes it — and reported
/// silent at the step it never finished.
fn probe(entry: &EnumeratedCard, window: Duration) -> Probe {
    let (tx, rx) = mpsc::channel();
    let card = entry.clone();
    let start = Instant::now();
    let log = ProbeLog::start(start);
    let spawned = std::thread::Builder::new()
        .name(format!("probe-{}", entry.pci()))
        .spawn(move || {
            inspect::probe(card, |step| {
                // A send fails only once the clock gave up on this card; there is no one left
                // to tell.
                let _ = tx.send(Heard::Step(Instant::now(), step));
            });
            let _ = tx.send(Heard::Closed);
        });
    if let Err(e) = spawned {
        return log.refused(format!("spawn the probe thread: {e}"));
    }
    let mut log = log;
    let ended = loop {
        let wait = log
            .deadline(window)
            .saturating_duration_since(Instant::now());
        match rx.recv_timeout(wait) {
            Ok(Heard::Step(at, ProbeStep::Opened)) => log.opened(at),
            Ok(Heard::Step(at, ProbeStep::Built(memory))) => log.built(at, memory.bytes()),
            Ok(Heard::Step(at, ProbeStep::RoundTrips { rounds, bytes })) => {
                break log.passed(at, rounds, bytes);
            }
            Ok(Heard::Step(_, ProbeStep::Refused(why))) => break log.refused(why.to_string()),
            Ok(Heard::Closed) | Err(RecvTimeoutError::Disconnected) => {
                return log.refused("the probe thread ended without a verdict".to_string());
            }
            Err(RecvTimeoutError::Timeout) => return log.silent(window),
        }
    };
    // The verdict is in; wait (as long as a step may take) for the card to close, so the next
    // probe's open — and its log lines — come after this one's close.
    let _ = rx.recv_timeout(window);
    ended
}
