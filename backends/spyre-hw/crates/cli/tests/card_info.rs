// SPDX-License-Identifier: Apache-2.0

//! `spyre card info`'s card-free half, end to end over files shaped as the kernel and the
//! device plugin write them: a sysfs tree and a `/proc` under this test's own target
//! directory, and a checked-in topology file in the plugin's shape (`fixtures/topo.json`, its
//! addresses and values made up).
//!
//! The host it builds is the one the inspector was written against: eight cards over three
//! PCIe roots — five under the first, two under the second, one under the third — where two
//! have no BAR0 address, one has its memory decode switched off, one decodes but never completes
//! a DMA (senlib-rs's check refuses its open), and three are held by a running process. Its
//! facts' types and the health judgment are flex-rs's, so it builds under `spyre-hw`.

#![cfg(feature = "spyre-hw")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flex_rs::card_claim::pci::{AtRest, Bdf, DecodeFault};
use flex_rs::card_claim::topo::TopoFile;
use scratchy_target_spyre_cli::card_info::report::{
    CardReport, Fact, Health, HostReport, Numa, Paint, ProbeEnd, ProbeLog, ProbeStage, Root,
    Verdict, deployment_env, largest_world,
};
use scratchy_target_spyre_cli::card_info::sysfs::{
    Holder, IommuGroup, PciFacts, VfioHolders, kernel_release,
};

/// A directory tree under this test's own target directory, never `/tmp`.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str) -> Self {
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Tree(root)
    }

    fn file(&self, rel: &str, bytes: &[u8]) {
        let path = self.0.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn link(&self, rel: &str, target: &str) {
        let path = self.0.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(target, path).unwrap();
    }
}

/// One card's state at rest, as its sysfs directory states it.
struct Card {
    bus: &'static str,
    root: &'static str,
    command: u16,
    bar0: u64,
    enable: u32,
    group: u32,
}

/// The host: senlib's order, as a pod's device plugin hands it out (not bus order).
const HOST: [Card; 8] = [
    // held by the running process
    card("15", "pci0000:10", 0x0146, 0x1eec_8200_0000, 1, 194),
    card("12", "pci0000:10", 0x0146, 0x1eeb_8200_0000, 1, 195),
    card("31", "pci0000:30", 0x0146, 0x1f0e_8200_0000, 1, 158),
    // idle and sound: a probe passes it
    card("32", "pci0000:30", 0x0142, 0x1f0d_8200_0000, 0, 159),
    // no BAR0 address
    card("58", "pci0000:50", 0x0140, 0, 0, 97),
    card("11", "pci0000:10", 0x0140, 0, 0, 189),
    // memory decode switched off
    card("14", "pci0000:10", 0x0000, 0x1eee_8200_0000, 0, 192),
    // decodes at rest, never completes a DMA: senlib-rs's check refuses its open
    card("13", "pci0000:10", 0x0142, 0x1eed_8200_0000, 0, 193),
];

/// One row of [`HOST`]: bus, root, command register, BAR0 start, enable count, IOMMU group.
const fn card(
    bus: &'static str,
    root: &'static str,
    command: u16,
    bar0: u64,
    enable: u32,
    group: u32,
) -> Card {
    Card {
        bus,
        root,
        command,
        bar0,
        enable,
        group,
    }
}

fn bdf(bus: &str) -> Bdf {
    format!("0000:{bus}:00.0").parse().unwrap()
}

/// `bdf`'s row of the cards table: the line whose first field is the card's index and that names
/// the card. The header lines name cards too (the deployment's `AIU_WORLD_RANK_*`), so a line that
/// merely contains the address is not the row.
fn card_row<'t>(table: &'t str, bdf: &str) -> &'t str {
    table
        .lines()
        .find(|l| {
            l.split_whitespace()
                .next()
                .is_some_and(|f| f.chars().all(|c| c.is_ascii_digit()))
                && l.contains(bdf)
        })
        .unwrap_or_else(|| panic!("no row for {bdf} in\n{table}"))
}

/// IOMMU group `n`, minted the one way a group is: from the `/dev/vfio/<n>` path naming it.
fn group(n: u32) -> IommuGroup {
    IommuGroup::of_vfio_path(Path::new(&format!("/dev/vfio/{n}"))).unwrap()
}

/// The command register at its offset in a config-space head.
fn config(command: u16) -> Vec<u8> {
    let mut head = vec![0u8; 64];
    head[4..6].copy_from_slice(&command.to_le_bytes());
    head
}

/// Write `card`'s sysfs directory.
fn write_card(sys: &Tree, card: &Card) {
    let d = |f: &str| format!("0000:{}:00.0/{f}", card.bus);
    sys.file(&d("vendor"), b"0x1014\n");
    sys.file(&d("device"), b"0xabcd\n");
    sys.file(&d("revision"), b"0x02\n");
    sys.file(&d("config"), &config(card.command));
    let end = if card.bar0 == 0 {
        0
    } else {
        card.bar0 + 0x3f_ffff
    };
    sys.file(
        &d("resource"),
        format!(
            "{:#018x} {end:#018x} 0x000000000014220c\n\
             0x0000000000000000 0x0000000000000000 0x0000000000000000\n",
            card.bar0
        )
        .as_bytes(),
    );
    sys.file(&d("enable"), format!("{}\n", card.enable).as_bytes());
    sys.file(&d("current_link_speed"), b"32.0 GT/s PCIe\n");
    sys.file(&d("current_link_width"), b"16\n");
    sys.file(&d("max_link_speed"), b"32.0 GT/s PCIe\n");
    sys.file(&d("max_link_width"), b"16\n");
    let correctable = if card.bus == "13" { 1 } else { 0 };
    sys.file(
        &d("aer_dev_correctable"),
        format!("RxErr 0\nNonFatalErr {correctable}\nTOTAL_ERR_COR {correctable}\n").as_bytes(),
    );
    sys.file(
        &d("aer_dev_nonfatal"),
        b"Undefined 0\nDLP 0\nTOTAL_ERR_NONFATAL 0\n",
    );
    sys.file(
        &d("aer_dev_fatal"),
        b"Undefined 0\nDLP 0\nTOTAL_ERR_FATAL 0\n",
    );
    sys.file(&d("power_state"), b"D0\n");
    sys.link(
        &d("iommu_group"),
        &format!("../../../kernel/iommu_groups/{}", card.group),
    );
    sys.link(&d("driver"), "../../../bus/pci/drivers/vfio-pci");
}

/// The running process that holds the three enabled cards, and one that holds nothing.
fn write_proc(proc: &Tree) {
    proc.file("sys/kernel/osrelease", b"6.0.0-example\n");
    proc.file("7652/comm", b"spyre\n");
    proc.link("7652/fd/3", "/dev/vfio/vfio");
    for (fd, group) in [(4, 158), (5, 194), (6, 195), (7, 195)] {
        proc.link(&format!("7652/fd/{fd}"), &format!("/dev/vfio/{group}"));
    }
    proc.file("8000/comm", b"bash\n");
    proc.link("8000/fd/0", "/dev/null");
    proc.file("not-a-pid/comm", b"x\n");
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/topo.json")
}

/// The open's refusal senlib-rs's check gives `13` in these tests — carried through verbatim.
const NO_DMA: &str = "card does not complete a DMA";

/// senlib-rs's judgment of each card ([`flex_rs::card_claim::health`]): `13` opens and never
/// answers its DMA; every other card it opens is healthy.
fn verdict(bus: &str) -> flex_rs::card_claim::Health {
    match bus {
        "13" => flex_rs::card_claim::Health::Refused(flex_rs::card_claim::Excluded::Dma(
            NO_DMA.to_string(),
        )),
        _ => flex_rs::card_claim::Health::Healthy,
    }
}

/// What the probe reports for a healthy card: `32` passes; any other card opens and builds and
/// then never reports its round trips done.
fn probe(bus: &str) -> Health {
    let t0 = Instant::now();
    let mut log = ProbeLog::start(t0);
    log.opened(t0 + Duration::from_millis(5600));
    log.built(t0 + Duration::from_millis(6000), 112 << 30);
    let probe = match bus {
        "32" => log.passed(t0 + Duration::from_millis(6800), 32, 16 << 20),
        _ => log.silent(Duration::from_secs(60)),
    };
    Health::Probed { probe }
}

/// The report over the whole host, every card read from the tree and judged, the healthy ones
/// probed.
fn host(name: &str) -> HostReport {
    let sys = Tree::new(&format!("{name}-sys"));
    let proc = Tree::new(&format!("{name}-proc"));
    HOST.iter().for_each(|c| write_card(&sys, c));
    write_proc(&proc);
    let holders = VfioHolders::scan(&proc.0);
    let cards = HOST
        .iter()
        .zip(0u32..)
        .map(|(card, index)| {
            let bdf = bdf(card.bus);
            let pci = Fact::of(PciFacts::read(&sys.0, bdf));
            let mut health = Health::at_rest(&pci, &holders).judged(&verdict(card.bus));
            if health.probe_may_open() {
                health = probe(card.bus);
            }
            let numa = Numa {
                node: Some(if card.root == "pci0000:50" { 0 } else { 1 }),
                cpus: Some("36-71".to_string()),
                no_node: None,
            };
            CardReport::new(
                index,
                bdf,
                pci,
                Fact::Known(Root::named(card.root)),
                Fact::Known(numa),
                health,
            )
        })
        .collect();
    HostReport::new(
        "0.1.0",
        Fact::of(kernel_release(&proc.0)),
        &fixture(),
        TopoFile::read(&fixture()),
        deployment_env([
            ("AIU_WORLD_RANK_0".to_string(), "0000:32:00.0".to_string()),
            ("HOME".to_string(), "/work".to_string()),
        ]),
        cards,
    )
}

#[test]
fn reads_a_card_as_sysfs_files_it() {
    let sys = Tree::new("reads_a_card");
    write_card(&sys, &HOST[7]);
    let facts = PciFacts::read(&sys.0, bdf("13")).unwrap();
    assert_eq!(facts.vendor.to_string(), "1014");
    assert_eq!(facts.device.to_string(), "abcd");
    assert_eq!(facts.revision, 2);
    assert_eq!(facts.iommu_group, Some(group(193)));
    assert_eq!(facts.driver.as_deref(), Some("vfio-pci"));
    assert_eq!(facts.at_rest, AtRest::Idle);
    assert!(!facts.in_use());
    assert_eq!(facts.aer.unwrap().correctable, 1);
    assert!(!facts.link.as_ref().unwrap().downtrained());
    assert_eq!(facts.power_state.as_deref(), Some("D0"));
}

#[test]
fn a_card_missing_its_command_register_is_unread_by_path() {
    let sys = Tree::new("missing_config");
    write_card(&sys, &HOST[5]);
    std::fs::remove_file(sys.0.join("0000:11:00.0/config")).unwrap();
    let err = PciFacts::read(&sys.0, bdf("11")).unwrap_err();
    assert!(err.path.ends_with("config"), "{err}");
    let health = Health::at_rest(&Fact::of(Err::<PciFacts, _>(err)), &VfioHolders::default());
    assert_eq!(health.verdict(), Verdict::Unread);
    assert!(!health.probe_may_open());
}

#[test]
fn holders_are_the_processes_with_a_vfio_group_open() {
    let proc = Tree::new("holders");
    write_proc(&proc);
    let holders = VfioHolders::scan(&proc.0);
    let spyre = [Holder {
        pid: 7652,
        command: "spyre".to_string(),
    }];
    assert_eq!(holders.of(group(195)), &spyre);
    assert_eq!(holders.of(group(158)), &spyre);
    assert!(holders.of(group(193)).is_empty());
    assert_eq!(kernel_release(&proc.0).unwrap(), "6.0.0-example");
    assert!(kernel_release(&proc.0.join("absent")).is_err());
}

#[test]
fn the_health_at_rest_names_each_card_and_probes_only_the_healthy_ones() {
    let sys = Tree::new("at_rest_sys");
    let proc = Tree::new("at_rest_proc");
    HOST.iter().for_each(|c| write_card(&sys, c));
    write_proc(&proc);
    let holders = VfioHolders::scan(&proc.0);
    let at_rest = |bus| Health::at_rest(&Fact::of(PciFacts::read(&sys.0, bdf(bus))), &holders);
    assert_eq!(
        at_rest("11"),
        Health::NoDecode {
            fault: DecodeFault::Bar0Unassigned
        }
    );
    assert_eq!(
        at_rest("14"),
        Health::NoDecode {
            fault: DecodeFault::MemoryDecodeOff
        }
    );
    assert_eq!(
        at_rest("12"),
        Health::InUse {
            holders: vec![Holder {
                pid: 7652,
                command: "spyre".to_string()
            }]
        }
    );
    assert_eq!(at_rest("13"), Health::Idle);
    assert!(
        !at_rest("13").probe_may_open(),
        "an unjudged card is not probed"
    );
    // senlib-rs's judgment turns the idle cards into healthy or not; the other states stand.
    assert_eq!(
        at_rest("13").judged(&verdict("13")),
        Health::NoDma {
            why: NO_DMA.to_string()
        }
    );
    assert_eq!(at_rest("32").judged(&verdict("32")), Health::Healthy);
    assert_eq!(at_rest("11").judged(&verdict("11")), at_rest("11"));
    let may_open: Vec<&str> = HOST
        .iter()
        .filter(|c| at_rest(c.bus).judged(&verdict(c.bus)).probe_may_open())
        .map(|c| c.bus)
        .collect();
    assert_eq!(may_open, ["32"]);
}

#[test]
fn a_probe_names_the_step_it_never_finished() {
    let t0 = Instant::now();
    let mut log = ProbeLog::start(t0);
    let minute = Duration::from_secs(60);
    assert_eq!(log.deadline(minute), t0 + minute);
    log.opened(t0 + Duration::from_secs(5));
    assert_eq!(log.deadline(minute), t0 + Duration::from_secs(65));
    let refused = log.refused("open: driver refused".to_string());
    assert_eq!(refused.open_s, Some(5.0));
    assert_eq!(
        refused.end,
        ProbeEnd::Refused {
            at: ProbeStage::Build,
            why: "open: driver refused".to_string()
        }
    );
    let refused_at_open = ProbeLog::start(t0).refused("busy".to_string());
    assert!(matches!(
        refused_at_open.end,
        ProbeEnd::Refused {
            at: ProbeStage::Open,
            ..
        }
    ));
    let health = Health::Probed {
        probe: refused_at_open,
    };
    assert!(health.unhealthy());
}

#[test]
fn the_report_finds_the_bad_cards_and_the_largest_world_per_root() {
    let report = host("report_roots");
    let bad: Vec<String> = report.unhealthy.iter().map(|b| b.short()).collect();
    assert_eq!(bad, ["58", "11", "14", "13"]);
    /// One root's row: its name, its cards, its usable cards, its largest world.
    type RootRow = (String, Vec<String>, Vec<String>, Option<u32>);
    let roots: Vec<RootRow> = report
        .roots
        .iter()
        .map(|g| {
            (
                g.root.to_string(),
                g.cards.iter().map(|b| b.short()).collect(),
                g.usable.iter().map(|b| b.short()).collect(),
                g.largest_world,
            )
        })
        .collect();
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    // Usable is what a world could take NOW: 15, 12 and 31 are held by a process, so only 32
    // (probed and passed) counts.
    assert_eq!(
        roots,
        vec![
            (
                "pci0000:10".to_string(),
                s(&["15", "12", "11", "14", "13"]),
                vec![],
                None
            ),
            (
                "pci0000:30".to_string(),
                s(&["31", "32"]),
                s(&["32"]),
                Some(1)
            ),
            ("pci0000:50".to_string(), s(&["58"]), vec![], None),
        ]
    );
    assert_eq!(report.largest_world_on_one_root, Some(1));
    assert_eq!(report.env.len(), 1);
}

#[test]
fn the_report_joins_the_plugins_facts_for_these_cards_only() {
    let report = host("report_plugin");
    let card = |bus: &str| report.cards.iter().find(|c| c.bdf == bdf(bus)).unwrap();
    let c11 = card("11");
    assert_eq!(c11.plugin.as_ref().unwrap().boot_version, Some(1));
    assert_eq!(c11.plugin_linkspeed.as_deref(), Some("63.02 GB/s"));
    // `16` shares the root on the node, but it is not one of this host's cards.
    let tier0: Vec<String> = c11.peers[0].peers.iter().map(|(b, _)| b.short()).collect();
    assert_eq!(tier0, ["12", "13", "14", "15"]);
    assert_eq!(c11.peers.len(), 3);
    assert!(card("14").plugin.is_none());
    let header = report.topology.file.known().unwrap();
    assert_eq!(header.node_devices, 9);
    assert_eq!(header.version.as_deref(), Some("2.0"));
}

#[test]
fn the_table_states_every_card_and_the_summary() {
    let report = host("report_table");
    let table = report.table(Paint::Plain);
    let line = |bus: &str| card_row(&table, &format!("0000:{bus}:00.0")).to_string();
    assert!(line("11").contains("UNHEALTHY") && line("11").contains("unassigned"));
    assert!(line("14").contains("UNHEALTHY") && line("14").contains("0x0000"));
    assert!(line("13").contains("UNHEALTHY"));
    assert!(line("32").contains(" ok ") && line("32").contains("32.0 GT/s x16"));
    assert!(line("12").contains("in use") && line("12").contains("pci0000:10"));
    for text in [
        "held by pid 7652 (spyre); not opened",
        "memory decode off; not opened",
        "its open refused: card does not complete a DMA",
        "probe passed: open 5.6 s, bring-up 0.4 s",
        "AIU_WORLD_RANK_0=0000:32:00.0",
        "v2.0 · device-plugin-example",
        "largest tp world on one root: 1 · unhealthy: 58 11 14 13",
    ] {
        assert!(table.contains(text), "no {text:?} in\n{table}");
    }
    let root = table.lines().find(|l| l.starts_with("pci0000:10")).unwrap();
    assert_eq!(
        root.split_whitespace().collect::<Vec<_>>(),
        ["pci0000:10", "15", "12", "11", "14", "13", "-", "-"]
    );
}

#[test]
fn the_painted_table_is_the_plain_table_in_colour() {
    let report = host("report_paint");
    let plain = report.table(Paint::Plain);
    let painted = report.table(Paint::Ansi);
    assert!(
        !plain.contains('\x1b'),
        "the plain table carries no escape codes"
    );
    // Stripping every SGR sequence leaves the plain table byte for byte: the colour changes no
    // text and no column width.
    let mut stripped = String::new();
    let mut chars = painted.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            stripped.push(c);
        }
    }
    assert_eq!(stripped, plain);
    let row = card_row(&painted, "0000:11:00.0");
    assert!(row.contains("\x1b[1;31mUNHEALTHY\x1b[0m"), "{row:?}");
    assert!(row.contains("\x1b[1;31munassigned\x1b[0m"), "{row:?}");
    let ok = card_row(&painted, "0000:32:00.0");
    assert!(ok.contains("\x1b[32mok\x1b[0m"), "{ok:?}");
    // Cards under one root share its colour; the roots table paints that root the same.
    let sgr_before = |line: &str, text: &str| {
        let at = line.find(text).unwrap();
        let start = line[..at].rfind('\x1b').unwrap();
        line[start..at].to_string()
    };
    let a = sgr_before(card_row(&painted, "0000:11:00.0"), "0000:11:00.0");
    let b = sgr_before(card_row(&painted, "0000:14:00.0"), "0000:14:00.0");
    assert_eq!(a, b, "11 and 14 sit under pci0000:10");
    // The roots table's row is the one line that BEGINS with the root's colour and name.
    let root_row = painted
        .lines()
        .find(|l| l.starts_with(&format!("{a}pci0000:10")))
        .expect("the roots table paints pci0000:10 in its cards' colour");
    assert_eq!(sgr_before(root_row, "pci0000:10"), a);
}

#[test]
fn the_json_carries_the_same_report() {
    let report = host("report_json");
    let mut out = Vec::new();
    report.write_json(&mut out).unwrap();
    let json: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(json["largest_world_on_one_root"], 1);
    assert_eq!(
        json["unhealthy"],
        serde_json::json!([
            "0000:58:00.0",
            "0000:11:00.0",
            "0000:14:00.0",
            "0000:13:00.0"
        ])
    );
    let cards = json["cards"].as_array().unwrap();
    let card = |bus: &str| {
        cards
            .iter()
            .find(|c| c["bdf"] == format!("0000:{bus}:00.0"))
            .unwrap()
    };
    assert_eq!(card("14")["health"]["state"], "no_decode");
    assert_eq!(card("14")["health"]["fault"], "memory_decode_off");
    assert_eq!(card("11")["health"]["fault"], "bar0_unassigned");
    assert_eq!(card("11")["pci"]["command"], "0x0140");
    assert_eq!(card("12")["health"]["holders"][0]["pid"], 7652);
    assert_eq!(card("13")["health"]["state"], "no_dma");
    assert_eq!(card("13")["health"]["why"], NO_DMA);
    assert_eq!(card("32")["health"]["probe"]["end"]["result"], "passed");
    assert_eq!(card("32")["health"]["probe"]["memory_bytes"], 112u64 << 30);
    assert_eq!(card("32")["pci"]["vendor"], "1014");
    assert_eq!(card("32")["root"], "pci0000:30");
    assert_eq!(card("32")["numa"]["node"], 1);
    assert_eq!(json["kernel"], "6.0.0-example");
    assert_eq!(json["topology"]["file"]["server"], "device-plugin-example");
}

#[test]
fn an_unreadable_topology_file_is_reported_not_fatal() {
    let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/absent.json");
    let report = HostReport::new(
        "0.1.0",
        Fact::Known("6.0.0-example".to_string()),
        &missing,
        TopoFile::read(&missing),
        deployment_env([]),
        Vec::new(),
    );
    assert!(report.topology.file.known().is_none());
    let table = report.table(Paint::Plain);
    assert!(table.contains("topology unread ("), "{table}");
    assert_eq!(report.largest_world_on_one_root, None);
}

/// A root's world is always one a build can name: the largest of `scratchy_tp_world::WORLDS`
/// its usable cards hold — never a raw card count no build serves.
#[test]
fn the_largest_world_is_a_world_a_build_names() {
    let worlds: Vec<Option<u32>> = (0..=9).map(largest_world).collect();
    assert_eq!(
        worlds,
        [
            None,
            Some(1),
            Some(2),
            Some(2),
            Some(4),
            Some(4),
            Some(4),
            Some(4),
            Some(8),
            Some(8)
        ]
    );
}
