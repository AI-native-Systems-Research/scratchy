// SPDX-License-Identifier: Apache-2.0

//! The device plugin's topology file (`topo.json`): every Spyre card on the NODE, each with its
//! peer tiers — the cards it reaches at each distance — and, for cards the plugin has probed,
//! their boot version, memory and serial. A pod holds some of the node's cards; this module
//! answers for the cards the caller names and ignores the rest.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::bdf::Bdf;

/// Where the device plugin writes the file, unless `AIU_TOPO_FILE` names another.
pub const DEFAULT_PATH: &str = "/etc/ibm/spyre/topo.json";

/// The file, as the plugin writes it: its header and its devices.
#[derive(Clone, Debug, Deserialize)]
pub struct TopoFile {
    /// The file's schema version — a JSON NUMBER in the plugin's file (`"version": 2.0`), kept
    /// exactly as written.
    pub version: Option<serde_json::Number>,
    /// The plugin instance that wrote it.
    pub server: Option<String>,
    /// When it was written, in the plugin's own text.
    pub timestamp: Option<String>,
    #[serde(default)]
    pub devices: BTreeMap<Bdf, TopoDevice>,
}

/// One device of the file. Every field is the plugin's to omit.
#[derive(Clone, Debug, Deserialize)]
pub struct TopoDevice {
    /// The PCIe link's bandwidth, in the plugin's text (`63.02 GB/s`).
    pub linkspeed: Option<String>,
    pub peers: Option<PeerTiers>,
    pub metadata: Option<Metadata>,
}

/// A device's peers in three tiers, nearest first, each peer with its distance.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct PeerTiers {
    pub peers_0: Option<BTreeMap<Bdf, u32>>,
    pub peers_1: Option<BTreeMap<Bdf, u32>>,
    pub peers_2: Option<BTreeMap<Bdf, u32>>,
}

/// What the plugin read off a card it probed.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Metadata {
    #[serde(rename = "Boot Version")]
    pub boot_version: Option<u32>,
    #[serde(rename = "Memory")]
    pub memory: Option<MemoryMeta>,
    #[serde(rename = "SerialID")]
    pub serial: Option<String>,
    #[serde(rename = "MfgSN")]
    pub mfg_serial: Option<String>,
}

/// The card memory the plugin reports, in its own text.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct MemoryMeta {
    #[serde(rename = "Make")]
    pub make: Option<String>,
    #[serde(rename = "Size")]
    pub size: Option<String>,
    #[serde(rename = "Speed")]
    pub speed: Option<String>,
}

/// One tier of a card's peers among the cards the caller named: the tier's index, and each
/// peer with its distance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PeerTier {
    pub tier: u8,
    pub peers: Vec<(Bdf, u32)>,
}

/// Why the file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopoError(String);

impl std::fmt::Display for TopoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TopoError {}

impl TopoFile {
    /// Parse the file's text.
    ///
    /// # Errors
    /// Text that is not the plugin's JSON, with serde's position.
    pub fn parse(text: &str) -> Result<Self, TopoError> {
        serde_json::from_str(text).map_err(|e| TopoError(format!("does not parse: {e}")))
    }

    /// Read and parse the file at `path`.
    ///
    /// # Errors
    /// The read's error or the parse's, naming the path.
    pub fn read(path: &Path) -> Result<Self, TopoError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| TopoError(format!("{}: {e}", path.display())))?;
        Self::parse(&text).map_err(|e| TopoError(format!("{}: {e}", path.display())))
    }

    /// What the plugin probed off `card`, when it probed it.
    pub fn metadata(&self, card: Bdf) -> Option<&Metadata> {
        self.devices.get(&card)?.metadata.as_ref()
    }

    /// `card`'s link bandwidth, in the plugin's text.
    pub fn linkspeed(&self, card: Bdf) -> Option<&str> {
        self.devices.get(&card)?.linkspeed.as_deref().map(str::trim)
    }

    /// `card`'s peers among `among`, tier by tier, nearest first; a tier with none of them is
    /// left out.
    pub fn peers_among(&self, card: Bdf, among: &[Bdf]) -> Vec<PeerTier> {
        let Some(tiers) = self.devices.get(&card).and_then(|d| d.peers.as_ref()) else {
            return Vec::new();
        };
        [&tiers.peers_0, &tiers.peers_1, &tiers.peers_2]
            .into_iter()
            .zip(0u8..)
            .filter_map(|(tier, index)| {
                let peers: Vec<(Bdf, u32)> = tier
                    .iter()
                    .flatten()
                    .filter(|(peer, _)| among.contains(peer))
                    .map(|(peer, distance)| (*peer, *distance))
                    .collect();
                (!peers.is_empty()).then_some(PeerTier { tier: index, peers })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file in the plugin's shape (three cards, one probed), its values made up.
    const SMALL: &str = r#"{
        "version": 2.0,
        "server": "device-plugin-example",
        "timestamp": "Thu Jan  1 00:00:00 2026",
        "devices": {
            "0000:11:00.0": {
                "linkspeed": " 63.02 GB/s",
                "metadata": {"Boot Version": 1, "Memory": {"Make": "Example", "Size": "1.0 GB"},
                             "SerialID": "EXAMPLE-0", "Other": {}},
                "peers": {"peers_0": {"0000:12:00.0": 4}, "peers_1": null,
                          "peers_2": {"0000:31:00.0": 100, "0000:32:00.0": 100}}
            },
            "0000:12:00.0": {"metadata": null, "peers": {"peers_0": {"0000:11:00.0": 4}}},
            "0000:31:00.0": {}
        },
        "nvme_devices": null
    }"#;

    fn bdf(text: &str) -> Bdf {
        text.parse().unwrap()
    }

    #[test]
    fn parses_the_header_and_the_devices() {
        let topo = TopoFile::parse(SMALL).unwrap();
        assert_eq!(
            topo.version.as_ref().map(|v| v.to_string()).as_deref(),
            Some("2.0")
        );
        assert_eq!(topo.devices.len(), 3);
        let meta = topo.metadata(bdf("0000:11:00.0")).unwrap();
        assert_eq!(meta.boot_version, Some(1));
        assert_eq!(
            meta.memory.as_ref().unwrap().size.as_deref(),
            Some("1.0 GB")
        );
        assert!(topo.metadata(bdf("0000:12:00.0")).is_none());
        assert_eq!(topo.linkspeed(bdf("0000:11:00.0")), Some("63.02 GB/s"));
    }

    #[test]
    fn peers_are_kept_only_among_the_named_cards() {
        let topo = TopoFile::parse(SMALL).unwrap();
        let ours = [
            bdf("0000:11:00.0"),
            bdf("0000:12:00.0"),
            bdf("0000:31:00.0"),
        ];
        let tiers = topo.peers_among(bdf("0000:11:00.0"), &ours);
        assert_eq!(
            tiers,
            vec![
                PeerTier {
                    tier: 0,
                    peers: vec![(bdf("0000:12:00.0"), 4)]
                },
                PeerTier {
                    tier: 2,
                    peers: vec![(bdf("0000:31:00.0"), 100)]
                },
            ]
        );
        assert!(topo.peers_among(bdf("0000:31:00.0"), &ours).is_empty());
        assert!(topo.peers_among(bdf("0000:99:00.0"), &ours).is_empty());
    }

    #[test]
    fn refuses_what_is_not_the_plugins_json() {
        assert!(TopoFile::parse("{").is_err());
        assert!(TopoFile::parse(r#"{"devices": {"not-a-bdf": {}}}"#).is_err());
    }
}
