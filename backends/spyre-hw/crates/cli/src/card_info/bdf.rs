// SPDX-License-Identifier: Apache-2.0

//! A PCI address, as sysfs and the topology file name a card.

use std::fmt;
use std::str::FromStr;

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
}
