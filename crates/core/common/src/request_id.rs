//! ⭐ ONE REQUEST'S NAME INSIDE THE ENGINE — 128 bits, `Copy`, minted by the engine alone.
//!
//! Every in-flight request is keyed by its [`RequestId`]: the scheduler's tables, a step's
//! `SchedulerOutput`, the workers' per-request state, the routing of a step's outputs back to the
//! request's stream. A key that is `Copy` costs a step nothing to name, store or hash.
//!
//! The engine mints every id ([`RequestId::mint`]); no client names one. A client-chosen id could
//! repeat an id already in flight, and every table keyed by it would then hold one request's
//! record under another's name. A minted id is 128 random bits (a UUID v4's), so it is unique
//! among the requests in flight and unguessable by another client. Its text form — the UUID's
//! hyphenated form — is what the API edge names it by.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The engine's name for one in-flight request. Minted only by [`RequestId::mint`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(u128);

impl RequestId {
    /// A new request's id: a UUID v4's 128 bits.
    pub fn mint() -> Self {
        RequestId(uuid::Uuid::new_v4().as_u128())
    }

    /// The id's 16 bytes, little-endian — what a per-request seed hashes
    /// ([`crate::fnv_seed64`]).
    pub fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// A fixed id, for this crate's tests of a law over ids (a seed's derivation): no other crate
    /// names one.
    #[cfg(test)]
    pub(crate) fn of_bits(bits: u128) -> Self {
        RequestId(bits)
    }

    /// ⛔ A TEST'S REQUEST, BY THE NAME THE TEST WRITES IT UNDER — the same name is the same
    /// request, and two names are two (the name's FNV-1a 128 hash). Only a crate's tests reach it,
    /// through their dev-dependency's `test-support` feature: the engine's ids are minted.
    #[cfg(feature = "test-support")]
    pub fn named(name: &str) -> Self {
        const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        RequestId((name.bytes()).fold(OFFSET, |h, b| (h ^ u128::from(b)).wrapping_mul(PRIME)))
    }
}

/// A test writes its request by name ([`RequestId::named`]).
#[cfg(feature = "test-support")]
impl From<&str> for RequestId {
    fn from(name: &str) -> Self {
        RequestId::named(name)
    }
}

/// A test checks a request by the name it wrote it under ([`RequestId::named`]).
#[cfg(feature = "test-support")]
impl PartialEq<str> for RequestId {
    fn eq(&self, name: &str) -> bool {
        *self == RequestId::named(name)
    }
}

/// [`PartialEq<str>`], for a name as a test writes it.
#[cfg(feature = "test-support")]
impl PartialEq<&str> for RequestId {
    fn eq(&self, name: &&str) -> bool {
        *self == RequestId::named(name)
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&uuid::Uuid::from_u128(self.0).hyphenated(), f)
    }
}

impl fmt::Debug for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minted_id_is_named_by_its_uuid() {
        let id = RequestId::mint();
        let text = id.to_string();
        assert_eq!(uuid::Uuid::parse_str(&text).map(|u| u.as_u128()), Ok(id.0));
        assert_ne!(RequestId::mint(), id);
    }
}
