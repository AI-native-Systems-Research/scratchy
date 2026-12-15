// SPDX-License-Identifier: Apache-2.0
//! The per-variant bucket view `scr model info` prints: each compiled variant's workload buckets,
//! by the bounds the macro emitted them under.

/// One workload bucket of a compiled variant: the `num_tokens` and `seqlen_k` ranges it serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketDump {
    pub m_min: u64,
    pub m_max_excl: u64,
    pub sk_min: u64,
    pub sk_max_excl: u64,
}

/// One compiled variant's buckets.
#[derive(Clone, Debug)]
pub struct VariantDump {
    pub variant_stem: &'static str,
    /// Tensor-parallel world size this variant was compiled for (always
    /// 1 today). `scr model info` displays this on each row and includes
    /// it in its substring filter as `tp=N`.
    pub tp_world_size: u8,
    pub buckets: Vec<BucketDump>,
}

/// Per-arch entry in the bucket-dump registry. The `dump_all` fn walks every variant in this
/// arch's compiled set. One [`BackboneDumpRegistration`] per `#[forward]` — inventory-collected,
/// as `ArchRegistration` is.
pub struct BackboneDumpRegistration {
    pub arch_name: &'static str,
    pub dump_all: fn() -> Vec<VariantDump>,
}

inventory::collect!(BackboneDumpRegistration);
