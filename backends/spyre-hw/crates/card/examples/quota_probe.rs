// SPDX-License-Identifier: Apache-2.0

//! The VF's quota door, measured. The firmware answers an Allocate the driver cannot
//! satisfy with a Retry status past the vendor's own retry budget
//! (`FLEX_VF_ALLOC_MAX_RETRIES` = 1), and that answer names no facts — the chat leg's
//! load refusal had to add them at the call site ("KV bank 10 ... 258626592 flits
//! granted before it"). This probe is the instrument that states the firmware's law
//! itself: it asks for a caller-named list of region sizes IN ONE PROCESS (regions
//! stay alive until exit, so the grants accumulate), prints each grant and the first
//! refusal with the running totals, and reads QueryInfo before and after so the
//! door's own numbers (free, contiguous, `vf_allocated_mem`) are in the same record.
//!
//! ```bash
//! # count-vs-bytes discriminator: three 11-GiB regions cross 32 GiB in only three
//! # asks (a byte quota refuses the third; a region-count cap does not):
//! cargo run --release --example quota_probe --features snt1p0 -- 11264 11264 11264
//! # the count arm: twenty minimal regions:
//! cargo run --release --example quota_probe --features snt1p0 -- 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
//! ```
//!
//! A probe, not a mechanism: nothing in the tree reads these numbers to make a
//! decision — the load path's quota door stays the firmware's own refusal (S5).
//! What it measured (2026-12-03, the pod's VF): the door's law is the activation
//! protocol's own — an allocation index must be [1..16]
//! (`xlat_activate_message_sbf.hpp`), sixteen live allocations per VF, bytes
//! plentiful (three 11-GiB grants succeeded; ~112 GiB free throughout).

use anyhow::{Context, Result};

use flex_rs::scheduler::vf::WindowLen;
use scratchy_target_spyre_card::vf::{VfOpened, open_world_vfs};

/// One MiB in flits — the flit is 128 B (2^27 flits = the 16-GiB window law).
const FLITS_PER_MIB: u64 = 8 * 1024;

fn main() -> Result<()> {
    let sizes_mib: Vec<u64> = std::env::args()
        .skip(1)
        .map(|a| {
            a.parse::<u64>()
                .with_context(|| format!("sizes are MiB integers; cannot parse {a:?}"))
        })
        .collect::<Result<_>>()?;
    anyhow::ensure!(!sizes_mib.is_empty(), "name at least one size in MiB");

    let VfOpened { cards, .. } =
        open_world_vfs::<1>().map_err(|e| anyhow::anyhow!("VF bring-up: {e:#}"))?;
    let mut card = *cards.into_first();

    let before = card.query_info().context("QueryInfo before the asks")?;
    println!(
        "QueryInfo before: free {} B, contiguous free {} B, vf_allocated {} B, lowest-ever {} B",
        before.lpddr_size, before.lpddr_cont_size, before.vf_allocated_mem, before.min_free_mem
    );

    // The grants must outlive the loop — the regions' debt is what the probe
    // accumulates, and only the card's own drop (the goodbye exchange that
    // resets the context) returns them.
    let mut held: Vec<flex_rs::scheduler::vf::AllocGrant> = Vec::new();
    let mut granted_flits = 0u64;
    for (i, &mib) in sizes_mib.iter().enumerate() {
        let flits = mib * FLITS_PER_MIB;
        let len = WindowLen::from_flits(flits).with_context(|| {
            format!("ask {} ({} MiB) past the 2^27-flit window law", i + 1, mib)
        })?;
        match card.allocate_region(len) {
            Ok(granted) => {
                granted_flits += granted.region.length().flits();
                println!(
                    "GRANT ask {} of {}: index {} len {} flits ({} MiB asked) — cumulative {} flits ({} MiB)",
                    i + 1,
                    sizes_mib.len(),
                    granted.region.index().get(),
                    granted.region.length().flits(),
                    mib,
                    granted_flits,
                    granted_flits / FLITS_PER_MIB
                );
                held.push(granted.grant);
            }
            Err(e) => {
                println!(
                    "REFUSE ask {} of {}: {} MiB ({} flits) — cumulative granted {} flits ({} MiB) across {} region(s)",
                    i + 1,
                    sizes_mib.len(),
                    mib,
                    flits,
                    granted_flits,
                    granted_flits / FLITS_PER_MIB,
                    held.len()
                );
                println!("quota_probe: the door's answer: {e:#}");
                break;
            }
        }
    }

    let after = card.query_info().context("QueryInfo after the asks")?;
    println!(
        "QueryInfo after: free {} B, contiguous free {} B, vf_allocated {} B",
        after.lpddr_size, after.lpddr_cont_size, after.vf_allocated_mem
    );
    println!(
        "quota_probe: DONE ({} region(s) held until exit)",
        held.len()
    );
    Ok(())
}
