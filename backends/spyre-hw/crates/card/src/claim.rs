// SPDX-License-Identifier: Apache-2.0

//! The world's card claim — the law that picks which cards a tensor-parallel world runs on.
//!
//! ⭐ THE LAW, STATED ONCE ([`WorldCards::claim`](crate::runtime::WorldCards::claim)): the world
//! is the `RANKS`-card subset of senlib's enumeration with the FEWEST SWITCH CROSSINGS — every
//! card claimable at rest (it decodes its memory and no process holds it; [`AtRest`](scratchy_target_spyre_host::pci::AtRest)), each
//! pair's crossings read from the device plugin's topology file ([`TopoFile::tier`](scratchy_target_spyre_host::topo::TopoFile::tier)) — a
//! pair the file does not price, and every pair when the deployment has no file, is priced
//! [`UNPRICED_PAIR_TIER`] (far) — ties to the lexicographically least senlib indices, so a world
//! that prices no pair claims the first claimable cards, exactly as a health-blind claim would.
//! A world of one has no pair to price and reads no price at all. A card the claim refuses is
//! named, with its reason; a host that cannot field the world refuses by name rather than dying
//! at a rank's open. A file that exists but cannot be parsed refuses — the plugin's own output,
//! unreadable, is never guessed past.
//!
//! The search itself is stated here, once, over positions and pair costs
//! ([`fewest_crossings`]) — never re-derived at a caller.

use std::fmt;

use scratchy_target_spyre_host::pci::AtRest;

/// The price of a pair the topology file does not price: the file's farthest tier. A pair the
/// file says nothing about — and every pair when there is no file — is priced FAR, never near:
/// an unpriced subset cannot win against a priced-nearer one, and a file that prices every
/// pair (the plugin's own) never reads this.
pub const UNPRICED_PAIR_TIER: u64 = 2;

/// Why one enumerated card is not a candidate for a world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Excluded {
    /// Its at-rest state refuses it — it does not decode, or a process holds it, or its facts
    /// are unreadable.
    AtRest(AtRest),
}

impl fmt::Display for Excluded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Excluded::AtRest(state) => f.write_str(&state.refusal()),
        }
    }
}

/// Why a world's cards could not be claimed from the host's table — a fact of this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClaimRefusal {
    /// The world needs more claimable cards than the host fields. Every refused card is named
    /// with its reason.
    NotEnoughClaimableCards {
        needed: u32,
        claimable: usize,
        enumerated: usize,
        excluded: Vec<(String, Excluded)>,
    },
    /// A topology file exists at the deployed path but cannot be read or parsed. The claim
    /// prices pairs from the file, and an absent file is "no pair is priced" — but the
    /// plugin's own output, unreadable, is a host-configuration defect, never guessed past.
    TopologyUnavailable {
        why: scratchy_target_spyre_host::topo::TopoError,
    },
    /// senlib names one PCIe address for two claimable cards.
    RepeatedCard { pci: String },
}

impl fmt::Display for ClaimRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClaimRefusal::NotEnoughClaimableCards {
                needed,
                claimable,
                enumerated,
                excluded,
            } => {
                write!(
                    f,
                    "this build's world needs {needed} Spyre card(s); {claimable} of {enumerated} \
                     enumerated claimable — refused: "
                )?;
                let refused = excluded
                    .iter()
                    .map(|(pci, why)| format!("{pci}: {why}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                f.write_str(&refused)
            }
            ClaimRefusal::TopologyUnavailable { why } => {
                write!(f, "the device plugin's topology file cannot be read: {why}")
            }
            ClaimRefusal::RepeatedCard { pci } => write!(
                f,
                "senlib names card {pci} twice — a world's ranks need distinct cards"
            ),
        }
    }
}

impl std::error::Error for ClaimRefusal {}

/// The law's search: among `n` candidates (positions `0..n`, senlib's order), the `k`-subset
/// with the least total pair cost — `pair_cost` prices one unordered pair — ties to the
/// lexicographically least positions. `k` of nothing but `n` candidates is the caller's to
/// refuse; this answers only `k <= n`.
///
/// Exact: a depth-first walk over positions in ascending order, partial cost accumulated
/// against the already-chosen, pruned the moment the partial cost reaches the best complete
/// cost — costs only grow, and the walk visits subsets in lexicographic order, so the first
/// subset to reach a cost is the lexicographically least that reaches it.
pub fn fewest_crossings(n: usize, k: usize, pair_cost: impl Fn(usize, usize) -> u64) -> Vec<usize> {
    debug_assert!(
        k <= n,
        "the caller refuses a world bigger than its candidates"
    );
    let mut best_cost = u64::MAX;
    let mut best: Vec<usize> = Vec::new();
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    let mut cost = 0u64;

    fn walk(
        n: usize,
        k: usize,
        pair_cost: &impl Fn(usize, usize) -> u64,
        chosen: &mut Vec<usize>,
        cost: &mut u64,
        best_cost: &mut u64,
        best: &mut Vec<usize>,
    ) {
        if chosen.len() == k {
            if *cost < *best_cost {
                *best_cost = *cost;
                *best = chosen.clone();
            }
            return;
        }
        // The least position this subset could still take: past the last chosen, and near
        // enough that the remaining choices fit.
        let from = chosen.last().map_or(0, |&p| p + 1);
        let remaining = k - chosen.len();
        for p in from..=n - remaining {
            let added: u64 = chosen.iter().map(|&c| pair_cost(c, p)).sum();
            if *cost + added >= *best_cost {
                // Costs only grow: this branch cannot beat the best, and a tie later in the
                // walk never replaces the lexicographically-least first.
                continue;
            }
            chosen.push(p);
            *cost += added;
            walk(n, k, pair_cost, chosen, cost, best_cost, best);
            chosen.pop();
            *cost -= added;
        }
    }

    if k == 0 {
        return Vec::new();
    }
    walk(
        n,
        k,
        &pair_cost,
        &mut chosen,
        &mut cost,
        &mut best_cost,
        &mut best,
    );
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pair cost from a matrix — the tests' stand-in for the topology's tiers.
    fn from_matrix(m: &[Vec<u64>]) -> impl Fn(usize, usize) -> u64 + '_ {
        move |a, b| m[a][b]
    }

    /// The least-cost subset wins, wherever it sits in the enumeration.
    #[test]
    fn the_least_cost_subset_wins() {
        // Positions 0-1-2 cost 3 crossings pairwise; 3-4-5 are mutual tier 0.
        let m = vec![
            vec![0, 1, 1, 2, 2, 2],
            vec![1, 0, 1, 2, 2, 2],
            vec![1, 1, 0, 2, 2, 2],
            vec![2, 2, 2, 0, 0, 0],
            vec![2, 2, 2, 0, 0, 0],
            vec![2, 2, 2, 0, 0, 0],
        ];
        assert_eq!(fewest_crossings(6, 3, from_matrix(&m)), vec![3, 4, 5]);
    }

    /// Equal cost goes to the lexicographically least positions — the first-found, never a
    /// later tie.
    #[test]
    fn ties_go_to_the_least_positions() {
        // Two disjoint tier-0 triples: 0-1-2 and 3-4-5.
        let m = vec![
            vec![0, 0, 0, 2, 2, 2],
            vec![0, 0, 0, 2, 2, 2],
            vec![0, 0, 0, 2, 2, 2],
            vec![2, 2, 2, 0, 0, 0],
            vec![2, 2, 2, 0, 0, 0],
            vec![2, 2, 2, 0, 0, 0],
        ];
        assert_eq!(fewest_crossings(6, 3, from_matrix(&m)), vec![0, 1, 2]);
    }

    /// One card of one: the least position, cost-free by vacuity.
    #[test]
    fn a_world_of_one_takes_the_least_position() {
        let m = vec![vec![0, 9], vec![9, 0]];
        assert_eq!(fewest_crossings(2, 1, from_matrix(&m)), vec![0]);
    }

    /// The pruned walk is the brute force: over deterministic pseudo-random cost matrices, the
    /// subset it returns is the subset exhaustive enumeration ranks first — least cost, then
    /// least positions. This is the search's own law test, independent of topology.
    #[test]
    fn the_pruned_walk_is_the_brute_force() {
        // A 16-bit LCG: deterministic, no dependency.
        let mut seed = 0x1234_5678u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % 3
        };
        for n in 2..=9usize {
            let m: Vec<Vec<u64>> = (0..n)
                .map(|a| (0..n).map(|b| if a == b { 0 } else { next() }).collect())
                .collect();
            for k in 1..=n {
                let got = fewest_crossings(n, k, from_matrix(&m));
                // Brute force: every k-subset, ranked by (cost, positions), first wins.
                fn rec(
                    n: usize,
                    k: usize,
                    start: usize,
                    subset: &mut Vec<usize>,
                    m: &[Vec<u64>],
                    ranked: &mut Vec<(u64, Vec<usize>)>,
                ) {
                    if subset.len() == k {
                        let cost: u64 = subset
                            .iter()
                            .enumerate()
                            .flat_map(|(i, &a)| subset[i + 1..].iter().map(move |&b| m[a][b]))
                            .sum();
                        ranked.push((cost, subset.clone()));
                        return;
                    }
                    for p in start..n {
                        subset.push(p);
                        rec(n, k, p + 1, subset, m, ranked);
                        subset.pop();
                    }
                }
                let mut ranked: Vec<(u64, Vec<usize>)> = Vec::new();
                rec(n, k, 0, &mut Vec::new(), &m, &mut ranked);
                ranked.sort();
                assert_eq!(
                    got, ranked[0].1,
                    "n={n} k={k}: the walk {got:?} is not the brute force {:?}",
                    ranked[0].1
                );
            }
        }
    }

    /// The refusal names every excluded card with its reason.
    #[test]
    fn the_refusal_names_every_excluded_card() {
        let refusal = ClaimRefusal::NotEnoughClaimableCards {
            needed: 8,
            claimable: 6,
            enumerated: 8,
            excluded: vec![
                (
                    "0000:bc:00.0".to_string(),
                    Excluded::AtRest(AtRest::NoDecode {
                        fault: scratchy_target_spyre_host::pci::DecodeFault::Bar0Unassigned,
                    }),
                ),
                (
                    "0000:1c:00.0".to_string(),
                    Excluded::AtRest(AtRest::NoDecode {
                        fault: scratchy_target_spyre_host::pci::DecodeFault::Bar0Unassigned,
                    }),
                ),
            ],
        };
        let text = refusal.to_string();
        assert!(text.contains("needs 8"), "{text}");
        assert!(text.contains("6 of 8"), "{text}");
        assert!(text.contains("0000:bc:00.0: BAR0 unassigned"), "{text}");
        assert!(text.contains("0000:1c:00.0: BAR0 unassigned"), "{text}");
    }
}
