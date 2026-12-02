// SPDX-License-Identifier: Apache-2.0
//! THE GATHERED MoE KERNEL'S CONTRACT — `kernels/moe.py`'s `moe_gathered`, stated once.
//!
//! The kernel takes its geometry as constexprs and its index arithmetic as constant tables (the
//! card has no iota): the splice binds every MoE node of a graph to it at one [`MoeGathered`], the
//! bake stages the tables [`MoeGathered::tables`] builds, and the kernel's scratch is
//! [`MoeGathered::scratch`]. Every consumer reads the geometry off this type, so no two of them
//! can derive a different chunk count or table.

use std::num::NonZeroU32;

/// Elements in one stick — the width every table row and scratch row is padded to.
pub const STICK: u32 = 64;

/// The card's core count — the most cores a gathered entry list spreads over.
pub const CORES: u32 = 32;

/// The tokens the gathered form binds in one launch: its walk routes one token, gathers that
/// token's entries and stores its output row — the reference's `_gathered` at one token.
pub const GATHERED_TOKENS: NonZeroU32 = NonZeroU32::MIN;

/// ⭐ THE CHUNK LAW — spyre-inference's `_derive_moe_chunks`: the fewest stick-legal chunks of the
/// hidden axis whose `top_k · chunks` entries spread over the most cores. A core holds
/// `top_k · hidden · inter / cores_used` weight elements whatever the chunk count, so the split
/// that fills the most cores also has the smallest per-core working set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoeChunks(NonZeroU32);

impl MoeChunks {
    /// The law at `hidden_sticks` whole sticks of hidden, `top_k` experts a token.
    pub fn of(hidden_sticks: NonZeroU32, top_k: NonZeroU32) -> Self {
        let (sticks, k) = (hidden_sticks.get(), top_k.get());
        // The most cores `entries` split over evenly: its largest divisor within the card.
        let cores_of = |entries: u32| {
            (1..=entries.min(CORES))
                .filter(|split| entries.is_multiple_of(*split))
                .fold(1, u32::max)
        };
        let (_, chunks) = (1..=sticks)
            .filter(|c| sticks.is_multiple_of(*c))
            .filter_map(NonZeroU32::new)
            .fold((0, NonZeroU32::MIN), |(best, at), c| {
                let used = cores_of(k * c.get());
                if used > best { (used, c) } else { (best, at) }
            });
        MoeChunks(chunks)
    }

    /// The chunk count.
    pub fn get(self) -> u32 {
        self.0.get()
    }
}

/// `moe_gathered`'s geometry at one graph: the node's rows, the bank's widths and routing, the
/// chunk law's count, and the router's temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeGathered {
    /// Token rows of the node (`TOKENS`).
    pub tokens: NonZeroU32,
    /// Whole sticks of the hidden axis (`H / 64`).
    pub hidden_sticks: NonZeroU32,
    /// Expert intermediate width (`I`).
    pub inter: NonZeroU32,
    /// Experts (`E`).
    pub experts: NonZeroU32,
    /// Experts a token routes to (`TOP_K`).
    pub top_k: NonZeroU32,
    /// The router's temperature on its logits (`LOGIT_SCALE`).
    pub logit_scale: f32,
}

/// One constant table's contents: `[rows, cols]` elements, row-major.
#[derive(Clone, Debug, PartialEq)]
pub enum MoeTableValues {
    /// Float16 values (each exact in fp16: small integers and one-hot entries).
    F16(Vec<f32>),
    /// Int32 row indices, read as a gather's index.
    I32(Vec<i32>),
}

/// One constant table: its name (the kernel's parameter), contents and `[rows, cols]`.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeTable {
    pub name: &'static str,
    pub values: MoeTableValues,
    pub shape: [usize; 2],
}

/// One scratch buffer the kernel round-trips through memory: its name, whether it holds int32,
/// and `[rows, cols]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeScratch {
    pub name: &'static str,
    pub int32: bool,
    pub shape: [usize; 2],
}

/// Which of the nine tables ([`MoeGathered::tables`]), in the kernel's parameter order — a name,
/// so reading a table by it cannot miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeTableIx {
    Lanes,
    Slots,
    SpreadCr,
    EntryOffCr,
    SpreadRc,
    EntryOffRc,
    SlotEye,
    SlotRows,
    ChunkRows,
}

impl MoeTableIx {
    /// The nine, in the kernel's parameter order.
    pub const ALL: [MoeTableIx; 9] = [
        MoeTableIx::Lanes,
        MoeTableIx::Slots,
        MoeTableIx::SpreadCr,
        MoeTableIx::EntryOffCr,
        MoeTableIx::SpreadRc,
        MoeTableIx::EntryOffRc,
        MoeTableIx::SlotEye,
        MoeTableIx::SlotRows,
        MoeTableIx::ChunkRows,
    ];

    /// The table it names among `tables`.
    pub fn of(self, tables: &[MoeTable; 9]) -> &MoeTable {
        &tables[self as usize]
    }
}

/// Round `n` up to whole sticks.
fn whole_sticks(n: u32) -> u32 {
    n.div_ceil(STICK) * STICK
}

impl MoeGathered {
    /// The geometry at literal counts — for a baked constant, where a zero count is a build
    /// error at the constant that names it.
    pub const fn of_literals(
        tokens: u32,
        hidden_sticks: u32,
        inter: u32,
        experts: u32,
        top_k: u32,
        logit_scale: f32,
    ) -> Self {
        const fn nz(n: u32) -> NonZeroU32 {
            match NonZeroU32::new(n) {
                Some(n) => n,
                None => panic!("a MoE geometry's counts are non-zero"),
            }
        }
        MoeGathered {
            tokens: nz(tokens),
            hidden_sticks: nz(hidden_sticks),
            inter: nz(inter),
            experts: nz(experts),
            top_k: nz(top_k),
            logit_scale,
        }
    }

    /// The chunk law's count.
    pub fn chunks(&self) -> MoeChunks {
        MoeChunks::of(self.hidden_sticks, self.top_k)
    }

    /// `H`.
    pub fn hidden(&self) -> u32 {
        self.hidden_sticks.get() * STICK
    }

    /// `SLOTS`: the top-k in whole sticks.
    pub fn slots(&self) -> u32 {
        whole_sticks(self.top_k.get())
    }

    /// `ENT`: the `top_k · chunks` entries in whole sticks.
    pub fn ent(&self) -> u32 {
        whole_sticks(self.top_k.get() * self.chunks().get())
    }

    /// The kernel's constexprs, by name, in its signature's order.
    pub fn constexprs(&self) -> [(&'static str, ConstexprValue); 9] {
        use ConstexprValue::{Float, Int};
        [
            ("TOKENS", Int(self.tokens.get())),
            ("H", Int(self.hidden())),
            ("I", Int(self.inter.get())),
            ("E", Int(self.experts.get())),
            ("TOP_K", Int(self.top_k.get())),
            ("CHUNKS", Int(self.chunks().get())),
            ("SLOTS", Int(self.slots())),
            ("ENT", Int(self.ent())),
            ("LOGIT_SCALE", Float(self.logit_scale)),
        ]
    }

    /// The nine constant tables, in the kernel's parameter order (the module doc of
    /// `kernels/moe.py`): the one-based expert lanes, the slot offsets, the two entry orders'
    /// spread and offset tables (entry `r` of the (chunk, row) order is slot `r % TOP_K`'s chunk
    /// `r / TOP_K`; of the (row, chunk) order slot `r / CHUNKS`'s chunk `r % CHUNKS`), the
    /// entries' slot one-hot, and the two gather indices (each (row, chunk) entry's slot; each
    /// (chunk, row) entry's row of `x`'s chunks).
    pub fn tables(&self) -> [MoeTable; 9] {
        let (e, k, c) = (
            self.experts.get() as usize,
            self.top_k.get() as usize,
            self.chunks().get() as usize,
        );
        let (slots, ent, t) = (
            self.slots() as usize,
            self.ent() as usize,
            self.tokens.get() as usize,
        );
        let rc = k * c;
        // A `[rows, ENT]` table: `value(r)` at `[row(r), r]` for every entry `r`, else 0.
        let table = |name, rows: usize, at: &dyn Fn(usize) -> (usize, f32)| {
            let mut v = vec![0.0; rows * ent];
            for r in 0..rc {
                let (row, x) = at(r);
                v[row * ent + r] = x;
            }
            MoeTable {
                name,
                values: MoeTableValues::F16(v),
                shape: [rows, ent],
            }
        };
        let mut eye = vec![0.0; rc * slots];
        for r in 0..rc {
            eye[r * slots + r / c] = 1.0;
        }
        let cf = c as f32;
        [
            MoeTable {
                name: "lanes",
                values: MoeTableValues::F16((1..=e).map(|i| i as f32).collect()),
                shape: [1, e],
            },
            MoeTable {
                name: "slots",
                values: MoeTableValues::F16((0..slots).map(|j| j as f32).collect()),
                shape: [1, slots],
            },
            table("spread_cr", slots, &|r| (r % k, cf)),
            table("entry_off_cr", 1, &|r| (0, (r / k) as f32)),
            table("spread_rc", slots, &|r| (r / c, cf)),
            table("entry_off_rc", 1, &|r| (0, (r % c) as f32)),
            MoeTable {
                name: "slot_eye",
                values: MoeTableValues::F16(eye),
                shape: [rc, slots],
            },
            MoeTable {
                name: "slot_rows",
                values: MoeTableValues::I32((0..rc).map(|r| (r / c) as i32).collect()),
                shape: [1, rc],
            },
            MoeTable {
                name: "chunk_rows",
                values: MoeTableValues::I32(
                    (0..t * rc)
                        .map(|i| ((i / rc) * c + (i % rc) / k) as i32)
                        .collect(),
                ),
                shape: [1, t * rc],
            },
        ]
    }

    /// The five scratch buffers, in the kernel's parameter order after the tables: the routed
    /// ids and weights, both entry orders' int32 indices, the activations, and `x`'s rows cut
    /// into chunks.
    pub fn scratch(&self) -> [MoeScratch; 5] {
        let (t, slots, ent) = (
            self.tokens.get() as usize,
            self.slots() as usize,
            self.ent() as usize,
        );
        let c = self.chunks().get() as usize;
        let s = self.hidden() as usize / c;
        [
            MoeScratch {
                name: "ids",
                int32: false,
                shape: [t, slots],
            },
            MoeScratch {
                name: "wts",
                int32: false,
                shape: [t, slots],
            },
            MoeScratch {
                name: "entries",
                int32: true,
                shape: [t, 2 * ent],
            },
            MoeScratch {
                name: "acts",
                int32: false,
                shape: [self.top_k.get() as usize, self.inter.get() as usize],
            },
            MoeScratch {
                name: "xc",
                int32: false,
                shape: [t * c, s],
            },
        ]
    }
}

/// Which of a bank's two pool orders a projection's experts take: the kernel reads one expert
/// chunk an entry, `gate`/`up` as `[S, I]` (chunk `c` of the hidden axis the projection
/// contracts), `down` as `[I, S]` (chunk `c` of the hidden axis it writes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoePoolOrder {
    /// The tape's per-expert `[I, H]` (`gate`, `up`): entry `e·C + c` is `W_e[:, c·S..(c+1)·S]ᵀ`.
    ContractsHidden,
    /// The tape's per-expert `[H, I]` (`down`): entry `e·C + c` is `W_e[c·S..(c+1)·S, :]ᵀ`.
    WritesHidden,
}

/// One expert bank's pool: the geometry it is read at and its order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoePool {
    pub geometry: MoeGathered,
    pub order: MoePoolOrder,
}

impl MoePool {
    /// The pool the kernel reads, from the bank's tape-order elements (`E` experts, each its
    /// projection's `[out, in]`, row-major): every expert's chunks of the hidden axis, each
    /// transposed, in entry order. A bank of another element count is no bank of this geometry.
    pub fn relayout<T: Copy>(&self, tape: &[T]) -> Result<Vec<T>, String> {
        let g = &self.geometry;
        let (e, c) = (g.experts.get() as usize, g.chunks().get() as usize);
        let (h, i) = (g.hidden() as usize, g.inter.get() as usize);
        let s = h / c;
        if tape.len() != e * h * i {
            return Err(format!(
                "a {e}-expert bank of {i}·{h} elements an expert is {} elements, not {}",
                e * h * i,
                tape.len()
            ));
        }
        let mut pool = Vec::with_capacity(tape.len());
        for x in 0..e {
            let w = &tape[x * h * i..(x + 1) * h * i];
            for k in 0..c {
                match self.order {
                    // W_e is [I, H]; entry row r of [S, I] is W_e[:, k·S + r].
                    MoePoolOrder::ContractsHidden => {
                        for r in 0..s {
                            pool.extend((0..i).map(|col| w[col * h + k * s + r]));
                        }
                    }
                    // W_e is [H, I]; entry row r of [I, S] is W_e[k·S.., r].
                    MoePoolOrder::WritesHidden => {
                        for r in 0..i {
                            pool.extend((0..s).map(|col| w[(k * s + col) * i + r]));
                        }
                    }
                }
            }
        }
        Ok(pool)
    }
}

/// A constexpr's value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstexprValue {
    Int(u32),
    Float(f32),
}

use scratchy_subtile::subtile_ir::{
    ExpertBody, GatedAct, MoeOperand, MoeRoute, RopeForm, SubOp, SubtileIR, SubtileNode,
    TensorId, TensorRegion, TensorShape, append_sources,
};

/// Where a minted MoE node's tables begin among its inputs: past the tape's operands.
pub const TABLES_AT: usize = MoeOperand::COUNT;
/// Where its scratch begins: past the nine tables.
pub const SCRATCH_AT: usize = TABLES_AT + 9;
/// How many inputs a minted MoE node reads.
pub const MINTED_INPUTS: usize = SCRATCH_AT + 5;

impl MoeGathered {
    /// The geometry `node` (a [`SubOp::Moe`]) binds the kernel at: its rows, its input's
    /// hidden sticks, its bank's widths, its route's temperature. A node this kernel does not
    /// compute — a bank whose experts are not a gelu-gated pair, a hidden axis of partial
    /// sticks — is refused by name.
    pub fn of_node<F: RopeForm>(node: &SubtileNode<F>, graph: &SubtileIR<F>) -> Result<Self, String> {
        let SubOp::Moe { experts, route } = &node.op else {
            return Err(format!("t{}: not a MoE node", node.output.tensor.index()));
        };
        let bank = &experts.bank;
        if bank.body != ExpertBody::Gated(GatedAct::Gelu) {
            return Err(format!(
                "t{}: kernels/moe.py computes gelu-gated experts; this bank's body is {:?}",
                node.output.tensor.index(),
                bank.body
            ));
        }
        let MoeRoute::SoftmaxOfTopK { logit_scale, .. } = *route;
        let x = node.inputs[MoeOperand::X];
        let hidden = graph.tensors[x.tensor.index()].cols.len();
        let nz = |n: u32, what: &str| {
            NonZeroU32::new(n).ok_or_else(|| {
                format!("t{}: the MoE node's {what} is zero", node.output.tensor.index())
            })
        };
        if !hidden.is_multiple_of(STICK) {
            return Err(format!(
                "t{}: the MoE node's hidden width {hidden} is not whole {STICK}-element sticks",
                node.output.tensor.index()
            ));
        }
        Ok(MoeGathered {
            tokens: nz(node.output.region.rows.len(), "row count")?,
            hidden_sticks: nz(hidden / STICK, "hidden width")?,
            inter: nz(bank.inter.len(), "expert width")?,
            experts: bank.experts.nonzero(),
            top_k: bank.k.nonzero(),
            logit_scale,
        })
    }

    /// The tables' and scratch buffers' shapes, in the kernel's order.
    fn source_shapes(&self) -> Vec<TensorShape> {
        let shape = |[r, c]: [usize; 2]| TensorShape::lit(r as u32, c as u32);
        (self.tables().iter().map(|t| shape(t.shape)))
            .chain(self.scratch().iter().map(|s| shape(s.shape)))
            .collect()
    }
}

/// ⭐ THE MoE MINT — every [`SubOp::Moe`] node of `graph` reads, past the tape's operands, its
/// geometry's nine constant tables and five scratch buffers ([`TABLES_AT`], [`SCRATCH_AT`]),
/// appended once per geometry as graph sources: every MoE layer of one geometry shares one set
/// (a layer's launch writes the scratch before it reads it, and the tables never change). A graph
/// with no MoE node is unchanged.
pub fn mint_moe<F: RopeForm>(graph: &mut SubtileIR<F>) -> Result<(), String> {
    let nodes: Vec<(usize, MoeGathered)> = (graph.nodes.iter().enumerate())
        .filter(|(_, n)| matches!(n.op, SubOp::Moe { .. }))
        .map(|(i, n)| MoeGathered::of_node(n, graph).map(|g| (i, g)))
        .collect::<Result<_, _>>()?;
    // Each geometry's sources, appended at its first node; every node's range, in node order.
    let mut sets: Vec<(MoeGathered, std::ops::Range<u32>)> = Vec::new();
    let mut ranges: Vec<(usize, std::ops::Range<u32>)> = Vec::with_capacity(nodes.len());
    for (i, g) in nodes {
        let range = match sets.iter().find(|(h, _)| *h == g) {
            Some((_, r)) => r.clone(),
            None => {
                let r = append_sources(graph, g.source_shapes());
                sets.push((g, r.clone()));
                r
            }
        };
        ranges.push((i, range));
    }
    for (i, range) in ranges {
        let minted: Vec<TensorRegion> = range
            .map(|t| TensorRegion {
                tensor: TensorId::from_index(t as usize),
                region: graph.tensors[t as usize].whole(),
            })
            .collect();
        graph.nodes[i].inputs.extend(minted);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(n: u32) -> NonZeroU32 {
        NonZeroU32::new(n).expect("non-zero")
    }

    /// The reference's law at gemma-4 26B-A4B (hidden 2816 = 44 sticks, top-8): four chunks, 32
    /// entries over the 32 cores; and at the numeric tests' geometry (128 = 2 sticks, top-8):
    /// two chunks, 16 entries over 16 cores.
    #[test]
    fn the_chunk_law_is_the_references() {
        assert_eq!(MoeChunks::of(nz(44), nz(8)).get(), 4);
        assert_eq!(MoeChunks::of(nz(2), nz(8)).get(), 2);
    }

    /// The (chunk, row) entries of a token routed to experts `ids` are `ids[r % K] · C + r / K`:
    /// what the kernel's `ids · spread_cr + entry_off_cr` computes.
    #[test]
    fn the_spread_tables_compute_the_references_slice_indices() {
        let g = MoeGathered {
            tokens: nz(1),
            hidden_sticks: nz(44),
            inter: nz(704),
            experts: nz(128),
            top_k: nz(8),
            logit_scale: 2816f32.powf(-0.5),
        };
        let [_, _, spread, off, spread_rc, off_rc, ..] = g.tables();
        let (k, c, ent, slots) = (8usize, 4usize, g.ent() as usize, g.slots() as usize);
        let ids = [28usize, 55, 80, 1, 88, 113, 20, 122];
        let f16 = |t: &MoeTable| match &t.values {
            MoeTableValues::F16(v) => v.clone(),
            MoeTableValues::I32(_) => panic!("an f16 table"),
        };
        let entries = |spread: &MoeTable, off: &MoeTable| -> Vec<usize> {
            let (s, o) = (f16(spread), f16(off));
            (0..k * c)
                .map(|r| {
                    let dot: f32 = (0..slots.min(k))
                        .map(|j| ids[j] as f32 * s[j * ent + r])
                        .sum();
                    (dot + o[r]) as usize
                })
                .collect()
        };
        let cr: Vec<usize> = (0..k * c).map(|r| ids[r % k] * c + r / k).collect();
        let rc: Vec<usize> = (0..k * c).map(|r| ids[r / c] * c + r % c).collect();
        assert_eq!(entries(&spread, &off), cr);
        assert_eq!(entries(&spread_rc, &off_rc), rc);
    }
}
