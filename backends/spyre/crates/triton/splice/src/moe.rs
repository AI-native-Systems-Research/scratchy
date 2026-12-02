// SPDX-License-Identifier: Apache-2.0
//! THE MoE KERNEL'S CONTRACT — `kernels/moe.py`'s two forms, stated once.
//!
//! The kernels take their geometry as constexprs and their index arithmetic as constant tables
//! (the card has no iota): the splice binds every MoE node of a graph to its form at one
//! [`MoeGeometry`] — the gathered form for a node of at most [`GATHERED_TOKENS`] rows, the
//! persistent form past it ([`MoeForm::of`], spyre-inference's own rule) — the bake stages the
//! tables [`MoeGeometry::tables`] builds, and the kernel's scratch is [`MoeGeometry::scratch`].
//! Every consumer reads the geometry off this type, so no two of them can derive a different
//! form, chunk count or table. Both forms read one pool layout ([`MoePool`]): spyre-inference's
//! gathered and persistent forms are views of one set of expert bytes.

use std::num::NonZeroU32;

/// Elements in one stick — the width every table row and scratch row is padded to.
pub const STICK: u32 = 64;

/// Int32 elements in one stick — the alignment of each chunk's block of gather indices.
pub const INT32_STICK: u32 = 32;

/// The card's core count — the most cores a gathered entry list spreads over.
pub const CORES: u32 = 32;

/// The most tokens the gathered form binds in one launch — spyre-inference's
/// `SPYRE_MOE_GATHERED_MAX_TOKENS`: every token's entries are gathered at once, so its tables
/// and its gathers grow with the token count.
pub const GATHERED_TOKENS: NonZeroU32 = NonZeroU32::new(8).expect("8 is non-zero");

/// Which of `kernels/moe.py`'s two forms a node binds — spyre-inference's `apply_monolithic`
/// rule: a few tokens gather their routed experts' entries (`moe_gathered`); more than
/// [`GATHERED_TOKENS`] walk every expert once (`moe_persistent`), so the expert bytes are read
/// once a chunk however many tokens route to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeForm {
    Gathered,
    Persistent,
}

impl MoeForm {
    /// The form of a node of `tokens` rows.
    pub fn of(tokens: NonZeroU32) -> Self {
        if tokens <= GATHERED_TOKENS {
            MoeForm::Gathered
        } else {
            MoeForm::Persistent
        }
    }

    /// The kernel's entry in `kernels/moe.py`.
    pub const fn entry(self) -> &'static str {
        match self {
            MoeForm::Gathered => "moe_gathered",
            MoeForm::Persistent => "moe_persistent",
        }
    }
}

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
pub struct MoeGeometry {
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

/// Which of the gathered form's tables ([`MoeGeometry::gathered_tables`]), in the kernel's
/// parameter order — a name, so reading a table by it cannot miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GatheredTable {
    Lanes,
    Slots,
    SpreadG,
    MaskG,
    OffG,
    SpreadD,
    MaskD,
    OffD,
    EyeW,
    XRows,
    ActRows,
    TokRows,
}

/// How many constant tables the gathered form takes.
pub const GATHERED_TABLES: usize = 12;
/// How many scratch buffers it round-trips through.
pub const GATHERED_SCRATCH: usize = 6;

impl GatheredTable {
    /// The tables, in the kernel's parameter order.
    pub const ALL: [GatheredTable; GATHERED_TABLES] = [
        GatheredTable::Lanes,
        GatheredTable::Slots,
        GatheredTable::SpreadG,
        GatheredTable::MaskG,
        GatheredTable::OffG,
        GatheredTable::SpreadD,
        GatheredTable::MaskD,
        GatheredTable::OffD,
        GatheredTable::EyeW,
        GatheredTable::XRows,
        GatheredTable::ActRows,
        GatheredTable::TokRows,
    ];
}

/// Which of the persistent form's tables ([`MoeGeometry::persistent_tables`]), in the kernel's
/// parameter order: the one-based expert lanes, the expert eye a trip reads its route column
/// against, and the walk's row table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PersistentTable {
    Lanes,
    ExpertEye,
    ExpertRows,
}

/// How many constant tables the persistent form takes (it round-trips nothing through memory).
pub const PERSISTENT_TABLES: usize = 3;

impl PersistentTable {
    /// The tables, in the kernel's parameter order.
    pub const ALL: [PersistentTable; PERSISTENT_TABLES] = [
        PersistentTable::Lanes,
        PersistentTable::ExpertEye,
        PersistentTable::ExpertRows,
    ];
}

/// ONE TABLE OF ONE FORM — the index a staged table carries: its form's own table names, so a
/// table is read off its form's own array by position, never searched for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoeTableIx {
    Gathered(GatheredTable),
    Persistent(PersistentTable),
}

impl MoeTableIx {
    /// The table it names, built at `geometry`.
    pub fn of(self, geometry: &MoeGeometry) -> MoeTable {
        match self {
            MoeTableIx::Gathered(t) => geometry.gathered_tables()[t as usize].clone(),
            MoeTableIx::Persistent(t) => geometry.persistent_tables()[t as usize].clone(),
        }
    }
}

/// The int32 words one stick holds: a walk's row table holds one entry a stick, the page
/// table's own layout, so its entries step one stick row a trip as the eye's rows do.
const ROW_TABLE_WIDTH: usize = INT32_STICK as usize;

/// Round `n` up to whole sticks.
fn whole_sticks(n: u32) -> u32 {
    n.div_ceil(STICK) * STICK
}

impl MoeGeometry {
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
        MoeGeometry {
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

    /// `KT`: one chunk's (token, slot) entries.
    pub fn chunk_entries(&self) -> u32 {
        self.tokens.get() * self.top_k.get()
    }

    /// `KTP`: a chunk's block of the entry rows, its entries in whole int32 sticks.
    pub fn chunk_block(&self) -> u32 {
        self.chunk_entries().div_ceil(INT32_STICK) * INT32_STICK
    }

    /// `ENT`: every chunk's block, in whole f16 sticks.
    pub fn ent(&self) -> u32 {
        whole_sticks(self.chunks().get() * self.chunk_block())
    }

    /// The form this geometry's node binds ([`MoeForm::of`] at its rows).
    pub fn form(&self) -> MoeForm {
        MoeForm::of(self.tokens)
    }

    /// The form's kernel's constexprs, by name, in its signature's order: the shared geometry,
    /// and the gathered form's two entry widths.
    pub fn constexprs(&self) -> Vec<(&'static str, ConstexprValue)> {
        use ConstexprValue::{Float, Int};
        let mut c = vec![
            ("TOKENS", Int(self.tokens.get())),
            ("H", Int(self.hidden())),
            ("I", Int(self.inter.get())),
            ("E", Int(self.experts.get())),
            ("TOP_K", Int(self.top_k.get())),
            ("CHUNKS", Int(self.chunks().get())),
        ];
        if self.form() == MoeForm::Gathered {
            c.extend([("SLOTS", Int(self.slots())), ("ENT", Int(self.ent()))]);
        }
        c.push(("LOGIT_SCALE", Float(self.logit_scale)));
        c
    }

    /// The form's tables' names, in the kernel's parameter order.
    pub fn table_ixs(&self) -> Vec<MoeTableIx> {
        match self.form() {
            MoeForm::Gathered => GatheredTable::ALL.map(MoeTableIx::Gathered).to_vec(),
            MoeForm::Persistent => PersistentTable::ALL.map(MoeTableIx::Persistent).to_vec(),
        }
    }

    /// The form's constant tables, in the kernel's parameter order.
    pub fn tables(&self) -> Vec<MoeTable> {
        match self.form() {
            MoeForm::Gathered => self.gathered_tables().to_vec(),
            MoeForm::Persistent => self.persistent_tables().to_vec(),
        }
    }

    /// The form's scratch buffers, in the kernel's parameter order after the tables.
    pub fn scratch(&self) -> Vec<MoeScratch> {
        match self.form() {
            MoeForm::Gathered => self.gathered_scratch().to_vec(),
            MoeForm::Persistent => Vec::new(),
        }
    }

    /// Where a minted node's scratch begins among its inputs: past the tape's operands and the
    /// form's tables.
    pub fn scratch_at(&self) -> usize {
        TABLES_AT + self.tables().len()
    }

    /// How many inputs a minted node of this geometry reads.
    pub fn minted_inputs(&self) -> usize {
        self.scratch_at() + self.scratch().len()
    }

    /// The persistent form's three constant tables (the module doc of `kernels/moe.py`'s
    /// `moe_persistent`): the one-based expert lanes, the `[E, E]` expert eye, and the walk's
    /// row table — expert `e`'s row `e`, one entry a stick.
    pub fn persistent_tables(&self) -> [MoeTable; PERSISTENT_TABLES] {
        let e = self.experts.get() as usize;
        let mut eye = vec![0.0; e * e];
        let mut rows = vec![0i32; e * ROW_TABLE_WIDTH];
        for x in 0..e {
            eye[x * e + x] = 1.0;
            rows[x * ROW_TABLE_WIDTH] = x as i32;
        }
        [
            self.lanes(),
            MoeTable {
                name: "expert_eye",
                values: MoeTableValues::F16(eye),
                shape: [e, e],
            },
            MoeTable {
                name: "expert_rows",
                values: MoeTableValues::I32(rows),
                shape: [e, ROW_TABLE_WIDTH],
            },
        ]
    }

    /// Both forms' first table: each expert's one-based lane number.
    fn lanes(&self) -> MoeTable {
        let e = self.experts.get() as usize;
        MoeTable {
            name: "lanes",
            values: MoeTableValues::F16((1..=e).map(|i| i as f32).collect()),
            shape: [1, e],
        }
    }

    /// Gate's and up's entry for chunk `c`'s (token `t`, slot `j`): its block, in (token, slot)
    /// order.
    pub fn gate_entry(&self, c: usize, t: usize, j: usize) -> usize {
        c * self.chunk_block() as usize + t * self.top_k.get() as usize + j
    }

    /// Down's entry for chunk `c`'s (slot `j`, token `t`): its block, in (slot, token) order.
    pub fn down_entry(&self, c: usize, j: usize, t: usize) -> usize {
        c * self.chunk_block() as usize + j * self.tokens.get() as usize + t
    }

    /// The twelve constant tables, in the kernel's parameter order (the module doc of
    /// `kernels/moe.py`): the one-based expert lanes, the slot numbers, each entry order's spread,
    /// token mask and chunk offsets, the down entries' slot one-hot, and the three gather indices (a gate entry's row of `x`; a down entry's activation row and token).
    pub fn gathered_tables(&self) -> [MoeTable; GATHERED_TABLES] {
        let (k, c) = (
            self.top_k.get() as usize,
            self.chunks().get() as usize,
        );
        let (slots, ent, t, kt, ktp) = (
            self.slots() as usize,
            self.ent() as usize,
            self.tokens.get() as usize,
            self.chunk_entries() as usize,
            self.chunk_block() as usize,
        );
        // Every (token, slot, chunk), with its entry in `order`.
        let each = |order: &dyn Fn(usize, usize, usize) -> usize| {
            let mut v = Vec::with_capacity(kt * c);
            for tt in 0..t {
                for j in 0..k {
                    for cc in 0..c {
                        v.push((tt, j, cc, order(tt, j, cc)));
                    }
                }
            }
            v
        };
        let gate = each(&|tt, j, cc| self.gate_entry(cc, tt, j));
        let down = each(&|tt, j, cc| self.down_entry(cc, j, tt));
        // A `[rows, ENT]` f16 table: `at(t, j, c)` placed at `(row, entry)`.
        let table = |name, rows: usize, es: &[(usize, usize, usize, usize)],
                     at: &dyn Fn(usize, usize, usize) -> (usize, f32)| {
            let mut v = vec![0.0; rows * ent];
            for &(tt, j, cc, x) in es {
                let (row, val) = at(tt, j, cc);
                v[row * ent + x] = val;
            }
            MoeTable {
                name,
                values: MoeTableValues::F16(v),
                shape: [rows, ent],
            }
        };
        // A `[1, KTP]` int32 index, one chunk's block: `at(t, j)` at each of chunk 0's entries
        // (every chunk's block orders its entries alike).
        let index = |name, es: &[(usize, usize, usize, usize)],
                     at: &dyn Fn(usize, usize) -> usize| {
            let mut v = vec![0i32; ktp];
            for &(tt, j, _, x) in es.iter().filter(|(_, _, cc, _)| *cc == 0) {
                v[x] = at(tt, j) as i32;
            }
            MoeTable {
                name,
                values: MoeTableValues::I32(v),
                shape: [1, ktp],
            }
        };
        // A `[1, ENT]` int32 index over every chunk's block: `at(t, j, c)` at each entry.
        let chunked_index = |name, es: &[(usize, usize, usize, usize)],
                             at: &dyn Fn(usize, usize, usize) -> usize| {
            let mut v = vec![0i32; ent];
            for &(tt, j, cc, x) in es {
                v[x] = at(tt, j, cc) as i32;
            }
            MoeTable {
                name,
                values: MoeTableValues::I32(v),
                shape: [1, ent],
            }
        };
        // A chunk's down entries, each 1 at its slot.
        let mut eye = vec![0.0; kt * slots];
        for &(_, j, _, x) in down.iter().filter(|(_, _, cc, _)| *cc == 0) {
            eye[x * slots + j] = 1.0;
        }
        let cf = c as f32;
        [
            self.lanes(),
            MoeTable {
                name: "slots",
                values: MoeTableValues::F16(
                    (0..t).flat_map(|_| (0..slots).map(|j| j as f32)).collect(),
                ),
                shape: [t, slots],
            },
            table("spread_g", slots, &gate, &|_, j, _| (j, cf)),
            table("mask_g", t, &gate, &|tt, _, _| (tt, 1.0)),
            table("off_g", t, &gate, &|tt, _, cc| (tt, cc as f32)),
            table("spread_d", slots, &down, &|_, j, _| (j, cf)),
            table("mask_d", t, &down, &|tt, _, _| (tt, 1.0)),
            table("off_d", t, &down, &|tt, _, cc| (tt, cc as f32)),
            MoeTable {
                name: "eye_w",
                values: MoeTableValues::F16(eye),
                shape: [kt, slots],
            },
            chunked_index("x_rows", &gate, &|tt, _, cc| tt * c + cc),
            index("act_rows", &down, &|tt, j| tt * k + j),
            index("tok_rows", &down, &|tt, _| tt),
        ]
    }

    /// The six scratch buffers, in the kernel's parameter order after the tables: the routed
    /// ids and weights, each entry order's int32 indices, the activations, and `x`'s rows cut
    /// into chunks.
    pub fn gathered_scratch(&self) -> [MoeScratch; GATHERED_SCRATCH] {
        let (t, k, slots, ent) = (
            self.tokens.get() as usize,
            self.top_k.get() as usize,
            self.slots() as usize,
            self.ent() as usize,
        );
        let c = self.chunks().get() as usize;
        let s = self.hidden() as usize / c;
        let f16 = |name, shape| MoeScratch {
            name,
            int32: false,
            shape,
        };
        let i32 = |name, shape| MoeScratch {
            name,
            int32: true,
            shape,
        };
        [
            f16("ids", [t, slots]),
            // A row for each of the `KT` entries the kernel's weight gather reads through.
            f16("wts", [t * k, slots]),
            i32("ent_g", [1, ent]),
            i32("ent_d", [1, ent]),
            f16("acts", [t * k, self.inter.get() as usize]),
            f16("xc", [t * c, s]),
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
    pub geometry: MoeGeometry,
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

/// Where a minted MoE node's tables begin among its inputs: past the tape's operands. Where its
/// scratch begins, and how many inputs it reads, are its form's ([`MoeGeometry::scratch_at`],
/// [`MoeGeometry::minted_inputs`]).
pub const TABLES_AT: usize = MoeOperand::COUNT;

impl MoeGeometry {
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
        Ok(MoeGeometry {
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
/// geometry's constant tables and scratch buffers ([`TABLES_AT`], [`MoeGeometry::scratch_at`]),
/// appended once per geometry as graph sources: every MoE layer of one geometry shares one set
/// (a layer's launch writes the scratch before it reads it, and the tables never change). A graph
/// with no MoE node is unchanged.
pub fn mint_moe<F: RopeForm>(graph: &mut SubtileIR<F>) -> Result<(), String> {
    let nodes: Vec<(usize, MoeGeometry)> = (graph.nodes.iter().enumerate())
        .filter(|(_, n)| matches!(n.op, SubOp::Moe { .. }))
        .map(|(i, n)| MoeGeometry::of_node(n, graph).map(|g| (i, g)))
        .collect::<Result<_, _>>()?;
    // Each geometry's sources, appended at its first node; every node's range, in node order.
    let mut sets: Vec<(MoeGeometry, std::ops::Range<u32>)> = Vec::new();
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

    fn geometry(tokens: u32) -> MoeGeometry {
        MoeGeometry::of_literals(tokens, 44, 704, 128, 8, 2816f32.powf(-0.5))
    }

    /// spyre-inference's rule: a node of at most eight tokens gathers its routed entries; past
    /// that it walks every expert. Each form states its own kernel, tables and minted inputs —
    /// the gathered form its twelve tables and six scratch buffers, the persistent form its
    /// three tables and nothing round-tripped.
    #[test]
    fn a_node_binds_the_form_its_rows_take() {
        assert_eq!(geometry(1).form(), MoeForm::Gathered);
        assert_eq!(geometry(8).form(), MoeForm::Gathered);
        assert_eq!(geometry(9).form(), MoeForm::Persistent);
        assert_eq!(geometry(512).form(), MoeForm::Persistent);
        assert_eq!(geometry(8).form().entry(), "moe_gathered");
        assert_eq!(geometry(64).form().entry(), "moe_persistent");
        let gathered = geometry(7);
        assert_eq!(gathered.minted_inputs(), TABLES_AT + GATHERED_TABLES + GATHERED_SCRATCH);
        assert_eq!(gathered.table_ixs().len(), gathered.tables().len());
        let persistent = geometry(64);
        assert_eq!(persistent.minted_inputs(), TABLES_AT + PERSISTENT_TABLES);
        assert!(persistent.scratch().is_empty());
        let names: Vec<_> = persistent.tables().iter().map(|t| t.name).collect();
        assert_eq!(names, ["lanes", "expert_eye", "expert_rows"]);
        let ces: Vec<_> = persistent.constexprs().iter().map(|(k, _)| *k).collect();
        assert_eq!(ces, ["TOKENS", "H", "I", "E", "TOP_K", "CHUNKS", "LOGIT_SCALE"]);
    }

    /// The persistent form's tables: the eye is the identity, and the walk's row table holds
    /// expert `e` at its own row, one entry a stick — and a table's index reads it off its form's
    /// own array.
    #[test]
    fn the_persistent_tables_are_the_eye_and_the_walks_rows() {
        let g = geometry(64);
        let eye = MoeTableIx::Persistent(PersistentTable::ExpertEye).of(&g);
        let rows = MoeTableIx::Persistent(PersistentTable::ExpertRows).of(&g);
        assert_eq!(eye.shape, [128, 128]);
        assert_eq!(rows.shape, [128, 32]);
        let (MoeTableValues::F16(e), MoeTableValues::I32(r)) = (&eye.values, &rows.values) else {
            panic!("the eye is f16 and the row table int32");
        };
        for x in 0..128 {
            for y in 0..128 {
                assert_eq!(e[x * 128 + y], if x == y { 1.0 } else { 0.0 });
            }
            assert_eq!(r[x * 32], x as i32);
            assert!(r[x * 32 + 1..(x + 1) * 32].iter().all(|&v| v == 0));
        }
        assert_eq!(
            MoeTableIx::Persistent(PersistentTable::Lanes).of(&g),
            MoeTableIx::Gathered(GatheredTable::Lanes).of(&geometry(4)),
            "both forms' lanes are one table"
        );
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
        let g = MoeGeometry {
            tokens: nz(3),
            hidden_sticks: nz(44),
            inter: nz(704),
            experts: nz(128),
            top_k: nz(8),
            logit_scale: 2816f32.powf(-0.5),
        };
        let [_, _, spread_g, mask_g, off_g, spread_d, mask_d, off_d, ..] = g.gathered_tables();
        let (t, k, c) = (3usize, 8usize, 4usize);
        let (ent, slots) = (g.ent() as usize, g.slots() as usize);
        // Every lane of the tile: a block's lanes past its entries come out 0.
        let r = ent;
        let ids: [[usize; 8]; 3] = [
            [28, 55, 80, 1, 88, 113, 20, 122],
            [3, 4, 5, 6, 7, 8, 9, 10],
            [127, 0, 64, 32, 16, 8, 2, 1],
        ];
        let f16 = |t: &MoeTable| match &t.values {
            MoeTableValues::F16(v) => v.clone(),
            MoeTableValues::I32(_) => panic!("an f16 table"),
        };
        // The kernel's `_entries`: each token's row of `ids · spread · mask + off`, summed down
        // the tokens.
        let entries = |spread: &MoeTable, mask: &MoeTable, off: &MoeTable| -> Vec<usize> {
            let (s, m, o) = (f16(spread), f16(mask), f16(off));
            (0..r)
                .map(|x| {
                    let v: f32 = (0..t)
                        .map(|tt| {
                            let dot: f32 =
                                (0..slots.min(k)).map(|j| ids[tt][j] as f32 * s[j * ent + x]).sum();
                            dot * m[tt * ent + x] + o[tt * ent + x]
                        })
                        .sum();
                    v as usize
                })
                .collect()
        };
        let mut want_g = vec![0; r];
        let mut want_d = vec![0; r];
        for tt in 0..t {
            for j in 0..k {
                for cc in 0..c {
                    want_g[g.gate_entry(cc, tt, j)] = ids[tt][j] * c + cc;
                    want_d[g.down_entry(cc, j, tt)] = ids[tt][j] * c + cc;
                }
            }
        }
        assert_eq!(entries(&spread_g, &mask_g, &off_g), want_g);
        assert_eq!(entries(&spread_d, &mask_d, &off_d), want_d);
    }
}
