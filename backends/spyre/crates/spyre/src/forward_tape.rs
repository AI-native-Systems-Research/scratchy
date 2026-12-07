// SPDX-License-Identifier: Apache-2.0
//! THE FORWARD TAPE — one decode step, as steps rather than as a function body.
//!
//! `superdsc_forward_chunk` spells a forward as ~110 lines of interleaved
//! `acts.push(...)` / `run_step(...)` / `read_tensor(...)`. Every one of those
//! lines is a kernel run somewhere plus a transfer, which is what
//! [`scratchy_subtile::host_tape`] models. This module supplies the two halves
//! that are spyre's: WHICH kernels a forward runs, and WHAT each produces.
//!
//! The third half — the launcher — is the WORKER's, because it owns the session
//! that a launch and a readback go through. That split is the architecture: the
//! kernels and the tape are per-model facts, the launcher is per-target I/O.

use crate::bundle_code::PlaceId;
use ktir_superdsc::sdsc_abstract::StickLayout;
use scratchy_subtile::host_tape::{KernelId, Operand, Site, Step, TensorId, Transfer};

/// What a host kernel produced, in the format it is uploaded in.
///
/// ⛔ THE DTYPE IS THE KERNEL'S, NOT THE CALLER'S. A per-step value table is written in the card's
/// own fp16 by each card ([`Staged::Table`]); an index table and the chain's lane words are not
/// values, and each rides the channel that carries it verbatim. A constant is no step's: each
/// session binds its own once, at load ([`crate::wiring::session_constants`]).
pub enum Staged<'a> {
    /// ⭐ A HOST KERNEL'S TABLE IN THE CARD'S OWN FORMAT — the embedding rows, the rotary tables
    /// and the mask stack ([`CardTable`]): stated as the law of their rows, written in SEN169 at
    /// their card layout by each card straight into its own shadow, never built as f32.
    Table(HostTable<'a>),
    /// ⭐ INT32 INDEX WORDS, LITTLE-ENDIAN — the paged step's page table, write rows and query rows
    /// (a decode batch's chunk pages and replicated rows), at the card's own layout.
    ///
    /// ⛔ NOT A NARROWABLE NUMBER. These are ADDRESSES-IN-WAITING: the walk gathers the pool rows a
    /// page id names and the KV write scatters to the rows its index names. f16 carries integers
    /// exactly only to 2048 and a pool's rows pass that within a few pages, so narrowing would not
    /// lose precision visibly — it would gather and scatter a DIFFERENT ROW'S KEYS and read as fluent
    /// text. The words are the step's own tables' ([`crate::paged_step::CardSources::words`]),
    /// borrowed: the pack writes them once, into the stage.
    I32(&'a dyn WordTable),
    /// ⭐ THE CHAINED HEAD'S SEED, PER RANK — the tokens and the stick it seeds, not yet its
    /// words. They are RAW u32 lane values (`k·s + (i mod k)` lane patterns, stick ramps), which
    /// an f32 arm would round and an i32 arm would mistype: VALUE words the device's own
    /// ChainStage rewrites every step, bound through the raw channel verbatim. Every other
    /// staged value is the same on every card of a sharded world (the forward is SPMD); a seed is
    /// not, because each rank decomposes a token through ITS OWN vocabulary block
    /// ([`crate::wiring::chain_block`]) — the block its staged tables were built for. The session
    /// builds each rank's words at the bind ([`ChainSeed::words`]), by the rank's type.
    ChainSeed(ChainSeed),
}

/// One stick's seed, before a rank is named — see [`Staged::ChainSeed`].
#[derive(Clone, Debug)]
pub struct ChainSeed {
    pub chain: crate::wiring::ChainWiring,
    /// The s stick (`true`) or the l stick.
    pub is_s: bool,
    /// One token per real row.
    pub toks: Vec<u32>,
    /// The launch's own row count; pad rows repeat the last real token.
    pub rows: usize,
}

impl ChainSeed {
    /// Rank `me`'s seed words — `None` for a session that plays no rank of a sharded world.
    pub fn words<T: crate::bundle_code::collective::World>(
        &self,
        me: Option<crate::bundle_code::collective::Rank<T>>,
    ) -> Vec<u32> {
        let block = crate::wiring::chain_block(self.chain.block, me);
        if self.is_s {
            scratchy_subtile::subtile_ir::chain_s_seed(self.chain.k, &self.toks, self.rows, block)
        } else {
            scratchy_subtile::subtile_ir::chain_l_seed(
                &self.toks,
                self.chain.hidden,
                self.rows,
                block,
            )
        }
    }
}

/// ⭐ THE EMBED TABLE, BY PROVENANCE — `[vocab, hidden]` at its ON-DISK dtype, held as the loader
/// handed it: a view of the shard's mapping when the load aliased one (the common case — a view
/// faults no page and costs no byte until a prompted token's row is read), an owned copy when it
/// did not. NEVER widened whole: the gather reads ONE row per prompted token
/// ([`Self::sen_row`] / [`Self::f32_row`]), both composing the ONE widening
/// ([`crate::manifest::bytes_to_f32`]) and the ONE narrowing
/// ([`crate::sen_convert::f32_to_sen_slice`]) — a whole-vocabulary f32 image (768 MiB resident
/// for the process life at granite-8b) is a form this type cannot express.
pub struct EmbedTable {
    bytes: crate::allocator::HostBytes,
    dtype: scratchy_tensors::DType,
    vocab: usize,
    hidden: usize,
}

impl std::fmt::Debug for EmbedTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The bytes are the shard's mapping — never printed, only their extent.
        f.debug_struct("EmbedTable")
            .field("dtype", &self.dtype)
            .field("vocab", &self.vocab)
            .field("hidden", &self.hidden)
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl EmbedTable {
    /// The table over `hidden`-wide rows of bytes the loader handed over, at
    /// their own dtype. The row count is the buffer's own extent over one row
    /// — `len / (hidden · width)`, the same flat-row fact the widened slice's
    /// own `.get(..)` bound read — so the vocabulary is the bytes', never a
    /// second statement of the checkpoint's shape.
    pub fn new(
        bytes: crate::allocator::HostBytes,
        dtype: scratchy_tensors::DType,
        hidden: usize,
    ) -> Self {
        let vocab = bytes.len() / (hidden * dtype.size_bytes());
        Self {
            bytes,
            dtype,
            vocab,
            hidden,
        }
    }

    /// The vocabulary the table's own bytes state — the gather's refusal bound.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// ONE row narrowed to the card's fp16 — [`EmbedRows`]'s read. The row's own
    /// extent is the bound: a `t` past the table indexes past the buffer and the
    /// slice refuses.
    pub fn sen_row(&self, t: usize, row: &mut [crate::sen_convert::SenF16]) {
        crate::sen_convert::f32_to_sen_slice(&self.row_f32(t), row);
    }

    /// ONE row widened to f32 — the emulator gather's read.
    pub fn f32_row(&self, t: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.row_f32(t));
    }

    /// Token `t`'s row, widened through the ONE widening door — never the whole table.
    fn row_f32(&self, t: usize) -> Vec<f32> {
        let esz = self.dtype.size_bytes();
        let row = t * self.hidden * esz..(t + 1) * self.hidden * esz;
        crate::manifest::bytes_to_f32(&self.bytes.as_slice()[row], self.dtype)
    }
}

/// A forward's ARGUMENTS — the data its kernels compute FROM.
///
/// ⛔ NOT WHAT THEY PRODUCE. The tokens, the positions and the request's KV blocks are a forward's
/// inputs; the embedding rows, the rotary tables and the paged step's tables are what the kernels
/// COMPUTE from them. The binders this replaces conflated the two — they computed values inline
/// and pushed them — so there was nothing to name and nothing to reorder.
pub struct ForwardInputs<'a> {
    pub hidden: usize,
    /// The embedding table, by provenance ([`EmbedTable`]).
    pub embed_table: &'a EmbedTable,
    /// Token id per row.
    pub tokens: &'a [usize],
    /// ⭐ THE CHAIN'S SEED DECISION — `Some(per-row token ids)` when this launch RE-SEEDS the
    /// persistent sticks (a request's first step on a rung session, a churned or padded seat, a
    /// rung switch), `None` when the card's own `ChainStage` writes are every seat's seed and the
    /// launcher binds NOTHING (a stable seating — see `SeedSource` in
    /// `scratchy-subtile`'s `sdsc_abstract` for the law). Mirrors [`Self::tokens`] on the decode
    /// phase: prefill's `EmbedRow` reads `tokens`, decode's `ChainSeed` reads these, and neither
    /// phase's tape carries the other's step.
    pub chain_seeds: Option<&'a [usize]>,
    /// ABSOLUTE rotary position per row — a row's real position in ITS sequence, which for a
    /// decode batch is not its row index.
    pub positions: &'a [u32],
    /// Stage the embedding and rotary tables stick-scattered. UNCONDITIONAL for the device, but
    /// [`stick_scatter`] is the identity at one row, so decode may pass either.
    pub stick_major: bool,
    /// ⭐ THE PAGED STEPS' TABLES ON THE CARD — [`crate::paged_step::card_step_sources`] /
    /// [`crate::paged_step::card_batch_sources`] of the request's KV blocks at the body that runs,
    /// one set per attention class, class-sorted as [`ForwardShape::paged`]. `Some` exactly when
    /// the bundle states a paged step.
    ///
    /// ⛔ NOT DERIVABLE HERE. Which physical page holds a request's block is the scheduler's grant,
    /// and it CHURNS as requests are admitted, evicted and share a cached prefix — an input, read by
    /// the caller from the live block table, never recomputed from `positions`.
    pub paged: Option<&'a [crate::paged_step::CardSources<'a>]>,
}

/// Run one host kernel and return the values it fills its operand with.
///
/// ⭐ THIS IS THE WHOLE PER-MODEL FORWARD, and it does not touch a session — which is why it
/// lives in the target crate rather than the worker. The worker's launcher is left with h2d,
/// launch and readback.
///
/// `spare` holds the frequency rows earlier launches' rotary tables handed back
/// ([`HostTable::into_spare`]); a rotary table takes one before it allocates.
pub fn kernel_values<'a>(
    step: &ForwardStep,
    shape: &ForwardShape,
    inp: &ForwardInputs<'a>,
    spare: &mut Vec<Vec<f32>>,
) -> Result<Staged<'a>, String> {
    // ⭐ NO `head_dim`/`rope_theta` HERE ANY MORE. The rotary kernels read BOTH
    // off each source's own `RotaryKind` — a hybrid-attention arch (gemma-4)
    // has no single head dim or θ, and the model-wide pair this used to read
    // built every table from the WRONG class's facts.
    let (rows, h) = (shape.rows, inp.hidden);
    // ⭐⭐⭐ THE PAGED STEP, SERVED BEFORE THE f32 TAIL because all but one of its tables are not
    // floats at all.
    //
    // ⛔ A PAGED STEP WITH NO TABLES IS A REFUSAL, NOT AN EMPTY BUFFER. An unstaged page table reads
    // as ZERO, and page 0 is a real page: every block of the walk would read page 0's keys, and the
    // write would scatter this request's keys into it. Fluent, wrong and silent, so the absence is
    // named here rather than filled in.
    if let ForwardKernel::Paged = step.kernel {
        let tid = step.tensor.tid();
        let cards = inp.paged.ok_or_else(|| {
            format!(
                "paged step t{tid} on a forward with no KV blocks: an unstaged page table reads as \
                 ZERO, and page 0 is a REAL page — every block would read page 0's keys"
            )
        })?;
        // ⭐ THE CLASS'S OWN SET — a hybrid model's classes each stage their own tables, and the
        // tid names which class's set this step reads.
        if let Some((_, mask)) = cards
            .iter()
            .flat_map(|c| c.masks.iter())
            .find(|(m, _)| *m == tid)
        {
            return Ok(Staged::Table(HostTable(Table::Mask(mask))));
        }
        return cards
            .iter()
            .find_map(|c| c.words(tid))
            .map(|w| Staged::I32(w))
            .ok_or_else(|| {
                format!(
                    "paged step t{tid}: no class's step staged such a table — the forward's step \
                     and the bundle's are not one step"
                )
            });
    }
    // ⭐⭐⭐ THE CHAINED HEAD'S SEED — also raw u32 words served before the f32
    // tail: the sticks carry u32 lane values an f32 arm would round, and the
    // seed is the ONE decompose derivation's host half (`t>>6` / `t&63` off
    // the token this step feeds — the same arithmetic the staged tables and
    // the mint's reference state). A ChainSeed step on a prefill forward, or
    // a step naming a tensor the chain does not, is a refusal: the sticks are
    // the gather's only index, and an unstaged or mis-staged one gathers the
    // wrong row silently.
    if let ForwardKernel::ChainSeed = step.kernel {
        let ForwardPhase::Decode { chain } = shape.phase else {
            return Err(
                "ChainSeed step on a prefill forward — the sticks are the gather's only index, so \
                 a step the phase does not back is a tape/wiring desync"
                    .to_string(),
            );
        };
        let toks = inp.chain_seeds.ok_or_else(|| {
            "ChainSeed step on a forward whose seeds are the card's own — the launcher skips the \
             bind on an OnCard launch, so reaching kernel_values with none is a tape/launcher desync"
                .to_string()
        })?;
        if toks.is_empty() {
            return Err(
                "ChainSeed step on a forward with no token to seed from — the sticks are the \
                 gather's only index, and an unstaged one gathers the wrong row silently"
                    .to_string(),
            );
        }
        let is_s = step.tensor == PlaceId::Act(chain.s_src);
        if !is_s && step.tensor != PlaceId::Act(chain.l_src) {
            return Err(format!(
                "ChainSeed step on t{} — the chain names t{} (s) and t{} (l), and a seed landing \
                 anywhere else is a stick the gather never reads",
                step.tensor.tid(),
                chain.s_src,
                chain.l_src
            ));
        }
        // ⭐ THE SEEDS ARE PER-REQUEST-ROW AT THE LAUNCH'S OWN WIDTH — the ONE
        // per-row spelling (`chain_s_seed` / `chain_l_seed`, the same fns the
        // emulator's twin push calls): row r carries ITS OWN token's decompose,
        // pad rows repeat the last real token's, and the s seed is
        // `[rows, lanes]` while the l seed is `[rows·l_sticks, lanes]` — the
        // placement shapes the mint states and the doors cross-check. The OLD
        // solo spelling staged `tokens.first()` and ONE stick — row 0's — at
        // every width, leaving every later row's sticks unstaged (an unstaged
        // index reads whatever was there, a fluent wrong row). At `rows == 1`
        // the per-row spelling IS the solo one byte-for-byte, so the W=1
        // byte-identity rides the same construction rather than a width branch.
        return Ok(Staged::ChainSeed(ChainSeed {
            chain,
            is_s,
            toks: toks.iter().map(|&t| t as u32).collect(),
            rows,
        }));
    }
    // The layout every per-step table is staged at: the card's own, or row-major when the caller
    // stages row-major (the two coincide at one row — see [`stick_scatter`]).
    let layout = |cols: usize| {
        if inp.stick_major {
            card_layout(rows, cols)
        } else {
            StickLayout::flat(rows, cols)
        }
    };
    Ok(Staged::Table(match step.kernel {
        ForwardKernel::EmbedRow => {
            if let Some(&tok) = inp
                .tokens
                .iter()
                .take(rows)
                .find(|&&t| t >= inp.embed_table.vocab())
            {
                return Err(format!("token {tok} is past the embedding table"));
            }
            HostTable(Table::Embed(EmbedRows {
                layout: layout(h),
                table: inp.embed_table,
                tokens: inp.tokens,
            }))
        }
        ForwardKernel::Cos(i) | ForwardKernel::Sin(i) => {
            let want_cos = matches!(step.kernel, ForwardKernel::Cos(_));
            // A sin source carries the table its rope reads, baked beside it; a cos source has none.
            let (w, kind, table) = if want_cos {
                let &(_, w, kind) = shape
                    .cos_srcs
                    .get(i)
                    .ok_or_else(|| format!("no rotary source {i}"))?;
                (w, kind, None)
            } else {
                let &(_, w, kind, table) = shape
                    .sin_srcs
                    .get(i)
                    .ok_or_else(|| format!("no rotary source {i}"))?;
                (w, kind, Some(table))
            };
            if inp.positions.len() < rows {
                return Err(format!("no position for row {}", inp.positions.len()));
            }
            HostTable(Table::Rotary(RotaryRows {
                layout: layout(w as usize),
                positions: inp.positions,
                kind,
                freqs: crate::manifest::RopeFreqs::of_in(kind, spare.pop().unwrap_or_default()),
                want_cos,
                table,
            }))
        }
        ForwardKernel::Paged => unreachable!("served above, where its index words stay INTEGERS"),
        ForwardKernel::ChainSeed => unreachable!("served above, where it stays a raw word"),
        ForwardKernel::Decode => {
            return Err("Decode is a device step, not a host call".to_string());
        }
    }))
}

/// ⭐ THE CARD'S LAYOUT OF A HOST-STAGED `[rows, cols]` fp16 TABLE — the one placement law every
/// host kernel's product is laid by: stick-blocked on its columns (`StickLayout::row_blocked`, the
/// address law of the device's own reads), except a table no wider than one stick, which the card
/// holds row-major (`StickLayout::flat`; at exactly one stick the two are the same bytes,
/// `row_major_is_stick_major`). [`stick_scatter`] lays f32 values by it and [`fill_card`] lays SEN
/// bytes by it, so a gate's values and a card's bytes cannot be laid two ways.
pub fn card_layout(rows: usize, cols: usize) -> StickLayout {
    let blocked = StickLayout::row_blocked(rows, cols);
    if cols <= blocked.lanes() {
        StickLayout::flat(rows, cols)
    } else {
        blocked
    }
}

/// The device elements a `layout` table spans — one past its last element's address
/// (`rows · cols` for whole sticks).
pub fn card_elems(layout: StickLayout) -> usize {
    if layout.rows == 0 || layout.cols == 0 {
        0
    } else {
        layout.dev_off(layout.rows - 1, layout.cols - 1) + 1
    }
}

/// Row `r`'s contiguous runs under `layout`, one per stick of its columns: `(first column,
/// columns, first device element)`. Every address is `layout.dev_off`'s; a stick's columns are
/// contiguous in both layouts [`card_layout`] states.
fn stick_runs(layout: StickLayout, r: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let lanes = layout.lanes();
    (0..layout.cols.div_ceil(lanes)).map(move |s| {
        let c0 = s * lanes;
        (c0, lanes.min(layout.cols - c0), layout.dev_off(r, c0))
    })
}

/// ⭐ A HOST KERNEL'S PRODUCT IN THE CARD'S OWN FORMAT — a `[rows, cols]` fp16 table stated as the
/// law of its ROWS, which [`fill_card`] writes in SEN169 at the table's card layout straight into
/// the bytes the card stages. Each card's executor hands it the activation's own slot of ITS shadow,
/// so a prompt chunk's millions of embedding, rotary and mask values are never built as f32, never
/// cloned into the tape and never converted card after card.
///
/// `Sync`: every card of a sharded world fills the same table at once, each on its own thread.
pub trait CardTable: Sync {
    /// The table's `[rows, cols]`, at the layout the card stages it by ([`card_layout`]).
    fn layout(&self) -> StickLayout;
    /// Row `r`'s values in the card's fp16, column by column; `row.len()` is the table's `cols`.
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]);
}

/// ⭐ ONE HOST KERNEL'S TABLE, BY VALUE — the embedding rows, a rotary table, or a step's mask
/// stack. Minted only by [`kernel_values`]; a step's tables are a list of these, so staging one
/// allocates nothing.
pub struct HostTable<'a>(Table<'a>);

impl HostTable<'_> {
    /// A rotary table's frequency row, handed back for a later launch's [`kernel_values`].
    pub fn into_spare(self) -> Option<Vec<f32>> {
        match self.0 {
            Table::Rotary(r) => Some(r.freqs.into_buf()),
            Table::Embed(_) | Table::Mask(_) => None,
        }
    }
}

enum Table<'a> {
    Embed(EmbedRows<'a>),
    Rotary(RotaryRows<'a>),
    Mask(&'a crate::paged_step::CardMask<'a>),
}

/// ⭐ AN INDEX TABLE IN THE DEVICE'S OWN WORDS — int32 entries the card reads verbatim (a page
/// table, a write index, the sampler seat's words), stated as the law that lays them down, which
/// the pack writes straight into the stage. Never narrowed: see [`Staged::I32`].
pub trait WordTable: Sync {
    /// The bytes the table lays down.
    fn byte_len(&self) -> usize;
    /// Lay them into `dst`, exactly [`Self::byte_len`] long.
    fn write(&self, dst: &mut [u8]);
}

impl WordTable for Vec<u8> {
    fn byte_len(&self) -> usize {
        self.len()
    }
    fn write(&self, dst: &mut [u8]) {
        dst.copy_from_slice(self);
    }
}

impl CardTable for HostTable<'_> {
    fn layout(&self) -> StickLayout {
        match &self.0 {
            Table::Embed(t) => t.layout(),
            Table::Rotary(t) => t.layout(),
            Table::Mask(t) => t.layout(),
        }
    }
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]) {
        match &self.0 {
            Table::Embed(t) => t.sen_row(r, row),
            Table::Rotary(t) => t.sen_row(r, row),
            Table::Mask(t) => t.sen_row(r, row),
        }
    }
}

impl<T: CardTable + ?Sized> CardTable for &T {
    fn layout(&self) -> StickLayout {
        (**self).layout()
    }
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]) {
        (**self).sen_row(r, row)
    }
}

/// Write `table` into `dst` — its SEN169 little-endian bytes at its card layout: exactly
/// `2 · card_elems(table.layout())` bytes. `row` is the writer's own scratch for one row, sized
/// here to the table's width: a writer that keeps it allocates only for a table wider than every
/// one it has written.
pub fn fill_card(table: &dyn CardTable, dst: &mut [u8], row: &mut Vec<crate::sen_convert::SenF16>) {
    let layout = table.layout();
    row.resize(layout.cols, crate::sen_convert::SenF16::default());
    let words = dst.as_chunks_mut::<2>().0;
    for r in 0..layout.rows {
        table.sen_row(r, row);
        for (c0, n, e0) in stick_runs(layout, r) {
            for (d, s) in words[e0..e0 + n].iter_mut().zip(&row[c0..c0 + n]) {
                *d = s.0.to_le_bytes();
            }
        }
    }
}

/// ⭐ THE EMBED-ROW KERNEL'S TABLE — row `r` is the embedding of the token row `r` carries, a row
/// past the tokens zero, each value narrowed once ([`crate::sen_convert::f32_to_sen`]). Minted only by
/// [`kernel_values`], which refuses a token past the table first, so every row it reads is there.
struct EmbedRows<'a> {
    layout: StickLayout,
    table: &'a EmbedTable,
    tokens: &'a [usize],
}

impl CardTable for EmbedRows<'_> {
    fn layout(&self) -> StickLayout {
        self.layout
    }
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]) {
        match self.tokens.get(r) {
            Some(&t) => self.table.sen_row(t, row),
            None => row.fill(crate::sen_convert::f32_to_sen(0.0)),
        }
    }
}

/// ⭐ THE ROTARY KERNEL'S TABLE — row `r` is the source class's cos (or sin) row at row `r`'s
/// absolute position ([`crate::manifest::rope_cos_sin_kind`], the source's OWN class: a
/// hybrid-attention arch gives sliding and global layers different tables), narrowed once per
/// head-dim value and tiled across the source's width by [`tile_rotary_row`]. Minted only by
/// [`kernel_values`], which refuses a row with no position first.
struct RotaryRows<'a> {
    layout: StickLayout,
    positions: &'a [u32],
    kind: crate::wiring::RotaryKind,
    /// The class's frequencies, once per table — every row reuses them.
    freqs: crate::manifest::RopeFreqs,
    want_cos: bool,
    /// A sin source's table form ([`crate::wiring::BakedSinTable`]); `None` for a cos source.
    table: Option<crate::wiring::BakedSinTable>,
}

impl CardTable for RotaryRows<'_> {
    fn layout(&self) -> StickLayout {
        self.layout
    }
    /// Written in place — [`tile_rotary_row`] of [`crate::manifest::RopeFreqs::cos_sin`]'s row,
    /// value for value, with no row built on the way: each pair's angle once, narrowed a stick at a
    /// time into the first head's column `i` ([`crate::sen_convert::f32_to_sen_slice`]), copied to
    /// its pair column `i + half`, then the head copied into every whole head. A column no pair
    /// writes (past the last whole head, or an odd head dim's last) stays zero, as the tiled row
    /// leaves it.
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]) {
        let hd = self.kind.head_dim() as usize;
        let (half, pos) = (self.freqs.half(), self.positions[r]);
        row.fill(crate::sen_convert::SenF16::default());
        if let Some((head, rest)) = row.split_at_mut_checked(hd) {
            const STICK: usize = ktir_superdsc::sdsc_abstract::POOL_STICK as usize;
            let mut stick = [0.0f32; STICK];
            for (n, dst) in head[..half].chunks_mut(STICK).enumerate() {
                let vals = &mut stick[..dst.len()];
                for (k, v) in vals.iter_mut().enumerate() {
                    let (c, s) = self.freqs.pair(pos, n * STICK + k);
                    *v = if self.want_cos { c } else { s };
                }
                crate::sen_convert::f32_to_sen_slice(vals, dst);
            }
            head.copy_within(..half, half);
            for h in rest.chunks_exact_mut(hd) {
                h.copy_from_slice(head);
            }
        }
        // ⭐ THE DEVICE FORM: `sin'` for a rope whose rotate keeps its sign in the table — the
        // baked form's one law (`SinTable::sign_heads`) over the narrowed row, never derived here.
        if let Some(t) = &self.table {
            t.sign_heads(row);
        }
    }
}

/// The device's stick-scattered stage of a `[rows, width]` row-major activation:
/// element `(r, c)` lands at `(c/64)*(rows*64) + r*64 + (c%64)`.
///
/// ⭐ THIS IS WHY DECODE IS A CASE OF PREFILL, NOT A SECOND PATH. The prefill binder scatters its
/// embedding and its rotary tables this way (the device rope reads row `r` at `dev_off(r, 0)`);
/// the decode binder stages the same tensors ROW-MAJOR. Those look like two conventions, and the
/// prefill comment claims they agree at one row — [`stick_scatter_is_the_identity_at_one_row`]
/// PROVES it, which is what lets one tape serve both regimes.
///
/// The values are laid by [`card_layout`] — the one law [`fill_card`] lays the card's bytes by, so
/// a gate comparing these values and a card holding those bytes read one placement.
pub fn stick_scatter(rows: usize, width: usize, row_major: &[f32]) -> Vec<f32> {
    let layout = card_layout(rows, width);
    let mut out = vec![0.0f32; card_elems(layout)];
    for r in 0..rows {
        for (c0, n, e0) in stick_runs(layout, r) {
            out[e0..e0 + n].copy_from_slice(&row_major[r * width + c0..r * width + c0 + n]);
        }
    }
    out
}

/// Tile one rotary row across a source's full column width.
///
/// A GQA bundle has more than one rotary width (Q spans `hidden`, K spans
/// `kv_dim`), and the on-card rope consumes them full-width — so the
/// `[head_dim]` row is repeated `width / head_dim` times. This was a closure
/// defined TWICE in the worker, once per binder; it is the rotary kernel's own
/// rule and belongs with it. Generic over the element, so the gate's f32 table and the card's
/// SEN169 row ([`RotaryRows`]) tile by this one rule.
pub fn tile_rotary_row<T: Copy + Default>(row: &[T], width: usize, head_dim: usize) -> Vec<T> {
    let mut buf = vec![T::default(); width];
    for r in 0..(width / head_dim) {
        buf[r * head_dim..r * head_dim + head_dim].copy_from_slice(row);
    }
    buf
}

/// What a forward's host kernels are. Each produces exactly one bound value.
///
/// ⛔ THESE ARE KERNELS, not "the parts of the bind block". An embedding gather
/// and a rotary table are CPU compute with inputs and one output; naming them
/// so is what lets one of them later move into a device program by changing its
/// step's `site`, with nothing else changing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ForwardKernel {
    /// Gather `embed_tokens[token]` — the row the tape's first device op reads.
    EmbedRow,
    /// Rotary `cos` / `sin` for this position, tiled to source `i`'s width.
    Cos(usize),
    Sin(usize),
    /// ⭐ ONE OF THE PAGED STEP'S TABLES ([`crate::paged_step`]), at the step's tensor: the page table
    /// the walk gathers its pages through, the mask stack it adds to each block's scores, the write
    /// rows the KV write scatters this step's keys and values to, and the query rows (a decode
    /// batch's replicated rows, chunk page ids and chunk masks instead). Present exactly when the
    /// bundle states a paged step ([`ForwardShape::paged`]).
    Paged,
    /// ⭐⭐⭐ THE CHAINED HEAD'S SEED — the decompose of the token this step FEEDS
    /// (`t>>6` / `t&63`, splatted across the 32 u32 lanes of one stick),
    /// bound through the raw u32 channel into one of the two persistent sticks.
    ///
    /// Present only on a decode forward ([`ForwardShape::phase`]'s
    /// [`ForwardPhase::Decode`] variant), where it
    /// REPLACES the embed-row push: the device's own `EmbedRowGather`
    /// reads the row out of the sticks, so the host no longer pushes an embed
    /// row. The seed's value is IDEMPOTENT with the device's own writes — step
    /// `t` feeds the token step `t-1` picked, which is exactly what step `t-1`'s
    /// `ChainStage` wrote into the sticks — so the first play (the prompt's
    /// final token, which no stage has written yet) is the one that matters, and
    /// every later play re-states the device's own answer.
    ChainSeed,
    /// The device program itself.
    Decode,
}

/// One step of a forward: the kernel, and the tensor it fills.
#[derive(Clone, Copy, Debug)]
pub struct ForwardStep {
    pub kernel: ForwardKernel,
    /// ⛔ AN IDENTITY, NOT A NAME. This was an `ActName` enum carrying two SPELLINGS — `t{tid}`
    /// and `t{tid}_fp32` — because the K-split merge-init zero was bound under the second. The
    /// emitter names no such tensor (it seeds the accumulator from block 0), so that bind matched
    /// no placement and the executor's name-keyed lookup silently skipped it. The step is deleted
    /// and the spelling with it.
    pub tensor: PlaceId,
}

/// The forward's shape — WHICH kernels run, in order. Everything here is a
/// baked fact (source ids, counts, placement flags); nothing depends on the
/// token or the position, which are the kernels' INPUTS.
pub struct ForwardShape {
    /// How many token rows this forward runs. ⭐ DECODE IS `rows == 1`, NOT A SEPARATE SHAPE —
    /// the three lemmas in this module's tests are what makes that literally true rather than
    /// nearly true.
    pub rows: usize,
    pub embed_src: u32,
    /// Rotary sources as `(id, full column width, rotary class)`. GQA gives more
    /// than one width (Q spans `hidden`, K spans `kv_dim`), which is why this is
    /// a list and not a pair; the class says which table the source carries —
    /// a hybrid-attention arch (gemma-4) gives classes DIFFERENT tables.
    /// ⛔ BORROWED FROM THE EMITTED `Wiring`, NOT COPIED OUT OF IT. `to_vec()`-ing these
    /// duplicated a `&'static` slice the macro put in the binary, once per forward, per token.
    pub cos_srcs: &'static [(u32, u32, crate::wiring::RotaryKind)],
    /// A sin source also carries the table its rope reads ([`crate::wiring::BakedSinTable`]).
    pub sin_srcs: &'static [(
        u32,
        u32,
        crate::wiring::RotaryKind,
        crate::wiring::BakedSinTable,
    )],
    /// ⭐ THE BUNDLE'S PAGED STEPS — every attention class's tables' tids, one step per class
    /// (a hybrid model's sliding and global layers carry different tables), `[]` when the bundle's
    /// attention reads no paged step. A projection of the wiring's own field, never a caller's
    /// opinion: a walk with no staged table gathers through zeros, i.e. page 0.
    pub paged: Vec<crate::wiring::PagedStep>,
    /// ⭐⭐⭐ THE FORWARD'S OWN PHASE — which head the tape opens with, carried
    /// BY TYPE ([`ForwardPhase`]). DECODE opens with the chained head's two
    /// [`ForwardKernel::ChainSeed`] steps, the chain wiring riding the variant
    /// (a decode forward without a chained head is refused at expansion, E0004,
    /// so the runtime type carries what the bake proved — never an Option);
    /// PREFILL opens with the host's own embed-row gather
    /// ([`ForwardKernel::EmbedRow`]) and carries no chain. A projection
    /// of the wiring's chain fact, like every other field here.
    pub phase: ForwardPhase,
}

/// The type [`ForwardPhase::Prefill`] carries, at the path the baked wirings name it by.
pub use ktir_superdsc::collective::StoppedEnd;

/// The forward's phase — the head its tape opens with, BY TYPE. See
/// [`ForwardShape::phase`]. `Copy` like its payload ([`ChainWiring`]): the
/// wiring projects it into shapes by plain field copy, never a clone site.
#[derive(Clone, Copy)]
pub enum ForwardPhase {
    /// DECODE — the chained head's own device gather: the host's one
    /// contribution is the sticks' seed, and the chain names the sticks.
    Decode { chain: crate::wiring::ChainWiring },
    /// PREFILL — the host's own embed-row gather; there is no chain to carry. `stopped` is how a
    /// chunk of it that does not finish its prompt ends — the cut law's mint over the program's own
    /// collectives ([`ktir_superdsc::collective::StoppedEnd::of`]), which the worker launches such a
    /// chunk by.
    Prefill { stopped: StoppedEnd },
}

impl ForwardPhase {
    /// How a launch of this program whose pick nobody reads ends: a prompt program's own mint, and
    /// for a decode program, whose every launch runs its suffix, after the suffix.
    pub const fn stopped_end(self) -> StoppedEnd {
        match self {
            Self::Decode { .. } => StoppedEnd::RunsSuffix,
            Self::Prefill { stopped } => stopped,
        }
    }
}

impl ForwardShape {
    /// The steps, in play order: host kernels fill their operands, then the
    /// device program runs, then the logits come back.
    ///
    /// An iterator: a launch gathers it into the buffer the launches before it grew, and a walk of
    /// it builds nothing.
    pub fn steps(&self) -> impl Iterator<Item = ForwardStep> + '_ {
        let step = |kernel, tid| ForwardStep {
            kernel,
            tensor: PlaceId::Act(tid),
        };
        let head = match self.phase {
            // ⭐ THE CHAIN REPLACES THE EMBED ROW PUSH — the device's own
            // EmbedRowGather reads the row out of the persistent sticks, so the
            // host's one contribution is the sticks' seed (the decompose of the
            // token this step feeds). Two steps, one per stick, both before
            // everything else the row used to precede.
            ForwardPhase::Decode { chain } => [
                Some(step(ForwardKernel::ChainSeed, chain.s_src)),
                Some(step(ForwardKernel::ChainSeed, chain.l_src)),
            ],
            // ⭐ PREFILL'S OWN HEAD — the chunk's token rows, gathered on the
            // host: prefill's input staging is this gather and nothing else.
            ForwardPhase::Prefill { .. } => {
                [Some(step(ForwardKernel::EmbedRow, self.embed_src)), None]
            }
        };
        let cos = (self.cos_srcs.iter().enumerate())
            .map(move |(i, &(t, ..))| step(ForwardKernel::Cos(i), t));
        let sin = (self.sin_srcs.iter().enumerate())
            .map(move |(i, &(t, ..))| step(ForwardKernel::Sin(i), t));
        // ⭐ THE PAGED STEPS' TABLES — a step each, the ones their card placements stage every
        // step, one set per attention class. See [`ForwardShape::paged`] for why the condition is
        // the wiring and not a caller's opinion, and [`kernel_values`] for why a forward with no
        // KV blocks is a refusal rather than a buffer.
        let paged = self
            .paged
            .iter()
            .flat_map(|p| p.card_placements())
            .filter(|&(_, seat, _)| seat == crate::wiring::CardSeat::Step)
            .map(move |(tid, ..)| step(ForwardKernel::Paged, tid));
        (head.into_iter().flatten())
            .chain(cos)
            .chain(sin)
            .chain(paged)
            .chain(std::iter::once(step(ForwardKernel::Decode, u32::MAX)))
    }
}

impl ForwardShape {
    /// Every tensor this tape would bind that the bundle did NOT place.
    ///
    /// ⭐⭐ THE PROJECTION, CHECKED AGAINST THE ARTIFACT. The shape is derived from the emitted
    /// `Wiring` and the tape binds what it names — but nothing had ever confirmed that those names
    /// are tensors this bundle actually has. They came from the same bake, so they agree by
    /// construction; "by construction" is exactly the argument that was also true of `t{tid}`
    /// before the ids and the spellings drifted, and of the K-split zero the worker bound for a
    /// tensor the emitter names nowhere.
    ///
    /// A bind with no placement is not an error the runtime notices: it was `continue` + an
    /// eprintln until this branch made it a refusal, and even now the refusal fires at STAGING
    /// time, per forward, on the card. This answers the same question once, at load.
    ///
    pub fn unplaced(&self, layout: &crate::bundle_code::BundleLayout<'_>) -> Vec<PlaceId> {
        self.steps()
            .filter(|s| s.kernel != ForwardKernel::Decode)
            .map(|s| s.tensor)
            .filter(|id| layout.place(*id).is_none())
            .collect()
    }
}

/// The [`host_tape`] operands for `steps` — every host kernel uploads its
/// output; the device step transfers nothing (its inputs are already up, and
/// its logits come back through the launcher's own return).
///
/// [`host_tape`]: scratchy_subtile::host_tape
pub fn operands(steps: &[ForwardStep]) -> impl Iterator<Item = Operand> + '_ {
    steps.iter().map(|s| match s.kernel {
        ForwardKernel::Decode => Operand::resident(TensorId(0)),
        _ => Operand {
            // Every forward operand is an `Act`, so the neutral `TensorId` handle is exactly
            // its tid — no synthetic (which would not be distinguishable by tid alone) ever
            // reaches the host.
            tensor: TensorId(s.tensor.tid()),
            transfer: Transfer::ToDevice,
        },
    })
}

/// The tape: a host step per producer, then the device step.
pub fn tape_steps<'a>(
    steps: &'a [ForwardStep],
    ops: &'a [Operand],
) -> impl Iterator<Item = Step<'a>> + 'a {
    steps.iter().enumerate().map(move |(i, s)| match s.kernel {
        ForwardKernel::Decode => Step {
            kernel: KernelId(i as u32),
            site: Site::Device,
            inputs: &[],
            outputs: &[],
        },
        _ => Step {
            kernel: KernelId(i as u32),
            site: Site::Host,
            inputs: &[],
            outputs: &ops[i..i + 1],
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A single-class rotary table for the shape below — a const so the `&'static` slices can
    /// borrow it (a literal in place is a dropped temporary).
    const KIND: crate::wiring::RotaryKind = crate::wiring::RotaryKind::Default {
        head_dim: 64,
        theta_bits: 1_232_348_160, // f32::to_bits(1e6), spelled as bits: const-evaluable.
    };

    /// A granite-shaped step: 4 pages of 4 slots, 2 kv heads, a 3-row bundle walking every block.
    /// The reserved sentinels, as every real wiring's step carries them — window 0's tids in the
    /// card stagers and the placements ARE these.
    const STEP: crate::wiring::PagedStep = crate::wiring::PagedStep {
        view: crate::wiring::ContextPages::new(std::num::NonZeroU32::MIN.saturating_add(3)),
        pages: crate::pool_pages::PoolPages::of_nonzero(
            std::num::NonZeroU32::MIN.saturating_add(3),
        ),
        page_slots: 4,
        heads: crate::wiring::HeadGeometry::new(
            crate::wiring::QueryHeads::new(2),
            crate::wiring::KvHeads::new(2),
            crate::wiring::HeadDim::new(64),
            crate::wiring::RotDim::new(64),
            crate::wiring::BlockSize::new(16),
        ),
        walk: crate::paged_step::WalkBlocks::new(std::num::NonZeroU32::MIN.saturating_add(3)),
        paged_rows: crate::paged_step::PagedRows::Sequence,
        // One request of the graph's 3 rows — the mint's own spelling, const: each `None` arm is
        // a fixture bug the const panic names (const panic takes a literal, so the messages are).
        extent: match crate::wiring::QueryExtent::of_baked_rung(
            match crate::wiring::RungWidth::of_baked_rows(3) {
                ::core::option::Option::Some(w) => w,
                ::core::option::Option::None => {
                    ::core::panic!("the fixture's three rows are a baked width")
                }
            },
            crate::wiring::RungCap::ONE,
        ) {
            ::core::option::Option::Some(e) => e,
            ::core::option::Option::None => {
                ::core::panic!("the fixture's three rows by one request name a rung")
            }
        },
        // The fixture's op is causal — its mask states no window — and it is the tape's only
        // class, so its tids are the sentinels.
        window: None,
        class: crate::wiring::AttnClass::FIRST,
    };

    fn shape() -> ForwardShape {
        ForwardShape {
            rows: 3,
            embed_src: 0,
            cos_srcs: &[(5, 64, KIND), (7, 64, KIND)],
            // hd 64: a lane-factor class, so its table is the plain one.
            sin_srcs: &[
                (6, 64, KIND, crate::wiring::SinTable::Plain),
                (8, 64, KIND, crate::wiring::SinTable::Plain),
            ],
            paged: vec![STEP],
            phase: ForwardPhase::Prefill {
                stopped: StoppedEnd::SkipsSuffix,
            },
        }
    }

    /// Everything a forward of `shape()` reads, with the step's tables `card` (one set per
    /// class; the fixture's tape has one).
    /// The zero-row table a fixture whose tape reads no embedding row shares — the same
    /// constructor every table takes, over zero bytes.
    fn no_embed() -> &'static EmbedTable {
        static NONE: std::sync::OnceLock<EmbedTable> = std::sync::OnceLock::new();
        NONE.get_or_init(|| {
            EmbedTable::new(
                crate::allocator::HostBytes::Owned(Vec::new()),
                scratchy_tensors::DType::F32,
                64,
            )
        })
    }

    fn inputs<'a>(card: Option<&'a [crate::paged_step::CardSources<'a>]>) -> ForwardInputs<'a> {
        ForwardInputs {
            hidden: 64,
            embed_table: no_embed(),
            tokens: &[],
            chain_seeds: None,
            positions: &[],
            stick_major: true,
            paged: card,
        }
    }

    fn staged<'a>(
        kernel: ForwardKernel,
        tid: u32,
        inp: &ForwardInputs<'a>,
    ) -> Result<Staged<'a>, String> {
        let shape = shape();
        let step = shape
            .steps()
            .find(|s| s.kernel == kernel && s.tensor == PlaceId::Act(tid))
            .expect("the paged shape carries the step");
        kernel_values(&step, &shape, inp, &mut Vec::new())
    }

    /// ⭐⭐⭐ THE TAPE'S TABLES ARE THE CARD STEP'S — `paged_step::card_step_sources`, the bytes the
    /// card's placements hold. The index tables arrive as INTEGER words, the mask as values.
    #[test]
    fn the_paged_steps_are_the_card_steps_tables() {
        let rows = crate::paged_step::StepRows::new(3, 9, 3).expect("three rows is three rows");
        let crate::wiring::StepKind::Sequence(step) = STEP.kind() else {
            panic!("the fixture is a sequence's step");
        };
        let card = crate::paged_step::card_step_sources(
            &step,
            &[crate::paged_step::RequestStep {
                blocks: &[
                    crate::paged_step::PoolPage::of_block(2),
                    crate::paged_step::PoolPage::of_block(0),
                    crate::paged_step::PoolPage::NULL,
                ],
                rows,
            }],
        )
        .expect("staged");
        let cards = [card];
        let inp = inputs(Some(&cards));
        for t in [STEP.page_table(), STEP.write_rows(), STEP.query_rows()] {
            match staged(ForwardKernel::Paged, t, &inp).expect("a table") {
                Staged::I32(w) => {
                    let mut got = vec![0u8; w.byte_len()];
                    w.write(&mut got);
                    assert_eq!(Some(got), cards[0].words(t).map(|c| c.to_bytes()), "t{t}");
                }
                _ => panic!("t{t}: an index table staged as anything but int32 words"),
            }
        }
        match staged(ForwardKernel::Paged, STEP.mask(), &inp).expect("a mask stack") {
            Staged::Table(t) => assert_eq!(filled(&t), filled(&cards[0].masks[0].1)),
            _ => panic!("a mask stack is a value table in the card's own fp16"),
        }
        // The pool's statics are staged at load, so the tape has no step for them.
        assert!(shape().steps().all(|s| {
            s.tensor != PlaceId::Act(STEP.kv_row_pool())
                && s.tensor != PlaceId::Act(STEP.int32_zero())
        }));
    }

    /// A card table's bytes, as [`fill_card`] writes them into a shadow slot.
    fn filled(t: &dyn CardTable) -> Vec<u8> {
        let mut b = vec![0u8; 2 * card_elems(t.layout())];
        fill_card(t, &mut b, &mut Vec::new());
        b
    }

    /// The narrowing the bind used to run over a host kernel's f32 table — the bytes a table filled
    /// in the card's own format must equal.
    fn narrowed(v: &[f32]) -> Vec<u8> {
        let mut b = vec![0u8; 2 * v.len()];
        crate::sen_convert::f32_to_sen_bytes(v, &mut b);
        b
    }

    /// ⭐ THE TABLE'S ROWS ARE THE WHOLE-TABLE WIDENING'S ROWS — at every dtype the loader can
    /// hand over, a row read through the provenance door is byte-identical to widening the
    /// whole table and slicing the row out of it: the per-row door composes the SAME widening
    /// and the SAME narrowing, never a second statement of either.
    #[test]
    fn embed_table_rows_are_the_widening_rows() {
        let h = 64usize;
        let vals: Vec<f32> = (0..7 * h).map(|i| (i as f32 * 0.11).sin() * 2.0).collect();
        for dt in [
            scratchy_tensors::DType::F32,
            scratchy_tensors::DType::BF16,
            scratchy_tensors::DType::F16,
        ] {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|v| match dt {
                    scratchy_tensors::DType::F32 => v.to_le_bytes().to_vec(),
                    scratchy_tensors::DType::BF16 => {
                        half::bf16::from_f32(*v).to_le_bytes().to_vec()
                    }
                    _ => half::f16::from_f32(*v).to_le_bytes().to_vec(),
                })
                .collect();
            let whole = crate::manifest::bytes_to_f32(&bytes, dt);
            let table = EmbedTable::new(crate::allocator::HostBytes::Owned(bytes), dt, h);
            for t in [0usize, 3, 6] {
                let mut row = vec![0.0f32; h];
                table.f32_row(t, &mut row);
                assert_eq!(row, whole[t * h..(t + 1) * h], "f32 row {t} at {dt:?}");
                let mut sen = vec![crate::sen_convert::SenF16::default(); h];
                table.sen_row(t, &mut sen);
                let mut want = vec![crate::sen_convert::SenF16::default(); h];
                crate::sen_convert::f32_to_sen_slice(&whole[t * h..(t + 1) * h], &mut want);
                assert_eq!(sen, want, "sen row {t} at {dt:?}");
            }
        }
    }

    /// ⭐ THE EMBED-ROW AND ROTARY TABLES ARE THE f32 TABLES' NARROWING, BYTE FOR BYTE — each card
    /// writes them in its own fp16 from their row laws, and the bytes are exactly what narrowing the
    /// f32 tables the tape used to build (the rows gathered / the class's row tiled, stick-scattered)
    /// writes: at one row and past it, a row past the tokens zero, at both staged layouts.
    #[test]
    fn the_host_kernels_tables_are_the_f32_tables_narrowed() {
        let h = 128usize;
        let embed: Vec<f32> = (0..5 * h).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        // The table over the SAME f32 rows, at their on-disk dtype — the row doors
        // must read what the whole-table widening read, byte for byte.
        let mut embed_le = Vec::with_capacity(embed.len() * 4);
        for v in &embed {
            embed_le.extend_from_slice(&v.to_le_bytes());
        }
        let table = EmbedTable::new(
            crate::allocator::HostBytes::Owned(embed_le),
            scratchy_tensors::DType::F32,
            h,
        );
        let tokens = [3usize, 0, 4];
        let positions = [7u32, 8, 9];
        // A signed table whose head width spans TWO of the source's 64-wide heads: its second
        // stick's sign falls on every other head, so a writer that signs by the column within a
        // head, rather than within the row, fails here.
        const SIGNED: crate::wiring::BakedSinTable =
            crate::wiring::SinTable::Signed(crate::wiring::SignedSin::baked(
                crate::wiring::HeadWidth::of_whole_sticks(128),
                &[crate::wiring::RotSign::Plus, crate::wiring::RotSign::Minus],
            ));
        // A head whose pairs span three sticks (the writer narrows a head a stick at a time), and a
        // proportional head whose pairs past its rotated dims pass through.
        const WIDE: crate::wiring::RotaryKind = crate::wiring::RotaryKind::Default {
            head_dim: 384,
            theta_bits: 1_232_348_160,
        };
        const PROPORTIONAL: crate::wiring::RotaryKind = crate::wiring::RotaryKind::Proportional {
            head_dim: 512,
            theta_bits: 1_232_348_160,
            rotated: 128,
        };
        for (rows, stick_major) in [(1usize, true), (3, true), (4, true), (3, false)] {
            let sh = ForwardShape {
                rows,
                cos_srcs: &[
                    (5, 128, KIND),
                    (7, 64, KIND),
                    (10, 768, WIDE),
                    (11, 1024, PROPORTIONAL),
                ],
                sin_srcs: &[
                    (6, 128, KIND, crate::wiring::SinTable::Plain),
                    (8, 64, KIND, crate::wiring::SinTable::Plain),
                    (9, 256, KIND, SIGNED),
                    (12, 768, WIDE, SIGNED),
                    (13, 1024, PROPORTIONAL, SIGNED),
                ],
                ..shape()
            };
            let inp = ForwardInputs {
                hidden: h,
                embed_table: &table,
                tokens: &tokens,
                positions: &[positions[0], positions[1], positions[2], 10],
                stick_major,
                ..inputs(None)
            };
            let lay = |cols: usize, v: Vec<f32>| {
                if stick_major {
                    stick_scatter(rows, cols, &v)
                } else {
                    v
                }
            };
            for st in sh.steps() {
                let want: Vec<f32> = match st.kernel {
                    ForwardKernel::EmbedRow => {
                        let mut emb = vec![0.0f32; rows * h];
                        for (r, &t) in tokens.iter().enumerate().take(rows) {
                            emb[r * h..(r + 1) * h].copy_from_slice(&embed[t * h..(t + 1) * h]);
                        }
                        lay(h, emb)
                    }
                    ForwardKernel::Cos(i) | ForwardKernel::Sin(i) => {
                        let cos = matches!(st.kernel, ForwardKernel::Cos(_));
                        let (w, kind, table) = if cos {
                            let (_, w, kind) = sh.cos_srcs[i];
                            (w, kind, crate::wiring::SinTable::Plain)
                        } else {
                            let (_, w, kind, table) = sh.sin_srcs[i];
                            (w, kind, table)
                        };
                        let w = w as usize;
                        let mut col = vec![0.0f32; rows * w];
                        for r in 0..rows {
                            let (c, s) = crate::manifest::rope_cos_sin_kind(inp.positions[r], kind);
                            let row = &mut col[r * w..(r + 1) * w];
                            row.copy_from_slice(&tile_rotary_row(
                                if cos { &c } else { &s },
                                w,
                                kind.head_dim() as usize,
                            ));
                            table.sign_heads(row);
                        }
                        lay(w, col)
                    }
                    _ => continue,
                };
                match kernel_values(&st, &sh, &inp, &mut Vec::new()).expect("a host kernel's table")
                {
                    Staged::Table(t) => assert_eq!(
                        filled(&t),
                        narrowed(&want),
                        "{:?} at {rows} row(s), stick-major {stick_major}",
                        st.kernel
                    ),
                    _ => panic!("{:?} is a table in the card's own fp16", st.kernel),
                }
            }
        }
    }

    /// ⛔⛔⛔ A PAGED STEP WITH NO BLOCKS IS A REFUSAL — asserted, because the alternative reads
    /// page 0 for every block: an unstaged page table is zero, and page 0 is a real page.
    #[test]
    fn a_paged_step_with_no_blocks_refuses_rather_than_reading_page_zero() {
        let inp = inputs(None);
        for t in [
            STEP.page_table(),
            STEP.mask(),
            STEP.write_rows(),
            STEP.query_rows(),
        ] {
            match staged(ForwardKernel::Paged, t, &inp) {
                Err(e) => assert!(e.contains("page 0 is a REAL page"), "t{t}: {e}"),
                Ok(_) => panic!("t{t} staged with no blocks"),
            }
        }
    }

    /// A decode batch's tape stages the batch's own tables, never one sequence's.
    #[test]
    fn a_decode_batch_stages_its_own_tables() {
        let batch = ForwardShape {
            paged: vec![crate::wiring::PagedStep {
                paged_rows: crate::paged_step::PagedRows::Batch,
                ..STEP
            }],
            ..shape()
        };
        let tids: Vec<PlaceId> = batch
            .steps()
            .filter(|s| s.kernel == ForwardKernel::Paged)
            .map(|s| s.tensor)
            .collect();
        for t in [
            STEP.rep_rows(),
            STEP.chunk_pages(),
            STEP.chunk_masks(),
            STEP.write_rows(),
        ] {
            assert!(tids.contains(&PlaceId::Act(t)), "t{t}");
        }
        for t in [STEP.page_table(), STEP.mask(), STEP.query_rows()] {
            assert!(!tids.contains(&PlaceId::Act(t)), "t{t}");
        }
    }

    /// ⭐ THE ORDER IS THE CONTRACT. A forward binds the embedding row, then
    /// rotary, then masks, then constants, then the K-split init, and only then
    /// launches. Pinned as a sequence because the order is the one thing a
    /// hand-written bind block gets to be sloppy about and a tape cannot.
    #[test]
    fn a_forward_binds_then_launches_exactly_once() {
        let kinds: Vec<ForwardKernel> = shape().steps().map(|x| x.kernel).collect();
        assert_eq!(
            kinds,
            vec![
                ForwardKernel::EmbedRow,
                ForwardKernel::Cos(0),
                ForwardKernel::Cos(1),
                ForwardKernel::Sin(0),
                ForwardKernel::Sin(1),
                ForwardKernel::Paged,
                ForwardKernel::Paged,
                ForwardKernel::Paged,
                ForwardKernel::Paged,
                ForwardKernel::Decode,
            ]
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|&&k| k == ForwardKernel::Decode)
                .count(),
            1,
            "exactly one device launch per forward"
        );
        assert_eq!(
            kinds.last().copied(),
            Some(ForwardKernel::Decode),
            "the launch is LAST — every bind precedes it"
        );
    }

    /// A bundle that states no paged step reads none of its tables, so the steps do not exist.
    /// That is the shape a runtime `if let Some(..)` guard had: a bake fact deciding whether a bind
    /// happens. On a tape it decides whether a STEP EXISTS.
    #[test]
    fn a_bake_fact_removes_the_step_rather_than_branching() {
        let mut sh = shape();
        sh.paged = Vec::new();
        let kinds: Vec<ForwardKernel> = sh.steps().map(|x| x.kernel).collect();
        assert!(!kinds.contains(&ForwardKernel::Paged));
        assert_eq!(kinds.last(), Some(&ForwardKernel::Decode));
    }

    /// Every host step uploads its own output; the device step moves nothing.
    #[test]
    fn host_steps_upload_and_the_device_step_does_not() {
        let s: Vec<ForwardStep> = shape().steps().collect();
        let ops: Vec<Operand> = operands(&s).collect();
        let tape: Vec<Step<'_>> = tape_steps(&s, &ops).collect();
        for (st, fs) in tape.iter().zip(&s) {
            match fs.kernel {
                ForwardKernel::Decode => {
                    assert_eq!(st.site, Site::Device);
                    assert!(st.outputs.is_empty(), "the launch uploads nothing");
                }
                _ => {
                    assert_eq!(st.site, Site::Host);
                    assert_eq!(st.outputs.len(), 1);
                    assert_eq!(st.outputs[0].transfer, Transfer::ToDevice);
                }
            }
        }
    }

    /// ⭐⭐ A TAPE THAT BINDS A TENSOR THE BAKE DID NOT PLACE IS CAUGHT AT LOAD. This is the
    /// check that would have caught the K-split merge-init zero: the worker bound
    /// `t{KSPLIT_ZERO_TID}_fp32` for years and the emitter named that tid NOWHERE, so the bind
    /// matched no placement and the executor's name-keyed lookup silently skipped it.
    #[test]
    fn a_step_whose_tensor_was_never_placed_is_reported() {
        use crate::bundle_code::{BundleLayout, FlitOffset, Placement};
        let sh = ForwardShape { rows: 1, ..shape() };
        let bound: Vec<PlaceId> = sh
            .steps()
            .filter(|s| s.kernel != ForwardKernel::Decode)
            .map(|s| s.tensor)
            .collect();
        let place = |id: PlaceId| Placement {
            id,
            segment: 0,
            bank: 0,
            offset: FlitOffset::mint(0),
            size: 64,
            is_logits: false,
        };
        // Everything placed ⇒ nothing unplaced.
        let full = BundleLayout {
            places: bound.iter().map(|id| place(*id)).collect::<Vec<_>>().into(),
            ..BundleLayout::default()
        };
        assert!(
            sh.unplaced(&full).is_empty(),
            "all bound tensors are placed"
        );

        // Drop ONE placement — the tape's bind for it now has nowhere to land.
        let missing = bound[1];
        let holey = BundleLayout {
            places: bound
                .iter()
                .filter(|id| **id != missing)
                .map(|id| place(*id))
                .collect::<Vec<_>>()
                .into(),
            ..BundleLayout::default()
        };
        assert_eq!(sh.unplaced(&holey), vec![missing]);
    }

    /// ⭐⭐⭐ THE TAPE STAGES THE LAUNCH'S ROWS, NOT THE BUNDLE'S CAPACITY.
    ///
    /// A decode step fills ONE row. The bundle it launches into is baked to HOLD many — granite's
    /// decode bundle holds 96. Taking `rows` from the bundle ("it already knows") staged 96 rows
    /// of embedding and 96 rotary rows on every decode step, into buffers one row is read from. The card stopped responding, and no host-side check said anything.
    ///
    /// `stick_scatter` is why this is silent rather than a length error: it is a PERMUTATION, so
    /// `rows * width` elements go in and `rows * width` come out. Ninety-six times too many of
    /// them, in a layout nothing rejects.
    #[test]
    fn a_decode_step_stages_one_row_not_the_bundles_capacity() {
        let one = ForwardShape { rows: 1, ..shape() };
        let many = ForwardShape {
            rows: 96,
            ..shape()
        };
        // The STEPS are identical — only the volume each fills differs, which is exactly why
        // taking the wrong number produced no structural complaint.
        let kinds =
            |s: &ForwardShape| -> Vec<ForwardKernel> { s.steps().map(|x| x.kernel).collect() };
        assert_eq!(
            kinds(&one),
            kinds(&many),
            "the step list does not depend on rows"
        );
        // ⛔ The BYTES do. 96 rows of a 64-wide rotary source is 96x the buffer.
        assert_eq!(stick_scatter(1, 64, &vec![0.0; 64]).len(), 64);
        assert_eq!(stick_scatter(96, 64, &vec![0.0; 96 * 64]).len(), 96 * 64);
    }

    /// ⭐ NO TWO STEPS BIND THE SAME TENSOR — which is what makes the play ORDER a free choice.
    /// The two binders pushed their activations in different orders (decode did prefix before
    /// causal, prefill the reverse) and both were correct only because every bind targets a
    /// distinct placement. A duplicate would make last-write-wins the real semantics, and the
    /// tape would silently pick a winner by step order.
    #[test]
    fn every_step_binds_a_distinct_tensor() {
        let sh = ForwardShape { rows: 8, ..shape() };
        let mut seen = std::collections::BTreeSet::new();
        for st in sh.steps() {
            if st.kernel == ForwardKernel::Decode {
                continue;
            }
            assert!(
                seen.insert(st.tensor),
                "{:?} re-binds {:?}",
                st.kernel,
                st.tensor
            );
        }
    }

    /// ⭐⭐ THE LEMMA THE TWO BINDERS REST ON. Decode stages row-major, prefill stick-scattered;
    /// they are the same bytes at one row, so a single row-parameterised tape can serve both and
    /// the decode path is not a separately-maintained convention. Fail-first: change the `rows*64`
    /// term to a constant `64` and this still passes (rows==1), which is why the multi-row case
    /// below is asserted too — the identity must hold at 1 and must NOT be assumed past it.
    /// ⭐⭐ THEY ARE THE SAME BYTES EXACTLY WHILE THE LAYOUTS COINCIDE — the one predicate
    /// (`sdsc_abstract::row_major_is_stick_major`) both this lemma and the chained head's leg-4
    /// elision (`embed_row_gather`, #603) rest on, so the two cannot drift: decode's row-major
    /// staging and the stick-scattered read agree exactly while it holds, and the door's
    /// relayout leg exists exactly when it does not (a derived layout fact, never a width
    /// branch). The identity-at-one-row cases below are its `rows == 1` arm; the multi-row
    /// test below them is its failure.
    #[test]
    fn stick_scatter_is_the_identity_at_one_row() {
        let src: Vec<f32> = (0..256).map(|i| i as f32).collect();
        assert_eq!(stick_scatter(1, 256, &src), src, "one row: no scatter");
        for w in [64usize, 128, 512, 2048] {
            let x: Vec<f32> = (0..w).map(|i| (i * 7 % 13) as f32).collect();
            assert_eq!(stick_scatter(1, w, &x), x, "width {w}");
            assert!(
                ktir_superdsc::sdsc_abstract::row_major_is_stick_major(1, w),
                "one row coincides at every width"
            );
        }
        // One stick's worth of columns coincides at EVERY row count — the predicate's other arm.
        for r in [1usize, 2, 4, 8] {
            assert!(
                ktir_superdsc::sdsc_abstract::row_major_is_stick_major(r, 64),
                "one-stick columns coincide at every row count"
            );
        }
    }

    /// And past one row it is genuinely a scatter — otherwise the lemma above would be vacuous.
    #[test]
    fn stick_scatter_moves_elements_once_there_is_more_than_one_row() {
        let (rows, width) = (2usize, 128usize);
        let src: Vec<f32> = (0..rows * width).map(|i| i as f32).collect();
        let got = stick_scatter(rows, width, &src);
        assert_ne!(got, src, "two rows must interleave");
        assert!(
            !ktir_superdsc::sdsc_abstract::row_major_is_stick_major(rows, width),
            "past the coincidence the row-major staging is NOT the scattered bytes — the \
             chained head's leg 4 exists exactly here"
        );
        // Row 1, column 64 → stick 1, so (1)*(2*64) + 1*64 + 0 = 192.
        assert_eq!(got[192], src[width + 64]);
        // Every element still appears exactly once.
        let mut a = got.clone();
        let mut b = src.clone();
        a.sort_by(f32::total_cmp);
        b.sort_by(f32::total_cmp);
        assert_eq!(a, b, "a scatter is a permutation");
    }

    /// ⭐ EVERY OPERAND A FORWARD BINDS IS AN `Act`. This is what lets the neutral `TensorId`
    /// handle be the tid: a `Synth` shares its `of` tid with the tensor it derives from, so if
    /// one could reach the host the mapping would collide. Nothing here may be synthetic.
    #[test]
    fn every_bound_operand_is_a_real_tensor_never_a_synthetic() {
        for st in shape().steps() {
            assert!(
                matches!(st.tensor, PlaceId::Act(_)),
                "{:?} binds {:?}, which is device-internal",
                st.kernel,
                st.tensor
            );
        }
    }
}
