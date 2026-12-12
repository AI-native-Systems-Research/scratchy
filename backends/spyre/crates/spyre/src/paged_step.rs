// SPDX-License-Identifier: Apache-2.0
//! THE PAGED STEP'S HOST STAGING — spyre-inference's own attention operands one forward of a paged
//! bundle reads besides the pools ([`PagedStep`]), built from a request's KV blocks and the step's
//! positions as their builder builds them (`SpyreAttentionMetadataBuilder.build`,
//! `_build_query_row_tables`, `SpyreHeadMajorAttentionImpl.kv_write_index` / `_kv_row_pool`,
//! spyre-inference 297fc48):
//!
//! * the PAGE INDEX TABLE `[walk, INT32_ELEMS_PER_STICK]` int32 — `page_index_tables_cpu`:
//!   `table[:, 0] = block_table[s, anchor..anchor + walk]` (the walk's own blocks — see the anchor
//!   law below), the rest of each row zero. Blocks past the request's own are the block table's own
//!   zero padding; their tiles are fully masked;
//! * the MASK STACK `[walk, rows, page_slots]` — `attention_mask_stacks`: 0 where a query row may
//!   attend the key, `finfo(f16).min` where it may not: past the sequence (`kv_pos < seq_len`),
//!   past the row's causal limit `context_len + q_pos`, and before a windowed row's window opens
//!   (`kv_pos >= pos - window + 1`), a padded row clamped to the last real one. A windowed walk
//!   anchors at the earliest query's reach ([`first_active`], the reference's `first_active`), so its
//!   trips read the window's blocks however long the context;
//! * the KV WRITE INDEX — `kv_write_index`: one `[rows]` index per kv head, one after another, head
//!   `h` of the token at [`PagedStep::cache_row`] — the folded-cache row law's one statement;
//! * the QUERY ROW INDEX `[rows]` int32 — `_build_query_row_tables`: the sequence's rows of the
//!   query. A forward here is one sequence whose padded rows already repeat its last real row (the
//!   worker's pad law), so its rows are `0..rows` in order;
//! * `kv_row_pool` `[pages, nkvh, 1]` int32 — `_kv_row_pool`: every page's folded-cache rows
//!   `page · nkvh + kv`, read by the decode kernel alone.
//!
//! A DECODE BATCH — one token of each of several sequences, `batched_decode_head_major` — reads its
//! own operands instead, built as the builder's decode-batch precomputes (`spyre_attn.py:892-967`)
//! in the tiled walk's layout (`_mirror_batched_decode_indices`): [`batch_sources`].
//!
//! ONE statement with two readers — the worker every step, and the bake's numeric gate once per
//! gated bundle — so the gate checks exactly the bytes the worker stages.

use crate::wiring::{BatchStep, PagedStep, SequenceStep, StepKind};

/// The page walk's laws, where the bake and the worker that state a bundle's walk reach them: the
/// page size, a rung's walk ([`walk_pages`]) and the rungs a pool is walked by ([`walk_buckets`],
/// or [`chunk_walk_buckets`] for a solo prompt-chunk family).
pub use scratchy_triton_splice::{
    BatchChunking, PagedRows, SchedulerBlockTokens, WalkBlocks, chunk_walk_buckets, walk_buckets,
    walk_pages, window_walk_blocks,
};

/// `finfo(float16).min` — spyre-inference's masked additive value: finite, so a fully-masked tile's
/// row maximum stays finite and its weights vanish under the running maximum.
pub const MASKED: f32 = -65504.0;

/// spyre-inference's `_NULL_SLOT` (`attn_layer.py`): where a padded token's KV write lands — slot 0
/// of the null page, which no request holds (vLLM's block pool keeps block 0 out of every
/// allocation; [`page_of_block`] keeps it out of the scheduler's here).
pub const NULL_SLOT: usize = 0;

/// A page of the KV pool. Minted only by [`Self::of_block`] (scheduler block `b` is page `b + 1`)
/// and [`Self::NULL`]: page 0 is the null page ([`NULL_SLOT`]), held back from the scheduler
/// ([`PagedStep::host_blocks`]).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PoolPage(u32);

impl PoolPage {
    /// The null page — where a padded row's KV write lands, held by no request.
    pub const NULL: PoolPage = PoolPage(0);

    /// The page scheduler block `b` lives on.
    pub const fn of_block(b: u32) -> PoolPage {
        PoolPage(b + 1)
    }

    /// The page's index in the pool.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// ⭐ A REQUEST'S PAGES — its scheduler block table, every block as its [`PoolPage`], in order. THE
/// ONE mapping of a block table onto the pool: every front that stages a request's step (the card's
/// prompt chunks and decode steps, the emulator's) reads its pages through this. An iterator, so a
/// decode step lays its rows' pages into the buffers the steps before it grew.
pub fn request_pages(block_table: &[usize]) -> impl Iterator<Item = PoolPage> + '_ {
    block_table.iter().map(|&b| PoolPage::of_block(b as u32))
}

/// The pool one device region holds, in token slots: the model's context where it fits in one
/// segment ([`scratchy_spyre_bundle::MAX_SEGMENT_BYTES`] at `kv_slot_bytes` a slot), otherwise the
/// most whole pages that do. `None` when not one page fits.
pub fn pool_slots(context_slots: u32, kv_slot_bytes: u64) -> Option<std::num::NonZeroU32> {
    let fit = scratchy_spyre_bundle::MAX_SEGMENT_BYTES / kv_slot_bytes.max(1);
    let fit_pages =
        u32::try_from(fit / u64::from(SchedulerBlockTokens::REFERENCE.get())).unwrap_or(u32::MAX);
    let slots = context_slots.min(fit_pages.saturating_mul(SchedulerBlockTokens::REFERENCE.get()));
    std::num::NonZeroU32::new(slots)
}

/// The rows of one forward: `real` tokens at positions `start..start + real`, in a chunk
/// [`width`](Self::width) wide — the rung's own row count, which `real` never exceeds: the mint
/// refuses it. A row past the real ones repeats the last real token ([`Self::live`]'s law), so
/// its forward, its mask and its KV write are the last real token's.
///
/// One step's rows: `real` rows from `start` in a chunk `width` rows wide. The mint refuses zero
/// rows and `real > width`. The pad law is the type's: [`Self::live`] delegates to
/// [`ktir_superdsc::sdsc_abstract::ChunkRows::row_logical_pos`] (Kani-pinned), and every front
/// reads it here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRows {
    start: usize,
    chunk: ktir_superdsc::sdsc_abstract::ChunkRows,
    real: std::num::NonZeroUsize,
}

impl StepRows {
    /// Declare `real` rows of a chunk `width` wide from `start`. `None` for a staging the type
    /// refuses: a chunk of zero rows, a step of zero real rows, or `real` rows in a narrower
    /// chunk — each a broken staging the caller names at its own door.
    pub fn new(width: usize, start: usize, real: usize) -> Option<StepRows> {
        let chunk = ktir_superdsc::sdsc_abstract::ChunkRows::chunk(
            u32::try_from(width)
                .ok()
                .and_then(std::num::NonZeroU32::new)?,
        );
        let real = std::num::NonZeroUsize::new(real)?;
        if real.get() > chunk.count().get() as usize {
            return None;
        }
        Some(StepRows { start, chunk, real })
    }

    /// One row at `start` — the literal-row mint, `const` so no `expect` stands where the value
    /// is a literal. `NonZeroUsize::MIN` is 1, the count one row is.
    pub const fn one_at(start: usize) -> StepRows {
        StepRows {
            start,
            chunk: ktir_superdsc::sdsc_abstract::ChunkRows::chunk(std::num::NonZeroU32::MIN),
            real: std::num::NonZeroUsize::MIN,
        }
    }

    /// ⭐ THE PAD LAW — the live row row `r` reads its token, its rope and its write from:
    /// [`ChunkRows::row_logical_pos`]'s, the one statement, never re-derived. A row past the
    /// real ones carries the last real row's values.
    pub fn live(&self, r: usize) -> usize {
        self.chunk.row_logical_pos(r, self.real.get())
    }

    /// The last real row — [`Self::live`]'s bound, the row every pad row reads.
    pub fn last_live(&self) -> usize {
        self.real.get() - 1
    }

    /// The sequence position row `r` carries.
    pub fn pos(&self, r: usize) -> usize {
        self.start + self.live(r)
    }

    /// The chunk's width — the rung's row count the rows are staged against.
    pub fn width(&self) -> usize {
        self.chunk.count().get() as usize
    }

    /// The real-row count — a count for arithmetic only (totals, seed widths), never a law to
    /// re-derive from: the law is [`Self::live`].
    pub fn real(&self) -> usize {
        self.real.get()
    }

    /// The step's first position.
    pub fn start(&self) -> usize {
        self.start
    }

    /// One past the last position this step reaches — the KV length after its write.
    pub fn end(&self) -> usize {
        self.start + self.real.get()
    }
}

/// Why a step cannot be staged against a pool.
#[derive(Debug)]
pub struct PagedStepError(String);

impl PagedStepError {
    /// The error that says `v`.
    pub fn new(v: String) -> Self {
        Self(v)
    }

    /// What it says.
    pub fn get(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for PagedStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The blocks a step reads and writes must exist: every position below `rows.end()` has a block,
/// and every block is a page of the pool. The rows' own width — that they are no wider than the
/// window they are staged against — is a fact of [`StepRows`]'s mint, not a check here.
fn check(step: &PagedStep, blocks: &[PoolPage], rows: &StepRows) -> Result<(), PagedStepError> {
    let slots = step.page_slots as usize;
    let need = rows.end().div_ceil(slots);
    if blocks.len() < need {
        return Err(PagedStepError::new(format!(
            "positions up to {} need {need} block(s) of {slots} slots; the request holds {}",
            rows.end(),
            blocks.len()
        )));
    }
    if need > step.pages.get() as usize {
        return Err(PagedStepError(format!(
            "positions up to {} need {need} block(s); the pool holds {} page(s)",
            rows.end(),
            step.pages.get()
        )));
    }
    // The attention reads only the blocks its walk covers, so a step whose span exceeds the
    // walk's reach would attend without its keys. A causal step's span is its whole end — the
    // law it has always been; a windowed step's is its window's sweep, whatever its position.
    let span = step.span(rows);
    if span > step.reach() {
        return Err(PagedStepError(format!(
            "positions up to {} sweep a {}-position span — past this bundle's {}-position reach \
             (its attention walks {} block(s))",
            rows.end(),
            span,
            step.reach(),
            step.walk.get()
        )));
    }
    if let Some(p) = blocks
        .iter()
        .map(|p| p.get())
        .find(|&p| p >= step.pages.get())
    {
        return Err(PagedStepError(format!(
            "block page {p} is past the pool's {} page(s)",
            step.pages.get()
        )));
    }
    Ok(())
}

/// `INT32_ELEMS_PER_STICK` — a page index table row's width.
pub const INT32_ELEMS_PER_STICK: usize =
    <ktir_superdsc::superdsc_opspec::SenUint32 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
        as usize;

/// ⭐ THE QUERY'S REACH — the earliest position the query at `pos` attends: every position for a
/// causal op; the last `window` positions (its own included) for one whose mask states a window.
/// The reference's per-query `window_start` (`(abs_q_pos - W + 1).clamp(min=0)`), the one law the
/// mask stack's cutoffs and the walk's anchor both read — never re-derived.
fn window_start(step: &PagedStep, pos: usize) -> usize {
    reach_start(step.window, pos)
}

/// [`window_start`]'s law over the window alone — what a [`CausalStack`] carries of its step.
fn reach_start(window: Option<std::num::NonZeroU32>, pos: usize) -> usize {
    match window {
        None => 0,
        Some(w) => pos.saturating_sub(w.get() as usize - 1),
    }
}

/// The block a query at `pos` anchors its walk at: the block holding [`window_start`] (block 0 for
/// a causal op). Read by [`first_active`] and by [`batch_sources`] per sequence.
fn anchor_of(step: &PagedStep, pos: usize) -> usize {
    window_start(step, pos) / step.page_slots as usize
}

/// ⭐ THE WALK'S ANCHOR — the block the walk's trip 0 reads: [`anchor_of`] the step's EARLIEST
/// query (`rows.start` — never the latest's, so a prompt chunk's early queries keep their
/// in-window blocks; the reference's `first_active`). The mask stack's frame, the page table's
/// rows and the walk check read this.
pub fn first_active(step: &PagedStep, rows: &StepRows) -> usize {
    anchor_of(step, rows.start)
}

/// ⭐ THE MASK CELL — the additive mask value of the query at `pos` against the key at absolute
/// position `kv`: 0 inside the query's reach (at or before `pos`, at or after [`window_start`] at
/// it), [`MASKED`] everywhere else. THE ONE statement of the mask's value law: the sequence stack
/// ([`mask_stack`]) and the decode batch's chunk masks ([`batch_sources`]) both read it.
fn mask_cell(step: &PagedStep, pos: usize, kv: usize) -> f32 {
    if reach(step.window, pos).contains(&kv) {
        0.0
    } else {
        MASKED
    }
}

/// The keys the query at `pos` attends: `[window_start, pos]` — the one statement of the mask's
/// reach, read by [`mask_cell`] and, as a run of each line, by [`CausalStack`].
fn reach(window: Option<std::num::NonZeroU32>, pos: usize) -> std::ops::RangeInclusive<usize> {
    reach_start(window, pos)..=pos
}

/// The page index table: the walk's blocks from the anchor — `block_table[s, anchor..anchor +
/// walk]`, the block table's own zeros (the null page) past the request's blocks — in the step's
/// [`PageTableForm`]. A causal walk anchors at block 0, so its rows are the blocks from 0 as they
/// always were.
pub fn page_table(
    step: &PagedStep,
    blocks: &[PoolPage],
    rows: &StepRows,
) -> Result<Vec<i32>, PagedStepError> {
    check(step, blocks, rows)?;
    let anchor = first_active(step, rows);
    Ok(PageTableForm::of(step).rows(|b| blocks.get(anchor + b).map_or(0, |p| p.get())))
}

/// ⭐ THE PAGE INDEX TABLE'S FORM — minted once from the step's walk in trips
/// ([`PagedStep::trip_walk`]): the one statement of the table's rows, its shape and its card bytes,
/// which every stager reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageTableForm {
    /// One block a trip — spyre-inference's own `[walk, INT32_ELEMS_PER_STICK]`, row `i` holding
    /// block `i`'s page at column 0, held on the card one word a trip.
    Block { walk: WalkBlocks },
    /// Several blocks a trip: `[trips, nkvh · blocks]`, trip `i`'s entry `h · blocks + j` the folded
    /// cache's row `page(i · blocks + j) · nkvh + h` — kv head `h` of the trip's block `j`, so a
    /// head's pages are its run of the trip's one gather — held on the card a row a trip.
    Trip {
        walk: scratchy_triton_splice::TripWalk,
        nkvh: crate::wiring::KvHeads,
    },
}

impl PageTableForm {
    /// The step's form.
    pub const fn of(step: &PagedStep) -> PageTableForm {
        let walk = step.trip_walk();
        if walk.blocks() == 1 {
            PageTableForm::Block { walk: step.walk }
        } else {
            PageTableForm::Trip {
                walk,
                nkvh: step.nkvh(),
            }
        }
    }

    /// The logical table's `[rows, cols]`.
    pub const fn shape(self) -> [usize; 2] {
        match self {
            PageTableForm::Block { walk } => [walk.get() as usize, INT32_ELEMS_PER_STICK],
            PageTableForm::Trip { walk, nkvh } => [
                walk.trips() as usize,
                nkvh.get() as usize * walk.blocks() as usize,
            ],
        }
    }

    /// The logical table over the walk's blocks, `page(b)` block `b`'s page (the null page, 0, past
    /// a request's own — every block of an empty window's).
    fn rows(self, page: impl Fn(usize) -> u32) -> Vec<i32> {
        match self {
            PageTableForm::Block { walk } => {
                let mut t = vec![0i32; walk.get() as usize * INT32_ELEMS_PER_STICK];
                for b in 0..walk.get() as usize {
                    t[b * INT32_ELEMS_PER_STICK] = page(b) as i32;
                }
                t
            }
            PageTableForm::Trip { walk, nkvh } => {
                let (j, kv) = (walk.blocks() as usize, nkvh.get() as usize);
                (0..walk.trips() as usize)
                    .flat_map(|i| (0..kv).flat_map(move |h| (0..j).map(move |jj| (i * j + jj, h))))
                    .map(|(b, h)| (page(b) as usize * kv + h) as i32)
                    .collect()
            }
        }
    }

    /// The card's bytes of the logical table `logical`, a trip's row `step` B from the last.
    fn card(self, logical: &[u8], step: usize) -> Vec<u8> {
        match self {
            // ONE WORD PER TRIP — the logical row's first word (its page id, little-endian).
            PageTableForm::Block { walk } => {
                let walk = walk.get() as usize;
                let mut card = vec![0u8; walk * step];
                for i in 0..walk {
                    let src = i * INT32_ELEMS_PER_STICK * 4;
                    if src + 4 <= logical.len() {
                        card[i * step..i * step + 4].copy_from_slice(&logical[src..src + 4]);
                    }
                }
                card
            }
            // The whole `[nkvh · blocks]` row of gather entries, as a decode batch's chunk ids.
            PageTableForm::Trip { .. } => pitched(logical, self.shape()[1], step),
        }
    }
}

/// The mask stack `[walk, q, page_slots]`: tile `i` column `c` keyed by the absolute position
/// `(anchor + i) · page_slots + c`, 0 inside the row's reach, [`MASKED`] elsewhere. `q` is one
/// request's rows.
pub fn mask_stack(step: &PagedStep, rows: &StepRows) -> Vec<f32> {
    mask_stack_of(step, step.rows() as usize, rows)
}

fn mask_stack_of(step: &PagedStep, q: usize, rows: &StepRows) -> Vec<f32> {
    CausalStack::of(step, q, Some(*rows)).values()
}

/// One request's mask stack as its law: line `i · q + r` is row `r`'s tile of trip `i`, column `c`
/// at `kv = anchor · page_slots + i · slots + c`, `slots` the trip's keys (its
/// [`PagedStep::trip_walk`] pages side by side): 0 where `window_start(pos(r)) ≤ kv ≤ pos(r)`,
/// [`MASKED`] elsewhere; `rows: None` (an empty packed slot) attends nothing.
///
/// Stated as each line's ATTENDED RUN ([`Self::attended`]) — the one law the gate's f32 stack
/// ([`mask_stack`], [`Self::values`]) and the card's SEN169 table
/// ([`crate::forward_tape::CardTable`]) both read, so the card fills a prompt chunk's millions of
/// mask values as at most three runs a line and no f32 stack is built for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalStack {
    /// The walk's trips.
    trips: usize,
    q: usize,
    /// A trip's keys: its pages' slots side by side.
    slots: usize,
    window: Option<std::num::NonZeroU32>,
    /// The walk's first key: its first active block's first slot.
    first_key: usize,
    rows: Option<StepRows>,
}

impl CausalStack {
    /// The stack `step` walks for `q` rows of one request (`None`: an empty window's).
    pub fn of(step: &PagedStep, q: usize, rows: Option<StepRows>) -> CausalStack {
        let (page_slots, trip) = (step.page_slots as usize, step.trip_walk());
        CausalStack {
            trips: trip.trips() as usize,
            q,
            slots: trip.blocks() as usize * page_slots,
            window: step.window,
            first_key: rows.as_ref().map_or(0, |rows| first_active(step, rows)) * page_slots,
            rows,
        }
    }

    fn lines(&self) -> usize {
        self.trips * self.q
    }

    /// The columns of line `line` its row attends — every column `c` whose absolute position
    /// `kv = first_key + i · slots + c` lies in the row's reach `[reach_start, pos]`, which is one
    /// run of the line.
    fn attended(&self, line: usize) -> std::ops::Range<usize> {
        let Some(rows) = self.rows else {
            return 0..0;
        };
        let (i, r) = (line / self.q, line % self.q);
        let keys = reach(self.window, rows.pos(r));
        let base = self.first_key + i * self.slots;
        let hi = (keys.end() + 1).saturating_sub(base).min(self.slots);
        let lo = keys.start().saturating_sub(base).min(hi);
        lo..hi
    }

    /// The stack's values, row-major `[walk · q, page_slots]` — the gate's and the host's form.
    pub fn values(&self) -> Vec<f32> {
        let mut m = Vec::with_capacity(self.lines() * self.slots);
        for line in 0..self.lines() {
            let run = self.attended(line);
            m.extend(std::iter::repeat_n(MASKED, run.start));
            m.extend(std::iter::repeat_n(0.0, run.len()));
            m.extend(std::iter::repeat_n(MASKED, self.slots - run.end));
        }
        m
    }
}

impl crate::forward_tape::CardTable for CausalStack {
    fn layout(&self) -> ktir_superdsc::sdsc_abstract::StickLayout {
        crate::forward_tape::card_layout(self.lines(), self.slots)
    }
    fn sen_row(&self, line: usize, row: &mut [crate::sen_convert::SenF16]) {
        use crate::sen_convert::f32_to_sen;
        let run = self.attended(line);
        row[..run.start].fill(f32_to_sen(MASKED));
        row[run.clone()].fill(f32_to_sen(0.0));
        row[run.end..].fill(f32_to_sen(MASKED));
    }
}

/// The KV write index: one `[rows]` index per kv head, one after another — head `h` of row `r`'s
/// token at [`PagedStep::cache_row`], at the row's position.
pub fn write_rows(
    step: &PagedStep,
    blocks: &[PoolPage],
    rows: &StepRows,
) -> Result<Vec<i32>, PagedStepError> {
    check(step, blocks, rows)?;
    let (nkvh, q) = (step.nkvh().get() as usize, step.rows() as usize);
    let mut w = Vec::with_capacity(nkvh * q);
    for h in 0..nkvh {
        for r in 0..q {
            w.push(step.cache_row(blocks, rows.pos(r), h) as i32);
        }
    }
    Ok(w)
}

/// ⭐ A QUERY ROW INDEX THAT IS CONSECUTIVE BY CONSTRUCTION. The prefill kernel under Triton's
/// 8-row scatter floor reads and writes its rows as the one tile at `query_row_index[0]`
/// (`page_attn_head_major_prefill.py`, `out_tile.store([first, 0], attn)`), which is the rows the
/// index names only when they are consecutive. The only ways to make one are [`Self::of`] — the
/// forward's rows in order from 0 — and [`Self::of_request`] — one request's window of a packed
/// rung, in order from its first row — so the kernel's assumption is a property of the type, not
/// a comment (#1038).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryRowIndex {
    first: u32,
    rows: u32,
}

impl QueryRowIndex {
    /// The forward's `rows` query rows, `0..rows`, in order.
    pub const fn of(step: &PagedStep) -> Self {
        Self {
            first: 0,
            rows: step.rows(),
        }
    }

    /// ⭐ REQUEST `r`'s WINDOW of a packed rung — `r·w .. r·w + w` in order, `w` the extent's
    /// per-request width: the rung's graph rows ARE its requests' windows in order (request `r`
    /// owns rows `r·w..r·w+w`, the row its answer comes back from), so the kernel's one-tile
    /// scatter serves each request's rows exactly as it served one sequence's. `r` comes from the
    /// stager's own `0..requests` walk over the capacity's slots, so the window is in range by
    /// construction; at one request (`r = 0`, `w = rows`) this is [`Self::of`].
    pub const fn of_request(step: &PagedStep, r: u32) -> Self {
        let w = step.extent.per_request().get();
        Self {
            first: r * w,
            rows: w,
        }
    }

    /// The staged words: `first, first + 1, …, first + rows - 1`.
    pub fn words(self) -> Vec<i32> {
        (self.first..self.first + self.rows)
            .map(|v| v as i32)
            .collect()
    }
}

/// The query row index: the forward's `rows` query rows, in order ([`QueryRowIndex`]).
pub fn query_rows(step: &PagedStep) -> Vec<i32> {
    QueryRowIndex::of(step).words()
}

/// `kv_row_pool`: `[pages, nkvh, 1]`, page `p`'s kv head `kv` at folded-cache row `p · nkvh + kv`.
pub fn kv_row_pool(step: &PagedStep) -> Vec<i32> {
    (0..(step.pages.get() * step.nkvh().get()) as i32).collect()
}

/// One step's sources, each at its tid and its shape — the ONE spelling both stagers bind: the
/// mask stacks as f16-channel values (one per window, see [`StepSources::masks`]), and the
/// int32 tables as little-endian words (their views are int32, so they ride the typed channel).
/// `kv_row_pool` rides only where the decode kernel reads it
/// ([`PagedStep::reads_kv_row_pool`]).
pub struct StepSources {
    /// ⭐ EVERY MASK THE STEP STAGES, ONE PER WINDOW — a packed prefill stages one mask stack
    /// per request at its own window tid; every other step stages exactly one. The list is the
    /// one spelling (the card's [`CardSources::masks`] is its transform); a one-mask step is a
    /// one-entry list.
    pub masks: Vec<(u32, Vec<f32>, Vec<usize>)>,
    pub int32: Vec<(u32, Vec<u8>, Vec<usize>)>,
}

/// A sequence step's sources for its launch's requests, the one logical law ([`card_step_sources`]
/// is its card transform). Request `r` stages at its own window tids
/// ([`scratchy_triton_splice::paged_window_of_class`]; window 0's are the step's sentinels): its
/// page table from its anchor, its mask stack, and its query rows `r·w .. r·w+w`. The KV write
/// index is one head-major table over the graph's rows, row `r·w + j` at request `r`'s own cache
/// slot.
///
/// Empty slots (fewer requests than the rung packs) stage as no request's: page table at the null
/// page, fully [`MASKED`] stack, writes to [`NULL_SLOT`]. At one request every table is the
/// one-sequence bytes.
pub fn step_sources(
    step: &SequenceStep,
    reqs: &[RequestStep<'_>],
) -> Result<StepSources, PagedStepError> {
    let (stacks, int32) = step_tables(step, reqs)?;
    // `[trips · w, trip blocks · page_slots]`: a trip's tiles side by side ([`CausalStack`]).
    let trip = step.trip_walk();
    let shape = vec![
        trip.trips() as usize * step.extent.per_request().get() as usize,
        trip.blocks() as usize * step.page_slots as usize,
    ];
    let masks = stacks
        .into_iter()
        .map(|(tid, stack)| (tid, stack.values(), shape.clone()))
        .collect();
    Ok(StepSources { masks, int32 })
}

/// The int32 tables a sequence step stages, a word table at its tid with its shape.
type WordTables = Vec<(u32, Vec<u8>, Vec<usize>)>;

/// [`step_sources`]'s tables with every window's mask stack as its LAW ([`CausalStack`]) — the
/// one core the logical stager (which narrows the stacks to values) and the card stager (which
/// hands the card the law, building no f32 stack) both read.
fn step_tables(
    step: &SequenceStep,
    reqs: &[RequestStep<'_>],
) -> Result<(Vec<(u32, CausalStack)>, WordTables), PagedStepError> {
    let (w, cap) = (
        step.extent.per_request().get() as usize,
        step.extent.requests().get() as usize,
    );
    if reqs.is_empty() || reqs.len() > cap {
        return Err(PagedStepError(format!(
            "a step of {} live request(s) in a rung that packs {cap}",
            reqs.len()
        )));
    }
    for (r, req) in reqs.iter().enumerate() {
        check(step, req.blocks, &req.rows)
            .map_err(|e| PagedStepError(format!("request {r}: {}", e.0)))?;
    }
    let nkvh = step.nkvh().get() as usize;
    let form = PageTableForm::of(step);
    // ⭐ THE WINDOW FAMILY — one window per request the rung packs, window `r`'s three tables
    // at its own tids, each exactly the one-request size.
    let mut masks = Vec::with_capacity(cap);
    let mut int32 = Vec::with_capacity(cap * 2 + 1);
    for r in 0..cap {
        let tid = |table: scratchy_triton_splice::WindowTable| {
            scratchy_triton_splice::paged_window_of_class(step.class.index(), r as u32, table)
        };
        // THE PAGE INDEX TABLE — request `r`'s page ids, one trip's a row; an empty window's
        // blocks are all page 0, the null page.
        let table = match reqs.get(r) {
            Some(req) => page_table(step, req.blocks, &req.rows)?,
            None => form.rows(|_| 0),
        };
        // THE MASK STACK — request `r`'s stack over its own rows, or the fully-masked tile of
        // an empty window.
        let mask = CausalStack::of(step, w, reqs.get(r).map(|req| req.rows));
        // THE QUERY ROW INDEX — window `r`'s consecutive rows, live or empty (the graph's rows
        // are real however many requests ride the launch, and the seat clamps a pad row to its
        // request's last real one).
        let query = QueryRowIndex::of_request(step, r as u32).words();
        use scratchy_triton_splice::WindowTable as W;
        int32.push((tid(W::PageTable), le_words(table), form.shape().to_vec()));
        int32.push((tid(W::QueryRows), le_words(query), vec![w]));
        masks.push((tid(W::Mask), mask));
    }
    // ⭐ THE KV WRITE INDEX — packed over the graph's rows, head-major (see this fn's doc).
    let mut write: Vec<i32> = Vec::with_capacity(nkvh * cap * w);
    for h in 0..nkvh {
        for r in 0..cap {
            match reqs.get(r) {
                Some(req) => {
                    for j in 0..w {
                        write.push(step.cache_row(req.blocks, req.rows.pos(j), h) as i32);
                    }
                }
                None => write.extend(std::iter::repeat_n(step.null_cache_row(h) as i32, w)),
            }
        }
    }
    int32.push((step.write_rows(), le_words(write), vec![nkvh * cap * w]));
    if step.reads_kv_row_pool() {
        int32.push((
            step.kv_row_pool(),
            le_words(kv_row_pool(step)),
            vec![step.pages.get() as usize, nkvh],
        ));
        // The add identity the chained index's run copy reads on the card.
        let run = ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as usize;
        int32.push((step.int32_zero(), le_words(vec![0; run]), vec![1, run]));
    }
    Ok((masks, int32))
}

/// One sequence of a decode batch: its KV blocks, and the position of the one token this step
/// decodes (its context before the step).
#[derive(Clone, Copy, Debug)]
pub struct BatchSeq<'a> {
    pub blocks: &'a [PoolPage],
    pub pos: usize,
}

/// A decode batch's sources: `rep_row_ids` `[E · P]`, `chunk_page_ids` `[C, E · P]` and
/// `mask_by_chunk` `[C, J, B, 1, 1, page_slots]` (`E = J · B`, `P` the chunking's
/// `rows_per_page`), and the KV write index of each sequence's token —
/// `SpyreAttentionMetadataBuilder.build`'s decode-batch precomputes:
///
/// * the query rows are the sequences' own, `0..n`, a padded sequence's row 0, repeated once per block
///   slot (`query_row_ids.repeat(blocks_per_chunk)`);
/// * the page ids are each sequence's blocks down the block-slot axis, zero past them;
/// * both index tables as the kernel gathers: entry `e`'s row `a` at `e · P + a` holding
///   `x · P + a` — at `P = 1` theirs as they are; at `P = nkvh` (a chunk under Triton's gather
///   floor in pages) folded by kv head, the per-sequence decode kernel's `kv_row_pool` form, which
///   their batched builder never stages ([`BatchChunking`]);
/// * the mask is 0 inside each sequence's one-query reach (at or before its position, at or after
///   its window opens) and `finfo(f16).min` elsewhere, a padded sequence's block 0 `finfo.min` so
///   its softmax stays finite; one row per (block slot, sequence), read by every kv head through
///   the kernel's broadcast. Each sequence anchors at its own reach.
///
/// A padded row's KV write lands on [`NULL_SLOT`], as spyre-inference's padded tokens' do: its
/// attention reads page 0 under the padded sequence's mask and answers nothing anyone reads, so what
/// it writes must reach no request's page.
pub fn batch_sources(
    step: &BatchStep,
    seqs: &[BatchSeq<'_>],
) -> Result<StepSources, PagedStepError> {
    let t = BatchTables::of(*step, seqs)?;
    let words = |w: BatchWords| {
        let mut bytes = vec![0u8; t.logical_words(w) * 4];
        for (k, d) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *d = t.word(w, k).to_le_bytes();
        }
        bytes
    };
    let (rows, cols) = t.mask_shape();
    let mask = (0..rows * cols)
        .map(|k| t.mask_value(k / cols, k % cols))
        .collect();
    Ok(StepSources {
        masks: vec![(step.chunk_masks(), mask, vec![rows, cols])],
        int32: BatchWords::ALL
            .into_iter()
            .map(|w| (t.tid(w), words(w), vec![t.logical_words(w)]))
            .collect(),
    })
}

/// ⭐ A DECODE BATCH'S STEP TABLES, AS THEIR LAW — the batch's step and its sequences, checked once
/// ([`Self::of`]), from which every table is a function of its index: the chunk masks a value
/// table ([`Self::mask_value`]), the folded query rows, the chunk page ids and the KV write index
/// word tables ([`Self::word`]). [`batch_sources`] materializes them for the logical stagers; the
/// card writes them straight into its stage ([`CardMask::Batch`], [`CardWords::Batch`]), so a
/// decode step builds no table on the way.
///
/// ⛔ THE LIVE SEQUENCES ARE ROWS `0..n`, THE PADDING `n..b`. The kernel stores its output as the
/// first `b` rows of `out`, row `s` sequence `s`'s (`out[:num_seqs].copy_(attn)`), and the worker
/// reads sequence `s`'s token from launch slot `s`; this staging is what makes the two the same
/// rows — the query rows name sequence `s` at row `s` and a pad row as row 0 (#1038).
#[derive(Clone, Copy, Debug)]
pub struct BatchTables<'a> {
    step: BatchStep,
    seqs: &'a [BatchSeq<'a>],
}

/// Which of a decode batch's word tables ([`BatchTables::word`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BatchWords {
    /// `query_row_ids` repeated once per block slot, folded: entry `j · B + s`.
    RepRows,
    /// `block_ids_padded` `[C·J, B]`, folded: row `i`, column `s` = sequence `s`'s block `i`.
    ChunkPages,
    /// One token per real row at its position, head-major; a padded row at the null slot.
    WriteRows,
}

impl BatchWords {
    /// Every word table a decode batch stages, in its staging order.
    pub const ALL: [BatchWords; 3] = [
        BatchWords::RepRows,
        BatchWords::ChunkPages,
        BatchWords::WriteRows,
    ];
}

impl<'a> BatchTables<'a> {
    /// The batch's tables over `seqs` — refused when the batch does not fit its bundle, a sequence
    /// touches more blocks than the bundle walks or holds fewer than its position needs, or names
    /// a page past the pool.
    pub fn of(step: BatchStep, seqs: &'a [BatchSeq<'a>]) -> Result<Self, PagedStepError> {
        let t = Self { step, seqs };
        let (b, n) = (t.b(), seqs.len());
        if n == 0 || n > b {
            return Err(PagedStepError(format!(
                "a decode batch of {n} sequence(s) in a {b}-sequence bundle"
            )));
        }
        for (s, q) in seqs.iter().enumerate() {
            let (anchor, touched) = t.span(q);
            let need = (q.pos + 1).div_ceil(t.slots());
            if touched > step.walk.get() as usize || q.blocks.len() < need {
                return Err(PagedStepError(format!(
                    "sequence {s} at position {} touches {touched} block(s) from its anchor \
                     {anchor}; it holds {} and the bundle walks {}",
                    q.pos,
                    q.blocks.len(),
                    step.walk.get()
                )));
            }
            if let Some(p) = q.blocks[..need]
                .iter()
                .map(|p| p.get())
                .find(|&p| p >= step.pages.get())
            {
                return Err(PagedStepError(format!(
                    "sequence {s}: block page {p} is past the pool's {} page(s)",
                    step.pages.get()
                )));
            }
        }
        Ok(t)
    }

    fn b(&self) -> usize {
        self.step.rows() as usize
    }

    fn slots(&self) -> usize {
        self.step.page_slots as usize
    }

    /// `C · J` — the block slots of every chunk.
    fn padded(&self) -> usize {
        let c = self.step.chunking();
        c.num_chunks as usize * c.blocks_per_chunk as usize
    }

    /// Each entry as the `rows_per_page` rows `x · rows_per_page + a` the kernel gathers by.
    fn per(&self) -> usize {
        self.step.chunking().rows_per_page as usize
    }

    /// ⭐ A SEQUENCE'S OWN SPAN, in blocks — from [`anchor_of`] its one query to its position:
    /// every block it holds for a causal sequence, the window's sweep for a windowed one, whatever
    /// the position. The check and every table read this one statement.
    fn span(&self, q: &BatchSeq<'_>) -> (usize, usize) {
        let anchor = anchor_of(&self.step, q.pos);
        (anchor, q.pos / self.slots() - anchor + 1)
    }

    /// The chunk masks' `[C·J·B, slots]`.
    pub fn mask_shape(&self) -> (usize, usize) {
        (self.padded() * self.b(), self.slots())
    }

    /// ⭐ THE CHUNK MASKS `[C·J, B, slots]` — row `i·B + s` is sequence `s`'s block slot `i`, read
    /// by every kv head through the kernel's broadcast, so staged once, not once per kv head.
    /// `-inf` as theirs is filled (`spyre_attn.py:1123`): a block slot past every touched one
    /// contributes zero, and a touched tile takes [`mask_cell`]'s values. A row past the batch is
    /// `-inf` in every block slot, so its softmax would be NaN: its block 0 is [`MASKED`] (theirs,
    /// `mask_bs_bb[n:, 0] = finfo.min`, `spyre_attn.py:1138`).
    pub fn mask_value(&self, row: usize, col: usize) -> f32 {
        let (i, s) = (row / self.b(), row % self.b());
        match self.seqs.get(s) {
            Some(q) => {
                let (anchor, touched) = self.span(q);
                if i < touched {
                    mask_cell(&self.step, q.pos, (anchor + i) * self.slots() + col)
                } else {
                    f32::NEG_INFINITY
                }
            }
            None if i == 0 => MASKED,
            None => f32::NEG_INFINITY,
        }
    }

    /// The tid table `w` stages at.
    pub fn tid(&self, w: BatchWords) -> u32 {
        match w {
            BatchWords::RepRows => self.step.rep_rows(),
            BatchWords::ChunkPages => self.step.chunk_pages(),
            BatchWords::WriteRows => self.step.write_rows(),
        }
    }

    /// Table `w`'s logical words.
    pub fn logical_words(&self, w: BatchWords) -> usize {
        let j = self.step.chunking().blocks_per_chunk as usize;
        match w {
            BatchWords::RepRows => j * self.b() * self.per(),
            BatchWords::ChunkPages => self.padded() * self.b() * self.per(),
            BatchWords::WriteRows => self.step.nkvh().get() as usize * self.b(),
        }
    }

    /// Word `k` of table `w`, logical order.
    pub fn word(&self, w: BatchWords, k: usize) -> i32 {
        let (b, per) = (self.b(), self.per());
        let fold = |v: usize| (v * per + k % per) as i32;
        match w {
            BatchWords::RepRows => {
                let s = (k / per) % b;
                fold(if s < self.seqs.len() { s } else { 0 })
            }
            BatchWords::ChunkPages => {
                let (i, s) = ((k / per) / b, (k / per) % b);
                // The sequence's walk anchors at its own query's reach and stages the blocks it
                // touches from there; the block slots past them stay the null page.
                fold(match self.seqs.get(s) {
                    Some(q) => {
                        let (anchor, touched) = self.span(q);
                        if i < touched {
                            q.blocks[anchor + i].get() as usize
                        } else {
                            0
                        }
                    }
                    None => 0,
                })
            }
            BatchWords::WriteRows => {
                let (h, r) = (k / b, k % b);
                (match self.seqs.get(r) {
                    Some(q) => self.step.cache_row(q.blocks, q.pos, h),
                    None => self.step.null_cache_row(h),
                }) as i32
            }
        }
    }

    /// The pitch table `w` is laid at on the card — the chunk page ids one chunk a trip at the
    /// card's walk step ([`pitched_at`]); every other table is its logical words, unpitched.
    fn card_pitch(&self, w: BatchWords) -> Option<(usize, usize)> {
        match w {
            BatchWords::ChunkPages => Some((
                self.step.chunking().index_rows() as usize,
                self.step.card_walk_step() as usize,
            )),
            BatchWords::RepRows | BatchWords::WriteRows => None,
        }
    }

    /// Table `w`'s bytes on the card.
    fn card_bytes(&self, w: BatchWords) -> usize {
        let words = self.logical_words(w);
        match self.card_pitch(w) {
            Some((row, step)) => pitched_len(words, row, step),
            None => words * 4,
        }
    }

    /// Lay table `w` into `dst`, exactly [`Self::card_bytes`] long.
    fn write_card(&self, w: BatchWords, dst: &mut [u8]) {
        let pitch = self.card_pitch(w);
        if pitch.is_some() {
            dst.fill(0);
        }
        for k in 0..self.logical_words(w) {
            let at = match pitch {
                Some((row, step)) => pitched_at(k, row, step),
                None => k * 4,
            };
            dst[at..at + 4].copy_from_slice(&self.word(w, k).to_le_bytes());
        }
    }
}

/// ⭐ ONE STEP ON THE CARD — the step's own operands ([`step_sources`], [`batch_sources`]) as the
/// card's placements hold them ([`PagedStep::card_placements`]): the mask as values the session
/// narrows to the card's fp16 at bind, laid stick-major ([`card_mask`]), and the int32 tables as
/// little-endian words, the index table a walk reads one row per trip laid at the walk's card step
/// ([`PagedStep::card_walk_step`], `loop_fold`'s pitched index table). `kv_row_pool` and the int32
/// zero are no step's: they are the same for every step of a pool, staged once at load
/// ([`card_statics`]).
/// ⭐ ONE MASK TABLE OF A CARD STEP — a prompt window's [`CausalStack`] (its law), or a decode
/// batch's chunk masks ([`BatchTables::mask_value`], its law), each written by the card in its own
/// fp16 row by row.
///
/// ⭐ THE MASK AS THE CARD READS IT is laid by [`crate::forward_tape::card_layout`]: stick-major over
/// the whole `[rows, page_slots]` stack, row `r`'s stick `s` at stick `s · rows + r` — the layout
/// the kernels address the stack in (a tile's second stick one plane of `rows` further on), and the
/// reason a trip's tile is [`PagedStep::card_walk_step`] further along every plane. One stick wide,
/// at 64-slot pages, it is the row-major stack byte for byte; at 128 slots the row-major stack read
/// stick-major handed every odd query row the next row's masked half — MEASURED on card, granite
/// 2b and 8b prompt-blind, the P·V rows of odd prompt positions all zero.
#[derive(Clone, Debug)]
pub enum CardMask<'a> {
    Causal(CausalStack),
    Batch(BatchTables<'a>),
}

impl CardMask<'_> {
    /// The table's values at its card layout — what the card's fp16 holds, before the narrowing.
    pub fn card_values(&self) -> Vec<f32> {
        let (rows, cols, v) = match self {
            CardMask::Causal(s) => (s.lines(), s.slots, s.values()),
            CardMask::Batch(t) => {
                let (rows, cols) = t.mask_shape();
                let v = (0..rows * cols)
                    .map(|k| t.mask_value(k / cols, k % cols))
                    .collect();
                (rows, cols, v)
            }
        };
        crate::forward_tape::stick_scatter(rows, cols, &v)
    }
}

impl crate::forward_tape::CardTable for CardMask<'_> {
    fn layout(&self) -> ktir_superdsc::sdsc_abstract::StickLayout {
        match self {
            CardMask::Causal(s) => s.layout(),
            CardMask::Batch(t) => {
                let (rows, cols) = t.mask_shape();
                crate::forward_tape::card_layout(rows, cols)
            }
        }
    }
    fn sen_row(&self, r: usize, row: &mut [crate::sen_convert::SenF16]) {
        match self {
            CardMask::Causal(s) => s.sen_row(r, row),
            CardMask::Batch(t) => {
                for (col, v) in row.iter_mut().enumerate() {
                    *v = crate::sen_convert::f32_to_sen(t.mask_value(r, col));
                }
            }
        }
    }
}

/// ⭐ ONE INDEX TABLE OF A CARD STEP — a sequence step's words, built ([`card_step_sources`]), or
/// one of a decode batch's word tables as its law ([`BatchTables::word`]), which the card writes
/// straight into its stage.
#[derive(Clone, Debug)]
pub enum CardWords<'a> {
    Bytes(Vec<u8>),
    Batch(BatchTables<'a>, BatchWords),
}

impl CardWords<'_> {
    /// The table's bytes as the card holds them.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; crate::forward_tape::WordTable::byte_len(self)];
        crate::forward_tape::WordTable::write(self, &mut b);
        b
    }
}

impl crate::forward_tape::WordTable for CardWords<'_> {
    fn byte_len(&self) -> usize {
        match self {
            CardWords::Bytes(b) => b.len(),
            CardWords::Batch(t, w) => t.card_bytes(*w),
        }
    }
    fn write(&self, dst: &mut [u8]) {
        match self {
            CardWords::Bytes(b) => dst.copy_from_slice(b),
            CardWords::Batch(t, w) => t.write_card(*w, dst),
        }
    }
}

#[derive(Default)]
pub struct CardSources<'a> {
    /// ⭐ EVERY MASK THE STEP STAGES, ONE PER TABLE — a packed prefill stages one mask stack per
    /// window at its own window tid; every other step stages exactly one. A single `(tid, values)`
    /// pair would be a second `mask` field the packed path grows around, so the list is the one
    /// spelling and a one-mask step is a one-entry list.
    pub masks: Vec<(u32, CardMask<'a>)>,
    pub int32: Vec<(u32, CardWords<'a>)>,
}

impl CardSources<'_> {
    /// These lists, emptied and re-lent at another borrow ([`crate::host_buf::relend`]): a
    /// launch's tables are gathered in the lists the launches before it grew.
    pub fn emptied<'b>(self) -> CardSources<'b> {
        CardSources {
            masks: crate::host_buf::relend(self.masks),
            int32: crate::host_buf::relend(self.int32),
        }
    }
}

impl<'a> CardSources<'a> {
    /// The int32 table staged at `tid`.
    pub fn words(&self, tid: u32) -> Option<&CardWords<'a>> {
        self.int32.iter().find(|(t, _)| *t == tid).map(|(_, w)| w)
    }
}

/// `logical`'s int32 words laid `row` a row, row `i` at byte `i · step` — an index table one row
/// per walk trip, at the card's walk step ([`pitched_at`]).
fn pitched(logical: &[u8], row: usize, step: usize) -> Vec<u8> {
    let words = logical.as_chunks::<4>().0;
    let mut out = vec![0u8; pitched_len(words.len(), row, step)];
    for (k, w) in words.iter().enumerate() {
        let at = pitched_at(k, row, step);
        out[at..at + 4].copy_from_slice(w);
    }
    out
}

/// ⭐ THE PITCH LAW — the byte logical word `k` of a table laid `row` words a trip sits at, the
/// trips `step` bytes apart; the bytes between a trip's words and the next trip are zero.
const fn pitched_at(k: usize, row: usize, step: usize) -> usize {
    (k / row) * step + (k % row) * 4
}

/// The bytes a pitched table of `words` logical words spans ([`pitched_at`]).
const fn pitched_len(words: usize, row: usize, step: usize) -> usize {
    words.div_ceil(row) * step
}

fn le_words(w: Vec<i32>) -> Vec<u8> {
    w.into_iter().flat_map(i32::to_le_bytes).collect()
}

/// ⭐ ONE REQUEST'S STEP — its KV blocks (as pool pages) and its rows of the forward. The card
/// stager ([`card_step_sources`]) takes the launch's requests as this list, dense from slot 0:
/// request `r`'s tables stage at window `r`'s own tids
/// ([`ktir_superdsc::reserved_tids::paged_window_tid`]), and the slots past the live ones (the
/// rung's capacity is the count, the launch's live requests the fill) stage the empty-slot laws —
/// an empty slot's writes reach no request's cache.
#[derive(Clone, Copy, Debug)]
pub struct RequestStep<'a> {
    pub blocks: &'a [PoolPage],
    pub rows: StepRows,
}

/// [`step_sources`] on the card: page tables a trip's row at the card's walk step
/// ([`PageTableForm`]), each mask stack as its law ([`CardMask::Causal`], written by the card in its
/// own fp16), word tables verbatim. The pool statics (`kv_row_pool`, the int32 zero) are staged once
/// at load ([`card_statics`]), never per step.
pub fn card_step_sources(
    step: &SequenceStep,
    reqs: &[RequestStep<'_>],
) -> Result<CardSources<'static>, PagedStepError> {
    let (stacks, logical_int32) = step_tables(step, reqs)?;
    let (form, cap) = (
        PageTableForm::of(step),
        step.extent.requests().get() as usize,
    );
    let trip = step.card_walk_step() as usize;
    // The window page-table tids — the one family the card pitches.
    let page_tables: std::collections::HashSet<u32> = (0..cap as u32)
        .map(|r| {
            scratchy_triton_splice::paged_window_of_class(
                step.class.index(),
                r,
                scratchy_triton_splice::WindowTable::PageTable,
            )
        })
        .collect();
    let int32 = logical_int32
        .into_iter()
        .filter(|(tid, ..)| *tid != step.kv_row_pool() && *tid != step.int32_zero())
        .map(|(tid, bytes, _)| {
            if !page_tables.contains(&tid) {
                return (tid, CardWords::Bytes(bytes));
            }
            (tid, CardWords::Bytes(form.card(&bytes, trip)))
        })
        .collect();
    // THE MASK STACKS — each window's law, which each card writes in its own fp16 (`CardTable`):
    // no f32 stack is built for the card.
    let masks = stacks
        .into_iter()
        .map(|(tid, stack)| (tid, CardMask::Causal(stack)))
        .collect();
    Ok(CardSources { masks, int32 })
}

/// [`batch_sources`] on the card: a decode batch's step as its law ([`BatchTables`]), its chunk
/// page ids one chunk per trip. Nothing is built: each card writes every table into its stage,
/// and the sources are listed in `lists`, the launch's own, re-lent ([`CardSources::emptied`]).
pub fn card_batch_sources<'a>(
    step: &BatchStep,
    seqs: &'a [BatchSeq<'a>],
    lists: CardSources<'_>,
) -> Result<CardSources<'a>, PagedStepError> {
    let t = BatchTables::of(*step, seqs)?;
    let mut card = lists.emptied();
    card.masks.push((step.chunk_masks(), CardMask::Batch(t)));
    card.int32.extend(
        BatchWords::ALL
            .into_iter()
            .map(|w| (t.tid(w), CardWords::Batch(t, w))),
    );
    Ok(card)
}

/// ⭐ ONE REQUEST'S STEP ON EITHER KIND OF BUNDLE — its prompt rows on a sequence bundle
/// ([`step_sources`]), or its one decode row on a decode bundle, which spyre-inference decodes with
/// the batched kernel at one sequence ([`batch_sources`] of the request alone: its sequence buckets
/// start at 1). The bundle states which it is ([`PagedStep::paged_rows`]); a decode bundle takes
/// one row of a request, its token at `rows.start`.
pub fn request_sources(
    step: &PagedStep,
    blocks: &[PoolPage],
    rows: &StepRows,
) -> Result<StepSources, PagedStepError> {
    match step.kind() {
        StepKind::Sequence(step) => step_sources(
            &step,
            &[RequestStep {
                blocks,
                rows: *rows,
            }],
        ),
        StepKind::Batch(step) if rows.real.get() == 1 => batch_sources(
            &step,
            &[BatchSeq {
                blocks,
                pos: rows.start,
            }],
        ),
        StepKind::Batch(_) => Err(PagedStepError(format!(
            "a decode bundle runs one row of a request, and this step asks for {} rows from {}",
            rows.real, rows.start
        ))),
    }
}

/// ⭐ THE POOL'S STATICS ON THE CARD — `kv_row_pool` at the card's run pitch (page `p`'s `nkvh` rows
/// in the first words of its [`INDEX_RUN_WORDS`] run: the run the decode walk's chained index copies
/// per page) and the int32 zero that copy adds to. The same for every step, so the session whose
/// bundles read them (the decode kernel's) stages them once, at load, where
/// [`PagedStep::card_placements`] puts them. Empty for a bundle whose attention reads no
/// `kv_row_pool`.
///
/// [`INDEX_RUN_WORDS`]: ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS
pub fn card_statics(step: &PagedStep) -> Result<Vec<(u32, Vec<u8>)>, PagedStepError> {
    if !step.reads_kv_row_pool() {
        return Ok(Vec::new());
    }
    let run = ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as usize;
    let nkvh = step.nkvh().get() as usize;
    if nkvh > run {
        return Err(PagedStepError::new(format!(
            "a page's {nkvh} kv-head rows do not fit its {run}-word index run"
        )));
    }
    let mut words = vec![0i32; step.pages.get() as usize * run];
    for (p, page) in kv_row_pool(step).chunks(nkvh).enumerate() {
        words[p * run..p * run + nkvh].copy_from_slice(page);
    }
    Ok(vec![
        (step.kv_row_pool(), le_words(words)),
        (step.int32_zero(), vec![0u8; run * 4]),
    ])
}

/// A pool holding token-major cache rows: row `t` of `cache` (`[·, nkvh · hd]`) laid into its page —
/// head `h` at pool row [`PagedStep::cache_row`] — for every `t < valid`; every other row zero. Returned as the pool's PREFIX through the last page a
/// row lands on (empty when `valid` is 0): a pool is the model's whole context, and the rows past
/// that page are the zeroed allocation the session already holds. The bake's numeric gate stages its
/// reference's cached keys this way, so the paged walk reads the very rows the reference attends.
pub fn pool_of_rows(
    step: &PagedStep,
    hd: usize,
    blocks: &[PoolPage],
    cache: &[f32],
    valid: usize,
) -> Result<Vec<f32>, PagedStepError> {
    let (slots, nkvh) = (step.page_slots as usize, step.nkvh().get() as usize);
    let width = nkvh * hd;
    if cache.len() < valid * width {
        return Err(PagedStepError::new(format!(
            "{valid} cached row(s) of {width} need {} values; the cache holds {}",
            valid * width,
            cache.len()
        )));
    }
    let need = valid.div_ceil(slots);
    if valid > step.capacity() || blocks.len() < need {
        return Err(PagedStepError::new(format!(
            "{valid} cached row(s) need {need} block(s) of a {}-slot pool; {} given",
            step.capacity(),
            blocks.len()
        )));
    }
    if let Some(p) = blocks[..need]
        .iter()
        .map(|p| p.get())
        .find(|&p| p >= step.pages.get())
    {
        return Err(PagedStepError(format!(
            "block page {p} is past the pool's {} page(s)",
            step.pages.get()
        )));
    }
    let pages = blocks[..need]
        .iter()
        .map(|p| p.get() as usize + 1)
        .max()
        .unwrap_or(0);
    let mut pool = vec![0f32; pages * slots * width];
    for t in 0..valid {
        for h in 0..nkvh {
            let dst = step.cache_row(blocks, t, h) * hd;
            let src = t * width + h * hd;
            pool[dst..dst + hd].copy_from_slice(&cache[src..src + hd]);
        }
    }
    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward_tape::CardTable;
    use scratchy_triton_splice::WindowTable as W;

    /// A fixture's walk of `n` blocks.
    fn wb(n: u32) -> WalkBlocks {
        WalkBlocks::new(nz32(n))
    }

    /// A fixture's pool of `n` pages.
    fn pool(n: u32) -> crate::pool_pages::PoolPages {
        crate::pool_pages::PoolPages::of_nonzero(nz32(n))
    }

    /// A sequence fixture's step, through the one mint ([`PagedStep::kind`]).
    fn seq(s: PagedStep) -> SequenceStep {
        match s.kind() {
            StepKind::Sequence(q) => q,
            StepKind::Batch(_) => panic!("the fixture is a sequence's step"),
        }
    }

    /// A decode-batch fixture's step, through the one mint ([`PagedStep::kind`]).
    fn bat(s: PagedStep) -> BatchStep {
        match s.kind() {
            StepKind::Batch(b) => b,
            StepKind::Sequence(_) => panic!("the fixture is a decode batch's step"),
        }
    }

    /// A fixture's pool pages, by page number — each minted through the type's own constructors:
    /// page 0 is [`PoolPage::NULL`], page `p` is the page of scheduler block `p − 1`.
    fn pages(numbers: &[u32]) -> Vec<PoolPage> {
        numbers
            .iter()
            .map(|&p| match p.checked_sub(1) {
                Some(b) => PoolPage::of_block(b),
                None => PoolPage::NULL,
            })
            .collect()
    }

    fn nz32(n: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(n).unwrap()
    }

    /// One request of a fixture's launch — `blocks` shared, `rows` its own.
    fn req(blocks: &[PoolPage], rows: StepRows) -> RequestStep<'_> {
        RequestStep { blocks, rows }
    }

    /// The extent pair a fixture's rows state — the mint's own spelling, `fn` so `expect` reads.
    /// The pair's held product must equal the fixture's `rows` (the mint's agreement, which
    /// [`crate::lower_subtile_tape_to_ktir::paged_step_of_ir`] checks on every real step).
    fn pair(per_request: u32, requests: u32) -> crate::wiring::QueryExtent {
        crate::wiring::QueryExtent::of_baked_rung(
            crate::wiring::RungWidth::of_baked_rows(per_request)
                .expect("the fixture's row count is nonzero"),
            crate::wiring::RungCap::of_baked_seqs(requests)
                .expect("the fixture's request count is nonzero"),
        )
        .expect("the fixture's rows fit a u32")
    }

    fn step() -> PagedStep {
        // Class 0, so the reserved sentinels (`PagedStep::tids`, `PagedStepTids::RESERVED`) — window
        // 0's tids in the card stagers and the placements ARE these, which is what keeps a packed
        // rung byte-identical at one request.
        PagedStep {
            view: crate::wiring::ContextPages::new(nz32(4)),
            pages: pool(4),
            page_slots: 4,
            // Two kv heads of one query head each, one stick a head: the fold's own floor law
            // (`BatchChunking::of`) leaves these fixtures at their kv-head cut.
            heads: crate::wiring::HeadGeometry::new(
                crate::wiring::QueryHeads::new(2),
                crate::wiring::KvHeads::new(2),
                crate::wiring::HeadDim::new(64),
                crate::wiring::RotDim::new(64),
                crate::wiring::BlockSize::new(16),
            ),
            walk: wb(4),
            paged_rows: PagedRows::Sequence,
            extent: pair(3, 1),
            // The fixture's op is causal — its mask states no window — and it is the tape's
            // only class, so its tids are the sentinels.
            window: None,
            class: crate::wiring::AttnClass::FIRST,
        }
    }

    /// A 4-sequence batch rung over a 16-page pool of 4-slot pages, walking 2 blocks: two real
    /// sequences (positions 5 and 2) and two padded rows, at the chunking `of(4, 2)` = J 2, C 1.
    fn batch() -> PagedStep {
        PagedStep {
            view: crate::wiring::ContextPages::new(nz32(16)),
            pages: pool(16),
            walk: wb(2),
            paged_rows: PagedRows::Batch,
            extent: pair(1, 4),
            ..step()
        }
    }

    /// ⭐ A RUNG'S SWEEP STAGES A WALK ONLY IN WHOLE PAGES OF THE VIEW — the law the bake mints
    /// every rung's per-class walk by (`PagedStep::staged_walk`): one page, several, the whole view,
    /// and each sweep's walk the pages it reaches; half a page, a zero sweep, or a sweep past the
    /// view is no walk, and no rung carries one.
    #[test]
    fn a_rung_sweep_stages_a_walk_in_whole_pages_of_the_view() {
        // `step()`: a 4-page view of 4-slot pages.
        let s = step();
        for (swept, walk) in [(4, 1), (8, 2), (12, 3), (16, 4)] {
            assert_eq!(s.staged_walk(swept), Some(wb(walk)), "sweep {swept}");
        }
        for swept in [0, 1, 6, 20, 32] {
            assert_eq!(s.staged_walk(swept), None, "sweep {swept}");
        }
    }

    /// The batch's operands are spyre-inference's: query rows `0..n` (a pad sequence's 0) repeated
    /// per block slot, page ids down the block-slot axis, and the mask -inf past a sequence's blocks,
    /// finfo.min past its position, a pad sequence's block 0 finfo.min.
    #[test]
    fn a_decode_batch_stages_spyre_inferences_metadata() {
        let s = batch();
        assert_eq!(
            s.batch(),
            Some(BatchChunking {
                seqs: 4,
                blocks_per_chunk: 2,
                num_chunks: 1,
                rows_per_page: 1
            })
        );
        let (a, b) = (pages(&[7, 3]), pages(&[9]));
        let src = batch_sources(
            &bat(s),
            &[
                BatchSeq { blocks: &a, pos: 5 },
                BatchSeq { blocks: &b, pos: 2 },
            ],
        )
        .expect("stages");
        let words = |t: u32| -> Vec<i32> {
            let (_, w, _) = src
                .int32
                .iter()
                .find(|(tid, ..)| *tid == t)
                .expect("staged");
            w.as_chunks::<4>()
                .0
                .iter()
                .map(|x| i32::from_le_bytes(*x))
                .collect()
        };
        assert_eq!(words(s.rep_rows()), vec![0, 1, 0, 0, 0, 1, 0, 0]);
        // `[C·J, B]`: slot 0 = (7, 9, 0, 0), slot 1 = (3, 0, 0, 0).
        assert_eq!(words(s.chunk_pages()), vec![7, 9, 0, 0, 3, 0, 0, 0]);
        // Row r's token, head h at ((page · 2 + h) · 4 + slot); the two padded rows at the null
        // slot, page 0.
        let w = words(s.write_rows());
        assert_eq!(&w[..4], &[3 * 8 + 1, 9 * 8 + 2, 0, 0]);
        assert_eq!(&w[4..], &[3 * 8 + 4 + 1, 9 * 8 + 4 + 2, 4, 4]);
        let (tid, m, shape) = &src.masks[0];
        // One row per (slot, sequence): every kv head reads it through the kernel's broadcast.
        assert_eq!((*tid, shape.clone()), (s.chunk_masks(), vec![2 * 4, 4]));
        // Element (slot i, sequence q, column c) at (i · 4 + q) · 4 + c.
        let at = |i: usize, q: usize| &m[(i * 4 + q) * 4..][..4];
        assert_eq!(at(0, 0), &[0.0; 4]);
        assert_eq!(at(1, 0), &[0.0, 0.0, MASKED, MASKED]);
        assert_eq!(at(0, 1), &[0.0, 0.0, 0.0, MASKED]);
        assert_eq!(at(1, 1), &[f32::NEG_INFINITY; 4]);
        assert_eq!(at(0, 2), &[MASKED; 4]);
        assert_eq!(at(1, 3), &[f32::NEG_INFINITY; 4]);
    }

    /// ⭐ A CHUNK UNDER TRITON'S GATHER FLOOR IN PAGES STAGES ITS TABLES FOLDED BY KV HEAD — two
    /// sequences of one block: spyre-inference's chunk is one block slot (2 pages), under the floor of
    /// 8, so each page is gathered as its 2 kv heads' rows, and only those 4 rows under the floor
    /// take a second, masked slot (`ceil(8 / (2 · 2))`). Entry `e`'s head `a` at `e · 2 + a` holds
    /// `x · 2 + a`, of its query row and of its page alike, on the host and in the card's pitched
    /// chunk row.
    #[test]
    fn a_chunk_under_the_gather_floor_stages_its_tables_by_kv_head() {
        let s = PagedStep {
            walk: wb(1),
            extent: pair(1, 2),
            ..batch()
        };
        let c = s.batch().unwrap();
        assert_eq!(
            (c.blocks_per_chunk, c.num_chunks, c.rows_per_page),
            (2, 1, 2)
        );
        let (a, b) = (pages(&[5]), pages(&[11]));
        let seqs = [
            BatchSeq { blocks: &a, pos: 2 },
            BatchSeq { blocks: &b, pos: 0 },
        ];
        let src = batch_sources(&bat(s), &seqs).expect("stages");
        let words = |t: u32| -> Vec<i32> {
            ints(
                &src.int32
                    .iter()
                    .find(|(tid, ..)| *tid == t)
                    .expect("staged")
                    .1,
            )
        };
        // Entries (slot 0: rows 0, 1; slot 1: rows 0, 1), each at `row · 2 + a`.
        assert_eq!(words(s.rep_rows()), vec![0, 1, 2, 3, 0, 1, 2, 3]);
        // Slot 0 pages (5, 11), slot 1 the padding's page 0, each at `page · 2 + a`.
        assert_eq!(words(s.chunk_pages()), vec![10, 11, 22, 23, 0, 1, 0, 1]);
        let card = card_batch_sources(&bat(s), &seqs, CardSources::default()).unwrap();
        let got = ints(card.words(s.chunk_pages()).unwrap());
        assert_eq!(got.len(), s.card_walk_step() as usize / 4);
        assert_eq!(&got[..8], &[10, 11, 22, 23, 0, 1, 0, 1]);
        assert!(got[8..].iter().all(|&v| v == 0));
        assert_eq!(
            s.card_placements()
                .find(|(t, ..)| *t == s.rep_rows())
                .map(|(.., bytes)| bytes),
            Some(u64::from(scratchy_triton_splice::INT32_STICK) * 4),
            "the folded query rows fit their one stick"
        );
    }

    /// ⭐ ONE REQUEST'S DECODE IS A DECODE BATCH OF ONE — spyre-inference's sequence buckets start at
    /// 1, so a decode bundle's one row stages the batched kernel's tables (the request alone, at its
    /// token's position), exactly what a batch of that one sequence stages; a prompt bundle stages
    /// the sequence's tables; and a decode bundle given several rows of one request refuses them.
    #[test]
    fn one_requests_decode_is_a_decode_batch_of_one() {
        let decode = PagedStep {
            paged_rows: PagedRows::Batch,
            extent: pair(1, 1),
            ..step()
        };
        let blocks = pages(&[2, 3]);
        let got = request_sources(&decode, &blocks, &StepRows::new(1, 5, 1).unwrap()).unwrap();
        let want = batch_sources(
            &bat(decode),
            &[BatchSeq {
                blocks: &blocks,
                pos: 5,
            }],
        )
        .unwrap();
        assert_eq!(got.int32, want.int32);
        assert_eq!(got.masks, want.masks);
        let tids: Vec<u32> = got.int32.iter().map(|(t, ..)| *t).collect();
        assert!(tids.contains(&decode.rep_rows()) && tids.contains(&decode.chunk_pages()));
        assert!(!tids.contains(&decode.page_table()) && !tids.contains(&decode.kv_row_pool()));
        let prompt = step();
        let rows = StepRows::new(3, 5, 2).unwrap();
        assert_eq!(
            request_sources(&prompt, &blocks, &rows).unwrap().int32,
            step_sources(
                &seq(prompt),
                &[RequestStep {
                    blocks: &blocks,
                    rows
                }]
            )
            .unwrap()
            .int32
        );
        assert!(request_sources(&decode, &blocks, &rows).is_err());
    }

    /// A sequence whose position is past the rung's walk cannot run on it.
    #[test]
    fn a_batch_sequence_past_the_walk_is_refused() {
        let s = batch();
        let a = pages(&[1, 2, 3]);
        assert!(batch_sources(&bat(s), &[BatchSeq { blocks: &a, pos: 8 }]).is_err());
    }

    /// The fixture at a walk of three blocks — one block a trip (three is no whole number of the
    /// fixture's four-page trips), the page walk spyre-inference's own tables state.
    fn page_walk_step() -> PagedStep {
        let s = PagedStep {
            walk: wb(3),
            ..step()
        };
        assert_eq!(s.trip_walk().blocks(), 1);
        s
    }

    /// A 3-row chunk at positions 5, 6 and a pad row repeating 6, over blocks `[2, 0]`, walking a
    /// block a trip.
    #[test]
    fn the_tables_follow_spyre_inference_s_laws() {
        let s = page_walk_step();
        let rows = StepRows::new(3, 5, 2).unwrap();
        let blocks = pages(&[2, 0]);
        let pt = page_table(&s, &blocks, &rows).unwrap();
        assert_eq!(
            pt.len(),
            3 * INT32_ELEMS_PER_STICK,
            "one int32 stick per walked block"
        );
        let col0: Vec<i32> = pt.iter().step_by(INT32_ELEMS_PER_STICK).copied().collect();
        assert_eq!(
            col0,
            vec![2, 0, 0],
            "the blocks, then the block table's zeros"
        );
        assert!(
            pt.iter()
                .enumerate()
                .all(|(i, &v)| i % INT32_ELEMS_PER_STICK == 0 || v == 0),
            "only column 0 holds a page"
        );
        // Position 5 is block 1 (page 0) slot 1; position 6 slot 2; the pad row repeats 6. Cache row
        // (page·2 + h)·4 + slot, one index per kv head.
        assert_eq!(
            write_rows(&s, &blocks, &rows).unwrap(),
            vec![1, 2, 2, 5, 6, 6]
        );
        let m = mask_stack(&s, &rows);
        assert_eq!(m.len(), 3 * 3 * 4, "walk · rows tiles of page_slots");
        // Row 0 (position 5) attends positions 0..=5: block 0 whole, block 1 slots 0..=1.
        assert_eq!(&m[0..4], &[0.0; 4]);
        assert_eq!(&m[12..16], &[0.0, 0.0, MASKED, MASKED]);
        // The pad row (2) is position 6, the last real row's.
        assert_eq!(&m[20..24], &[0.0, 0.0, 0.0, MASKED]);
        // Blocks past the sequence are fully masked.
        assert!(m[24..].iter().all(|&v| v == MASKED));
        assert_eq!(query_rows(&s), vec![0, 1, 2]);
        assert_eq!(kv_row_pool(&s), (0..8).collect::<Vec<i32>>());
    }

    /// ⭐ THE SAME CHUNK OVER A TRIP OF FOUR BLOCKS — the fixture's four-block walk at its two kv
    /// heads is one trip of the gather floor's eight head-pages: the page table one row a trip of
    /// folded rows, kv head `h`'s pages `page · 2 + h` one after another (the null page's rows past
    /// the request's blocks), and the mask stack's lines the trip's four tiles side by side.
    #[test]
    fn a_trip_of_four_blocks_stages_its_head_pages_and_side_by_side_tiles() {
        let s = step();
        assert_eq!((s.trip_walk().blocks(), s.trip_walk().trips()), (4, 1));
        assert_eq!(PageTableForm::of(&s).shape(), [1, 8]);
        let rows = StepRows::new(3, 5, 2).unwrap();
        let blocks = pages(&[2, 0]);
        assert_eq!(
            page_table(&s, &blocks, &rows).unwrap(),
            vec![4, 0, 0, 0, 5, 1, 1, 1],
            "kv head 0's four pages, then kv head 1's"
        );
        let m = mask_stack(&s, &rows);
        assert_eq!(
            m.len(),
            3 * 16,
            "one trip's rows, four tiles of page_slots wide"
        );
        // Row 0 (position 5) attends keys 0..=5 of the trip's sixteen.
        assert_eq!(&m[0..6], &[0.0; 6]);
        assert!(m[6..16].iter().all(|&v| v == MASKED));
        // The pad row (2) is position 6.
        assert_eq!(&m[32..39], &[0.0; 7]);
        assert!(m[39..48].iter().all(|&v| v == MASKED));
        // The trip's stack holds the page walk's tiles, side by side.
        let paged = mask_stack(&page_walk_step(), &rows);
        for r in 0..3 {
            for b in 0..3 {
                assert_eq!(
                    &m[r * 16 + b * 4..r * 16 + b * 4 + 4],
                    &paged[(b * 3 + r) * 4..(b * 3 + r) * 4 + 4],
                    "row {r}, block {b}"
                );
            }
        }
    }

    /// A windowed step stages the reference's active window: W 6 over 4-slot pages, rows at 9, 10,
    /// 11. The earliest query reaches from 4 (block 1); the page table names the anchored blocks
    /// and each tile is keyed by absolute positions.
    #[test]
    fn a_windowed_step_stages_the_reference_s_active_window() {
        let s = PagedStep {
            window: Some(nz32(6)),
            ..page_walk_step()
        };
        let rows = StepRows::new(3, 9, 3).unwrap();
        let blocks = pages(&[0, 1, 2, 3]);
        assert_eq!(
            first_active(&s, &rows),
            1,
            "the earliest query reaches from 4"
        );
        assert_eq!(s.span(&rows), 8, "end 12 less the anchor's 4 positions");
        // The table names the walk's own blocks — 1, 2, 3.
        let pt = page_table(&s, &blocks, &rows).unwrap();
        let col0: Vec<i32> = pt.iter().step_by(INT32_ELEMS_PER_STICK).copied().collect();
        assert_eq!(col0, vec![1, 2, 3]);
        // The stack: trip i covers the absolute positions (1 + i)·4 + c. Row 0 (position 9)
        // attends [4, 9], row 1 (position 10) [5, 10], row 2 (position 11) [6, 11].
        let m = mask_stack(&s, &rows);
        assert_eq!(&m[0..4], &[0.0; 4], "trip 0 row 0: positions 4..=7");
        assert_eq!(&m[4..8], &[MASKED, 0.0, 0.0, 0.0], "trip 0 row 1: from 5");
        assert_eq!(
            &m[8..12],
            &[MASKED, MASKED, 0.0, 0.0],
            "trip 0 row 2: from 6"
        );
        assert_eq!(
            &m[12..16],
            &[0.0, 0.0, MASKED, MASKED],
            "trip 1 row 0: to 9"
        );
        assert_eq!(&m[16..20], &[0.0, 0.0, 0.0, MASKED], "trip 1 row 1: to 10");
        assert_eq!(&m[20..24], &[0.0; 4], "trip 1 row 2: to 11");
        assert!(
            m[24..].iter().all(|&v| v == MASKED),
            "trips past the window are fully masked"
        );
        // ⭐ The same window over a trip of four blocks: the anchored blocks 1, 2, 3 and the block
        // table's zero past the request's four, kv head by kv head; one trip's keys from the
        // anchor's position 4, sixteen wide.
        let t = PagedStep {
            window: Some(nz32(6)),
            ..step()
        };
        assert_eq!(t.trip_walk().blocks(), 4);
        assert_eq!(
            page_table(&t, &blocks, &rows).unwrap(),
            vec![2, 4, 6, 0, 3, 5, 7, 1]
        );
        let m = mask_stack(&t, &rows);
        let line = |lo: usize, hi: usize| -> Vec<f32> {
            (0..16)
                .map(|c| {
                    if (lo..=hi).contains(&(4 + c)) {
                        0.0
                    } else {
                        MASKED
                    }
                })
                .collect()
        };
        assert_eq!(&m[0..16], line(4, 9).as_slice(), "row 0: [4, 9]");
        assert_eq!(&m[16..32], line(5, 10).as_slice(), "row 1: [5, 10]");
        assert_eq!(&m[32..48], line(6, 11).as_slice(), "row 2: [6, 11]");
    }

    /// A WINDOW THAT COVERS THE SEQUENCE IS CAUSAL — the earliest query's reach opens at or
    /// before position 0, so the anchor is block 0 and every row's reach is the whole sequence:
    /// the anchored table and the windowed stack are the causal ones, byte for byte.
    #[test]
    fn a_window_past_the_sequence_s_start_is_the_causal_stack() {
        let rows = StepRows::new(3, 3, 2).unwrap();
        let blocks = pages(&[2, 0]);
        let w = PagedStep {
            window: Some(nz32(10)),
            ..step()
        };
        assert_eq!(first_active(&w, &rows), 0);
        assert_eq!(w.span(&rows), rows.end());
        assert_eq!(
            page_table(&w, &blocks, &rows).unwrap(),
            page_table(&step(), &blocks, &rows).unwrap()
        );
        assert_eq!(mask_stack(&w, &rows), mask_stack(&step(), &rows));
    }

    /// A packed rung stages one window per request at its own tids, with each request's own blocks
    /// and rows; the write index is head-major over the graph's rows. Window 0 is the solo rung's
    /// bytes.
    #[test]
    fn a_packed_rung_stages_one_window_per_request() {
        let s = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            extent: pair(3, 2),
            ..step()
        };
        let (a, b) = (pages(&[2, 3]), pages(&[5, 6]));
        let (ra, rb) = (
            StepRows::new(3, 5, 2).unwrap(),
            StepRows::new(3, 4, 3).unwrap(),
        );
        let src = step_sources(&seq(s), &[req(&a, ra), req(&b, rb)]).expect("stages");
        let wt = |r: u32, table: W| {
            scratchy_triton_splice::paged_window_of_class(
                crate::wiring::AttnClass::FIRST.index(),
                r,
                table,
            )
        };
        let tbl = |src: &StepSources, tid: u32| -> Vec<i32> {
            ints(
                &src.int32
                    .iter()
                    .find(|(t, ..)| *t == tid)
                    .expect("staged")
                    .1,
            )
        };
        fn mask_at(src: &StepSources, tid: u32) -> (&[f32], &[usize]) {
            let (.., m, shape) = src.masks.iter().find(|(t, ..)| *t == tid).expect("staged");
            (m, shape)
        }
        // Each request's window stages ITS OWN page table, query rows and mask stack, at its
        // own tids — request 1's query rows are its window's rows `3..6` of the graph.
        assert_eq!(
            tbl(&src, wt(0, W::PageTable)),
            page_table(&s, &a, &ra).unwrap()
        );
        assert_eq!(
            tbl(&src, wt(1, W::PageTable)),
            page_table(&s, &b, &rb).unwrap()
        );
        assert_eq!(tbl(&src, wt(0, W::QueryRows)), (0..3).collect::<Vec<i32>>());
        assert_eq!(tbl(&src, wt(1, W::QueryRows)), (3..6).collect::<Vec<i32>>());
        let (ma, sa) = mask_at(&src, wt(0, W::Mask));
        assert_eq!(
            sa,
            &[
                s.trip_walk().trips() as usize * 3,
                (s.trip_walk().blocks() * s.page_slots) as usize
            ],
            "one window's rows, the walk's trips, a trip's tiles side by side"
        );
        assert_eq!(ma, mask_stack_of(&s, 3, &ra).as_slice());
        assert_eq!(
            mask_at(&src, wt(1, W::Mask)).0,
            mask_stack_of(&s, 3, &rb).as_slice()
        );
        // Window 0's three tables are the SOLO rung's own bytes — the identity at one
        // request, on the same request's launch.
        let alone = step_sources(&seq(step()), &[req(&a, ra)]).expect("stages");
        assert_eq!(
            tbl(&src, wt(0, W::PageTable)),
            tbl(&alone, wt(0, W::PageTable))
        );
        assert_eq!(
            tbl(&src, wt(0, W::QueryRows)),
            tbl(&alone, wt(0, W::QueryRows))
        );
        assert_eq!(
            mask_at(&src, wt(0, W::Mask)).0,
            mask_at(&alone, wt(0, W::Mask)).0
        );
        // The write index: head-major, each head's rows the requests' in order —
        // `nkvh · requests · width` entries, row `r·w + j` at request `r`'s cache row.
        let w = tbl(&src, s.write_rows());
        assert_eq!(w.len(), 2 * 2 * 3, "nkvh · requests · width");
        let mut want: Vec<i32> = Vec::with_capacity(w.len());
        for h in 0..2 {
            for j in 0..3 {
                want.push(s.cache_row(&a, ra.pos(j), h) as i32);
            }
            for j in 0..3 {
                want.push(s.cache_row(&b, rb.pos(j), h) as i32);
            }
        }
        assert_eq!(w, want);
    }

    /// An empty slot stages the empty-window laws (zero page table, fully masked stack, its own
    /// query rows, writes to the null slot); zero requests, or more than the rung packs, are
    /// refused.
    #[test]
    fn an_empty_slot_stages_the_empty_window_laws() {
        let s = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            extent: pair(3, 2),
            ..page_walk_step()
        };
        let a = pages(&[2, 3]);
        let ra = StepRows::new(3, 5, 2).unwrap();
        // ⭐ At a trip of four blocks the empty window's one trip row is the null page's folded
        // rows, kv head by kv head, and its one trip tile fully masked.
        let trip =
            step_sources(&seq(PagedStep { walk: wb(4), ..s }), &[req(&a, ra)]).expect("stages");
        let empty = |src: &StepSources, table: W| {
            let tid = scratchy_triton_splice::paged_window_of_class(
                crate::wiring::AttnClass::FIRST.index(),
                1,
                table,
            );
            (
                src.int32
                    .iter()
                    .find(|(t, ..)| *t == tid)
                    .map(|(_, b, _)| ints(b)),
                src.masks.iter().find(|(t, ..)| *t == tid).cloned(),
            )
        };
        assert_eq!(
            empty(&trip, W::PageTable).0,
            Some(vec![0, 0, 0, 0, 1, 1, 1, 1])
        );
        let (_, mask) = empty(&trip, W::Mask);
        let (.., m, shape) = mask.expect("staged");
        assert_eq!(shape, vec![3, 16]);
        assert!(m.iter().all(|&v| v == MASKED));
        let src = step_sources(&seq(s), &[req(&a, ra)]).expect("stages");
        let wt = |r: u32, table: W| {
            scratchy_triton_splice::paged_window_of_class(
                crate::wiring::AttnClass::FIRST.index(),
                r,
                table,
            )
        };
        let tbl = |tid: u32| -> Vec<i32> {
            ints(
                &src.int32
                    .iter()
                    .find(|(t, ..)| *t == tid)
                    .expect("staged")
                    .1,
            )
        };
        assert_eq!(tbl(wt(1, W::PageTable)), vec![0; 3 * INT32_ELEMS_PER_STICK]);
        assert_eq!(tbl(wt(1, W::QueryRows)), (3..6).collect::<Vec<i32>>());
        let (.., m, shape) = src
            .masks
            .iter()
            .find(|(t, ..)| *t == wt(1, W::Mask))
            .expect("staged");
        assert_eq!(shape, &[3 * 3, 4]);
        assert!(
            m.iter().all(|&v| v == MASKED),
            "the empty window is fully masked"
        );
        // The write index: the live request's rows at its cache rows, the empty slot's at
        // the null slot's own.
        let w = tbl(s.write_rows());
        for h in 0..2 {
            for j in 0..3 {
                assert_eq!(w[h * 6 + j], s.cache_row(&a, ra.pos(j), h) as i32);
                assert_eq!(w[h * 6 + 3 + j], s.null_cache_row(h) as i32);
            }
        }
        // A launch the rung cannot pack is refused by name.
        assert!(step_sources(&seq(s), &[]).is_err());
        let (b, c, d) = (pages(&[1]), pages(&[2]), pages(&[3]));
        let rb = StepRows::new(3, 0, 1).unwrap();
        assert!(
            step_sources(
                &seq(s),
                &[req(&a, ra), req(&b, rb), req(&c, rb), req(&d, rb)]
            )
            .is_err()
        );
    }

    /// ⭐ A WINDOWED STEP'S ADMISSION IS ITS SPAN, NOT ITS END — a step whose end is far past a
    /// causal bundle's reach runs on it when its window's span fits, because the walk anchors at
    /// the earliest query's reach however long the context is. The causal refusal (`end` past the
    /// reach) is the same law at `window: None`.
    #[test]
    fn a_windowed_step_runs_on_a_rung_by_its_span_not_its_end() {
        // An 8-page pool of 4-slot pages, a 4-block walk (16 positions of reach).
        let base = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            window: Some(nz32(6)),
            ..step()
        };
        let blocks = pages(&[1, 2, 3, 4, 5]);
        // End 17 (3 rows from 14): the causal step is past the reach and refuses; the W-6 step's
        // span is 17 − 8 = 9 and runs.
        let rows = StepRows::new(3, 14, 3).unwrap();
        let causal = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            ..step()
        };
        assert!(step_sources(&seq(causal), &[req(&blocks, rows)]).is_err());
        assert!(step_sources(&seq(base), &[req(&blocks, rows)]).is_ok());
        // The same windowed step on a 2-block walk (8 positions) refuses: its span does not fit.
        let narrow = PagedStep {
            walk: wb(2),
            ..base
        };
        assert!(step_sources(&seq(narrow), &[req(&blocks, rows)]).is_err());
    }

    /// A windowed body walks its own bound, not the rung's sweep: the whole pool's sweep caps at
    /// the window bound, a narrower rung keeps its sweep, a causal body walks all it sweeps, at the
    /// step's own page size.
    #[test]
    fn a_windowed_body_walks_its_bound_not_the_rung_s_sweep() {
        // An 8-page pool of 4-slot pages, W 6: the bound is ceil(6/4) + 1 = 3 blocks at one
        // query row, the same 3 at a batch (one row per request), and ceil((6 + 3 - 1)/4) + 1 = 3
        // at a 3-row packed chunk.
        let windowed = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            window: Some(nz32(6)),
            ..step()
        };
        let causal = PagedStep {
            view: crate::wiring::ContextPages::new(nz32(8)),
            pages: pool(8),
            ..step()
        };
        // One row of one request — the step at the pair a one-row launch is.
        let one_row = |s: PagedStep| PagedStep {
            extent: pair(1, 1),
            ..s
        };
        // The whole pool swept (32 slots): the causal body walks all 8 blocks, the windowed
        // body its 3.
        assert_eq!(one_row(causal).staged_walk(32), Some(wb(8)));
        assert_eq!(one_row(windowed).staged_walk(32), Some(wb(3)));
        // A batch: one row per request, so the bound is the same 3 blocks.
        let batch = PagedStep {
            extent: pair(1, 4),
            paged_rows: PagedRows::Batch,
            ..windowed
        };
        assert_eq!(batch.staged_walk(32), Some(wb(3)));
        // A rung narrower than the bound keeps its own sweep: one block swept, one walked.
        assert_eq!(one_row(windowed).staged_walk(4), Some(wb(1)));
        // A packed chunk of 3 rows: the wider query pushes the earliest window start back, so
        // the bound is ceil((6 + 3 - 1)/4) + 1 = 3 blocks.
        let packed = PagedStep {
            extent: pair(3, 2),
            ..windowed
        };
        assert_eq!(packed.staged_walk(32), Some(wb(3)));
    }

    /// ⭐ A WINDOWED DECODE BATCH ANCHORS EACH SEQUENCE AT ITS OWN REACH — every sequence's chunk
    /// pages and mask rows are keyed by its own window's blocks, so one sequence's long context
    /// never widens another's staging; a sequence whose span is past the walk refuses.
    #[test]
    fn a_windowed_decode_batch_anchors_each_sequence_at_its_own_reach() {
        // `batch()`: a 16-page pool of 4-slot pages, a 2-block walk, J 2 · C 1 at B 4.
        let s = PagedStep {
            window: Some(nz32(6)),
            ..batch()
        };
        let a = pages(&[1, 2, 3]);
        let b = pages(&[4]);
        // Position 9 touches 2 blocks from anchor 1 (it held 3 under the causal law, past this
        // walk); position 2 touches its one block from anchor 0.
        let seqs = [
            BatchSeq { blocks: &a, pos: 9 },
            BatchSeq { blocks: &b, pos: 2 },
        ];
        let src = batch_sources(&bat(s), &seqs).unwrap();
        let words = |t: u32| -> Vec<i32> {
            ints(
                &src.int32
                    .iter()
                    .find(|(tid, ..)| *tid == t)
                    .expect("staged")
                    .1,
            )
        };
        // Block slot i, sequence s: A's are its blocks 1 and 2 (anchored at 1), B's its block 0
        // then the null page past its one touched block.
        assert_eq!(
            words(s.chunk_pages()),
            vec![2, 4, 0, 0, 3, 0, 0, 0],
            "each sequence's own anchored blocks down the block-slot axis"
        );
        let (mask, shape) = (&src.masks[0].1, &src.masks[0].2);
        assert_eq!(shape, &vec![8usize, 4]);
        let tile = |i: usize, s: usize| -> &[f32] { &mask[(i * 4 + s) * 4..(i * 4 + s + 1) * 4] };
        // A (position 9, reach [4, 9]): slot 0 covers 4..=7 whole, slot 1 (8..=11) to 9.
        assert_eq!(tile(0, 0), &[0.0; 4]);
        assert_eq!(tile(1, 0), &[0.0, 0.0, MASKED, MASKED]);
        // B (position 2, reach [0, 2]): slot 0 to position 2; slot 1 untouched — the stack's own
        // initial -inf, the padding value a block slot past every touched one carries.
        assert_eq!(tile(0, 1), &[0.0, 0.0, 0.0, MASKED]);
        assert_eq!(tile(1, 1), &[f32::NEG_INFINITY; 4]);
        // A sequence whose span is past the walk refuses: position 12 touches 3 blocks.
        assert!(
            batch_sources(
                &bat(s),
                &[BatchSeq {
                    blocks: &a,
                    pos: 12
                }]
            )
            .is_err()
        );
    }

    /// spyre-inference's dispatch: the decode kernel, at one query row, is the one that reads
    /// `kv_row_pool`, so a decode step stages it and a prompt chunk does not.
    #[test]
    fn only_a_decode_step_stages_kv_row_pool() {
        let blocks = pages(&[2, 0]);
        let tids = |s: &PagedStep, rows: StepRows| -> Vec<u32> {
            step_sources(&seq(*s), &[req(&blocks, rows)])
                .unwrap()
                .int32
                .iter()
                .map(|(t, ..)| *t)
                .collect()
        };
        let chunk = step();
        let staged = tids(&chunk, StepRows::new(3, 5, 2).unwrap());
        assert!(!staged.contains(&chunk.kv_row_pool()) && !staged.contains(&chunk.int32_zero()));
        let decode = PagedStep {
            extent: pair(1, 1),
            ..step()
        };
        let srcs = step_sources(
            &seq(decode),
            &[req(&blocks, StepRows::new(1, 5, 1).unwrap())],
        )
        .unwrap();
        assert!(srcs.int32.iter().any(|(t, ..)| *t == decode.kv_row_pool()));
        let (_, zero, _) = srcs
            .int32
            .iter()
            .find(|(t, ..)| *t == decode.int32_zero())
            .expect("a decode step stages the int32 zero beside kv_row_pool");
        assert!(zero.iter().all(|&b| b == 0) && !zero.is_empty());
    }

    /// A word table's bytes, whatever holds them — built bytes, or a card source's law.
    trait TableBytes {
        fn table_bytes(&self) -> Vec<u8>;
    }

    impl TableBytes for [u8] {
        fn table_bytes(&self) -> Vec<u8> {
            self.to_vec()
        }
    }

    impl TableBytes for Vec<u8> {
        fn table_bytes(&self) -> Vec<u8> {
            self.clone()
        }
    }

    impl TableBytes for CardWords<'_> {
        fn table_bytes(&self) -> Vec<u8> {
            self.to_bytes()
        }
    }

    fn ints(b: &(impl TableBytes + ?Sized)) -> Vec<i32> {
        b.table_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| i32::from_le_bytes(*x))
            .collect()
    }

    /// ⭐ THE CARD HOLDS THE PAGE TABLE ONE BLOCK PER TRIP: block `i`'s page at `i · rows · 128` B —
    /// the bytes one trip moves the mask tile — and nothing else of the step moves.
    #[test]
    fn the_card_holds_the_page_table_one_block_per_trip() {
        let s = page_walk_step();
        let rows = StepRows::new(3, 5, 2).unwrap();
        let blocks = pages(&[2, 3]);
        let card = card_step_sources(
            &seq(s),
            &[RequestStep {
                blocks: &blocks,
                rows,
            }],
        )
        .unwrap();
        let pitch = s.card_walk_step() as usize;
        assert_eq!(pitch, 3 * 128, "one fp16 stick per score row, three rows");
        let table = ints(card.words(s.page_table()).unwrap());
        assert_eq!(table.len(), s.walk.get() as usize * pitch / 4);
        for (i, &v) in table.iter().enumerate() {
            let want = match i * 4 % pitch {
                0 => [2, 3, 0][i * 4 / pitch],
                _ => 0,
            };
            assert_eq!(v, want, "word {i}");
        }
        // ⭐ A trip of four blocks holds its whole row of gather entries at the trip's pitch —
        // the same `rows · 128` B, the step the trip's tile moves.
        let t = step();
        let trip = card_step_sources(
            &seq(t),
            &[RequestStep {
                blocks: &blocks,
                rows,
            }],
        )
        .unwrap();
        assert_eq!(t.card_walk_step() as usize, pitch);
        let row = ints(trip.words(t.page_table()).unwrap());
        assert_eq!(row.len(), pitch / 4, "one trip");
        assert_eq!(&row[..8], &[4, 6, 0, 0, 5, 7, 1, 1]);
        assert!(row[8..].iter().all(|&v| v == 0));
        assert_eq!(
            ints(card.words(s.write_rows()).unwrap()),
            write_rows(&s, &blocks, &rows).unwrap()
        );
        assert_eq!(ints(card.words(s.query_rows()).unwrap()), query_rows(&s));
        assert_eq!(card.masks.len(), 1);
        assert_eq!(card.masks[0].0, s.mask());
        assert_eq!(card.masks[0].1.card_values(), mask_stack(&s, &rows));
        assert!(
            card.words(s.kv_row_pool()).is_none() && card.words(s.int32_zero()).is_none(),
            "the pool's statics are staged at load, never per step"
        );
    }

    /// ⭐ THE CARD HOLDS THE MASK STACK STICK-MAJOR — at 128-slot pages a row is two sticks, and the
    /// kernels read the stack's row `r` stick `s` at stick `s · rows + r`, the second half of every
    /// row one whole plane on. Staged row-major (the bytes the 64-slot stack happened to share with
    /// its stick-major form) every odd query row read the next row's masked half: measured on the
    /// card, the P·V rows of odd prompt positions all zero. A sequence's stack and a decode batch's.
    #[test]
    fn the_card_holds_the_mask_stack_stick_major() {
        let s = PagedStep {
            page_slots: 128,
            ..step()
        };
        let rows = StepRows::new(3, 5, 2).unwrap();
        let blocks = pages(&[2, 3]);
        let logical = mask_stack(&s, &rows);
        let card = card_step_sources(
            &seq(s),
            &[RequestStep {
                blocks: &blocks,
                rows,
            }],
        )
        .unwrap();
        // A trip's tile is its pages' tiles side by side: `[trips · rows, trip blocks · slots]`.
        let (n, w) = (
            (s.trip_walk().trips() * s.rows()) as usize,
            (s.trip_walk().blocks() * s.page_slots) as usize,
        );
        let mask = card.masks[0].1.card_values();
        assert_eq!(mask.len(), logical.len());
        for r in 0..n {
            for c in 0..w {
                assert_eq!(
                    mask[(c / 64) * (n * 64) + r * 64 + c % 64],
                    logical[r * w + c],
                    "row {r} slot {c}"
                );
            }
        }
        assert_ne!(mask, logical, "two sticks a row: not the row-major bytes");
        let b = PagedStep {
            page_slots: 128,
            ..batch()
        };
        let seqs = [BatchSeq {
            blocks: &pages(&[2, 3]),
            pos: 133,
        }];
        let (_, want, shape) = &batch_sources(&bat(b), &seqs).unwrap().masks[0];
        let got = card_batch_sources(&bat(b), &seqs, CardSources::default())
            .unwrap()
            .masks[0]
            .1
            .card_values();
        let (n, w) = (shape[0], shape[1]);
        for r in 0..n {
            for c in 0..w {
                assert_eq!(
                    got[(c / 64) * (n * 64) + r * 64 + c % 64],
                    want[r * w + c],
                    "batch row {r} slot {c}"
                );
            }
        }
    }

    /// A decode batch's chunk page ids, one chunk per trip: chunk `c`'s `J · B` ids at
    /// `c · J · B · nkvh · 128` B.
    #[test]
    fn a_decode_batch_holds_its_chunk_pages_one_chunk_per_trip() {
        let s = PagedStep {
            walk: wb(16),
            ..batch()
        };
        let c = s.batch().unwrap();
        assert_eq!((c.blocks_per_chunk, c.num_chunks), (8, 2));
        let blocks = pages(&(0..16).rev().collect::<Vec<u32>>());
        let seqs = [BatchSeq {
            blocks: &blocks,
            pos: 61,
        }];
        let logical = batch_sources(&bat(s), &seqs).unwrap();
        let card = card_batch_sources(&bat(s), &seqs, CardSources::default()).unwrap();
        let (_, want, _) = logical
            .int32
            .iter()
            .find(|(t, ..)| *t == s.chunk_pages())
            .unwrap();
        let (row, pitch) = (c.index_rows() as usize, s.card_walk_step() as usize / 4);
        let got = ints(card.words(s.chunk_pages()).unwrap());
        assert_eq!(got.len(), c.num_chunks as usize * pitch);
        for (k, chunk) in ints(want).chunks(row).enumerate() {
            assert_eq!(&got[k * pitch..k * pitch + row], chunk, "chunk {k}");
            assert!(
                got[k * pitch + row..(k + 1) * pitch]
                    .iter()
                    .all(|&v| v == 0)
            );
        }
        for t in [s.rep_rows(), s.write_rows()] {
            let (_, w, _) = logical.int32.iter().find(|(x, ..)| *x == t).unwrap();
            assert_eq!(card.words(t).unwrap().to_bytes(), *w);
        }
        assert_eq!(card.masks[0].1.card_values(), logical.masks[0].1);
    }

    /// The pool's statics: page `p`'s `nkvh` folded-cache rows in the first words of its run, and
    /// one run of int32 zeros.
    #[test]
    fn the_pool_statics_hold_each_pages_rows_at_the_run_pitch() {
        let run = ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as usize;
        let decode = PagedStep {
            extent: pair(1, 1),
            ..step()
        };
        let statics = card_statics(&decode).unwrap();
        let pool = ints(
            &statics
                .iter()
                .find(|(t, _)| *t == decode.kv_row_pool())
                .unwrap()
                .1,
        );
        assert_eq!(pool.len(), decode.pages.get() as usize * run);
        for p in 0..decode.pages.get() as usize {
            assert_eq!(
                &pool[p * run..p * run + 2],
                &[2 * p as i32, 2 * p as i32 + 1]
            );
            assert!(pool[p * run + 2..(p + 1) * run].iter().all(|&v| v == 0));
        }
        let zero = &statics
            .iter()
            .find(|(t, _)| *t == decode.int32_zero())
            .unwrap()
            .1;
        assert_eq!(zero.len(), run * 4);
        assert!(zero.iter().all(|&b| b == 0));
        assert!(
            card_statics(&step()).unwrap().is_empty(),
            "a prompt chunk reads none"
        );
        assert!(
            card_statics(&batch()).unwrap().is_empty(),
            "nor does a decode batch"
        );
    }

    /// ⭐ EVERY CARD SOURCE FITS ITS PLACEMENT — at the pool's whole walk the bake places by, and at a
    /// body walking fewer blocks, whose step stages a prefix of it.
    #[test]
    fn every_card_source_fits_its_placement() {
        let fits = |placed: PagedStep, card: &CardSources, statics: &[(u32, Vec<u8>)]| {
            let size = |tid: u32, seat: crate::wiring::CardSeat| {
                placed
                    .card_placements()
                    .find(|(t, s, _)| *t == tid && *s == seat)
                    .map(|(.., b)| b)
                    .unwrap_or_else(|| panic!("t{tid} is staged but not placed"))
            };
            for (mask_tid, mask) in &card.masks {
                assert!(
                    crate::forward_tape::card_elems(mask.layout()) as u64 * 2
                        <= size(*mask_tid, crate::wiring::CardSeat::Step),
                    "t{mask_tid}"
                );
            }
            for (tid, w) in &card.int32 {
                assert!(
                    crate::forward_tape::WordTable::byte_len(w) as u64
                        <= size(*tid, crate::wiring::CardSeat::Step),
                    "t{tid}"
                );
            }
            for (tid, w) in statics {
                assert_eq!(
                    w.len() as u64,
                    size(*tid, crate::wiring::CardSeat::Static),
                    "t{tid}"
                );
            }
        };
        for (rows, real) in [(1u32, 1usize), (3, 2)] {
            let full = PagedStep {
                extent: pair(rows, 1),
                ..step()
            };
            for walk in [1, 2, 4] {
                let body = full.at_walk(full.staged_walk(walk * full.page_slots).unwrap());
                let st = StepRows::new(rows as usize, 0, real).unwrap();
                let blocks = pages(&[3, 2, 1, 0]);
                let card = card_step_sources(
                    &seq(body),
                    &[RequestStep {
                        blocks: &blocks,
                        rows: st,
                    }],
                )
                .unwrap();
                fits(full, &card, &card_statics(&body).unwrap());
            }
        }
        let full = PagedStep {
            walk: wb(16),
            ..batch()
        };
        for walk in [1, 2, 3, 8, 16] {
            let body = full.at_walk(full.staged_walk(walk * full.page_slots).unwrap());
            let blocks = pages(&(0..walk).collect::<Vec<u32>>());
            let seqs = [BatchSeq {
                blocks: &blocks,
                pos: walk as usize * 4 - 1,
            }];
            fits(
                full,
                &card_batch_sources(&bat(body), &seqs, CardSources::default()).unwrap(),
                &[],
            );
        }
    }

    /// ⭐ THE WALK COVERS THE CONTEXT, NEVER THE POOL — a pool of 16 pages over a 4-page context
    /// (a 16-position model on 4-slot pages): the walk is the context's 4 pages, so the
    /// per-request page table and mask stack regions come out 4 pages wide, while `kv_row_pool`
    /// alone stays pool-sized — it is indexed by page, never by walked block.
    #[test]
    fn the_walk_covers_the_context_not_the_pool() {
        let s = PagedStep {
            pages: pool(16),
            walk: wb(4),
            extent: pair(1, 1),
            ..step()
        };
        // The walk's one law, stated by [`walk_pages`] at the scheduler's own page: the context's
        // 4 pages, whatever the pool holds.
        assert_eq!(
            walk_pages(4, 1, 1, ktir_superdsc::ktir_node::ActiveCap::FULL, None),
            4
        );
        let placed = |tid: u32| {
            s.card_placements()
                .find(|(t, ..)| *t == tid)
                .map(|(.., bytes)| bytes)
                .unwrap()
        };
        assert_eq!(
            placed(s.page_table()),
            4 * s.card_walk_step(),
            "the page table is the walk's 4 pages, one trip each — not the pool's 16"
        );
        assert_eq!(
            placed(s.mask()),
            u64::from(s.walk.get())
                * u64::from(s.extent.per_request().get())
                * u64::from(s.page_slots)
                * 2,
            "the mask stack is the walk's 4 pages of one request's row — not the pool's 16"
        );
        assert_eq!(
            placed(s.kv_row_pool()),
            16 * ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as u64 * 4,
            "kv_row_pool is the pool's 16 pages, not the walk's 4"
        );
    }

    /// ⭐ A PACKED STEP STAGES EACH REQUEST AT ITS OWN WINDOW — the S=2 shape the packed prefill
    /// rung bakes: request `r`'s page table, mask stack and query rows at window `r`'s own tids
    /// ([`ktir_superdsc::reserved_tids::paged_window_tid`], window 0's being the step's own
    /// sentinels), each request's block by the ONE-REQUEST laws (its own blocks, its own
    /// positions, its own consecutive window `r·w..r·w+w`), and the write rows PACKED over the
    /// graph's rows — every row naming its OWN request's cache slot.
    #[test]
    fn a_packed_step_stages_each_request_at_its_own_window() {
        // Two requests of 3 rows over a 6-row graph, the pool of `step()` walked a block a trip.
        let s = PagedStep {
            extent: pair(3, 2),
            ..page_walk_step()
        };
        let (trip, slots, nkvh) = (s.card_walk_step() as usize, 4, 2);
        assert_eq!(trip, 3 * 128);
        let wtid = |r: u32, table: W| ktir_superdsc::reserved_tids::paged_window_tid(r, table);
        let a = pages(&[2, 3]);
        let b = pages(&[1, 0, 3]);
        let ra = StepRows::new(3, 5, 2).unwrap();
        let rb = StepRows::new(3, 1, 3).unwrap();
        let card = card_step_sources(
            &seq(s),
            &[
                RequestStep {
                    blocks: &a,
                    rows: ra,
                },
                RequestStep {
                    blocks: &b,
                    rows: rb,
                },
            ],
        )
        .unwrap();
        // THE PAGE TABLES — one per window, request `r`'s block `i` at `i·trip`, zero past its
        // own blocks.
        for (r, blocks) in [(0u32, &a[..]), (1, &b[..])] {
            let table = ints(card.words(wtid(r, W::PageTable)).unwrap());
            assert_eq!(table.len(), 3 * trip / 4, "window {r}'s table");
            for i in 0..3 {
                let want = blocks.get(i).copied().unwrap_or(PoolPage::NULL).get() as i32;
                assert_eq!(table[i * trip / 4], want, "request {r} block {i}");
            }
        }
        // THE MASKS — one per window, request `r`'s stack the one-request law over its own rows
        // (4-slot pages: the stick-major form is the logical one).
        for (r, rows) in [(0u32, ra), (1, rb)] {
            let want = mask_stack_of(&s, 3, &rows);
            let got = card
                .masks
                .iter()
                .find(|(t, _)| *t == wtid(r, W::Mask))
                .map(|(_, m)| m.card_values())
                .unwrap();
            assert_eq!(got.len(), 3 * 3 * slots, "window {r}'s stack");
            assert_eq!(&got[..], &want[..], "request {r}");
        }
        // THE WRITE ROWS — packed `[nkvh · 6]`, head-major: request `r`'s row `j` from its own
        // blocks at its own position (a pad row repeats its request's last real one).
        let write = ints(card.words(s.write_rows()).unwrap());
        assert_eq!(write.len(), nkvh * 6);
        // Request A: positions 5, 6 and a pad row repeating 6, over blocks `[2, 3]`.
        // Request B: positions 1, 2, 3, over blocks `[1, 0, 3]`.
        let slot_of =
            |page: usize, h: usize, pos: usize| ((page * nkvh + h) * slots + pos % slots) as i32;
        let want_a = [slot_of(3, 0, 1), slot_of(3, 0, 2), slot_of(3, 0, 2)];
        let want_b = [slot_of(1, 0, 1), slot_of(1, 0, 2), slot_of(1, 0, 3)];
        for h in 0..nkvh {
            let at = h * 6;
            assert_eq!(
                &write[at..at + 3],
                &want_a.map(|v| v + (h * slots) as i32)[..],
                "request A, head {h}"
            );
            assert_eq!(
                &write[at + 3..at + 6],
                &want_b.map(|v| v + (h * slots) as i32)[..],
                "request B, head {h}"
            );
        }
        // THE QUERY ROWS — one per window, request `r`'s consecutive window `r·w..r·w+w`.
        assert_eq!(ints(card.words(wtid(0, W::QueryRows)).unwrap()), &[0, 1, 2]);
        assert_eq!(ints(card.words(wtid(1, W::QueryRows)).unwrap()), &[3, 4, 5]);
        // ⭐ AND EVERY SOURCE FITS ITS PLACEMENT — one region per window, each the ONE-REQUEST
        // size (the pool's whole walk), the write rows the graph's own rows.
        let size = |tid: u32| {
            s.card_placements()
                .find(|(t, ..)| *t == tid)
                .map(|(.., b)| b)
                .unwrap()
        };
        for r in 0..2u32 {
            assert_eq!(
                size(wtid(r, W::PageTable)),
                3 * 3 * 128,
                "window {r}'s page table"
            );
            assert_eq!(
                size(wtid(r, W::Mask)),
                (3 * 3 * 4 * 2) as u64,
                "window {r}'s mask"
            );
            assert_eq!(size(wtid(r, W::QueryRows)), 128, "window {r}'s query rows");
        }
        assert_eq!(
            size(s.write_rows()),
            128,
            "the write rows stay the graph's own rows, one region for the whole graph"
        );
        for (tid, words) in &card.int32 {
            assert!(
                crate::forward_tape::WordTable::byte_len(words) as u64 <= size(*tid),
                "t{tid}"
            );
        }
        for (tid, mask) in &card.masks {
            assert!(
                crate::forward_tape::card_elems(mask.layout()) as u64 * 2 <= size(*tid),
                "t{tid}"
            );
        }
    }

    /// ⭐ AN EMPTY SLOT IS NO REQUEST'S — a launch seating fewer requests than the rung's capacity
    /// stages the windows past its live ones to the null page, a fully-`MASKED` stack and
    /// [`NULL_SLOT`] writes: the empty window's forward runs, but nothing it writes reaches a
    /// request's cache and nothing it answers is read back. The live window's own tables are
    /// exactly the one-request laws' — nothing moves at the front.
    #[test]
    fn an_empty_slot_is_no_request_s() {
        let s = PagedStep {
            extent: pair(3, 2),
            ..page_walk_step()
        };
        let trip = s.card_walk_step() as usize;
        let wtid = |r: u32, table: W| ktir_superdsc::reserved_tids::paged_window_tid(r, table);
        let a = pages(&[2, 3]);
        let ra = StepRows::new(3, 5, 2).unwrap();
        let card = card_step_sources(
            &seq(s),
            &[RequestStep {
                blocks: &a,
                rows: ra,
            }],
        )
        .unwrap();
        // The empty window's page table rows are zero — page 0, the null page.
        let table = ints(card.words(wtid(1, W::PageTable)).unwrap());
        assert_eq!(table.len(), 3 * trip / 4);
        for i in 0..3 {
            assert_eq!(table[i * trip / 4], 0, "empty window block {i}");
        }
        // Its mask stack is fully `MASKED` — the finite all-masked tile.
        let empty_mask = &card
            .masks
            .iter()
            .find(|(t, _)| *t == wtid(1, W::Mask))
            .map(|(_, m)| m.card_values())
            .unwrap();
        assert_eq!(empty_mask.len(), 3 * 3 * 4);
        assert!(
            empty_mask.iter().all(|&v| v == MASKED),
            "the empty window's stack is fully masked"
        );
        // Its query rows are its window's own — the graph's rows are real however many requests
        // ride the launch.
        assert_eq!(ints(card.words(wtid(1, W::QueryRows)).unwrap()), &[3, 4, 5]);
        // Its write rows name the null slot — page 0, slot 0, head-major.
        let write = ints(card.words(s.write_rows()).unwrap());
        for h in 0..2 {
            let at = h * 6 + 3;
            assert_eq!(&write[at..at + 3], &[h as i32 * 4; 3], "head {h}");
        }
        // And the live window's tables are the one-request staging's own bytes, at the tids they
        // have always staged at (window 0's ARE the step's sentinels).
        let one = PagedStep {
            extent: pair(3, 1),
            ..s
        };
        let solo = card_step_sources(
            &seq(one),
            &[RequestStep {
                blocks: &a,
                rows: ra,
            }],
        )
        .unwrap();
        assert_eq!(
            card.words(s.page_table()).unwrap().to_bytes(),
            solo.words(one.page_table()).unwrap().to_bytes(),
            "the live window's page table is the one-request law's"
        );
        assert_eq!(
            card.masks[0].1.card_values(),
            solo.masks[0].1.card_values(),
            "the live window's mask is the one-request law's"
        );
        assert_eq!(
            card.words(s.query_rows()).unwrap().to_bytes(),
            solo.words(one.query_rows()).unwrap().to_bytes(),
            "the live window's query rows are the one-request law's"
        );
        // A launch wider than the capacity refuses; so does an empty one. (Two requests in a
        // two-request rung is the FULL launch, not a wide one.)
        let three: Vec<RequestStep<'_>> = (0..3)
            .map(|_| RequestStep {
                blocks: &a,
                rows: ra,
            })
            .collect();
        assert!(card_step_sources(&seq(s), &three).is_err());
        assert!(card_step_sources(&seq(s), &[]).is_err());
        // A request wider than the per-request window DOES NOT EXIST — the mint refuses it, so
        // no staging can name one (the runtime check `check` used to make, now the type's fact).
        assert!(
            StepRows::new(one.extent.per_request().get() as usize, 0, 4).is_none(),
            "a step wider than its chunk does not exist"
        );
    }

    /// ⭐ AT ONE REQUEST NOTHING MOVES — window 0's tids ARE the step's own sentinels, so every
    /// placement is the per-request one at the tid it has always had, and the three tables stay
    /// contiguous and LAST in the activation segment (write rows first) — the layout every rung
    /// today bakes, which is why the gate's bundle pairing against main must come back identical.
    /// A packed rung's placements are the same rows one per window, in window order.
    #[test]
    fn at_one_request_nothing_moves() {
        let one = step();
        let seats: Vec<(u32, crate::wiring::CardSeat)> =
            one.card_placements().map(|(t, s, _)| (t, s)).collect();
        assert_eq!(
            seats,
            vec![
                (one.write_rows(), crate::wiring::CardSeat::Step),
                (one.page_table(), crate::wiring::CardSeat::Step),
                (one.mask(), crate::wiring::CardSeat::Step),
                (one.query_rows(), crate::wiring::CardSeat::Step),
            ],
            "write rows first, then the three tables contiguous"
        );
        let packed = PagedStep {
            extent: pair(3, 2),
            ..step()
        };
        let wtid = |r: u32, table: W| ktir_superdsc::reserved_tids::paged_window_tid(r, table);
        let own = |s: &PagedStep, tid: u32| {
            s.card_placements()
                .find(|(t, ..)| *t == tid)
                .map(|(.., b)| b)
                .unwrap()
        };
        // The packed rung's rows: window 0's three, then window 1's three, each exactly the
        // one-request size — no spare, no pitch.
        assert_eq!(
            packed
                .card_placements()
                .map(|(t, _, _)| t)
                .collect::<Vec<_>>(),
            vec![
                packed.write_rows(),
                wtid(0, W::PageTable),
                wtid(0, W::Mask),
                wtid(0, W::QueryRows),
                wtid(1, W::PageTable),
                wtid(1, W::Mask),
                wtid(1, W::QueryRows),
            ],
            "write rows first, then the windows in order"
        );
        for r in 0..2u32 {
            for table in [W::PageTable, W::Mask, W::QueryRows] {
                assert_eq!(
                    own(&packed, wtid(r, table)),
                    own(&one, wtid(0, table)),
                    "window {r} table {table:?}'s region"
                );
            }
        }
        assert_eq!(
            own(&packed, packed.write_rows()),
            own(&one, one.write_rows())
        );
    }

    /// A launch's step states the launch's own extent at its body's baked walk: `Sequence` is
    /// `(width, 1)`, `Batch` is `(1, width)`, whatever the wiring's own pair; the walk is the
    /// rung's record (`RungBody::walk`).
    #[test]
    fn a_launch_steps_at_its_own_extent_and_its_bodys_walk() {
        let w = |n: u32| crate::wiring::RungWidth::of_baked_rows(n).expect("a nonzero width");
        let pair_of = |s: PagedStep| (s.extent.per_request().get(), s.extent.requests().get());
        let body = step().on_sequence_body(w(3), wb(2));
        assert_eq!((body.rows(), body.walk.get(), body.reach()), (3, 2, 8));
        assert_eq!(
            pair_of(*body),
            (3, 1),
            "a launch on the wiring's own width re-derives its pair"
        );
        // ⭐ THE WORKER'S REAL SHAPE: a chunk narrower than the wiring's representative width —
        // the prefill ladder stages a 4-row chunk under a 3-per-request wiring.
        let wide = PagedStep {
            extent: pair(3, 2),
            ..step()
        };
        assert_eq!(
            pair_of(*wide.on_sequence_body(w(4), wb(2))),
            (4, 1),
            "a chunk narrower than the wiring's width still states its own rows"
        );
        let decode = PagedStep {
            extent: pair(1, 1),
            ..step()
        };
        let body = decode.on_batch_body(w(4), wb(2));
        assert_eq!(
            pair_of(*body),
            (1, 4),
            "a batch launch is one row per request"
        );
        assert_eq!(body.paged_rows, PagedRows::Batch);
    }

    /// ⭐ THE PACKED LAUNCH'S EXTENT — the wiring's OWN stated pair, kept verbatim: a packed
    /// rung's wiring is not a representative of a tape baked at several widths (the bake
    /// minted `(w, s)` for that rung), and a wave launch IS that pair, so nothing but the walk —
    /// the body's own record — is the launch's.
    #[test]
    fn a_packed_launch_keeps_the_wirings_own_pair() {
        let packed = PagedStep {
            extent: pair(3, 2),
            ..step()
        };
        let body = packed.on_body_packed(wb(2));
        assert_eq!((body.rows(), body.walk.get(), body.reach()), (6, 2, 8));
        assert_eq!(
            (
                body.extent.per_request().get(),
                body.extent.requests().get()
            ),
            (3, 2),
            "the wiring's own pair, verbatim — the launch IS the pair"
        );
    }

    #[test]
    fn a_step_past_the_request_s_blocks_is_refused() {
        let s = step();
        assert!(page_table(&s, &pages(&[2]), &StepRows::new(3, 3, 2).unwrap()).is_err());
        assert!(write_rows(&s, &pages(&[2, 9]), &StepRows::new(3, 0, 1).unwrap()).is_err());
    }

    /// A bundle whose attention walks two of the pool's four blocks serves a chunk over a cached
    /// prefix while both sit inside those blocks, and refuses the step that runs past them.
    #[test]
    fn a_step_past_the_bundle_s_walk_is_refused() {
        let s = PagedStep {
            walk: wb(2),
            ..step()
        };
        assert_eq!(s.reach(), 8);
        let blocks = pages(&[3, 1, 0]);
        assert!(page_table(&s, &blocks, &StepRows::new(3, 5, 3).unwrap()).is_ok());
        let past = StepRows::new(3, 6, 3).unwrap();
        assert!(page_table(&s, &blocks, &past).is_err());
        assert!(write_rows(&s, &blocks, &past).is_err());
    }

    #[test]
    fn cached_rows_land_on_their_pages() {
        let s = step();
        let hd = 2;
        // Five cached tokens, token t's values t·10 + (head·2 + d).
        let cache: Vec<f32> = (0..5)
            .flat_map(|t| (0..4).map(move |j| (t * 10 + j) as f32))
            .collect();
        let pool = pool_of_rows(&s, hd, &pages(&[3, 1]), &cache, 5).unwrap();
        // Token 4 is block 1 (page 1) slot 0: head 1 at pool row (1·2 + 1)·4 + 0 = 12.
        assert_eq!(&pool[12 * hd..13 * hd], &[42.0, 43.0]);
        // Token 0 is page 3 slot 0, head 0 at pool row 24.
        assert_eq!(&pool[24 * hd..25 * hd], &[0.0, 1.0]);
    }
}
