// SPDX-License-Identifier: Apache-2.0
//! The card's forward: one launch on the resident session, the decode submit/collect, and the
//! sampler's seat laws.

#[cfg(feature = "spyre-hw")]
use crate::card::pool::*;
use crate::spyre_forward::*;
#[cfg(feature = "spyre-hw")]
use crate::spyre_types::SuperDscSession;
use crate::spyre_types::*;
use crate::spyre_worker::*;
use scratchy_serving_worker::error::ExecutorResult;
#[cfg(feature = "spyre-hw")]
use scratchy_target_spyre::paged_step::{BatchSeq, StepRows};
#[cfg(not(feature = "spyre-hw"))]
use scratchy_target_spyre::runner::SpyreSession;

/// ⭐ #32 (c3) — A SUBMITTED LAUNCH THAT PICKS: the launch is on the card, the
/// idx-stick read is enqueued, nothing collected. Everything the collect half
/// needs to turn the ring slot back into tokens — a decode step's picks, or a
/// prompt-final chunk's first generated token. The RUNG INDEX travels beside
/// it in the caller, because each rung owns its own session and only that
/// session's executor can finish the read.
pub(crate) struct SubmittedDecode {
    /// What was submitted — the step-segment table's row the collect lands in.
    pub(crate) kind: scratchy_serving_worker::step_segs::StepKind,
    pub(crate) read: scratchy_target_spyre_card::superdsc_exec::DeferredRead,
    /// The step the pick belongs to, on every card it spans — its collect hands the step
    /// back retired on every card ([`collect_decode_tokens`]).
    pub(crate) step: crate::card::types::StepLanding,
    /// The launch's own typed width ([`SeatWidth`]) the submit half minted.
    pub(crate) rows: SeatWidth,
    /// The idx stick's own row size in i32 words — the seat's typed readback
    /// fact, so the collect half decodes at the placement's own width.
    pub(crate) idx_row_words: u32,
    pub(crate) result_id: u32,
    pub(crate) vocab: usize,
    /// ⭐ THE SEAT'S OWN LOGITS, DEFERRED BESIDE THE PICK — armed only at
    /// `debug`: the same step's `[rows, pad_vocab]` f16 result the on-card
    /// sampler consumed, read through the same ring door and the same
    /// stream order (enqueued right behind the idx stick, so the next step's
    /// write cannot pass it). The collect half states each row's top-2
    /// margin beside the pick — the fact that decides whether a reply that
    /// differs between two batch compositions is a near-tie either fp order
    /// may take, or a row computed wrong. `(read, seat's logits tid,
    /// pad_vocab)` — the facts the submit half held; nothing is re-derived.
    pub(crate) dbg_seat: Option<(
        scratchy_target_spyre_card::superdsc_exec::DeferredRead,
        u32,
        usize,
    )>,
    /// ⭐ THE SEAT'S OWN STAGED TABLES, DEFERRED BESIDE THE PICK — armed only
    /// at `debug`: the greedy-draw localization's staged byte-groups (auditor
    /// order 2026-10-27), each read through the same ring door and the same
    /// stream order as the pick, and stated at the drain by
    /// [`log_seat_tables`] — the readback runs where the collect runs and
    /// never blocks a submit. See [`SeatTables`].
    pub(crate) dbg_tables: Option<SeatTables>,
}

/// ⭐ THE SEAT'S OWN STAGED TABLES, DEFERRED BESIDE THE PICK — the greedy-draw
/// localization's staged byte-groups (auditor order 2026-10-27), read back as
/// facts, never as gates:
///   * THE SEAT — the four seed-word tables and `inv_t`, each row's word at
///     its stick head through the same scatter law [`sample_binds`] staged
///     (zeros or a greedy quadruple on a sampled row ⇒ the seat path: the
///     worker binds greedy whatever the params);
///   * THE HASH CHAIN'S UNIFORM TABLES — hc1/hc2/hc3/c256 and the lane
///     table, staged at load. A noise CONSTANT across lanes is exactly the
///     greedy signature — a per-lane constant added to every score cannot
///     move the argmax — and the hash is the only lane-varying term in the
///     noise. Row 1's head reading 0 where row 0's holds the constant is the
///     DENSE-STAGING signature: the table was staged `rows` words dense
///     instead of one word at every row's stick head.
///
/// The order's third byte-group — the logits row's argmax beside the pick —
/// is the same collect's `DECODE_READBACK` line ([`log_decode_top2`]): one
/// fact, one line, never restated here.
pub(crate) struct SeatTables {
    /// One read per seed-word table of the quadruple `(seed_lo, seed_hi,
    /// step, greedy_gate)`, the seat's own order — `(read, tid, row stride in
    /// words)`. The gate table's stride is its own (the β reservation is
    /// twice the others'), so each row's word is read at the head the
    /// staging wrote, never at a re-derived stride.
    seeds: Vec<(
        scratchy_target_spyre_card::superdsc_exec::DeferredRead,
        u32,
        u32,
    )>,
    /// The temperature reciprocal's read — `(read, tid, row stride)`; an f32
    /// word at the same stick geometry the seed tables stage.
    invt: (
        scratchy_target_spyre_card::superdsc_exec::DeferredRead,
        u32,
        u32,
    ),
    /// hc1/hc2/hc3/c256 in order — `(read, tid)`; `None` when the bake placed
    /// that table for nobody (itself a finding: NOT-IN-CONSTS).
    hash: [Option<(scratchy_target_spyre_card::superdsc_exec::DeferredRead, u32)>; 4],
    /// The lane table's first words — `None` when not placed.
    lane: Option<(scratchy_target_spyre_card::superdsc_exec::DeferredRead, u32)>,
    /// The launch's own typed width — the row count the seat was staged at
    /// and every table is read back at.
    rows: usize,
}

/// Defer the seat readback's reads — one ring slot per byte-group, enqueued
/// behind the launch's forward in the pick's own stream order, so the bytes
/// the drain reads are THIS launch's seat (the tables staged at load read the
/// same every time; the seat's own words change every step, and the read
/// lands behind the preamble H2D that staged them). A SEAT read the door
/// refuses drops the whole readback (it never gates the run); a uniform table
/// the bake placed for nobody is carried as `None` and stated as the finding
/// it is.
fn defer_seat_tables(
    pf: &mut SuperDscSession,
    seat: &scratchy_target_spyre::wiring::SampleSeat,
    width: SeatWidth,
    b: &BundleMeta,
) -> Option<SeatTables> {
    // A placement's first `words` words, deferred — `None` names a read the
    // door refused.
    fn defer_words(
        pf: &mut SuperDscSession,
        tid: u32,
        words: usize,
    ) -> Option<scratchy_target_spyre_card::superdsc_exec::DeferredRead> {
        pf.defer_read_tensor_ring(
            scratchy_target_spyre::bundle_code::PlaceId::Act(tid),
            words * 4,
        )
        .ok()
    }
    // A staged table's `(tid, rows)` by its kernel operand number (the doc
    // order in `sample_staged_tables`).
    fn uniform(
        consts: &'static [(u32, scratchy_target_spyre::wiring::LoadConst)],
        operand: u8,
    ) -> Option<(u32, usize)> {
        consts.iter().find_map(|&(tid, k)| match k {
            scratchy_target_spyre::wiring::LoadConst::SampleTable {
                operand: o, rows, ..
            } if o == operand => Some((tid, rows as usize)),
            _ => None,
        })
    }
    let rows = width.get();
    let mut seeds = Vec::with_capacity(seat.seed_words.len());
    for (k, &tid) in seat.seed_words.iter().enumerate() {
        // The gate table alone reserves the β sweep — twice the stride — so
        // the read takes the table's OWN row stride ([`sample_binds`]'s law,
        // never re-derived here).
        let stride = if k == 3 {
            seat.gate_row_words
        } else {
            seat.seed_row_words
        };
        seeds.push((defer_words(pf, tid, rows * stride as usize)?, tid, stride));
    }
    let invt_stride = seat.seed_row_words;
    let invt = (
        defer_words(pf, seat.invt, rows * invt_stride as usize)?,
        seat.invt,
        invt_stride,
    );
    // The u32 stick width — the uniform tables' own readback stride, the
    // staging's `stage_col_stick_heads` law derived from the format once
    // (the ladder's one derivation). The seat's word tables do NOT share it
    // by accident: their strides are the seat's own typed facts, carried per
    // read above.
    const U32_ELEMS_PER_STICK: usize =
        <ktir_superdsc::superdsc_opspec::SenUint32 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
            as usize;
    // ⭐ THE PLACEMENT IS THE LAUNCH'S ROWS on a batched rung: the wiring's
    // kind carries the single-request meta while the rung's graph mints the
    // table at the baked width, so reading the LAUNCH's width (max'd with the
    // table's own) is what measures whether every stick head the launch
    // addresses actually holds the constant — a staged one-word stream
    // leaves rows past 0 reading ZERO.
    let mut hash: [Option<(scratchy_target_spyre_card::superdsc_exec::DeferredRead, u32)>; 4] =
        [None, None, None, None];
    for (h, operand) in [(0usize, 10u8), (1, 11), (2, 12), (3, 13)] {
        hash[h] = uniform(b.wiring.load_consts, operand).and_then(|(tid, trows)| {
            defer_words(pf, tid, trows.max(rows) * U32_ELEMS_PER_STICK).map(|r| (r, tid))
        });
    }
    let lane = uniform(b.wiring.load_consts, 14)
        .and_then(|(tid, _)| defer_words(pf, tid, 4).map(|r| (r, tid)));
    Some(SeatTables {
        seeds,
        invt,
        hash,
        lane,
        rows,
    })
}

/// ⭐ WHAT A LAUNCH'S SUFFIX DOES, AS THE LAUNCH'S TYPE — whether it picks. A launch is staged and
/// submitted the same way whatever its end ([`run_card_launch`] is one body); the end decides only
/// whether the suffix runs and whether a pick's read is deferred behind it. So a decode step
/// cannot come back without its pick, and a chunk that does not finish its prompt cannot come
/// back with one: the caller names the end the request's own state gives it ([`Picks`] for a
/// decode, a prompt-final chunk, a wave that finishes a prompt; [`Forwards`] otherwise).
pub(crate) trait LaunchEnd {
    /// The suffix this end launches.
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch;
    /// What this end's read needs of the launch's sampler seat — taken before anything stages.
    type Seat<'s>;
    /// What the launch hands back.
    type Out;
    /// The end's seat, from the launch's own `(seat, width)` pair: [`Picks`] refuses a bundle
    /// that mints no draw — before anything stages.
    fn seat<'s>(
        seat: Option<(&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth)>,
        b: &BundleMeta,
    ) -> ExecutorResult<Self::Seat<'s>>;
    /// After the doorbell: defer what this end owes, and ARM THE STEP'S LANDING on the lead
    /// card's step queue — the read's own landing when this end picks (it fires behind the
    /// forward on the FIFO, so waiting it proves the forward retired), the forward latch when
    /// it does not — feeding the busy probe the same landing's peek. The duration returned is
    /// the defer's own (the step-segment table's `defer` row), `None` when nothing was
    /// deferred.
    fn defer(
        pf: &mut SuperDscSession,
        seat: Self::Seat<'_>,
        b: &BundleMeta,
        vocab: usize,
        kind: scratchy_serving_worker::step_segs::StepKind,
        step: crate::card::types::StepLanding,
    ) -> ExecutorResult<(Self::Out, Option<std::time::Duration>)>;
}

/// A launch whose pick nobody reads — a prompt chunk that does not finish its prompt, a wave none
/// of whose tails finishes. Its suffix never runs and nothing is read back: the launch is
/// submitted and the host moves on.
pub(crate) struct Forwards;

impl LaunchEnd for Forwards {
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch =
        scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Skipped;
    type Seat<'s> = ();
    type Out = ();

    fn seat<'s>(
        _seat: Option<(&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth)>,
        _b: &BundleMeta,
    ) -> ExecutorResult<Self::Seat<'s>> {
        Ok(())
    }

    fn defer(
        pf: &mut SuperDscSession,
        _seat: (),
        _b: &BundleMeta,
        _vocab: usize,
        _kind: scratchy_serving_worker::step_segs::StepKind,
        step: crate::card::types::StepLanding,
    ) -> ExecutorResult<((), Option<std::time::Duration>)> {
        // ⭐ READLESS: THE LANDING IS THE FORWARD'S OWN LATCH — the queue's depth counts this
        // step until a later collect pops through its own landing behind it, and the busy
        // probe holds its peek across the next submit.
        if let scratchy_target_spyre_card::superdsc_exec::ForwardLatch::Queued(s) = step.lead() {
            pf.lead_steps().arm(s.landing());
            *PRIOR_LANDING.lock().expect("the busy probe's own lock") = Some(s.peek_handle());
        }
        Ok(((), None))
    }
}

/// A launch that picks — a decode step, a prompt's final chunk, a wave that finishes a prompt. Its
/// suffix runs, the minted sampler consumes the `[rows, vocab]` result on the card and leaves the
/// idx stick in its place, and the ONE raw D2H of that stick is deferred into its own ring slot —
/// never a logits read, never a host argmax. The caller collects it through
/// [`collect_decode_tokens`] where it needs the token: the drain, or in-call.
pub(crate) struct Picks;

impl LaunchEnd for Picks {
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch =
        scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Launched;
    type Seat<'s> = (&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth);
    type Out = SubmittedDecode;

    fn seat<'s>(
        seat: Option<(&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth)>,
        b: &BundleMeta,
    ) -> ExecutorResult<Self::Seat<'s>> {
        seat.ok_or_else(|| {
            werr(format!(
                "bundle has no sampler seat (result t{}) — a launch cannot pick without the \
                 minted draw",
                b.result_id
            ))
        })
    }

    fn defer(
        pf: &mut SuperDscSession,
        (seat, seat_width): Self::Seat<'_>,
        b: &BundleMeta,
        vocab: usize,
        kind: scratchy_serving_worker::step_segs::StepKind,
        step: crate::card::types::StepLanding,
    ) -> ExecutorResult<(SubmittedDecode, Option<std::time::Duration>)> {
        let t_defer = std::time::Instant::now();
        // The readback's own byte size — the seat's typed fact (the idx stick's placed row,
        // minted once at the bake), never a recomputed `mq · 64 · 4`, at the launch's one typed
        // width. The RING landing, never the shadow's: the pick is read after the doorbell, with
        // this launch's own preamble H2D possibly still queued behind the card's earlier work, and
        // a ring slot is the one landing no host write can move under that transfer.
        let read = pf
            .defer_read_tensor_ring(
                scratchy_target_spyre::bundle_code::PlaceId::Act(b.result_id as u32),
                seat_width.get() * seat.idx_row_words as usize * 4,
            )
            .map_err(|e| werr(format!("superdsc idx read (t{}): {e}", b.result_id)))?;
        let deferred = t_defer.elapsed();
        // ⭐ READ-BEARING: THE LANDING IS THE READ'S OWN (design §3.8.2 — the D2H already
        // carries it), armed right behind the forward on the FIFO; the busy probe holds its
        // peek across the next submit.
        pf.lead_steps().arm(read.landing());
        *PRIOR_LANDING.lock().expect("the busy probe's own lock") = Some(read.signal());
        // ⭐ THE SEAT'S OWN LOGITS, DEFERRED BESIDE THE PICK (debug only): the
        // ring grows a slot in place for the wider read, and the enqueue's
        // stream order is the idx read's own — the next step on this rung
        // cannot write the seat before this read has taken it.
        let dbg_seat = if tracing::enabled!(tracing::Level::DEBUG) {
            pf.defer_read_tensor_ring(
                scratchy_target_spyre::bundle_code::PlaceId::Act(seat.row),
                seat_width.get() * seat.pad_vocab as usize * 2,
            )
            .ok()
            .map(|r| (r, seat.row, seat.pad_vocab as usize))
        } else {
            None
        };
        // ⭐ THE SEAT'S OWN STAGED TABLES, DEFERRED BESIDE THE PICK (debug
        // only): the greedy-draw localization's byte-groups, each through the
        // same ring door and the same stream order — stated at the drain by
        // [`log_seat_tables`], never blocking this submit.
        let dbg_tables = if tracing::enabled!(tracing::Level::DEBUG) {
            defer_seat_tables(pf, seat, seat_width, b)
        } else {
            None
        };
        Ok((
            SubmittedDecode {
                kind,
                read,
                step,
                rows: seat_width,
                // The collect half's own typed readback fact — the idx
                // stick's row size, carried beside the launch's typed width
                // so the decode law never re-derives it.
                idx_row_words: seat.idx_row_words,
                result_id: b.result_id as u32,
                vocab,
                dbg_seat,
                dbg_tables,
            },
            Some(deferred),
        ))
    }
}

/// ⭐ THE BUSY PROBE'S PROCESS-WIDE STATE, in the same idiom `step_segs` states
/// the reason for: the submit half's borrows (the session, `Shared`, the
/// launcher) cannot thread a worker field, and the lock is uncontended against
/// a step. Holds the LAST-ARMED landing's peek handle — the previous step's,
/// whatever kind it was (a decode's stick read, a chunk's forward latch) —
/// `fired()` is the whole of its surface, so asking "is the card still busy"
/// is a latch read, never a wait.
static PRIOR_LANDING: std::sync::Mutex<Option<scratchy_target_spyre_card::runtime::ReadPeek>> =
    std::sync::Mutex::new(None);

/// ⭐ WHAT ONE CARD LAUNCH'S ROWS ARE, for the paged step: one sequence's rows — a prompt chunk, or
/// the one-request decode — or one token of each of a decode batch's sequences. Each names its KV
/// blocks as pool pages (`paged_step::request_pages` of the scheduler's block table), which the
/// step's tables are built from and which nothing here can recompute: which page holds a block is
/// the scheduler's grant, and it churns.
pub(crate) enum LaunchRows<'a> {
    /// One sequence: its real tokens `tokens` from position `rows.start`, in the pages `blocks` —
    /// a prompt's rows are host facts, so the tokens ride the rows (minted together by
    /// [`LaunchRows::sequence`], `rows.real` IS `tokens.len()`).
    Sequence {
        blocks: &'a [scratchy_target_spyre::paged_step::PoolPage],
        rows: StepRows,
        tokens: &'a [usize],
        /// The request's draw: every baked row runs it — real row `i` at its own position, a pad
        /// row at the last real position it clamps to (the pad row replicates the last real
        /// token's forward, and the CONSUMED pick is the last baked row's, so the pad row carries
        /// the draw the last real row would, or an unfilled rung would pick greedy for a sampled
        /// request).
        draw: Option<&'a SampledDraw>,
    },
    /// A decode batch: one [`DecodeRow`] per live sequence, in slot order; the rung's rows past them
    /// are padding, written at the null slot (`paged_step::batch_sources`), and a padding slot runs
    /// live 0's draw ([`pad_law_of`], the pad clamp) — its pick is never read. Its seeds are the one
    /// launch kind's that may be the card's own ([`DecodeRows::Stable`]).
    Batch(DecodeRows<'a>),
    /// ⭐ A WAVE OF CONTINUATION TAILS on a packed rung — one [`PackedRequest`] per request, dense
    /// from window 0 (request `r` rides window `r`), each request's window `width` rows wide: the
    /// rung's own per-request width, the fact every row law below divides by. The windows past
    /// the live requests are the rung's EMPTY slots (`paged_step::card_step_sources`'s empty-slot
    /// law: their writes reach no request's cache and their answers are read by nobody).
    Packed {
        reqs: &'a [PackedRequest<'a>],
        width: usize,
    },
}

/// ⭐ ONE REQUEST OF A WAVE — its step (pages and rows), its real tokens, and its draw, as one
/// record: the rows are minted FROM the tokens ([`Self::new`]), so the two cannot disagree, and
/// no list of draws or seeds can be another's length. Seat row `r` is request `r`'s folded answer
/// row, so it runs request `r`'s draw at request `r`'s LAST position.
pub(crate) struct PackedRequest<'a> {
    step: scratchy_target_spyre::paged_step::RequestStep<'a>,
    tokens: &'a [usize],
    draw: Option<&'a SampledDraw>,
}

impl<'a> PackedRequest<'a> {
    /// The request's `tokens` from `start`, in its `blocks`, in a `width`-row window. `None` for
    /// no tokens or more than the window holds ([`StepRows::new`]'s own refusal).
    pub(crate) fn new(
        blocks: &'a [scratchy_target_spyre::paged_step::PoolPage],
        width: usize,
        start: usize,
        tokens: &'a [usize],
        draw: Option<&'a SampledDraw>,
    ) -> Option<Self> {
        Some(PackedRequest {
            step: scratchy_target_spyre::paged_step::RequestStep {
                blocks,
                rows: StepRows::new(width, start, tokens.len())?,
            },
            tokens,
            draw,
        })
    }
}

/// ⭐ ONE LIVE ROW OF A DECODE BATCH — its sequence's pages and the position of the one token it
/// decodes, its request's draw at that position, and its seed `S`: the host's token on a churned
/// seating (`usize`), nothing on a stable one (`()` — the card's own ChainStage writes are each
/// seat's seed). One record per row, so the seeds, the draws and the sequences cannot be lists of
/// different lengths.
pub(crate) struct DecodeRow<'a, S> {
    pub(crate) seq: BatchSeq<'a>,
    pub(crate) draw: Option<&'a SampledDraw>,
    pub(crate) seed: S,
}

/// ⭐ A DECODE BATCH'S LIVE ROWS, BY WHERE THEIR SEEDS COME FROM — every row's is the host's, or
/// every row's is the card's own; never a mix, never a count to check.
pub(crate) enum DecodeRows<'a> {
    /// A churned seating: each row's seed is the host's token.
    Churned(&'a [DecodeRow<'a, usize>]),
    /// A stable seating: each seat's seed is the card's own write.
    Stable(&'a [DecodeRow<'a, ()>]),
}

impl<'a> DecodeRows<'a> {
    /// The live rows.
    fn len(&self) -> usize {
        match self {
            DecodeRows::Churned(r) => r.len(),
            DecodeRows::Stable(r) => r.len(),
        }
    }

    /// Live row `i`'s sequence.
    fn seq(&self, i: usize) -> BatchSeq<'a> {
        match self {
            DecodeRows::Churned(r) => r[i].seq,
            DecodeRows::Stable(r) => r[i].seq,
        }
    }

    /// Live row `i`'s draw.
    fn draw(&self, i: usize) -> Option<&'a SampledDraw> {
        match self {
            DecodeRows::Churned(r) => r[i].draw,
            DecodeRows::Stable(r) => r[i].draw,
        }
    }
}

impl<'a> LaunchRows<'a> {
    /// ⭐ ONE SEQUENCE'S LAUNCH, its rows minted FROM its tokens — `tokens.len()` real rows from
    /// `start` in a `width`-row chunk, so the rows and the seeds cannot disagree. `None` for a
    /// chunk of no tokens or more tokens than the chunk holds ([`StepRows::new`]'s own refusal).
    pub(crate) fn sequence(
        blocks: &'a [scratchy_target_spyre::paged_step::PoolPage],
        width: usize,
        start: usize,
        tokens: &'a [usize],
        draw: Option<&'a SampledDraw>,
    ) -> Option<Self> {
        Some(LaunchRows::Sequence {
            blocks,
            rows: StepRows::new(width, start, tokens.len())?,
            tokens,
            draw,
        })
    }
}

impl LaunchRows<'_> {
    /// THE POSITION THE BODY IS SELECTED BY — the session's `step_body(p)` picks the narrowest walk
    /// reaching `p + 1` positions, so `p` is the last position any row of the launch reaches.
    fn last_pos(&self) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.end() - 1,
            LaunchRows::Batch(rows) => (0..rows.len()).map(|i| rows.seq(i).pos).max().unwrap_or(0),
            // The deepest position ANY request reaches — the body the session selects must
            // walk to every request's keys, not one of them.
            LaunchRows::Packed { reqs, .. } => {
                reqs.iter().map(|q| q.step.rows.end()).max().unwrap_or(1) - 1
            }
        }
    }

    /// The live rows — a sequence's real tokens, a batch's sequences, or a wave's every
    /// request's real rows.
    fn live(&self) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.real(),
            LaunchRows::Batch(rows) => rows.len(),
            LaunchRows::Packed { reqs, .. } => reqs.iter().map(|q| q.step.rows.real()).sum(),
        }
    }

    /// Bound row `r`'s position — the position of the live row it is (the same row
    /// [`Self::seed_of`] reads, never a second statement of the pad law): a sequence's pad row
    /// repeats its last real token (`StepRows::pos`), a batch's pad row is live 0 (its write lands
    /// at the null slot, so what it computes is never read), and a wave's row is its window's
    /// request's row.
    fn pos(&self, r: usize) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.pos(r),
            LaunchRows::Batch(rows) => rows.seq(batch_live(rows.len(), r)).pos,
            LaunchRows::Packed { reqs, width } => {
                let (req, row) = packed_row(reqs.len(), *width, r);
                reqs[req].step.rows.pos(row)
            }
        }
    }

    /// Bound row `r`'s host seed — the token of the live row it is: a sequence's by its pad law, a
    /// batch's by [`batch_live`] off the row's own record, a wave's by [`packed_row`] off its
    /// window's request's own tokens. `None` only for a stable decode seating, whose seeds are the
    /// card's own.
    fn seed_of(&self, r: usize) -> Option<usize> {
        match self {
            LaunchRows::Sequence { rows, tokens, .. } => Some(tokens[rows.live(r)]),
            LaunchRows::Batch(DecodeRows::Churned(rows)) => {
                Some(rows[batch_live(rows.len(), r)].seed)
            }
            LaunchRows::Batch(DecodeRows::Stable(_)) => None,
            LaunchRows::Packed { reqs, width } => {
                let (req, row) = packed_row(reqs.len(), *width, r);
                Some(reqs[req].tokens[reqs[req].step.rows.live(row)])
            }
        }
    }
}

/// ⭐ A DECODE BATCH'S PAD LAW, ONCE — bound row `r` of a batch of `live` sequences is sequence `r`,
/// and a row past them is live 0 (its write lands at the null slot, so what it computes is never
/// read). [`LaunchRows::pos`] and [`LaunchRows::seed_of`] both read it.
fn batch_live(live: usize, r: usize) -> usize {
    if r < live { r } else { 0 }
}

/// ⭐ A WAVE'S ROW LAW, ONCE — bound row `r` of a wave of `live` requests in windows `width` rows
/// wide is window `r / width`'s row `r % width`; a row of an EMPTY window (past the live requests)
/// is request 0's last row, which its pad law clamps to its last real one — the same clamp a
/// decode's pad rows take. `(request, row in its window)`; [`LaunchRows::pos`] and
/// [`LaunchRows::seed_of`] both read it.
fn packed_row(live: usize, width: usize, r: usize) -> (usize, usize) {
    if r / width < live {
        (r / width, r % width)
    } else {
        (0, width - 1)
    }
}

/// ⭐ THE SEAT'S LAUNCH WIDTH — the typed row count a launch binds and reads
/// the per-step seat at. `b` is the one-request decode's meta borrowed for
/// its tensor ids, so its seat states `rows = 1`; a batched launch at `mq`
/// rows binds and reads `mq` rows of the per-step seat, and a prompt keeps
/// the prefill rung's own row count verbatim (its draw is the FOLDED single
/// row). Minted by ONE fn ([`SeatWidth::of_launch`]) from the seat and the
/// launch's own rows, so no call site spells a number — the width a
/// batching launch takes is this type's value, never a field overwritten on
/// a copy of the seat.
///
/// ⭐ NON-EMPTY BY TYPE: a batched launch's width is the rung's own
/// ([`RungWidth`], non-zero at its mint), and a seat that bakes zero rows
/// refuses at the ONE mint — no draw can land in a zero-row seat — so every
/// width a pick law divides by has a last row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeatWidth(std::num::NonZeroUsize);

impl SeatWidth {
    /// The ONE mint — the launch's own row count over the seat. A batched
    /// launch takes the rung's width (non-zero by [`RungWidth`]'s own type);
    /// every other launch takes the seat's baked row count, and a seat that
    /// bakes zero rows refuses here — the bake's gate, stated once.
    fn of_launch(
        seat: &scratchy_target_spyre::wiring::SampleSeat,
        rows_in: &LaunchRows<'_>,
        width: ktir_superdsc::sdsc_abstract::RungWidth,
    ) -> ExecutorResult<Self> {
        let rows = match rows_in {
            LaunchRows::Batch { .. } => width.count(),
            _ => seat.rows as usize,
        };
        Ok(Self(std::num::NonZeroUsize::new(rows).ok_or_else(
            || werr("the launch's seat bakes zero rows — no draw can land in it".to_string()),
        )?))
    }

    pub(crate) fn get(self) -> usize {
        self.0.get()
    }
}

impl SubmittedDecode {
    /// ⭐ ONE SLOT PER SEAT ROW THE LAUNCH LAID — the submitted step hands
    /// out its own slots ([`SeatWidth::slots`], the only mint), so every
    /// reader — the owed rows a submit lays, the exit's laid rows, the drain
    /// — consumes the launch's own, and none mints a second count.
    pub(crate) fn slots(&self) -> impl Iterator<Item = crate::card::exec::SeatSlot> {
        self.rows.slots()
    }
}

/// ⭐ THE SUFFIX'S MINTED SAMPLER, ONE BUNDLE: where the seeds come from and the per-row
/// seat laws — the facts that describe the launch's sampling half rather than its forward
/// body. Whether the suffix runs at all is the launch's END, its type ([`LaunchEnd`]).
pub(crate) struct SamplerLaws<'a> {
    // ⛔ THE SEED LAW, NOT A TOKEN LIST. The device writes a decode step's seeds itself (each
    // step's ChainStage decomposes its pick into the persistent sticks), so the host binds seeds
    // ONLY where the card cannot have: a request's first step on a rung session, a churned seat, a
    // rung switch. `SeedSource::OnCard` is that statement — a stable seating — and binds nothing.
    // A prompt chunk's rows are the prompt's own tokens, always `Host`.
    pub(crate) seeds: ktir_superdsc::sdsc_abstract::SeedSource<'a>,
    // ⭐ THE SEAT LAWS THIS LAUNCH'S ROWS RUN UNDER — one law per row the suffix's sampler picks
    // for, staged before anything runs. A [`Forwards`] launch's suffix never runs, so the value it
    // passes is inert — but it is still that request's own.
    pub(crate) laws: SeatLaws<'a>,
}

/// ⭐ ONE CARD LAUNCH ON THE PAGED STEP — the forward tape at the rung's `width` rows, the step's
/// tables for the body that runs, and the minted sampler's seat; then the launch.
///
/// ⭐ THE BODY IS ASKED FIRST. The session selects the narrowest walk that reaches the launch's last
/// position (`SuperDscSession::step_body`), and the step the host stages is THAT body's, at each
/// class's walk its rung records (`StepBody::walks`): the page table one block per trip, the mask
/// stack one tile per trip. The launch is handed the same position, so the body staged for and the body launched
/// are one body by construction.
///
/// `b` is the wiring the rung runs under — its own for a prompt chunk and the one-request decode,
/// the one-request decode's for a decode batch rung (the same tape at `width` rows, addressed by
/// fingerprint; `width` is the rung's own baked row count, which every extent here is sized by).
///
/// ⭐⭐ EVERY LAUNCH IS SUBMITTED, NONE IS WAITED ON. A decode step, every chunk of a prompt and a
/// wave of tails all take this one body: stage, submit on the card's launch stream
/// (`SuperDscSession::submit_bound`), and — when the launch's END ([`LaunchEnd`]) picks — defer
/// the pick's read and arm the step's landing on the lead card's queue. Nothing here waits on the
/// card: a prompt's chunks queue back to back behind each other whichever rung's session each
/// rides, and the host returns from a chunk that does not finish its prompt while the card is
/// still running it. The one host wait a prompt ever meets is its first generated token's read,
/// which the caller takes ([`collect_decode_tokens`]).
pub(crate) fn run_card_launch<E: LaunchEnd>(
    rows_in: LaunchRows<'_>,
    sh: &Shared<'_>,
    pf: &mut SuperDscSession,
    b: &BundleMeta,
    width: ktir_superdsc::sdsc_abstract::RungWidth,
    sampler: SamplerLaws<'_>,
) -> ExecutorResult<E::Out> {
    let SamplerLaws {
        seeds,
        laws: seat_laws,
    } = sampler;
    let (h, vocab) = (sh.hidden, sh.vocab);
    let mq = width.count();
    let live = rows_in.live();
    if live == 0 || live > mq {
        return Err(werr(format!(
            "card launch: {live} live row(s) in a {mq}-row rung"
        )));
    }
    let seq_pos = rows_in.last_pos();
    let t_stage = std::time::Instant::now();
    // ⭐ THE BODY THAT RUNS, AND ITS STEP.
    let body = pf.step_body(seq_pos).map_err(|e| {
        werr(format!(
            "card launch at {seq_pos}: the session could not say which body runs: {e}"
        ))
    })?;
    // ⭐ EACH CLASS'S WALK IS ITS RUNG'S BAKED RECORD (`RungBody::walk`), never re-derived here.
    let walks = body.walks().ok_or_else(|| {
        werr(format!(
            "card launch at {seq_pos}: the session selected a body with no ladder rung — an \
             unrolled bundle, which states no walk to stage"
        ))
    })?;
    // ⭐ EVERY CLASS'S STEP, at the body that runs — a hybrid model's attention geometries each
    // carry their own tables, staged side by side. The extent law is the launch's own kind: a
    // sequence launch re-derives its pair from its rows, a decode batch from its count, and a
    // WAVE keeps the packed rung's wiring's own pair (`on_body_packed`): the bake minted
    // `(w, s)` for that rung, and the wave IS that pair, so there is nothing to re-derive.
    if b.wiring.paged.is_empty() {
        return Err(werr(
            "this bundle states no paged step — its attention has no pools",
        ));
    }
    // ⭐ EACH CLASS'S STEP, AS THE KIND ITS LAUNCH IS, STAGED BY THAT KIND'S STAGER — the step is
    // minted for the launch at its class's baked walk (`on_sequence_body` / `on_batch_body` /
    // `on_body_packed`, total), so no stager asks what its rows are. The records are the classes'
    // in the wiring's order (the bake's `rung_bodies` states the order and the count).
    let staging = |e: scratchy_target_spyre::paged_step::PagedStepError| {
        werr(format!("card launch at {seq_pos}: paged step: {e}"))
    };
    // A decode batch's sequences and a wave's requests' steps, in slot / window order — the
    // records' own, read once for every class.
    let batch_seqs: Vec<BatchSeq<'_>> = match &rows_in {
        LaunchRows::Batch(rows) => (0..rows.len()).map(|i| rows.seq(i)).collect(),
        LaunchRows::Sequence { .. } | LaunchRows::Packed { .. } => Vec::new(),
    };
    let wave_steps: Vec<scratchy_target_spyre::paged_step::RequestStep<'_>> = match &rows_in {
        LaunchRows::Packed { reqs, .. } => reqs.iter().map(|q| q.step).collect(),
        LaunchRows::Sequence { .. } | LaunchRows::Batch(_) => Vec::new(),
    };
    let staged: Vec<(
        scratchy_target_spyre::wiring::PagedStep,
        scratchy_target_spyre::paged_step::CardSources,
    )> = b
        .wiring
        .paged
        .iter()
        .zip(walks)
        .map(|(&s, rung)| -> ExecutorResult<_> {
            Ok(match &rows_in {
                // One request's list: a sequence launch is one request today — the packing that
                // widens this list is the concurrent-prefill rung's own step, not this front's.
                LaunchRows::Sequence { blocks, rows, .. } => {
                    let step = s.on_sequence_body(width, rung.walk);
                    let card = scratchy_target_spyre::paged_step::card_step_sources(
                        &step,
                        &[scratchy_target_spyre::paged_step::RequestStep {
                            blocks,
                            rows: *rows,
                        }],
                    )
                    .map_err(staging)?;
                    (*step, card)
                }
                LaunchRows::Batch(_) => {
                    let step = s.on_batch_body(width, rung.walk);
                    let card =
                        scratchy_target_spyre::paged_step::card_batch_sources(&step, &batch_seqs)
                            .map_err(staging)?;
                    (*step, card)
                }
                // ⭐ THE WAVE'S OWN STEPS, one window per request — `card_step_sources` stages
                // each request's three tables at its window's own tids and the empty slots past
                // the live ones as no request's.
                LaunchRows::Packed { .. } => {
                    let step = s.on_body_packed(rung.walk);
                    let card =
                        scratchy_target_spyre::paged_step::card_step_sources(&step, &wave_steps)
                            .map_err(staging)?;
                    (*step, card)
                }
            })
        })
        .collect::<ExecutorResult<_>>()?;
    let (steps, card): (
        Vec<scratchy_target_spyre::wiring::PagedStep>,
        Vec<scratchy_target_spyre::paged_step::CardSources>,
    ) = staged.into_iter().unzip();
    // ⭐ THE ROWS' OWN SEEDS, ONE TOKEN PER BOUND ROW — a pad row takes its live row's
    // (`LaunchRows::seed_of`). A prompt chunk's and a wave's rows carry their tokens (minted from
    // them, so the count is the rows'); a decode batch's are each live row's own record on a
    // churned seating, or the card's own on a stable one (its ChainStage writes, which bind
    // nothing) — every row's seed or none, by the variant.
    let host_seeded = !matches!(rows_in, LaunchRows::Batch(DecodeRows::Stable(_)));
    let tokens: Vec<usize> = (0..mq).filter_map(|r| rows_in.seed_of(r)).collect();
    for &tok in &tokens {
        if tok >= vocab {
            return Err(werr(format!("card launch: token {tok} >= vocab {vocab}")));
        }
    }
    let positions: Vec<u32> = (0..mq).map(|r| rows_in.pos(r) as u32).collect();
    // The stick-padded row count the constants' tables are laid at — whole
    // fp16 sticks, the pool's own `POOL_STICK` (the emitter's own pad law),
    // never a literal 64.
    let stick = ktir_superdsc::sdsc_abstract::POOL_STICK as usize;
    // (`h` is whole sticks by the bake's own proof, `emit_superdsc_wiring`.)
    let mq_pad = mq.div_ceil(stick) * stick;
    let launch_rows = scratchy_target_spyre::wiring::StagedRows::of_rung(width);
    // ⭐ THE SESSION'S OWN FACTS: the constants this launch's bundle placed, index for index —
    // never the wiring's bundle's (a decode batch rung runs under the one-request decode's wiring).
    let consts = scratchy_target_spyre::wiring::synthetic_constants(&pf.bake_facts().constant_env(
        b.wiring,
        mq_pad,
        launch_rows,
    ));
    let shape = b.wiring.forward_shape_within(
        scratchy_target_spyre::wiring::RowCapacity::of_baked_rung(width),
        launch_rows,
        steps,
        consts.len(),
    );
    let inputs = scratchy_target_spyre::forward_tape::ForwardInputs {
        hidden: h,
        embed_tokens: sh.embed_tokens,
        tokens: &tokens,
        // ⭐ THE SEED LAW'S WIRE SPELLING: a decode launch seeds the sticks only in the `Host` arm;
        // an `OnCard` launch passes `None` and the launcher's ChainSeed steps stage nothing. A
        // prompt chunk's tape has no ChainSeed step, so `Some` there is inert.
        chain_seeds: host_seeded.then_some(&tokens[..]),
        positions: &positions,
        consts: &consts,
        stick_major: true,
        paged: Some(card.as_slice()),
    };
    let fsteps = shape.steps();
    let fops = scratchy_target_spyre::forward_tape::operands(&fsteps);
    let ftape = scratchy_target_spyre::forward_tape::tape_steps(&fsteps, &fops);
    let mut launcher = ForwardLauncher {
        shape: &shape,
        steps: &fsteps,
        inputs: &inputs,
        staged: None,
        tables: Vec::new(),
        acts: Vec::with_capacity(fsteps.len()),
        acts_i32: Vec::new(),
        seeds: Vec::new(),
        card_owned_sticks: Vec::new(),
        launched: false,
    };
    scratchy_subtile::host_tape::play(
        &scratchy_subtile::host_tape::HostTape { steps: &ftape },
        &mut launcher,
    )
    .map_err(|e| werr(format!("card forward tape: {e}")))?;
    debug_assert!(launcher.launched, "the tape must reach its device step");
    // ⭐⭐⭐ THE ONCARD HAND-OFF, BEFORE THIS LAUNCH'S REFILL. The sticks the skip named are
    // the card's from this step on: dropping them from the executor's persistent maps here —
    // ahead of the launch below — is what stops THIS submit's preamble H2D from re-sending the
    // last `Host` seed over the previous step's ChainStage pick. A later churned seating
    // re-binds its seeds from the collected picks, re-inserting them.
    for id in &launcher.card_owned_sticks {
        pf.hand_to_card(*id);
    }
    let tables = launcher.tables;
    let acts = launcher.acts;
    let mut acts_i32 = launcher.acts_i32;
    let seeds = launcher.seeds;
    // ⭐ EVERY LAUNCH OF A BUNDLE THAT MINTS THE DRAW BINDS ITS SAMPLER SEAT, every row of it,
    // before anything runs — a [`Forwards`] launch included. Its suffix is skipped, but the
    // seat's five sources are placed in this bundle all the same, and the launch's completeness
    // check (`require_sources_filled`) refuses a placed source nobody wrote. The laws such a
    // launch stages are this request's own, so nothing is invented.
    //
    // ⭐ THE LAUNCH'S SEAT AND WIDTH, BOUND ONCE: the width is [`SeatWidth`]'s
    // ONE mint for the whole launch — the staging block and the end's read
    // below read this one value, never a second mint.
    let seat_launch = match b.wiring.sample_seat.as_ref() {
        Some(seat) => Some((seat, SeatWidth::of_launch(seat, &rows_in, width)?)),
        None => None,
    };
    // ⭐ THE END'S SEAT, TAKEN BEFORE ANYTHING STAGES: a launch that picks takes the launch's own
    // (seat, width) pair as its binding — never a second Option walk and never an unwrap over a
    // guard established lines earlier — and a picking launch whose bundle mints no draw is refused
    // here, before a byte reaches the card.
    // (the pair is `Copy` — a reference and a `Copy` width — so this binding
    // copies it and the staging block below binds its own copy of the same one)
    let end_seat = E::seat(seat_launch, b)?;
    if let Some((seat, seat_width)) = seat_launch {
        let laws: Vec<RowLaw<'_>> = match (seat_laws, &rows_in) {
            // A PROMPT CHUNK: one request, row `r` at its own position, a pad row clamped to the
            // last real one (the consumed pick is the last baked row's, so the pad row carries the
            // draw the last real row would) — every seat row its own.
            LaunchRows::Sequence { rows, draw, .. } => (0..seat_width.get())
                .map(|r| RowLaw {
                    draw: *draw,
                    step: rows.pos(r) as u32,
                })
                .collect(),
            // A DECODE: live row `s` runs its own request's draw at its own position.
            LaunchRows::Batch(rows) => (0..live)
                .map(|s| RowLaw {
                    draw: rows.draw(s),
                    step: rows.seq(s).pos as u32,
                })
                .collect(),
            // ⭐ A WAVE OF TAILS: seat row `r` is request `r`'s folded answer row — its law is
            // request `r`'s draw at request `r`'s LAST position (an empty window's answer runs
            // live 0's, the pad clamp).
            LaunchRows::Packed { reqs, .. } => reqs
                .iter()
                .map(|q| RowLaw {
                    draw: q.draw,
                    step: (q.step.rows.end() - 1) as u32,
                })
                .collect(),
        };
        let laws = BoundLaws::pad(seat_width, live_laws)?;
        acts_i32.extend(sample_binds(seat, &laws)?);
    }
    if flags().phase_time {
        let elems: usize = acts.iter().map(|(_, v)| v.len()).sum();
        eprintln!(
            "[sdsc-host] card_stage={:.2} ms  ({} tables, {} acts, {} f32 built, {} int32 binds)",
            t_stage.elapsed().as_secs_f64() * 1e3,
            tables.len(),
            acts.len(),
            elems,
            acts_i32.len(),
        );
    }
    log_binds(&format!("launch mq={mq} at={seq_pos}"), b.wiring, &acts);
    // ⭐ EVERY CHANNEL OF THE STEP, ONCE — every card binds them into its own shadow on its own
    // thread, then every card rings its doorbell (`SuperDscSession::submit_bound`).
    let binds = scratchy_target_spyre_card::sdsc_runner::StepBinds {
        tables: &tables,
        f32: &acts,
        f16: &[],
        i32: &acts_i32,
        seeds: &seeds,
    };
    // What the step-segment table files this launch under — keyed by the launch's own rows
    // and end, never by a model or a geometry: a decode batch is the decode table's
    // population; a sequence is a middle chunk when its end forwards and the prompt-final
    // chunk when it picks; a wave is the packed row whatever its end.
    let kind = match &rows_in {
        LaunchRows::Batch { .. } => scratchy_serving_worker::step_segs::StepKind::Decode,
        LaunchRows::Packed { .. } => scratchy_serving_worker::step_segs::StepKind::Chunk(
            scratchy_serving_worker::step_segs::ChunkKind::Packed,
        ),
        LaunchRows::Sequence { .. } => scratchy_serving_worker::step_segs::StepKind::Chunk(
            if matches!(
                E::SUFFIX,
                scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Launched
            ) {
                scratchy_serving_worker::step_segs::ChunkKind::Final
            } else {
                scratchy_serving_worker::step_segs::ChunkKind::Middle
            },
        ),
    };
    // ⭐ THE ONE SUBMIT: stage, ring the doorbells, and hand the end its seat. Nothing below
    // waits on the card. The stage's own quiet point is the shadow law's — it waits this
    // session's last preamble H2D, which the card plays at the START of this session's
    // previous step, so the card is still running that step when the stage returns.
    //
    // ⭐ DEPTH AND BUSY ARE READ BEFORE THE DOORBELLS, as the card's own latches state them:
    // the lead card's step-queue depth is the submissions still outstanding (this launch
    // included, +1), and the busy probe holds the LAST-ARMED landing's peek — the previous
    // step's, whatever kind it was. Read here, not after the doorbells: a long chunk is more
    // control blocks than the card's queue holds beside another, so its submit is fed as the
    // card retires the chunk ahead of it, and by its last doorbell that chunk has retired —
    // the card was never idle, and a read there would say it was.
    let busy = PRIOR_LANDING
        .lock()
        .expect("the busy probe's own lock")
        .as_ref()
        .is_some_and(|s| !s.fired());
    let depth = pf.lead_steps().depth() + 1;
    let stage = t_stage.elapsed();
    let t_submit = std::time::Instant::now();
    let (bind, step) = pf
        .submit_bound(&binds, mq, seq_pos, E::SUFFIX)
        .map_err(|e| werr(format!("superdsc submit (mq={mq}, at={seq_pos}): {e}")))?;
    let t_doorbell = std::time::Instant::now();
    let door = t_doorbell.duration_since(t_submit);
    let (out, defer) = E::defer(pf, end_seat, b, vocab, kind, step)?;
    match kind {
        scratchy_serving_worker::step_segs::StepKind::Decode => {
            scratchy_serving_worker::step_segs::record_submit(
                scratchy_serving_worker::step_segs::SubmitSegs {
                    // The cards' binds run inside `submit_bound`, ahead of its doorbells: the
                    // slowest card's is the bind row, and the rest of the span is the submit.
                    bind,
                    submit: door.saturating_sub(bind),
                    defer: defer.unwrap_or_default(),
                    stage: None,
                    total: t_submit.elapsed(),
                    depth,
                    busy,
                },
            );
        }
        scratchy_serving_worker::step_segs::StepKind::Chunk(kind) => {
            scratchy_serving_worker::step_segs::record_chunk(
                scratchy_serving_worker::step_segs::ChunkSegs {
                    kind,
                    stage,
                    door,
                    // The prompt-final pick's fence is recorded at its collect
                    // (`record_collect`), where the one collect door runs it.
                    fence: None,
                    depth,
                    busy,
                },
            );
        }
    }
    Ok(out)
}

/// Every activation a forward binds, against what the BAKE says that tensor is — one line, at
/// `debug`, per launch.
///
/// ⛔ THIS IS THE LIST NOBODY COULD SEE. Both binders build `acts` and hand it to `run_step`, and
/// no log ever stated what was in it. A decode step that staged 96 rows where one is read looked
/// identical, from outside, to one that staged one — the tape's step LIST does not depend on the
/// row count, only the volume does. `expected` comes from the generated wiring's own
/// `tensor_shapes`, so a bind that disagrees with the bundle is visible without a card.
///
/// `<=` is legitimate: a walk body's step stages a prefix of its pool-wide placement. `>` is caught
/// and refused by the executor.
fn log_binds(
    what: &str,
    w: &scratchy_target_spyre::wiring::Wiring,
    acts: &[scratchy_target_spyre::wiring::Bind],
) {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let one = |id: scratchy_target_spyre::bundle_code::PlaceId, got: usize| -> String {
        let want = w
            .tensor_shapes
            .get(id.tid() as usize)
            .map(|&(r, c)| r as usize * c as usize);
        match want {
            Some(n) if n == got => format!("{id}={got}"),
            Some(n) => format!("{id}={got}/{n}{}", if got > n { "!!" } else { "" }),
            None => format!("{id}={got}/?"),
        }
    };
    let f32s: Vec<String> = acts.iter().map(|(id, v)| one(*id, v.len())).collect();
    tracing::debug!(
        "[sdsc-binds] {what}: {} f32 [{}]",
        acts.len(),
        f32s.join(" ")
    );
}

/// The worker's launcher — the third half of the split: spyre supplies the kernels and the tape,
/// this supplies the I/O.
///
/// ⛔ IT COMPUTES NOTHING. Every value a forward binds is [`scratchy_target_spyre::forward_tape::kernel_values`]'s, in the target
/// crate, because none of it touches a session; what is left here is stage → h2d → launch. That
/// is the whole reason the split exists, and it is why one launcher serves both the decode and
/// the batched-prefill regimes — they differ only in the `ForwardInputs` they hand it.
pub(crate) struct ForwardLauncher<'a> {
    pub(crate) shape: &'a scratchy_target_spyre::forward_tape::ForwardShape,
    pub(crate) steps: &'a [scratchy_target_spyre::forward_tape::ForwardStep],
    pub(crate) inputs: &'a scratchy_target_spyre::forward_tape::ForwardInputs<'a>,
    pub(crate) staged: Option<(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::Staged<'a>,
    )>,
    /// ⭐ THE HOST KERNELS' TABLES — each in the card's own fp16, which every card writes into its
    /// own shadow on its own thread ([`scratchy_target_spyre_card::sdsc_runner::StepBinds::tables`]).
    pub(crate) tables: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        Box<dyn scratchy_target_spyre::forward_tape::CardTable + 'a>,
    )>,
    pub(crate) acts: Vec<scratchy_target_spyre::wiring::Bind>,
    /// ⭐ RAW LE 32-bit binds — the paged step's index tables and the chain's seed words. Kept apart
    /// from [`Self::acts`] because they need a DIFFERENT shadow write: a value is re-encoded to the
    /// card's fp16 (`ieee_to_sen_bytes`), an index must be copied verbatim.
    pub(crate) acts_i32: Vec<(scratchy_target_spyre::bundle_code::PlaceId, Vec<u8>)>,
    /// ⭐ THE CHAIN'S SEEDS — per rank, so not in [`Self::acts_i32`]: every card of a sharded world
    /// binds its own vocabulary block's words (`SuperDscSession::stage_step_acts_seeded`).
    pub(crate) seeds: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::ChainSeed,
    )>,
    /// ⭐⭐⭐ THE STICKS THIS LAUNCH HANDS TO THE CARD — filled by the ChainSeed skip below.
    /// An `OnCard` launch's sticks are the CARD'S: the previous step's ChainStage writes them,
    /// and the executor's persistent bind maps must let them go, or every later submit's
    /// refill re-uploads the last `Host` seed over the card's own pick before the gather
    /// reads it (the stuck-seed repetition, pinned on card 2026-10-27). The caller walks
    /// this list through [`SuperDscSession::hand_to_card`] after the tape plays.
    pub(crate) card_owned_sticks: Vec<scratchy_target_spyre::bundle_code::PlaceId>,
    /// Set when the tape's device step runs; the caller reads the logits from there.
    pub(crate) launched: bool,
}

impl scratchy_subtile::host_tape::Launcher for ForwardLauncher<'_> {
    type Error = String;

    fn host_call(&mut self, k: scratchy_subtile::host_tape::KernelId) -> Result<(), Self::Error> {
        let step = self
            .steps
            .get(k.0 as usize)
            .ok_or_else(|| format!("no forward kernel {}", k.0))?;
        // ⭐⭐ THE CHAIN'S SEED SKIP — THE `OnCard` ARM. A
        // stable seating's seeds are the card's own ChainStage writes (the previous step's pick,
        // decomposed into the persistent sticks at its tail), so this launch stages NO seed and
        // the device's gather reads the sticks as they were left. Binding a host seed here would
        // need the PREVIOUS step's pick before this launch's submit — the drain fence the seed
        // law exists to delete.
        //
        // ⛔⛔⛔ AND THE SKIP MUST GO FURTHER THAN "STAGE NOTHING". A previous `Host` launch's
        // seed bind sits in the executor's PERSISTENT maps (`bind_input_raw` lands in `bound`),
        // and the refill re-sends every unkeyed `bound` entry on EVERY submit — so an `OnCard`
        // launch that only skips staging would have its preamble H2D overwrite the sticks with
        // the LAST host seed every step, erasing the card's own ChainStage pick before the
        // gather reads it. The skip therefore NAMES the two sticks for the caller to hand to
        // the card ([`Self::card_owned_sticks`]).
        if step.kernel == scratchy_target_spyre::forward_tape::ForwardKernel::ChainSeed
            && self.inputs.chain_seeds.is_none()
        {
            match self.shape.phase {
                scratchy_target_spyre::forward_tape::ForwardPhase::Decode { chain } => {
                    let s = scratchy_target_spyre::bundle_code::PlaceId::Act(chain.s_src);
                    let l = scratchy_target_spyre::bundle_code::PlaceId::Act(chain.l_src);
                    // THIS STEP'S OWN STICK, once — the s step and the l step each name theirs.
                    if step.tensor == s || step.tensor == l {
                        self.card_owned_sticks.push(step.tensor);
                    } else {
                        return Err(format!(
                            "ChainSeed step on t{} — the chain names t{} (s) and t{} (l), and a \
                             seed landing anywhere else is a stick the gather never reads",
                            step.tensor.tid(),
                            chain.s_src,
                            chain.l_src
                        ));
                    }
                }
                scratchy_target_spyre::forward_tape::ForwardPhase::Prefill => {}
            }
            self.staged = None;
            return Ok(());
        }
        let staged =
            scratchy_target_spyre::forward_tape::kernel_values(step, self.shape, self.inputs)?;
        // A `Const` step's TENSOR comes from the constant list the kernel index addresses, not
        // from the step (the shape does not repeat it).
        let tensor = match step.kernel {
            scratchy_target_spyre::forward_tape::ForwardKernel::Const(i) => {
                scratchy_target_spyre::bundle_code::PlaceId::Act(
                    self.inputs
                        .consts
                        .get(i)
                        .ok_or_else(|| format!("no constant {i}"))?
                        .0,
                )
            }
            _ => step.tensor,
        };
        self.staged = Some((tensor, staged));
        Ok(())
    }

    fn h2d(&mut self, t: scratchy_subtile::host_tape::TensorId) -> Result<(), Self::Error> {
        let Some((tensor, staged)) = self.staged.take() else {
            // The one step that stages nothing: the chain's seed when the seeds are the card's own
            // (`OnCard` — the two stick sources the phase's chain names).
            let chain_skip = match self.shape.phase {
                scratchy_target_spyre::forward_tape::ForwardPhase::Decode { chain } => {
                    self.inputs.chain_seeds.is_none() && (t.0 == chain.s_src || t.0 == chain.l_src)
                }
                scratchy_target_spyre::forward_tape::ForwardPhase::Prefill => false,
            };
            return if chain_skip {
                Ok(())
            } else {
                Err("h2d with nothing staged".to_string())
            };
        };
        // The KERNEL decided the format; the transfer just honours it.
        match staged {
            scratchy_target_spyre::forward_tape::Staged::Table(t) => self.tables.push((tensor, t)),
            scratchy_target_spyre::forward_tape::Staged::F32(v) => {
                // `Staged::F32` already carries the borrow/own distinction — a computed kernel
                // output is Owned, a constant table is Borrowed — so it passes straight through.
                self.acts.push((tensor, v))
            }
            // ⛔ ITS OWN LIST, AND ITS OWN BIND CALL. Routing int32 entries through `acts` would
            // round every address through an f32 and then re-encode it as fp16 — a valid, different
            // page number, fluent output from another row's keys. See `Executor::bind_input_raw`.
            scratchy_target_spyre::forward_tape::Staged::I32(bytes) => {
                self.acts_i32.push((tensor, bytes));
            }
            // ⭐ THE CHAIN'S SEED — per rank: the session builds each card's words from its own
            // vocabulary block at the bind, raw u32 LE through the same raw-integer channel the
            // index table rides, never the IEEE→SEN convert an f16 arm would run.
            scratchy_target_spyre::forward_tape::Staged::ChainSeed(seed) => {
                self.seeds.push((tensor, seed));
            }
        }
        Ok(())
    }

    fn launch(&mut self, _k: scratchy_subtile::host_tape::KernelId) -> Result<(), Self::Error> {
        // The session call itself stays with the caller, which owns the borrow and needs the
        // logits. The tape's contract is only that every bind precedes it, which
        // `a_forward_binds_then_launches_exactly_once` pins.
        self.launched = true;
        Ok(())
    }

    fn d2h(&mut self, t: scratchy_subtile::host_tape::TensorId) -> Result<(), Self::Error> {
        Err(format!(
            "d2h t{} — the forward tape reads back via run_step",
            t.0
        ))
    }
}

/// ⭐⭐⭐ A PAD SLOT'S LAW IS LIVE 0'S OWN (the pad clamp, auditor ruling
/// 2026-10-27). A decode pad row's forward takes live 0's token and position,
/// its KV write lands at the null slot (`paged_step::batch_sources`) and its
/// pick is never read — so its seat stages live 0's words, one law for greedy
/// and sampled alike, rather than a law no request asked for. Called by every
/// staging walk that lays pad rows, never spelled twice.
fn pad_law_of<'a>(live0: &RowLaw<'a>) -> RowLaw<'a> {
    RowLaw {
        draw: live0.draw,
        step: live0.step,
    }
}

/// ⭐ ONE LAW PER BAKED ROW OF THE SEAT — the seat's width and its laws as one value, minted only by
/// [`Self::pad`]: live slot `s` runs its own law (its request's draw at that request's own
/// position), and a padding slot runs live 0's ([`pad_law_of`]). So [`sample_binds`] reads exactly
/// one law per baked row by type. Its own value so the pad clamp is pinnable without a launch.
pub(crate) struct BoundLaws<'a> {
    width: SeatWidth,
    laws: Vec<RowLaw<'a>>,
}

impl<'a> BoundLaws<'a> {
    /// The seat's `width` rows' laws: the `live` laws in slot order, every row past them live 0's
    /// ([`pad_law_of`]). `Err` for more live rows than the seat holds.
    fn pad(width: SeatWidth, live: Vec<RowLaw<'a>>) -> ExecutorResult<Self> {
        let seat_rows = width.get();
        if live.len() > seat_rows {
            return Err(werr(format!(
                "card launch: {} live row(s) in a {seat_rows}-row seat — one law per live \
                 request, in slot order",
                live.len()
            )));
        }
        let mut laws: Vec<RowLaw<'_>> = Vec::with_capacity(seat_rows);
        let mut live = live.into_iter();
        for _ in 0..seat_rows {
            match live.next() {
                Some(law) => laws.push(law),
                None => laws.push(match laws.first() {
                    Some(live0) => pad_law_of(live0),
                    // A launch with no live row at all: nothing replicates, and
                    // the greedy law stands.
                    None => RowLaw {
                        draw: None,
                        step: 0,
                    },
                }),
            }
        }
        Ok(BoundLaws { width, laws })
    }

    /// One law per baked row of the seat, in row order.
    fn laws(&self) -> &[RowLaw<'a>] {
        &self.laws
    }
}

/// ⭐ THE SEAT BINDS EVERY LAUNCH STAGES — the seat's per-step operands at
/// their baked offsets, one law per baked row. Spelled so the greedy law is
/// the plain first-max: the seed quadruple `(0, 0, 0, 0)` — the GATE
/// table's 0 IS the greedy law, `score = xm·inv_t + g·0 = xm·inv_t` exactly
/// (the fold's clamps keep g FINITE for any seed bytes, so `g·0` is +0, never
/// NaN) — and inv_t = 1.0. A sampled row stages its request's draw instead:
/// `(seed_lo, seed_hi, step, 1)` and that draw's own inverse temperature —
/// the gate's 1 turns the noise on, and the step salt is the row's absolute
/// position. ⭐ THE KEY IS REQUEST-OWNED ALONE (the P3 localization ruling,
/// auditor 2026-10-27): the seed and the request's own step count, never the
/// slot the request happens to land in — a request draws the same noise in
/// any baked row of any batched launch (the row word the first spelling
/// carried is GONE). FOUR `[rows, 1]` i32 word tables, one per member of the
/// quadruple (the auditor's wall-4 ruling (a)): each is `invt`'s own class —
/// one 128-B stick per row, the word at the STICK HEAD (`r · seed_row_words`,
/// the seat's baked stride — the Col operand mode reads the head alone, the
/// int-bcast leg's measured law) — and the worker writes the four words of
/// row r at the four tables' stick heads and nothing else (the sticks' zero
/// padding is the reservation's own, exactly inv_t's bind). ⭐⭐ THE GATE
/// TABLE ALONE (`seed_words[3]`) carries the β reservation (front-b-noise,
/// auditor 2026-10-27): its chain crosses the i32→f32 convert, so the table
/// reserves the convert's 64-element device sweep (two sticks per row,
/// `gate_row_words`) — the gate still lands at row r's stick HEAD, the same
/// byte, with the sweep's tail zero-filled by the staging. Emitted as LE
/// words for the raw (`acts_i32`) channel, which binds verbatim — i32 words
/// for the seed tables, IEEE f32 for inv_t; the f32 `Bind` channel converts
/// to SEN169 and is NOT verbatim.
fn sample_binds(
    seat: &scratchy_target_spyre::wiring::SampleSeat,
    bound: &BoundLaws<'_>,
) -> ExecutorResult<Vec<(scratchy_target_spyre::bundle_code::PlaceId, Vec<u8>)>> {
    // One law per baked row, by type (`BoundLaws::pad`).
    let (rows, laws) = (bound.width.get(), bound.laws());
    // ⭐ THE SEAT'S OWN LINE — what this launch's rows draw, stated where the
    // words are built. The chat leg's order requires the server log to SHOW
    // the seat binding the seeds (a seeded request served greedy, or two
    // requests' seeds sharing one batched launch, is invisible without it):
    // one line per launch, every row's seed, step salt, gate and inv_t.
    tracing::debug!(
        "SEAT_BIND rows={} seed_words={:?} invt=t{} laws={}",
        rows,
        seat.seed_words,
        seat.invt,
        laws.iter()
            .enumerate()
            .map(|(r, law)| match law.draw {
                Some(d) => format!("r{r}:seed={}@step{}:inv_t{}", d.seed, law.step, d.inv_t),
                None => format!("r{r}:greedy@step{}", law.step),
            })
            .collect::<Vec<_>>()
            .join(" ")
    );
    // (seed_lo, seed_hi, step, greedy_gate) — the greedy row is zeros
    // (the gate word's 0 is what makes the draw greedy); a sampled row is its
    // request's seed split low/high, its step salt, and the gate's 1. One word
    // per table, at each row's stick head. ⭐ NO ROW WORD (the P3 localization
    // ruling): the key is request-owned alone, identical in every row.
    let word_of = |k: usize, r: usize| -> i32 { seat_words(&laws[r]).0[k] };
    // ⭐ THE SEAT STAGES THROUGH THE ONE COL LAW — `stage_col_stick_heads`,
    // the same fn the bake's ten UNIFORM tables spread through
    // (`LoadConst::card_bytes`), so the seat's words and the uniform tables
    // can never disagree about where a row's word lives. The strides are the
    // SEAT'S OWN typed facts — `seed_row_words` and `gate_row_words`, minted
    // once at the bake from the placement's own reservation laws — so the
    // staging and the placement cannot drift by construction, never by a
    // runtime comparison.
    let stride_bytes = seat.seed_row_words as usize * 4;
    // ⭐⭐⭐ THE GATE ALONE STAGES THE β RESERVATION (front-b-noise, auditor
    // ruling 2026-10-27): its chain crosses the i32→f32 convert, so its table
    // reserves the convert's 64-element device sweep — `stage_gate_sweep`
    // writes the gate at row r's stick HEAD (the same byte the one-stick law
    // ever stated) and zero-fills the sweep's second sticks.
    let gate_stride_bytes = seat.gate_row_words as usize * 4;
    let mut binds = Vec::with_capacity(1 + seat.seed_words.len());
    for (k, &tid) in seat.seed_words.iter().enumerate() {
        let table = if k == 3 {
            scratchy_target_spyre::wiring::stage_gate_sweep::<4>(
                rows,
                stride_bytes,
                gate_stride_bytes,
                |r| word_of(k, r).to_le_bytes(),
            )
        } else {
            scratchy_target_spyre::wiring::stage_col_stick_heads::<4>(rows, stride_bytes, |r| {
                word_of(k, r).to_le_bytes()
            })
        };
        binds.push((scratchy_target_spyre::bundle_code::PlaceId::Act(tid), table));
    }
    // inv_t per row: the greedy law's 1.0, or the draw's own 1/T — at
    // temperature 1.0 the two are the same bytes and only the seed and gate
    // words differ. The same col law and the same stride (an f32 word shares
    // the u32 stick geometry).
    let invt = scratchy_target_spyre::wiring::stage_col_stick_heads::<4>(rows, stride_bytes, |r| {
        seat_words(&laws[r]).1.to_le_bytes()
    });
    binds.push((
        scratchy_target_spyre::bundle_code::PlaceId::Act(seat.invt),
        invt,
    ));
    Ok(binds)
}

/// ⭐ #32 (c3) — THE COLLECT HALF of every launch that picks: park on the idx
/// read's own completion (this read's D2H, then the shadow's quiet point,
/// never a whole-stream sync), then decode the bytes the ring slot holds. The
/// SAME door for a decode step (from the drain, or in-call when the schedule
/// cannot defer) and for a prompt's final chunk (in-call: its first generated
/// token, the one wait a prompt meets) — the only difference is when, never
/// what.
pub(crate) fn collect_decode_tokens(
    session: &mut SuperDscSession,
    sub: &SubmittedDecode,
) -> ExecutorResult<crate::card::exec::LaunchPicks> {
    // The probe's collect-half clocks: the fence is the wait (at depth ≥ 2 it waits
    // everything enqueued behind the read too, which is the pipeline's own cadence,
    // not an artifact), the pick is the decode, and the row lands in the table the
    // submit filed the launch under — the decode table's collect row, or the chunk
    // table's prompt-final fence.
    // The on-card alloc-census window steps here, before the fence, so the window
    // spans the whole steady step (instrumentation only; the card crate's `census`).
    #[cfg(feature = "alloc-census")]
    if sub.kind == scratchy_serving_worker::step_segs::StepKind::Decode {
        scratchy_target_spyre_card::census::collect_step();
    }
    let t_fence = std::time::Instant::now();
    // ⭐ ZERO-ALLOC COLLECT: the decode runs ON the ring slot's landed bytes,
    // through the visitor door — no copy into a fresh Vec, no intermediate
    // word buffer. The pick is the only thing this step allocates, and it is
    // the step's own output crossing the engine's API, not a seam buffer.
    let toks = session
        .finish_deferred_read_with(&sub.read, &sub.step, |bytes| {
            decode_idx_stick(bytes, sub.rows.get(), sub.idx_row_words as usize, sub.vocab)
        })
        .map_err(|e| werr(format!("sampler idx readback (t{}): {e}", sub.result_id)))??;
    let t_pick = std::time::Instant::now();
    // ⭐ THE LEAD QUEUE'S OWN DRAIN, oldest-first through this step's read
    // landing: the arm order IS the submission order, and the FIFO guarantees
    // every older landing has fired once this read has landed — so the pops
    // are free, and the depth row returns to truth at every collect.
    session
        .drain_steps_through(&sub.read.landing())
        .map_err(|e| {
            werr(format!(
                "draining the lead queue through the read's landing: {e}"
            ))
        })?;
    scratchy_serving_worker::step_segs::record_collect(
        scratchy_serving_worker::step_segs::CollectSegs {
            kind: sub.kind,
            fence: t_pick.duration_since(t_fence),
            pick: t_pick.elapsed(),
        },
    );
    // ⭐ THE SEAT'S OWN ANSWER, STATED BESIDE THE PICK (debug only): the same
    // step's logits, one line per row — the card's pick, the row's own argmax,
    // and the top-2 margin the pick won by. A reply that differs between two
    // batch compositions diverged at SOME step; this line names that step's
    // margin, and the margin is the verdict: a pick won by less than the
    // rungs' fp drift is a near-tie either order may take, a pick won wide and
    // still differing is a row computed wrong.
    if let Some((hread, row_tid, pad_vocab)) = &sub.dbg_seat {
        match session.finish_deferred_read_raw(hread, &sub.step) {
            Ok(b) => log_decode_top2(&b, sub.rows.get(), *pad_vocab, sub.vocab, &toks, *row_tid),
            Err(e) => {
                tracing::debug!("DECODE_READBACK t{row_tid}: the seat read failed: {e}")
            }
        }
    }
    // ⭐ THE SEAT TABLES' OWN LINE (debug only): the greedy-draw
    // localization's staged byte-groups, stated from the same collect the
    // pick came back at — the deferred home the readback always had.
    if let Some(tables) = &sub.dbg_tables {
        log_seat_tables(session, sub, &toks, tables);
    }
    // ⭐ THE LAUNCH'S OWN TYPED PICKS — minted from the submitted step, so the
    // count is the stick's own law (one token per row it was given, decoded at
    // the step's own width): every pick reader downstream is total, and the
    // bounds law is stated here, once.
    Ok(crate::card::exec::LaunchPicks::of(sub, toks))
}

/// ⭐ THE DECODE SEAT'S OWN READBACK — the collect half of the debug seat read:
/// each row's argmax and second-best over the step's f16 logits, through the
/// same stick law the prefill-final readback argmaxes by (the row's pick rides
/// in `toks`, the card's own draw). One debug line per row, per step.
fn log_decode_top2(
    bytes: &[u8],
    rows: usize,
    pad_vocab: usize,
    vocab: usize,
    toks: &[u32],
    tid: u32,
) {
    const FP16_ELEMS_PER_STICK: usize =
        <ktir_superdsc::superdsc_opspec::Fp16 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
            as usize;
    for r in 0..rows {
        // Top AND second — the margin a pick won by is the fact that decides
        // whether a rung's ulp drift can flip it.
        let mut best = (0usize, f32::NEG_INFINITY);
        let mut second = f32::NEG_INFINITY;
        for j in 0..vocab {
            let e = ktir_superdsc::sdsc_abstract::dev_off_stk(
                &[rows, pad_vocab],
                1,
                &[r, j],
                FP16_ELEMS_PER_STICK,
            );
            let o = e * 2;
            if let Some(v) = bytes.get(o..o + 2) {
                let x = half::f16::from_le_bytes([v[0], v[1]]).to_f32();
                if x > best.1 {
                    second = best.1;
                    best = (j, x);
                } else if x > second {
                    second = x;
                }
            }
        }
        let pick = toks.get(r).copied();
        tracing::debug!(
            "DECODE_READBACK t{tid} r{r}:pick={:?}:argmax={}:eq={}:top2={:.4}-{:.4}={:.4}",
            pick,
            best.0,
            pick == Some(best.0 as u32),
            best.1,
            second,
            best.1 - second
        );
    }
}

/// ⭐ THE SEAT TABLES' OWN READBACK — the collect half of [`SeatTables`]:
/// each deferred group's landed bytes stated in ONE debug line per launch
/// (the greedy-draw localization, auditor order 2026-10-27): every report
/// row's seed quadruple, `inv_t` and pick; the hash chain's uniform tables
/// at row 0's and row 1's stick heads; the lane table's first words. The
/// order's argmax-vs-pick group is the same collect's `DECODE_READBACK` line
/// ([`log_decode_top2`]) — one fact, one line, never restated. A failed
/// finish names its tid and the line stops — the readback never gates the
/// collect.
fn log_seat_tables(
    session: &mut SuperDscSession,
    sub: &SubmittedDecode,
    toks: &[u32],
    tables: &SeatTables,
) {
    // LE i32 words out of a landed read.
    fn le_words(b: &[u8]) -> Vec<i32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }
    // The u32 stick width — the uniform tables' readback stride, the same
    // one derivation [`defer_seat_tables`] reads the tables at.
    const U32_ELEMS_PER_STICK: usize =
        <ktir_superdsc::superdsc_opspec::SenUint32 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
            as usize;
    let rows = tables.rows;
    // The four word tables — each row's quadruple at its table's OWN stride
    // (the gate's β reservation is twice the others'), the head the staging
    // wrote.
    let mut words: Vec<[i32; 4]> = vec![[0; 4]; rows];
    for (k, (read, tid, stride)) in tables.seeds.iter().enumerate() {
        match session.finish_deferred_read_raw(read, &sub.step) {
            Ok(b) => {
                let ws = le_words(&b);
                for (r, row) in words.iter_mut().enumerate() {
                    row[k] = ws.get(r * *stride as usize).copied().unwrap_or(-1);
                }
            }
            Err(e) => {
                tracing::debug!(
                    "SEAT_READBACK {:?}: seat word table t{tid} read failed ({e})",
                    sub.kind
                );
                return;
            }
        }
    }
    let (iread, itid, istride) = &tables.invt;
    let invt: Vec<f32> = match session.finish_deferred_read_raw(iread, &sub.step) {
        Ok(b) => {
            let ws = le_words(&b);
            (0..rows)
                .map(|r| ws.get(r * *istride as usize).copied().unwrap_or(0))
                .map(|w| f32::from_bits(w as u32))
                .collect()
        }
        Err(e) => {
            tracing::debug!(
                "SEAT_READBACK {:?}: inv_t t{itid} read failed ({e})",
                sub.kind
            );
            return;
        }
    };
    // The hash chain's uniform tables at row 0's and row 1's stick heads —
    // DISTINCT values across lanes prove the hash's one per-lane input lives;
    // row 1 reading 0 where row 0 holds the constant is the dense-staging
    // signature.
    let mut hash = String::new();
    for (name, group) in [("hc1", 0usize), ("hc2", 1), ("hc3", 2), ("c256", 3)] {
        match &tables.hash[group] {
            Some((read, tid)) => match session.finish_deferred_read_raw(read, &sub.step) {
                Ok(b) => {
                    let ws = le_words(&b);
                    let w0 = ws.first().copied().unwrap_or(-1);
                    let r1 = if ws.len() > U32_ELEMS_PER_STICK {
                        format!(
                            "/r1=0x{:08X}",
                            ws.get(U32_ELEMS_PER_STICK).copied().unwrap_or(-1)
                        )
                    } else {
                        String::new()
                    };
                    hash.push_str(&format!("{name}(t{tid})=0x{w0:08X}{r1} "));
                }
                Err(e) => hash.push_str(&format!("{name}: READ-FAIL({e}) ")),
            },
            None => hash.push_str(&format!("{name}: NOT-IN-CONSTS ")),
        }
    }
    // The lane table's first words — a zero or constant table flattens the
    // noise.
    let lane = match &tables.lane {
        Some((read, tid)) => match session.finish_deferred_read_raw(read, &sub.step) {
            Ok(b) => format!("lane(t{tid})={:?}", le_words(&b)),
            Err(e) => format!("lane: READ-FAIL({e})"),
        },
        None => "lane: NOT-IN-CONSTS".to_string(),
    };
    // The REPORT rows only — every row of a wide prefill rung would be
    // minutes of nothing.
    let report: Vec<usize> = if rows > 5 {
        (0..4).chain([rows - 1]).collect()
    } else {
        (0..rows).collect()
    };
    let per_row: Vec<String> = report
        .iter()
        .map(|&r| {
            format!(
                "r{r}:words={:?}:invt={}:pick={:?}",
                words[r],
                invt[r],
                toks.get(r).copied()
            )
        })
        .collect();
    tracing::debug!(
        "SEAT_READBACK {:?} rows={} {} {} {}",
        sub.kind,
        rows,
        hash,
        lane,
        per_row.join(" ")
    );
}

/// ⭐ A PROMPT ON THE CARD — its tokens `start..start + toks.len()` as a sequence of chunks, each on
/// the rung [`ChunkLadder::rung_for`] chooses by the chunk's reach and rows: a chunk at position 0 on
/// a rung whose walk covers its own pages, a chunk past it on a prefix-capable rung whose walk covers
/// the pool. Each chunk runs on its rung's OWN session under its rung's OWN wiring. Each chunk stages
/// its paged step from the request's KV blocks, writes its keys at its own positions and attends
/// every key at or before each row's position; a chunk's pad rows repeat its last real token, so
/// their writes are the last real token's own. The chunk that finishes the prompt runs its suffix:
/// the rung's minted sampler picks the first generated token on the card.
pub(crate) fn superdsc_forward_chunk(
    sh: &Shared<'_>,
    chunks: &mut ChunkLadder,
    Chunk {
        state: req,
        id,
        tokens,
        start,
        toks,
    }: Chunk<'_>,
) -> ExecutorResult<ChunkOut> {
    let n = toks.len();
    if n == 0 {
        return Err(werr("superdsc_forward_chunk: n=0".to_string()));
    }
    // ⭐ THE REQUEST'S KV BLOCKS — the scheduler's grant, read out of the one store it was installed
    // in, as pool pages. Its pages already hold the keys of positions `0..start` (this request's
    // earlier chunks, or the request whose prefix a cache hit shares).
    let blocks = tokens
        .block_table(id)
        .map(scratchy_target_spyre::paged_step::request_pages)
        .unwrap_or_default();
    let end = start + n;
    let mut pos = start;
    // ⭐ THE PROMPT'S OWED PICK — the prompt-final chunk's piece, riding the executor's
    // step queue to whoever drains it. Nothing this loop does waits on the card: the
    // chunks submit back to back, and the ONE host wait a prompt meets is the drain that
    // owes this piece.
    let mut owed: Option<crate::card::exec::InFlightStep> = None;
    while pos < end {
        let left = end - pos;
        // ⭐ THE SEAT THE CHUNK RAN ON — carried beside the session it names, so the
        // prompt-final chunk's piece can state which session owes its read (the drain
        // resolves it back through `SuperDscBundle::step_session`).
        let (width, sess, seat) = if pos == 0 {
            let ri = prefill_rung_for(rungs, left.min(top_m))
                .ok_or_else(|| werr("superdsc prefill: no prompt chunk rung baked".to_string()))?;
            let (m, sess) = &mut rungs[ri];
            (*m, sess, crate::card::types::StepSeat::Prefill(ri))
        } else {
            let r = prefix.rung_for(left).ok_or_else(|| {
                werr(format!(
                    "superdsc prefill: a chunk at position {pos} needs a rung whose walk reaches the \
                     keys before it, and none is baked"
                ))
            })?;
            (
                r.width(),
                prefix.session(r),
                crate::card::types::StepSeat::Prefix(r),
            )
        };
        let real = left.min(width);
        let chunk_toks: Vec<usize> = (pos..pos + real)
            .map(|p| {
                tokens.token_at(id, p).map(|t| t as usize).ok_or_else(|| {
                    werr(format!(
                        "superdsc prefill: chunk wants token {p} but this request has {}",
                        tokens.token_count(id),
                    ))
                })
            })
            .collect::<ExecutorResult<Vec<usize>>>()?;
        let last = pos + real == end;
        let finishes = last && end >= tokens.prompt_len(id);
        let rung = ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(width as u32)
            .ok_or_else(|| werr("superdsc prefill: the selected rung has zero rows".to_string()))?;
        // ⭐ THE CHUNK'S END IS ITS OWN: a chunk that does not finish the prompt only
        // forwards ([`Forwards`] — its suffix never runs, nothing is read back, the host
        // returns while the card is still running it), and the chunk that finishes it picks
        // ([`Picks`] — the rung's minted sampler picks the first generated token on the
        // card, and its read is DEFERRED: the piece rides the executor's step queue, and
        // the loop keeps nothing of it here). The laws are stated once, before the end is
        // chosen — they are this chunk's own either way.
        let laws = SamplerLaws {
            seeds: ktir_superdsc::sdsc_abstract::SeedSource::Host(&chunk_toks),
            laws: SeatLaws::Prompt {
                draw: req.draw.as_ref(),
            },
        };
        let rows_in = LaunchRows::Sequence {
            blocks: &blocks,
            rows: StepRows::new(pos, real).ok_or_else(|| {
                werr(
                    "superdsc prefill: a chunk of zero real rows — the chunker staged no chunk"
                        .to_string(),
                )
            })?,
        };
        if finishes {
            // ⭐ THE PROMPT-FINAL PICK IS OWED, NOT COLLECTED: the piece carries the step's
            // landing, the seat it ran on, and this request — the executor's queue pops it
            // in submission order and the drain owns the pick's bookkeeping. The chunk's
            // debug readbacks — the `dbg_seat` logits line and the `dbg_tables` seat
            // readback — ride the piece's `sub` and print at the drain.
            let sub = run_card_launch::<Picks>(rows_in, sh, sess, pmeta, rung, laws)?;
            owed = Some(crate::card::exec::InFlightStep {
                cell: std::sync::Arc::new(scratchy_serving_engine::executor::DrainCell::new()),
                sub,
                seat,
                owed: crate::card::exec::Owed::Prompt { id: id.to_string() },
            });
        } else {
            run_card_launch::<Forwards>(rows_in, sh, sess, pmeta, rung, laws)?;
        }
        tracing::debug!(
            "PREFILL_PATH=batched rung={width} rows={real} pos={pos} end={end} reach={:?}",
            ChunkReach::of_start(pos)
        );
        pos += real;
    }
    // ⭐ THE KV HISTORY AT SUBMIT (c4b) — the write slot is a position fact the host knew
    // when it launched, and the next chunk's geometry reads it before any drain.
    tokens.set_tokens_in_pool(id, end);
    Ok(match owed {
        Some(piece) => ChunkOut::Owed(Box::new(piece)),
        None => ChunkOut::Prompt,
    })
}

/// ⭐ ONE REQUEST OF A PREFILL WAVE — the tokens this step forwards for it (its cache-hit
/// tail, or a fresh prompt's whole step), its KV blocks as pool pages, its draw, and whether
/// this step finishes its prompt (the request whose pick the wave's readback carries). Owned
/// whole: the gatherer builds it before any request runs, so nothing of the executor's
/// borrows rides the wave.
pub(crate) struct PackedTail {
    pub(crate) id: String,
    pub(crate) start: usize,
    pub(crate) toks: Vec<usize>,
    pub(crate) blocks: Vec<scratchy_target_spyre::paged_step::PoolPage>,
    pub(crate) draw: Option<SampledDraw>,
    pub(crate) finishes: bool,
}

/// ⭐ A WAVE OF CONTINUATION TAILS, ONE LAUNCH — the packed rung's own front.
///
/// The scheduler hands one step several requests whose prompts share a cached prefix (or
/// several fresh prompts that fit a window each); the solo path runs each as its own chunk,
/// paying the rung's fixed cost — the weight streams and the launch — once per tail. The wave
/// batches them onto ONE packed rung `(w, s)`: request `r` rides window `r` — rows
/// `r·w .. r·w+w` of the rung's graph — staging its own three tables at its own window tids
/// ([`card_step_sources`]), seeding its rows with its own tokens, its KV writes naming its
/// own cache slots, and the rung's minted sampler picking one token per window.
///
/// The suffix runs for EVERY window — one tape, one launch, no per-window skip — so the
/// readback carries `s` picks and only the finishing requests' are kept: a mid-prompt
/// request's pick is computed and never read. The caller's selection (a rung that holds the
/// widest tail and the live count, or none) is a SELECTION, never a refusal: a wave no rung
/// holds runs the solo path.
///
/// ⭐ THE WAVE'S PICKS ARE OWED, NOT COLLECTED: a wave with a finishing tail hands back its
/// piece — the step's landing, the rung it ran on, and every tail's bookkeeping — and the
/// executor's queue pops it in submission order; the drain owns each tail's pool count and
/// each finishing tail's pick. `None` is a wave that only forwarded.
pub(crate) fn superdsc_forward_packed(
    sh: &Shared<'_>,
    prefix: &mut PrefixLadder,
    rung: PrefixRung,
    tails: &[PackedTail],
) -> ExecutorResult<Option<crate::card::exec::InFlightStep>> {
    let (meta, sess) = prefix.packed_parts(rung);
    let (w, s) = (rung.width(), rung.seqs());
    // ⭐ REQUEST `r`'S OWN RECORD — its tail's rows minted from its own tokens from its own
    // start, at most the window's width (the selection held the widest tail), in its own pages,
    // with its own draw.
    let reqs: Vec<PackedRequest<'_>> = tails
        .iter()
        .map(|t| {
            PackedRequest::new(&t.blocks, w, t.start, &t.toks, t.draw.as_ref()).ok_or_else(|| {
                werr(
                    "a wave tail of zero real rows — or one wider than its window — the \
                     gatherer staged no tail"
                        .to_string(),
                )
            })
        })
        .collect::<ExecutorResult<_>>()?;
    let width = ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows((w * s) as u32)
        .ok_or_else(|| werr("the packed rung bakes zero rows".to_string()))?;
    // ⭐ THE WAVE'S END IS WHETHER ANY TAIL FINISHES — the suffix runs for every window of
    // the one tape either way, so a wave whose every tail is mid-prompt only forwards
    // ([`Forwards`] — no read, no wait, the host returns while the card runs the wave), and
    // a wave with a finishing tail picks ([`Picks`] — the readback carries `s` picks, one
    // per window, and they are owed through the piece).
    let piece = if tails.iter().any(|t| t.finishes) {
        let sub = run_card_launch::<Picks>(
            LaunchRows::Packed {
                steps: &steps,
                width: w,
            },
            sh,
            sess,
            meta,
            width,
            SamplerLaws {
                seeds: ktir_superdsc::sdsc_abstract::SeedSource::Host(&seeds),
                laws: SeatLaws::Packed { draws: &draws },
            },
        )?;
        // ⭐ THE WAVE'S SLOTS, MINTED BY THE LAUNCH ITSELF — one per window
        // the rung's seat laid ([`SubmittedDecode::slots`]), tail `r` riding
        // window `r`. ONE mint, consumed by the drain's owed rows and the
        // exit's laid rows alike; a mid-prompt tail's pick is computed and
        // never read — the wave's own law.
        let wave_rows: Vec<crate::card::exec::OwedTail> = tails
            .iter()
            .zip(sub.slots())
            .map(|(t, slot)| crate::card::exec::OwedTail {
                id: t.id.clone(),
                pick: t.finishes.then_some(slot),
            })
            .collect();
        Some(crate::card::exec::InFlightStep {
            cell: std::sync::Arc::new(scratchy_serving_engine::executor::DrainCell::new()),
            sub,
            seat: crate::card::types::StepSeat::Prefix(rung),
            owed: crate::card::exec::Owed::Wave { rows: wave_rows },
        })
    } else {
        run_card_launch::<Forwards>(
            LaunchRows::Packed {
                steps: &steps,
                width: w,
            },
            sh,
            sess,
            meta,
            width,
            SamplerLaws {
                seeds: ktir_superdsc::sdsc_abstract::SeedSource::Host(&seeds),
                laws: SeatLaws::Packed { draws: &draws },
            },
        )?;
        None
    };
    tracing::debug!(
        "PREFILL_PATH=packed rung_w={w} rung_s={s} tails={} rows={}",
        tails.len(),
        reqs.iter().map(|q| q.step.rows.real()).sum::<usize>()
    );
    Ok(piece)
}

/// Run the prompt tokens `toks` at absolute positions `start..start+toks.len()` on the card's
/// prompt-chunk ladders ([`superdsc_forward_chunk`]).
pub(crate) fn forward_chunk(
    sh: &Shared<'_>,
    session: &mut SendnnSession,
    b: &BundleMeta,
    Chunk {
        state: req,
        id,
        tokens,
        start,
        toks,
    }: Chunk<'_>,
) -> ExecutorResult<ChunkOut> {
    let SendnnSession::SuperDsc(sb) = session;
    // ⭐ ONLY THE LADDER: the prompt runs through the prompt-chunk rungs, and a generation step
    // decodes on the decode sessions through the shared decode path in `spyre_exec`. The cap-bucket
    // meta `b` is not a fact this path reads: the ladder picks the rung, and the rung carries its
    // own wiring.
    let _ = b;
    superdsc_forward_chunk(
        sh,
        &mut sb.chunks,
        Chunk {
            state: req,
            id,
            tokens,
            start,
            toks,
        },
    )
}

/// ⭐ THE PAD CLAMP'S OWN PIN (auditor ruling 2026-10-27): a pad row's staged
/// seat words are LIVE 0'S — for a greedy live 0 and a sampled one.
#[cfg(all(test, feature = "spyre-hw"))]
mod pad_clamp_tests {
    use super::*;

    /// The seat the BAKE'S OWN MINT mints at `rows` baked rows — built the way
    /// the expansion builds it (`mint_sample` over a one-request lm-head graph,
    /// read back by `sample_seat_of_ir`), never spelled field by field, so the
    /// staging this module pins runs against the real seat's own strides: the
    /// seat cannot drift from the law because it IS the law's own output.
    fn seat_of(rows: u32) -> scratchy_target_spyre::wiring::SampleSeat {
        use scratchy_subtile::lower::{GemmWeight, InputRef, LoweringInput, OpDesc};
        use scratchy_subtile::subtile_ir::{
            SampleRows, SourceShape, SubOp, lower_region, mint_sample,
        };
        // K=1, vocab 5 — the one-request lm-head shape the mint admits, the
        // same fixture the spyre crate's own mint tests pin.
        let input = LoweringInput {
            exported: None,
            sources: vec![SourceShape { rows, cols: 1 }, SourceShape { rows, cols: 5 }],
            ops: vec![OpDesc {
                op: SubOp::MatmulTile {
                    n: 5,
                    weight: GemmWeight::Dense,
                },
                m: rows,
                inputs: vec![InputRef::Ext(0), InputRef::Ext(1)],
            }],
            result: 0,
        };
        let nz = std::num::NonZeroU32::new(64).expect("64 is a whole stick");
        let mut minted = lower_region(&input, nz);
        mint_sample(&mut minted, SampleRows::All);
        scratchy_target_spyre::lower_subtile_tape_to_ktir::sample_seat_of_ir(&minted)
            .expect("the minted graph's seat derives")
            .expect("the mint appends exactly one Sample node")
    }

    /// Two live rows in a 4-row rung — slots 2 and 3 are padding — at positions 10 and 11.
    const TWO_OF_FOUR: [u32; 2] = [10, 11];

    /// A fixture's live laws — row `s` runs `draws[s]` at `steps[s]`, one value per row.
    fn live_laws<'a>(draws: &[Option<&'a SampledDraw>], steps: &[u32]) -> Vec<RowLaw<'a>> {
        assert_eq!(
            draws.len(),
            steps.len(),
            "a fixture states one step per draw"
        );
        draws
            .iter()
            .zip(steps)
            .map(|(&draw, &step)| RowLaw { draw, step })
            .collect()
    }

    /// Every staged bind's pad-row words equal row 0's — the four seed tables
    /// and inv_t alike. EVERY word sits at its row's STICK HEAD
    /// (the seat's own `seed_row_words` stride): the gate table's reservation is wider (the
    /// i32→f32 convert's device sweep, two sticks per row) but the sweep's
    /// second sticks are the reservation's own zero tail — the word the
    /// kernel reads is still the head, at the same stride as every other
    /// table.
    /// The four-row seat's width through the REAL DOOR — `of_launch` over a real `LaunchRows` (a
    /// sequence of four real rows at positions 10..13, the TWO_OF_FOUR rung's own shape), never a
    /// spelled number: the width these pins pad to is the same mint every launch reads.
    fn four_wide(seat: &scratchy_target_spyre::wiring::SampleSeat) -> SeatWidth {
        let rows_in = LaunchRows::sequence(&[], 4, 10, &[1, 2, 3, 4], None)
            .expect("the four-real-row rung the pad clamp pins stages");
        SeatWidth::of_launch(seat, &rows_in, seat.rows as usize)
    }

    fn assert_pads_stage_live_0(
        seat: &scratchy_target_spyre::wiring::SampleSeat,
        laws: &BoundLaws<'_>,
        ctx: &str,
    ) {
        // The width comes through the REAL DOOR — `of_launch` over a real
        // `LaunchRows` (a sequence of four real rows at positions 10..13, the
        // TWO_OF_FOUR rung's own shape), never a spelled number: the staging
        // this pin checks is the same mint every launch reads.
        let rows_in = LaunchRows::Sequence {
            blocks: &[],
            rows: scratchy_target_spyre::paged_step::StepRows::new(10, 4)
                .expect("the four-real-row rung the pad clamp pins stages"),
        };
        let binds = sample_binds(
            seat,
            SeatWidth::of_launch(seat, &rows_in, ktir_superdsc::sdsc_abstract::RungWidth::ONE)
                .expect("the seat's width mints"),
            laws,
        )
        .expect("the seat stages");
        let head_stride = seat.seed_row_words as usize * 4;
        assert_eq!(binds.len(), 5, "{ctx}: four seed tables and inv_t");
        for (tid, bytes) in &binds {
            for r in [2usize, 3] {
                assert_eq!(
                    &bytes[r * head_stride..r * head_stride + 4],
                    &bytes[0..4],
                    "{ctx}: bind t{tid:?} row {r} (a padding slot) staged words row 0's own \
                     are not — the pad clamp broke",
                );
            }
        }
    }

    #[test]
    fn a_full_rung_classes_no_row_as_a_pad() {
        // ⭐ THE FULL-OCCUPANCY LAW (auditor order 2026-10-27): with live ==
        // rows, EVERY row runs its own request's draw — no row is classed as
        // a pad (the non-pipelined tree seated a 4-request launch's fourth
        // row greedy; this pin refuses that class of defect here).
        let positions: Vec<u32> = (0..4).map(|i| 10 + i).collect();
        let owned: Vec<SampledDraw> = (0..4)
            .map(|i| SampledDraw {
                seed: 1000 + i as u64,
                inv_t: 0.5,
            })
            .collect();
        let draws: Vec<Option<&SampledDraw>> = owned.iter().map(Some).collect();
        let bound = BoundLaws::pad(four_wide(&seat_of(4)), live_laws(&draws, &positions))
            .expect("the full laws lay");
        let laws = bound.laws();
        assert_eq!(laws.len(), 4);
        for (s, row) in laws.iter().enumerate() {
            let law = row.draw.unwrap_or_else(|| {
                panic!("row {s} of a FULL rung staged greedy — no row is a pad")
            });
            assert_eq!(law.seed, 1000 + s as u64, "row {s} runs its OWN draw");
            assert_eq!(row.step, 10 + s as u32, "row {s} keeps its own step salt");
        }
    }

    #[test]
    fn a_greedy_live_0_clamps_its_pads_to_greedy() {
        let seat = seat_of(4);
        let draws: [Option<&SampledDraw>; 2] = [None, None];
        let bound = BoundLaws::pad(four_wide(&seat), live_laws(&draws, &TWO_OF_FOUR))
            .expect("the greedy laws lay");
        let laws = bound.laws();
        // The law itself: pads 2 and 3 carry live 0's law — greedy, at live
        // 0's own step salt (the word the gate's 0 makes inert).
        assert!(laws[2].draw.is_none() && laws[3].draw.is_none());
        assert_eq!(laws[2].step, laws[0].step, "the pad clamps live 0's step");
        assert_eq!(laws[3].step, laws[0].step, "every pad clamps live 0's step");
        assert_pads_stage_live_0(&seat, &bound, "greedy live 0");
    }

    #[test]
    fn a_sampled_live_0_clamps_its_pads_to_its_draw() {
        let seat = seat_of(4);
        let draw = SampledDraw {
            seed: 0x0123_4567_89AB_CDEF,
            inv_t: 0.5,
        };
        // Live 0 sampled, live 1 greedy: the pads clamp LIVE 0'S law, not the
        // last live row's and not the greedy one.
        let draws: [Option<&SampledDraw>; 2] = [Some(&draw), None];
        let bound = BoundLaws::pad(four_wide(&seat), live_laws(&draws, &TWO_OF_FOUR))
            .expect("the sampled laws lay");
        let laws = bound.laws();
        for r in [2usize, 3] {
            let pad = laws[r]
                .draw
                .expect("the pad clamps live 0's draw, not greedy");
            assert_eq!(pad.seed, draw.seed, "pad {r}: live 0's seed");
            assert_eq!(
                pad.inv_t.to_bits(),
                draw.inv_t.to_bits(),
                "pad {r}: live 0's inv_t"
            );
            assert_eq!(laws[r].step, laws[0].step, "pad {r}: live 0's step salt");
        }
        // Live 1 keeps its OWN greedy law — the clamp touches pads alone.
        assert!(laws[1].draw.is_none());
        assert_pads_stage_live_0(&seat, &bound, "sampled live 0");
    }

    /// ⭐⭐⭐ THE ONCARD HAND-OFF'S OWN PIN (card-pinned 2026-10-27): an `OnCard` decode
    /// launch must NAME its two sticks for the caller to hand to the card, because the
    /// executor's refill re-sends every unkeyed `bound` entry on every submit — a
    /// previous `Host` launch's seed bind left in the maps would overwrite the card's own
    /// ChainStage pick before the gather reads it (the stuck-seed repetition: every
    /// batched text from the third token on was the seed token re-emitted, while solo —
    /// which re-seeds `Host` every step — stayed byte-identical). The skip is the launch's
    /// ONE fact about the sticks, exactly as the held causal key is its one fact about
    /// the mask.
    #[test]
    fn an_oncard_launch_names_its_sticks_and_a_host_launch_names_none() {
        use scratchy_subtile::host_tape::{HostTape, play};
        use scratchy_target_spyre::forward_tape::{
            ForwardInputs, ForwardShape, operands, tape_steps,
        };

        let chain = scratchy_target_spyre::wiring::ChainWiring {
            s_src: 41,
            l_src: 43,
            k: 3,
            hidden: 2048,
            replaces: 7,
            block: 65536,
        };
        let shape = ForwardShape {
            rows: 1,
            embed_src: 1,
            cos_srcs: &[],
            sin_srcs: &[],
            paged: Vec::new(),
            n_consts: 0,
            phase: scratchy_target_spyre::forward_tape::ForwardPhase::Decode { chain },
        };
        let steps = shape.steps();
        let ops = operands(&steps);
        let ftape = tape_steps(&steps, &ops);

        // (the hand-off list, whether the seeds staged, and the tape's own launch flag)
        let play_with = |chain_seeds: Option<&'static [usize]>| {
            let inputs = ForwardInputs {
                hidden: 2048,
                embed_tokens: &[],
                tokens: &[],
                chain_seeds,
                positions: &[],
                consts: &[],
                stick_major: true,
                paged: None,
            };
            let mut launcher = ForwardLauncher {
                shape: &shape,
                steps: &steps,
                inputs: &inputs,
                staged: None,
                tables: Vec::new(),
                acts: Vec::new(),
                acts_i32: Vec::new(),
                seeds: Vec::new(),
                card_owned_sticks: Vec::new(),
                launched: false,
            };
            play(&HostTape { steps: &ftape }, &mut launcher).expect("the decode tape plays");
            assert!(launcher.launched, "the tape must reach its device step");
            (launcher.card_owned_sticks, launcher.seeds)
        };

        // OnCard: the two ChainSeed steps stage nothing and the skip names EXACTLY the
        // chain's own sticks — the list the caller walks through `hand_to_card`.
        let (oncard, oncard_i32) = play_with(None);
        assert_eq!(
            oncard,
            vec![
                scratchy_target_spyre::bundle_code::PlaceId::Act(chain.s_src),
                scratchy_target_spyre::bundle_code::PlaceId::Act(chain.l_src),
            ],
            "the OnCard skip names the chain's own two sticks, once each"
        );
        assert!(
            oncard_i32.is_empty(),
            "an OnCard launch stages no seed words"
        );

        // Host: the seeds stage (per-row words through the raw channel) and NOTHING is
        // handed to the card — a Host launch owns its sticks this step.
        let (host, host_i32) = play_with(Some(&[1318]));
        assert!(
            host.is_empty(),
            "a Host-seeded launch names no card-owned stick"
        );
        assert_eq!(
            host_i32.len(),
            2,
            "the s and the l seed both stage through the raw channel"
        );
        // ⭐ EACH RANK'S SEED IS ITS OWN BLOCK'S. With the table cut into two 32768-column blocks,
        // token 1318 is rank 0's: rank 0 seeds its slab and lane, rank 1 the sentinel's zero row.
        type W2 = scratchy_target_spyre::bundle_code::collective::TpWorld<2>;
        let (r0, r1) = (
            scratchy_target_spyre::bundle_code::collective::Rank::<W2>::of::<0>(),
            scratchy_target_spyre::bundle_code::collective::Rank::<W2>::of::<1>(),
        );
        let mut split = host_i32[1].1.clone();
        split.chain.block = 32768;
        let alone = host_i32[1].1.words::<W2>(None);
        assert_eq!(
            split.words(Some(r0)),
            alone,
            "the owner seeds the token's own ramp"
        );
        assert_eq!(
            split.words(Some(r1)),
            scratchy_subtile::subtile_ir::chain_l_sentinel_ramp(chain.hidden),
            "a rank that does not hold the token seeds the zero row"
        );
    }
}
