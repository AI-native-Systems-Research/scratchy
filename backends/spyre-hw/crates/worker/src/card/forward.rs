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
use scratchy_target_spyre::host_buf::relend;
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
    // A staged table's `(tid, rows)` by its table name.
    fn uniform(
        consts: &'static [scratchy_target_spyre::wiring::BakedLoadConst],
        table: scratchy_target_spyre::wiring::SampleTable,
    ) -> Option<(u32, usize)> {
        consts.iter().find_map(|c| match c.kind() {
            scratchy_target_spyre::wiring::LoadConst::SampleTable { table: t, rows, .. }
                if t == table =>
            {
                Some((c.tid(), rows as usize))
            }
            _ => None,
        })
    }
    use scratchy_target_spyre::wiring::SampleTable;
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
    // ⭐ THE PLACEMENT IS THE LAUNCH'S ROWS: reading the LAUNCH's width (max'd
    // with the table's own) is what measures whether every stick head the
    // launch addresses actually holds the constant — a staged one-word stream
    // leaves rows past 0 reading ZERO.
    let mut hash: [Option<(scratchy_target_spyre_card::superdsc_exec::DeferredRead, u32)>; 4] =
        [None, None, None, None];
    let hash_tables = [
        SampleTable::Hc1,
        SampleTable::Hc2,
        SampleTable::Hc3,
        SampleTable::C256,
    ];
    for (slot, table) in hash.iter_mut().zip(hash_tables) {
        *slot = uniform(b.wiring.load_consts, table).and_then(|(tid, trows)| {
            defer_words(pf, tid, trows.max(rows) * U32_ELEMS_PER_STICK).map(|r| (r, tid))
        });
    }
    let lane = uniform(b.wiring.load_consts, SampleTable::Lane)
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
    /// The end's seat, from the launch's own `(seat, width)` pair — every rung mints the draw, so
    /// every launch has one.
    fn seat<'s>(seat: (&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth))
    -> Self::Seat<'s>;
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

/// Where a launch whose pick nobody reads stops, as a type — the program's baked
/// [`StoppedEnd`](scratchy_target_spyre::forward_tape::StoppedEnd), which [`run_unread`] reads.
pub(crate) trait Stop {
    /// The suffix a launch stopping here launches.
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch;
}

/// Before the suffix: the collectives ahead of it end on a whole cut cycle.
pub(crate) struct BeforeSuffix;

impl Stop for BeforeSuffix {
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch =
        scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Skipped;
}

/// After it: only the whole forward's collectives end on one, so the suffix runs and its pick is
/// left where the sampler wrote it.
pub(crate) struct AfterSuffix;

impl Stop for AfterSuffix {
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch =
        scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Launched;
}

/// A launch whose pick nobody reads — a prompt chunk that does not finish its prompt, a wave none
/// of whose tails finishes. It stops where `S` says and nothing is read back: the launch is
/// submitted and the host moves on.
pub(crate) struct Forwards<S: Stop>(std::marker::PhantomData<S>);

impl<S: Stop> LaunchEnd for Forwards<S> {
    const SUFFIX: scratchy_target_spyre_card::sdsc_runner::SuffixLaunch = S::SUFFIX;
    type Seat<'s> = ();
    type Out = ();

    fn seat(_seat: (&scratchy_target_spyre::wiring::SampleSeat, SeatWidth)) {}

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
        if let scratchy_target_spyre_card::superdsc_exec::ForwardLatch::Queued {
            landing: s, ..
        } = step.lead()
        {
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
        seat: (&'s scratchy_target_spyre::wiring::SampleSeat, SeatWidth),
    ) -> Self::Seat<'s> {
        seat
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
    /// One sequence: `rows.real` tokens from position `rows.start`, in the pages `blocks`.
    Sequence {
        blocks: &'a [scratchy_target_spyre::paged_step::PoolPage],
        rows: StepRows,
    },
    /// A decode batch: one token per live sequence, in slot order; the rung's rows past them are
    /// padding, written at the null slot (`paged_step::batch_sources`).
    Batch { seqs: &'a [BatchSeq<'a>] },
    /// ⭐ A WAVE OF CONTINUATION TAILS on a packed rung — `steps` dense from window 0 (request
    /// `r` rides window `r`), each request's window `width` rows wide: the rung's own
    /// per-request width, the fact every row law below divides by. The windows past the live
    /// requests are the rung's EMPTY slots (`paged_step::card_step_sources`'s empty-slot law:
    /// their writes reach no request's cache and their answers are read by nobody).
    Packed {
        steps: &'a [scratchy_target_spyre::paged_step::RequestStep<'a>],
        width: usize,
    },
}

impl LaunchRows<'_> {
    /// THE POSITION THE BODY IS SELECTED BY — the session's `step_body(p)` picks the narrowest walk
    /// reaching `p + 1` positions, so `p` is the last position any row of the launch reaches.
    fn last_pos(&self) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.end() - 1,
            LaunchRows::Batch { seqs } => seqs.iter().map(|q| q.pos).max().unwrap_or(0),
            // The deepest position ANY request reaches — the body the session selects must
            // walk to every request's keys, not one of them.
            LaunchRows::Packed { steps, .. } => {
                steps.iter().map(|s| s.rows.end()).max().unwrap_or(1) - 1
            }
        }
    }

    /// The live rows — a sequence's real tokens, a batch's sequences, or a wave's every
    /// request's real rows (the count its concatenated host seeds carry).
    fn live(&self) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.real(),
            LaunchRows::Batch { seqs } => seqs.len(),
            LaunchRows::Packed { steps, .. } => steps.iter().map(|s| s.rows.real()).sum(),
        }
    }

    /// Bound row `r`'s position. A pad row's is a live row's: a sequence's pad row repeats its last
    /// real token (`StepRows::pos`), a batch's repeats live 0 (its write lands at the null slot, so
    /// what it computes is never read). A wave's row `r` is window `r / width`'s row
    /// `r % width` — its own request's position, a pad row clamped to its request's last real
    /// one; an EMPTY window's rows take live 0's last real position, the same clamp the
    /// decode's pad rows take.
    fn pos(&self, r: usize) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.pos(r),
            LaunchRows::Batch { seqs } => seqs.get(r).unwrap_or(&seqs[0]).pos,
            LaunchRows::Packed { steps, width } => match steps.get(r / width) {
                Some(req) => req.rows.pos(r % width),
                None => steps[0].rows.pos(width - 1),
            },
        }
    }

    /// The live row a bound row `r` takes its token from. A wave's row takes its own
    /// window's, clamped to its request's last real row; an empty window's rows take live
    /// 0's last real row, so the seed law's `t[live_of(r)]` always names a real token.
    fn live_of(&self, r: usize) -> usize {
        match self {
            LaunchRows::Sequence { rows, .. } => rows.live(r),
            LaunchRows::Batch { seqs } => {
                if r < seqs.len() {
                    r
                } else {
                    0
                }
            }
            LaunchRows::Packed { steps, width } => {
                let q = r / width;
                let mut base = 0;
                for (i, req) in steps.iter().enumerate() {
                    if i == q {
                        return base + req.rows.live(r % width);
                    }
                    base += req.rows.real();
                }
                steps[0].rows.last_live()
            }
        }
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

    /// The first of [`Self::slots`] — the first window's, a lone packed tail's own.
    pub(crate) fn first_slot(&self) -> crate::card::exec::SeatSlot {
        self.rows.first()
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
    // for, staged before anything runs. A [`Forwards`] launch's pick is never read, so the value it
    // passes is inert — but it is still that request's own.
    pub(crate) laws: SeatLaws<'a>,
}

/// ⭐ A LAUNCH'S HOST BUFFERS, KEPT ACROSS LAUNCHES — every list [`run_card_launch`] gathers a
/// step in: the classes' paged steps and card tables, the rows' tokens and positions, the forward
/// tape and its operands, the launcher's binds and the seat's laws. Each is lent to one launch at
/// that launch's borrows ([`relend`]) and handed back empty, so a launch allocates none of them
/// once a launch as wide has run.
#[derive(Default)]
pub(crate) struct LaunchScratch {
    paged: Vec<scratchy_target_spyre::wiring::PagedStep>,
    card: Vec<scratchy_target_spyre::paged_step::CardSources<'static>>,
    /// Each class's table lists from the launch before, emptied
    /// ([`scratchy_target_spyre::paged_step::CardSources::emptied`]) for the next decode batch.
    card_lists: Vec<scratchy_target_spyre::paged_step::CardSources<'static>>,
    tokens: Vec<usize>,
    positions: Vec<u32>,
    steps: Vec<scratchy_target_spyre::forward_tape::ForwardStep>,
    ops: Vec<scratchy_subtile::host_tape::Operand>,
    tape: Vec<scratchy_subtile::host_tape::Step<'static>>,
    tables: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::HostTable<'static>,
    )>,
    /// The rotary tables' frequency rows, handed back for the next launch's
    /// ([`scratchy_target_spyre::forward_tape::HostTable::into_spare`]).
    freqs: Vec<Vec<f32>>,
    acts_i32: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        &'static dyn scratchy_target_spyre::forward_tape::WordTable,
    )>,
    seeds: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::ChainSeed,
    )>,
    card_owned_sticks: Vec<scratchy_target_spyre::bundle_code::PlaceId>,
    laws: Vec<RowLaw<'static>>,
}

/// ⭐ A LAUNCH WHOSE PICK NOBODY READS, STOPPED WHERE ITS PROGRAM'S CUT LAW SAYS — the bundle's
/// baked end ([`scratchy_target_spyre::forward_tape::ForwardPhase::stopped_end`]) read, never
/// re-derived: before the suffix ([`BeforeSuffix`]) when the collectives ahead of it end on a whole
/// cut cycle, after it ([`AfterSuffix`]) when only the whole forward's do.
pub(crate) fn run_unread(
    rows_in: LaunchRows<'_>,
    sh: &Shared<'_>,
    pf: &mut SuperDscSession,
    step_stage: &mut crate::card::types::StepStage,
    b: &BundleMeta,
    width: ktir_superdsc::sdsc_abstract::RungWidth,
    sampler: SamplerLaws<'_>,
) -> ExecutorResult<()> {
    use scratchy_target_spyre::forward_tape::StoppedEnd;
    match b.wiring.phase.stopped_end() {
        StoppedEnd::SkipsSuffix => run_card_launch::<Forwards<BeforeSuffix>>(
            rows_in, sh, pf, step_stage, b, width, sampler,
        ),
        StoppedEnd::RunsSuffix => {
            run_card_launch::<Forwards<AfterSuffix>>(rows_in, sh, pf, step_stage, b, width, sampler)
        }
    }
}

/// ⭐ ONE CARD LAUNCH ON THE PAGED STEP — the forward tape at the rung's `width` rows, the step's
/// tables for the body that runs, and the minted sampler's seat; then the launch.
///
/// ⭐ THE BODY IS ASKED FIRST. The session selects the narrowest walk that reaches the launch's last
/// position (`SuperDscSession::step_body`), and the step the host stages is THAT body's
/// (`PagedStep::on_body` at its sweep): the page table one block per trip, the mask stack one tile
/// per trip. The launch is handed the same position, so the body staged for and the body launched
/// are one body by construction.
///
/// `b` is the wiring the rung runs under — always its own: a prompt chunk's, the one-request
/// decode's, a decode batch rung's (`DecodeBatchRung::wiring`); `width` is the rung's own baked row
/// count, which every extent here is sized by.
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
    step_stage: &mut crate::card::types::StepStage,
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
    // The launch's buffers, each lent at this launch's borrows and handed back below.
    let LaunchScratch {
        paged: paged_buf,
        card: card_buf,
        card_lists,
        tokens: tokens_buf,
        positions: positions_buf,
        steps: steps_buf,
        ops: ops_buf,
        tape: tape_buf,
        tables: tables_buf,
        freqs: freqs_buf,
        acts_i32: acts_buf,
        seeds: seeds_buf,
        card_owned_sticks: sticks_buf,
        laws: laws_buf,
    } = &mut step_stage.scratch;
    let mut paged = std::mem::take(paged_buf);
    paged.clear();
    let mut card: Vec<scratchy_target_spyre::paged_step::CardSources<'_>> =
        relend(std::mem::take(card_buf));
    for (s, rung) in b.wiring.paged.iter().map(|p| p.step).zip(walks) {
        // The class's lists from the launch before — every class takes one and hands one back,
        // so the spares stay one per class; a sequence launch's stager builds its own.
        let lists = card_lists.pop().unwrap_or_default();
        let (step, sources) = match &rows_in {
            // One request's list: a sequence launch is one request today — the packing that
            // widens this list is the concurrent-prefill rung's own step, not this front's.
            LaunchRows::Sequence { blocks, rows } => {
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
            LaunchRows::Batch { seqs } => {
                let step = s.on_batch_body(width, rung.walk);
                let card =
                    scratchy_target_spyre::paged_step::card_batch_sources(&step, seqs, lists)
                        .map_err(staging)?;
                (*step, card)
            }
            // ⭐ THE WAVE'S OWN STEPS, one window per request — `card_step_sources` stages
            // each request's three tables at its window's own tids and the empty slots past
            // the live ones as no request's.
            LaunchRows::Packed { steps, .. } => {
                let step = s.on_body_packed(rung.walk);
                let card = scratchy_target_spyre::paged_step::card_step_sources(&step, steps)
                    .map_err(staging)?;
                (*step, card)
            }
        };
        paged.push(step);
        card.push(sources);
    }
    // ⭐ ONE TOKEN PER BOUND ROW — a pad row takes its live row's (`LaunchRows::live_of`). An
    // `OnCard` launch binds none: its seeds are the card's own ChainStage writes, which only a
    // decode-phase bundle's tape reads.
    let mut tokens = std::mem::take(tokens_buf);
    tokens.clear();
    match seeds {
        ktir_superdsc::sdsc_abstract::SeedSource::Host(t) => {
            if t.len() != live {
                return Err(werr(format!(
                    "card launch: {} seed token(s) for {live} live row(s) — one per live row",
                    t.len()
                )));
            }
            tokens.extend((0..mq).map(|r| t[rows_in.live_of(r)]));
        }
        ktir_superdsc::sdsc_abstract::SeedSource::OnCard => {
            if matches!(
                b.wiring.phase,
                scratchy_target_spyre::forward_tape::ForwardPhase::Prefill { .. }
            ) {
                return Err(werr(
                    "card launch: a prompt chunk cannot seed from the card — every prompt row's \
                     token is a host fact and the EmbedRow push reads it",
                ));
            }
        }
    }
    for &tok in &tokens {
        if tok >= vocab {
            return Err(werr(format!("card launch: token {tok} >= vocab {vocab}")));
        }
    }
    let mut positions = std::mem::take(positions_buf);
    positions.clear();
    positions.extend((0..mq).map(|r| rows_in.pos(r) as u32));
    // Whole fp16 sticks — the pool's own `POOL_STICK` (the emitter's own pad law), never a
    // literal 64.
    let stick = ktir_superdsc::sdsc_abstract::POOL_STICK as usize;
    if h % stick != 0 {
        return Err(werr(format!(
            "card launch: hidden={h} is not a whole number of {stick}-element sticks"
        )));
    }
    let launch_rows = scratchy_target_spyre::wiring::StagedRows::of_launch(mq)
        .ok_or_else(|| werr("card launch with zero rows".to_string()))?;
    let shape = b.wiring.forward_shape_within(
        scratchy_target_spyre::wiring::RowCapacity::of_baked_rung(width),
        launch_rows,
        paged,
    );
    let inputs = scratchy_target_spyre::forward_tape::ForwardInputs {
        hidden: h,
        embed_table: sh.embed_table,
        tokens: &tokens,
        // ⭐ THE SEED LAW'S WIRE SPELLING: a decode launch seeds the sticks only in the `Host` arm;
        // an `OnCard` launch passes `None` and the launcher's ChainSeed steps stage nothing. A
        // prompt chunk's tape has no ChainSeed step, so `Some` there is inert.
        chain_seeds: match seeds {
            ktir_superdsc::sdsc_abstract::SeedSource::Host(_) => Some(&tokens[..]),
            ktir_superdsc::sdsc_abstract::SeedSource::OnCard => None,
        },
        positions: &positions,
        stick_major: true,
        paged: Some(card.as_slice()),
    };
    let mut fsteps = std::mem::take(steps_buf);
    fsteps.clear();
    fsteps.extend(shape.steps());
    let mut fops = std::mem::take(ops_buf);
    fops.clear();
    fops.extend(scratchy_target_spyre::forward_tape::operands(&fsteps));
    let mut ftape: Vec<scratchy_subtile::host_tape::Step<'_>> = relend(std::mem::take(tape_buf));
    ftape.extend(scratchy_target_spyre::forward_tape::tape_steps(
        &fsteps, &fops,
    ));
    let mut seeds_lent = std::mem::take(seeds_buf);
    seeds_lent.clear();
    let mut sticks_lent = std::mem::take(sticks_buf);
    sticks_lent.clear();
    let mut launcher = ForwardLauncher {
        shape: &shape,
        steps: &fsteps,
        inputs: &inputs,
        staged: None,
        tables: relend(std::mem::take(tables_buf)),
        freqs: std::mem::take(freqs_buf),
        acts_i32: relend(std::mem::take(acts_buf)),
        seeds: seeds_lent,
        card_owned_sticks: sticks_lent,
        launched: false,
    };
    scratchy_subtile::host_tape::play(
        &scratchy_subtile::host_tape::HostTape { steps: &ftape },
        &mut launcher,
    )
    .map_err(|e| werr(format!("card forward tape: {e}")))?;
    debug_assert!(launcher.launched, "the tape must reach its device step");
    // ⭐⭐⭐ THE ONCARD HAND-OFF, BEFORE THIS LAUNCH'S SUBMIT. The sticks the skip named are
    // the card's from this step on: the step binds no seed, so it sends nothing over the
    // previous step's ChainStage pick, and the hand-off names the stick's writer for the
    // submit's completeness walk. A later churned seating re-binds its seeds from the collected
    // picks, which takes them back.
    for id in &launcher.card_owned_sticks {
        pf.hand_to_card(*id);
    }
    let mut tables = launcher.tables;
    *freqs_buf = launcher.freqs;
    let mut acts_i32 = launcher.acts_i32;
    let seeds = launcher.seeds;
    *sticks_buf = launcher.card_owned_sticks;
    // ⭐ EVERY LAUNCH OF A BUNDLE THAT MINTS THE DRAW BINDS ITS SAMPLER SEAT, every row of it,
    // before anything runs — a [`Forwards`] launch included. Its suffix is skipped, but the
    // seat's five sources are placed in this bundle all the same, and the launch's completeness
    // check (`require_sources_filled`) refuses a placed source nobody wrote. The laws such a
    // launch stages are this request's own, so nothing is invented.
    //
    // ⭐ THE LAUNCH'S SEAT AND WIDTH, BOUND ONCE: the width is [`SeatWidth`]'s
    // ONE mint for the whole launch — the staging block and the end's read
    // below read this one value, never a second mint.
    let seat = &b.wiring.sample_seat;
    let seat_width = SeatWidth::of_launch(seat, &rows_in, width)?;
    // ⭐ THE END'S SEAT, TAKEN BEFORE ANYTHING STAGES: a launch that picks takes the launch's own
    // (seat, width) pair as its binding (the pair is `Copy`, so the staging block below reads the
    // same one).
    let end_seat = E::seat((seat, seat_width));
    let mut laws: Vec<RowLaw<'_>> = relend(std::mem::take(laws_buf));
    match (seat_laws, &rows_in) {
        // A PROMPT CHUNK: one request, row `r` at its own position, a pad row clamped to the
        // last real one (the consumed pick is the last baked row's, so the pad row carries the
        // draw the last real row would).
        (SeatLaws::Prompt { draw }, LaunchRows::Sequence { rows, .. }) => {
            laws.extend((0..seat_width.get()).map(|r| RowLaw {
                draw,
                step: rows.pos(r) as u32,
            }))
        }
        // A DECODE: live row `s` runs its own request's draw at its own position, and a pad row
        // runs live 0's ([`pad_law_of`]).
        (SeatLaws::Batch { draws }, LaunchRows::Batch { .. }) => batch_seat_laws(
            &mut laws,
            draws,
            live,
            |s| rows_in.pos(s) as u32,
            seat_width.get(),
        )?,
        // ⭐ A WAVE OF TAILS: seat row `r` is request `r`'s folded answer row — its law is
        // request `r`'s draw at request `r`'s LAST position, and a pad seat row (an empty
        // window's answer) runs live 0's, the pad clamp.
        (SeatLaws::Packed { draws }, LaunchRows::Packed { steps, .. }) => batch_seat_laws(
            &mut laws,
            draws,
            steps.len(),
            |s| (steps[s].rows.end() - 1) as u32,
            seat_width.get(),
        )?,
        // ⭐ THE LAWS AND THE LAUNCH'S ROWS ARE PAIRED — the enum's own law. A mismatch is
        // refused where the seat is staged, never silently resolved: staging one
        // request's Prompt laws over a wave's windows would draw every window with one
        // request's seed, and a Batch's per-row laws over a wave would salt every seat
        // row with request 0's positions.
        _ => {
            return Err(werr(
                "card launch: the seat laws do not match the launch's rows — Prompt laws on a \
                 sequence, Batch laws on a decode, Packed laws on a wave"
                    .to_string(),
            ));
        }
    };
    let seat_tables = sample_binds(seat, seat_width, &laws)?;
    acts_i32.extend(seat_tables.iter().map(|(id, w)| {
        (
            *id,
            w as &dyn scratchy_target_spyre::forward_tape::WordTable,
        )
    }));
    if flags().phase_time {
        eprintln!(
            "[sdsc-host] card_stage={:.2} ms  ({} tables, {} int32 binds)",
            t_stage.elapsed().as_secs_f64() * 1e3,
            tables.len(),
            acts_i32.len(),
        );
    }
    // ⭐ EVERY CHANNEL OF THE STEP, ONCE — packed once for the world into the step stage, then
    // every card sends its runs out of it and rings its doorbell (`SuperDscSession::submit_bound`).
    let binds = scratchy_target_spyre_card::sdsc_runner::StepBinds {
        tables: &tables,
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
    // waits on the card. The stage's own quiet point waits each card's last send out of the
    // slot this step packs into — the step before the previous one's, which the card played at
    // that step's START, so the card is still running the previous step when the stage returns.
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
    // ⭐ HOW THE STEP REACHES THE CARD — a decode batch whose end picks plays its body's image;
    // every chunk and wave walks, launching the suffix its end states.
    let form = match (kind, E::SUFFIX) {
        (
            scratchy_serving_worker::step_segs::StepKind::Decode,
            scratchy_target_spyre_card::sdsc_runner::SuffixLaunch::Launched,
        ) => scratchy_target_spyre_card::sdsc_runner::StepForm::Decode,
        (_, suffix) => scratchy_target_spyre_card::sdsc_runner::StepForm::Chunk(suffix),
    };
    let stage = t_stage.elapsed();
    let t_submit = std::time::Instant::now();
    let (bind, step) = pf
        .submit_bound(&mut step_stage.slots, &binds, mq, seq_pos, form)
        .map_err(|e| werr(format!("superdsc submit (mq={mq}, at={seq_pos}): {e}")))?;
    let t_doorbell = std::time::Instant::now();
    // The launch's buffers, handed back for the next launch — the borrowers first.
    freqs_buf.extend(tables.drain(..).filter_map(|(_, t)| t.into_spare()));
    *tables_buf = relend(tables);
    *acts_buf = relend(acts_i32);
    *seeds_buf = seeds;
    *laws_buf = relend(laws);
    *tape_buf = relend(ftape);
    *ops_buf = fops;
    *steps_buf = fsteps;
    card_lists.extend(
        card.drain(..)
            .map(scratchy_target_spyre::paged_step::CardSources::emptied),
    );
    *card_buf = relend(card);
    *tokens_buf = tokens;
    *positions_buf = positions;
    *paged_buf = shape.paged;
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
        scratchy_target_spyre::forward_tape::HostTable<'a>,
    )>,
    /// The frequency rows earlier launches' rotary tables handed back, for this launch's.
    pub(crate) freqs: Vec<Vec<f32>>,
    /// ⭐ RAW LE 32-bit binds — the paged step's index tables (borrowed from the step's own
    /// tables) and the sampler seat's words. Kept apart from [`Self::tables`] because they need a
    /// DIFFERENT shadow write: a value is written in the card's fp16, an index must be copied
    /// verbatim.
    pub(crate) acts_i32: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        &'a dyn scratchy_target_spyre::forward_tape::WordTable,
    )>,
    /// ⭐ THE CHAIN'S SEEDS — per rank, so not in [`Self::acts_i32`]: every card of a sharded world
    /// binds its own vocabulary block's words (`SuperDscSession::stage_step_acts_seeded`).
    pub(crate) seeds: Vec<(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::ChainSeed,
    )>,
    /// ⭐⭐⭐ THE STICKS THIS LAUNCH HANDS TO THE CARD — filled by the ChainSeed skip below.
    /// An `OnCard` launch's sticks are the CARD'S: the previous step's ChainStage writes them,
    /// and this launch binds no seed, so its step sends nothing over them. The caller walks
    /// this list through [`SuperDscSession::hand_to_card`] after the tape plays, which names
    /// the card as the sticks' writer for the executor's completeness walk — without it the
    /// launch is refused for a source no step filled.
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
        // ⛔⛔⛔ AND THE SKIP GOES FURTHER THAN "STAGE NOTHING". A step sends only what it binds,
        // so the skipped seed leaves the card's own ChainStage pick in place; but the executor's
        // completeness walk must learn who wrote the sticks, or it refuses the launch for a
        // source no step filled. The skip therefore NAMES the two sticks for the caller to hand
        // to the card ([`Self::card_owned_sticks`]).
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
                scratchy_target_spyre::forward_tape::ForwardPhase::Prefill { .. } => {}
            }
            self.staged = None;
            return Ok(());
        }
        let staged = scratchy_target_spyre::forward_tape::kernel_values(
            step,
            self.shape,
            self.inputs,
            &mut self.freqs,
        )?;
        self.staged = Some((step.tensor, staged));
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
                scratchy_target_spyre::forward_tape::ForwardPhase::Prefill { .. } => false,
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
            // ⛔ ITS OWN LIST, AND ITS OWN ENCODING. Routing int32 entries through an fp16 channel
            // would re-encode every address as fp16 — a valid, different page number, fluent
            // output from another row's keys. The step packs them verbatim (`StepSource::Raw`).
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

/// ⭐ THE DECODE'S OWN LAW WALK — one law per baked row of the seat:
/// live slot `s` of the `live` runs its request's draw at that request's own
/// position (`pos(s)`), and a padding slot runs live 0's ([`pad_law_of`]).
/// Extracted from the staging arm so the pad clamp is pinnable without a
/// launch. The laws are laid into `laws`, the launch's own buffer, from empty.
fn batch_seat_laws<'a>(
    laws: &mut Vec<RowLaw<'a>>,
    draws: &[Option<&'a SampledDraw>],
    live: usize,
    pos: impl Fn(usize) -> u32,
    seat_rows: usize,
) -> ExecutorResult<()> {
    if draws.len() != live || draws.len() > seat_rows {
        return Err(werr(format!(
            "card launch: {} seat law(s) for {live} live row(s) in a {seat_rows}-row seat — one \
             law per live request, in slot order",
            draws.len(),
        )));
    }
    laws.clear();
    for s in 0..seat_rows {
        match draws.get(s) {
            Some(&draw) => laws.push(RowLaw { draw, step: pos(s) }),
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
    Ok(())
}

/// ⭐ THE SEAT LAWS ONE LAUNCH RUNS ITS ROWS UNDER — the three shapes a caller
/// can know them in, and ONLY those three: a prompt-final chunk serves ONE
/// request whose rows are consecutive positions of one sequence, a decode
/// batch serves one request PER LIVE ROW, and a wave of tails serves one
/// request PER WINDOW. The variant must match the launch's own rows (the
/// staging match refuses every other pairing); a mismatch is refused where
/// the seat is staged, never silently resolved.
pub(crate) enum SeatLaws<'a> {
    /// A prompt-final chunk: every baked row runs `draw` — real row `i` at its
    /// own position `start + i`, and a pad row at the last real position it
    /// clamps to (the pad row replicates the last real token's entire forward,
    /// and the CONSUMED pick is the last baked row's, so the pad row must carry
    /// the same draw the last real row would, or an unfilled rung would pick
    /// greedy for a sampled request).
    Prompt { draw: Option<&'a SampledDraw> },
    /// A decode: one law per LIVE row, in slot order — that row's request's
    /// draw at that request's own position. A padding slot runs LIVE 0'S LAW
    /// ([`pad_law_of`], the pad clamp); its pick is never read.
    Batch {
        draws: &'a [Option<&'a SampledDraw>],
    },
    /// ⭐ A WAVE OF TAILS: one law per REQUEST, in window order — seat row `r`
    /// is request `r`'s folded answer row, so it runs request `r`'s draw at
    /// request `r`'s LAST position (the row the lm-head fold takes). A pad seat
    /// row — an empty window's answer — runs live 0's law ([`pad_law_of`]); its
    /// pick is never read.
    Packed {
        draws: &'a [Option<&'a SampledDraw>],
    },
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
/// for the seed tables, IEEE f32 for inv_t; a value table's channel converts
/// to SEN169 and is NOT verbatim.
fn sample_binds<'l, 'a>(
    seat: &scratchy_target_spyre::wiring::SampleSeat,
    width: SeatWidth,
    laws: &'l [RowLaw<'a>],
) -> ExecutorResult<SeatBinds<'l, 'a>> {
    let rows = width.get();
    if laws.len() != rows {
        return Err(werr(format!(
            "the sampler seat holds {rows} baked row(s) but {} law(s) were staged — one law per \
             baked row, never fewer, never more",
            laws.len()
        )));
    }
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
    //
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
    let table = |word: SeatWord| SeatTable {
        laws,
        word,
        stride_bytes,
        gate_stride_bytes,
    };
    let [s0, s1, s2, s3] = seat.seed_words;
    let act = scratchy_target_spyre::bundle_code::PlaceId::Act;
    Ok([
        (act(s0), table(SeatWord::Seed(0))),
        (act(s1), table(SeatWord::Seed(1))),
        (act(s2), table(SeatWord::Seed(2))),
        (act(s3), table(SeatWord::Gate)),
        (act(seat.invt), table(SeatWord::InvT)),
    ])
}

/// The seat's five word tables at their tids: the seed quadruple's four, then inv_t.
type SeatBinds<'l, 'a> = [(
    scratchy_target_spyre::bundle_code::PlaceId,
    SeatTable<'l, 'a>,
); 5];

/// Which of the seat's five word tables: a seed word `k` of the quadruple, the gate (its fourth,
/// the one carrying the β reservation), or inv_t.
#[derive(Clone, Copy)]
enum SeatWord {
    Seed(usize),
    Gate,
    InvT,
}

/// ⭐ ONE OF THE SEAT'S WORD TABLES, AS ITS LAW — row `r`'s word of its law ([`seat_words`]) at
/// the row's stick head, through the one col law (`stage_col_stick_heads_into`; the gate's sweep
/// through `stage_gate_sweep_into`), written by the pack straight into the step's stage.
struct SeatTable<'l, 'a> {
    laws: &'l [RowLaw<'a>],
    word: SeatWord,
    stride_bytes: usize,
    gate_stride_bytes: usize,
}

impl scratchy_target_spyre::forward_tape::WordTable for SeatTable<'_, '_> {
    fn byte_len(&self) -> usize {
        self.laws.len()
            * match self.word {
                SeatWord::Gate => self.gate_stride_bytes,
                SeatWord::Seed(_) | SeatWord::InvT => self.stride_bytes,
            }
    }
    fn write(&self, dst: &mut [u8]) {
        let laws = self.laws;
        match self.word {
            SeatWord::Seed(k) => scratchy_target_spyre::wiring::stage_col_stick_heads_into::<4>(
                dst,
                self.stride_bytes,
                |r| seat_words(&laws[r]).0[k].to_le_bytes(),
            ),
            SeatWord::Gate => scratchy_target_spyre::wiring::stage_gate_sweep_into::<4>(
                dst,
                self.stride_bytes,
                self.gate_stride_bytes,
                |r| seat_words(&laws[r]).0[3].to_le_bytes(),
            ),
            // inv_t per row: the greedy law's 1.0, or the draw's own 1/T — at temperature 1.0
            // the two are the same bytes and only the seed and gate words differ. The same col
            // law and the same stride (an f32 word shares the u32 stick geometry).
            SeatWord::InvT => scratchy_target_spyre::wiring::stage_col_stick_heads_into::<4>(
                dst,
                self.stride_bytes,
                |r| seat_words(&laws[r]).1.to_le_bytes(),
            ),
        }
    }
}

/// ⭐ #32 (c3) — THE COLLECT HALF of every launch that picks: park on the idx
/// read's own completion (this read's D2H, then the shadow's quiet point,
/// never a whole-stream sync), then decode the bytes the ring slot holds. The
/// SAME door for a decode step (from the drain, or in-call when the schedule
/// cannot defer) and for a prompt's final chunk (in-call: its first generated
/// token, the one wait a prompt meets) — the only difference is when, never
/// what.
pub(crate) fn collect_decode_tokens<'p>(
    session: &mut SuperDscSession,
    sub: &SubmittedDecode,
    picks: &'p mut Vec<u32>,
) -> ExecutorResult<crate::card::exec::LaunchPicks<'p>> {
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
    // word buffer — into the drain's own pick buffer, kept across steps.
    session
        .finish_deferred_read_with(&sub.read, &sub.step, |bytes| {
            decode_idx_stick(
                bytes,
                sub.rows.get(),
                sub.idx_row_words as usize,
                sub.vocab,
                picks,
            )
        })
        .map_err(|e| werr(format!("sampler idx readback (t{}): {e}", sub.result_id)))??;
    let toks: &'p [u32] = picks;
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
            Ok(b) => log_decode_top2(&b, sub.rows.get(), *pad_vocab, sub.vocab, toks, *row_tid),
            Err(e) => {
                tracing::debug!("DECODE_READBACK t{row_tid}: the seat read failed: {e}")
            }
        }
    }
    // ⭐ THE SEAT TABLES' OWN LINE (debug only): the greedy-draw
    // localization's staged byte-groups, stated from the same collect the
    // pick came back at — the deferred home the readback always had.
    if let Some(tables) = &sub.dbg_tables {
        log_seat_tables(session, sub, toks, tables);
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
/// the narrowest prefill rung that holds it and reaches its positions (`PagedStep::reach`): a chunk at
/// position 0 on the ladder whose walk covers its own pages, a chunk past it on the ladder whose walk
/// covers the pool. Each chunk stages its paged step from the request's KV blocks, writes its keys at
/// its own positions and attends every key at or before each row's position; a chunk's pad rows
/// repeat its last real token, so their writes are the last real token's own. The chunk that finishes
/// the prompt runs its suffix: the rung's minted sampler picks the first generated token on the card.
pub(crate) fn superdsc_forward_chunk(
    sh: &Shared<'_>,
    chunks: &mut ChunkLadder,
    stage: &mut crate::card::types::StepStage,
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
    let blocks: Vec<_> = tokens
        .block_table(id)
        .map(|t| scratchy_target_spyre::paged_step::request_pages(t).collect())
        .unwrap_or_default();
    let end = start + n;
    let mut pos = start;
    // ⭐ THE PROMPT'S OWED PICK — the prompt-final chunk's piece, riding the executor's
    // step queue to whoever drains it. Nothing this loop does waits on the card: the
    // chunks submit back to back, and the ONE host wait a prompt meets is the drain that
    // owes this piece.
    let mut owed: Option<crate::card::exec::InFlightStep> = None;
    // The request's tokens at positions `from..to`, as a chunk seeds them.
    let toks_at = |from: usize, to: usize| {
        (from..to)
            .map(|p| {
                tokens.token_at(id, p).map(|t| t as usize).ok_or_else(|| {
                    werr(format!(
                        "superdsc prefill: chunk wants token {p} but this request has {}",
                        tokens.token_count(id),
                    ))
                })
            })
            .collect::<ExecutorResult<Vec<usize>>>()
    };
    while pos < end {
        let left = end - pos;
        // ⭐ THE ONE SELECTION — the chunk's rung by its reach and rows, its session and its wiring
        // borrowed together off that one rung, and THE SEAT IT RAN ON carried beside them, so the
        // prompt-final chunk's piece can state which session owes its read (the drain resolves it
        // back through `SuperDscBundle::step_session`).
        let seat = match chunks.seat_for(pos, left) {
            crate::card::types::LoneSeat::Family(seat) => seat,
            crate::card::types::LoneSeat::Packed(rung) => {
                // ⭐ A LONE TAIL ON A PACKED RUNG — a wave of one: its rows are the rung's first
                // window, the windows past it padded, and its pick that window's slot. The rung's
                // window holds every row left (the seat rule's own condition), so it finishes
                // this step's tokens.
                let tail = PackedTail {
                    id,
                    start: pos,
                    toks: toks_at(pos, end)?,
                    blocks: blocks.clone(),
                    draw: req.draw,
                    finishes: end >= tokens.prompt_len(id),
                };
                let tail = std::slice::from_ref(&tail);
                if let Some(sub) = packed_launch(sh, &mut chunks.packed, stage, rung, tail)? {
                    let pick = crate::card::exec::OwedPick::Slot(sub.first_slot());
                    owed = Some(crate::card::exec::InFlightStep {
                        sub,
                        seat: crate::card::types::StepSeat::Prefix(rung),
                        owed: crate::card::exec::Owed::Prompt { id, pick },
                    });
                }
                pos = end;
                continue;
            }
        };
        let ChunkRung {
            width: rung,
            meta,
            sess,
        } = chunks.rung(seat);
        let rung = *rung;
        let seat = crate::card::types::StepSeat::Chunk(seat);
        let width = rung.count();
        let real = left.min(width);
        let chunk_toks: Vec<usize> = toks_at(pos, pos + real)?;
        let last = pos + real == end;
        let finishes = last && end >= tokens.prompt_len(id);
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
            rows: StepRows::new(width, pos, real).ok_or_else(|| {
                werr(
                    "superdsc prefill: a chunk of zero real rows — or one wider than the rung — \
                     the chunker staged no chunk"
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
            let sub = run_card_launch::<Picks>(rows_in, sh, sess, stage, meta, rung, laws)?;
            owed = Some(crate::card::exec::InFlightStep {
                sub,
                seat,
                owed: crate::card::exec::Owed::Prompt {
                    id,
                    pick: crate::card::exec::OwedPick::One,
                },
            });
        } else {
            run_unread(rows_in, sh, sess, stage, meta, rung, laws)?;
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
    pub(crate) id: scratchy_core_common::RequestId,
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
    stage: &mut crate::card::types::StepStage,
    rung: PrefixRung,
    tails: &[PackedTail],
) -> ExecutorResult<Option<crate::card::exec::InFlightStep>> {
    Ok(packed_launch(sh, prefix, stage, rung, tails)?.map(|sub| {
        // ⭐ THE WAVE'S SLOTS, MINTED BY THE LAUNCH ITSELF — one per window
        // the rung's seat laid ([`SubmittedDecode::slots`]), tail `r` riding
        // window `r`. ONE mint, consumed by the drain's owed rows and the
        // exit's laid rows alike; a mid-prompt tail's pick is computed and
        // never read — the wave's own law.
        let wave_rows: Vec<crate::card::exec::OwedTail> = tails
            .iter()
            .zip(sub.slots())
            .map(|(t, slot)| crate::card::exec::OwedTail {
                id: t.id,
                pick: t.finishes.then_some(slot),
            })
            .collect();
        crate::card::exec::InFlightStep {
            sub,
            seat: crate::card::types::StepSeat::Prefix(rung),
            owed: crate::card::exec::Owed::Wave { rows: wave_rows },
        }
    }))
}

/// ⭐ THE PACKED LAUNCH — `tails` on the packed rung `rung`, tail `r` riding window `r`
/// ([`superdsc_forward_packed`] states the window law), its windows past the tails padded. The
/// submitted step when any tail finishes its prompt (the readback carries one pick per window,
/// owed through the caller's piece); `None` when every tail only forwards. Both a wave and a
/// lone tail the chunk ladder seats on a packed rung ([`crate::card::types::LoneSeat::Packed`])
/// launch through here, so the two cannot stage a window two ways.
fn packed_launch(
    sh: &Shared<'_>,
    prefix: &mut PrefixLadder,
    stage: &mut crate::card::types::StepStage,
    rung: PrefixRung,
    tails: &[PackedTail],
) -> ExecutorResult<Option<crate::spyre_forward::SubmittedDecode>> {
    let (meta, sess) = prefix.packed_parts(rung);
    let (w, s) = (rung.width(), rung.seqs());
    // ⭐ REQUEST `r`'S OWN STEP — its tail's rows from its own start, at most the window's
    // width (the selection held the widest tail), in its own pages.
    let steps: Vec<scratchy_target_spyre::paged_step::RequestStep<'_>> = tails
        .iter()
        .map(|t| {
            Ok(scratchy_target_spyre::paged_step::RequestStep {
                blocks: &t.blocks,
                rows: StepRows::new(w, t.start, t.toks.len()).ok_or_else(|| {
                    werr(
                        "a wave tail of zero real rows — or one wider than its window — the \
                         gatherer staged no tail"
                            .to_string(),
                    )
                })?,
            })
        })
        .collect::<ExecutorResult<_>>()?;
    // ⭐ THE SEEDS, CONCATENATED — one token per live row, window order: request `r`'s rows
    // take request `r`'s tokens ([`LaunchRows::live_of`]'s window law).
    let seeds: Vec<usize> = tails.iter().flat_map(|t| t.toks.iter().copied()).collect();
    let draws: Vec<Option<&SampledDraw>> = tails.iter().map(|t| t.draw.as_ref()).collect();
    let width = ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows((w * s) as u32)
        .ok_or_else(|| werr("the packed rung bakes zero rows".to_string()))?;
    // ⭐ THE WAVE'S END IS WHETHER ANY TAIL FINISHES — the suffix runs for every window of
    // the one tape either way, so a wave whose every tail is mid-prompt only forwards
    // ([`Forwards`] — no read, no wait, the host returns while the card runs the wave), and
    // a wave with a finishing tail picks ([`Picks`] — the readback carries `s` picks, one
    // per window, and they are owed through the piece).
    let sub = if tails.iter().any(|t| t.finishes) {
        Some(run_card_launch::<Picks>(
            LaunchRows::Packed {
                steps: &steps,
                width: w,
            },
            sh,
            sess,
            stage,
            meta,
            width,
            SamplerLaws {
                seeds: ktir_superdsc::sdsc_abstract::SeedSource::Host(&seeds),
                laws: SeatLaws::Packed { draws: &draws },
            },
        )?)
    } else {
        run_unread(
            LaunchRows::Packed {
                steps: &steps,
                width: w,
            },
            sh,
            sess,
            stage,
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
        seeds.len()
    );
    Ok(sub)
}

/// Run the prompt tokens `toks` at absolute positions `start..start+toks.len()` on the card's
/// prompt-chunk ladders ([`superdsc_forward_chunk`]).
pub(crate) fn forward_chunk(
    sh: &Shared<'_>,
    session: &mut SendnnSession,
    b: &BundleMeta,
    chunk: Chunk<'_>,
) -> ExecutorResult<ChunkOut> {
    let SendnnSession::SuperDsc(sb) = session;
    // ⭐ ONLY THE LADDER: the prompt runs through the prompt-chunk rungs, and a generation step
    // decodes on the decode sessions through the shared decode path in `spyre_exec`. The cap-bucket
    // meta `b` is not a fact this path reads: the ladder picks the rung, and each rung carries its
    // own wiring.
    let _ = b;
    superdsc_forward_chunk(sh, &mut sb.chunks, &mut sb.stage, chunk)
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
        use scratchy_subtile::extent::Dims;
        use scratchy_subtile::lower::{GemmWeight, InputRef, LoweringInput, OpDesc};
        use scratchy_subtile::subtile_ir::{
            SampleRows, SourceShape, SubOp, lower_region, mint_sample,
        };
        // K=1, vocab 5 — the one-request lm-head shape the mint admits, the
        // same fixture the spyre crate's own mint tests pin.
        let input = LoweringInput {
            dims: Dims::default(),
            exported: None,
            sources: vec![SourceShape::lit(rows, 1), SourceShape::lit(rows, 5)],
            ops: vec![OpDesc::literal(
                SubOp::MatmulTile {
                    n: 5,
                    weight: GemmWeight::Dense,
                },
                rows,
                vec![InputRef::Ext(0), InputRef::Ext(1)],
            )],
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

    /// Every staged bind's pad-row words equal row 0's — the four seed tables
    /// and inv_t alike. EVERY word sits at its row's STICK HEAD
    /// (the seat's own `seed_row_words` stride): the gate table's reservation is wider (the
    /// i32→f32 convert's device sweep, two sticks per row) but the sweep's
    /// second sticks are the reservation's own zero tail — the word the
    /// kernel reads is still the head, at the same stride as every other
    /// table.
    fn assert_pads_stage_live_0(
        seat: &scratchy_target_spyre::wiring::SampleSeat,
        laws: &[RowLaw<'_>],
        ctx: &str,
    ) {
        // The width comes through the REAL DOOR — `of_launch` over a real
        // `LaunchRows` (a sequence of four real rows at positions 10..13, the
        // TWO_OF_FOUR rung's own shape), never a spelled number: the staging
        // this pin checks is the same mint every launch reads.
        let rows_in = LaunchRows::Sequence {
            blocks: &[],
            rows: scratchy_target_spyre::paged_step::StepRows::new(4, 10, 4)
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
        for (tid, table) in &binds {
            let bytes = {
                use scratchy_target_spyre::forward_tape::WordTable;
                let mut b = vec![0xA5u8; table.byte_len()];
                table.write(&mut b);
                b
            };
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
        let mut laws = Vec::new();
        batch_seat_laws(&mut laws, &draws, positions.len(), |s| positions[s], 4)
            .expect("the full laws lay");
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
        let mut laws = Vec::new();
        batch_seat_laws(&mut laws, &draws, TWO_OF_FOUR.len(), |s| TWO_OF_FOUR[s], 4)
            .expect("the greedy laws lay");
        // The law itself: pads 2 and 3 carry live 0's law — greedy, at live
        // 0's own step salt (the word the gate's 0 makes inert).
        assert!(laws[2].draw.is_none() && laws[3].draw.is_none());
        assert_eq!(laws[2].step, laws[0].step, "the pad clamps live 0's step");
        assert_eq!(laws[3].step, laws[0].step, "every pad clamps live 0's step");
        assert_pads_stage_live_0(&seat, &laws, "greedy live 0");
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
        let mut laws = Vec::new();
        batch_seat_laws(&mut laws, &draws, TWO_OF_FOUR.len(), |s| TWO_OF_FOUR[s], 4)
            .expect("the sampled laws lay");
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
        assert_pads_stage_live_0(&seat, &laws, "sampled live 0");
    }

    /// ⭐⭐⭐ THE ONCARD HAND-OFF'S OWN PIN (card-pinned 2026-10-27): an `OnCard` decode
    /// launch binds no seed (a host seed over the card's own ChainStage pick is the stuck-seed
    /// repetition: every batched text from the third token on was the seed token re-emitted,
    /// while solo — which re-seeds `Host` every step — stayed byte-identical), and must NAME
    /// its two sticks for the caller to hand to the card, so the executor's completeness walk
    /// knows the card wrote them. A `Host` launch names none. The skip is the launch's ONE fact
    /// about the sticks.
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
            phase: scratchy_target_spyre::forward_tape::ForwardPhase::Decode { chain },
        };
        let steps: Vec<_> = shape.steps().collect();
        let ops: Vec<_> = operands(&steps).collect();
        let ftape: Vec<_> = tape_steps(&steps, &ops).collect();

        // (the hand-off list, whether the seeds staged, and the tape's own launch flag)
        // The zero-row table — the same constructor every table takes, over zero bytes:
        // this launch's tape has no embed-row step, so no row is read.
        let no_embed = scratchy_target_spyre::forward_tape::EmbedTable::new(
            scratchy_target_spyre::HostBytes::Owned(Vec::new()),
            scratchy_tensors::DType::F32,
            2048,
        );
        let play_with = |chain_seeds: Option<&'static [usize]>| {
            let inputs = ForwardInputs {
                hidden: 2048,
                embed_table: &no_embed,
                tokens: &[],
                chain_seeds,
                positions: &[],
                stick_major: true,
                paged: None,
            };
            let mut launcher = ForwardLauncher {
                shape: &shape,
                steps: &steps,
                inputs: &inputs,
                staged: None,
                tables: Vec::new(),
                freqs: Vec::new(),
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
