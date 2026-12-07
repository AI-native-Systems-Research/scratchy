// SPDX-License-Identifier: Apache-2.0
//! The card's step queue: the in-flight steps and their drain.

use std::collections::HashMap;

use scratchy_core_common::RequestId;
use scratchy_serving_worker::error::ExecutorResult;

use crate::spyre_forward::*;
use crate::spyre_types::*;
use crate::spyre_worker::*;

/// CONTINUOUS BATCHING (#45) execute_model for the sendnn PAGED session. Consumes
/// the scheduler's batched `SchedulerOutput` like a GPU target's worker:
///   • PREFILL (scheduled_new_reqs + cached chunks with n>1): each request's chunk
///     runs as its OWN multi-row `predict_perrow` over THAT request's scheduler
///     blocks (rows = consecutive prompt positions, causal self-attention).
///   • DECODE (cached reqs with n==1): ALL decode requests are PACKED into the mq
///     query rows of ONE `predict_perrow` (sub-batched at mq when B>mq) — the CB
///     win. Each row attends only its own request's blocks (PROVEN: per-row
///     block_table honored; rows don't cross-contaminate).
impl SpyreWorker {
    /// ⭐ #32 (c4) — THE DRAIN'S ONE POP: collect one in-flight step and own its whole
    /// bookkeeping. The same body runs for every caller — the knock (`drain_ready`), the
    /// in-call drain of a driver with no drain door, and the entry-drain that empties the
    /// queue before the next step builds its launch — so there is one collect path, not one
    /// per driver. The piece lands on its step's answer here, or fails it with the collect's own
    /// error, so a parked resolver can never hang.
    pub(crate) fn drain_one(
        queued: QueuedStep,
        model: &mut Loaded,
        requests: &HashMap<RequestId, ReqState>,
        input_batch: &mut scratchy_serving_engine::input_batch::InputBatch,
        scratch: &mut DrainScratch,
    ) -> ExecutorResult<()> {
        let QueuedStep {
            step: InFlightStep { sub, seat, owed },
            answer,
            first_row,
        } = queued;
        // Only the session the step was submitted on can finish the read — each rung is its
        // own executor and stream, so the piece carries the seat as a value and the bundle
        // resolves it here, never by probing.
        let SendnnSession::SuperDsc(sb) = &mut model.session;
        let sess = sb.step_session(seat);
        // ⛔ THE PIECE IS SETTLED ON EVERY EXIT. The step's resolver parks until its pieces land,
        // so the collect's failure fails the piece here — and a piece dropped unsettled fails its
        // step by its own type (#1030: a request finished by EOS, its overshoot step still in
        // flight, hung the serve loop when a collect returned before answering).
        let DrainScratch { picks, batch_rows } = scratch;
        let picks = match collect_decode_tokens(sess, &sub, picks) {
            Ok(picks) => picks,
            Err(e) => {
                answer.fail(&e);
                return Err(e);
            }
        };
        // ⭐ A FINISHED REQUEST CAN STILL HAVE A STEP IN FLIGHT. A deferred step submits while the one
        // before it is still on the card (depth 2), so a request that finishes by EOS on step `j` has
        // step `j+1` in flight; the next schedule names it in `finished_req_ids`, and
        // `execute_model` drops it before that step is drained. The engine discards the overshoot
        // token of a finished request, so the drain skips its bookkeeping rather than failing the
        // step — and the token still lands at its row: the output maps answer `i` to its
        // `req_ids[i]`, so a dropped row would hand every later row its neighbour's.
        //
        // ⭐ THE KV HISTORY IS NEVER THE DRAIN'S FACT — every submit writes the pool count its step
        // reached (the c4b law: a position fact the host knew when it launched, read by the next
        // step's geometry before any drain, on a stable seating). The drain owns PICKS.
        for (_, id, tok) in owed.picks(&picks) {
            // Every pick the drain owns, one line each: request, the token id. The stream a
            // request's reply is made of, stated as the fact the numerics bar argues over —
            // WHERE a reply diverges between two cells names the step, and the step names the rung.
            tracing::debug!("[spyre-worker] pick {id} = {tok}");
            if requests.contains_key(&id) {
                input_batch.push_generated(id, tok);
            }
        }
        answer.land(
            owed.picks(&picks)
                .map(|(row, _, tok)| (first_row + row, tok)),
        );
        // A decode batch's row list goes back for the next batch to lay into.
        if let Owed::Decode { mut rows } = owed {
            rows.clear();
            batch_rows.push(rows);
        }
        Ok(())
    }
}

/// THE DRAIN'S BUFFERS, kept across steps: the launch's picks as each collect decodes them, and
/// the decode batches' row lists the drains hand back for the next batch to lay into
/// ([`Self::batch_rows`]).
#[derive(Default)]
pub(crate) struct DrainScratch {
    picks: Vec<u32>,
    batch_rows: Vec<Vec<(RequestId, SeatSlot)>>,
}

impl DrainScratch {
    /// A decode batch's row list to lay into, empty: one a drain handed back once the first
    /// batches have drained.
    pub(crate) fn batch_rows(&mut self) -> Vec<(RequestId, SeatSlot)> {
        self.batch_rows.pop().unwrap_or_default()
    }
}

/// ⭐ ONE SUBMITTED STEP IN THE QUEUE, OWED: the step, its piece of the schedule's answer
/// ([`OwedPiece`], landed by the drain that pops it — once, by ownership), and the row of the
/// schedule's output the piece's first row is ([`owe_piece`] laid the piece's rows there, in its
/// own order, so row `i` of the piece is row `first_row + i` of the output).
pub(crate) struct QueuedStep {
    step: InFlightStep,
    answer: scratchy_serving_engine::executor::OwedPiece,
    first_row: usize,
}

impl QueuedStep {
    /// Has the step's card work landed ([`InFlightStep::landed`])?
    pub(crate) fn landed(&self) -> bool {
        self.step.landed()
    }

    /// The step will never be collected — its model is gone: its piece fails its step with `e`.
    pub(crate) fn fail(self, e: impl std::fmt::Display) {
        self.answer.fail(e);
    }
}

/// ⭐ #32 (c4) / §3.3 — ONE SUBMITTED, UNCOLLECTED STEP. Every kind of step a schedule
/// submits rides this queue in submission order: a decode batch, a prompt's final chunk,
/// a wave of tails. The drain pops it and owns the whole collect half — the fence
/// (`collect_decode_tokens`), the bookkeeping `owed` names, and the piece's landing.
pub(crate) struct InFlightStep {
    /// The submitted step: its deferred idx-stick read, its landing, the decode law's inputs.
    pub(crate) sub: crate::spyre_forward::SubmittedDecode,
    /// Which session the step was submitted on — resolved back to the session at the drain
    /// (`SuperDscBundle::step_session`), because only the submitting session can finish
    /// the read.
    pub(crate) seat: crate::card::types::StepSeat,
    /// What the step owes, and the bookkeeping the drain owns for it.
    pub(crate) owed: Owed,
}

impl InFlightStep {
    /// ⭐ HAS THIS STEP'S CARD WORK LANDED — the non-blocking ask the knock's drain
    /// makes before it collects. The park the drain would otherwise take lives in the
    /// read's finish, so the read's own peek handle (which cannot wait, BY TYPE) is
    /// exactly the fact "collecting this step now would not park": `fired` says the
    /// card has retired the step and the D2H is complete. A step that has not landed
    /// stays QUEUED — the knock's pump then feeds the card the Step arrived behind the
    /// knock, and only a card that stays busy past this landing is harvested late.
    pub(crate) fn landed(&self) -> bool {
        self.sub.read.signal().fired()
    }
}

/// ⭐ THE LAUNCH'S OWN TYPED PICKS — the readback decoded once, ONE TOKEN PER
/// SLOT of the launch's seat width. `decode_idx_stick` states that law
/// structurally (it answers exactly one token per row it is given, and the row
/// count is the launch's own [`SeatWidth`]), so a [`SeatSlot`] minted by the
/// same step picks TOTAL: no reader of a pick re-checks the sampler's law, and
/// the prompt-final rule lives here as the one function every prompt-final
/// reader calls. The tokens are the drain's own buffer ([`DrainScratch`]),
/// decoded into in place, so a collect allocates none.
pub(crate) struct LaunchPicks<'p> {
    toks: &'p [u32],
    /// The launch's own non-empty width the stick was decoded at — the
    /// prompt-final row's index is `width − 1`, in bounds by this mint (the
    /// stick answered one token per row of the same width).
    width: SeatWidth,
}

/// A slot of a launch's seat — born only of the launch's own width
/// ([`SeatWidth::slots`], the one mint, defined beside this private field so
/// no other module can construct one), so the pick against it is total and a
/// slot of one launch cannot be spent against another's count by accident.
#[derive(Clone, Copy)]
pub(crate) struct SeatSlot {
    slot: usize,
}

impl SeatWidth {
    /// ⭐ ONE SLOT PER SEAT ROW THE LAUNCH LAID — the only mint of a
    /// [`SeatSlot`], and the submitted step's own ([`SubmittedDecode::slots`]):
    /// every reader of a pick — the owed rows a submit lays, the exit's laid
    /// rows, the drain — consumes the launch's own slots, and none states a
    /// second count.
    ///
    /// (Defined here, in the module that owns `SeatSlot`'s private field, so
    /// the mint and the field are one law: a slot cannot be born anywhere
    /// else.)
    pub(crate) fn slots(self) -> impl Iterator<Item = SeatSlot> {
        (0..self.get()).map(|i| SeatSlot { slot: i })
    }

    /// The first of [`Self::slots`] — TOTAL: the width is non-zero by type. The slot a lone
    /// tail on a packed rung picks in, its rows being the rung's first window.
    pub(crate) fn first(self) -> SeatSlot {
        SeatSlot { slot: 0 }
    }
}

impl<'p> LaunchPicks<'p> {
    /// Mint from the submitted step — the count is the stick's own law
    /// ([`decode_idx_stick`] answers exactly one token per row it is given,
    /// and the collect decoded `sub.rows` rows of it), so the picks ARE the
    /// launch's width in tokens. No second count is passed and no assert
    /// restates the stick's law.
    pub(crate) fn of(sub: &crate::spyre_forward::SubmittedDecode, toks: &'p [u32]) -> Self {
        Self {
            toks,
            width: sub.rows,
        }
    }

    /// The slot's token — TOTAL: the slot was minted by the same step's width
    /// and the readback answered one token per row of it. The two mints are the
    /// whole law; this index cannot be out of bounds unless they disagree.
    pub(crate) fn pick(&self, s: SeatSlot) -> u32 {
        self.toks[s.slot]
    }

    /// ⭐ THE PROMPT-FINAL PICK IS THE LAST BAKED ROW'S — the pad clamp makes
    /// the pad rows' picks the last real row's own, so the consumed pick is
    /// the last row's. ONE rule, TOTAL over the non-empty width: the width is
    /// non-zero by [`SeatWidth`]'s type and the stick answered one token per
    /// row of it, so `width − 1` is a row the picks hold.
    pub(crate) fn prompt_final(&self) -> u32 {
        self.toks[self.width.get() - 1]
    }
}

/// ⭐ WHAT ONE SUBMITTED STEP OWES ITS CALLERS — the drain's bookkeeping, named by the
/// kind of step that submitted. The pieces ride [`InFlightStep`] in submission order.
/// The KV history is NOT the drain's fact for any kind: every submit writes the pool
/// count it reached (the c4b law), so the drain owns only picks. The SLOTS the kinds
/// name are the launch's own ([`SeatWidth::slots`], minted at submit), so the drain,
/// the exit's laid rows and the owed rows all consume one mint.
pub(crate) enum Owed {
    /// A DECODE BATCH: per live row, in submit order, `(request id, launch slot)`
    /// — the drain owns each row's pick.
    Decode { rows: Vec<(RequestId, SeatSlot)> },
    /// A PROMPT-FINAL PICK: one request's first generated token, at `pick` — the launch's
    /// own answer for a chunk on its own rung ([`OwedPick::One`]), its window's slot for a
    /// lone tail on a packed rung ([`OwedPick::Slot`]). The prompt's pool count was set at
    /// submit (the chunk loop's KV-history law); the drain owns only the pick.
    Prompt { id: RequestId, pick: OwedPick },
    /// A WAVE'S TAILS: per tail, its request and its window's pick (a mid-prompt
    /// tail's is computed and never read — `None`). The tail's pool count was set
    /// at submit, with the wave's.
    Wave { rows: Vec<OwedTail> },
}

/// One tail of an owed wave — the drain's per-request bookkeeping for it.
pub(crate) struct OwedTail {
    pub(crate) id: RequestId,
    /// The window whose pick is this tail's — `None` for a mid-prompt tail.
    pub(crate) pick: Option<SeatSlot>,
}

/// Which pick of its piece's launch an owed row's token is.
#[derive(Clone, Copy)]
pub(crate) enum OwedPick {
    /// A launch slot the request's token comes back in — minted by the launch's
    /// own width (a decode batch's row, a wave's window).
    Slot(SeatSlot),
    /// The piece's one token, a prompt's first generated one
    /// ([`LaunchPicks::prompt_final`], the one rule — never restated here).
    One,
}

impl Owed {
    /// ⭐ EVERY ROW THE PIECE LAYS IN THE STEP'S OUTPUT, IN ORDER — one per decode row, one
    /// per wave tail (a mid-prompt tail's too), the prompt's one — each with its request and,
    /// where the row owes a token, which pick of the launch it is. The one statement of the
    /// piece's rows: [`owe_piece`] lays them, and the landing reads them back
    /// ([`Self::owed_rows`]).
    fn laid_rows(&self) -> impl Iterator<Item = (RequestId, Option<OwedPick>)> + '_ {
        let (batch, prompt, wave): (&[(RequestId, SeatSlot)], _, &[OwedTail]) = match self {
            Owed::Decode { rows } => (rows, None, &[]),
            Owed::Prompt { id, pick } => (&[], Some((*id, *pick)), &[]),
            Owed::Wave { rows } => (&[], None, rows),
        };
        batch
            .iter()
            .map(|&(id, slot)| (id, Some(OwedPick::Slot(slot))))
            .chain(prompt.map(|(id, pick)| (id, Some(pick))))
            .chain(wave.iter().map(|t| (t.id, t.pick.map(OwedPick::Slot))))
    }

    /// Every laid row that owes a token: its row within the piece, its request, and which
    /// pick of the launch is its token.
    fn owed_rows(&self) -> impl Iterator<Item = (usize, RequestId, OwedPick)> + '_ {
        self.laid_rows()
            .enumerate()
            .filter_map(|(row, (id, of))| of.map(|of| (row, id, of)))
    }

    /// The piece's owed tokens out of its launch's picks — TOTAL, the same mints
    /// [`LaunchPicks`] rests on: each slot was minted at submit by the piece's own
    /// step, and the drain decoded the picks from that same step.
    fn picks<'s>(
        &'s self,
        picks: &'s LaunchPicks<'_>,
    ) -> impl Iterator<Item = (usize, RequestId, u32)> + 's {
        self.owed_rows().map(move |(row, id, of)| match of {
            OwedPick::Slot(slot) => (row, id, picks.pick(slot)),
            OwedPick::One => (row, id, picks.prompt_final()),
        })
    }
}

/// ⭐ QUEUE ONE OWED PIECE AND LAY ITS ROWS in the step's output — the exit's
/// ONE door for every piece a submit hands back, total over every kind
/// ([`Owed`]): a row per request the piece runs (its `order` entry and a
/// `sampled` slot each), and the piece owed on the step's answer, landing at
/// those rows. The SLOTS are the piece's own — minted at submit by the
/// launch's width ([`SeatWidth::slots`]) — so this door consumes and never
/// mints; the token is not sampled yet, and the step's exit (the deferred
/// output, or the in-call drain through the same pop) reads it once the piece
/// has landed. The piece rides the queue after the laying, whole; the queue's
/// order is call order, so its place among the pieces is the submission order
/// either way. Returns whether the piece owes the step a token.
pub(crate) fn owe_piece(
    steps: &mut std::collections::VecDeque<QueuedStep>,
    answer: &scratchy_serving_engine::executor::OpenStep,
    order: &mut Vec<RequestId>,
    sampled: &mut Vec<Option<u32>>,
    piece: InFlightStep,
) -> bool {
    let first_row = sampled.len();
    // A PROMPT-FINAL PICK's `order` entry is the caller's: the per-request loop names the
    // request before it asks for the step.
    let named = matches!(piece.owed, Owed::Prompt { .. });
    for (id, _) in piece.owed.laid_rows() {
        if !named {
            order.push(id);
        }
        sampled.push(None);
    }
    let owes = piece.owed.owed_rows().next().is_some();
    steps.push_back(QueuedStep {
        step: piece,
        answer: answer.owe(),
        first_row,
    });
    owes
}
