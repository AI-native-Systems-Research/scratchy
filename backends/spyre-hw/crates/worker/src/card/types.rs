// SPDX-License-Identifier: Apache-2.0
//! The card's nouns: the session over the build's cards, its rung ladders and launch types.

/// ⭐ THE WORLD THIS BUILD SERVES — `Build`, the one `tp/N` the build names (one card when it names
/// none): the same type the bake baked every bundle for, so a session and its bundles agree by type.
pub(crate) type World = scratchy_target_spyre::bundle_code::collective::Build;

/// A session over the build's world: one executor per rank of [`World`], each BORROWING its
/// card's runtime for `'static` (and that runtime borrowing its CARD for `'static` — both
/// process-lifetimes, because the loaded model lives for the process and so do the cards it runs
/// on; the loader opens the cards once, leaks them, and hands out `&'static Cards`; see
/// `load_inner`).
pub(crate) type SuperDscSession =
    scratchy_target_spyre_card::sdsc_runner::SuperDscSession<'static, 'static, World>;

/// The world's step stage — every session's step inputs, packed once and sent to every card
/// from the same bytes, pinned on every card ([`scratchy_target_spyre_card::step_stage::StepStage`]),
/// and the host buffers a launch gathers its step in ([`crate::card::forward::LaunchScratch`]),
/// held beside the slots because every submit borrows both and no two steps launch at once.
pub(crate) struct StepStage {
    pub(crate) slots: scratchy_target_spyre_card::step_stage::StepStage<'static, World>,
    pub(crate) scratch: crate::card::forward::LaunchScratch,
}

/// A submitted step's landing over the build's world — rank `r`'s forward latch,
/// one per card the step spans BY TYPE ([`PerRank`] behind a private field).
pub(crate) type StepLanding = scratchy_target_spyre_card::sdsc_runner::StepLanding<World>;

/// The build's card RUNTIMES, one per rank of [`World`] — OWNED here, once, for the process; every
/// session borrows them, and each of them borrows its card from the world's claim, leaked once
/// for the process at the load site.
pub(crate) type Cards = scratchy_target_spyre::bundle_code::collective::PerRank<
    World,
    scratchy_target_spyre_card::runtime::CardRuntime<'static, World>,
>;

/// One rung of the batched-decode ladder: a bundle baked for exactly `seqs` requests, aliasing the
/// one-request decode session's weights and page pool.
pub(crate) struct DecodeRung {
    /// The row count this rung's bundle was BAKED at — every launch on it binds exactly this many
    /// rows, live or padding, and every mask/fold/logits extent below derives from it.
    pub(crate) seqs: ktir_superdsc::sdsc_abstract::RungWidth,
    /// The rung's own session, aliasing the owner's weights and KV pool. Which body of its walk
    /// ladder a step runs is the session's own answer (`SuperDscSession::step_body`), and the step
    /// the host stages is that body's, at the walk its rung records (`RungBody::walk`).
    pub(crate) sess: SuperDscSession,
    /// The meta of the rung's OWN wiring ([`scratchy_target_spyre::manifest::DecodeBatchRung`]) —
    /// the graph its bundle was emitted from, so every tid its launch binds is that graph's.
    pub(crate) meta: crate::spyre_types::BundleMeta,
}

/// WHICH SESSION A DECODE STEP RUNS ON — the one-request OWNER, or one rung of the ladder.
///
/// The loader's `rn <= 1 → continue` means the W=1 rung IS the owner session (`decode`),
/// not a ladder entry, so a single request is a batch of ONE on the owner — selected by the
/// same `decode_rung_for` call every wider batch uses, never by a second branch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RungId {
    /// The m=1 `decode` session every ladder rung aliases — the W=1 rung.
    Owner,
    /// Ladder rung `i` of `decode_rungs`.
    Ladder(usize),
}

/// ⭐ WHICH SESSION A SUBMITTED STEP RAN ON — the identity its owed piece carries to the
/// drain ([`SuperDscBundle::step_session`]). One of the bundle's own ladders named the
/// session at the submit (the decode ladder, the prompt-chunk ladder, the packed ladder), and
/// the drain resolves the value back to the session — the one fact a
/// deferred read cannot hold itself, stated as a value instead of a probe.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StepSeat {
    /// The decode ladder's rung — `Owner` is the W=1 decode session itself.
    Decode(RungId),
    /// The prompt-chunk ladder's rung — a prompt's first chunk, or a lone continuation.
    Chunk(ChunkSeat),
    /// The packed ladder's rung — a wave of continuation tails, or a lone one a packed rung
    /// seats in fewer baked rows ([`ChunkLadder::seat_for`]).
    Prefix(PrefixRung),
}

/// ONE DECODE SEAT: the launch-width facts plus the session they describe and the wiring it
/// launches under, whichever rung was chosen. The fields are exactly `DecodeRung`'s, so the launch
/// reads one shape and never re-derives an owner fact it could get wrong — `seqs` is `1` on the
/// owner.
pub(crate) struct DecodeSeat<'a> {
    pub(crate) seqs: ktir_superdsc::sdsc_abstract::RungWidth,
    pub(crate) sess: &'a mut SuperDscSession,
    /// The world's step stage, lent to the step this seat submits.
    pub(crate) stage: &'a mut StepStage,
    pub(crate) meta: SeatMeta<'a>,
}

/// THE WIRING A DECODE SEAT LAUNCHES UNDER — a ladder rung's own, or the owner's. The owner's
/// meta is the model's decode front (`DecodeBuckets::widest`), held beside the session rather
/// than in it, so the seat names it and the launch resolves it ([`SeatMeta::or_owner`]).
#[derive(Clone, Copy)]
pub(crate) enum SeatMeta<'a> {
    /// The one-request owner: its wiring is the model's decode front.
    Owner,
    /// A ladder rung: the meta of its own wiring.
    Rung(&'a crate::spyre_types::BundleMeta),
}

impl<'a> SeatMeta<'a> {
    /// The meta this seat launches under, given the owner's.
    pub(crate) fn or_owner(
        self,
        owner: &'a crate::spyre_types::BundleMeta,
    ) -> &'a crate::spyre_types::BundleMeta {
        match self {
            SeatMeta::Owner => owner,
            SeatMeta::Rung(m) => m,
        }
    }
}

/// The sendnn session type. ONE variant: the dxp-compiled SuperDSC bundle is the only thing that
/// runs on silicon. The sengraph families (offline_decoder `GroupedSession`, the static-paged and
/// default-mode single-graph sessions) are GONE — they were the pre-SuperDSC bring-up path and the
/// router sent nothing to them.
pub(crate) enum SendnnSession {
    /// SUPERDSC (the typed-Rust SuperDSC OpSpec emitter path). The lowering owns the
    /// 32-core work-division and emits a dxp bundle (a DIRECTORY of per-supernode dxp
    /// blobs + plan), NOT a single sengraph JSON the DeepTools toolchain compiles. The
    /// codegen stamps the bundle's decode-slot `graph_json` with a `SUPERDSC_BUNDLE:<fp>`
    /// sentinel (NOT a real graph); [`is_superdsc_bundle`] detects it and `load_inner`
    /// recovers the compiled device code via `bundle_code::bundle(fp)` — the bytes are
    /// in this binary; nothing is read from a build-time cache.
    /// ONE session drives every forward (single-stream, chunk size 1): the KV is
    /// DEVICE-RESIDENT (written + attended in the dxp run-path), so the host does NOT
    /// thread grown-KV back. `run_step(n_new, start, &acts)` mirrors the incremental
    /// contract: write `n_new` tokens at absolute slots `[start..start+n_new)` and
    /// return the last new position's logits.
    ///
    /// BATCHED PREFILL (prefill-all-but-last): the bundle carries the m=1 `decode` session
    /// AND an optional m=N `prefill` session (a SEPARATE SuperDscSession baked at the
    /// ladder's top width, lm_head skipped). The prompt runs through `prefill` in ONE forward
    /// (populating its resident seg2 KV on-card); the worker then copies that seg2 KV into
    /// `decode`'s seg2 (`read_seg`/`write_seg`, byte-identical layout) and decodes the last
    /// prompt token via `decode` → first-gen logits. `prefill` is `None` when the prefill
    /// bundle didn't bake (its slot fell back to the decode fp) → sequential mq=1 prefill.
    SuperDsc(SuperDscBundle),
}

/// The SUPERDSC session pair: the m=1 `decode` reroll program + an optional m=N `prefill`
/// reroll program (prefill-all-but-last). They are SEPARATE sessions (the prefill's seg0
/// activations / seg3 intermediates are m-larger, so they cannot share all segments); their
/// seg2 KV layout is byte-identical, so the worker hands the prompt's KV from `prefill` to
/// `decode` via a raw seg2 copy after the batched-prefill forward.
pub(crate) struct SuperDscBundle {
    /// The one-request decode session — the OWNER of the resident weights and the KV pool (with
    /// the pool's statics, `paged_step::card_statics`), which every other session aliases.
    pub(crate) decode: SuperDscSession,
    /// ⭐ THE PROMPT-CHUNK LADDER — every rung a prompt chunk can run on, each its session and the
    /// meta of the wiring cell that session was built from ([`ChunkLadder`]), the packed rungs a
    /// wave of continuation tails runs on among them.
    pub(crate) chunks: ChunkLadder,
    /// DECODE BATCH LADDER `(seqs, session)`, ascending — one session per baked request count.
    ///
    /// A decode step runs one token of each RUNNING request. Without this the worker runs one
    /// forward per request and streams the whole weight set once per token per request, which is the
    /// entire cost of a decode step paid again for each. A step picks the SMALLEST rung that holds
    /// the live count and pads the rest.
    ///
    /// Rungs alias the decode session's weights (seg1) and page pool (seg2), so the ladder costs
    /// programs and activations, not another copy of the model — exactly as the prefill ladder does.
    /// EMPTY ⇒ no ladder; every request runs its own forward, as before.
    pub(crate) decode_rungs: Vec<DecodeRung>,
    /// ⭐ THE WORLD'S STEP STAGE — the one place every session's step inputs live, for the step
    /// that sends them. Held here because this bundle is the world's one submitter: every
    /// session's submit borrows it by `&mut`, so no two steps pack at once. It lives as long as
    /// the bundle — the loaded model's, the process's — so its mapping outlives every send out
    /// of it.
    pub(crate) stage: StepStage,
}

/// ⭐ WHAT A CHUNK'S ATTENTION MUST REACH — which family of rungs can run it, decided by the
/// chunk's own first position, the one fact that separates them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ChunkReach {
    /// The prompt's first chunk (`start == 0`): no key precedes it, so a rung whose walk covers
    /// only its own pages runs it.
    First,
    /// A chunk past the first (`start > 0`): the keys before it are resident, so it runs on a
    /// prefix-capable rung, whose walk reaches the whole pool.
    Continuation,
}

impl ChunkReach {
    /// The reach of a chunk whose first position is `start`.
    pub(crate) const fn of_start(start: usize) -> Self {
        if start == 0 {
            Self::First
        } else {
            Self::Continuation
        }
    }
}

/// ⭐ A LIST WITH A FIRST ELEMENT BY TYPE — carried through the loader's parallel build waves, so a
/// chunk family's narrowest rung survives every wave as itself and is never recovered from a `Vec`.
pub(crate) struct NonEmpty<T> {
    pub(crate) first: T,
    pub(crate) rest: Vec<T>,
}

impl<T> NonEmpty<T> {
    /// Each element through `f`, in order.
    pub(crate) fn map<U>(self, mut f: impl FnMut(T) -> U) -> NonEmpty<U> {
        let first = f(self.first);
        NonEmpty {
            first,
            rest: self.rest.into_iter().map(f).collect(),
        }
    }

    /// Each element by reference.
    pub(crate) fn as_ref(&self) -> NonEmpty<&T> {
        NonEmpty {
            first: &self.first,
            rest: self.rest.iter().collect(),
        }
    }

    /// Element for element with `other`, a list minted from the same one.
    pub(crate) fn zip<U>(self, other: NonEmpty<U>) -> NonEmpty<(T, U)> {
        NonEmpty {
            first: (self.first, other.first),
            rest: self.rest.into_iter().zip(other.rest).collect(),
        }
    }

    /// The element count — at least one.
    pub(crate) fn len(&self) -> usize {
        1 + self.rest.len()
    }
}

/// ⭐ ONE PROMPT-CHUNK RUNG — its baked row count, its session, and the meta of the wiring cell the
/// session was built from, held together, so a launch's session and its wiring cannot come from two
/// rungs. Built only by the loader ([`ChunkFamily::of_built`]).
pub(crate) struct ChunkRung {
    pub(crate) width: ktir_superdsc::sdsc_abstract::RungWidth,
    pub(crate) meta: crate::spyre_types::BundleMeta,
    pub(crate) sess: SuperDscSession,
}

/// ⭐ ONE FAMILY OF CHUNK RUNGS, NEVER EMPTY — its widest rung, and the narrower ones ascending.
/// Holding the widest apart is what makes the selection total: every chunk has a rung, so no
/// chunk can be refused for want of one.
pub(crate) struct ChunkFamily {
    narrower: Vec<ChunkRung>,
    widest: ChunkRung,
}

impl ChunkFamily {
    /// The family of the rungs the loader built — at least one, the manifest's family being never
    /// empty by type. The widest is held apart (the last of a width tie, as a sort-and-pop takes),
    /// the rest ascend.
    pub(crate) fn of_built(rungs: NonEmpty<ChunkRung>) -> Self {
        let mut widest = rungs.first;
        let mut narrower = Vec::with_capacity(rungs.rest.len());
        for rung in rungs.rest {
            if rung.width.count() >= widest.width.count() {
                narrower.push(std::mem::replace(&mut widest, rung));
            } else {
                narrower.push(rung);
            }
        }
        narrower.sort_by_key(|r| r.width.count());
        Self { narrower, widest }
    }

    /// ⭐ THE RUNG A CHUNK RUNS ON — the narrowest that holds the `left` rows the prompt still has,
    /// else the widest, which then takes as many rows as it holds and leaves the rest to the next
    /// chunk. The ONE statement of a chunk's width, for both families.
    fn seat_for(&self, left: usize) -> FamilySeat {
        match self.narrower.iter().position(|r| r.width.count() >= left) {
            Some(i) => FamilySeat::Narrower(i),
            None => FamilySeat::Widest,
        }
    }

    fn rung(&mut self, seat: FamilySeat) -> &mut ChunkRung {
        match seat {
            FamilySeat::Narrower(i) => &mut self.narrower[i],
            FamilySeat::Widest => &mut self.widest,
        }
    }

    /// The baked rows of the rung `seat` names.
    fn width_at(&self, seat: FamilySeat) -> usize {
        match seat {
            FamilySeat::Narrower(i) => self.narrower[i].width.count(),
            FamilySeat::Widest => self.widest.width.count(),
        }
    }

    /// The baked widths, ascending.
    pub(crate) fn widths(&self) -> Vec<usize> {
        self.narrower
            .iter()
            .chain(std::iter::once(&self.widest))
            .map(|r| r.width.count())
            .collect()
    }
}

/// ⭐ THE PROMPT-CHUNK LADDER — both families, each never empty: the rungs a prompt's first chunk
/// runs on, and the prefix-capable rungs every later chunk runs on, beside the packed
/// prefix-capable rungs a wave of continuation tails runs on. [`Self::seat_for`] is the ONE place
/// a lone chunk's rung is chosen: by its reach, then its rows.
pub(crate) struct ChunkLadder {
    pub(crate) first: ChunkFamily,
    pub(crate) continuation: ChunkFamily,
    pub(crate) packed: PrefixLadder,
}

/// ⭐ WHERE A LONE CHUNK RUNS — a rung of its reach's family, or a packed rung that seats it as
/// its one tail ([`ChunkLadder::seat_for`], the one choice).
#[derive(Clone, Copy, Debug)]
pub(crate) enum LoneSeat {
    Family(ChunkSeat),
    Packed(PrefixRung),
}

/// ⭐ THE ONE SEAT RULE — how a prefix-capable rung of per-request `width` and `seqs` requests
/// ranks for `live` continuation tails whose widest is `widest` rows: `None` when its window
/// does not hold the widest tail, else by the tails it seats (more first), then its baked rows
/// (fewer first), then its windows (fewer first). A wave's group ([`PrefixLadder::packed_fill`])
/// and a lone chunk's rung ([`ChunkLadder::seat_for`]) both rank by this, so one rule seats a
/// tail whether it arrives alone or with others.
fn seat_rank(
    width: usize,
    seqs: usize,
    widest: usize,
    live: usize,
) -> Option<(usize, std::cmp::Reverse<usize>, std::cmp::Reverse<usize>)> {
    (width >= widest).then_some((
        seqs.min(live),
        std::cmp::Reverse(width * seqs),
        std::cmp::Reverse(seqs),
    ))
}

/// Which rung of a [`ChunkFamily`] — a narrower one by its place, or the widest.
#[derive(Clone, Copy, Debug)]
enum FamilySeat {
    Narrower(usize),
    Widest,
}

/// ⭐ ONE CHOICE OF [`ChunkLadder`] RUNG — its family and its place in it, made once per chunk and
/// carried, so the chunk's launch and the drain that finishes its read name the same session. No
/// public constructor: only [`ChunkLadder::seat_for`] mints one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkSeat {
    reach: ChunkReach,
    seat: FamilySeat,
}

impl ChunkLadder {
    /// The rung a chunk starting at `start` with `left` rows still to run takes: its reach's
    /// family's ([`ChunkFamily::seat_for`]), unless it is a continuation a packed rung seats in
    /// fewer baked rows by the one seat rule ([`seat_rank`]) — a lone tail is a wave of one. A
    /// continuation family's narrowest rung can be far wider than a short tail; a packed rung whose
    /// window holds the tail pads it to fewer rows.
    pub(crate) fn seat_for(&self, start: usize, left: usize) -> LoneSeat {
        let reach = ChunkReach::of_start(start);
        let family = match reach {
            ChunkReach::First => &self.first,
            ChunkReach::Continuation => &self.continuation,
        };
        let seat = family.seat_for(left);
        let solo = ChunkSeat { reach, seat };
        if reach == ChunkReach::Continuation
            && let Some((packed, _)) = self.packed.packed_fill(left, 1)
            && seat_rank(packed.width, packed.seqs, left, 1)
                > seat_rank(family.width_at(seat), 1, left, 1)
        {
            return LoneSeat::Packed(packed);
        }
        LoneSeat::Family(solo)
    }

    /// The rung `seat` names.
    pub(crate) fn rung(&mut self, seat: ChunkSeat) -> &mut ChunkRung {
        match seat.reach {
            ChunkReach::First => self.first.rung(seat.seat),
            ChunkReach::Continuation => self.continuation.rung(seat.seat),
        }
    }
}

/// ⭐ THE PACKED CONTINUATION LADDER — the rungs a WAVE of continuation tails runs on, ascending by
/// (width, seqs), every one packing at least two tails into one launch. A lone chunk rides one
/// only where [`ChunkLadder::seat_for`] seats it there.
///
/// The field is private and [`Self::of_built`] is its only mint, so the entries are exactly the
/// sessions that were BUILT from baked bundles; [`Self::packed_fill`] returns a [`PrefixRung`] naming
/// one of them or nothing, so a wave cannot be handed a pair no bundle was baked at.
pub(crate) struct PrefixLadder(Vec<PrefixRungBuilt>);

/// One BUILT rung of [`PrefixLadder`] — its per-request width, the count of tails its wave batches
/// into one launch, its own meta, and its session. The loader mints these from the bundles the bake
/// shipped; the ladder is their only home.
pub(crate) struct PrefixRungBuilt {
    pub(crate) width: usize,
    pub(crate) seqs: usize,
    /// ⭐ THE RUNG'S OWN WIRING'S META — its OWN pair's cell (its extent pair, its `s`-row seat,
    /// its own consts are the pair's, no representative's). The wave front launches through it
    /// beside the session, so a launch's wiring and its session cannot come from two rungs.
    pub(crate) meta: crate::spyre_types::BundleMeta,
    pub(crate) sess: SuperDscSession,
}

/// ONE CHOICE OF [`PrefixLadder`] RUNG, made once per wave group and carried — its width, its
/// request count and its session all read THIS value, so they cannot come from two choices. No
/// public constructor: only [`PrefixLadder::packed_fill`] mints one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrefixRung {
    index: usize,
    width: usize,
    seqs: usize,
}

impl PrefixRung {
    pub(crate) fn width(self) -> usize {
        self.width
    }

    /// The rung's request count — its wave size.
    pub(crate) fn seqs(self) -> usize {
        self.seqs
    }
}

impl PrefixLadder {
    /// The ladder of the sessions that built, sorted ascending by (width, seqs) (the manifest's
    /// order already, stated again here so a caller cannot hand it an unsorted list that the
    /// selections below would misread).
    pub(crate) fn of_built(mut rungs: Vec<PrefixRungBuilt>) -> PrefixLadder {
        rungs.sort_by_key(|r| (r.width, r.seqs));
        PrefixLadder(rungs)
    }

    /// The baked (width, seqs) pairs, ascending.
    pub(crate) fn pairs(&self) -> Vec<(usize, usize)> {
        self.0.iter().map(|r| (r.width, r.seqs)).collect()
    }

    /// ⭐ THE RUNG AND GROUP SIZE A WAVE'S NEXT GROUP RUNS ON — the packed rung the one seat rule
    /// ([`seat_rank`]) ranks first: the one that seats the MOST tails of the `live` the wave still
    /// holds (capped at the rung's own `seqs`), at `width` at least the widest tail's rows (every
    /// window pads its own tail to its rung's width), product ties toward the smaller rung, then
    /// the smaller count — the fewest padded windows — so when ONE rung holds the whole wave this
    /// is that rung exactly (the smallest product holding both halves). A wave larger than every
    /// rung FILLS RUNGS: the caller launches group after group, widest tails first, and no tail
    /// waits on the whole wave fitting one rung. `None` when no packed window holds the widest
    /// tail; the caller then runs the tails as lone chunks (a selection, never a refusal).
    pub(crate) fn packed_fill(
        &self,
        max_tail_width: usize,
        live: usize,
    ) -> Option<(PrefixRung, usize)> {
        let (_, index, rung) = self
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                seat_rank(r.width, r.seqs, max_tail_width, live).map(|rank| (rank, i, r))
            })
            .max_by_key(|(rank, ..)| *rank)?;
        Some((
            PrefixRung {
                index,
                width: rung.width,
                seqs: rung.seqs,
            },
            rung.seqs.min(live),
        ))
    }

    /// ⭐ THE WAVE FRONT'S ONE DOOR — the rung's own meta and its own session, borrowed
    /// together, so a packed launch's wiring and the session that runs it cannot come from
    /// two rungs.
    pub(crate) fn packed_parts(
        &mut self,
        rung: PrefixRung,
    ) -> (&crate::spyre_types::BundleMeta, &mut SuperDscSession) {
        let cell = &mut self.0[rung.index];
        (&cell.meta, &mut cell.sess)
    }
}

impl SuperDscBundle {
    /// ⭐ THE SESSION A SUBMITTED STEP RAN ON — the seat its owed piece carries, resolved back
    /// to the session at the drain. Only the submitting session can finish a step's read (each
    /// rung is its own executor and stream), so the piece states which one it was as a VALUE,
    /// decided at the submit and carried — never recovered by probing the sessions.
    pub(crate) fn step_session(&mut self, seat: StepSeat) -> &mut SuperDscSession {
        match seat {
            StepSeat::Decode(r) => self.decode_seat(r).sess,
            StepSeat::Chunk(c) => &mut self.chunks.rung(c).sess,
            StepSeat::Prefix(r) => self.chunks.packed.packed_parts(r).1,
        }
    }

    /// THE RUNG A DECODE STEP RUNS ON — [`RungId::Owner`] when one request is live (the W=1
    /// rung IS the owner session, by the loader's `rn <= 1 → continue`), else the index of the
    /// SMALLEST ladder rung that holds `live` requests. `None` when `live` exceeds the widest
    /// rung — the caller then refuses: there is no one-forward-per-request decode arm any more.
    ///
    /// The live count is the only input: live request `i` runs in slot `i`, whatever its pages.
    pub(crate) fn decode_rung_for(
        &self,
        live: ktir_superdsc::sdsc_abstract::LiveRows,
    ) -> Option<RungId> {
        if live.get() <= 1 {
            // The owner ALWAYS exists — it is the session every rung aliases — so the W=1
            // seat is never absent and a single request never falls to a second path.
            return Some(RungId::Owner);
        }
        self.decode_rungs
            .iter()
            .position(|r| r.seqs.count() >= live.get())
            .map(RungId::Ladder)
    }

    /// THE SEAT A DECODE STEP LAUNCHES THROUGH — the owner's facts and session for
    /// [`RungId::Owner`], the rung's own for a ladder entry. ONE accessor, so a launch
    /// cannot read one rung's width off another rung's session.
    pub(crate) fn decode_seat(&mut self, id: RungId) -> DecodeSeat<'_> {
        match id {
            RungId::Owner => DecodeSeat {
                // The owner is the m=1 bake; 1 is a baked width by `RungWidth`'s own law.
                seqs: ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(1)
                    .expect("1 is a baked width"),
                sess: &mut self.decode,
                stage: &mut self.stage,
                meta: SeatMeta::Owner,
            },
            RungId::Ladder(i) => {
                let r = &mut self.decode_rungs[i];
                DecodeSeat {
                    seqs: r.seqs,
                    sess: &mut r.sess,
                    stage: &mut self.stage,
                    meta: SeatMeta::Rung(&r.meta),
                }
            }
        }
    }
}

#[cfg(test)]
mod seat_rank_tests {
    use super::seat_rank;

    /// A lone 50-row tail: the packed `(64, 2)` rung bakes 128 rows, the solo 256 rung 256, so the
    /// one rule seats it packed.
    #[test]
    fn a_short_lone_tail_takes_the_packed_rung_of_fewer_rows() {
        assert!(seat_rank(64, 2, 50, 1) > seat_rank(256, 1, 50, 1));
    }

    /// A lone 107-row tail: the smallest packed window that holds it is `(128, 2)`, 256 rows, the
    /// solo 256 rung's own count; the tie breaks toward the fewer windows, the solo rung.
    #[test]
    fn a_tie_in_rows_keeps_the_fewer_windows() {
        assert!(seat_rank(256, 1, 107, 1) > seat_rank(128, 2, 107, 1));
    }

    /// A window narrower than the widest tail seats nothing.
    #[test]
    fn a_window_narrower_than_the_tail_ranks_none() {
        assert_eq!(seat_rank(64, 2, 65, 1), None);
    }

    /// A wave ranks by the tails a rung seats before its rows: two tails take `(64, 2)` over the
    /// solo 64 rung's one.
    #[test]
    fn a_wave_seats_the_most_tails_first() {
        assert!(seat_rank(64, 2, 50, 2) > seat_rank(64, 1, 50, 2));
    }
}
