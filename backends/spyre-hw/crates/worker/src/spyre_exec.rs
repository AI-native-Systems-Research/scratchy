// SPDX-License-Identifier: Apache-2.0
//! THE `Worker` TRAIT — the engine's view of a Spyre device.
//!
//! Scheduling, batching, cache sizing and the step loop. Target-neutral in SHAPE (a GPU target's
//! equivalent is its worker's own `impl Worker`, which is larger) and model-neutral in CONTENT:
//! every model-specific decision was resolved at bake and reaches here as generated data.

use scratchy_core_common::RequestId;
use scratchy_serving_engine::executor::ModelRunnerOutput;
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;

use crate::spyre_forward::*;
use crate::spyre_types::*;
use crate::spyre_worker::*;
use scratchy_serving_worker::error::ExecutorResult;
use scratchy_serving_worker::worker::{SequenceState, Worker};

/// One scheduled token is a DECODE step when the row it runs is the prompt's FINAL
/// row or beyond (`num_computed + 1 >= prompt_len`) — that row's logits sample the
/// request's next token, which is the decode contract, and its seed is
/// `token_at(num_computed)`: the prompt's final token for a fresh row, the previous
/// pick for a continuing one. A 1-token slice of an UNFINISHED prompt (any earlier
/// row) is a prefill continuation and must take the per-request path:
/// `run_request_step` runs it through the token-addressed m=1 forward, which writes
/// its K/V at its own token position and samples nothing. Sent to batched decode
/// instead, it would `push_generated` a token the prompt never contained and
/// `record_kv` it at the SHARED batch slot — a bogus sample, plus a hole between the
/// request's history and its token positions that the batched chunk loop (whose
/// write slot IS its token position) can no longer write correctly.
// The `test` arm makes the fn exist under `spyre-emu`, which compiles this
// module via the `spyre` feature but has no `spyre-hw`; CI runs the contract
// test in that shape (the spyre-triton job).
#[cfg(any(test, feature = "spyre-hw"))]
pub(crate) fn solo_step_is_decode(
    num_scheduled: usize,
    num_computed: usize,
    prompt_len: usize,
) -> bool {
    num_scheduled == 1 && num_computed + 1 >= prompt_len
}

/// ⭐ THE DECODE BATCH'S HOST LISTS, KEPT ACROSS STEPS — the live rows in slot order, their pages,
/// seeds, draws and sequences, and the set of requests the batch took. Each is refilled from empty
/// every step (a row's pages into the row's own buffer), its borrowing lists lent at the step's
/// borrows ([`relend`](scratchy_target_spyre::host_buf::relend)), so a decode step allocates
/// none of them once a batch as wide has run.
#[cfg(feature = "spyre-hw")]
#[derive(Default)]
pub(crate) struct DecodeScratch {
    ids: Vec<(RequestId, usize)>,
    blocks: Vec<scratchy_core_common::Bounded<scratchy_target_spyre::paged_step::PoolPage>>,
    toks: Vec<usize>,
    draws: Vec<Option<&'static SampledDraw>>,
    seqs: Vec<scratchy_target_spyre::paged_step::BatchSeq<'static>>,
    batched: std::collections::HashSet<RequestId>,
}

/// THE STEP EXIT'S BUFFERS, kept across steps: the schedule's request order and each request's
/// sampled token as the step lays them, and the output the engine handed back
/// ([`Worker::recycle_output`]) — refilled in place by whichever exit the step takes
/// ([`ModelRunnerOutput::refill_ordered`], [`ModelRunnerOutput::rearm_landed`]).
#[derive(Default)]
pub(crate) struct ExitScratch {
    order: Vec<RequestId>,
    sampled: Vec<Option<u32>>,
    spent: Option<ModelRunnerOutput>,
}

impl ExitScratch {
    /// The step's output, refilled from the handed-back one (empty — no buffers — before the first
    /// is handed back), and the order and sampled lists returned for the next step.
    fn exit(
        &mut self,
        order: Vec<RequestId>,
        sampled: Vec<Option<u32>>,
        fill: impl FnOnce(&mut ModelRunnerOutput, &[RequestId], &[Option<u32>]),
    ) -> ModelRunnerOutput {
        let mut out = self.spent.take().unwrap_or_else(ModelRunnerOutput::empty);
        fill(&mut out, &order, &sampled);
        self.order = order;
        self.sampled = sampled;
        out
    }
}

impl Worker for SpyreWorker {
    fn recycle_output(&mut self, spent: ModelRunnerOutput) {
        self.exit.spent = Some(spent);
    }

    /// The Spyre worker applies no grammar.
    fn set_grammar_vocab(
        &mut self,
        _vocab: Option<&scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    ) {
    }

    /// THE CONTEXT THE POOL CAN ADDRESS, so the ENGINE rejects an over-long prompt at admission
    /// instead of the worker killing the whole batch mid-forward — what the run serves
    /// ([`Loaded::served_context`]): the declared context, which the baked pool holds by the load's
    /// own check. The emulator sizes no pool and serves the declared context, or the model's.
    fn kv_max_addressable_tokens(&self) -> Option<usize> {
        self.model.as_ref().map(|m| m.served_context)
    }

    /// 🛑 THE DECODE READS ONE BLOCK TABLE, SO HYBRID SWA KV MUST STAY OFF — the trait's own
    /// contract (`worker.rs`: "a worker whose decode reads a single block table ... must run on
    /// the uniform single-pool layout").
    ///
    /// ⛔⭐⭐ THE GEMMA-4-12B fp8 GARBAGE-OUTPUT DEFECT, FOUND (2026-10-05). `SpyreWorker`
    /// inherited the trait default `true`, so the engine handed gemma-4 the HYBRID scheduler
    /// config (card log: "Hybrid SWA KV enabled: 84 shared blocks, 6 groups (5 sliding)") while
    /// this backend bakes exactly ONE KV group — `spyre_exec.rs`'s own install path reads only
    /// group 0's table (`.and_then(|groups| groups.first())`) and its comment admits "A hybrid
    /// model would need a group per attention class, which this backend does not bake".
    ///
    /// The corruption is structural, not subtle:
    /// * Page-size unification (`compute_hybrid_kv_layout`) scales the FULL group's block size
    ///   4× (1024 tokens/block for gemma-4-12b: sliding 8×256 vs global 1×512) while the spyre
    ///   pool's page is `PagedKvPool::POOL_PAGE_SLOTS` = 256 slots and the worker maps each block id
    ///   to ONE page — so from token 256 on, a request's full-attention KV lands on pages its
    ///   truncated table never names, and it attends another request's (or stale) keys: fluent
    ///   multilingual gibberish at full speed, exactly the observed 8.3 tok/s symptom.
    /// * The 5 SLIDING groups' tables are DISCARDED outright — the sliding-window layers
    ///   attend through the full group's block ids, which the allocator freed out-of-window
    ///   (null-padded) blocks for.
    /// * Every non-hybrid model (granite) is unaffected — the same binary serves it coherently.
    /// * The emulator is unaffected — the paged install is `spyre-hw`-gated, so emu runs never
    ///   read a scheduler block table at all.
    ///
    /// Returning `false` keeps the scheduler on the UNIFORM single-group pool, where one block
    /// table per request, 256 slots per block, IS the layout this backend bakes. The cost is the
    /// documented uniform-pool tradeoff (sliding layers keep full-context KV rather than
    /// window-evicting) — memory, not correctness, and the pool's byte-budget sizing already
    /// accounts for it.
    fn supports_hybrid_swa_kv(&self) -> bool {
        false
    }

    /// KV only: the Spyre lowering has no kernel for a recurrent mixer (`GatedDeltaNet` and
    /// `Mamba2` have no SuperDSC kernel), so no model this worker serves keeps a recurrent state.
    fn sequence_state(&self) -> SequenceState {
        SequenceState::Kv
    }

    fn init_device(&mut self) -> ExecutorResult<()> {
        Ok(())
    }

    fn load_model(&mut self) -> ExecutorResult<()> {
        let loaded = self.load_inner()?;
        // CB CRUX PROBE (#45): env-gated standalone on-card de-risk. Runs the
        // per-row-block_table experiment against the prepared static-paged session,
        // prints YES/NO, and exits (it does NOT touch the production serving path).

        self.model = Some(loaded);
        Ok(())
    }

    fn initialize_cache(
        &mut self,
        num_gpu_blocks: usize,
        _num_cpu_blocks: usize,
    ) -> ExecutorResult<()> {
        let _ = num_gpu_blocks;
        Ok(())
    }

    /// THE KV POOL'S BYTES — the pool the bake placed, its pages at its page ([`Loaded::pool`]): the FINAL KV budget, which the engine divides by [`Self::kv_block_bytes`] into the pool's page count.
    fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| werr("model not loaded"))?;
        Ok(model.pool.bytes() as usize)
    }

    /// ONE SCHEDULER BLOCK'S BYTES — the baked pool's page ([`Loaded::pool`]).
    ///
    /// ⭐ A BLOCK IS A PAGE BY CONSTRUCTION, not by a check here. The scheduler's
    /// `slot = block · block_size + offset` and the worker's page map address the same cells
    /// because the block size the engine runs with IS this factory's own declaration —
    /// [`required_block_size`](scratchy_serving_engine::worker_factory::WorkerFactory::required_block_size)
    /// states `SchedulerBlockTokens::REFERENCE` (the page every pool was baked at), and
    /// `effective_block_size` threads that declaration past any configured value — so the
    /// typed [`KvBlockTokens`] arriving here is the page count the bake already sized by. The
    /// runtime assert that re-proved it is gone: the fact is stated once, at the declaration.
    fn kv_block_bytes(&self, _block: scratchy_core_common::KvBlockTokens) -> Option<usize> {
        self.model
            .as_ref()
            .map(|m| m.pool.page().get().get() as usize)
    }

    /// ⭐ THE POOL'S PAGE COUNT, so every block id the scheduler hands out is a page this pool has —
    /// every page but the null page a padded row writes (`paged_step::PoolPage::NULL`). The pool is the
    /// bake's: every bundle places it, at the decode wiring's `PagedStep::pages` (the classes share
    /// one pool, refused at the mint, so the first step's count is every class's).
    fn kv_cache_num_blocks_override(&self) -> Option<usize> {
        self.model
            .as_ref()
            .map(|m| m.decode.narrowest())
            .and_then(|b| {
                #[cfg(feature = "spyre-hw")]
                {
                    b.wiring.paged.first().map(|p| &p.step)
                }
                #[cfg(not(feature = "spyre-hw"))]
                {
                    b.paged.first()
                }
            })
            .map(|p| p.host_blocks() as usize)
    }

    /// THE WIDEST CONCURRENCY ONE DECODE LAUNCH CAN EXPRESS — the widest baked decode rung. A CAP, not a
    /// refusal: a capped run stays on the batched path, where without the cap the
    /// scheduler admits past the ladder and the step refuses.
    fn max_num_seqs_override(&self) -> Option<usize> {
        #[cfg(feature = "spyre-hw")]
        {
            self.model.as_ref().map(|m| match &m.session {
                SendnnSession::SuperDsc(sb) => sb
                    .decode_rungs
                    .iter()
                    .map(|r| r.seqs.count())
                    .max()
                    .unwrap_or(1),
            })
        }
        #[cfg(not(feature = "spyre-hw"))]
        None
    }

    /// Every row writes its key at its own token position, on every tier.
    fn kv_addressing(&self) -> scratchy_core_common::KvAddressing {
        scratchy_core_common::KvAddressing::ByToken
    }

    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
    ) -> ExecutorResult<ModelRunnerOutput> {
        // ⭐ #32 (c4b) — THE ENTRY-DRAIN IS GONE, AND THE SEED LAW IS WHY. It existed because a
        // decode step's launch read `input_batch.token_at` — step j's pick — to seed step j+1's
        // embed head, so the queue had to be empty before every launch. The device writes the
        // seeds itself (each step's ChainStage decomposes its pick into the persistent sticks),
        // so a step on an UNCHANGED seating binds nothing and needs nothing drained: it submits
        // while the previous step is still in flight — depth 2. A CHURNED seating (below, at the
        // rung) still drains in-call, through the same pop the knock takes, because a re-seated
        // row's seed is the previous step's pick and only the drain holds it. Deferred steps that
        // neither churn nor block are drained by their own resolver's knock.
        //
        // ⛔ AND A DRAIN CAN OUTLIVE ITS REQUEST. A request that finishes by EOS on one step has the
        // next step already in flight; the schedule after names it in `finished_req_ids`, so the
        // cleanup below drops it before that step is drained. The drain skips a gone request's
        // bookkeeping (`drain_one`), and lands or fails every step's piece whatever the collect
        // did.
        // ⭐ THE ENTRY ROW: what this schedule found — steps still uncollected when it
        // arrived. The pre-schedule's worker-side proof: a Step landing on an
        // uncollected one is a pipeline; entry 0 at every decode step is the starved
        // one, where the knock — not a pre-scheduled Step — retires each step.
        #[cfg(feature = "spyre-hw")]
        scratchy_serving_worker::step_segs::record_exec_entry(self.in_flight.len());
        let Self {
            model,
            requests,
            input_batch,
            ..
        } = self;
        let model = model.as_mut().ok_or_else(|| werr("model not loaded"))?;
        // ⛔⛔⛔ FINISHED FIRST, AND THE ORDER IS A CAPACITY INVARIANT, NOT TIDINESS.
        //
        // This ran at the END of the step. A step that FINISHES one request and ADMITS another then needed
        // both KV rows at once, because dropping the request IS the release of its row — so a run at
        // `--max-num-seqs N` could hold N+1 rows for the length of one step. That was invisible while the
        // pool was cut for the widest baked rung (32 rows for any N); the moment the reserve was charged
        // against the admitted width (`9d65317a`, 4 rows at `--max-num-seqs 4`) it refused 5 of 6 requests
        // on the ragged gate:
        //     superdsc paged: every one of the 4 KV row(s) is held by a live request
        // ⇒ A capacity change did not cause this; it EXPOSED an off-by-one the oversized pool had been
        // paying for. And the probe that caught it is the one with MORE REQUESTS THAN ROWS — the clean
        // 4-probe (4 requests, 4 rows, never 5 live) passes either way.
        //
        // ⭐ THE COMMON BACKEND ALREADY HAD THE ORDER RIGHT: `gpu_worker.rs` is literally
        // "── 1. Lifecycle: drop finished requests" then "── 2. Lifecycle: add newly scheduled requests".
        // Third time this session that the GPU path had the answer written down.
        //
        // `finished_req_ids` are requests that finished in the PREVIOUS step, which is why cleaning them up
        // before this step's admissions is correct and not a race.
        for &fid in &scheduler_output.finished_req_ids {
            // Dropping the request IS the release of its KV ROW: `rows_held` reads the live requests, so
            // nothing has to be handed back here and no path can forget to. Its PAGES are the scheduler's
            // to free — it refcounts them, which is what keeps a cached prefix alive after the request
            // that wrote it is gone.
            requests.remove(&fid);
            input_batch.remove_request(fid);
        }

        let mut order = std::mem::take(&mut self.exit.order);
        order.clear();
        let mut sampled = std::mem::take(&mut self.exit.sampled);
        sampled.clear();
        // ⭐ §3.3 — THE STEP'S ANSWER: every piece this schedule submits (a prompt's final
        // pick, a wave's tails, a decode batch — mixed steps alike) is owed on it, and its
        // drain lands the piece's tokens at the rows `owe_piece` laid; the step's exit — the
        // deferred output, or the in-call drain through the same pop — reads it. `owes`: some
        // piece owes the step a token.
        #[cfg(feature = "spyre-hw")]
        let answer = self.answers.open();
        #[cfg(feature = "spyre-hw")]
        let mut owes = false;

        // New requests = (chunked) prefill: register the prompt + empty KV cache.
        //
        // ⭐ THE WAVE GATHERS BEFORE ANY REQUEST RUNS. A multi-token chunk — a cache-hit tail
        // (`start > 0`), or a fresh prompt's whole step — is a candidate for the PREFILL WAVE
        // below: the packed rung is chosen for the wave AS A WHOLE (the widest tail and the
        // live count together), so no candidate can be committed to the solo path before
        // that selection. A wave no packed rung holds — a tail wider than every window, a
        // count past every capacity, or fewer than two of them — runs the solo chunk loop,
        // exactly as before: a selection, never a refusal.
        #[cfg(feature = "spyre-hw")]
        let mut wave: Vec<PackedTail> = Vec::new();
        // ⭐ A NEW REQUEST'S PROMPT-FINAL ROW JOINS THE DECODE BATCH. A request whose
        // prompt is entirely cached is admitted with one token to run (the scheduler's
        // one-token backup) — that row is the prompt's final row, it samples, and
        // `solo_step_is_decode` is its law. Running it as a solo 1-row prefill would
        // pay the whole weight stream for one row; joining the batch rides the one
        // decode launch every step already pays. The row leaves the per-request path
        // here (`continue`) exactly as the wave's tails leave it, and lands in
        // `decode_ids` below, appended after the cached decoders — every store the
        // batch reads (draw, prompt ids, block table) was filled by the registration
        // above.
        #[cfg(feature = "spyre-hw")]
        let mut decode_join: Vec<(RequestId, usize)> = Vec::new();
        for nr in &scheduler_output.scheduled_new_reqs {
            let n = scheduler_output
                .num_scheduled_tokens
                .get(&nr.req_id)
                .copied()
                .unwrap_or(0);
            let start = nr.num_computed_tokens as usize;
            requests.insert(
                nr.req_id,
                ReqState {
                    // ⭐ THE DRAW, DECIDED ONCE AT ADMISSION and staged per step by every seat the
                    // request's rows run through — the prompt-final chunk's, the solo decode loop's,
                    // the batch's, the wave's. Cached steps never see sampling params again, so this
                    // is the one door. A request this path cannot serve honestly (a knob with no
                    // card leg) is refused here, naming the knob — on both tiers, which mint the
                    // same draw.
                    draw: SampledDraw::of(nr.req_id, nr.sampling_params.as_ref()).map_err(werr)?,
                },
            );
            // ⭐ THE HOST'S TABLE GOES INTO `InputBatch`, the engine's own per-request store — including,
            // on a prefix-cache hit, the blocks that already hold this request's first `start` tokens.
            // ⛔ ONE KV CACHE GROUP: `block_ids` is per group, and the scheduler's tracker gives a
            // non-hybrid model one (`SimpleBlockTracker::allocate_slots`), so group 0 is the list. A
            // hybrid model gets a table per attention class (`allocate_slots_hybrid`), which this
            // backend does not bake.
            // ⭐ AND THE TOKENS THEMSELVES, in the same store as the block table. `ReqState` used to hold
            // `tokens` + `prompt_len`; the length is now derived from this one value. Both are
            // sized here by the request's `token_bound` (`InputBatch::admit`).
            input_batch.admit(nr);
            #[cfg(feature = "spyre-hw")]
            if n > 1 {
                let draw = requests.get(&nr.req_id).expect("just inserted").draw;
                let prompt_len = input_batch.prompt_len(nr.req_id);
                let toks: Vec<usize> = (start..start + n)
                    .map(|p| {
                        input_batch
                            .token_at(nr.req_id, p)
                            .map(|t| t as usize)
                            .ok_or_else(|| {
                                werr(format!(
                                    "prefill wave: req {} has no token at {p}",
                                    nr.req_id
                                ))
                            })
                    })
                    .collect::<ExecutorResult<_>>()?;
                let blocks = input_batch
                    .block_table(nr.req_id)
                    .map(|t| scratchy_target_spyre::paged_step::request_pages(t).collect())
                    .unwrap_or_default();
                wave.push(PackedTail {
                    id: nr.req_id,
                    start,
                    toks,
                    blocks,
                    draw,
                    finishes: start + n >= prompt_len,
                });
                continue;
            }
            #[cfg(feature = "spyre-hw")]
            if n == 1 && solo_step_is_decode(n, start, input_batch.prompt_len(nr.req_id)) {
                decode_join.push((nr.req_id, start));
                continue;
            }
            let req = requests.get_mut(&nr.req_id).expect("just inserted");
            let s = run_request_step(model, req, nr.req_id, input_batch, start, n)?;
            order.push(nr.req_id);
            match s {
                StepPick::None => sampled.push(None),
                #[cfg(not(feature = "spyre-hw"))]
                StepPick::Token(tok) => sampled.push(Some(tok)),
                #[cfg(feature = "spyre-hw")]
                StepPick::Owed(piece) => {
                    owes |= crate::card::exec::owe_piece(
                        &mut self.in_flight,
                        &answer,
                        &mut order,
                        &mut sampled,
                        *piece,
                    )
                }
            }
        }

        // Cached requests = decode (n=1) or a prefill-continuation chunk.
        let cr = &scheduler_output.scheduled_cached_reqs;
        // ⭐ INSTALL THE STEP'S BLOCK GRANT FOR EVERY CACHED REQUEST, BEFORE ANY OF THEM FORWARD, and
        // in the scheduler's own indexing — `new_block_ids[i]` belongs to `req_ids[i]`, and a resumed
        // request's list REPLACES its old one rather than extending it.
        //
        // Once per request per step, ahead of the batched/per-request split, because the grant is a fact
        // about the STEP and not about which path a request takes through it. The batched path then only
        // has to check that the grant reaches the shared write slot — it can no longer draw a page to
        // make that true, which is what let the worker's idea of a request's pages diverge from the
        // scheduler's.
        for (i, &id) in cr.req_ids.iter().enumerate() {
            let ids: &[usize] = cr
                .new_block_ids
                .get(i)
                .and_then(|g| g.as_ref())
                .and_then(|groups| groups.first())
                .map_or(&[], |g| g.as_slice());
            let resumed = cr.resumed_req_ids.contains(&id);
            // ⭐ INTO THE ONE STORE, REPLACING. `InputBatch::update_blocks` is the backend-neutral
            // per-request block table the GPU target already uses, and its own doc carries the rule: the
            // scheduler ships the FULL table every step, so this REPLACES rather than appends. That is
            // also exactly what a RESUMED request needs — its old blocks were freed and re-allocated.
            if !ids.is_empty() {
                input_batch.update_blocks(id, ids);
            }
            let computed = cr.num_computed_tokens.get(i).copied().unwrap_or(0) as usize;
            if !requests.contains_key(&id) {
                continue;
            }
            // A RESUME IS A RESET: the blocks this request held were freed and re-allocated, and the
            // store's token count is what the scheduler says it now holds. Its pages are read out of
            // `InputBatch` at each forward, so nothing else here remembers the old ones.
            if resumed {
                input_batch.set_tokens_in_pool(id, computed);
            }
        }
        // ⭐ THE WAVE'S OTHER HALF — the CACHED continuation chunks (`n > 1` past a computed
        // prefix), gathered AFTER the grant install above so each rides the blocks this
        // step's grant named. They leave the per-request loop below (`waved`), exactly as
        // the decode batch's requests leave it (`batched`).
        #[cfg(feature = "spyre-hw")]
        let mut waved: std::collections::HashSet<RequestId> = std::collections::HashSet::new();
        #[cfg(feature = "spyre-hw")]
        for (i, &id) in cr.req_ids.iter().enumerate() {
            let n = scheduler_output
                .num_scheduled_tokens
                .get(&id)
                .copied()
                .unwrap_or(0);
            let start = cr.num_computed_tokens.get(i).copied().unwrap_or(0) as usize;
            if n <= 1 || !requests.contains_key(&id) {
                continue;
            }
            let prompt_len = input_batch.prompt_len(id);
            let toks: Vec<usize> = (start..start + n)
                .map(|p| {
                    input_batch
                        .token_at(id, p)
                        .map(|t| t as usize)
                        .ok_or_else(|| werr(format!("prefill wave: req {id} has no token at {p}")))
                })
                .collect::<ExecutorResult<_>>()?;
            let blocks = input_batch
                .block_table(id)
                .map(|t| scratchy_target_spyre::paged_step::request_pages(t).collect())
                .unwrap_or_default();
            let draw = requests.get(&id).expect("checked contains_key").draw;
            wave.push(PackedTail {
                id,
                start,
                toks,
                blocks,
                draw,
                finishes: start + n >= prompt_len,
            });
            waved.insert(id);
        }
        // ⭐ THE PREFILL WAVE — every gathered tail in as few launches as the packed table
        // holds (`packed_fill`: the rung seating the most tails at the widest tail's width,
        // the whole wave when one rung holds it). One weight stream per launch, one readback
        // of `s` picks — request `r`'s own answer from window `r`. The wave runs WIDEST TAILS
        // FIRST so each group's rung is chosen by the widest tail it carries and the narrow
        // leftovers pack on narrower rungs at higher counts. A lone tail, and every tail wider
        // than every window, runs the chunk loop, whose one choice (`ChunkLadder::seat_for`)
        // ranks the solo and the packed rungs by the same rule.
        #[cfg(feature = "spyre-hw")]
        {
            wave.sort_by_key(|t| std::cmp::Reverse(t.toks.len()));
            let mut rest: &[PackedTail] = &wave;
            while rest.len() >= 2 {
                let widest = rest[0].toks.len();
                let SendnnSession::SuperDsc(sb) = &mut model.session;
                let Some((rung, seats)) = sb.chunks.packed.packed_fill(widest, rest.len()) else {
                    break;
                };
                let sh = Shared {
                    embed_table: &model.embed_table,
                    hidden: model.hidden,
                    vocab: model.vocab,
                };
                let SendnnSession::SuperDsc(sb) = &mut model.session;
                let (group, tail) = rest.split_at(seats);
                let piece = superdsc_forward_packed(
                    &sh,
                    &mut sb.chunks.packed,
                    &mut sb.stage,
                    rung,
                    group,
                )?;
                // ⭐ THE KV HISTORY AT SUBMIT (c4b) — one rule for every kind of step: each
                // tail's forward reaches `start + toks.len()` positions, written here for
                // the whole group whether the wave picks or only forwards (a readless wave
                // has no piece, so its count could never be the drain's to write).
                for t in group {
                    input_batch.set_tokens_in_pool(t.id, t.start + t.toks.len());
                }
                if let Some(piece) = piece {
                    // ⭐ THE WAVE'S PICKS ARE OWED: the piece rides the queue and each
                    // finishing tail's row takes its window's pick when the piece lands.
                    // The door lays the rows from the piece's OWN slots — minted at
                    // submit by the launch's width, tail `r` riding window `r` — so
                    // the exit never mints a second count; a mid-prompt tail owes
                    // nothing, its answer stays `None`.
                    owes |= crate::card::exec::owe_piece(
                        &mut self.in_flight,
                        &answer,
                        &mut order,
                        &mut sampled,
                        piece,
                    );
                } else {
                    for t in group {
                        order.push(t.id);
                        sampled.push(None);
                    }
                }
                rest = tail;
            }
            // Fewer than two left, or a tail wider than every window: every remaining tail
            // runs the chunk loop — a selection, never a refusal.
            for t in rest {
                let req = requests
                    .get_mut(&t.id)
                    .ok_or_else(|| werr(format!("unknown wave req {}", t.id)))?;
                let s = run_request_step(model, req, t.id, input_batch, t.start, t.toks.len())?;
                order.push(t.id);
                match s {
                    StepPick::None => sampled.push(None),
                    #[cfg(not(feature = "spyre-hw"))]
                    StepPick::Token(tok) => sampled.push(Some(tok)),
                    #[cfg(feature = "spyre-hw")]
                    StepPick::Owed(piece) => {
                        owes |= crate::card::exec::owe_piece(
                            &mut self.in_flight,
                            &answer,
                            &mut order,
                            &mut sampled,
                            *piece,
                        )
                    }
                }
            }
            // ⛔ `waved` STAYS SET: every gathered tail ran above — packed or solo — and the
            // per-request loop below must not run the cached ones a second time.
        }
        // ── BATCHED DECODE ────────────────────────────────────────────────────────────────────────
        // Every cached request scheduled for exactly ONE GENERATED token is a decode step, and those
        // are the whole reason the weight set gets streamed over and over: each used to be its own
        // forward. Run them together on the smallest rung that holds them and the weights move once.
        // A 1-token slice of an UNFINISHED prompt is not one of them (`solo_step_is_decode`): it is
        // a prefill continuation and stays on the per-request path below.
        //
        // Through `run_card_launch` — the SAME path a prompt chunk takes. One request decodes on the
        // W=1 owner (spyre-inference's `page_attn_head_major_decode`), several on a ladder rung
        // (`batched_decode_head_major`); the paged step each stages is built from the requests' own
        // block tables and positions.
        //
        // A continuation chunk (n > 1) is not a decode step — the wave above took it, or (no rung
        // holding) the per-request path below did; a DECODE step never takes either — one request
        // is the W=1 OWNER here, and a live count past the widest rung refuses below.
        #[cfg(feature = "spyre-hw")]
        let DecodeScratch {
            ids: decode_ids,
            blocks,
            toks,
            draws: draws_buf,
            seqs: seqs_buf,
            batched,
        } = &mut self.decode_scratch;
        #[cfg(feature = "spyre-hw")]
        batched.clear();
        #[cfg(feature = "spyre-hw")]
        {
            decode_ids.clear();
            decode_ids.extend(
                cr.req_ids
                    .iter()
                    .enumerate()
                    .filter(|&(i, id)| {
                        cr.num_computed_tokens.get(i).is_some()
                            && solo_step_is_decode(
                                scheduler_output
                                    .num_scheduled_tokens
                                    .get(id)
                                    .copied()
                                    .unwrap_or(0),
                                cr.num_computed_tokens[i] as usize,
                                input_batch.prompt_len(*id),
                            )
                    })
                    .map(|(i, &id)| (id, cr.num_computed_tokens[i] as usize)),
            );
            // The join rows ride after the cached decoders — a deterministic seat
            // order is all the churn law needs; the fresh row's seed is its prompt's
            // final token either way.
            decode_ids.extend(decode_join.iter().copied());
            // ORDER IS BY KV ROW, NOT BY LENGTH — and the row a request occupies in the launch is the
            // row it owns for its whole life (`ReqState::row`). The sort therefore happens AFTER
            // `ensure_pages`, which is what claims the row.
            //
            // WAS descending length, so that `starts[0]` would be the maximum resident length: the
            // runtime reads the rung and the number of pages to fold out of the `seq_pos` the forward
            // is launched with, and taking that from an arbitrary row sweeps only that row's history
            // while a longer row silently stops attending its older pages. That requirement has not
            // gone away; it is now met by passing the maximum explicitly instead of by arranging for
            // row 0 to hold it. Which is strictly better: the launch position stops being a fact about
            // whichever request happened to sort first.
            //
            // The reason it has to change is that a per-step order makes a row a per-step position, and
            // then a request's pages move whenever another request finishes. One launch can address B
            // rows only if row r's KV base is `base + r*stride`, so the row has to be an identity.
            // ⛔⛔⛔ THE "CONSECUTIVE ROWS" REQUIREMENT IS GONE, AND WITH IT THE ONE-AT-A-TIME FALLBACK.
            //
            // This used to read every live request's pool row, prove with `AffineRows::of` that the set was
            // `base..base+live`, and fall back to decoding ONE REQUEST AT A TIME when it was not — because a
            // fused cache write with the request baked into the block addressed pool row `kv_rows[0] + i`, so
            // a request finishing in the MIDDLE left a gap that made slot `i` write somebody else's row.
            //
            // `kv_rows` left the device layer at `5e319159` (the fused write takes a launch slot and a page
            // list), and the per-request row that survived host-side existed only to name the reserved pages
            // behind a batched write. The host allocates that page now, so there is no row to be consecutive,
            // no witness to construct, and no fragmented-pool case to degrade for. A batch of any composition
            // runs on one rung.
            // ⭐ ONE DECODE PATH: the rung is selected for EVERY decode step, one request
            // included — a single request is a batch of 1 on the OWNER session (the W=1
            // rung, by the loader's `rn <= 1 → continue`), through the same submit, defer,
            // drain, seat walk and collect. `None` (live past the widest rung) refuses
            // below: there is no one-forward-per-request decode arm.
            let rung = if decode_ids.is_empty() {
                None
            } else {
                {
                    // The count the rung is selected FROM is the LIVE one; everything the launch
                    // then binds is sized by the rung's own baked width.
                    let SendnnSession::SuperDsc(sb) = &model.session;
                    sb.decode_rung_for(ktir_superdsc::sdsc_abstract::LiveRows::of_scheduled(
                        decode_ids.len(),
                    ))
                }
            };
            // ⭐⭐⭐ #32 (c4b) — THE SEATING DISSOLVES whenever a decoder runs OUTSIDE the batched
            // arm (`rung` is `None` with decoders live — the live count ran past the widest baked
            // rung; a single request is the OWNER and always seats). Two things must happen, and both are the seed law's own:
            // the per-request path reads the token POOL (`token_at` = the previous pick), so the
            // queue drains first — the same pop, never a second path; and the stored seating is
            // DISCARDED, because a solo interlude advances a request's pick on another session
            // while the rung's sticks still hold its pick from the last BATCHED step — a later
            // batched step that compared equal against the stale seating would read a STALE seed,
            // silently. `None` makes the next batched step churn: drain (a no-op here) and seed
            // from the pool. A step with NO decoders (pure prefill) dissolves nothing — no
            // decoder's pick advanced, so the sticks still hold every seat's own seed.
            #[cfg(feature = "spyre-hw")]
            if rung.is_none() && !decode_ids.is_empty() {
                self.seating = None;
                while let Some(infl) = self.in_flight.pop_front() {
                    scratchy_serving_worker::step_segs::record_drain(
                        scratchy_serving_worker::step_segs::DrainSite::Churn,
                    );
                    Self::drain_one(infl, model, requests, input_batch, &mut self.drain)?;
                }
            }
            if let Some(ri) = rung {
                // ⭐⭐⭐ #32 (c4b) — THE SEED LAW'S CHURN TEST, taken before the rung's session is
                // borrowed (the drain needs `&mut model.session`). The seating is the rung plus
                // which request sits in each launch slot, dense in `decode_ids` order; the pad set
                // is decided by the same pair (rung width minus live count), so the pair IS the
                // seating. IDENTICAL to the previous step's ⇒ the card's own ChainStage writes are
                // every seat's seed and this step binds none — it submits with the previous step
                // still in flight (depth 2). Any difference — a join, a leave, a rung switch, a
                // changed pad count — re-seats rows onto sticks holding the PREVIOUS occupant's
                // pick (or none at all, on a fresh session), so those steps DRAIN FIRST, through
                // the same pop the knock takes, and seed from the collected picks: a fresh row's
                // `token_at` is its prompt's final token, a continuing row's is the pick the drain
                // just wrote into the pool. Churn is a SCHEDULER fact, known before submit — the
                // host never waits on a card result to learn it.
                let seating_now = || decode_ids.iter().map(|&(id, _)| id);
                let churned = match &self.seating {
                    None => true,
                    Some((last_rung, last_ids)) => {
                        *last_rung != ri || !last_ids.iter().copied().eq(seating_now())
                    }
                };
                if churned {
                    // The new seating, laid into the stored one's own buffer.
                    let (rung, ids) = self.seating.get_or_insert_with(|| (ri, Vec::new()));
                    *rung = ri;
                    ids.clear();
                    ids.extend(seating_now());
                    while let Some(infl) = self.in_flight.pop_front() {
                        scratchy_serving_worker::step_segs::record_drain(
                            scratchy_serving_worker::step_segs::DrainSite::Churn,
                        );
                        Self::drain_one(infl, model, requests, input_batch, &mut self.drain)?;
                    }
                }
                // ⭐ STAGED AFTER ANY DRAIN: the churn drain above takes `&mut model` (the
                // session it collects through), so the shared immutable facts ride below it.
                let sh = Shared {
                    embed_table: &model.embed_table,
                    hidden: model.hidden,
                    vocab: model.vocab,
                };
                let SendnnSession::SuperDsc(sb) = &mut model.session;
                let DecodeSeat {
                    seqs,
                    sess,
                    stage,
                    meta,
                } = sb.decode_seat(ri);
                let meta = meta.or_owner(model.decode.widest());
                tracing::debug!(
                    "[spyre-worker] decode: {} live on the {}-row rung",
                    decode_ids.len(),
                    seqs.count()
                );
                // ⭐ EACH LIVE REQUEST'S PAGES AND POSITION, in slot order (live `i` runs in slot
                // `i`): the scheduler's block table as pool pages, and the position of the one token
                // this step decodes — its token count before the step. The paged step's tables are
                // built from exactly these; a padding slot writes the null slot and is read by
                // nobody.
                // A slot's list has the room of its request's block table
                // (`InputBatch::block_table_room`, one page a block), made the first step a
                // request whose table has more room sits in it.
                use scratchy_core_common::{Bound, Bounded};
                use scratchy_target_spyre::paged_step::{PoolPage, request_pages};
                blocks.resize_with(decode_ids.len(), || {
                    Bounded::filled(Bound::new(0), PoolPage::NULL)
                });
                for (pages, &(id, _)) in blocks.iter_mut().zip(decode_ids.iter()) {
                    pages.clear();
                    if let (Some(table), Some(room)) = (
                        input_batch.block_table(id),
                        input_batch.block_table_room(id),
                    ) {
                        if pages.bound() < room {
                            *pages = Bounded::filled(room, PoolPage::NULL);
                        }
                        for page in request_pages(table) {
                            pages.push(page);
                        }
                    }
                }
                // ⭐⭐⭐ THE TOKEN IS READ ONLY ON A CHURNED SEATING. A stable step's seeds are the
                // card's own ChainStage writes — `token_at` here would be the PREVIOUS step's
                // pick, uncollected, and reading it is exactly the fence the seed law deletes. On
                // churn the drain above has already collected, so `token_at(id, start)` answers:
                // a FRESH row's prompt-final token, or a continuing row's just-collected pick.
                toks.clear();
                // ⭐ THE LIVE ROWS' DRAWS, one per live slot, in slot order, so a law can never
                // describe another request's row.
                let mut draws: Vec<Option<&SampledDraw>> =
                    scratchy_target_spyre::host_buf::relend(std::mem::take(draws_buf));
                for &(id, start) in decode_ids.iter() {
                    let req = requests
                        .get(&id)
                        .ok_or_else(|| werr(format!("unknown cached req {id}")))?;
                    draws.push(req.draw.as_ref());
                    if churned {
                        let tok = input_batch.token_at(id, start).ok_or_else(|| {
                            werr(format!("decode: req {id} has no token at {start}"))
                        })? as usize;
                        toks.push(tok);
                    }
                }
                let mut seqs_in: Vec<scratchy_target_spyre::paged_step::BatchSeq<'_>> =
                    scratchy_target_spyre::host_buf::relend(std::mem::take(seqs_buf));
                seqs_in.extend(decode_ids.iter().zip(blocks.iter()).map(|((_, start), b)| {
                    scratchy_target_spyre::paged_step::BatchSeq {
                        blocks: b,
                        pos: *start,
                    }
                }));
                // Every decode rung is a decode batch (`batched_decode_head_major`), the W=1 seat
                // one sequence of it: spyre-inference's sequence buckets start at 1.
                let rows_in = LaunchRows::Batch { seqs: &seqs_in };
                // ⭐ THE ONE DECODE PATH, SUBMITTED: every row is a different request and every row
                // is sampled ON THE CARD by the rung's minted sampler; the idx stick's raw D2H is
                // enqueued and comes back through the SAME collect door whether this schedule
                // defers it to the drain or collects it right here.
                let sub = run_card_launch::<Picks>(
                    rows_in,
                    &sh,
                    sess,
                    stage,
                    // The seat's own wiring: a ladder rung's graph is numbered by its own tensor
                    // ids, the owner's is the model's decode front.
                    meta,
                    seqs,
                    SamplerLaws {
                        seeds: if churned {
                            ktir_superdsc::sdsc_abstract::SeedSource::Host(toks.as_slice())
                        } else {
                            ktir_superdsc::sdsc_abstract::SeedSource::OnCard
                        },
                        laws: SeatLaws::Batch { draws: &draws },
                    },
                )?;
                *draws_buf = scratchy_target_spyre::host_buf::relend(draws);
                *seqs_buf = scratchy_target_spyre::host_buf::relend(seqs_in);
                // ⭐ #32 (c4) — THE STEP IS SUBMITTED; its collect is QUEUED, not run.
                // Everything the drain needs rides in `InFlightStep` — the seat it
                // was submitted on, and per live row, in `decode_ids` order, the
                // request and the launch slot its token lands in. The slots are the
                // LAUNCH'S OWN ([`SubmittedDecode::slots`], one per row the launch
                // laid), paired with the live requests here — total and complete
                // because `run_card_launch` refused a live count past the rung's
                // width, so every live row meets a slot. ONE mint: the drain's rows
                // and the exit's laid rows both consume this list, laid into the
                // buffer a drained decode piece handed back.
                let mut laid = self.drain.batch_rows();
                laid.extend(
                    decode_ids
                        .iter()
                        .zip(sub.slots())
                        .map(|(&(id, _start), slot)| (id, slot)),
                );
                // ⭐ THE KV HISTORY AT SUBMIT (c4b) — ONE RULE FOR EVERY KIND OF STEP: the
                // pool count a step reached is a position fact the host knew when it
                // launched, written here, read by the next step's geometry before any
                // drain on a stable seating. The drain owns PICKS, never history.
                for &(id, start) in decode_ids.iter() {
                    input_batch.set_tokens_in_pool(id, start + 1);
                }
                // The row is OWED: its pick lands on the step's answer when a drain
                // collects the piece, and the step's exit — the deferred output, or
                // the in-call drain through the same pop — carries it into the output.
                // The pick's bookkeeping (push_generated) runs at that drain; the door
                // only lays the rows, from the piece's own slots.
                owes |= crate::card::exec::owe_piece(
                    &mut self.in_flight,
                    &answer,
                    &mut order,
                    &mut sampled,
                    InFlightStep {
                        sub,
                        seat: crate::card::types::StepSeat::Decode(ri),
                        owed: crate::card::exec::Owed::Decode { rows: laid },
                    },
                );
                for &(id, _start) in decode_ids.iter() {
                    batched.insert(id);
                }
            }
        }
        for (i, &req_id) in cr.req_ids.iter().enumerate() {
            #[cfg(feature = "spyre-hw")]
            if batched.contains(&req_id) || waved.contains(&req_id) {
                continue;
            }
            let n = scheduler_output
                .num_scheduled_tokens
                .get(&req_id)
                .copied()
                .unwrap_or(0);
            let start = cr.num_computed_tokens.get(i).copied().unwrap_or(0) as usize;
            // ⛔ REAL BATCHED DECODE ONLY. A decode step reaches this per-request loop only
            // when the batched arm could not seat it — the live count ran past the widest
            // baked rung (the W=1 case is the OWNER and always seats). The one-forward-
            // per-request decode arm is DELETED, so say so rather than serve unpipelined.
            #[cfg(feature = "spyre-hw")]
            if solo_step_is_decode(n, start, input_batch.prompt_len(req_id)) {
                return Err(werr(format!(
                    "decode step for {req_id} ({start} computed) fell to the per-request loop — \
                     the live decode count ran past the widest baked rung, and the solo decode \
                     arm is removed. Bake a wider rung or admit fewer requests. Real batched \
                     decode only."
                )));
            }
            let req = requests
                .get_mut(&req_id)
                .ok_or_else(|| werr(format!("unknown cached req {req_id}")))?;
            let s = run_request_step(model, req, req_id, input_batch, start, n)?;
            order.push(req_id);
            match s {
                StepPick::None => sampled.push(None),
                #[cfg(not(feature = "spyre-hw"))]
                StepPick::Token(tok) => sampled.push(Some(tok)),
                #[cfg(feature = "spyre-hw")]
                StepPick::Owed(piece) => {
                    owes |= crate::card::exec::owe_piece(
                        &mut self.in_flight,
                        &answer,
                        &mut order,
                        &mut sampled,
                        *piece,
                    )
                }
            }
        }
        // ⭐ #32 (c5) — THE EXIT IS THE ONE PLACE THAT DECIDES WHERE THE DRAIN RUNS. Every
        // submitted step of this schedule is queued — a decode batch, a prompt's final chunk,
        // a wave, ANY MIX, in submission order — each owed on the step's answer, its rows laid
        // above. A driver whose engine handed down a drain door gives the whole queue to it:
        // the output defers, carrying the step's landed tokens, and its resolve knocks, THEN
        // waits — in that order, because a resolve that waited first would block the one
        // thread that can land the pieces.
        #[cfg(feature = "spyre-hw")]
        if owes {
            if let Some(door) = self.drain_door.clone() {
                // The knock names the step's answer, owed by this schedule's newest piece, so
                // the drain pops every older piece on the way to it — submission order, one
                // pop, one path. The output carries the schedule's whole order, as the in-call
                // exit's does: a row that owes nothing (a prefill chunk, a mid-prompt tail)
                // stays empty, and each owed row takes its token at its own index.
                let landed = answer.defer(door);
                scratchy_serving_worker::step_segs::record_exit(
                    scratchy_serving_worker::step_segs::ExitSite::Deferred,
                );
                return Ok(self.exit.exit(order, sampled, |out, order, _| {
                    out.rearm_landed(order.iter().copied(), landed)
                }));
            }
            // NO DRAIN DOOR — a synchronous driver: drain the queue right here, through the
            // SAME pop the knock takes, then read the step's answer.
            //
            // ⛔ IN SUBMISSION ORDER. The step before this one may still be in flight (a stable
            // seating submits at depth 2), and each drain appends its pick to the request's
            // history. Draining the newest first appended the two picks swapped, so the next
            // churn re-seeded the request from the OLDER pick and it decoded that token twice
            // (granite-3.1-2b: "Title: A A …" at a second request's join). The older steps
            // drain first; the queue's order is the submission order.
            scratchy_serving_worker::step_segs::record_exit(
                scratchy_serving_worker::step_segs::ExitSite::InCall,
            );
            while let Some(infl) = self.in_flight.pop_front() {
                scratchy_serving_worker::step_segs::record_drain(
                    scratchy_serving_worker::step_segs::DrainSite::Exit,
                );
                Self::drain_one(infl, model, requests, input_batch, &mut self.drain)?;
            }
            answer.take_into(&mut sampled).map_err(werr)?;
        } else {
            // Nothing owed: the schedule's rows all answer in the output itself.
            #[cfg(feature = "spyre-hw")]
            scratchy_serving_worker::step_segs::record_exit(
                scratchy_serving_worker::step_segs::ExitSite::NothingOwed,
            );
        }

        // One sampled token per request, in processing order; intermediate
        // prefill chunks (None) carry no token.
        Ok(self.exit.exit(order, sampled, |out, order, sampled| {
            out.refill_ordered(order.iter().copied(), sampled.iter().copied())
        }))
    }

    fn shutdown(&mut self) {
        // ⭐ #32 (c4) — NO DEFERRED STEP OUTLIVES THE WORKER: drain the queue so a resolver
        // still holding a cell gets an answer rather than a hang. Teardown reaches the drain
        // thread as a MESSAGE (`PipelineMsg::Shutdown`), which is why this runs there and not
        // on the client's drop.
        #[cfg(feature = "spyre-hw")]
        while let Some(infl) = self.in_flight.pop_front() {
            scratchy_serving_worker::step_segs::record_drain(
                scratchy_serving_worker::step_segs::DrainSite::Shutdown,
            );
            match self.model.as_mut() {
                Some(model) => {
                    let _ = Self::drain_one(
                        infl,
                        model,
                        &self.requests,
                        &mut self.input_batch,
                        &mut self.drain,
                    );
                }
                None => infl.fail("shutdown: the model was dropped before this step landed"),
            }
        }
        self.is_shutdown = true;
    }

    /// ⭐ #32 (c4) — THE DOOR LANDS: this worker's steps may now hand their collect to the
    /// engine's drain thread. Every step still runs the same submit → defer → drain; the door
    /// only decides WHERE the drain runs.
    /// The decode-loop thread runs where the world's shared work runs (`Loaded::world_cpus`). Before
    /// a load there are no cards, and nothing to place.
    #[cfg(feature = "spyre-hw")]
    fn pin_driving_thread(&self) -> ExecutorResult<()> {
        match self.model.as_ref() {
            Some(m) => m
                .world_cpus
                .pin_current_thread()
                .map_err(|e| werr(format!("the decode-loop thread: {e}"))),
            None => Ok(()),
        }
    }

    #[cfg(feature = "spyre-hw")]
    fn set_drain_door(&mut self, door: scratchy_serving_engine::core_client::DrainDoor) {
        self.drain_door = Some(door);
    }

    /// ⭐ #32 (c4) — A KNOCK'S NON-BLOCKING HALF: drain the in-flight steps that have
    /// already landed, in submission order, stopping at the first whose landing has not
    /// fired, and say whether the named cell is filled. The knock is a deferred output's
    /// resolver asking — it runs on the engine thread while THIS thread owns the queue,
    /// which is why the answer is a cell and not a return value. The caller
    /// (`drain_knock`'s pump) feeds this thread every Step that arrives while the knock
    /// waits, so this drain never parks the executor behind a step the card is still
    /// running — a queued Step's submit is what keeps the card busy past that landing.
    #[cfg(feature = "spyre-hw")]
    fn drain_ready(
        &mut self,
        cell: &std::sync::Arc<dyn scratchy_serving_engine::executor::KnockCell>,
    ) -> bool {
        while !cell.is_filled() {
            let Some(infl) = self.in_flight.pop_front() else {
                // A verdict computed over nothing must FAIL, never invent tokens.
                cell.fill_err(scratchy_serving_engine::error::EngineError::Executor(
                    "drain: the in-flight queue emptied before this step landed".into(),
                ));
                return true;
            };
            // FEED-FIRST: the first step whose landing has not fired stays queued — the
            // pump runs the Step arrived behind this knock and feeds the card before
            // this drain collects what it owes. The landed check is the read's own peek
            // handle — it cannot wait, BY TYPE — so the park stays where it always was:
            // in the caller's slices, never on this thread.
            if !infl.landed() {
                self.in_flight.push_front(infl);
                return false;
            }
            let Some(model) = self.model.as_mut() else {
                infl.fail("drain: the model is not loaded");
                cell.fill_err(scratchy_serving_engine::error::EngineError::Executor(
                    "drain: the model is not loaded".into(),
                ));
                return true;
            };
            // (the knock's own drain — the site tag records before the collect runs)
            scratchy_serving_worker::step_segs::record_drain(
                scratchy_serving_worker::step_segs::DrainSite::Knock,
            );
            if let Err(e) = Self::drain_one(
                infl,
                model,
                &self.requests,
                &mut self.input_batch,
                &mut self.drain,
            ) {
                // The step's own answer carries its error to its resolver. A failed collect
                // leaves the stream sticky-dead, so every later step fails the same way —
                // stop, and answer the knocked step with that failure: a knock that returns with
                // its cell unfilled parks its resolver forever.
                if !cell.is_filled() {
                    cell.fill_err(scratchy_serving_engine::error::EngineError::Executor(
                        format!("drain: an earlier in-flight step failed: {e}"),
                    ));
                }
                return true;
            }
        }
        true
    }

    fn rank(&self) -> usize {
        self.config.rank
    }

    fn local_rank(&self) -> usize {
        self.config.local_rank
    }

    fn is_driver_worker(&self) -> bool {
        self.config.is_driver_worker
    }
}

#[cfg(test)]
mod tests {
    use super::solo_step_is_decode;

    #[test]
    fn the_prompt_final_row_and_beyond_decode_every_earlier_row_continues() {
        // Mid-prompt: this step computes the prompt's 2nd token — a continuation.
        assert!(!solo_step_is_decode(1, 1, 500));
        // The row BEFORE the prompt's last: still a continuation.
        assert!(!solo_step_is_decode(1, 498, 500));
        // The prompt's FINAL row: its logits sample the request's next token —
        // the decode contract. Its seed is `token_at(499)` = the prompt's last
        // token, and its pick is the first GENERATED token — exactly what the
        // prompt-final prefill row always produced.
        assert!(solo_step_is_decode(1, 499, 500));
        // First generated position: the prompt is fully computed.
        assert!(solo_step_is_decode(1, 500, 500));
        // Mid-generation.
        assert!(solo_step_is_decode(1, 600, 500));
        // A multi-token slice is a continuation wave, never a decode step.
        assert!(!solo_step_is_decode(96, 96, 500));
        // A 1-token prompt: its only row is its final row.
        assert!(solo_step_is_decode(1, 0, 1));
    }
}
