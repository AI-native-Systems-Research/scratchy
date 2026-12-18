// SPDX-License-Identifier: Apache-2.0
//! The heap allocations a piece of the serving stack makes, counted, so a test can state what a
//! steady decode step costs (#1269): this crate's tests run on the counting system allocator
//! ([`scratchy_alloc_count`]), which counts every allocation and reallocation on the thread making
//! it.

scratchy_alloc_count::install!(thread pub(crate) fn allocations);

#[cfg(test)]
mod tests {
    use super::allocations;
    use scratchy_core_common::{
        EngineCoreOutputs, KvBlockTokens, Request, RequestId, SamplingParams,
    };
    use scratchy_core_config::{SchedulerConfig, SchedulerPolicy};
    use scratchy_serving_engine::core_client::SerialServeLoop;
    use scratchy_serving_engine::engine_core::{EngineCore, EngineCoreConfig, HybridKvConfig};
    use scratchy_serving_engine::executor::{NoopExecutor, StepCarrier};
    use scratchy_serving_engine::spec_decode::{NgramProposerConfig, ProposerConfig};
    use std::num::NonZeroU32;

    /// The requests decoding side by side.
    const BATCH: usize = 8;

    /// The steps that run the batch's prompts and fill the step's reused buffers once.
    const WARMUP: usize = 4;

    /// The prompt every request of the batch sends.
    const PROMPT: u32 = 40;

    /// A hybrid KV layout over the pool: a full group at 32 tokens a block and a sliding one of
    /// a 32-token window at 16, so a request's blocks slide out of the window as it decodes.
    fn hybrid() -> HybridKvConfig {
        let block = |n| KvBlockTokens::new(n).expect("a block size > 0");
        (1024, vec![(false, 0, block(32)), (true, 32, block(16))])
    }

    /// The n-gram drafting of the spec-decode lock: three drafts a step, off a match of one to
    /// three of the request's last tokens.
    fn ngram() -> ProposerConfig {
        ProposerConfig::Ngram(NgramProposerConfig {
            num_speculative_tokens: 3,
            max_ngram_size: 3,
            min_ngram_size: 1,
            max_model_len: 4096,
        })
    }

    /// The tokens a drafting batch's executor samples repeat with this period, so each request's
    /// next tokens are in its own history and the n-gram proposer drafts them every step.
    const CYCLE: NonZeroU32 = NonZeroU32::new(4).expect("4 > 0");

    /// An engine over a no-op executor, `BATCH` requests added: drafting with `proposer` (on
    /// tokens that repeat, [`CYCLE`]) or not at all.
    fn engine(
        enable_prefix_caching: bool,
        hybrid_kv: Option<HybridKvConfig>,
        proposer: Option<ProposerConfig>,
    ) -> EngineCore {
        let executor = match proposer {
            Some(_) => NoopExecutor::new(1024).cycling(CYCLE),
            None => NoopExecutor::new(1024),
        };
        let config = EngineCoreConfig {
            scheduler_config: SchedulerConfig {
                max_num_batched_tokens: 8192,
                max_num_seqs: 256,
                max_num_scheduled_tokens: None,
                policy: SchedulerPolicy::Fcfs,
                enable_chunked_prefill: true,
                long_prefill_token_threshold: 0,
                ..Default::default()
            },
            max_model_len: 4096,
            num_gpu_blocks: 1024,
            block_size: KvBlockTokens::new(16).expect("16 > 0"),
            engine_index: 0,
            async_scheduling: false,
            use_spec_decode: proposer.is_some(),
            proposer_config: proposer,
            eos_token_ids: vec![],
            grammar_tokens: None,
            is_pooling: false,
            enable_prefix_caching,
            hybrid_kv,
        };
        let mut engine = EngineCore::new(config, Box::new(executor));
        for _ in 0..BATCH {
            let params = SamplingParams {
                max_tokens: Some(1000),
                ..Default::default()
            };
            let prompt = (0..PROMPT).collect();
            let token_bound =
                engine
                    .token_window()
                    .bound(PROMPT as usize, params.max_tokens, false);
            engine.add_request(Request::new(
                RequestId::mint(),
                prompt,
                params,
                0.0,
                0,
                0,
                None,
                token_bound,
            ));
        }
        engine
    }

    /// A steady decode step's `finalize_step_into` writes its outputs over the ones the step
    /// before it handed out and got back — their list, and each request's token list (a request's
    /// id is a `Copy` value, never a heap string) — and its requests' histories took their room at
    /// admission, so it allocates nothing, on every step (#1269).
    #[test]
    fn a_decode_step_finalizes_into_the_outputs_handed_back() {
        let mut engine = engine(false, None, None);
        let mut executor = engine.take_executor().expect("an executor");
        let mut outputs = EngineCoreOutputs::default();
        let mut step = |engine: &mut EngineCore, outputs: &mut EngineCoreOutputs| {
            let mut carrier = StepCarrier::new(engine.output_bound());
            carrier.sched = engine.schedule_next().expect("decoding");
            carrier.execute(&mut *executor);
            let settled = carrier.settle().expect("the noop executes");
            allocations(|| {
                (engine.finalize_step_into(settled.sched(), settled.output(), outputs))
                    .map(|outputs| outputs.outputs.len())
            })
        };
        // Through the prefill, into steady decode.
        for _ in 0..WARMUP {
            step(&mut engine, &mut outputs);
        }
        let steps: Vec<u64> = (0..64)
            .map(|_| {
                let (step_outputs, n) = step(&mut engine, &mut outputs);
                assert_eq!(step_outputs, Some(BATCH), "every request decodes a token");
                n
            })
            .collect();
        assert!(steps.iter().all(|&n| n == 0), "per step: {steps:?}");
    }

    /// ⭐ A STEADY DECODE STEP ALLOCATES NOTHING, scheduled into the carrier the step before it
    /// used, executed into that carrier's output, and finalized into the outputs it handed back,
    /// on every step: the steps where the
    /// batch's requests cross into a new KV block too, with prefix caching off and on, on one
    /// full-attention group and on a hybrid layout whose sliding group frees the blocks that
    /// leave its window and keeps the prompt's last window. Each store a step writes took its
    /// room when the tracker was built or its request was admitted (#1269).
    #[test]
    fn a_decode_step_allocates_nothing_as_its_requests_cross_kv_blocks() {
        // 40-token prompts: 80 steps past the warmup take each request's history from 44 tokens
        // to 124, across blocks of 16 and of 32. On the hybrid layout the sliding group's blocks
        // leave its window from the step its requests have computed 47 tokens on; the two below
        // the prompt's reusable 32 are kept, the rest go back to the pool.
        const STEPS: usize = 80;
        let layouts = [("uniform", None), ("hybrid", Some(hybrid()))];
        for (caching, (layout, hybrid_kv)) in [false, true]
            .into_iter()
            .flat_map(|caching| layouts.clone().map(|layout| (caching, layout)))
        {
            let mut engine = engine(caching, hybrid_kv, None);
            let mut executor = engine.take_executor().expect("an executor");
            let bound = engine.output_bound();
            let mut spent = Some(StepCarrier::new(bound));
            let mut outputs = EngineCoreOutputs::default();
            let mut step = |engine: &mut EngineCore| {
                let mut carrier = StepCarrier::reuse(spent.take(), bound);
                let (scheduled, scheduling) =
                    allocations(|| engine.schedule_next_into(&mut carrier.sched));
                assert!(scheduled, "decoding");
                let ((), executing) = allocations(|| carrier.execute(&mut *executor));
                let settled = carrier.settle().expect("the noop executes");
                let (decoded, finalizing) = allocations(|| {
                    (engine.finalize_step_into(settled.sched(), settled.output(), &mut outputs))
                        .map(|outputs| outputs.outputs.len())
                });
                spent = Some(settled.spend());
                (decoded, scheduling + executing + finalizing)
            };
            for _ in 0..WARMUP {
                step(&mut engine);
            }
            let steps: Vec<u64> = (0..STEPS)
                .map(|_| {
                    let (decoded, n) = step(&mut engine);
                    assert_eq!(decoded, Some(BATCH), "every request decodes a token");
                    n
                })
                .collect();
            assert!(
                steps.iter().all(|&n| n == 0),
                "{layout}, caching {caching}, per step: {steps:?}"
            );
        }
    }

    /// ⭐ A STEADY SPEC-DECODE STEP ALLOCATES ITS PINNED COUNT, in the server's order
    /// ([`SerialServeLoop`], over the serve loop's own [`StepPipeline`](
    /// scratchy_serving_engine::core_client::StepPipeline)): a batch drafting with the n-gram
    /// proposer, every step verifying the drafts the step before it proposed (the no-op executor
    /// keeps none of them), counted from the start of one turn of the loop to the start of the
    /// next. The engine's part allocates nothing: the proposer lends its drafts from the request's
    /// history and writes its prefix table over its own, and they go to the scheduler in the
    /// request's own draft list. What a steady step allocates is the scheduler's alone
    /// (`crates/serving/scheduler`, out of this work's scope), twice a drafting request:
    /// - its copy of the drafts it takes (`Scheduler::set_spec_token_ids`), one for the request
    ///   beside the one for its running list;
    /// - the drafts it collects into the step it schedules (`scheduled_spec_decode_tokens`).
    #[test]
    fn a_spec_decode_step_allocates_its_pinned_count() {
        /// Allocations a steady step makes: the scheduler's two a request of the batch.
        const PER_STEP: u64 = 2 * BATCH as u64;
        const WARMUP: usize = 12;
        const STEPS: usize = 64;
        let mut engine = engine(false, None, Some(ngram()));
        let mut serve = SerialServeLoop::new(&mut engine).expect("an executor");
        for _ in 0..WARMUP {
            serve.turn(&mut engine).expect("the step runs");
        }
        let steps: Vec<u64> = (0..STEPS)
            .map(|_| {
                let (finalized, n) = allocations(|| serve.turn(&mut engine));
                let finalized = finalized.expect("the step runs").expect("a step came back");
                assert_eq!(finalized.decoded, BATCH, "every request decodes a token");
                assert!(finalized.speculative, "every step verifies drafts");
                n
            })
            .collect();
        assert_eq!(steps, [PER_STEP; STEPS], "per step");
    }
}
