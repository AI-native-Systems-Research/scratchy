// SPDX-License-Identifier: Apache-2.0
//! The heap allocations a piece of the serving stack makes, counted, so a test can state what a
//! steady decode step costs (#1269): this crate's tests run on a system allocator that counts every
//! allocation and reallocation on the thread making it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// This thread's allocations so far: `const`, with no destructor, so counting never allocates.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator, counting.
struct Counting;

fn count() {
    // A thread past its thread-locals' teardown has no count to add to.
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every method is `System`'s, called with the caller's own arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `dealloc`'s contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// `f`'s result, and the allocations it made on this thread.
pub(crate) fn allocations<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = ALLOCATIONS.with(Cell::get);
    let r = f();
    (r, ALLOCATIONS.with(Cell::get) - before)
}

#[cfg(test)]
mod tests {
    use super::allocations;
    use scratchy_core_common::{
        EngineCoreOutputs, KvBlockTokens, Request, RequestId, SamplingParams,
    };
    use scratchy_core_config::{SchedulerConfig, SchedulerPolicy};
    use scratchy_serving_engine::engine_core::{EngineCore, EngineCoreConfig, HybridKvConfig};
    use scratchy_serving_engine::executor::{NoopExecutor, StepCarrier};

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

    fn engine(enable_prefix_caching: bool, hybrid_kv: Option<HybridKvConfig>) -> EngineCore {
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
            use_spec_decode: false,
            proposer_config: None,
            eos_token_ids: vec![],
            grammar_tokens: None,
            is_pooling: false,
            enable_prefix_caching,
            hybrid_kv,
        };
        let mut engine = EngineCore::new(config, Box::new(NoopExecutor::new(1024)));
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
        let mut engine = engine(false, None);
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
            let mut engine = engine(caching, hybrid_kv);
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
}
