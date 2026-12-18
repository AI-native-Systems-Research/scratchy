// SPDX-License-Identifier: Apache-2.0
//! ⭐ WHAT A STEADY TARGET STEP ALLOCATES, per pinned workload: one model, one drafting path, one
//! greedy request, stepped in-process on the test's own thread through the step the server's
//! pipeline runs — scheduled into the carrier the step before it used, executed by the metal
//! worker, its output resolved and settled, and finalized into the outputs it handed back — with
//! no server, no tokio and no HTTP thread. The count is every Rust heap allocation the stepping
//! thread makes from the start of one step to the start of the next, summed over a window of
//! steady steps, and pinned per workload in `steady_step_allocs.txt` beside this crate's manifest
//! (`scratchy_golden_hash`: a change that moves a count renames the `.new` the failing run writes
//! over it). Each workload runs twice, from a fresh load, and the two runs' steps must count the
//! same, step for step.
//!
//! What it cannot see: the Metal driver's and libdispatch's allocations (libmalloc, below Rust's
//! allocator), measured by the out-of-tree census; and the server's own threads (HTTP, SSE, the
//! detokenizer), which the serving crate's allocation tests lock.
//!
//! Counted on the build that ships: under debug assertions objc2 verifies every message's
//! signature, allocating, so the test runs in release:
//!
//! ```text
//! cd backends/metal && cargo test --release -p scratchy-target-metal-models -p scratchy-e2e \
//!   --test e_steady_step_allocs \
//!   --features scratchy-models/smollm2-135m,scratchy-e2e/e2e,scratchy-e2e/metal
//! ```

#![cfg(all(feature = "e2e", feature = "metal"))]

use scratchy_core_common::{EngineCoreOutputs, Request, RequestId, SamplingParams};
use scratchy_e2e::TestModels;
use scratchy_serving_api::init::{VllmConfig, initialize_stack_sync};
use scratchy_serving_engine::executor::StepCarrier;

scratchy_alloc_count::install!(fn allocations);

/// The steps that run the prompt and the decode before the counted window: every buffer a step
/// reuses has its room, and every ring slot has run a step.
const WARM_UP: usize = 16;

/// The counted window: the steady target steps a workload's count sums.
const STEPS: usize = 64;

/// The one request's prompt.
const PROMPT: &str = "Write a very long story about a dragon.";

/// A pinned workload: its name in the golden, and how its one model drafts.
struct Workload {
    name: &'static str,
    /// `--speculative-model`: none, `ngram`, or a draft model's checkpoint.
    drafting: Option<&'static str>,
}

const WORKLOADS: [Workload; 3] = [
    Workload {
        name: "smollm2-135m",
        drafting: None,
    },
    Workload {
        name: "smollm2-135m+ngram",
        drafting: Some("ngram"),
    },
    Workload {
        name: "smollm2-135m+draft-smollm2-135m",
        drafting: Some(TestModels::SMOLLM),
    },
];

/// The allocations of each of `workload`'s [`STEPS`] steady steps, from a fresh load.
fn steady_steps(workload: &Workload) -> Vec<u64> {
    let config = VllmConfig {
        model: TestModels::SMOLLM.to_string(),
        speculative_model: workload.drafting.map(str::to_string),
        max_num_seqs: Some(1),
        max_model_len: Some(2048),
        gpu_memory_utilization: 0.1,
        enable_prefix_caching: false,
        ..Default::default()
    };
    let mut stack = initialize_stack_sync(&config).expect("the model loads");
    let tokenizer = stack.tokenizer.clone().expect("the model's tokenizer");
    let prompt = tokenizer.encode(PROMPT, false).expect("the prompt encodes");
    let engine = stack.client.engine_mut();
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: Some(1024),
        ignore_eos: true,
        ..Default::default()
    };
    let token_bound = (engine.token_window()).bound(prompt.len(), params.max_tokens, false);
    let request = Request::new(
        RequestId::mint(),
        prompt,
        params,
        0.0,
        0,
        0,
        None,
        token_bound,
    );
    engine.add_request(request);
    let mut executor = engine.take_executor().expect("an executor");
    let bound = engine.output_bound();
    let mut spent = Some(StepCarrier::new(bound));
    let mut outputs = EngineCoreOutputs::default();
    // One target step, as the server's pipeline runs it, on this thread: whether it decoded a
    // token for the request.
    let mut step = || {
        let mut carrier = StepCarrier::reuse(spent.take(), bound);
        assert!(engine.schedule_next_into(&mut carrier.sched), "decoding");
        carrier.execute(&mut *executor);
        carrier.resolve();
        let settled = carrier.settle().map_err(|(failed, _)| failed);
        let settled = settled.expect("the step runs");
        let decoded = engine.finalize_step_into(settled.sched(), settled.output(), &mut outputs);
        let decoded = decoded.is_some_and(|o| o.outputs.len() == 1);
        spent = Some(settled.spend());
        decoded
    };
    for _ in 0..WARM_UP {
        step();
    }
    let mut steps = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        let (decoded, n) = allocations(&mut step);
        assert!(decoded, "{}: a steady step decodes", workload.name);
        steps.push(n);
    }
    steps
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "objc2 verifies each message's signature under debug assertions, allocating: \
              run with --release"
)]
fn a_steady_target_step_allocates_its_pinned_count() {
    scratchy_e2e::skip_if_no_gpu!();
    let rows: Vec<(&str, String)> = (WORKLOADS.iter())
        .map(|workload| {
            let (first, second) = (steady_steps(workload), steady_steps(workload));
            assert_eq!(
                first, second,
                "{}: two runs count the same, step for step",
                workload.name
            );
            let total: u64 = first.iter().sum();
            eprintln!("{}: {total} in {STEPS} steps: {first:?}", workload.name);
            (workload.name, format!("{total} allocations in {STEPS} steps"))
        })
        .collect();
    scratchy_golden_hash::assert_pinned_hashes(
        env!("CARGO_MANIFEST_DIR"),
        "steady_step_allocs.txt",
        &rows,
    );
}
