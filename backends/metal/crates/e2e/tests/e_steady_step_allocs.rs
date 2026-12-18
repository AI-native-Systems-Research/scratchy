// SPDX-License-Identifier: Apache-2.0
//! ⭐ WHAT A STEADY TARGET STEP ALLOCATES, per pinned workload: one model, one drafting path, one
//! greedy request, stepped in-process in the server's order ([`ServeOrder`]: `EngineService`'s
//! serve loop, up to [`STEPS_IN_FLIGHT`] steps in flight, the next scheduled and executed before
//! the one ahead of it is resolved and finalized) with no server, no tokio and no HTTP thread. The
//! count is every Rust heap allocation the process makes from the start of one turn of the loop
//! to the start of the next — the stepping thread's and every thread a step runs and joins (the
//! draft model's lockstep forward) — summed over a window of steady turns, and pinned per
//! workload in `steady_step_allocs.txt` beside this crate's manifest (`scratchy_golden_hash`: a
//! change that moves a count renames the `.new` the failing run writes over it). Each workload
//! runs twice, from a fresh load, and the two runs' turns must count the same, turn for turn.
//!
//! The binary owns its process (`harness = false`): no libtest thread runs beside the count, so a
//! process-wide count is the step's alone.
//!
//! What it cannot see: the Metal driver's and libdispatch's allocations (libmalloc, below Rust's
//! allocator), measured by the out-of-tree census; and the server's own threads (HTTP, SSE, the
//! detokenizer), which the serving crate's allocation tests lock.
//!
//! Counted on the build that ships: under debug assertions objc2 verifies every message's
//! signature, allocating, so it counts in release and skips under debug assertions. It needs a
//! Metal 4 GPU, which CI's macOS runner lacks (#636), so it runs on a Mac that has one:
//!
//! ```text
//! cd backends/metal && cargo test --release -p scratchy-target-metal-models -p scratchy-e2e \
//!   --test e_steady_step_allocs \
//!   --features scratchy-models/smollm2-135m,scratchy-e2e/e2e,scratchy-e2e/metal
//! ```

use std::collections::VecDeque;

use scratchy_core_common::{EngineCoreOutputs, Request, RequestId, SamplingParams};
use scratchy_e2e::TestModels;
use scratchy_serving_api::init::{VllmConfig, initialize_stack_sync};
use scratchy_serving_engine::core_client::STEPS_IN_FLIGHT;
use scratchy_serving_engine::engine_core::EngineCore;
use scratchy_serving_engine::executor::{Executor, SettledStep, StepCarrier};

scratchy_alloc_count::install!(process fn allocations);

/// The turns that run the prompt and the decode before the counted window: every buffer a step
/// reuses has its room, and every ring slot has run a step.
const WARM_UP: usize = 16;

/// The counted window: the steady turns a workload's count sums.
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

/// The server's step loop (`EngineService`'s serve loop), its order kept, on one thread: each
/// turn finalizes the step that came back last turn, schedules behind the steps still in flight
/// up to [`STEPS_IN_FLIGHT`] — none behind a speculative step until it is finalized — and takes
/// back the oldest, resolved and settled. A step is executed as it is sent, before the step ahead
/// of it resolves, as the loop's executor thread runs it while the loop waits.
struct ServeOrder {
    executor: Box<dyn Executor>,
    in_flight: VecDeque<Box<StepCarrier>>,
    came_back: Option<SettledStep>,
    spent: Option<Box<StepCarrier>>,
    awaits_step: bool,
    outputs: EngineCoreOutputs,
}

impl ServeOrder {
    fn new(engine: &mut EngineCore) -> Self {
        Self {
            executor: engine.take_executor().expect("an executor"),
            in_flight: VecDeque::with_capacity(STEPS_IN_FLIGHT.get()),
            came_back: None,
            spent: None,
            awaits_step: false,
            outputs: EngineCoreOutputs::default(),
        }
    }

    /// One turn of the loop: whether the step it finalized decoded a token for the request.
    fn turn(&mut self, engine: &mut EngineCore) -> bool {
        let decoded = self.came_back.take().is_some_and(|step| {
            let finalized =
                engine.finalize_step_into(step.sched(), step.output(), &mut self.outputs);
            let decoded = finalized.is_some_and(|outputs| outputs.outputs.len() == 1);
            self.spent = Some(step.spend());
            decoded
        });
        while self.in_flight.len() < STEPS_IN_FLIGHT.get() && !self.awaits_step {
            let mut carrier = StepCarrier::reuse(self.spent.take(), engine.output_bound());
            if !engine.schedule_next_into(&mut carrier.sched) {
                self.spent = Some(carrier);
                break;
            }
            self.awaits_step = carrier.sched.is_speculative() && !carrier.sched.spec_pipeline.leads;
            carrier.execute(&mut *self.executor);
            self.in_flight.push_back(carrier);
        }
        if let Some(mut carrier) = self.in_flight.pop_front() {
            carrier.resolve();
            let settled = carrier.settle().map_err(|(failed, _)| failed);
            self.came_back = Some(settled.expect("the step runs"));
            self.awaits_step &= !self.in_flight.is_empty();
        }
        decoded
    }
}

/// The allocations of each of `workload`'s [`STEPS`] steady turns, from a fresh load.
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
    let mut serve = ServeOrder::new(engine);
    for _ in 0..WARM_UP {
        serve.turn(engine);
    }
    let mut steps = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        let (decoded, n) = allocations(|| serve.turn(engine));
        assert!(decoded, "{}: a steady step decodes", workload.name);
        steps.push(n);
    }
    steps
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!(
            "e_steady_step_allocs: skipped: objc2 verifies each message's signature under debug \
             assertions, allocating: run with --release"
        );
        return;
    }
    scratchy_e2e::skip_if_no_gpu!();
    let rows: Vec<(&str, String)> = (WORKLOADS.iter())
        .map(|workload| {
            let (first, second) = (steady_steps(workload), steady_steps(workload));
            assert_eq!(
                first, second,
                "{}: two runs count the same, turn for turn",
                workload.name
            );
            let total: u64 = first.iter().sum();
            eprintln!("{}: {total} in {STEPS} steps: {first:?}", workload.name);
            (
                workload.name,
                format!("{total} allocations in {STEPS} steps"),
            )
        })
        .collect();
    scratchy_golden_hash::assert_pinned_hashes(
        env!("CARGO_MANIFEST_DIR"),
        "steady_step_allocs.txt",
        &rows,
    );
    eprintln!("e_steady_step_allocs: every workload counts its pinned allocations");
}
