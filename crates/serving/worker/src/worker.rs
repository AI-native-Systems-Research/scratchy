// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! The `Worker` trait + `NoopWorker` moved down into `scratchy-serving-engine`
//! (below `compiler` and the target crates) so backend worker impls in
//! `targets/*` can implement the trait without a dependency cycle.

pub use scratchy_serving_engine::worker::*;

#[cfg(test)]
use scratchy_serving_engine::error::ExecutorResult;
#[cfg(test)]
use scratchy_serving_engine::executor::ModelRunnerOutput;
#[cfg(test)]
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;

/// A grammar vocabulary of three tokens, ending on `stop_token_ids`.
#[cfg(test)]
pub(crate) fn test_grammar_vocab(
    stop_token_ids: &[u32],
) -> Option<scratchy_serving_engine::grammar_vocab::GrammarVocab> {
    use scratchy_serving_engine::grammar_vocab::{GrammarToken, GrammarTokens, GrammarVocab};
    struct Three;
    impl GrammarTokens for Three {
        fn vocab_size(&self) -> u32 {
            3
        }
        fn token(&self, _id: u32) -> GrammarToken<'_> {
            GrammarToken::Text(b"a")
        }
        fn encode(&self, text: &str) -> Vec<u32> {
            vec![0; text.len()]
        }
    }
    GrammarVocab::new(std::sync::Arc::new(Three), stop_token_ids)
}

/// A [`NoopWorker`] that keeps the stop tokens it is handed.
#[cfg(test)]
pub(crate) struct StopRecordingWorker(
    pub(crate) NoopWorker,
    pub(crate) std::sync::Arc<std::sync::Mutex<Vec<u32>>>,
);

#[cfg(test)]
impl Worker for StopRecordingWorker {
    fn init_device(&mut self) -> ExecutorResult<()> {
        self.0.init_device()
    }
    fn load_model(&mut self) -> ExecutorResult<()> {
        self.0.load_model()
    }
    fn initialize_cache(&mut self, gpu: usize, cpu: usize) -> ExecutorResult<()> {
        self.0.initialize_cache(gpu, cpu)
    }
    fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
        self.0.determine_available_memory()
    }
    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut ModelRunnerOutput,
    ) -> ExecutorResult<()> {
        self.0.execute_model(scheduler_output, out)
    }
    fn set_grammar_vocab(
        &mut self,
        vocab: Option<&scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    ) {
        *self.1.lock().unwrap() = vocab.map_or_else(Vec::new, |v| v.stops().all().to_vec());
    }
    fn shutdown(&mut self) {
        self.0.shutdown()
    }
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn local_rank(&self) -> usize {
        self.0.local_rank()
    }
    fn is_driver_worker(&self) -> bool {
        self.0.is_driver_worker()
    }
    fn sequence_state(&self) -> SequenceState {
        self.0.sequence_state()
    }
}
