// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Thread-pool executor giving each worker a dedicated OS thread, so ranks
//! that block on one another (collectives) never share a thread.
//!
//! # Architecture
//!
//! ```text
//!   ThreadPoolExecutor
//!     ├── OS Thread (rank 0) ──► Worker
//!     └── OS Thread (rank 1) ──► Worker
//! ```
//!
//! The executor broadcasts scheduler outputs to all workers via channels,
//! and workers signal completion via response channels. Only the output
//! rank's result is returned to the engine.

use std::sync::Arc;

use scratchy_serving_engine::error::EngineResult;
use scratchy_serving_engine::executor::{Executor, StepOutput};
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;
use tracing::info;

use crate::error::ExecutorResult;
use crate::parallel::ResolvedParallelConfig;
use crate::worker::Worker;

// ---------------------------------------------------------------------------
// Worker handle (OS thread + channels)
// ---------------------------------------------------------------------------

/// Message sent from executor to worker thread.
enum Request {
    /// The step, and the output the rank answers it in: lent for the step, its box handed back.
    ExecuteModel(Arc<SchedulerOutput>, StepOutput),
    InitializeCache {
        num_gpu_blocks: usize,
        num_cpu_blocks: usize,
    },
    DetermineAvailableMemory,
    /// The serving tokenizer and the engine's stop tokens, for the worker's grammars
    /// (`Worker::set_grammar_vocab`).
    SetGrammarVocab(Option<scratchy_serving_engine::grammar_vocab::GrammarVocab>),
    CheckHealth,
    Shutdown,
}

/// Response from worker thread to executor.
enum Response {
    ModelOutput(ExecutorResult<()>, StepOutput),
    CacheInitialized(ExecutorResult<()>),
    AvailableMemory(ExecutorResult<usize>),
    GrammarVocabSet,
    HealthOk(ExecutorResult<()>),
    ShutdownAck,
}

struct WorkerThread {
    #[allow(dead_code)]
    rank: usize,
    is_output_rank: bool,
    tx: std::sync::mpsc::Sender<Request>,
    rx: std::sync::mpsc::Receiver<Response>,
    _handle: std::thread::JoinHandle<()>,
}

fn worker_loop(
    mut worker: Box<dyn Worker>,
    rx: std::sync::mpsc::Receiver<Request>,
    tx: std::sync::mpsc::Sender<Response>,
) {
    while let Ok(request) = rx.recv() {
        let response = match request {
            Request::ExecuteModel(sched_output, mut out) => {
                let result = worker.execute_model(&sched_output, &mut out);
                Response::ModelOutput(result, out)
            }
            Request::InitializeCache {
                num_gpu_blocks,
                num_cpu_blocks,
            } => {
                Response::CacheInitialized(worker.initialize_cache(num_gpu_blocks, num_cpu_blocks))
            }
            Request::DetermineAvailableMemory => {
                Response::AvailableMemory(worker.determine_available_memory())
            }
            Request::SetGrammarVocab(vocab) => {
                worker.set_grammar_vocab(vocab.as_ref());
                Response::GrammarVocabSet
            }
            Request::CheckHealth => Response::HealthOk(worker.check_health()),
            Request::Shutdown => {
                worker.shutdown();
                let _ = tx.send(Response::ShutdownAck);
                return;
            }
        };
        if tx.send(response).is_err() {
            return; // Executor dropped
        }
    }
}

// ---------------------------------------------------------------------------
// ThreadPoolExecutor
// ---------------------------------------------------------------------------

/// Multi-GPU executor using dedicated OS threads per worker.
///
/// Each worker runs on its own OS thread, so ranks run concurrently without
/// tokio scheduling issues.
pub struct ThreadPoolExecutor {
    workers: Vec<WorkerThread>,
    /// Each rank's output between steps: the output rank's, the box the step's own output was
    /// swapped out of; every other rank's, the one it answers into and the executor discards.
    /// Each is a twin of the first step's output ([`scratchy_serving_engine::executor::ModelRunnerOutput::twin`]).
    outputs: Vec<Option<StepOutput>>,
    #[allow(dead_code)]
    parallel_config: ResolvedParallelConfig,
    is_shutdown: bool,
}

impl ThreadPoolExecutor {
    /// Create a new thread-pool executor from pre-initialized workers.
    ///
    /// Workers are moved to dedicated OS threads. They must already have
    /// device init and model load completed.
    pub fn new(workers: Vec<Box<dyn Worker>>, parallel_config: ResolvedParallelConfig) -> Self {
        let output_rank = parallel_config.output_rank();

        let handles: Vec<WorkerThread> = workers
            .into_iter()
            .enumerate()
            .map(|(rank, worker)| {
                let (req_tx, req_rx) = std::sync::mpsc::channel();
                let (resp_tx, resp_rx) = std::sync::mpsc::channel();
                let handle = std::thread::Builder::new()
                    .name(format!("vllm-worker-{rank}"))
                    .spawn(move || worker_loop(worker, req_rx, resp_tx))
                    .expect("failed to spawn worker thread");

                WorkerThread {
                    rank,
                    is_output_rank: rank == output_rank,
                    tx: req_tx,
                    rx: resp_rx,
                    _handle: handle,
                }
            })
            .collect();

        info!(
            "ThreadPoolExecutor: spawned {} worker threads, output_rank={}",
            handles.len(),
            output_rank
        );

        Self {
            outputs: handles.iter().map(|_| None).collect(),
            workers: handles,
            parallel_config,
            is_shutdown: false,
        }
    }

    /// Broadcast a request to all workers and collect responses.
    fn broadcast(&self, make_request: impl Fn() -> Request) -> Vec<Response> {
        // Send to all workers.
        for w in &self.workers {
            let _ = w.tx.send(make_request());
        }
        // Collect responses (blocking — each worker responds in order).
        self.workers.iter().map(|w| w.rx.recv().unwrap()).collect()
    }
}

impl Executor for ThreadPoolExecutor {
    /// Every rank runs the step; the output rank's answer is the step's. Its output's box goes to
    /// that rank and back, swapped with a spare of the same room meanwhile: the output never moves.
    fn execute_model(
        &mut self,
        scheduler_output: &SchedulerOutput,
        out: &mut StepOutput,
    ) -> EngineResult<()> {
        let shared = Arc::new(scheduler_output.clone());
        for (w, held) in self.workers.iter().zip(&mut self.outputs) {
            let spare = held.take().unwrap_or_else(|| out.twin());
            let lent = match w.is_output_rank {
                true => std::mem::replace(out, spare),
                false => spare,
            };
            let _ = w.tx.send(Request::ExecuteModel(Arc::clone(&shared), lent));
        }
        let mut answer = Err(scratchy_serving_engine::error::EngineError::Executor(
            "no output rank".to_string(),
        ));
        for (w, held) in self.workers.iter().zip(&mut self.outputs) {
            let Response::ModelOutput(result, back) = w.rx.recv().unwrap() else {
                if w.is_output_rank {
                    answer = Err(scratchy_serving_engine::error::EngineError::Executor(
                        "unexpected response".to_string(),
                    ));
                }
                continue;
            };
            *held = Some(match w.is_output_rank {
                true => {
                    answer = result.map_err(|e| {
                        scratchy_serving_engine::error::EngineError::Executor(e.to_string())
                    });
                    std::mem::replace(out, back)
                }
                false => back,
            });
        }
        answer
    }

    fn max_concurrent_batches(&self) -> usize {
        self.parallel_config.pp_group.world_size
    }

    /// To every worker thread, each of which samples on its rank.
    fn set_grammar_vocab(
        &mut self,
        vocab: Option<&scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    ) {
        self.broadcast(|| Request::SetGrammarVocab(vocab.cloned()));
    }

    fn initialize_cache(
        &mut self,
        num_gpu_blocks: usize,
        num_cpu_blocks: usize,
    ) -> EngineResult<()> {
        let responses = self.broadcast(|| Request::InitializeCache {
            num_gpu_blocks,
            num_cpu_blocks,
        });
        for resp in responses {
            if let Response::CacheInitialized(Err(e)) = resp {
                return Err(scratchy_serving_engine::error::EngineError::Executor(
                    e.to_string(),
                ));
            }
        }
        Ok(())
    }

    fn determine_available_memory(&mut self) -> EngineResult<Vec<usize>> {
        let responses = self.broadcast(|| Request::DetermineAvailableMemory);
        let mut memories = Vec::with_capacity(responses.len());
        for resp in responses {
            match resp {
                Response::AvailableMemory(Ok(mem)) => memories.push(mem),
                Response::AvailableMemory(Err(e)) => {
                    return Err(scratchy_serving_engine::error::EngineError::Executor(
                        e.to_string(),
                    ));
                }
                _ => {
                    return Err(scratchy_serving_engine::error::EngineError::Executor(
                        "unexpected response".to_string(),
                    ));
                }
            }
        }
        Ok(memories)
    }

    fn check_health(&self) -> EngineResult<()> {
        // Send to all workers.
        for w in &self.workers {
            let _ = w.tx.send(Request::CheckHealth);
        }
        for w in &self.workers {
            match w.rx.recv().unwrap() {
                Response::HealthOk(Ok(())) => {}
                Response::HealthOk(Err(e)) => {
                    return Err(scratchy_serving_engine::error::EngineError::Executor(
                        e.to_string(),
                    ));
                }
                _ => {
                    return Err(scratchy_serving_engine::error::EngineError::Executor(
                        "unexpected response".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn sleep(&mut self, _level: u32) -> EngineResult<()> {
        Ok(()) // Not implemented for thread pool
    }

    fn wake_up(&mut self, _tags: Option<&[String]>) -> EngineResult<()> {
        Ok(()) // Not implemented for thread pool
    }

    fn is_sleeping(&self) -> bool {
        false
    }

    fn shutdown(&mut self) {
        if self.is_shutdown {
            return;
        }
        info!(
            "ThreadPoolExecutor: shutting down {} workers",
            self.workers.len()
        );
        for w in &self.workers {
            let _ = w.tx.send(Request::Shutdown);
        }
        // Wait for acks.
        for w in &self.workers {
            let _ = w.rx.recv();
        }
        self.is_shutdown = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{NoopWorker, StopRecordingWorker};

    /// The engine's stop tokens reach every worker thread, each of which samples on its rank.
    #[test]
    fn the_stop_tokens_reach_every_worker_thread() {
        let handed: Vec<_> = (0..2)
            .map(|_| std::sync::Arc::new(std::sync::Mutex::new(Vec::new())))
            .collect();
        let workers = (handed.iter())
            .map(|h| {
                let worker = NoopWorker::with_defaults(16 * 1024 * 1024);
                Box::new(StopRecordingWorker(worker, h.clone())) as Box<dyn Worker>
            })
            .collect();
        let mut exec =
            ThreadPoolExecutor::new(workers, ResolvedParallelConfig::tensor_parallel(2, 0));
        exec.set_grammar_vocab(crate::worker::test_grammar_vocab(&[2, 0]).as_ref());
        for h in &handed {
            assert_eq!(*h.lock().unwrap(), [2, 0]);
        }
        exec.shutdown();
    }
}
