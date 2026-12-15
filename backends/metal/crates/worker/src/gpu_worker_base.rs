// SPDX-License-Identifier: Apache-2.0
//! Shared GPU worker utilities.
//!
//! Common logic used by the GPU-based `Worker` implementations (MetalWorker):
//! memory estimation. scratchy-forward-compiler owns model construction,
//! including its own HF-config parsing.
//!
//! Mirrors Python vLLM's `Worker` class which handles shared GPU plumbing
//! while delegating model-specific execution to `GPUModelRunner`.

// ---------------------------------------------------------------------------
// Model path resolution is `worker_factory::resolve_model_path`; `scratchy-serving-api`
// and the worker `load_model` bodies all call it directly.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Memory estimation helpers
// ---------------------------------------------------------------------------

/// Compute available bytes for KV cache given GPU memory profile data.
///
/// Matches Python vLLM's computation:
///   available = total * utilization - weights_and_overhead - peak_activations - redundancy
pub fn compute_available_kv_bytes(
    total_memory: usize,
    weights_and_overhead: usize,
    peak_activations: usize,
    gpu_memory_utilization: f64,
) -> usize {
    let redundancy_buffer: usize = 150 * 1024 * 1024; // 150 MiB
    let non_kv_cache = weights_and_overhead + peak_activations + redundancy_buffer;
    let requested = (total_memory as f64 * gpu_memory_utilization) as usize;
    requested.saturating_sub(non_kv_cache)
}
