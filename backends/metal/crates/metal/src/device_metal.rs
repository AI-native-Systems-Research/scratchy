// SPDX-License-Identifier: Apache-2.0
//! `GpuDevice` (metal arm).

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLDevice};

use crate::MetalAllocator;

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// Metal-side `GpuDevice`. Mirrors the cuda struct's role —
/// "everything kernel launches need" — at the Apple-silicon
/// equivalents (Device + CommandQueue + MetalAllocator).
pub struct GpuDevice {
    pub device: Arc<Device>,
    pub queue: CommandQueue,
    pub allocator: Arc<MetalAllocator>,
    /// Target-reactive prefill-bucket cap. The worker computes the largest
    /// bucket this device can afford (see `select_prefill_bucket`) and stashes
    /// it here AFTER `determine_available_memory` and BEFORE the first forward;
    /// the lazy `MetalWorkerPool::for_buckets` reads it to prune the compiled
    /// ladder so the activation arena matches the KV budget. `None` = keep all
    /// compiled buckets (no pruning).
    pub metal_bucket_max_m: Option<u32>,
    /// The KV addressing the workload's tapes run (spec-decode: chunked), which the lazy
    /// `MetalWorkerPool::for_buckets` picks its rung by.
    pub kv_addressing: crate::tape::lowered::KvAddressing,
    /// The most rows a decode or verify step brings — one a sequence of the serving engine's
    /// `max_num_seqs`, a verify step's drafts too — stashed by the worker once resolved: the rows the int8 decode split's
    /// partials are reserved for (`LoweredMetalTape::scratch_bytes`). `None`: a bucket's every
    /// row.
    pub max_decode_rows: Option<crate::tape::ids::DecodeRows>,
    /// The arena of a pool whose forwards this device's follow on its command buffer, which the
    /// lazy `MetalWorkerPool::for_buckets` builds this device's pool in (an MTP head's device: its
    /// target's). A host holds its guest's arena as a fact of its model, not of the device it
    /// shares with other models (`ScratchyWeights::metal_host`).
    pub host: Option<Arc<crate::interpreter::metal::HostArena>>,
    /// Whether this device's owner reads its logits on the host (a draft model's verify seed), so
    /// the lazy `MetalWorkerPool::for_buckets` keeps the terminal slots shared rather than sparse.
    pub terminal_reads: crate::interpreter::metal::TerminalReads,
    /// What a K-step chain on this device writes beside its forwards, made by its first chain
    /// ([`crate::chain_advance::ChainScratch::reserve`]); `None` before one.
    pub chain: Option<crate::chain_advance::ChainScratch>,
    /// The most one deferred step of this device's pool stages for its command buffer, stashed by
    /// the worker that defers them: each of the lazy pool's ring slot regions' room. None for a
    /// device whose steps are all waited for.
    pub deferred_staging: crate::interpreter::metal::StagingBound,
    /// How the forwards one `Onto` of this device's pool plays onto another's command buffer come
    /// (a head's passes over a step), stashed by the worker that plays them: what each of the
    /// lazy pool's onto regions holds. None for a device whose forwards commit their own.
    pub onto_plays: crate::interpreter::metal::OntoPlays,
}

impl GpuDevice {
    pub fn new(device: Arc<Device>, allocator: Arc<MetalAllocator>) -> Self {
        let queue = device
            .newCommandQueue()
            .expect("newCommandQueue returned nil");
        Self {
            device,
            queue,
            allocator,
            metal_bucket_max_m: None,
            kv_addressing: Default::default(),
            max_decode_rows: None,
            host: None,
            terminal_reads: Default::default(),
            chain: None,
            deferred_staging: Default::default(),
            onto_plays: Default::default(),
        }
    }

    /// Allocate device memory and upload host data into it — the
    /// backend-neutral analogue of the cuda `GpuDevice::alloc_gpu_tensor_from_host`.
    /// The vision tower uses this to upload its host-built inputs (pixels,
    /// `cu_seqlens`, the rope cos/sin tables, position ids). On metal the
    /// `MetalAllocator` arena is `StorageModeShared`, so the returned
    /// pointer is host-writable and the copy is a plain memcpy (no separate
    /// staging / stream). The allocator owns the arena, so the tensor's
    /// pointer stays valid for the device's lifetime.
    pub fn alloc_gpu_tensor_from_host(
        &mut self,
        shape: &[usize],
        dtype: scratchy_tensors::DType,
        data: &[u8],
    ) -> scratchy_tensors::GpuTensor {
        let numel: usize = shape.iter().product();
        let bytes = numel * dtype.size_bytes();
        debug_assert_eq!(
            data.len(),
            bytes,
            "host data length ({}) != tensor size ({})",
            data.len(),
            bytes
        );
        let ptr = self
            .allocator
            .alloc_uninit(bytes)
            .expect("MetalAllocator::alloc_uninit (vision upload)");
        // Safety: `ptr` is a fresh `bytes`-sized arena allocation (Shared
        // storage, host-writable); `data.len() == bytes` (asserted); the
        // arena outlives the returned tensor (owned by the allocator).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, bytes);
            scratchy_tensors::GpuTensor::new(ptr, shape, dtype)
        }
    }
}
