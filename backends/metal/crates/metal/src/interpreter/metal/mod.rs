// SPDX-License-Identifier: Apache-2.0
//! Metal interpreter — Phase 5.A surface.
//!
//! Public API at this phase is the [`lower`] function that translates
//! one bucket's `Instruction<W>` tape into a buffer-pointer-free
//! [`LoweredMetalTape`]. Worker pool / pipeline cache / `forward()`
//! land in subsequent sub-phases.

pub mod bucket;
pub mod continuation_witness;
pub mod ids;
pub mod kernel_bindings;
pub mod kernel_constants;
pub mod kernel_identity;
pub mod lowered;
pub mod pipelines;

pub mod forward;
pub mod mtl4;
pub mod pool;
pub mod runtime;
pub mod worker;

/// Re-export of `crate::quantized::ScaleDtype` so the
/// macro-emitted `impl CanonicalParams for Weights` block can name it
/// without per-arch crates pulling `scratchy-target-metal` directly.
/// Mirrors the [`MetalDtype`] re-export above.
pub use crate::quantized::ScaleDtype;
pub use ids::{
    ArenaSlotIdx, BindingIdx, BucketM, ConstSlot, LayerId, LogicalBlockIdx, NumTokens,
    PhysicalBlockIdx, QTokenIdx, SeqIdx, SlotInBlock,
};
pub use lowered::{
    Binding, DispatchShape, GemmDims, KernelId, LoweredCommand, LoweredMetalTape, LoweringError,
    MetalDtype, RuntimeBindingKind, WeightTensor,
};
pub use pipelines::{GEMV_ROWS, PipelineLookupError, SpecializedPipelines};

/// Reactive (chunked) KV pool granularity — re-exported single source
/// of truth so the worker (chunk-pool sizing) and the lowering
/// (the baked chunk-table constant) share one value. See
/// [`crate::BLOCKS_PER_CHUNK`].
pub use crate::BLOCKS_PER_CHUNK;
pub use bucket::{BakedBucket, BakedBuckets, Buckets, Door, Fits, Picked, bucket, bucket_row};
pub use forward::{
    Deferral, DeviceInput, DeviceInputInto, DraftInputs, ForwardError, ForwardInputs, ForwardReads,
    ForwardRows, GpuSpan, InFlight, KvSlots, MmDstRows, MropeTable, Positions, RopeRows,
    StepInputs, StepTokens, TokenInputs, TokenStride, last_gpu_span,
};
pub use pool::{
    FoldBand, ForwardsOnto, MetalBucketSpec, MetalRungs, MetalWorkerPool, Onto,
    PROMPT_SCORING_ROWS, PickedRung, PoolBuildError, PooledWorker, RowsOut, RuntimeFactory, SetIx,
    TargetRows, WorkerGuard, device_class, host_guest, onto_staging_bytes, pick_rung,
    ring_staging_bytes, target_rows,
};
pub use runtime::{
    BlockTable, DraftBindings, DraftInputBuffers, DraftRuntimeBuffers, DrafterInputs, HeldBytes,
    Input, InputSet, InputSetLayout, InputSets, InputTables, KvGroups, LiveBlocks, NoSlot,
    OntoPlays, OntoSets, Padding, PerSet, RingSets, RuntimeBindings, SetRole, StagingBound, Zero,
};
pub(crate) use runtime::{Covered, Put};
pub use worker::{
    Activation, ArenaLayout, ArenaRanks, ArenaRole, ArenaShare, BindSources, BoundBuffer,
    BucketBaking, BucketStep, ByRank, GuestArena, HostArena, HostPart, Hosting, MetalWorker, Rank,
    RankedSlots, Slot, SourceTable, SparsePlan, TerminalReads, WorkerError,
};

// Centralized type aliases for the objc2-metal `Retained` wrapper
// types so per-model crates whose macro expansion emits e.g.
// resident-pool code can name `Buffer` / `Device`
// without hand-spelling `Retained<ProtocolObject<dyn MTLBuffer>>` at
// each call site. Per-arch crates already depend on `scratchy-forward-compiler`,
// so all macro-emitted paths route through this crate.
#[doc(hidden)]
pub mod __re {
    use ::objc2::rc::Retained;
    use ::objc2::runtime::ProtocolObject;
    pub use ::objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice,
        MTLFunction, MTLLibrary, MTLPipelineOption, MTLResourceOptions, MTLSize,
    };
    // MTL4 surfaces re-exported for the side-by-side path.
    // All four are optional
    // at runtime: `MetalWorkerPool::new` probes
    // `device.newMTL4CommandQueue()` once and stores the result.
    pub use ::objc2_metal::{
        MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
        MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4CounterHeap, MTL4CounterHeapDescriptor,
        MTL4CounterHeapType, MTL4TimestampGranularity, MTL4TimestampHeapEntry, MTLEvent,
        MTLSharedEvent,
    };
    pub type Mtl4CounterHeap = Retained<ProtocolObject<dyn MTL4CounterHeap>>;
    pub type Mtl4Queue = Retained<ProtocolObject<dyn MTL4CommandQueue>>;
    pub type Mtl4Allocator = Retained<ProtocolObject<dyn MTL4CommandAllocator>>;
    pub type Mtl4CommandBuffer = Retained<ProtocolObject<dyn MTL4CommandBuffer>>;
    pub type Mtl4ComputeEncoder = Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>;
    pub type Mtl4ArgTable = Retained<ProtocolObject<dyn MTL4ArgumentTable>>;
    pub type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;
    pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
    pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
    pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
    pub type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
    pub type CommandBufferRef = ProtocolObject<dyn MTLCommandBuffer>;
    pub type ComputePipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
    pub type ComputeCommandEncoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
    pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
}
