// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `chain_advance` — Phase 6 K-step chain primitive. Between iterations
//! of the draft K-step chain, advances per-req `positions`,
//! `slot_mapping`, and `seqused_k` in-place on the GPU so the next
//! iter's forward dispatches read the right values without a host
//! roundtrip. Encoded onto the SAME MTL4 compute encoder as the
//! adjacent forward dispatches; Metal's intra-encoder hazard tracking
//! serializes the write→read on the shared buffers. Baked per model with
//! its KV block size ([`crate::off_tape`]).

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLSize;

use crate::kernel_bindings::CHAIN_ADVANCE;
use crate::off_tape::{OffTapeKernels, OffTapePipeline};
use crate::shader_cache::Device;
use crate::stream::MetalStreamError;

pub struct ChainAdvanceKernel {
    pub pipeline: OffTapePipeline<CHAIN_ADVANCE>,
    /// Its bindings, bound again for each dispatch.
    table: crate::mtl4_dispatch::StepTable<CHAIN_ADVANCE>,
}

impl ChainAdvanceKernel {
    pub fn new(device: &Device, kernels: &OffTapeKernels) -> Result<Self, MetalStreamError> {
        Ok(Self {
            pipeline: OffTapePipeline::new(device, &kernels.chain_advance)?,
            table: crate::mtl4_dispatch::StepTable::new(device)
                .map_err(MetalStreamError::ArgumentTable)?,
        })
    }
}

/// Encode the chain-advance kernel onto an MTL4 compute encoder.
/// `bindings` are the addresses of:
///   index 0: positions     [num_reqs]  read+write u32
///   index 1: slot_mapping  [num_reqs]  write u32
///   index 2: seqused_k     [num_reqs]  write u32
///   index 3: block_table   [num_reqs * block_table_stride]  read u32
///   index 4: block_table_stride   constant uint
///   index 5: num_reqs             constant uint
///
/// A barrier is inserted before the dispatch so the previous iter's
/// argmax_dual_write (which wrote `runtime.input_ids`) is visible to
/// any reader, and so this dispatch's writes to `positions`/
/// `slot_mapping`/`seqused_k` happen-after any in-flight forward
/// dispatches that read them.
pub fn encode_chain_advance_into_mtl4(
    kernel: &mut ChainAdvanceKernel,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    bindings: &[u64; CHAIN_ADVANCE],
    num_reqs: u32,
) -> Result<(), MetalStreamError> {
    use objc2_metal::{MTL4CommandEncoder as _, MTL4VisibilityOptions, MTLStages};
    if num_reqs == 0 {
        return Err(MetalStreamError::ShaderCompilationFailed(
            "chain_advance encode: num_reqs=0".into(),
        ));
    }
    encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
        MTLStages::Dispatch,
        MTLStages::Dispatch,
        MTL4VisibilityOptions::Device,
    );
    // One threadgroup, num_reqs threads. K-step batches have
    // num_reqs <= max_num_seqs which is typically <= 256. Single
    // threadgroup is fine.
    let threadgroups = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    let threads_per_tg = MTLSize {
        width: num_reqs as usize,
        height: 1,
        depth: 1,
    };
    (kernel.table).dispatch(
        encoder,
        &kernel.pipeline,
        bindings,
        threadgroups,
        threads_per_tg,
    );
    Ok(())
}

/// What a K-step chain writes beside its forwards, kept by the device the chain runs on
/// ([`crate::GpuDevice::chain`]) and replaced only by a chain that needs more: each step's argmax,
/// a `u32` a row (step `i` at `i` times the chain's rows), and the chain's constants (its rows and
/// block-table stride). A chain is one blocking command buffer, so the next one writes them only
/// once the last is done.
pub struct ChainScratch {
    pub out: crate::residency::Pinned,
    pub consts: crate::residency::Pinned,
}

impl ChainScratch {
    /// The scratch in `slot`, replaced by one with room for the argmax of `steps` steps of `rows`
    /// rows (a `u32` each) if it has less (and the residency set committed with the new buffers in
    /// it).
    pub fn reserve<'a>(
        slot: &'a mut Option<Self>,
        device: &Device,
        residency: &crate::residency::MetalResidencySet,
        steps: std::num::NonZeroUsize,
        rows: crate::tape::ids::NumTokens,
    ) -> &'a Self {
        use objc2_metal::MTLBuffer as _;
        let out_bytes = steps.get() * rows.get() as usize * size_of::<u32>();
        if slot.as_ref().is_some_and(|s| s.out.length() < out_bytes) {
            *slot = None;
        }
        let mut made = false;
        let scratch = slot.get_or_insert_with(|| {
            made = true;
            let pin = |bytes| residency.pin(crate::mtl4_dispatch::shared_zeroed(device, bytes));
            Self {
                out: pin(out_bytes),
                consts: pin(2 * size_of::<u32>()),
            }
        });
        if made {
            residency.commit();
        }
        scratch
    }
}
