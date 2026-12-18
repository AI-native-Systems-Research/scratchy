// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `argmax` — greedy-sample MSL kernel + Rust dispatcher, baked per model
//! ([`crate::off_tape`]).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions, MTLSize};

use crate::kernel_bindings::{ARGMAX, ARGMAX_DUAL_WRITE};
use crate::mtl4_dispatch::StepTable;
use crate::off_tape::{OffTapeKernels, OffTapePipeline};
use crate::stream::MetalStreamError;

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;

pub const ARGMAX_DEFAULT_TG_SIZE: usize = 1024;

pub struct ArgmaxKernels {
    pub argmax: OffTapePipeline<ARGMAX>,
    /// Phase 6 dual-write variant: writes the argmax to BOTH the
    /// per-iter output buffer (host-visible draft target) AND a
    /// second buffer (the next K-step iter's `runtime.input_ids`).
    /// Encoded into the same MTL4 compute encoder as the forward; the
    /// next iter's embed kernel reads from `next_in` and Metal's
    /// intra-encoder write→read hazard tracking serializes them.
    pub dual_write: OffTapePipeline<ARGMAX_DUAL_WRITE>,
    /// Each kernel's bindings, bound again for each dispatch ([`StepTable`]).
    argmax_table: StepTable<ARGMAX>,
    dual_write_table: StepTable<ARGMAX_DUAL_WRITE>,
}

impl ArgmaxKernels {
    pub fn new(device: &Device, kernels: &OffTapeKernels) -> Result<Self, MetalStreamError> {
        Ok(Self {
            argmax: OffTapePipeline::new(device, &kernels.argmax)?,
            dual_write: OffTapePipeline::new(device, &kernels.argmax_dual_write)?,
            argmax_table: StepTable::new(device).map_err(MetalStreamError::ArgumentTable)?,
            dual_write_table: StepTable::new(device).map_err(MetalStreamError::ArgumentTable)?,
        })
    }
}

/// MTL4 encoder-tail argmax dispatcher.
///
/// Encodes `setComputePipelineState` + `setArgumentTable` +
/// `dispatchThreadgroups` onto a caller-supplied
/// [`MTL4ComputeCommandEncoder`]. The caller is responsible for
/// encoder/CB/queue lifecycle (typically the same encoder being used
/// to encode the model forward — append argmax as the tail of the
/// forward CB so they share one commit and one host wait).
///
/// `bindings`, in order:
/// - index 0: logits GPU address
/// - index 1: output GPU address
/// - index 2: 4-byte address holding `batch` (u32)
pub fn encode_argmax_into_mtl4(
    kernels: &mut ArgmaxKernels,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    bindings: &[u64; ARGMAX],
    batch: u32,
) -> Result<(), MetalStreamError> {
    let groups = argmax_groups(encoder, batch, "argmax")?;
    let ArgmaxKernels {
        argmax,
        argmax_table,
        ..
    } = kernels;
    argmax_table.dispatch(encoder, argmax, bindings, groups, argmax_threads());
    Ok(())
}

/// Phase 6 dual-write argmax — writes argmax to TWO buffers in one
/// dispatch. Bindings (must match `argmax_dual_write` in
/// `shaders/argmax.metal`):
///   index 0: logits      (read)
///   index 1: output      (write — host-visible draft buffer)
///   index 2: batch       (read const u32)
///   index 3: next_in     (write — next iter's input_ids buffer)
pub fn encode_argmax_dual_write_into_mtl4(
    kernels: &mut ArgmaxKernels,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    bindings: &[u64; ARGMAX_DUAL_WRITE],
    batch: u32,
) -> Result<(), MetalStreamError> {
    let groups = argmax_groups(encoder, batch, "argmax_dual_write")?;
    let ArgmaxKernels {
        dual_write,
        dual_write_table,
        ..
    } = kernels;
    dual_write_table.dispatch(encoder, dual_write, bindings, groups, argmax_threads());
    Ok(())
}

/// The argmax's threadgroup: one a row.
fn argmax_threads() -> MTLSize {
    MTLSize {
        width: ARGMAX_DEFAULT_TG_SIZE,
        height: 1,
        depth: 1,
    }
}

/// An argmax's `batch` threadgroups, behind a barrier on everything before it on `encoder`.
fn argmax_groups(
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    batch: u32,
    name: &'static str,
) -> Result<MTLSize, MetalStreamError> {
    use objc2_metal::{MTL4CommandEncoder as _, MTL4VisibilityOptions, MTLStages};
    // `barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions`
    // is on the `MTL4CommandEncoder` super-trait; the `as _`
    // import above brings it into scope on the
    // `&ProtocolObject<dyn MTL4ComputeCommandEncoder>` we received.
    if batch == 0 {
        return Err(MetalStreamError::ShaderCompilationFailed(format!(
            "{name} encode: batch=0"
        )));
    }
    // **Barrier before argmax** — this kernel reads the lm_head output
    // (the forward encoder's last write). MTL4 compute encoders do
    // NOT auto-serialize same-encoder dispatches; without this
    // barrier argmax can fire concurrently with the forward's tail
    // dispatches and read stale logits. Pre-fusion (when argmax ran
    // on a separate command buffer with host wait) the host
    // wait_until_completed acted as the barrier; once argmax was
    // fused onto the forward encoder
    // (`scratchy-serving-worker::gpu_worker::execute_model` followup hook),
    // the implicit cross-CB sync was lost and the race surfaced as
    // wrong first tokens for any forward whose tail writes target
    // the lm_head output slot — most visibly the lm_head slice
    // (`put_sampled_rows_back`) at single-seq prefill.
    //
    // `Device` visibility (cache-coherent): the forward's last
    // store may live in L2 only; argmax loads from `device` address
    // space and needs the store visible. Unlike the worker's
    // intra-tape barriers (execution-only `None` wins there), argmax
    // always needs Device because it crosses the implicit
    // producer/consumer boundary the worker's intra-tape
    // `barrier_before` flags don't model.
    encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
        MTLStages::Dispatch,
        MTLStages::Dispatch,
        MTL4VisibilityOptions::Device,
    );
    Ok(MTLSize {
        width: batch as usize,
        height: 1,
        depth: 1,
    })
}

/// Tiny helper: stage `data` into a fresh `StorageModeShared` buffer.
pub fn upload_shared_buffer<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    let nbytes = std::mem::size_of_val(data);
    let buffer = device
        .newBufferWithLength_options(nbytes.max(1), MTLResourceOptions::StorageModeShared)
        .expect("upload_shared_buffer");
    if nbytes > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buffer.contents().as_ptr() as *mut u8,
                nbytes,
            );
        }
    }
    buffer
}

/// One step's greedy argmax: its output, a token per sampled row, and the row count it reads.
/// Made with room for a step's rows ([`Self::free`]), which hold its sampled rows: a token span of
/// one ([`crate::select_rows::DeviceSpan::token`]) is minted from nothing else.
pub struct ArgmaxSlot {
    out: crate::residency::Pinned,
    consts: crate::residency::Pinned,
}

// SAFETY: the markers objc2's buffers lack. The host reads `out` only once the step that writes it
// is done (`InFlight::wait`), and writes `consts` only while no step reads it.
unsafe impl Send for ArgmaxSlot {}
unsafe impl Sync for ArgmaxSlot {}

impl ArgmaxSlot {
    /// One of `slots` nothing else holds, with room for a token a row of a step of `rows` — grown,
    /// or added, if none has.
    pub fn free(
        slots: &mut Vec<std::sync::Arc<Self>>,
        device: &crate::mtl4_dispatch::Device,
        residency: &crate::residency::MetalResidencySet,
        rows: crate::tape::ids::NumTokens,
    ) -> std::sync::Arc<Self> {
        let bytes = (rows.0 as usize).max(1) * size_of::<u32>();
        let free = slots
            .iter()
            .position(|s| std::sync::Arc::strong_count(s) == 1);
        if let Some(i) = free.filter(|&i| slots[i].out.length() >= bytes) {
            return std::sync::Arc::clone(&slots[i]);
        }
        let pin = |bytes| residency.pin(crate::mtl4_dispatch::shared_zeroed(device, bytes));
        let slot = std::sync::Arc::new(Self {
            out: pin(bytes),
            consts: pin(size_of::<u32>()),
        });
        match free {
            Some(i) => slots[i] = std::sync::Arc::clone(&slot),
            None => slots.push(std::sync::Arc::clone(&slot)),
        }
        residency.commit();
        slot
    }

    /// Its output: a token a sampled row.
    pub fn out(&self) -> &Buffer {
        &self.out
    }

    /// The row count its argmax reads.
    pub fn consts(&self) -> &Buffer {
        &self.consts
    }
}
