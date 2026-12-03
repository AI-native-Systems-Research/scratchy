// SPDX-License-Identifier: Apache-2.0

//! `select_rows` — a speculative step's inputs that depend on how many drafts the step before it
//! kept, picked on the device (`shaders/select_rows.metal`): the host lays the step out while that
//! one still runs, so it writes every outcome ([`Selection`]) and the device copies the one that
//! happened, at the head of the step's command buffer. Baked for a model that drafts
//! ([`crate::off_tape`]).

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer as _, MTLSize};

use crate::off_tape::{OffTapeKernels, OffTapePipeline};
use crate::shader_cache::Device;
use crate::stream::MetalStreamError;

/// The threads of an op's threadgroup, striding its words. The kernel takes them compiled in
/// ([`SelectRowsConstants`](crate::tape::kernel_constants::SelectRowsConstants)).
pub const SELECT_ROWS_THREADS: u32 = 64;

pub struct SelectRowsKernel {
    pub pipeline: OffTapePipeline,
}

impl SelectRowsKernel {
    /// `None` for a model that does not draft.
    pub fn new(
        device: &Device,
        kernels: &OffTapeKernels,
    ) -> Result<Option<Self>, MetalStreamError> {
        (kernels.select_rows.as_ref())
            .map(|k| {
                Ok(Self {
                    pipeline: OffTapePipeline::new(device, k)?,
                })
            })
            .transpose()
    }
}

/// One copy the device picks: `len` words of `source` from word `*selector · stride` — variants
/// `stride` words apart, overlapping where `stride < len`; stride 0, a plain copy — to `at` bytes
/// into `to`.
pub struct Selection {
    pub source: SelectFrom,
    pub stride: usize,
    pub len: usize,
    /// The variant's index: a `u32` `.1` bytes into `.0`, which an earlier command buffer wrote.
    pub selector: (crate::mtl4_dispatch::Buffer, usize),
    /// How many variants there are: the device clamps the selector to them, since a failed
    /// command buffer leaves a stale word there.
    pub variants: usize,
    pub to: SelectInto,
    pub at: usize,
}

/// What a [`Selection`] copies from.
pub enum SelectFrom {
    /// Every outcome, laid out by the host: staged with the step's inputs.
    Table(Vec<u32>),
    /// An earlier command buffer's output: `.1` bytes into `.0`.
    Device(crate::mtl4_dispatch::Buffer, usize),
}

/// Where a [`Selection`] lands.
pub enum SelectInto {
    /// A runtime input of the forward.
    Input(crate::interpreter::metal::DeviceInputInto),
    /// A buffer outside the runtime inputs that the forward's command buffer reads.
    Buffer(crate::mtl4_dispatch::Buffer),
}

/// The kernel's op, as `select_rows.metal` lays it out: the source by address, or (0) its table
/// `src_at` bytes into the staged region; the destination and selector by address.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SelectOp {
    pub src_at: u32,
    pub stride: u32,
    pub len: u32,
    pub variants: u32,
    pub src: u64,
    pub dst: u64,
    pub sel: u64,
}

impl SelectOp {
    /// `s`'s op: its table staged `src_at` bytes into the region (a device source has none).
    pub fn new(src_at: usize, s: &Selection, dst: u64) -> Self {
        let words = |n: usize| u32::try_from(n).expect("a selection fits u32 words");
        let src = match &s.source {
            SelectFrom::Table(_) => 0,
            SelectFrom::Device(buffer, at) => buffer.gpuAddress() + *at as u64,
        };
        Self {
            src_at: words(src_at),
            stride: words(s.stride),
            len: words(s.len),
            variants: words(s.variants.max(1)),
            src,
            dst,
            sel: s.selector.0.gpuAddress() + s.selector.1 as u64,
        }
    }

    /// The op's bytes, for the staged region.
    pub fn bytes(&self) -> [u8; size_of::<Self>()] {
        // SAFETY: `SelectOp` is `repr(C)` plain data with no padding bytes left uninitialized.
        unsafe { std::mem::transmute(*self) }
    }
}

/// Encode the ops at `ops` (in the staged region at `region`) onto `encoder`, behind a barrier on
/// the input writes before them; the forward's dispatches wait on them with the barrier after.
pub fn encode_select_rows(
    kernel: &crate::shader_cache::ComputePipelineState,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    device: &Device,
    (region, ops): (u64, u64),
    count: usize,
) {
    use objc2_metal::{
        MTL4CommandEncoder as _, MTL4ComputeCommandEncoder as _, MTL4VisibilityOptions, MTLStages,
    };
    encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
        MTLStages::Blit | MTLStages::Dispatch,
        MTLStages::Dispatch,
        MTL4VisibilityOptions::Device,
    );
    let table = crate::mtl4_dispatch::build_arg_table(device, &[(ops, 0), (region, 1)], region);
    encoder.setComputePipelineState(kernel);
    encoder.setArgumentTable(Some(&table));
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        size(count),
        size(SELECT_ROWS_THREADS as usize),
    );
}
