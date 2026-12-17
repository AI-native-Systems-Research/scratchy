// SPDX-License-Identifier: Apache-2.0

//! `select_rows` — a speculative step's inputs that depend on how many drafts the step before it
//! kept, picked on the device (`shaders/select_rows.metal`): the host lays the step out while that
//! one still runs, so it writes every outcome ([`Selection`]) and the device copies the one that
//! happened, at the head of the step's command buffer. The same kernel copies what else the host
//! stages for a command buffer's head (`MetalWorkerPool`'s regions). Baked for every model
//! ([`crate::off_tape`]); its pool builds it.

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer as _, MTLSize};

use crate::kernel_bindings::SELECT_ROWS;
use crate::off_tape::OffTapePipeline;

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

    /// Copy `words` words `src_at` bytes into the step's region to `dst`: one variant, so the
    /// selector it reads (`dst`, any word the step's residency holds) picks nothing.
    pub fn copy(src_at: usize, words: usize, dst: u64) -> Self {
        let n = |n: usize| u32::try_from(n).expect("a staged write fits u32 words");
        Self {
            src_at: n(src_at),
            stride: 0,
            len: n(words),
            variants: 1,
            src: 0,
            dst,
            sel: dst,
        }
    }

    /// Fill `words` words at `dst` with the word `src_at` bytes into the step's region: no
    /// variants, the kernel's broadcast.
    pub fn fill(src_at: usize, words: usize, dst: u64) -> Self {
        Self {
            variants: 0,
            ..Self::copy(src_at, words, dst)
        }
    }

    /// The op's bytes, for the staged region.
    pub fn bytes(&self) -> [u8; size_of::<Self>()] {
        // SAFETY: `SelectOp` is `repr(C)` plain data with no padding bytes left uninitialized.
        unsafe { std::mem::transmute(*self) }
    }
}

/// The kernel's argument table ([`crate::mtl4_dispatch::StepTable`]): kept with the staging its
/// region is in, one a staging slot, and bound again for each forward whose selections it runs.
/// Its bindings: its ops, and the staged region their tables sit in.
pub type SelectTable = crate::mtl4_dispatch::StepTable<SELECT_ROWS>;

/// Encode the ops at `ops` (in the staged region at `region`) onto `encoder` through `table`,
/// behind a barrier on the input writes before them; the forward's dispatches wait on them with
/// the barrier after.
pub fn encode_select_rows(
    kernel: &OffTapePipeline<SELECT_ROWS>,
    table: &mut SelectTable,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    (region, ops): (u64, u64),
    count: usize,
) {
    use objc2_metal::{MTL4CommandEncoder as _, MTL4VisibilityOptions, MTLStages};
    encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
        MTLStages::Blit | MTLStages::Dispatch,
        MTLStages::Dispatch,
        MTL4VisibilityOptions::Device,
    );
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    table.dispatch(encoder, kernel, &[ops, region], size(count), size(64));
}
