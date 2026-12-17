// SPDX-License-Identifier: Apache-2.0

//! `select_rows` — a speculative step's inputs that depend on how many drafts the step before it
//! kept, picked on the device (`shaders/select_rows.metal`): the host lays the step out while that
//! one still runs, so it writes every outcome ([`Selection`]) and the device copies the one that
//! happened, at the head of the step's command buffer. The same kernel copies what else the host
//! stages for a command buffer's head (`MetalWorkerPool`'s regions), and every byte an earlier
//! forward wrote on the device that a forward reads as its input: the one way the device writes a
//! forward's inputs. Baked for every model
//! ([`crate::off_tape`]); its pool builds it.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLSize;

use crate::kernel_bindings::SELECT_ROWS;
use crate::off_tape::OffTapePipeline;

/// A count of `u32` words: what the kernel copies in. Every byte run the device copies at a
/// command buffer's head is whole words — tokens, positions, slots and lengths are `u32`, and a
/// hidden or rope row is an even count of 2-byte elements — so a run's words are its bytes'.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Words(usize);

impl Words {
    /// `n` words.
    pub const fn new(n: usize) -> Self {
        Self(n)
    }

    /// The words of a run of `bytes` bytes: whole words, as every device-copied run is.
    pub const fn of_bytes(bytes: usize) -> Self {
        assert!(
            bytes.is_multiple_of(size_of::<u32>()),
            "a device-copied run is whole words"
        );
        Self(bytes / size_of::<u32>())
    }

    /// How many.
    pub const fn get(self) -> usize {
        self.0
    }

    /// Their bytes.
    pub const fn bytes(self) -> usize {
        self.0 * size_of::<u32>()
    }
}

/// The most words one op copies: a longer copy is cut into ops of this many, so a large run (a
/// prefill commit's captured hidden rows) spreads over as many threadgroups as a blit would use.
pub const CHUNK_WORDS: usize = 4096;

/// How the device picks a [`Selection`]'s variant, and where it lands: `len` words from word
/// `*selector · stride` of its source — variants `stride` words apart, overlapping where
/// `stride < len`; stride 0, a plain copy — to `at` bytes into `to`.
#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub stride: usize,
    pub len: usize,
    /// The variant's index: the GPU address of a `u32` an earlier command buffer wrote.
    pub selector: u64,
    /// How many variants there are: the device clamps the selector to them, since a failed
    /// command buffer leaves a stale word there.
    pub variants: usize,
    pub to: SelectInto,
    pub at: usize,
}

/// One copy the device picks ([`Pick`]), from its source.
#[derive(Clone, Debug)]
pub struct Selection {
    pub source: SelectFrom,
    pub pick: Pick,
}

/// What a [`Selection`] copies from.
#[derive(Clone, Debug)]
pub enum SelectFrom {
    /// Every outcome, laid out by the host: these words of its [`Selections`]' tables, staged
    /// with the step's inputs.
    Table(std::ops::Range<usize>),
    /// An earlier command buffer's output, at this GPU address.
    Device(u64),
}

/// Where a [`Selection`] lands.
#[derive(Clone, Copy, Debug)]
pub enum SelectInto {
    /// A runtime input of the forward.
    Input(crate::interpreter::metal::DeviceInputInto),
    /// A buffer outside the runtime inputs that the forward's command buffer reads, at this GPU
    /// address.
    Buffer(u64),
}

/// A step's selections, built in room kept from step to step: each table written in place, once,
/// into one run of words ([`Self::table`]), which the pool stages whole — no table of its own, no
/// list of its own, a step.
#[derive(Debug, Default)]
pub struct Selections {
    list: Vec<Selection>,
    words: Vec<u32>,
}

impl Selections {
    /// None, their room kept.
    pub fn clear(&mut self) {
        self.list.clear();
        self.words.clear();
    }

    /// A selection from a table of `words` words, which `fill` writes in place.
    pub fn table(&mut self, words: usize, fill: impl FnOnce(&mut [u32]), pick: Pick) {
        let start = self.words.len();
        self.words.resize(start + words, 0);
        fill(&mut self.words[start..]);
        self.list.push(Selection {
            source: SelectFrom::Table(start..start + words),
            pick,
        });
    }

    /// A selection from an earlier command buffer's output at GPU address `src`.
    pub fn device(&mut self, src: u64, pick: Pick) {
        self.list.push(Selection {
            source: SelectFrom::Device(src),
            pick,
        });
    }

    /// Them, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, Selection> {
        self.list.iter()
    }

    /// Every table's words, one after another.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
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
    /// `s`'s op: its table's words staged `src_at` bytes into the region (a device source has
    /// none).
    pub fn new(src_at: usize, s: &Selection, dst: u64) -> Self {
        let words = |n: usize| u32::try_from(n).expect("a selection fits u32 words");
        let src = match s.source {
            SelectFrom::Table(_) => 0,
            SelectFrom::Device(src) => src,
        };
        let pick = &s.pick;
        Self {
            src_at: words(src_at),
            stride: words(pick.stride),
            len: words(pick.len),
            variants: words(pick.variants.max(1)),
            src,
            dst,
            sel: pick.selector,
        }
    }

    /// Copy `len` words (at most [`CHUNK_WORDS`]) from GPU address `src`, an earlier forward's
    /// output, to `dst`: one variant, so the selector it reads (`src`, a word the step's residency
    /// holds) picks nothing.
    pub fn device(src: u64, len: usize, dst: u64) -> Self {
        debug_assert!(len <= CHUNK_WORDS, "a device copy's op is at most a chunk");
        Self {
            src_at: 0,
            stride: 0,
            len: len as u32,
            variants: 1,
            src,
            dst,
            sel: src,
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
