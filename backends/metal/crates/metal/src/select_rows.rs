// SPDX-License-Identifier: Apache-2.0

//! `select_rows` — a speculative step's inputs that depend on how many drafts the step before it
//! kept, picked on the device (`shaders/select_rows.metal`): the host lays the step out while that
//! one still runs, so it writes every outcome ([`Selection`]) and the device copies the one that
//! happened, at the head of the step's command buffer. The same kernel copies what else the host
//! stages for a command buffer's head (`MetalWorkerPool`'s regions), and every byte an earlier
//! forward wrote on the device that a forward reads as its input: the one way the device writes a
//! forward's inputs. Baked for every model
//! ([`crate::off_tape`]); its pool builds it.

use objc2::Message as _;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLSize};

use crate::kernel_bindings::SELECT_ROWS;
use crate::off_tape::OffTapePipeline;

/// A count of `u32` words: what the kernel copies in. Every byte run the device copies at a
/// command buffer's head is whole words — tokens, positions, slots and lengths are `u32`, and a
/// hidden or rope row is an even count of 2-byte elements — so a run's words are its bytes'.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Words(usize);

impl Words {
    /// `n` words.
    pub(crate) const fn new(n: usize) -> Self {
        Self(n)
    }

    /// The words of a run of `bytes` bytes: whole words, as every device-copied run is.
    pub(crate) const fn of_bytes(bytes: usize) -> Self {
        assert!(
            bytes.is_multiple_of(size_of::<u32>()),
            "a device-copied run is whole words"
        );
        Self(bytes / size_of::<u32>())
    }

    /// How many.
    pub(crate) const fn get(self) -> usize {
        self.0
    }

    /// Their bytes.
    pub(crate) const fn bytes(self) -> usize {
        self.0 * size_of::<u32>()
    }
}

impl From<usize> for Words {
    fn from(n: usize) -> Self {
        Self(n)
    }
}

/// A byte offset into a buffer: where a [`DeviceSpan`] starts, or a [`Pick`] lands. Bytes, where
/// a pick's stride and length are [`Words`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteAt(usize);

impl From<usize> for ByteAt {
    fn from(at: usize) -> Self {
        Self(at)
    }
}

/// How many variants a [`Pick`] picks among: the device clamps its selector to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variants(usize);

impl From<usize> for Variants {
    fn from(n: usize) -> Self {
        Self(n)
    }
}

/// The most words one op copies: a longer copy is cut into ops of this many ([`Chunk`]), so a
/// large run (a prefill commit's captured hidden rows) spreads over as many threadgroups as a blit
/// would use.
pub const CHUNK_WORDS: usize = 4096;

/// A run of whole words inside a device buffer, which it holds: what a device copy reads or lands
/// on, and what a selection picks from or by. Minted only inside its buffer ([`Self::new`]): every
/// address the device copies through lies in the buffer it names, which lives while the span
/// does; its address leaves only into an op of this module.
#[derive(Clone, Debug)]
pub struct DeviceSpan {
    buffer: crate::mtl4_dispatch::Buffer,
    at: usize,
    words: Words,
}

impl DeviceSpan {
    /// `words` words `at` bytes into `buffer`, which holds them.
    pub fn new(buffer: &ProtocolObject<dyn MTLBuffer>, at: ByteAt, words: Words) -> Self {
        let ByteAt(at) = at;
        assert!(
            at + words.bytes() <= buffer.length(),
            "a span lies inside its buffer"
        );
        Self {
            buffer: buffer.retain(),
            at,
            words,
        }
    }

    /// The one word `at` bytes into `buffer`.
    pub fn word(buffer: &ProtocolObject<dyn MTLBuffer>, at: ByteAt) -> Self {
        Self::new(buffer, at, Words::new(1))
    }

    /// Its words.
    pub fn words(&self) -> Words {
        self.words
    }

    /// The buffer it lies in.
    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// Its first word's GPU address.
    fn address(&self) -> u64 {
        self.buffer.gpuAddress() + self.at as u64
    }
}

/// One op's share of a device copy: at most [`CHUNK_WORDS`] words from word `from` of the copy,
/// minted only by cutting a copy into them ([`SelectOp::copies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chunk {
    from: usize,
    len: u32,
}

impl Words {
    /// Its chunks, back to back: each [`CHUNK_WORDS`] words, the last a part.
    fn chunks(self) -> impl Iterator<Item = Chunk> {
        (0..self.0).step_by(CHUNK_WORDS).map(move |from| Chunk {
            from,
            len: CHUNK_WORDS.min(self.0 - from) as u32,
        })
    }
}

/// How the device picks a [`Selection`]'s variant, and where it lands: `len` words from word
/// `*selector · stride` of its source — variants `stride` words apart, overlapping where
/// `stride < len`; stride 0, a plain copy — to `at` bytes into `to`.
#[derive(Clone, Debug)]
pub struct Pick {
    pub stride: Words,
    pub len: Words,
    /// The variant's index: a `u32` an earlier command buffer wrote.
    pub selector: DeviceSpan,
    /// How many variants there are: the device clamps the selector to them, since a failed
    /// command buffer leaves a stale word there.
    pub variants: Variants,
    pub to: SelectInto,
    pub at: ByteAt,
}

impl Pick {
    /// The words its variants span in its source: the last's end.
    fn extent(&self) -> Words {
        Words::new((self.variants.0.max(1) - 1) * self.stride.0 + self.len.0)
    }
}

/// One copy the device picks ([`Pick`]), from its source.
#[derive(Clone, Debug)]
pub struct Selection {
    pub source: SelectFrom,
    pub pick: Pick,
}

impl Selection {
    /// Where it lands in `to`, the buffer its [`Pick::to`] names: its `len` words `at` bytes in.
    pub fn lands(&self, to: &ProtocolObject<dyn MTLBuffer>) -> DeviceSpan {
        DeviceSpan::new(to, self.pick.at, self.pick.len)
    }
}

/// What a [`Selection`] copies from.
#[derive(Clone, Debug)]
pub enum SelectFrom {
    /// Every outcome, laid out by the host: these words of its [`Selections`]' tables, staged
    /// with the step's inputs.
    Table(std::ops::Range<usize>),
    /// An earlier command buffer's output: every variant of it.
    Device(DeviceSpan),
}

/// Where a [`Selection`] lands.
#[derive(Clone, Debug)]
pub enum SelectInto {
    /// A runtime input of the forward.
    Input(crate::interpreter::metal::DeviceInputInto),
    /// A buffer outside the runtime inputs that the forward's command buffer reads.
    Buffer(crate::mtl4_dispatch::Buffer),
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

    /// A selection from a table of its pick's variants' words ([`Pick::extent`]), which `fill`
    /// writes in place: a table holds every variant its pick can read, by construction.
    pub fn table(&mut self, fill: impl FnOnce(&mut [u32]), pick: Pick) {
        let start = self.words.len();
        let words = pick.extent().get();
        self.words.resize(start + words, 0);
        fill(&mut self.words[start..]);
        self.list.push(Selection {
            source: SelectFrom::Table(start..start + words),
            pick,
        });
    }

    /// A selection from an earlier command buffer's output, `at` bytes into `src`: its variants'
    /// words there ([`DeviceSpan`]).
    pub fn device(&mut self, src: &ProtocolObject<dyn MTLBuffer>, at: ByteAt, pick: Pick) {
        self.list.push(Selection {
            source: SelectFrom::Device(DeviceSpan::new(src, at, pick.extent())),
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
    /// `s`'s op, landing on `dst` ([`Selection::lands`]): its table's words staged `src_at` bytes
    /// into the region (a device source has none).
    pub fn new(src_at: usize, s: &Selection, dst: &DeviceSpan) -> Self {
        let words = |n: usize| u32::try_from(n).expect("a selection fits u32 words");
        let src = match &s.source {
            SelectFrom::Table(_) => 0,
            SelectFrom::Device(src) => src.address(),
        };
        let pick = &s.pick;
        Self {
            src_at: words(src_at),
            stride: words(pick.stride.0),
            len: words(dst.words.get()),
            variants: words(pick.variants.0.max(1)),
            src,
            dst: dst.address(),
            sel: pick.selector.address(),
        }
    }

    /// The ops copying all of `src`, an earlier forward's output, `at` bytes into `to`: one a
    /// [`Chunk`], so a long run spreads over as many threadgroups.
    pub(crate) fn copies(
        src: &DeviceSpan,
        to: &ProtocolObject<dyn MTLBuffer>,
        at: usize,
    ) -> impl Iterator<Item = Self> + use<> {
        let dst = DeviceSpan::new(to, ByteAt(at), src.words).address();
        let src_at = src.address();
        src.words
            .chunks()
            .map(move |c| Self::device(src_at, c, dst))
    }

    /// Copy chunk `c` of a copy from GPU address `src` to `dst`: one variant, so the selector it
    /// reads (`src`, a word the step's residency holds) picks nothing.
    fn device(src: u64, c: Chunk, dst: u64) -> Self {
        let at = (c.from * size_of::<u32>()) as u64;
        Self {
            src_at: 0,
            stride: 0,
            len: c.len,
            variants: 1,
            src: src + at,
            dst: dst + at,
            sel: src + at,
        }
    }

    /// Copy `dst`'s words from `src_at` bytes into the step's region onto it: one variant, so the
    /// selector it reads (`dst`'s first word, which the step's residency holds) picks nothing.
    pub(crate) fn copy(src_at: usize, dst: &DeviceSpan) -> Self {
        let n = |n: usize| u32::try_from(n).expect("a staged write fits u32 words");
        let at = dst.address();
        Self {
            src_at: n(src_at),
            stride: 0,
            len: n(dst.words.get()),
            variants: 1,
            src: 0,
            dst: at,
            sel: at,
        }
    }

    /// Fill `dst`'s words with the word `src_at` bytes into the step's region: no variants, the
    /// kernel's broadcast.
    pub(crate) fn fill(src_at: usize, dst: &DeviceSpan) -> Self {
        Self {
            variants: 0,
            ..Self::copy(src_at, dst)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A device copy longer than an op copies is cut into ops of [`CHUNK_WORDS`] words, back to
    /// back, its last a part: every word copied once, from where it sits to where it lands, and
    /// none picking a variant.
    #[test]
    fn a_long_device_copy_is_cut_into_chunk_ops() {
        let Some(di) = crate::device::detect_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let words = 2 * CHUNK_WORDS + 3;
        let src = crate::mtl4_dispatch::shared_zeroed(&di.device, 4 * (words + 1));
        let dst = crate::mtl4_dispatch::shared_zeroed(&di.device, 4 * (words + 2));
        let span = DeviceSpan::new(&src, ByteAt(4), Words::new(words));
        let ops: Vec<(u64, u32, u64)> = (SelectOp::copies(&span, &dst, 8))
            .map(|o| (o.src, o.len, o.dst))
            .collect();
        let (from, to) = (src.gpuAddress() + 4, dst.gpuAddress() + 8);
        let chunk = (CHUNK_WORDS * 4) as u64;
        assert_eq!(
            ops,
            [
                (from, CHUNK_WORDS as u32, to),
                (from + chunk, CHUNK_WORDS as u32, to + chunk),
                (from + 2 * chunk, 3, to + 2 * chunk),
            ]
        );
        assert!(
            (SelectOp::copies(&span, &dst, 8)).all(|o| o.variants == 1 && o.sel == o.src),
            "a device copy picks nothing"
        );
    }
}
