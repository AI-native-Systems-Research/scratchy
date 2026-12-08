//! The bake's packed device images, decoded — the load half of the metal AOT precedent
//! (`backends/metal/crates/metal/src/tape/lowered.rs`, `BakedMetallib::decompress`): the dictionary is
//! digested once and shared by every frame of its build, each frame decompresses to its baked
//! length, and a mismatch names both numbers.
//!
//! The bytes live as data in `scratchy-spyre-bundle` ([`BakedImages`]): one blob of frames, one
//! dictionary, one row table, `include_bytes!`'d by the macro. Decoding is card-runtime behavior,
//! so it lives here — the bundle crate is a leaf both ends of the pipeline name, and neither end
//! owns a decoder.

use scratchy_spyre_bundle::BakedImages;
use std::collections::HashMap;
use std::sync::Mutex;
use zstd::zstd_safe::{DCtx, InBuffer, OutBuffer, ResetDirective};

/// One prepared dictionary per `BakedImages` static, keyed by the dictionary's address: a `static`
/// outlives the process, so its address is its identity. Leaked once, shared by every frame of that
/// build — metal's `BakedDictionary` holds the same one-digest-per-build behind its `OnceLock`,
/// keyed the only way a leaf-of-bytes table can offer.
static DICTS: Mutex<Option<HashMap<usize, &'static zstd::dict::DecoderDictionary<'static>>>> =
    Mutex::new(None);

/// The dictionary `bytes` name, prepared for decoding. First use digests it; every later frame of
/// the same build shares it.
fn prepared(bytes: &'static [u8]) -> &'static zstd::dict::DecoderDictionary<'static> {
    let mut dicts = DICTS
        .lock()
        .expect("the baked-image dictionary table is not poisoned");
    dicts
        .get_or_insert_with(HashMap::new)
        .entry(bytes.as_ptr() as usize)
        .or_insert_with(|| Box::leak(Box::new(zstd::dict::DecoderDictionary::copy(bytes))))
}

/// The image at `row`, decompressed whole — one [`Frame::fill`] of its baked length.
pub fn decompress(images: &'static BakedImages, row: u32) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0u8; images.frames[row as usize].len as usize];
    FrameDecoder::new().frame(images, row)?.fill(&mut bytes)?;
    Ok(bytes)
}

/// ⭐ ONE DECODER CONTEXT FOR EVERY FRAME ITS OWNER DECODES — reset per frame, so its window
/// buffers are allocated once and every later frame decodes with no allocation.
pub struct FrameDecoder(DCtx<'static>);

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self(DCtx::create())
    }

    /// The image at `row`, its bytes handed out in order by [`Frame::fill`]. The row and its table
    /// are both generated facts — the emission's interner mints them together — so a row past the
    /// table is unconstructible and indexes directly.
    pub fn frame(&mut self, images: &'static BakedImages, row: u32) -> Result<Frame<'_>, String> {
        let frame = &images.frames[row as usize];
        let from = frame.offset as usize;
        let to = from + frame.frame_len as usize;
        self.0
            .reset(ResetDirective::SessionOnly)
            .map_err(|c| zstd_error(row, c))?;
        self.0
            .ref_ddict(prepared(images.dictionary).as_ddict())
            .map_err(|c| zstd_error(row, c))?;
        Ok(Frame {
            dctx: &mut self.0,
            input: InBuffer::around(&images.blob[from..to]),
            row,
            out: 0,
            len: frame.len as usize,
            ended: false,
        })
    }
}

/// A zstd error decoding frame `row`, by zstd's own name for it.
fn zstd_error(row: u32, code: usize) -> String {
    format!(
        "baked image frame {row}: {}",
        zstd::zstd_safe::get_error_name(code)
    )
}

/// One frame being decoded: its compressed bytes and how far it has read them, how many of its
/// bytes it has handed out, and whether the decoder has seen it end.
pub struct Frame<'d> {
    dctx: &'d mut DCtx<'static>,
    input: InBuffer<'static>,
    row: u32,
    out: usize,
    len: usize,
    ended: bool,
}

impl Frame<'_> {
    /// The frame's next `out.len()` bytes. The baked `len` is the check, exactly as metal's is: a
    /// frame that decompresses to any other size names both numbers and refuses — one that ends
    /// before the bytes asked of it, or, once its baked `len` is out, one that holds more.
    pub fn fill(&mut self, out: &mut [u8]) -> Result<(), String> {
        let mut o = OutBuffer::around(out);
        while o.pos() < o.capacity() {
            if self.ended {
                return Err(format!(
                    "baked image {}: {} bytes decompressed, {} baked",
                    self.row,
                    self.out + o.pos(),
                    self.len
                ));
            }
            self.step(&mut o)?;
        }
        self.out += o.pos();
        if self.out == self.len {
            // Its baked length out, the frame must end with no byte more.
            let mut past = [0u8; 1];
            let mut o = OutBuffer::around(&mut past[..]);
            while !self.ended {
                self.step(&mut o)?;
                if o.pos() > 0 {
                    return Err(format!(
                        "baked image {}: more than {} bytes decompressed, {} baked",
                        self.row, self.len, self.len
                    ));
                }
            }
        }
        Ok(())
    }

    /// One decode call into `o`. A call that neither reads nor writes a byte with the frame
    /// unfinished is a frame cut short.
    fn step(&mut self, o: &mut OutBuffer<'_, [u8]>) -> Result<(), String> {
        let (read, wrote) = (self.input.pos(), o.pos());
        let row = self.row;
        let hint = self
            .dctx
            .decompress_stream(o, &mut self.input)
            .map_err(|c| zstd_error(row, c))?;
        self.ended = hint == 0;
        if !self.ended && self.input.pos() == read && o.pos() == wrote {
            return Err(format!(
                "baked image {}: cut short at {} bytes decompressed, {} baked",
                self.row,
                self.out + o.pos(),
                self.len
            ));
        }
        Ok(())
    }
}
