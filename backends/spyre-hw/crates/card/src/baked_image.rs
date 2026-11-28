//! The bake's packed device images, decoded — the load half of the metal AOT precedent
//! (`crates/targets/metal/src/tape/lowered.rs`, `BakedMetallib::decompress`): the dictionary is
//! digested once and shared by every frame of its build, each frame decompresses to its baked
//! length, and a mismatch names both numbers.
//!
//! The bytes live as data in `scratchy-spyre-bundle` ([`BakedImages`]): one blob of frames, one
//! dictionary, one row table, `include_bytes!`'d by the macro. Decoding is card-runtime behavior,
//! so it lives here — the bundle crate is a leaf both ends of the pipeline name, and neither end
//! owns a decoder.

use ruzstd::decoding::{Dictionary, FrameDecoder};
use scratchy_spyre_bundle::BakedImages;
use std::collections::HashMap;
use std::sync::Mutex;

/// One prepared dictionary per `BakedImages` static, keyed by the dictionary's address: a `static`
/// outlives the process, so its address is its identity. Leaked once, shared by every frame of that
/// build — metal's `BakedDictionary` holds the same one-digest-per-build behind its `OnceLock`,
/// keyed the only way a leaf-of-bytes table can offer.
static DICTS: Mutex<Option<HashMap<usize, &'static Prepared>>> = Mutex::new(None);

/// A build's dictionary, parsed; `None` when the build had too few bytes to train one (its frames
/// then stand alone).
type Prepared = Result<Option<Dictionary>, String>;

/// The dictionary `bytes` name, prepared for decoding. First use digests it; every later frame of
/// the same build shares it.
fn prepared(bytes: &'static [u8]) -> &'static Prepared {
    let mut dicts = DICTS
        .lock()
        .expect("the baked-image dictionary table is not poisoned");
    dicts
        .get_or_insert_with(HashMap::new)
        .entry(bytes.as_ptr() as usize)
        .or_insert_with(|| {
            Box::leak(Box::new(
                (!bytes.is_empty())
                    .then(|| Dictionary::decode_dict(bytes))
                    .transpose()
                    .map_err(|e| format!("baked image dictionary: {e}")),
            ))
        })
}

/// The image at `row`, decompressed. The row and its table are both generated facts — the emission's
/// interner mints them together — so a row past the table is unconstructible and indexes directly.
/// The baked `len` is the check, exactly as metal's is: a frame that decompresses to any other size
/// names both numbers and refuses.
pub fn decompress(images: &BakedImages, row: u32) -> Result<Vec<u8>, String> {
    let frame = &images.frames[row as usize];
    // A decoder of its own, with its copy of the build's dictionary
    let mut decoder = FrameDecoder::new();
    if let Some(dictionary) = prepared(images.dictionary).as_ref().map_err(Clone::clone)? {
        (decoder.add_dict(dictionary.clone()))
            .map_err(|e| format!("baked image dictionary: {e}"))?;
    }
    // Decoded into the capacity: a frame of more than the baked length fails
    let mut bytes = Vec::with_capacity(frame.len as usize);
    (decoder.decode_all_to_vec(
        &images.blob[frame.offset as usize..frame.offset as usize + frame.frame_len as usize],
        &mut bytes,
    ))
    .map_err(|e| format!("baked image frame {row}: {e}"))?;
    if bytes.len() != frame.len as usize {
        return Err(format!(
            "baked image {row}: {} bytes decompressed, {} baked",
            bytes.len(),
            frame.len
        ));
    }
    Ok(bytes)
}
