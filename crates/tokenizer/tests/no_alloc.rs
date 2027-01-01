// SPDX-License-Identifier: Apache-2.0
//! Encoding with a kept [`Scratch`], and decoding, allocate nothing: counted, by an allocator
//! that counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use scratchy_tokenizer::{Scratch, Specials, Tokenizer, tokenizer};

tokenizer!(static BYTES = file("tests/data/bytes.json"));
tokenizer!(static CHARS = file("tests/data/chars.json"));

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is the system allocator's, unchanged; this only counts them.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// One test, so no other test's allocations are counted with it.
#[test]
fn a_kept_scratch_makes_encoding_and_decoding_allocate_nothing() {
    let sample = include_str!("data/sample.txt");
    let tokenizers: [(&str, &dyn Tokenizer); 2] = [("bytes", &BYTES), ("chars", &CHARS)];
    for (name, tokenizer) in tokenizers {
        let (mut scratch, mut ids, mut text) = (Scratch::default(), Vec::new(), String::new());
        let mut pass = |count: bool| {
            let before = ALLOCATIONS.load(Ordering::Relaxed);
            for line in sample.lines().chain([sample]) {
                ids.clear();
                text.clear();
                tokenizer.encode_with(line, Specials::With, &mut scratch, &mut ids);
                tokenizer.decode_into(&ids, Specials::Without, &mut text);
            }
            let made = ALLOCATIONS.load(Ordering::Relaxed) - before;
            assert!(
                !count || made == 0,
                "{name}: {made} allocations in a warm pass"
            );
            made
        };
        // The first pass grows the scratch and the outputs to the longest text; it must, or
        // the second pass counting nothing would show nothing.
        assert!(pass(false) > 0, "{name}: the first pass allocated nothing");
        pass(true);
    }
}
