// SPDX-License-Identifier: Apache-2.0
//! Encoding and decoding in a loop that allocates nothing.
//!
//! The tokenizer has no memory of its own to allocate: its tables are in the binary. What a
//! call needs to work in is a [`Scratch`], and where it writes is a `Vec` and a `String`, all
//! three yours to keep from one call to the next.
//!
//! `cargo run --example no_alloc`

use scratchy_tokenizer::{Scratch, Specials, Tokenizer, tokenizer};

tokenizer!(static TOKENIZER = file("tests/data/chars.json"));

fn main() {
    let lines = [
        "the first line",
        "a second, longer line of text",
        "and a third",
    ];
    let (mut scratch, mut ids, mut text) = (Scratch::default(), Vec::new(), String::new());
    for _ in 0..3 {
        for line in lines {
            ids.clear();
            text.clear();
            // After the first pass these three have grown to fit, and nothing allocates.
            TOKENIZER.encode_with(line, Specials::Without, &mut scratch, &mut ids);
            TOKENIZER.decode_into(&ids, Specials::With, &mut text);
            assert_eq!(text, line);
        }
    }
    println!("round-tripped {} lines three times", lines.len());
}
