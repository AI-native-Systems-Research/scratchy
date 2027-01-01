// SPDX-License-Identifier: Apache-2.0
//! Decoding a token at a time, as a model generates them.
//!
//! A token can end in the middle of a character (an emoji is four bytes, and may be three
//! tokens), so the bytes of one token are not always text. A [`Stream`] holds back what is not
//! text yet.
//!
//! `cargo run --example stream`

use scratchy_tokenizer::{Stream, Tokenizer, tokenizer};

tokenizer!(static TOKENIZER = file("tests/data/bytes.json"));

fn main() {
    let ids = TOKENIZER.encode("Streaming: caf\u{e9}, \u{4f60}\u{597d}, \u{1f600}!");
    let mut stream = Stream::default();
    let mut shown = String::new();
    for id in ids {
        let piece = TOKENIZER
            .piece(id.into())
            .expect("an encoded id is a token");
        let before = shown.len();
        stream.push(piece, &mut shown);
        println!(
            "{id:>6}  {:<12}  shows {:?}",
            format!("{piece:02x?}"),
            &shown[before..]
        );
    }
    stream.finish(&mut shown);
    println!("{shown}");
}
