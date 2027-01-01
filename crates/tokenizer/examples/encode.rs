// SPDX-License-Identifier: Apache-2.0
//! Text to ids and back, with a tokenizer that is part of this program.
//!
//! `cargo run --example encode -- "some text"`

use scratchy_tokenizer::{Specials, Tokenizer, tokenizer};

// Read when this example is compiled. At run time there is no file.
tokenizer!(static TOKENIZER = file("tests/data/bytes.json"));

fn main() {
    let text = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello, tokenizer!".to_string());

    let ids = TOKENIZER.encode(&text);
    println!("{} ids: {ids:?}", ids.len());
    for id in &ids {
        let piece = TOKENIZER
            .piece((*id).into())
            .expect("an encoded id is a token");
        println!("{id:>6}  {:?}", String::from_utf8_lossy(piece));
    }
    assert_eq!(TOKENIZER.decode(&ids), text);

    // An added token written in the text is that token; decoding can leave such tokens out.
    let framed = format!("<|start|>{text}<|end|>");
    let ids = TOKENIZER.encode(&framed);
    let mut plain = String::new();
    TOKENIZER.decode_into(&ids, Specials::Without, &mut plain);
    println!("{framed:?} without its special tokens: {plain:?}");
}
