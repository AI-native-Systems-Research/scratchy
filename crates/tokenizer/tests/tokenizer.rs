// SPDX-License-Identifier: Apache-2.0
//! The two tokenizers in `tests/data`, compiled and used. That their ids are the ids Hugging
//! Face's `tokenizers` makes of the same files is `parity/`'s to show; this is the crate on its
//! own.

use scratchy_tokenizer::{Scratch, Specials, Stream, Tokenizer, tokenizer};

tokenizer!(static BYTES = file("tests/data/bytes.json"));
tokenizer!(static CHARS = file("tests/data/chars.json"));
// `CHARS`'s model, with a space put before every stretch of a text, and before the first alone.
tokenizer!(static PREFIXED = file("tests/data/prefixed.json"));
tokenizer!(static METASPACE = file("tests/data/metaspace.json"));

const SAMPLE: &str = include_str!("data/sample.txt");

fn both() -> [(&'static str, &'static dyn Tokenizer); 2] {
    [("bytes", &BYTES), ("chars", &CHARS)]
}

#[test]
fn text_survives_a_round_trip() {
    for (name, tokenizer) in both() {
        for line in SAMPLE.lines().chain([SAMPLE, ""]) {
            let mut ids = Vec::new();
            tokenizer.encode_into(line, Specials::Without, &mut ids);
            assert_eq!(tokenizer.decode(&ids), line, "{name}");
            assert!(ids.iter().all(|id| tokenizer.ids().contains(id)), "{name}");
        }
    }
}

/// Pinned ids: what `tokenizers` 0.23 makes of these files, as `parity/` checks at large.
#[test]
fn ids_are_the_files_ids() {
    assert_eq!(BYTES.encode("Hello, tokenizer!"), BYTES_HELLO);
    assert_eq!(CHARS.encode("Hello, tokenizer!"), CHARS_HELLO);
}
const BYTES_HELLO: &[u32] = &[1103, 13, 266, 80, 628, 74, 685, 2];
const CHARS_HELLO: &[u32] = &[1, 909, 595, 63, 608, 6];

#[test]
fn an_added_token_in_the_text_is_that_token() {
    for (name, tokenizer) in both() {
        let (start, end) = (
            tokenizer.added_token("<|start|>").expect("an added token"),
            tokenizer.added_token("<|end|>").expect("an added token"),
        );
        let mut ids = Vec::new();
        tokenizer.encode_into("<|start|>a b<|end|>", Specials::Without, &mut ids);
        assert_eq!(
            (ids[0], ids[ids.len() - 1]),
            (start.into(), end.into()),
            "{name}"
        );
        assert!(
            tokenizer.is_special(start) && !tokenizer.is_special(ids[1].into()),
            "{name}"
        );

        let mut plain = String::new();
        tokenizer.decode_into(&ids, Specials::Without, &mut plain);
        assert_eq!(plain, "a b", "{name}");
        assert_eq!(tokenizer.decode(&ids), "<|start|>a b<|end|>", "{name}");
        assert_eq!(tokenizer.added_token("<|nope|>"), None, "{name}");
    }
}

/// The text is searched for added tokens eight bytes at a time, so a token is put at every
/// place in eight, after text that has the bytes tokens start with, and before text that ends
/// at every place in eight.
#[test]
fn an_added_token_is_found_wherever_it_starts() {
    for (name, tokenizer) in both() {
        let end = u32::from(tokenizer.added_token("<|end|>").expect("an added token"));
        let encode = |text: &str| {
            let mut ids = Vec::new();
            tokenizer.encode_into(text, Specials::Without, &mut ids);
            ids
        };
        // Text with none of those bytes, which ends where a stretch of eight does.
        for eights in 1..4 {
            let plain = "abcdefgh".repeat(eights);
            let mut ids = encode(&plain);
            ids.push(end);
            assert_eq!(encode(&format!("{plain}<|end|>")), ids, "{name}");
        }
        let (before, after) = ("a<b |c<".repeat(6), "d<|e |f".repeat(3));
        for head in 0..before.len() {
            for tail in 0..after.len() {
                let (head, tail) = (&before[..head], &after[..tail]);
                let mut ids = encode(head);
                ids.push(end);
                ids.extend(encode(tail));
                assert_eq!(encode(&format!("{head}<|end|>{tail}")), ids, "{name}");
            }
        }
    }
}

/// `chars.json` frames a text with `<|start|>`; `bytes.json` frames it with nothing.
#[test]
fn a_frame_is_put_around_the_text_when_asked() {
    let start = CHARS.added_token("<|start|>").expect("an added token");
    let (mut framed, mut bare) = (Vec::new(), Vec::new());
    CHARS.encode_into("a b", Specials::With, &mut framed);
    CHARS.encode_into("a b", Specials::Without, &mut bare);
    assert_eq!(framed[0], u32::from(start));
    assert_eq!(framed[1..], bare[..]);
    assert_eq!(CHARS.encode("a b"), framed);

    assert_eq!(BYTES.encode("a b"), {
        let mut bare = Vec::new();
        BYTES.encode_into("a b", Specials::Without, &mut bare);
        bare
    });
}

/// A character `chars.json` has no token for is the tokens of its bytes, and decodes back.
#[test]
fn a_character_with_no_token_is_spelled_in_bytes() {
    let ids = CHARS.encode("\u{1F600}");
    let bytes: Vec<&[u8]> = ids[1..]
        .iter()
        .map(|id| CHARS.piece((*id).into()).expect("a token"))
        .collect();
    assert_eq!(bytes, [[0xF0u8].as_slice(), &[0x9F], &[0x98], &[0x80]]);
    assert_eq!(CHARS.decode(&ids[1..]), "\u{1F600}");
    // Three of its four bytes are no character: a replacement character each.
    assert_eq!(CHARS.decode(&ids[1..4]), "\u{FFFD}\u{FFFD}\u{FFFD}");
}

#[test]
fn a_stream_shows_a_character_once_it_is_whole() {
    for (name, tokenizer) in both() {
        let text = "caf\u{e9} \u{4f60}\u{597d} \u{1f600}!";
        let mut ids = Vec::new();
        tokenizer.encode_into(text, Specials::Without, &mut ids);
        let (mut stream, mut shown) = (Stream::default(), String::new());
        for id in ids {
            stream.push(tokenizer.piece(id.into()).expect("a token"), &mut shown);
            assert!(text.starts_with(&shown), "{name}: {shown:?}");
        }
        stream.finish(&mut shown);
        assert_eq!(shown, text, "{name}");
    }
}

#[test]
fn an_id_that_is_no_token_decodes_to_nothing() {
    for (name, tokenizer) in both() {
        let past = tokenizer.ids().end;
        assert_eq!(tokenizer.piece(past.into()), None, "{name}");
        assert_eq!(tokenizer.decode(&[past, u32::MAX]), "", "{name}");
    }
}

/// What a scratch held before does not change what a text encodes to: here a word of several
/// hundred characters, after longer and shorter texts.
#[test]
fn a_kept_scratch_changes_no_ids() {
    let word = "tokenizer".repeat(60);
    let mut scratch = Scratch::default();
    for (name, tokenizer) in both() {
        let fresh = tokenizer.encode(&word);
        let mut text = String::new();
        tokenizer.decode_into(&fresh, Specials::Without, &mut text);
        assert_eq!(text, word, "{name}");
        for warm in ["x", SAMPLE, ""] {
            tokenizer.encode_with(warm, Specials::With, &mut scratch, &mut Vec::new());
            let mut again = Vec::new();
            tokenizer.encode_with(&word, Specials::With, &mut scratch, &mut again);
            assert_eq!(again, fresh, "{name}");
        }
    }
}

/// Of a text's ids, those before a mark are the text up to it, but for a last token that would
/// reach past it; the ids themselves are [`Tokenizer::encode_with`]'s.
#[test]
fn a_mark_is_after_the_tokens_that_end_by_it() {
    let framed = format!("<|start|>{SAMPLE}<|end|>  tail\u{65}\u{301} \u{1F980}");
    for (name, tokenizer) in both() {
        for text in SAMPLE.lines().chain([SAMPLE, &framed, "", " "]) {
            let marks: Vec<usize> = (0..=text.len())
                .filter(|at| text.is_char_boundary(*at))
                .step_by(1 + text.len() / 200)
                .collect();
            let (mut scratch, mut ids, mut plain) = (Scratch::default(), vec![7], Vec::new());
            let through =
                tokenizer.encode_through(text, Specials::Without, &marks, &mut scratch, &mut ids);
            tokenizer.encode_with(text, Specials::Without, &mut scratch, &mut plain);
            assert_eq!(ids[1..], plain, "{name}");
            for (mark, through) in marks.iter().zip(through) {
                let long = |ids: &[u32]| -> usize {
                    let pieces = ids.iter().filter_map(|id| tokenizer.piece((*id).into()));
                    pieces.map(<[u8]>::len).sum()
                };
                assert!(long(&plain[..through]) <= *mark, "{name}: {mark}");
                let next = plain.get(..through + 1).map_or(usize::MAX, long);
                assert!(next > *mark, "{name}: {mark}");
            }
        }
    }
}

/// Text that goes on from other text is not put a space before, and is not framed.
#[test]
fn text_that_goes_on_is_encoded_as_it_is() {
    let ids = |tokenizer: &dyn Tokenizer, text: &str| {
        let mut ids = Vec::new();
        tokenizer.encode_on(text, &mut Scratch::default(), &mut ids);
        ids
    };
    for text in ["the end", " the end", "a<|start|>b", ""] {
        let mut plain = Vec::new();
        CHARS.encode_into(text, Specials::Without, &mut plain);
        for tokenizer in [&CHARS as &dyn Tokenizer, &PREFIXED, &METASPACE] {
            assert_eq!(ids(tokenizer, text), plain, "{text:?}");
        }
    }
    // Where the text starts, it is.
    let start = u32::from(PREFIXED.id("<|start|>").expect("a token"));
    let spaced = |text: &str| [&[start], &ids(&CHARS, text)[..]].concat();
    assert_eq!(PREFIXED.encode("the end"), spaced(" the end"));
    assert_eq!(METASPACE.encode("the end"), spaced(" the end"));
    assert_eq!(PREFIXED.encode(" the end"), spaced("  the end"));
    assert_eq!(METASPACE.encode(" the end"), spaced(" the end"));
    assert_eq!(PREFIXED.decode(&PREFIXED.encode("the end")[1..]), "the end");
    assert_eq!(
        (CHARS.frame(), BYTES.frame()),
        ((&[start][..], &[][..]), (&[][..], &[][..]))
    );
}
