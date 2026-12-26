// SPDX-License-Identifier: Apache-2.0
//! How fast text becomes ids, and ids text: this crate beside `tokenizers` 1, on the same file
//! and the same text, one thread each.
//!
//! - `encode/<tokenizer>/<length>`: megabytes of text a second, for texts of one length: the
//!   bench text cut into pieces that long, each encoded by a call of its own. A short text is
//!   what a server sees; a long one shows what a byte costs once a call's own cost is spread
//!   thin. Both tokenizers remember words they have seen, and here every word has been seen.
//! - `encode first pass/<tokenizer>`: the whole text once, by a tokenizer that has seen
//!   nothing: a new [`Scratch`], and a `tokenizers` newly loaded (the load is not timed).
//! - `decode/<tokenizer>`: tokens a second.
//!
//! This crate is given what it is built to be given: a kept [`Scratch`], and a `Vec` and a
//! `String` it has filled before. `tokenizers` is called as it is meant to be called, and
//! returns what it allocates. Before anything is timed, the two are checked to agree on the
//! ids and on the text.
//!
//! `cargo bench --bench throughput [--features bench-gemma-4,…]`

mod models;

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use scratchy_tokenizer::{Scratch, Specials};

const OURS: &str = "scratchy-tokenizer";
const THEIRS: &str = "tokenizers@1";

/// The lengths of text that are timed, in bytes.
const LENGTHS: [(usize, &str); 4] = [
    (64, "64 B"),
    (1 << 10, "1 KiB"),
    (1 << 14, "16 KiB"),
    (1 << 20, "1 MiB"),
];

/// About a mebibyte of text: this crate's README, which is English prose, Markdown and code,
/// and its sample of other scripts, over and over.
///
/// A text repeated is the kindest text there is to a tokenizer that remembers words, as both
/// of these do: read `encode` as the most either can do.
fn text() -> String {
    let once = concat!(
        include_str!("../README.md"),
        include_str!("../tests/data/sample.txt")
    );
    once.repeat((1 << 20) / once.len() + 1)
}

/// `text` as pieces of about `length` bytes, each ending where a character does.
fn pieces(text: &str, length: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut end = length.min(rest.len());
        while !rest.is_char_boundary(end) {
            end += 1;
        }
        let (piece, after) = rest.split_at(end);
        pieces.push(piece);
        rest = after;
    }
    pieces
}

fn throughput(criterion: &mut Criterion) {
    let text = text();
    let (encode_options, decode_options) = (models::encode_options(), models::decode_options());
    for model in models::models() {
        let reference = model.reference();
        let theirs = |text: &str| -> Vec<u32> {
            let encodings = reference
                .encode(text, &encode_options)
                .wait()
                .expect("it encodes");
            encodings[0].ids().to_vec()
        };
        let (mut scratch, mut ids) = (Scratch::default(), Vec::new());

        let mut group = criterion.benchmark_group(format!("encode/{}", model.name));
        group.throughput(Throughput::Bytes(text.len() as u64));
        for (length, label) in LENGTHS {
            let pieces = pieces(&text, length);
            // The two are timed doing the same thing or not at all.
            ids.clear();
            for piece in &pieces {
                model
                    .compiled
                    .encode_with(piece, Specials::With, &mut scratch, &mut ids);
            }
            let expected: Vec<u32> = pieces.iter().flat_map(|piece| theirs(piece)).collect();
            assert_eq!(
                ids, expected,
                "{}: the ids of {label} texts differ",
                model.name
            );
            group.bench_function(BenchmarkId::new(OURS, label), |bench| {
                bench.iter(|| {
                    ids.clear();
                    for piece in black_box(&pieces) {
                        model
                            .compiled
                            .encode_with(piece, Specials::With, &mut scratch, &mut ids);
                    }
                    ids.len()
                })
            });
            group.bench_function(BenchmarkId::new(THEIRS, label), |bench| {
                bench.iter(|| {
                    black_box(&pieces)
                        .iter()
                        .map(|piece| {
                            let encodings = reference
                                .encode(*piece, &encode_options)
                                .wait()
                                .expect("it encodes");
                            encodings[0].ids().len()
                        })
                        .sum::<usize>()
                })
            });
        }
        group.finish();

        let mut group = criterion.benchmark_group(format!("encode first pass/{}", model.name));
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.sample_size(10);
        group.bench_function(OURS, |bench| {
            bench.iter_batched(
                Scratch::default,
                |mut scratch| {
                    ids.clear();
                    model.compiled.encode_with(
                        black_box(&text),
                        Specials::With,
                        &mut scratch,
                        &mut ids,
                    );
                    ids.len()
                },
                BatchSize::PerIteration,
            )
        });
        group.bench_function(THEIRS, |bench| {
            bench.iter_batched(
                || model.reference(),
                |reference| {
                    let encodings = reference
                        .encode(black_box(text.as_str()), &encode_options)
                        .wait()
                        .expect("it encodes");
                    encodings[0].ids().len()
                },
                BatchSize::PerIteration,
            )
        });
        group.finish();

        ids.clear();
        model
            .compiled
            .encode_with(&text, Specials::With, &mut scratch, &mut ids);
        let mut decoded = String::new();
        model
            .compiled
            .decode_into(&ids, Specials::With, &mut decoded);
        assert_eq!(
            decoded,
            reference.decode(&ids, &decode_options).expect("it decodes"),
            "{}: the text differs",
            model.name
        );
        let mut group = criterion.benchmark_group(format!("decode/{}", model.name));
        group.throughput(Throughput::Elements(ids.len() as u64));
        group.bench_function(OURS, |bench| {
            bench.iter(|| {
                decoded.clear();
                model
                    .compiled
                    .decode_into(black_box(&ids), Specials::With, &mut decoded);
                decoded.len()
            })
        });
        group.bench_function(THEIRS, |bench| {
            bench.iter(|| {
                reference
                    .decode(black_box(&ids), &decode_options)
                    .expect("it decodes")
                    .len()
            })
        });
        group.finish();
    }
}

criterion_group!(benches, throughput);
criterion_main!(benches);
