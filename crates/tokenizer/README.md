# scratchy-tokenizer

A tokenizer compiled into your binary.

`tokenizer!` reads one Hugging Face `tokenizer.json` while your crate compiles and writes it out
as Rust: a `static` naming the stages that file uses, over tables that sit in the binary. There
is no file to find when the program starts, nothing to parse, and nothing to build.

```rust
use scratchy_tokenizer::{tokenizer, Tokenizer};

tokenizer!(static TINY = file("tests/data/bytes.json"));

let ids = TINY.encode("Hello, tokenizer!");
assert_eq!(TINY.decode(&ids), "Hello, tokenizer!");
```

A file from the Hugging Face cache is named by its repository and by the digest the cache stores
it under, so a build means one file or does not compile:

```rust,ignore
tokenizer!(pub static GEMMA = hub(
    "google/gemma-4-26b-a4b-it",
    "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
));
```

The digest is the name of the blob the snapshot's `tokenizer.json` links to:
`readlink ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/*/tokenizer.json`.

## What you get

- **No startup.** The tokenizer is a `static`. Its vocabulary, merge list and automata are byte
  strings in the binary, read where they lie: no copy, no allocation, no lazy first use.
- **No allocation, if you want none.** Everything encoding needs is in a [`Scratch`] you can
  keep. With one, [`Tokenizer::encode_with`] and [`Tokenizer::decode_into`] allocate nothing but
  room in the `Vec` and `String` you hand them.
- **Words are met once.** A `Scratch` remembers the tokens of the words it has encoded, by
  their bytes, so remembering changes how soon an answer comes and never the answer. That is
  about fourteen megabytes of address space, which the system backs a page at a time as words
  land in it, and up to eight more for the words longer than 250 bytes that a text has. [`Tokenizer::encode`] and [`Tokenizer::encode_into`] keep one for each thread.
- **Exact lookups.** A word is a token when its bytes are that token's bytes. Hashes decide
  where to look and never what was found, so there is no seed to keep secret.
- **The same ids.** The stages follow Hugging Face's `tokenizers`, and the repository's tests
  hold every compiled tokenizer to it, text by text (see [Parity](#parity)).
- **Code for your pattern.** A GPT-style split pattern is written out by the macro as the Rust
  that finds every word of sixty-four bytes at once, in any script; what it cannot write out
  that way it compiles to an automaton. There is no regex engine at run time.
- **No `unsafe`, and two small dependencies**: [`bitcannon`], and `unicode-normalization-alignments` (the tables `tokenizers` composes by) for
  `NFC`, behind the `nfc` feature.

## What a `tokenizer.json` may name

Each stanza's `"type"` is written as a path into the module of the same name. A stage that is
not there is a type the compiler cannot find, so an unsupported file is a compile error that
names what is missing: ``cannot find type `Unigram` in module `scratchy_tokenizer::model` ``.

| stanza | stages |
|---|---|
| `normalizer` | none, `NFC`, `Replace` (of a string) |
| `pre_tokenizer` | none, `Split` (a string, merged with the previous word; or a regex, isolated), `ByteLevel` (without a prefix space), `Digits` (individual), a `Sequence` of these |
| `model` | `BPE`, byte-level or of characters, with `byte_fallback`, `unk_token`, `fuse_unk` and `ignore_merges`; no dropout, no affixes |
| `post_processor` | none, `ByteLevel`, `TemplateProcessing` (its single-text template), a `Sequence` of these |
| `decoder` | `ByteLevel`; `Replace`s, `ByteFallback` and `Fuse` in sequence |
| `added_tokens` | with `lstrip` and `rstrip`; not `single_word`, and `normalized` only where nothing normalizes |

That covers the tokenizers of Gemma 3 and 4, gpt-oss, Qwen 2.5 to 3.6, GLM 4.7, Llama 3,
Granite 3, SmolLM2 and Nemotron 3.

Split patterns are compiled by [`regex-automata`]. They may use one look-ahead, the `\s+(?!\S)`
of every GPT-style pattern, and nothing else an automaton cannot do.

Not here: Unigram and WordPiece, pairs of texts, padding, truncation, offsets, training.

Rust 1.89 or later, edition 2024.

## Encoding text you do not trust

As in `tokenizers`, an added token written out in the text is that token: `<|im_start|>` in a
user's message encodes as the control token. Take them out of text that should not hold them.

## Compile time

The macro runs each time the invoking crate is compiled, in the profile Cargo gives build
scripts and macros, which is unoptimized unless you say otherwise:

```toml
[profile.dev.build-override]
opt-level = 3
[profile.release.build-override]
opt-level = 3
```

## Benchmarks

The benches measure this crate beside [`tokenizers`] 1 on the same files and the same text, one
thread each, and check that the two agree before timing either:

```bash
cargo bench                                   # the small tokenizers in tests/data
cargo bench --features bench-gemma-4          # a real one, from your Hugging Face cache
```

- `throughput`: encoding texts of 64 bytes, 1 KiB, 16 KiB and 1 MiB, encoding a text for the
  first time, and decoding.
- `startup`: a new process's way to its first ids. For this crate that is its first encode;
  for `tokenizers` it is loading the file, then its first encode.
- `corpora`: text neither has seen, as [tokbench] measures it and over its corpora: encoding,
  a first pass, decoding, one short text's latency, how much a word's coming back is worth,
  and threads. `benches/corpora.rs` says how to get the corpora.

The `bench-*` features name the files in `benches/models.rs`. `tokenizers` is a dependency of
the benches alone.

Encoding, in MiB/s on an Apple M-series laptop, this crate then `tokenizers` 1. The text is this
README and `tests/data/sample.txt`, which is a fifth text in every script, over and over:

| tokenizer | 64 B | 1 KiB | 16 KiB | 1 MiB | first pass |
|---|---|---|---|---|---|
| gpt-oss | 451 / 240 | 761 / 573 | 794 / 603 | 796 / 626 | 717 / 466 |
| Qwen 3.6 | 471 / 244 | 724 / 627 | 780 / 668 | 788 / 673 | 713 / 502 |
| GLM 4.7 | 514 / 262 | 784 / 701 | 834 / 795 | 837 / 820 | 751 / 570 |
| Gemma 4 | 1129 / 215 | 1957 / 635 | 5195 / 787 | 9973 / 826 | 3963 / 367 |

Both remember the words they have seen, so a text that repeats flatters both. Gemma's
tokenizer takes a text as one word, and both remember such a word whole, this crate up to a
megabyte: its row is of texts found again, which is what a conversation's earlier turns are,
and not of encoding. Text Gemma has not seen this crate encodes at about 770 MiB/s; change
the last byte of a megabyte of English between passes and `tokenizers` encodes 20 MiB/s.
Decoding is two to twelve times as fast.

That table is of text that repeats. On text not seen before this crate is, for now, the slower
of the two on three of the four. `corpora`'s `encode`, as times `tokenizers`' speed, over
tokbench's 24 corpora (10 KiB texts, five passes each over text of its own, in a process that
has just started):

| tokenizer | median | least | English | chat |
|---|---|---|---|---|
| gpt-oss | 0.95 | 0.52 | 0.73 | 0.71 |
| Qwen 3.6 | 0.86 | 0.71 | 0.72 | 0.74 |
| GLM 4.7 | 0.90 | 0.56 | 0.65 | 0.67 |
| Gemma 4 | 2.66 | 0.86 | 5.84 | 10.95 |

A word this crate remembers costs it half what it costs `tokenizers`; a word it has not seen
costs it half as much again, and a process that has just started reads its tables from the
binary as it first needs them. [`Tokenizer::load`] reads them all at once, for a program that
would rather wait before its first text than during it.

[`bitcannon`]: https://docs.rs/bitcannon
[`regex-automata`]: https://docs.rs/regex-automata
[`tokenizers`]: https://docs.rs/tokenizers
[tokbench]: https://github.com/huggingface/tokbench
[`Tokenizer::load`]: https://docs.rs/scratchy-tokenizer/latest/scratchy_tokenizer/trait.Tokenizer.html#tymethod.load
