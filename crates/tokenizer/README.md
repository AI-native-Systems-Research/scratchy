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
  about seven megabytes of address space, which the system backs a page at a time as words
  land in it. [`Tokenizer::encode`] and [`Tokenizer::encode_into`] keep one for each thread.
- **Code for each script.** Which scripts a vocabulary has tokens of is read from it, and each is a
  type of its own, for which the compiler writes the search for a word's tokens: what suits one
  script costs another nothing.
- **Where a prefix ends.** [`Tokenizer::encode_through`] says how many of a text's ids are of the
  text up to a place in it, which is what a cache of prompts needs to know.
- **Exact lookups.** A word is a token when its bytes are that token's bytes. Hashes decide
  where to look and never what was found, so there is no seed to keep secret.
- **The same ids.** The stages follow Hugging Face's `tokenizers`, and the repository's tests
  hold every compiled tokenizer to it, text by text (see [Parity](#parity)).
- **Code for your pattern.** A GPT-style split pattern is written out by the macro as the Rust
  that finds every word of sixty-four bytes at once, in any script; what it cannot write out
  that way it compiles to an automaton. There is no regex engine at run time.
- **No `unsafe`, and next to no dependencies**: `unicode-normalization-alignments` (the tables
  `tokenizers` composes by) for `NFC`, behind the `nfc` feature, and a JSON reader and a hash behind
  `meaning`.

## Which tokenizer a file is

A program that has several tokenizers compiled in, and a `tokenizer.json` in hand, can ask which of
them it is. With the `meaning` feature, `meaning::Meaning` reads what the file says that bears on an
id or a text, and two files of one digest are one tokenizer: how a file is laid out, and what else
it carries, do not count. A build script gets the same from
`scratchy-tokenizer-compiler`, the library `tokenizer!` is a front of.

## What a `tokenizer.json` may name

Each stanza's `"type"` is written as a path into the module of the same name. A stage that is
not there is a type the compiler cannot find, so an unsupported file is a compile error that
names what is missing: ``cannot find type `Unigram` in module `scratchy_tokenizer::model` ``.

| stanza | stages |
|---|---|
| `normalizer` | none, `NFC`, `Replace` (of a string), and a `Replace` with a `Prepend` beside it |
| `pre_tokenizer` | none, `Split` (a string, merged with the previous word; or a regex, isolated, or inverted where it matches everywhere), `ByteLevel` (without a prefix space), `Digits` (individual), a `Sequence` of these; `Metaspace` that does not split |
| `model` | `BPE`, byte-level or of characters, with `byte_fallback`, `unk_token`, `fuse_unk` and `ignore_merges`; no dropout, no affixes |
| `post_processor` | none, `ByteLevel`, `TemplateProcessing` (its single-text template), a `Sequence` of these |
| `decoder` | `ByteLevel`; `Replace`s, `ByteFallback` and `Fuse` in sequence, and a `Strip` of the one space the text starts with |
| `added_tokens` | with `lstrip` and `rstrip`, or `normalized`; not `single_word` |

That covers the tokenizers of Gemma 2 to 4, gpt-oss, Qwen 2 to 3.6, GLM 4.5 and 4.7, Llama 2 and 3,
Mistral, Mixtral, Phi 3 and 4, Command R, Granite 3 and 4, ModernBERT, SmolLM2 and Nemotron 3.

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

Speed is measured with [tokbench], Hugging Face's own comparison of tokenizers, and not here.

Against `tokenizers` 1.0.1 as [tokbench] itself measures both, on an Apple M-series laptop, one
thread, over its 24 corpora: this crate's speed as times `tokenizers`', the mean over the corpora
and the least of them.

| tokenizer | encoding | least | decoding |
|---|---|---|---|
| gpt-oss | 1.36 | 0.96 (Bengali) | 3.55 |
| Qwen 3.6 | 1.36 | 0.98 (Hindi) | 3.67 |
| GLM 4.7 | 1.38 | 1.04 (English) | 3.46 |
| Gemma 4 | 5.06 | 1.32 (Chinese) | 7.0 |

Of the 96 pairs of a tokenizer and a corpus this crate encodes 92 the faster, one the same, and
three the slower: Hindi and Bengali for gpt-oss, and Hindi for Qwen, by two to four in a
hundred. English is the narrowest of the rest, at three or four in a hundred for Qwen and GLM.
It decodes all 96 the faster.

A process that has just started reads its tables from the binary as it first needs them.
[`Tokenizer::load`] reads them all at once, for a program that would rather wait before its first
text than during it.

[`regex-automata`]: https://docs.rs/regex-automata
[`tokenizers`]: https://docs.rs/tokenizers
[tokbench]: https://github.com/huggingface/tokbench
[`Tokenizer::load`]: https://docs.rs/scratchy-tokenizer/latest/scratchy_tokenizer/trait.Tokenizer.html#tymethod.load
