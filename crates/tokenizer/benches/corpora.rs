// SPDX-License-Identifier: Apache-2.0
//! This crate beside `tokenizers` 1 on text neither has seen: the measurements of
//! [tokbench](https://github.com/huggingface/tokbench), Hugging Face's own comparison of
//! tokenizers, over its public corpora.
//!
//! `throughput` encodes one text over and over, which is the kindest text there is to a
//! tokenizer that remembers words. Here, as in tokbench, no timed pass encodes text the
//! tokenizer has been given before, and the corpora are many: fourteen languages, chat
//! transcripts, agent traces, LaTeX, and text thick with added tokens.
//!
//! - `encode`: megabytes a second over 10 KiB pieces of a corpus: the median of five passes,
//!   each over pieces of its own, after one more has been encoded untimed.
//! - `first`: the same pieces once, by a tokenizer that has seen nothing.
//! - `decode`: megabytes of text a second, from the ids `tokenizers` gives.
//! - `latency`: the time of one text of at most 512 bytes, each of a thousand timed once.
//! - `recurrence`: `encode` over text drawn from the English corpus's own words so that a word
//!   comes back a chosen number of times. A memory of words is worth what the text repeats, and
//!   this says how much.
//! - `scaling`: megabytes a second against threads, each thread with a scratch of its own
//!   (this crate) or all on one tokenizer (`tokenizers`, which keeps a pool of them).
//!
//! Both are called through the entry point that allocates nothing for a call: this crate with
//! a kept [`Scratch`], `tokenizers` with `encode_into`, as tokbench calls it. No special tokens
//! are put around a text. A cell is timed only if the two agree on every id of the corpus (or
//! on the decoded text); one where they do not says so, and the run fails.
//!
//! The corpora are read from the Hugging Face cache:
//!
//! ```console
//! hf download huggingface/tokbench-corpora --repo-type dataset --include 'fixtures/*.txt'
//! cargo bench --bench corpora --features bench-gpt-oss -- [words a row's name must hold]
//! ```
//!
//! A row is named `<measurement>/<tokenizer>/<corpus>`: `-- encode gpt-oss` runs those alone.

mod models;

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use scratchy_tokenizer::{Scratch, Specials, Tokenizer};

/// tokbench's own: the length of a piece, how many of a corpus are used, and the passes timed.
const PIECE: usize = 10 * 1024;
const PIECES: usize = 100;
const PASSES: usize = 5;
/// tokbench's `latency`: a text's length at most, and how many are timed.
const DOCUMENT: usize = 512;
const DOCUMENTS: usize = 1_000;
/// tokbench's `recurrence`: how often a word comes back, and the length of each text.
const RATES: [f64; 5] = [1.0, 4.0, 16.0, 64.0, 256.0];
const RECURRENCE_BYTES: usize = 2 * 1024 * 1024;
/// The corpus `recurrence` and `scaling` are run on.
const ENGLISH: &str = "english";

const MIB: f64 = 1024.0 * 1024.0;

/// What is timed: text to ids, ids to text, both appended.
trait Engine: Send {
    fn encode(&mut self, text: &str, ids: &mut Vec<u32>);
    fn decode(&mut self, ids: &[u32], text: &mut String);
}

struct Ours {
    compiled: &'static dyn Tokenizer,
    scratch: Scratch,
}

impl Engine for Ours {
    fn encode(&mut self, text: &str, ids: &mut Vec<u32>) {
        self.compiled
            .encode_with(text, Specials::Without, &mut self.scratch, ids);
    }

    fn decode(&mut self, ids: &[u32], text: &mut String) {
        self.compiled.decode_into(ids, Specials::With, text);
    }
}

struct Theirs {
    tokenizer: Arc<tokenizers::Tokenizer>,
    encode: tokenizers::EncodeOptions,
    decode: tokenizers::DecodeOptions,
    tokens: Vec<tokenizers::Token>,
}

impl Theirs {
    fn new(tokenizer: Arc<tokenizers::Tokenizer>) -> Self {
        let mut encode = models::encode_options();
        encode.add_special_tokens = false;
        Self {
            tokenizer,
            encode,
            decode: models::decode_options(),
            tokens: Vec::new(),
        }
    }
}

impl Engine for Theirs {
    fn encode(&mut self, text: &str, ids: &mut Vec<u32>) {
        self.tokens.clear();
        self.tokenizer
            .encode_into(text, &self.encode, &mut self.tokens)
            .expect("it encodes");
        ids.extend(self.tokens.iter().map(|token| token.id()));
    }

    fn decode(&mut self, ids: &[u32], text: &mut String) {
        text.push_str(
            &self
                .tokenizer
                .decode(ids, &self.decode)
                .expect("it decodes"),
        );
    }
}

/// The two of one model, each new: nothing remembered.
fn ours(model: &models::Model) -> Ours {
    Ours {
        compiled: model.compiled,
        scratch: Scratch::default(),
    }
}

fn theirs(model: &models::Model) -> Theirs {
    Theirs::new(Arc::new(model.reference()))
}

/// tokbench's corpora, by name, from the Hugging Face cache; none if they are not there.
fn corpora() -> Vec<(String, String)> {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let Some(cache) = var("HF_HUB_CACHE")
        .or_else(|| var("HF_HOME").map(|home| home.join("hub")))
        .or_else(|| var("HOME").map(|home| home.join(".cache/huggingface/hub")))
    else {
        return Vec::new();
    };
    let snapshots = cache.join("datasets--huggingface--tokbench-corpora/snapshots");
    let mut corpora: Vec<(String, String)> = std::fs::read_dir(snapshots)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|snapshot| std::fs::read_dir(snapshot.path().join("fixtures")).ok())
        .flatten()
        .flatten()
        .filter_map(|file| {
            let path = file.path();
            let name = path.file_stem()?.to_str()?.to_owned();
            (path.extension()? == "txt").then_some(())?;
            Some((name, std::fs::read_to_string(path).ok()?))
        })
        .collect();
    corpora.sort();
    corpora.dedup_by(|a, b| a.0 == b.0);
    corpora
}

/// `text` as at most `most` pieces of about `length` bytes, each ending where a character does.
fn pieces(text: &str, length: usize, most: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = text;
    while !rest.is_empty() && pieces.len() < most {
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

/// `text` as texts of at most `length` bytes: tokbench's documents, which end before a
/// character rather than after it.
fn documents(text: &str, length: usize, most: usize) -> Vec<&str> {
    let mut documents = Vec::new();
    let mut rest = text;
    while !rest.is_empty() && documents.len() < most {
        let mut end = length.min(rest.len());
        while end > 0 && !rest.is_char_boundary(end) {
            end -= 1;
        }
        if end == 0 {
            break;
        }
        let (document, after) = rest.split_at(end);
        documents.push(document);
        rest = after;
    }
    documents
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        (values[half - 1] + values[half]) / 2.0
    }
}

/// Every id of `pieces`, piece by piece.
fn ids_of(engine: &mut dyn Engine, pieces: &[&str]) -> Vec<Vec<u32>> {
    pieces
        .iter()
        .map(|piece| {
            let mut ids = Vec::new();
            engine.encode(piece, &mut ids);
            ids
        })
        .collect()
}

/// Megabytes a second over text not seen before: one slice of `pieces` untimed, then
/// [`PASSES`] more, each timed once. `None` if there are too few pieces for that.
fn warm(engine: &mut dyn Engine, pieces: &[&str]) -> Option<f64> {
    let each = pieces.len() / (PASSES + 1);
    if each == 0 {
        return None;
    }
    let mut ids = Vec::with_capacity(64 * 1024);
    for piece in &pieces[..each] {
        ids.clear();
        engine.encode(piece, &mut ids);
    }
    // The slices are not of one length, so what is compared is the time of a byte.
    let passes = (1..=PASSES)
        .map(|pass| {
            let slice = &pieces[pass * each..(pass + 1) * each];
            let bytes: usize = slice.iter().map(|piece| piece.len()).sum();
            let start = Instant::now();
            for piece in slice {
                ids.clear();
                engine.encode(piece, &mut ids);
                black_box(&ids);
            }
            start.elapsed().as_secs_f64() / bytes as f64
        })
        .collect();
    Some(1.0 / median(passes) / MIB)
}

/// Megabytes a second over `pieces`, once, by an engine that has seen nothing.
fn first(engine: &mut dyn Engine, pieces: &[&str]) -> f64 {
    let bytes: usize = pieces.iter().map(|piece| piece.len()).sum();
    let mut ids = Vec::with_capacity(64 * 1024);
    let start = Instant::now();
    for piece in pieces {
        ids.clear();
        engine.encode(piece, &mut ids);
        black_box(&ids);
    }
    bytes as f64 / MIB / start.elapsed().as_secs_f64()
}

/// The text of `ids`, and megabytes of it a second: the median of [`PASSES`].
fn decode(engine: &mut dyn Engine, ids: &[Vec<u32>]) -> (String, f64) {
    let mut whole = String::new();
    for ids in ids {
        engine.decode(ids, &mut whole);
    }
    let mut text = String::with_capacity(whole.len());
    let passes = (0..PASSES)
        .map(|_| {
            let start = Instant::now();
            for ids in ids {
                text.clear();
                engine.decode(ids, &mut text);
                black_box(&text);
            }
            start.elapsed().as_secs_f64()
        })
        .collect();
    let rate = whole.len() as f64 / MIB / median(passes);
    (whole, rate)
}

/// The median and the 99th percentile, in microseconds, of one document's encoding: each of
/// `documents` after the first timed once.
fn latency(engine: &mut dyn Engine, documents: &[&str]) -> (f64, f64) {
    let mut ids = Vec::with_capacity(DOCUMENT);
    engine.encode(documents[0], &mut ids);
    let mut times: Vec<f64> = documents[1..]
        .iter()
        .map(|document| {
            ids.clear();
            let start = Instant::now();
            engine.encode(document, &mut ids);
            let time = start.elapsed().as_secs_f64() * 1e6;
            black_box(&ids);
            time
        })
        .collect();
    times.sort_by(f64::total_cmp);
    let at = |percent: usize| times[(percent * times.len()).div_ceil(100).max(1) - 1];
    (at(50), at(99))
}

/// The distinct words of `text`, in an order that is the same every run.
fn vocabulary(text: &str) -> Vec<&str> {
    let mut words: Vec<&str> = text.split_whitespace().collect();
    words.sort_unstable();
    words.dedup();
    words
}

/// About `bytes` of text in which a word of `vocabulary` comes back `rate` times on average,
/// and the rate it has: tokbench's `synth_recurrence`.
///
/// The words are drawn evenly from the whole vocabulary, so that their lengths, and the tokens
/// to a byte, are the same at every rate: only the repeating changes.
fn recurring(vocabulary: &[&str], rate: f64, bytes: usize, seed: u64) -> (String, f64) {
    let mut state = seed | 1;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mean = vocabulary.iter().map(|word| word.len() + 1).sum::<usize>() as f64
        / vocabulary.len() as f64;
    let words = ((bytes as f64 / mean).ceil() as usize).max(1);
    let distinct = ((words as f64 / rate).ceil() as usize).clamp(1, vocabulary.len());
    let mut order: Vec<usize> = (0..vocabulary.len()).collect();
    for at in 0..distinct {
        let other = at + (random() % (order.len() - at) as u64) as usize;
        order.swap(at, other);
    }
    let pool = &order[..distinct];

    let mut text = String::with_capacity(bytes + 32);
    let mut used = vec![false; pool.len()];
    let (mut written, mut seen) = (0usize, 0usize);
    loop {
        let pick = (random() % pool.len() as u64) as usize;
        let word = vocabulary[pool[pick]];
        if !text.is_empty() && text.len() + 1 + word.len() > bytes {
            break;
        }
        if !std::mem::replace(&mut used[pick], true) {
            seen += 1;
        }
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(word);
        written += 1;
    }
    (text, written as f64 / seen.max(1) as f64)
}

/// The performance cores of this machine, or all of them where it does not tell them apart.
fn cores() -> usize {
    let all = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    std::process::Command::new("sysctl")
        .args(["-n", "hw.perflevel0.logicalcpu"])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok()?.trim().parse().ok())
        .filter(|&cores: &usize| cores > 0)
        .unwrap_or(all)
}

/// Megabytes a second with one of `engines` to a thread: every sixth piece encoded untimed by
/// each, then the rest shared out among them, timed from the first to the last.
fn threads(mut engines: Vec<Box<dyn Engine>>, pieces: &[&str]) -> f64 {
    let (seen, timed): (Vec<_>, Vec<_>) = pieces
        .iter()
        .enumerate()
        .partition(|(index, _)| index % 6 == 0);
    let timed: Vec<&str> = timed.into_iter().map(|(_, piece)| *piece).collect();
    for engine in &mut engines {
        let mut ids = Vec::new();
        for (_, piece) in &seen {
            ids.clear();
            engine.encode(piece, &mut ids);
        }
    }
    let bytes: usize = timed.iter().map(|piece| piece.len()).sum();
    let next = AtomicUsize::new(0);
    let (start, done) = (
        Barrier::new(engines.len() + 1),
        Barrier::new(engines.len() + 1),
    );
    let time = std::thread::scope(|scope| {
        for engine in &mut engines {
            let (next, start, done, timed) = (&next, &start, &done, &timed);
            scope.spawn(move || {
                let mut ids = Vec::with_capacity(4096);
                start.wait();
                while let Some(piece) = timed.get(next.fetch_add(1, Ordering::Relaxed)) {
                    ids.clear();
                    engine.encode(piece, &mut ids);
                    black_box(&ids);
                }
                done.wait();
            });
        }
        let begun = Instant::now();
        start.wait();
        done.wait();
        begun.elapsed().as_secs_f64()
    });
    bytes as f64 / MIB / time
}

/// A corpus the two agree on: its name, its pieces, and the ids of each.
type Checked<'a> = (&'a str, Vec<&'a str>, Vec<Vec<u32>>);

/// Which rows are run, and whether any cell's ids or text differed.
struct Run {
    words: Vec<String>,
    differ: bool,
}

impl Run {
    /// Whether the row named by `measurement`, `model` and `corpus` was asked for.
    fn wants(&self, measurement: &str, model: &str, corpus: &str) -> bool {
        let name = format!("{measurement}/{model}/{corpus}");
        self.words.iter().all(|word| name.contains(word.as_str()))
    }

    fn differs(&mut self, measurement: &str, model: &str, corpus: &str) {
        println!("{corpus:<26} the two differ: not timed ({measurement}/{model})");
        self.differ = true;
    }
}

fn heading(measurement: &str, model: &str, unit: &str) {
    println!("\n{measurement}/{model}, {unit}");
    println!(
        "{:<26} {:>12} {:>12} {:>8}",
        "", "scratchy", "tokenizers@1", "ratio"
    );
}

/// One row: ours, theirs, and how many times better ours is (`better` says which way is).
fn row(name: &str, ours: f64, theirs: f64, better: f64) {
    println!("{name:<26} {ours:>12.1} {theirs:>12.1} {better:>7.2}x");
}

fn summary(ratios: &[f64]) {
    if ratios.len() > 1 {
        let least = ratios.iter().copied().fold(f64::MAX, f64::min);
        println!(
            "{:<26} {:>12} {:>12} {:>7.2}x (least {least:.2}x)",
            "median",
            "",
            "",
            median(ratios.to_vec())
        );
    }
}

fn main() {
    // What cargo passes a bench (`--bench`) is no word of a row's name.
    let mut run = Run {
        words: std::env::args()
            .skip(1)
            .filter(|word| !word.starts_with('-'))
            .collect(),
        differ: false,
    };
    let corpora = corpora();
    if corpora.is_empty() {
        println!(
            "corpora: tokbench's corpora are not in the Hugging Face cache. To get them:\n  \
             hf download huggingface/tokbench-corpora --repo-type dataset --include 'fixtures/*.txt'"
        );
        return;
    }
    let english = corpora
        .iter()
        .find(|(name, _)| name == ENGLISH)
        .map(|(_, text)| text.as_str());

    for model in models::models() {
        let name = model.name;
        let shared = Arc::new(model.reference());
        let mut checked: Vec<Checked> = Vec::new();
        for (corpus, text) in &corpora {
            if !["encode", "first", "decode"]
                .iter()
                .any(|measurement| run.wants(measurement, name, corpus))
            {
                continue;
            }
            let pieces = pieces(text, PIECE, PIECES);
            let ids = ids_of(&mut Theirs::new(shared.clone()), &pieces);
            if ids_of(&mut ours(&model), &pieces) == ids {
                checked.push((corpus, pieces, ids));
            } else {
                run.differs("ids", name, corpus);
            }
        }

        let mut ratios = Vec::new();
        for (corpus, pieces, _) in &checked {
            if !run.wants("encode", name, corpus) {
                continue;
            }
            if ratios.is_empty() {
                heading("encode", name, "MiB/s");
            }
            let rates = warm(&mut ours(&model), pieces).zip(warm(&mut theirs(&model), pieces));
            match rates {
                Some((ours, theirs)) => {
                    row(corpus, ours, theirs, ours / theirs);
                    ratios.push(ours / theirs);
                }
                None => println!("{corpus:<26} too short for {PASSES} passes of its own text"),
            }
        }
        summary(&ratios);

        ratios.clear();
        for (corpus, pieces, _) in &checked {
            if !run.wants("first", name, corpus) {
                continue;
            }
            if ratios.is_empty() {
                heading("first", name, "MiB/s");
            }
            let (ours, theirs) = (
                first(&mut ours(&model), pieces),
                first(&mut theirs(&model), pieces),
            );
            row(corpus, ours, theirs, ours / theirs);
            ratios.push(ours / theirs);
        }
        summary(&ratios);

        ratios.clear();
        for (corpus, _, ids) in &checked {
            if !run.wants("decode", name, corpus) {
                continue;
            }
            if ratios.is_empty() {
                heading("decode", name, "MiB/s of text");
            }
            let (text, ours) = decode(&mut ours(&model), ids);
            let (expected, theirs) = decode(&mut Theirs::new(shared.clone()), ids);
            if text == expected {
                row(corpus, ours, theirs, ours / theirs);
                ratios.push(ours / theirs);
            } else {
                run.differs("decode", name, corpus);
            }
        }
        summary(&ratios);

        ratios.clear();
        for (corpus, text) in &corpora {
            if !run.wants("latency", name, corpus) {
                continue;
            }
            let documents = documents(text, DOCUMENT, DOCUMENTS + 1);
            if documents.len() < 2 {
                continue;
            }
            if ids_of(&mut ours(&model), &documents)
                != ids_of(&mut Theirs::new(shared.clone()), &documents)
            {
                run.differs("latency", name, corpus);
                continue;
            }
            if ratios.is_empty() {
                println!("\nlatency/{name}, microseconds for a text of at most {DOCUMENT} bytes");
                println!(
                    "{:<26} {:>12} {:>12} {:>8} {:>12} {:>12} {:>8}",
                    "", "p50", "theirs", "ratio", "p99", "theirs", "ratio"
                );
            }
            let (ours, theirs) = (
                latency(&mut ours(&model), &documents),
                latency(&mut theirs(&model), &documents),
            );
            println!(
                "{corpus:<26} {:>12.2} {:>12.2} {:>7.2}x {:>12.2} {:>12.2} {:>7.2}x",
                ours.0,
                theirs.0,
                theirs.0 / ours.0,
                ours.1,
                theirs.1,
                theirs.1 / ours.1
            );
            ratios.push(theirs.0 / ours.0);
        }
        summary(&ratios);

        let Some(english) = english else { continue };
        if run.wants("recurrence", name, ENGLISH) {
            let vocabulary = vocabulary(english);
            heading(
                "recurrence",
                name,
                "MiB/s by how often a word comes back (and tokens to a KiB)",
            );
            for (index, rate) in RATES.into_iter().enumerate() {
                let (text, rate) =
                    recurring(&vocabulary, rate, RECURRENCE_BYTES, 0x9E37 + index as u64);
                let pieces = pieces(&text, PIECE, usize::MAX);
                let ids = ids_of(&mut ours(&model), &pieces);
                let label = format!(
                    "{rate:.1}x ({:.0})",
                    ids.iter().map(Vec::len).sum::<usize>() as f64 * 1024.0 / text.len() as f64
                );
                if ids != ids_of(&mut Theirs::new(shared.clone()), &pieces) {
                    run.differs("recurrence", name, &label);
                    continue;
                }
                let rates =
                    warm(&mut ours(&model), &pieces).zip(warm(&mut theirs(&model), &pieces));
                if let Some((ours, theirs)) = rates {
                    row(&label, ours, theirs, ours / theirs);
                }
            }
        }

        if run.wants("scaling", name, ENGLISH) {
            let pieces = pieces(english, PIECE, usize::MAX);
            heading("scaling", name, "MiB/s by threads (and of one thread's)");
            let mut one = None;
            let mut count = 1;
            while count <= cores() {
                let rate = |engines: &dyn Fn() -> Vec<Box<dyn Engine>>| {
                    median((0..PASSES).map(|_| threads(engines(), &pieces)).collect())
                };
                let ours = rate(&|| {
                    (0..count)
                        .map(|_| Box::new(ours(&model)) as Box<dyn Engine>)
                        .collect()
                });
                let theirs = rate(&|| {
                    let tokenizer = Arc::new(model.reference());
                    (0..count)
                        .map(|_| Box::new(Theirs::new(tokenizer.clone())) as Box<dyn Engine>)
                        .collect()
                });
                let (ours_one, theirs_one) = *one.get_or_insert((ours, theirs));
                let label = format!(
                    "{count} ({:.0}% / {:.0}%)",
                    ours / ours_one / count as f64 * 100.0,
                    theirs / theirs_one / count as f64 * 100.0
                );
                row(&label, ours, theirs, ours / theirs);
                count *= 2;
            }
        }
    }

    if run.differ {
        println!("\ncorpora: the two tokenizers differed somewhere above");
        std::process::exit(1);
    }
}
