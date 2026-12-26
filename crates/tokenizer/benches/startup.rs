// SPDX-License-Identifier: Apache-2.0
//! What a tokenizer costs a process that has just started: this crate beside `tokenizers` 1.
//!
//! This crate has no load to time: the tokenizer is a `static`. What a new process does pay is
//! its first use, when the pages of the tables it touches are read in. `tokenizers` reads its
//! file first. So each sample is a new process, which times its own way to its first ids: for
//! this crate the first encode, for `tokenizers` the load and then the first encode. The
//! process's whole life is timed as well, beside one that uses no tokenizer.
//!
//! `cargo bench --bench startup [--features bench-gemma-4,…]`

mod models;

use std::process::Command;
use std::time::{Duration, Instant};

const TEXT: &str = "Hello, world! This is the first text of a process.";
const SAMPLES: usize = 30;

/// One sample, on one line, in nanoseconds: the time before the first encode could start (a
/// load, or nothing), the first encode, and the first decode.
fn child(who: &str, name: &str) {
    let model = models::models()
        .into_iter()
        .find(|model| model.name == name);
    let start = Instant::now();
    let (ready, first, decode) = match (who, model) {
        ("compiled", Some(model)) => {
            let ready = start.elapsed();
            let ids = model.compiled.encode(TEXT);
            let first = start.elapsed() - ready;
            assert!(!model.compiled.decode(&ids).is_empty());
            (ready, first, start.elapsed() - ready - first)
        }
        ("tokenizers", Some(model)) => {
            let reference = model.reference();
            let ready = start.elapsed();
            let encodings = reference
                .encode(TEXT, &models::encode_options())
                .wait()
                .expect("it encodes");
            let first = start.elapsed() - ready;
            let text = reference.decode(encodings[0].ids(), &models::decode_options());
            assert!(!text.expect("it decodes").is_empty());
            (ready, first, start.elapsed() - ready - first)
        }
        _ => (Duration::ZERO, Duration::ZERO, Duration::ZERO),
    };
    println!(
        "{} {} {}",
        ready.as_nanos(),
        first.as_nanos(),
        decode.as_nanos()
    );
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

/// The medians of a child's samples: ready, first encode, first decode, whole process.
fn measure(who: &str, name: &str) -> [Duration; 4] {
    let this = std::env::current_exe().expect("this bench's own path");
    let (mut readies, mut firsts, mut decodes, mut lives) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let output = Command::new(&this)
            .args(["--child", who, name])
            .output()
            .expect("a child");
        lives.push(start.elapsed());
        let line = String::from_utf8_lossy(&output.stdout);
        let mut nanos = line
            .split_whitespace()
            .map(|n| n.parse().expect("nanoseconds"));
        readies.push(Duration::from_nanos(nanos.next().expect("a ready time")));
        firsts.push(Duration::from_nanos(nanos.next().expect("an encode time")));
        decodes.push(Duration::from_nanos(nanos.next().expect("a decode time")));
    }
    [
        median(readies),
        median(firsts),
        median(decodes),
        median(lives),
    ]
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    if let [_, flag, who, name] = arguments.as_slice()
        && flag == "--child"
    {
        return child(who, name);
    }
    println!(
        "{:<20} {:<19} {:>10} {:>14} {:>14} {:>15}",
        "startup (median)", "", "load", "first encode", "first decode", "whole process"
    );
    let [_, _, _, life] = measure("nothing", "");
    println!(
        "{:<20} {:<19} {:>10} {:>14} {:>14} {life:>15.1?}",
        "(no tokenizer)", "", "", "", ""
    );
    for model in models::models() {
        for (who, label) in [
            ("compiled", "scratchy-tokenizer"),
            ("tokenizers", "tokenizers@1"),
        ] {
            let [ready, first, decode, life] = measure(who, model.name);
            println!(
                "{:<20} {label:<19} {ready:>10.1?} {first:>14.1?} {decode:>14.1?} {life:>15.1?}",
                model.name
            );
        }
    }
}
