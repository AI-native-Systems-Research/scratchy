// SPDX-License-Identifier: Apache-2.0
//! A compiled tokenizer beside `tokenizers` 0.23 on the same file and the same text: how long
//! each takes to be ready, to encode, and to decode. One thread each.
//!
//! `cargo bench --bench versus`

use std::time::{Duration, Instant};

use scratchy_tokenizer::{Scratch, Specials};
use scratchy_tokenizer_tests::cases;

/// The quickest of a few runs.
fn best<T>(mut run: impl FnMut() -> T) -> Duration {
    (0..7)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(run());
            start.elapsed()
        })
        .min()
        .expect("seven runs")
}

fn main() {
    let once = concat!(
        include_str!("../../README.md"),
        include_str!("../../tests/data/sample.txt")
    );
    let text = once.repeat((1 << 20) / once.len() + 1);
    let mib = text.len() as f64 / (1 << 20) as f64;
    let rate = |time: Duration| format!("{:.0} MiB/s", mib / time.as_secs_f64());
    println!(
        "{:<10} {:>22} {:>24} {:>24} {:>26}",
        "", "ready", "encode, whole text", "encode, line by line", "decode"
    );
    for case in cases() {
        let load = best(|| tokenizers::Tokenizer::from_file(&case.file).expect("the file loads"));
        let mut oracle = tokenizers::Tokenizer::from_file(&case.file).expect("the file loads");
        oracle.with_padding(None);
        oracle.with_truncation(None).expect("no truncation");

        let (mut scratch, mut ids) = (Scratch::default(), Vec::new());
        let whole = best(|| {
            ids.clear();
            case.compiled
                .encode_with(&text, Specials::With, &mut scratch, &mut ids);
        });
        let lines = best(|| {
            ids.clear();
            for line in text.split_inclusive('\n') {
                case.compiled
                    .encode_with(line, Specials::With, &mut scratch, &mut ids);
            }
        });
        let their_whole = best(|| oracle.encode(text.as_str(), true).expect("it encodes"));
        let their_lines = best(|| {
            text.split_inclusive('\n')
                .map(|line| oracle.encode(line, true).expect("it encodes").len())
                .sum::<usize>()
        });

        ids.clear();
        case.compiled
            .encode_with(&text, Specials::With, &mut scratch, &mut ids);
        let mut decoded = String::new();
        let decode = best(|| {
            decoded.clear();
            case.compiled
                .decode_into(&ids, Specials::With, &mut decoded);
        });
        let their_decode = best(|| oracle.decode(&ids, false).expect("it decodes"));
        let tokens =
            |time: Duration| format!("{:.0} Mtok/s", ids.len() as f64 / time.as_secs_f64() / 1e6);

        println!(
            "{:<10} {:>22} {:>24} {:>24} {:>26}",
            case.name,
            format!("0 vs {load:.0?}"),
            format!("{} vs {}", rate(whole), rate(their_whole)),
            format!("{} vs {}", rate(lines), rate(their_lines)),
            format!("{} vs {}", tokens(decode), tokens(their_decode)),
        );
    }
}
