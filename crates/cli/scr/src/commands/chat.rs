// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! The interactive `chat` CLI subcommand.
//!
//! `scr chat` supports two modes:
//! - **In-process** (with `--model`): loads the model locally using the `LLM`
//!   API and runs inference directly — no server needed.
//! - **Remote** (without `--model`, `fetch` builds only): connects to a running
//!   vLLM server's OpenAI-compatible API for streaming chat completions
//!   ([`super::remote`]).

#[cfg(feature = "chat")]
use std::io::{self, BufRead, Write};

use anyhow::{Context, Result};

use crate::args::ChatArgs;

// ---------------------------------------------------------------------------
// In-process chat (LLM API)
// ---------------------------------------------------------------------------

/// Collect per-token timestamps for benchmarking.
// Only the in-process (`chat`) path benchmarks; tests construct it too.
#[cfg(any(feature = "chat", test))]
struct BenchStats {
    startup_ms: f64,
    /// From the same start as `startup_ms` to the process's very first token: the warmup's, so
    /// it includes everything the first request pays that the timed (warm) request does not.
    first_token_ms: Option<f64>,
    first_token: Option<std::time::Instant>,
    token_times: Vec<std::time::Instant>,
    gen_start: std::time::Instant,
}

#[cfg(any(feature = "chat", test))]
impl BenchStats {
    fn new(startup_ms: f64, first_token_ms: Option<f64>) -> Self {
        Self {
            startup_ms,
            first_token_ms,
            first_token: None,
            token_times: Vec::new(),
            gen_start: std::time::Instant::now(),
        }
    }

    fn record_token(&mut self) {
        let now = std::time::Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
        }
        self.token_times.push(now);
    }

    fn print(&self, num_output_tokens: usize) {
        eprintln!();
        eprintln!("--- bench ---");
        eprintln!("startup     : {:.1} ms", self.startup_ms);
        if let Some(ms) = self.first_token_ms {
            eprintln!(
                "1st token   : {ms:.1} ms  (from the same start: the cold first request's token)"
            );
        }

        if let Some(first) = self.first_token {
            let ttft = first.duration_since(self.gen_start).as_secs_f64() * 1000.0;
            eprintln!("TTFT        : {ttft:.1} ms");
        }

        if self.token_times.len() >= 2 {
            let itls: Vec<f64> = self
                .token_times
                .windows(2)
                .map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1000.0)
                .collect();
            let mean_itl = itls.iter().sum::<f64>() / itls.len() as f64;
            eprintln!("mean ITL    : {mean_itl:.1} ms");
            // ⛔⛔⛔ THE MEAN HID A BIMODAL DISTRIBUTION FOR A WEEK. Repeat runs of the same prompt land in one
            // of two clusters — measured 25.39 ms and 26.37 ms with a 0.99 ms gap and NOTHING between them, and
            // only ~2 runs in 10 reach the fast one. A mean averages the two together, so "26.3" looked like
            // noise around one number instead of one draw from two states.
            //
            // ⭐ AND THE PER-TOKEN INTERVALS WERE ALREADY HERE AND THROWN AWAY: `token_times` holds every
            // timestamp. Printing the SHAPE costs nothing and is the difference between "a run is slow" and
            // "some tokens are slow", which have different causes and different fixes.
            let mut sorted = itls.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a duration"));
            let pct = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
            eprintln!(
                "  ITL p10/p50/p90 : {:.2} / {:.2} / {:.2} ms   min {:.2}  max {:.2}",
                pct(0.10),
                pct(0.50),
                pct(0.90),
                sorted[0],
                sorted[sorted.len() - 1]
            );
            // A histogram over the observed range, so two clusters are visible as two humps rather than
            // inferred from three quantiles.
            let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
            if hi > lo {
                const BINS: usize = 12;
                let mut h = [0usize; BINS];
                for v in &itls {
                    let i = (((v - lo) / (hi - lo)) * (BINS - 1) as f64).round() as usize;
                    h[i.min(BINS - 1)] += 1;
                }
                let peak = h.iter().copied().max().unwrap_or(1).max(1);
                for (i, c) in h.iter().enumerate() {
                    if *c == 0 {
                        continue;
                    }
                    let edge = lo + (hi - lo) * i as f64 / (BINS - 1) as f64;
                    eprintln!(
                        "  {edge:6.2} ms |{} {c}",
                        "#".repeat((*c * 24 / peak).max(1))
                    );
                }
            }
        }

        // Decode throughput: exclude TTFT, measure from first to last token.
        if let (Some(first), Some(last)) = (self.first_token, self.token_times.last()) {
            let decode_secs = last.duration_since(first).as_secs_f64();
            // num_output_tokens includes the first token, but decode_secs
            // starts after the first token, so we measure (N-1) intervals.
            if decode_secs > 0.0 && num_output_tokens > 1 {
                let tps = (num_output_tokens - 1) as f64 / decode_secs;
                eprintln!("tok/sec     : {tps:.1}");
            }
        }

        eprintln!("output toks : {num_output_tokens}");
        eprintln!("-------------");
    }
}

/// A one-shot chat's process ends here. The engine is quiesced — every step waited out, the
/// device's residency released ([`LLM::shutdown`]) — and then the process exits, because the
/// only work left is the driver's per-buffer teardown of the mapped GPU memory (measured #1756:
/// 250–300 ms per GiB, serialized — ~6.5 s for a 35B hybrid's whole-pool int8 KV, ~40 % of a
/// one-shot's wall time), which the OS performs itself at task death. An interactive owner that
/// keeps its process alive drops the engine instead and pays the release in full.
#[cfg(feature = "chat")]
fn exit_after_shutdown(llm: &mut scratchy_serving_api::llm::LLM, code: i32) -> ! {
    llm.shutdown();
    let _ = io::stdout().flush();
    std::process::exit(code);
}

/// What the in-process chat waits on between turns.
#[cfg(feature = "chat")]
enum Input {
    Line(String),
    End,
    /// A termination signal.
    Interrupt,
}

#[cfg(feature = "chat")]
fn run_chat_inproc(args: &ChatArgs, model: &str) -> Result<()> {
    use scratchy_serving_api::llm::{ChatMessage, LLM};
    use scratchy_serving_api::signal::termination_signal;

    // `init_tracing` honors `RUST_LOG` when set; "info" is just the default level so the
    // startup milestones (session ready, ladder built, KV pool sized, ...) still print without
    // it, matching `serve`/`batch`/`convert`. Set `RUST_LOG=debug` for the per-rung detail.
    scratchy_core_common::telemetry::init_tracing("info");

    let t0 = std::time::Instant::now();

    let mut builder = LLM::builder(model).dtype(&args.dtype);
    // Chat is strictly sequential — one blocking chat_stream call at a
    // time (REPL, -q, multi-prompt, and --bench alike), so exactly one
    // sequence is ever running. Declare that instead of inheriting the
    // server default (256): hybrid GDN arches reserve a recurrent-state
    // slot per max_num_seqs up-front (~61 MiB/slot on Qwen3.5-35B —
    // 15.7 GiB at the default, which is the difference between the 35B
    // fitting on a 32 GiB box or failing the budget guard).
    builder = builder.max_num_seqs(1);
    #[cfg(feature = "fetch")]
    if let Some(ref token) = args.hf_token {
        builder = builder.hf_token(token);
    }
    if let Some(len) = args.max_model_len {
        builder = builder.max_model_len(len);
    }
    // VLLM_GPU_MEMORY_UTILIZATION env override: lets perf-debugging
    // workflows shrink the KV cache without touching the API. Defaults
    // to 0.9 (LLM builder default) when unset.
    if let Ok(s) = std::env::var("VLLM_GPU_MEMORY_UTILIZATION")
        && let Ok(f) = s.parse::<f64>()
    {
        builder = builder.gpu_memory_utilization(f);
    }
    builder = builder.tensor_parallel_size(args.tensor_parallel_size);
    if let Some(ref tpl) = args.chat_template {
        builder = builder.chat_template(tpl.clone());
    }
    let mut llm = builder.build()?;
    let startup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // A termination signal stops the generation in flight after its current step and ends the
    // chat through its normal teardown — the device idle, its residency released — instead of
    // killing the process with GPU work in flight. A second signal exits at once.
    let (input_tx, input) = std::sync::mpsc::channel();
    let interrupter = llm.interrupter();
    let on_signal = input_tx.clone();
    tokio::runtime::Handle::current().spawn(async move {
        termination_signal().await;
        interrupter.interrupt();
        let _ = on_signal.send(Input::Interrupt);
        termination_signal().await;
        std::process::exit(130);
    });

    println!("Using model: {}", llm.model_name());

    let mut conversation: Vec<ChatMessage> = Vec::new();
    if let Some(ref system_prompt) = args.system_prompt {
        conversation.push(ChatMessage::system(system_prompt));
    }

    // Match Python's `vllm chat`: omit max_tokens so the server resolves it
    // to the full remaining context window, letting the model emit EOS
    // naturally. Base = the model's generation_config.json defaults
    // (temperature/top_p/top_k/min_p/repetition_penalty — e.g. Qwen3.5
    // thinkers ship 1.0/0.95/20 and loop endlessly without them);
    // explicit CLI flags override.
    let params = {
        let mut p = llm.default_sampling_params();
        // None => resolve to the full remaining window. Deliberately NOT
        // `.or(p.max_tokens)`: the struct default is the OpenAI 16,
        // which would silently cap chat at 16 tokens. Only an explicit
        // model recommendation (generation_config max_new_tokens) wins.
        p.max_tokens = args.max_tokens.or(llm.generation_max_new_tokens());
        if let Some(t) = args.temperature {
            p.temperature = t;
        }
        // The seed rides the params to the backend's sampler: seeded + temp > 0
        // is a reproducible draw; unseeded leaves the backend to derive one.
        p.seed = args.seed;
        Some(p)
    };

    // Non-interactive mode: --prompt (multi-turn) or --quick (single turn).
    let prompts: Vec<String> = if !args.prompt.is_empty() {
        args.prompt.clone()
    } else if let Some(ref q) = args.quick {
        vec![q.clone()]
    } else {
        vec![]
    };
    if !prompts.is_empty() {
        // In --bench mode, do a warmup first: untimed as a request, but its first token is the
        // process's first, so `1st token` reports `t0` → that token. The instant comes from the
        // returned output, NOT a text callback: a first token that decodes to no text (gpt-oss's
        // special channel openers, with skip_special_tokens) never fires one.
        let mut first_token_ms = None;
        if args.bench {
            conversation.push(ChatMessage::user(&prompts[0]));
            eprint!("(warmup) ");
            let warmup_params = scratchy_serving_api::llm::SamplingParams {
                max_tokens: Some(1),
                ..Default::default()
            };
            // ⛔ NOT `let _ =`. The warmup runs the SAME forward the timed prompt will, so an error
            // here is the model failing, not a benchmark nicety that can be skipped. Discarding it
            // left the failed request RUNNING and the next prompt unschedulable, which reached the
            // user as a HANG instead of the message the executor had already written.
            let warmup = llm
                .chat_stream(&conversation, Some(warmup_params), |_| {})
                .context("bench warmup forward failed")?;
            if let Some(at) = warmup.first_token_at {
                first_token_ms = Some(at.duration_since(t0).as_secs_f64() * 1000.0);
            }
            eprintln!("done");
            conversation.pop();
        }

        for (i, message) in prompts.iter().enumerate() {
            conversation.push(ChatMessage::user(message));

            let mut stats = args
                .bench
                .then(|| BenchStats::new(startup_ms, first_token_ms));

            if prompts.len() > 1 {
                eprintln!("[turn {}] {}", i + 1, message);
            }
            let output = llm.chat_stream(&conversation, params.clone(), |token| {
                print!("{token}");
                io::stdout().flush().ok();
                if let Some(ref mut s) = stats {
                    s.record_token();
                }
            })?;
            println!();

            // DIAGNOSTIC: print token IDs + finish reason so we can
            // see what the model actually produced (vs garbage tokens
            // or EOS).
            if std::env::var_os("VLLM_PRINT_TOKEN_IDS").is_some() {
                eprintln!(
                    "[diag] token_ids={:?} text={:?} finish_reason={:?}",
                    output.outputs[0].token_ids,
                    output.outputs[0].text,
                    output.outputs[0].finish_reason,
                );
            }

            if let Some(s) = stats {
                s.print(output.outputs[0].token_ids.len());
            }

            conversation.push(ChatMessage::assistant(&output.outputs[0].text));
            // A signal after the turn's last step: the turn finished, the run ends here —
            // through the same quiesce-and-exit, at the signal's own code.
            if input.try_recv().is_ok() {
                exit_after_shutdown(&mut llm, 130);
            }
        }
        // #32 tuning, step 1 — the pipelined step's host-segment table, at chat
        // end, only under --bench. The gate never leaves the CLI: the worker
        // accumulates unconditionally (a Duration add cannot cost a 24 ms step)
        // and hands the table to whoever asks; a backend that records no
        // pipelined step answers None by type.
        if args.bench
            && let Some(table) = scratchy_serving_api::step_segment_table()
        {
            eprintln!("{table}");
        }
        // The prompt-chunk table, the same gate and the same law: the worker
        // accumulates every chunk launch unconditionally and answers `None` by
        // type when none ran (the emulator, every decode-only run).
        if args.bench
            && let Some(table) = scratchy_serving_api::chunk_segment_table()
        {
            eprintln!("{table}");
        }
        exit_after_shutdown(&mut llm, 0);
    }

    // Lines come from a reader thread, so a signal ends the chat at the prompt too.
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if input_tx
                .send(Input::Line(line.trim_end().to_string()))
                .is_err()
            {
                return;
            }
        }
        let _ = input_tx.send(Input::End);
    });
    println!("Please enter a message for the chat model:");
    loop {
        print!("> ");
        io::stdout().flush().ok();
        let input = match input.recv() {
            Ok(Input::Line(line)) => line,
            Ok(Input::End) | Err(_) => break,
            Ok(Input::Interrupt) => {
                println!();
                exit_after_shutdown(&mut llm, 130);
            }
        };
        if input.is_empty() {
            continue;
        }
        conversation.push(ChatMessage::user(&input));

        let mut stats = args.bench.then(|| BenchStats::new(startup_ms, None));

        let output = llm.chat_stream(&conversation, params.clone(), |token| {
            print!("{token}");
            io::stdout().flush().ok();
            if let Some(ref mut s) = stats {
                s.record_token();
            }
        })?;
        println!();

        if let Some(s) = stats {
            s.print(output.outputs[0].token_ids.len());
        }

        conversation.push(ChatMessage::assistant(&output.outputs[0].text));
    }
    exit_after_shutdown(&mut llm, 0);
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

pub async fn run_chat(args: ChatArgs) -> Result<()> {
    // Local in-process mode needs the engine (`chat` feature). When a model is
    // resolved, run it locally; otherwise fall through to the remote client.
    #[cfg(feature = "chat")]
    if let Some(ref model) = args.resolved_model() {
        let model = model.clone();
        return tokio::task::spawn_blocking(move || run_chat_inproc(&args, &model))
            .await
            .context("chat task panicked")?;
    }
    // No local model (or no `chat` engine): talk to a running server.
    // Blocking end to end (see crate::http) — and this REPL already blocked on
    // `read_line`, so it belongs off the runtime either way.
    #[cfg(feature = "fetch")]
    return tokio::task::spawn_blocking(move || super::remote::run_chat_remote(&args))
        .await
        .context("chat task panicked")?;
    #[cfg(not(feature = "fetch"))]
    anyhow::bail!(
        "no model given: pass a local path or a cached HuggingFace model id (`-m`). Chatting with \
         a running server (`--url`) needs a build with the `fetch` feature"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bench_stats_no_tokens() {
        let stats = BenchStats::new(100.0, None);
        assert!(stats.first_token.is_none());
        assert!(stats.token_times.is_empty());
        assert!((stats.startup_ms - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_bench_stats_records_tokens() {
        let mut stats = BenchStats::new(50.0, None);
        stats.record_token();
        assert!(stats.first_token.is_some());
        assert_eq!(stats.token_times.len(), 1);

        stats.record_token();
        stats.record_token();
        assert_eq!(stats.token_times.len(), 3);
        // First token should not change after initial set.
        let first = stats.first_token.unwrap();
        assert!(stats.token_times[0] == first);
    }

    #[test]
    fn test_bench_stats_print_does_not_panic() {
        // With 0 tokens.
        let stats = BenchStats::new(10.0, None);
        stats.print(0);

        // With some tokens, and a warmup's first token.
        let mut stats = BenchStats::new(10.0, Some(40.0));
        stats.record_token();
        std::thread::sleep(std::time::Duration::from_millis(1));
        stats.record_token();
        stats.print(2);
    }
}
