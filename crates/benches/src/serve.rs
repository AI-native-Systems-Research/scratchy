// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `scr bench serve` — online serving benchmark.
//!
//! Sends concurrent HTTP requests to a running vLLM server (OpenAI-compatible
//! API) and measures per-request latency metrics: TTFT, TPOT, ITL, and
//! end-to-end latency (E2EL). `--dataset-name multi-turn` instead runs
//! closed-loop conversations against the chat endpoint and reports latency and
//! prefix-cache reuse per turn.

use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;
use rand_distr::Gamma;
use scratchy_serving_api::Tokenizer;

use crate::args::{BenchServeArgs, ServeDataset};
use crate::datasets;
use crate::http::{Agent, Semaphore};

/// Per-request result.
struct RequestResult {
    /// Time to first token (seconds).
    ttft: f64,
    /// Inter-token latencies (seconds) — one per token after the first.
    itl: Vec<f64>,
    /// Total end-to-end latency (seconds).
    e2el: f64,
    /// Number of output tokens generated.
    output_tokens: usize,
    /// SSE chunks that carried output (`is_progress`: what the timing clocks saw); 1 for a
    /// request whose only chunk was an empty final one (see `is_unstreamed`).
    chunks: usize,
    /// Timestamp (seconds since benchmark start) when request was sent.
    start_time: f64,
    success: bool,
    /// The text the stream carried, for `--save-detailed`.
    generated_text: String,
    /// Why the request failed; empty when it didn't (vLLM's `errors` entry).
    error: String,
    /// `usage.prompt_tokens_details.cached_tokens`, where the server sent it: the prompt tokens
    /// its prefix cache served.
    cached_tokens: Option<usize>,
    /// `usage.prompt_tokens`, where the server sent it.
    prompt_tokens: Option<usize>,
    /// The stream's last `finish_reason`, where it sent one: `length` for an answer that ran to
    /// its cap. A span query's stream carries no usage, so this is how its capped answers show.
    finish_reason: Option<String>,
}

impl RequestResult {
    fn failed(start_time: f64, e2el: f64, error: String) -> Self {
        eprintln!("Request failed: {error}");
        RequestResult {
            ttft: 0.0,
            itl: vec![],
            e2el,
            output_tokens: 0,
            chunks: 0,
            start_time,
            success: false,
            generated_text: String::new(),
            error,
            cached_tokens: None,
            prompt_tokens: None,
            finish_reason: None,
        }
    }

    /// Output tokens per text chunk: 1 where the server sends a token a chunk, more where a
    /// chunk carries several (speculative decoding, a server holding tokens back).
    fn tokens_per_chunk(&self) -> Option<f64> {
        (self.chunks > 0).then(|| self.output_tokens as f64 / self.chunks as f64)
    }
}

/// What a run measured.
struct Run {
    /// Every request sent.
    results: Vec<RequestResult>,
    /// Each request's prompt tokens, in `results`' order.
    input_lens: Vec<usize>,
    /// Prompt tokens over the successful requests.
    total_input_tokens: usize,
    /// Wall time of the measured requests (seconds).
    total_time: f64,
}

/// What every request of a run shares: where it goes and how it samples.
struct Client {
    agent: Agent,
    api_url: String,
    model: String,
    api_key: Option<String>,
    ignore_eos: bool,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i32>,
}

impl Client {
    /// Add the sampling knobs to a request body. Unset ones are left out
    /// rather than sent as null, so the server applies its own default.
    fn sampling(&self, body: &mut serde_json::Value) {
        if self.ignore_eos {
            body["ignore_eos"] = serde_json::json!(true);
        }
        if let Some(t) = self.temperature {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(p) = self.top_p {
            body["top_p"] = serde_json::json!(p);
        }
        if let Some(k) = self.top_k {
            body["top_k"] = serde_json::json!(k);
        }
    }

    fn post(
        &self,
        url: &str,
        body: &serde_json::Value,
        request_id: &str,
    ) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
        let mut req = self
            .agent
            .post(url)
            .header("content-type", "application/json")
            .header("x-request-id", request_id);
        if let Some(key) = &self.api_key {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        req.send(body.to_string().as_str())
    }
}

/// Fetch the first model name from the server's /v1/models endpoint.
fn get_model_from_server(agent: &Agent, base_url: &str) -> Result<String> {
    let url = format!("{base_url}/v1/models");
    let body = agent.get(&url).call()?.into_body().read_to_string()?;
    let resp: serde_json::Value = serde_json::from_str(&body)?;
    let model = resp["data"][0]["id"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("No models found on server at {base_url}"))?;
    Ok(model.to_string())
}

/// Send a single streaming completions request and measure timing.
fn send_request(
    client: &Client,
    prompt: &str,
    output_len: usize,
    request_id: &str,
    bench_start: Instant,
) -> RequestResult {
    // NOTE: `logprobs` omitted (rather than sent as null) so this bench
    // works against servers with strict OpenAI-schema validation
    // (mlx_lm.server, in particular, rejects `logprobs: null` because
    // it only accepts a bool). vLLM tolerates either.
    let mut body = serde_json::json!({
        "model": client.model,
        "prompt": prompt,
        "max_tokens": output_len,
        "stream": true,
        "stream_options": {"include_usage": true},
        "repetition_penalty": 1.0,
    });
    client.sampling(&mut body);
    send_body(client, &client.api_url, &body, request_id, bench_start)
}

/// Post one streaming request body and measure its timing: TTFT, ITL, E2EL, the server's token
/// counts, and the answer's text. The body is a completions or a chat one; their chunks carry
/// text as `text` and `delta.content`, both read here.
fn send_body(
    client: &Client,
    url: &str,
    body: &serde_json::Value,
    request_id: &str,
    bench_start: Instant,
) -> RequestResult {
    let request_start = Instant::now();
    let start_time = request_start.duration_since(bench_start).as_secs_f64();
    let mut first_token_time: Option<Instant> = None;
    let mut last_token_time = request_start;
    let mut itl = Vec::new();
    let mut output_tokens = 0usize;

    let resp = match client.post(url, body, request_id) {
        Ok(r) => r,
        Err(e) => {
            return RequestResult::failed(
                start_time,
                request_start.elapsed().as_secs_f64(),
                e.to_string(),
            );
        }
    };

    // The agent is built with `http_status_as_error(false)`, so a 4xx/5xx
    // arrives here as a normal response and the body is still readable.
    if !resp.status().is_success() {
        let status = resp.status();
        let body_text = resp.into_body().read_to_string().unwrap_or_default();
        return RequestResult::failed(
            start_time,
            request_start.elapsed().as_secs_f64(),
            format!("status {status}: {body_text}"),
        );
    }

    // Parse SSE stream. Reading straight off the body reader keeps the
    // timestamps below as close to arrival as we can get them.
    let mut reader = resp.into_body().into_reader();
    let mut chunk = [0u8; 8192];
    let mut buf = String::new();
    let mut usage_completion_tokens: Option<usize> = None;
    let mut cached_tokens: Option<usize> = None;
    let mut prompt_tokens: Option<usize> = None;
    let mut finish_reason: Option<String> = None;
    let mut chunks = 0usize;
    let mut generated_text = String::new();
    let mut last_choices_time: Option<Instant> = None;
    // Why the stream says the request failed, if it does: the first one wins.
    let mut failure: Option<String> = None;
    // Whether the client has read the server's `data: [DONE]`: a read error after that ends a
    // finished request, not a failed one. It helps only once `[DONE]` is parsed: a server that
    // resets right after sending it still fails the request when the reset beats this read.
    let mut done = false;

    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if !done => {
                failure.get_or_insert_with(|| format!("stream read failed: {e}"));
                break;
            }
            Err(_) => break,
        };
        buf.push_str(&String::from_utf8_lossy(&chunk[..n]));

        // Process complete SSE lines.
        while let Some(pos) = buf.find("\n\n") {
            let event = buf[..pos].to_string();
            buf = buf[pos + 2..].to_string();

            for line in event.lines() {
                let line = line.trim();
                if line == "data: [DONE]" {
                    done = true;
                    continue;
                }
                if let Some(data) = line.strip_prefix("data: ")
                    && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data)
                {
                    // Python's TTFT/ITL logic, counting every chunk that carries output
                    // (`is_progress`), text or not:
                    // - First such chunk → TTFT
                    // - Every subsequent one → ITL
                    // - `most_recent_timestamp` updated on every one
                    // Not only those with text: oMLX streams gpt-oss's reasoning as
                    // chunks whose text it strips, so a text-only clock started at the
                    // answer's end (TTFT 1.65 s where its first chunk came at 0.2 s).
                    if has_choices(&parsed) {
                        last_choices_time = Some(Instant::now());
                    }
                    if let Some(n) =
                        parsed["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()
                    {
                        cached_tokens = Some(n as usize);
                    }
                    if let Some(n) = parsed["usage"]["prompt_tokens"].as_u64() {
                        prompt_tokens = Some(n as usize);
                    }
                    if let Some(r) = parsed["choices"][0]["finish_reason"].as_str() {
                        finish_reason = Some(r.to_string());
                    }
                    if let Some(text) = chunk_text(&parsed) {
                        generated_text.push_str(text);
                    }
                    if is_progress(&parsed) {
                        let now = Instant::now();
                        chunks += 1;
                        if first_token_time.is_none() {
                            first_token_time = Some(now);
                        } else {
                            itl.push(now.duration_since(last_token_time).as_secs_f64());
                        }
                        last_token_time = now;
                    }
                    usage_completion_tokens = merge_usage(usage_completion_tokens, &parsed);
                    if let Some(why) = chunk_failure(&parsed) {
                        failure.get_or_insert(why);
                    }
                }
            }
        }
    }

    // A stream that ends the request as aborted or errored failed, whatever it streamed before:
    // a server whose engine stopped answers every request at once with an empty `abort`.
    if let Some(why) = failure {
        return RequestResult::failed(start_time, request_start.elapsed().as_secs_f64(), why);
    }

    // No chunk carried text, but the server did answer: mlx_lm.server holds
    // back undecodable bytes and flushes one empty final chunk. Time that one
    // chunk, as before, so the request reads as unstreamed, not failed.
    if first_token_time.is_none()
        && let Some(t) = last_choices_time
    {
        first_token_time = Some(t);
        last_token_time = t;
        chunks = 1;
    }

    // Prefer server-reported token count.
    if let Some(ct) = usage_completion_tokens {
        output_tokens = ct;
    }

    // Python: output.latency = most_recent_timestamp - st (last choices chunk time).
    let e2el = last_token_time.duration_since(request_start).as_secs_f64();
    let ttft = first_token_time
        .map(|t| t.duration_since(request_start).as_secs_f64())
        .unwrap_or(e2el);

    RequestResult {
        ttft,
        itl,
        e2el,
        output_tokens,
        chunks,
        start_time,
        success: first_token_time.is_some(),
        generated_text,
        error: String::new(),
        cached_tokens,
        prompt_tokens,
        finish_reason,
    }
}

/// The completion-token count so far, updated from one chunk. Usage can ride
/// on any chunk: llama.cpp sends it on its last one, which also has `choices`.
/// The count only grows within a request, so keep the largest: an interim
/// `completion_tokens: 0` must not undo the final one.
fn merge_usage(so_far: Option<usize>, chunk: &serde_json::Value) -> Option<usize> {
    match chunk["usage"]["completion_tokens"].as_u64() {
        Some(ct) => Some(so_far.unwrap_or(0).max(ct as usize)),
        None => so_far,
    }
}

fn has_choices(chunk: &serde_json::Value) -> bool {
    chunk
        .get("choices")
        .is_some_and(|c| c.as_array().is_some_and(|a| !a.is_empty()))
}

/// Why a streamed chunk says its request failed: an `error` object (an SSE error event; a null
/// one is no error), or a choice finished `abort` or `error`. `None` for any other chunk, `stop`
/// and `length` included: a request may stop early on its own (oMLX stops at EOS despite
/// `ignore_eos`), so the token count alone says nothing.
fn chunk_failure(chunk: &serde_json::Value) -> Option<String> {
    if let Some(err) = chunk.get("error").filter(|e| !e.is_null()) {
        let message = err["message"]
            .as_str()
            .map_or_else(|| err.to_string(), str::to_string);
        return Some(format!("error event: {message}"));
    }
    let choices = chunk["choices"].as_array()?;
    (choices.iter())
        .filter_map(|c| c["finish_reason"].as_str())
        .find(|r| matches!(*r, "abort" | "error"))
        .map(|r| format!("finish_reason {r}"))
}

/// Whether a streamed chunk is output: it carries a choice, and is none of a keepalive (oMLX's,
/// `"model": "keepalive"`, sent while it prefills), an empty closing chunk (llama.cpp ends
/// with one: no text, a `finish_reason`), or a chat delta that only names its role. Its text
/// may be empty: oMLX streams gpt-oss's reasoning tokens as chunks with their text stripped,
/// and they are still the decode.
fn is_progress(chunk: &serde_json::Value) -> bool {
    if !has_choices(chunk) || chunk["model"] == "keepalive" || only_a_role(chunk) {
        return false;
    }
    let closing = chunk["choices"][0]["finish_reason"].is_string();
    !(closing && chunk_text(chunk).is_none())
}

/// A chat chunk whose delta names its role and carries nothing generated: how a chat stream
/// opens, before prefill (OpenAI's API, oMLX), whatever oMLX's keepalive mode (#1051). An oMLX
/// 0.7.3 chat keepalive is one too, under the request's own model (jundot/omlx#4797), if oMLX
/// is not run with `--sse-keepalive-mode comment` as the Mac bench matrix runs it (#1056).
fn only_a_role(chunk: &serde_json::Value) -> bool {
    let Some(delta) = chunk["choices"][0]["delta"].as_object() else {
        return false;
    };
    delta.contains_key("role")
        && chunk_text(chunk).is_none()
        && delta.iter().all(|(k, v)| match k.as_str() {
            "role" => true,
            "content" => v.as_str().is_none_or(str::is_empty),
            _ => v.is_null(),
        })
}

/// The generated text a streamed chunk carries: `text` on the completions API;
/// on chat, `delta.content`, or a reasoning model's thinking, which scratchy
/// streams as `delta.reasoning` and vLLM as `delta.reasoning_content`. A
/// thinking chunk is a generated token like any other, as vLLM's bench counts
/// it. Keepalive and closing chunks carry none.
fn chunk_text(chunk: &serde_json::Value) -> Option<&str> {
    let first = chunk["choices"].as_array()?.first()?;
    let delta = &first["delta"];
    [
        &first["text"],
        &delta["content"],
        &delta["reasoning"],
        &delta["reasoning_content"],
    ]
    .into_iter()
    .find_map(|t| t.as_str().filter(|s| !s.is_empty()))
}

/// A request whose whole multi-token output arrived in one `choices` chunk
/// was never observed streaming: its first-chunk time is its end time, so
/// TTFT == E2EL and TPOT == 0 by construction, not by measurement.
/// mlx_lm.server does this whenever the tokens decode to no printable text
/// (random-token prompts often make models emit undecodable byte
/// fragments), holding them back and flushing one empty final chunk.
fn is_unstreamed(r: &RequestResult) -> bool {
    r.output_tokens > 1 && r.chunks <= 1
}

/// `50` for 50.0, `99.9` for 99.9: the percentile's name in labels and keys.
fn p_word(p: f64) -> String {
    if p == p.floor() {
        format!("{}", p as i64)
    } else {
        format!("{p}")
    }
}

/// Compute percentile of a sorted slice using linear interpolation
/// matching numpy.percentile(method='linear').
pub(crate) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = (p / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = lo + 1;
    if hi >= n {
        sorted[n - 1]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Arithmetic mean (0 for no samples).
fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

/// Compute standard deviation.
fn std_dev(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let variance = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;
    variance.sqrt()
}

/// Generate inter-request delays using a gamma distribution, matching Python's
/// `get_request_func()` methodology.
///
/// - `burstiness == 1.0`: Gamma(shape=1, scale=1/rate) = exponential (Poisson process)
/// - `burstiness < 1.0`: more bursty (clustered arrivals)
/// - `burstiness > 1.0`: more uniform (evenly spaced)
/// - `burstiness == inf`: constant delay = 1/rate
///
/// After generating raw delays, accumulates them cumulatively and normalizes
/// so that the total time span matches `num_prompts / rate`.
fn generate_request_delays(num_prompts: usize, rate: f64, burstiness: f64, seed: u64) -> Vec<f64> {
    if rate.is_infinite() || num_prompts <= 1 {
        return vec![0.0; num_prompts];
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    if burstiness.is_infinite() {
        // Constant delay.
        let delay = 1.0 / rate;
        let mut cumulative = vec![0.0];
        for i in 1..num_prompts {
            cumulative.push(delay * i as f64);
        }
        return cumulative;
    }

    // Gamma distribution: shape = burstiness, scale = 1 / (rate * burstiness)
    // When burstiness=1, this reduces to Exponential(rate).
    let shape = burstiness;
    let scale = 1.0 / (rate * burstiness);
    let gamma = Gamma::new(shape, scale).expect("Invalid gamma distribution parameters");

    // Generate raw delays and accumulate.
    let mut cumulative = Vec::with_capacity(num_prompts);
    cumulative.push(0.0);
    for _ in 1..num_prompts {
        let delay: f64 = rng.sample(gamma);
        cumulative.push(cumulative.last().unwrap() + delay);
    }

    // Normalize cumulative delays to match target total time.
    // Python: intervals *= target / sum(intervals), then cumsum.
    let actual_total = *cumulative.last().unwrap();
    let target_total = (num_prompts - 1) as f64 / rate;
    if actual_total > 0.0 {
        let scale_factor = target_total / actual_total;
        for t in &mut cumulative {
            *t *= scale_factor;
        }
    }

    cumulative
}

use rand::SeedableRng;

/// The benchmark is blocking end to end (see [`crate::http`]), so it runs on a
/// blocking thread rather than holding a runtime worker for its whole duration.
pub(crate) async fn run_bench_serve(args: BenchServeArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || run_bench_serve_blocking(args)).await?
}

fn run_bench_serve_blocking(args: BenchServeArgs) -> Result<()> {
    let agent = crate::http::agent(args.insecure);

    // Resolve model name.
    let model = match args.model_tag.as_ref().or(args.model.as_ref()) {
        Some(m) => m.clone(),
        None => {
            eprintln!("No --model specified, fetching from server...");
            get_model_from_server(&agent, &args.base_url)?
        }
    };

    let api_url = format!("{}{}", args.base_url, args.endpoint());
    eprintln!("vLLM Rust — serving benchmark");
    eprintln!("Model: {model}");
    eprintln!("API URL: {api_url}");
    eprintln!(
        "num_prompts: {}, input_len: {}, output_len: {}, request_rate: {}, burstiness: {}",
        args.num_prompts,
        args.input_len,
        args.output_len,
        if args.request_rate.is_infinite() {
            "inf".to_string()
        } else {
            format!("{:.1}", args.request_rate)
        },
        if args.burstiness.is_infinite() {
            "inf".to_string()
        } else {
            format!("{:.2}", args.burstiness)
        }
    );

    // Load tokenizer from HuggingFace hub (matches Python's get_tokenizer).
    // --tokenizer overrides the model name for tokenizer resolution, useful
    // when the model name isn't a valid HF repo (e.g. Ollama "llama3.2:3b").
    let tokenizer_id = args.tokenizer.as_deref().unwrap_or(&model);
    eprintln!("Loading tokenizer for {tokenizer_id}...");
    let tokenizer = {
        use scratchy_serving_engine::worker_factory::{Hub, resolve_model_path};

        // Use the same model resolution logic as scr serve
        let model_dir = resolve_model_path(tokenizer_id, None, &Hub::default())
            .map_err(|e| anyhow::anyhow!("Failed to resolve model path: {e}"))?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        scratchy_serving_api::Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?
    };

    if args.is_multi_turn() {
        if args.save_detailed {
            anyhow::bail!("--save-detailed keeps single-turn requests; a multi-turn run has none");
        }
        return run_multi_turn(&args, agent, api_url, &model, &tokenizer);
    }
    if args.is_task_dataset() {
        return run_tasks(&args, agent, api_url, &model, &tokenizer);
    }

    let client = Arc::new(Client {
        agent,
        api_url,
        model: model.clone(),
        api_key: args.api_key.clone(),
        ignore_eos: args.ignore_eos,
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
    });
    let run = run_prompts(&args, &client, &tokenizer)?;
    let total_time = run.total_time;

    // Compute metrics.
    let successful: Vec<&RequestResult> = run.results.iter().filter(|r| r.success).collect();
    let num_success = successful.len();
    let num_fail = run.results.len() - num_success;

    if num_success == 0 {
        anyhow::bail!("All {num_fail} requests failed. Check server connectivity and model name.");
    }

    let total_output_tokens: usize = successful.iter().map(|r| r.output_tokens).sum();
    let total_input_tokens = run.total_input_tokens;

    // TTFT/TPOT/ITL come only from requests the stream actually timed.
    let timed: Vec<&RequestResult> = successful
        .iter()
        .copied()
        .filter(|r| !is_unstreamed(r))
        .collect();
    let num_unstreamed = num_success - timed.len();

    let mut ttfts: Vec<f64> = timed.iter().map(|r| r.ttft).collect();
    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // TPOT = (e2el - ttft) / (output_tokens - 1) for requests with >1 token.
    let mut tpots: Vec<f64> = timed
        .iter()
        .filter(|r| r.output_tokens > 1)
        .map(|r| (r.e2el - r.ttft) / (r.output_tokens - 1) as f64)
        .collect();
    tpots.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut itls: Vec<f64> = timed.iter().flat_map(|r| r.itl.iter().copied()).collect();
    itls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let chunking = Chunking::of(&timed);

    let mut e2els: Vec<f64> = successful.iter().map(|r| r.e2el).collect();
    e2els.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Compute peak metrics matching Python's methodology.
    // Peak output tokens/s: bucket tokens into 1-second intervals.
    let peak_output_tps = compute_peak_output_tps(&successful, total_time);
    // Peak concurrent requests.
    let peak_concurrent = compute_peak_concurrent(&successful);

    let selected_metrics: Vec<&str> = args.percentile_metrics.split(',').collect();
    let selected_pcts: Vec<f64> = args
        .metric_percentiles
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    // Print summary (matches Python's benchmark_serving.py format).
    println!();
    println!("{:=^50}", " Serving Benchmark Result ");
    println!("{:<40} {:<10}", "Successful requests:", num_success);
    println!("{:<40} {:<10}", "Failed requests:", num_fail);
    if let Some(mc) = args.max_concurrency {
        println!("{:<40} {:<10}", "Maximum request concurrency:", mc);
    }
    if !args.request_rate.is_infinite() {
        println!(
            "{:<40} {:<10.2}",
            "Request rate configured (RPS):", args.request_rate
        );
    }
    println!("{:<40} {:<10.2}", "Benchmark duration (s):", total_time);
    println!("{:<40} {:<10}", "Total input tokens:", total_input_tokens);
    println!(
        "{:<40} {:<10}",
        "Total generated tokens:", total_output_tokens
    );
    println!(
        "{:<40} {:<10.2}",
        "Request throughput (req/s):",
        num_success as f64 / total_time
    );
    println!(
        "{:<40} {:<10.2}",
        "Output token throughput (tok/s):",
        total_output_tokens as f64 / total_time
    );
    println!(
        "{:<40} {:<10.2}",
        "Total token throughput (tok/s):",
        (total_input_tokens + total_output_tokens) as f64 / total_time
    );
    println!(
        "{:<40} {:<10.2}",
        "Peak output token throughput (tok/s):", peak_output_tps
    );
    println!(
        "{:<40} {:<10}",
        "Peak concurrent requests:", peak_concurrent
    );
    if num_unstreamed > 0 {
        println!(
            "{:<40} {:<10}",
            "Unstreamed requests (untimed):", num_unstreamed
        );
        eprintln!(
            "warning: {num_unstreamed}/{num_success} requests delivered all their tokens in a \
             single chunk, so their TTFT/TPOT/ITL are unobservable and were excluded; \
             E2EL and output throughput still count them"
        );
    }

    // Print per-metric stats (matches Python's process_one_metric format).
    let print_metric = |name: &str, header: &str, data: &[f64]| {
        if data.is_empty() {
            return;
        }
        let mean = mean(data);
        let median = percentile(data, 50.0);
        let sd = std_dev(data);
        println!("{:-^50}", header);
        println!(
            "{:<40} {:<10.2}",
            format!("Mean {name} (ms):"),
            mean * 1000.0
        );
        println!(
            "{:<40} {:<10.2}",
            format!("Median {name} (ms):"),
            median * 1000.0
        );
        println!("{:<40} {:<10.2}", format!("Std {name} (ms):"), sd * 1000.0);
        for &p in &selected_pcts {
            println!(
                "{:<40} {:<10.2}",
                format!("P{} {name} (ms):", p_word(p)),
                percentile(data, p) * 1000.0
            );
        }
    };

    for metric in &selected_metrics {
        match *metric {
            "ttft" => print_metric("TTFT", "Time to First Token", &ttfts),
            "tpot" => print_metric("TPOT", "Time per Output Token (excl. 1st token)", &tpots),
            "itl" => {
                print_metric("ITL", "Inter-token Latency", &itls);
                chunking.print();
            }
            "e2el" => print_metric("E2EL", "End-to-end Latency", &e2els),
            _ => eprintln!("Unknown metric: {metric}"),
        }
    }
    println!("{:=^50}", "");

    // Build JSON result object.
    let mut json = serde_json::json!({
        "duration": total_time,
        "completed": num_success,
        // Requests sent that errored or timed out. Every metric here covers
        // only the completed ones, so a reader must see when that is a subset.
        "failed": num_fail,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "request_throughput": num_success as f64 / total_time,
        // The rate offered, open loop; null for `inf`, a closed loop.
        "request_rate": args.request_rate.is_finite().then_some(args.request_rate),
        "output_throughput": total_output_tokens as f64 / total_time,
        "total_token_throughput": (total_input_tokens + total_output_tokens) as f64 / total_time,
        "peak_output_throughput": peak_output_tps,
        "peak_concurrent_requests": peak_concurrent,
        "unstreamed_requests": num_unstreamed,
    });
    let obj = json.as_object_mut().unwrap();
    chunking.add_json(obj);
    if args.save_detailed {
        add_detailed_json(obj, &run);
    }

    // No samples is "not measured" (null), never 0 ms.
    let add_metric_json =
        |obj: &mut serde_json::Map<String, serde_json::Value>, attr: &str, data: &[f64]| {
            let ms = |stat: fn(&[f64]) -> f64| (!data.is_empty()).then(|| stat(data) * 1000.0);
            obj.insert(format!("mean_{attr}_ms"), serde_json::json!(ms(mean)));
            obj.insert(
                format!("median_{attr}_ms"),
                serde_json::json!(ms(|d| percentile(d, 50.0))),
            );
            obj.insert(format!("std_{attr}_ms"), serde_json::json!(ms(std_dev)));
            for &p in &selected_pcts {
                let v = (!data.is_empty()).then(|| percentile(data, p) * 1000.0);
                obj.insert(format!("p{}_{attr}_ms", p_word(p)), serde_json::json!(v));
            }
        };

    for metric in &selected_metrics {
        match *metric {
            "ttft" => add_metric_json(obj, "ttft", &ttfts),
            "tpot" => add_metric_json(obj, "tpot", &tpots),
            "itl" => add_metric_json(obj, "itl", &itls),
            "e2el" => add_metric_json(obj, "e2el", &e2els),
            _ => {}
        }
    }

    write_results(&args, &model, &json)
}

/// How many tokens a stream chunk carried, over the timed requests.
///
/// ITL is the gap between text chunks, whatever the server packs into one: a token per chunk
/// for most engines, several under speculative decoding (scratchy sends a step's accepted
/// tokens together), and a held-back flush when a server defers undecodable bytes. A chunk
/// count alone can't tell those apart, so ITL stays per chunk, one rule for every engine
/// (#161), and this reports how many tokens a chunk carried beside it. ITL reads per token
/// only where a chunk is one token.
struct Chunking {
    /// The median of the requests' output tokens per chunk; `None` with no timed request.
    median_tokens_per_chunk: Option<f64>,
    /// Timed requests averaging more than [`Chunking::MULTI_TOKEN`] tokens a chunk.
    multi_token_requests: usize,
}

impl Chunking {
    /// Tokens a chunk above which a request's chunks carry several tokens.
    const MULTI_TOKEN: f64 = 1.5;

    fn of(timed: &[&RequestResult]) -> Self {
        let mut per_chunk: Vec<f64> = timed.iter().filter_map(|r| r.tokens_per_chunk()).collect();
        per_chunk.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Chunking {
            median_tokens_per_chunk: (!per_chunk.is_empty()).then(|| percentile(&per_chunk, 50.0)),
            multi_token_requests: per_chunk.iter().filter(|&&t| t > Self::MULTI_TOKEN).count(),
        }
    }

    fn print(&self) {
        let Some(median) = self.median_tokens_per_chunk else {
            return;
        };
        println!("{:<40} {:<10.2}", "Median tokens per chunk:", median);
        println!(
            "{:<40} {:<10}",
            format!("Requests over {} tokens/chunk:", Self::MULTI_TOKEN),
            self.multi_token_requests
        );
        if self.multi_token_requests > 0 {
            eprintln!(
                "note: ITL is the gap between stream chunks; {} requests averaged more than {} \
                 tokens a chunk, so their gaps span several tokens each",
                self.multi_token_requests,
                Self::MULTI_TOKEN
            );
        }
    }

    fn add_json(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        obj.insert(
            "median_tokens_per_chunk".into(),
            serde_json::json!(self.median_tokens_per_chunk),
        );
        obj.insert(
            "multi_token_chunk_requests".into(),
            serde_json::json!(self.multi_token_requests),
        );
    }
}

/// `--save-detailed`: every request's own figures, as vLLM's `vllm bench serve --save-detailed`
/// keeps them — parallel arrays in request order, latencies in seconds, `errors` empty for a
/// request that succeeded — plus `chunks`, which vLLM doesn't keep: the text chunks each stream
/// carried, so an ITL can be read per token afterwards.
fn add_detailed_json(obj: &mut serde_json::Map<String, serde_json::Value>, run: &Run) {
    let rs = &run.results;
    let mut put = |key: &str, v: serde_json::Value| {
        obj.insert(key.into(), v);
    };
    put("input_lens", serde_json::json!(run.input_lens));
    put(
        "output_lens",
        serde_json::json!(rs.iter().map(|r| r.output_tokens).collect::<Vec<_>>()),
    );
    put(
        "ttfts",
        serde_json::json!(rs.iter().map(|r| r.ttft).collect::<Vec<_>>()),
    );
    put(
        "itls",
        serde_json::json!(rs.iter().map(|r| &r.itl).collect::<Vec<_>>()),
    );
    put(
        "latencies",
        serde_json::json!(rs.iter().map(|r| r.e2el).collect::<Vec<_>>()),
    );
    put(
        "start_times",
        serde_json::json!(rs.iter().map(|r| r.start_time).collect::<Vec<_>>()),
    );
    put(
        "generated_texts",
        serde_json::json!(rs.iter().map(|r| &r.generated_text).collect::<Vec<_>>()),
    );
    put(
        "errors",
        serde_json::json!(rs.iter().map(|r| &r.error).collect::<Vec<_>>()),
    );
    put(
        "chunks",
        serde_json::json!(rs.iter().map(|r| r.chunks).collect::<Vec<_>>()),
    );
}

/// When a result's measured requests ran, as Unix seconds: from its `duration` back to `ended`,
/// the moment it is written, which is the moment they finished. So a cell can be placed in a log
/// kept by wall clock, the matrix's power log among them, to the millisecond.
fn stamp_window(json: &mut serde_json::Value, ended: f64) {
    let Some(duration) = json["duration"].as_f64() else {
        return;
    };
    let round = |t: f64| (t * 1000.0).round() / 1000.0;
    json["started_unix_s"] = serde_json::json!(round(ended - duration));
    json["ended_unix_s"] = serde_json::json!(round(ended));
}

/// Write the results JSON where `--output-json` and `--save-result` say, stamped with the wall
/// clock its requests ran over ([`stamp_window`]) and the concurrency it was run at.
fn write_results(args: &BenchServeArgs, model: &str, json: &serde_json::Value) -> Result<()> {
    let mut stamped = json.clone();
    // `--max-concurrency`, null when unset, as vLLM's `bench serve` saves it.
    stamped["max_concurrency"] = serde_json::json!(args.max_concurrency);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    stamp_window(&mut stamped, now.map_or(0.0, |d| d.as_secs_f64()));
    let json = &stamped;
    // --output-json: explicit path.
    if let Some(ref path) = args.output_json {
        std::fs::write(path, serde_json::to_string_pretty(json)?)?;
        eprintln!("Results written to {path}");
    }

    // --save-result: auto-generated filename.
    if args.save_result {
        let label = args.label.as_deref().unwrap_or("openai");
        let model_basename = model.rsplit('/').next().unwrap_or(model);
        let datetime = crate::timestamp_filename_tag("-");

        let filename = if let Some(ref name) = args.result_filename {
            name.clone()
        } else {
            let rate_str = if args.request_rate.is_infinite() {
                "inf".to_string()
            } else {
                format!("{:.0}", args.request_rate)
            };
            format!("{label}-{rate_str}qps-{model_basename}-{datetime}.json")
        };

        let dir = args.result_dir.as_deref().unwrap_or(".");
        std::fs::create_dir_all(dir)?;
        let path = std::path::PathBuf::from(dir).join(&filename);
        std::fs::write(&path, serde_json::to_string_pretty(json)?)?;
        eprintln!("Results saved to {}", path.display());
    }

    Ok(())
}

/// One `multi-turn` request: how long it took and what the server's `usage`
/// said about it.
struct TurnResult {
    /// 0-based position in its conversation.
    turn: usize,
    success: bool,
    /// Request sent to response body read (seconds). Nothing streams, so this
    /// is the TTFT only at `--output-len 1`.
    latency: f64,
    /// `usage.completion_tokens` (0 when the server sent none).
    output_tokens: usize,
    /// `usage.prompt_tokens`, when the server sent it.
    prompt_tokens: Option<usize>,
    /// `usage.prompt_tokens_details.cached_tokens`, when the server sent it.
    cached_tokens: Option<usize>,
}

/// What every `multi-turn` request shares: where it goes and how it samples.
struct ChatClient {
    agent: Agent,
    api_url: String,
    api_key: Option<String>,
    /// Every field of a request body but its `messages`.
    body: serde_json::Value,
}

impl ChatClient {
    fn new(args: &BenchServeArgs, agent: Agent, api_url: String, model: &str) -> Self {
        let mut body = serde_json::json!({
            "model": model,
            "max_tokens": args.output_len,
            "stream": false,
        });
        // As in `send_request`: unset knobs are left out rather than sent as
        // null, so the server applies its own default.
        if args.ignore_eos {
            body["ignore_eos"] = serde_json::json!(true);
        }
        if let Some(t) = args.temperature {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(p) = args.top_p {
            body["top_p"] = serde_json::json!(p);
        }
        if let Some(k) = args.top_k {
            body["top_k"] = serde_json::json!(k);
        }
        if let Some(kwargs) = &args.chat_template_kwargs {
            body["chat_template_kwargs"] = serde_json::Value::Object(kwargs.clone());
        }
        ChatClient {
            agent,
            api_url,
            api_key: args.api_key.clone(),
            body,
        }
    }

    /// Send one non-streaming chat request, timed to the end of its body.
    ///
    /// The server renders the chat template; the client never does, so every
    /// backend applies its own to the same `messages`.
    fn send(&self, messages: serde_json::Value, turn: usize, request_id: &str) -> TurnResult {
        let mut body = self.body.clone();
        body["messages"] = messages;
        let mut result = TurnResult {
            turn,
            success: false,
            latency: 0.0,
            output_tokens: 0,
            prompt_tokens: None,
            cached_tokens: None,
        };

        let request_start = Instant::now();
        let mut req = self
            .agent
            .post(&self.api_url)
            .header("content-type", "application/json")
            .header("x-request-id", request_id);
        if let Some(key) = &self.api_key {
            req = req.header("authorization", format!("Bearer {key}"));
        }
        let resp = match req.send(body.to_string().as_str()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Request failed: {e}");
                return result;
            }
        };
        let status = resp.status();
        let text = match resp.into_body().read_to_string() {
            Ok(text) => text,
            Err(e) => {
                eprintln!("Reading the response failed: {e}");
                return result;
            }
        };
        result.latency = request_start.elapsed().as_secs_f64();
        if !status.is_success() {
            eprintln!("Request failed with status {status}: {text}");
            return result;
        }
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&text) else {
            eprintln!("Request returned a body that is not JSON: {text}");
            return result;
        };

        let count = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let usage = &parsed["usage"];
        result.output_tokens = count(&usage["completion_tokens"]).unwrap_or(0);
        result.prompt_tokens = count(&usage["prompt_tokens"]);
        result.cached_tokens = count(&usage["prompt_tokens_details"]["cached_tokens"]);
        result.success = parsed["choices"].as_array().is_some_and(|c| !c.is_empty());
        result
    }
}

/// What a `multi-turn` run measured.
struct MultiTurnRun {
    /// Every request sent, conversation by conversation.
    results: Vec<TurnResult>,
    /// Requests per conversation.
    turns: usize,
    /// Requests the run meant to send: more than `results` when a failed
    /// turn ended its conversation early.
    planned: usize,
    /// Prompt tokens over the successful requests.
    total_input_tokens: usize,
    /// Wall time of the measured requests (seconds).
    total_time: f64,
}

/// `--dataset-name multi-turn`: conversations sharing one system prompt, run
/// closed loop — turn k+1 is sent once turn k has answered — with
/// `--max-concurrency` bounding the conversations in flight.
fn run_multi_turn(
    args: &BenchServeArgs,
    agent: Agent,
    api_url: String,
    model: &str,
    tokenizer: &Tokenizer,
) -> Result<()> {
    eprintln!(
        "multi-turn: {} turns per conversation, system_len: {}, user_len: {}, reply_len: {}",
        args.multi_turn_turns,
        args.multi_turn_system_len,
        args.multi_turn_user_len,
        args.multi_turn_reply_len
    );
    let count_tokens = |text: &str| datasets::token_count(tokenizer, text);
    let spec = |conversations| datasets::MultiTurnSpec {
        conversations,
        turns: args.multi_turn_turns,
        system_len: args.multi_turn_system_len,
        user_len: args.multi_turn_user_len,
        reply_len: args.multi_turn_reply_len,
    };
    eprintln!(
        "Generating {} conversations sharing one ~{}-token system prompt...",
        args.num_prompts, args.multi_turn_system_len
    );
    let dataset = Arc::new(datasets::generate_multi_turn(
        &count_tokens,
        &spec(args.num_prompts),
        args.seed,
    )?);
    let turns = dataset.turns();
    if args.output_len > 1 {
        eprintln!(
            "note: multi-turn requests are not streamed, so at --output-len {} the per-turn \
             latency includes decode; --output-len 1 makes it the TTFT",
            args.output_len
        );
    }
    let client = Arc::new(ChatClient::new(args, agent, api_url, model));

    // Throwaway conversations come from a disjoint seed, so even their system
    // prompt is not the measured one. The pre-flight is conversation 0's
    // first turn; the warmups walk the rest in order, a conversation's turns
    // back to back as in the run.
    let throwaway = datasets::generate_multi_turn(
        &count_tokens,
        &spec(1 + args.num_warmups.div_ceil(turns)),
        datasets::throwaway_seed(args.seed),
    )?;
    preflight(|| {
        client
            .send(throwaway.messages(0, 0), 0, "preflight")
            .success
    })?;
    warm_up(args.num_warmups, |i| {
        let (conv, turn) = (1 + i / turns, i % turns);
        client.send(throwaway.messages(conv, turn), turn, &format!("warmup-{i}"));
    });

    let num_conversations = dataset.num_conversations();
    let pb = progress_bar(args, num_conversations * turns);
    let semaphore = args.max_concurrency.map(|n| Arc::new(Semaphore::new(n)));
    // `--request-rate` paces conversation starts.
    let cumulative_delays = generate_request_delays(
        num_conversations,
        args.request_rate,
        args.burstiness,
        args.seed.wrapping_add(42),
    );

    let benchmark_start = Instant::now();
    let mut handles = Vec::with_capacity(num_conversations);
    for (conv, &start_at) in cumulative_delays.iter().enumerate() {
        wait_until(benchmark_start, start_at);

        let client = client.clone();
        let dataset = dataset.clone();
        let pb = pb.clone();
        // As for single prompts, but the permit is held for the whole
        // conversation.
        let permit = semaphore.as_ref().map(|s| s.acquire_owned());
        handles.push(std::thread::spawn(move || {
            let _permit = permit;
            let mut sent = Vec::with_capacity(turns);
            for turn in 0..turns {
                let request_id = format!("bench-{conv}-{turn}");
                let result = client.send(dataset.messages(conv, turn), turn, &request_id);
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                let ok = result.success;
                sent.push(result);
                // The next turn would be timed against a cache this one may
                // never have filled, so a failure ends the conversation.
                if !ok {
                    break;
                }
            }
            sent
        }));
    }

    let conversations = join_all(handles)?;
    let total_time = benchmark_start.elapsed().as_secs_f64();
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }

    // The server's prompt count includes the chat template; the content count
    // is the floor to fall back on when it sends none.
    let mut total_input_tokens = 0;
    for (conv, sent) in conversations.iter().enumerate() {
        for r in sent.iter().filter(|r| r.success) {
            total_input_tokens += r
                .prompt_tokens
                .unwrap_or_else(|| dataset.content_tokens(conv, r.turn));
        }
    }
    let run = MultiTurnRun {
        results: conversations.into_iter().flatten().collect(),
        turns,
        planned: num_conversations * turns,
        total_input_tokens,
        total_time,
    };
    report_multi_turn(args, model, &run)
}

/// Print a `multi-turn` run's summary and per-turn table, and write its JSON.
fn report_multi_turn(args: &BenchServeArgs, model: &str, run: &MultiTurnRun) -> Result<()> {
    let num_success = run.results.iter().filter(|r| r.success).count();
    let num_fail = run.planned - num_success;
    if num_success == 0 {
        anyhow::bail!("All {num_fail} requests failed. Check server connectivity and model name.");
    }
    let total_output_tokens: usize = run
        .results
        .iter()
        .filter(|r| r.success)
        .map(|r| r.output_tokens)
        .sum();
    let total_time = run.total_time;
    let total_input_tokens = run.total_input_tokens;
    let selected_pcts: Vec<f64> = args
        .metric_percentiles
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let per_turn = turn_stats(&run.results, run.turns);

    println!();
    println!("{:=^50}", " Serving Benchmark Result ");
    println!("{:<40} {:<10}", "Successful requests:", num_success);
    println!("{:<40} {:<10}", "Failed requests:", num_fail);
    if let Some(mc) = args.max_concurrency {
        println!("{:<40} {:<10}", "Maximum conversation concurrency:", mc);
    }
    if !args.request_rate.is_infinite() {
        println!(
            "{:<40} {:<10.2}",
            "Conversation rate configured (conv/s):", args.request_rate
        );
    }
    println!("{:<40} {:<10.2}", "Benchmark duration (s):", total_time);
    println!("{:<40} {:<10}", "Total input tokens:", total_input_tokens);
    println!(
        "{:<40} {:<10}",
        "Total generated tokens:", total_output_tokens
    );
    println!(
        "{:<40} {:<10.2}",
        "Request throughput (req/s):",
        num_success as f64 / total_time
    );
    print_turn_table(&per_turn, &selected_pcts);
    println!("{:=^50}", "");

    let mut json = serde_json::json!({
        "duration": total_time,
        "completed": num_success,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "request_throughput": num_success as f64 / total_time,
        "output_throughput": total_output_tokens as f64 / total_time,
        "total_token_throughput": (total_input_tokens + total_output_tokens) as f64 / total_time,
    });
    let obj = json.as_object_mut().unwrap();
    // Per turn, 1-based. "ttft" is the request latency: see `ChatClient::send`.
    for (k, turn) in per_turn.iter().enumerate().map(|(i, t)| (i + 1, t)) {
        let ms = |p| (!turn.latencies.is_empty()).then(|| percentile(&turn.latencies, p) * 1000.0);
        obj.insert(
            format!("completed_turn{k}"),
            serde_json::json!(turn.completed),
        );
        obj.insert(
            format!("median_ttft_ms_turn{k}"),
            serde_json::json!(ms(50.0)),
        );
        for &p in &selected_pcts {
            obj.insert(
                format!("p{}_ttft_ms_turn{k}", p_word(p)),
                serde_json::json!(ms(p)),
            );
        }
        obj.insert(
            format!("mean_prompt_tokens_turn{k}"),
            serde_json::json!(turn.mean_prompt_tokens),
        );
        obj.insert(
            format!("mean_cached_tokens_turn{k}"),
            serde_json::json!(turn.mean_cached_tokens),
        );
    }

    write_results(args, model, &json)
}

/// One turn's slice of a `multi-turn` run.
struct TurnStats {
    /// Successful requests at this turn.
    completed: usize,
    /// Their latencies (seconds), sorted.
    latencies: Vec<f64>,
    /// `None` when no request at this turn reported a prompt size.
    mean_prompt_tokens: Option<f64>,
    /// `None` when the server reported no cached tokens anywhere in the run.
    mean_cached_tokens: Option<f64>,
}

/// Break a `multi-turn` run's successful requests out per turn.
///
/// scratchy leaves `prompt_tokens_details` out when nothing was reused, so a
/// missing cached count reads as 0 once the server has reported one anywhere
/// in the run. A server that never reports one gets null, not a made-up 0.
fn turn_stats(results: &[TurnResult], turns: usize) -> Vec<TurnStats> {
    let ok = || results.iter().filter(|r| r.success);
    let reports_cached = ok().any(|r| r.cached_tokens.is_some());
    (0..turns)
        .map(|turn| {
            let at: Vec<&TurnResult> = ok().filter(|r| r.turn == turn).collect();
            let mut latencies: Vec<f64> = at.iter().map(|r| r.latency).collect();
            latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let prompt: Vec<f64> = at
                .iter()
                .filter_map(|r| r.prompt_tokens)
                .map(|n| n as f64)
                .collect();
            let cached: Vec<f64> = at
                .iter()
                .map(|r| r.cached_tokens.unwrap_or(0) as f64)
                .collect();
            TurnStats {
                completed: at.len(),
                latencies,
                mean_prompt_tokens: (!prompt.is_empty()).then(|| mean(&prompt)),
                mean_cached_tokens: (reports_cached && !cached.is_empty()).then(|| mean(&cached)),
            }
        })
        .collect()
}

fn print_turn_table(stats: &[TurnStats], pcts: &[f64]) {
    let tokens = |v: Option<f64>| v.map_or_else(|| "-".to_string(), |v| format!("{v:.0}"));
    println!("{:-^50}", "Per-turn Latency (TTFT at --output-len 1)");
    let mut header = format!("{:<6}{:>6}{:>12}", "Turn", "Done", "Median ms");
    for &p in pcts {
        header += &format!("{:>10}", format!("P{} ms", p_word(p)));
    }
    println!("{header}{:>12}{:>12}", "Prompt tok", "Cached tok");
    for (k, turn) in stats.iter().enumerate() {
        let ms = |p| {
            if turn.latencies.is_empty() {
                "-".to_string()
            } else {
                format!("{:.2}", percentile(&turn.latencies, p) * 1000.0)
            }
        };
        let mut row = format!("{:<6}{:>6}{:>12}", k + 1, turn.completed, ms(50.0));
        for &p in pcts {
            row += &format!("{:>10}", ms(p));
        }
        println!(
            "{row}{:>12}{:>12}",
            tokens(turn.mean_prompt_tokens),
            tokens(turn.mean_cached_tokens)
        );
    }
}

/// The most tokens of natural text the `natural` dataset reads from its corpus: enough distinct
/// slices for any run, and a few seconds to tokenize, of a 670 MB ShareGPT file.
const NATURAL_CORPUS_TOKENS: usize = 2_000_000;

/// `random` / `sharegpt` / `natural`: one streamed completion per prompt, open loop.
fn run_prompts(args: &BenchServeArgs, client: &Arc<Client>, tokenizer: &Tokenizer) -> Result<Run> {
    // The natural-text corpus, once, for the measured prompts and the warmups alike.
    let natural = if args.dataset_name == ServeDataset::Natural {
        let path = (args.dataset_path.as_ref())
            .ok_or_else(|| anyhow::anyhow!("--dataset-path is required for natural dataset"))?;
        eprintln!("Loading the natural-text corpus from {path}...");
        let corpus = datasets::sharegpt_corpus(Path::new(path), tokenizer, NATURAL_CORPUS_TOKENS)?;
        eprintln!("Loaded {} tokens of natural text", corpus.len());
        Some(corpus)
    } else {
        None
    };
    let prompt_entries = if let Some(corpus) = &natural {
        datasets::natural_slices(
            tokenizer,
            corpus,
            args.num_prompts,
            args.input_len,
            args.output_len,
            args.seed,
        )?
    } else if args.dataset_name == ServeDataset::Sharegpt {
        let dataset_path = args
            .dataset_path
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--dataset-path is required for sharegpt dataset"))?;
        eprintln!("Loading ShareGPT dataset from {dataset_path}...");
        let samples = datasets::load_sharegpt(
            Path::new(dataset_path),
            tokenizer,
            args.num_prompts,
            None,
            args.seed,
        )?;
        eprintln!("Loaded {} samples from ShareGPT dataset", samples.len());
        samples
    } else {
        eprintln!(
            "Generating {} random prompts (matching Python RandomDataset)...",
            args.num_prompts
        );
        datasets::generate_random(
            tokenizer,
            args.num_prompts,
            args.input_len,
            args.output_len,
            args.random_range_ratio,
            args.random_prefix_len,
            args.seed,
        )?
    };

    // Random-token throwaways for ShareGPT too: any other sample of the file
    // could be one of the measured ones. Natural text's are natural slices from a disjoint seed.
    let throwaway = if let Some(corpus) = &natural {
        datasets::natural_slices(
            tokenizer,
            corpus,
            1 + args.num_warmups,
            args.input_len,
            args.output_len,
            datasets::throwaway_seed(args.seed),
        )?
    } else {
        datasets::generate_random(
            tokenizer,
            1 + args.num_warmups,
            args.input_len,
            args.output_len,
            args.random_range_ratio,
            args.random_prefix_len,
            datasets::throwaway_seed(args.seed),
        )?
    };
    let send_throwaway = |i: usize, request_id: &str| {
        let p = &throwaway[i];
        let output_len = p.expected_output_len.min(args.output_len);
        send_request(client, &p.prompt, output_len, request_id, Instant::now())
    };
    preflight(|| send_throwaway(0, "preflight").success)?;
    warm_up(args.num_warmups, |i| {
        send_throwaway(1 + i, &format!("warmup-{i}"));
    });

    let num_prompts = prompt_entries.len();
    let prompt_lens: Vec<usize> = prompt_entries.iter().map(|p| p.prompt_len).collect();
    let pb = progress_bar(args, num_prompts);
    let semaphore = args.max_concurrency.map(|n| Arc::new(Semaphore::new(n)));

    // Generate request schedule using gamma distribution delays.
    let cumulative_delays = generate_request_delays(
        num_prompts,
        args.request_rate,
        args.burstiness,
        args.seed.wrapping_add(42),
    );

    let benchmark_start = Instant::now();
    let mut handles = Vec::with_capacity(num_prompts);
    let output_cap = args.sharegpt_max_output_len.unwrap_or(usize::MAX);

    for (i, entry) in prompt_entries.into_iter().enumerate() {
        wait_until(benchmark_start, cumulative_delays[i]);

        let client = client.clone();
        let pb = pb.clone();
        let request_id = format!("bench-{i}");

        // A thread per in-flight request. `--max-concurrency` bounds how many
        // exist at once, and the permit is acquired HERE rather than inside
        // the thread so the pacing loop blocks instead of running ahead and
        // spawning threads that would only queue — the same back-pressure the
        // async version got from awaiting the permit before spawning.
        let permit = semaphore.as_ref().map(|s| s.acquire_owned());
        handles.push(std::thread::spawn(move || {
            // Held for the request's lifetime; returned on drop, including on
            // unwind, so a failed request cannot shrink the concurrency bound.
            let _permit = permit;
            let result = send_request(
                &client,
                &entry.prompt,
                entry.expected_output_len.min(output_cap),
                &request_id,
                benchmark_start,
            );
            if let Some(ref pb) = pb {
                pb.inc(1);
            }
            result
        }));
    }

    let results = join_all(handles)?;
    let total_time = benchmark_start.elapsed().as_secs_f64();
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }

    let total_input_tokens = results
        .iter()
        .zip(&prompt_lens)
        .filter(|(r, _)| r.success)
        .map(|(_, &len)| len)
        .sum();
    Ok(Run {
        results,
        input_lens: prompt_lens,
        total_input_tokens,
        total_time,
    })
}

/// A dataset workload's units to sample from, and its warmups where it builds them apart (None:
/// [`run_tasks`] draws them from the units).
type Loaded = (
    String,
    Vec<Vec<crate::workloads::Task>>,
    Option<Vec<crate::workloads::Task>>,
);

/// The tasks of a dataset workload ([`crate::workloads`]), loaded from its loader, those whose
/// prompt fits `--max-prompt-tokens`, then `--num-prompts` of them sampled by `--seed` (and the
/// warmups from a seed disjoint from it).
fn load_tasks(args: &BenchServeArgs, tokenizer: &Tokenizer) -> Result<Loaded> {
    use crate::args::RagSource;
    use crate::workloads::chat_tasks;
    let count = |t: &str| datasets::token_count(tokenizer, t);
    match args.dataset_name {
        // Units of one conversation each: sampled whole, so no turn is sent without the ones
        // before it.
        ServeDataset::SharegptMultiTurn => {
            let path = (args.dataset_path.as_ref()).ok_or_else(|| {
                anyhow::anyhow!("--dataset-path is required for sharegpt-multi-turn")
            })?;
            let conversations = datasets::load_sharegpt_conversations(Path::new(path))?;
            let reply = |t: &str| count(t).unwrap_or(0);
            let units: Vec<Vec<_>> = (conversations.iter())
                .map(|c| chat_tasks(c, &reply))
                .collect();
            return Ok((
                "sharegpt-multi-turn".to_string(),
                fitting_units(args, tokenizer, units),
                None,
            ));
        }
        // Built to size from the seed: no dataset to sample from, so --num-prompts questions in
        // groups of --shared-prefix-per-group. The warmups are groups of their own, from streams
        // the measured groups never use: drawn from the same groups, they cached a measured
        // group's prompt before it was timed.
        ServeDataset::SharedPrefix => {
            let text = |stream: u64, len: usize| {
                datasets::seeded_text(&count, args.seed, stream, len).unwrap_or_default()
            };
            let (tasks, warmups) = shared_prefix_workload(args, &text);
            let name = if args.no_reuse {
                "shared-prefix-control"
            } else {
                "shared-prefix"
            };
            return Ok((
                name.to_string(),
                tasks.into_iter().map(|t| vec![t]).collect(),
                warmups,
            ));
        }
        _ => {}
    }
    // The other loaders read the first N records; take enough that the sample is drawn from many.
    #[cfg(feature = "datasets")]
    let pool = (args.num_prompts + args.num_warmups + 1).max(200);
    let (name, all) = match args.dataset_name {
        ServeDataset::Longbench => (
            format!("longbench-v2-{}", args.longbench_length),
            crate::longbench::tasks(&args.longbench_length, args.output_len)?,
        ),
        _ => match args.rag_source {
            // Every record: the dev set is ordered by hops, its first 200 all 2-hop.
            RagSource::Musique => ("musique".to_string(), crate::musique::tasks(usize::MAX)?),
            #[cfg(feature = "datasets")]
            RagSource::TwoWiki => ("2wikimqa".to_string(), crate::multihop::tasks(pool)?),
            #[cfg(feature = "datasets")]
            RagSource::Hotpotqa => ("hotpotqa".to_string(), crate::hotpotqa::tasks(pool)?),
            #[cfg(not(feature = "datasets"))]
            other => anyhow::bail!(
                "--rag-source {other:?} needs scr built with the bench crate's `datasets` feature"
            ),
        },
    };
    let units = all.into_iter().map(|t| vec![t]).collect();
    Ok((name, fitting_units(args, tokenizer, units), None))
}

/// The shared-prefix workload's measured questions, and its warmups (None without any): the
/// measured ones `--num-prompts` questions in groups of `--shared-prefix-per-group`, the warmups
/// groups of their own from text streams the measured ones never use. `text(stream, len)` is
/// seeded text of that stream.
fn shared_prefix_workload(
    args: &BenchServeArgs,
    text: &dyn Fn(u64, usize) -> String,
) -> (
    Vec<crate::workloads::Task>,
    Option<Vec<crate::workloads::Task>>,
) {
    let per = args.shared_prefix_per_group.max(1);
    let build = |first: u64, n: usize| {
        let prefix = |g: u64| text(first + g, args.shared_prefix_len);
        let question = |q: u64| text(10_000_000 + first + q, args.shared_prefix_question_len);
        let groups = n.div_ceil(per).max(1);
        crate::workloads::shared_prefix_tasks(groups, per, !args.no_reuse, &prefix, &question)
    };
    let warmups = (args.num_warmups > 0).then(|| {
        let mut w = build(SHARED_PREFIX_WARMUP_STREAMS, args.num_warmups);
        w.truncate(args.num_warmups);
        w
    });
    (build(0, args.num_prompts), warmups)
}

/// The shared-prefix warmups' streams start here. The measured ones take a group's prefix from 0
/// up, the control's from 1,000,000 up and the questions' from 10,000,000 up; the warmups', each
/// that plus this, never meet them at any size a run reaches.
const SHARED_PREFIX_WARMUP_STREAMS: u64 = 5_000_000;

/// The units whose every prompt fits `--max-prompt-tokens`: a conversation one of whose turns does
/// not fit is left out whole.
fn fitting_units(
    args: &BenchServeArgs,
    tokenizer: &Tokenizer,
    units: Vec<Vec<crate::workloads::Task>>,
) -> Vec<Vec<crate::workloads::Task>> {
    let fits = |t: &crate::workloads::Task| {
        args.max_prompt_tokens.is_none_or(|max| {
            let text: String = (t.messages.iter())
                .filter_map(|m| m["content"].as_str())
                .collect::<Vec<_>>()
                .join("\n");
            datasets::token_count(tokenizer, &text).is_ok_and(|n| n <= max)
        })
    };
    units.into_iter().filter(|u| u.iter().all(fits)).collect()
}

/// A dataset workload: each task streamed as a chat request (or, for `rag-spans`, a span query),
/// its answer ending on its own, timed, scored, and its cached prompt tokens read from the
/// server's usage.
fn run_tasks(
    args: &BenchServeArgs,
    agent: Agent,
    api_url: String,
    model: &str,
    tokenizer: &Tokenizer,
) -> Result<()> {
    let (dataset, fitting, built_warmups) = load_tasks(args, tokenizer)?;
    anyhow::ensure!(
        !fitting.is_empty(),
        "no {dataset} task fits --max-prompt-tokens {:?}",
        args.max_prompt_tokens
    );
    // Units, sampled: a task, or a conversation whole. Warmups from a seed disjoint from --seed,
    // so no measured task is cached before it is timed; drawn first so they never overlap the
    // measured sample. A warmup is one unit's first task. A workload that builds its warmups
    // apart (shared-prefix) has them already.
    let mut pool =
        crate::workloads::sample(fitting, usize::MAX, datasets::throwaway_seed(args.seed));
    let warmups: Vec<crate::workloads::Task> = match built_warmups {
        Some(w) => w,
        None => pool
            .drain(..args.num_warmups.min(pool.len().saturating_sub(1)))
            .filter_map(|u| u.into_iter().next())
            .collect(),
    };
    // Stratified by group where every task has one (MuSiQue's hops), so a sample of any size
    // keeps the dataset's mix. With --task-share, the head of that share, in its fixed order:
    // a cell of fewer tasks asks the first of a larger one's. The warmups are drawn before the
    // split, so no share's tasks are any cell's warmups.
    let group = |u: &Vec<crate::workloads::Task>| -> Option<u32> {
        u.first().and_then(|t| t.label.as_ref()).map(|l| l.group)
    };
    let units = match args.task_share {
        Some(share) => {
            let mut units = crate::workloads::share(pool, share, args.seed, group);
            units.truncate(args.num_prompts);
            units
        }
        None => crate::workloads::stratified(pool, args.num_prompts, args.seed, group),
    };
    let tasks: Vec<crate::workloads::Task> = units.iter().flatten().map(Clone::clone).collect();
    eprintln!(
        "{dataset}: {} units, {} requests (seed {}), {} warmups",
        units.len(),
        tasks.len(),
        args.seed,
        warmups.len()
    );

    let spans = args.dataset_name == ServeDataset::RagSpans;
    let client = Arc::new(Client {
        agent,
        api_url,
        model: model.to_string(),
        api_key: args.api_key.clone(),
        // Answers end on their own, a task's tokens what it took; or with --timed-answers each is
        // forced to its task's answer length, so engines' total times are like for like.
        ignore_eos: args.timed_answers,
        temperature: Some(args.temperature.unwrap_or(0.0)),
        top_p: args.top_p,
        top_k: args.top_k,
    });
    let body = |t: &crate::workloads::Task| task_body(&client, args, t, spans);
    let send = |t: &crate::workloads::Task, id: &str, start: Instant| {
        send_body(&client, &client.api_url, &body(t), id, start)
    };
    if let Some(first) = warmups.first().or(tasks.first()) {
        preflight(|| send(first, "preflight", Instant::now()).success)?;
    }
    warm_up(warmups.len(), |i| {
        send(&warmups[i], &format!("warmup-{i}"), Instant::now());
    });

    let pb = progress_bar(args, tasks.len());
    let semaphore = args.max_concurrency.map(|n| Arc::new(Semaphore::new(n)));
    // Open loop at a finite --request-rate: each unit starts at its time on a Poisson schedule
    // (gamma, --burstiness), not when a user's last answer returns, so the users' requests do not
    // fall into lockstep (a closed loop's synchronized bursts measured the loop, not the engine).
    // --max-concurrency stays a cap. A conversation's start is its arrival; its turns follow one
    // another. At the default `inf` every unit is due at once, as before.
    let arrivals = generate_request_delays(
        units.len(),
        args.request_rate,
        args.burstiness,
        args.seed.wrapping_add(42),
    );
    let start = Instant::now();
    // A thread per unit, holding one concurrency slot: a conversation's turns go one after
    // another, each once the one before it has answered.
    let mut handles = Vec::with_capacity(units.len());
    let mut first = 0;
    for (u, unit) in units.iter().enumerate() {
        wait_until(start, arrivals[u]);
        let bodies: Vec<_> = unit
            .iter()
            .map(|t| task_body(&client, args, t, spans))
            .collect();
        let (client, pb, at) = (client.clone(), pb.clone(), first);
        first += unit.len();
        let permit = semaphore.as_ref().map(|s| s.acquire_owned());
        handles.push(std::thread::spawn(move || {
            let _permit = permit;
            (bodies.iter().enumerate())
                .map(|(k, body)| {
                    let id = format!("bench-{}", at + k);
                    let r = send_body(&client, &client.api_url, body, &id, start);
                    if let Some(ref pb) = pb {
                        pb.inc(1);
                    }
                    r
                })
                .collect::<Vec<_>>()
        }));
    }
    let results: Vec<RequestResult> = join_all(handles)?.into_iter().flatten().collect();
    let total_time = start.elapsed().as_secs_f64();
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }
    if let Some(path) = &args.save_answers {
        let rows: Vec<serde_json::Value> = (results.iter().zip(tasks.iter()))
            .map(|(r, t)| {
                serde_json::json!({
                    "reference": t.score.reference(),
                    "answer": r.generated_text,
                    "score": r.success.then(|| t.score.score(&r.generated_text)),
                    "answer_tokens": r.output_tokens,
                })
            })
            .collect();
        std::fs::write(path, serde_json::to_string_pretty(&rows)?)?;
    }
    let count = |t: &str| datasets::token_count(tokenizer, t).unwrap_or(0);
    let pcts: Vec<f64> = (args.metric_percentiles.split(','))
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let mut json = task_metrics(&results, &tasks, &count, total_time, &dataset, args.seed);
    // Which share of the tasks the sample was drawn from (--task-share), as given; None for all.
    json["task_share"] = serde_json::json!(args.task_share.map(|s| s.to_string()));
    add_task_percentiles(&mut json, &results, &tasks, &count, &pcts);
    add_task_requests(&mut json, &results, args.request_rate, &count);
    json["timed_answers"] = serde_json::json!(args.timed_answers);
    if args.timed_answers {
        unscore(&mut json);
    }
    print_task_summary(&dataset, &json);
    write_results(args, model, &json)
}

/// Whether an answer ran to its cap rather than ending on its own: the server's `length`, or where
/// it sent no reason, its answer tokens ([`answer_tokens`]). One rule, for accuracy and
/// `capped_answers` alike.
fn ran_to_cap(
    r: &RequestResult,
    t: &crate::workloads::Task,
    count_tokens: &dyn Fn(&str) -> usize,
) -> bool {
    match r.finish_reason.as_deref() {
        Some(why) => why == "length",
        None => answer_tokens(r, count_tokens) >= t.max_tokens,
    }
}

/// A dataset request's time per output token: its decode, first chunk to last, over the tokens
/// after the first. None where the whole answer came in one chunk, which has no interval to time:
/// a short answer a drafting engine sends at once read as 0 ms, which no decode is (#1212).
fn task_tpot(r: &RequestResult, tokens: usize) -> Option<f64> {
    task_decode(r, tokens).map(|d| d.tpot)
}

/// A request's decode, as its TPOT reads it: the tokens after its first, and the time each took.
/// The one statement of what TPOT divides by, so a per-token figure of the decode (its energy per
/// token, `decode_tokens` in a task cell) divides by the same tokens.
struct Decode {
    tokens: usize,
    tpot: f64,
}

/// A request of `tokens` answer tokens' decode: None for an answer of one token, or one that
/// arrived in one chunk, which time no decode.
fn task_decode(r: &RequestResult, tokens: usize) -> Option<Decode> {
    (tokens > 1 && r.chunks > 1).then(|| Decode {
        tokens: tokens - 1,
        tpot: (r.e2el - r.ttft) / (tokens - 1) as f64,
    })
}

/// An answer's tokens: the server's usage count, or counted from its text where it sent none (a
/// span query's stream carries no usage).
fn answer_tokens(r: &RequestResult, count_tokens: &dyn Fn(&str) -> usize) -> usize {
    if r.output_tokens > 0 {
        r.output_tokens
    } else {
        count_tokens(&r.generated_text)
    }
}

/// A timed cell's JSON without its scores: forced answers are no reading of accuracy, and every
/// one ran to its length by design, so its accuracy, its accuracy by group and each task's right
/// or wrong are left out, and its capped count with them. Which tasks it sent stays.
fn unscore(json: &mut serde_json::Value) {
    for k in [
        "accuracy",
        "capped_answers",
        "accuracy_by_group",
        "task_right",
    ] {
        if json.get(k).is_some() {
            json[k] = serde_json::Value::Null;
        }
    }
}

/// One task's request body: a streamed chat request, or for `rag-spans` a span query.
fn task_body(
    client: &Client,
    args: &BenchServeArgs,
    t: &crate::workloads::Task,
    spans: bool,
) -> serde_json::Value {
    let mut body = if spans {
        serde_json::json!({"g": {
            "model": client.model,
            "max_tokens": t.max_tokens,
            "temperature": client.temperature.unwrap_or(0.0),
            "input": t.spans_input.clone().unwrap_or(serde_json::Value::Null),
        }})
    } else {
        let max_tokens = if args.timed_answers {
            t.timed_tokens()
        } else {
            t.max_tokens
        };
        let mut b = serde_json::json!({
            "model": client.model,
            "messages": t.served_messages(),
            "max_tokens": max_tokens,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        client.sampling(&mut b);
        b
    };
    if !spans && let Some(kwargs) = &args.chat_template_kwargs {
        body["chat_template_kwargs"] = serde_json::Value::Object(kwargs.clone());
    }
    body
}

/// A dataset workload's JSON: the serving metrics of `bench serve`, over the requests that
/// answered, plus accuracy, prompt and answer tokens, and cached prompt tokens.
fn task_metrics(
    results: &[RequestResult],
    tasks: &[crate::workloads::Task],
    count_tokens: &dyn Fn(&str) -> usize,
    total_time: f64,
    dataset: &str,
    seed: u64,
) -> serde_json::Value {
    let ok: Vec<(&RequestResult, &crate::workloads::Task)> = (results.iter().zip(tasks))
        .filter(|(r, _)| r.success)
        .collect();
    let sorted = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    };
    let ms = |v: &[f64], p: f64| (!v.is_empty()).then(|| percentile(v, p) * 1000.0);
    let answer_tokens = |r: &RequestResult| answer_tokens(r, count_tokens);
    let ttft = sorted(ok.iter().map(|(r, _)| r.ttft).collect());
    let e2el = sorted(ok.iter().map(|(r, _)| r.e2el).collect());
    let tpot = sorted(
        (ok.iter())
            .filter_map(|(r, _)| task_tpot(r, answer_tokens(r)))
            .collect(),
    );
    let out: Vec<usize> = ok.iter().map(|(r, _)| answer_tokens(r)).collect();
    let total_out: usize = out.iter().sum();
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let capped = |r: &RequestResult, t: &crate::workloads::Task| ran_to_cap(r, t, count_tokens);
    // Over every task sent that has a right answer (null for a workload with none: chat turns,
    // the shared-prefix questions). A request that failed scores wrong, as does an answer that ran
    // to its cap, whose text may hold the answer somewhere in a ramble that never gave it. Over
    // the answered only, an engine that failed the hard tasks would score higher.
    let right = |r: &RequestResult, t: &crate::workloads::Task| {
        t.score.scored().then(|| {
            if r.success && !capped(r, t) {
                t.score.score(&r.generated_text)
            } else {
                0.0
            }
        })
    };
    let accuracy = mean(
        &(results.iter().zip(tasks))
            .filter_map(|(r, t)| right(r, t))
            .collect::<Vec<_>>(),
    );
    // Answers that open as a thought: a request whose `enable_thinking: false` did not reach the
    // template (a span query has no template kwargs), so its accuracy and tokens count reasoning
    // too and are no like-for-like with a plain answer.
    let thought = (ok.iter())
        .filter(|(r, _)| opens_as_thought(&r.generated_text))
        .count();
    let capped = ok.iter().filter(|(r, t)| capped(r, t)).count();
    let cached: Vec<f64> = (ok.iter())
        .filter_map(|(r, _)| r.cached_tokens.map(|c| c as f64))
        .collect();
    let prompt: Vec<f64> = (ok.iter())
        .filter_map(|(r, _)| r.prompt_tokens.map(|c| c as f64))
        .collect();
    let mut json = serde_json::json!({
        "dataset": dataset,
        "task_seed": seed,
        // Tasks sent, the denominator of accuracy: at 8 a task is 12.5 points of it.
        "num_tasks": results.len(),
        "duration": total_time,
        "completed": ok.len(),
        "failed": results.len() - ok.len(),
        // Requests that answered with no tokens at all: with answers ending on their own, the
        // only sign of a server that had stopped answering.
        "empty_answers": out.iter().filter(|&&n| n == 0).count(),
        "total_output_tokens": total_out,
        "output_throughput": total_out as f64 / total_time,
        "median_ttft_ms": ms(&ttft, 50.0),
        "p90_ttft_ms": ms(&ttft, 90.0),
        "p99_ttft_ms": ms(&ttft, 99.0),
        "median_tpot_ms": ms(&tpot, 50.0),
        "median_e2el_ms": ms(&e2el, 50.0),
        "p90_e2el_ms": ms(&e2el, 90.0),
        "p99_e2el_ms": ms(&e2el, 99.0),
        "mean_output_tokens": mean(&out.iter().map(|&n| n as f64).collect::<Vec<_>>()),
        "mean_prompt_tokens": mean(&prompt),
        // Null where the server sent no cached-token count, not 0.
        "mean_cached_tokens": mean(&cached),
        "accuracy": accuracy,
        "thinking_answers": thought,
        "capped_answers": capped,
    });
    // Task by task, where the dataset names its tasks: which were sent, in order, their group,
    // and whether each was right (null where it was not scored), so engines can be compared on
    // the same tasks; and each group's accuracy over its tasks sent.
    let labels: Option<Vec<&crate::workloads::TaskLabel>> =
        tasks.iter().map(|t| t.label.as_ref()).collect();
    if let Some(labels) = labels.filter(|l| !l.is_empty()) {
        let rights: Vec<Option<bool>> = (results.iter().zip(tasks))
            .map(|(r, t)| right(r, t).map(|v| v >= 1.0))
            .collect();
        let mut by: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for (l, r) in labels.iter().zip(&rights) {
            if let Some(r) = r {
                (by.entry(l.group.to_string()).or_default()).push(f64::from(u8::from(*r)));
            }
        }
        json["task_ids"] = serde_json::json!(labels.iter().map(|l| &l.id).collect::<Vec<_>>());
        json["task_groups"] = serde_json::json!(labels.iter().map(|l| l.group).collect::<Vec<_>>());
        json["task_right"] = serde_json::json!(rights);
        json["accuracy_by_group"] = serde_json::json!(
            (by.into_iter())
                .map(|(g, v)| (g, mean(v.as_slice())))
                .collect::<std::collections::BTreeMap<_, _>>()
        );
    }
    json
}

/// Every `--metric-percentiles` percentile of a dataset workload's TTFT, TPOT and end-to-end
/// latency, over the requests that answered, as `p<N>_<metric>_ms`, the keys the random and
/// ShareGPT workloads write: the spread across requests, not only the middle and the tail.
fn add_task_percentiles(
    json: &mut serde_json::Value,
    results: &[RequestResult],
    tasks: &[crate::workloads::Task],
    count_tokens: &dyn Fn(&str) -> usize,
    pcts: &[f64],
) {
    let ok: Vec<&RequestResult> = (results.iter().zip(tasks))
        .filter(|(r, _)| r.success)
        .map(|(r, _)| r)
        .collect();
    let answer_tokens = |r: &RequestResult| answer_tokens(r, count_tokens);
    let sorted = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    };
    let series = [
        ("ttft", sorted(ok.iter().map(|r| r.ttft).collect())),
        (
            "tpot",
            sorted(
                (ok.iter())
                    .filter_map(|r| task_tpot(r, answer_tokens(r)))
                    .collect(),
            ),
        ),
        ("e2el", sorted(ok.iter().map(|r| r.e2el).collect())),
    ];
    for (name, v) in &series {
        for &p in pcts {
            let at = (!v.is_empty()).then(|| percentile(v, p) * 1000.0);
            json[format!("p{}_{name}_ms", p_word(p))] = serde_json::json!(at);
        }
    }
}

/// Each request's send time (seconds from the cell's start), TTFT and end-to-end time, in
/// request order, ms rounded to 0.1; null where it failed. The send times tell an arrival's effect
/// from the engine's: a closed loop's users fall into lockstep and arrive in bursts, an open
/// loop's on its schedule. Each request's prompt tokens and time per output token too, so a cell
/// can be read by prompt length. Also the cell's offered rate (null for `inf`, a closed loop).
fn add_task_requests(
    json: &mut serde_json::Value,
    results: &[RequestResult],
    rate: f64,
    count_tokens: &dyn Fn(&str) -> usize,
) {
    let ms = |v: f64| (v * 10_000.0).round() / 10.0;
    let ok = |r: &RequestResult, v: f64| r.success.then(|| ms(v));
    json["request_rate"] = serde_json::json!(rate.is_finite().then_some(rate));
    json["start_times"] = serde_json::json!(
        results
            .iter()
            .map(|r| (r.start_time * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    json["ttfts_ms"] = serde_json::json!(results.iter().map(|r| ok(r, r.ttft)).collect::<Vec<_>>());
    json["e2els_ms"] = serde_json::json!(results.iter().map(|r| ok(r, r.e2el)).collect::<Vec<_>>());
    // Each request's prompt, as the server counted it, and its decode: so the cell can be read by
    // prompt length. None where it failed, sent no count, or answered in one chunk.
    json["prompt_tokens"] = serde_json::json!(
        (results.iter())
            .map(|r| r.prompt_tokens.filter(|_| r.success))
            .collect::<Vec<_>>()
    );
    // Each request's decode: its TPOT, and the tokens TPOT divides its decode time by, so its
    // decode energy can be read per token over the same tokens.
    let decodes: Vec<Option<Decode>> = (results.iter())
        .map(|r| {
            let n = answer_tokens(r, count_tokens);
            r.success.then(|| task_decode(r, n)).flatten()
        })
        .collect();
    json["tpots_ms"] = serde_json::json!(
        (decodes.iter())
            .map(|d| d.as_ref().map(|d| ms(d.tpot)))
            .collect::<Vec<_>>()
    );
    json["decode_tokens"] = serde_json::json!(
        (decodes.iter())
            .map(|d| d.as_ref().map(|d| d.tokens))
            .collect::<Vec<_>>()
    );
}

/// Whether an answer opens as reasoning rather than the answer: a think tag, or the openings the
/// matrix's reasoning models write when thinking reaches them as plain text ("We need to...",
/// "Okay, let's see"), as span queries do.
fn opens_as_thought(text: &str) -> bool {
    let t = text.trim_start();
    [
        "<think>",
        "<|channel|>analysis",
        "We need to",
        "Okay, let's",
        "Okay, so",
        "Let me ",
    ]
    .iter()
    .any(|p| t.starts_with(p))
}

fn print_task_summary(dataset: &str, j: &serde_json::Value) {
    let f = |k: &str| j[k].as_f64().map_or("-".to_string(), |v| format!("{v:.1}"));
    println!();
    println!("{:=^50}", format!(" {dataset} "));
    println!(
        "{:<40} {} / {}",
        "Completed / failed:", j["completed"], j["failed"]
    );
    println!("{:<40} {}", "Median TTFT (ms):", f("median_ttft_ms"));
    println!("{:<40} {}", "Median end-to-end (ms):", f("median_e2el_ms"));
    println!("{:<40} {}", "Mean answer tokens:", f("mean_output_tokens"));
    println!("{:<40} {}", "Mean prompt tokens:", f("mean_prompt_tokens"));
    println!(
        "{:<40} {}",
        "Mean cached prompt tokens:",
        f("mean_cached_tokens")
    );
    println!(
        "{:<40} {}",
        "Accuracy:",
        j["accuracy"]
            .as_f64()
            .map_or("-".to_string(), |a| format!("{:.0}%", a * 100.0))
    );
    println!("{:=^50}", "");
}

/// Send one request to verify connectivity, and fail fast if it does not land.
fn preflight(send: impl FnOnce() -> bool) -> Result<()> {
    eprintln!("Sending pre-flight request to verify connectivity...");
    if !send() {
        anyhow::bail!("Pre-flight request failed. Check server connectivity and model name.");
    }
    eprintln!("Pre-flight request succeeded.");
    Ok(())
}

/// Send `n` untimed warmup requests, `send(i)` sending the i-th.
fn warm_up(n: usize, mut send: impl FnMut(usize)) {
    if n == 0 {
        return;
    }
    eprintln!("Sending {n} warmup request(s)...");
    let warmup_pb = ProgressBar::new(n as u64);
    warmup_pb.set_style(
        ProgressStyle::with_template(
            "Warmup {wide_bar:.yellow/blue} {pos}/{len} [{elapsed}<{eta}]",
        )
        .unwrap(),
    );
    for i in 0..n {
        send(i);
        warmup_pb.inc(1);
    }
    warmup_pb.finish_and_clear();
    eprintln!("Warmup complete.");
}

fn progress_bar(args: &BenchServeArgs, len: usize) -> Option<ProgressBar> {
    if args.disable_tqdm {
        return None;
    }
    let pb = ProgressBar::new(len as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "Benchmarking {wide_bar:.cyan/blue} {pos}/{len} [{elapsed}<{eta}, {per_sec}]",
        )
        .unwrap()
        .with_key("per_sec", crate::fmt_tqdm_rate),
    );
    Some(pb)
}

/// Sleep until `at` seconds after `start`: the schedule's next send time.
fn wait_until(start: Instant, at: f64) {
    let target = Duration::from_secs_f64(at);
    let elapsed = start.elapsed();
    if target > elapsed {
        std::thread::sleep(target - elapsed);
    }
}

fn join_all<T>(handles: Vec<JoinHandle<T>>) -> Result<Vec<T>> {
    handles
        .into_iter()
        .map(|h| {
            h.join()
                .map_err(|_| anyhow::anyhow!("benchmark request thread panicked"))
        })
        .collect()
}

/// Compute peak output tokens/s by bucketing tokens into 1-second intervals.
fn compute_peak_output_tps(results: &[&RequestResult], total_time: f64) -> f64 {
    if results.is_empty() || total_time <= 0.0 {
        return 0.0;
    }

    let num_buckets = total_time.ceil() as usize + 1;
    let mut buckets = vec![0usize; num_buckets];

    for r in results {
        // Estimate when each token was generated:
        // First token at start_time + ttft, subsequent tokens spread via ITL.
        let first_token_time = r.start_time + r.ttft;

        // First token.
        let bucket = first_token_time.floor() as usize;
        if bucket < num_buckets {
            buckets[bucket] += 1;
        }

        // Subsequent tokens.
        let mut t = first_token_time;
        for &itl in &r.itl {
            t += itl;
            let bucket = t.floor() as usize;
            if bucket < num_buckets {
                buckets[bucket] += 1;
            }
        }
    }

    buckets.into_iter().max().unwrap_or(0) as f64
}

/// Compute peak concurrent requests.
fn compute_peak_concurrent(results: &[&RequestResult]) -> usize {
    if results.is_empty() {
        return 0;
    }

    // Build events: +1 at start_time, -1 at start_time + e2el.
    let mut events: Vec<(f64, i32)> = Vec::with_capacity(results.len() * 2);
    for r in results {
        events.push((r.start_time, 1));
        events.push((r.start_time + r.e2el, -1));
    }
    events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));

    let mut current = 0i32;
    let mut peak = 0i32;
    for (_, delta) in events {
        current += delta;
        peak = peak.max(current);
    }

    peak as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_keeps_the_largest_count_from_any_chunk() {
        let c = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        // llama.cpp: usage on the last chunk, which also has choices.
        let last = c(r#"{"choices":[{"text":""}],"usage":{"completion_tokens":5}}"#);
        assert_eq!(merge_usage(None, &last), Some(5));
        // A later interim zero does not undo it; a chunk without usage keeps it.
        let zero = c(r#"{"choices":[],"usage":{"completion_tokens":0}}"#);
        assert_eq!(merge_usage(Some(5), &zero), Some(5));
        assert_eq!(
            merge_usage(Some(5), &c(r#"{"choices":[{"text":"x"}]}"#)),
            Some(5)
        );
        assert_eq!(merge_usage(None, &c(r#"{"choices":[{"text":"x"}]}"#)), None);
    }

    #[test]
    fn only_chunks_with_text_are_tokens() {
        let c = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        // oMLX's keepalive while it prefills, and llama.cpp's closing chunk.
        assert_eq!(
            chunk_text(&c(
                r#"{"model":"keepalive","choices":[{"index":0,"text":""}]}"#
            )),
            None
        );
        assert_eq!(
            chunk_text(&c(
                r#"{"choices":[{"text":"","finish_reason":"length"}],"usage":{"completion_tokens":5}}"#
            )),
            None
        );
        assert_eq!(
            chunk_text(&c(r#"{"choices":[],"usage":{"completion_tokens":4}}"#)),
            None
        );
        assert_eq!(
            chunk_text(&c(r#"{"choices":[{"index":0,"text":" four"}]}"#)),
            Some(" four")
        );
        assert_eq!(
            chunk_text(&c(r#"{"choices":[{"delta":{"content":"hi"}}]}"#)),
            Some("hi")
        );
        // A reasoning model's thinking, as scratchy and vLLM stream it, is generated text too.
        assert_eq!(
            chunk_text(&c(r#"{"choices":[{"delta":{"reasoning":"Hmm"}}]}"#)),
            Some("Hmm")
        );
        assert_eq!(
            chunk_text(&c(
                r#"{"choices":[{"delta":{"content":null,"reasoning_content":"so"}}]}"#
            )),
            Some("so")
        );
        assert!(has_choices(&c(r#"{"choices":[{"text":""}]}"#)));
    }

    #[test]
    fn a_stream_that_ends_aborted_or_errored_failed() {
        let c = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        // A scratchy server whose engine stopped: an empty `abort` delta, at once or after the
        // no-progress watchdog.
        assert_eq!(
            chunk_failure(&c(
                r#"{"choices":[{"index":0,"text":"","finish_reason":"abort"}]}"#
            )),
            Some("finish_reason abort".into())
        );
        assert!(
            chunk_failure(&c(r#"{"choices":[{"delta":{},"finish_reason":"error"}]}"#)).is_some()
        );
        assert_eq!(
            chunk_failure(&c(r#"{"error":{"message":"out of memory","code":500}}"#)),
            Some("error event: out of memory".into())
        );
        // A request that stops early on its own, or runs to its length, did not fail.
        assert_eq!(
            chunk_failure(&c(r#"{"choices":[{"text":"","finish_reason":"stop"}]}"#)),
            None
        );
        assert_eq!(
            chunk_failure(&c(r#"{"choices":[{"text":"x","finish_reason":"length"}]}"#)),
            None
        );
        assert_eq!(chunk_failure(&c(r#"{"choices":[{"text":"x"}]}"#)), None);
        // A null error is no error.
        assert_eq!(
            chunk_failure(&c(r#"{"error":null,"choices":[{"text":"x"}]}"#)),
            None
        );
        assert_eq!(
            chunk_failure(&c(r#"{"choices":[],"usage":{"completion_tokens":4}}"#)),
            None
        );
    }

    fn task_client() -> Client {
        Client {
            agent: crate::http::agent(false),
            api_url: "http://127.0.0.1:1/v1/chat/completions".into(),
            model: "m".into(),
            api_key: None,
            ignore_eos: false,
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
        }
    }

    fn rag(answer: &str) -> crate::workloads::Task {
        let docs = vec![("Paris".to_string(), "The capital of France.".to_string())];
        crate::workloads::rag_task(
            &crate::workloads::DOCUMENTS,
            &docs,
            "Capital of France?",
            &[answer.to_string()],
            crate::workloads::Rule::AnyAnswer,
            crate::workloads::RAG_MAX_TOKENS,
        )
    }

    /// A dataset task goes as a streamed chat request with its own messages and answer cap, and
    /// no `ignore_eos`, so the answer ends on its own; `rag-spans` sends the same documents as a
    /// span query instead.
    #[test]
    fn a_task_is_sent_as_chat_or_as_a_span_query() {
        let args = <BenchServeArgs as clap::Parser>::try_parse_from([
            "serve",
            "--dataset-name",
            "rag",
            "--chat-template-kwargs",
            r#"{"enable_thinking":false}"#,
        ])
        .unwrap();
        let (client, t) = (task_client(), rag("Paris"));
        let chat = task_body(&client, &args, &t, false);
        assert_eq!(chat["messages"], serde_json::json!(t.served_messages()));
        assert_eq!(
            chat["messages"].as_array().map(Vec::len),
            Some(2),
            "the system message, then the documents and the question as one user message"
        );
        assert_eq!(chat["max_tokens"], crate::workloads::RAG_MAX_TOKENS);
        assert_eq!(chat["stream"], true);
        assert_eq!(chat["stream_options"]["include_usage"], true);
        assert!(chat.get("ignore_eos").is_none(), "answers end on their own");
        assert_eq!(chat["chat_template_kwargs"]["enable_thinking"], false);
        let spans = task_body(&client, &args, &t, true);
        assert_eq!(spans["g"]["input"], t.spans_input.clone().unwrap());
        assert_eq!(spans["g"]["max_tokens"], crate::workloads::RAG_MAX_TOKENS);
        assert!(spans.get("messages").is_none());
    }

    /// --timed-answers forces each request to its task's answer length, the same on every engine:
    /// a RAG task's 64 tokens rather than its 2048-token cap, with ignore_eos; a span query cannot
    /// take it, so its answer still ends on its own.
    #[test]
    fn a_timed_request_is_forced_to_its_tasks_answer_length() {
        let args = <BenchServeArgs as clap::Parser>::try_parse_from([
            "serve",
            "--dataset-name",
            "rag",
            "--timed-answers",
        ])
        .unwrap();
        assert!(args.timed_answers);
        let mut client = task_client();
        client.ignore_eos = args.timed_answers;
        let t = rag("Paris");
        assert_eq!(t.timed_tokens(), crate::workloads::RAG_TIMED_TOKENS);
        let chat = task_body(&client, &args, &t, false);
        assert_eq!(chat["max_tokens"], crate::workloads::RAG_TIMED_TOKENS);
        assert_eq!(chat["ignore_eos"], true, "forced to its length");
        let spans = task_body(&client, &args, &t, true);
        assert!(spans.get("ignore_eos").is_none() && spans["g"].get("ignore_eos").is_none());
        // A conversation turn is timed at its recorded reply's length.
        let reply = |t: &str| t.split_whitespace().count();
        let turns = vec![("hi".to_string(), "one two three".to_string())];
        let turn = &crate::workloads::chat_tasks(&turns, &reply)[0];
        assert_eq!(turn.timed_tokens(), 3);
    }

    /// Open loop at a finite rate: the units are due on a Poisson schedule spread over about
    /// (n - 1) / rate seconds, in order, not all at once; at `inf` all are due at once.
    #[test]
    fn open_loop_arrivals_spread_the_requests_out() {
        let at = generate_request_delays(8, 4.0, 1.0, 42);
        assert_eq!(at.len(), 8);
        assert_eq!(at[0], 0.0);
        assert!(at.windows(2).all(|w| w[0] <= w[1]), "in order");
        assert!(
            (at[7] - 7.0 / 4.0).abs() < 1e-9,
            "spread over (n - 1) / rate"
        );
        assert!(
            at.windows(2).any(|w| (w[1] - w[0] - 0.25).abs() > 0.01),
            "Poisson, not even"
        );
        assert!(
            generate_request_delays(8, f64::INFINITY, 1.0, 42)
                .iter()
                .all(|&t| t == 0.0)
        );
    }

    /// A cell keeps each request's send time, TTFT and end-to-end time, null where it failed, and
    /// its offered rate (null in a closed loop), so an arrival's effect can be told from an
    /// engine's; a timed cell records no accuracy, its answers forced.
    #[test]
    fn a_cell_keeps_each_requests_send_time() {
        let mut ok = req(4, 4, 0.1, 0.5);
        ok.start_time = 0.25;
        let failed = RequestResult::failed(1.5, 2.0, "boom".into());
        let mut j = serde_json::json!({});
        add_task_requests(&mut j, &[ok, failed], 2.0, &|_| 0);
        assert_eq!(j["request_rate"], 2.0);
        assert_eq!(j["start_times"], serde_json::json!([0.25, 1.5]));
        assert_eq!(j["ttfts_ms"], serde_json::json!([100.0, null]));
        assert_eq!(j["e2els_ms"], serde_json::json!([500.0, null]));
        let mut closed = serde_json::json!({});
        add_task_requests(&mut closed, &[], f64::INFINITY, &|_| 0);
        assert!(closed["request_rate"].is_null(), "inf is a closed loop");
    }

    /// A cell keeps each request's prompt tokens, as the server counted them, and its time per
    /// output token: so its requests can be read by prompt length, its prefill and decode alike.
    /// None where a request failed, sent no count, answered one token, or answered in one chunk.
    #[test]
    fn a_cell_keeps_each_requests_prompt_length_and_decode() {
        let words = |t: &str| t.split_whitespace().count();
        // 5 tokens, 100 ms to the first, 500 ms in all: 100 ms each of the other 4.
        let mut ok = req(5, 5, 0.1, 0.5);
        ok.prompt_tokens = Some(1800);
        // A span answer: no usage, so its 3 tokens come from its text.
        let mut span = req(0, 3, 0.2, 0.4);
        span.generated_text = "a b c".into();
        let one = req(1, 1, 0.1, 0.1);
        // Six tokens in one chunk, then an empty closing chunk: no interval to time (#1212).
        let at_once = req(6, 1, 0.3, 0.4);
        let failed = RequestResult::failed(1.5, 2.0, "boom".into());
        let mut j = serde_json::json!({});
        add_task_requests(
            &mut j,
            &[ok, span, one, at_once, failed],
            f64::INFINITY,
            &words,
        );
        assert_eq!(
            j["prompt_tokens"],
            serde_json::json!([1800, null, null, null, null])
        );
        assert_eq!(
            j["tpots_ms"],
            serde_json::json!([100.0, 100.0, null, null, null])
        );
        // The tokens each TPOT divides its decode time by: 5 and 3 answer tokens, after the first.
        assert_eq!(
            j["decode_tokens"],
            serde_json::json!([4, 2, null, null, null])
        );
    }

    /// A timed cell's answers are forced to one length, so none is scored: it records no accuracy,
    /// none by group and no task's right or wrong, though it still says which tasks it sent.
    #[test]
    fn a_timed_cell_records_no_score_of_any_kind() {
        let words = |t: &str| t.split_whitespace().count();
        let mut r = req(2, 2, 0.1, 0.5);
        r.generated_text = "Lyon.".into();
        let mut t = rag("Paris");
        t.label = Some(crate::workloads::TaskLabel {
            id: "a".into(),
            group: 2,
        });
        let mut j = task_metrics(&[r], &[t], &words, 1.0, "musique", 7);
        assert_eq!(
            j["accuracy_by_group"],
            serde_json::json!({"2": 0.0}),
            "scored before"
        );
        unscore(&mut j);
        for k in [
            "accuracy",
            "capped_answers",
            "accuracy_by_group",
            "task_right",
        ] {
            assert!(j[k].is_null(), "{k} kept on a timed cell");
        }
        assert_eq!(
            j["task_ids"],
            serde_json::json!(["a"]),
            "the tasks it sent stay"
        );
        assert_eq!(j["task_groups"], serde_json::json!([2]));
    }

    /// A labelled task's result is recorded task by task, in the order sent, with its id, its
    /// group (MuSiQue's hops) and whether it was right, null where it was not scored; and the
    /// accuracy of each group, over its tasks sent.
    #[test]
    fn a_labelled_tasks_result_is_recorded_task_by_task() {
        let words = |t: &str| t.split_whitespace().count();
        let answered = |text: &str| {
            let mut r = req(2, 2, 0.1, 0.5);
            r.generated_text = text.into();
            r
        };
        let labelled = |id: &str, hops: u32| {
            let mut t = rag("Paris");
            t.label = Some(crate::workloads::TaskLabel {
                id: id.into(),
                group: hops,
            });
            t
        };
        let results = vec![
            answered("Paris."),
            answered("Lyon."),
            RequestResult::failed(0.0, 1.0, "timed out".into()),
            answered("Paris"),
        ];
        let tasks = vec![
            labelled("a", 2),
            labelled("b", 2),
            labelled("c", 3),
            labelled("d", 4),
        ];
        let j = task_metrics(&results, &tasks, &words, 1.0, "musique", 7);
        assert_eq!(j["task_ids"], serde_json::json!(["a", "b", "c", "d"]));
        assert_eq!(j["task_groups"], serde_json::json!([2, 2, 3, 4]));
        assert_eq!(
            j["task_right"],
            serde_json::json!([true, false, false, true]),
            "a failed request is wrong"
        );
        assert_eq!(
            j["accuracy_by_group"],
            serde_json::json!({"2": 0.5, "3": 0.0, "4": 1.0})
        );
        // An unlabelled workload records none of them.
        let j = task_metrics(&results[..1], &[rag("Paris")], &words, 1.0, "musique", 7);
        assert!(j.get("task_ids").is_none() && j.get("accuracy_by_group").is_none());
    }

    /// A server that sends neither usage nor a finish reason: an answer whose text runs to its cap
    /// counts as capped, for accuracy and capped_answers alike, and one that ended short of its
    /// cap is not.
    #[test]
    fn a_capped_answer_with_no_usage_is_capped_by_one_rule() {
        let words = |t: &str| t.split_whitespace().count();
        let task = rag("Paris");
        let mut ramble = req(0, 1, 0.1, 0.5);
        ramble.generated_text = format!("Paris {}", "and ".repeat(task.max_tokens));
        let mut short = req(0, 1, 0.1, 0.5);
        short.generated_text = "Paris".into();
        assert!(ran_to_cap(&ramble, &task, &words), "counted from its text");
        assert!(!ran_to_cap(&short, &task, &words));
        assert_eq!(
            answer_tokens(&short, &words),
            1,
            "counted where the server sent none"
        );
        let j = task_metrics(
            &[ramble],
            std::slice::from_ref(&task),
            &words,
            1.0,
            "musique",
            7,
        );
        assert_eq!(j["capped_answers"], 1, "the cell counts it the same way");
        assert_eq!(j["accuracy"], 0.0, "and scores it wrong");
    }

    /// A result is stamped with the wall clock its requests ran over: from its duration back to
    /// when it was written; one with no duration is left as it is.
    #[test]
    fn a_result_says_when_its_requests_ran() {
        let mut j = serde_json::json!({"duration": 12.5});
        stamp_window(&mut j, 1_700_000_100.25);
        assert_eq!(j["started_unix_s"], 1_700_000_087.75);
        assert_eq!(j["ended_unix_s"], 1_700_000_100.25);
        let mut none = serde_json::json!({});
        stamp_window(&mut none, 1.0);
        assert!(none.get("started_unix_s").is_none());
    }

    /// A saved result records `--max-concurrency` as `max_concurrency`, null when it was not
    /// given, as vLLM's `bench serve` saves it.
    #[test]
    fn a_saved_result_records_its_max_concurrency() {
        let dir = tempfile::tempdir().unwrap();
        let saved = |conc: &[&str]| {
            let mut flags = vec!["serve", "--save-result", "--result-filename", "r.json"];
            flags.extend(["--result-dir", dir.path().to_str().unwrap()]);
            flags.extend(conc);
            let args = <BenchServeArgs as clap::Parser>::try_parse_from(flags).unwrap();
            write_results(&args, "m", &serde_json::json!({"completed": 4})).unwrap();
            let text = std::fs::read_to_string(dir.path().join("r.json")).unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        };
        let j = saved(&["--max-concurrency", "16"]);
        assert_eq!(j["max_concurrency"], 16);
        assert_eq!(j["completed"], 4, "the result's own fields stay");
        let j = saved(&[]);
        assert!(j["max_concurrency"].is_null(), "unset, the key is null");
        assert!(j.get("max_concurrency").is_some(), "and still written");
    }

    /// A dataset workload's metrics: accuracy over every task sent, a failed request or a capped
    /// answer scoring wrong; cached prompt tokens from the server's usage (null where it sent
    /// none); and the failed and empty answers counted apart.
    #[test]
    fn a_workloads_metrics_score_the_answers_and_read_the_cache() {
        // A span answer's tokens, where the server sent no count: a word a token, here.
        let words = |t: &str| t.split_whitespace().count();
        let tokenizer = &words;
        let answered = |text: &str, tokens: usize, cached: Option<usize>| {
            let mut r = req(tokens, tokens, 0.1, 0.5);
            r.generated_text = text.into();
            r.cached_tokens = cached;
            r.prompt_tokens = Some(100);
            r
        };
        let results = vec![
            answered("Paris.", 2, Some(80)),
            answered("Lyon.", 2, Some(40)),
            RequestResult::failed(0.0, 1.0, "timed out".into()),
        ];
        let tasks = vec![rag("Paris"), rag("Paris"), rag("Paris")];
        let mut j = task_metrics(&results, &tasks, tokenizer, 1.0, "musique", 7);
        add_task_percentiles(&mut j, &results, &tasks, tokenizer, &[25.0, 50.0, 99.5]);
        assert_eq!(
            j["p25_ttft_ms"], 100.0,
            "every requested percentile, as the others write it"
        );
        assert_eq!(j["p50_e2el_ms"], 500.0);
        assert!(j.get("p99.5_tpot_ms").is_some());
        assert_eq!(j["completed"], 2);
        assert_eq!(j["failed"], 1);
        assert_eq!(j["num_tasks"], 3);
        assert_eq!(j["accuracy"], 1.0 / 3.0, "the failed request scores wrong");
        assert_eq!(j["mean_cached_tokens"], 60.0);
        assert_eq!(j["mean_prompt_tokens"], 100.0);
        assert_eq!(j["dataset"], "musique");
        assert_eq!(j["task_seed"], 7);
        assert_eq!(j["empty_answers"], 0);
        assert_eq!(j["thinking_answers"], 0);
        assert_eq!(j["capped_answers"], 0);
        let thinking = vec![answered("We need to answer: what is the capital?", 9, None)];
        let j = task_metrics(&thinking, &tasks[..1], tokenizer, 1.0, "musique", 7);
        assert_eq!(j["thinking_answers"], 1);
        let no_usage = vec![answered("Paris", 1, None)];
        let j = task_metrics(&no_usage, &tasks[..1], tokenizer, 1.0, "musique", 7);
        assert!(j["mean_cached_tokens"].is_null(), "no count is not zero");
        // An answer that ran to its cap scores wrong, though the answer is somewhere in it.
        let ramble = format!("Paris {}", "and ".repeat(crate::workloads::RAG_MAX_TOKENS));
        let capped = vec![answered(&ramble, crate::workloads::RAG_MAX_TOKENS, None)];
        let j = task_metrics(&capped, &tasks[..1], tokenizer, 1.0, "musique", 7);
        assert_eq!(j["accuracy"], 0.0);
        // A span answer has no usage: its tokens are counted from its text.
        let span = vec![answered(&ramble, 0, None)];
        let j = task_metrics(&span, &tasks[..1], tokenizer, 1.0, "musique", 7);
        assert_eq!(
            j["accuracy"], 0.0,
            "counted from its text, it ran to its cap"
        );
        // A span answer has no usage: its cap shows in the server's finish reason, not its count.
        let mut span = answered("The question asks", 0, None);
        span.finish_reason = Some("length".into());
        let mut ended = answered("Paris", 0, None);
        ended.finish_reason = Some("stop".into());
        let j = task_metrics(&[span, ended], &tasks[..2], tokenizer, 1.0, "musique", 7);
        assert_eq!(j["capped_answers"], 1);
    }

    /// The shared-prefix warmups share no prompt with a measured question: drawn from the same
    /// groups, they cached up to two of the three measured prompts before timing began.
    #[test]
    fn shared_prefix_warmups_cache_no_measured_prompt() {
        let text = |stream: u64, _len: usize| format!("text {stream}");
        for reuse in [true, false] {
            let mut flags = vec![
                "serve",
                "--dataset-name",
                "shared-prefix",
                "--num-prompts",
                "8",
                "--num-warmups",
                "2",
                "--shared-prefix-per-group",
                "4",
            ];
            if !reuse {
                flags.push("--no-reuse");
            }
            let args = <BenchServeArgs as clap::Parser>::try_parse_from(flags).unwrap();
            let (measured, warmups) = shared_prefix_workload(&args, &text);
            let warmups = warmups.expect("two warmups");
            assert_eq!(measured.len(), 8, "two groups of four");
            assert_eq!(warmups.len(), 2);
            let content = |t: &crate::workloads::Task, i: usize| t.messages[i]["content"].clone();
            let seen: std::collections::HashSet<_> = (measured.iter())
                .flat_map(|t| [content(t, 0), content(t, 1)])
                .collect();
            for w in &warmups {
                assert!(!seen.contains(&content(w, 0)), "a warmup's system prompt");
                assert!(!seen.contains(&content(w, 1)), "a warmup's question");
            }
        }
        let none = <BenchServeArgs as clap::Parser>::try_parse_from([
            "serve",
            "--dataset-name",
            "shared-prefix",
            "--num-warmups",
            "0",
        ])
        .unwrap();
        assert!(shared_prefix_workload(&none, &text).1.is_none());
    }

    /// A streamed chat answer comes back with its text and the server's cached and prompt token
    /// counts, read from the usage chunk.
    #[test]
    fn a_chat_answer_brings_its_text_and_cached_tokens() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 8192];
            let _ = s.read(&mut req);
            let events = [
                r#"{"choices":[{"delta":{"content":"Par"},"finish_reason":null}]}"#,
                r#"{"choices":[{"delta":{"content":"is"},"finish_reason":"stop"}]}"#,
                r#"{"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":96}}}"#,
            ];
            let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
            body += "data: [DONE]\n\n";
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n",
                body.len()
            );
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(body.as_bytes()).unwrap();
            s.flush().unwrap();
            // Half-close, then read what is left of the request, as the read-error test does: a
            // socket closed with unread input sends a reset, and on macOS the client's next read
            // then fails before it has read the response this wrote.
            s.shutdown(std::net::Shutdown::Write).unwrap();
            let _ = std::io::copy(&mut s, &mut std::io::sink());
        });
        let mut client = task_client();
        client.api_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let r = send_body(
            &client,
            &client.api_url,
            &serde_json::json!({"messages": []}),
            "t",
            Instant::now(),
        );
        // The body has a proper end, so the client keeps the connection for reuse; the server
        // drains until the client hangs up, so the client must be dropped before it is joined.
        drop(client);
        server.join().unwrap();
        assert!(r.success, "failed: {}", r.error);
        assert_eq!(r.generated_text, "Paris");
        assert_eq!(r.output_tokens, 2);
        assert_eq!(r.cached_tokens, Some(96));
        assert_eq!(r.prompt_tokens, Some(120));
        assert_eq!(
            r.finish_reason.as_deref(),
            Some("stop"),
            "the usage chunk has no choice"
        );
    }

    /// A chat stream's TTFT runs to its first token, not to the role chunk it opens with. As oMLX
    /// 0.7.3 sends it: the role chunk at once, before prefill, then the tokens after it.
    #[test]
    fn ttft_runs_to_the_first_token_past_an_opening_role_chunk() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 8192];
            let _ = s.read(&mut req);
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                        transfer-encoding: chunked\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            let mut send = |e: &str| {
                let event = format!("data: {e}\n\n");
                s.write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())
                    .unwrap();
                s.flush().unwrap();
            };
            send(r#"{"model":"m","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#);
            std::thread::sleep(std::time::Duration::from_millis(300));
            send(r#"{"model":"m","choices":[{"index":0,"delta":{"content":"Par"}}]}"#);
            send(
                r#"{"model":"m","choices":[{"index":0,"delta":{"content":"is"},"finish_reason":"stop"}]}"#,
            );
            send("[DONE]");
            s.write_all(b"0\r\n\r\n").unwrap();
            s.flush().unwrap();
            // Half-close, then read until the client hangs up: a body with a proper end keeps its
            // connection for reuse, so the client must be dropped before this thread is joined.
            s.shutdown(std::net::Shutdown::Write).unwrap();
            let _ = std::io::copy(&mut s, &mut std::io::sink());
        });
        let mut client = task_client();
        client.api_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let r = send_body(
            &client,
            &client.api_url,
            &serde_json::json!({"messages": []}),
            "t",
            Instant::now(),
        );
        drop(client);
        server.join().unwrap();
        assert!(r.success, "failed: {}", r.error);
        assert_eq!(r.generated_text, "Paris");
        assert!(
            r.ttft >= 0.3,
            "TTFT {:.3} s stopped at the role chunk",
            r.ttft
        );
        assert_eq!(r.chunks, 2);
    }

    /// A stream that breaks off mid-answer failed; one that breaks off only after `[DONE]` finished.
    /// The server here streams one token in a chunked body it closes without the final empty
    /// chunk, so the client's read ends in an error rather than EOF.
    #[test]
    fn a_read_error_fails_a_request_only_before_done() {
        use std::io::{Read as _, Write as _};
        let served = |done: bool| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = [0u8; 4096];
                let _ = s.read(&mut req);
                let mut events = String::from(
                    "data: {\"choices\":[{\"text\":\"x\",\"finish_reason\":null}]}\n\n",
                );
                if done {
                    events += "data: [DONE]\n\n";
                }
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                            transfer-encoding: chunked\r\n\r\n";
                let body = format!("{:x}\r\n{events}\r\n", events.len());
                s.write_all(head.as_bytes()).unwrap();
                s.write_all(body.as_bytes()).unwrap();
                s.flush().unwrap();
                // Closed with no `0\r\n\r\n`, so the body ends unterminated. Half-close, then read
                // what is left of the request: a socket closed with unread input sends a reset,
                // and on macOS the client's next read-timeout call then fails (EINVAL) before it
                // reads the events this wrote.
                s.shutdown(std::net::Shutdown::Write).unwrap();
                let _ = std::io::copy(&mut s, &mut std::io::sink());
            });
            let client = Client {
                agent: crate::http::agent(false),
                api_url: format!("http://127.0.0.1:{port}/v1/completions"),
                model: "m".into(),
                api_key: None,
                ignore_eos: false,
                temperature: None,
                top_p: None,
                top_k: None,
            };
            let result = send_request(&client, "p", 4, "r", Instant::now());
            drop(client);
            server.join().unwrap();
            result.success
        };
        assert!(!served(false), "a stream broken off before [DONE] failed");
        assert!(served(true), "a stream broken off after [DONE] finished");
    }

    fn req(output_tokens: usize, chunks: usize, ttft: f64, e2el: f64) -> RequestResult {
        RequestResult {
            ttft,
            itl: vec![],
            e2el,
            output_tokens,
            chunks,
            start_time: 0.0,
            success: true,
            generated_text: String::new(),
            error: String::new(),
            cached_tokens: None,
            prompt_tokens: None,
            finish_reason: None,
        }
    }

    /// Tokens per chunk sit beside ITL: a token a chunk reads 1.0, a speculative stream's
    /// accepted runs and a held-back flush read more, and the count of such requests says how
    /// many ITL gaps span several tokens.
    #[test]
    fn chunking_reports_how_many_tokens_a_chunk_carried() {
        let one = req(48, 48, 0.1, 1.0);
        let spec = req(48, 16, 0.1, 1.0);
        let held_back = req(128, 3, 0.1, 4.0);
        let c = Chunking::of(&[&one, &spec, &held_back]);
        assert_eq!(c.median_tokens_per_chunk, Some(3.0));
        assert_eq!(c.multi_token_requests, 2);
        let c = Chunking::of(&[&one]);
        assert_eq!(
            (c.median_tokens_per_chunk, c.multi_token_requests),
            (Some(1.0), 0)
        );
        let mut obj = serde_json::Map::new();
        Chunking::of(&[]).add_json(&mut obj);
        assert_eq!(obj["median_tokens_per_chunk"], serde_json::Value::Null);
        assert_eq!(obj["multi_token_chunk_requests"], 0);
    }

    /// `--save-detailed` keeps vLLM's layout: parallel arrays in request order, seconds, an
    /// empty error for a request that succeeded; plus each stream's chunk count.
    #[test]
    fn detailed_json_is_vllms_layout_plus_chunks() {
        let ok = RequestResult {
            itl: vec![0.02, 0.03],
            start_time: 0.5,
            generated_text: "Hi there".into(),
            ..req(3, 3, 0.1, 0.15)
        };
        let failed = RequestResult::failed(0.7, 2.0, "status 500: boom".into());
        let run = Run {
            results: vec![ok, failed],
            input_lens: vec![12, 40],
            total_input_tokens: 12,
            total_time: 2.5,
        };
        let mut obj = serde_json::Map::new();
        add_detailed_json(&mut obj, &run);
        let j = serde_json::Value::Object(obj);
        assert_eq!(
            j,
            serde_json::json!({
                "input_lens": [12, 40],
                "output_lens": [3, 0],
                "ttfts": [0.1, 0.0],
                "itls": [[0.02, 0.03], []],
                "latencies": [0.15, 2.0],
                "start_times": [0.5, 0.7],
                "generated_texts": ["Hi there", ""],
                "errors": ["", "status 500: boom"],
                "chunks": [3, 0],
            })
        );
    }

    #[test]
    fn output_chunks_count_with_or_without_text_and_keepalives_and_closers_do_not() {
        let c = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        // Text: output, as before.
        assert!(is_progress(&c(
            r#"{"model":"m","choices":[{"text":"Hi","finish_reason":null}]}"#
        )));
        // oMLX's gpt-oss reasoning: its text stripped, still the decode.
        assert!(is_progress(&c(
            r#"{"model":"gpt-oss","choices":[{"text":"","finish_reason":null}]}"#
        )));
        // oMLX's keepalive while it prefills: not output.
        assert!(!is_progress(&c(
            r#"{"model":"keepalive","choices":[{"text":"","finish_reason":null}]}"#
        )));
        // From 0.7.3 its keepalive carries the real model name and reads as output, the same as
        // the gpt-oss chunk above: the Mac bench matrix serves oMLX with `--sse-keepalive-mode comment`.
        assert!(is_progress(&c(
            r#"{"model":"gpt-oss","choices":[{"index":0,"text":"","logprobs":null,"finish_reason":null}]}"#
        )));
        // llama.cpp's empty closing chunk, and a usage-only chunk: not output.
        assert!(!is_progress(&c(
            r#"{"model":"m","choices":[{"text":"","finish_reason":"stop"}]}"#
        )));
        assert!(!is_progress(&c(
            r#"{"choices":[],"usage":{"completion_tokens":64}}"#
        )));
        // A last token that comes with its finish_reason is output.
        assert!(is_progress(&c(
            r#"{"model":"m","choices":[{"text":".","finish_reason":"length"}]}"#
        )));
    }

    #[test]
    fn a_chat_stream_opening_role_chunk_is_not_output() {
        let c = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        // oMLX 0.7.3, chat, granite-4.2-3b, about 2,500 words in: its opening role chunks came at
        // 6 ms, before prefill, and the first token at 3,516 ms. OpenAI's API opens with the same.
        assert!(!is_progress(&c(
            r#"{"model":"granite-4.2-3b-q4-mlx","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#
        )));
        assert!(!is_progress(&c(
            r#"{"model":"granite-4.2-3b-q4-mlx","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#
        )));
        // A first token that comes with its role is output.
        assert!(is_progress(&c(
            r#"{"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"The"}}]}"#
        )));
        // A delta that is not only a role, text or not, is output, as #979 counts it.
        assert!(is_progress(&c(
            r#"{"model":"m","choices":[{"index":0,"delta":{"content":""}}]}"#
        )));
    }

    #[test]
    fn one_chunk_carrying_many_tokens_is_unstreamed() {
        // mlx_lm.server holding back 128 undecodable tokens: one empty final
        // chunk, TTFT == E2EL — would read as TPOT 0 ms.
        assert!(is_unstreamed(&req(128, 1, 6.1, 6.1)));
    }

    /// A dataset answer that came in one chunk has no decode interval: no TPOT, not 0 ms. A
    /// drafting engine sends a short answer at once (#1212); the forced 64-token answers never did.
    #[test]
    fn a_one_chunk_answer_has_no_task_tpot() {
        assert_eq!(
            task_tpot(&req(6, 1, 0.3, 0.3), 6),
            None,
            "six tokens in one chunk"
        );
        assert_eq!(
            task_tpot(&req(1, 1, 0.3, 0.3), 1),
            None,
            "a one-token answer"
        );
        let t = task_tpot(&req(6, 2, 0.30, 0.32), 6).expect("two chunks are timed");
        assert!(
            (t - 0.004).abs() < 1e-9,
            "first to last chunk over the tokens after the first"
        );
    }

    #[test]
    fn streamed_and_single_token_requests_are_timed() {
        assert!(!is_unstreamed(&req(128, 129, 3.8, 6.1)));
        // Two chunks for 128 tokens: 126 were held back and flushed at the
        // end, so its one ITL means nothing. TPOT spans first to last chunk,
        // so it holds as long as the first chunk came on time, which chunk
        // counts can't show. Nor can they tell this from spec decode sending
        // several tokens per chunk on purpose, so it stays timed.
        assert!(!is_unstreamed(&req(128, 2, 8.0, 10.3)));
        // max_tokens 1: one chunk is all there is to see.
        assert!(!is_unstreamed(&req(1, 1, 0.3, 0.3)));
    }

    fn turn(turn: usize, latency: f64, cached_tokens: Option<usize>) -> TurnResult {
        TurnResult {
            turn,
            success: true,
            latency,
            output_tokens: 1,
            prompt_tokens: Some(2100 + 400 * turn),
            cached_tokens,
        }
    }

    #[test]
    fn a_missing_cached_count_is_zero_only_from_a_server_that_reports_one() {
        // scratchy on a cold turn 1: no `prompt_tokens_details` at all.
        let stats = turn_stats(&[turn(0, 0.8, None), turn(1, 0.1, Some(2096))], 2);
        assert_eq!(stats[0].mean_cached_tokens, Some(0.0));
        assert_eq!(stats[1].mean_cached_tokens, Some(2096.0));
        assert_eq!(stats[1].mean_prompt_tokens, Some(2500.0));
        assert_eq!(stats[1].latencies, vec![0.1]);

        let never = turn_stats(&[turn(0, 0.8, None), turn(1, 0.1, None)], 2);
        assert_eq!(never[1].mean_cached_tokens, None);
    }

    #[test]
    fn failed_turns_count_toward_no_turn_stats() {
        let failed = TurnResult {
            success: false,
            ..turn(1, 9.0, Some(2096))
        };
        let stats = turn_stats(&[turn(0, 0.8, None), failed], 2);
        assert_eq!(stats[1].completed, 0);
        assert!(stats[1].latencies.is_empty());
        assert_eq!(stats[1].mean_prompt_tokens, None);
        // Its cached count came from a request that failed: not a report.
        assert_eq!(stats[0].mean_cached_tokens, None);
    }
}
