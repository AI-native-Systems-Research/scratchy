// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! Talking to a running OpenAI-compatible server: `scr chat` without a model (`--url`), and
//! `scr complete`. Network clients, so only a `fetch` build has them.

use std::io::{self, BufRead, Write};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::args::{ChatArgs, CompleteArgs};
use crate::http::RemoteClient;

fn read_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    io::stdout().flush().ok();
    let stdin = io::stdin();
    let mut line = String::new();
    match stdin.lock().read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line.trim_end().to_string()),
        Err(_) => None,
    }
}

fn build_client(api_key: &str) -> RemoteClient {
    RemoteClient::new(api_key)
}

fn resolve_model_remote(
    client: &RemoteClient,
    base_url: &str,
    explicit: Option<&str>,
) -> Result<String> {
    if let Some(name) = explicit {
        return Ok(name.to_string());
    }
    let body = client
        .get_json(&format!("{base_url}/models"))
        .context("failed to list models from server")?;
    body["data"][0]["id"]
        .as_str()
        .map(|s| s.to_string())
        .context("no models available on the server")
}

/// Stream SSE using chunked transfer — reads line-by-line from the response
/// body for true streaming output.
fn stream_sse_chunked(
    mut reader: impl std::io::Read,
    extract_content: fn(&Value) -> Option<&str>,
) -> Result<String> {
    let mut output = String::new();
    let mut buf = String::new();
    let mut chunk = [0u8; 8192];

    loop {
        let n = reader
            .read(&mut chunk)
            .context("error reading SSE stream")?;
        if n == 0 {
            break;
        }
        buf.push_str(&String::from_utf8_lossy(&chunk[..n]));

        while let Some(newline_pos) = buf.find('\n') {
            let line = buf[..newline_pos].trim().to_string();
            buf = buf[newline_pos + 1..].to_string();

            if !line.starts_with("data: ") {
                continue;
            }
            let data = &line[6..];
            if data == "[DONE]" {
                println!();
                return Ok(output);
            }
            if let Ok(chunk) = serde_json::from_str::<Value>(data)
                && let Some(content) = extract_content(&chunk)
            {
                output.push_str(content);
                print!("{content}");
                io::stdout().flush().ok();
            }
        }
    }
    println!();
    Ok(output)
}

fn extract_chat_content(chunk: &Value) -> Option<&str> {
    chunk["choices"][0]["delta"]["content"].as_str()
}

fn extract_completion_text(chunk: &Value) -> Option<&str> {
    chunk["choices"][0]["text"].as_str()
}

pub(super) fn run_chat_remote(args: &ChatArgs) -> Result<()> {
    let api_key = args
        .api_key
        .as_deref()
        .or(std::env::var("OPENAI_API_KEY").ok().as_deref())
        .unwrap_or("EMPTY")
        .to_string();

    let client = build_client(&api_key);
    let model = resolve_model_remote(&client, &args.url, args.model_name.as_deref())?;
    println!("Using model: {model}");

    let mut conversation: Vec<Value> = Vec::new();
    if let Some(ref system_prompt) = args.system_prompt {
        conversation.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }

    let mut chat_body = serde_json::json!({
        "model": model,
        "stream": true,
    });
    if let Some(mt) = args.max_tokens {
        chat_body["max_tokens"] = serde_json::json!(mt);
    }

    if let Some(ref message) = args.quick {
        conversation.push(serde_json::json!({
            "role": "user",
            "content": message,
        }));
        chat_body["messages"] = serde_json::json!(conversation);
        let resp = client
            .post_stream(&format!("{}/chat/completions", args.url), &chat_body)
            .context("failed to send chat completion request")?;
        stream_sse_chunked(resp, extract_chat_content)?;
        return Ok(());
    }

    println!("Please enter a message for the chat model:");
    while let Some(input) = read_line("> ") {
        if input.is_empty() {
            continue;
        }
        conversation.push(serde_json::json!({
            "role": "user",
            "content": input,
        }));
        chat_body["messages"] = serde_json::json!(conversation);
        let resp = client
            .post_stream(&format!("{}/chat/completions", args.url), &chat_body)
            .context("failed to send chat completion request")?;
        let output = stream_sse_chunked(resp, extract_chat_content)?;
        conversation.push(serde_json::json!({
            "role": "assistant",
            "content": output,
        }));
    }
    Ok(())
}
pub async fn run_complete(args: CompleteArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || run_complete_blocking(args))
        .await
        .context("complete task panicked")?
}

fn run_complete_blocking(args: CompleteArgs) -> Result<()> {
    let api_key = args
        .api_key
        .as_deref()
        .or(std::env::var("OPENAI_API_KEY").ok().as_deref())
        .unwrap_or("EMPTY")
        .to_string();

    let client = build_client(&api_key);
    let model = resolve_model_remote(&client, &args.url, args.model_name.as_deref())?;
    println!("Using model: {model}");

    let mut body = serde_json::json!({
        "model": model,
        "stream": true,
    });
    if let Some(max_tokens) = args.max_tokens {
        body["max_tokens"] = serde_json::json!(max_tokens);
    }

    if let Some(ref prompt) = args.quick {
        body["prompt"] = serde_json::json!(prompt);
        let resp = client
            .post_stream(&format!("{}/completions", args.url), &body)
            .context("failed to send completion request")?;
        stream_sse_chunked(resp, extract_completion_text)?;
        return Ok(());
    }

    println!("Please enter prompt to complete:");
    while let Some(input) = read_line("> ") {
        if input.is_empty() {
            continue;
        }
        body["prompt"] = serde_json::json!(input);
        let resp = client
            .post_stream(&format!("{}/completions", args.url), &body)
            .context("failed to send completion request")?;
        stream_sse_chunked(resp, extract_completion_text)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_chat_content() {
        let chunk = serde_json::json!({
            "choices": [{"delta": {"content": "Hello"}}]
        });
        assert_eq!(extract_chat_content(&chunk), Some("Hello"));

        let empty = serde_json::json!({"choices": [{"delta": {}}]});
        assert_eq!(extract_chat_content(&empty), None);
    }

    #[test]
    fn test_extract_completion_text() {
        let chunk = serde_json::json!({
            "choices": [{"text": "world"}]
        });
        assert_eq!(extract_completion_text(&chunk), Some("world"));

        let null_text = serde_json::json!({"choices": [{"text": null}]});
        assert_eq!(extract_completion_text(&null_text), None);
    }
}
