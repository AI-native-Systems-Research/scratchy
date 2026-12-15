// SPDX-License-Identifier: Apache-2.0
//! No Metal kernel reports a shape error (purity rule P4: no runtime refusals). A kernel that
//! checks its shape at run time and writes a code back has refused a shape the lowering should
//! have made unrepresentable; the fix is the constant, never the check.
//!
//! It reads every hand-written `.metal` and `.h` under `shaders/` (a file whose first line is an
//! Apple copyright header is MLX-derived and is not read) with its comments blanked, and fails
//! naming `file:line` for each of:
//! - an identifier with an `ERR` component (`ERR_SHAPE`, `SCRATCHY_ERR_SHAPE`, `KERNEL_ERR`);
//! - a `[[buffer(n)]]` parameter whose name has an `err`, `error`, `errors`, `status`,
//!   `refused`, `refusal`, `fail`, `failed` or `failure` component: an error or status
//!   out-buffer.
//!
//! It reads source text, so a code spelled any other way gets past it. CUDA's launchers, which
//! return `SCRATCHY_CUDA_ERR_SHAPE`, are not covered yet.

use std::fs;
use std::path::{Path, PathBuf};

/// The `_`-separated name components that mark an error or status out-buffer.
const STATUS_WORDS: &[&str] = &[
    "err", "error", "errors", "status", "refused", "refusal", "fail", "failed", "failure",
];

fn shader_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.expect("shader dir entry").path();
        if path.is_dir() {
            shader_files(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("metal" | "h")
        ) {
            out.push(path);
        }
    }
}

/// `src` with every `//` and `/* */` comment replaced by spaces, newlines kept.
fn blank_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
        } else if b[i..].starts_with(b"/*") {
            let end = src[i + 2..].find("*/").map_or(b.len(), |e| i + 2 + e + 2);
            out.extend(
                src[i..end]
                    .chars()
                    .map(|c| if c == '\n' { '\n' } else { ' ' }),
            );
            i = end;
        } else {
            let c = src[i..].chars().next().expect("char at a char boundary");
            out.push(c);
            i += c.len_utf8();
        }
    }
    out
}

/// Every identifier on `line`, with its byte offset.
fn identifiers(line: &str) -> Vec<(usize, &str)> {
    let mut ids = Vec::new();
    let mut start = None;
    for (at, c) in line.char_indices().chain([(line.len(), ' ')]) {
        let word = c == '_' || c.is_ascii_alphanumeric();
        match (start, word) {
            (None, true) => start = Some(at),
            (Some(s), false) => {
                if !line.as_bytes()[s].is_ascii_digit() {
                    ids.push((s, &line[s..at]));
                }
                start = None;
            }
            _ => {}
        }
    }
    ids
}

#[test]
fn kernels_report_no_shape_error() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut files = Vec::new();
    shader_files(&root, &mut files);
    files.sort();
    let mut hits = Vec::new();
    for path in &files {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let first = src.lines().next().unwrap_or("");
        if first.contains("Copyright") && first.contains("Apple Inc.") {
            continue;
        }
        let name = path.strip_prefix(&root).expect("under shaders/").display();
        for (n, line) in blank_comments(&src).lines().enumerate() {
            for (at, id) in identifiers(line) {
                if id.split('_').any(|c| c == "ERR") {
                    hits.push(format!("shaders/{name}:{}: error code `{id}`", n + 1));
                }
                let bound = line[at + id.len()..].trim_start().starts_with("[[buffer(");
                let lower = id.to_ascii_lowercase();
                if bound && lower.split('_').any(|c| STATUS_WORDS.contains(&c)) {
                    hits.push(format!("shaders/{name}:{}: status buffer `{id}`", n + 1));
                }
            }
        }
    }
    assert!(
        !files.is_empty(),
        "no shaders found under {}",
        root.display()
    );
    assert!(
        hits.is_empty(),
        "a Metal kernel reports a shape error (P4: make the shape unrepresentable instead):\n  {}",
        hits.join("\n  ")
    );
}
