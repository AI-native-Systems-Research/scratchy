//! `scratchy-site cuda-import`: one run's results into its data file.
//!
//! The spec is a run file (`.json` or `.json.gz`) that holds everything the results do not: the
//! date, the GPU, both servers' provenance, the models (stems, display names, pins), the prompt
//! lengths, and the page's text. Its cells and the models' coherence and binary are replaced by
//! what the results say.
//!
//! Each `<model>=<dir>` names one model's results folder, as `backends/cuda/scripts/e2e.sh`
//! leaves it (`…/results/results/`). scratchy's side is B, the run's commit; side A, the
//! comparison commit, is never the page's. Read from it:
//!
//! - `ab-b-r<n>-<in>-<out>.json`, `vllm-r<n>-<in>-<out>.json` (`vllm-<in>-<out>.json`: one run,
//!   before 2026-12): TTFT, TPOT and tok/s at concurrency 1, from `bench serve`'s saved result;
//! - `france-scr-b-r<n>.json`, `france-vllm-r<n>.json`: TTFT on the France prompt. Read and
//!   checked (refused unless every request answered HTTP 200 with a first token), but no cell:
//!   the 128-token cells show short-prompt latency, and the France question counts on the page
//!   only as the start time's first answer. Each model's means are printed instead, with any
//!   server whose answers did not all say "Paris" within 32 tokens;
//! - `conc-scr-b-r<n>-c<c>.json`, `conc-vllm-batch-r<n>-c<c>.json`: tok/s at concurrency c,
//!   scratchy queueing at one request at a time, vLLM batching. Read and checked, but no cell:
//!   the page compares one request at a time until scratchy batches (#1298). Each model's means
//!   are printed instead, for the open-levers text that cites them;
//! - `mem-scr-b-r<n>.json`, `mem-vllm-r<n>.json`: peak GPU memory (`peak_mib`), scenario
//!   `default`, each server as its latency cells ran it;
//! - `binary-b.json`: the model's `binary` (`sha256`, `size_bytes`);
//! - `ab.md`: the model's coherence, side B's line.
//!
//! `mem-vllm-batch-r<n>.json` is left out: no scratchy server batches, so it has no side to pair
//! with. Everything else in the folder (side A, logs, the raw `mem-*.csv`) is not the page's.
//!
//! A schema 2 spec (the matrix) reads its TTFT, TPOT and tok/s cells from `matrix.sh`'s files
//! alone, `matrix-scr-b-r<n>-c<conc>-<in>-<out>.json` and `matrix-vllm-r<n>-c<conc>-<in>-<out>.json`,
//! `bench serve`'s saved result, one a side, server start and cell. A file's own fields place it
//! and must agree with its name: `max_concurrency` is the concurrency, one of the spec's
//! `concurrencies`; `total_input_tokens / completed` is within 2 tokens of the name's prompt
//! length and of one of the spec's `contexts` (random prompts land up to 2 tokens off the length
//! asked); `total_output_tokens / completed` is the spec's `output_tokens`. Each headline is its
//! side's mean over its server starts (`median_ttft_ms`, `median_tpot_ms`, `output_throughput`),
//! and so is each p99 (`p99_ttft_ms`, `p99_tpot_ms`). A place one side alone measured is a
//! one-sided cell, and a "one side only" line says so. The `ab-*`, `vllm-r*` and `conc-*` files
//! are read and checked as above, but give no cell: their means are printed. Side A's
//! `matrix-scr-a-*` is not the page's.
//!
//! `--start <file or folder>` (repeatable) adds start.sh's records, `start-<s1|s2|s3>-<engine>-
//! <model>.json` (a folder is searched for them), matched to the spec's models by checkpoint and
//! revision: each record's `total_s` and phases, one rep per record. A start cell holds the
//! records of one model, scenario and image pull (cold, or the image cached on the node), and a
//! pull only one engine had gets no cell: a cold pull is never averaged with a cached image, nor
//! compared with one. A scratchy record must have run the spec's commit: its `commit`, when it
//! has one, is that commit, and an image start's `image` is tagged `:<sha8>-`. `--images <file>`
//! adds the image sizes, as `backends/cuda/scripts/images.sh` reads them from the registry and
//! writes them: `{"<stem>": {"scratchy_compressed_mb": …, "scratchy_unpacked_mb": …,
//! "vllm_compressed_mb": …, "vllm_unpacked_mb": …}}`, MB. A size not measured is absent (or
//! null), and a scenario missing either side gets no cell: never a zero. A top-level `_source`
//! says how the sizes were measured and becomes the image cells' note; other `_` keys are skipped.
//!
//! The file is written gzipped as `<date>-<sha8>.json.gz` in the output folder, after the page's
//! own checks pass.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::data::{Binary, Cell, Metric, P99, Phases, Pull, Reps, Run, Scenario, SidePhases};
use super::{file_name, parse, problems};
use crate::datafile;

/// What `cuda-import` was asked to do.
pub struct Import {
    pub spec: PathBuf,
    pub out: PathBuf,
    /// Set every cell's `carried` to this, followed by the files the cell came from.
    pub carried: Option<String>,
    pub dirs: Vec<(String, PathBuf)>,
    /// start.sh's records, files or folders holding them.
    pub start: Vec<PathBuf>,
    /// The image sizes, per model stem.
    pub images: Option<PathBuf>,
}

pub const USAGE: &str = "scratchy-site cuda-import <spec.json[.gz]> <out dir> [--carried <source>] \
                         [--start <file or dir>]... [--images <file>] <model>=<results dir>...";

/// `cuda-import`'s arguments, after the subcommand.
pub fn args(rest: &[String]) -> Result<Import, String> {
    let mut import = Import {
        spec: PathBuf::new(),
        out: PathBuf::new(),
        carried: None,
        dirs: Vec::new(),
        start: Vec::new(),
        images: None,
    };
    let mut positional = Vec::new();
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        let mut value = |flag: &str| it.next().cloned().ok_or(format!("{flag} needs a value"));
        match a.as_str() {
            "--carried" => import.carried = Some(value("--carried")?),
            "--start" => import.start.push(PathBuf::from(value("--start")?)),
            "--images" => import.images = Some(PathBuf::from(value("--images")?)),
            _ => match a.split_once('=') {
                Some((model, dir)) => import.dirs.push((model.to_string(), PathBuf::from(dir))),
                None => positional.push(PathBuf::from(a)),
            },
        }
    }
    match positional.as_slice() {
        [spec, out] if !import.dirs.is_empty() => {
            (import.spec, import.out) = (spec.clone(), out.clone());
            Ok(import)
        }
        _ => Err(format!("usage: {USAGE}")),
    }
}

/// A JSON file, parsed, with its name for every error.
fn json(path: &Path) -> Result<(String, serde_json::Value), String> {
    let file = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{file}: {e}"))?;
    let v = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
    Ok((file, v))
}

fn num(file: &str, v: &serde_json::Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| format!("{file}: no number `{key}`"))
}

fn text<'a>(v: &'a serde_json::Value, key: &str) -> &'a str {
    v.get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
}

/// One side's values from one saved `bench serve` result.
struct Bench {
    file: String,
    /// Input tokens per request: the cell's prompt length.
    prompt: u32,
    ttft: f64,
    tpot: f64,
    tok_s: f64,
}

/// A saved `bench serve` result's completed requests; refused unless at least one completed and
/// none failed.
fn completed(file: &str, v: &serde_json::Value) -> Result<f64, String> {
    let completed = num(file, v, "completed")?;
    let failed = v
        .get("failed")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    if completed < 1.0 || failed != 0.0 {
        return Err(format!("{file}: {completed} completed, {failed} failed"));
    }
    Ok(completed)
}

fn bench(path: &Path) -> Result<Bench, String> {
    let (file, v) = json(path)?;
    let completed = completed(&file, &v)?;
    Ok(Bench {
        prompt: (num(&file, &v, "total_input_tokens")? / completed).round() as u32,
        ttft: num(&file, &v, "mean_ttft_ms")?,
        tpot: num(&file, &v, "mean_tpot_ms")?,
        tok_s: num(&file, &v, "output_throughput")?,
        file,
    })
}

/// How far a matrix file's prompt length may sit from the length asked: the random prompts land
/// within 2 tokens of it (`crates/benches/src/datasets.rs`).
const PROMPT_SLACK: f64 = 2.0;

/// One side's values from one matrix cell's saved `bench serve` result.
struct Matrix {
    file: String,
    /// Input tokens per request, as measured.
    prompt: f64,
    ttft: f64,
    tpot: f64,
    tok_s: f64,
    p99_ttft: f64,
    p99_tpot: f64,
}

/// A matrix file, refused unless its fields agree with its name (`conc`, `prompt`, `out`) and
/// its output length is the spec's `output_tokens`.
fn matrix(
    path: &Path,
    conc: u32,
    prompt: u32,
    out: u32,
    output_tokens: u32,
) -> Result<Matrix, String> {
    let (file, v) = json(path)?;
    let completed = completed(&file, &v)?;
    let max = num(&file, &v, "max_concurrency")?;
    if max != f64::from(conc) {
        return Err(format!(
            "{file}: max_concurrency {max} is not the concurrency {conc} its name says"
        ));
    }
    let input = num(&file, &v, "total_input_tokens")? / completed;
    if (input - f64::from(prompt)).abs() > PROMPT_SLACK {
        return Err(format!(
            "{file}: {input:.1} input tokens a request is not within 2 of the {prompt} its name says"
        ));
    }
    let output = num(&file, &v, "total_output_tokens")? / completed;
    if output != f64::from(output_tokens) || out != output_tokens {
        return Err(format!(
            "{file}: {output} output tokens a request (its name says {out}), not the spec's \
             output_tokens {output_tokens}"
        ));
    }
    Ok(Matrix {
        prompt: input,
        ttft: num(&file, &v, "median_ttft_ms")?,
        tpot: num(&file, &v, "median_tpot_ms")?,
        tok_s: num(&file, &v, "output_throughput")?,
        p99_ttft: num(&file, &v, "p99_ttft_ms")?,
        p99_tpot: num(&file, &v, "p99_tpot_ms")?,
        file,
    })
}

/// A France run's mean TTFT, and whether every answer said "Paris"; refused unless every request
/// answered HTTP 200 with a first token. A reasoning model can spend its 32 tokens reasoning
/// before it names Paris, and its first token still marks its TTFT.
fn france(path: &Path) -> Result<(String, f64, bool), String> {
    let (file, v) = json(path)?;
    let requests = (v.get("requests").and_then(serde_json::Value::as_array))
        .ok_or(format!("{file}: no `requests`"))?;
    let ok = |r: &serde_json::Value| text(r, "http") == "200" && r["ttft_ms"].as_f64().is_some();
    if requests.is_empty() || !requests.iter().all(ok) {
        return Err(format!(
            "{file}: not every request answered HTTP 200 with a first token"
        ));
    }
    let ttft = num(&file, &v, "mean_ttft_ms")?;
    Ok((file, ttft, v["all_paris"].as_bool() == Some(true)))
}

/// What one results file holds, by its name.
#[derive(Debug, PartialEq)]
enum Kind {
    /// A `bench serve` result: one side's latency at concurrency 1, or its tok/s at `conc`.
    Bench {
        scratchy: bool,
        conc: u32,
    },
    France {
        scratchy: bool,
    },
    Memory {
        scratchy: bool,
    },
    Binary,
    /// A matrix cell's `bench serve` result: one side at one concurrency, prompt and output
    /// length, by its name.
    Matrix {
        scratchy: bool,
        conc: u32,
        prompt: u32,
        out: u32,
    },
}

/// A run tag's server: scratchy's B runs, vLLM's latency runs, or vLLM's batching server.
#[derive(PartialEq)]
enum Tag {
    Scratchy,
    Vllm,
    VllmBatch,
}

fn tag(t: &str) -> Option<Tag> {
    if t.starts_with("scr-b-r") {
        Some(Tag::Scratchy)
    } else if t.starts_with("vllm-batch-r") {
        Some(Tag::VllmBatch)
    } else if t.starts_with("vllm-r") {
        Some(Tag::Vllm)
    } else {
        None
    }
}

/// The kind of the file named `name`; None for a file that is not the page's.
fn kind(name: &str) -> Result<Option<Kind>, String> {
    if name.starts_with("start-") {
        return Err(format!("{name}: a start record; pass it with --start"));
    }
    let Some(stem) = name.strip_suffix(".json") else {
        return Ok(None);
    };
    Ok(if stem.starts_with("ab-b-r") {
        Some(Kind::Bench {
            scratchy: true,
            conc: 1,
        })
    } else if stem.starts_with("vllm-") {
        Some(Kind::Bench {
            scratchy: false,
            conc: 1,
        })
    } else if let Some(t) = stem.strip_prefix("france-") {
        match tag(t) {
            Some(Tag::Scratchy) => Some(Kind::France { scratchy: true }),
            Some(Tag::Vllm) => Some(Kind::France { scratchy: false }),
            _ => None,
        }
    } else if let Some((t, c)) = stem.strip_prefix("conc-").and_then(|r| r.rsplit_once("-c")) {
        match (tag(t), c.parse::<u32>()) {
            (Some(Tag::Scratchy), Ok(conc)) => Some(Kind::Bench {
                scratchy: true,
                conc,
            }),
            (Some(Tag::VllmBatch), Ok(conc)) => Some(Kind::Bench {
                scratchy: false,
                conc,
            }),
            _ => None,
        }
    } else if let Some(t) = stem.strip_prefix("mem-") {
        match tag(t) {
            Some(Tag::Scratchy) => Some(Kind::Memory { scratchy: true }),
            Some(Tag::Vllm) => Some(Kind::Memory { scratchy: false }),
            _ => None,
        }
    } else if stem == "binary-b" {
        Some(Kind::Binary)
    } else if let Some(rest) = stem.strip_prefix("matrix-") {
        // Side A's `matrix-scr-a-` is not the page's.
        let side = (rest.strip_prefix("scr-b-").map(|r| (true, r)))
            .or_else(|| rest.strip_prefix("vllm-").map(|r| (false, r)));
        let Some((scratchy, r)) = side else {
            return Ok(None);
        };
        let n = |p: &str, pre: &str| p.strip_prefix(pre).and_then(|x| x.parse::<u32>().ok());
        match r.split('-').collect::<Vec<_>>().as_slice() {
            [rep, c, i, o] if n(rep, "r").is_some() => match (n(c, "c"), n(i, ""), n(o, "")) {
                (Some(conc), Some(prompt), Some(out)) => Some(Kind::Matrix {
                    scratchy,
                    conc,
                    prompt,
                    out,
                }),
                _ => None,
            },
            _ => None,
        }
        .map(Some)
        .ok_or_else(|| {
            format!(
                "{name}: a matrix file is named matrix-<scr-b|vllm>-r<n>-c<conc>-<in>-<out>.json"
            )
        })?
    } else {
        None
    })
}

/// The coherence of side B, from ab.md: "## Coherence, B (054b1e01) (…): 5/5 PASS" gives
/// ("054b1e01", "5/5").
fn coherence(dir: &Path) -> Result<Option<(String, String)>, String> {
    let path = dir.join("ab.md");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(None);
    };
    let Some(line) = text.lines().find(|l| l.starts_with("## Coherence, B (")) else {
        return Ok(None);
    };
    let sha = line["## Coherence, B (".len()..]
        .split(')')
        .next()
        .unwrap_or("");
    let score = (line.rsplit(": ").next())
        .and_then(|s| s.split_whitespace().next())
        .filter(|s| s.contains('/'))
        .ok_or_else(|| format!("{}: no score in {line:?}", path.display()))?;
    Ok(Some((sha.to_string(), score.to_string())))
}

/// A results folder's name as a `carried` source names it: the pod's, the folder above the
/// `results/` ones.
fn pod(dir: &Path) -> String {
    (dir.components().rev())
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .find(|c| c != "results" && !c.is_empty())
        .unwrap_or_default()
}

/// Where a cell is: its metric, and prompt or scenario.
struct At {
    metric: Metric,
    context: Option<String>,
    scenario: Option<Scenario>,
}

/// One cell from both sides' runs at concurrency 1, its headlines their means: a side with no
/// runs has NaN, not measured.
fn cell_of(model: &str, at: At, reps: Reps, carried: Option<String>) -> Cell {
    Cell {
        model: model.to_string(),
        metric: at.metric,
        context: at.context,
        scenario: at.scenario,
        pull: None,
        conc: 1,
        vllm: super::mean(&reps.vllm),
        scratchy: super::mean(&reps.scratchy),
        reps,
        p99: None,
        phases: None,
        note: None,
        carried,
    }
}

/// How a cell's value is read out of a `bench serve` result.
type Pick = fn(&Bench) -> f64;

/// How a matrix cell's value, or its p99, is read out of a matrix file.
type MatrixPick = fn(&Matrix) -> f64;

/// Both sides' runs of one kind, and the files they came from.
#[derive(Default)]
struct Runs {
    vllm: Vec<f64>,
    scratchy: Vec<f64>,
    files: Vec<String>,
}

impl Runs {
    fn push(&mut self, scratchy: bool, v: f64, file: String) {
        if scratchy {
            &mut self.scratchy
        } else {
            &mut self.vllm
        }
        .push(v);
        self.files.push(file);
    }
}

/// What one model's results folder gives: its cells, its binary, and the results it reads but
/// puts on no cell (the concurrency and France runs), their means as lines to print.
struct Folder {
    cells: Vec<Cell>,
    binary: Option<Binary>,
    not_shown: Vec<String>,
}

/// One model's cells from its results folder, and its binary.
fn folder(run: &Run, model: &str, dir: &Path, carried: Option<&str>) -> Result<Folder, String> {
    let at = |e: String| format!("{model} ({}): {e}", dir.display());
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| at(e.to_string()))?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect();
    names.sort();
    let is_matrix = run.schema == 2;
    // (scratchy, conc, prompt) -> its results, in file order.
    let mut benches: BTreeMap<(bool, u32, u32), Vec<Bench>> = BTreeMap::new();
    // (conc, context, scratchy) -> a matrix cell's results, one a server start, in file order.
    let mut matrix_runs: BTreeMap<(u32, String, bool), Vec<Matrix>> = BTreeMap::new();
    let (mut france_runs, mut memory, mut binary) = (Runs::default(), Runs::default(), None);
    // The servers whose France answers did not all say "Paris" within their 32 tokens.
    let mut no_paris = std::collections::BTreeSet::new();
    for name in &names {
        let path = dir.join(name);
        match kind(name).map_err(at)? {
            Some(Kind::Bench { scratchy, conc }) => {
                let b = bench(&path).map_err(at)?;
                benches
                    .entry((scratchy, conc, b.prompt))
                    .or_default()
                    .push(b);
            }
            Some(Kind::France { scratchy }) => {
                let (file, ttft, paris) = france(&path).map_err(at)?;
                if !paris {
                    no_paris.insert(if scratchy { "scratchy" } else { "vLLM" });
                }
                france_runs.push(scratchy, ttft, file);
            }
            Some(Kind::Memory { scratchy }) => {
                let (file, v) = json(&path).map_err(at)?;
                let peak = num(&file, &v, "peak_mib").map_err(at)?;
                memory.push(scratchy, peak, file);
            }
            Some(Kind::Binary) => {
                let (file, v) = json(&path).map_err(at)?;
                let built = text(&v, "commit");
                if built.is_empty()
                    || !run
                        .scratchy
                        .commit
                        .as_deref()
                        .unwrap_or("")
                        .starts_with(built)
                {
                    return Err(at(format!(
                        "{file}: built at {built:?}, not the spec's commit"
                    )));
                }
                binary = Some(Binary {
                    sha256: (v.get("sha256").and_then(serde_json::Value::as_str))
                        .ok_or_else(|| at(format!("{file}: no `sha256`")))?
                        .to_string(),
                    size_bytes: (v.get("size_bytes").and_then(serde_json::Value::as_u64))
                        .ok_or_else(|| at(format!("{file}: no `size_bytes`")))?,
                });
            }
            // A schema 1 spec reads no matrix file, as before the matrix.
            Some(Kind::Matrix {
                scratchy,
                conc,
                prompt,
                out,
            }) if is_matrix => {
                let want = run
                    .output_tokens
                    .ok_or_else(|| at("a schema 2 spec needs its output_tokens".to_string()))?;
                let m = matrix(&path, conc, prompt, out, want).map_err(at)?;
                if !run.concurrencies.contains(&conc) {
                    return Err(at(format!(
                        "{}: concurrency {conc} is none of the spec's concurrencies",
                        m.file
                    )));
                }
                let k = (run.contexts.iter())
                    .find(|(_, v)| (f64::from(**v) - m.prompt).abs() <= PROMPT_SLACK)
                    .map(|(k, _)| k.clone())
                    .ok_or_else(|| {
                        at(format!(
                            "{}: {:.1} input tokens a request is within 2 of none of the spec's \
                             contexts",
                            m.file, m.prompt
                        ))
                    })?;
                matrix_runs.entry((conc, k, scratchy)).or_default().push(m);
            }
            Some(Kind::Matrix { .. }) | None => {}
        }
    }
    let source =
        |files: &[&str]| carried.map(|c| format!("{c}: {}/{{{}}}", pod(dir), files.join(",")));
    let context = |prompt: u32| {
        (run.contexts.iter())
            .find(|(_, v)| **v == prompt)
            .map(|(k, _)| k.clone())
    };
    let (mut out, mut not_shown) = (Vec::new(), Vec::new());
    let mut keys: Vec<(u32, u32)> = benches.keys().map(|&(_, c, p)| (c, p)).collect();
    keys.sort();
    keys.dedup();
    for (conc, prompt) in keys {
        let (Some(s), Some(v)) = (
            benches.get(&(true, conc, prompt)),
            benches.get(&(false, conc, prompt)),
        ) else {
            return Err(at(format!(
                "conc {conc} at {prompt} tokens is measured on one side only"
            )));
        };
        let tok_s = |bs: &[Bench]| super::mean(&bs.iter().map(|b| b.tok_s).collect::<Vec<_>>());
        let files: Vec<&str> = s.iter().chain(v).map(|b| b.file.as_str()).collect();
        // A matrix's latency and throughput come from its own files: e2e.sh's, at any prompt
        // length, are checked and printed.
        if is_matrix {
            not_shown.push(format!(
                "{model} e2e.sh at concurrency {conc}, {prompt} in (the matrix files are the \
                 page's): vLLM {:.1} tok/s, scratchy {:.1} tok/s (mean output_throughput of {})",
                tok_s(v),
                tok_s(s),
                files.join(", ")
            ));
            continue;
        }
        let k = context(prompt).ok_or_else(|| {
            at(format!(
                "{prompt} input tokens is none of the spec's contexts"
            ))
        })?;
        if conc > 1 {
            not_shown.push(format!(
                "{model} at concurrency {conc}, {k} in (one request at a time until #1298): \
                 vLLM {:.1} tok/s, scratchy {:.1} tok/s (mean output_throughput of {})",
                tok_s(v),
                tok_s(s),
                files.join(", ")
            ));
            continue;
        }
        let picks: &[(Metric, Pick)] = &[
            (Metric::Ttft, |b| b.ttft),
            (Metric::Tpot, |b| b.tpot),
            (Metric::TokS, |b| b.tok_s),
        ];
        for &(metric, pick) in picks {
            let reps = Reps {
                vllm: v.iter().map(pick).collect(),
                scratchy: s.iter().map(pick).collect(),
            };
            let where_ = At {
                metric,
                context: Some(k.clone()),
                scenario: None,
            };
            out.push(cell_of(model, where_, reps, source(&files)));
        }
    }
    let mut places: Vec<(u32, String)> = matrix_runs
        .keys()
        .map(|(c, k, _)| (*c, k.clone()))
        .collect();
    places.dedup();
    for (conc, k) in places {
        let none = Vec::new();
        let side = |scratchy: bool| {
            matrix_runs
                .get(&(conc, k.clone(), scratchy))
                .unwrap_or(&none)
        };
        let (s, v) = (side(true), side(false));
        let files: Vec<&str> = s.iter().chain(v).map(|m| m.file.as_str()).collect();
        if s.is_empty() || v.is_empty() {
            not_shown.push(format!(
                "{model} at concurrency {conc}, {k} in: one side only, {} not measured ({})",
                if s.is_empty() { "scratchy" } else { "vLLM" },
                files.join(", ")
            ));
        }
        let picks: &[(Metric, MatrixPick, Option<MatrixPick>)] = &[
            (Metric::Ttft, |m| m.ttft, Some(|m| m.p99_ttft)),
            (Metric::Tpot, |m| m.tpot, Some(|m| m.p99_tpot)),
            (Metric::TokS, |m| m.tok_s, None),
        ];
        for &(metric, pick, p99) in picks {
            let reps = Reps {
                vllm: v.iter().map(pick).collect(),
                scratchy: s.iter().map(pick).collect(),
            };
            let where_ = At {
                metric,
                context: Some(k.clone()),
                scenario: None,
            };
            let mut c = cell_of(model, where_, reps, source(&files));
            c.conc = conc;
            // Each side's p99 as its headline is: the mean over its server starts.
            let mean = |ms: &[Matrix], p: MatrixPick| {
                (!ms.is_empty()).then(|| super::mean(&ms.iter().map(p).collect::<Vec<_>>()))
            };
            c.p99 = p99.map(|p| P99 {
                vllm: mean(v, p),
                scratchy: mean(s, p),
            });
            out.push(c);
        }
    }
    for (runs, what) in [(&france_runs, "France"), (&memory, "memory")] {
        if runs.scratchy.is_empty() != runs.vllm.is_empty() {
            return Err(at(format!("the {what} runs are on one side only")));
        }
    }
    if !france_runs.scratchy.is_empty() {
        let no_paris: Vec<&str> = no_paris.iter().copied().collect();
        not_shown.push(format!(
            "{model} France prompt (the start time's first answer only): vLLM {:.1} ms, scratchy \
             {:.1} ms TTFT (mean_ttft_ms of {}){}",
            super::mean(&france_runs.vllm),
            super::mean(&france_runs.scratchy),
            france_runs.files.join(", "),
            if no_paris.is_empty() {
                String::new()
            } else {
                format!(
                    "; no \"Paris\" within 32 tokens on {}",
                    no_paris.join(" and ")
                )
            }
        ));
    }
    if !memory.scratchy.is_empty() {
        let files: Vec<&str> = memory.files.iter().map(String::as_str).collect();
        let where_ = At {
            metric: Metric::PeakGpu,
            context: None,
            scenario: Some(Scenario::Default),
        };
        let reps = Reps {
            vllm: memory.vllm,
            scratchy: memory.scratchy,
        };
        out.push(cell_of(model, where_, reps, source(&files)));
    }
    Ok(Folder {
        cells: out,
        binary,
        not_shown,
    })
}

/// Every start record under `paths`: a file as given, a folder searched for `start-*.json`.
fn start_records(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            entries.sort();
            for e in entries {
                walk(&e, out)?;
            }
        } else if p.file_name().is_some_and(|n| {
            let n = n.to_string_lossy();
            n.starts_with("start-") && n.ends_with(".json")
        }) {
            out.push(p.to_path_buf());
        }
        Ok(())
    }
    let mut out = Vec::new();
    for p in paths {
        walk(p, &mut out)?;
    }
    Ok(out)
}

/// One start record: its model (by checkpoint), scenario, engine, rep, total and phases.
struct Start {
    file: String,
    model: String,
    scenario: Scenario,
    scratchy: bool,
    rep: u64,
    total: f64,
    phases: Phases,
    /// Whether its answer said "Paris": a model that reasons first may not within 32 tokens.
    paris: bool,
}

fn start(run: &Run, path: &Path) -> Result<Start, String> {
    let (file, v) = json(path)?;
    let scenario = Scenario::of_start(text(&v, "scenario")).ok_or(format!(
        "{file}: scenario {:?} is none of s1, s2, s3",
        text(&v, "scenario")
    ))?;
    let scratchy = match text(&v, "engine") {
        "scratchy" => true,
        "vllm" => false,
        e => return Err(format!("{file}: engine {e:?}")),
    };
    let model = (run.models.iter())
        .find(|m| text(&v, "checkpoint") == format!("{}@{}", m.checkpoint, m.revision))
        .ok_or(format!(
            "{file}: checkpoint {} is none of the spec's models",
            text(&v, "checkpoint")
        ))?
        .model
        .clone();
    if scratchy {
        let want = run.scratchy.commit.as_deref().unwrap_or_default();
        if let Some(ran) = v["commit"].as_str().filter(|ran| *ran != want) {
            return Err(format!(
                "{file}: scratchy ran {ran}, not the spec's commit {want}"
            ));
        }
        // The image starts serve scratchy's image, tagged for the commit it was built at.
        let image = text(&v, "image");
        let tag = format!(":{}-", run.scratchy.sha8());
        if scenario != Scenario::Install && !image.contains(&tag) {
            return Err(format!(
                "{file}: image {image} is not tagged {tag}…, the spec's commit {want}"
            ));
        }
    }
    let answer = |k: &str| v["answer"][k].as_bool() == Some(true);
    if !answer("http_200") || answer("failed") {
        return Err(format!(
            "{file}: the start did not end in an HTTP 200 answer"
        ));
    }
    let image_cached = v["image_cached"].as_bool() == Some(true);
    let phase = |k: &str| v["phases"][k].as_f64();
    let need = |k: &str| phase(k).ok_or(format!("{file}: no {k} phase"));
    // A cached image has no "Pulling" event: nothing was pulled.
    let pull = match phase("pull") {
        Some(t) => t,
        None if image_cached => 0.0,
        None => {
            return Err(format!(
                "{file}: no pull phase, and the image was not cached"
            ));
        }
    };
    // The download and install scenarios run on the wall clock, whose rest no phase covers.
    let unaccounted = match scenario {
        Scenario::ImageStaged => None,
        _ => Some(num(&file, &v, "unaccounted_s")?),
    };
    Ok(Start {
        model,
        scenario,
        scratchy,
        rep: v["rep"].as_u64().unwrap_or(1),
        total: num(&file, &v, "total_s")?,
        phases: Phases {
            image_cached,
            schedule: need("schedule")?,
            pull,
            install: phase("install"),
            weights: phase("weights"),
            server_init: need("server_init")?,
            first_answer: need("first_answer")?,
            unaccounted,
        },
        paris: answer("paris"),
        file,
    })
}

/// The start cells: per model, scenario and image pull, each engine's records its reps, in rep
/// order, each with its own phases. A pull only one engine had is left off, as a line to print;
/// a scenario one engine never ran is refused.
fn start_cells(
    run: &Run,
    paths: &[PathBuf],
    carried: Option<&str>,
) -> Result<(Vec<Cell>, Vec<String>), String> {
    let mut by: BTreeMap<(String, Scenario, Pull), Vec<Start>> = BTreeMap::new();
    for p in start_records(paths)? {
        let s = start(run, &p)?;
        let pull = Pull::of(s.phases.image_cached);
        by.entry((s.model.clone(), s.scenario, pull))
            .or_default()
            .push(s);
    }
    let ran = |model: &str, scenario: Scenario, ours: bool| {
        (by.iter()).any(|((m, s, _), rs)| {
            m == model && *s == scenario && rs.iter().any(|r| r.scratchy == ours)
        })
    };
    let (mut out, mut left_off) = (Vec::new(), Vec::new());
    for ((model, scenario, pull), records) in &by {
        let (model, scenario, pull) = (model.as_str(), *scenario, *pull);
        if !ran(model, scenario, true) || !ran(model, scenario, false) {
            return Err(format!(
                "{model} {}: start measured on one engine only",
                scenario.label()
            ));
        }
        let mut records: Vec<&Start> = records.iter().collect();
        records.sort_by_key(|s| (s.scratchy, s.rep));
        let side = |ours: bool| records.iter().copied().filter(move |s| s.scratchy == ours);
        if let Some(only) = [(true, "scratchy"), (false, "vLLM")]
            .into_iter()
            .find(|&(ours, _)| side(!ours).next().is_none())
            .map(|(_, who)| who)
        {
            left_off.push(format!(
                "{model} start, {}, {}: only {only} had it, so no cell ({})",
                scenario.label(),
                pull.label(),
                records
                    .iter()
                    .map(|s| s.file.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            continue;
        }
        let reps = Reps {
            vllm: side(false).map(|s| s.total).collect(),
            scratchy: side(true).map(|s| s.total).collect(),
        };
        let phases = SidePhases {
            vllm: side(false).map(|s| s.phases.clone()).collect(),
            scratchy: side(true).map(|s| s.phases.clone()).collect(),
        };
        let no_paris: Vec<&str> = [(false, "vLLM"), (true, "scratchy")]
            .into_iter()
            .filter(|&(ours, _)| side(ours).any(|s| !s.paris))
            .map(|(_, who)| who)
            .collect();
        let files: Vec<&str> = records.iter().map(|s| s.file.as_str()).collect();
        let where_ = At {
            metric: Metric::Start,
            context: None,
            scenario: Some(scenario),
        };
        let mut c = cell_of(
            model,
            where_,
            reps,
            carried.map(|c| format!("{c}: {}", files.join(","))),
        );
        c.pull = Some(pull);
        c.phases = Some(phases);
        if !no_paris.is_empty() {
            c.note = Some(format!(
                "{}: on {}, the start's answer does not reach \"Paris\" within its 32 tokens; the \
                 model reasons first. The start ends at that HTTP 200 answer, as on every server.",
                super::name(run, model),
                no_paris.join(" and ")
            ));
        }
        out.push(c);
    }
    Ok((out, left_off))
}

/// The image cells, from `--images`.
fn image_cells(run: &Run, path: &Path) -> Result<Vec<Cell>, String> {
    let (file, v) = json(path)?;
    let models = v
        .as_object()
        .ok_or(format!("{file}: not an object of models"))?;
    let note = v.get("_source").and_then(serde_json::Value::as_str);
    let mut out = Vec::new();
    for (model, sizes) in models.iter().filter(|(k, _)| !k.starts_with('_')) {
        if !run.models.iter().any(|m| &m.model == model) {
            return Err(format!("{file}: {model} is none of the spec's models"));
        }
        // A size not measured is absent or null; one that is there must be above 0.
        let size = |k: String| match sizes.get(&k) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(x) => match x.as_f64() {
                Some(mb) if mb.is_finite() && mb > 0.0 => Ok(Some(mb)),
                _ => Err(format!("{file}: {model}'s {k} is {x}, not a size above 0")),
            },
        };
        let before = out.len();
        for (scenario, which) in [
            (Scenario::Compressed, "compressed"),
            (Scenario::Unpacked, "unpacked"),
        ] {
            let (Some(vllm), Some(scratchy)) = (
                size(format!("vllm_{which}_mb"))?,
                size(format!("scratchy_{which}_mb"))?,
            ) else {
                continue;
            };
            let where_ = At {
                metric: Metric::Image,
                context: None,
                scenario: Some(scenario),
            };
            let reps = Reps {
                vllm: vec![vllm],
                scratchy: vec![scratchy],
            };
            let mut c = cell_of(model, where_, reps, None);
            c.note = note.map(str::to_string);
            out.push(c);
        }
        if out.len() == before {
            return Err(format!(
                "{file}: {model} has no image size measured on both sides"
            ));
        }
    }
    Ok(out)
}

/// The run `import` describes: the spec's, with the results' cells, coherence and binaries.
/// Also the means of the results each model's folder holds but no cell shows, as lines to print.
pub fn run(import: &Import) -> Result<(Run, Vec<String>), String> {
    let text = if import.spec.to_string_lossy().ends_with(datafile::EXT) {
        datafile::read_json_gz(&import.spec)?
    } else {
        std::fs::read_to_string(&import.spec).map_err(|e| e.to_string())?
    };
    let mut run = parse(&text).map_err(|e| format!("{}: {e}", import.spec.display()))?;
    run.cells.clear();
    let (mut cells, mut not_shown) = (Vec::new(), Vec::new());
    for (model, dir) in &import.dirs {
        let Some(at) = run.models.iter().position(|m| &m.model == model) else {
            return Err(format!("{model}: not one of the spec's models"));
        };
        if let Some((sha, score)) = coherence(dir)? {
            if !run
                .scratchy
                .commit
                .as_deref()
                .is_some_and(|c| c.starts_with(&sha))
            {
                return Err(format!(
                    "{model}: {} ran side B at {sha}, not the spec's commit {}",
                    dir.display(),
                    run.scratchy.sha8()
                ));
            }
            run.models[at].coherence = Some(score);
        }
        let found = folder(&run, model, dir, import.carried.as_deref())?;
        if found.binary.is_some() {
            run.models[at].binary = found.binary;
        }
        cells.extend(found.cells);
        not_shown.extend(found.not_shown);
    }
    let (starts, left_off) = start_cells(&run, &import.start, import.carried.as_deref())?;
    cells.extend(starts);
    not_shown.extend(left_off);
    if let Some(images) = &import.images {
        cells.extend(image_cells(&run, images)?);
    }
    // The spec's model order, then metric, concurrency, prompt, scenario and pull.
    let order = |c: &Cell| {
        let model = run.models.iter().position(|m| m.model == c.model);
        let prompt = (c.context.as_deref()).and_then(|k| run.contexts.get(k));
        (model, c.metric, c.conc, prompt, c.scenario, c.pull)
    };
    cells.sort_by_key(order);
    run.cells = cells;
    let wrong = problems(&run);
    if !wrong.is_empty() {
        return Err(wrong.join("\n"));
    }
    Ok((run, not_shown))
}

/// Imports and writes the run file; its path.
pub fn write(import: &Import) -> Result<PathBuf, String> {
    let (run, not_shown) = run(import)?;
    for line in &not_shown {
        println!("not on the page: {line}");
    }
    let json = serde_json::to_string_pretty(&run).map_err(|e| e.to_string())? + "\n";
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
    let bytes = gz.finish().map_err(|e| e.to_string())?;
    let path = import.out.join(file_name(&run));
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{Kind, coherence, kind, pod};

    #[test]
    fn a_results_file_is_read_by_its_name() {
        let bench = |scratchy, conc| Ok(Some(Kind::Bench { scratchy, conc }));
        assert_eq!(kind("ab-b-r1-128-128.json"), bench(true, 1));
        assert_eq!(kind("vllm-r2-2048-128.json"), bench(false, 1));
        assert_eq!(kind("vllm-2048-128.json"), bench(false, 1));
        assert_eq!(kind("conc-scr-b-r1-c16.json"), bench(true, 16));
        assert_eq!(kind("conc-vllm-batch-r2-c4.json"), bench(false, 4));
        assert_eq!(
            kind("france-scr-b-r2.json"),
            Ok(Some(Kind::France { scratchy: true }))
        );
        assert_eq!(
            kind("france-vllm-r1.json"),
            Ok(Some(Kind::France { scratchy: false }))
        );
        assert_eq!(
            kind("mem-scr-b-r1.json"),
            Ok(Some(Kind::Memory { scratchy: true }))
        );
        assert_eq!(
            kind("mem-vllm-r1.json"),
            Ok(Some(Kind::Memory { scratchy: false }))
        );
        assert_eq!(kind("binary-b.json"), Ok(Some(Kind::Binary)));
        // Side A, the comparison commit, vLLM's batching server's memory, the raw samples and
        // the rest of the folder are not the page's.
        for other in [
            "ab-a-r1-128-128.json",
            "france-scr-a-r1.json",
            "conc-scr-a-r1-c4.json",
            "mem-scr-a-r2.json",
            "mem-vllm-batch-r1.json",
            "mem-vllm-r1.csv",
            "binary-a.json",
            "server-vllm-r1.json",
            "coherence-b.json",
            "ab.md",
        ] {
            assert_eq!(kind(other), Ok(None), "{other}");
        }
        assert!(
            kind("start-s1-vllm-27b.json")
                .unwrap_err()
                .contains("--start")
        );
    }

    #[test]
    fn side_bs_coherence_and_the_pod_come_from_the_folder() {
        let dir = std::env::temp_dir().join(format!(
            "cuda-import-{}/scratchy-cuda-x/results/results",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("ab.md"),
            "## Coherence, A (8dffb185) (D2: …): 5/5 PASS\n\n## Coherence, B (054b1e01) (D2: …): 4/5 PASS\n",
        )
        .unwrap();
        assert_eq!(
            coherence(&dir).unwrap(),
            Some(("054b1e01".to_string(), "4/5".to_string()))
        );
        assert_eq!(pod(&dir), "scratchy-cuda-x");
    }
}
