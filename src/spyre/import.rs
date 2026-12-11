//! `scratchy-site spyre-import`: a sweep's results into its data file.
//!
//! The spec is a sweep file (`.json` or `.json.gz`) holding everything the results do not: the
//! date, the context buckets, both stacks' provenance and harness lines, and the page's text
//! (`since`, `moved`, `levers`, `notes`, `target`). Its `cells` are replaced by what the results
//! say, every cell as its `samples`.
//!
//! The results folder is `scripts/spyre_ab_sweep.sh`'s `<work>/res`: a folder per stem,
//! `<model>-<fp16|fp8>-tp<W>`, a folder per boot under it, `b<k>`, and in each boot the files its
//! legs wrote:
//!
//! - `torch-rung1-len<n>.json`: torch-spyre at rung 1 on its `len-<n>` set, `vllm bench serve`'s
//!   detailed result — each request's TTFT and median ITL;
//! - `scr-rung1-p<n>.json`: scratchy at rung 1, `scripts/bench_spyre_rung1.py`'s output for the
//!   bucket of `n` tokens — each rep's TTFT and median ITL;
//! - `<torch|scr>-conc<c>-conc-<n>-pass<p>.json`: either stack at batch `c` on the shared
//!   `conc-<n>` set, pass `p`, `vllm bench serve`'s detailed result — each request's TTFT and
//!   median ITL, and the pass's output throughput.
//!
//! Every other file (the server, client and bench logs) is not the page's. A boot's values are
//! the values of all its files at one cell, so a cell's samples are a list per boot.
//!
//! Buckets: scratchy's rung-1 `n` is the bucket whose `contexts` value it is. A torch-spyre
//! rung-1 set and a shared batched set are named for their own token counts, so each takes the
//! bucket of its rank: the shortest set the shortest bucket, and so on — there must be exactly
//! as many of each as the spec has buckets.
//!
//! A result file with a failed request is refused, naming it: a cell never leaves a request out.
//! A cell one stack measured and the other did not is left out and printed. The file is written
//! gzipped as `<date>-<sha8>.json.gz` in the output folder, after the page's own checks pass.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

use super::data::{Dtype, Metric, Sweep, stem_name};
use super::{contexts, problems};
use crate::datafile;

/// What `spyre-import` was asked to do.
pub struct Import {
    pub spec: PathBuf,
    pub out: PathBuf,
    pub results: PathBuf,
}

pub const USAGE: &str = "scratchy-site spyre-import <spec.json[.gz]> <out dir> <results dir>";

/// `spyre-import`'s arguments, after the subcommand.
pub fn args(rest: &[String]) -> Result<Import, String> {
    match rest {
        [spec, out, results] => Ok(Import {
            spec: PathBuf::from(spec),
            out: PathBuf::from(out),
            results: PathBuf::from(results),
        }),
        _ => Err(format!("usage: {USAGE}")),
    }
}

/// Which stack a result file measured.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Side {
    Torch,
    Scratchy,
}

/// What a result file is, by its name.
#[derive(Debug, PartialEq, Eq)]
enum Leg {
    /// Rung 1 at a set or bucket of `n` tokens.
    Rung1 { side: Side, n: u32 },
    /// Batch `conc` on the shared set of `n` tokens.
    Batch { side: Side, conc: u32, n: u32 },
}

/// A result file's leg, or `None` for a file that is not the page's (a log).
fn leg(name: &str) -> Result<Option<Leg>, String> {
    let Some(stem) = name.strip_suffix(".json") else {
        return Ok(None);
    };
    let num = |s: &str| {
        s.parse::<u32>()
            .map_err(|_| format!("{name}: `{s}` is not a number"))
    };
    if let Some(n) = stem.strip_prefix("torch-rung1-len") {
        return Ok(Some(Leg::Rung1 {
            side: Side::Torch,
            n: num(n)?,
        }));
    }
    if let Some(n) = stem.strip_prefix("scr-rung1-p") {
        return Ok(Some(Leg::Rung1 {
            side: Side::Scratchy,
            n: num(n)?,
        }));
    }
    let batched = |side, rest: &str| -> Result<Option<Leg>, String> {
        let (conc, rest) = rest
            .split_once("-conc-")
            .ok_or_else(|| format!("{name}: not a result file this importer knows"))?;
        let (n, pass) = rest
            .split_once("-pass")
            .ok_or_else(|| format!("{name}: a batched result names its pass"))?;
        num(pass)?;
        Ok(Some(Leg::Batch {
            side,
            conc: num(conc)?,
            n: num(n)?,
        }))
    };
    if let Some(rest) = stem.strip_prefix("torch-conc") {
        return batched(Side::Torch, rest);
    }
    if let Some(rest) = stem.strip_prefix("scr-conc") {
        return batched(Side::Scratchy, rest);
    }
    Err(format!("{name}: not a result file this importer knows"))
}

/// A stem folder's model, dtype and degree: `<model>-<fp16|fp8>-tp<W>`.
fn stem(name: &str) -> Result<(String, Dtype, u32), String> {
    let bad = || format!("{name}: a stem folder is named <model>-<fp16|fp8>-tp<W>");
    let (rest, tp) = name.rsplit_once("-tp").ok_or_else(bad)?;
    let tp: u32 = tp.parse().map_err(|_| bad())?;
    let (model, dtype) = rest.rsplit_once('-').ok_or_else(bad)?;
    let dtype = match dtype {
        "fp16" => Dtype::Fp16,
        "fp8" => Dtype::Fp8,
        _ => return Err(bad()),
    };
    Ok((model.to_string(), dtype, tp))
}

/// `vllm bench serve`'s detailed result, the fields the page reads.
#[derive(Deserialize)]
struct BenchResult {
    completed: u32,
    failed: u32,
    output_throughput: f64,
    /// Seconds, a request each.
    ttfts: Vec<f64>,
    /// Seconds, each request's gaps between tokens.
    itls: Vec<Vec<f64>>,
    /// Seconds, a request each: from sending it to its last token.
    latencies: Vec<f64>,
}

/// `bench_spyre_rung1.py`'s output, the fields the page reads.
#[derive(Deserialize)]
struct ClientResult {
    reps: Vec<ClientRep>,
}

#[derive(Deserialize)]
struct ClientRep {
    ttft_ms: f64,
    itl_p50_ms: f64,
}

/// One file's values: per request (TTFT and median ITL, ms), and a batched
/// pass's own where the file is one.
struct Values {
    ttft: Vec<f64>,
    itl: Vec<f64>,
    pass: Option<Pass>,
}

/// What a batched pass measures beyond its requests' TTFT and ITL: its
/// throughput (tok/s) and each request's end-to-end latency (ms).
struct Pass {
    tok_s: f64,
    e2el: Vec<f64>,
}

fn median(mut vs: Vec<f64>) -> Option<f64> {
    vs.sort_by(f64::total_cmp);
    let n = vs.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(vs[n / 2]),
        _ => Some((vs[n / 2 - 1] + vs[n / 2]) / 2.0),
    }
}

fn read(path: &Path, leg: &Leg) -> Result<Values, String> {
    let at = path.display();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{at}: {e}"))?;
    if let Leg::Rung1 {
        side: Side::Scratchy,
        ..
    } = leg
    {
        let r: ClientResult = serde_json::from_str(&text).map_err(|e| format!("{at}: {e}"))?;
        if r.reps.is_empty() {
            return Err(format!("{at}: no reps"));
        }
        return Ok(Values {
            ttft: r.reps.iter().map(|r| r.ttft_ms).collect(),
            itl: r.reps.iter().map(|r| r.itl_p50_ms).collect(),
            pass: None,
        });
    }
    let r: BenchResult = serde_json::from_str(&text).map_err(|e| format!("{at}: {e}"))?;
    let n = r.completed as usize;
    if r.failed > 0 || n == 0 {
        return Err(format!(
            "{at}: {} of {} requests failed — a cell never leaves a request out",
            r.failed,
            r.completed + r.failed
        ));
    }
    if r.ttfts.len() != n || r.latencies.len() != n {
        return Err(format!(
            "{at}: {} TTFTs and {} latencies for {n} completed requests — every request \
             states both",
            r.ttfts.len(),
            r.latencies.len()
        ));
    }
    let itl = r
        .itls
        .iter()
        .map(|gaps| median(gaps.clone()).map(|s| s * 1000.0))
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| format!("{at}: a request streamed no gaps between tokens"))?;
    Ok(Values {
        ttft: r.ttfts.iter().map(|s| s * 1000.0).collect(),
        itl,
        pass: matches!(leg, Leg::Batch { .. }).then(|| Pass {
            tok_s: r.output_throughput,
            e2el: r.latencies.iter().map(|s| s * 1000.0).collect(),
        }),
    })
}

/// One result file, read: its stem's model, dtype and degree, its boot, its
/// leg and its values.
struct ReadFile {
    model: String,
    dtype: Dtype,
    tp: u32,
    boot: u32,
    leg: Leg,
    values: Values,
}

/// A cell's place: model, dtype, degree, metric, batch and bucket.
type Key = (String, Dtype, u32, Metric, u32, String);

/// Each stack's values at one cell, by boot.
#[derive(Default)]
struct Boots {
    torch: BTreeMap<u32, Vec<f64>>,
    scratchy: BTreeMap<u32, Vec<f64>>,
}

/// The cells the results hold, with the lines of what they leave out.
fn cells(spec: &Sweep, results: &Path) -> Result<Measured, String> {
    let buckets = contexts(spec);
    // Every file, read once, before the ranked buckets are known.
    let mut files: Vec<ReadFile> = Vec::new();
    for stem_dir in datafile::folders(results).map_err(|e| format!("{}: {e}", results.display()))? {
        let name = stem_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (model, dtype, tp) = stem(&name)?;
        for boot_dir in
            datafile::folders(&stem_dir).map_err(|e| format!("{}: {e}", stem_dir.display()))?
        {
            let boot_name = boot_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let boot: u32 = boot_name
                .strip_prefix('b')
                .and_then(|k| k.parse().ok())
                .ok_or_else(|| format!("{}: a boot folder is named b<k>", boot_dir.display()))?;
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&boot_dir)
                .map_err(|e| format!("{}: {e}", boot_dir.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            entries.sort();
            for f in entries {
                let fname = f
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if let Some(leg) = leg(&fname)? {
                    let values = read(&f, &leg)?;
                    files.push(ReadFile {
                        model: model.clone(),
                        dtype,
                        tp,
                        boot,
                        leg,
                        values,
                    });
                }
            }
        }
    }
    // The ranked buckets: torch-spyre's rung-1 sets, and the shared batched sets.
    let ranked = |of: &dyn Fn(&Leg) -> Option<u32>,
                  what: &str|
     -> Result<BTreeMap<u32, String>, String> {
        let ns: BTreeSet<u32> = files.iter().filter_map(|f| of(&f.leg)).collect();
        if !ns.is_empty() && ns.len() != buckets.len() {
            return Err(format!(
                "{what}: {} sets ({ns:?}) for the spec's {} buckets ({buckets:?}) — each takes the bucket of its rank",
                ns.len(),
                buckets.len()
            ));
        }
        Ok(ns.into_iter().zip(buckets.iter().cloned()).collect())
    };
    let torch_rung1 = ranked(
        &|l| match l {
            Leg::Rung1 {
                side: Side::Torch,
                n,
            } => Some(*n),
            _ => None,
        },
        "torch-spyre's rung-1 sets",
    )?;
    let batched = ranked(
        &|l| match l {
            Leg::Batch { n, .. } => Some(*n),
            _ => None,
        },
        "the shared batched sets",
    )?;
    let by_tokens: BTreeMap<u32, String> =
        spec.contexts.iter().map(|(k, &v)| (v, k.clone())).collect();

    let mut at: BTreeMap<Key, Boots> = BTreeMap::new();
    for ReadFile {
        model,
        dtype,
        tp,
        boot,
        leg,
        values,
    } in files
    {
        let (side, conc, bucket) = match leg {
            Leg::Rung1 {
                side: Side::Scratchy,
                n,
            } => (
                Side::Scratchy,
                1,
                by_tokens.get(&n).cloned().ok_or_else(|| {
                    format!("scr-rung1-p{n}: {n} tokens is no bucket of the spec's contexts")
                })?,
            ),
            Leg::Rung1 {
                side: Side::Torch,
                n,
            } => (Side::Torch, 1, torch_rung1[&n].clone()),
            Leg::Batch { side, conc, n } => (side, conc, batched[&n].clone()),
        };
        let mut push = |metric: Metric, vs: Vec<f64>| {
            let boots = at
                .entry((model.clone(), dtype, tp, metric, conc, bucket.clone()))
                .or_default();
            let side = match side {
                Side::Torch => &mut boots.torch,
                Side::Scratchy => &mut boots.scratchy,
            };
            side.entry(boot).or_default().extend(vs);
        };
        push(Metric::Ttft, values.ttft);
        push(Metric::Itl, values.itl);
        if let Some(Pass { tok_s, e2el }) = values.pass {
            push(Metric::TokS, vec![tok_s]);
            push(Metric::E2el, e2el);
        }
    }

    let mut out = Vec::new();
    let mut alone = Vec::new();
    let mut left = Vec::new();
    for ((model, dtype, tp, metric, conc, bucket), boots) in at {
        let place = format!(
            "{model} {} tp/{tp} {} batch {conc} at {bucket}",
            dtype.label(),
            metric.short()
        );
        match (boots.torch.is_empty(), boots.scratchy.is_empty()) {
            (false, false) => out.push(json!({
                "model": model,
                "dtype": dtype,
                "metric": metric,
                "conc": conc,
                "tp": tp,
                "context": bucket,
                "samples": {
                    "torch": boots.torch.into_values().collect::<Vec<_>>(),
                    "scratchy": boots.scratchy.into_values().collect::<Vec<_>>(),
                },
            })),
            // A stem the spec says torch-spyre could not run: scratchy's
            // cell goes on the page by itself, with that reason.
            (true, _)
                if spec
                    .torch_absent
                    .contains_key(&stem_name(&model, dtype, tp)) =>
            {
                alone.push(json!({
                    "model": model,
                    "dtype": dtype,
                    "metric": metric,
                    "conc": conc,
                    "tp": tp,
                    "context": bucket,
                    "scratchy": boots.scratchy.into_values().collect::<Vec<_>>(),
                }));
            }
            (true, _) => left.push(format!(
                "{place}: only scratchy measured it, and torch_absent gives no reason for {}",
                stem_name(&model, dtype, tp)
            )),
            (_, true) => left.push(format!("{place}: only torch-spyre measured it")),
        }
    }
    Ok(Measured { out, alone, left })
}

/// The cells the results hold: those both stacks measured, those only
/// scratchy did at a stem the spec gives torch-spyre's reason for, and
/// the lines of what they leave out.
struct Measured {
    out: Vec<Value>,
    alone: Vec<Value>,
    left: Vec<String>,
}

/// The sweep the spec and the results make, checked as the page checks it.
fn sweep(import: &Import) -> Result<(Value, Vec<String>), String> {
    let text = if import.spec.extension().is_some_and(|e| e == "gz") {
        datafile::read_json_gz(&import.spec)?
    } else {
        std::fs::read_to_string(&import.spec)
            .map_err(|e| format!("{}: {e}", import.spec.display()))?
    };
    let mut doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", import.spec.display()))?;
    let spec: Sweep = serde_json::from_value({
        let mut bare = doc.clone();
        bare["cells"] = json!([]);
        bare["solo"] = json!([]);
        // The spec's target names a cell only the results hold.
        if let Some(o) = bare.as_object_mut() {
            o.remove("target");
        }
        bare
    })
    .map_err(|e| format!("{}: {e}", import.spec.display()))?;
    let Measured { out, alone, left } = cells(&spec, &import.results)?;
    doc["cells"] = Value::Array(out);
    doc["solo"] = Value::Array(alone);
    let checked: Sweep =
        serde_json::from_value(doc.clone()).map_err(|e| format!("the imported sweep: {e}"))?;
    let wrong = problems(&checked);
    if !wrong.is_empty() {
        return Err(format!("the imported sweep:\n{}", wrong.join("\n")));
    }
    Ok((doc, left))
}

pub fn write(import: &Import) -> Result<PathBuf, String> {
    let (doc, left) = sweep(import)?;
    for line in &left {
        println!("not on the page: {line}");
    }
    let checked: Sweep = serde_json::from_value(doc.clone()).map_err(|e| e.to_string())?;
    let name = datafile::named(&format!(
        "{}-{}",
        checked.date,
        checked.triton_scratchy.sha8()
    ));
    let json = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
    let bytes = gz.finish().map_err(|e| e.to_string())?;
    let path = import.out.join(name);
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{Import, Leg, Side, leg, stem, write};
    use crate::spyre::data::{Dtype, Metric};

    #[test]
    fn a_result_file_is_read_by_its_name() {
        assert_eq!(
            leg("torch-rung1-len1083.json"),
            Ok(Some(Leg::Rung1 {
                side: Side::Torch,
                n: 1083
            }))
        );
        assert_eq!(
            leg("scr-rung1-p10091.json"),
            Ok(Some(Leg::Rung1 {
                side: Side::Scratchy,
                n: 10091
            }))
        );
        assert_eq!(
            leg("scr-conc8-conc-1024-pass2.json"),
            Ok(Some(Leg::Batch {
                side: Side::Scratchy,
                conc: 8,
                n: 1024
            }))
        );
        assert_eq!(
            leg("torch-conc4-conc-10300-pass1.json"),
            Ok(Some(Leg::Batch {
                side: Side::Torch,
                conc: 4,
                n: 10300
            }))
        );
        for log in [
            "torch-rung1.server.log",
            "scr-rung1-p128.client.log",
            "torch-conc4-conc-123-pass1.bench.log",
        ] {
            assert_eq!(leg(log), Ok(None), "{log}");
        }
        assert!(leg("torch-rung2-len9.json").is_err());
        assert!(leg("scr-conc8-conc-1024.json").is_err());
    }

    #[test]
    fn a_stem_folder_names_its_model_dtype_and_degree() {
        assert_eq!(
            stem("gemma-4-12b-fp8-tp4"),
            Ok(("gemma-4-12b".to_string(), Dtype::Fp8, 4))
        );
        assert_eq!(
            stem("granite-3.1-8b-fp16-tp1"),
            Ok(("granite-3.1-8b".to_string(), Dtype::Fp16, 1))
        );
        assert!(stem("granite-3.1-8b-bf16-tp1").is_err());
        assert!(stem("granite-3.1-8b-fp16").is_err());
    }

    /// A detailed `vllm bench serve` result of `n` requests.
    fn bench(n: usize, ttft_s: f64, gap_s: f64, failed: u32) -> String {
        let ttfts = vec![ttft_s; n];
        let itls = vec![vec![gap_s; 4]; n];
        let latencies = vec![ttft_s + 4.0 * gap_s; n];
        serde_json::json!({
            "completed": n, "failed": failed, "output_throughput": 100.0,
            "ttfts": ttfts, "itls": itls, "latencies": latencies, "errors": vec![""; n]
        })
        .to_string()
    }

    /// A fresh folder named for `tag`, holding `res/`: a results folder of one
    /// stem over two boots.
    fn results(tag: &str, failed: u32) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("spyre-import-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for k in [1, 2] {
            let b = root
                .join("res")
                .join("granite-3.1-8b-fp16-tp2")
                .join(format!("b{k}"));
            std::fs::create_dir_all(&b).unwrap();
            std::fs::write(
                b.join("torch-rung1-len1083.json"),
                bench(10, 0.2, 0.06, failed),
            )
            .unwrap();
            std::fs::write(
                b.join("scr-rung1-p1061.json"),
                r#"{"ttft_ms": 100.0, "itl_ms": 30.0, "reps": [{"ttft_ms": 100.0, "itl_p50_ms": 30.0}, {"ttft_ms": 110.0, "itl_p50_ms": 31.0}]}"#,
            )
            .unwrap();
            std::fs::write(
                b.join("torch-conc4-conc-1024-pass1.json"),
                bench(4, 0.2, 0.06, 0),
            )
            .unwrap();
            std::fs::write(
                b.join("scr-conc4-conc-1024-pass1.json"),
                bench(4, 0.1, 0.03, 0),
            )
            .unwrap();
            std::fs::write(b.join("torch-rung1.server.log"), "log").unwrap();
        }
        root
    }

    fn spec(dir: &std::path::Path) -> std::path::PathBuf {
        let p = dir.join("spec.json");
        std::fs::write(
            &p,
            r#"{ "schema": 1, "date": "2026-12-09", "contexts": { "~1k": 1061 },
                 "torch_spyre": { "measured": "2026-12-08", "harness": "h" },
                 "triton_scratchy": { "measured": "2026-12-08", "commit": "4672650a9953fba28bc5d8d205897c0b7cc72d72", "harness": "h" },
                 "cells": [] }"#,
        )
        .unwrap();
        p
    }

    #[test]
    fn the_results_become_sampled_cells_the_page_accepts() {
        let root = results("ok", 0);
        let out = root.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let path = write(&Import {
            spec: spec(&root),
            out: out.clone(),
            results: root.join("res"),
        })
        .unwrap();
        assert_eq!(path.file_name().unwrap(), "2026-12-09-4672650a.json.gz");
        let text = crate::datafile::read_json_gz(&path).unwrap();
        let sweep: crate::spyre::data::Sweep = serde_json::from_str(&text).unwrap();
        assert_eq!(
            sweep.cells.len(),
            6,
            "rung 1's TTFT and ITL, the batch-4 pass's TTFT, ITL, tok/s and E2EL"
        );
        for c in sweep.cells.iter().filter(|c| c.conc == 1) {
            assert_eq!((c.tp, c.context.as_deref()), (2, Some("~1k")));
            assert!(c.interval.is_some(), "two boots a side give an interval");
        }
        let at = |metric: Metric, conc: u32| {
            sweep
                .cells
                .iter()
                .find(|c| c.metric == metric && c.conc == conc)
                .unwrap()
        };
        let itl = at(Metric::Itl, 1);
        assert!((itl.torch - 60.0).abs() < 1e-9 && (itl.scratchy - 30.5).abs() < 1e-9);
        // Each request's TTFT plus its four gaps, in ms.
        let e2el = at(Metric::E2el, 4);
        assert!((e2el.torch - 440.0).abs() < 1e-9 && (e2el.scratchy - 220.0).abs() < 1e-9);
        assert!(
            e2el.interval.is_some(),
            "four requests a boot give an interval"
        );
    }

    /// The `ok` results plus a stem only scratchy ran (fp8 tp/8), under a
    /// spec whose `torch_absent` is `absent`.
    fn import_alone(tag: &str, absent: &str) -> Result<crate::spyre::data::Sweep, String> {
        let root = results(tag, 0);
        let b = root.join("res").join("granite-3.1-8b-fp8-tp8").join("b1");
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(
            b.join("scr-rung1-p1061.json"),
            r#"{"ttft_ms": 20.0, "itl_ms": 11.0, "reps": [{"ttft_ms": 20.0, "itl_p50_ms": 11.0}, {"ttft_ms": 22.0, "itl_p50_ms": 12.0}]}"#,
        )
        .unwrap();
        let p = root.join("spec.json");
        std::fs::write(
            &p,
            format!(
                r#"{{ "schema": 1, "date": "2026-12-09", "contexts": {{ "~1k": 1061 }},
                     "torch_spyre": {{ "measured": "2026-12-08", "harness": "h" }},
                     "triton_scratchy": {{ "measured": "2026-12-08", "commit": "4672650a9953fba28bc5d8d205897c0b7cc72d72", "harness": "h" }},
                     "torch_absent": {absent}, "cells": [] }}"#
            ),
        )
        .unwrap();
        let out = root.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let path = write(&Import {
            spec: p,
            out,
            results: root.join("res"),
        })?;
        let text = crate::datafile::read_json_gz(&path).unwrap();
        Ok(serde_json::from_str(&text).unwrap())
    }

    #[test]
    fn a_stem_torch_could_not_run_goes_on_the_page_as_scratchy_only_cells() {
        let sweep = import_alone(
            "alone",
            r#"{ "granite-3.1-8b-fp8-tp8": "torch-spyre does not boot it" }"#,
        )
        .unwrap();
        assert_eq!(sweep.cells.len(), 6, "the compared stem is untouched");
        assert_eq!(sweep.solo.len(), 2, "rung 1's TTFT and ITL, scratchy only");
        let ttft = sweep
            .solo
            .iter()
            .find(|s| s.metric == Metric::Ttft)
            .unwrap();
        assert_eq!((ttft.tp, ttft.context.as_str()), (8, "~1k"));
        assert!(
            (ttft.scratchy - 21.0).abs() < 1e-9,
            "the median of its reps"
        );
        // With no reason for the stem, its cells stay off the page, as before.
        let unreasoned = import_alone("unreasoned", "{}").unwrap();
        assert!(unreasoned.solo.is_empty());
    }

    #[test]
    fn a_reason_with_no_scratchy_only_cell_refuses_the_import() {
        let err = import_alone(
            "dangling",
            r#"{ "granite-3.1-8b-fp8-tp8": "r", "granite-3.1-8b-fp16-tp4": "r" }"#,
        )
        .err()
        .unwrap();
        assert!(
            err.contains("torch_absent granite-3.1-8b-fp16-tp4"),
            "{err}"
        );
    }

    #[test]
    fn a_failed_request_refuses_the_import_by_its_file() {
        let root = results("failed", 1);
        let err = write(&Import {
            spec: spec(&root),
            out: root.clone(),
            results: root.join("res"),
        })
        .err()
        .unwrap();
        assert!(
            err.contains("torch-rung1-len1083.json") && err.contains("failed"),
            "{err}"
        );
    }
}
