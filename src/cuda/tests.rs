use std::path::{Path, PathBuf};

use super::data::{Cell, Metric, Run};
use super::{file_name, import, parse, problems};
use crate::datafile;

/// The fixture: #978's carried H100 numbers, imported from its f-run results folders.
const FIXTURE: &str = "2026-11-30-054b1e01";

/// scratchy's value, then vLLM's.
type Pair = (f64, f64);

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cuda")
        .join(datafile::named(FIXTURE))
}

fn fixture() -> Run {
    parse(&datafile::read_json_gz(&fixture_path()).expect("the fixture reads")).expect("parses")
}

fn at<'a>(run: &'a Run, model: &str, metric: Metric, context: &str) -> &'a Cell {
    (run.cells.iter())
        .find(|c| c.model == model && c.metric == metric && c.context.as_deref() == Some(context))
        .unwrap_or_else(|| panic!("{model} {metric:?} at {context}"))
}

#[test]
fn the_fixture_is_named_for_its_run_and_has_no_problems() {
    let run = fixture();
    assert_eq!(file_name(&run), datafile::named(FIXTURE));
    assert!(problems(&run).is_empty(), "{:?}", problems(&run));
    assert!(
        run.cells.iter().all(|c| c.carried.is_some()),
        "every carried cell names its source"
    );
}

/// The fixture's latency cells are #978's table (its results comment, 2026-11-30): TTFT to a
/// tenth of a ms, TPOT to a hundredth, tok/s at 128 tokens to a tenth; scratchy first.
#[test]
fn the_fixture_matches_978s_reported_numbers() {
    let run = fixture();
    let rows: [(&str, [Pair; 2], [Pair; 2], Pair); 3] = [
        (
            "qwen3.8-27b-text-only",
            [(44.7, 72.9), (149.7, 176.5)],
            [(12.94, 12.93), (13.06, 13.00)],
            (75.7, 74.6),
        ),
        (
            "qwen3.6-35b-a3b",
            [(42.2, 113.9), (71.4, 122.4)],
            [(5.19, 5.50), (5.34, 5.51)],
            (182.3, 157.3),
        ),
        (
            "gemma-4-26b-a4b-it",
            [(41.7, 48.8), (69.4, 55.5)],
            [(5.16, 5.20), (5.38, 5.82)],
            (183.4, 180.2),
        ),
    ];
    let round = |v: f64, places: i32| (v * 10f64.powi(places)).round() / 10f64.powi(places);
    for (model, ttft, tpot, tok) in rows {
        for (k, (t, p)) in ["128", "2048"].iter().zip(ttft.iter().zip(tpot.iter())) {
            let c = at(&run, model, Metric::Ttft, k);
            assert_eq!(
                (round(c.scratchy, 1), round(c.vllm, 1)),
                *t,
                "{model} TTFT {k}"
            );
            let c = at(&run, model, Metric::Tpot, k);
            assert_eq!(
                (round(c.scratchy, 2), round(c.vllm, 2)),
                *p,
                "{model} TPOT {k}"
            );
        }
        let c = at(&run, model, Metric::TokS, "128");
        assert_eq!(
            (round(c.scratchy, 1), round(c.vllm, 1)),
            tok,
            "{model} tok/s"
        );
    }
}

/// The importer, on results folders laid out as e2e.sh leaves them (each `bench serve` result
/// with the fixture's own runs), writes the fixture's cells back.
#[test]
fn the_importer_writes_a_results_folders_cells() {
    let run = fixture();
    let root = std::env::temp_dir().join(format!("cuda-import-{}-round-trip", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut dirs = Vec::new();
    for m in &run.models {
        let dir = root
            .join(format!("pod-{}", m.model))
            .join("results/results");
        std::fs::create_dir_all(&dir).unwrap();
        for (k, prompt) in [("128", 128.0), ("2048", 2048.0)] {
            let get = |metric| at(&run, &m.model, metric, k);
            let result = |side: fn(&Cell) -> &Vec<f64>, i: usize| {
                serde_json::json!({
                    "completed": 10, "failed": 0, "total_input_tokens": prompt * 10.0,
                    "mean_ttft_ms": side(get(Metric::Ttft))[i],
                    "mean_tpot_ms": side(get(Metric::Tpot))[i],
                    "output_throughput": side(get(Metric::TokS))[i],
                })
                .to_string()
            };
            for i in 0..2 {
                std::fs::write(
                    dir.join(format!("ab-b-r{}-{k}-128.json", i + 1)),
                    result(|c| &c.reps.scratchy, i),
                )
                .unwrap();
                // Side A is the comparison commit's: never the page's.
                std::fs::write(
                    dir.join(format!("ab-a-r{}-{k}-128.json", i + 1)),
                    result(|c| &c.reps.vllm, 0),
                )
                .unwrap();
            }
            std::fs::write(
                dir.join(format!("vllm-{k}-128.json")),
                result(|c| &c.reps.vllm, 0),
            )
            .unwrap();
        }
        let score = m.coherence.as_deref().unwrap();
        std::fs::write(
            dir.join("ab.md"),
            format!("## Coherence, B (054b1e01) (D2: …): {score} PASS\n"),
        )
        .unwrap();
        dirs.push((m.model.clone(), dir));
    }
    let imported = import::run(&import::Import {
        spec: fixture_path(),
        out: root.clone(),
        carried: None,
        dirs,
        start: Vec::new(),
        images: None,
    })
    .expect("imports")
    .0;
    assert_eq!(imported.cells.len(), run.cells.len());
    for (a, b) in imported.cells.iter().zip(&run.cells) {
        assert_eq!(
            (
                &a.model,
                a.metric,
                &a.context,
                &a.reps.scratchy,
                &a.reps.vllm
            ),
            (
                &b.model,
                b.metric,
                &b.context,
                &b.reps.scratchy,
                &b.reps.vllm
            )
        );
        // Each headline is its runs' mean; serde_json reads a float back within one ulp.
        for (x, y) in [(a.scratchy, b.scratchy), (a.vllm, b.vllm)] {
            assert!((x - y).abs() <= 1e-12 * y.abs(), "{x} against {y}");
        }
        assert_eq!(a.carried, None, "no --carried, no source");
    }
    let coherence: Vec<_> = imported
        .models
        .iter()
        .map(|m| m.coherence.clone())
        .collect();
    assert_eq!(
        coherence,
        run.models
            .iter()
            .map(|m| m.coherence.clone())
            .collect::<Vec<_>>()
    );
}

/// A run whose `cells` are these, the fixture's provenance and models around them.
fn run_of(cells: &str) -> Result<Run, String> {
    let mut v: serde_json::Value =
        serde_json::from_str(&datafile::read_json_gz(&fixture_path()).unwrap()).unwrap();
    v["cells"] = serde_json::from_str(&format!("[{cells}]")).map_err(|e| e.to_string())?;
    parse(&v.to_string())
}

const CELL: &str = r#"{ "model": "qwen3.6-35b-a3b", "metric": "ttft_ms", "context": "128",
                        "vllm": 100.0, "scratchy": 40.0, "reps": { "vllm": [100.0], "scratchy": [39.0, 41.0] } }"#;

#[test]
fn a_misspelt_key_fails_rather_than_dropping_out() {
    let err = run_of(&CELL.replace("\"reps\"", "\"runs\""))
        .err()
        .expect("refused");
    assert!(err.contains("unknown field `runs`"), "{err}");
}

/// A context is a prompt length: one of 0 tokens is refused.
#[test]
fn a_context_of_no_tokens_is_refused() {
    let mut run = run_of(CELL).unwrap();
    run.contexts.insert("france".to_string(), 0);
    let p = problems(&run);
    assert!(
        p.iter().any(|e| e.contains("context france is 0 tokens")),
        "{p:?}"
    );
}

/// Every cell is one request at a time: a cell naming a concurrency is refused outright.
#[test]
fn a_cell_at_another_concurrency_is_refused() {
    let err = run_of(&CELL.replace(r#""context": "128","#, r#""context": "128", "conc": 16,"#))
        .err()
        .expect("refused");
    assert!(err.contains("unknown field `conc`"), "{err}");
}

#[test]
fn problems_name_each_broken_rule() {
    let start = r#"{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged",
        "vllm": 200.0, "scratchy": 30.0, "reps": { "vllm": [200.0], "scratchy": [30.0] },
        "phases": { "vllm": [{ "image_cached": false, "schedule": 1, "pull": 9, "server_init": 180, "first_answer": 10 }],
                    "scratchy": [{ "image_cached": false, "schedule": 1, "pull": 2, "server_init": 20, "first_answer": 7 }] } }"#;
    let clean = run_of(&format!("{CELL}, {start}")).expect("parses");
    assert!(problems(&clean).is_empty(), "{:?}", problems(&clean));
    let broken = [
        (
            CELL.replace("40.0", "41.0"),
            "scratchy headline 41 is not the mean of its runs",
        ),
        (
            CELL.replace(r#""vllm": 100.0,"#, r#""vllm": 0.0,"#)
                .replace("[100.0]", "[0.0]"),
            "both values must be measured",
        ),
        (format!("{CELL}, {CELL}"), "is in the run twice"),
        (
            CELL.replace("\"128\"", "\"512\""),
            "context 512 is not one of the run's",
        ),
        (
            CELL.replace("qwen3.6-35b-a3b", "glm-5.3"),
            "model glm-5.3 is not one of the run's",
        ),
        (
            CELL.replace(
                r#""context": "128","#,
                r#""context": "128", "carried": " ","#,
            ),
            "carried must name where",
        ),
        (
            start
                .replace(r#""scratchy": 30.0"#, r#""scratchy": 40.0"#)
                .replace("[30.0]", "[40.0]"),
            "is not its clock's phases",
        ),
        (
            start.replace("image-staged", "kv-matched"),
            "scenario KV cache matched is not a start scenario",
        ),
        (
            start.replace(r#""scenario": "image-staged","#, r#""context": "128","#),
            "a start cell has a scenario, not a context",
        ),
    ];
    for (cells, want) in broken {
        let p = problems(&run_of(&cells).expect("parses"));
        assert!(p.iter().any(|e| e.contains(want)), "want {want:?} in {p:?}");
    }
}

#[test]
fn the_page_says_who_batches_and_where_vllm_leads() {
    let root = std::env::temp_dir().join(format!("cuda-site-{}-page", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join(super::DATA)).unwrap();
    std::fs::create_dir_all(root.join("_site")).unwrap();
    std::fs::copy(
        fixture_path(),
        root.join(super::DATA).join(datafile::named(FIXTURE)),
    )
    .unwrap();
    let site = crate::Site {
        repo: root.clone(),
        out: root.join("_site"),
        root,
    };
    let assets = crate::chrome::Published {
        styles: "styles.css".to_string(),
        favicon: "favicon.png".to_string(),
    };
    let said = super::build(&site, &assets).expect("builds");
    assert!(said.starts_with("cuda page: 1 runs"), "{said}");
    let html = std::fs::read_to_string(site.out.join("cuda.html")).unwrap();
    assert!(html.contains("scratchy serves one request at a time; vLLM batches"));
    // Gemma's 2,048-token TTFT, where vLLM leads, is named in the text, not only coloured.
    assert!(
        html.contains("Gemma 4 26B-A4B TTFT at 2,048 in, 55.5 ms against scratchy&#39;s 69.4 ms"),
        "the cell where vLLM leads is named"
    );
    assert!(html.contains("Not in this run yet: start time, image size, peak GPU memory."));
    assert!(
        site.out
            .join(super::DATA)
            .join(datafile::named(FIXTURE))
            .is_file()
    );
}

/// A run with start, image and memory cells draws their sections, the start phases included.
#[test]
fn start_image_and_memory_cells_draw_their_sections() {
    let mut v: serde_json::Value =
        serde_json::from_str(&datafile::read_json_gz(&fixture_path()).unwrap()).unwrap();
    let extra: serde_json::Value = serde_json::from_str(
        r#"[
        { "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged",
          "vllm": 200.0, "scratchy": 30.0, "reps": { "vllm": [200.0], "scratchy": [30.0] },
          "phases": { "vllm": [{ "image_cached": false, "schedule": 1, "pull": 9, "server_init": 180, "first_answer": 10 }],
                      "scratchy": [{ "image_cached": false, "schedule": 1, "pull": 2, "server_init": 20, "first_answer": 7 }] } },
        { "model": "qwen3.6-35b-a3b", "metric": "image_mb", "scenario": "compressed",
          "vllm": 9035.2, "scratchy": 160.0, "reps": { "vllm": [9035.2], "scratchy": [160.0] } },
        { "model": "qwen3.6-35b-a3b", "metric": "peak_gpu_mib", "scenario": "kv-matched",
          "vllm": 41000.0, "scratchy": 39317.0, "reps": { "vllm": [41000.0], "scratchy": [39317.0] } }
    ]"#,
    )
    .unwrap();
    v["cells"]
        .as_array_mut()
        .unwrap()
        .extend(extra.as_array().unwrap().iter().cloned());
    let root = std::env::temp_dir().join(format!("cuda-site-{}-sections", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join(super::DATA)).unwrap();
    std::fs::create_dir_all(root.join("_site")).unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    std::io::Write::write_all(&mut gz, v.to_string().as_bytes()).unwrap();
    std::fs::write(
        root.join(super::DATA).join(datafile::named(FIXTURE)),
        gz.finish().unwrap(),
    )
    .unwrap();
    let site = crate::Site {
        repo: root.clone(),
        out: root.join("_site"),
        root,
    };
    let assets = crate::chrome::Published {
        styles: "styles.css".to_string(),
        favicon: "favicon.png".to_string(),
    };
    super::build(&site, &assets).expect("builds");
    let html = std::fs::read_to_string(site.out.join("cuda.html")).unwrap();
    for want in [
        "id=\"start\"",
        "server init 180.0",
        "id=\"image\"",
        "9,035 MB",
        "id=\"memory\"",
        "KV cache matched",
        // Every start run is drawn and listed apart, with its image.
        "image, weights staged, run 1 (cold pulls)",
        "vLLM 200.0 s cold pull · scratchy 30.0 s cold pull",
    ] {
        assert!(html.contains(want), "{want}");
    }
    assert!(!html.contains("Not in this run yet"));
}

/// A results folder as backends/cuda/scripts/e2e.sh writes it since 2026-12, with start.sh's
/// records beside it and an images file: every cell the page has a section for comes out, and
/// what is not the page's (side A, vLLM's batching server's memory) stays out.
#[test]
fn the_importer_reads_every_file_the_scripts_write() {
    let root = std::env::temp_dir().join(format!("cuda-import-{}-scripts", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("scratchy-cuda-bench-35b/results/results");
    let starts = root.join("starts");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&starts).unwrap();
    let put = |d: &Path, name: &str, v: serde_json::Value| {
        std::fs::write(d.join(name), v.to_string()).unwrap()
    };
    let bench = |prompt: f64, ttft: f64, tok_s: f64| {
        serde_json::json!({ "completed": 10, "failed": 0, "total_input_tokens": prompt * 10.0,
                            "mean_ttft_ms": ttft, "mean_tpot_ms": 5.0, "output_throughput": tok_s })
    };
    for r in [1, 2] {
        for (k, prompt) in [("128", 128.0), ("2048", 2048.0)] {
            put(
                &dir,
                &format!("ab-b-r{r}-{k}-128.json"),
                bench(prompt, 40.0 + f64::from(r), 180.0),
            );
            put(
                &dir,
                &format!("ab-a-r{r}-{k}-128.json"),
                bench(prompt, 1.0, 1.0),
            );
            put(
                &dir,
                &format!("vllm-r{r}-{k}-128.json"),
                bench(prompt, 100.0, 150.0),
            );
        }
        for (tag, ttft) in [("scr-b", 30.0), ("scr-a", 1.0), ("vllm", 60.0)] {
            let req = serde_json::json!({ "ttft_ms": ttft, "e2e_ms": 99.0, "http": "200",
                                          "content": "Paris.", "reasoning": "", "chunks": 3, "paris": true });
            put(
                &dir,
                &format!("france-{tag}-r{r}.json"),
                serde_json::json!({ "requests": [req], "mean_ttft_ms": ttft, "all_paris": true }),
            );
        }
        for c in [4, 16] {
            put(
                &dir,
                &format!("conc-scr-b-r{r}-c{c}.json"),
                bench(128.0, 40.0, 180.0),
            );
            put(
                &dir,
                &format!("conc-vllm-batch-r{r}-c{c}.json"),
                bench(128.0, 90.0, 150.0 * f64::from(c)),
            );
        }
        for (tag, peak) in [
            ("scr-b", 39317.0),
            ("vllm", 74000.0),
            ("vllm-batch", 75000.0),
        ] {
            put(
                &dir,
                &format!("mem-{tag}-r{r}.json"),
                serde_json::json!({ "tag": tag, "interval_ms": 200, "samples": 900, "peak_mib": peak }),
            );
        }
    }
    put(
        &dir,
        "binary-b.json",
        serde_json::json!({ "side": "b", "commit": "054b1e0154309d6f28affd50f444b7db878c6cf1",
        "model": "qwen3.6-35b-a3b", "sha256": "ab".repeat(32), "size_bytes": 151_000_000 }),
    );
    std::fs::write(
        dir.join("ab.md"),
        "## Coherence, B (054b1e01) (D2: …): 5/5 PASS\n",
    )
    .unwrap();
    let checkpoint =
        "RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic@6496d54f9127add4e6a62b7c5e3c5579ddb04ac7";
    for (scenario, engine, total, phases, unaccounted) in [
        ("s1", "scratchy", 31.0, [1.0, 2.0, 22.0, 6.0, 50.0], None),
        ("s1", "vllm", 230.0, [1.0, 40.0, 180.0, 9.0, 50.0], None),
        (
            "s2",
            "scratchy",
            90.0,
            [1.0, 2.0, 22.0, 6.0, 50.0],
            Some(9.0),
        ),
        (
            "s2",
            "vllm",
            290.0,
            [1.0, 40.0, 180.0, 9.0, 50.0],
            Some(10.0),
        ),
    ] {
        let [schedule, pull, server_init, first_answer, weights] = phases;
        put(
            &starts.join(""),
            &format!("start-{scenario}-{engine}-35b.json"),
            serde_json::json!({
            "scenario": scenario, "engine": engine, "model": "35b", "rep": 1, "checkpoint": checkpoint,
            "image_cached": false, "answer": { "http_200": true, "paris": true, "failed": false },
            "phases": { "schedule": schedule, "pull": pull, "install": null, "weights": weights,
                        "server_init": server_init, "first_answer": first_answer },
            "total_s": total, "wall_s": total + 60.0, "unaccounted_s": unaccounted }),
        );
    }
    let images = root.join("images.json");
    put(
        &root,
        "images.json",
        serde_json::json!({ "qwen3.6-35b-a3b": {
        "scratchy_compressed_mb": 290.0, "scratchy_unpacked_mb": 420.0,
        "vllm_compressed_mb": 9035.2, "vllm_unpacked_mb": 21000.0 } }),
    );
    let (imported, not_shown) = import::run(&import::Import {
        spec: fixture_path(),
        out: root.clone(),
        carried: None,
        dirs: vec![("qwen3.6-35b-a3b".to_string(), dir.clone())],
        start: vec![starts.clone()],
        images: Some(images),
    })
    .expect("imports");
    let find = |metric: Metric, context: Option<&str>, scenario: Option<&str>| {
        (imported.cells.iter())
            .find(|c| {
                c.metric == metric
                    && c.context.as_deref() == context
                    && c.scenario.map(|s| serde_json::to_value(s).unwrap())
                        == scenario.map(|s| serde_json::json!(s))
            })
            .unwrap_or_else(|| panic!("{metric:?} {context:?} {scenario:?}"))
    };
    let ttft = find(Metric::Ttft, Some("128"), None);
    assert_eq!(
        (ttft.reps.scratchy.clone(), ttft.reps.vllm.clone()),
        (vec![41.0, 42.0], vec![100.0, 100.0])
    );
    // The France and concurrency results are read, but give no cell: their means are printed.
    assert_eq!(
        imported
            .cells
            .iter()
            .filter(|c| c.metric == Metric::Ttft)
            .count(),
        2,
        "TTFT at 128 and 2,048 only"
    );
    assert!(
        not_shown.iter().any(|l| l
            == "qwen3.6-35b-a3b France prompt (the start time's first answer only): vLLM 60.0 ms, \
                scratchy 30.0 ms TTFT (mean_ttft_ms of france-scr-b-r1.json, france-scr-b-r2.json, \
                france-vllm-r1.json, france-vllm-r2.json)"),
        "{not_shown:?}"
    );
    assert_eq!(
        imported
            .cells
            .iter()
            .filter(|c| c.metric == Metric::TokS)
            .count(),
        2
    );
    assert!(
        not_shown
            .iter()
            .any(|l| l.starts_with("qwen3.6-35b-a3b at concurrency 16, 128 in (one request at a time until #1298): vLLM 2400.0 tok/s")),
        "{not_shown:?}"
    );
    let mem = find(Metric::PeakGpu, None, Some("default"));
    assert_eq!(
        (mem.scratchy, mem.vllm),
        (39317.0, 74000.0),
        "vLLM's batching server is left out"
    );
    let s2 = find(Metric::Start, None, Some("image-download"));
    assert_eq!((s2.scratchy, s2.vllm), (90.0, 290.0));
    assert_eq!(
        s2.phases.as_ref().unwrap().scratchy[0].unaccounted,
        Some(9.0)
    );
    assert!(
        find(Metric::Start, None, Some("image-staged"))
            .phases
            .is_some()
    );
    assert_eq!(find(Metric::Image, None, Some("unpacked")).vllm, 21000.0);
    let model = imported
        .models
        .iter()
        .find(|m| m.model == "qwen3.6-35b-a3b")
        .unwrap();
    assert_eq!(
        model.binary.as_ref().map(|b| b.size_bytes),
        Some(151_000_000)
    );
    assert_eq!(model.coherence.as_deref(), Some("5/5"));

    // A France run whose answer lacks Paris (a model that reasons first) still reads, and its
    // line names the server; a request with no first token is refused.
    put(
        &dir,
        "france-vllm-r2.json",
        serde_json::json!({ "requests": [{ "http": "200", "ttft_ms": 60.0, "paris": false }],
                            "mean_ttft_ms": 60.0, "all_paris": false }),
    );
    let again = |dir: &Path| {
        import::run(&import::Import {
            spec: fixture_path(),
            out: root.clone(),
            carried: None,
            dirs: vec![("qwen3.6-35b-a3b".to_string(), dir.to_path_buf())],
            start: Vec::new(),
            images: None,
        })
    };
    let (_, lines) = again(&dir).expect("imports");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("qwen3.6-35b-a3b France prompt")
                && l.ends_with("; no \"Paris\" within 32 tokens on vLLM")),
        "{lines:?}"
    );
    put(
        &dir,
        "france-vllm-r2.json",
        serde_json::json!({ "requests": [{ "http": "500", "ttft_ms": null }], "mean_ttft_ms": null, "all_paris": false }),
    );
    let err = again(&dir).err().expect("refused");
    assert!(
        err.contains("france-vllm-r2.json: not every request answered HTTP 200 with a first token"),
        "{err}"
    );
}

/// A download start's headline is its wall clock: the clock's phases plus what no phase covers.
#[test]
fn a_start_cell_follows_its_scenarios_clock() {
    let s2 = |scratchy_total: f64| {
        format!(
            r#"{{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-download",
            "vllm": 300.0, "scratchy": {scratchy_total}, "reps": {{ "vllm": [300.0], "scratchy": [{scratchy_total}] }},
            "phases": {{ "vllm": [{{ "image_cached": true, "schedule": 1, "pull": 0, "weights": 50, "server_init": 180, "first_answer": 10, "unaccounted": 59 }}],
                        "scratchy": [{{ "image_cached": false, "schedule": 1, "pull": 2, "weights": 50, "server_init": 20, "first_answer": 7, "unaccounted": 10 }}] }} }}"#
        )
    };
    assert!(problems(&run_of(&s2(90.0)).unwrap()).is_empty());
    let p = problems(&run_of(&s2(80.0)).unwrap());
    assert!(
        p.iter().any(|e| e.contains(
            "scratchy run 1 total 80 s is not its clock's phases (80.0 s) plus 10.0 s unaccounted"
        )),
        "{p:?}"
    );
}

/// The image sizes as measured on 2026-12-02 (`/tmp/cuda-bench/images.json`, verbatim): vLLM's
/// unpacked size was not measured, so each model gets its compressed cell and no unpacked one,
/// and `_source` is their note. A zero or a one-sided scenario never becomes a cell.
#[test]
fn the_measured_image_sizes_import_without_an_unmeasured_side() {
    const MEASURED: &str = r#"{
 "_source": "2026-12-02. scratchy: quay.io/diego_castan/scratchy-cuda:2d1bfa12-<model> (amd64). compressed = sum of the amd64 manifest's layer sizes (docker buildx imagetools inspect --raw); unpacked = docker image inspect .Size after docker pull --platform linux/amd64. vLLM: vllm/vllm-openai:v0.31.0 amd64 sha256:a4a4c0437bf7240089da5f08aa370c4aee17ae5290f7a3b468825ee26c4c3a6b, compressed the same way; its unpacked size not measured. MB = 1,000,000 bytes.",
 "qwen3.6-35b-a3b": {
  "scratchy_compressed_mb": 152.2,
  "scratchy_unpacked_mb": 459.4,
  "vllm_compressed_mb": 9035.2
 },
 "qwen3.8-27b-text-only": {
  "scratchy_compressed_mb": 152.2,
  "scratchy_unpacked_mb": 459.5,
  "vllm_compressed_mb": 9035.2
 },
 "gemma-4-26b-a4b-it": {
  "scratchy_compressed_mb": 152.2,
  "scratchy_unpacked_mb": 459.5,
  "vllm_compressed_mb": 9035.2
 }
}"#;
    let root = std::env::temp_dir().join(format!("cuda-import-{}-images", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let images = |text: &str| {
        std::fs::write(root.join("images.json"), text).unwrap();
        import::run(&import::Import {
            spec: fixture_path(),
            out: root.clone(),
            carried: None,
            dirs: Vec::new(),
            start: Vec::new(),
            images: Some(root.join("images.json")),
        })
    };
    let run = images(MEASURED).expect("imports").0;
    let cells: Vec<&Cell> = run
        .cells
        .iter()
        .filter(|c| c.metric == Metric::Image)
        .collect();
    assert_eq!(
        cells.len(),
        3,
        "one compressed cell per model, no unpacked one"
    );
    for c in &cells {
        assert_eq!(c.scenario, Some(super::data::Scenario::Compressed));
        assert_eq!((c.scratchy, c.vllm), (152.2, 9035.2), "{}", c.model);
        assert!(
            c.note
                .as_deref()
                .is_some_and(|n| n.starts_with("2026-12-02. scratchy: quay.io/"))
        );
    }
    let zero = MEASURED.replacen(
        "\"scratchy_compressed_mb\": 152.2",
        "\"scratchy_compressed_mb\": 0",
        1,
    );
    let err = images(&zero).err().expect("a zero is refused");
    assert!(err.contains("not a size above 0"), "{err}");
    let one_sided = r#"{ "qwen3.6-35b-a3b": { "scratchy_compressed_mb": 152.2 } }"#;
    let err = images(one_sided).err().expect("no scenario on both sides");
    assert!(
        err.contains("has no image size measured on both sides"),
        "{err}"
    );
}
