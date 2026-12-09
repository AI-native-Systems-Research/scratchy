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

/// Every schema 1 cell is one request at a time: a cell naming another concurrency is refused.
#[test]
fn a_cell_at_another_concurrency_is_refused() {
    let run = run_of(&CELL.replace(r#""context": "128","#, r#""context": "128", "conc": 16,"#))
        .expect("parses");
    let p = problems(&run);
    assert!(
        p.iter().any(|e| e.contains(
            "qwen3.6-35b-a3b TTFT at 128, 16 at once: a schema 1 cell is one request at a time, \
             not 16 at once"
        )),
        "{p:?}"
    );
}

#[test]
fn problems_name_each_broken_rule() {
    let start = r#"{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged", "pull": "cold",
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
        (
            start.replace(r#""pull": "cold","#, ""),
            "a start cell needs its image pull (cold or cached)",
        ),
        (
            CELL.replace(
                r#""context": "128","#,
                r#""context": "128", "pull": "cold","#,
            ),
            "only a start cell has an image pull",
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
        { "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged", "pull": "cold",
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
        // A start cell says its image pull, and the phases list every run with its image.
        "image, weights staged, cold pull",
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
            "image": if engine == "scratchy" { SCRATCHY_35B_IMAGE } else { "vllm/vllm-openai:v0.31.0" },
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

/// scratchy's image for the 35B at the fixture's commit, as start.sh's records name it.
const SCRATCHY_35B_IMAGE: &str = "quay.io/diego_castan/scratchy-cuda:054b1e01-qwen3.6-35b-a3b";

/// A start cell holds one kind of start: every run on both sides had the cell's image pull.
#[test]
fn a_start_cell_never_mixes_a_cold_pull_with_a_cached_image() {
    let staged = |pull: &str, vllm: [bool; 2], scratchy: bool| {
        let phases = |cached: bool, server_init: u32| {
            let pull = if cached { 0 } else { 9 };
            format!(
                r#"{{ "image_cached": {cached}, "schedule": 1, "pull": {pull}, "server_init": {server_init}, "first_answer": 10 }}"#
            )
        };
        let total =
            |cached: bool, server_init: f64| server_init + 11.0 + if cached { 0.0 } else { 9.0 };
        let (v1, v2, s1) = (
            total(vllm[0], 180.0),
            total(vllm[1], 180.0),
            total(scratchy, 20.0),
        );
        format!(
            r#"{{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged", "pull": "{pull}",
            "vllm": {}, "scratchy": {s1}, "reps": {{ "vllm": [{v1}, {v2}], "scratchy": [{s1}] }},
            "phases": {{ "vllm": [{}, {}], "scratchy": [{}] }} }}"#,
            (v1 + v2) / 2.0,
            phases(vllm[0], 180),
            phases(vllm[1], 180),
            phases(scratchy, 20)
        )
    };
    for clean in [
        staged("cold", [false; 2], false),
        staged("cached", [true; 2], true),
    ] {
        let p = problems(&run_of(&clean).unwrap());
        assert!(p.is_empty(), "{p:?}");
    }
    // A cold pull and a cached cell of one scenario are two cells, not one key twice.
    let both = format!(
        "{}, {}",
        staged("cold", [false; 2], false),
        staged("cached", [true; 2], true)
    );
    assert!(problems(&run_of(&both).unwrap()).is_empty());
    for (cell, want) in [
        (
            staged("cold", [false, true], false),
            "vllm run 2 (image cached) is not the cell's image pull (cold pull)",
        ),
        (
            staged("cold", [false; 2], true),
            "scratchy run 1 (image cached) is not the cell's image pull (cold pull)",
        ),
        (
            staged("cached", [true; 2], false),
            "scratchy run 1 (cold pull) is not the cell's image pull (image cached)",
        ),
    ] {
        let p = problems(&run_of(&cell).unwrap());
        assert!(p.iter().any(|e| e.contains(want)), "want {want:?} in {p:?}");
    }
}

/// The importer groups start.sh's records by model, scenario and image pull: a pull both engines
/// had is a cell, a pull only one had is left off (and said), never averaged into the other. A
/// scratchy record that ran another commit is refused.
#[test]
fn the_importer_pairs_starts_by_their_image_pull() {
    let root = std::env::temp_dir().join(format!("cuda-import-{}-pulls", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let checkpoint =
        "RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic@6496d54f9127add4e6a62b7c5e3c5579ddb04ac7";
    let record = |scenario: &str, engine: &str, rep: u32, cached: bool| {
        let (pull, server_init) = (if cached { 0.0 } else { 9.0 }, 20.0 * f64::from(rep));
        let install = scenario == "s3";
        let extra = if install { 100.0 } else { 0.0 };
        serde_json::json!({
            "scenario": scenario, "engine": engine, "model": "35b", "rep": rep, "checkpoint": checkpoint,
            "image": if install { "nvidia/cuda:12.9.1-devel-ubuntu22.04" }
                     else if engine == "scratchy" { SCRATCHY_35B_IMAGE } else { "vllm/vllm-openai:v0.31.0" },
            "image_cached": cached, "answer": { "http_200": true, "paris": true, "failed": false },
            "phases": { "schedule": 1.0, "pull": if cached { serde_json::Value::Null } else { pull.into() },
                        "install": if install { serde_json::json!(60.0) } else { serde_json::Value::Null },
                        "weights": if install { serde_json::json!(40.0) } else { serde_json::Value::Null },
                        "server_init": server_init, "first_answer": 10.0 },
            "total_s": 11.0 + pull + server_init + extra,
            "unaccounted_s": if install { serde_json::json!(0.0) } else { serde_json::Value::Null } })
    };
    let records = [
        ("s1", "scratchy", 1, false),
        ("s1", "scratchy", 2, false),
        ("s1", "vllm", 1, false),
        ("s1", "vllm", 2, true),
        ("s3", "scratchy", 1, false),
        ("s3", "vllm", 1, true),
    ];
    let write = |records: &[serde_json::Value]| {
        let _ = std::fs::remove_dir_all(&root);
        for (n, v) in records.iter().enumerate() {
            let dir = root.join(format!("pod-{n}"));
            std::fs::create_dir_all(&dir).unwrap();
            let name = format!(
                "start-{}-{}-35b.json",
                v["scenario"].as_str().unwrap(),
                v["engine"].as_str().unwrap()
            );
            std::fs::write(dir.join(name), v.to_string()).unwrap();
        }
        import::run(&import::Import {
            spec: fixture_path(),
            out: root.clone(),
            carried: None,
            dirs: Vec::new(),
            start: vec![root.clone()],
            images: None,
        })
    };
    let all: Vec<serde_json::Value> = records
        .iter()
        .map(|&(s, e, r, c)| record(s, e, r, c))
        .collect();
    let (run, lines) = write(&all).expect("imports");
    let starts: Vec<&Cell> = run
        .cells
        .iter()
        .filter(|c| c.metric == Metric::Start)
        .collect();
    assert_eq!(
        starts.len(),
        1,
        "s1 cold only: s1 cached and s3 each have one engine"
    );
    let cold = starts[0];
    assert_eq!(cold.pull, Some(super::data::Pull::Cold));
    assert_eq!(
        (cold.reps.scratchy.clone(), cold.reps.vllm.clone()),
        (vec![40.0, 60.0], vec![40.0])
    );
    for want in [
        "qwen3.6-35b-a3b start, image, weights staged, image cached: only vLLM had it, so no cell",
        "qwen3.6-35b-a3b start, install in a minimal pod, cold pull: only scratchy had it, so no cell",
        "qwen3.6-35b-a3b start, install in a minimal pod, image cached: only vLLM had it, so no cell",
    ] {
        assert!(
            lines.iter().any(|l| l.starts_with(want)),
            "want {want:?} in {lines:?}"
        );
    }

    // A scratchy record that names another commit, or whose image is tagged for one, is refused.
    let mut other_commit = all.clone();
    other_commit[0]["commit"] = serde_json::json!("6d3c88f9".repeat(5));
    let err = write(&other_commit).err().expect("refused");
    assert!(
        err.contains(&format!(
            "start-s1-scratchy-35b.json: scratchy ran {}, not the spec's commit 054b1e0154309d6f28affd50f444b7db878c6cf1",
            "6d3c88f9".repeat(5)
        )),
        "{err}"
    );
    let mut other_image = all.clone();
    other_image[1]["image"] =
        serde_json::json!("quay.io/diego_castan/scratchy-cuda:6d3c88f9-qwen3.6-35b-a3b");
    let err = write(&other_image).err().expect("refused");
    assert!(
        err.contains("start-s1-scratchy-35b.json: image quay.io/diego_castan/scratchy-cuda:6d3c88f9-qwen3.6-35b-a3b is not tagged :054b1e01-…"),
        "{err}"
    );
    // The spec's own commit, named, imports.
    let mut same_commit = all;
    same_commit[0]["commit"] = serde_json::json!("054b1e0154309d6f28affd50f444b7db878c6cf1");
    assert!(write(&same_commit).is_ok());
}

/// A download start's headline is its wall clock: the clock's phases plus what no phase covers.
#[test]
fn a_start_cell_follows_its_scenarios_clock() {
    let s2 = |scratchy_total: f64| {
        format!(
            r#"{{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-download", "pull": "cold",
            "vllm": 300.0, "scratchy": {scratchy_total}, "reps": {{ "vllm": [300.0], "scratchy": [{scratchy_total}] }},
            "phases": {{ "vllm": [{{ "image_cached": false, "schedule": 1, "pull": 9, "weights": 50, "server_init": 180, "first_answer": 10, "unaccounted": 50 }}],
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

/// The partial-matrix fixture: one model's schema 2 run, imported from [`matrix_folder`] by
/// [`the_importer_writes_the_partial_matrix_fixture`].
const MATRIX_FIXTURE: &str = "2026-12-09-054b1e01";

fn matrix_fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cuda")
        .join(datafile::named(MATRIX_FIXTURE))
}

fn matrix_fixture() -> Run {
    parse(&datafile::read_json_gz(&matrix_fixture_path()).expect("the matrix fixture reads"))
        .expect("parses")
}

/// The matrix's shape, as `matrix.sh` runs it (#1644).
const CONCS: [u32; 5] = [1, 4, 16, 64, 256];
const PROMPTS: [u32; 3] = [128, 1024, 7936];

/// One side's synthetic first-server values at a place, (tok/s, median TTFT, median TPOT), or
/// None where it was not run: scratchy queues past one request, so its 64 and 256 rows are not
/// run (#1644's rule), and vLLM's 256 × 7,936 cell is absent too, so that place has neither
/// side. The second server reads 2% higher on every value.
fn matrix_values(scratchy: bool, conc: u32, prompt: u32) -> Option<[f64; 3]> {
    let (c, p) = (f64::from(conc), f64::from(prompt));
    if scratchy {
        // One request at a time: a queued row keeps its rate and waits its turn.
        (conc <= 16).then_some([180.0 - p / 100.0, (40.0 + p / 10.0) * c, 5.2])
    } else {
        (conc < 256 || prompt < 7936).then_some([
            (160.0 - p / 100.0) * c.powf(0.8),
            100.0 + p / 20.0 * c.sqrt(),
            5.2 + c / 50.0,
        ])
    }
}

/// A schema 2 spec for the 35B (the old fixture's provenance around it), and a results folder
/// as `matrix.sh` leaves it, every cell's `bench serve` result at [`matrix_values`], each prompt
/// a token over the length asked; with side A's files and an e2e.sh batch-1 pair beside them.
fn matrix_folder(root: &Path) -> import::Import {
    let _ = std::fs::remove_dir_all(root);
    let dir = root.join("scratchy-cuda-matrix-35b/results/results");
    std::fs::create_dir_all(&dir).unwrap();
    let put =
        |name: &str, v: serde_json::Value| std::fs::write(dir.join(name), v.to_string()).unwrap();
    for r in [1u32, 2] {
        let scale = if r == 1 { 1.0 } else { 1.02 };
        for conc in CONCS {
            for prompt in PROMPTS {
                for (tag, scratchy) in [("scr-b", true), ("scr-a", true), ("vllm", false)] {
                    let Some([tok_s, ttft, tpot]) = matrix_values(scratchy, conc, prompt) else {
                        continue;
                    };
                    let n = (4 * conc).max(40);
                    put(
                        &format!("matrix-{tag}-r{r}-c{conc}-{prompt}-256.json"),
                        serde_json::json!({
                            "completed": n, "failed": 0, "max_concurrency": conc,
                            "total_input_tokens": (prompt + 1) * n, "total_output_tokens": 256 * n,
                            "output_throughput": tok_s * scale,
                            "median_ttft_ms": ttft * scale, "median_tpot_ms": tpot * scale,
                            "p99_ttft_ms": ttft * scale * 1.5, "p99_tpot_ms": tpot * scale * 1.5,
                        }),
                    );
                }
            }
        }
        // e2e.sh's batch-1 pair at 2,048 tokens, none of the matrix's prompts: read, never a cell.
        for name in [
            format!("ab-b-r{r}-2048-128.json"),
            format!("vllm-r{r}-2048-128.json"),
        ] {
            put(
                &name,
                serde_json::json!({ "completed": 10, "failed": 0, "total_input_tokens": 20480,
                                    "mean_ttft_ms": 70.0, "mean_tpot_ms": 5.3, "output_throughput": 180.0 }),
            );
        }
    }
    let mut spec: serde_json::Value =
        serde_json::from_str(&datafile::read_json_gz(&fixture_path()).unwrap()).unwrap();
    let o = spec.as_object_mut().unwrap();
    for k in ["since", "levers", "cells"] {
        o.remove(k);
    }
    let model = o["models"][1].clone();
    for (k, v) in [
        ("schema", serde_json::json!(2)),
        ("date", serde_json::json!("2026-12-09")),
        (
            "contexts",
            serde_json::json!({ "128": 128, "1k": 1024, "7.9k": 7936 }),
        ),
        ("concurrencies", serde_json::json!(CONCS)),
        ("output_tokens", serde_json::json!(256)),
        ("models", serde_json::json!([model])),
        (
            "notes",
            serde_json::json!({ "matrix": [
                "scratchy serves one sequence at a time, so its 64 and 256 rows are not run."
            ] }),
        ),
    ] {
        o.insert(k.to_string(), v);
    }
    for side in ["vllm", "scratchy"] {
        o[side]["measured"] = serde_json::json!("2026-12-09");
        o[side]["harness"] =
            serde_json::json!("backends/cuda/scripts/matrix.sh, a synthetic fixture");
    }
    let path = root.join("spec.json");
    std::fs::write(&path, spec.to_string()).unwrap();
    import::Import {
        spec: path,
        out: root.to_path_buf(),
        carried: None,
        dirs: vec![("qwen3.6-35b-a3b".to_string(), dir)],
        start: Vec::new(),
        images: None,
    }
}

/// The importer writes the partial-matrix fixture from [`matrix_folder`]: vLLM at all but one
/// place, scratchy at 1, 4 and 16 at once, one place on neither side; a "one side only" line for
/// each one-sided place, and e2e.sh's pair read but on no cell.
#[test]
fn the_importer_writes_the_partial_matrix_fixture() {
    let root = std::env::temp_dir().join(format!("cuda-import-{}-matrix", std::process::id()));
    let spec = matrix_folder(&root);
    let written = import::write(&spec).expect("imports");
    assert_eq!(written, root.join(datafile::named(MATRIX_FIXTURE)));
    assert_eq!(
        datafile::read_json_gz(&written).unwrap(),
        datafile::read_json_gz(&matrix_fixture_path()).unwrap_or_default(),
        "the fixture is the importer's output: to write it again, copy {}",
        written.display()
    );
    let (run, lines) = import::run(&spec).expect("imports");
    // 15 places, one on neither side, three metrics each.
    assert_eq!(run.cells.len(), 14 * 3);
    let one_sided = lines.iter().filter(|l| l.contains("one side only")).count();
    assert_eq!(one_sided, 5, "{lines:?}");
    for want in [
        "qwen3.6-35b-a3b at concurrency 64, 128 in: one side only, scratchy not measured \
         (matrix-vllm-r1-c64-128-256.json, matrix-vllm-r2-c64-128-256.json)",
        "qwen3.6-35b-a3b at concurrency 256, 1k in: one side only, scratchy not measured",
    ] {
        assert!(
            lines.iter().any(|l| l.starts_with(want)),
            "want {want:?} in {lines:?}"
        );
    }
    assert!(
        lines.iter().any(|l| l.starts_with(
            "qwen3.6-35b-a3b e2e.sh at concurrency 1, 2048 in (the matrix files are the page's)"
        )),
        "{lines:?}"
    );
    // Side A never reaches a cell: scratchy's runs are side B's two servers.
    let at = |metric: Metric, conc: u32, k: &str| {
        (run.cells.iter())
            .find(|c| c.metric == metric && c.conc == conc && c.context.as_deref() == Some(k))
            .unwrap_or_else(|| panic!("{metric:?} {conc} {k}"))
    };
    assert_eq!(at(Metric::TokS, 16, "1k").reps.scratchy.len(), 2);
    let queued = at(Metric::Ttft, 64, "128");
    assert!(queued.scratchy.is_nan() && queued.reps.scratchy.is_empty());
    assert!(queued.p99.as_ref().is_some_and(|p| p.scratchy.is_none()));
}

#[test]
fn the_partial_matrix_has_no_problems() {
    let run = matrix_fixture();
    assert_eq!(file_name(&run), datafile::named(MATRIX_FIXTURE));
    assert!(problems(&run).is_empty(), "{:?}", problems(&run));
}

/// cuda.html built from the partial-matrix fixture alone.
fn matrix_page() -> String {
    let root = std::env::temp_dir().join(format!("cuda-site-{}-matrix", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join(super::DATA)).unwrap();
    std::fs::create_dir_all(root.join("_site")).unwrap();
    std::fs::copy(
        matrix_fixture_path(),
        root.join(super::DATA).join(datafile::named(MATRIX_FIXTURE)),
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
    std::fs::read_to_string(site.out.join("cuda.html")).unwrap()
}

/// Every one-sided and absent square of the matrix is striped, "not measured" in its tooltip
/// and its table row, with no value, ratio or verdict; the measured ones carry the verdict a
/// hand check gives.
#[test]
fn the_matrix_draws_what_was_not_measured_as_not_measured() {
    let html = matrix_page();
    // Each square's tooltip, by its workload.
    let squares: Vec<&str> = (html.split("<cds-tooltip ").skip(1))
        .filter_map(|s| s.split("</cds-tooltip>").next())
        .filter(|s| s.contains("Workload"))
        .collect();
    assert_eq!(squares.len(), 15 * 3, "a square a place and metric");
    let at = |workload: &str| -> Vec<&str> {
        let want = format!("<span>{workload}</span>");
        squares
            .iter()
            .copied()
            .filter(|s| s.contains(&want))
            .collect()
    };
    for conc in CONCS {
        for (prompt, shown) in [(128, "128"), (1024, "1,024"), (7936, "7,936")] {
            let here = at(&format!("{shown} in, 256 out, {conc} at once"));
            assert_eq!(here.len(), 3, "{conc} × {prompt}");
            let measured = matrix_values(true, conc, prompt).is_some()
                && matrix_values(false, conc, prompt).is_some();
            for s in here {
                assert_eq!(
                    s.contains("data-log2=\"\""),
                    !measured,
                    "{conc} × {prompt}: {s}"
                );
                if !measured {
                    assert!(s.contains("not measured"), "{s}");
                    assert!(
                        !s.contains("in favor of")
                            && !s.contains("within noise")
                            && !s.contains('×'),
                        "{s}"
                    );
                    assert!(!s.contains("<span>0 "), "{s}");
                }
            }
        }
    }
    // The hand check, one request at a time: TTFT at 128 tokens is vLLM's 107.5 ms against
    // scratchy's 53.3 (×2.02 scratchy); at 7,936, 501.8 against 841.9 (×1.68 vLLM); TPOT at 128
    // is 5.27 against 5.25 (×1.00, within noise).
    let one = |shown: &str| at(&format!("{shown} in, 256 out, 1 at once"));
    // A square's verdict: its tooltip heading's text, then the winner's tag, if any.
    let verdict = |s: &str| -> Vec<String> {
        let heading = s.split("<strong").nth(1).unwrap_or_default();
        let heading = heading.split("</strong>").next().unwrap_or_default();
        (heading.split('<'))
            .filter_map(|piece| piece.split_once('>').map(|(_, text)| text.trim()))
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .collect()
    };
    let has = |squares: Vec<&str>, want: &[&str]| squares.iter().any(|s| verdict(s) == want);
    assert!(has(one("128"), &["TTFT ×2.02 in favor of", "scratchy"]));
    assert!(has(one("7,936"), &["TTFT ×1.68 in favor of", "vLLM"]));
    assert!(has(one("128"), &["TPOT ×1.00, within noise"]));
    // The table view: every place a row, the unmeasured ones saying so.
    let rows: Vec<&str> = (html.split("<cds-table-row").skip(1))
        .filter_map(|s| s.split("</cds-table-row>").next())
        .filter(|r| r.contains("<cds-table-cell>Qwen3.6-35B-A3B</cds-table-cell>"))
        .collect();
    assert_eq!(rows.len(), 15 * 3);
    let unmeasured = rows.iter().filter(|r| r.contains("not measured")).count();
    assert_eq!(
        unmeasured,
        (5 + 1) * 3,
        "five one-sided places and one on neither side"
    );
}

/// The importer refuses a matrix file whose fields disagree with its name or the spec.
#[test]
fn the_importer_refuses_a_matrix_file_off_its_name_or_the_spec() {
    let root = std::env::temp_dir().join(format!(
        "cuda-import-{}-matrix-refusals",
        std::process::id()
    ));
    let file = "matrix-vllm-r1-c16-1024-256.json";
    for (edit, want) in [
        (
            ("max_concurrency", serde_json::json!(4)),
            "max_concurrency 4 is not the concurrency 16 its name says",
        ),
        (
            ("total_output_tokens", serde_json::json!(128 * 64)),
            "128 output tokens a request (its name says 256), not the spec's output_tokens 256",
        ),
        (
            ("total_input_tokens", serde_json::json!(1030 * 64)),
            "1030.0 input tokens a request is not within 2 of the 1024 its name says",
        ),
    ] {
        let spec = matrix_folder(&root);
        let path = spec.dirs[0].1.join(file);
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v[edit.0] = edit.1;
        std::fs::write(&path, v.to_string()).unwrap();
        let err = import::run(&spec).err().expect("refused");
        assert!(
            err.contains(&format!("{file}: {want}")),
            "want {want:?} in {err}"
        );
    }
    // A concurrency the spec's matrix has no row for.
    let spec = matrix_folder(&root);
    let dir = &spec.dirs[0].1;
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap();
    v["max_concurrency"] = serde_json::json!(8);
    std::fs::write(dir.join("matrix-vllm-r1-c8-1024-256.json"), v.to_string()).unwrap();
    let err = import::run(&spec).err().expect("refused");
    assert!(
        err.contains(
            "matrix-vllm-r1-c8-1024-256.json: concurrency 8 is none of the spec's concurrencies"
        ),
        "{err}"
    );
    // A prompt length the spec's matrix has no column for: within 2 tokens of its name, of none
    // of the contexts.
    let spec = matrix_folder(&root);
    let dir = &spec.dirs[0].1;
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap();
    v["total_input_tokens"] = serde_json::json!(2049 * 64);
    std::fs::write(dir.join("matrix-vllm-r1-c16-2048-256.json"), v.to_string()).unwrap();
    let err = import::run(&spec).err().expect("refused");
    assert!(
        err.contains(
            "matrix-vllm-r1-c16-2048-256.json: 2049.0 input tokens a request is within 2 of none \
             of the spec's contexts"
        ),
        "{err}"
    );
}

/// A schema 2 run whose `cells` are these, the matrix fixture's provenance around them.
fn matrix_run_of(cells: &str) -> Run {
    let mut v: serde_json::Value =
        serde_json::from_str(&datafile::read_json_gz(&matrix_fixture_path()).unwrap()).unwrap();
    v["cells"] = serde_json::from_str(&format!("[{cells}]")).unwrap();
    parse(&v.to_string()).unwrap()
}

/// A one-sided TTFT cell at 64 at once, as the importer writes one.
const ONE_SIDED: &str = r#"{ "model": "qwen3.6-35b-a3b", "metric": "ttft_ms", "context": "128", "conc": 64,
                             "vllm": 150.0, "reps": { "vllm": [140.0, 160.0], "scratchy": [] }, "p99": { "vllm": 200.0 } }"#;

#[test]
fn problems_name_each_broken_matrix_rule() {
    assert!(problems(&matrix_run_of(ONE_SIDED)).is_empty());
    let tok_s = ONE_SIDED
        .replace("ttft_ms", "tok_s")
        .replace(r#", "p99": { "vllm": 200.0 }"#, "");
    assert!(problems(&matrix_run_of(&tok_s)).is_empty());
    let start = r#"{ "model": "qwen3.6-35b-a3b", "metric": "start_s", "scenario": "image-staged", "pull": "cold",
        "vllm": 200.0, "reps": { "vllm": [200.0], "scratchy": [] },
        "phases": { "vllm": [{ "image_cached": false, "schedule": 1, "pull": 9, "server_init": 180, "first_answer": 10 }],
                    "scratchy": [] } }"#;
    for (cells, want) in [
        (
            ONE_SIDED.replace("150.0", "160.0"),
            "vllm headline 160 is not the mean of its runs (150)",
        ),
        (
            ONE_SIDED.replace(r#""conc": 64"#, r#""conc": 8"#),
            "concurrency 8 is not one of the run's",
        ),
        (
            tok_s.replace(
                r#""scratchy": [] }"#,
                r#""scratchy": [] }, "p99": { "vllm": 200.0 }"#,
            ),
            "only a schema 2 TTFT or TPOT cell has a p99",
        ),
        (
            ONE_SIDED.replace("200.0", "100.0"),
            "vllm p99 100 is below its headline 150",
        ),
        (
            start.to_string(),
            "scratchy is not measured; only a schema 2 latency or throughput cell may leave a side out",
        ),
        (
            ONE_SIDED
                .replace(r#""vllm": 150.0"#, r#""vllm": 0.0"#)
                .replace("[140.0, 160.0]", "[0.0]"),
            "the measured side's value must be above 0",
        ),
        (
            ONE_SIDED.replace(r#""scratchy": []"#, r#""scratchy": [40.0]"#),
            "scratchy is not measured, so it has no runs",
        ),
        (
            format!("{ONE_SIDED}, {ONE_SIDED}"),
            "TTFT at 128, 64 at once is in the run twice",
        ),
    ] {
        let p = problems(&matrix_run_of(&cells));
        assert!(p.iter().any(|e| e.contains(want)), "want {want:?} in {p:?}");
    }
}

/// A schema 1 run keeps its rules: no matrix fields, and no cell may leave a side out.
#[test]
fn a_schema_1_run_has_no_matrix() {
    let one_sided = CELL
        .replace(r#""scratchy": 40.0,"#, "")
        .replace("[39.0, 41.0]", "[]");
    let p = problems(&run_of(&one_sided).unwrap());
    assert!(
        p.iter().any(|e| e.contains(
            "scratchy is not measured; only a schema 2 latency or throughput cell may leave a side out"
        )),
        "{p:?}"
    );
    let mut run = run_of(CELL).unwrap();
    run.concurrencies = vec![1, 4];
    let p = problems(&run);
    assert!(
        p.iter()
            .any(|e| e.contains("a schema 1 run has no concurrencies")),
        "{p:?}"
    );
}
