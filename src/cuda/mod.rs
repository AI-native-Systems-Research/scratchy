//! cuda.html, from data/cuda/*.json.gz.
//!
//! Each data file is one run of scratchy's CUDA backend against vLLM on one H100, named
//! <date>-<sha8>.json.gz for the day of the run and the commit scratchy ran. The page charts the
//! latest run and lists every one in its about table, the way spyre.html does its sweeps.
//!
//! A schema 1 run is one request at a time. A schema 2 run is a matrix, concurrency by prompt
//! length, which the glance draws whole; every other view reads its concurrency-1 row.

mod data;
pub mod import;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use dioxus::prelude::*;

use crate::carbon::{
    Fold, Heading, Layer, Section, Stack, Table, TableCell, TableRow, Tile, headers, part,
};
use crate::charts::{BarPoint, NOISE, Tip, colour, grouped_bars, verdict};
use crate::chrome::{self, Content, Head, Library, Published, REPO, Root, Tab};
use crate::summary_map::{MapRow, MapSquare, SummaryMap};
use crate::{DASH, Site, datafile, thousands_f};
pub use data::Run;
use data::{Cell, Metric, Phases, Pull, Reps, Scenario};

/// The run files, relative to the site's root; copied to the same place under _site/, where the
/// about table links to each. Absent until the first run lands: the page then says so.
pub const DATA: &str = "data/cuda";

/// The two servers, as every chart's series.
const SCRATCHY: &str = "scratchy";
const VLLM: &str = "vLLM";

/// What the page's intro says, in bold, before any number.
const ONE_AT_A_TIME: &str = "scratchy serves one request at a time; vLLM batches";

/// How far a start cell's headline may sit from the sum of its phases, s: the pod's creation
/// timestamp has one-second resolution.
const PHASE_SLACK: f64 = 1.0;

// --------------------------------------------------------------------- load

/// Every run file, checked. Fails naming each bad file, so one build reports all of them rather
/// than the first. No folder yet is no runs, not an error.
fn load(site: &Site) -> Result<Vec<(PathBuf, Run)>, String> {
    let dir = site.root.join(DATA);
    let Ok(listed) = datafile::list(&dir) else {
        return Ok(Vec::new());
    };
    let (mut runs, mut errors) = (Vec::new(), Vec::new());
    for f in listed {
        let f = match f {
            Ok(f) => f,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        let name = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match datafile::read_json_gz(&f).and_then(|t| parse(&t)) {
            Ok(run) => {
                let want = file_name(&run);
                if name != want {
                    errors.push(format!(
                        "{name}: name it {want} ({})",
                        datafile::named("<date>-<scratchy sha8>")
                    ));
                }
                errors.extend(problems(&run).into_iter().map(|e| format!("{name}: {e}")));
                runs.push((f, run));
            }
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    if errors.is_empty() {
        Ok(runs)
    } else {
        Err(errors
            .iter()
            .map(|e| format!("cuda page: {e}"))
            .collect::<Vec<_>>()
            .join("\n"))
    }
}

/// A run file's JSON, parsed.
pub fn parse(text: &str) -> Result<Run, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}

/// The name a run's file must have: `<date>-<sha8>.json.gz`.
pub fn file_name(run: &Run) -> String {
    datafile::named(&format!("{}-{}", run.date, run.scratchy.sha8()))
}

fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    s.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && [&b[..4], &b[5..7], &b[8..]]
            .iter()
            .all(|p| p.iter().all(u8::is_ascii_digit))
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// What is wrong inside one run, beyond what its types refuse: every cell at a model, prompt
/// length and concurrency the run has, measured on both sides (or, a schema 2 latency or
/// throughput cell, on one), once; each headline its runs' mean; a p99 at or above its headline;
/// a start headline its phases' sum, and every run behind a start cell the cell's image pull.
pub fn problems(run: &Run) -> Vec<String> {
    let mut out = Vec::new();
    let matrix = run.schema == 2;
    match run.schema {
        1 => {
            if !run.concurrencies.is_empty() || run.output_tokens.is_some() {
                out.push(
                    "a schema 1 run has no concurrencies and no output_tokens (it is one request \
                     at a time)"
                        .to_string(),
                );
            }
        }
        2 => {
            let c = &run.concurrencies;
            if c.is_empty() || c[0] < 1 || c.windows(2).any(|w| w[0] >= w[1]) {
                out.push(format!(
                    "concurrencies {c:?} must be ascending, each at least 1"
                ));
            }
            if !run.output_tokens.is_some_and(|n| n > 0) {
                out.push("a schema 2 run needs its output_tokens, above 0".to_string());
            }
        }
        n => out.push(format!("schema {n} is neither 1 nor 2")),
    }
    for (what, date) in [
        ("date", &run.date),
        ("vllm.measured", &run.vllm.measured),
        ("scratchy.measured", &run.scratchy.measured),
    ] {
        if !is_date(date) {
            out.push(format!("{what} {date} is not a YYYY-MM-DD date"));
        }
    }
    match &run.scratchy.commit {
        Some(c) if c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()) => {}
        Some(c) => out.push(format!("scratchy.commit {c} is not a full commit sha")),
        None => out.push("scratchy.commit is missing (the commit scratchy ran)".to_string()),
    }
    if run.vllm.version.is_none() {
        out.push("vllm.version is missing".to_string());
    }
    for (k, v) in &run.contexts {
        if *v == 0 {
            out.push(format!(
                "context {k} is 0 tokens; a context is a prompt length above 0"
            ));
        }
    }
    let mut stems = BTreeSet::new();
    for m in &run.models {
        if !stems.insert(&m.model) {
            out.push(format!("model {} is listed twice", m.model));
        }
    }
    let mut seen = BTreeSet::new();
    for c in &run.cells {
        let at = cell_name(c);
        if !stems.contains(&c.model) {
            out.push(format!("{at}: model {} is not one of the run's", c.model));
        }
        match (&c.context, c.metric.has_context()) {
            (Some(k), true) if !run.contexts.contains_key(k) => {
                out.push(format!("{at}: context {k} is not one of the run's"))
            }
            (None, true) => out.push(format!("{at}: a {} cell needs a context", c.metric.short())),
            (Some(_), false) => out.push(format!(
                "{at}: a {} cell has a scenario, not a context",
                c.metric.short()
            )),
            _ => {}
        }
        match c.scenario {
            Some(s) if s.metric() != c.metric => out.push(format!(
                "{at}: scenario {} is not a {} scenario",
                s.label(),
                c.metric.short()
            )),
            None if !c.metric.has_context() => out.push(format!(
                "{at}: a {} cell needs a scenario",
                c.metric.short()
            )),
            _ => {}
        }
        // A side left out of the file reads as NaN; only a matrix cell may leave one out.
        let absent: Vec<&str> = [("vllm", c.vllm), ("scratchy", c.scratchy)]
            .into_iter()
            .filter(|(_, v)| v.is_nan())
            .map(|(side, _)| side)
            .collect();
        match absent.as_slice() {
            [] => {
                if !(c.vllm.is_finite()
                    && c.vllm > 0.0
                    && c.scratchy.is_finite()
                    && c.scratchy > 0.0)
                {
                    out.push(format!("{at}: both values must be measured and above 0"));
                }
            }
            [side] if matrix && c.metric.has_context() => {
                let v = if *side == "vllm" { c.scratchy } else { c.vllm };
                if !(v.is_finite() && v > 0.0) {
                    out.push(format!("{at}: the measured side's value must be above 0"));
                }
            }
            [side] => out.push(format!(
                "{at}: {side} is not measured; only a schema 2 latency or throughput cell may \
                 leave a side out"
            )),
            _ => out.push(format!(
                "{at}: neither side is measured; leave the cell out"
            )),
        }
        if !matrix && c.conc != 1 {
            out.push(format!(
                "{at}: a schema 1 cell is one request at a time, not {} at once",
                c.conc
            ));
        } else if matrix && c.metric.has_context() && !run.concurrencies.contains(&c.conc) {
            out.push(format!(
                "{at}: concurrency {} is not one of the run's",
                c.conc
            ));
        } else if !c.metric.has_context() && c.conc != 1 {
            out.push(format!(
                "{at}: a {} cell has no concurrency",
                c.metric.short()
            ));
        }
        match (&c.p99, c.metric) {
            (Some(p), Metric::Ttft | Metric::Tpot) if matrix => {
                for (side, p99, headline) in [
                    ("vllm", p.vllm, c.vllm),
                    ("scratchy", p.scratchy, c.scratchy),
                ] {
                    match p99 {
                        None if !headline.is_nan() => {
                            out.push(format!("{at}: {side} has no p99"));
                        }
                        Some(_) if headline.is_nan() => {
                            out.push(format!("{at}: {side} is not measured, so it has no p99"));
                        }
                        Some(p) if !p.is_finite() || p < headline => out.push(format!(
                            "{at}: {side} p99 {p} is below its headline {headline}"
                        )),
                        _ => {}
                    }
                }
            }
            (Some(_), _) => out.push(format!("{at}: only a schema 2 TTFT or TPOT cell has a p99")),
            (None, _) => {}
        }
        match (c.pull, c.metric) {
            (None, Metric::Start) => out.push(format!(
                "{at}: a start cell needs its image pull (cold or cached)"
            )),
            (Some(_), m) if m != Metric::Start => {
                out.push(format!("{at}: only a start cell has an image pull"))
            }
            _ => {}
        }
        if !seen.insert((&c.model, c.metric, &c.context, c.conc, c.scenario, c.pull)) {
            out.push(format!("{at} is in the run twice"));
        }
        for (side, headline, reps) in [
            ("vllm", c.vllm, &c.reps.vllm),
            ("scratchy", c.scratchy, &c.reps.scratchy),
        ] {
            if headline.is_nan() {
                if !reps.is_empty() {
                    out.push(format!("{at}: {side} is not measured, so it has no runs"));
                }
            } else if reps.is_empty() || reps.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
                out.push(format!("{at}: {side} needs its runs, each above 0"));
            } else if (headline - mean(reps)).abs() > 1e-6 * headline.abs().max(1.0) {
                out.push(format!(
                    "{at}: {side} headline {headline} is not the mean of its runs ({})",
                    mean(reps)
                ));
            }
        }
        match (&c.phases, c.metric) {
            (Some(p), Metric::Start) => {
                let scenario = c.scenario.unwrap_or(Scenario::ImageStaged);
                for (side, reps, runs) in [
                    ("vllm", &c.reps.vllm, &p.vllm),
                    ("scratchy", &c.reps.scratchy, &p.scratchy),
                ] {
                    if reps.len() != runs.len() {
                        out.push(format!(
                            "{at}: {side} has {} runs but {} phase records",
                            reps.len(),
                            runs.len()
                        ));
                    }
                    // A cold pull and a cached image are different starts: one mean never holds both.
                    for (n, phases) in runs.iter().enumerate() {
                        let had = Pull::of(phases.image_cached);
                        if c.pull.is_some_and(|pull| pull != had) {
                            out.push(format!(
                                "{at}: {side} run {} ({}) is not the cell's image pull ({})",
                                n + 1,
                                had.label(),
                                c.pull.map_or(DASH, Pull::label)
                            ));
                        }
                    }
                    // Each run's clock phases, and what no phase covers, make up its total.
                    for (n, (total, phases)) in reps.iter().zip(runs).enumerate() {
                        let (clock, rest) =
                            (phases.clock(scenario), phases.unaccounted.unwrap_or(0.0));
                        if clock > total + PHASE_SLACK || (clock + rest - total).abs() > PHASE_SLACK
                        {
                            out.push(format!(
                                "{at}: {side} run {} total {total} s is not its clock's phases \
                                 ({clock:.1} s) plus {rest:.1} s unaccounted",
                                n + 1
                            ));
                        }
                    }
                }
            }
            (None, Metric::Start) => out.push(format!("{at}: a start cell needs its phases")),
            (Some(_), _) => out.push(format!("{at}: only a start cell has phases")),
            (None, _) => {}
        }
        if c.carried.as_deref().is_some_and(|s| s.trim().is_empty()) {
            out.push(format!(
                "{at}: carried must name where the values come from"
            ));
        }
    }
    out
}

/// A scenario cell's setup as the page writes it: "image, weights staged, cold pull" for a start
/// cell, the scenario alone for any other.
fn setup(c: &Cell) -> Option<String> {
    let s = c.scenario?.label();
    Some(match c.pull {
        Some(p) => format!("{s}, {}", p.label()),
        None => s.to_string(),
    })
}

/// A cell's place, as an error or a tooltip names it: "… at 128", "… at 1k, 16 at once".
fn cell_name(c: &Cell) -> String {
    let at = c
        .context
        .clone()
        .or_else(|| setup(c))
        .unwrap_or_else(|| DASH.to_string());
    let conc = if c.conc == 1 {
        String::new()
    } else {
        format!(", {} at once", c.conc)
    };
    format!("{} {} at {at}{conc}", c.model, c.metric.short())
}

// ---------------------------------------------------------------- accessors

/// The run's prompt lengths, shortest first.
fn contexts(run: &Run) -> Vec<String> {
    let mut cs: Vec<(u32, &String)> = run.contexts.iter().map(|(k, &v)| (v, k)).collect();
    cs.sort();
    cs.into_iter().map(|(_, k)| k.clone()).collect()
}

/// A prompt length as a chart or table writes it.
fn context_label(run: &Run, k: &str) -> String {
    match run.contexts.get(k) {
        Some(n) => format!("{} in", thousands_f(f64::from(*n), 0)),
        None => k.to_string(),
    }
}

/// The matrix's rows, the requests in flight at once: a schema 1 run's one row is 1.
fn concurrencies(run: &Run) -> Vec<u32> {
    if run.concurrencies.is_empty() {
        vec![1]
    } else {
        run.concurrencies.clone()
    }
}

/// The output tokens each request asked for: a schema 1 run's asked 128, as its text says.
fn output_tokens(run: &Run) -> u32 {
    run.output_tokens.unwrap_or(128)
}

/// A cell at one request in flight (the matrix's 1u row), which every view but the map reads.
fn cell<'a>(
    run: &'a Run,
    model: &str,
    metric: Metric,
    context: Option<&str>,
    scenario: Option<Scenario>,
    pull: Option<Pull>,
) -> Option<&'a Cell> {
    run.cells.iter().find(|c| {
        c.model == model
            && c.metric == metric
            && c.context.as_deref() == context
            && c.scenario == scenario
            && c.pull == pull
            && c.conc == 1
    })
}

/// A matrix place's cell; where neither side was measured, one with no value on either side, so
/// the map and its table draw every place.
fn place(run: &Run, model: &str, metric: Metric, context: &str, conc: u32) -> Cell {
    (run.cells.iter())
        .find(|c| {
            c.model == model
                && c.metric == metric
                && c.context.as_deref() == Some(context)
                && c.conc == conc
        })
        .cloned()
        .unwrap_or_else(|| Cell {
            model: model.to_string(),
            metric,
            context: Some(context.to_string()),
            scenario: None,
            pull: None,
            conc,
            vllm: f64::NAN,
            scratchy: f64::NAN,
            reps: Reps {
                vllm: Vec::new(),
                scratchy: Vec::new(),
            },
            p99: None,
            phases: None,
            note: None,
            carried: None,
        })
}

/// How a latency or throughput part says which load it reads: a schema 2 run's 1u row.
fn one_in_flight(run: &Run) -> &'static str {
    if run.schema == 2 {
        "The 1u row, one request in flight"
    } else {
        "One request at a time"
    }
}

/// What a square, a tooltip or a table row says for a side the run did not measure.
const NOT_MEASURED: &str = "not measured";

/// A side's value with its unit, or "not measured".
fn side_text(metric: Metric, v: f64) -> String {
    if v.is_nan() {
        NOT_MEASURED.to_string()
    } else {
        fmt(metric, v)
    }
}

/// A value with its unit: "44.7 ms", "5.19 ms", "182.3 tok/s", "9,035 MB".
fn fmt(metric: Metric, v: f64) -> String {
    let n = match metric {
        Metric::Tpot => thousands_f(v, 2),
        Metric::Image | Metric::PeakGpu => thousands_f(v, 0),
        _ => thousands_f(v, 1),
    };
    format!("{n} {}", metric.unit())
}

/// A ratio as the page writes it, and who it favours: "×1.63 scratchy", "×1.25 vLLM".
fn ratio_text(c: &Cell) -> String {
    let r = c.ratio();
    if r.is_nan() {
        NOT_MEASURED.to_string()
    } else if (1.0 - NOISE..=1.0 + NOISE).contains(&r) {
        format!("×{r:.2}, within noise")
    } else if r > 1.0 {
        format!("×{r:.2} scratchy")
    } else {
        format!("×{:.2} vLLM", 1.0 / r)
    }
}

/// The cells where vLLM is ahead past the noise, one request in flight.
fn vllm_leads(run: &Run) -> Vec<&Cell> {
    (run.cells.iter())
        .filter(|c| c.conc == 1 && c.ratio() < 1.0 - NOISE)
        .collect()
}

/// Where a carried cell's values come from, or nothing for a cell this run measured.
fn source(c: &Cell) -> Element {
    match &c.carried {
        Some(s) => rsx! { span { title: "{s}", "carried" } },
        None => rsx! { "this run" },
    }
}

// ------------------------------------------------------------------ charts

/// One bar chart: a bar per server at each group, scratchy's blue first.
fn bars(groups: &[(String, f64, f64)], axes: (&str, &str, &str), label: &str) -> Element {
    let side = |name: &'static str, ours: bool| {
        (groups.iter()).map(move |(k, s, v)| BarPoint {
            group: name,
            key: k.clone(),
            value: Some(if ours { *s } else { *v }),
        })
    };
    let data = side(SCRATCHY, true).chain(side(VLLM, false)).collect();
    let keys = groups.iter().map(|(k, _, _)| k.clone()).collect();
    let colours = [(SCRATCHY, colour("s1")), (VLLM, colour("s2"))];
    grouped_bars(data, keys, colours, axes, "220px", label)
}

/// Every cell of a list as a table: where, both values with every run, the ratio, the source. The
/// matrix's (`by_conc`) leads with each cell's model and concurrency.
fn cell_table(run: &Run, cs: &[&Cell], first: &str, by_conc: bool) -> Element {
    let at = |c: &Cell| {
        c.context
            .as_deref()
            .map(|k| context_label(run, k))
            .or_else(|| setup(c))
            .unwrap_or_else(|| DASH.to_string())
    };
    let runs = |m: Metric, xs: &[f64]| {
        if xs.is_empty() {
            return DASH.to_string();
        }
        xs.iter()
            .map(|x| fmt(m, *x))
            .collect::<Vec<_>>()
            .join(" · ")
    };
    let rest = [
        first,
        "vLLM",
        "scratchy",
        "vLLM runs",
        "scratchy runs",
        "×",
        "source",
    ];
    let names = if by_conc {
        headers(["model", "at once"])
            .into_iter()
            .chain(headers(rest))
            .collect()
    } else {
        headers(rest)
    };
    rsx! {
        Table { headers: names,
            for c in cs {
                TableRow {
                    if by_conc {
                        TableCell { "{name(run, &c.model)}" }
                        TableCell { "{c.conc}" }
                    }
                    TableCell { "{c.metric.short()} {at(c)}" }
                    TableCell { "{side_text(c.metric, c.vllm)}" }
                    TableCell { "{side_text(c.metric, c.scratchy)}" }
                    TableCell { "{runs(c.metric, &c.reps.vllm)}" }
                    TableCell { "{runs(c.metric, &c.reps.scratchy)}" }
                    TableCell { "{ratio_text(c)}" }
                    TableCell { {source(c)} }
                }
            }
        }
    }
}

/// A section's closing paragraphs: its cells' notes, each once, then the run's own.
fn closing_notes<'a>(
    cells: impl IntoIterator<Item = &'a Cell>,
    run_notes: &'a [String],
) -> Element {
    let mut seen = BTreeSet::new();
    let notes: Vec<&str> = (cells.into_iter())
        .filter_map(|c| c.note.as_deref())
        .chain(run_notes.iter().map(String::as_str))
        .filter(|n| seen.insert(*n))
        .collect();
    rsx! {
        for n in notes { p { "{n}" } }
    }
}

// ----------------------------------------------------------------- sections

/// The models' stems, as the run lists them.
fn models(run: &Run) -> Vec<&str> {
    run.models.iter().map(|m| m.model.as_str()).collect()
}

/// The name the page shows a model by, from its stem: "Qwen3.8-27B".
fn name<'a>(run: &'a Run, stem: &'a str) -> &'a str {
    (run.models.iter())
        .find(|m| m.model == stem)
        .map_or(stem, |m| m.name.as_str())
}

/// The metrics the matrix has a column group each for, in its order.
const MATRIX: [Metric; 3] = [Metric::TokS, Metric::Ttft, Metric::Tpot];

/// The matrix, as spyre.html draws its glance: a row group per model, its rows the run's
/// concurrencies (one, a schema 1 run's), a column group per metric, its columns the prompt
/// lengths, colour how many times better scratchy is. A one-row matrix (a schema 1 run's) turns
/// its row groups round, a row per model under its one concurrency: a model's name turned up
/// beside a single row runs into the next one's. A place with a side, or both, not measured is
/// striped; the table view under it lists every place.
fn glance(run: &Run) -> Element {
    let (contexts, concs, out) = (contexts(run), concurrencies(run), output_tokens(run));
    let stems = models(run);
    let by_model = concs.len() > 1;
    // Each map line: its row group and row, and the model and concurrency it reads.
    let lines: Vec<(usize, usize, &str, u32)> = (stems.iter().enumerate())
        .flat_map(|(m, &model)| {
            (concs.iter().enumerate()).map(move |(r, &conc)| {
                if by_model {
                    (m, r, model, conc)
                } else {
                    (r, m, model, conc)
                }
            })
        })
        .collect();
    let (mut squares, mut places) = (BTreeMap::new(), Vec::new());
    for &(m, r, model, conc) in &lines {
        for (g, &metric) in MATRIX.iter().enumerate() {
            for (k, context) in contexts.iter().enumerate() {
                let c = place(run, model, metric, context, conc);
                let ratio = c.ratio();
                let (ratio, head, tag) = if ratio.is_finite() {
                    let v = verdict(metric.short(), ratio, SCRATCHY, VLLM);
                    (Ok((ratio, VLLM.to_string())), v.text, v.tag)
                } else {
                    (
                        Err(NOT_MEASURED.to_string()),
                        NOT_MEASURED.to_string(),
                        None,
                    )
                };
                let workload =
                    format!("{}, {out} out, {conc} at once", context_label(run, context));
                let tip = Tip {
                    head,
                    tag,
                    accuracy: None,
                    rows: vec![
                        ("Model", name(run, model).to_string()),
                        ("GPU", run.gpu.clone()),
                        ("Workload", workload),
                        (SCRATCHY, side_text(metric, c.scratchy)),
                        (VLLM, side_text(metric, c.vllm)),
                    ],
                };
                let hatch = None;
                squares.insert((m, r, g, k), MapSquare { ratio, tip, hatch });
                places.push(c);
            }
        }
    }
    let row = |model: &str, conc: u32, label: String| MapRow {
        label,
        name: if conc == 1 {
            "one request at a time".to_string()
        } else {
            format!("{conc} requests at once")
        },
        about: format!(
            "{}: tokens per second, time to first token and time per output token with {conc} \
             in flight at once, {out} output tokens a request.",
            name(run, model)
        ),
    };
    let only = format!("{}u", concs[0]);
    let machines = if by_model {
        (stems.iter())
            .map(|&m| {
                let rows = concs.iter().map(|&c| row(m, c, format!("{c}u"))).collect();
                (name(run, m), rows)
            })
            .collect()
    } else {
        let rows = (stems.iter())
            .map(|&m| row(m, concs[0], name(run, m).to_string()))
            .collect();
        vec![(only.as_str(), rows)]
    };
    let mut map = SummaryMap {
        groups: MATRIX.iter().map(|m| (m.short(), Vec::new())).collect(),
        columns: contexts.clone(),
        machines,
        squares,
        labelled: BTreeSet::new(),
        legend: None,
    };
    // Per row group under one metric.
    map.label_blocks();
    let summary = map.render("cuda-summary-scale");
    let places: Vec<&Cell> = places.iter().collect();
    let matrix = run.schema == 2;
    let how = if matrix { "median" } else { "mean" };
    let layout = if by_model {
        "A block per model, a row per concurrency: the requests in flight at once (4u: four at \
         once)."
            .to_string()
    } else {
        match concs[0] {
            1 => format!("A row per model, one request at a time ({only})."),
            c => format!("A row per model, {c} requests in flight at once ({only})."),
        }
    };
    let leads = vllm_leads(run);
    rsx! {
        Section { id: "glance", level: 2,
            Stack { gap: 4,
                Heading { "At a glance" }
                if !leads.is_empty() {
                    p {
                        strong { if matrix { "Where vLLM leads at 1u: " } else { "Where vLLM leads: " } }
                        for (i, c) in leads.iter().enumerate() {
                            if i > 0 { "; " }
                            "{name(run, &c.model)} {c.metric.short()} at {context_label(run, c.context.as_deref().unwrap_or(DASH))}, \
                             {fmt(c.metric, c.vllm)} against scratchy's {fmt(c.metric, c.scratchy)}"
                        }
                        "."
                    }
                }
                Tile { style: "width: fit-content; min-width: min(100%, 44rem); max-width: 100%",
                    Stack { gap: 5,
                        p { style: "contain: inline-size",
                            "{layout} Columns: tokens per second over all requests, {how} \
                             time to first token and {how} time per output token, each by prompt \
                             length in random tokens, {out} output tokens a request. Blue: scratchy \
                             ahead; red: vLLM ahead; middle: within noise. Striped: a side, or both, \
                             not measured."
                        }
                        {summary}
                        for n in &run.notes.matrix { p { "{n}" } }
                        Fold { title: "Table view",
                            {cell_table(run, &places, "cell", true)}
                        }
                    }
                }
            }
        }
    }
}

/// Time to first token and time per output token, per model: bars by prompt, every run in the
/// table.
fn latency(run: &Run) -> Element {
    let blocks: Vec<Element> = models(run)
        .into_iter()
        .filter_map(|m| {
            let cs: Vec<&Cell> = (run.cells.iter())
                .filter(|c| {
                    c.model == m && c.conc == 1 && matches!(c.metric, Metric::Ttft | Metric::Tpot)
                })
                .collect();
            if cs.is_empty() {
                return None;
            }
            // A bar pair needs both sides; a one-sided cell is in the table only.
            let groups = |metric: Metric| -> Vec<(String, f64, f64)> {
                (contexts(run).iter())
                    .filter_map(|k| cell(run, m, metric, Some(k), None, None))
                    .filter(|c| c.ratio().is_finite())
                    .map(|c| {
                        let k = c.context.as_deref().unwrap_or_default();
                        (context_label(run, k), c.scratchy, c.vllm)
                    })
                    .collect()
            };
            let (ttft, tpot) = (groups(Metric::Ttft), groups(Metric::Tpot));
            Some(part(
                3,
                name(run, m),
                rsx! { "{one_in_flight(run)}; lower is better." },
                rsx! {
                    Stack { gap: 3,
                        if !ttft.is_empty() {
                            {bars(&ttft, (&format!("Time to first token, {} (ms)", name(run, m)), "prompt", "TTFT ms"), &format!("{}, time to first token by prompt, scratchy against vLLM", name(run, m)))}
                        }
                        if !tpot.is_empty() {
                            {bars(&tpot, (&format!("Time per output token, {} (ms)", name(run, m)), "prompt", "TPOT ms"), &format!("{}, time per output token by prompt, scratchy against vLLM", name(run, m)))}
                        }
                        Fold { title: "Every run",
                            {cell_table(run, &cs, "cell", false)}
                        }
                    }
                },
            ))
        })
        .collect();
    if blocks.is_empty() {
        return rsx! {};
    }
    rsx! {
        Section { id: "latency", level: 2,
            Stack { gap: 4,
                Heading { "Latency" }
                if run.schema == 2 {
                    p {
                        "Median time to first token (TTFT) and median time per output token \
                         (TPOT), one request in flight (the map's 1u row): the mean of two runs, \
                         a fresh server per run, {output_tokens(run)} output tokens."
                    }
                } else {
                    p {
                        "Mean time to first token (TTFT) and mean time per output token (TPOT), 2 \
                         warm-ups then 10 requests per run, a fresh server per run, 128 output tokens."
                    }
                }
                Tile {
                    Layer { level: 1,
                        Stack { gap: 6,
                            for b in &blocks { {b} }
                            {closing_notes(run.cells.iter().filter(|c| matches!(c.metric, Metric::Ttft | Metric::Tpot)), &run.notes.latency)}
                        }
                    }
                }
            }
        }
    }
}

/// Output tokens per second, per model: bars by prompt, every run in the table. One request at a
/// time, from the same runs as the latency cells.
fn throughput(run: &Run) -> Element {
    let blocks: Vec<Element> = models(run)
        .into_iter()
        .filter_map(|m| {
            let cs: Vec<&Cell> = (run.cells.iter())
                .filter(|c| c.model == m && c.conc == 1 && c.metric == Metric::TokS)
                .collect();
            if cs.is_empty() {
                return None;
            }
            let groups: Vec<(String, f64, f64)> = (contexts(run).iter())
                .filter_map(|k| cell(run, m, Metric::TokS, Some(k), None, None))
                .filter(|c| c.ratio().is_finite())
                .map(|c| {
                    let k = c.context.as_deref().unwrap_or_default();
                    (context_label(run, k), c.scratchy, c.vllm)
                })
                .collect();
            Some(part(
                3,
                name(run, m),
                rsx! { "{one_in_flight(run)}; higher is better." },
                rsx! {
                    Stack { gap: 3,
                        {bars(&groups, (&format!("Throughput, {} (tok/s)", name(run, m)), "prompt", "tok/s"), &format!("{}, tokens per second by prompt, scratchy against vLLM", name(run, m)))}
                        Fold { title: "Every run",
                            {cell_table(run, &cs, "cell", false)}
                        }
                    }
                },
            ))
        })
        .collect();
    if blocks.is_empty() {
        return rsx! {};
    }
    rsx! {
        Section { id: "throughput", level: 2,
            Stack { gap: 4,
                Heading { "Throughput" }
                if run.schema == 2 {
                    p {
                        "Output tokens per second over all requests, one request in flight (the \
                         map's 1u row), {output_tokens(run)} output tokens, from the same runs as \
                         the latency cells. The map above has every concurrency."
                    }
                } else {
                    p {
                        "Output tokens per second, one request at a time, from the same runs as the \
                         latency cells. scratchy has no batched decode yet (#1298), so the page \
                         compares no other concurrency."
                    }
                }
                Tile {
                    Layer { level: 1,
                        Stack { gap: 6,
                            for b in &blocks { {b} }
                            {closing_notes(run.cells.iter().filter(|c| c.metric == Metric::TokS), &run.notes.throughput)}
                        }
                    }
                }
            }
        }
    }
}

/// One start run as the phases table lists it.
struct PhaseRow {
    scenario: &'static str,
    server: &'static str,
    run: usize,
    total: f64,
    phases: Phases,
}

/// A run's phases as the table writes them. The staged start downloads its weights before its
/// clock starts, so that phase is marked as outside it.
fn phase_text(r: &PhaseRow) -> String {
    let outside = r.scenario == Scenario::ImageStaged.label();
    (r.phases.named().iter())
        .map(|&(n, v)| match (n, outside) {
            ("weights", true) => format!("weights {} (before the clock)", thousands_f(v, 1)),
            _ => format!("{n} {}", thousands_f(v, 1)),
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// A start run's image, as the page says it: pulled cold, or found on the node.
fn image_text(p: &Phases) -> &'static str {
    Pull::of(p.image_cached).label()
}

/// A scenario metric's section (start time, image size, memory): per model, bars by scenario and
/// the table; for start time, each side's phases too. Nothing when the run has no such cell.
fn scenario_section(
    run: &Run,
    metric: Metric,
    id: &str,
    heading: &str,
    intro: &str,
    notes: &[String],
) -> Element {
    let cs: Vec<&Cell> = run.cells.iter().filter(|c| c.metric == metric).collect();
    if cs.is_empty() {
        return rsx! {};
    }
    let blocks: Vec<Element> = models(run)
        .into_iter()
        .filter_map(|m| {
            let mine: Vec<&Cell> = cs.iter().copied().filter(|c| c.model == m).collect();
            if mine.is_empty() {
                return None;
            }
            // One bar per cell: every run behind a start cell had its image pull, so its mean is one kind of start.
            let groups: Vec<(String, f64, f64)> = (mine.iter())
                .map(|c| (setup(c).unwrap_or_else(|| DASH.to_string()), c.scratchy, c.vllm))
                .collect();
            let phases: Vec<PhaseRow> = (mine.iter())
                .filter_map(|c| Some((c, c.phases.as_ref()?)))
                .flat_map(|(c, p)| {
                    let scenario = c.scenario.map_or(DASH, Scenario::label);
                    let rows = |server: &'static str, reps: &[f64], runs: &[Phases]| -> Vec<PhaseRow> {
                        (reps.iter().zip(runs).enumerate())
                            .map(|(n, (t, ph))| PhaseRow { scenario, server, run: n + 1, total: *t, phases: ph.clone() })
                            .collect()
                    };
                    let mut out = rows(VLLM, &c.reps.vllm, &p.vllm);
                    out.extend(rows(SCRATCHY, &c.reps.scratchy, &p.scratchy));
                    out
                })
                .collect();
            Some(part(
                3,
                name(run, m),
                rsx! { "Lower is better." },
                rsx! {
                    Stack { gap: 3,
                        {bars(&groups, (&format!("{heading}, {} ({})", name(run, m), metric.unit()), "scenario", metric.unit()), &format!("{}, {} by scenario", name(run, m), metric.label()))}
                        Fold { title: "Every run",
                            {cell_table(run, &mine, "cell", false)}
                        }
                        if !phases.is_empty() {
                            Fold { title: "Phases",
                                Table { headers: headers(["scenario", "server", "run", "image", "total (s)", "phases (s)"]),
                                    for r in &phases {
                                        TableRow {
                                            TableCell { "{r.scenario}" }
                                            TableCell { "{r.server}" }
                                            TableCell { "{r.run}" }
                                            TableCell { "{image_text(&r.phases)}" }
                                            TableCell { "{thousands_f(r.total, 1)}" }
                                            TableCell {
                                                {phase_text(r)}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
            ))
        })
        .collect();
    rsx! {
        Section { id: "{id}", level: 2,
            Stack { gap: 4,
                Heading { "{heading}" }
                p { "{intro}" }
                Tile {
                    Layer { level: 1,
                        Stack { gap: 6,
                            for b in &blocks { {b} }
                            {closing_notes(cs.iter().copied(), notes)}
                        }
                    }
                }
            }
        }
    }
}

/// Coherence per model, and the levers still open.
fn accuracy_and_levers(run: &Run) -> Element {
    rsx! {
        Section { id: "accuracy", level: 2,
            Stack { gap: 4,
                Heading { "Accuracy" }
                p {
                    "For context, not a benchmark: how many of five prompts give scratchy's first \
                     eight greedy tokens equal to vLLM's, or differ only where vLLM's top two \
                     candidates are within 1 nat."
                }
                Table { headers: headers(["model", "checkpoint", "quant", "coherence", "scratchy binary"]),
                    for m in &run.models {
                        TableRow {
                            TableCell { "{m.name} " code { "{m.model}" } }
                            TableCell {
                                a { href: "https://huggingface.co/{m.checkpoint}/tree/{m.revision}",
                                    "{m.checkpoint}@{&m.revision[..m.revision.len().min(8)]}"
                                }
                            }
                            TableCell { "{m.quant}" }
                            TableCell { "{m.coherence.as_deref().unwrap_or(DASH)}" }
                            TableCell {
                                match &m.binary {
                                    Some(b) => rsx! {
                                        span { title: "sha256 {b.sha256}",
                                            "{thousands_f(b.size_bytes as f64 / 1e6, 1)} MB"
                                        }
                                    },
                                    None => rsx! { "{DASH}" },
                                }
                            }
                        }
                    }
                }
                if !run.levers.is_empty() || !run.notes.levers.is_empty() {
                    Section { level: 3,
                        Stack { gap: 3,
                            Heading { "Open levers" }
                            if !run.levers.is_empty() {
                                Table { headers: headers(["lever", "open work"]),
                                    for l in &run.levers {
                                        TableRow { TableCell { "{l.lever}" } TableCell { "{l.work}" } }
                                    }
                                }
                            }
                            for n in &run.notes.levers { p { "{n}" } }
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------- tiles, about

/// The headline tiles, one per model: TTFT at the shortest prompt, TPOT there, the staged start
/// time from a cold pull (a fresh node) and the compressed image, each where the run has it.
fn tiles(run: &Run) -> Element {
    let shortest = contexts(run).into_iter().next();
    let out: Vec<Element> = models(run)
        .into_iter()
        .flat_map(|m| {
            let at = shortest.clone();
            [
                cell(run, m, Metric::Ttft, at.as_deref(), None, None),
                cell(run, m, Metric::Tpot, at.as_deref(), None, None),
                cell(
                    run,
                    m,
                    Metric::Start,
                    None,
                    Some(Scenario::ImageStaged),
                    Some(Pull::Cold),
                ),
                cell(
                    run,
                    m,
                    Metric::Image,
                    None,
                    Some(Scenario::Compressed),
                    None,
                ),
            ]
            .into_iter()
            .flatten()
            .filter(|c| c.ratio().is_finite())
            .map(|c| tile(run, c))
            .collect::<Vec<_>>()
        })
        .collect();
    rsx! {
        div { style: "display: flex; flex-wrap: wrap; gap: 1rem",
            for t in out { {t} }
        }
    }
}

fn tile(run: &Run, c: &Cell) -> Element {
    let r = c.ratio();
    let colour = if r > 1.0 + NOISE {
        "var(--cds-support-success)"
    } else if r < 1.0 - NOISE {
        "var(--cds-support-error)"
    } else {
        "var(--cds-text-secondary)"
    };
    let at = c
        .context
        .as_deref()
        .map(|k| context_label(run, k))
        .or_else(|| setup(c))
        .unwrap_or_default();
    rsx! {
        Tile { style: "flex: 1 1 13rem; min-width: 13rem",
            Stack { gap: 2,
                div { style: "font-size: 0.75rem; color: var(--cds-text-secondary)", "{name(run, &c.model)} · {c.metric.short()} · {at}" }
                div { style: "font-size: 1.875rem; font-weight: 600; letter-spacing: -0.01em", "{ratio_text(c)}" }
                div { style: "font-size: 0.75rem; line-height: 1.45; color: {colour}",
                    "scratchy {fmt(c.metric, c.scratchy)} · vLLM {fmt(c.metric, c.vllm)}"
                }
                if let Some(p) = &c.phases {
                    div { style: "font-size: 0.75rem; line-height: 1.45; color: var(--cds-text-secondary)",
                        "{start_runs(c, p)}"
                    }
                }
                if c.carried.is_some() {
                    div { style: "font-size: 0.75rem; color: var(--cds-text-secondary)", "carried from an earlier run" }
                }
            }
        }
    }
}

/// A start cell's runs, each with its image: "vLLM 249.2 s cold pull, 173.5 s cached · scratchy
/// 26.2 s cold pull, 25.0 s cold pull".
fn start_runs(c: &Cell, p: &data::SidePhases) -> String {
    let side = |name: &str, reps: &[f64], runs: &[Phases]| {
        let runs: Vec<String> = (reps.iter().zip(runs))
            .map(|(t, ph)| format!("{} s {}", thousands_f(*t, 1), image_text(ph)))
            .collect();
        format!("{name} {}", runs.join(", "))
    };
    format!(
        "{} · {}",
        side(VLLM, &c.reps.vllm, &p.vllm),
        side(SCRATCHY, &c.reps.scratchy, &p.scratchy)
    )
}

/// The about fold: how the numbers were measured, and every run the page has had.
fn about(runs: &[(PathBuf, Run)]) -> Element {
    rsx! {
        Fold { title: "About these numbers",
            Stack { gap: 4,
                p {
                    "Both servers run on the same GPU, in the same pod, one after the other, load \
                     the same pinned checkpoint with an fp8 KV cache and an 8,192-token context, \
                     and are driven by the same client at temperature 0. A cell tagged "
                    strong { "carried" } " was not measured by its run: hover it for where its \
                     values come from. Each run's gzipped JSON, with both servers' provenance, is \
                     linked below."
                }
                Table { headers: headers(["run", "scratchy", "vLLM", "harnesses", "data"]),
                    for (file, r) in runs.iter().rev() {
                        TableRow {
                            TableCell { "{r.date}" }
                            TableCell {
                                a { href: "{REPO}/commit/{r.scratchy.commit.clone().unwrap_or_default()}",
                                    code { "{r.scratchy.sha8()}" }
                                }
                            }
                            TableCell { "{r.vllm.version.as_deref().unwrap_or(DASH)}" }
                            TableCell { "{r.scratchy.harness} · {r.vllm.harness}" }
                            TableCell {
                                if let Some(n) = file.file_name() {
                                    a { href: "{DATA}/{n.to_string_lossy()}", "json.gz" }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------- build

pub fn build(site: &Site, assets: &Published) -> Result<String, String> {
    let runs = load(site)?;
    let mut sections: Vec<chrome::Nav> = Vec::new();
    let body = match runs.last() {
        None => rsx! {
            p {
                "No runs published yet. Copy a run's JSON, gzipped, into "
                code { "{DATA}/" } " on the site branch."
            }
        },
        Some((_, run)) => {
            let has = |m: Metric| run.cells.iter().any(|c| c.metric == m);
            for (id, label, shown) in [
                ("glance", "At a glance", true),
                ("latency", "Latency", has(Metric::Ttft) || has(Metric::Tpot)),
                ("throughput", "Throughput", has(Metric::TokS)),
                ("start", "Start time", has(Metric::Start)),
                ("image", "Image size", has(Metric::Image)),
                ("memory", "Memory", has(Metric::PeakGpu)),
                ("accuracy", "Accuracy", true),
            ] {
                if shown {
                    sections.push(chrome::Nav {
                        href: format!("#{id}"),
                        label: label.to_string(),
                        nested: Vec::new(),
                    });
                }
            }
            let missing: Vec<&str> = [
                (Metric::Start, "start time"),
                (Metric::Image, "image size"),
                (Metric::PeakGpu, "peak GPU memory"),
            ]
            .into_iter()
            .filter(|(m, _)| !has(*m))
            .map(|(_, l)| l)
            .collect();
            let names = (models(run).into_iter())
                .map(|m| name(run, m))
                .collect::<Vec<_>>()
                .join(", ");
            let concs = (concurrencies(run).iter())
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            rsx! {
                Stack { gap: 4,
                    p {
                        "scratchy's CUDA backend against vLLM {run.vllm.version.as_deref().unwrap_or(DASH)} \
                         on one {run.gpu}: {names}, from the run of {run.date} — scratchy at "
                        a { href: "{REPO}/commit/{run.scratchy.commit.clone().unwrap_or_default()}", code { "{run.scratchy.sha8()}" } }
                        if let Some(since) = &run.since { " ({since} in)" }
                        if run.schema == 2 {
                            ". The matrix runs {concs} requests in flight at once, by prompt length."
                        } else {
                            ". " strong { "{ONE_AT_A_TIME}." }
                            " The head-to-head is one request at a time."
                        }
                    }
                    if !missing.is_empty() {
                        p { "Not in this run yet: {missing.join(\", \")}." }
                    }
                    {tiles(run)}
                }
                {glance(run)}
                {latency(run)}
                {throughput(run)}
                {scenario_section(run, Metric::Start, "start", "Start time", "From an empty pod to the answer to \"What is the capital of France?\", per scenario. Each bar compares starts whose image pull was the same on both servers: a cold pull (the node downloaded the engine's image) against a cold pull, or an image already on the node against the same. A scenario where the two servers' pulls differed has no bar. The phases fold says where the time went.", &run.notes.start)}
                {scenario_section(run, Metric::Image, "image", "Image size", "Each server's container image, amd64.", &[])}
                {scenario_section(run, Metric::PeakGpu, "memory", "Memory", if run.cells.iter().any(|c| c.scenario == Some(Scenario::KvMatched)) {
                    "Peak GPU memory, sampled every 200 ms from before the server starts to after it stops. vLLM reserves most of the GPU by default, so it also runs with its KV cache cut to one 8,192-token request."
                } else {
                    "Peak GPU memory, sampled every 200 ms from before the server starts to after it stops."
                }, &run.notes.memory)}
                {accuracy_and_levers(run)}
            }
        }
    };
    let page = rsx! {
        {chrome::header(Root(0), Some(Tab::Performance))}
        {chrome::perf_side_nav(Root(0), "cuda.html", &sections)}
        Content {
            Stack { gap: 6,
                Heading { "CUDA performance" }
                {body}
                {about(&runs)}
            }
        }
        script { dangerous_inner_html: crate::charts::CHARTS_JS }
    };
    let html = chrome::document(
        Head {
            assets,
            title: "CUDA performance — scratchy",
            description: Some(
                "scratchy's CUDA backend against vLLM on one H100: latency, throughput, start time, \
                 image size and memory, per run.",
            ),
            og: None,
            root: Root(0),
            libraries: &[Library::CarbonCharts],
            chart_data: None,
        },
        page,
    )?;
    let out = site.out.join("cuda.html");
    fs::write(&out, html).map_err(|e| format!("{}: {e}", out.display()))?;
    if !runs.is_empty() {
        let dest = site.out.join(DATA);
        fs::create_dir_all(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        for (file, _) in &runs {
            fs::copy(file, dest.join(file.file_name().unwrap_or_default()))
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
    }
    Ok(format!(
        "cuda page: {} runs -> {}",
        runs.len(),
        out.display()
    ))
}

#[cfg(test)]
mod tests;
