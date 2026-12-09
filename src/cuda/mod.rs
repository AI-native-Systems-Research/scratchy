//! cuda.html, from data/cuda/*.json.gz.
//!
//! Each data file is one run of scratchy's CUDA backend against vLLM on one H100, named
//! <date>-<sha8>.json.gz for the day of the run and the commit scratchy ran. The page charts the
//! latest run and lists every one in its about table, the way spyre.html does its sweeps.
//!
//! scratchy serves one request at a time today (#1298) and vLLM batches, so every cell is one
//! request at a time; what batching would add is a line under the open levers.

mod data;
pub mod import;

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use dioxus::prelude::*;

use crate::carbon::{
    Fold, Heading, Layer, Section, Stack, Table, TableCell, TableRow, Tile, headers, part,
};
use crate::charts::{
    BarPoint, NOISE, RatioSquare, TableAxes, Tip, colour, glance_maps, glance_mini, grouped_bars,
    verdict,
};
use crate::chrome::{self, Content, Head, Library, Published, REPO, Root, Tab};
use crate::{DASH, Site, datafile, thousands_f};
pub use data::Run;
use data::{Cell, Metric, Phases, Pull, Scenario};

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

/// What is wrong inside one run, beyond what its types refuse: every cell at a model and prompt
/// length the run has, measured on both sides, once; each headline its runs' mean; a start
/// headline its phases' sum, and every run behind a start cell the cell's image pull.
pub fn problems(run: &Run) -> Vec<String> {
    let mut out = Vec::new();
    if run.schema != 1 {
        out.push(format!("schema {} is not 1", run.schema));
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
        if !(c.vllm.is_finite() && c.vllm > 0.0 && c.scratchy.is_finite() && c.scratchy > 0.0) {
            out.push(format!("{at}: both values must be measured and above 0"));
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
        if !seen.insert((&c.model, c.metric, &c.context, c.scenario, c.pull)) {
            out.push(format!("{at} is in the run twice"));
        }
        for (side, headline, reps) in [
            ("vllm", c.vllm, &c.reps.vllm),
            ("scratchy", c.scratchy, &c.reps.scratchy),
        ] {
            if reps.is_empty() || reps.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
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

/// A cell's place, as an error or a tooltip names it.
fn cell_name(c: &Cell) -> String {
    let at = c
        .context
        .clone()
        .or_else(|| setup(c))
        .unwrap_or_else(|| DASH.to_string());
    format!("{} {} at {at}", c.model, c.metric.short())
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
    })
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
    if (1.0 - NOISE..=1.0 + NOISE).contains(&r) {
        format!("×{r:.2}, within noise")
    } else if r > 1.0 {
        format!("×{r:.2} scratchy")
    } else {
        format!("×{:.2} vLLM", 1.0 / r)
    }
}

/// The cells where vLLM is ahead past the noise.
fn vllm_leads(run: &Run) -> Vec<&Cell> {
    (run.cells.iter())
        .filter(|c| c.ratio() < 1.0 - NOISE)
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

/// Every cell of a list as a table: where, both values with every run, the ratio, the source.
fn cell_table(run: &Run, cs: &[&Cell], first: &str) -> Element {
    let at = |c: &Cell| {
        c.context
            .as_deref()
            .map(|k| context_label(run, k))
            .or_else(|| setup(c))
            .unwrap_or_else(|| DASH.to_string())
    };
    let runs = |m: Metric, xs: &[f64]| {
        xs.iter()
            .map(|x| fmt(m, *x))
            .collect::<Vec<_>>()
            .join(" · ")
    };
    rsx! {
        Table { headers: headers([first, "vLLM", "scratchy", "vLLM runs", "scratchy runs", "×", "source"]),
            for c in cs {
                TableRow {
                    TableCell { "{c.metric.short()} {at(c)}" }
                    TableCell { "{fmt(c.metric, c.vllm)}" }
                    TableCell { "{fmt(c.metric, c.scratchy)}" }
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

/// The heat maps, one request at a time: per model a grid of its latency and throughput cells, the
/// prompt lengths across, colour how many times better scratchy is.
fn glance(run: &Run) -> Element {
    let contexts = contexts(run);
    let metrics = [Metric::Ttft, Metric::Tpot, Metric::TokS];
    let mini = |model: &str| {
        let grid = TableAxes {
            across: ("prompt", contexts.clone()),
            down: (
                "metric",
                metrics.iter().map(|m| m.short().to_string()).collect(),
            ),
        };
        let squares = (metrics.iter())
            .flat_map(|&m| {
                contexts.iter().map(move |k| {
                    let c = cell(run, model, m, Some(k), None, None);
                    // A cell a side failed to produce a number for has no ratio to
                    // verdict on: the square is blank and the tip says "not measured".
                    let v = c
                        .filter(|c| c.ratio().is_finite())
                        .map(|c| verdict(m.short(), c.ratio(), SCRATCHY, VLLM));
                    RatioSquare {
                        across: k.clone(),
                        down: m.short().to_string(),
                        ratio: c.map(Cell::ratio).filter(|r| r.is_finite()),
                        highlight: false,
                        tip: Some(Tip {
                            head: v
                                .as_ref()
                                .map_or_else(|| "not measured".to_string(), |v| v.text.clone()),
                            tag: v.and_then(|v| v.tag),
                            accuracy: None,
                            rows: vec![
                                ("Model", name(run, model).to_string()),
                                ("GPU", run.gpu.clone()),
                                ("Workload", format!("{k} tokens, one request")),
                                (
                                    SCRATCHY,
                                    c.map_or_else(|| DASH.to_string(), |c| fmt(m, c.scratchy)),
                                ),
                                (VLLM, c.map_or_else(|| DASH.to_string(), |c| fmt(m, c.vllm))),
                            ],
                        }),
                    }
                })
            })
            .collect();
        glance_mini(
            grid,
            squares,
            "scratchy/vLLM".to_string(),
            "one request",
            "no ratios",
            &format!("{}, one request at a time", name(run, model)),
        )
    };
    let leads = vllm_leads(run);
    let names: Vec<&str> = models(run).into_iter().map(|m| name(run, m)).collect();
    // The glance hands a column back by its name; every name is one of the run's models.
    let stem = |shown: &str| {
        (run.models.iter())
            .find(|m| m.name == shown)
            .map_or("", |m| m.model.as_str())
    };
    rsx! {
        Section { id: "glance", level: 2,
            Stack { gap: 4,
                Heading { "At a glance" }
                p { style: "contain: inline-size",
                    "One grid per model, one request at a time: rows are time to first token, time \
                     per output token and tokens per second, columns the prompt length in random \
                     tokens. Colour is how many times better \
                     scratchy is than vLLM: blue scratchy ahead, red vLLM ahead, the middle step \
                     within noise. A striped square is a cell this run did not measure."
                }
                if !leads.is_empty() {
                    p {
                        strong { "Where vLLM leads: " }
                        for (i, c) in leads.iter().enumerate() {
                            if i > 0 { "; " }
                            "{name(run, &c.model)} {c.metric.short()} at {context_label(run, c.context.as_deref().unwrap_or(DASH))}, \
                             {fmt(c.metric, c.vllm)} against scratchy's {fmt(c.metric, c.scratchy)}"
                        }
                        "."
                    }
                }
                Tile { style: "width: fit-content; max-width: 100%",
                    {glance_maps(&[run.gpu.as_str()], &names, "minmax(0, 11.5rem)", true, |_, shown| mini(stem(shown)))}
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
                .filter(|c| c.model == m && matches!(c.metric, Metric::Ttft | Metric::Tpot))
                .collect();
            if cs.is_empty() {
                return None;
            }
            let groups = |metric: Metric| -> Vec<(String, f64, f64)> {
                (contexts(run).iter())
                    .filter_map(|k| cell(run, m, metric, Some(k), None, None))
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
                rsx! { "One request at a time; lower is better." },
                rsx! {
                    Stack { gap: 3,
                        if !ttft.is_empty() {
                            {bars(&ttft, (&format!("Time to first token, {} (ms)", name(run, m)), "prompt", "TTFT ms"), &format!("{}, time to first token by prompt, scratchy against vLLM", name(run, m)))}
                        }
                        if !tpot.is_empty() {
                            {bars(&tpot, (&format!("Time per output token, {} (ms)", name(run, m)), "prompt", "TPOT ms"), &format!("{}, time per output token by prompt, scratchy against vLLM", name(run, m)))}
                        }
                        Fold { title: "Every run",
                            {cell_table(run, &cs, "cell")}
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
                p {
                    "Mean time to first token (TTFT) and mean time per output token (TPOT), 2 \
                     warm-ups then 10 requests per run, a fresh server per run, 128 output tokens."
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
                .filter(|c| c.model == m && c.metric == Metric::TokS)
                .collect();
            if cs.is_empty() {
                return None;
            }
            let groups: Vec<(String, f64, f64)> = (contexts(run).iter())
                .filter_map(|k| cell(run, m, Metric::TokS, Some(k), None, None))
                .map(|c| {
                    let k = c.context.as_deref().unwrap_or_default();
                    (context_label(run, k), c.scratchy, c.vllm)
                })
                .collect();
            Some(part(
                3,
                name(run, m),
                rsx! { "One request at a time; higher is better." },
                rsx! {
                    Stack { gap: 3,
                        {bars(&groups, (&format!("Throughput, {} (tok/s)", name(run, m)), "prompt", "tok/s"), &format!("{}, tokens per second by prompt, scratchy against vLLM", name(run, m)))}
                        Fold { title: "Every run",
                            {cell_table(run, &cs, "cell")}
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
                p {
                    "Output tokens per second, one request at a time, from the same runs as the \
                     latency cells. scratchy has no batched decode yet (#1298), so the page \
                     compares no other concurrency."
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
                            {cell_table(run, &mine, "cell")}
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
            rsx! {
                Stack { gap: 4,
                    p {
                        "scratchy's CUDA backend against vLLM {run.vllm.version.as_deref().unwrap_or(DASH)} \
                         on one {run.gpu}: {names}, from the run of {run.date} — scratchy at "
                        a { href: "{REPO}/commit/{run.scratchy.commit.clone().unwrap_or_default()}", code { "{run.scratchy.sha8()}" } }
                        if let Some(since) = &run.since { " ({since} in)" }
                        ". " strong { "{ONE_AT_A_TIME}." }
                        " The head-to-head is one request at a time."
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
