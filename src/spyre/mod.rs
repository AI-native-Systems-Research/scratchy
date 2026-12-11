//! spyre.html, from data/spyre/*.json.gz.
//!
//! Each data file is one A/B sweep of the two Spyre stacks — torch-spyre and
//! scratchy (its Spyre path) — named <date>-<sha8>.json.gz for the
//! day of the sweep and the commit scratchy's side ran. The page charts the
//! latest sweep and lists every one in its about table, the way metal.html
//! charts every run of its bench script.

mod data;
pub mod import;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use dioxus::prelude::*;

use crate::carbon::{
    Fold, Heading, Section, Stack, Table, TableCell, TableRow, Tile, headers, part,
};
use crate::charts::{
    BarPoint, Lead, LoadRow, NOISE, Side, SparkAxes, Step, Tip, colour, grouped_bars, highlight,
    sparkline, verdict_for,
};
use crate::chrome::{self, Content, Head, Library, Published, REPO, Root, Tab};
use crate::summary_map::{MapRow, MapSquare, SummaryMap};
use crate::{DASH, Site, datafile, thousands_f};
use data::{Cell, Dtype, Metric, Notes, Progress, Provenance, Solo, Sweep, Verdict};

/// The sweep files, relative to the site's root; copied to the same place under
/// _site/, where the about table links to each.
pub const DATA: &str = "data/spyre";

/// The progress files, relative to the site's root: one per perf PR, landed on
/// the site branch beside it, named for its number. Copied to the same place under _site/. The
/// directory is absent until the first perf PR lands one; the page then has
/// no Progress section, which is not an error.
pub const PROGRESS: &str = "data/spyre/progress";

/// The two stacks, as every chart's sides: scratchy is scratchy's
/// Spyre path, torch-spyre the torch backend it is measured against.
const SCRATCHY: Side = Side {
    line: "scratchy",
    fill: "scratchy ahead",
};
const TORCH: Side = Side {
    line: "torch-spyre",
    fill: "torch-spyre ahead",
};

// --------------------------------------------------------------------- load

/// Every sweep file, checked. Fails naming each bad file, so one build
/// reports all of them rather than the first.
fn load(site: &Site) -> Result<Vec<(PathBuf, Sweep)>, String> {
    let dir = site.root.join(DATA);
    let listed = datafile::list(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (mut sweeps, mut errors) = (Vec::new(), Vec::new());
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
        let text = match datafile::read_json_gz(&f) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let sweep: Sweep = match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let want = datafile::named(&format!("{}-{}", sweep.date, sweep.triton_scratchy.sha8()));
        if name != want {
            errors.push(format!(
                "{name}: name it {want} ({})",
                datafile::named("<date>-<scratchy sha8>")
            ));
        }
        errors.extend(problems(&sweep).into_iter().map(|e| format!("{name}: {e}")));
        sweeps.push((f, sweep));
    }
    if errors.is_empty() {
        Ok(sweeps)
    } else {
        Err(errors
            .iter()
            .map(|e| format!("spyre page: {e}"))
            .collect::<Vec<_>>()
            .join("\n"))
    }
}

/// What is wrong inside one sweep, beyond what its types refuse: every cell
/// at a bucket the sweep has, measured on both sides, once; the target at a
/// cell that is there.
fn problems(sweep: &Sweep) -> Vec<String> {
    let mut out = Vec::new();
    if sweep.schema != 1 {
        out.push(format!("schema {} is not 1", sweep.schema));
    }
    if sweep.triton_scratchy.commit.is_none() {
        out.push("triton_scratchy.commit is missing (the commit scratchy's side ran)".to_string());
    }
    let mut seen = BTreeSet::new();
    for c in &sweep.cells {
        let at = format!(
            "{} {} {} conc {} at {}",
            Row::of(c).label(),
            c.dtype.label(),
            c.metric.short(),
            c.conc,
            c.context.as_deref().unwrap_or(DASH)
        );
        if let Some(bucket) = c
            .context
            .as_deref()
            .filter(|k| !sweep.contexts.contains_key(*k))
        {
            out.push(format!("cell context {bucket} is not one of the sweep's"));
        }
        if !(c.torch.is_finite() && c.torch > 0.0 && c.scratchy.is_finite() && c.scratchy > 0.0) {
            out.push(format!("{at}: both values must be measured and above 0"));
        }
        if !seen.insert((Row::of(c), c.dtype, c.metric, c.conc, c.context.clone())) {
            out.push(format!("{at} is in the sweep twice"));
        }
    }
    let mut reasoned = BTreeSet::new();
    for s in &sweep.solo {
        let row = Row {
            model: s.model.clone(),
            tp: s.tp,
        };
        let at = format!(
            "{} {} {} conc {} at {} (scratchy only)",
            row.label(),
            s.dtype.label(),
            s.metric.short(),
            s.conc,
            s.context
        );
        if !sweep.contexts.contains_key(&s.context) {
            out.push(format!(
                "{at}: context {} is not one of the sweep's",
                s.context
            ));
        }
        let stem = s.stem();
        if sweep.torch_absent.contains_key(&stem) {
            reasoned.insert(stem);
        } else {
            out.push(format!(
                "{at}: torch_absent has no reason for {stem}, so the page cannot say why torch-spyre has no value"
            ));
        }
        if !seen.insert((row, s.dtype, s.metric, s.conc, Some(s.context.clone()))) {
            out.push(format!(
                "{at} is in the sweep twice, or also as a compared cell"
            ));
        }
    }
    for (stem, why) in &sweep.torch_absent {
        if why.trim().is_empty() {
            out.push(format!("torch_absent {stem}: the reason is empty"));
        }
        if !reasoned.contains(stem) {
            out.push(format!(
                "torch_absent {stem}: no scratchy-only cell of that stem is in solo"
            ));
        }
    }
    if let Some(t) = &sweep.target
        && cell(
            sweep,
            &Row {
                model: t.model.clone(),
                tp: t.tp,
            },
            t.dtype,
            t.metric,
            t.conc,
            &t.context,
        )
        .is_none()
    {
        out.push(format!(
            "target {}: no cell at {} {} {} conc {} at {}",
            t.label,
            Row {
                model: t.model.clone(),
                tp: t.tp
            }
            .label(),
            t.dtype.label(),
            t.metric.short(),
            t.conc,
            t.context
        ));
    }
    out
}

/// Every progress file, checked the way sweeps are. Fails naming each bad
/// file, so one build reports all of them rather than the first. Ordered by
/// merge date, then PR number: the order their values supersede each other.
fn load_progress(site: &Site) -> Result<Vec<(PathBuf, Progress)>, String> {
    let dir = site.root.join(PROGRESS);
    // No directory yet: no perf PR has shipped a progress file, so the page
    // has no Progress section. Not an error.
    let Ok(listed) = datafile::list(&dir) else {
        return Ok(Vec::new());
    };
    let (mut out, mut errors) = (Vec::new(), Vec::new());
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
        let text = match datafile::read_json_gz(&f) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let progress: Progress = match serde_json::from_str(&text) {
            Ok(p) => p,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let want = datafile::named(&progress.pr.to_string());
        if name != want {
            errors.push(format!("{name}: name it {want} (the PR's number)"));
        }
        errors.extend(
            progress_problems(&progress)
                .into_iter()
                .map(|e| format!("{name}: {e}")),
        );
        out.push((f, progress));
    }
    if errors.is_empty() {
        out.sort_by(|a, b| (&a.1.merged, a.1.pr).cmp(&(&b.1.merged, b.1.pr)));
        Ok(out)
    } else {
        Err(errors
            .iter()
            .map(|e| format!("spyre page: {e}"))
            .collect::<Vec<_>>()
            .join("\n"))
    }
}

/// What is wrong inside one progress entry, beyond what its types refuse:
/// schema 1, full-sha head and base, a date merged, text where a line of it
/// is owed, at least two runs a side of equal count whose last run is each
/// headline (so a headline can never cherry-pick a rep), every value
/// measured and above 0, and no cell twice.
fn progress_problems(p: &Progress) -> Vec<String> {
    let mut out = Vec::new();
    if p.schema != 1 {
        out.push(format!("schema {} is not 1", p.schema));
    }
    for (what, s) in [("head", &p.head), ("base", &p.base)] {
        if !(s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())) {
            out.push(format!("{what} {s} is not a full commit sha"));
        }
    }
    if !is_date(&p.merged) {
        out.push(format!("merged {} is not a date (YYYY-MM-DD)", p.merged));
    }
    for (what, s) in [
        ("title", &p.title),
        ("pod", &p.pod),
        ("harness", &p.harness),
    ] {
        if s.trim().is_empty() {
            out.push(format!("{what} is empty"));
        }
    }
    if p.cells.is_empty() {
        out.push("no cells: the entry measures nothing".to_string());
    }
    let mut seen = BTreeSet::new();
    for c in &p.cells {
        let at = format!(
            "{} {} {} conc {} at {}",
            c.model,
            c.dtype.label(),
            c.metric.short(),
            c.conc,
            c.context
        );
        if !seen.insert((&c.model, c.dtype, c.metric, c.conc, &c.context)) {
            out.push(format!("{at} is in the entry twice"));
        }
        for (side, headline, runs) in [("main", c.main, &c.reps.main), ("pr", c.pr, &c.reps.pr)] {
            if !(headline.is_finite() && headline > 0.0) {
                out.push(format!("{at}: {side} must be measured and above 0"));
            }
            if runs.len() < 2 {
                out.push(format!(
                    "{at}: {side} has {} run(s); a cell needs at least two a side",
                    runs.len()
                ));
            }
            if let Some(last) = runs.last()
                && *last != headline
            {
                out.push(format!(
                    "{at}: {side} headline {headline} is not its last run ({last})"
                ));
            }
            for v in runs {
                if !(v.is_finite() && *v > 0.0) {
                    out.push(format!("{at}: a {side} run is {v}, not a measurement"));
                }
            }
        }
        if c.reps.main.len() != c.reps.pr.len() {
            out.push(format!(
                "{at}: {} main run(s) against {} pr run(s); the sides must match",
                c.reps.main.len(),
                c.reps.pr.len()
            ));
        }
    }
    out
}

/// "2026-10-21": a day, as the page orders entries by.
fn is_date(s: &str) -> bool {
    s.len() == 10
        && s.as_bytes()[4] == b'-'
        && s.as_bytes()[7] == b'-'
        && s[..4].bytes().all(|b| b.is_ascii_digit())
        && s[5..7].bytes().all(|b| b.is_ascii_digit())
        && s[8..].bytes().all(|b| b.is_ascii_digit())
}

// ---------------------------------------------------------------- accessors

/// One row of the sweep's matrix: a model at a tensor-parallel degree. tp/1
/// is the model whole on one card; a sharded row is the same model served
/// across that many cards, both stacks.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    model: String,
    tp: u32,
}

impl Row {
    /// The row a cell sits in: its model at its degree.
    fn of(cell: &Cell) -> Row {
        Row {
            model: cell.model.clone(),
            tp: cell.tp,
        }
    }

    /// The name a grid or table heads the row with: the model alone at tp/1,
    /// the model with its degree above it.
    fn label(&self) -> String {
        if self.tp > 1 {
            format!("{} · tp/{}", self.model, self.tp)
        } else {
            self.model.clone()
        }
    }

    /// The short name a panel or chart title carries: the model's size, with
    /// its degree above one.
    fn size(&self) -> String {
        let base = size_name(&self.model);
        if self.tp > 1 {
            format!("{base} · tp/{}", self.tp)
        } else {
            base.to_string()
        }
    }
}

/// The models the sweep measured, each at its tensor-parallel degree, in name
/// order (granite's sizes sort with their names; a model's degrees sort
/// together after it).
fn models(sweep: &Sweep) -> Vec<Row> {
    let mut ms: Vec<Row> = sweep.cells.iter().map(Row::of).collect();
    ms.sort();
    ms.dedup();
    ms
}

/// Items as a sentence names them: "a", "a and b", "a, b and c".
fn spoken_list<T: std::fmt::Display>(items: &[T]) -> String {
    match items {
        [] => String::new(),
        [one] => one.to_string(),
        [init @ .., last] => format!(
            "{} and {last}",
            init.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The sweep's context buckets, shortest first.
fn contexts(sweep: &Sweep) -> Vec<String> {
    let mut cs: Vec<(u32, String)> = sweep
        .contexts
        .iter()
        .map(|(k, &v)| (v, k.clone()))
        .collect();
    cs.sort_by_key(|a| a.0);
    cs.into_iter().map(|(_, k)| k).collect()
}

/// A bucket's place on an axis: the prompt tokens it means.
fn tokens(sweep: &Sweep, bucket: &str) -> f64 {
    f64::from(sweep.contexts.get(bucket).copied().unwrap_or(0))
}

/// The cells at one row, dtype, metric and concurrency, shortest context
/// first; a concurrency sweep's context-less cells keep file order.
fn cells<'a>(
    sweep: &'a Sweep,
    row: &Row,
    dtype: Dtype,
    metric: Metric,
    conc: u32,
) -> Vec<&'a Cell> {
    let mut cs: Vec<&Cell> = sweep
        .cells
        .iter()
        .filter(|c| {
            c.model == row.model
                && c.tp == row.tp
                && c.dtype == dtype
                && c.metric == metric
                && c.conc == conc
        })
        .collect();
    let at = |c: &Cell| {
        c.context
            .as_deref()
            .map(|k| tokens(sweep, k))
            .unwrap_or(0.0)
    };
    cs.sort_by(|a, b| at(a).total_cmp(&at(b)));
    cs
}

/// The cell at one point of the sweep, if it has one.
fn cell<'a>(
    sweep: &'a Sweep,
    row: &Row,
    dtype: Dtype,
    metric: Metric,
    conc: u32,
    context: &str,
) -> Option<&'a Cell> {
    sweep.cells.iter().find(|c| {
        c.model == row.model
            && c.tp == row.tp
            && c.dtype == dtype
            && c.metric == metric
            && c.conc == conc
            && c.context.as_deref() == Some(context)
    })
}

/// A model's parameter size as its name gives it: "granite-3.1-2b" → "2b".
fn size_name(stem: &str) -> &str {
    stem.split('-')
        .find(|part| {
            part.strip_suffix('b')
                .is_some_and(|n| !n.is_empty() && n.parse::<f64>().is_ok())
        })
        .unwrap_or(stem)
}

/// A cell's value as the tables and tooltips write it.
fn fmt_value(metric: Metric, v: f64) -> String {
    match metric {
        Metric::Itl | Metric::TokS => thousands_f(v, 1),
        Metric::Ttft | Metric::E2el if v < 1000.0 => format!("{} ms", thousands_f(v, 0)),
        Metric::Ttft | Metric::E2el => {
            let s = v / 1000.0;
            format!("{} s", thousands_f(s, if s >= 10.0 { 1 } else { 2 }))
        }
    }
}

/// A value with its unit, as a headline writes it: "143.4 ms", "85 ms",
/// "77.2 tok/s" (a whole number without its ".0").
fn fmt_unit(metric: Metric, v: f64) -> String {
    let n = thousands_f(v, if v.fract() == 0.0 { 0 } else { 1 });
    match metric {
        Metric::Itl => format!("{n} ms"),
        Metric::TokS => format!("{n} tok/s"),
        // Already in ms or s.
        Metric::Ttft | Metric::E2el => fmt_value(metric, v),
    }
}

/// How a set of cells reads: who leads where, by each cell's verdict (a cell
/// the measurements cannot separate is a tie).
fn lead_text(cells: &[&Cell]) -> String {
    let ahead: Vec<&Cell> = cells
        .iter()
        .copied()
        .filter(|c| c.verdict() == Verdict::Ahead)
        .collect();
    let behind: Vec<&Cell> = cells
        .iter()
        .copied()
        .filter(|c| c.verdict() == Verdict::Behind)
        .collect();
    let ties = cells.len() - ahead.len() - behind.len();
    match (ahead.len(), behind.len()) {
        (0, 0) => "the two stacks are within noise at every context".to_string(),
        (n, 0) if n == cells.len() => "scratchy leads at every context".to_string(),
        (0, n) if n == cells.len() => "torch-spyre leads at every context".to_string(),
        (a, 0) => format!(
            "scratchy leads at {a} of {} contexts, {ties} a tie",
            cells.len()
        ),
        (0, b) => format!(
            "torch-spyre leads at {b} of {} contexts, {ties} a tie",
            cells.len()
        ),
        (a, b) => format!(
            "mixed: scratchy ahead at {a}, torch-spyre at {b}, {ties} a tie of {} \
             contexts",
            cells.len()
        ),
    }
}

/// scratchy's own scaling at a context: how many times slower than perfect
/// its value is there, against the base cell the metric's ideal is set by —
/// short-context ITL held flat (decode), the first real prefill cell's TTFT
/// scaled by prompt length (prefill). None before the base: the ideal says
/// nothing there.
fn perfect(sweep: &Sweep, cells: &[&Cell], at: &Cell) -> Option<f64> {
    let metric = cells.first()?.metric;
    let base = match metric {
        Metric::Itl => cells.first(),
        Metric::Ttft => cells.get(1),
        Metric::TokS | Metric::E2el => None,
    }?;
    let (bt, bv) = (tokens(sweep, base.context.as_deref()?), base.scratchy);
    let (t, v) = (tokens(sweep, at.context.as_deref()?), at.scratchy);
    if t < bt {
        return None;
    }
    Some(match metric {
        Metric::Itl => v / bv,
        _ => v / (bv * t / bt),
    })
}

/// What a section ends with: the notes on its cells, each once, then the
/// sweep's own notes for it.
fn closing_notes<'a>(
    cells: impl IntoIterator<Item = &'a Cell>,
    sweep_notes: &'a [String],
) -> Element {
    let mut seen = BTreeSet::new();
    let notes: Vec<&str> = cells
        .into_iter()
        .filter_map(|c| c.note.as_deref())
        .chain(sweep_notes.iter().map(String::as_str))
        .filter(|n| seen.insert(*n))
        .collect();
    rsx! {
        for n in notes { p { "{n}" } }
    }
}

// ------------------------------------------------------------------ charts

/// One bar chart: a bar per stack at each group, scratchy's blue first.
fn bars(
    groups: &[(String, Option<f64>, Option<f64>)],
    axes: (&str, &str, &str),
    height: &str,
    label: &str,
) -> Element {
    // scratchy's bars, then torch-spyre's, each a point a group.
    let side = |name: &'static str, torch: bool| {
        (groups.iter()).map(move |(k, t, s)| BarPoint {
            group: name,
            key: k.clone(),
            value: if torch { *t } else { *s },
        })
    };
    let data = (side(SCRATCHY.line, false))
        .chain(side(TORCH.line, true))
        .collect();
    let keys = groups.iter().map(|(k, _, _)| k.clone()).collect();
    let colours = [(SCRATCHY.line, colour("s1")), (TORCH.line, colour("s2"))];
    grouped_bars(data, keys, colours, axes, height, label)
}

/// One line pair of the scaling views: a model at one dtype, both stacks.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Series {
    model: String,
    dtype: Dtype,
}

impl Series {
    /// The series a cell belongs to.
    fn of(cell: &Cell) -> Series {
        Series {
            model: cell.model.clone(),
            dtype: cell.dtype,
        }
    }

    /// The name a grid heads the series' column or row with.
    fn label(&self) -> String {
        format!("{} {}", self.model, self.dtype.label())
    }

    /// Whether a cell is one of the series'.
    fn holds(&self, cell: &Cell) -> bool {
        cell.model == self.model && cell.dtype == self.dtype
    }
}

/// The model and dtype pairs the sweep measured, in name order, fp16 first.
fn series(sweep: &Sweep) -> Vec<Series> {
    let ss: BTreeSet<Series> = sweep.cells.iter().map(Series::of).collect();
    ss.into_iter().collect()
}

/// The tensor-parallel degrees the sweep measured, smallest first.
fn degrees(sweep: &Sweep) -> Vec<u32> {
    let ds: BTreeSet<u32> = sweep.cells.iter().map(|c| c.tp).collect();
    ds.into_iter().collect()
}

/// The heat maps' row groups and columns: [`series`] and [`degrees`], and with
/// them every series and degree only scratchy measured ([`Sweep::solo`]),
/// so a stem torch-spyre could not run still has its squares.
fn glance_axes(sweep: &Sweep) -> (Vec<Series>, Vec<u32>) {
    let mut ss: BTreeSet<Series> = series(sweep).into_iter().collect();
    ss.extend(sweep.solo.iter().map(|s| Series {
        model: s.model.clone(),
        dtype: s.dtype,
    }));
    let mut ds: BTreeSet<u32> = degrees(sweep).into_iter().collect();
    ds.extend(sweep.solo.iter().map(|s| s.tp));
    (ss.into_iter().collect(), ds.into_iter().collect())
}

/// The scratchy-only cell at one row, dtype, metric, batch and bucket,
/// with torch-spyre's reason for having no value there.
fn solo<'a>(
    sweep: &'a Sweep,
    row: &Row,
    dtype: Dtype,
    metric: Metric,
    conc: u32,
    context: &str,
) -> Option<(&'a Solo, &'a str)> {
    let s = sweep.solo.iter().find(|s| {
        s.model == row.model
            && s.tp == row.tp
            && s.dtype == dtype
            && s.metric == metric
            && s.conc == conc
            && s.context == context
    })?;
    Some((s, sweep.torch_absent.get(&s.stem())?.as_str()))
}

/// The context a scaling view that holds context still holds it at: the
/// sweep's middle bucket, a chat-length prompt between the short and the long.
fn held_context(sweep: &Sweep) -> String {
    let cs = contexts(sweep);
    cs.get(cs.len() / 2).cloned().unwrap_or_default()
}

/// The three dimensions of the sweep's matrix a scaling view runs along. Each
/// view rows its grid by one of the other two and holds the third at one value
/// ([`Along::held`]), so every line is one dimension changing alone.
#[derive(Clone, Copy)]
enum Along {
    /// Prompt length: the context buckets, a row per degree, at batch 1.
    Context,
    /// Concurrency: the batch rungs above one, a row per degree, at the held
    /// context.
    Batch,
    /// Tensor parallelism: the degrees, a row per summary-map load
    /// ([`LoadRow`]), at the held context.
    Tp,
}

impl Along {
    /// The axis caption under the lines.
    fn axis(self) -> &'static str {
        match self {
            Along::Context => "context tokens",
            Along::Batch => "batch",
            Along::Tp => "tensor-parallel degree",
        }
    }

    /// The values the view's grid of `metric` rows by: the degrees, or the
    /// batch rungs the summary map reads by `metric` ([`read_by`]).
    fn rows(self, sweep: &Sweep, metric: Metric) -> Vec<u32> {
        match self {
            Along::Context | Along::Batch => degrees(sweep),
            Along::Tp => LoadRow::rows(BATCHES)
                .into_iter()
                .filter(|&l| read_by(l) == metric)
                .map(LoadRow::users)
                .collect(),
        }
    }

    /// The view's panels, top to bottom, each its metric and title: one
    /// request's prefill and decode where the view holds or rows by one
    /// request, each request's end-to-end latency where it reaches load.
    fn panels(self) -> &'static [(Metric, &'static str)] {
        const PREFILL: (Metric, &str) = (Metric::Ttft, "Prefill: time to first token");
        const DECODE: (Metric, &str) = (Metric::Itl, "Decode: inter-token latency");
        const LOADED: (Metric, &str) = (
            Metric::E2el,
            "Under load: each request's end-to-end latency",
        );
        match self {
            Along::Context => &[PREFILL, DECODE],
            Along::Batch => &[LOADED],
            Along::Tp => &[PREFILL, DECODE, LOADED],
        }
    }

    /// A row's heading.
    fn row_label(self, row: u32) -> String {
        match self {
            Along::Context | Along::Batch => format!("tp/{row}"),
            Along::Tp => format!("batch {row}"),
        }
    }

    /// What the view holds still, as its captions say it.
    fn held(self, context: &str) -> String {
        match self {
            Along::Context => "at batch 1".to_string(),
            Along::Batch | Along::Tp => format!("at context {context}"),
        }
    }

    /// Whether a cell sits on the view's row `row`, at the value it holds.
    fn on(self, cell: &Cell, row: u32, context: &str) -> bool {
        let at_context = cell.context.as_deref() == Some(context);
        match self {
            Along::Context => cell.tp == row && cell.conc == 1,
            Along::Batch => cell.tp == row && at_context,
            Along::Tp => cell.conc == row && at_context,
        }
    }

    /// A cell's place along the axis.
    fn x(self, sweep: &Sweep, cell: &Cell) -> f64 {
        match self {
            Along::Context => tokens(sweep, cell.context.as_deref().unwrap_or("")),
            Along::Batch => f64::from(cell.conc),
            Along::Tp => f64::from(cell.tp),
        }
    }

    /// A cell's tick under the axis.
    fn tick(self, cell: &Cell) -> String {
        match self {
            Along::Context => cell.context.clone().unwrap_or_default(),
            Along::Batch => cell.conc.to_string(),
            Along::Tp => format!("tp/{}", cell.tp),
        }
    }
}

/// One sparkline of a scaling view: a series' cells on one row, in axis order,
/// and the steps the line draws through them.
struct Line<'a> {
    cells: Vec<&'a Cell>,
    steps: Vec<Step>,
}

/// The scaling small multiple: each model and dtype's cells along one
/// dimension, scratchy against torch-spyre — a column per model and dtype, a
/// row per value of a second dimension, the third held still — the gap filled
/// blue ahead and red behind. A row the sweep left unmeasured says so.
fn scaling_panel(sweep: &Sweep, metric: Metric, along: Along) -> Element {
    let axes = SparkAxes {
        better: metric.better(),
        along: along.axis(),
        value: metric.axis_title(),
        carry: false,
    };
    let context = held_context(sweep);
    let columns = series(sweep);
    let rows: Vec<(u32, Vec<Line>)> = along
        .rows(sweep, metric)
        .into_iter()
        .map(|row| {
            let lines = columns
                .iter()
                .map(|s| {
                    let mut cs: Vec<&Cell> = sweep
                        .cells
                        .iter()
                        .filter(|c| s.holds(c) && c.metric == metric && along.on(c, row, &context))
                        .collect();
                    cs.sort_by(|a, b| along.x(sweep, a).total_cmp(&along.x(sweep, b)));
                    let mut steps: Vec<Step> = cs
                        .iter()
                        .map(|c| Step {
                            x: along.x(sweep, c),
                            scratchy: Some(c.scratchy),
                            rival: Some(c.torch),
                            highlight: false,
                        })
                        .collect();
                    highlight(steps.iter_mut().map(|st| (metric.better(), st)));
                    Line { cells: cs, steps }
                })
                .collect();
            (row, lines)
        })
        .collect();
    let grid = format!(
        "display: grid; grid-template-columns: 5.5rem repeat({}, minmax(0, 14rem)); \
         column-gap: 1.5rem; row-gap: 1.25rem; align-items: start",
        columns.len()
    );
    let held = along.held(&context);
    rsx! {
        div { style: "{grid}",
            div {}
            for s in &columns {
                div { style: "text-align: center", "{s.label()}" }
            }
            for (row, lines) in &rows {
                div { "{along.row_label(*row)}" }
                if lines.iter().all(|l| l.cells.is_empty()) {
                    div { style: "grid-column: 2 / -1; font-size: 0.875rem; color: var(--cds-text-secondary)",
                        "not measured at {along.row_label(*row)}"
                    }
                } else {
                    for (line, s) in lines.iter().zip(&columns) {
                        if line.steps.len() >= 2 {
                            {sparkline(
                                &line.steps,
                                axes,
                                SCRATCHY,
                                TORCH,
                                Some(line.cells.iter().map(|c| along.tick(c)).collect()),
                                "5rem",
                                &format!(
                                    "{}, {} by {} at {}, {held}, scratchy against torch-spyre",
                                    s.label(),
                                    metric.label(),
                                    along.axis(),
                                    along.row_label(*row),
                                ),
                            )}
                        } else if let Some(only) = line.cells.first() {
                            p { style: "font-size: 0.875rem; color: var(--cds-text-secondary)",
                                "One cell only: {fmt_value(metric, only.scratchy)} against \
                                 {fmt_value(metric, only.torch)} at {along.tick(only)} — \
                                 ×{only.ratio():.2}."
                            }
                        } else {
                            p { style: "font-size: 0.875rem; color: var(--cds-text-secondary)",
                                "not measured"
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One scaling view's section: a grid per panel ([`Along::panels`]).
fn scaling_section(sweep: &Sweep, id: &str, heading: &str, along: Along, intro: &str) -> Element {
    let held = along.held(&held_context(sweep));
    rsx! {
        Section { id: "{id}", level: 2,
            Stack { gap: 4,
                Heading { "{heading}" }
                Tile {
                    Stack { gap: 4,
                        p { style: "contain: inline-size",
                            "{intro} Everything else held still, {held}. Blue fill where \
                             scratchy is ahead, red where it is behind; each fill carries \
                             its × factor."
                        }
                        for &(metric, title) in along.panels() {
                            strong { "{title}" }
                            {scaling_panel(sweep, metric, along)}
                        }
                    }
                }
            }
        }
    }
}

/// A cell's verdict as a table states it: by its 95% interval where it has
/// samples, by the noise band where it has one value a side.
fn verdict_label(c: &Cell) -> &'static str {
    match (c.verdict(), c.interval.is_some()) {
        (Verdict::Ahead, _) => "scratchy faster",
        (Verdict::Behind, _) => "torch-spyre faster",
        (Verdict::Even, _) => even_word(c),
    }
}

/// Why a cell is even, in the page's words: its interval spans ×1 where it
/// has samples, its ratio sits in the noise band where it has one value a side.
fn even_word(c: &Cell) -> &'static str {
    if c.interval.is_some() {
        "not separable"
    } else {
        "within noise"
    }
}

/// Who a cell favours, as its tooltip heads it: the same verdict its table
/// row states.
fn lead(c: &Cell) -> Lead {
    match c.verdict() {
        Verdict::Ahead => Lead::Mine,
        Verdict::Behind => Lead::Rival,
        Verdict::Even => Lead::Even(even_word(c)),
    }
}

/// One metric's table for one model: both stacks' values by context, the
/// ratio, and scratchy's own ÷ perfect scaling.
fn metric_table(sweep: &Sweep, cs: &[&Cell], first_header: &str) -> Element {
    rsx! {
        Table { headers: headers([first_header, "torch-spyre", "scratchy", "÷ perfect", "× vs torch-spyre", "95% interval", "verdict"]),
            for c in cs {
                TableRow {
                    TableCell { "{c.context.as_deref().unwrap_or(DASH)}" }
                    TableCell { "{fmt_value(c.metric, c.torch)}" }
                    TableCell { "{fmt_value(c.metric, c.scratchy)}" }
                    TableCell {
                        {
                            perfect(sweep, cs, c)
                                .map_or_else(|| DASH.to_string(), |p| format!("×{p:.2}"))
                        }
                    }
                    TableCell { "×{c.ratio():.2}" }
                    TableCell {
                        {
                            c.interval
                                .map_or_else(|| DASH.to_string(), |(lo, hi)| format!("×{lo:.2}–×{hi:.2}"))
                        }
                    }
                    TableCell { "{verdict_label(c)}" }
                }
            }
        }
    }
}

// ----------------------------------------------------------------- sections

/// The batch rungs the grids and sparklines row by: the requests a cell
/// decodes at once. Sixteen and up corrupt on this stack, so eight is the
/// cap; a rung a sweep leaves unmeasured draws striped squares (heat maps)
/// or a pending line (sparklines).
const BATCHES: [u32; 3] = [1, 4, 8];

/// The metric a summary-map row reads a cell by: TTFT and ITL with one
/// request, each request's end-to-end latency under load.
fn read_by(load: LoadRow) -> Metric {
    match load {
        LoadRow::Prefill => Metric::Ttft,
        LoadRow::Decode => Metric::Itl,
        LoadRow::EndToEnd(_) => Metric::E2el,
    }
}

/// What a summary-map row measures, under its name in its label's tooltip.
fn load_about(load: LoadRow) -> String {
    match load {
        LoadRow::Prefill => "Time to first token, one request at a time.".to_string(),
        LoadRow::Decode => "Inter-token latency, one request at a time.".to_string(),
        LoadRow::EndToEnd(u) => format!(
            "Each request's time to its last token, {} requests at once.",
            u.get()
        ),
    }
}

/// The glance's heat maps as metal.html draws its summary map: a row per
/// model and dtype, a column per tensor-parallel degree, each cell that row's
/// map at that degree — P, D, then an end-to-end row per batch rung above one
/// ([`LoadRow::rows`]) down, the context buckets across. So the whole matrix
/// is on one screen, every dimension of it along one axis.
fn glance(sweep: &Sweep) -> Element {
    let contexts = contexts(sweep);
    let (all, degrees) = glance_axes(sweep);
    let loads = LoadRow::rows(BATCHES);
    let labels: Vec<String> = all.iter().map(Series::label).collect();
    let tp_labels: Vec<String> = degrees.iter().map(|d| format!("tp/{d}")).collect();
    let mut squares = BTreeMap::new();
    for (m, s) in all.iter().enumerate() {
        for (r, &load) in loads.iter().enumerate() {
            let (metric, b) = (read_by(load), load.users());
            for (k, &tp) in degrees.iter().enumerate() {
                let row = Row {
                    model: s.model.clone(),
                    tp,
                };
                for (c, context) in contexts.iter().enumerate() {
                    let found = cell(sweep, &row, s.dtype, metric, b, context)
                        .filter(|hit| hit.ratio().is_finite());
                    // Where only scratchy measured the cell: its value, and why
                    // torch-spyre has none.
                    let alone = found
                        .is_none()
                        .then(|| solo(sweep, &row, s.dtype, metric, b, context))
                        .flatten();
                    let side = |v: fn(&Cell) -> f64| {
                        found.map_or_else(|| DASH.to_string(), |hit| fmt_unit(metric, v(hit)))
                    };
                    let scratchy_side = alone.map_or_else(
                        || side(|c| c.scratchy),
                        |(only, _)| fmt_unit(metric, only.scratchy),
                    );
                    let (ratio, head, tag) = match found {
                        Some(hit) => {
                            let v = verdict_for(
                                metric.short(),
                                hit.ratio(),
                                lead(hit),
                                SCRATCHY.line,
                                TORCH.line,
                            );
                            (Ok((hit.ratio(), TORCH.line.to_string())), v.text, v.tag)
                        }
                        None => {
                            let why = alone.map_or_else(
                                || "not measured".to_string(),
                                |(_, why)| format!("scratchy only — {why}"),
                            );
                            (Err(why.clone()), why, None)
                        }
                    };
                    squares.insert(
                        (m, r, k, c),
                        MapSquare {
                            ratio,
                            tip: Tip {
                                head,
                                tag,
                                accuracy: None,
                                rows: vec![
                                    ("Model", row.label()),
                                    ("dtype", s.dtype.label().to_string()),
                                    ("Workload", format!("{context} context @ batch {b}")),
                                    (SCRATCHY.line, scratchy_side),
                                    (TORCH.line, side(|c| c.torch)),
                                ],
                            },
                            // Hatched as a side that could not run is on metal.html.
                            hatch: alone.map(|_| "hatch-theirs"),
                        },
                    );
                }
            }
        }
    }
    let mut map = SummaryMap {
        groups: tp_labels.iter().map(|t| (t.as_str(), Vec::new())).collect(),
        columns: contexts.clone(),
        machines: labels
            .iter()
            .map(|l| {
                let rows = loads
                    .iter()
                    .map(|&load| MapRow {
                        label: load.label(),
                        name: read_by(load).label().to_string(),
                        about: load_about(load),
                    })
                    .collect();
                (l.as_str(), rows)
            })
            .collect(),
        squares,
        labelled: BTreeSet::new(),
        legend: None,
    };
    // Per model and dtype at one degree.
    map.label_blocks();
    let summary = map.render("spyre-summary-scale");
    rsx! {
        Section { id: "glance", level: 2,
            Stack { gap: 4,
                Heading { "At a glance" }
                Tile { style: "width: fit-content; min-width: min(100%, 44rem); max-width: 100%",
                    Stack { gap: 5,
                        p { style: "contain: inline-size",
                            "P and D: time to first token and inter-token latency, one \
                             request at a time. 4u and 8u: each request's end-to-end \
                             latency, 4 and 8 at once. Columns: context, short to long, \
                             per tp degree. Blue: scratchy faster; red: slower; \
                             middle: within noise. Hatched: scratchy only, \
                             torch-spyre could not run it (its tooltip says why and gives \
                             scratchy's value). Striped: not measured."
                        }
                        {summary}
                    }
                }
            }
        }
    }
}

/// One metric's section shape: its anchor, heading, axis labels, chart
/// titles, and which of the sweep's notes it ends with.
struct SectionSpec {
    id: &'static str,
    heading: &'static str,
    xlabel: &'static str,
    ylabel: &'static str,
    title: fn(&str) -> String,
    notes: fn(&Notes) -> &[String],
}

/// One metric's section, per model: a bar chart by context, then the table.
fn metric_section(
    sweep: &Sweep,
    spec: &SectionSpec,
    intro: Element,
    dtype: Dtype,
    metric: Metric,
) -> Element {
    let models = models(sweep);
    let blocks: Vec<Element> = models
        .iter()
        .filter_map(|m| {
            let cs = cells(sweep, m, dtype, metric, 1);
            if cs.is_empty() {
                return None;
            }
            let groups: Vec<(String, Option<f64>, Option<f64>)> = cs
                .iter()
                .map(|c| {
                    (
                        c.context.clone().unwrap_or_default(),
                        Some(c.torch),
                        Some(c.scratchy),
                    )
                })
                .collect();
            let lead = lead_text(&cs);
            Some(part(
                3,
                &format!("{}, {}, one request at a time", m.size(), dtype.label()),
                rsx! {
                    "{metric.label()} by context bucket (p50 where a median). {lead}. Lower is \
                     better; × vs torch-spyre and ÷ perfect are in the table."
                },
                rsx! {
                    Stack { gap: 3,
                        {bars(
                            &groups,
                            (&(spec.title)(&m.size()), spec.xlabel, spec.ylabel),
                            "220px",
                            &format!(
                                "{}, {} by context, scratchy against torch-spyre",
                                m.label(),
                                metric.label()
                            ),
                        )}
                        Fold { title: "Table view",
                            {metric_table(sweep, &cs, "context")}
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
        Section { id: "{spec.id}", level: 2,
            Stack { gap: 4,
                Heading { "{spec.heading}" }
                p { {intro} }
                Tile {
                    Stack { gap: 6,
                        for b in &blocks { {b} }
                        {closing_notes(
                            models.iter().flat_map(|m| cells(sweep, m, dtype, metric, 1)),
                            (spec.notes)(&sweep.notes),
                        )}
                    }
                }
            }
        }
    }
}

/// The decode section's shape: inter-token latency, fp16.
const DECODE: SectionSpec = SectionSpec {
    id: "decode",
    heading: "Decode",
    xlabel: "context bucket",
    ylabel: "ITL ms",
    title: |size| format!("Decode ITL, {size} (ms, lower is better)"),
    notes: |n| &n.decode,
};

/// The prefill section's shape: time to first token, fp16.
const PREFILL: SectionSpec = SectionSpec {
    id: "prefill",
    heading: "Prefill",
    xlabel: "prompt bucket",
    ylabel: "TTFT ms",
    title: |size| format!("Prefill TTFT, {size} (ms, lower is better)"),
    notes: |n| &n.prefill,
};

fn decode_section(sweep: &Sweep) -> Element {
    metric_section(
        sweep,
        &DECODE,
        rsx! {
            "Inter-token latency, fp16, one request at a time. " strong { "÷ perfect" } " is \
             scratchy's own scaling: how many times slower than holding its \
             short-context latency flat."
        },
        Dtype::Fp16,
        Metric::Itl,
    )
}

fn prefill_section(sweep: &Sweep) -> Element {
    metric_section(
        sweep,
        &PREFILL,
        rsx! {
            "Time to first token, fp16, one request at a time. " strong { "÷ perfect" } " \
             scales each model's second-shortest cell's time by prompt length; its shortest \
             sits below that base (" {DASH} ")."
        },
        Dtype::Fp16,
        Metric::Ttft,
    )
}

/// The concurrency sweeps: each request's end-to-end latency at more than one
/// request at once, one block per concurrency.
fn conc_section(sweep: &Sweep) -> Element {
    let concs: Vec<u32> = {
        let cs: BTreeSet<u32> = sweep
            .cells
            .iter()
            .map(|c| c.conc)
            .filter(|c| *c > 1)
            .collect();
        cs.into_iter().collect()
    };
    if concs.is_empty() {
        return rsx! {};
    }
    let models = models(sweep);
    let blocks: Vec<Element> = concs
        .iter()
        .filter_map(|&conc| {
            let rows: Vec<(String, Option<f64>, Option<f64>, &Cell)> = models
                .iter()
                .filter_map(|m| {
                    let cs = cells(sweep, m, Dtype::Fp16, Metric::E2el, conc);
                    let c = cs.first().copied()?;
                    Some((m.size(), Some(c.torch), Some(c.scratchy), c))
                })
                .collect();
            if rows.is_empty() {
                return None;
            }
            let groups: Vec<(String, Option<f64>, Option<f64>)> = rows
                .iter()
                .map(|(k, t, s, _)| (k.clone(), *t, *s))
                .collect();
            let lead = lead_text(&rows.iter().map(|r| r.3).collect::<Vec<_>>());
            Some(part(
                3,
                &format!("conc {conc}, fp16"),
                rsx! {
                    "Each request's end-to-end latency, from sending it to its last token, with \
                     {conc} requests at once: the median over every request of every boot, at \
                     the shortest context. {lead}. Lower is better."
                },
                rsx! {
                    Stack { gap: 3,
                        {bars(
                            &groups,
                            (
                                &format!("End-to-end latency at conc {conc} (ms, lower is better)"),
                                "model",
                                Metric::E2el.axis_title(),
                            ),
                            "220px",
                            &format!("end-to-end latency at conc {conc}, scratchy against torch-spyre"),
                        )}
                        Fold { title: "Table view",
                            Table { headers: headers(["model", "torch-spyre", "scratchy", "× vs torch-spyre", "95% interval", "verdict"]),
                                for (name, _, _, c) in &rows {
                                    TableRow {
                                        TableCell { "{name}" }
                                        TableCell { "{fmt_value(Metric::E2el, c.torch)}" }
                                        TableCell { "{fmt_value(Metric::E2el, c.scratchy)}" }
                                        TableCell { "×{c.ratio():.2}" }
                                        TableCell {
                                            {
                                                c.interval
                                                    .map_or_else(|| DASH.to_string(), |(lo, hi)| format!("×{lo:.2}–×{hi:.2}"))
                                            }
                                        }
                                        TableCell { "{verdict_label(c)}" }
                                    }
                                }
                            }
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
        Section { id: "conc", level: 2,
            Stack { gap: 4,
                Heading { "Concurrency" }
                p { "How the two stacks hold up as requests share the card." }
                Tile {
                    Stack { gap: 6,
                        for b in &blocks { {b} }
                        {closing_notes(
                            sweep.cells.iter().filter(|c| {
                                c.conc > 1 && c.dtype == Dtype::Fp16 && c.metric == Metric::E2el
                            }),
                            &sweep.notes.conc,
                        )}
                    }
                }
            }
        }
    }
}

/// fp8: every fp8 cell, the chart at each model's shortest context.
fn fp8_section(sweep: &Sweep) -> Element {
    let models = models(sweep);
    let all: Vec<&Cell> = sweep
        .cells
        .iter()
        .filter(|c| c.dtype == Dtype::Fp8)
        .collect();
    if all.is_empty() {
        return rsx! {};
    }
    // The chart: decode ITL at short context, one group per model.
    let groups: Vec<(String, Option<f64>, Option<f64>)> = models
        .iter()
        .filter_map(|m| {
            let cs = cells(sweep, m, Dtype::Fp8, Metric::Itl, 1);
            let c = cs.first().copied()?;
            Some((m.size(), Some(c.torch), Some(c.scratchy)))
        })
        .collect();
    let itl: Vec<&Cell> = all
        .iter()
        .copied()
        .filter(|c| c.metric == Metric::Itl)
        .collect();
    let lead = lead_text(&itl);
    rsx! {
        Section { id: "fp8", level: 2,
            Stack { gap: 4,
                Heading { "fp8" }
                p {
                    "fp8 weights, one request at a time. {lead}. Lower is better."
                }
                Tile {
                    Stack { gap: 5,
                        if !groups.is_empty() {
                            {bars(
                                &groups,
                                ("fp8 decode ITL, shortest context (ms, lower is better)", "model", "ITL ms"),
                                "220px",
                                "fp8 decode ITL at short context, scratchy against torch-spyre",
                            )}
                        }
                        Fold { title: "Table view",
                            Table { headers: headers(["cell", "torch-spyre", "scratchy", "× vs torch-spyre"]),
                                for c in &all {
                                    TableRow {
                                        TableCell {
                                            "{Row::of(c).size()} · {c.metric.short()} · \
                                             {c.context.as_deref().unwrap_or(DASH)}"
                                        }
                                        TableCell { "{fmt_value(c.metric, c.torch)}" }
                                        TableCell { "{fmt_value(c.metric, c.scratchy)}" }
                                        TableCell { "×{c.ratio():.2}" }
                                    }
                                }
                            }
                        }
                        {closing_notes(all.iter().copied(), &sweep.notes.fp8)}
                    }
                }
            }
        }
    }
}

/// Whether the sweep says what moved since the one before, or what is left
/// to do: the "What moved" section is there only then.
fn says_what_moved(sweep: &Sweep) -> bool {
    !sweep.moved.is_empty() || !sweep.levers.is_empty()
}

// ----------------------------------------------------------------- progress

/// One row of the Progress table: the newest measurement of a cell the perf
/// PRs are moving, whichever side measured it, and torch's newest sweep
/// value at that cell.
struct ProgressRow {
    /// scratchy's newest value at the cell.
    latest: f64,
    /// Where it came from: "PR #682, 2026-10-21" or "sweep 2026-10-19".
    source: String,
    /// The source's place in order: its date, whether it is a PR (a PR on
    /// the same day as a sweep counts as newer), and its number.
    order: (String, bool, u32),
    /// torch-spyre's value at the cell in the newest sweep that has it, with
    /// that sweep's date: torch is never re-measured for a PR.
    torch: Option<(f64, String)>,
    /// The note on the PR cell the row's value came from; a sweep-sourced
    /// row carries none, because a sweep's cell notes already print under
    /// that sweep's sections.
    note: Option<String>,
}

/// A cell's place on the sweep grid: model, dtype, metric, concurrency,
/// tensor-parallel degree and context bucket — the key of every progress
/// table row and timeline.
type CellKey = (String, Dtype, Metric, u32, u32, String);

/// The cells the perf PRs are moving: every key any progress entry measured.
fn moved_keys(progress: &[(PathBuf, Progress)]) -> BTreeSet<CellKey> {
    progress
        .iter()
        .flat_map(|(_, p)| p.cells.iter().map(cell_key))
        .collect()
}

/// The Progress table's rows: one per cell any progress entry measured — the
/// cells the perf PRs are moving, nothing else. The newest value wins — a
/// PR's over a sweep's when it merged later, a sweep's over an older PR's —
/// and torch's value comes from the newest sweep that has the cell, never a
/// PR (no PR re-measures torch).
fn progress_rows(
    progress: &[(PathBuf, Progress)],
    sweeps: &[(PathBuf, Sweep)],
) -> BTreeMap<CellKey, ProgressRow> {
    let moved = moved_keys(progress);
    let mut rows: BTreeMap<CellKey, ProgressRow> = BTreeMap::new();
    // Sweeps load oldest first: each one with the cell supersedes the last.
    for (_, s) in sweeps {
        for c in &s.cells {
            let Some(key) = sweep_key(c) else { continue };
            if !moved.contains(&key) {
                continue;
            }
            rows.insert(
                key,
                ProgressRow {
                    latest: c.scratchy,
                    source: format!("sweep {}", s.date),
                    order: (s.date.clone(), false, 0),
                    torch: Some((c.torch, s.date.clone())),
                    note: None,
                },
            );
        }
    }
    // Progress entries load in merge order; each only supersedes what it is
    // newer than, and carries torch's sweep value forward untouched.
    for (_, p) in progress {
        for c in &p.cells {
            let key = cell_key(c);
            let order = (p.merged.clone(), true, p.pr);
            let newer = rows.get(&key).is_none_or(|row| order > row.order);
            if newer {
                let torch = rows.get(&key).and_then(|r| r.torch.clone());
                rows.insert(
                    key,
                    ProgressRow {
                        latest: c.pr,
                        source: format!("PR #{}, {}", p.pr, p.merged),
                        order,
                        torch,
                        note: c.note.clone(),
                    },
                );
            }
        }
    }
    rows
}

/// One source that measured a moved cell: its place in order, its tick's
/// name on a timeline's axis, scratchy's value there, and torch's — a
/// sweep's, never a PR's.
struct TimelineSource {
    order: (String, bool, u32),
    name: String,
    scratchy: f64,
    torch: Option<f64>,
}

/// Each moved cell's timeline: every source that measured it, oldest first —
/// a sweep with both stacks' values, a PR with its own — one evenly spaced
/// step per source on the sparkline's log axis. Where a PR sits past
/// torch's newest sweep, the chart carries torch's line forward from that
/// sweep, dotted, and the fill follows it. A cell only one source measured
/// has no timeline: one point is not a line, and the table already carries it.
fn progress_timelines(
    progress: &[(PathBuf, Progress)],
    sweeps: &[(PathBuf, Sweep)],
) -> BTreeMap<CellKey, (Vec<Step>, Vec<String>)> {
    let mut out = BTreeMap::new();
    for key in moved_keys(progress) {
        let mut sources: Vec<TimelineSource> = Vec::new();
        for (_, s) in sweeps {
            for c in &s.cells {
                if sweep_key(c).is_some_and(|k| k == key) {
                    sources.push(TimelineSource {
                        order: (s.date.clone(), false, 0),
                        name: s.date[5..].to_string(),
                        scratchy: c.scratchy,
                        torch: Some(c.torch),
                    });
                }
            }
        }
        for (_, p) in progress {
            for c in &p.cells {
                if cell_key(c) == key {
                    sources.push(TimelineSource {
                        order: (p.merged.clone(), true, p.pr),
                        name: format!("#{}", p.pr),
                        scratchy: c.pr,
                        torch: None,
                    });
                }
            }
        }
        sources.sort_by(|a, b| a.order.cmp(&b.order));
        if sources.len() >= 2 {
            let mut steps: Vec<Step> = sources
                .iter()
                .enumerate()
                .map(|(k, s)| Step {
                    x: 2f64.powi(k as i32),
                    scratchy: Some(s.scratchy),
                    rival: s.torch,
                    highlight: false,
                })
                .collect();
            // The fill between the lines carries its ×-factor at the first
            // and the last source where scratchy was measured. At the first,
            // both stacks were measured; at the last — a PR's step, past
            // torch's newest sweep — the chart carries torch's line dotted
            // from that sweep, and the factor pairs the PR's value with that
            // carried level: the same pairing the table above and the heat
            // maps make.
            let measured = |s: &Step| s.scratchy.is_some();
            if let Some(first) = steps.iter().position(measured) {
                steps[first].highlight = true;
            }
            if let Some(last) = steps.iter().rposition(measured) {
                steps[last].highlight = true;
            }
            let names = sources.into_iter().map(|s| s.name).collect();
            out.insert(key, (steps, names));
        }
    }
    out
}

/// The rendered sweep, freshened: a cell any perf PR re-measured since the
/// sweep shows the PR's value — in the heat maps, the grids, the tables and
/// the tiles, everything the page draws from the sweep — with a note naming
/// the PR and both numbers. Torch's value stays the sweep's own (no PR
/// re-measures torch), and the sweep files stay the record; only this
/// rendered view carries the newer numbers. Returns the sources it applied.
fn apply_progress(sweep: &mut Sweep, rows: &BTreeMap<CellKey, ProgressRow>) -> Vec<String> {
    let mut sources = BTreeSet::new();
    for c in &mut sweep.cells {
        let Some(key) = sweep_key(c) else {
            continue;
        };
        let Some(row) = rows.get(&key) else { continue };
        // Only a PR-sourced row is newer than this sweep's own value: a
        // sweep newer than every PR leaves the cell as it measured it.
        if !row.order.1 {
            continue;
        }
        let from = c.scratchy;
        c.scratchy = row.latest;
        let line = format!(
            "{}: {} → {}",
            row.source,
            fmt_unit(c.metric, from),
            fmt_unit(c.metric, row.latest)
        );
        sources.insert(row.source.clone());
        c.note = Some(match c.note.take() {
            Some(n) if n.ends_with('.') => format!("{n} {line}."),
            Some(n) => format!("{n}. {line}."),
            None => format!("{line}."),
        });
    }
    sources.into_iter().collect()
}

/// A progress cell must land on the page's grid: its model and its context
/// have to be ones the sweeps measured, or its values cannot join anything
/// the page shows.
fn progress_vocabulary(
    progress: &[(PathBuf, Progress)],
    sweeps: &[(PathBuf, Sweep)],
) -> Vec<String> {
    let rows: BTreeSet<Row> = sweeps.iter().flat_map(|(_, s)| models(s)).collect();
    let contexts: BTreeSet<String> = sweeps
        .iter()
        .flat_map(|(_, s)| s.contexts.keys().cloned())
        .collect();
    let mut out = Vec::new();
    for (_, p) in progress {
        for c in &p.cells {
            if !rows.contains(&Row {
                model: c.model.clone(),
                tp: c.tp,
            }) {
                out.push(format!(
                    "progress {}: model {} at tp/{} is not one the sweeps measured",
                    p.pr, c.model, c.tp
                ));
            }
            if !contexts.contains(c.context.as_str()) {
                out.push(format!(
                    "progress {}: context {} is not one the sweeps measured",
                    p.pr, c.context
                ));
            }
        }
    }
    out
}

/// A progress cell's place on the sweep grid.
fn cell_key(c: &data::ProgressCell) -> CellKey {
    (
        c.model.clone(),
        c.dtype,
        c.metric,
        c.conc,
        c.tp,
        c.context.clone(),
    )
}

/// A sweep cell's place on the same grid: the progress machinery's key for a
/// cell the sweeps measured. A concurrency sweep's context-less cell has no
/// place on the grid, so it keys nothing.
fn sweep_key(c: &Cell) -> Option<CellKey> {
    let context = c.context.as_deref()?;
    Some((
        c.model.clone(),
        c.dtype,
        c.metric,
        c.conc,
        c.tp,
        context.to_string(),
    ))
}

/// A cell's name in the Progress section's tables and timelines: model size,
/// dtype, metric, tensor-parallel degree, concurrency and context bucket.
fn cell_name(key: &CellKey) -> String {
    let (model, dtype, metric, conc, tp, context) = key;
    let base = format!(
        "{} · {} · {}",
        Row {
            model: model.clone(),
            tp: *tp,
        }
        .size(),
        dtype.label(),
        metric.short()
    );
    if *conc > 1 {
        format!("{base} · conc {conc} · {context}")
    } else {
        format!("{base} · {context}")
    }
}

/// One cell's timeline as a sparkline: its steps and tick names against
/// torch, the axis titles from the cell's metric.
fn timeline_chart(key: &CellKey, steps: &[Step], names: &[String]) -> Element {
    sparkline(
        steps,
        SparkAxes {
            better: key.2.better(),
            along: "measured",
            value: key.2.axis_title(),
            carry: true,
        },
        SCRATCHY,
        TORCH,
        Some(names.to_vec()),
        "5rem",
        &format!(
            "{}, over time, scratchy against torch-spyre",
            cell_name(key)
        ),
    )
}

/// The Progress section: every perf PR's gate cells on the page. The sweeps
/// stay the record; this is the newest measurement of each cell the PRs are
/// moving, with its source, beside torch's newest sweep value there — one
/// row per cell, so the next perf PR lands with its data visible. Under the
/// table: each cell over time, then every entry's cells against their main.
fn progress_section(progress: &[(PathBuf, Progress)], sweeps: &[(PathBuf, Sweep)]) -> Element {
    if progress.is_empty() {
        return rsx! {};
    }
    let rows = progress_rows(progress, sweeps);
    let timelines = progress_timelines(progress, sweeps);
    let grid = "display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); \
                column-gap: 1.5rem; row-gap: 1.25rem; align-items: start";
    rsx! {
        Section { id: "progress", level: 2,
            Stack { gap: 4,
                Heading { "Progress" }
                p {
                    "Every perf PR's merge gate, on the page: the cells its run measured, \
                     main against the PR on one pod, back to back. Torch-spyre is not \
                     re-measured for a PR — each cell pairs with the newest sweep's torch \
                     value, labelled with that sweep's date. The sweeps stay the record; \
                     these rows are the newest measurement of each cell the PRs are \
                     moving, from a PR or a sweep, each naming its source."
                }
                Tile {
                    Table { headers: headers([
                            "cell", "latest scratchy", "source", "torch-spyre", "× vs torch-spyre",
                        ]),
                        for (key, row) in &rows {
                            TableRow {
                                TableCell { "{cell_name(key)}" }
                                TableCell { "{fmt_value(key.2, row.latest)}" }
                                TableCell { "{row.source}" }
                                TableCell {
                                    {
                                        row.torch.as_ref().map_or_else(
                                            || DASH.to_string(),
                                            |(v, d)| format!("{} (sweep {d})", fmt_value(key.2, *v)),
                                        )
                                    }
                                }
                                TableCell {
                                    {
                                        row.torch.as_ref()
                                            .and_then(|(t, _)| key.2.better().faster(Some(row.latest), Some(*t)))
                                            .map_or_else(|| DASH.to_string(), |r| format!("×{r:.2}"))
                                    }
                                }
                            }
                        }
                    }
                }
                for (key, row) in &rows {
                    if let Some(note) = &row.note {
                        p { "{cell_name(key)}: {note}" }
                    }
                }
                if !timelines.is_empty() {
                    {part(
                        3,
                        "Each cell, over time",
                        rsx! {
                            "Every source that measured a moved cell, oldest first — a \
                             sweep with both stacks' values, a PR with its own — so the \
                             line shows what the PRs are closing. Where a PR sits past \
                             torch-spyre's newest sweep, torch's line continues dotted, \
                             carried flat from that sweep's measurement — the level the \
                             PR's value is paired with everywhere on this page — and the \
                             fill between the lines follows it. That fill is labelled \
                             with its ×-factor at the first source and the newest: where \
                             the cell started against torch, and where it stands now."
                        },
                        rsx! {
                            div { style: "{grid}",
                                for (key, (steps, names)) in &timelines {
                                    div {
                                        p { style: "font-size: 0.875rem; margin: 0 0 0.25rem",
                                            "{cell_name(key)}"
                                        }
                                        {timeline_chart(key, steps, names)}
                                    }
                                }
                            }
                        },
                    )}
                }
                {part(
                    3,
                    "What each PR moved",
                    rsx! {
                        "Every progress entry's cells, the PR against the main it ran on, \
                         newest first — the file's own sides, main and pr. Δ is how far \
                         the PR moved the cell in the better direction: above ×1 improved \
                         it, below ×1 regressed it. A gate's no-regression cells land here \
                         beside its wins."
                    },
                    rsx! {
                        Tile {
                            Table { headers: headers([
                                    "PR · merged", "title", "cell", "main", "PR", "Δ",
                                ]),
                                for (_, p) in progress.iter().rev() {
                                    for c in &p.cells {
                                        TableRow {
                                            TableCell { {format!("#{} · {}", p.pr, p.merged)} }
                                            TableCell { "{p.title}" }
                                            TableCell { "{cell_name(&cell_key(c))}" }
                                            TableCell { "{fmt_value(c.metric, c.main)}" }
                                            TableCell { "{fmt_value(c.metric, c.pr)}" }
                                            TableCell {
                                                {
                                                    c.metric.better().faster(Some(c.pr), Some(c.main))
                                                        .map_or_else(|| DASH.to_string(), |r| format!("×{r:.2}"))
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (_, p) in progress.iter().rev() {
                            p { style: "font-size: 0.875rem",
                                {format!("#{} measured on {} — {}", p.pr, p.pod, p.harness)}
                            }
                        }
                    },
                )}
            }
        }
    }
}

fn moved_section(sweep: &Sweep) -> Element {
    if !says_what_moved(sweep) {
        return rsx! {};
    }
    let commit = sweep.triton_scratchy.commit.as_deref().unwrap_or(DASH);
    rsx! {
        Section { id: "moved", level: 2,
            Stack { gap: 4,
                Heading { "What moved" }
                p {
                    "scratchy at " code { "{commit}" }
                    if let Some(since) = &sweep.since { ", {since} merged since the previous sweep" }
                    "."
                }
                if !sweep.moved.is_empty() {
                    Table { headers: headers(["change", "what it did"]),
                        for m in &sweep.moved {
                            TableRow { TableCell { "{m.pr}" } TableCell { "{m.what}" } }
                        }
                    }
                }
                if !sweep.levers.is_empty() {
                    Section { level: 3,
                        Stack { gap: 3,
                            Heading { "Open levers" }
                            Table { headers: headers(["lever", "open work"]),
                                for l in &sweep.levers {
                                    TableRow { TableCell { "{l.lever}" } TableCell { "{l.work}" } }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------- tiles, about

/// A headline tile's tone.
#[derive(Clone, Copy)]
enum Tone {
    Good,
    Bad,
    Plain,
}

fn tile(label: String, value: String, main: String, sub: Option<String>, tone: Tone) -> Element {
    let colour = match tone {
        Tone::Good => "var(--cds-support-success)",
        Tone::Bad => "var(--cds-support-error)",
        Tone::Plain => "var(--cds-text-secondary)",
    };
    rsx! {
        Tile { style: "flex: 1 1 13rem; min-width: 13rem",
            Stack { gap: 2,
                div { style: "font-size: 0.75rem; color: var(--cds-text-secondary)", "{label}" }
                div { style: "font-size: 1.875rem; font-weight: 600; letter-spacing: -0.01em", "{value}" }
                div { style: "font-size: 0.75rem; line-height: 1.45; color: {colour}", "{main}" }
                if let Some(s) = sub {
                    div { style: "font-size: 0.75rem; line-height: 1.45; color: var(--cds-text-secondary)", "{s}" }
                }
            }
        }
    }
}

/// The headline tiles under the intro: the sweep's best and worst cells, and
/// its target.
fn tiles(sweep: &Sweep) -> Element {
    let models = models(sweep);
    // The first (smallest) and last (largest) models with cells of a kind.
    let with = |metric: Metric, dtype: Dtype, conc: u32, first: bool| {
        let mut ms = models
            .iter()
            .filter(|m| !cells(sweep, m, dtype, metric, conc).is_empty());
        (if first { ms.next() } else { ms.next_back() })
            .map(|m| (m.clone(), cells(sweep, m, dtype, metric, conc)))
    };
    let mut out: Vec<Element> = Vec::new();
    // fp8 decode: the smallest model's short-context cell.
    if let Some((m, cs)) = with(Metric::Itl, Dtype::Fp8, 1, true) {
        let c = cs[0];
        out.push(tile(
            format!(
                "fp8 decode · {} · {}",
                m.size(),
                c.context.as_deref().unwrap_or("short context")
            ),
            format!("×{:.1}", c.ratio()),
            format!(
                "faster than torch-spyre — {} vs {} ms",
                fmt_value(Metric::Itl, c.scratchy),
                fmt_value(Metric::Itl, c.torch)
            ),
            c.note.clone(),
            Tone::Good,
        ));
    }
    // The sweep's target, beside where its cell is today.
    if let Some(t) = &sweep.target
        && let Some(c) = cell(
            sweep,
            &Row {
                model: t.model.clone(),
                tp: t.tp,
            },
            t.dtype,
            t.metric,
            t.conc,
            &t.context,
        )
    {
        let now = format!(
            "today {} (torch-spyre {})",
            fmt_unit(t.metric, c.scratchy),
            fmt_unit(t.metric, c.torch)
        );
        // How many times faster scratchy has to get there.
        let to_go = t
            .metric
            .better()
            .faster(Some(t.value), Some(c.scratchy))
            .unwrap_or(f64::NAN);
        out.push(tile(
            t.label.clone(),
            format!("~{}", fmt_unit(t.metric, t.value)),
            t.why.clone(),
            Some(if to_go > 1.0 {
                format!("{now}: ×{to_go:.2} to go")
            } else {
                format!("{now}: met")
            }),
            Tone::Plain,
        ));
    }
    // fp16 decode: the smallest model's lead, first to last context.
    if let Some((m, cs)) = with(Metric::Itl, Dtype::Fp16, 1, true) {
        let (first, last) = (cs[0], cs[cs.len() - 1]);
        let ahead = first.ratio() > 1.0;
        let sub = (cs.len() > 1 && (last.ratio() - first.ratio()).abs() > NOISE).then(|| {
            if last.ratio() < first.ratio() {
                format!(
                    "lead narrows to ×{:.2} at {}",
                    last.ratio(),
                    last.context.as_deref().unwrap_or(DASH)
                )
            } else {
                format!(
                    "gap widens to ×{:.2} at {}",
                    last.ratio(),
                    last.context.as_deref().unwrap_or(DASH)
                )
            }
        });
        out.push(tile(
            format!("fp16 decode · {} · conc-1", m.size()),
            format!("×{:.2}", first.ratio()),
            format!(
                "{} torch-spyre — {} vs {} ms at {}",
                if ahead { "ahead of" } else { "behind" },
                fmt_value(Metric::Itl, first.scratchy),
                fmt_value(Metric::Itl, first.torch),
                first.context.as_deref().unwrap_or(DASH)
            ),
            sub,
            if ahead { Tone::Good } else { Tone::Bad },
        ));
    }
    // Concurrency: the smallest model's end-to-end cell at its highest conc,
    // shortest context.
    let conc = sweep.cells.iter().map(|c| c.conc).max().unwrap_or(1);
    let best = (conc > 1)
        .then(|| with(Metric::E2el, Dtype::Fp16, conc, true))
        .flatten();
    if let Some((m, cs)) = best {
        let c = cs[0];
        let ahead = c.ratio() > 1.0;
        out.push(tile(
            format!(
                "fp16 end-to-end · {} · conc-{conc} · {}",
                m.size(),
                c.context.as_deref().unwrap_or(DASH)
            ),
            format!("×{:.2}", c.ratio()),
            format!(
                "{} torch-spyre — {} vs {}",
                if ahead { "ahead of" } else { "behind" },
                fmt_unit(Metric::E2el, c.scratchy),
                fmt_unit(Metric::E2el, c.torch)
            ),
            c.note.clone(),
            if ahead { Tone::Good } else { Tone::Bad },
        ));
    }
    rsx! {
        div { style: "display: flex; flex-wrap: wrap; gap: 1rem",
            for t in out { {t} }
        }
    }
}

/// One side's provenance as the about table writes it.
fn side(p: &Provenance) -> String {
    let where_ = p
        .host
        .as_deref()
        .map_or_else(String::new, |h| format!(", {h}"));
    format!("{}{where_}", p.measured)
}

/// The about fold: how the numbers were measured, what the words mean, and
/// every sweep the page has had.
fn about(sweeps: &[(PathBuf, Sweep)]) -> Element {
    rsx! {
        Fold { title: "About these numbers",
            Stack { gap: 4,
                p {
                    "torch-spyre and scratchy are measured by their own harnesses (each \
                     sweep's are in the table below) at slightly different prompt lengths, so \
                     cells sit in context buckets and the page compares ratios, not absolutes. \
                     Each sweep's gzipped JSON, with both sides' provenance, is linked below. Perf PRs \
                     also land their gate cells as progress entries, one gzipped JSON per PR under \
                     " code { "{PROGRESS}/" } ", which the Progress section pairs with the \
                     newest sweep's torch value."
                }
                p {
                    code { "ITL" } " inter-token latency · " code { "TTFT" } " time to first \
                     token · " code { "conc" } " concurrent requests, the batch the heat maps \
                     row by · " code { "tok/s" } " decoded tokens per second · " code { "÷ perfect" } " \
                     scratchy's ratio to its own ideal: short-context ITL held flat (decode), the \
                     second-shortest cell's TTFT scaled by prompt length (prefill)."
                }
                Table { headers: headers(["sweep", "scratchy", "torch-spyre", "harnesses", "data"]),
                    for (file, s) in sweeps.iter().rev() {
                        TableRow {
                            TableCell { "{s.date}" }
                            TableCell {
                                a { href: "{REPO}/commit/{s.triton_scratchy.commit.clone().unwrap_or_default()}",
                                    code { "{s.triton_scratchy.sha8()}" }
                                }
                            }
                            TableCell { "{side(&s.torch_spyre)}" }
                            TableCell {
                                "{s.torch_spyre.harness} · {s.triton_scratchy.harness}"
                            }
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
    let sweeps = load(site)?;
    let progress = load_progress(site)?;
    let off_grid = progress_vocabulary(&progress, &sweeps);
    if !off_grid.is_empty() {
        return Err(off_grid
            .iter()
            .map(|e| format!("spyre page: {e}"))
            .collect::<Vec<_>>()
            .join("\n"));
    }
    // The page charts the latest sweep, freshened by the progress entries:
    // a cell a perf PR re-measured since shows the PR's value. The about
    // table lists every sweep; the sweep files stay the record.
    let rows = progress_rows(&progress, &sweeps);
    let latest = sweeps.last().map(|(_, s)| {
        let mut fresh = s.clone();
        let sources = apply_progress(&mut fresh, &rows);
        (fresh, sources)
    });
    let mut sections: Vec<chrome::Nav> = Vec::new();
    let (intro, tiles, body) = match &latest {
        None => (
            rsx! {
                "scratchy's Spyre path against torch-spyre on Spyre cards, per A/B sweep."
            },
            rsx! {},
            rsx! {
                p {
                    "No sweeps published yet. Copy an A/B sweep's JSON, gzipped, into "
                    code { "{DATA}/" } " on the site branch."
                }
            },
        ),
        Some((sweep, freshened)) => {
            sections.push(chrome::Nav {
                href: "#glance".to_string(),
                label: "At a glance".to_string(),
                nested: Vec::new(),
            });
            for (href, label) in [
                ("scaling-prompt-length", "By prompt length"),
                ("scaling-concurrency", "By concurrency"),
                ("scaling-tensor-parallelism", "By tensor parallelism"),
            ] {
                sections.push(chrome::Nav {
                    href: format!("#{href}"),
                    label: label.to_string(),
                    nested: Vec::new(),
                });
            }
            sections.push(chrome::Nav {
                href: "#decode".to_string(),
                label: "Decode".to_string(),
                nested: Vec::new(),
            });
            sections.push(chrome::Nav {
                href: "#prefill".to_string(),
                label: "Prefill".to_string(),
                nested: Vec::new(),
            });
            if sweep.cells.iter().any(|c| c.conc > 1) {
                sections.push(chrome::Nav {
                    href: "#conc".to_string(),
                    label: "Concurrency".to_string(),
                    nested: Vec::new(),
                });
            }
            if sweep.cells.iter().any(|c| c.dtype == Dtype::Fp8) {
                sections.push(chrome::Nav {
                    href: "#fp8".to_string(),
                    label: "fp8".to_string(),
                    nested: Vec::new(),
                });
            }
            if says_what_moved(sweep) {
                sections.push(chrome::Nav {
                    href: "#moved".to_string(),
                    label: "What moved".to_string(),
                    nested: Vec::new(),
                });
            }
            if !progress.is_empty() {
                sections.push(chrome::Nav {
                    href: "#progress".to_string(),
                    label: "Progress".to_string(),
                    nested: Vec::new(),
                });
            }
            let mut names: Vec<&str> = sweep.cells.iter().map(|c| c.model.as_str()).collect();
            names.sort_unstable();
            names.dedup();
            let mut degrees: Vec<u32> = sweep.cells.iter().map(|c| c.tp).collect();
            degrees.sort_unstable();
            degrees.dedup();
            let names = spoken_list(&names);
            let degrees = spoken_list(
                &degrees
                    .iter()
                    .map(|w| format!("tp/{w}"))
                    .collect::<Vec<_>>(),
            );
            let torch = &sweep.torch_spyre;
            let ours = &sweep.triton_scratchy;
            (
                rsx! {
                    p {
                        "scratchy at " code { "{ours.sha8()}" }
                        if let Some(since) = &sweep.since { " ({since})" }
                        " against torch-spyre ({torch.measured}): {names} at {degrees}, \
                         sweep of {sweep.date}. Compare ratios, not absolutes."
                    }
                    if !freshened.is_empty() {
                        p {
                            "Fresh since that sweep: " code { "{freshened.join(\", \")}" }
                            " — every cell those PRs re-measured shows the PR's value \
                             through this page, torch's value staying the sweep's; each \
                             cell's note names its PR and both numbers, and the Progress \
                             section holds every run."
                        }
                    }
                },
                tiles(sweep),
                rsx! {
                    {glance(sweep)}
                    {scaling_section(
                        sweep,
                        "scaling-prompt-length",
                        "Scaling by prompt length",
                        Along::Context,
                        "Each stack's latency as the prompt grows, a column per model and dtype, \
                         a row per tensor-parallel degree.",
                    )}
                    {scaling_section(
                        sweep,
                        "scaling-concurrency",
                        "Scaling by concurrency",
                        Along::Batch,
                        "Each request's end-to-end latency as more requests share the cards \
                         (batch 4, 8), a column per model and dtype, a row per tensor-parallel \
                         degree.",
                    )}
                    {scaling_section(
                        sweep,
                        "scaling-tensor-parallelism",
                        "Scaling by tensor parallelism",
                        Along::Tp,
                        "Each stack's latency as the model is sharded across more cards \
                         (tp/1, 2, 4, 8), a column per model and dtype: prefill and decode with \
                         one request, then each request's end-to-end latency a row per batch \
                         above one.",
                    )}
                    {decode_section(sweep)}
                    {prefill_section(sweep)}
                    {conc_section(sweep)}
                    {fp8_section(sweep)}
                    {moved_section(sweep)}
                    {progress_section(&progress, &sweeps)}
                },
            )
        }
    };
    let page = rsx! {
        {chrome::header(Root(0), Some(Tab::Performance))}
        {chrome::perf_side_nav(Root(0), "spyre.html", &sections)}
        Content {
            Stack { gap: 6,
                Stack { gap: 4,
                    Heading { "Spyre performance" }
                    {intro}
                    {tiles}
                }
                {body}
                {about(&sweeps)}
            }
        }
        script { dangerous_inner_html: crate::charts::CHARTS_JS }
    };
    let html = chrome::document(
        Head {
            assets,
            title: "Spyre performance — scratchy",
            description: Some(
                "scratchy's Spyre path against torch-spyre on Spyre cards: decode, prefill, \
                 concurrency, fp8 and tensor parallelism, per A/B sweep.",
            ),
            og: None,
            root: Root(0),
            libraries: &[Library::CarbonCharts],
            chart_data: None,
        },
        page,
    )?;
    let out = site.out.join("spyre.html");
    fs::write(&out, html).map_err(|e| format!("{}: {e}", out.display()))?;
    let dest = site.out.join(DATA);
    fs::create_dir_all(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    for (file, _) in &sweeps {
        fs::copy(file, dest.join(file.file_name().unwrap_or_default()))
            .map_err(|e| format!("{}: {e}", file.display()))?;
    }
    if !progress.is_empty() {
        let pdest = site.out.join(PROGRESS);
        fs::create_dir_all(&pdest).map_err(|e| format!("{}: {e}", pdest.display()))?;
        for (file, _) in &progress {
            fs::copy(file, pdest.join(file.file_name().unwrap_or_default()))
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
    }
    Ok(format!(
        "spyre page: {} sweeps -> {}",
        sweeps.len(),
        out.display()
    ))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        CellKey, Dtype, Metric, Progress, Sweep, apply_progress, problems, progress_problems,
        progress_rows, progress_timelines, progress_vocabulary,
    };

    /// A plain progress JSON beside the gzipped ones is refused by name: a forgotten gzip.
    #[test]
    fn a_plain_progress_json_is_refused() {
        let root = std::env::temp_dir().join(format!("spyre-site-{}-plain", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let progress = root.join(super::PROGRESS);
        std::fs::create_dir_all(&progress).unwrap();
        std::fs::write(progress.join("709.json"), "{}").unwrap();
        let site = crate::Site {
            repo: root.clone(),
            out: root.join("_site"),
            root,
        };
        let err = super::load_progress(&site)
            .err()
            .expect("a plain JSON is refused");
        assert!(err.contains("709.json"), "{err}");
        assert!(err.contains("gzip"), "{err}");
    }

    /// A sweep of `cells`, with `extra` fields after them.
    fn sweep(cells: &str, extra: &str) -> serde_json::Result<Sweep> {
        serde_json::from_str(&format!(
            r#"{{
                "schema": 1, "date": "2026-10-17", "contexts": {{ "~1k": 1051 }},
                "torch_spyre": {{ "measured": "2026-10-14", "harness": "h" }},
                "triton_scratchy": {{ "measured": "2026-10-17", "commit": "b7c4c8896", "harness": "h" }},
                "cells": [{cells}]{extra}
            }}"#
        ))
    }

    const CELL: &str = r#"{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "itl_ms",
                            "context": "~1k", "torch": 63.0, "scratchy": 46.6 }"#;

    #[test]
    fn a_clean_sweep_has_no_problems() {
        let s = sweep(CELL, "").expect("parses");
        assert!(problems(&s).is_empty(), "{:?}", problems(&s));
    }

    #[test]
    fn a_misspelt_key_fails_rather_than_dropping_out() {
        let err = sweep(CELL, r#", "lever": []"#).err().expect("refused");
        assert!(err.to_string().contains("unknown field `lever`"), "{err}");
    }

    #[test]
    fn problems_name_a_twice_measured_cell_a_zero_and_a_stray_target() {
        let zero = CELL.replace("46.6", "0.0").replace("itl_ms", "ttft_ms");
        let s = sweep(
            &format!("{CELL}, {CELL}, {zero}"),
            r#", "target": { "label": "t", "model": "granite-3.1-8b", "dtype": "fp16",
                             "metric": "itl_ms", "context": "~1k", "value": 85.0, "why": "w" }"#,
        )
        .expect("parses");
        let p = problems(&s);
        assert_eq!(p.len(), 3, "{p:?}");
        assert!(
            p[0].contains("ITL conc 1 at ~1k is in the sweep twice"),
            "{p:?}"
        );
        assert!(p[1].contains("both values must be measured"), "{p:?}");
        assert!(p[2].starts_with("target t: no cell"), "{p:?}");
    }

    #[test]
    fn a_cell_at_another_tp_is_another_row_not_a_duplicate() {
        // The same model, dtype, metric, concurrency and context at tp/1 and
        // tp/4: two rows of the matrix, neither twice — and the tp/4 row's
        // label names its degree, the tp/1 row's the model alone.
        let sharded = format!(
            "{}, {}",
            CELL,
            CELL.replace("granite-3.1-2b", "granite-3.1-8b")
                .replace(r#""dtype""#, r#""tp": 4, "dtype""#)
        );
        let s = sweep(&sharded, "").expect("parses");
        assert!(problems(&s).is_empty(), "{:?}", problems(&s));
        let rows = super::models(&s);
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert_eq!(rows[0].label(), "granite-3.1-2b");
        assert_eq!(rows[1].label(), "granite-3.1-8b · tp/4");
        assert_eq!(rows[1].size(), "8b · tp/4");
        // And the degree keys the grid: each row holds its own cell, one.
        assert_eq!(
            super::cells(&s, &rows[0], Dtype::Fp16, Metric::Itl, 1).len(),
            1
        );
        assert_eq!(
            super::cells(&s, &rows[1], Dtype::Fp16, Metric::Itl, 1).len(),
            1
        );
    }

    /// A progress entry of `cells`, with `extra` fields after them.
    fn progress(cells: &str, extra: &str) -> serde_json::Result<Progress> {
        serde_json::from_str(&format!(
            r#"{{
                "schema": 1, "pr": 682, "title": "perf(spyre): t",
                "head": "{}", "base": "{}",
                "merged": "2026-10-21", "pod": "nickm2", "harness": "h",
                "cells": [{cells}]{extra}
            }}"#,
            "1".repeat(40),
            "2".repeat(40),
        ))
    }

    /// A progress cell whose headlines are its sides' last runs.
    const PCELL: &str = r#"{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "tok_s",
                            "conc": 8, "context": "~1k",
                            "main": 84.5, "pr": 94.62,
                            "reps": { "main": [84.12, 84.5], "pr": [93.62, 94.62] } }"#;

    #[test]
    fn a_clean_progress_entry_has_no_problems() {
        let p = progress(PCELL, "").expect("parses");
        let problems = progress_problems(&p);
        assert!(problems.is_empty(), "{problems:?}");
    }

    #[test]
    fn a_misspelt_progress_key_fails_rather_than_dropping_out() {
        let err = progress(PCELL, r#", "gate": "x""#).err().expect("refused");
        assert!(err.to_string().contains("unknown field `gate`"), "{err}");
    }

    #[test]
    fn progress_problems_name_a_cherry_picked_headline_a_single_run_and_a_short_sha() {
        // A headline that is not its side's last run: a cherry-picked rep.
        let picked = PCELL.replace(r#""main": 84.5"#, r#""main": 84.9"#);
        // One run a side, against two on the other.
        let single = PCELL.replace(
            r#""reps": { "main": [84.12, 84.5], "pr": [93.62, 94.62] } }"#,
            r#""reps": { "main": [84.5], "pr": [93.62, 94.62] } }"#,
        );
        let picked = progress_problems(&progress(&picked, "").expect("parses"));
        assert_eq!(picked.len(), 1, "{picked:?}");
        assert!(
            picked[0].contains("main headline 84.9 is not its last run (84.5)"),
            "{picked:?}"
        );
        let single = progress_problems(&progress(&single, "").expect("parses"));
        assert_eq!(single.len(), 2, "{single:?}");
        assert!(single[0].contains("main has 1 run(s)"), "{single:?}");
        assert!(
            single[1].contains("1 main run(s) against 2 pr run(s); the sides must match"),
            "{single:?}"
        );
        let mut short = progress(PCELL, "").expect("parses");
        short.head = "abc".to_string();
        let short = progress_problems(&short);
        assert_eq!(short.len(), 1, "{short:?}");
        assert!(
            short[0].contains("head abc is not a full commit sha"),
            "{short:?}"
        );
    }

    #[test]
    fn progress_vocabulary_refuses_a_model_or_context_the_sweeps_never_measured() {
        let sweeps = vec![(PathBuf::new(), sweep(CELL, "").expect("parses"))];
        let on_grid = progress(PCELL, "").expect("parses");
        assert!(progress_vocabulary(&[(PathBuf::new(), on_grid)], &sweeps).is_empty(),);
        let away = progress(
            &PCELL
                .replace("granite-3.1-2b", "granite-3.1-3b")
                .replace("~1k", "~5k"),
            "",
        )
        .expect("parses");
        let off = progress_vocabulary(&[(PathBuf::new(), away)], &sweeps);
        assert_eq!(off.len(), 2, "{off:?}");
        assert!(
            off[0].contains("model granite-3.1-3b at tp/1 is not one the sweeps measured"),
            "{off:?}"
        );
        assert!(
            off[1].contains("context ~5k is not one the sweeps measured"),
            "{off:?}"
        );
    }

    #[test]
    fn progress_rows_take_the_newest_source_and_never_torch_from_a_pr() {
        // The sweep (2026-10-17) holds the cell: scratchy 84.5, torch 45.0 —
        // and an ITL cell no progress entry measures, which must not grow a
        // row: the table is the cells the PRs are moving, nothing else.
        let sweeps = vec![(
            PathBuf::new(),
            sweep(
                &format!(
                    r#"{{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "tok_s",
                        "conc": 8, "context": "~1k", "torch": 45.0, "scratchy": 84.5 }}, {CELL}"#
                ),
                "",
            )
            .expect("parses"),
        )];
        // One PR merged after the sweep, one before it: only the newer one's
        // value may supersede the sweep's. Its cell carries a note, which
        // lands on the row with its value.
        let after = progress(
            &PCELL.replace(
                r#""reps": { "main": [84.12, 84.5], "pr": [93.62, 94.62] } }"#,
                r#""reps": { "main": [84.12, 84.5], "pr": [93.62, 94.62] },
                   "note": "rep 2 of a back-to-back boot" }"#,
            ),
            "",
        )
        .expect("parses");
        let mut before = progress(PCELL, "").expect("parses");
        before.merged = "2026-10-16".to_string();
        let rows = progress_rows(
            &[(PathBuf::new(), before), (PathBuf::new(), after)],
            &sweeps,
        );
        let key = (
            "granite-3.1-2b".to_string(),
            Dtype::Fp16,
            Metric::TokS,
            8,
            1,
            "~1k".to_string(),
        );
        assert_eq!(rows.len(), 1, "an unmoved sweep cell has no row");
        let row = rows.get(&key).expect("the cell has a row");
        assert_eq!(row.latest, 94.62);
        assert_eq!(row.source, "PR #682, 2026-10-21");
        // Torch comes from the sweep, whichever PR is newer.
        assert_eq!(row.torch, Some((45.0, "2026-10-17".to_string())));
        assert_eq!(row.note.as_deref(), Some("rep 2 of a back-to-back boot"));
    }

    #[test]
    fn progress_timelines_step_the_sources_and_break_torch_at_prs() {
        // Two sweeps measured the cell, then a PR after both; a second cell
        // only the PR measured grows no timeline — one point is not a line.
        let older = sweep(
            r#"{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "tok_s",
                "conc": 8, "context": "~1k", "torch": 45.0, "scratchy": 80.0 }"#,
            "",
        )
        .expect("parses");
        let mut newer = sweep(
            r#"{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "tok_s",
                "conc": 8, "context": "~1k", "torch": 45.0, "scratchy": 84.5 }"#,
            "",
        )
        .expect("parses");
        newer.date = "2026-10-18".to_string();
        // Sweeps oldest first, as load() returns them.
        let sweeps = vec![(PathBuf::new(), older), (PathBuf::new(), newer)];
        let p = progress(
            &format!("{PCELL}, {}", PCELL.replace(r#""conc": 8"#, r#""conc": 4"#)),
            "",
        )
        .expect("parses");
        let timelines = progress_timelines(&[(PathBuf::new(), p)], &sweeps);
        assert_eq!(timelines.len(), 1, "a one-source cell has no timeline");
        let key = (
            "granite-3.1-2b".to_string(),
            Dtype::Fp16,
            Metric::TokS,
            8,
            1,
            "~1k".to_string(),
        );
        let (steps, names) = timelines.get(&key).expect("the moved cell has a timeline");
        assert_eq!(*names, ["10-17", "10-18", "#682"]);
        let xs: Vec<f64> = steps.iter().map(|s| s.x).collect();
        assert_eq!(xs, vec![1.0, 2.0, 4.0]);
        let scratchy: Vec<f64> = steps.iter().filter_map(|s| s.scratchy).collect();
        assert_eq!(scratchy, vec![80.0, 84.5, 94.62]);
        // Torch's own value stops at the PR: no PR re-measures torch — the
        // chart carries its line forward from the newest sweep, dotted.
        let torch: Vec<Option<f64>> = steps.iter().map(|s| s.rival).collect();
        assert_eq!(torch, vec![Some(45.0), Some(45.0), None]);
        // The ×-factor labels ride the first and the last steps where
        // scratchy was measured — the newest being the PR's step, whose
        // factor pairs its value with the torch level carried to it.
        let highlights: Vec<bool> = steps.iter().map(|s| s.highlight).collect();
        assert_eq!(highlights, vec![true, false, true]);
    }

    #[test]
    fn apply_progress_freshens_only_cells_a_pr_re_measured() {
        // A sweep holding the cell (torch 63.0, scratchy 46.6, with a note),
        // and a second cell no progress entry touches.
        let mut s = sweep(
            &format!(
                r#"{{ "model": "granite-3.1-2b", "dtype": "fp16", "metric": "tok_s",
                    "conc": 8, "context": "~1k", "torch": 45.0, "scratchy": 84.5,
                    "note": "rep 2 of a boot." }}, {CELL}"#
            ),
            "",
        )
        .expect("parses");
        let key: CellKey = (
            "granite-3.1-2b".to_string(),
            Dtype::Fp16,
            Metric::TokS,
            8,
            1,
            "~1k".to_string(),
        );
        let row = |is_pr: bool| super::ProgressRow {
            latest: if is_pr { 94.62 } else { 90.0 },
            source: if is_pr {
                "PR #692, 2026-10-19".to_string()
            } else {
                "sweep 2026-10-19".to_string()
            },
            order: ("2026-10-19".to_string(), is_pr, if is_pr { 692 } else { 0 }),
            torch: Some((45.0, "2026-10-17".to_string())),
            note: None,
        };
        let mut rows = std::collections::BTreeMap::new();
        // A sweep-sourced row is not newer than the sweep it renders: the
        // cell stays as measured.
        rows.insert(key.clone(), row(false));
        assert!(apply_progress(&mut s, &rows).is_empty());
        assert_eq!(s.cells[0].scratchy, 84.5);
        // A PR-sourced row freshens the cell, names the PR with both
        // numbers, and leaves torch and every other cell alone.
        rows.insert(key, row(true));
        let applied = apply_progress(&mut s, &rows);
        assert_eq!(applied, ["PR #692, 2026-10-19".to_string()]);
        assert_eq!(s.cells[0].scratchy, 94.62);
        assert_eq!(s.cells[0].torch, 45.0);
        assert_eq!(
            s.cells[0].note.as_deref(),
            Some("rep 2 of a boot. PR #692, 2026-10-19: 84.5 tok/s → 94.6 tok/s.")
        );
        assert_eq!(s.cells[1].scratchy, 46.6);
        assert_eq!(s.cells[1].note, None);
    }
}
