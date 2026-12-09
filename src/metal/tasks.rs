//! The real-task view: each dataset workload a model ran, scratchy against the engine it is
//! compared with, on the same tasks (`scr bench serve --dataset-name <workload>`).

use std::collections::{BTreeMap, BTreeSet};

use dioxus::prelude::*;

use crate::DASH;
use crate::carbon::{Chip, Fold, Stack, Table, TableCell, TableRow};
use crate::charts::{BoxGroup, BoxMark, Span, Spread, Tip, box_plots, colour, median_spans};

use super::buckets;
use super::data::{Model, RequestTiming, TaskCell};
use super::datasets;
use super::kept;
use super::numbers::Engine;

/// A cell's name in a table row: its dataset's, MuSiQue's saying how its answers ran. Its cells
/// answer on their own (#1208, #994); runs before those forced them to one length, and say so.
pub fn cell_label(c: &TaskCell) -> String {
    match (c.workload.as_str(), c.timed_answers) {
        ("rag", true) => "MuSiQue, timed".to_string(),
        ("rag", false) => "MuSiQue, natural answers".to_string(),
        (w, _) => datasets::title(w),
    }
}

/// The engine a model's `dataset` cells are set against: the first rival that measured any of
/// them. None for scratchy alone.
pub fn rival_of(m: &Model, dataset: &str) -> Option<Engine> {
    Engine::RIVALS
        .into_iter()
        .find(|&e| (e.tasks(m).iter()).any(|c| c.workload == dataset && c.measured()))
}

/// A cell's requests' times to first token or end-to-end times, failed ones left out. Empty for
/// the time per output token, which a dataset cell keeps for none of its requests, and for a cell
/// that kept no requests.
pub fn request_ms(c: &TaskCell, t: RequestTiming) -> Vec<f64> {
    let kept = match t {
        RequestTiming::Ttft => c.ttfts_ms.as_deref(),
        RequestTiming::E2el => c.e2els_ms.as_deref(),
        RequestTiming::Tpot => None,
    };
    kept.unwrap_or_default().iter().flatten().copied().collect()
}

/// The engine scratchy's task numbers are compared with: the first, in the heat maps' order,
/// that ran this workload at this users count.
pub fn rival<'a>(m: &'a Model, workload: &str, conc: u32) -> Option<(Engine, &'a TaskCell)> {
    Engine::RIVALS.into_iter().find_map(|e| {
        (e.tasks(m).iter())
            .find(|c| c.workload == workload && c.conc == conc && c.measured())
            .map(|c| (e, c))
    })
}

/// A cell's value, as the table shows it.
fn ms(v: Option<f64>) -> String {
    v.map_or_else(
        || "—".to_string(),
        |v| {
            if v >= 10_000.0 {
                format!("{:.1} s", v / 1000.0)
            } else {
                format!("{v:.0} ms")
            }
        },
    )
}

fn n(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_string(), |v| format!("{v:.0}"))
}

/// Whether most of a cell's requests failed: its times are the few that answered, its accuracy
/// counts the failures wrong, and its energy spreads the time it ran over requests never served.
pub fn mostly_failed(c: &TaskCell) -> bool {
    c.failed.unwrap_or(0) > c.completed.unwrap_or(0)
}

/// A cell's accuracy, whatever its answers did: none only where it was not scored, or where most
/// of its requests failed, its server's doing and not its model's answers.
pub(super) fn accuracy(c: &TaskCell) -> Option<f64> {
    c.accuracy.filter(|_| !mostly_failed(c))
}

/// Why a cell shows no accuracy, in its cell: how many of its requests answered, where most
/// failed; else "not scored", a timed cell's answers forced to one length.
pub(super) fn no_accuracy(c: &TaskCell) -> String {
    if mostly_failed(c) {
        let done = c.completed.unwrap_or(0) as usize;
        let sent = done + c.failed.unwrap_or(0) as usize;
        format!(
            "{} of {} answered",
            crate::thousands(done),
            crate::thousands(sent)
        )
    } else {
        "not scored".to_string()
    }
}

/// How many times faster scratchy is to its first token than the rival: none where either mostly
/// failed.
fn ttft_times(c: &TaskCell, r: &TaskCell) -> Option<f64> {
    (!mostly_failed(c) && !mostly_failed(r))
        .then(|| times(c.median_ttft_ms, r.median_ttft_ms, true))
        .flatten()
}

/// How far apart two cells' mean answers may be, as a share of the longer, for their whole
/// answers' times to be compared: an engine that stops at EOS where the other runs on (oMLX does,
/// despite `ignore_eos`) answers in fewer tokens, and its time is no faster for it.
const SAME_LENGTH: f64 = 0.10;

/// Why two cells' whole answers do not compare, end to end and in energy a request; None where
/// they do. Answers ending on their own compare at any length: an engine's answer is its own, and
/// whether it was right is its accuracy (#994). Answers forced to one length compare only where
/// both ran about that length ([`SAME_LENGTH`]): an engine that stops at EOS despite `ignore_eos`
/// answered less than it was asked, and is no faster for it. A
/// forced cell never compares with one answering on its own; nor a cell most of whose requests
/// failed.
fn unlike_answers(c: &TaskCell, r: &TaskCell) -> Option<&'static str> {
    if mostly_failed(c) || mostly_failed(r) {
        return Some("most requests failed");
    }
    match (c.timed_answers, r.timed_answers) {
        (false, false) => None,
        (true, true) => {
            let (a, b) = (c.answer_tokens(), r.answer_tokens());
            let one = a
                .zip(b)
                .is_some_and(|(a, b)| (a - b).abs() <= SAME_LENGTH * a.max(b));
            (!one).then_some("answers forced to different lengths")
        }
        _ => Some("one engine's answers forced, the other's their own"),
    }
}

/// How many times faster scratchy is to its whole answer than the rival, where the two answers
/// compare ([`unlike_answers`]).
fn total_times(c: &TaskCell, r: &TaskCell) -> Option<f64> {
    (unlike_answers(c, r).is_none())
        .then(|| times(c.median_e2el_ms, r.median_e2el_ms, true))
        .flatten()
}

/// What the energy columns cover: the counters, the idle floor, and the sampling.
const ENERGY_COVERS: &str = "From the CPU, GPU and ANE energy counters, not DRAM, with the Mac's \
     idle floor of about 1.6 W in it; read once a second, so a cell under about 20 s is coarse.";

/// Each column's header and what it means, shown where it is read ([`Table`]'s definitions); with
/// `drafted`, scratchy's guesses kept too, after its own numbers.
fn columns(drafted: bool) -> (Vec<String>, Vec<String>) {
    let cols = [
        (
            "workload",
            "Timed: every answer forced to one length, so times compare across engines. Scored: \
            the full run's larger sample, answers ending on their own; its accuracy is in the \
            accuracy plot's squares.",
        ),
        (
            "load",
            "Users sending at once, each its next request when its last answer returns.",
        ),
        (
            "TTFT",
            "Time to first token, the median: how long before the answer starts.",
        ),
        (
            "total",
            "From sending a request to its last token, the median.",
        ),
        ("answer tok", "Output tokens an answer took, on average."),
        (
            "cached tok",
            "Prompt tokens the engine's cache served, on average.",
        ),
        (
            "J/request",
            &format!("Energy a request, over every request sent. {ENERGY_COVERS}"),
        ),
        (
            "J/token",
            &format!("Energy an output token. {ENERGY_COVERS}"),
        ),
        (
            "vs",
            "The engine scratchy is set against on these same tasks.",
        ),
        (
            "TTFT",
            "How many times faster scratchy is to its first token.",
        ),
        (
            "total",
            "How many times faster scratchy is end to end; shown only where both \
            engines' answers were about one length.",
        ),
        (
            "J/request",
            "How many times less energy scratchy spent a request; shown only where \
            both engines' answers were about one length.",
        ),
    ];
    let (mut headers, mut abouts): (Vec<String>, Vec<String>) = cols
        .iter()
        .map(|(h, a)| (h.to_string(), a.to_string()))
        .unzip();
    if drafted {
        headers.insert(6, "guesses kept".to_string());
        abouts.insert(
            6,
            "Of the tokens scratchy's speed-up helper guessed, the share the model kept. Past where \
             an answer would have ended on its own, guesses are harder: a timed row, forced to its \
             length, keeps fewer."
                .to_string(),
        );
    }
    (headers, abouts)
}

/// A cell's joules a request, an output token, and a right answer where it is scored and shows
/// its accuracy; None where its run kept no energy, or most of its requests failed.
fn per_request(c: &TaskCell) -> Option<f64> {
    let e = c.energy.as_ref().filter(|_| !mostly_failed(c))?;
    e.j_per_request
}

fn per_token(c: &TaskCell) -> Option<f64> {
    let e = c.energy.as_ref().filter(|_| !mostly_failed(c))?;
    e.j_per_output_token
}

/// Joules, to two decimals under 1, one under 100, whole above.
fn joules(v: Option<f64>) -> String {
    v.map_or_else(
        || "—".to_string(),
        |v| match v {
            v if v < 1.0 => format!("{v:.2}"),
            v if v < 100.0 => format!("{v:.1}"),
            v => format!("{v:.0}"),
        },
    )
}

/// How many times less energy scratchy spent a request than the rival, where the two answers
/// compare ([`unlike_answers`]), as the total time's ratio is.
fn energy_times(c: &TaskCell, r: &TaskCell) -> Option<f64> {
    (unlike_answers(c, r).is_none())
        .then(|| times(per_request(c), per_request(r), true))
        .flatten()
}

/// The mark of a cell some of whose requests failed, as the random cells carry it.
fn failed(c: &TaskCell) -> &'static str {
    if c.failed.unwrap_or(0) > 0 {
        super::numbers::FAILED
    } else {
        ""
    }
}

/// How many times better scratchy is: `rival / scratchy` for a time (lower is better), `scratchy
/// / rival` for cached tokens. None where either side has no number.
pub fn times(scratchy: Option<f64>, rival: Option<f64>, lower_better: bool) -> Option<f64> {
    let (s, r) = (scratchy?, rival?);
    (s > 0.0 && r > 0.0).then(|| if lower_better { r / s } else { s / r })
}

fn x(v: Option<f64>) -> String {
    v.map_or_else(String::new, |v| format!("×{v:.2}"))
}

/// Why a pair's cells have no ratio, where it is the rival's doing: most of its requests failed.
fn no_ratio(theirs: &TaskCell) -> Option<String> {
    mostly_failed(theirs).then(|| {
        let done = theirs.completed.unwrap_or(0) as usize;
        let sent = done + theirs.failed.unwrap_or(0) as usize;
        format!(
            "rival: {} of {} answered",
            crate::thousands(done),
            crate::thousands(sent)
        )
    })
}

/// A dataset's accuracy: each model's engines' accuracy over every square of the summary map
/// they have, a box an engine from its lowest square to its highest with its median, every
/// square's two percents in a grid under it; and, folded, what its right and wrong answers cost.
/// `pairs` is each machine and its models as the section reads them. Nothing where none of them
/// scored a square or kept its requests' joules.
pub fn accuracy_view(dataset: &str, pairs: &[(&str, &Model)]) -> Element {
    let bs = datasets::of(dataset).map_or(buckets::WHOLE, |d| d.buckets);
    let squares: Vec<(&str, &Model, Option<Engine>, Vec<Square>)> = (pairs.iter())
        .map(|&(chip, m)| {
            let (rival, sq) = squares_of(m, dataset, bs);
            (chip, m, rival, sq)
        })
        .filter(|(_, _, _, sq)| !sq.is_empty())
        .collect();
    let spans = square_spans(&squares);
    let boxes = cost_boxes(&scored_rows(dataset, pairs));
    if spans.is_empty() && boxes.is_empty() {
        return rsx! {};
    }
    rsx! {
        Stack { gap: 2,
            // The dataset's own name, "MuSiQue accuracy": its scored cell's name is "MuSiQue, scored".
            strong { "{datasets::title(dataset).split(',').next().unwrap_or_default()} accuracy" }
            if !spans.is_empty() {
                p { style: "font-size: 0.875rem",
                    "Each box is one engine's accuracy over every square of the summary map it has: \
                     each Mac, users count and prompt length. Its left end is its lowest square, its \
                     right end its highest, the line in it the median. A square has about 30 to 60 \
                     requests, so one square's percent can be off by about ±13 points by chance; the \
                     median is the steady number. Hover a box for its numbers; the grid below has \
                     every square's."
                }
                {median_spans(&spans)}
                Fold { title: "Each square's accuracy",
                    {square_grids(&squares, bs)}
                }
            }
            if !boxes.is_empty() {
                Fold { title: "What answers cost",
                    Stack { gap: 2,
                        p { style: "font-size: 0.875rem",
                            "Each box is one engine's requests at one load, split by whether the answer is \
                             right. The box spans the middle half of their energy, the line in it the \
                             median; whiskers reach the furthest request within 1.5 box lengths, and \
                             circles mark up to five past them, the furthest labelled where it is ten \
                             times the median or more. A request's energy is its share of what the Mac \
                             spent while it ran, so it falls as more users share the Mac. The wrong \
                             answers' box shows what wrong answers cost: one that runs to the length \
                             limit sits far to the right. The axis is logarithmic."
                        }
                        {box_plots(&boxes, "J")}
                    }
                }
            }
        }
    }
}

/// One square of the summary map, as the accuracy plot reads it on one Mac: its users count, its
/// prompt-length bucket, and each side's percent right there, scratchy's then its rival's
/// ([`buckets::percent_right_in`], the square's own tooltip's), None a side scored none.
struct Square {
    users: u32,
    bucket: usize,
    sides: [Option<f64>; 2],
}

/// A model's squares on one Mac, as the summary map draws them: the cells it pairs
/// ([`datasets::cells`]) against the rival it pairs them with, and each users count and bucket
/// either side scored.
fn squares_of(m: &Model, dataset: &str, bs: buckets::Buckets) -> (Option<Engine>, Vec<Square>) {
    let rival = rival_of(m, dataset);
    let by = |e: Engine| -> BTreeMap<u32, &TaskCell> {
        (datasets::cells(m, e, dataset).into_iter())
            .map(|c| (c.conc, c))
            .collect()
    };
    let sides = [Some(by(Engine::Scratchy)), rival.map(by)];
    let users: BTreeSet<u32> = (sides.iter().flatten())
        .flat_map(|cells| cells.keys().copied())
        .collect();
    let squares = (users.into_iter())
        .flat_map(|u| (0..bs.len()).map(move |b| (u, b)))
        .filter_map(|(users, bucket)| {
            let at = sides
                .each_ref()
                .map(|cells| buckets::percent_right_in(cells.as_ref()?.get(&users)?, bs, bucket));
            at.iter().any(Option::is_some).then_some(Square {
                users,
                bucket,
                sides: at,
            })
        })
        .collect();
    (rival, squares)
}

/// The lowest, median and highest of `values`; None for none.
fn low_median_high(values: Vec<f64>) -> Option<(f64, f64, f64)> {
    let low = values.iter().copied().reduce(f64::min)?;
    let high = values.iter().copied().reduce(f64::max)?;
    Some((low, super::numbers::median(values)?, high))
}

/// The accuracy plot's rows: a model each, in the order the section reads them, a line an engine
/// over every square it has on every Mac, scratchy first; none for a model with no square.
fn square_spans(
    squares: &[(&str, &Model, Option<Engine>, Vec<Square>)],
) -> Vec<(String, Vec<Span>)> {
    // Each model's squares a side: the engine, its class, its percents and the Macs they are on.
    type Side = (Engine, &'static str, Vec<f64>, Vec<String>);
    let mut models: Vec<(String, Vec<Side>)> = Vec::new();
    for (chip, m, rival, sq) in squares {
        let k = match models.iter().position(|(stem, _)| *stem == m.stem) {
            Some(k) => k,
            None => {
                models.push((m.stem.clone(), Vec::new()));
                models.len() - 1
            }
        };
        let engines = [Some((Engine::Scratchy, "s1")), rival.map(|e| (e, "s2"))];
        for (side, engine) in engines.into_iter().enumerate() {
            let Some((e, class)) = engine else { continue };
            let values: Vec<f64> = sq.iter().filter_map(|s| s.sides[side]).collect();
            if values.is_empty() {
                continue;
            }
            let sides = &mut models[k].1;
            let at = match sides.iter().position(|(f, _, _, _)| *f == e) {
                Some(at) => at,
                None => {
                    sides.push((e, class, Vec::new(), Vec::new()));
                    sides.len() - 1
                }
            };
            sides[at].2.extend(values);
            sides[at].3.push(chip.to_string());
        }
    }
    (models.into_iter())
        .map(|(stem, sides)| {
            let spans = (sides.into_iter())
                .filter_map(|(e, class, values, chips)| {
                    let n = values.len();
                    let (low, median, high) = low_median_high(values)?;
                    let p = |v: f64| format!("{v:.0}%");
                    Some(Span {
                        class,
                        name: e.label().to_string(),
                        low,
                        median,
                        high,
                        tip: Tip {
                            head: format!("{}, {stem}", e.label()),
                            tag: None,
                            rows: vec![
                                ("Median", p(median)),
                                ("Lowest", p(low)),
                                ("Highest", p(high)),
                                ("Squares", crate::thousands(n)),
                                ("Machines", chips.join(", ")),
                            ],
                            accuracy: None,
                        },
                    })
                })
                .collect::<Vec<Span>>();
            (stem, spans)
        })
        .filter(|(_, spans)| !spans.is_empty())
        .collect()
}

/// Every square's two percents, a small grid a model and Mac: a row a users count, a column a
/// prompt-length bucket, scratchy's percent then its rival's, each a chip in its series colour,
/// a dimmed dash where a side scored none. So each box's points are there to trace.
fn square_grids(
    squares: &[(&str, &Model, Option<Engine>, Vec<Square>)],
    bs: buckets::Buckets,
) -> Element {
    let mut stems: Vec<&str> = Vec::new();
    for (_, m, _, _) in squares {
        if !stems.contains(&m.stem.as_str()) {
            stems.push(&m.stem);
        }
    }
    let users_label = |u: u32| format!("{u} user{}", if u == 1 { "" } else { "s" });
    let side = |v: Option<f64>, class: &str| match v {
        Some(v) => rsx! { Chip { color: colour(class), label: format!("{v:.0}%") } },
        None => rsx! { span { style: "opacity: 0.65; margin-left: 0.2rem", "—" } },
    };
    rsx! {
        Stack { gap: 4,
            for stem in stems {
                Stack { gap: 2,
                    strong { style: "font-size: 0.875rem", "{stem}" }
                    div { style: "display: flex; flex-wrap: wrap; gap: 1rem 2rem",
                        for (chip, _, rival, sq) in squares.iter().filter(|(_, m, _, _)| m.stem == stem) {
                            {
                                let mut users: Vec<u32> = sq.iter().map(|s| s.users).collect();
                                users.dedup();
                                let vs = rival.map_or("scratchy alone".to_string(), |e| format!("scratchy | {}", e.label()));
                                rsx! {
                                    div { style: "display: grid; width: max-content; grid-template-columns: max-content repeat({bs.len()}, max-content); column-gap: 0.75rem; row-gap: 0.25rem; font-size: 0.75rem; align-items: center",
                                        div { style: "grid-column: 1 / -1; font-weight: 600", "{chip}" }
                                        div { style: "opacity: 0.65", "{vs}" }
                                        for (label, _) in bs.iter() {
                                            div { style: "opacity: 0.65", "{label}" }
                                        }
                                        for u in users {
                                            div { "{users_label(u)}" }
                                            for b in 0..bs.len() {
                                                {
                                                    let at = sq.iter().find(|s| s.users == u && s.bucket == b);
                                                    rsx! {
                                                        div { style: "display: flex; white-space: nowrap",
                                                            {side(at.and_then(|s| s.sides[0]), "s1")}
                                                            {side(at.and_then(|s| s.sides[1]), "s2")}
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One row of [`accuracy_view`]'s cost plot: the model's stem, the Mac it ran on, the row's label (the
/// Mac, and its users count where the model scored several), and each engine's cell there,
/// scratchy first, with its series class.
struct ScoredRow<'a> {
    stem: &'a str,
    chip: &'a str,
    label: String,
    cells: Vec<(Engine, &'static str, &'a TaskCell)>,
}

/// The rows [`accuracy_view`]'s cost plot draws, in the order the section reads its models: a row a
/// Mac a model ran on and a users count it scored, each with scratchy's cell and its rival's.
fn scored_rows<'a>(dataset: &str, pairs: &[(&'a str, &'a Model)]) -> Vec<ScoredRow<'a>> {
    let mut rows = Vec::new();
    for &(chip, m) in pairs {
        let mut engines = vec![Engine::Scratchy];
        engines.extend(rival_of(m, dataset));
        let mut users: Vec<u32> = (engines.iter())
            .flat_map(|&e| accuracy_cells(e.tasks(m), dataset))
            .map(|c| c.conc)
            .collect();
        users.sort_unstable();
        users.dedup();
        for &u in &users {
            let cells: Vec<(Engine, &'static str, &TaskCell)> = (engines.iter().zip(["s1", "s2"]))
                .filter_map(|(&e, class)| {
                    let c =
                        (accuracy_cells(e.tasks(m), dataset).into_iter()).find(|c| c.conc == u)?;
                    Some((e, class, c))
                })
                .collect();
            if cells.is_empty() {
                continue;
            }
            let label = match users.len() {
                1 => chip.to_string(),
                _ => format!("{chip}, {u} user{}", if u == 1 { "" } else { "s" }),
            };
            rows.push(ScoredRow {
                stem: &m.stem,
                chip,
                label,
                cells,
            });
        }
    }
    rows
}

/// `rows` grouped by model, in their order: a group a model, its rows each its label and what
/// `mark` makes of it.
fn by_model<T>(
    rows: &[ScoredRow],
    mut mark: impl FnMut(&ScoredRow) -> T,
) -> Vec<(String, Vec<(String, T)>)> {
    let mut groups: Vec<(String, Vec<(String, T)>)> = Vec::new();
    for r in rows {
        let row = (r.label.clone(), mark(r));
        match groups.iter_mut().find(|(stem, _)| stem == r.stem) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((r.stem.to_string(), vec![row])),
        }
    }
    groups
}

/// How many times its box's median a request's joules are for its circle to carry its value: a
/// runaway, not the spread's ordinary tail.
const RUNAWAY: f64 = 10.0;

/// The most requests past a box's whiskers it marks as circles.
const OUTLIERS: usize = 5;

/// Positive values as a box plot on a log axis draws them: quartiles and median, whiskers to the
/// furthest value within 1.5 times the box's length of it as the log axis draws them, and the
/// [`OUTLIERS`] furthest values past them, by their distance from the median on that axis, in
/// ascending order. None for no values.
fn spread(values: &[f64]) -> Option<Spread> {
    let mut v: Vec<f64> = values.iter().copied().filter(|&x| x > 0.0).collect();
    v.sort_by(f64::total_cmp);
    let q = |p| super::quantile(&v, p);
    let (q1, median, q3) = (q(25.0)?, q(50.0)?, q(75.0)?);
    let reach = 1.5 * (q3.ln() - q1.ln());
    let within = |x: &f64| (q1.ln() - reach..=q3.ln() + reach).contains(&x.ln());
    let (low, high) = (
        *v.iter().find(|x| within(x))?,
        *v.iter().rfind(|x| within(x))?,
    );
    let mut outliers: Vec<f64> = v.iter().copied().filter(|x| !within(x)).collect();
    outliers.sort_by(|a, b| {
        (b.ln() - median.ln())
            .abs()
            .total_cmp(&(a.ln() - median.ln()).abs())
    });
    outliers.truncate(OUTLIERS);
    outliers.sort_by(f64::total_cmp);
    Some(Spread {
        low,
        q1,
        median,
        q3,
        high,
        outliers,
    })
}

/// A cell's requests whose answers were `right` (or wrong): each one's joules and its index in
/// the order sent, those that kept both a score and joules. None where the cell kept no
/// requests' joules or scores.
fn joules_where(c: &TaskCell, right: bool) -> Option<Vec<(f64, usize)>> {
    let (j, r) = (c.task_joules.as_deref()?, c.task_right.as_deref()?);
    Some(
        (j.iter().zip(r).enumerate())
            .filter_map(|(k, (j, r))| ((*r)? == right).then_some(((*j)?, k)))
            .collect(),
    )
}

/// Joules with a unit, whole and grouped from 100 J: "3,843 J", "23.4 J".
fn joules_unit(v: f64) -> String {
    match v {
        v if v >= 100.0 => format!("{} J", crate::thousands(v.round() as usize)),
        v => format!("{} J", joules(Some(v))),
    }
}

/// One request's cost, as a box's furthest one reads: its joules, its time end to end, and its
/// answer's tokens, where the cell kept them.
fn request_cost(c: &TaskCell, k: usize, j: f64) -> String {
    let mut parts = vec![joules_unit(j)];
    if let Some(t) = (c.e2els_ms.as_deref()).and_then(|t| *t.get(k)?) {
        parts.push(ms(Some(t)));
    }
    if let Some(n) = (c.decode_tokens.as_deref()).and_then(|d| *d.get(k)?) {
        parts.push(format!("{} tokens", crate::thousands(n as usize + 1)));
    }
    parts.join(", ")
}

/// One engine's box of a cell's `right` (or wrong) requests' joules, with its tooltip's rows; or
/// why it has none.
fn cost_box(r: &ScoredRow, e: Engine, class: &'static str, c: &TaskCell, right: bool) -> BoxMark {
    let outcome = if right { "right" } else { "wrong" };
    let mut rows = vec![
        ("Model", r.stem.to_string()),
        ("Machine", r.chip.to_string()),
        ("Load", load_label(c)),
    ];
    let at = match joules_where(c, right) {
        _ if mostly_failed(c) => Err(no_accuracy(c)),
        None => Err("no energy a request".to_string()),
        Some(js) => {
            let values: Vec<f64> = js.iter().map(|&(j, _)| j).collect();
            match spread(&values) {
                None => Err(format!("no {outcome} answers")),
                Some(b) => {
                    let past = values.iter().filter(|&&v| v < b.low || v > b.high).count();
                    let furthest = (b.outliers.iter().copied()).max_by(|a, z| {
                        (a.ln() - b.median.ln())
                            .abs()
                            .total_cmp(&(z.ln() - b.median.ln()).abs())
                    });
                    let scored = c.task_right.iter().flatten().flatten().count();
                    rows.push((
                        "Answers",
                        format!(
                            "{} {outcome} of {}",
                            crate::thousands(values.len()),
                            crate::thousands(scored)
                        ),
                    ));
                    rows.push(("Median", joules_unit(b.median)));
                    rows.push((
                        "Middle half",
                        format!("{} to {}", joules_unit(b.q1), joules_unit(b.q3)),
                    ));
                    rows.push((
                        "Whiskers",
                        format!("{} to {}", joules_unit(b.low), joules_unit(b.high)),
                    ));
                    if past > 0 {
                        rows.push(("Past the whiskers", crate::thousands(past)));
                    }
                    let label = furthest.and_then(|f| {
                        let k = js.iter().find(|&&(j, _)| j == f).map_or(0, |&(_, k)| k);
                        rows.push(("Furthest", request_cost(c, k, f)));
                        (f >= RUNAWAY * b.median).then(|| joules_unit(f))
                    });
                    Ok((b, label))
                }
            }
        }
    };
    BoxMark {
        class,
        name: e.label().to_string(),
        at,
        tip: Tip {
            head: format!("{}, {outcome} answers", e.label()),
            tag: None,
            rows,
            accuracy: None,
        },
    }
}

/// [`accuracy_view`]'s cost plot: [`scored_rows`], each split into its right and its
/// wrong answers, a box an engine of the joules its requests spent; the rows that kept them.
fn cost_boxes(rows: &[ScoredRow]) -> Vec<BoxGroup> {
    let mut groups: Vec<BoxGroup> = by_model(rows, |r| {
        ([true, false].into_iter())
            .map(|right| {
                let marks = (r.cells.iter())
                    .map(|&(e, class, c)| cost_box(r, e, class, c, right))
                    .collect();
                (
                    if right {
                        "right answers"
                    } else {
                        "wrong answers"
                    },
                    marks,
                )
            })
            .collect()
    });
    // A row none of whose cells kept their requests' joules draws nothing, nor a model with none.
    for (_, rows) in &mut groups {
        rows.retain(|(_, outcomes)| {
            (outcomes.iter()).any(|(_, ms)| ms.iter().any(|m| m.at.is_ok()))
        });
    }
    groups.retain(|(_, rows)| !rows.is_empty());
    groups
}

/// [`tasks_table`]'s rows of one workload: its detail in a dataset's section. Nothing for a model
/// that did not run it.
pub fn detail_table(m: &Model, dataset: &str) -> Element {
    table(m, Some(dataset))
}

/// Whether a cell belongs in `dataset`'s table: its own, and its scored cell's
/// ([`datasets::Dataset::scored`]), for MuSiQue MuSiQue over more tasks.
fn of_dataset(c: &TaskCell, dataset: &str) -> bool {
    c.workload == dataset || datasets::of(dataset).and_then(|d| d.scored) == Some(&c.workload)
}

/// One engine's cells that are `dataset`'s accuracy rows: scored, their answers their own. Where
/// the dataset has a cell run for its accuracy ([`datasets::Dataset::scored`]) and the engine ran
/// one, that one: MuSiQue's 1-user timing cell, scored along the way over a handful of tasks, is
/// no accuracy row (#1208). Where it ran none, its cells drawn from a share of the dev set
/// (`--task-share`): every MuSiQue cell is timed and scored alike, one a users count (#994).
fn accuracy_cells<'a>(cells: &'a [TaskCell], dataset: &str) -> Vec<&'a TaskCell> {
    let graded = |c: &&TaskCell| !c.timed_answers && c.accuracy.is_some();
    let Some(scored) = datasets::of(dataset).and_then(|d| d.scored) else {
        return cells
            .iter()
            .filter(|c| c.workload == dataset)
            .filter(graded)
            .collect();
    };
    let own: Vec<&TaskCell> = (cells.iter())
        .filter(|c| c.workload == scored)
        .filter(graded)
        .collect();
    if !own.is_empty() {
        return own;
    }
    (cells.iter())
        .filter(|c| c.workload == dataset && c.task_share.is_some())
        .filter(graded)
        .collect()
}

fn table(m: &Model, only: Option<&str>) -> Element {
    let ours: Vec<&TaskCell> = (Engine::Scratchy.tasks(m).iter())
        .filter(|c| only.is_none_or(|w| of_dataset(c, w)))
        .collect();
    if ours.is_empty() {
        return rsx! {};
    }
    let mut cells = ours;
    cells.sort_by_key(|c| (datasets::order(&c.workload), c.conc));
    // The open-loop note, only where the run timed its cells open loop (`--open-loop`).
    let open_loop = cells.iter().any(|c| c.load.as_deref() == Some("rate"));
    // A column of scratchy's guesses kept, only where a run recorded its speed-up helper's.
    let drafted = cells.iter().any(|c| c.spec_decode.is_some());
    let (headers, abouts) = columns(drafted);
    rsx! {
        Table {
            headers,
            abouts,
            for c in cells {
                {
                    let name = cell_label(c);
                    let them = rival(m, &c.workload, c.conc);
                    let ttft = them.and_then(|(_, r)| ttft_times(c, r));
                    let total = them.and_then(|(_, r)| total_times(c, r));
                    let spent = them.and_then(|(_, r)| energy_times(c, r));
                    // A borrowed rival says which run it is from, as the grid's borrowed engines do.
                    let vs = them.map_or_else(
                        || "—".to_string(),
                        |(e, r)| match &r.borrowed_from {
                            Some(when) => format!("{} (from {})", e.label(), when.month_day()),
                            None => e.label().to_string(),
                        },
                    );
                    rsx! {
                        TableRow {
                            TableCell { "{name}" }
                            TableCell { "{load_label(c)}" }
                            if c.measured() {
                                // A cell where some requests failed covers only the others: marked,
                                // as the random cells are.
                                TableCell { "{ms(c.median_ttft_ms)}{failed(c)}" }
                                TableCell { "{ms(c.median_e2el_ms)}" }
                                TableCell { "{n(c.answer_tokens())}" }
                                TableCell { "{n(c.mean_cached_tokens)}" }
                                if drafted {
                                    TableCell { {kept(c.spec_decode.as_ref()).unwrap_or_else(|| DASH.to_string())} }
                                }
                                TableCell { "{joules(per_request(c))}" }
                                TableCell { "{joules(per_token(c))}" }
                            } else {
                                TableCell { colspan: if drafted { 7 } else { 6 }, "no answers" }
                            }
                            TableCell { "{vs}" }
                            // A rival that mostly failed says so, rather than leave its ratios blank.
                            if let Some(why) = them.and_then(|(_, r)| no_ratio(r)) {
                                TableCell { colspan: 3, "{why}" }
                            } else {
                                TableCell { "{x(ttft)}" }
                                TableCell { "{x(total)}" }
                                TableCell { "{x(spent)}" }
                            }
                        }
                    }
                }
            }
        }
        if open_loop {
            p { style: "font-size: 0.875rem",
                "Load: an open-loop cell offers its requests at a fixed rate, a fraction of scratchy's \
                 own one-user rate on that model and workload (1 user (base)), and every engine is \
                 offered the same rate. Engines are compared at equal traffic: one slower than \
                 scratchy at one user is offered more than it gets through alone, so it queues, and \
                 its first token comes later."
            }
        }
    }
}

/// The workloads a model's dataset cells cover, in the page's order: the overview's columns.
pub fn workloads(m: &Model) -> Vec<&str> {
    let mut ws: Vec<&str> = Engine::Scratchy
        .tasks(m)
        .iter()
        .map(|c| c.workload.as_str())
        .collect();
    ws.sort_by_key(|w| datasets::order(w));
    ws.dedup();
    ws
}

/// A cell's load as the page names it: "1 user (base)" for the closed-loop cell the rates are
/// fractions of, "0.42/s" for an open-loop one, "N users" for a closed-loop one (older runs, and
/// the accuracy cell).
pub fn load_label(c: &TaskCell) -> String {
    match (c.load.as_deref(), c.request_rate) {
        (Some("base"), _) => "1 user (base)".to_string(),
        (Some("rate"), Some(r)) => format!("{r:.2}/s"),
        _ if c.conc == 1 => "1 user".to_string(),
        _ => format!("{} users", c.conc),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square's accuracy is its cell's right answers over its scored requests in its prompt-length
    /// bucket, as few as they are; none in a bucket nothing was scored in, nor for a timed cell.
    #[test]
    fn a_squares_accuracy_is_its_right_answers_over_its_scored_requests() {
        let mut c: TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag", "conc": 1, "completed": 8,
            "prompt_tokens": [2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000],
            "task_right": [true, true, true, false, false, false, false, false],
        }))
        .unwrap();
        assert_eq!(
            buckets::percent_right_in(&c, buckets::MUSIQUE, 0),
            Some(37.5)
        );
        assert_eq!(
            buckets::percent_right_in(&c, buckets::MUSIQUE, 3),
            None,
            "no request"
        );
        c.timed_answers = true;
        assert_eq!(
            buckets::percent_right_in(&c, buckets::MUSIQUE, 0),
            None,
            "not scored"
        );
    }

    /// A dataset cell's energy, where its run kept it: joules a request and an output token; and
    /// how many times less scratchy spent a request than the rival, where the answers compare, as
    /// the total time is.
    #[test]
    fn a_dataset_cells_energy_is_a_request_and_a_token() {
        let cell = |tokens: f64, j: f64, accuracy: Option<f64>| -> TaskCell {
            serde_json::from_value(serde_json::json!({
                "workload": "rag", "conc": 1, "completed": 8, "num_tasks": 8,
                "accuracy": accuracy, "capped_answers": 0,
                "mean_output_tokens": tokens,
                "energy": {"soc_j": j * 8.0, "window_s": 20.0, "j_per_request": j,
                    "j_per_output_token": j / tokens,
                    "j_per_right_answer": accuracy.filter(|&a| a > 0.0).map(|a| j / a)},
            }))
            .unwrap()
        };
        let ours = cell(100.0, 40.0, Some(0.5));
        assert_eq!(joules(per_request(&ours)), "40.0");
        assert_eq!(joules(per_token(&ours)), "0.40");
        // A third less energy a request than the rival's: x1.50.
        assert_eq!(
            energy_times(&ours, &cell(100.0, 60.0, Some(0.5))),
            Some(1.5)
        );
        // Answers forced to different lengths: no ratio, as for the total time. Answers ending on
        // their own compare at any length.
        let forced = |c: TaskCell| TaskCell {
            timed_answers: true,
            ..c
        };
        assert_eq!(
            energy_times(&forced(ours.clone()), &forced(cell(200.0, 60.0, Some(0.5)))),
            None
        );
        assert_eq!(
            energy_times(&ours, &cell(200.0, 60.0, Some(0.5))),
            Some(1.5)
        );
        // A run from before cells kept energy.
        let old: TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag", "conc": 1, "completed": 8,
        }))
        .unwrap();
        assert_eq!(joules(per_request(&old)), "—");
    }

    /// A cell most of whose requests failed shows no accuracy, energy or ratio, on either side of
    /// a pair, and says how many of its requests answered.
    #[test]
    fn a_mostly_failed_cell_shows_no_accuracy_energy_or_ratio() {
        let cell = |completed: u32, failed: u32| -> TaskCell {
            serde_json::from_value(serde_json::json!({
                "workload": "rag-accuracy", "conc": 4, "completed": completed, "failed": failed,
                "num_tasks": completed + failed, "accuracy": 0.06, "capped_answers": 0, "mean_output_tokens": 30.0,
                "median_ttft_ms": 100.0, "median_e2el_ms": 1000.0,
                "energy": {"soc_j": 6500.0, "window_s": 144.0, "j_per_request": 2.7,
                    "j_per_output_token": 0.09, "j_per_right_answer": 48.4},
            }))
            .unwrap()
        };
        let broken = cell(268, 2147);
        let whole = cell(2415, 0);
        assert_eq!(accuracy(&broken), None);
        assert_eq!(no_accuracy(&broken), "268 of 2,415 answered");
        assert_eq!(joules(per_request(&broken)), "—");
        assert_eq!(joules(per_token(&broken)), "—");
        for (a, b) in [(&broken, &whole), (&whole, &broken)] {
            assert_eq!(ttft_times(a, b), None);
            assert_eq!(total_times(a, b), None);
            assert_eq!(energy_times(a, b), None);
        }
        // A few failures leave the rest standing.
        let few = cell(2400, 15);
        assert_eq!(accuracy(&few), Some(0.06));
        assert_eq!(ttft_times(&few, &whole), Some(1.0));
    }

    /// A model's squares on one Mac are each users count and prompt-length bucket either side
    /// scored, scratchy's percent then its rival's, the rival's empty where it scored none; and a
    /// model's box per engine runs from its lowest square to its highest, its median between.
    #[test]
    fn a_models_accuracy_box_is_over_its_squares() {
        let cell = |conc: u32, prompts: &[u32], right: &[bool]| {
            serde_json::json!({"workload": "rag", "conc": conc, "completed": prompts.len(),
                "prompt_tokens": prompts, "task_right": right})
        };
        let m: Model = serde_json::from_value(serde_json::json!({
            "stem": "nemotron-3-nano-30b-a3b", "model_id": "m", "built": true,
            // scratchy: 50% under 2.3k tokens and 75% over 2.85k at 1 user, 25% under 2.3k at 2.
            "tasks": [
                cell(1, &[2000, 2000, 3000, 3000, 3000, 3000], &[true, false, true, true, true, false]),
                cell(2, &[2000, 2000, 2000, 2000], &[true, false, false, false]),
            ],
            // Its rival at 1 user alone: 100% under 2.3k, 0% over 2.85k.
            "tasks_omlx": [cell(1, &[2000, 3000], &[true, false])],
        }))
        .unwrap();
        let (rival, sq) = squares_of(&m, "rag", buckets::MUSIQUE);
        assert!(rival == Some(Engine::Omlx), "its rival, oMLX");
        let at: Vec<(u32, usize, [Option<f64>; 2])> =
            sq.iter().map(|s| (s.users, s.bucket, s.sides)).collect();
        assert_eq!(
            at,
            [
                (1, 0, [Some(50.0), Some(100.0)]),
                (1, 3, [Some(75.0), Some(0.0)]),
                (2, 0, [Some(25.0), None]),
            ]
        );
        let spans = square_spans(&[("Apple M3 Pro", &m, rival, sq)]);
        let lines: Vec<(&str, f64, f64, f64)> = (spans[0].1.iter())
            .map(|s| (s.class, s.low, s.median, s.high))
            .collect();
        assert_eq!(lines, [("s1", 25.0, 50.0, 75.0), ("s2", 0.0, 50.0, 100.0)]);
    }

    /// Answers forced to one length set their whole time against the rival's only where both ran
    /// about that length, capped or not; answers ending on their own, at any length (#994); a forced
    /// cell never against one answering on its own. The first token's always is.
    #[test]
    fn a_total_ratio_needs_answers_like_for_like() {
        let cell = |tokens: f64, capped: u32| TaskCell {
            workload: "rag".into(),
            conc: 1,
            completed: Some(8),
            failed: Some(0),
            median_ttft_ms: Some(100.0),
            median_e2el_ms: Some(1000.0),
            mean_output_tokens: Some(tokens),
            total_output_tokens: None,
            mean_cached_tokens: None,
            accuracy: None,
            capped_answers: Some(capped),
            num_tasks: Some(8),
            load: None,
            request_rate: None,
            timed_answers: true,
            timed_out: false,
            median_tpot_ms: None,
            output_throughput: None,
            ttfts_ms: None,
            e2els_ms: None,
            prompt_tokens: None,
            tpots_ms: None,
            accuracy_by_group: None,
            task_ids: None,
            task_groups: None,
            task_right: None,
            task_share: None,
            task_joules: None,
            task_prefill_joules: None,
            task_decode_joules: None,
            decode_tokens: None,
            borrowed_from: None,
            energy: None,
            spec_decode: None,
        };
        assert_eq!(total_times(&cell(100.0, 0), &cell(105.0, 0)), Some(1.0));
        assert_eq!(
            total_times(&cell(100.0, 0), &cell(150.0, 0)),
            None,
            "longer"
        );
        assert_eq!(
            total_times(&cell(100.0, 0), &cell(100.0, 5)),
            Some(1.0),
            "capped or not"
        );
        assert_eq!(
            ttft_times(&cell(100.0, 0), &cell(50.0, 0)),
            Some(1.0),
            "any length"
        );
        assert_eq!(
            ttft_times(&cell(100.0, 0), &cell(100.0, 5)),
            Some(1.0),
            "a capped rival"
        );
        let mut unknown = cell(100.0, 0);
        unknown.mean_output_tokens = None;
        assert_eq!(total_times(&cell(100.0, 0), &unknown), None, "no length");
        let natural = |tokens: f64, capped: u32| TaskCell {
            timed_answers: false,
            ..cell(tokens, capped)
        };
        assert_eq!(
            total_times(&natural(100.0, 0), &natural(150.0, 0)),
            Some(1.0),
            "their own, any length"
        );
        assert_eq!(
            total_times(&natural(100.0, 0), &natural(100.0, 5)),
            Some(1.0),
            "their own, capped or not"
        );
        assert_eq!(
            total_times(&natural(100.0, 0), &cell(100.0, 0)),
            None,
            "forced against their own"
        );
        assert_eq!(
            unlike_answers(&natural(100.0, 0), &cell(100.0, 0)),
            Some("one engine's answers forced, the other's their own")
        );
    }

    /// A run's workloads, in the order it ran them.
    #[test]
    fn a_runs_workloads_are_read_in_its_order() {
        let name = "apple-m3-pro-2026-10-26T043309Z-2a9661c3.json";
        let run: super::super::data::Run =
            serde_json::from_str(&super::super::tests::fixture_text(name)).unwrap();
        let m = &run.models[0];
        assert_eq!(
            workloads(m),
            ["sharegpt", "rag", "rag-spans", "sharegpt-multi-turn"]
        );
    }

    /// A cell is named by its load: the closed-loop base, an open-loop rate, or (older runs, and
    /// the accuracy cell) a users count.
    #[test]
    fn a_cell_is_named_by_its_load() {
        let cell = |load: Option<&str>, conc: u32, rate: Option<f64>| -> TaskCell {
            serde_json::from_value(serde_json::json!({
                "workload": "rag", "conc": conc, "load": load, "request_rate": rate,
            }))
            .unwrap()
        };
        assert_eq!(load_label(&cell(Some("base"), 0, None)), "1 user (base)");
        assert_eq!(load_label(&cell(Some("rate"), 2, Some(0.4152))), "0.42/s");
        assert_eq!(
            load_label(&cell(None, 4, None)),
            "4 users",
            "a run from before rates"
        );
        assert_eq!(load_label(&cell(None, 1, None)), "1 user");
    }

    /// A model the runs scored no square for draws no accuracy box: its cells timed, their answers
    /// forced to one length.
    #[test]
    fn a_model_with_no_scored_square_draws_no_box() {
        let m: Model = serde_json::from_value(serde_json::json!({
            "stem": "qwen3.5-122b-a10b", "model_id": "m", "built": true,
            "tasks": [{"workload": "rag", "conc": 1, "completed": 2, "timed_answers": true,
                "prompt_tokens": [2000, 3000], "task_right": [false, false]}],
        }))
        .unwrap();
        let (_, sq) = squares_of(&m, "rag", buckets::MUSIQUE);
        assert!(sq.is_empty());
        assert!(square_spans(&[("Apple M3 Pro", &m, None, sq)]).is_empty());
    }

    /// A box on the log axis: quartiles and median, whiskers within 1.5 box lengths as the axis
    /// draws them, and at most five requests past them, the furthest from the median always in.
    #[test]
    fn a_box_marks_the_furthest_requests_past_its_whiskers() {
        // Thirty requests from 10 J to 40 J, a cheap one at 1 J, and six runaways.
        let mut v: Vec<f64> = (0..30).map(|k| 10.0 + f64::from(k)).collect();
        v[29] = 40.0;
        v.extend([1.0, 300.0, 500.0, 900.0, 2000.0, 4000.0, 8000.0]);
        let b = spread(&v).unwrap();
        // Sorted, the 37 put the quartiles at the 10th, 19th and 28th: 18, 27 and 36 J.
        assert_eq!((b.q1, b.median, b.q3), (18.0, 27.0, 36.0));
        assert_eq!(
            (b.low, b.high),
            (10.0, 40.0),
            "the whiskers stop at the ordinary requests"
        );
        assert_eq!(b.outliers, [1.0, 900.0, 2000.0, 4000.0, 8000.0]);
        assert_eq!(spread(&[]), None);
    }

    /// A cell's requests split by their answers: the right ones' box and the wrong ones', each over
    /// its own joules, a runaway wrong answer its wrong box's labelled outlier with its time and
    /// tokens; a cell that kept no joules a request says so.
    #[test]
    fn a_runaway_wrong_answer_stands_out_in_the_wrong_box() {
        // Sixteen requests, right and wrong in turn, the sixth a wrong answer run to the cap; the
        // last unscored.
        let mut right: Vec<Option<bool>> = (0..16).map(|k| Some(k % 2 == 0)).collect();
        right.push(None);
        let mut joules: Vec<f64> = (0..17).map(|k| 20.0 + f64::from(k)).collect();
        let mut e2els: Vec<f64> = (0..17).map(|k| 900.0 + 10.0 * f64::from(k)).collect();
        let mut tokens: Vec<u64> = (0..17).map(|k| 40 + k).collect();
        (joules[5], e2els[5], tokens[5]) = (3843.0, 591_000.0, 2046);
        let mut c: TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag-accuracy", "conc": 4, "completed": 17, "num_tasks": 17,
            "accuracy": 0.5, "capped_answers": 1, "task_right": right,
            "task_joules": joules, "e2els_ms": e2els, "decode_tokens": tokens,
        }))
        .unwrap();
        let row = ScoredRow {
            stem: "nemotron-3-nano-30b-a3b",
            chip: "Apple M3 Pro",
            label: String::new(),
            cells: vec![],
        };
        let wrong = cost_box(&row, Engine::Scratchy, "s1", &c, false);
        let (b, label) = wrong.at.as_ref().unwrap();
        assert_eq!(b.outliers, [3843.0]);
        assert_eq!(label.as_deref(), Some("3,843 J"));
        assert!(
            (wrong.tip.rows.iter())
                .any(|r| *r == ("Furthest", "3,843 J, 591.0 s, 2,047 tokens".into()))
        );
        let right = cost_box(&row, Engine::Scratchy, "s1", &c, true);
        assert!(
            right.at.as_ref().unwrap().0.outliers.is_empty(),
            "the right answers: no runaway"
        );
        c.task_joules = None;
        assert_eq!(
            cost_box(&row, Engine::Scratchy, "s1", &c, false)
                .at
                .err()
                .as_deref(),
            Some("no energy a request")
        );
    }

    /// A scored cell shows its accuracy whatever its answers did: cut off at the length limit, every
    /// one of them, it is still the share right. Only a timed cell, or one most of whose requests
    /// failed, shows none, and says why.
    #[test]
    fn a_cells_accuracy_shows_whatever_its_answers_did() {
        let cell = |capped: u32| -> TaskCell {
            serde_json::from_value(serde_json::json!({
                "workload": "rag-accuracy", "conc": 4, "completed": 400, "num_tasks": 400,
                "accuracy": 0.47, "capped_answers": capped,
            }))
            .unwrap()
        };
        for capped in [0, 331, 400] {
            assert_eq!(accuracy(&cell(capped)), Some(0.47));
        }
        let timed: TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag", "conc": 1, "completed": 8,
        }))
        .unwrap();
        assert_eq!(no_accuracy(&timed), "not scored");
        let mut broken = cell(0);
        broken.completed = Some(80);
        broken.failed = Some(320);
        assert_eq!(accuracy(&broken), None);
        assert_eq!(no_accuracy(&broken), "80 of 400 answered");
    }

    #[test]
    fn times_faster_is_rival_over_scratchy_for_a_time() {
        assert_eq!(times(Some(500.0), Some(1000.0), true), Some(2.0));
        assert_eq!(times(Some(200.0), Some(100.0), false), Some(2.0));
        assert_eq!(times(None, Some(1.0), true), None);
        assert_eq!(times(Some(0.0), Some(1.0), true), None);
    }

    #[test]
    fn a_completions_cell_takes_its_answer_tokens_from_its_total() {
        let c: TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "sharegpt", "conc": 1, "completed": 8, "median_ttft_ms": 165.0,
            "total_output_tokens": 2432,
        }))
        .unwrap();
        assert_eq!(c.answer_tokens(), Some(304.0));
    }
}
