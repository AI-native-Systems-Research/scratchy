//! The real-task view: each dataset workload a model ran, scratchy against the engine it is
//! compared with, on the same tasks (`scr bench serve --dataset-name <workload>`).

use std::collections::{BTreeMap, BTreeSet};

use dioxus::prelude::*;

use crate::carbon::{Chip, Fold, Stack};
use crate::charts::{BoxGroup, BoxMark, Span, Spread, Tip, box_plots, colour, median_spans};

use super::buckets;
use super::data::{Model, RequestTiming, TaskCell};
use super::datasets;
use super::numbers::Engine;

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

/// How many times better scratchy is: `rival / scratchy` for a time (lower is better), `scratchy
/// / rival` for cached tokens. None where either side has no number.
pub fn times(scratchy: Option<f64>, rival: Option<f64>, lower_better: bool) -> Option<f64> {
    let (s, r) = (scratchy?, rival?);
    (s > 0.0 && r > 0.0).then(|| if lower_better { r / s } else { s / r })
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
    let chance = chance_note(&squares);
    let whole = whole_runs(dataset, pairs);
    let boxes = cost_boxes(&scored_rows(dataset, pairs));
    if spans.is_empty() && whole.is_empty() && boxes.is_empty() {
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
                     right end its highest, the line in it the median. {chance} Hover a box for its \
                     numbers; the grid below has every square's."
                }
                {median_spans(&spans)}
                Fold { title: "Each square's accuracy",
                    {square_grids(&squares, bs)}
                }
            }
            if !whole.is_empty() {
                p { style: "font-size: 0.875rem",
                    "Scored only as a whole run, with no square of the summary map, so no box: {whole}."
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
    /// Each side's scored requests there ([`buckets::scored_in`]): what its percent is over.
    scored: [usize; 2],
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
            let cell = |side: usize| sides[side].as_ref()?.get(&users).copied();
            let at = [0, 1].map(|side| buckets::percent_right_in(cell(side)?, bs, bucket));
            let scored = [0, 1].map(|side| {
                at[side]
                    .and(cell(side))
                    .map_or(0, |c| buckets::scored_in(c, bs, bucket))
            });
            at.iter().any(Option::is_some).then_some(Square {
                users,
                bucket,
                sides: at,
                scored,
            })
        })
        .collect();
    (rival, squares)
}

/// What chance does to one square, as the caption says it: the fewest and most requests a square's
/// percent is over, and the margin of a 50% at the median count (95%, ±1.96·√(¼/n)), the widest
/// it is at that count. Empty where no square is scored.
fn chance_note(squares: &[(&str, &Model, Option<Engine>, Vec<Square>)]) -> String {
    let counts: Vec<f64> = (squares.iter())
        .flat_map(|(_, _, _, sq)| sq.iter())
        .flat_map(|s| {
            (0..2)
                .filter(|&k| s.sides[k].is_some())
                .map(|k| s.scored[k] as f64)
        })
        .collect();
    let Some((low, median, high)) = low_median_high(counts) else {
        return String::new();
    };
    let margin = 100.0 * 1.96 * (0.25 / median).sqrt();
    format!(
        "A square's percent is over {low:.0} to {high:.0} scored requests, so it can be off by \
         chance: by about ±{margin:.0} points at the median, {median:.0}; the median of the \
         squares is the steady number."
    )
}

/// The Macs' models whose `dataset` accuracy is a whole run's alone, no square of the summary map
/// scored, each with the percent each side scored there (how many it answered, where most of its
/// requests failed); the order the section reads them.
fn whole_runs(dataset: &str, pairs: &[(&str, &Model)]) -> String {
    let bs = datasets::of(dataset).map_or(buckets::WHOLE, |d| d.buckets);
    let pct = |v: f64| {
        let v = 100.0 * v;
        if v < 1.0 {
            format!("{v:.1}%")
        } else {
            format!("{v:.0}%")
        }
    };
    (pairs.iter())
        .filter(|(_, m)| squares_of(m, dataset, bs).1.is_empty())
        .filter_map(|&(chip, m)| {
            // A side's percent, or how many it answered where most of its requests failed.
            let side = |e: Engine| {
                let c = accuracy_cells(e.tasks(m), dataset).into_iter().next()?;
                let at = accuracy(c).map_or_else(|| no_accuracy(c), pct);
                Some(format!("{} {at}", e.label()))
            };
            // The rival that scored the run: its timed cells, if any, are no square either.
            let rival = (Engine::RIVALS.into_iter())
                .find(|&e| !accuracy_cells(e.tasks(m), dataset).is_empty());
            let sides: Vec<String> = std::iter::once(Engine::Scratchy)
                .chain(rival)
                .filter_map(side)
                .collect();
            (!sides.is_empty()).then(|| format!("{} on the {chip} ({})", m.stem, sides.join(", ")))
        })
        .collect::<Vec<_>>()
        .join("; ")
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

    /// A cell most of whose requests failed shows no accuracy and says how many of its requests
    /// answered; a few failures leave the rest standing.
    #[test]
    fn a_mostly_failed_cell_shows_no_accuracy() {
        let cell = |completed: u32, failed: u32| -> TaskCell {
            serde_json::from_value(serde_json::json!({
                "workload": "rag-accuracy", "conc": 4, "completed": completed, "failed": failed,
                "num_tasks": completed + failed, "accuracy": 0.06, "capped_answers": 0,
                "mean_output_tokens": 30.0, "median_ttft_ms": 100.0, "median_e2el_ms": 1000.0,
            }))
            .unwrap()
        };
        let broken = cell(268, 2147);
        assert_eq!(accuracy(&broken), None);
        assert_eq!(no_accuracy(&broken), "268 of 2,415 answered");
        // A few failures leave the rest standing.
        let few = cell(2400, 15);
        assert_eq!(accuracy(&few), Some(0.06));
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
        // Its squares are over 2, 4 and 4 requests and the rival's over 1 and 1: the median is 2.
        let (rival, sq) = squares_of(&m, "rag", buckets::MUSIQUE);
        assert_eq!(
            chance_note(&[("Apple M3 Pro", &m, rival, sq)]),
            "A square's percent is over 1 to 4 scored requests, so it can be off by chance: by \
             about ±69 points at the median, 2; the median of the squares is the steady number."
        );
    }

    /// A model scored only as a whole run, no square scored, is named under the boxes with each
    /// side's whole-run percent, or how many it answered where most failed; one with a square is
    /// not.
    #[test]
    fn a_model_scored_only_as_a_whole_run_is_named_under_the_boxes() {
        let whole = |a: f64, done: u32| {
            serde_json::json!({"workload": "rag-accuracy", "conc": 4, "completed": done,
                "failed": 400 - done, "num_tasks": 400, "accuracy": a})
        };
        let m: Model = serde_json::from_value(serde_json::json!({
            "stem": "nemotron-3-super-120b-a12b", "model_id": "m", "built": true,
            "tasks": [whole(0.63, 400)], "tasks_omlx": [whole(0.002, 9)],
        }))
        .unwrap();
        let squared: Model = serde_json::from_value(serde_json::json!({
            "stem": "gpt-oss-20b", "model_id": "m", "built": true,
            "tasks": [{"workload": "rag", "conc": 1, "completed": 1, "prompt_tokens": [2000],
                "task_right": [true]}],
        }))
        .unwrap();
        assert_eq!(
            whole_runs("rag", &[("Apple M5 Max", &m), ("Apple M5 Max", &squared)]),
            "nemotron-3-super-120b-a12b on the Apple M5 Max (scratchy 63%, oMLX 9 of 400 answered)"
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
}
