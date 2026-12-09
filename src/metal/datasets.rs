//! The page by dataset: which datasets the shown runs measured, and one section a dataset.

use std::collections::{BTreeMap, BTreeSet};

use dioxus::prelude::*;

use crate::carbon::{
    Alignment, ContentPanel, Definition, Heading, Section, Stack, TabItem, Tabs, Tile,
};
use crate::charts::{
    RATIO_STEPS, STRIPED, ScaleFit, Tip, log2_ratio, ratio_ink, ratio_labels, ratio_scale,
    ratio_step, tip_content, verdict,
};

use super::buckets::{self, Buckets};
use super::data::{At, Model, RequestTiming, Run, TaskCell};
use super::numbers::Engine;
use super::{
    BLOCK_LABELS, ECDF_COLUMN, Entry, MachineRuns, ecdf_chart, engine_key, grid_glance, in_order,
    kept_share, lineup, over_time_charts, request_plots, slug, tasks, users_at,
};

/// A summary square's side: the grid's, so one dataset's map is as small as the grid's are.
const SQUARE: &str = "2.25rem";

/// The random-token grid, read as one more dataset: its rows are the grid's prompt lengths.
pub(super) const RANDOM: &str = "random";

/// What the page knows of a dataset, one row each in [`DATASETS`].
pub(super) struct Dataset {
    /// Its key: its workload in the run file (`--dataset-name`), or [`RANDOM`].
    pub key: &'static str,
    /// Its name on the page.
    pub label: &'static str,
    /// What it measures.
    pub about: &'static str,
    /// Where it comes from, (url, label): the paper, the dataset's own page.
    pub links: &'static [(&'static str, &'static str)],
    /// The workload of its scored cell, a row of its table and not a section of its own:
    /// MuSiQue's, over more tasks for its accuracy alone.
    pub scored: Option<&'static str>,
    /// Whether its tasks are MuSiQue's, drawn as the run's `task_sample` says: a change of
    /// sampling is a change of its questions, and of no other dataset's.
    pub sampled: bool,
    /// The turns of each of its tasks: a conversation's, 1 for a single question.
    pub turns: u32,
    /// Its summary map's prompt-length columns.
    pub buckets: Buckets,
}

/// A dataset of nothing but its name: one question a task, its prompts in one bucket.
const fn plain(key: &'static str, label: &'static str, about: &'static str) -> Dataset {
    Dataset {
        key,
        label,
        about,
        links: &[],
        scored: None,
        sampled: false,
        turns: 1,
        buckets: buckets::WHOLE,
    }
}

/// Every dataset the page knows, in its order: the quick run's workloads first, the random-token
/// grid last.
const DATASETS: [Dataset; 9] = [
    plain(
        "sharegpt",
        "ShareGPT chat",
        "real chat prompts, one turn each",
    ),
    Dataset {
        links: &[
            ("https://arxiv.org/abs/2108.00573", "the paper"),
            ("https://github.com/stonybrooknlp/MuSiQue", "the dataset"),
        ],
        scored: Some("rag-accuracy"),
        sampled: true,
        buckets: buckets::MUSIQUE,
        ..plain(
            "rag",
            "MuSiQue",
            "multi-document QA, MuSiQue: a question over its passages",
        )
    },
    Dataset {
        sampled: true,
        buckets: buckets::MUSIQUE,
        ..plain(
            "rag-spans",
            "RAG, passage reuse",
            "the RAG tasks through scratchy's span cache",
        )
    },
    Dataset {
        turns: 4,
        ..plain(
            "sharegpt-multi-turn",
            "ShareGPT conversations",
            "each turn with the turns before it",
        )
    },
    plain(
        "longbench",
        "LongBench",
        "LongBench v2 short: long documents",
    ),
    plain(
        "shared-prefix",
        "Shared prompt",
        "short questions sharing one long system prompt",
    ),
    plain(
        "shared-prefix-control",
        "Shared prompt, no reuse",
        "the same, every prompt its own",
    ),
    Dataset {
        sampled: true,
        buckets: buckets::MUSIQUE,
        ..plain(
            "rag-accuracy",
            "MuSiQue, scored",
            "RAG over more tasks, for its accuracy alone: 100 on a quick run, 400 or the whole dev \
             set on a full one",
        )
    },
    plain(
        RANDOM,
        "Random tokens",
        "random-token prompts at fixed lengths, the matrix's diagnostic grid (--random)",
    ),
];

/// A dataset's row; None for one the page does not know yet.
pub(super) fn of(key: &str) -> Option<&'static Dataset> {
    DATASETS.iter().find(|d| d.key == key)
}

/// A dataset's place in the page's order; one the page does not know goes last.
pub(super) fn order(key: &str) -> usize {
    (DATASETS.iter().position(|d| d.key == key)).unwrap_or(DATASETS.len())
}

/// Whether `workload` is another dataset's scored cell ([`Dataset::scored`]).
pub(super) fn is_scored(workload: &str) -> bool {
    DATASETS.iter().any(|d| d.scored == Some(workload))
}

/// Whether `workload`'s tasks are drawn as the run's `task_sample` says ([`Dataset::sampled`]).
pub(super) fn sampled(workload: &str) -> bool {
    of(workload).is_some_and(|d| d.sampled)
}

/// Every dataset a shown model measured, in the page's order, then [`RANDOM`] if any shown model
/// measured the random-token grid. A model counts by every run of it on each machine, in `all`,
/// the runs a newer one replaced too: a run of one dataset leaves another's section standing.
pub(super) fn shown<'a>(
    machines: &BTreeMap<&str, MachineRuns<'_>>,
    all: &BTreeMap<&str, MachineRuns<'a>>,
) -> Vec<&'a str> {
    let every = || {
        (machines.iter())
            .filter_map(|(chip, mr)| Some((mr, all.get(chip)?)))
            .flat_map(|(mr, every)| {
                (every.models.iter())
                    .filter(|(stem, _)| mr.latest(stem).is_some())
                    .flat_map(|(_, es)| es.iter().copied())
            })
    };
    let mut shown: Vec<&'a str> = Vec::new();
    for e in every() {
        // A scored cell is its dataset's, a row of its detail table, not a section of its own.
        for w in tasks::workloads(e.m).into_iter().filter(|&w| !is_scored(w)) {
            if !shown.contains(&w) {
                shown.push(w);
            }
        }
    }
    if every().any(|e| ran_grid(e.m)) {
        shown.push(RANDOM);
    }
    shown.sort_by_key(|w| order(w));
    shown
}

/// A dataset's name on the page: its label, or for a workload the page does not know yet its own
/// name, so it keeps a link and section of its own.
pub(super) fn title(dataset: &str) -> String {
    of(dataset).map_or(dataset, |d| d.label).to_string()
}

/// A dataset page's own sections, for the left nav: (anchor, label), the anchors the page's
/// sections carry. Accuracy only where the dataset is scored.
pub(super) fn page_nav(dataset: &str) -> Vec<(String, String)> {
    let id = slug(&title(dataset));
    let mut nav = vec![
        (format!("#{id}"), "EDP".to_string()),
        (
            format!("#{id}-latency"),
            "Latency distributions".to_string(),
        ),
        (format!("#{id}-over-time"), "Over time".to_string()),
    ];
    if of(dataset).is_some_and(|d| d.scored.is_some()) {
        nav.insert(1, (format!("#{id}-accuracy"), "Accuracy".to_string()));
    }
    nav
}

/// Whether a model's run measured the random-token grid.
fn ran_grid(m: &Model) -> bool {
    (m.scaling.iter().flatten()).any(|c| matches!(c.at, At::Grid { .. }))
}

/// Whether a model's run measured `dataset`: the grid for [`RANDOM`], else scratchy's cells of it.
fn measures(dataset: &str, m: &Model) -> bool {
    match dataset {
        RANDOM => ran_grid(m),
        w => tasks::workloads(m).contains(&w),
    }
}

/// Each shown machine's runs as `dataset`'s section reads them: from `all`, the runs a newer one
/// replaced too, each shown model's entries only those that measured the dataset, so its newest
/// is the newest run that did. The machine's runs are the page's, and any older one a model's
/// numbers come from.
fn measured<'a>(
    dataset: &str,
    machines: &BTreeMap<&str, MachineRuns<'_>>,
    all: &BTreeMap<&'a str, MachineRuns<'a>>,
) -> BTreeMap<&'a str, MachineRuns<'a>> {
    (all.iter())
        .filter_map(|(&chip, every)| {
            let page = machines.get(chip)?;
            let models: Vec<(&'a str, Vec<Entry<'a>>)> = (every.models.iter())
                .filter(|(stem, _)| page.latest(stem).is_some())
                .map(|(stem, es)| {
                    let kept = es.iter().copied().filter(|e| measures(dataset, e.m));
                    (*stem, kept.collect())
                })
                .collect();
            let on_page = |r: &Run| page.runs.iter().any(|p| p.generated_utc == r.generated_utc);
            let drawn = |r: &Run| {
                let when = &r.generated_utc;
                (models.iter())
                    .any(|(_, es)| es.last().is_some_and(|e| &e.run.generated_utc == when))
            };
            let runs = (every.runs.iter().copied())
                .filter(|r| on_page(r) || drawn(r))
                .collect();
            Some((chip, MachineRuns { runs, models }))
        })
        .collect()
}

/// The machines that ran `dataset`, fewest GB first, each with every model it ran that measured
/// it, in the order it first ran them: every model, not only its lineup class's current one, so a
/// model an earlier round ran keeps its numbers on the page.
fn ran<'a>(
    dataset: &str,
    machines: &'a BTreeMap<&str, MachineRuns<'a>>,
) -> Vec<(&'a str, Vec<&'a str>)> {
    (in_order(machines).into_iter())
        .filter_map(|chip| {
            let mr = &machines[chip];
            let stems: Vec<&str> = (mr.models.iter())
                .filter(|(stem, _)| mr.latest(stem).is_some_and(|e| measures(dataset, e.m)))
                .map(|(stem, _)| *stem)
                .collect();
            (!stems.is_empty()).then_some((chip, stems))
        })
        .collect()
}

/// The runs as compared against one oMLX setup (`super::against`): its summary maps are drawn
/// from them, a tab each beside the first rival's.
pub(super) struct Against<'a> {
    pub(super) setup: Engine,
    pub(super) machines: BTreeMap<&'a str, MachineRuns<'a>>,
    pub(super) all: BTreeMap<&'a str, MachineRuns<'a>>,
}

/// One dataset's section: its summary map, its timelines where two or more runs measured it, then
/// one tab strip of machine and model, each pair its latency distributions, what its numbers came
/// from, its numbers and its users curves. The random-token grid's is laid out the same way, from
/// its own cells: its summary map, timelines, request plots and grid maps. Each pair is its
/// model's newest run that measured the dataset ([`measured`]). Nothing when no shown machine ran
/// it. Its summary maps are also drawn against each of `setups` that measured this dataset,
/// behind a tab strip: the first rival's first, as the page has always drawn them.
pub(super) fn section(
    dataset: &str,
    machines: &BTreeMap<&str, MachineRuns>,
    all: &BTreeMap<&str, MachineRuns>,
    setups: &[Against],
) -> Element {
    let view = measured(dataset, machines, all);
    let machines = &view;
    let ran = ran(dataset, machines);
    if ran.is_empty() {
        return rsx! {};
    }
    let random = dataset == RANDOM;
    let name = title(dataset);
    let id = slug(&name);
    let about = of(dataset).map_or("", |d| d.about);
    let links = of(dataset).map_or(&[][..], |d| d.links);
    let scored = of(dataset).is_some_and(|d| d.scored.is_some());
    let pairs = Pairs::of(&ran, machines);
    // Each machine's models as the page reads them, for the accuracy table: in page order.
    let scored_pairs: Vec<(&str, &Model)> = (ran.iter())
        .flat_map(|(chip, stems)| {
            (stems.iter()).filter_map(move |stem| Some((*chip, machines[chip].latest(stem)?.m)))
        })
        .collect();
    let timelines: Vec<(&str, Vec<(String, Element)>)> = (ran.iter())
        .map(|&(chip, _)| match random {
            true => (chip, over_time_charts(all, chip)),
            false => (chip, dataset_timelines(dataset, all, chip, &ran)),
        })
        .filter(|(_, cs)| !cs.is_empty())
        .collect();
    let summary_of = |id: &str, machines: &BTreeMap<&str, MachineRuns>| match random {
        true => grid_glance(id, machines),
        false => dataset_summary(dataset, id, &ran, machines),
    };
    let summary = summary_of(&id, machines);
    // The setups that measured this dataset on a model the section shows.
    let others: Vec<(Engine, Element)> = (setups.iter())
        .filter_map(|a| {
            let view = measured(dataset, &a.machines, &a.all);
            let drew = (ran.iter()).any(|(chip, stems)| {
                (stems.iter()).any(|stem| {
                    (view.get(chip).and_then(|mr| mr.latest(stem))).is_some_and(|e| {
                        a.setup.ran(e.m)
                            || (a.setup.tasks(e.m).iter()).any(|c| c.workload == dataset)
                    })
                })
            });
            drew.then(|| {
                (
                    a.setup,
                    summary_of(&format!("{id}-{}", a.setup.key()), &view),
                )
            })
        })
        .collect();
    let summary = if others.is_empty() {
        summary
    } else {
        let tab = |key: &str| format!("{id}-against-{key}");
        rsx! {
            div {
                Tabs { selected: tab("first"), id: "{id}-against",
                    TabItem { value: tab("first"), target: Some(tab("first")), selected: true, "First rival" }
                    for (e, _) in &others {
                        TabItem { value: tab(e.key()), target: Some(tab(e.key())), selected: false, "{e.label()}" }
                    }
                }
                div { style: "padding-top: var(--cds-spacing-05)",
                    ContentPanel { id: tab("first"), shown: true, {summary} }
                    for (e, map) in others {
                        ContentPanel { id: tab(e.key()), shown: false,
                            Stack { gap: 4,
                                p { "Against {e.label()} wherever a model ran it; a model that did not is against its first rival, as the hover says." }
                                {map}
                            }
                        }
                    }
                }
            }
        }
    };
    rsx! {
        Section { id: "{id}", level: 2,
            Stack { gap: 6,
                Stack { gap: 2,
                    Heading { "{name}" }
                    p { "{about}" }
                    if !links.is_empty() {
                        p {
                            for (i, (href, label)) in links.iter().enumerate() {
                                if i > 0 { " · " }
                                a { href: "{href}", "{label}" }
                            }
                        }
                    }
                }
                // Each of the page's sections its own tile, the layer container that sets it off
                // from its neighbours on the spread-out page.
                Tile { style: "max-width: 100%",
                    // The heat maps, their own scales a tab each.
                    {summary}
                }
                if scored {
                    Tile { style: "max-width: 100%",
                        Section { id: "{id}-accuracy", level: 3,
                            Stack { gap: 3,
                                Heading { "Accuracy" }
                                {tasks::accuracy_view(dataset, &scored_pairs)}
                            }
                        }
                    }
                }
                Tile { style: "max-width: 100%",
                    Section { id: "{id}-latency", level: 3,
                        Stack { gap: 5,
                            Heading { "Latency distributions" }
                            for &chip in &pairs.chips {
                                for &class in &pairs.classes {
                                    if let Some(stem) = pairs.stem(chip, class) {
                                        Stack { gap: 3,
                                            Heading { "{pairs.label(class)} on {chip}" }
                                            {match random {
                                                true => grid_latency(&id, &machines[chip], stem, chip),
                                                false => pair_latency(dataset, &machines[chip], stem, chip),
                                            }}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Tile { style: "max-width: 100%",
                    Section { id: "{id}-over-time", level: 3,
                        Stack { gap: 3,
                            Heading { "Over time" }
                            {over_time_panel(&timelines)}
                        }
                    }
                }
            }
        }
    }
}

/// A dataset's heat maps: what its map shows, the map, a scale a tab.
fn dataset_summary(
    dataset: &str,
    id: &str,
    ran: &[(&str, Vec<&str>)],
    machines: &BTreeMap<&str, MachineRuns>,
) -> Element {
    // The summary's columns: the lineup's classes, where the runs record one; else every model
    // shown, a column each.
    let summary_columns = summary_grid(ran, machines);
    rsx! {
        Stack { gap: 4,
            // Line tabs, a map a scale, the first shown.
            div {
                Tabs { selected: format!("{id}-summary-{}", slug(Scale::ALL[0].title())), id: "{id}-summary-scales",
                    for scale in Scale::ALL {
                        TabItem { value: format!("{id}-summary-{}", slug(scale.title())), target: Some(format!("{id}-summary-{}", slug(scale.title()))), selected: scale == Scale::ALL[0], "{scale.title()}" }
                    }
                }
                div { style: "padding-top: var(--cds-spacing-05)",
                    for scale in Scale::ALL {
                        ContentPanel { id: format!("{id}-summary-{}", slug(scale.title())), shown: scale == Scale::ALL[0],
                            Stack { gap: 4,
                                {scale.legend()}
                                {summary_map(dataset, id, ran, machines, &summary_columns, scale)}
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The summary map's columns: the lineup's classes, each machine's model in a class its tile, as
/// the random-token map has them, when the runs record a lineup; else one column a model shown.
struct SummaryGrid<'a> {
    columns: Vec<&'a str>,
    cells: Vec<(&'a str, &'a str, &'a str)>,
}

impl<'a> SummaryGrid<'a> {
    fn stem(&self, chip: &str, column: &str) -> Option<&'a str> {
        (self.cells.iter())
            .find(|&&(c, k, _)| c == chip && k == column)
            .map(|&(_, _, s)| s)
    }

    /// The models a class column shows, once each, a line each where Macs run different ones.
    /// Empty where the column is a model itself.
    fn models_of(&self, column: &str) -> Vec<&'a str> {
        let mut names: Vec<&'a str> = Vec::new();
        for &(_, k, stem) in &self.cells {
            if k == column && stem != column && !names.contains(&stem) {
                names.push(stem);
            }
        }
        names
    }
}

fn summary_grid<'a>(
    ran: &[(&'a str, Vec<&'a str>)],
    machines: &'a BTreeMap<&str, MachineRuns<'a>>,
) -> SummaryGrid<'a> {
    // With a lineup, the columns are its classes, as the random-token map's are, and each Mac shows
    // the model the lineup gives it in a class ([`Lineup::model`]): a Mac that did not run that
    // model has no square there, and a model outside the lineup is not shown. Without one, a
    // column a model shown.
    let mut cells = Vec::new();
    let Some(l) = lineup(machines) else {
        let mut columns: Vec<&str> = Vec::new();
        for (chip, stems) in ran {
            for &stem in stems {
                if !columns.contains(&stem) {
                    columns.push(stem);
                }
                cells.push((*chip, stem, stem));
            }
        }
        return SummaryGrid { columns, cells };
    };
    let classes: Vec<&'a str> = (l.classes.iter()).map(|c| c.class.as_str()).collect();
    for (chip, stems) in ran {
        let runs = &machines[chip].runs;
        let memory = runs[runs.len() - 1].machine.memory_gb;
        for &class in &classes {
            let shown = l.model(class, memory);
            if let Some(&stem) = stems.iter().find(|&&s| Some(s) == shown) {
                cells.push((*chip, class, stem));
            }
        }
    }
    // A class no Mac shows on this dataset has no column.
    let columns = (classes.into_iter())
        .filter(|class| cells.iter().any(|&(_, k, _)| k == *class))
        .collect();
    SummaryGrid { columns, cells }
}

/// A machine's dataset timelines, one a model it shows that two or more runs measured, titled by
/// the model.
fn dataset_timelines(
    dataset: &str,
    all: &BTreeMap<&str, MachineRuns>,
    chip: &str,
    ran: &[(&str, Vec<&str>)],
) -> Vec<(String, Element)> {
    let Some(mr) = all.get(chip) else {
        return Vec::new();
    };
    let shown = (ran.iter())
        .find(|(c, _)| *c == chip)
        .map_or(&[][..], |(_, s)| s.as_slice());
    (mr.models.iter())
        .filter(|(stem, _)| shown.contains(stem))
        .filter_map(|(stem, entries)| {
            Some((stem.to_string(), super::task_timeline(entries, dataset)?))
        })
        .collect()
}

/// The Over time tab: a heading a machine, its charts under it, each titled; a line saying why
/// when no model has two runs here yet.
fn over_time_panel(timelines: &[(&str, Vec<(String, Element)>)]) -> Element {
    if timelines.is_empty() {
        return rsx! { p { "A timeline starts with a model's second run of this on a machine." } };
    }
    rsx! {
        Stack { gap: 4,
            for (chip, charts) in timelines {
                Stack { gap: 2,
                    strong { "{chip}" }
                    div { style: "display: flex; flex-wrap: wrap; gap: 1rem 1.5rem",
                        for (title, chart) in charts {
                            div { style: "flex: 1 1 14rem; min-width: 14rem; max-width: 22rem",
                                Stack { gap: 1, span { style: "font-size: 0.75rem", "{title}" } {chart} }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Every machine of the page and every model class of its lineup, and the model each machine runs
/// in each class, where it ran this dataset: so a section's buttons are every machine and class,
/// as main's latency tab has them, and a pair that ran nothing yet says so. Without a lineup, every
/// model a machine ran is a class of its own.
pub(super) struct Pairs<'a> {
    pub(super) chips: Vec<&'a str>,
    pub(super) classes: Vec<&'a str>,
    stems: BTreeMap<(&'a str, &'a str), &'a str>,
    /// Each lineup class's models, small then large, for a button no machine ran a model of.
    models: BTreeMap<&'a str, String>,
}

impl<'a> Pairs<'a> {
    fn of(ran: &[(&'a str, Vec<&'a str>)], machines: &'a BTreeMap<&str, MachineRuns<'a>>) -> Self {
        let chips = in_order(machines);
        let mut stems = BTreeMap::new();
        let mut models = BTreeMap::new();
        let classes: Vec<&str> = match lineup(machines) {
            Some(l) => {
                for c in l.classes {
                    let name = match c.small == c.large {
                        true => c.small.clone(),
                        false => format!("{} / {}", c.small, c.large),
                    };
                    models.insert(c.class.as_str(), name);
                }
                let mut classes: Vec<&str> = l.classes.iter().map(|c| c.class.as_str()).collect();
                let lineup_classes = classes.len();
                for &(chip, ref ran_stems) in ran {
                    let memory = machines[chip].runs[machines[chip].runs.len() - 1]
                        .machine
                        .memory_gb;
                    for &class in &classes[..lineup_classes] {
                        // The run's own name for the class's model: the lineup's is borrowed from it.
                        let wanted = l.model(class, memory);
                        if let Some(&stem) = ran_stems.iter().find(|&&s| Some(s) == wanted) {
                            stems.insert((chip, class), stem);
                        }
                    }
                }
                // A model a machine ran that is not its class's current one (an earlier round's,
                // or the other set's) keeps a button of its own, so its numbers stay on the page.
                for &(chip, ref ran_stems) in ran {
                    for &stem in ran_stems {
                        let shown = stems.iter().any(|(&(c, _), &s)| c == chip && s == stem);
                        if !shown {
                            if !classes.contains(&stem) {
                                classes.push(stem);
                            }
                            stems.insert((chip, stem), stem);
                        }
                    }
                }
                classes
            }
            None => {
                let mut classes = Vec::new();
                for &(chip, ref ran_stems) in ran {
                    for &stem in ran_stems {
                        if !classes.contains(&stem) {
                            classes.push(stem);
                        }
                        stems.insert((chip, stem), stem);
                    }
                }
                classes
            }
        };
        Pairs {
            chips,
            classes,
            stems,
            models,
        }
    }

    fn stem(&self, chip: &str, class: &str) -> Option<&'a str> {
        self.stems.get(&(chip, class)).copied()
    }

    /// A class's button: the model it shows, not the class, or each model where machines run
    /// different ones in it ("gpt-oss-20b / gpt-oss-120b-3bit"), as the summary map's columns
    /// read; the class itself where no machine ran one.
    fn label(&self, class: &str) -> String {
        let mut names: Vec<&str> = Vec::new();
        for &chip in &self.chips {
            if let Some(stem) = self.stem(chip, class).filter(|s| !names.contains(s)) {
                names.push(stem);
            }
        }
        match names.is_empty() {
            true => self
                .models
                .get(class)
                .cloned()
                .unwrap_or_else(|| class.to_string()),
            false => names.join(" / "),
        }
    }
}

/// One machine and model's random-token latency: its request plots, every request's timing in
/// each grid cell, as the overview's latency panel drew them.
fn grid_latency(id: &str, mr: &MachineRuns, stem: &str, chip: &str) -> Element {
    let Some(Entry { run, m }) = mr.latest(stem) else {
        return rsx! { div { "not run" } };
    };
    let mid = format!("{id}-latency-{}-{}", slug(chip), slug(stem));
    rsx! {
        Stack { gap: 2,
            strong { "{stem} on {chip}" }
            {request_plots(m, &mid, run)}
        }
    }
}

/// A summary map's square: by its machine, row, column group and column, each counted from 0.
pub(super) type MapAt = (usize, usize, usize, usize);

/// One square of a summary map: how many times faster scratchy is and the engine it is set
/// against ("oMLX"), or why it has no ratio; then its tooltip, [`Tip`].
pub(super) struct MapSquare {
    pub ratio: Result<(f64, String), String>,
    pub tip: Tip,
    /// The hatch class of a square whose side gave up (styles.css), in place of the plain stripes.
    pub hatch: Option<&'static str>,
}

/// One row of a summary map: its label (P, D, 2u), its measure's name, and what it measures.
pub(super) struct MapRow {
    pub label: String,
    pub name: String,
    pub about: String,
}

/// A summary map, the random-token grid's and every dataset's: per machine its rows, per column
/// group (a class, or a model) its columns (prompt sizes, or prompt-length buckets), a square
/// each on the one ratio scale, which stands beside them, and each row's slowest and fastest
/// ratio right of it.
pub(super) struct SummaryMap<'a> {
    /// Each column group's name, and under it the models it shows, a line each.
    pub groups: Vec<(&'a str, Vec<String>)>,
    /// The columns under every group.
    pub columns: Vec<String>,
    /// Each machine and its rows, top to bottom.
    pub machines: Vec<(&'a str, Vec<MapRow>)>,
    /// Each square drawn; a place with none is left empty.
    pub squares: BTreeMap<MapAt, MapSquare>,
    /// The squares with their factor written in them ([`SummaryMap::ratios`], [`ratio_labels`]).
    pub labelled: BTreeSet<MapAt>,
    /// A line under the map, where its columns need one.
    pub legend: Option<String>,
}

impl SummaryMap<'_> {
    /// Each square's ratio, where it has one.
    pub fn ratios(&self) -> BTreeMap<MapAt, f64> {
        (self.squares.iter())
            .filter_map(|(&at, s)| Some((at, s.ratio.as_ref().ok()?.0)))
            .collect()
    }

    /// The map, its ratio scale's id `scale`.
    pub fn render(&self, scale: &str) -> Element {
        let (groups, n) = (self.groups.len(), self.columns.len());
        let col = |k: usize, c: usize| 3 + k * n + c;
        // The grid's lines: three header lines (group, models, columns), then each machine's rows.
        let mut lines: Vec<(usize, usize, &MapRow)> = Vec::new();
        let mut spans: Vec<(&str, usize, usize)> = Vec::new();
        for (m, (chip, rows)) in self.machines.iter().enumerate() {
            let start = 3 + lines.len();
            lines.extend(rows.iter().enumerate().map(|(r, row)| (m, r, row)));
            if 3 + lines.len() > start {
                spans.push((chip, start, 3 + lines.len() - 1));
            }
        }
        let ratios = self.ratios();
        let range = |m: usize, r: usize| -> Option<(f64, f64)> {
            (ratios.iter())
                .filter(|&(at, _)| (at.0, at.1) == (m, r))
                .map(|(_, &v)| v)
                .fold(None, |acc, v| match acc {
                    None => Some((v, v)),
                    Some((lo, hi)) => Some((f64::min(lo, v), f64::max(hi, v))),
                })
        };
        // A tooltip's vertical reach: downward over the map's first two rows, whose tips would
        // reach past the grid's top, upward everywhere else — the wrapper's own top is padded
        // out (below, at the wrapper) far enough that an upward tip never reaches past it.
        let row_reach =
            |row: usize, edge: &str| format!("{}{edge}", if row < 2 { "bottom" } else { "top" });
        // Over the map's first and last two columns the tooltip reaches inward, not off its edge;
        // over its first two rows it reaches downward, not past the grid's top into the scroll
        // wrapper around it, whose `overflow-x: auto` clips above and below the grid too (Carbon's
        // tooltip opens beside its trigger, in place, not at the page's root).
        let align = |row: usize, k: usize, c: usize| match (k, c) {
            (0, c) if c < 2 => row_reach(row, "-left"),
            (k, c) if k + 1 == groups && c + 2 >= n => row_reach(row, "-right"),
            _ => row_reach(row, ""),
        };
        // Each square with Carbon's tooltip: the square is its trigger, focusable so a keyboard
        // opens it too; the tooltip gives the ratio (or why there is none), then its lines.
        let square = |at: MapAt, sq: &MapSquare, row: usize, place: String| -> Element {
            // The ratio as log2, for charts.js to re-colour the square when the scale's
            // zoom moves the colour range; empty where there is no ratio.
            let log2 = match &sq.ratio {
                Ok((r, _)) => log2_ratio(*r).to_string(),
                Err(_) => String::new(),
            };
            let (fill, label) = match &sq.ratio {
                Ok((r, _)) => {
                    let step = ratio_step(*r);
                    (
                        format!(
                            "background: {}; color: {}",
                            RATIO_STEPS[step],
                            ratio_ink(step)
                        ),
                        self.labelled.contains(&at).then(|| format!("×{r:.1}")),
                    )
                }
                Err(_) => (
                    if sq.hatch.is_some() { "" } else { STRIPED }.to_string(),
                    None,
                ),
            };
            rsx! {
                // The grid's own cell, and a flex box: Carbon puts the trigger in an inline box in its
                // shadow DOM, whose line would add room for text under every square.
                cds-tooltip { "align": align(row, at.2, at.3), style: "{place}; display: flex",
                    // Its own width: Carbon wraps the trigger in an inline box, so an empty square would
                    // shrink to nothing.
                    div { tabindex: "0", class: sq.hatch, "data-log2": "{log2}", style: "width: {SQUARE}; height: {SQUARE}; {fill}; display: flex; align-items: center; justify-content: center; font-size: 0.625rem; font-weight: 600",
                        if let Some(label) = label { "{label}" }
                    }
                    {tip_content(&sq.tip)}
                }
            }
        };
        let template = format!("max-content max-content repeat({}, {SQUARE})", groups * n);
        // The scroll wrapper clips above and below the grid too (`overflow-x: auto` has no
        // visible vertical), which would cut off every tooltip that opens upward. Its top is
        // padded out by more than a tooltip is tall and pulled back with the same negative
        // margin, so the page does not move but an upward tip stays inside the clip box. The
        // scrollbar is at the bottom, where the padding is not, so it stays where it was.
        rsx! {
            div { style: "display: flex; gap: 1.5rem; align-items: flex-start; overflow-x: auto; \
                          padding-top: 12rem; margin-top: -12rem",
                div { style: "display: grid; grid-template-columns: {template} max-content max-content; column-gap: 2px; row-gap: 2px; align-items: center",
                    for (k, (group, models)) in self.groups.iter().enumerate() {
                        div { style: "grid-row: 1; grid-column: {col(k, 0)} / span {n}; text-align: center; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0",
                            "{group}"
                        }
                        div { style: "grid-row: 2; grid-column: {col(k, 0)} / span {n}; text-align: center; font-size: 0.75rem; min-width: 0",
                            for name in models {
                                div { style: "overflow: hidden; text-overflow: ellipsis; white-space: nowrap", title: "{name}", "{name}" }
                            }
                        }
                        for (c, label) in self.columns.iter().enumerate() {
                            div { style: "grid-row: 3; grid-column: {col(k, c)}; text-align: center; font-size: 0.625rem; white-space: nowrap",
                                "{label}"
                            }
                        }
                    }
                    for (i, &(m, r, row)) in lines.iter().enumerate() {
                        div { style: "grid-row: {i + 4}; grid-column: 2; font-size: 0.875rem; font-weight: 600; text-align: right; padding-right: 0.5rem; white-space: nowrap",
                            Definition { alignment: Alignment::BottomLeft, heading: row.name.clone(), definition: row.about.clone(), strong { "{row.label}" } }
                        }
                        for (&at, sq) in self.squares.range((m, r, 0, 0)..=(m, r, usize::MAX, usize::MAX)) {
                            {square(at, sq, i, format!("grid-row: {}; grid-column: {}", i + 4, col(at.2, at.3)))}
                        }
                        if let Some((lo, hi)) = range(m, r) {
                            div { style: "grid-row: {i + 4}; grid-column: {col(groups, 0) + 1}; font-size: 0.75rem; white-space: nowrap; padding-left: 1.5rem",
                                "×{lo:.2}–×{hi:.2}"
                            }
                        }
                    }
                    for &(chip, start, end) in &spans {
                        // A margin, not padding: the rotation would turn padding onto the label's far side.
                        div { style: "grid-row: {start + 1} / {end + 2}; grid-column: 1; writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; font-weight: 600; font-size: 0.875rem; margin-right: 1rem",
                            "{chip}"
                        }
                    }
                    // The ratio scale right beside the squares, as tall as their rows: one cell over
                    // all of them, so each row's range, a column further on, stays on its row.
                    if let (Some(&(_, first, _)), Some(&(_, _, last))) = (spans.first(), spans.last()) {
                        div { style: "grid-row: {first + 1} / {last + 2}; grid-column: {col(groups, 0)}; align-self: stretch; display: flex; padding-left: 0.5rem",
                            {ratio_scale(ScaleFit::Fill, scale)}
                        }
                    }
                }
            }
            if let Some(legend) = &self.legend {
                p { style: "font-size: 0.75rem", "{legend}" }
            }
        }
    }
}

/// A dataset's summary map ([`SummaryMap`]): per machine its rows (P and D, prefill and decode at
/// 1 user, then end-to-end time at each users count above it, 2u, 4u), per summary column (a
/// class, or a model) a column each for its prompt-length buckets ([`Dataset::buckets`]), each
/// square scratchy's median against the pair's rival's over the requests of that bucket. Runs
/// from before cells kept each request's prompt count have none to draw, and say so.
fn summary_map(
    dataset: &str,
    id: &str,
    ran: &[(&str, Vec<&str>)],
    machines: &BTreeMap<&str, MachineRuns>,
    grid: &SummaryGrid,
    scale: Scale,
) -> Element {
    // Each pair's scratchy and rival cells of this dataset, by users count.
    let pair = |chip: &str, column: &str| -> Option<Pair> {
        let stem = grid.stem(chip, column)?;
        let Entry { m, .. } = machines[chip].latest(stem)?;
        // A rival that declined the model or timed every cell out measured nothing, but its
        // squares still say so.
        let rival = tasks::rival_of(m, dataset).or_else(|| {
            Engine::RIVALS.into_iter().find(|&e| {
                (m.engine_declined.as_ref()).is_some_and(|d| d.contains_key(e.key()))
                    || (e.tasks(m).iter()).any(|c| c.workload == dataset)
            })
        });
        let by = |e: Engine| -> BTreeMap<u32, &TaskCell> {
            cells(m, e, dataset)
                .into_iter()
                .map(|c| (c.conc, c))
                .collect()
        };
        Some(Pair {
            model: m,
            stem: m.stem.as_str(),
            rival,
            ours: by(Engine::Scratchy),
            theirs: rival.map(by).unwrap_or_default(),
        })
    };
    let any_bucketed = ran.iter().any(|&(chip, _)| {
        (grid.columns.iter()).any(|&col| {
            pair(chip, col).is_some_and(|p| p.ours.values().any(|c| buckets::bucketed(c)))
        })
    });
    if !any_bucketed {
        return rsx! {
            p { "This dataset's summary is drawn by prompt length from runs that kept each request's \
                 prompt count; none of the runs shown did. The detail below has each pair's numbers." }
        };
    }
    // Each machine's rows: P and D at 1 user, then joules a correct answer at each users count
    // above it that any pair of the machine ran.
    let rows_of = |chip: &str| -> Vec<Row> {
        let mut users: Vec<u32> = (grid.columns.iter())
            .filter_map(|&col| pair(chip, col))
            .flat_map(|p| p.ours.keys().copied().collect::<Vec<_>>())
            .collect();
        users.sort_unstable();
        users.dedup();
        let mut rows = Vec::new();
        if users.contains(&1) {
            rows.push(Row {
                label: "P".into(),
                name: scale.row_name(RequestTiming::Ttft),
                users: 1,
                measure: Measure(RequestTiming::Ttft),
                about: scale.row_about(RequestTiming::Ttft),
            });
            rows.push(Row {
                label: "D".into(),
                name: scale.row_name(RequestTiming::Tpot),
                users: 1,
                measure: Measure(RequestTiming::Tpot),
                about: scale.row_about(RequestTiming::Tpot),
            });
        }
        for &u in users.iter().filter(|&&u| u > 1) {
            rows.push(Row {
                label: format!("{u}u"),
                name: scale.row_name(RequestTiming::E2el),
                users: u,
                measure: Measure(RequestTiming::E2el),
                about: scale.row_about(RequestTiming::E2el),
            });
        }
        rows
    };
    let bs = of(dataset).map_or(buckets::WHOLE, |d| d.buckets);
    // Why each side, scratchy then its rival, gave up at a users count, where it did.
    let sides = |p: &Pair, users: u32| {
        [Some(Engine::Scratchy), p.rival].map(|e| gave_up(p.model, e?, dataset, users))
    };
    // A square's ratio, how many times better scratchy is, or why it has none.
    let ratio = |p: Option<&Pair>, row: &Row, b: usize| -> Result<(f64, String), String> {
        let p = p.ok_or("not run")?;
        let gave: Vec<String> = sides(p, row.users).into_iter().flatten().collect();
        if !gave.is_empty() {
            return Err(gave.join("; "));
        }
        let rival = p.rival.ok_or("scratchy alone so far")?;
        let (ours, theirs) = (p.ours.get(&row.users), p.theirs.get(&row.users));
        let (Some(ours), Some(theirs)) = (ours, theirs) else {
            return Err("not run at this load".into());
        };
        let Measure(timing) = row.measure;
        // The row's time: its median over the bucket's requests, the side it is missing on named.
        let (ta, tt) = (
            buckets::median_in(ours, bs, timing, b),
            buckets::median_in(theirs, bs, timing, b),
        );
        if ta.is_none() || tt.is_none() {
            let sides = [("scratchy", *ours, ta), (rival.label(), *theirs, tt)];
            return Err(no_ratio_why(sides, bs, timing, b));
        }
        let r = match scale {
            Scale::Performance => tasks::times(ta, tt, true).ok_or("no time on one side")?,
            Scale::EnergyDelay => {
                if ours.timed_answers || theirs.timed_answers {
                    return Err("answers forced to a length, so not scored".into());
                }
                // A cell with no accuracy ([`tasks::accuracy`]) has no joules a correct answer
                // either: the side's reason, as there.
                for (side, c) in [("scratchy", *ours), (rival.label(), *theirs)] {
                    if tasks::accuracy(c).is_none() {
                        return Err(format!("{side}: {}", tasks::no_accuracy(c)));
                    }
                }
                if ours.energy.is_none() || theirs.energy.is_none() {
                    return Err("no energy on one side".into());
                }
                // The EDP of a right answer: the scored requests' summed energy over that time's
                // span over the right answers, so a wrong one counts against the side, times
                // their time a request ([`buckets::time_joules_per_right_in`], [`buckets::joules`]).
                // A side that kept no such energy has none to multiply, so no square, and the
                // square says which.
                if buckets::joules(ours, timing).is_none()
                    || buckets::joules(theirs, timing).is_none()
                {
                    let phase = match timing {
                        RequestTiming::E2el => return Err("a side kept no joules a request".into()),
                        RequestTiming::Ttft => "prefill",
                        RequestTiming::Tpot => "decode",
                    };
                    // The sides that kept none: one whose numbers are borrowed from a run older
                    // than per-phase energy gets it once that engine is timed again.
                    let (mut why, mut new) = (Vec::new(), Vec::new());
                    for (side, c) in [("scratchy", *ours), (rival.label(), *theirs)] {
                        if buckets::joules(c, timing).is_some() {
                            continue;
                        }
                        match &c.borrowed_from {
                            Some(w) => why.push(format!(
                                "{side} kept no {phase} joules: its numbers are from its {} run, \
                                 before per-phase energy; timing {side} again fills it",
                                w.date()
                            )),
                            None => new.push(side),
                        }
                    }
                    if !new.is_empty() {
                        why.push(format!(
                            "{} kept no {phase} joules: measured where requests run one at a \
                             time, by runs from 100 ms power sampling on",
                            new.join(" and ")
                        ));
                    }
                    return Err(why.join("; "));
                }
                let (a, t) = (
                    buckets::time_joules_per_right_in(ours, bs, timing, b),
                    buckets::time_joules_per_right_in(theirs, bs, timing, b),
                );
                tasks::times(a, t, true).ok_or("no right answer on one side")?
            }
        };
        Ok((r, rival.label().to_string()))
    };
    let mut squares = BTreeMap::new();
    let mut map_machines = Vec::new();
    for (m, &(chip, _)) in ran.iter().enumerate() {
        let rows = rows_of(chip);
        for (r, row) in rows.iter().enumerate() {
            for (k, &column) in grid.columns.iter().enumerate() {
                let p = pair(chip, column);
                // A column this Mac shows no model in has no square, as on the random-token map:
                // not a "not run" square for a class whose lineup model it never ran.
                if p.is_none() {
                    continue;
                }
                for (b, &(bucket, _)) in bs.iter().enumerate() {
                    let got = ratio(p.as_ref(), row, b);
                    // Each side's accuracy in the bucket, in percent: a cell sends few requests,
                    // so a square of one or two can turn on a single answer. `None` a side
                    // nothing was scored for.
                    let accuracy = p.as_ref().and_then(|p| {
                        let (ours, theirs) = (p.ours.get(&row.users), p.theirs.get(&row.users));
                        let pct = |c: Option<&&TaskCell>| {
                            let a = buckets::percent_right_in(c?, bs, b)?;
                            Some(format!("{}%", a.round()))
                        };
                        let sides = (pct(ours), pct(theirs));
                        (sides.0.is_some() || sides.1.is_some()).then_some(sides)
                    });
                    let stem = p.as_ref().map_or("", |p| p.stem);
                    // The metric a square's ratio is on: the row's measure, or the energy-delay
                    // product the map as a whole scores.
                    let metric = match scale {
                        Scale::Performance => row.name,
                        Scale::EnergyDelay => "EDP",
                    };
                    let (head, tag) = match &got {
                        Ok((r, vs)) => {
                            let v = verdict(metric, *r, "scratchy", vs);
                            (v.text, v.tag)
                        }
                        Err(why) => (why.clone(), None),
                    };
                    // The rival every square of the map is against, named whatever the
                    // verdict says, so a square scratchy wins says who it beat.
                    let rival = p.as_ref().and_then(|p| Some(p.rival?.label().to_string()));
                    // Hatched one way where scratchy's side gave up, the other where its rival's did.
                    let hatch =
                        p.as_ref()
                            .and_then(|p| match sides(p, row.users).map(|s| s.is_some()) {
                                [true, true] => Some("hatch-both"),
                                [true, false] => Some("hatch-ours"),
                                [false, true] => Some("hatch-theirs"),
                                [false, false] => None,
                            });
                    // The share of scratchy's speculative-decoding guesses it kept, over the
                    // whole cell: its helper's, not a bucket's.
                    let helped = (p.as_ref())
                        .and_then(|p| kept_share(p.ours.get(&row.users)?.spec_decode.as_ref()));
                    let mut rows = vec![
                        ("Model", stem.to_string()),
                        ("Machine", chip.to_string()),
                        ("Workload", format!("{bucket} @ {}", users_at(row.users))),
                    ];
                    if let Some(rival) = rival {
                        rows.push(("Rival", rival));
                    }
                    if let Some(helped) = helped {
                        rows.push(("Spec decode", helped));
                    }
                    squares.insert(
                        (m, r, k, b),
                        MapSquare {
                            ratio: got,
                            tip: Tip {
                                head,
                                tag,
                                rows,
                                accuracy,
                            },
                            hatch,
                        },
                    );
                }
            }
        }
        if !rows.is_empty() {
            let rows = (rows.into_iter())
                .map(|r| MapRow {
                    label: r.label,
                    name: r.name.to_string(),
                    about: r.about.to_string(),
                })
                .collect();
            map_machines.push((chip, rows));
        }
    }
    let mut map = SummaryMap {
        groups: (grid.columns.iter())
            .map(|&c| {
                (
                    c,
                    grid.models_of(c).into_iter().map(str::to_string).collect(),
                )
            })
            .collect(),
        columns: bs.iter().map(|&(label, _)| label.to_string()).collect(),
        machines: map_machines,
        squares,
        labelled: BTreeSet::new(),
        legend: None,
    };
    // The squares to write their factor in, per machine and model — the map's blocks, one model
    // on one Mac: each block's slowest and fastest always in, the interesting colour steps
    // between ([`ratio_labels`], [`BLOCK_LABELS`]), so a block's extremes always read.
    let mut blocks: BTreeMap<(usize, usize), BTreeMap<MapAt, f64>> = BTreeMap::new();
    for (&at, &r) in &map.ratios() {
        blocks.entry((at.0, at.2)).or_default().insert(at, r);
    }
    map.labelled = blocks
        .values()
        .flat_map(|block| ratio_labels(block, BLOCK_LABELS))
        .collect();
    map.render(&format!("{id}-summary-{}-scale", slug(scale.title())))
}

/// Why a summary square has no ratio, naming the side it is missing: the engine that sent no
/// request this long, or one whose requests this long kept no `timing` (a one-token answer has no
/// TPOT); no requests this long, where neither engine sent one.
fn no_ratio_why(
    sides: [(&str, &TaskCell, Option<f64>); 2],
    bs: buckets::Buckets,
    timing: RequestTiming,
    b: usize,
) -> String {
    let sent = sides.map(|(_, c, _)| buckets::sent_in(c, bs, b));
    if sent == [0, 0] {
        return "no requests this long".to_string();
    }
    let missing: Vec<String> = (sides.iter().zip(sent))
        .filter(|((_, _, v), _)| v.is_none())
        .map(|((name, _, _), n)| {
            let (t, s) = (timing.title(), if n == 1 { "" } else { "s" });
            match n {
                0 => format!("{name} sent no request this long"),
                n => format!("{name} timed none of its {n} request{s} this long ({t})"),
            }
        })
        .collect();
    missing.join("; ")
}

/// Why `e`'s side gave up `dataset` at `users` users, where it did: its memory guard declined the
/// model, its cell timed out, or most of its requests failed.
fn gave_up(m: &Model, e: Engine, dataset: &str, users: u32) -> Option<String> {
    let name = e.label();
    if let Some(why) = (m.engine_declined.as_ref()).and_then(|d| d.get(e.key())) {
        return Some(format!("{name} declined by its memory guard: {why}"));
    }
    let c = (e.tasks(m).iter()).find(|c| c.workload == dataset && c.conc == users)?;
    if c.timed_out {
        return Some(format!("{name} timed out before its requests finished"));
    }
    tasks::mostly_failed(c)
        .then(|| format!("{name} failed most requests: {}", tasks::no_accuracy(c)))
}

/// One machine and model's cells of a dataset, scratchy's and its rival's, by users count.
struct Pair<'a> {
    model: &'a Model,
    stem: &'a str,
    rival: Option<Engine>,
    ours: BTreeMap<u32, &'a TaskCell>,
    theirs: BTreeMap<u32, &'a TaskCell>,
}

/// One row of the summary map: its label (P, D, 2u), its measure's name and what it measures,
/// the users count it is read at, and what it compares.
struct Row {
    label: String,
    name: &'static str,
    users: u32,
    measure: Measure,
    about: &'static str,
}

/// What a summary map row times, scratchy against its rival: a request time's median over a
/// bucket's requests (TTFT for P, TPOT for D, end-to-end for 2u and 4u). The map's [`Scale`] says
/// whether it is compared alone or times the one normalization every row shares.
#[derive(Clone, Copy, PartialEq)]
struct Measure(RequestTiming);

/// How a summary map compares its rows' times: the energy-delay product per right answer, the
/// energy over each time's span a right answer cost times the time a request took (EDP per right
/// answer, the first tab), or the time alone (Raw Performance). Smaller is better on both.
#[derive(Clone, Copy, PartialEq)]
enum Scale {
    EnergyDelay,
    Performance,
}

/// Where the energy-delay product is defined: the paper that introduced it, and the one that
/// carried it to general-purpose processors.
const EDP_SOURCES: [(&str, &str); 2] = [
    (
        "Horowitz, Indermaur and Gonzalez (1994)",
        "https://doi.org/10.1109/LPE.1994.573184",
    ),
    (
        "Gonzalez and Horowitz (1996)",
        "https://doi.org/10.1109/4.535411",
    ),
];

impl Scale {
    /// The tabs' order: the first is shown.
    const ALL: [Scale; 2] = [Scale::EnergyDelay, Scale::Performance];

    /// Its tab label, which also names its panel.
    fn title(self) -> &'static str {
        match self {
            Scale::EnergyDelay => "EDP per right answer",
            Scale::Performance => "Raw Performance",
        }
    }

    /// Its tab's legend: what its squares compare.
    fn legend(self) -> Element {
        match self {
            Scale::EnergyDelay => rsx! {
                p { style: "contain: inline-size",
                    "The energy-delay product (EDP) is a request's time × the energy it spent over \
                     that time, so waiting longer and burning more energy both raise it; smaller is \
                     better ("
                    a { href: EDP_SOURCES[0].1, "{EDP_SOURCES[0].0}" }
                    "; "
                    a { href: EDP_SOURCES[1].1, "{EDP_SOURCES[1].0}" }
                    "). Each square compares scratchy's EDP per right answer with its rival's: the \
                     joules every scored request spent, summed and divided by the right answers, \
                     times the time those requests took, summed and divided by how many there are. \
                     A wrong answer's energy is spent and buys nothing, so it counts against the \
                     engine that gave it."
                }
            },
            Scale::Performance => rsx! {
                p { style: "contain: inline-size",
                    "This heat map takes into account raw performance, measured by Prefill (i.e. \
                     TTFT) and Decode (i.e. TPOT) for single-user workloads, and by end-to-end \
                     latency (E2EL) for multi-user workloads (2u, 4u)."
                }
            },
        }
    }

    /// A row's name under this scale, from the time it compares.
    fn row_name(self, t: RequestTiming) -> &'static str {
        match (self, t) {
            (Scale::Performance, RequestTiming::Ttft) => "Prefill",
            (Scale::Performance, RequestTiming::Tpot) => "Decode",
            (Scale::Performance, RequestTiming::E2el) => "End-to-end Latency",
            (Scale::EnergyDelay, RequestTiming::Ttft) => "TTFT × prefill J",
            (Scale::EnergyDelay, RequestTiming::Tpot) => "TPOT × decode J/token",
            (Scale::EnergyDelay, RequestTiming::E2el) => "E2E × J",
        }
    }

    /// What a row measures under this scale.
    fn row_about(self, t: RequestTiming) -> &'static str {
        match (self, t) {
            (Scale::Performance, RequestTiming::Ttft) => {
                "Time to first token with 1 user: how long the prompt takes before the answer starts."
            }
            (Scale::Performance, RequestTiming::Tpot) => {
                "Time per output token with 1 user: how fast the answer streams once it has started."
            }
            (Scale::Performance, RequestTiming::E2el) => {
                "End-to-end time with that many users at once: send to last token."
            }
            (Scale::EnergyDelay, RequestTiming::Ttft) => {
                "The prefill's EDP per right answer with 1 user: every scored request's joules \
                 before its first token, summed and divided by the right answers, times their mean \
                 time to first token. \
                 Smaller is better."
            }
            (Scale::EnergyDelay, RequestTiming::Tpot) => {
                "One decoded token's EDP per right answer with 1 user: every scored request's decode \
                 joules a token, summed and divided by the right answers, times their mean time per \
                 output token. \
                 Smaller is better."
            }
            (Scale::EnergyDelay, RequestTiming::E2el) => {
                "A request's EDP per right answer with that many users at once: every scored \
                 request's joules, summed and divided by the right answers, times their mean \
                 send-to-last-token time. \
                 Smaller is better."
            }
        }
    }
}

/// The engines a pair of `dataset` is drawn for, scratchy then its rival, and every users count
/// either measured: one scratchy failed still shows its rival's.
fn pair_shape(m: &Model, dataset: &str) -> (Vec<Engine>, Vec<u32>) {
    let engines: Vec<Engine> = std::iter::once(Engine::Scratchy)
        .chain(tasks::rival_of(m, dataset))
        .collect();
    let mut users: Vec<u32> = (engines.iter())
        .flat_map(|&e| cells(m, e, dataset).into_iter().map(|c| c.conc))
        .collect();
    users.sort_unstable();
    users.dedup();
    (engines, users)
}

/// One machine and model's latency distributions for a dataset: the end-to-end time of every
/// request at each users count, scratchy against its rival.
fn pair_latency(dataset: &str, mr: &MachineRuns, stem: &str, chip: &str) -> Element {
    let Some(Entry { m, .. }) = mr.latest(stem) else {
        return rsx! { div { "not run" } };
    };
    let (engines, users) = pair_shape(m, dataset);
    let curves = |u: u32| -> Vec<(Engine, Vec<f64>)> {
        (engines.iter())
            .filter_map(|&e| {
                let c = cells(m, e, dataset).into_iter().find(|c| c.conc == u)?;
                let mut vs = tasks::request_ms(c, RequestTiming::E2el);
                vs.retain(|&v| v > 0.0);
                vs.sort_by(f64::total_cmp);
                (!vs.is_empty()).then_some((e, vs))
            })
            .collect()
    };
    if !users.iter().any(|&u| !curves(u).is_empty()) {
        return rsx! { p { "{stem} on {chip}: this run did not keep its requests." } };
    }
    rsx! {
        Stack { gap: 2,
            strong { "{stem} on {chip}" }
            p { style: "contain: inline-size",
                for (n, (&e, class)) in engines.iter().zip(["s1", "s2"]).enumerate() {
                    if n > 0 { " versus " }
                    {engine_key(e, class)}
                }
                ": at each users count, the share of each one's requests (up) done within each time \
                 (across), end to end. Time runs on a log axis, centred on the two medians; further \
                 left is faster, a steeper rise steadier."
            }
            div { style: "display: grid; gap: var(--cds-spacing-05); grid-template-columns: repeat(auto-fit, {ECDF_COLUMN})",
                for &u in &users {
                    {ecdf_chart(&curves(u), &engines, &["E2EL", &users_at(u)],
                        &format!("end-to-end time of every request, {} at once, {stem} on {chip}", users_at(u)))}
                }
            }
            {borrowed_note(&lent(m, dataset))}
        }
    }
}

/// The engines whose `dataset` cells this model borrowed, each with the run's day.
fn lent(m: &Model, dataset: &str) -> Vec<(Engine, String)> {
    (Engine::RIVALS.into_iter())
        .filter_map(|e| {
            let when = (e.tasks(m).iter())
                .filter(|c| c.workload == dataset)
                .find_map(|c| c.borrowed_from.as_ref())?;
            Some((e, when.month_day().to_string()))
        })
        .collect()
}

/// Says which engines' numbers in a pair an earlier run measured: this run did not.
fn borrowed_note(lent: &[(Engine, String)]) -> Element {
    rsx! {
        for (e, day) in lent {
            p { style: "font-size: 0.875rem",
                "{e.label()}'s numbers here are from its {day} run: this run measured scratchy alone."
            }
        }
    }
}

/// An engine's measured cells of `dataset`, fewest users first.
pub(super) fn cells<'m>(m: &'m Model, e: Engine, dataset: &str) -> Vec<&'m TaskCell> {
    let mut cs: Vec<&TaskCell> = (e.tasks(m).iter())
        .filter(|c| c.workload == dataset && c.measured())
        .collect();
    cs.sort_by_key(|c| c.conc);
    cs
}
