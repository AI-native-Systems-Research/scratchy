//! metal.html, from data/metal/<machine>/*.json.gz.
//!
//! Each data file is one run of backends/metal/scripts/bench_metal_matrix.sh, gzipped and
//! otherwise unedited, in its Mac's folder: <machine>/<YYYY-MM-DDTHHMMSSZ>-<sha8>.json.gz
//! (older runs: <machine>/<YYYY-MM-DD>-<sha8>.json.gz). The page reads them at site-build
//! time, so it cannot drift from what the runner measured.
//!
//! The page is a section a dataset the runs measured, the random-token grid
//! one of them. Under each, a machine and model's newest run, with what its
//! numbers came from; a model's older runs here stay in its runs table, and its
//! previous run's line behind its curves, so a re-run reads as a before/after.

mod buckets;
mod data;
mod datasets;
mod numbers;
mod tasks;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use dioxus::prelude::*;

use crate::carbon::{
    Alignment, ContentPanel, ContentSwitcher, ContentSwitcherItem, Fold, Heading, Stack, Table,
    TableCell, TableRow, Toggletip, headers, part,
};
use crate::charts::{
    Axes, Axis, AxisDomain, BarPoint, Bounds, BubblePoint, Bubbles, Chart, ChartOptions,
    ColorLegend, Colour, ComboLayer, Enabled, Gradient, HeatPoint, HeatmapOptions, Hover,
    LineOptions, Locale, RATIO_RANGE, RATIO_STEPS, Ramp, ScaleFit, SparkAxes, SparkPoint, Step,
    TableAxes, Tip, chart, colour, grouped_bars, log2_ratio, mini_heatmap, ratio_labels,
    ratio_scale, sparkline, verdict,
};
use crate::chrome::{self, Content, Head, Library, Published, REPO, Root, Tab};
use crate::{Site, datafile, slug, thousands};
use data::{At, Cell, Model, RequestTiming, Run, Scenario};
use datasets::{MapAt, MapRow, MapSquare, SummaryMap};
use numbers::{
    Engine, FAILED, Metric, NO_STREAM, SHORT, cfmt, failed_note, fmt, marks, marks_note, served,
    timing,
};

/// The run files, relative to the site's root: a folder a Mac, named for its chip
/// ([`slug`]), holding every run of it. Copied to the same place under _site/, where each run
/// table links to its own.
pub const DATA: &str = "data/metal";

/// How many of each Mac and model's newest runs the page shows outside Over time: the current one, and the
/// previous one its change badges compare it with.
const SHOWN: usize = 2;

// --------------------------------------------------------------------- load

/// The run files, read once: every run for Over time, and each Mac and model's [`SHOWN`] newest
/// for the rest of the page. Each set borrows earlier cells within itself ([`borrow_earlier`]). A
/// rivals-only run ([`data::Config::rivals_only`]) is in both only to lend: it is not a run of
/// its own on the page.
struct Loaded {
    shown: Vec<Run>,
    all: Vec<Run>,
}

/// Every run file, checked and read once ([`Loaded`]). Fails naming each bad file, so one build
/// reports all of them rather than the first.
fn load(site: &Site) -> Result<Loaded, String> {
    let mut all = read(site)?;
    let mut shown = newest(all.clone(), SHOWN);
    borrow_earlier(&mut shown);
    borrow_earlier(&mut all);
    shown.retain(|r| !r.config.rivals_only);
    all.retain(|r| !r.config.rivals_only);
    Ok(Loaded { shown, all })
}

/// The oMLX setups the summary maps can be redrawn against, besides the first rival: those any of
/// `runs` measured.
const AGAINST: [Engine; 2] = [Engine::OmlxKv8, Engine::OmlxSpec];

/// `runs` as compared against `setup`: wherever a model measured it, the rivals ahead of it in
/// [`Engine::RIVALS`] are left out of what it measured, its grid or its dataset workloads, so it is
/// the first rival there. Everything else stays as it is.
fn against(runs: &[Run], setup: Engine) -> Vec<Run> {
    let ahead: Vec<Engine> = (Engine::RIVALS.into_iter())
        .take_while(|&e| e != setup)
        .collect();
    let mut runs = runs.to_vec();
    for m in runs.iter_mut().flat_map(|r| r.models.iter_mut()) {
        if !setup.cells(m).is_empty() {
            for &e in &ahead {
                *e.fields_mut(m).1 = None;
            }
        }
        let workloads: BTreeSet<String> = (setup.tasks(m).iter())
            .map(|c| c.workload.clone())
            .collect();
        for &e in &ahead {
            if let Some(Some(cells)) = e.tasks_mut(m) {
                cells.retain(|c| !workloads.contains(&c.workload));
            }
        }
    }
    runs
}

/// Each machine and model's `n` newest of `runs`, by when each ran, in the order given, and every
/// rivals-only run, to lend to them. A run keeps the models it is among the `n` newest for on its
/// Mac, so a run of one model alone replaces no other model's runs; a run left with no model is
/// not kept.
fn newest(mut runs: Vec<Run>, n: usize) -> Vec<Run> {
    let held: Vec<(String, data::Utc, BTreeSet<String>)> = (runs.iter())
        .filter(|r| !r.config.rivals_only)
        .map(|r| {
            let stems = r.models.iter().map(|m| m.stem.clone()).collect();
            (r.machine.chip.to_string(), r.generated_utc.clone(), stems)
        })
        .collect();
    for r in runs.iter_mut().filter(|r| !r.config.rivals_only) {
        let chip = r.machine.chip.to_string();
        let at = r.generated_utc.clone();
        r.models.retain(|m| {
            (held.iter())
                .filter(|(c, t, stems)| *c == chip && *t > at && stems.contains(&m.stem))
                .count()
                < n
        });
    }
    runs.retain(|r| r.config.rivals_only || !r.models.is_empty());
    runs
}

/// Every run file in [`DATA`]'s machine folders, parsed and marked, with each one's [`Run::file`]
/// set. A Mac's folder holds whole runs, and, from the split streams on, a tree of one file per
/// model and server (`<model>/<spec>/<server>/`, `backends/metal/scripts/split_run.py`), whose
/// files are joined back into their runs ([`join`]). A file directly in [`DATA`], a tree of
/// another depth, or a file whose folder or name does not match its run, is an error naming it.
fn read(site: &Site) -> Result<Vec<Run>, String> {
    let data = site.root.join(DATA);
    let (mut files, mut errors) = (Vec::new(), Vec::new());
    let mut tree: Vec<std::path::PathBuf> = Vec::new();
    let folders = datafile::folders(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    for f in datafile::list(&data).map_err(|e| format!("{}: {e}", data.display()))? {
        errors.push(match f {
            Ok(f) => format!(
                "{}: a run goes in its Mac's folder, {DATA}/<machine>/",
                f.file_name().unwrap_or_default().to_string_lossy()
            ),
            Err(e) => e,
        });
    }
    for folder in folders {
        let nested =
            datafile::folders(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        for model in nested {
            tree_files(&data, &model, 2, &mut tree, &mut errors);
        }
        let listed = datafile::list(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        for f in listed {
            match f {
                Ok(f) => files.push(f),
                Err(e) => errors.push(e),
            }
        }
    }
    files.sort();
    let mut runs = Vec::new();
    for f in files {
        let at = f.strip_prefix(&data).unwrap_or(&f).to_path_buf();
        let name = at.to_string_lossy().into_owned();
        let text = match datafile::read_json_gz(&f) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let mut run: Run = match serde_json::from_str(&text) {
            Ok(r) => r,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        // The start time keeps two runs of one commit on one day apart; names
        // from before it carry only the date.
        let (machine, sha8) = (slug(run.machine.chip.as_str()), run.repo.sha8());
        let named = |when: &str| datafile::named_in(&machine, &format!("{when}-{sha8}"));
        let want = named(&run.generated_utc.stamp());
        if name != want && name != named(run.generated_utc.date()) {
            errors.push(format!(
                "{name}: name it {want} ({})",
                datafile::named_in("<machine>", "<start time>-<sha8>")
            ));
        }
        for m in run.models.iter().filter(|m| m.weights().is_none()) {
            errors.push(format!(
                "{name}: no weights size for {}; add it to WEIGHTS in data.rs",
                m.model_id
            ));
        }
        run.mark_dead();
        run.mark_short();
        run.mark_mem_below_weights();
        run.mark_ttft_too_soon();
        run.file = Path::new(DATA).join(at);
        runs.push(run);
    }
    // The tree's files, per Mac and the start of the run they were split from.
    let mut pieces: BTreeMap<(String, String), Vec<(String, serde_json::Value)>> = BTreeMap::new();
    for f in tree {
        let name = f
            .strip_prefix(&data)
            .unwrap_or(&f)
            .to_string_lossy()
            .into_owned();
        let piece: serde_json::Value = match datafile::read_json_gz(&f)
            .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let (Some(chip), Some(at), Some(sha), Some([model])) = (
            piece["machine"]["chip"].as_str(),
            piece["generated_utc"].as_str(),
            piece["repo"]["sha"].as_str(),
            piece["models"].as_array().map(Vec::as_slice),
        ) else {
            errors.push(format!(
                "{name}: a file of the tree holds one model of a run"
            ));
            continue;
        };
        let stem = model["stem"].as_str().unwrap_or_default();
        let when: data::Utc = match serde_json::from_value(at.into()) {
            Ok(w) => w,
            Err(e) => {
                errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let folders: Vec<&str> = name.split('/').collect();
        let file = datafile::named(&format!("{}-{}", when.stamp(), &sha[..sha.len().min(8)]));
        if folders.first() != Some(&slug(chip).as_str())
            || folders.get(1) != Some(&stem)
            || folders.last() != Some(&file.as_str())
        {
            errors.push(format!(
                "{name}: name it {}/{stem}/<spec>/<server>/{file}",
                slug(chip)
            ));
            continue;
        }
        pieces
            .entry((slug(chip), at.to_string()))
            .or_default()
            .push((name, piece));
    }
    for (_, pieces) in pieces {
        let name = pieces[0].0.clone();
        let mut run: Run =
            match serde_json::from_value(join(pieces.into_iter().map(|(_, p)| p).collect())) {
                Ok(r) => r,
                Err(e) => {
                    errors.push(format!("{name}: {e}"));
                    continue;
                }
            };
        for m in run.models.iter().filter(|m| m.weights().is_none()) {
            errors.push(format!(
                "{name}: no weights size for {}; add it to WEIGHTS in data.rs",
                m.model_id
            ));
        }
        run.mark_dead();
        run.mark_short();
        run.mark_mem_below_weights();
        run.mark_ttft_too_soon();
        run.file = Path::new(DATA).join(name);
        runs.push(run);
    }
    data::keep_the_newest_lineup(&mut runs);
    if errors.is_empty() {
        Ok(runs)
    } else {
        Err(errors
            .iter()
            .map(|e| format!("metal page: {e}"))
            .collect::<Vec<_>>()
            .join("\n"))
    }
}

/// The files under `dir`, `depth` folders deeper (`<model>/<spec>/<server>/` below a Mac's folder):
/// a file above that depth, or a folder at it, is an error naming it.
fn tree_files(
    data: &Path,
    dir: &Path,
    depth: usize,
    files: &mut Vec<std::path::PathBuf>,
    errors: &mut Vec<String>,
) {
    let at = |p: &Path| p.strip_prefix(data).unwrap_or(p).display().to_string();
    let wrong = |p: &Path| {
        format!(
            "{}: a Mac's folder holds whole runs, or one file a model and server at {DATA}/<machine>/<model>/<spec>/<server>/",
            at(p)
        )
    };
    let (listed, nested) = match (datafile::list(dir), datafile::folders(dir)) {
        (Ok(l), Ok(n)) => (l, n),
        (Err(e), _) | (_, Err(e)) => return errors.push(format!("{}: {e}", at(dir))),
    };
    for f in listed {
        match (f, depth) {
            (Ok(f), 0) => files.push(f),
            (Ok(f), _) => errors.push(wrong(&f)),
            (Err(e), _) => errors.push(e),
        }
    }
    for sub in nested {
        match depth {
            0 => errors.push(wrong(&sub)),
            _ => tree_files(data, &sub, depth - 1, files, errors),
        }
    }
}

/// One run from its files in the tree, which `backends/metal/scripts/split_run.py` split it into:
/// each model's fields from every server's file, in the order the run measured its models. A run
/// whose every file is a rival's is rivals-only ([`data::Config::rivals_only`]); scratchy's file,
/// where there is one, gives the rest of the run.
fn join(mut pieces: Vec<serde_json::Value>) -> serde_json::Value {
    use serde_json::Value;
    let rival = |p: &Value| p["config"]["rivals_only"] == Value::Bool(true);
    let rivals_only = pieces.iter().all(rival);
    pieces.sort_by_key(rival);
    let mut run = pieces[0].clone();
    run["config"]["rivals_only"] = rivals_only.into();
    let mut models: Vec<Value> = Vec::new();
    for m in pieces
        .iter()
        .flat_map(|p| p["models"].as_array().into_iter().flatten())
    {
        let Some(have) = models.iter_mut().find(|x| x["stem"] == m["stem"]) else {
            models.push(m.clone());
            continue;
        };
        for (k, v) in m.as_object().into_iter().flatten() {
            match (have.get_mut(k), v) {
                // Keyed by engine (`engine_models`, `engine_declined`): every server's.
                (Some(Value::Object(a)), Value::Object(b)) => a.extend(b.clone()),
                (Some(a), _) if !a.is_null() => {}
                _ => have[k] = v.clone(),
            }
        }
    }
    let order: Vec<Value> =
        (run["config"]["current_models"].as_array().cloned()).unwrap_or_default();
    models.sort_by_key(|m| {
        order
            .iter()
            .position(|s| *s == m["stem"])
            .unwrap_or(usize::MAX)
    });
    run["models"] = models.into();
    run
}

/// Prompts, users counts and answer lengths of a run's users × prompt maps, and its base cell.
type Compared<'a> = (Vec<u32>, Vec<u32>, Vec<u32>, Option<&'a data::Base>);

/// The cells two runs' heat maps and users curve compare scratchy at: the users × prompt map at
/// each answer length run above 1 user, and the base cell. Equal for two runs whose numbers line
/// up, whatever else either swept.
fn compared_cells(run: &Run) -> Option<Compared<'_>> {
    let sc = run.config.scaling.as_ref()?;
    let users = sc.grid_conc.clone().unwrap_or_default();
    // Runs from before `grid_users_output` ran every answer length at every users count.
    let answers = (sc.grid_users_output.clone())
        .or_else(|| sc.grid_output.clone())
        .unwrap_or_default();
    Some((
        sc.grid_input.clone().unwrap_or_default(),
        users,
        answers,
        sc.base.as_ref(),
    ))
}

/// Fill each model's newest numbers on a machine from its earlier runs there, where a run left
/// them out: a run of scratchy alone keeps the other engines' last numbers, and a run without the
/// frozen rung keeps scratchy's last frozen launches. Each one filled in is recorded in
/// [`Model::borrowed`] with the run it came from, which the page shows beside it.
///
/// A rival is borrowed only from a run of the same checkpoint (`model_id`): a stem that moved to
/// other weights is not compared with the rival's numbers for the old ones.
///
/// Every run keeps what it measured. A later run that left an engine out shows that engine's
/// newest earlier numbers, when that earlier run measured the cells this one compares
/// ([`compared_cells`]): a run of another shape (other prompts, users counts or answer lengths
/// across users) measured other cells, and its numbers stay with it. A full run's 512- and
/// 2048-token answers at 1 user are not compared by a quick run, so they do not stop it
/// borrowing. scratchy's own scaling cells and its cold and warm launches are never
/// filled: they are always the run's own, so scratchy is only ever compared with itself across
/// runs by the previous-run badges. Its frozen launches have no shape and are filled whatever the
/// grid.
///
/// A rivals-only run lends the same way, with two differences. It lends only to a run whose Mac
/// was in the same state ([`data::Machine::state`]). And it lends backward too: oMLX is timed after
/// scratchy, so one that ran after the newest scratchy run its Mac matched lends to that run, as
/// if it ran just before it.
fn borrow_earlier(runs: &mut [Run]) {
    type State = (String, Option<u32>, Option<String>);
    let state = |r: &Run| -> State {
        let (macos, wired, power) = r.machine.state();
        (macos.to_string(), wired, power.map(str::to_string))
    };
    let lends_at: Vec<(data::Utc, bool)> = (runs.iter())
        .map(|r| {
            let paired = (runs.iter())
                .filter(|s| !s.config.rivals_only && s.machine.chip == r.machine.chip)
                .filter(|s| s.machine.state() == r.machine.state())
                .map(|s| &s.generated_utc)
                .max()
                .filter(|s| r.config.rivals_only && **s < r.generated_utc);
            (
                paired.unwrap_or(&r.generated_utc).clone(),
                !r.config.rivals_only,
            )
        })
        .collect();
    // Some(state) for a rivals-only run: whose Mac its numbers may go to.
    let lender: Vec<Option<State>> = (runs.iter())
        .map(|r| r.config.rivals_only.then(|| state(r)))
        .collect();
    let mut order: Vec<usize> = (0..runs.len()).collect();
    order.sort_by(|&a, &b| lends_at[a].cmp(&lends_at[b]));
    let shapes: Vec<_> = runs.iter().map(compared_cells).collect();
    let shape_of: Vec<usize> = (0..runs.len())
        .map(|i| (0..=i).find(|&j| shapes[j] == shapes[i]).unwrap_or(i))
        .collect();
    // Per (machine, model, checkpoint): each engine's numbers, with when and the shape they were
    // measured at; per (machine, model), scratchy's frozen launches, with when, as last measured.
    type Measured = (
        Option<Vec<data::Rep>>,
        Option<Vec<data::Cell>>,
        data::Utc,
        usize,
        Option<State>,
    );
    let mut engines: BTreeMap<(String, String, String, &str), Measured> = BTreeMap::new();
    let mut frozen: BTreeMap<(String, String), (Vec<data::Rep>, data::Utc)> = BTreeMap::new();
    // Per (machine, model, checkpoint, engine): its dataset cells as last measured, each tagged
    // with when, with the task cap and the scaling they were measured under (whose rounds say how
    // many tasks each cell sent).
    type Tasked = (
        Vec<data::TaskCell>,
        Option<u32>,
        Option<data::TaskSizing>,
        Option<String>,
        Option<State>,
    );
    let mut task_cells: BTreeMap<(String, String, String, &str), Tasked> = BTreeMap::new();
    for i in order {
        let mac = state(&runs[i]);
        let goes_here = |from: &Option<State>| from.as_ref().is_none_or(|s| *s == mac);
        let run = &mut runs[i];
        let (chip, when) = (
            run.machine.chip.as_str().to_string(),
            run.generated_utc.clone(),
        );
        for m in &mut run.models {
            let at = (chip.clone(), m.stem.clone());
            let id = m.model_id.clone();
            for e in Engine::RIVALS {
                let key = (at.0.clone(), at.1.clone(), id.clone(), e.key());
                let (ladder, cells) = e.fields_mut(m);
                let measured = ladder.as_ref().is_some_and(|l| !l.is_empty())
                    || cells.as_ref().is_some_and(|c| !c.is_empty());
                if measured {
                    let mine = (
                        ladder.clone(),
                        cells.clone(),
                        when.clone(),
                        shape_of[i],
                        lender[i].clone(),
                    );
                    engines.insert(key, mine);
                } else if let Some((l, c, from, shape, lent_by)) = engines.get(&key)
                    && *shape == shape_of[i]
                    && goes_here(lent_by)
                {
                    (*ladder, *cells) = (l.clone(), c.clone());
                    m.borrowed.insert(e.key().to_string(), from.clone());
                }
            }
            // A rival's dataset cells, workload by workload: one this run left out comes from the
            // newest earlier run that measured that workload at that users count, under the same
            // task cap and with as many tasks. The tasks are sampled by a seed of model, workload
            // and users count, so with the same cap and count they are the same tasks; a full
            // run's cell at 4 users sends 16 where a quick run's sends 8. Only engines this run
            // did not time at all are filled, so a run's own measurements are never mixed with
            // another's. Only stacked cells are lent and borrowed: an open-loop cell
            // (`--open-loop`) is keyed by its rate step, which is another rate in a quick run and
            // a full one (0.5× against 0.25× at step 1), and its rates are fractions of its own
            // run's scratchy base. So a run with open-loop cells borrows no rival. A MuSiQue cell
            // drawn from its share of the dev set (`--task-share`) asks the head of that share, a
            // quick run's the first of a full run's: it is borrowed cut to the head this run's
            // scratchy cell asked ([`data::TaskCell::head`]).
            let cap = run_task_cap(&run.config);
            let stacked = |c: &data::TaskCell| matches!(c.load.as_deref(), None | Some("users"));
            let open_loop = !(Engine::Scratchy.tasks(m).iter()).all(stacked);
            type Asked = (String, u32, Option<String>, Option<Vec<String>>);
            let ours: Vec<Asked> = (Engine::Scratchy.tasks(m).iter())
                .filter(|c| stacked(c))
                .map(|c| {
                    (
                        c.workload.clone(),
                        c.conc,
                        c.task_share.clone(),
                        c.task_ids.clone(),
                    )
                })
                .collect();
            let sizing = (run.config.scaling.as_ref()).and_then(data::Scaling::task_sizing);
            // And drawn the same way: a run that samples all of MuSiQue's hops asks other tasks
            // than one that took its first 200.
            let drawn = task_sample(&run.config);
            let accuracy_tasks = (run.config.scaling.as_ref()).and_then(|s| s.accuracy_tasks);
            for e in Engine::RIVALS {
                let Some(slot) = e.tasks_mut(m) else { continue };
                let key = (at.0.clone(), at.1.clone(), id.clone(), e.key());
                match slot.as_ref().filter(|c| !c.is_empty()) {
                    Some(cells) => {
                        // Kept tagged with when, for a later run that borrows them; this run's
                        // own cells stay untagged.
                        let lent: Vec<data::TaskCell> = (cells.iter())
                            .filter(|c| stacked(c))
                            .map(|c| data::TaskCell {
                                borrowed_from: Some(when.clone()),
                                ..c.clone()
                            })
                            .collect();
                        // A run with only open-loop cells lends none, and leaves an earlier
                        // stacked run's cells to lend.
                        if !lent.is_empty() {
                            task_cells
                                .insert(key, (lent, cap, sizing, drawn.clone(), lender[i].clone()));
                        }
                    }
                    None if open_loop => {}
                    None => {
                        let Some((cells, _, theirs, lent_drawn, _)) = task_cells
                            .get(&key)
                            .filter(|(_, c, _, _, lent_by)| *c == cap && goes_here(lent_by))
                        else {
                            continue;
                        };
                        // A MuSiQue cell only from a run that drew its tasks the same way; every
                        // other workload's tasks are as they were. The accuracy cell is sized
                        // apart from the rounds: as many tasks as this run's asked, by the count
                        // the lent cell recorded.
                        let same_tasks = |c: &data::TaskCell| {
                            (!datasets::sampled(&c.workload) || *lent_drawn == drawn)
                                && match (sizing, *theirs) {
                                    _ if datasets::is_scored(&c.workload) => {
                                        c.num_tasks.is_some() && c.num_tasks == accuracy_tasks
                                    }
                                    (Some(a), Some(b)) => {
                                        a.count(&c.workload, c.conc) == b.count(&c.workload, c.conc)
                                    }
                                    _ => false,
                                }
                        };
                        // A cell drawn from a share: the head of it this run's scratchy cell
                        // asked, where both drew from the same share the same way and the lent
                        // cell asked at least as many.
                        let lend = |c: &data::TaskCell| -> Option<data::TaskCell> {
                            let Some(share) = c.task_share.as_ref() else {
                                return same_tasks(c).then(|| c.clone());
                            };
                            let (_, _, _, ids) = (ours.iter()).find(|(w, u, s, _)| {
                                *w == c.workload && *u == c.conc && s.as_ref() == Some(share)
                            })?;
                            let ids = ids.as_ref()?;
                            (*lent_drawn == drawn && c.task_ids.as_ref()?.starts_with(ids))
                                .then(|| c.head(ids.len()))
                                .flatten()
                        };
                        let kept: Vec<data::TaskCell> = cells.iter().filter_map(lend).collect();
                        if !kept.is_empty() {
                            *slot = Some(kept);
                        }
                    }
                }
            }
            let own: Vec<data::Rep> = (Engine::Scratchy.ladder(m).iter())
                .filter(|r| r.scenario == Scenario::Frozen)
                .cloned()
                .collect();
            if !own.is_empty() {
                frozen.insert(at, (own, when.clone()));
            } else if let Some((reps, from)) = frozen.get(&at).filter(|_| served(m)) {
                (m.cache_ladder.get_or_insert_with(Vec::new)).extend(reps.iter().cloned());
                m.borrowed
                    .insert(data::BORROWED_FROZEN.to_string(), from.clone());
            }
        }
    }
}

/// The longest dataset prompt a run sent (`config.scaling.task_max_prompt`): two runs' tasks are
/// the same tasks only under the same cap.
fn run_task_cap(config: &data::Config) -> Option<u32> {
    config.scaling.as_ref().and_then(|s| s.task_max_prompt)
}

/// How a run drew its RAG cells' tasks ([`data::Scaling::task_sample`]): None in runs from before
/// it was recorded, which drew from MuSiQue's first 200.
fn task_sample(config: &data::Config) -> Option<String> {
    config.scaling.as_ref().and_then(|s| s.task_sample.clone())
}

/// The comparison engines' releases as the runner recorded them: every engine
/// from `config.engines`, else the mlx-lm/ollama pair older runs kept.
fn engine_versions(run: &Run) -> String {
    let c = &run.config;
    let parts: Vec<String> = match &c.engines {
        Some(es) => es
            .iter()
            .filter(|e| e.key != "scratchy" && e.installed == Some(true))
            .filter_map(|e| {
                Some(format!(
                    "{} {}",
                    e.label,
                    e.version.as_deref().filter(|v| !v.is_empty())?
                ))
            })
            .collect(),
        None => c
            .engine_versions
            .iter()
            .flatten()
            .filter_map(|(k, v)| {
                let label = Engine::ALL.into_iter().find(|e| e.key() == k)?.label();
                Some(format!("{label} {}", v.as_deref()?))
            })
            .collect(),
    };
    if parts.is_empty() {
        "not recorded".to_string()
    } else {
        parts.join(" · ")
    }
}

/// Whether the run was an agreed, fully pinned one.
fn pinned(run: &Run) -> String {
    match run.config.pinned {
        None => "not recorded".to_string(),
        Some(true) => "yes".to_string(),
        Some(false) => match run.config.pin_problems.as_deref() {
            Some(ps) if !ps.is_empty() => format!("no: {}", ps.join("; ")),
            _ => "no".to_string(),
        },
    }
}

fn commit(run: &Run) -> Element {
    rsx! { a { href: "{REPO}/commit/{run.repo.sha}", code { "{run.repo.sha8()}" } } }
}

/// The machine and its runs, folded under the pair's heading: `about` (the machine, the model's
/// files and build), then a row a run.
pub(super) fn runs_table(runs: &[&Run], about: Element) -> Element {
    rsx! {
        Fold { title: "This machine and its runs ({runs.len()})",
            {about}
            Table {
                headers: headers(["when", "scratchy", "steps", "cold priming launches", "scratchy KV cache", "scratchy serve flags", "engine versions", "pinned", "data"]),
                for run in runs.iter().rev() {
                    {
                        let [(_, flags), (_, kv)] = settings(run);
                        let file = run.file.display();
                        rsx! {
                            TableRow {
                                TableCell { "{run.generated_utc.minute()} UTC" }
                                TableCell { {commit(run)} }
                                TableCell { "{run.config.scenarios.join(\", \")}" }
                                TableCell { {run.config.cold_priming_launches.map_or("not recorded".to_string(), |n| n.to_string())} }
                                TableCell { "{kv}" }
                                TableCell { code { "{flags}" } }
                                TableCell { "{engine_versions(run)}" }
                                TableCell { "{pinned(run)}" }
                                TableCell { a { href: "{file}", "json.gz" } }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// What an engine served for this model, for its row: the ollama tag or GGUF
/// file it loaded, with its quantization when it reported one. Runs from
/// before `engine_models` kept only ollama's.
pub(super) fn served_as(m: &Model, e: Engine) -> Option<String> {
    let (model, quant) = match m.engine_models.as_ref().and_then(|em| em.get(e.key())) {
        Some(s) => (s.model.clone(), s.quantization.clone()),
        None if e == Engine::Ollama => {
            let o = m.ollama.as_ref()?;
            (o.tag.clone(), o.quantization.clone())
        }
        None => return None,
    };
    // The MLX engines serve scratchy's own checkpoint (`Engine::serves_mlx_checkpoint`): nothing to
    // add. The others serve their own build, named here.
    let model = match e {
        _ if e.serves_mlx_checkpoint() => None,
        Engine::Ollama => model,
        _ => model.map(|m| m.rsplit(':').next().unwrap_or_default().to_string()),
    };
    let parts: Vec<String> = [model, quant]
        .into_iter()
        .flatten()
        .filter(|s| !s.is_empty())
        .collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Everything else that can move a run-to-run number besides scratchy's own
/// code: the base shape, the other engines' releases, whether the run was
/// pinned, macOS, and the model files. Unrecorded on either side never counts
/// as a change, so runs from before a field existed do not all warn.
fn conditions(run: &Run, m: &Model) -> [(&'static str, String); 5] {
    let (i, o, c) = base_of(run, m);
    let shape = if run.config.base().is_some() {
        format!("{}/{}/{}", opt(i), opt(o), opt(c))
    } else {
        "not recorded".to_string()
    };
    let files = m
        .model_files
        .as_ref()
        .and_then(|f| f.revision.as_deref())
        .map_or("not recorded".to_string(), |r| {
            r[..r.len().min(8)].to_string()
        });
    let pin = pinned(run);
    [
        ("base shape (in/out/users)", shape),
        ("engine versions", engine_versions(run)),
        (
            "pinned",
            pin.split(':').next().unwrap_or_default().to_string(),
        ),
        ("macOS", run.machine.macos.to_string()),
        ("model files", files),
    ]
}

fn conditions_changed(run: &Run, m: &Model, prev: Entry) -> String {
    conditions(run, m)
        .into_iter()
        .zip(conditions(prev.run, prev.m))
        .filter(|((_, now), (_, then))| {
            now != then && now != "not recorded" && then != "not recorded"
        })
        .map(|((k, now), (_, then))| format!("{k} {then} then, {now} now"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// What differs from a model's previous run here, besides scratchy's own code: its settings and
/// its conditions. Empty with no previous run, or none that scratchy served.
pub(super) fn previous_run(seen: &[Entry]) -> Option<Element> {
    let Entry { run, m } = *seen.last()?;
    let prev = seen[..seen.len() - 1]
        .iter()
        .rev()
        .find(|e| served(e.m))
        .copied()?;
    let changed = settings_changed(run, prev.run);
    let around = conditions_changed(run, m, prev);
    Some(rsx! {
        p { style: "font-size: 0.875rem",
            "Previous run here: {prev.run.generated_utc.date()}, "
            code { "{prev.run.repo.sha8()}" }
            ", its scratchy line drawn faint behind this one's."
            if !changed.is_empty() {
                " " strong { "Settings differ from that run" } " ({changed}), so a change is not the code alone."
            }
            if !around.is_empty() {
                " " strong { "Also different" } ": {around}."
            }
        }
    })
}

/// What the marks on a grid number mean: an answer that arrived in one piece, one that some did,
/// a cell where requests failed, answers short of what was asked.
pub(super) fn marks_key() -> Element {
    info(
        "",
        rsx! {
            strong { "no stream" } ": the answer arrived in one piece, so TTFT and TPOT could not be timed. "
            strong { "†" } ": some answers did; the timing comes from the rest (the table views say how many). "
            strong { "{FAILED}" } ": some requests failed (an error or a timeout, usually the engine running out of \
                       memory), so every number in that cell covers only the rest. "
            strong { "{SHORT}" } ": the answers came back short of the tokens asked for. Every request asks the \
                       engine to ignore EOS and answer to length; ollama, oMLX before 0.7.3 and sometimes mlx-lm \
                       stop at EOS anyway, so the cell measured less decode than its label says, which flatters \
                       tok/s (the table views say what share)."
        },
    )
}

// ------------------------------------------------------------------ indexing

/// One model's result within one run.
#[derive(Clone, Copy)]
pub(super) struct Entry<'a> {
    pub(super) run: &'a Run,
    pub(super) m: &'a Model,
}

/// One machine's runs, oldest first, and per model (in order of first
/// appearance) every entry, oldest first: the last is the one shown.
pub(super) struct MachineRuns<'a> {
    pub(super) runs: Vec<&'a Run>,
    pub(super) models: Vec<(&'a str, Vec<Entry<'a>>)>,
}

impl<'a> MachineRuns<'a> {
    pub(super) fn latest(&self, stem: &str) -> Option<Entry<'a>> {
        self.models
            .iter()
            .find(|(s, _)| *s == stem)
            .and_then(|(_, es)| es.last().copied())
    }
}

/// The models the runner measured as current when this run was made: its
/// full set, or the default list the first runs to record one kept; None for
/// runs older than that.
fn current_models(run: &Run) -> Option<&Vec<String>> {
    run.config
        .current_models
        .as_ref()
        .or(run.config.default_models.as_ref())
        .filter(|v| !v.is_empty())
}

/// Per machine, by chip name. Newer runs win, so a model shows its newest
/// numbers. A model is retired once the newest run that recorded the
/// runner's current models leaves it out and ran it no later, so a --models
/// subset hides nothing; runs before that record keep every model.
fn index(runs: &[Run]) -> BTreeMap<&str, MachineRuns<'_>> {
    let mut by_time: Vec<&Run> = runs.iter().collect();
    by_time.sort_by(|a, b| a.generated_utc.cmp(&b.generated_utc));
    let mut machines: BTreeMap<&str, MachineRuns> = BTreeMap::new();
    for run in by_time {
        let mr = machines
            .entry(run.machine.chip.as_str())
            .or_insert_with(|| MachineRuns {
                runs: Vec::new(),
                models: Vec::new(),
            });
        mr.runs.push(run);
        for m in &run.models {
            let e = Entry { run, m };
            match mr.models.iter_mut().find(|(s, _)| *s == m.stem) {
                Some((_, es)) => es.push(e),
                None => mr.models.push((&m.stem, vec![e])),
            }
        }
    }
    for mr in machines.values_mut() {
        let Some(newest) = mr.runs.iter().rev().find(|r| current_models(r).is_some()) else {
            continue;
        };
        let keep = current_models(newest).cloned().unwrap_or_default();
        let when = &newest.generated_utc;
        mr.models.retain(|(stem, es)| {
            keep.iter().any(|k| k == stem) || es.last().is_some_and(|e| &e.run.generated_utc > when)
        });
    }
    machines
}

/// The machines in page order: smallest memory first, then by chip name, so a row reads up from
/// the small set's Macs to the large set's.
pub(super) fn in_order<'a>(machines: &BTreeMap<&'a str, MachineRuns<'a>>) -> Vec<&'a str> {
    let memory = |chip: &str| {
        machines[chip].runs[machines[chip].runs.len() - 1]
            .machine
            .memory_gb
    };
    let mut chips: Vec<&str> = machines.keys().copied().collect();
    chips.sort_by_key(|&c| (memory(c), c));
    chips
}

// ------------------------------------------------------------------- render

/// The run settings that change scratchy's numbers on their own: its serve
/// flags and KV cache setting, as the runner recorded them.
fn settings(run: &Run) -> [(&'static str, &str); 2] {
    fn or<'a>(v: &'a Option<String>, unset: &'static str) -> &'a str {
        v.as_deref().filter(|s| !s.is_empty()).unwrap_or(unset)
    }
    let c = &run.config;
    [
        ("serve flags", or(&c.scratchy_serve_args, "none")),
        ("KV cache", or(&c.kv_cache_dtype, "default")),
    ]
}

/// Human-readable differences in settings between two runs, or "".
fn settings_changed(run: &Run, prev: &Run) -> String {
    settings(run)
        .iter()
        .zip(settings(prev))
        .filter(|((_, now), (_, then))| now != then)
        .map(|((k, now), (_, then))| format!("{k} {then} then, {now} now"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// A model's base shape: the run's, with the users count the runner lowered
/// for a model whose KV cache would not fit more (GLM-4.5-Air).
fn base_of(run: &Run, m: &Model) -> (Option<u32>, Option<u32>, Option<u32>) {
    let b = run.config.base();
    let conc = m
        .scaling_limits
        .as_ref()
        .and_then(|l| l.base_conc)
        .or(b.and_then(|b| b.conc));
    (b.and_then(|b| b.input), b.and_then(|b| b.output), conc)
}

/// Where a model's users numbers come from: the separate users sweep at the
/// base shape (older runs, or `--scale-axes conc`), else the grid's own users
/// dimension (#349), at the base prompt where the grid ran it (its middle one
/// otherwise) and the answer length it ran at every users count.
#[derive(Clone, Copy, PartialEq)]
enum UsersFrom {
    Sweep,
    Grid { input: u32, output: u32 },
}

fn users_from(m: &Model, run: &Run) -> UsersFrom {
    if Engine::Scratchy
        .cells(m)
        .iter()
        .any(|c| matches!(c.at, At::Conc(_)))
    {
        return UsersFrom::Sweep;
    }
    let sc = run.config.scaling.as_ref();
    let mid = |v: Option<&Vec<u32>>| v.filter(|v| !v.is_empty()).map(|v| v[v.len() / 2]);
    let ins = sc.and_then(|s| s.grid_input.as_ref());
    let base = base_of(run, m)
        .0
        .filter(|b| ins.is_some_and(|i| i.contains(b)));
    let output = match sc.and_then(|s| s.grid_users_output.as_ref()) {
        Some(_) => Some(glance_answer(run)),
        None => mid(sc.and_then(|s| s.grid_output.as_ref())),
    };
    match (base.or_else(|| mid(ins)), output) {
        (Some(input), Some(output)) => UsersFrom::Grid { input, output },
        _ => UsersFrom::Sweep,
    }
}

/// One engine's cells by users count, from wherever this model's come from.
fn by_users<'a>(m: &'a Model, run: &Run, e: Engine) -> BTreeMap<u32, &'a Cell> {
    let base = base_of(run, m).2.unwrap_or(0);
    match users_from(m, run) {
        UsersFrom::Sweep => e
            .cells(m)
            .iter()
            .filter_map(|c| match c.at {
                At::Conc(n) => Some((n, c)),
                _ => None,
            })
            .collect(),
        UsersFrom::Grid { input, output } => e
            .cells(m)
            .iter()
            .filter(|c| c.at == At::Grid { input, output })
            .map(|c| (c.users.unwrap_or(base), c))
            .collect(),
    }
}

/// The prompt and answer sizes a model's users numbers were measured at.
fn users_shape(m: &Model, run: &Run) -> (Option<u32>, Option<u32>) {
    match users_from(m, run) {
        UsersFrom::Sweep => {
            let (i, o, _) = base_of(run, m);
            (i, o)
        }
        UsersFrom::Grid { input, output } => (Some(input), Some(output)),
    }
}

/// The parity gate's verdict for the model line: scratchy and mlx-lm must
/// give the same greedy answers before anything is timed. None for runs from
/// before the gate.
pub(super) fn parity(m: &Model) -> Option<String> {
    m.parity_mlx_lm.map(|p| match (p, &m.parity_skipped) {
        (None, Some(why)) => format!("answers not checked against mlx-lm: {why}"),
        (Some(true), _) => match &m.parity_ties {
            Some(ties) if !ties.is_empty() => {
                let n = ties.values().flatten().count();
                format!(
                    "answers checked against mlx-lm, Apple's reference: they match, but for {n} \
                     near-tie word{}",
                    if n == 1 { "" } else { "s" }
                )
            }
            _ => "answers checked against mlx-lm, Apple's reference: they match".to_string(),
        },
        (Some(false), _) => {
            "answers checked against mlx-lm, Apple's reference: they differ".to_string()
        }
        (None, None) => "answers not checked (no mlx-lm)".to_string(),
    })
}

pub(super) fn parity_info() -> Element {
    info(
        "",
        rsx! {
            "A correctness check, not a speed comparison: before anything is timed, scratchy and mlx-lm, \
             Apple's own implementation of the model, answer the same short prompts, and the answers must \
             match. Where they part, mlx-lm scores the word scratchy picked: one within a logit of mlx-lm's \
             own top choice is a near-tie two correct implementations can break either way, and passes. A \
             word further behind means scratchy loaded the model wrong, so that model is not timed at all."
        },
    )
}

/// The speed-up helper scratchy's server ran for a model, for its run line: "speed-up helper:
/// DFlash2, guessing 7 tokens a step", or none; None where the run did not record it.
pub(super) fn helper(m: &Model) -> Option<String> {
    let s = m.spec_decode.as_ref()?;
    let Some(drafter) = s.drafter.as_deref() else {
        return Some("speed-up helper: none".to_string());
    };
    let name = match drafter {
        "dflash2" => "DFlash2",
        "mtp" => "MTP",
        other => other,
    };
    Some(match s.drafts_per_step {
        Some(n) => format!("speed-up helper: {name}, guessing {n} tokens a step"),
        None => format!("speed-up helper: {name}"),
    })
}

/// What [`helper`] means, and where the server ran none, its own words why.
pub(super) fn helper_info(m: &Model) -> Element {
    let why = (m.spec_decode.as_ref()).and_then(|s| s.why.as_deref());
    info(
        "",
        rsx! {
            "Speculative decoding: a small, fast helper (DFlash2, or the model's own \
             multi-token-prediction head, MTP) guesses the next few tokens, and the model checks \
             them all in one step. Each guess it keeps is a token it did not make one at a time; a \
             wrong guess costs that step's extra work. scratchy runs a helper by itself where it finds \
             one for the model; oMLX and mlx-lm guess nothing by default, so where scratchy has one, \
             its numbers are with it and theirs without."
            if let Some(why) = why { p { "The server: {why}" } }
        },
    )
}

/// How many of a cell's guessed tokens scratchy's helper kept, of how many: "74% of 1,229"; None
/// where it guessed none.
/// The share of a cell's speculative-decoding guesses it kept, "23%".
pub(super) fn kept_share(d: Option<&data::Drafts>) -> Option<String> {
    let d = d.filter(|d| d.draft_tokens > 0)?;
    Some(format!(
        "{:.0}%",
        100.0 * d.accepted_tokens as f64 / d.draft_tokens as f64
    ))
}

/// That share with how many guesses it is over: "23% of 1,229".
pub(super) fn kept(d: Option<&data::Drafts>) -> Option<String> {
    let d = d.filter(|d| d.draft_tokens > 0)?;
    Some(format!(
        "{} of {}",
        kept_share(Some(d)).unwrap_or_default(),
        thousands(d.draft_tokens as usize)
    ))
}

fn info(label: &str, body: Element) -> Element {
    rsx! { Toggletip { label, alignment: Alignment::Bottom, {body} } }
}

fn users_info() -> Element {
    info(
        "",
        rsx! { "Requests in flight at once. An engine may batch fewer than it is offered." },
    )
}

fn about() -> Element {
    info(
        "About these numbers",
        rsx! {
            "A dataset's tasks are the same to every engine, sampled by a seed of model, dataset and users \
             count. The random-token grid's prompts are made up, a fixed size, and unique per request so no cache \
             can answer them (warmups use prompts of their own). Greedy decoding (temperature 0) on every engine. \
             oMLX (as shipped, and with 4-bit TurboQuant KV), mlx-lm, vllm-metal and Splash run the same MLX \
             checkpoint as scratchy (Splash on the Qwen models only, with the draft model it ships); ollama, \
             llama.cpp and mistral.rs run their own quantizations, named as what each served. Under every machine \
             and model: its runs table, with engine versions and whether a run was pinned, and scratchy's build \
             time for the model."
        },
    )
}

fn opt(v: Option<u32>) -> String {
    v.map_or("?".to_string(), |v| v.to_string())
}

/// One line of a chart: its label, series colour, and (x, value) points; a
/// point present but None was not measured.
pub(super) struct Series {
    pub(super) label: String,
    pub(super) class: &'static str,
    pub(super) pts: Vec<(u32, Option<f64>)>,
}

/// What a sweep's charts put on x.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Sweep {
    /// Offered concurrent users, at the base shape (or the grid's middle cell).
    Users,
    /// Prompt tokens, at the base answer size and users.
    Prompt,
}

impl Sweep {
    fn at(self, c: &Cell) -> Option<u32> {
        match (self, c.at) {
            (Sweep::Users, At::Conc(n)) | (Sweep::Prompt, At::Input(n)) => Some(n),
            _ => None,
        }
    }
    fn xlabel(self) -> &'static str {
        match self {
            Sweep::Users => "offered concurrent users",
            Sweep::Prompt => "prompt tokens",
        }
    }
    fn metrics(self) -> [(Metric, &'static str, &'static str); 2] {
        match self {
            Sweep::Users => [
                (Metric::Throughput, "Output tokens a second", "tok/s"),
                (Metric::E2el, "End-to-end p50", "ms"),
            ],
            Sweep::Prompt => [
                (Metric::Ttft, "TTFT p50", "ms"),
                (Metric::PeakMem, "Peak memory", "MiB"),
            ],
        }
    }
}

/// One bar chart: the sweep's points on x, each a category in the order
/// measured, a bar per series at each.
pub(super) fn bar_chart(
    series: &[Series],
    xs: &[u32],
    (title, ylabel): (&str, &str),
    sweep: Sweep,
    height: &str,
    label: &str,
) -> Element {
    let data = (series.iter())
        .flat_map(|s| {
            (s.pts.iter()).map(|&(x, value)| BarPoint {
                group: &s.label,
                key: x.to_string(),
                value,
            })
        })
        .collect();
    // Each user count a category, in the order measured.
    let keys = xs.iter().map(u32::to_string).collect();
    let colours = series.iter().map(|s| (s.label.as_str(), colour(s.class)));
    grouped_bars(
        data,
        keys,
        colours,
        (title, sweep.xlabel(), ylabel),
        height,
        label,
    )
}

/// A model's full grid as a heatmap. With a rival, values are how many times
/// faster scratchy is (as log2), coloured over RATIO_RANGE by RATIO_STEPS. Without one,
/// scratchy's own values on Carbon's sequential palette.
fn grid_heatmap(
    title: String,
    grid: TableAxes,
    data: Vec<HeatPoint>,
    total_label: String,
    ratio: bool,
    label: &str,
    scale: Option<&str>,
) -> Element {
    let (rows, columns) = (grid.down.1.len(), grid.across.1.len());
    let spec = Chart::Heatmap {
        data,
        options: ChartOptions {
            color: ratio.then_some(Colour::Gradient {
                gradient: Gradient {
                    colors: &RATIO_STEPS,
                },
            }),
            heatmap: Some(HeatmapOptions {
                color_legend: ColorLegend {
                    // Shown only without a rival; ratio grids use ratio_scale.
                    title: total_label.clone(),
                    kind: "quantize",
                },
                color_domain: ratio.then_some(RATIO_RANGE),
            }),
            width: Some(format!("{}px", 140 + 72 * columns)),
            legend: ratio.then_some(Enabled { enabled: false }),
            locale: Locale::total(total_label),
            // Room for the axes (and Carbon's legend when it shows), then
            // about 64px a cell. Carbon sets its box to this width.
            ..ChartOptions::new(
                title,
                grid.axes(None),
                format!("{}px", if ratio { 100 } else { 160 } + 56 * rows),
            )
        },
        ratio,
    };
    // Narrower on a narrow screen. Never a scroll box: scrolling one way
    // makes the other scroll too, and Carbon's tooltip, drawn inside the box,
    // then grows a scrollbar that resizes the chart under the pointer, over
    // and over.
    chart(&spec, label, "max-width: 100%", scale)
}

/// A cell's value for a table view, with what its marks mean: how many
/// requests went untimed, or failed.
fn table_value(c: Option<&Cell>, metric: Metric) -> String {
    let note = marks_note(c, metric);
    if note.is_empty() {
        cfmt(c, metric)
    } else {
        format!("{} ({note})", cfmt(c, metric))
    }
}

fn sweep_cells(cells: &[Cell], sweep: Sweep) -> BTreeMap<u32, &Cell> {
    cells
        .iter()
        .filter_map(|c| Some((sweep.at(c)?, c)))
        .collect()
}

/// A sweep as small multiples: per metric, one small chart per engine scratchy
/// is compared with, each scratchy (blue) against that one engine (orange), so
/// however many engines a run has, no chart holds more than two. How scratchy
/// moved between runs is the Over time tab's.
pub(super) fn sweep_part<'a>(m: &'a Model, run: &Run, sweep: Sweep) -> Element {
    let map_of = |mm: &'a Model, rr: &Run, e: Engine| -> BTreeMap<u32, &'a Cell> {
        match sweep {
            Sweep::Users => by_users(mm, rr, e),
            Sweep::Prompt => sweep_cells(e.cells(mm), sweep),
        }
    };
    // Every engine that ran this model, scratchy first, with its cells at
    // this sweep's source (empty when it has none there).
    let ran: Vec<(Engine, BTreeMap<u32, &Cell>)> = Engine::ALL
        .iter()
        .filter(|&&e| e.ran(m))
        .map(|&e| (e, map_of(m, run, e)))
        .collect();
    // A sweep no engine has a cell for was not run: no section. Otherwise the
    // section stays, and says who is missing, rather than vanish.
    if ran.iter().all(|(_, cs)| cs.is_empty()) {
        return rsx! {};
    }
    let cells: Vec<&(Engine, BTreeMap<u32, &Cell>)> =
        ran.iter().filter(|(_, cs)| !cs.is_empty()).collect();
    let empty = BTreeMap::new();
    let mine = ran
        .iter()
        .find(|(e, _)| *e == Engine::Scratchy)
        .map_or(&empty, |(_, cs)| cs);
    let mut xs: Vec<u32> = cells
        .iter()
        .flat_map(|(_, cs)| cs.keys().copied())
        .collect();
    xs.sort_unstable();
    xs.dedup();

    let line =
        |label: &str, class: &'static str, cs: &BTreeMap<u32, &Cell>, metric: Metric| Series {
            label: label.to_string(),
            class,
            pts: xs
                .iter()
                .filter_map(|x| Some((*x, timing(Some(cs.get(x)?), metric))))
                .collect(),
        };
    let rivals: Vec<&(Engine, BTreeMap<u32, &Cell>)> =
        ran.iter().filter(|(e, _)| *e != Engine::Scratchy).collect();
    let row = |metric: Metric, title: &str, ylabel: &str| -> Element {
        let plotted =
            |cs: &BTreeMap<u32, &Cell>| cs.values().any(|c| timing(Some(c), metric).is_some());
        // One chart per engine scratchy is compared with, kept while either
        // side has a point to draw; scratchy alone when there is none.
        let pairs: Vec<(String, Vec<Series>)> = if rivals.is_empty() {
            vec![(
                "scratchy".to_string(),
                vec![line("scratchy", "s1", mine, metric)],
            )]
        } else {
            rivals
                .iter()
                .map(|(e, cs)| {
                    let ss = vec![
                        line("scratchy", "s1", mine, metric),
                        line(e.label(), "s2", cs, metric),
                    ];
                    (format!("vs {}", e.label()), ss)
                })
                .collect()
        };
        let charts: Vec<(String, Vec<Series>)> = pairs
            .into_iter()
            .map(|(t, mut ss)| {
                ss.retain(|s| s.pts.iter().any(|p| p.1.is_some()));
                (t, ss)
            })
            .filter(|(_, ss)| !ss.is_empty())
            .collect();
        // Each engine not plotted, by why: no cells at all, every cell from a server that had
        // stopped answering, or cells whose answers never streamed.
        let (mut no_cells, mut dead, mut no_stream) = (Vec::new(), Vec::new(), Vec::new());
        for (e, cs) in ran.iter().filter(|(_, cs)| !plotted(cs)) {
            if cs.is_empty() {
                no_cells.push(e.label())
            } else if cs.values().all(|c| c.dead) {
                dead.push(e.label())
            } else {
                no_stream.push(e.label())
            }
        }
        rsx! {
            // One of a row's measures, two a row across the panel, as the dataset sections' users
            // charts are.
            div { style: "min-width: 0",
              Stack { gap: 2,
                strong { "{title}" }
                div { style: "display: flex; flex-direction: column; gap: 1rem",
                    for (t, ss) in &charts {
                        div {
                            {bar_chart(ss, &xs, (t.as_str(), ylabel), sweep, "280px", &format!("{title}, scratchy {t}"))}
                        }
                    }
                }
                if !dead.is_empty() {
                    p { "{dead.join(\", \")}: the server had stopped answering, so every request failed; not plotted." }
                }
                if !no_stream.is_empty() {
                    p { "{no_stream.join(\", \")}: {NO_STREAM}, not plotted." }
                }
                if !no_cells.is_empty() {
                    p { "{no_cells.join(\", \")}: no numbers for this sweep (its requests failed or it was not measured; see the run's logs), not plotted." }
                }
              }
            }
        }
    };
    let xs_text = match xs.split_last() {
        Some((l, rest)) if !rest.is_empty() => format!(
            "{} and {l}",
            rest.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some((l, _)) => l.to_string(),
        None => String::new(),
    };
    let (_, output, conc) = base_of(run, m);
    let (ui, uo) = users_shape(m, run);
    let from_grid = if matches!(users_from(m, run), UsersFrom::Grid { .. }) {
        ", the grid's middle cell"
    } else {
        ""
    };
    let (heading, intro) = match sweep {
        Sweep::Users => (
            "As users are added",
            rsx! {
                "Throughput and end-to-end time with {xs_text} users at once " {users_info()}
                "; {opt(ui)}-token prompts, {opt(uo)}-token answers{from_grid}. One small chart per engine, each scratchy \
                 against that engine. A line that rises in the second row means \
                 each request takes longer as more share the engine; once the GPU is busy, scheduling only moves \
                 that wait between the first token and the rest, so the end-to-end time is what is compared."
            },
        ),
        Sweep::Prompt => (
            "As prompts get longer",
            rsx! {
                "Time to first token and the server's peak memory with {xs_text}-token prompts; {opt(output)}-token \
                 answers, {opt(conc)} users at once. One small chart per engine, each scratchy against that engine. \
                 Prompts past a model's own context are left out."
            },
        ),
    };
    let mut table_headers = vec![sweep.xlabel().to_string()];
    table_headers.extend(xs.iter().map(u32::to_string));
    let table_metrics: &[(Metric, &str)] = match sweep {
        Sweep::Users => &[(Metric::Throughput, "tok/s"), (Metric::E2el, "E2EL ms")],
        Sweep::Prompt => &[
            (Metric::Ttft, "TTFT ms"),
            (Metric::Throughput, "tok/s"),
            (Metric::PeakMem, "peak MiB"),
        ],
    };
    let [(m1, t1, y1), (m2, t2, y2)] = sweep.metrics();
    part(
        4,
        heading,
        intro,
        rsx! {
            div { style: "display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 20rem), 1fr)); gap: 1rem 1.5rem; align-items: start",
                {row(m1, t1, y1)}
                {row(m2, t2, y2)}
            }
            Fold { title: "Table view",
                Table { headers: table_headers,
                    for (e, cs) in &cells {
                        for (metric, name) in table_metrics {
                            TableRow {
                                TableCell { "{e.label()} · {name}" }
                                for x in &xs { TableCell { {table_value(cs.get(x).copied(), *metric)} } }
                            }
                        }
                    }
                }
            }
        },
    )
}

/// One engine's cells in one slice of the grid, by (row, column).
type ByShape<'a> = BTreeMap<(u32, u32), &'a Cell>;

/// One slice of a model's grid (users × prompt × answer tokens): one
/// dimension held at one value, the other two read like a table.
#[derive(Clone, Copy, PartialEq)]
enum Slice {
    /// Users at once down, prompt tokens across, at one answer length: the
    /// heat maps, read like spyre.html's batch by context.
    Answer(u32),
}

impl Slice {
    /// Where a cell sits in this slice, (row, column), if it is in it. Cells
    /// from before the grid had its own users count ran at `base`.
    fn place(self, c: &Cell, base: u32) -> Option<(u32, u32)> {
        let At::Grid { input, output } = c.at else {
            return None;
        };
        let users = c.users.unwrap_or(base);
        match self {
            Slice::Answer(a) => (output == a).then_some((users, input)),
        }
    }

    /// Its rows and columns, each smallest first: the smallest on top.
    fn axes(self, down: &[u32], across: &[u32]) -> TableAxes<'static> {
        let (d, a) = ("users at once", "prompt tokens");
        TableAxes {
            across: (a, across.iter().map(u32::to_string).collect()),
            down: (d, down.iter().map(u32::to_string).collect()),
        }
    }
}

/// A model's grid at one slice: its rows and columns, each engine's cells,
/// and the engines scratchy is compared against.
#[derive(Clone)]
struct ShapeGrid<'a> {
    slice: Slice,
    down: Vec<u32>,
    across: Vec<u32>,
    have: Vec<(Engine, ByShape<'a>)>,
    /// The headline comparison: the first of Engine::RIVALS with a live cell here.
    rival: Option<Engine>,
    /// Every engine the run has a grid for, the rival first.
    present: Vec<Engine>,
}

/// The users counts a model's grid ran at, fewest first. Cells from before
/// the grid had its own count ran at the base count.
fn grid_users(m: &Model, run: &Run) -> Vec<u32> {
    let base = base_of(run, m).2.unwrap_or(0);
    let mut us: Vec<u32> = Engine::Scratchy
        .cells(m)
        .iter()
        .filter(|c| matches!(c.at, At::Grid { .. }))
        .map(|c| c.users.unwrap_or(base))
        .collect();
    us.sort_unstable();
    us.dedup();
    us
}

/// The answer length the overview's heat maps show a run's grid at: the one it ran at every users
/// count (`grid_users_output`, 64 tokens since that field), else the 128 of the runs before it.
fn glance_answer(run: &Run) -> u32 {
    (run.config.scaling.as_ref())
        .and_then(|s| s.grid_users_output.as_ref())
        .and_then(|os| os.first().copied())
        .unwrap_or(128)
}

/// A run's grid answer lengths across its users counts, each a users × prompt
/// map: the overview's first, then the rest, shortest first. A run that ran
/// some lengths only at 1 user (`grid_users_output`) has no map for those.
fn grid_answers(run: &Run) -> Vec<u32> {
    let sc = run.config.scaling.as_ref();
    let mut os = (sc.and_then(|s| s.grid_users_output.clone()))
        .or_else(|| sc.and_then(|s| s.grid_output.clone()))
        .unwrap_or_default();
    let glance = glance_answer(run);
    os.sort_unstable_by_key(|&o| (o != glance, o));
    os.dedup();
    os
}

impl<'a> ShapeGrid<'a> {
    /// None when scratchy has no cells in that slice.
    fn of(m: &'a Model, run: &'a Run, slice: Slice) -> Option<Self> {
        let base = base_of(run, m).2.unwrap_or(0);
        let sc = run.config.scaling.as_ref()?;
        let across: Vec<u32> = (sc.grid_input.iter().flatten().copied())
            .filter(|&i| sc.max_prompt.is_none_or(|max| i <= max))
            .collect();
        let down = grid_users(m, run);
        let have: Vec<_> = Engine::ALL
            .iter()
            .map(|&e| {
                let cs = e
                    .cells(m)
                    .iter()
                    .filter_map(|c| Some((slice.place(c, base)?, c)))
                    .collect();
                (e, cs)
            })
            .collect();
        let g = ShapeGrid {
            slice,
            down,
            across,
            have,
            rival: None,
            present: Vec::new(),
        };
        if g.cells(Engine::Scratchy).is_empty() || g.down.is_empty() || g.across.is_empty() {
            return None;
        }
        let present: Vec<Engine> = Engine::RIVALS
            .into_iter()
            .filter(|&e| !g.cells(e).is_empty())
            .collect();
        // The headline comparison is the first rival with a live cell: one whose server stopped
        // answering for the whole slice has nothing to compare against, while a later one does.
        let rival = (present.iter().copied())
            .find(|&e| g.cells(e).values().any(|c| !c.dead))
            .or(present.first().copied());
        Some(ShapeGrid {
            rival,
            present,
            ..g
        })
    }

    fn cells(&self, e: Engine) -> &ByShape<'a> {
        &self
            .have
            .iter()
            .find(|(h, _)| *h == e)
            .expect("every engine has an entry")
            .1
    }

    fn axes(&self) -> TableAxes<'static> {
        self.slice.axes(&self.down, &self.across)
    }

    /// Only the users counts `load` scores ([`Load`]).
    fn under(&self, load: Load) -> Self {
        ShapeGrid {
            down: load.users(&self.down),
            ..self.clone()
        }
    }

    /// Every (row, column), row by row.
    fn rungs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.down
            .iter()
            .flat_map(|&d| self.across.iter().map(move |&a| (d, a)))
    }

    fn at(&self, e: Option<Engine>, rung: (u32, u32)) -> Option<&'a Cell> {
        e.and_then(|e| self.cells(e).get(&rung).copied())
    }

    /// Whether scratchy has `metric` in any of its cells: energy only where the run kept it.
    fn measures(&self, metric: Metric) -> bool {
        self.rungs()
            .any(|r| timing(self.at(Some(Engine::Scratchy), r), metric).is_some())
    }

    /// scratchy against `rival` at one cell: the ratio, and how it reads.
    fn versus(&self, metric: Metric, rung: (u32, u32), rival: Engine) -> (Option<f64>, String) {
        let (cs, cr) = (
            self.at(Some(Engine::Scratchy), rung),
            self.at(Some(rival), rung),
        );
        let s = timing(cs, metric);
        match metric.faster(s, timing(cr, metric)) {
            Some(r) => (Some(r), format!("×{r:.2}{}", mark(metric, &[cs, cr]))),
            None if s.is_none() => (None, why(cs, "scratchy")),
            None => (None, why(cr, rival.label())),
        }
    }
}

/// What a users × prompt grid scores, at the users counts it scores it at ([`Load`]).
#[derive(Clone, Copy)]
struct GridMetric {
    metric: Metric,
    load: Load,
    /// Its name: the head of its row's tooltip in the overview, and in each square's.
    name: &'static str,
    /// What it measures, under its name in its row's tooltip; under load, after the users count.
    about: &'static str,
    /// A model section's title for its full map.
    title: &'static str,
    /// The one map's row label: on its own at 1 user, after the users count under load ("2u").
    letter: &'static str,
}

/// Prefill and decode at 1 user, then the end-to-end time under load: the overview and every
/// model section alike.
const GRID_METRICS: [GridMetric; 3] = [
    GridMetric {
        metric: Metric::Ttft,
        load: Load::Alone,
        name: "Prefill",
        about: "Time to first token with 1 user: how long the prompt takes before the answer starts.",
        title: "TTFT p50, 1 user",
        letter: "P",
    },
    GridMetric {
        metric: Metric::Tpot,
        load: Load::Alone,
        name: "Decode",
        about: "Time per output token with 1 user: how fast the answer streams once it has started.",
        title: "TPOT p50, 1 user",
        letter: "D",
    },
    GridMetric {
        metric: Metric::E2el,
        load: Load::Shared,
        name: "End-to-end Latency",
        about: "From sending a request to its last token. Once the GPU is busy, scheduling only moves \
                each request's wait between its first token and the rest, so their sum is what compares.",
        title: "End-to-end p50, 2 or more users",
        letter: "u",
    },
];

/// A model's own grid section: the overview's three, then its energy, joules an output token at 1
/// user, so how much each answer cost sits beside how fast it came.
const MODEL_GRID_METRICS: [GridMetric; 4] = [
    GRID_METRICS[0],
    GRID_METRICS[1],
    GRID_METRICS[2],
    GridMetric {
        metric: Metric::Energy,
        load: Load::Alone,
        name: "Energy",
        about: "Joules an output token with 1 user, from the CPU, GPU and ANE counters, not DRAM, \
                the Mac's idle floor of about 1.6 W in it; read once a second, so a cell of under \
                about 20 s is coarse.",
        title: "J/token, 1 user",
        letter: "J",
    },
];

/// The marks any of these cells carries, each once.
fn mark(metric: Metric, cells: &[Option<&Cell>]) -> String {
    let mut out = String::new();
    for ch in cells
        .iter()
        .flat_map(|c| marks(*c, metric).chars().collect::<Vec<_>>())
    {
        if !out.contains(ch) {
            out.push(ch);
        }
    }
    out
}

/// Why a cell has no ratio: not measured, measured a server that had stopped answering, or never
/// streamed.
fn why(c: Option<&Cell>, name: &str) -> String {
    match c {
        None => format!("no {name}"),
        Some(c) if c.dead => format!("{name}: {}", failed_note(Some(c))),
        Some(c) if c.ttft_too_soon => format!("{name}: {TTFT_TOO_SOON}"),
        Some(_) => format!("{name}: {NO_STREAM}"),
    }
}

/// Why a cell marked [`Cell::ttft_too_soon`] has no TTFT or TPOT.
const TTFT_TOO_SOON: &str = "first token timed sooner than its prompt can be read";

/// A cell's tooltip: the verdict as its heading, then the cell's facts — the
/// model, the machine, the workload, each engine's value. With no ratio, the
/// heading says why; the metric and scratchy's own value with no rival.
fn cell_tip(
    g: &ShapeGrid,
    metric: Metric,
    rung: (u32, u32),
    rival: Option<Engine>,
    stem: &str,
    chip: &str,
    name: &str,
) -> Tip {
    let (d, a) = rung;
    let (cs, cr) = (
        g.at(Some(Engine::Scratchy), rung),
        rival.map(|r| g.at(Some(r), rung)).unwrap_or(None),
    );
    // A value with its unit, or what cfmt says instead of one ("no stream").
    let value = |c: Option<&Cell>| match timing(c, metric) {
        Some(_) => format!("{} {}", cfmt(c, metric), metric.unit()),
        None => cfmt(c, metric),
    };
    let mut rows = vec![
        ("Model", stem.to_string()),
        ("Machine", chip.to_string()),
        ("Workload", format!("{a} tokens @ {}", users_at(d))),
        ("scratchy", value(cs)),
    ];
    let (head, tag) = match rival {
        Some(rival) => {
            rows.push((rival.label(), value(cr)));
            match g.versus(metric, rung, rival).0 {
                Some(r) => {
                    let v = verdict(name, r, "scratchy", rival.label());
                    (v.text, v.tag)
                }
                None => (g.versus(metric, rung, rival).1, None),
            }
        }
        // Nothing to compare against: the metric and scratchy's own value.
        None => (format!("{name} {value}", value = value(cs)), None),
    };
    Tip {
        head,
        tag,
        rows,
        accuracy: None,
    }
}

/// One model's grid for one metric, coloured by scratchy against its rival.
fn heat_map(
    g: &ShapeGrid,
    metric: Metric,
    title: &str,
    scale: &str,
    stem: &str,
    chip: &str,
    name: &str,
) -> Element {
    let data = g
        .rungs()
        .map(|(d, a)| {
            let tip = cell_tip(g, metric, (d, a), g.rival, stem, chip, name);
            HeatPoint {
                x: a.to_string(),
                y: d.to_string(),
                value: match g.rival {
                    Some(rival) => g.versus(metric, (d, a), rival).0.map(log2_ratio),
                    None => timing(g.at(Some(Engine::Scratchy), (d, a)), metric),
                },
                // A ratio grid has room for every square's factor.
                highlight: g.rival.is_some(),
                tip: Some(tip),
            }
        })
        .collect();
    let (heading, total_label) = match g.rival {
        Some(r) => (
            format!("{title}, scratchy vs {}", r.label()),
            format!("scratchy/{}", r.label()),
        ),
        None => (
            format!("{title} ({})", metric.unit()),
            format!("scratchy, {}", metric.unit()),
        ),
    };
    grid_heatmap(
        heading,
        g.axes(),
        data,
        total_label,
        g.rival.is_some(),
        title,
        g.rival.is_some().then_some(scale),
    )
}

/// The grid's numbers for one metric, dense: per row one row per engine
/// scratchy is compared with, each cell the ratio and its marks; just
/// scratchy's values with none.
fn heat_table(g: &ShapeGrid, metric: Metric, title: &str) -> Element {
    let axes = g.axes();
    let mut cols = vec![format!("{title}: {} ↓ / {} →", axes.down.0, axes.across.0)];
    cols.extend(axes.across.1);
    rsx! {
        Table { headers: cols,
            for &d in &g.down {
                if g.present.is_empty() {
                    TableRow {
                        TableCell { "{d}" }
                        for &a in &g.across { TableCell { {table_value(g.at(Some(Engine::Scratchy), (d, a)), metric)} } }
                    }
                }
                for &e in &g.present {
                    TableRow {
                        TableCell { "{d} · vs {e.label()}" }
                        for &a in &g.across {
                            {
                                // The ratio, then what its marks mean, side by side.
                                let notes: Vec<String> = [(Engine::Scratchy, "scratchy"), (e, e.label())]
                                    .into_iter()
                                    .filter_map(|(who, name)| {
                                        let n = marks_note(g.at(Some(who), (d, a)), metric);
                                        (!n.is_empty()).then(|| format!("{name}: {n}"))
                                    })
                                    .collect();
                                let text = g.versus(metric, (d, a), e).1;
                                rsx! { TableCell { if notes.is_empty() { "{text}" } else { "{text} ({notes.join(\"; \")})" } } }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// scratchy against one engine as a tiny ratio map, named under it: the
/// small multiples beside the full maps, one per other engine.
fn versus_mini(
    g: &ShapeGrid,
    metric: Metric,
    e: Engine,
    label: &str,
    stem: &str,
    chip: &str,
    name: &str,
) -> Element {
    let data = g
        .rungs()
        .map(|(d, a)| HeatPoint {
            x: a.to_string(),
            y: d.to_string(),
            value: g.versus(metric, (d, a), e).0.map(log2_ratio),
            highlight: false,
            tip: Some(cell_tip(g, metric, (d, a), Some(e), stem, chip, name)),
        })
        .collect();
    rsx! {
        div { style: "flex: 0 0 7rem; width: 7rem",
            Stack { gap: 1,
                {mini_heatmap(g.axes(), data, format!("scratchy/{}", e.label()), label)}
                div { style: "text-align: center; font-size: 0.75rem", "vs {e.label()}" }
            }
        }
    }
}

pub(super) fn grid_maps(m: &Model, mid: &str, run: &Run) -> Element {
    let grids: Vec<(u32, ShapeGrid)> = grid_answers(run)
        .into_iter()
        .filter_map(|a| Some((a, ShapeGrid::of(m, run, Slice::Answer(a))?)))
        .collect();
    if grids.is_empty() {
        return rsx! {};
    }
    let answers = grids
        .iter()
        .map(|(a, _)| a.to_string())
        .collect::<Vec<_>>()
        .join(", then ");
    let one = |a: u32, g: &ShapeGrid| -> Element {
        let note = match g.rival {
            None => {
                "scratchy's own values; this run has no other engine to compare against".to_string()
            }
            Some(rival) => format!(
                "Colour is how many times faster scratchy is than {}: blue is faster, red is slower, the middle \
                 step is within noise. Hover a cell for its ratio{}; the table view has every cell against every engine",
                rival.label(),
                if g.present.len() > 1 {
                    ". The small maps below compare with each other engine"
                } else {
                    ""
                },
            ),
        };
        let others: Vec<Engine> = g.present.iter().copied().skip(1).collect();
        // Each metric's map over the users counts it scores, where the grid ran any.
        let parts: Vec<(GridMetric, ShapeGrid)> = (MODEL_GRID_METRICS.iter())
            .map(|&gm| (gm, g.under(gm.load)))
            .filter(|(gm, s)| !s.down.is_empty() && s.measures(gm.metric))
            .collect();
        rsx! {
            Stack { gap: 3,
                strong { "{a}-token answers" }
                p { "{note}." }
                // One row, the scale beside its maps: wrapping would drop the scale onto a line of
                // its own under them. Scrolls sideways on a narrow screen, as the summary maps do.
                div { style: "display: flex; gap: 1.5rem; align-items: flex-start; overflow-x: auto",
                    for (gm, s) in &parts {
                        {heat_map(s, gm.metric, gm.title, &format!("scale-{mid}-{a}"), m.stem.as_str(), run.machine.chip.as_str(), gm.name)}
                    }
                    if g.rival.is_some() { {ratio_scale(ScaleFit::Fixed, &format!("scale-{mid}-{a}"))} }
                }
                if !others.is_empty() {
                    for (gm, s) in &parts {
                        Stack { gap: 1,
                            span { "{gm.title}, vs every engine" }
                            div { style: "display: flex; flex-wrap: wrap; gap: 1rem",
                                for e in &others {
                                    {versus_mini(s, gm.metric, *e, &format!("{}, scratchy vs {}, {a}-token answers", gm.title, e.label()), m.stem.as_str(), run.machine.chip.as_str(), gm.name)}
                                }
                            }
                        }
                    }
                }
                Fold { title: "Table view, {a}-token answers",
                    Stack { gap: 4,
                        for (gm, s) in &parts { {heat_table(s, gm.metric, gm.title)} }
                    }
                }
            }
        }
    };
    part(
        4,
        "Users × prompt size",
        rsx! {
            "Users at once down the side, fewest first; prompt size across the bottom, shortest first. One grid \
             per answer length: {answers} tokens."
            if let Some(max) = run.config.scaling.as_ref().and_then(|s| s.max_prompt) {
                " Prompts longer than {max} tokens were not run: this Mac's memory does not hold them."
            }
            if let Some(max) = run.config.scaling.as_ref().and_then(|s| s.max_prompt_users) {
                " Above 1 user, prompts longer than {max} tokens were not run either: their blank squares were \
                 left out for memory, not measured."
            }
            if let Some(u) = run.config.scratchy_memory_util {
                " scratchy ran at --gpu-memory-utilization {u} for this Mac's memory."
            }
        },
        rsx! {
            Stack { gap: 6,
                for (a, g) in &grids { {one(*a, g)} }
            }
        },
    )
}

/// A grid cell's place in the request plots: users at once, then answer tokens, then prompt
/// tokens, each fewest first.
type CellKey = (u32, u32, u32);

fn cell_key(c: &Cell, base: u32) -> Option<CellKey> {
    match c.at {
        At::Grid { input, output } => Some((c.users.unwrap_or(base), output, input)),
        At::Conc(_) | At::Input(_) | At::Output(_) => None,
    }
}

/// One model's requests in one run: its grid cells that kept every request, scratchy's and the
/// first rival's that did too.
struct Latency<'a> {
    m: &'a Model,
    base: u32,
    engines: Vec<Engine>,
    keys: Vec<CellKey>,
}

/// A latency chart's extent along each timing, [from, to] in ms: (TTFT, TPOT).
type Span = ([f64; 2], [f64; 2]);

impl<'a> Latency<'a> {
    /// None where scratchy kept no request (runs from before the run file kept them).
    fn of(m: &'a Model, run: &Run) -> Option<Self> {
        let base = base_of(run, m).2.unwrap_or(0);
        let mut keys: Vec<CellKey> = (Engine::Scratchy.cells(m).iter())
            .filter(|c| c.requests.is_some())
            .filter_map(|c| cell_key(c, base))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let rival =
            (Engine::RIVALS.into_iter()).find(|e| e.cells(m).iter().any(|c| c.requests.is_some()));
        (!keys.is_empty()).then(|| Latency {
            m,
            base,
            engines: std::iter::once(Engine::Scratchy).chain(rival).collect(),
            keys,
        })
    }

    fn cell(&self, e: Engine, k: CellKey) -> Option<&'a Cell> {
        (e.cells(self.m).iter()).find(|c| cell_key(c, self.base) == Some(k))
    }

    /// Each engine's requests at one cell that have both timings: (engine, TTFT, TPOT).
    fn requests(&self, k: CellKey) -> Vec<(Engine, f64, f64)> {
        (self.engines.iter())
            .filter_map(|&e| self.cell(e, k)?.requests.as_ref().map(|rs| (e, rs)))
            .flat_map(|(e, rs)| {
                (rs.of(RequestTiming::Ttft).zip(rs.of(RequestTiming::Tpot)))
                    .filter_map(move |((_, t), (_, p))| Some((e, t?, p?)))
            })
            .collect()
    }

    /// The extent of these cells' requests along each timing, padded a tenth either side.
    fn span(&self, keys: &[CellKey]) -> Option<Span> {
        let rs: Vec<(Engine, f64, f64)> = keys.iter().flat_map(|&k| self.requests(k)).collect();
        let range = |vs: &mut dyn Iterator<Item = f64>| {
            vs.fold(None, |r: Option<[f64; 2]>, v| {
                Some(r.map_or([v, v], |[lo, hi]| [lo.min(v), hi.max(v)]))
            })
        };
        let [t0, t1] = range(&mut rs.iter().map(|r| r.1))?;
        let [p0, p1] = range(&mut rs.iter().map(|r| r.2))?;
        let padded = |lo: f64, hi: f64| {
            let pad = (hi - lo).max(hi * 0.05) * 0.1;
            [(lo - pad).max(0.0), hi + pad]
        };
        Some((padded(t0, t1), padded(p0, p1)))
    }

    /// One cell's requests as a square bubble chart, TTFT up and TPOT across, both linear: on the
    /// cell's own ranges ([`Axes2::Own`]) or on `span`, its small multiple's ([`Axes2::Same`]).
    /// Requests an engine landed within one dot of each other are one bubble, its area their
    /// count, so a batch's identical TTFTs show as the crowd they are, not as one dot.
    fn chart(&self, k: CellKey, span: Span, axes: Axes2, side: Px, label: &str) -> Element {
        let Some(own) = self.span(&[k]) else {
            return rsx! {};
        };
        let (ttft, tpot) = match axes {
            Axes2::Own => own,
            Axes2::Same => span,
        };
        let unit_radius = 3.5;
        let data = bubbles(&self.requests(k), (ttft, tpot), side, unit_radius);
        let axis = |maps_to, title, scale_type, domain| Axis {
            maps_to,
            title,
            scale_type,
            ticks: None,
            include_zero: Some(false),
            visible: None,
            domain: Some(AxisDomain::Values(domain)),
        };
        let spec = Chart::Bubble {
            data,
            unit_radius,
            options: ChartOptions {
                color: Some(Colour::Scale {
                    scale: (self.engines.iter().zip(["s1", "s2"]))
                        .map(|(&e, class)| (e.label(), colour(class)))
                        .collect(),
                }),
                width: Some(side.to_string()),
                legend: Some(Enabled { enabled: false }),
                bubble: Some(Bubbles {
                    radius_maps_to: "radius",
                    radius_label: "Requests",
                    fill_opacity: 0.6,
                }),
                ..ChartOptions::new(
                    String::new(),
                    Axes {
                        bottom: axis("key", "TPOT (ms)", None, tpot),
                        left: axis("value", "TTFT (ms)", None, ttft),
                    },
                    side.to_string(),
                )
            },
        };
        // Its title inside its plot, top left, letting the pointer through to the dots under it.
        let (u, o, i) = k;
        rsx! {
            div { style: "position: relative; width: {side}",
                {chart(&spec, label, &format!("width: {side}"), None)}
                span { style: "position: absolute; top: 0; left: 0; padding: 4px 0 0 3.5rem; font-size: 0.75rem; pointer-events: none",
                    "{i} in, {o} out, {u} at once"
                }
            }
        }
    }
}

impl Latency<'_> {
    /// One cell's `t` as each engine's empirical CDF: the share of its requests (up) done within
    /// each time (across), a step at every request, each curve run on to the range's end. Between
    /// scratchy's curve and its rival's, the sparklines' fills: cyan where more of scratchy's
    /// requests are done by then, red where fewer; across the middle, a line from one median to
    /// the other, cyan or red as scratchy's is the sooner or later, its factor written over it.
    /// Time runs on a log axis [`ECDF_SPAN`] wide, centred on the engines' medians: a ratio, the
    /// factor's included, is one width on every chart. Bare: no axis titles or tick labels,
    /// `tag`'s lines in its corner; as wide as its column, [`ECDF_ASPECT`] wide for its height.
    fn ecdf(&self, k: CellKey, t: RequestTiming, tag: &[&str], label: &str) -> Element {
        let curves: Vec<(Engine, Vec<f64>)> = (self.engines.iter())
            .filter_map(|&e| {
                let rs = self.cell(e, k)?.requests.as_ref()?;
                let mut vs: Vec<f64> = (rs.answered(t, k.1).filter_map(|(_, v)| v))
                    .filter(|&v| v > 0.0)
                    .collect();
                vs.sort_by(f64::total_cmp);
                (!vs.is_empty()).then_some((e, vs))
            })
            .collect();
        ecdf_chart(&curves, &self.engines, tag, label)
    }

    /// Every cell at answer length `o` whose users count `keep` keeps as a small multiple, users at
    /// once down and prompt size across, each column `column` wide (a grid track), under `title`:
    /// `cell` draws each, and names its own users count where `users` says the rows don't. Nothing
    /// where no cell is kept.
    fn multiple(
        &self,
        o: u32,
        column: &str,
        title: &str,
        keep: impl Fn(u32) -> bool,
        cell: impl Fn(CellKey) -> Element,
    ) -> Element {
        let ks: Vec<CellKey> = (self.keys.iter().copied())
            .filter(|k| k.1 == o && keep(k.0))
            .collect();
        if ks.is_empty() {
            return rsx! {};
        }
        let mut rows: Vec<u32> = ks.iter().map(|k| k.0).collect();
        let mut prompts: Vec<u32> = ks.iter().map(|k| k.2).collect();
        rows.dedup();
        prompts.sort_unstable();
        prompts.dedup();
        // A fixed-size chart's column grows with the panel, the chart centred in it, so a few
        // charts fill the row rather than its left side; a flexible column is used as given.
        let column = if column.ends_with("px") {
            format!("minmax({column}, 1fr)")
        } else {
            column.to_string()
        };
        let columns = format!(
            "display: grid; grid-template-columns: {}repeat({}, {column}); gap: 0.5rem; align-items: center; justify-items: center",
            "max-content ",
            prompts.len()
        );
        // Each column named with its unit, "128 input tokens", and each row, "1 user", beside it.
        rsx! {
            Stack { gap: 3,
                strong { "{title}" }
                div { style: "{columns}",
                    div {}
                    for i in &prompts { div { style: "text-align: center", "{i} input tokens" } }
                    for &u in &rows {
                        div { "{users_at(u)}" }
                        for &i in &prompts {
                            div { style: "min-width: 0",
                                if ks.contains(&(u, o, i)) {
                                    {cell((u, o, i))}
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The share of each engine's requests done within each time: one curve an engine, its times
/// sorted, on a log axis [`ECDF_SPAN`] wide centred on their medians. With two curves, the gap
/// between them filled the colour of whichever side is ahead, and the factor between their
/// medians labelled. `engines` sets the colours, in the order the page keys them. Nothing when no
/// curve has a time.
pub(super) fn ecdf_chart(
    curves: &[(Engine, Vec<f64>)],
    engines: &[Engine],
    tag: &[&str],
    label: &str,
) -> Element {
    // Centred on the engines' medians (their geometric mean), so the factor between them sits
    // in the middle; a request past either edge is drawn at it.
    let medians: Vec<f64> = curves
        .iter()
        .filter_map(|(_, vs)| quantile(vs, 50.0))
        .collect();
    if medians.is_empty() {
        return rsx! {};
    }
    let centre = (medians.iter().map(|m| m.ln()).sum::<f64>() / medians.len() as f64).exp();
    let half = ECDF_SPAN.sqrt();
    let (start, end) = (centre / half, centre * half);
    // Plotted as log10(ms) on a linear axis: Carbon rounds a log axis out to whole decades,
    // which would undo the common span.
    // Four decimals, far finer than a chart can draw: the JSON carries no float tails.
    let r4 = |v: f64| (v * 1e4).round() / 1e4;
    let point = |group, key: f64, value: f64| SparkPoint {
        group,
        key: r4(key.clamp(start, end).log10()),
        value: Some(r4(value)),
        upper: None,
        lower: None,
        factor: None,
    };
    let mut data: Vec<SparkPoint> = (curves.iter())
        .flat_map(|(e, vs)| {
            let n = vs.len() as f64;
            std::iter::once(point(e.label(), vs[0], 0.0))
                .chain(
                    (vs.iter().enumerate())
                        .map(move |(i, &v)| point(e.label(), v, (i + 1) as f64 / n)),
                )
                .chain(std::iter::once(point(e.label(), end, 1.0)))
        })
        .collect();
    let mut lines: Vec<&'static str> = curves.iter().map(|(e, _)| e.label()).collect();
    let mut dashed: Vec<&'static str> = Vec::new();
    if let [(_, mine), (_, theirs)] = curves {
        // Each curve's share done by `x`, at every step either takes: the fills' bounds.
        let share = |vs: &[f64], x: f64| vs.partition_point(|&v| v <= x) as f64 / vs.len() as f64;
        let mut xs: Vec<f64> = mine.iter().chain(theirs).copied().chain([end]).collect();
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        for x in xs {
            let (a, b) = (share(mine, x), share(theirs, x));
            // Each fill spans the curves where its side is ahead, and nothing elsewhere.
            for (group, shown) in [(ECDF_AHEAD, a > b), (ECDF_BEHIND, a < b)] {
                let (low, high) = if shown { (a.min(b), a.max(b)) } else { (a, a) };
                data.push(SparkPoint {
                    upper: Some(r4(high)),
                    lower: Some(r4(low)),
                    ..point(group, x, high)
                });
            }
        }
        // Both are times, lower better: how many times sooner scratchy's median is.
        if let (Some(m), Some(r)) = (quantile(mine, 50.0), quantile(theirs, 50.0)) {
            let factor = r / m;
            let group = if factor >= 1.0 {
                ECDF_SOONER
            } else {
                ECDF_LATER
            };
            // The factor sits a little over the line, at its middle on the log axis.
            let over = 0.5 + 0.12;
            data.extend([
                point(group, m, 0.5),
                SparkPoint {
                    upper: Some(over),
                    lower: Some(over),
                    factor: Some(factor),
                    ..point(group, (m * r).sqrt(), 0.5)
                },
                point(group, r, 0.5),
            ]);
            lines.push(group);
            dashed.push(group);
        }
    }
    let axis = |maps_to, title, scale_type, domain| Axis {
        maps_to,
        // Kept on the hidden axes: Carbon's tooltip names each value by it.
        title,
        scale_type,
        ticks: None,
        include_zero: Some(false),
        visible: Some(false),
        domain: Some(AxisDomain::Values(domain)),
    };
    let fills = curves.len() == 2;
    let spec = Chart::Combo {
        data,
        dashed,
        options: ChartOptions {
            color: Some(Colour::Scale {
                scale: (engines.iter().zip(["s1", "s2"]))
                    .map(|(&e, class)| (e.label(), colour(class)))
                    .chain([
                        // The heat maps' cyan and red: 50 to fill, 70 for the median line.
                        (ECDF_AHEAD, Ramp::Cyan.at::<50>()),
                        (ECDF_BEHIND, Ramp::Red.at::<50>()),
                        (ECDF_SOONER, Ramp::Cyan.at::<70>()),
                        (ECDF_LATER, Ramp::Red.at::<70>()),
                    ])
                    .collect(),
            }),
            width: Some("100%".to_string()),
            legend: Some(Enabled { enabled: false }),
            // Carbon draws an area's bounds only when the layer holds one series.
            combo: Some(
                (fills
                    .then_some([ECDF_AHEAD, ECDF_BEHIND])
                    .into_iter()
                    .flatten())
                .map(|fill| ComboLayer {
                    kind: "area",
                    corresponding_datasets: vec![fill],
                })
                .chain([ComboLayer {
                    kind: "line",
                    corresponding_datasets: lines,
                }])
                .collect(),
            ),
            bounds: Some(Bounds {
                upper_bound_maps_to: "upper",
                lower_bound_maps_to: "lower",
            }),
            line: Some(LineOptions {
                curve: "curveStepAfter",
                points: Enabled { enabled: false },
            }),
            // A step per request, each curve its own: no one step lists every series.
            hover: Some(Hover::NONE),
            // Its box decides, as the mini heat maps' does: as wide as its column, as tall as
            // ECDF_ASPECT makes it.
            ..ChartOptions::new(
                String::new(),
                Axes {
                    bottom: axis("key", "log10 ms", None, [start.log10(), end.log10()]),
                    left: axis("value", "share of requests", None, [0.0, 1.0]),
                },
                "100%".to_string(),
            )
        },
    };
    rsx! {
        div { style: "position: relative; width: 100%",
            {chart(&spec, label, &format!("width: 100%; aspect-ratio: {ECDF_ASPECT}"), None)}
            div { style: "position: absolute; top: 0; left: 0; padding: 2px 4px; font-size: 0.625rem; font-weight: 600; pointer-events: none",
                for line in tag { div { "{line}" } }
            }
        }
    }
}

/// A users count with its unit: "1 user", "4 users".
pub(super) fn users_at(u: u32) -> String {
    if u == 1 {
        "1 user".to_string()
    } else {
        format!("{u} users")
    }
}

/// Every latency ECDF's width for its height, whatever its column's width: wide enough that a
/// ratio across reads, tall enough that a quantile reads off the share axis, not a sparkline's.
const ECDF_ASPECT: &str = "9 / 5";

/// The latency tab's prompt columns: at least wide enough that at [`ECDF_ASPECT`] each of a
/// cell's 50 requests is some 3px up its share axis; the tab's tile widens to hold them.
pub(super) const ECDF_COLUMN: &str = "minmax(16rem, 1fr)";

/// The ratio every latency ECDF spans edge to edge, so a ratio is one width on all of them
/// ([`Latency::ecdf`]): ×1.8 a little over half. Over the runs published by 2026-10-30, it holds
/// the middle 90% (p5 to p95) of 90% of the charts' requests and every gap between medians (the
/// widest ×2.7); the tails of the rest are drawn at the edges.
const ECDF_SPAN: f64 = 3.0;

/// An ECDF's fills ([`Latency::ecdf`]): where more of scratchy's requests are done than its
/// rival's, and where fewer.
const ECDF_AHEAD: &str = "scratchy ahead";
const ECDF_BEHIND: &str = "scratchy behind";
/// An ECDF's median line: scratchy's median the sooner, or the later.
const ECDF_SOONER: &str = "median, scratchy sooner";
const ECDF_LATER: &str = "median, scratchy later";

/// A small multiple's panel: square, so neither timing's spread looks wider by the chart's shape.
const PANEL_SIDE: Px = Px(214);

/// A length in CSS pixels; written as one ("80px").
#[derive(Clone, Copy)]
struct Px(u32);

impl std::fmt::Display for Px {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}px", self.0)
    }
}

/// An engine's requests as bubbles on a `side`-square plot of `span`: the requests within one
/// `unit_radius` dot's width of each other, along both timings, are one bubble at their mean,
/// its radius the square root of their count.
fn bubbles(
    requests: &[(Engine, f64, f64)],
    ([t0, t1], [p0, p1]): Span,
    side: Px,
    unit_radius: f64,
) -> Vec<BubblePoint<'static>> {
    let dots = f64::from(side.0) / (2.0 * unit_radius);
    let at = |v: f64, lo: f64, hi: f64| ((v - lo) / (hi - lo) * dots).floor() as i64;
    let mut crowds: Vec<Crowd> = Vec::new();
    for &(engine, t, p) in requests {
        let dot = (at(t, t0, t1), at(p, p0, p1));
        match crowds
            .iter_mut()
            .find(|c| c.engine == engine && c.dot == dot)
        {
            Some(c) => {
                c.requests += 1;
                c.ttft += t;
                c.tpot += p;
            }
            None => crowds.push(Crowd {
                engine,
                dot,
                requests: 1,
                ttft: t,
                tpot: p,
            }),
        }
    }
    (crowds.into_iter())
        .map(|c| {
            let n = f64::from(c.requests);
            BubblePoint {
                group: c.engine.label(),
                key: c.tpot / n,
                value: c.ttft / n,
                radius: n.sqrt(),
            }
        })
        .collect()
}

/// The requests one engine landed on one dot of a plot: how many, and their timings' sums.
struct Crowd {
    engine: Engine,
    /// The dot, in dot widths up (TTFT) and across (TPOT).
    dot: (i64, i64),
    requests: u32,
    ttft: f64,
    tpot: f64,
}

/// The legend a model's latency charts share, in the engines' colours.
fn latency_legend(engines: &[Engine]) -> Element {
    rsx! {
        div { style: "display: flex; gap: 1.5rem; align-items: center",
            for (&e, class) in engines.iter().zip(["s1", "s2"]) { {engine_key(e, class)} }
        }
    }
}

/// An engine's name after a dot of its series colour `class`: one entry of a legend, or a key in
/// running text.
pub(super) fn engine_key(e: Engine, class: &str) -> Element {
    rsx! {
        span { style: "display: inline-flex; gap: 0.4rem; align-items: center",
            span { style: "width: 10px; height: 10px; border-radius: 50%; background: {colour(class)}" }
            "{e.label()}"
        }
    }
}

/// Which ranges a small multiple's panels plot on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Axes2 {
    /// Each panel its own, TTFT and TPOT: the shape of each cell's spread, which a shared range
    /// flattens (TTFT spans a hundredfold across a grid, TPOT's two clouds sit 1 ms apart).
    Own,
    /// One range for every panel: where the cells sit against each other.
    Same,
}

impl Axes2 {
    const ALL: [Axes2; 2] = [Axes2::Own, Axes2::Same];

    fn title(self) -> &'static str {
        match self {
            Axes2::Own => "Each its own axes",
            Axes2::Same => "Same axes",
        }
    }
}

/// Every request of every grid cell, time to first token against time per output token, a dot
/// each, scratchy against its rival: per answer length a small multiple, users at once down,
/// prompt size across, each panel on its own axes or every one on the same (a switch).
pub(super) fn request_plots(m: &Model, mid: &str, run: &Run) -> Element {
    let Some(l) = Latency::of(m, run) else {
        return rsx! {};
    };
    // The same axes span the bubble charts only: the 1-user cells ([`Load`]).
    let alone: Vec<CellKey> = (l.keys.iter().copied())
        .filter(|&(u, _, _)| Load::of(u) == Load::Alone)
        .collect();
    let Some(span) = l.span(&alone).or_else(|| l.span(&l.keys)) else {
        return rsx! {};
    };
    let mut answers: Vec<u32> = l.keys.iter().map(|k| k.1).collect();
    answers.dedup();
    answers.sort_unstable();
    answers.dedup();
    // A 1-user cell's bubble chart, on its own axes or on every cell's across every answer length;
    // a cell under load its end-to-end time's distribution ([`Load`]).
    let multiple = |o: u32, axes: Axes2, load: Load| {
        let title = match load {
            Load::Alone => format!("{o}-token answers, 1 user"),
            Load::Shared => format!("{o}-token answers, more users"),
        };
        l.multiple(
            o,
            &PANEL_SIDE.to_string(),
            &title,
            |u| Load::of(u) == load,
            |(u, o, i)| match Load::of(u) {
                Load::Alone => {
                    let about = format!(
                        "TTFT against TPOT, every request, {i} in {o} out {u} at once, {mid}"
                    );
                    l.chart((u, o, i), span, axes, PANEL_SIDE, &about)
                }
                Load::Shared => {
                    let about = format!(
                        "{} of every request, {i} in {o} out {u} at once, {mid}",
                        RequestTiming::E2el.title()
                    );
                    l.ecdf((u, o, i), RequestTiming::E2el, &["E2EL"], &about)
                }
            },
        )
    };
    let table = |t: RequestTiming| -> Element {
        rsx! {
            Table { headers: headers([t.title(), "engine", "requests", "min", "p25", "median", "p75", "max"]),
                for &(u, o, i) in &l.keys {
                    for &e in &l.engines {
                        if let Some(rs) = l.cell(e, (u, o, i)).and_then(|c| c.requests.as_ref()) {
                            {
                                let mut vs: Vec<f64> = rs.answered(t, o).filter_map(|(_, v)| v).collect();
                                vs.sort_by(f64::total_cmp);
                                let q = |p: f64| fmt(quantile(&vs, p), 1);
                                rsx! {
                                    TableRow {
                                        TableCell { "{i}→{o} ×{u}" }
                                        TableCell { "{e.label()}" }
                                        TableCell { "{vs.len()}" }
                                        TableCell { {q(0.0)} }
                                        TableCell { {q(25.0)} }
                                        TableCell { {q(50.0)} }
                                        TableCell { {q(75.0)} }
                                        TableCell { {q(100.0)} }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    part(
        4,
        "Latency distributions",
        rsx! {
            "With 1 user, every request a dot: time to first token up, time per output token across, \
             both linear, each panel on its own ranges (its ticks say them) or every panel on the same: \
             the switch below. Requests that failed, or whose answer arrived in one piece, have neither \
             timing to plot. With more users, the share of requests (up) done within each end-to-end \
             time (across): once the GPU is busy, scheduling only moves each request's wait between \
             its first token and the rest, so their sum is what compares. Its time axis is a log one \
             ×3 wide on every chart, centred on the two medians, so a factor is one width everywhere."
        },
        rsx! {
            Stack { gap: 6,
                {latency_legend(&l.engines)}
                // Own axes first and shown; the same axes a switch away (Carbon draws a chart
                // in a hidden panel when its panel is shown).
                ContentSwitcher { selected: format!("{mid}-axes-{}", slug(Axes2::Own.title())),
                    for axes in Axes2::ALL {
                        ContentSwitcherItem { target: format!("{mid}-axes-{}", slug(axes.title())), selected: axes == Axes2::Own, "{axes.title()}" }
                    }
                }
                // The switch sets the bubble charts' ranges only, the 1-user rows; the curves under
                // load are drawn once, below it, the same either way.
                div {
                    for axes in Axes2::ALL {
                        ContentPanel { id: format!("{mid}-axes-{}", slug(axes.title())), shown: axes == Axes2::Own,
                            Stack { gap: 6,
                                for &o in &answers { {multiple(o, axes, Load::Alone)} }
                            }
                        }
                    }
                }
                for &o in &answers { {multiple(o, Axes2::Own, Load::Shared)} }
                Fold { title: "Table view, every request",
                    Stack { gap: 4,
                        for t in RequestTiming::ALL { {table(t)} }
                    }
                }
            }
        },
    )
}

/// numpy.percentile(method='linear') of sorted values, as the bench figures its own.
fn quantile(sorted: &[f64], p: f64) -> Option<f64> {
    let last = sorted.len().checked_sub(1)?;
    let k = last as f64 * p / 100.0;
    let (f, c) = (k.floor() as usize, (k.ceil() as usize).min(last));
    Some(sorted[f] + (sorted[c] - sorted[f]) * (k - k.floor()))
}

/// The numbers a model's timeline follows across its runs on a machine: its one-user throughput
/// and time to first token at the base cell, each run's own.
const TIMELINE_METRICS: [(Metric, &str); 2] = [
    (Metric::Throughput, "tok/s, 1 user"),
    (Metric::Ttft, "TTFT ms, 1 user"),
];

/// A timeline's steps at one metric: a step a run, scratchy's value and the rival's where that
/// run measured each itself.
fn timeline_steps(kept: &[&Entry], rival: Option<Engine>, metric: Metric) -> Vec<Step> {
    (kept.iter().enumerate())
        // A power of two a run: the sparkline's x axis is a log one, so runs at 1, 2, 3, ...
        // would crowd the newest to the right edge. The spyre timeline spaces its sweeps so too.
        .map(|(i, e)| Step {
            x: 2f64.powi(i as i32),
            scratchy: timing(own_cell(e, Engine::Scratchy), metric),
            rival: rival.and_then(|r| timing(own_cell(e, r), metric)),
            highlight: false,
        })
        .collect()
}

/// A timeline's two labelled ×-factors. Where scratchy started: the first run that measured
/// both, since a quick run's borrowed rival is no point of its own and the carry runs only
/// forward. Where it stands: the newest run scratchy measured, against the rival carried to it.
fn timeline_highlights(steps: &mut [Step]) {
    let measured = |s: &Step| s.scratchy.is_some();
    let both = |s: &Step| s.scratchy.is_some() && s.rival.is_some();
    if let Some(first) = steps.iter().position(both) {
        steps[first].highlight = true;
    }
    if let Some(last) = steps.iter().rposition(measured) {
        steps[last].highlight = true;
    }
}

/// An engine's one-user cell in a run, where that run measured it itself (not borrowed).
fn own_cell<'a>(e: &Entry<'a>, engine: Engine) -> Option<&'a Cell> {
    (engine == Engine::Scratchy || !e.m.borrowed.contains_key(engine.key()))
        .then(|| by_users(e.m, e.run, engine).get(&1).copied())
        .flatten()
}

/// A model's timelines over its runs on a machine, oldest first, one a metric
/// ([`TIMELINE_METRICS`]): scratchy's line and the first rival any run measured, each a run's own
/// measurement. A rival a run borrowed ([`Model::borrowed`]) is no measurement of that run's, so
/// its line continues dotted there, carried from the last run that measured it. Runs whose
/// one-user cell is at another shape (another answer length) measured something else, so a
/// timeline keeps the newest run's shape. The fill carries its ×-factor at the first and the last
/// run, as the spyre page's do: where scratchy started, and where it stands. Empty with fewer than
/// two runs: one point is not a line.
fn model_timelines(entries: &[Entry]) -> Vec<(&'static str, Element)> {
    let Some(newest) = entries.last() else {
        return Vec::new();
    };
    let shape = users_shape(newest.m, newest.run);
    let kept: Vec<&Entry> = (entries.iter())
        .filter(|e| users_shape(e.m, e.run) == shape)
        .collect();
    if kept.len() < 2 {
        return Vec::new();
    }
    let rival = Engine::RIVALS
        .into_iter()
        .find(|&r| kept.iter().any(|e| own_cell(e, r).is_some()));
    let names: Vec<String> = (kept.iter())
        .map(|e| e.run.generated_utc.month_day().to_string())
        .collect();
    let rival_side = rival.unwrap_or(Engine::Scratchy).side();
    let against = rival.map_or("alone".to_string(), |r| format!("against {}", r.label()));
    TIMELINE_METRICS
        .iter()
        .map(|&(metric, value)| {
            let mut steps = timeline_steps(&kept, rival, metric);
            timeline_highlights(&mut steps);
            let chart = sparkline(
                &steps,
                SparkAxes {
                    better: metric.better(),
                    along: "run",
                    value,
                    carry: true,
                },
                Engine::Scratchy.side(),
                rival_side,
                Some(names.clone()),
                "5rem",
                &format!("{value} over its runs, scratchy {against}"),
            );
            (value, chart)
        })
        .collect()
}

/// One dataset's timeline over a model's runs on a machine, oldest first: the runs that ran it at
/// 1 user, scratchy's time to its first token and the first rival any of them measured, each a
/// run's own (a borrowed cell is no point of its own, and its line goes dotted there, as the
/// grid's does). Labelled at the first run with both and the newest, as [`model_timelines`] is.
/// None with fewer than two such runs.
pub(super) fn task_timeline(entries: &[Entry], dataset: &str) -> Option<Element> {
    let own = |e: &Entry, engine: Engine| -> Option<f64> {
        (engine.tasks(e.m).iter())
            .find(|c| {
                c.workload == dataset && c.conc == 1 && c.measured() && c.borrowed_from.is_none()
            })
            .and_then(|c| c.median_ttft_ms)
    };
    // A MuSiQue line since its tasks were last drawn differently: a change of questions is no
    // regression. Every other workload's tasks are as they were, so its line runs on.
    let newest = entries.last().map(|e| task_sample(&e.run.config));
    let kept: Vec<&Entry> = entries
        .iter()
        .filter(|e| own(e, Engine::Scratchy).is_some())
        .filter(|e| !datasets::sampled(dataset) || Some(task_sample(&e.run.config)) == newest)
        .collect();
    if kept.len() < 2 {
        return None;
    }
    let rival = Engine::RIVALS
        .into_iter()
        .find(|&r| kept.iter().any(|e| own(e, r).is_some()));
    let mut steps: Vec<Step> = (kept.iter().enumerate())
        .map(|(i, e)| Step {
            x: 2f64.powi(i as i32),
            scratchy: own(e, Engine::Scratchy),
            rival: rival.and_then(|r| own(e, r)),
            highlight: false,
        })
        .collect();
    timeline_highlights(&mut steps);
    let names: Vec<String> = kept
        .iter()
        .map(|e| e.run.generated_utc.month_day().to_string())
        .collect();
    let against = rival.map_or("alone".to_string(), |r| format!("against {}", r.label()));
    let stem = &kept[0].m.stem;
    Some(sparkline(
        &steps,
        SparkAxes {
            better: Metric::Ttft.better(),
            along: "run",
            value: "TTFT ms, 1 user",
            carry: true,
        },
        Engine::Scratchy.side(),
        rival.unwrap_or(Engine::Scratchy).side(),
        Some(names),
        "5rem",
        &format!("{stem}: TTFT at 1 user over its runs, scratchy {against}"),
    ))
}

/// One machine's random-token timelines, titled by model and measure: none until some model of
/// the current lineup has two runs of one shape there. The dataset timelines are each dataset's
/// own section's ([`datasets`]).
pub(super) fn over_time_charts(
    machines: &BTreeMap<&str, MachineRuns>,
    chip: &str,
) -> Vec<(String, Element)> {
    let classes = lineup(machines).map_or(&[][..], |l| l.classes);
    let current = |stem: &str| classes.iter().any(|c| c.small == stem || c.large == stem);
    let mut charts = Vec::new();
    let Some(mr) = machines.get(chip) else {
        return charts;
    };
    for (stem, entries) in mr.models.iter().filter(|(s, _)| current(s)) {
        for (value, chart) in model_timelines(entries) {
            charts.push((format!("{stem} · {value}"), chart));
        }
    }
    charts
}

/// How many of a summary map's squares have their factor written in them, per machine and
/// model — one model on one Mac, the map's own block: its slowest and fastest always in, the
/// interesting colour steps between as far as the count goes. A whole-map budget left most
/// blocks unlabelled, their fastest squares reading as if they had lost their ink.
pub(super) const BLOCK_LABELS: usize = 4;

/// One overview heat map's ratios, at its run's [`glance_answer`]: the rival, and each square's
/// (users, prompt, how many times faster scratchy is, and scratchy's guesses kept).
struct GlanceGrid {
    rival: Engine,
    cells: Vec<(u32, u32, Option<f64>, Option<data::Drafts>)>,
    /// Each ratioless square's reason, where its cell gives one ([`why`]).
    why: Vec<(u32, u32, String)>,
}

impl GlanceGrid {
    /// A model's grid at a metric on a machine's latest run, on the overview's users counts by
    /// its prompts ([`Lineup`]), or why none.
    fn of(
        mr: &MachineRuns,
        stem: &str,
        metric: Metric,
        users: &[u32],
        prompts: &[u32],
    ) -> Result<Self, &'static str> {
        let Entry { run, m } = mr.latest(stem).ok_or("not run")?;
        let g = ShapeGrid::of(m, run, Slice::Answer(glance_answer(run))).ok_or("no grid")?;
        let rival = g
            .rival
            .ok_or("scratchy alone so far: no engine to compare")?;
        let (mut cells, mut why) = (Vec::new(), Vec::new());
        for (u, i) in (users.iter()).flat_map(|&u| prompts.iter().map(move |&i| (u, i))) {
            let (r, said) = g.versus(metric, (u, i), rival);
            if r.is_none() && said.contains(TTFT_TOO_SOON) {
                why.push((u, i, said));
            }
            let drafts = g
                .at(Some(Engine::Scratchy), (u, i))
                .and_then(|c| c.spec_decode);
            cells.push((u, i, r, drafts));
        }
        Ok(GlanceGrid { rival, cells, why })
    }
}

/// The overview's two sets of Macs, by memory ([`Lineup`]): each runs its own models and its own
/// users × prompt grid, so each gets heat maps of its own.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Set {
    Small,
    Large,
}

impl Set {
    const ALL: [Set; 2] = [Set::Small, Set::Large];

    fn of(memory_gb: u32, large_from_gb: u32) -> Set {
        if memory_gb >= large_from_gb {
            Set::Large
        } else {
            Set::Small
        }
    }
}

/// Which of a heat map's users counts it scores. One user leaves the GPU room, so prefill and
/// decode speed are each a fact of their own; with more, scheduling only moves each request's
/// wait between its TTFT and its TPOT, so only their sum, the end-to-end time, is a score.
#[derive(Clone, Copy, PartialEq)]
enum Load {
    Alone,
    Shared,
}

impl Load {
    fn of(users: u32) -> Load {
        if users == 1 {
            Load::Alone
        } else {
            Load::Shared
        }
    }

    fn users(self, all: &[u32]) -> Vec<u32> {
        (all.iter().copied())
            .filter(|&u| Load::of(u) == self)
            .collect()
    }
}

/// A set's heat map shape: users at once down the side, prompt tokens across.
#[derive(Default)]
struct Shape {
    users: Vec<u32>,
    prompts: Vec<u32>,
}

impl Shape {
    /// A run's users × prompt grid (`grid_conc`, `grid_input`), None for a run without one (a
    /// `--no-scaling` run, or one from before the grid had its own users counts).
    fn of(run: &Run) -> Option<Shape> {
        let sc = run.config.scaling.as_ref()?;
        Some(Shape {
            users: sc.grid_conc.clone()?,
            prompts: sc.grid_input.clone()?,
        })
    }
}

/// The overview's shape: a column per class of the lineup (`config.classes`), each Mac on the
/// class's small model (every Mac, where the lineup's runs took the small set everywhere:
/// `small_everywhere`) or, in a lineup from before that, its large one from `large_from_gb`, and
/// each [`Set`] its own map shape. A square its run did not measure (a run of an older shape, or a prompt the Mac's memory
/// did not hold) is blank.
pub(super) struct Lineup<'a> {
    pub(super) classes: &'a [data::Class],
    large_from_gb: u32,
    /// Every Mac runs the small set ([`data::Config::default_set`]), so a column is one model on
    /// every chip; false for a lineup from before it, which ran the large set from 64 GB.
    small_everywhere: bool,
    shapes: BTreeMap<Set, Shape>,
}

impl Lineup<'_> {
    pub(super) fn model(&self, class: &str, memory_gb: u32) -> Option<&str> {
        (self.classes.iter())
            .find(|c| c.class == class)
            .map(|c| c.model(memory_gb, self.large_from_gb, self.small_everywhere))
    }

    fn set(&self, memory_gb: u32) -> Set {
        Set::of(memory_gb, self.large_from_gb)
    }
}

/// The overview's [`Lineup`]: the classes and cut-off of the newest run that records a lineup, and
/// per set the grid of the set's newest run that records a lineup too, else of its newest run with
/// a grid at all, so a `--no-scaling` run does not empty the set's maps. None before any run
/// records a lineup.
pub(super) fn lineup<'a>(machines: &BTreeMap<&str, MachineRuns<'a>>) -> Option<Lineup<'a>> {
    let mut runs: Vec<&Run> = (machines.values())
        .flat_map(|mr| mr.runs.iter().copied())
        .collect();
    runs.sort_by(|a, b| b.generated_utc.cmp(&a.generated_utc));
    let newest = data::newest_with_lineup(runs.iter().copied())?;
    // Runs from before `large_from_gb` split the sets at 64 GB.
    let large_from_gb = newest.config.large_from_gb.unwrap_or(64);
    let shapes = (Set::ALL.into_iter())
        .map(|set| {
            let mine = || {
                (runs.iter()).filter(move |r| Set::of(r.machine.memory_gb, large_from_gb) == set)
            };
            let shape = (mine().filter(|r| r.config.classes.is_some()))
                .find_map(|r| Shape::of(r))
                .or_else(|| mine().find_map(|r| Shape::of(r)))
                .unwrap_or_default();
            (set, shape)
        })
        .collect();
    Some(Lineup {
        classes: newest.config.classes.as_deref()?,
        large_from_gb,
        // From the newest run that took a default set: a run that named its models (`--models large`,
        // `full`, or by name) says nothing about it, so it must not flip every Mac's column.
        small_everywhere: (runs.iter())
            .find(|r| r.config.classes.is_some() && !r.config.models_given)
            .and_then(|r| r.config.default_set.as_deref())
            == Some("small"),
        shapes,
    })
}

/// The random-token grid's summary map, its intro over it: the Random tokens section's Summary
/// tab, its ratio scale's id from the section's `id`.
pub(super) fn grid_glance(id: &str, machines: &BTreeMap<&str, MachineRuns>) -> Element {
    // A column per architecture class ([`Lineup`]); each machine's row shows the class's model:
    // the small one on every Mac where the lineup's newest default run took the small set
    // everywhere, else the small set below the lineup's `large_from_gb` and the large one from it,
    // run or not yet. A model an older round ran stays in its machine's own section, not here.
    let Some(lineup) = lineup(machines) else {
        return rsx! {};
    };
    let memory = |chip: &str| {
        machines[chip].runs[machines[chip].runs.len() - 1]
            .machine
            .memory_gb
    };
    let model_of = |chip: &str, class: &str| lineup.model(class, memory(chip));
    let classes: Vec<&str> = lineup.classes.iter().map(|c| c.class.as_str()).collect();
    // Each machine's own row: (machine, model) for its set only, so another set's model it ran in
    // an earlier round sets neither the intro's answer lengths nor the highlights.
    let shown: Vec<(&str, &str)> = (machines.keys())
        .flat_map(|&chip| {
            (classes.iter()).filter_map(move |&class| Some((chip, model_of(chip, class)?)))
        })
        .collect();
    if shown.is_empty() {
        return rsx! {};
    }
    // The scaling and startup panels are a column per model: every model any row shows.
    let mut stems: Vec<&str> = Vec::new();
    for &(_, stem) in &shown {
        if !stems.contains(&stem) {
            stems.push(stem);
        }
    }
    let shape = |chip: &str| &lineup.shapes[&lineup.set(memory(chip))];
    // The answer lengths the maps are at: one, unless machines are on runs of different shapes.
    let answers: BTreeSet<u32> = (shown.iter())
        .filter_map(|&(chip, stem)| machines[chip].latest(stem))
        .map(|Entry { run, .. }| glance_answer(run))
        .collect();
    let answers = (answers.iter())
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join("- and ");
    let rivals = Engine::RIVALS.map(Engine::label).join(", ");
    // Every grid's ratios first, keyed by machine, model and metric, or why
    // the grid has none: the highlights are picked from all of them.
    let mut grids: BTreeMap<(&str, &str, &str), Result<GlanceGrid, &str>> = BTreeMap::new();
    for &(chip, stem) in &shown {
        for gm in GRID_METRICS {
            grids.insert(
                (chip, stem, gm.name),
                GlanceGrid::of(
                    &machines[chip],
                    stem,
                    gm.metric,
                    &gm.load.users(&shape(chip).users),
                    &shape(chip).prompts,
                ),
            );
        }
    }
    let chips: Vec<&str> = in_order(machines);
    // Every machine a row, the small set's first.
    let rows: Vec<&str> = (Set::ALL.into_iter())
        .flat_map(|set| {
            let lineup = &lineup;
            (chips.iter().copied()).filter(move |&chip| lineup.set(memory(chip)) == set)
        })
        .collect();
    // The one map ([`datasets::SummaryMap`]): every machine, model, measure and users count in a
    // single grid, a square a cell, on the one ratio scale, under one header. Under each model
    // (its class) a column per prompt size, shortest first; where the sets of Macs ran different
    // sizes there, its header names each set's, small set first. Under each machine its rows:
    // prefill and decode with 1 user, then end-to-end time with each users count
    // ([`GRID_METRICS`]).
    let most = (lineup.shapes.values())
        .map(|s| s.prompts.len())
        .max()
        .unwrap_or(0);
    let mut squares: BTreeMap<MapAt, MapSquare> = BTreeMap::new();
    // Each square's heat map: its machine, model and measure.
    let mut heat_map: BTreeMap<MapAt, (&str, &str, &str)> = BTreeMap::new();
    let mut map_machines: Vec<(&str, Vec<MapRow>)> = Vec::new();
    for (m, &chip) in rows.iter().enumerate() {
        let mut lines: Vec<MapRow> = Vec::new();
        for &gm in &GRID_METRICS {
            for u in gm.load.users(&shape(chip).users) {
                let r = lines.len();
                for (k, class) in classes.iter().enumerate() {
                    let Some(stem) = model_of(chip, class) else {
                        continue;
                    };
                    for (p, &i) in shape(chip).prompts.iter().enumerate() {
                        let grid = grids[&(chip, stem, gm.name)].as_ref();
                        let cell =
                            (grid.ok()).and_then(|g| g.cells.iter().find(|c| (c.0, c.1) == (u, i)));
                        let mut rival = None;
                        let ratio = match (grid, cell) {
                            (Ok(g), Some(&(_, _, Some(r), _))) => {
                                Ok((r, g.rival.label().to_string()))
                            }
                            // Where its cell says why, as a first token timed too soon.
                            (Ok(g), _) => Err((g.why.iter())
                                .find(|(wu, wi, _)| (*wu, *wi) == (u, i))
                                .map_or("no ratio".to_string(), |(_, _, w)| w.clone())),
                            (Err(why), _) => Err(why.to_string()),
                        };
                        if let Ok((_, vs)) = &ratio {
                            rival = Some(vs.clone());
                        }
                        let (head, tag) = match &ratio {
                            Ok((r, vs)) => {
                                let v = verdict(gm.name, *r, "scratchy", vs);
                                (v.text, v.tag)
                            }
                            Err(why) => (why.clone(), None),
                        };
                        let mut rows = vec![
                            ("Model", stem.to_string()),
                            ("Machine", chip.to_string()),
                            ("Workload", format!("{i} tokens @ {}", users_at(u))),
                        ];
                        if let Some(vs) = rival {
                            rows.push(("Rival", vs));
                        }
                        if let Some(k) = cell.and_then(|c| kept_share(c.3.as_ref())) {
                            rows.push(("Spec decode", k));
                        }
                        squares.insert(
                            (m, r, k, p),
                            MapSquare {
                                ratio,
                                tip: Tip {
                                    head,
                                    tag,
                                    rows,
                                    accuracy: None,
                                },
                                hatch: None,
                            },
                        );
                        heat_map.insert((m, r, k, p), (chip, stem, gm.name));
                    }
                }
                let (label, about) = match gm.load {
                    Load::Alone => (gm.letter.to_string(), gm.about.to_string()),
                    Load::Shared => (
                        format!("{u}{}", gm.letter),
                        format!("With {u} users at once. {}", gm.about),
                    ),
                };
                lines.push(MapRow {
                    label,
                    name: gm.name.to_string(),
                    about,
                });
            }
        }
        map_machines.push((chip, lines));
    }
    // A model per class, or each model the Macs run there where sets differ.
    let models = |class: &str| {
        let mut names: Vec<String> = Vec::new();
        for &chip in &rows {
            if let Some(stem) = model_of(chip, class).filter(|s| !names.iter().any(|n| n == s)) {
                names.push(stem.to_string());
            }
        }
        names
    };
    let k_prompt = |i: u32| {
        if i >= 1024 && i.is_multiple_of(1024) {
            format!("{}k", i / 1024)
        } else {
            i.to_string()
        }
    };
    // Each column's prompt size, or each set's where they differ: "512/1k".
    let header = |p: usize| {
        let mut sizes: Vec<u32> = Vec::new();
        for set in Set::ALL {
            if let Some(&i) = lineup.shapes.get(&set).and_then(|s| s.prompts.get(p))
                && !sizes.contains(&i)
                && rows.iter().any(|&chip| lineup.set(memory(chip)) == set)
            {
                sizes.push(i);
            }
        }
        sizes
            .into_iter()
            .map(k_prompt)
            .collect::<Vec<_>>()
            .join("/")
    };
    let columns: Vec<String> = (0..most).map(header).collect();
    // Where a column names two sizes, which set each is: "Prompt tokens a column, under 64 GB
    // / 64 GB and up: 128, 512/1k, 1k/4k, 4k/8k".
    let legend = columns.iter().any(|c| c.contains('/')).then(|| {
        let gb = lineup.large_from_gb;
        format!(
            "Prompt tokens a column, under {gb} GB / {gb} GB and up: {}.",
            columns.join(", ")
        )
    });
    let mut map = SummaryMap {
        groups: classes.iter().map(|&c| (c, models(c))).collect(),
        columns,
        machines: map_machines,
        squares,
        labelled: BTreeSet::new(),
        legend,
    };
    let ratios = map.ratios();
    // The squares to write their factor in, per machine and model — the map's blocks, one model
    // on one Mac: each block's slowest and fastest always in, the interesting colour steps
    // between ([`ratio_labels`], [`BLOCK_LABELS`]), so a block's extremes always read.
    let mut blocks: BTreeMap<(&str, &str), BTreeMap<MapAt, f64>> = BTreeMap::new();
    for (&at, &r) in &ratios {
        let &(chip, stem, _) = &heat_map[&at];
        blocks.entry((chip, stem)).or_default().insert(at, r);
    }
    map.labelled = blocks
        .values()
        .flat_map(|block| ratio_labels(block, BLOCK_LABELS))
        .collect();
    let one_map = map.render(&format!("{id}-summary-scale"));
    rsx! {
            div { style: "width: fit-content; max-width: 100%",
                Stack { gap: 4,
                    p { style: "contain: inline-size",
                        "Every Mac, model and measure in one map at {answers}-token answers: a column per \
                         prompt size under each model, shortest first, and under each Mac, with 1 user, P its \
                         prefill (time to first token) and D its decode (time per output token), then 2u and 4u \
                         its end-to-end time with 2 and 4 users. Colour is how many times faster scratchy is \
                         than the run's first rival, in the order {rivals}: blue faster, red slower, grey within \
                         noise; right of each row, its slowest and fastest. Hover a square for its ratio and engine."
                    }
                    {one_map}
                }
            }
    }
}

/// The engines the page compares scratchy with, in [`Engine::RIVALS`] order: those any machine's
/// shown models measured (every oMLX setup under oMLX), written as a list, or None for none.
fn rivals_named(machines: &BTreeMap<&str, MachineRuns>) -> Option<String> {
    let shown: Vec<&Model> = (machines.values())
        .flat_map(|mr| mr.models.iter().filter_map(|(_, es)| es.last()))
        .map(|e| e.m)
        .collect();
    let mut names: Vec<&str> = Vec::new();
    for e in Engine::RIVALS {
        let name = match e {
            Engine::OmlxTq | Engine::OmlxKv8 | Engine::OmlxSpec => Engine::Omlx.label(),
            _ => e.label(),
        };
        if shown.iter().any(|m| e.ran(m)) && !names.contains(&name) {
            names.push(name);
        }
    }
    match names.as_slice() {
        [] => None,
        [one] => Some(one.to_string()),
        [rest @ .., last] => Some(format!("{} and {last}", rest.join(", "))),
    }
}

pub fn build(site: &Site, assets: &Published) -> Result<String, String> {
    crate::charts::new_page();
    // The page's chart specs go to a side file, not its HTML: they are most of its bytes, and a
    // chart is drawn only once it nears the screen ([`crate::charts::keep_apart`]).
    crate::charts::keep_apart();
    // Over time reads every published run, the ones a newer run replaced too; the rest of the
    // page shows each Mac and model's two newest.
    let Loaded {
        shown: runs,
        all: all_runs,
    } = load(site)?;
    let all_machines = index(&all_runs);
    let machines = index(&runs);
    // The setups the summary maps are redrawn against, each its own view of the runs.
    let setups: Vec<(Engine, Vec<Run>, Vec<Run>)> = (AGAINST.into_iter())
        .filter(|e| {
            (runs.iter().flat_map(|r| &r.models)).any(|m| e.ran(m) || !e.tasks(m).is_empty())
        })
        .map(|e| (e, against(&runs, e), against(&all_runs, e)))
        .collect();
    let views: Vec<datasets::Against> = (setups.iter())
        .map(|(e, shown, all)| datasets::Against {
            setup: *e,
            machines: index(shown),
            all: index(all),
        })
        .collect();
    let mut sections: Vec<(String, String)> = Vec::new();
    let body = if machines.is_empty() {
        rsx! {
            p {
                "No runs published yet. Run " code { "backends/metal/scripts/bench_metal_matrix.sh" } " and copy its JSON, gzipped, into "
                code { "{DATA}/<machine>/" } " on the site branch."
            }
        }
    } else {
        // A section a dataset the shown runs measured, and a link to each: nothing else.
        let shown = datasets::shown(&machines, &all_machines);
        sections.extend(shown.iter().map(|d| (slug(d), datasets::title(d))));
        rsx! {
            for d in &shown { {datasets::section(d, &machines, &all_machines, &views)} }
        }
    };
    let (count, n_machines) = (runs.len(), machines.len());
    let against =
        rivals_named(&machines).map_or("scratchy".to_string(), |r| format!("scratchy against {r}"));
    let page = rsx! {
        {chrome::header(Root(0), Some(Tab::Performance))}
        {chrome::perf_side_nav("metal.html", &sections)}
        Content {
            div {
              Stack { gap: 6,
                Stack { gap: 4,
                    Heading { "Metal performance" }
                    p {
                        "{against} on Apple \
                         silicon, a section a dataset: real tasks, the same to every engine, and the random-token \
                         grid of fixed prompt and answer sizes, as users grow. \
                         {count} runs on {n_machines} machines, every number measured by "
                        a { href: "{REPO}/blob/main/backends/metal/scripts/bench_metal_matrix.sh", code { "backends/metal/scripts/bench_metal_matrix.sh" } }
                        "."
                    }
                    div { {about()} }
                }
                {body}
              }
            }
        }
        script { dangerous_inner_html: crate::charts::CHARTS_JS }
    };
    let description = format!(
        "{against} on Apple silicon: startup, single-user speed, and scaling, per machine."
    );
    // The body first, so every chart has given its spec before the side file is written.
    let body = dioxus_ssr::render_element(page);
    let specs = crate::charts::kept();
    let side = format!("[{}]", specs.join(","));
    let side_name = crate::hashed_name("metal.charts.json", side.as_bytes());
    let side_path = site.out.join(&side_name);
    fs::write(&side_path, &side).map_err(|e| format!("{}: {e}", side_path.display()))?;
    let html = chrome::document_html(
        Head {
            assets,
            title: "Metal performance — scratchy",
            description: Some(&description),
            og: None,
            root: Root(0),
            libraries: &[Library::CarbonCharts],
            chart_data: Some(&side_name),
        },
        body,
    )?;
    let out = site.out.join("metal.html");
    fs::write(&out, html).map_err(|e| format!("{}: {e}", out.display()))?;
    // Every run the page reads is published where its runs table row links.
    for run in &all_runs {
        let dest = site.out.join(&run.file);
        if let Some(dir) = dest.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        fs::copy(site.root.join(&run.file), &dest)
            .map_err(|e| format!("{}: {e}", run.file.display()))?;
    }
    Ok(format!(
        "metal page: {count} runs on {n_machines} machines -> {}",
        out.display()
    ))
}

#[cfg(test)]
mod tests {
    use dioxus::prelude::Element;

    /// The JSON text of the fixture named `name` (its `.json` name), read from its `.gz`.
    pub(super) fn fixture_text(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(format!("{name}.gz"));
        crate::datafile::read_json_gz(&path).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The `.json` names of the fixtures directly in `tests/fixtures/metal`, sorted.
    fn fixture_names() -> Vec<String> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES);
        (crate::datafile::list(&dir).expect(FIXTURES).into_iter())
            .map(|p| p.expect("a fixture"))
            .map(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .trim_end_matches(".gz")
                    .to_string()
            })
            .collect()
    }

    /// The named runs of `site/tests/fixtures/metal`, parsed.
    fn fixtures(names: &[&str]) -> Vec<Run> {
        (names.iter())
            .map(|name| serde_json::from_str(&fixture_text(name)).expect(name))
            .collect()
    }

    /// An element's HTML.
    fn render(e: Element) -> String {
        dioxus_ssr::render_element(e)
    }

    #[test]
    fn the_page_shows_each_dataset_a_run_measured_in_their_order() {
        let runs = fixtures(&["apple-m3-pro-2026-10-26T043309Z-2a9661c3.json"]);
        let machines = super::index(&runs);
        assert_eq!(
            super::datasets::shown(&machines, &machines),
            ["sharegpt", "rag", "rag-spans", "sharegpt-multi-turn"]
        );
    }

    #[test]
    fn random_tokens_is_a_dataset_where_a_run_has_grid_cells() {
        let runs = fixtures(&["apple-m3-pro-2026-10-27T031941Z-f9739363.json"]);
        let machines = super::index(&runs);
        assert_eq!(
            super::datasets::shown(&machines, &machines),
            [super::datasets::RANDOM]
        );
        assert_eq!(
            super::datasets::title(super::datasets::RANDOM),
            "Random tokens"
        );
    }

    /// A run that kept each dataset request's timings, cut to gpt-oss-20b's sharegpt, rag and
    /// conversation cells on scratchy and oMLX. Kept in a folder of its own: the tests that read
    /// every fixture count runs, and it is not one of theirs.
    const REQUESTS_FIXTURE: &str = "requests/apple-m3-pro-2026-11-02T230545Z-f9dc285a.json";

    /// The scratchy cell of `workload` at `users` in a run's first model.
    fn task_cell<'r>(run: &'r Run, workload: &str, users: u32) -> &'r super::data::TaskCell {
        (run.models[0].tasks.iter().flatten())
            .find(|c| c.workload == workload && c.conc == users)
            .unwrap_or_else(|| panic!("no {workload} cell at {users} users"))
    }

    /// Scores a cell's requests, every prompt in MuSiQue's first bucket, the `k`th right where
    /// `right(k)` is: its answers its own, so each users count is one square of the summary map.
    fn score(c: &mut super::data::TaskCell, right: impl Fn(usize) -> bool) {
        let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
        c.timed_answers = false;
        c.prompt_tokens = Some(vec![Some(2000); n]);
        c.task_right = Some((0..n).map(|k| Some(right(k))).collect());
    }

    #[test]
    fn a_dataset_cells_requests_read_from_its_run_file() {
        use super::data::RequestTiming;
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let c = task_cell(&runs[0], "rag", 2);
        let ttft = super::tasks::request_ms(c, RequestTiming::Ttft);
        assert_eq!(ttft.len() as u32, c.completed.unwrap());
        assert!(ttft.iter().all(|&ms| ms > 0.0));
        let e2el = super::tasks::request_ms(c, RequestTiming::E2el);
        assert_eq!(e2el.len(), ttft.len());
        // A cell keeps no time per output token for each request.
        assert!(super::tasks::request_ms(c, RequestTiming::Tpot).is_empty());
    }

    #[test]
    fn a_dataset_cell_that_kept_no_requests_has_none() {
        use super::data::RequestTiming;
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        // bench serve's sharegpt workload is the completions path, which keeps no request timings.
        let c = task_cell(&runs[0], "sharegpt", 2);
        assert!(super::tasks::request_ms(c, RequestTiming::Ttft).is_empty());
        let mut old = task_cell(&runs[0], "rag", 2).clone();
        old.ttfts_ms = None;
        assert!(super::tasks::request_ms(&old, RequestTiming::Ttft).is_empty());
    }

    #[test]
    fn a_datasets_section_has_its_parts_in_order() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        let at = |s: &str| html.find(s).unwrap_or_else(|| panic!("no {s}"));
        assert!(at("multi-document QA, MuSiQue") < at("target=\"rag-summary\""));
        // One run is no timeline: the Over time tab says so.
        assert!(html.contains("A timeline starts with a model"));
        // The buttons: the machines, then the lineup's classes.
        assert!(at("rag-latency-machine-apple-m3-pro") < at("rag-latency-model-sliding-window"));
        // A pair a machine and class, in each of the latency tab and the detail: the lineup's
        // four classes, gpt-oss-20b the only one this machine ran.
        assert_eq!(
            html.matches("<div id=\"rag-latency-apple-m3-pro-").count(),
            4
        );
        assert_eq!(
            html.matches("<div id=\"rag-detail-apple-m3-pro-").count(),
            4
        );
        assert!(html.contains("Mamba-2 on Apple M3 Pro: not run yet."));
    }

    /// A run that recorded scratchy's speed-up helper says which it ran, in each pair's run line,
    /// and how many of its guesses each cell kept: in the summary squares' tooltips, Random's and a
    /// dataset's, and in the dataset's detail table. A run that did not, as every published one so
    /// far, shows none of it. A server that found a helper it could not use says why.
    #[test]
    fn a_run_says_which_speed_up_helper_scratchy_ran_and_what_it_kept() {
        use super::data::{Drafts, SpecDecode};
        use super::datasets::{RANDOM, section};
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(section("rag", &machines, &machines, &[]));
        assert!(!html.contains("speed-up helper") && !html.contains("guesses kept"));
        let drafts = Drafts {
            draft_tokens: 1229,
            accepted_tokens: 283,
        };
        let m = &mut runs[0].models[0];
        m.spec_decode = Some(SpecDecode {
            drafter: Some("dflash2".into()),
            repo: Some("mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit".into()),
            drafts_per_step: Some(7),
            why: None,
        });
        // Prompt counts on the RAG cells, so the summary has squares to draw.
        for (cells, ours) in [(m.tasks.as_mut(), true), (m.tasks_omlx.as_mut(), false)] {
            for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(vec![Some(3200); n]);
                c.spec_decode = ours.then_some(drafts);
            }
        }
        let machines = super::index(&runs);
        let html = render(section("rag", &machines, &machines, &[]));
        assert!(html.contains("speed-up helper: DFlash2, guessing 7 tokens a step"));
        assert!(html.contains(">guesses kept<"), "the detail table's column");
        assert!(html.contains(">23% of 1,229<"), "a cell's guesses kept");
        assert!(
            html.contains("<span>23%<"),
            "a summary square's spec decode share"
        );
        runs[0].models[0].spec_decode = Some(SpecDecode {
            drafter: None,
            repo: None,
            drafts_per_step: None,
            why: Some("this build compiled no head for qwen3; serving without drafting.".into()),
        });
        let machines = super::index(&runs);
        let html = render(section("rag", &machines, &machines, &[]));
        assert!(html.contains("speed-up helper: none"));
        assert!(html.contains("The server: this build compiled no head for qwen3"));
        // Random's squares: a grid cell's guesses kept.
        let mut runs = fixtures(&["apple-m4-max-2026-10-29T013115Z-8385aba7.json"]);
        for c in runs[0]
            .models
            .iter_mut()
            .flat_map(|m| m.scaling.iter_mut().flatten())
        {
            c.spec_decode = Some(drafts);
        }
        let machines = super::index(&runs);
        let html = render(section(RANDOM, &machines, &machines, &[]));
        assert!(
            html.contains("<span>23%<"),
            "a grid square's spec decode share"
        );
    }

    /// Score a RAG cell from a fixture that predates scoring: every answer right, 5 J a request, so
    /// the summary map's one normalization (joules a correct answer) exists on every row.
    fn scored(c: &mut super::data::TaskCell) {
        let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
        c.timed_answers = false;
        c.capped_answers = Some(0);
        c.accuracy = Some(1.0);
        c.task_right = Some(vec![Some(true); n]);
        c.task_joules = Some(vec![Some(5.0); n]);
        c.energy = Some(super::data::Energy {
            soc_j: 5.0 * n as f64,
            window_s: 60.0,
            j_per_request: Some(5.0),
            j_per_output_token: None,
            j_per_right_answer: Some(5.0),
        });
    }

    /// A summary square against a cell most of whose requests failed has no ratio: it says why.
    #[test]
    fn a_summary_square_against_a_mostly_failed_cell_has_no_ratio() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        // Prompt counts on the RAG cells, so the summary has buckets to draw.
        let m = &mut runs[0].models[0];
        for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
            .into_iter()
            .flatten()
        {
            for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(vec![Some(3200); n]);
                scored(c);
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("in favor of"), "ratios while all answer");
        assert!(!html.contains("failed most requests"));
        // Each ratio square carries its log2, for charts.js to re-colour when
        // the scale's zoom moves the colour range.
        assert!(html.matches("data-log2=\"").count() > html.matches("data-log2=\"\"").count());
        let omlx = runs[0].models[0].tasks_omlx.iter_mut().flatten();
        for c in omlx.filter(|c| c.workload == "rag") {
            let sent = c.completed.unwrap() + c.failed.unwrap_or(0);
            c.completed = Some(1);
            c.failed = Some(sent - 1);
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("oMLX failed most requests"));
        assert!(!html.contains("in favor of"), "no square has a ratio");
        // Every data-log2 is empty: no square has a ratio to re-colour.
        assert_eq!(
            html.matches("data-log2=\"").count(),
            html.matches("data-log2=\"\"").count()
        );
    }

    /// A summary square where a side gave up names that side and why, and is hatched one way for
    /// scratchy's side, the other for its rival's: failed requests, or its memory guard declining.
    #[test]
    fn a_summary_square_says_which_side_gave_up() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
            .into_iter()
            .flatten()
        {
            for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(vec![Some(3200); n]);
                scored(c);
            }
        }
        let html = |runs: &[Run]| {
            let machines = super::index(runs);
            render(super::datasets::section("rag", &machines, &machines, &[]))
        };
        assert!(!html(&runs).contains("class=\"hatch-"), "no side gave up");
        let ours = runs[0].models[0].tasks.iter_mut().flatten();
        for c in ours.filter(|c| c.workload == "rag") {
            let sent = c.completed.unwrap() + c.failed.unwrap_or(0);
            c.completed = Some(1);
            c.failed = Some(sent - 1);
        }
        let h = html(&runs);
        assert!(h.contains("scratchy failed most requests: 1 of"));
        assert!(h.contains("class=\"hatch-ours\""));
        assert!(!h.contains("hatch-theirs"));
        let m = &mut runs[0].models[0];
        m.tasks = fixtures(&[REQUESTS_FIXTURE])[0].models[0].tasks.clone();
        for c in m.tasks.iter_mut().flatten().filter(|c| c.workload == "rag") {
            let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
            c.prompt_tokens = Some(vec![Some(3200); n]);
            scored(c);
        }
        m.tasks_omlx = None;
        let guard = super::data::NonEmpty::try_from("does not fit".to_string()).unwrap();
        m.engine_declined = Some([("omlx".to_string(), guard)].into());
        let h = html(&runs);
        assert!(h.contains("oMLX declined by its memory guard: does not fit"));
        assert!(h.contains("class=\"hatch-theirs\""));
        assert!(!h.contains("hatch-ours"));
    }

    /// The summary map's 2u and 4u rows are E2E × J: in a bucket, the median end-to-end
    /// time of its requests times the joules they took over how many were right, scratchy against
    /// its rival. A cell whose answers were forced was not scored, so has none; a run that kept
    /// no joules a request reads each cell's whole, and says so.
    #[test]
    fn a_users_square_is_e2e_times_joules_per_correct_answer() {
        // Every prompt in one bucket; every other answer right; scratchy's requests 5 J each over
        // 1000 ms, oMLX's 9 J over 500 ms: 10 J a right answer x 1000 ms against 18 x 500, x0.90.
        let shape = |runs: &mut [Run], forced: bool, joules: bool| {
            let m = &mut runs[0].models[0];
            for (cells, j, e2el) in [
                (m.tasks.as_mut(), 5.0, 1000.0),
                (m.tasks_omlx.as_mut(), 9.0, 500.0),
            ] {
                for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                    let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                    c.e2els_ms = Some(vec![Some(e2el); n]);
                    c.median_e2el_ms = Some(e2el);
                    c.prompt_tokens = Some(vec![Some(3200); n]);
                    c.timed_answers = forced;
                    c.capped_answers = Some(0);
                    c.accuracy = Some(0.5);
                    c.task_right = Some((0..n).map(|k| Some(k % 2 == 0)).collect());
                    c.task_joules = joules.then(|| vec![Some(j); n]);
                    c.energy = Some(super::data::Energy {
                        soc_j: j * n as f64,
                        window_s: 60.0,
                        j_per_request: Some(j),
                        j_per_output_token: None,
                        j_per_right_answer: Some(j * 4.0),
                    });
                }
            }
            let machines = super::index(runs);
            render(super::datasets::section("rag", &machines, &machines, &[]))
        };
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let html = shape(&mut runs, false, true);
        assert!(html.contains("E2E × J"));
        // The Raw Performance map beside it: the same squares, the time alone, 1000 ms against 500, x0.50.
        assert!(
            html.contains("End-to-end Latency ×"),
            "the Time map's end-to-end squares"
        );
        assert!(
            html.contains("End-to-end Latency ×2.00 in favor of") && html.contains(">oMLX</span>"),
            "1000 ms against 500"
        );
        assert!(
            html.contains("EDP ×1.11 in favor of") && html.contains(">oMLX</span>"),
            "18 J a right answer x 500 ms against 10 x 1000"
        );
        // Both maps, both users counts: every square says its half of answers
        // right, one chip a side in its series colour. The maps alone: the accuracy view's grid
        // under them carries the same chips.
        let maps = &html[..html
            .find("<strong>MuSiQue accuracy</strong>")
            .expect("the accuracy view")];
        assert_eq!(
            maps.matches("#6929c4, #8a3ffc); color: #fff\">50%</span>")
                .count(),
            8,
            "every scored square's ours, half right"
        );
        assert_eq!(
            maps.matches("#005d5d, #007d79); color: #fff\">50%</span>")
                .count(),
            8,
            "every scored square's theirs, half right"
        );
        // Forced answers: not scored, no ratio.
        let html = shape(&mut runs, true, true);
        assert!(html.contains("answers forced to a length, so not scored"));
        // No joules a request: nothing to multiply each request's time by, so no
        // EDP per right answer square, and it says so (the Raw Performance map still compares
        // the times).
        let html = shape(&mut runs, false, false);
        assert!(html.contains("a side kept no joules a request"));
        assert!(!html.contains("EDP ×1.11"));
        // A cell the power log missed part of has no energy: no ratio, and its squares say why,
        // not that its run kept no joules a request.
        shape(&mut runs, false, true);
        for c in runs[0].models[0].tasks.iter_mut().flatten() {
            c.energy = None;
            c.task_joules = None;
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("no energy on one side"));
        assert!(!html.contains("a side kept no joules a request"));
        // A cell's answers cut off at the length limit, every one, are still its answers: its
        // accuracy, and so its joules a correct answer, stand.
        shape(&mut runs, false, true);
        for c in runs[0].models[0].tasks.iter_mut().flatten() {
            c.capped_answers = c.completed;
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            html.contains("EDP ×1.11 in favor of") && html.contains(">oMLX</span>"),
            "cut off, and still scored"
        );
    }

    /// The decode square is one decoded token's energy-delay product: TPOT × each request's DECODE
    /// joules per decoded token, so neither the prefill's energy nor the answer's length moves it.
    /// The prefill square pairs TTFT with PREFILL joules. Without phase joules (a run from before
    /// they were measured), those squares say so.
    #[test]
    fn a_decode_square_is_one_decoded_tokens_energy_delay_product() {
        // scratchy decodes at 10 ms a token, 1 J over 20 tokens; oMLX at 20 ms, 2 J over 10:
        // 10 × 0.05 against 20 × 0.2, x8.00. Per request instead of per token it would read 10
        // against 40, x4.00 (the longer answer penalized); with the whole request's joules (a 50 J
        // prefill against 5 J) 10×51 against 20×7, x0.27.
        let shape = |runs: &mut [Run], phases: bool| {
            let m = &mut runs[0].models[0];
            for (cells, tpot, prefill, decode, tokens) in [
                (m.tasks.as_mut(), 10.0, 50.0, 1.0, 20),
                (m.tasks_omlx.as_mut(), 20.0, 5.0, 2.0, 10),
            ] {
                for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                    scored(c);
                    let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                    c.prompt_tokens = Some(vec![Some(2700); n]);
                    c.tpots_ms = Some(vec![Some(tpot); n]);
                    c.task_joules = Some(vec![Some(prefill + decode); n]);
                    c.task_prefill_joules = phases.then(|| vec![Some(prefill); n]);
                    c.task_decode_joules = phases.then(|| vec![Some(decode); n]);
                    c.decode_tokens = phases.then(|| vec![Some(tokens); n]);
                }
            }
            let machines = super::index(runs);
            render(super::datasets::section("rag", &machines, &machines, &[]))
        };
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let html = shape(&mut runs, true);
        let pe = &html[..html
            .find("id=\"rag-summary-edp-per-right-answer-scale\"")
            .expect("the EDP per right answer map")];
        assert!(
            pe.contains("EDP ×8.00 in favor of") && pe.contains(">scratchy</span>"),
            "TPOT × decode joules a token, 0.5 against 4"
        );
        assert!(
            !pe.contains("×4.00"),
            "not per request: the answer's length is out"
        );
        assert!(!pe.contains("×0.27"), "not the whole request's joules");
        let html = shape(&mut runs, false);
        assert!(
            html.contains("scratchy and oMLX kept no decode joules"),
            "no phase joules, said so"
        );
        assert!(html.contains("scratchy and oMLX kept no prefill joules"));
    }

    /// A side whose numbers are borrowed from a run older than per-phase energy kept no prefill or
    /// decode joules: its square says which side, and the run it is from.
    #[test]
    fn a_borrowed_side_without_phase_joules_says_so() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        let old = super::data::Utc::try_from("2026-11-25T04:50:28Z".to_string()).unwrap();
        for (cells, phases) in [(m.tasks.as_mut(), true), (m.tasks_omlx.as_mut(), false)] {
            for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                scored(c);
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(vec![Some(2700); n]);
                c.tpots_ms = Some(vec![Some(10.0); n]);
                c.task_joules = Some(vec![Some(3.0); n]);
                c.task_prefill_joules = phases.then(|| vec![Some(2.0); n]);
                c.task_decode_joules = phases.then(|| vec![Some(1.0); n]);
                c.decode_tokens = phases.then(|| vec![Some(10); n]);
                c.borrowed_from = (!phases).then(|| old.clone());
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains(
            "oMLX kept no decode joules: its numbers are from its 2026-11-25 run, before \
             per-phase energy; timing oMLX again fills it"
        ));
        assert!(html.contains("oMLX kept no prefill joules: its numbers are from its 2026-11-25"));
        assert!(!html.contains("scratchy kept no"));
    }

    /// A section reads each model's newest run that measured its dataset, the runs a newer one
    /// replaced too: the grid from an older grid run, MuSiQue from the newer MuSiQue-only one, and
    /// the grid's section says which run it is from.
    #[test]
    fn a_section_reads_the_newest_run_that_measured_its_dataset() {
        use super::datasets::{RANDOM, section, shown};
        let grid = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        // Both runs on the page: the newer measured MuSiQue alone.
        let both = fixtures(&[grid, REQUESTS_FIXTURE]);
        let machines = super::index(&both);
        assert_eq!(shown(&machines, &machines).last(), Some(&RANDOM));
        // The grid run replaced, in history/: the page shows the MuSiQue run, and still the grid.
        let page = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&page);
        assert!(!shown(&machines, &machines).contains(&RANDOM), "no grid");
        let all = super::index(&both);
        assert_eq!(shown(&machines, &all).last(), Some(&RANDOM));
        let random = render(section(RANDOM, &machines, &all, &[]));
        assert!(random.contains("gpt-oss-20b on Apple M3 Pro"), "drawn");
        // Its detail names the older run its grid is from.
        assert!(random.contains("Run 2026-10-27"), "the grid run, named");
        let rag = render(section("rag", &machines, &all, &[]));
        assert!(rag.contains("gpt-oss-20b on Apple M3 Pro"));
    }

    /// A Mac whose newest run's model is outside the newest lineup leaves the summary map's columns
    /// the lineup's classes: that model is not shown, and no square stands for it. (Before, one
    /// such model — the M4 Max's granite-4.2-3b once the lineup's Dense model became qwen2.5-3b —
    /// turned every column into a model's name.)
    #[test]
    fn a_model_outside_the_newest_lineup_keeps_the_summary_columns_classes() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE, REQUESTS_FIXTURE]);
        // The older Mac also ran the Dense model of its own lineup, granite-4.2-3b.
        let mut granite = fixtures(&[REQUESTS_FIXTURE]).remove(0).models.remove(0);
        granite.stem = "granite-4.2-3b".into();
        runs[0].models.push(granite);
        // A newer run on another Mac, whose lineup's Dense model is another one.
        runs[1].generated_utc =
            serde_json::from_value(serde_json::json!("2026-11-20T00:00:00Z")).unwrap();
        runs[1].machine.chip = serde_json::from_value(serde_json::json!("Apple M5 Max")).unwrap();
        for c in runs[1].config.classes.iter_mut().flatten() {
            if c.class == "Dense" {
                c.small = "qwen2.5-3b".into();
            }
        }
        for m in runs.iter_mut().flat_map(|r| r.models.iter_mut()) {
            for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
                .into_iter()
                .flatten()
            {
                for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                    let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                    c.prompt_tokens = Some(vec![Some(2700); n]);
                }
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        let map = &html[..html
            .find("id=\"rag-summary-edp-per-right-answer-scale\"")
            .expect("the summary map")];
        assert!(map.contains(">Sliding window<"), "the class, as a column");
        assert!(!map.contains(">granite-4.2-3b<"), "not a column of its own");
        assert!(!map.contains("granite-4.2-3b on "), "and no square for it");
        assert!(
            !map.contains(">Dense<"),
            "no Mac ran the lineup's Dense model: no column"
        );
    }

    /// Every run keeps only the newest lineup: an older run loses a class the newest lineup lacks
    /// and that class's models, and a run from before the lineup loses the models it doesn't run.
    #[test]
    fn every_run_keeps_only_the_newest_lineup() {
        let mut runs = fixtures(&[
            "apple-m4-max-2026-10-13T221900Z-2683d8c3.json",
            "apple-m4-max-2026-10-29T013115Z-8385aba7.json",
            "apple-m4-max-2026-10-29T013115Z-8385aba7.json",
        ]);
        // The newest run's lineup has left a class.
        runs[2].generated_utc =
            serde_json::from_value(serde_json::json!("2026-12-01T00:00:00Z")).unwrap();
        let mut lineup = runs[2].config.classes.clone().unwrap();
        let gone = lineup.pop().unwrap();
        runs[2].config.classes = Some(lineup.clone());
        let stems: Vec<&str> = (lineup.iter())
            .flat_map(|c| [c.small.as_str(), c.large.as_str()])
            .collect();
        super::data::keep_the_newest_lineup(&mut runs);
        let classes: Vec<&str> = (runs[1].config.classes.iter().flatten())
            .map(|c| c.class.as_str())
            .collect();
        assert!(
            !classes.contains(&gone.class.as_str()),
            "the older run loses the class"
        );
        assert_eq!(classes.len(), lineup.len());
        for run in &runs {
            assert!(run.models.iter().all(|m| stems.contains(&m.stem.as_str())));
        }
        assert!(
            runs[0].models.is_empty(),
            "the pre-lineup run ran none of the lineup's models"
        );
        assert!(
            !runs[1].models.is_empty(),
            "the older run keeps the classes still in the lineup"
        );
    }

    /// A Mac that ran both sets shows its class's one model on the summary map, the small set's
    /// as the random-token map does, and the class names only that model: not the large one
    /// it also ran, whose numbers are in its own tab.
    #[test]
    fn a_summary_shows_one_model_a_class_on_a_mac_that_ran_both_sets() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        // The same model's numbers again, as the class's large model, which the Mac ran too.
        let mut large = fixtures(&[REQUESTS_FIXTURE]).remove(0).models.remove(0);
        large.stem = "gpt-oss-120b-3bit".into();
        runs[0].models.push(large);
        // Prompt counts on the RAG cells, so the summary has buckets to draw.
        for m in &mut runs[0].models {
            for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
                .into_iter()
                .flatten()
            {
                for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                    let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                    c.prompt_tokens = Some(vec![Some(2700); n]);
                }
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        // The summary's first map, EDP per right answer: one model's squares, 4 rows by 4 buckets.
        let map = &html[..html
            .find("id=\"rag-summary-edp-per-right-answer-scale\"")
            .expect("the summary map")];
        assert_eq!(
            map.matches("width: 2.25rem; height: 2.25rem").count(),
            4 * 4
        );
        assert!(map.contains(">gpt-oss-20b<"), "the small model, named");
        assert!(!map.contains(">gpt-oss-120b-3bit<"), "not the large one");
    }

    /// A page that keeps its charts' data apart carries only each chart's id in its HTML; the
    /// data is the side file's, one spec an id, in the order the ids were given.
    #[test]
    fn a_pages_chart_data_is_kept_apart() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        crate::charts::keep_apart();
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        let specs = crate::charts::kept();
        assert!(!specs.is_empty(), "charts drawn");
        assert!(!html.contains("data-chart=\"{"), "no spec inline");
        assert_eq!(html.matches("data-chart-id=\"").count(), specs.len());
        let first: serde_json::Value = serde_json::from_str(&specs[0]).unwrap();
        assert!(first.get("options").is_some(), "a spec");
        // A page that does not keep them apart still carries them inline, as before.
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("data-chart=\"{"));
    }

    /// A grid column that names two prompt sizes, one each set's, says which is which.
    #[test]
    fn a_grid_column_of_two_sizes_says_which_set_is_which() {
        let mut runs = fixtures(&[
            "apple-m3-pro-2026-10-27T031941Z-f9739363.json",
            "apple-m4-max-2026-10-28T041936Z-dbe48cd2.json",
        ]);
        // The 36 GB Mac's grid at the small set's sizes, as the matrix runs it now.
        let sc = runs[0].config.scaling.as_mut().expect("a grid run");
        sc.grid_input = Some(vec![128, 512, 1024, 4096]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        assert!(html.contains(">512/1k<"), "a column of two sizes");
        assert!(html.contains(
            "Prompt tokens a column, under 64 GB / 64 GB and up: 128, 512/1k, 1k/4k, 4k/8k."
        ));
    }

    /// A fold's title is the accordion's title slot, not an HTML title attribute, which the
    /// browser shows as a tooltip over everything inside the fold.
    #[test]
    fn a_fold_has_no_title_tooltip() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("This machine and its runs"));
        assert!(
            !html.contains("<cds-accordion-item title="),
            "no title attribute"
        );
        assert!(html.contains("<span slot=\"title\">This machine and its runs"));
    }

    /// The latency plots and users charts fill their panel: columns that grow with it, not ones
    /// leaving its right side empty, and users charts two a row at a readable height.
    #[test]
    fn latency_and_users_charts_fill_their_panel() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let rag = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            rag.contains("repeat(auto-fit, minmax(16rem, 1fr))"),
            "ECDFs fill the row"
        );
        assert!(
            rag.contains("minmax(min(100%, 20rem), 1fr)"),
            "users charts two a row"
        );
        assert!(!rag.contains("max-width: 24rem"));
    }

    /// MuSiQue's accuracy sits under the summary: a box an engine from its lowest square to its
    /// highest, its median beside it, the rival's beside scratchy's, every square's two percents
    /// folded under it; the timing tables carry no accuracy, so a timed row has no column it can
    /// never fill.
    #[test]
    fn musique_accuracy_is_a_box_an_engine_under_the_summary() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        // scratchy: half right at 1 user, all at 2, none at 4; oMLX a quarter right at each.
        for c in (m.tasks.iter_mut().flatten()).filter(|c| c.workload == "rag") {
            let conc = c.conc;
            score(c, |k| match conc {
                1 => k % 2 == 0,
                2 => true,
                _ => false,
            });
        }
        for c in (m.tasks_omlx.iter_mut().flatten()).filter(|c| c.workload == "rag") {
            score(c, |k| k % 4 == 0);
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        let at = |t: &str| html.find(t).unwrap_or_else(|| panic!("no {t}"));
        assert!(
            at("<strong>MuSiQue accuracy</strong>") < at("rag-latency-machine"),
            "in the summary"
        );
        assert!(
            html.contains("<strong>50%</strong> (0–100%)"),
            "scratchy's median, lowest and highest square"
        );
        assert!(html.contains("<strong>25%</strong> (25–25%)"), "oMLX's");
        assert!(
            at("Each box is one engine") < at("Each square&#39;s accuracy"),
            "the squares folded under it"
        );
        assert!(
            !html.contains("timed, not scored"),
            "no accuracy column on timed rows"
        );
        assert!(!html.contains(">J/right answer<"));
    }

    /// The latency switch sets the 1-user bubble charts' axes only: each curve under load is
    /// drawn once, not once a switch panel, the two being the same either way.
    #[test]
    fn each_latency_curve_is_drawn_once() {
        let runs = fixtures(&["apple-m4-max-2026-10-29T013115Z-8385aba7.json"]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        let labels: Vec<&str> = (html.split("aria-label=\"").skip(1))
            .filter_map(|rest| rest.split('"').next())
            .collect();
        let curves: Vec<&&str> = (labels.iter())
            .filter(|l| l.contains(" of every request, "))
            .collect();
        assert!(!curves.is_empty(), "curves under load drawn");
        let mut seen = std::collections::BTreeSet::new();
        for c in &curves {
            assert!(seen.insert(**c), "drawn twice: {c}");
        }
        // The bubble charts, a set a switch panel: each twice, on its own axes and on the same.
        let bubbles = (labels.iter())
            .filter(|l| l.starts_with("TTFT against TPOT"))
            .count();
        assert!(bubbles > 0 && bubbles % 2 == 0, "{bubbles} bubble charts");
    }

    #[test]
    fn a_machine_that_did_not_run_a_dataset_has_a_button_saying_so() {
        // The M3 Pro ran rag; the grid-only M5 Max ran no dataset, and still has its buttons.
        let runs = fixtures(&[
            REQUESTS_FIXTURE,
            "apple-m5-max-2026-10-14T111352Z-987b06a2.json",
        ]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("value=\"rag-latency-machine-apple-m3-pro\""));
        assert!(html.contains("value=\"rag-latency-machine-apple-m5-max\""));
        assert!(html.contains("on Apple M5 Max: not run yet."));
    }

    #[test]
    fn a_dataset_cell_without_requests_says_so_in_its_latency() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            "sharegpt",
            &machines,
            &machines,
            &[],
        ));
        assert!(html.contains("this run did not keep its requests."));
        // The rest of the pair still draws: its table and users curves.
        assert!(html.contains("gpt-oss-20b on Apple M3 Pro"));
        assert!(html.contains("Users"));
    }

    /// Where the site publishes the fixture named `name` (its `.json` name), relative to
    /// [`super::DATA`]: in its Mac's folder, under its name less the machine,
    /// `<machine>/<start time>-<sha8>.json.gz`.
    fn published(name: &str) -> String {
        let run: Run = serde_json::from_str(&fixture_text(name)).expect(name);
        let machine = super::slug(run.machine.chip.as_str());
        let file = std::path::Path::new(name).file_name().unwrap();
        let file = file.to_string_lossy();
        let stem = (file.trim_end_matches(".json"))
            .strip_prefix(&format!("{machine}-"))
            .unwrap_or_else(|| panic!("{name} is not named for its machine, {machine}"));
        crate::datafile::named_in(&machine, stem)
    }

    /// A site whose published runs are the named fixtures alone: a fresh folder under the system's
    /// temp dir named for `tag`, its data/metal holding each fixture's `.gz` in its Mac's folder
    /// ([`published`]), as a data PR publishes it.
    fn site_with(tag: &str, names: &[&str]) -> crate::Site {
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURES);
        let root = std::env::temp_dir().join(format!("metal-site-{}-{tag}", std::process::id()));
        let data = root.join(super::DATA);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(root.join("_site")).unwrap();
        for name in names {
            let to = data.join(published(name));
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(fixtures.join(format!("{name}.gz")), to).unwrap();
        }
        crate::Site {
            repo: root.clone(),
            out: root.join("_site"),
            root,
        }
    }

    /// No fixture is stored as a plain `.json`, however deep in `tests/fixtures`.
    #[test]
    fn no_fixture_is_stored_as_plain_json() {
        fn plain(dir: &std::path::Path, found: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).expect("a fixture folder") {
                let path = e.unwrap().path();
                if path.is_dir() {
                    plain(&path, found);
                } else if path.extension().is_some_and(|x| x == "json") {
                    found.push(path.display().to_string());
                }
            }
        }
        let mut found = Vec::new();
        plain(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
            &mut found,
        );
        assert!(found.is_empty(), "gzip these fixtures: {found:?}");
    }

    #[test]
    fn a_gzipped_run_loads() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let site = site_with("gzipped", &[name]);
        let runs = super::load(&site)
            .map(|l| l.shown)
            .expect("the gzipped run");
        assert_eq!(runs.len(), 1);
        assert_eq!(
            runs[0].file,
            std::path::Path::new(super::DATA)
                .join("apple-m3-pro/2026-10-27T031941Z-f9739363.json.gz")
        );
    }

    #[test]
    fn a_plain_json_in_data_is_refused() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let site = site_with("plain", &[]);
        let plain = site.root.join(super::DATA).join(published(name));
        let plain = plain.with_extension("");
        std::fs::create_dir_all(plain.parent().unwrap()).unwrap();
        std::fs::write(&plain, fixture_text(name)).unwrap();
        let err = super::load(&site)
            .map(|l| l.shown)
            .err()
            .expect("a plain JSON is refused");
        assert!(err.contains("2026-10-27T031941Z-f9739363.json:"), "{err}");
        assert!(err.contains("gzip"), "{err}");
    }

    #[test]
    fn a_run_named_without_gz_is_refused() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let site = site_with("unnamed", &[]);
        let gz = site
            .root
            .join(super::DATA)
            .join("apple-m3-pro/2026-10-27T031941Z-f9739363.gz");
        std::fs::create_dir_all(gz.parent().unwrap()).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(format!("{name}.gz"));
        std::fs::copy(fixture, gz).unwrap();
        let err = super::load(&site)
            .map(|l| l.shown)
            .err()
            .expect("a run named .gz is refused");
        assert!(err.contains("2026-10-27T031941Z-f9739363.gz"), "{err}");
        assert!(err.contains(".json.gz"), "{err}");
    }

    /// The three M3 Pro fixtures [`newest_two_show`] and [`over_time_reads_every_run`] read, oldest
    /// first.
    const THREE_RUNS: [&str; 3] = [
        "apple-m3-pro-2026-10-26T043309Z-2a9661c3.json",
        "apple-m3-pro-2026-10-27T031941Z-f9739363.json",
        REQUESTS_FIXTURE,
    ];

    /// The files of `runs`, relative to [`super::DATA`], sorted.
    fn files_of(runs: &[Run]) -> Vec<String> {
        let mut files: Vec<String> = (runs.iter())
            .map(|r| {
                (r.file.strip_prefix(super::DATA).unwrap())
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        files.sort();
        files
    }

    /// With three runs of one Mac in its folder, the page's current sections read its newest two.
    #[test]
    fn newest_two_show() {
        let site = site_with("newest-two", &THREE_RUNS);
        let runs = super::load(&site).map(|l| l.shown).expect("the runs");
        assert_eq!(
            files_of(&runs),
            [published(THREE_RUNS[1]), published(THREE_RUNS[2])]
        );
    }

    /// With three runs of one Mac in its folder, Over time reads all three.
    #[test]
    fn over_time_reads_every_run() {
        let site = site_with("every-run", &THREE_RUNS);
        let runs = super::load(&site).map(|l| l.all).expect("the runs");
        assert_eq!(files_of(&runs), THREE_RUNS.map(published));
    }

    /// A run in another Mac's folder is refused, naming the file and the folder it belongs in.
    #[test]
    fn a_run_in_another_macs_folder_is_refused() {
        let name = "apple-m4-max-2026-10-28T041936Z-dbe48cd2.json";
        let site = site_with("wrong-mac", &[]);
        let wrong = site
            .root
            .join(super::DATA)
            .join("apple-m3-pro/2026-10-28T041936Z-dbe48cd2.json.gz");
        std::fs::create_dir_all(wrong.parent().unwrap()).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(format!("{name}.gz"));
        std::fs::copy(fixture, wrong).unwrap();
        let err = super::load(&site)
            .map(|l| l.all)
            .err()
            .expect("the wrong folder is refused");
        assert!(
            err.contains("apple-m3-pro/2026-10-28T041936Z-dbe48cd2.json.gz: name it apple-m4-max/2026-10-28T041936Z-dbe48cd2.json.gz"),
            "{err}"
        );
    }

    /// A run one folder too deep, in a folder inside its Mac's folder, is refused, naming the folder.
    #[test]
    fn a_run_in_a_folder_inside_a_macs_folder_is_refused() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let site = site_with("nested", &[]);
        let deep = site
            .root
            .join(super::DATA)
            .join("apple-m3-pro/history/2026-10-27T031941Z-f9739363.json.gz");
        std::fs::create_dir_all(deep.parent().unwrap()).unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(format!("{name}.gz"));
        std::fs::copy(fixture, deep).unwrap();
        let err = super::load(&site)
            .map(|l| l.all)
            .err()
            .expect("a nested run is refused");
        assert!(err.contains("apple-m3-pro/history"), "{err}");
        assert!(
            err.contains("holds whole runs, or one file a model and server"),
            "{err}"
        );
    }

    /// A run directly in data/metal, outside any Mac's folder, is refused, naming it.
    #[test]
    fn a_run_outside_a_macs_folder_is_refused() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let site = site_with("flat", &[]);
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(FIXTURES)
            .join(format!("{name}.gz"));
        std::fs::copy(
            fixture,
            site.root.join(super::DATA).join(format!("{name}.gz")),
        )
        .unwrap();
        let err = super::load(&site)
            .map(|l| l.all)
            .err()
            .expect("a flat run is refused");
        assert!(err.contains(&format!("{name}.gz")), "{err}");
        assert!(err.contains("its Mac's folder"), "{err}");
    }

    /// Every run the page lists links to a file the site publishes, a replaced run's too: the
    /// oldest of three of one Mac, whose one model the newer two ran is replaced there, and which the
    /// page reads for the models and the grid they left out.
    #[test]
    fn every_run_links_to_a_published_file() {
        use std::io::Write;
        let grid = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let replaced = published(grid);
        let site = site_with("links", &[grid, REQUESTS_FIXTURE]);
        // A third run, newer than both: the requests run again, a day later.
        let mut again: serde_json::Value =
            serde_json::from_str(&fixture_text(REQUESTS_FIXTURE)).unwrap();
        again["generated_utc"] = "2026-11-03T23:05:45Z".into();
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        gz.write_all(again.to_string().as_bytes()).unwrap();
        let newer =
            (site.root.join(super::DATA)).join("apple-m3-pro/2026-11-03T230545Z-f9dc285a.json.gz");
        std::fs::write(newer, gz.finish().unwrap()).unwrap();
        let shown = super::load(&site).unwrap().shown;
        assert!(
            (shown.iter())
                .filter(|r| files_of(std::slice::from_ref(r)).contains(&replaced))
                .all(|r| r.models.iter().all(|m| m.stem != "gpt-oss-20b")),
            "the grid run's gpt-oss-20b is replaced"
        );
        let assets = crate::chrome::Published {
            styles: String::new(),
            favicon: String::new(),
        };
        super::build(&site, &assets).unwrap();
        let html = std::fs::read_to_string(site.out.join("metal.html")).unwrap();
        let links: std::collections::BTreeSet<&str> = (html.split("href=\"").skip(1))
            .filter_map(|s| s.split('"').next())
            .filter(|l| l.starts_with(super::DATA))
            .collect();
        assert!(
            links.iter().any(|l| l.ends_with(&replaced)),
            "no link to the replaced run: {links:?}"
        );
        for l in &links {
            assert!(site.out.join(l).is_file(), "{l} is not published");
        }
    }

    #[test]
    fn the_left_nav_lists_the_datasets_and_nothing_else() {
        let site = site_with(
            "nav",
            &[
                REQUESTS_FIXTURE,
                "apple-m3-pro-2026-10-27T031941Z-f9739363.json",
            ],
        );
        let assets = crate::chrome::Published {
            styles: String::new(),
            favicon: String::new(),
        };
        super::build(&site, &assets).unwrap();
        let html = std::fs::read_to_string(site.out.join("metal.html")).unwrap();
        let start = html.find("<cds-side-nav").expect("a side nav");
        let end = start + html[start..].find("</cds-side-nav>").expect("its end");
        let nav = &html[start..end];
        for s in ["ShareGPT chat", "MuSiQue", "Random tokens"] {
            assert!(nav.contains(s), "no {s}");
        }
        for s in ["At a glance", "Over time", "Apple M3 Pro", "RAG accuracy"] {
            assert!(!nav.contains(s), "{s} still there");
        }
    }

    /// Every number keeps what it came from: each pair names its machine, its model's files and
    /// build, and every run of that machine, with its commit, steps, engine versions and pins.
    #[test]
    fn a_pair_says_what_its_numbers_came_from() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        // The machine.
        assert!(html.contains("12 cores (6P + 6E)"), "its cores");
        assert!(html.contains("36 GB unified memory"), "its memory");
        assert!(html.contains("macOS 26.6.2"), "its macOS");
        // The model's files and build.
        assert!(html.contains("2782be51"), "its files revision");
        assert!(html.contains("scratchy build 17 s"), "its build time");
        assert!(html.contains("53 MiB binary"), "its binary size");
        // The runs on this machine.
        assert!(html.contains("This machine and its runs"));
        assert!(html.contains("f9dc285a"), "its commit");
        assert!(html.contains("oMLX 9de79bc3"), "the rival's version");
        assert!(
            html.contains("cold, warm") || html.contains("frozen, cold, warm"),
            "its steps"
        );
    }

    /// Every model a machine ran stays on the page, not only its lineup class's current one: the
    /// M4 Max's large set (10-28) and its small set (10-29), both published, both drawn.
    #[test]
    fn every_model_a_machine_ran_is_drawn() {
        // The M4 Max ran the large set (10-28) and then the small one (10-29), its current models
        // both: every one of them is drawn, the large set's beside the small set's.
        let runs = fixtures(&[
            "apple-m4-max-2026-10-28T041936Z-dbe48cd2.json",
            "apple-m4-max-2026-10-29T013115Z-8385aba7.json",
        ]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        for stem in [
            "gpt-oss-120b-3bit",
            "qwen3.5-122b-a10b",
            "granite-4.2-30b",
            "gpt-oss-20b",
            "granite-4.2-3b",
        ] {
            assert!(
                html.contains(&format!("{stem} on Apple M4 Max")),
                "{stem} is not drawn"
            );
        }
    }

    /// The random-token section's Over time draws the grid's timelines only, each under its
    /// machine; a dataset's timelines are its own section's. Two runs of one model on one Mac, each
    /// with grid and dataset cells, so both kinds of timeline exist for one to leak.
    #[test]
    fn the_grid_section_draws_no_dataset_timeline() {
        let grid = fixtures(&["apple-m3-pro-2026-10-27T031941Z-f9739363.json"]);
        let both = |mut run: Run, at: &str| -> Run {
            let gpt = grid[0]
                .models
                .iter()
                .find(|m| m.stem == "gpt-oss-20b")
                .unwrap();
            run.models[0].scaling = gpt.scaling.clone();
            run.generated_utc = serde_json::from_value(serde_json::json!(at)).unwrap();
            run
        };
        let mut two = fixtures(&[REQUESTS_FIXTURE, REQUESTS_FIXTURE]).into_iter();
        let runs = vec![
            both(two.next().unwrap(), "2026-11-01T00:00:00Z"),
            both(two.next().unwrap(), "2026-11-02T00:00:00Z"),
        ];
        let machines = super::index(&runs);
        let random = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        let rag = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            rag.contains("Over time"),
            "the dataset section has its timeline"
        );
        assert!(random.contains("Over time"), "the grid section has its own");
        // A dataset timeline is labelled by task_timeline as its model's TTFT at 1 user over its
        // runs; the grid's are not.
        let dataset_chart = "TTFT at 1 user over its runs";
        assert!(rag.contains(dataset_chart), "the dataset section draws it");
        assert!(
            !random.contains(dataset_chart),
            "a dataset timeline leaked into the grid's"
        );
    }

    /// A run of one model alone replaces that model's runs and no other's: the models it left out
    /// keep their own two newest runs.
    #[test]
    fn a_run_of_one_model_replaces_no_other_models_runs() {
        let at =
            |s: &str| -> super::data::Utc { serde_json::from_value(serde_json::json!(s)).unwrap() };
        let grid = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let mut runs = fixtures(&[grid, grid, REQUESTS_FIXTURE]);
        runs[1].generated_utc = at("2026-10-28T00:00:00Z");
        let stems = |r: &Run| -> Vec<String> { r.models.iter().map(|m| m.stem.clone()).collect() };
        let (every, one) = (stems(&runs[0]), stems(&runs[2]));
        assert!(one.len() == 1 && every.len() > 1 && every.contains(&one[0]));
        let rest: Vec<String> = every.iter().filter(|s| **s != one[0]).cloned().collect();
        let shown = super::newest(runs, super::SHOWN);
        let held: Vec<Vec<String>> = shown.iter().map(stems).collect();
        assert_eq!(held, [rest, every, one]);
    }

    /// A rivals-only run timed after scratchy's lends it its rivals, backward in time, but only on a
    /// Mac in the same state; and it is never one of the Mac's shown runs.
    #[test]
    fn a_later_rivals_only_run_lends_to_scratchy_on_the_same_mac() {
        let at =
            |s: &str| -> super::data::Utc { serde_json::from_value(serde_json::json!(s)).unwrap() };
        let pair = |macos: &str| -> Vec<Run> {
            let mut two = fixtures(&[REQUESTS_FIXTURE, REQUESTS_FIXTURE]).into_iter();
            let mut scratchy = two.next().unwrap();
            scratchy.generated_utc = at("2026-12-03T00:00:00Z");
            scratchy.models[0].tasks_omlx = None;
            let mut omlx = two.next().unwrap();
            omlx.generated_utc = at("2026-12-04T00:00:00Z");
            omlx.config.rivals_only = true;
            omlx.models[0].tasks = None;
            omlx.machine.macos = macos.to_string().try_into().unwrap();
            vec![scratchy, omlx]
        };
        let mut same = pair("26.6.2 (25G83)");
        assert_eq!(
            super::newest(same.clone(), 1).len(),
            2,
            "one shown run, and its lender"
        );
        super::borrow_earlier(&mut same);
        let lent = same[0].models[0].tasks_omlx.iter().flatten();
        assert!(
            lent.clone().next().is_some()
                && lent
                    .clone()
                    .all(|c| c.borrowed_from == Some(at("2026-12-04T00:00:00Z"))),
            "scratchy's run took the later oMLX run's cells, dated"
        );
        let mut other = pair("27.0 (26A100)");
        super::borrow_earlier(&mut other);
        assert!(
            other[0].models[0].tasks_omlx.is_none(),
            "a Mac on another macOS lends nothing"
        );
    }

    /// A run split into a file a server (`backends/metal/scripts/split_run.py`) joins back into
    /// the same run: scratchy's fields from its file, the rival's from its own.
    #[test]
    fn a_runs_tree_files_join_back_into_the_run() {
        let whole: serde_json::Value =
            serde_json::from_str(&fixture_text(REQUESTS_FIXTURE)).unwrap();
        let (mut scratchy, mut omlx) = (whole.clone(), whole.clone());
        let model = |p: &mut serde_json::Value| p["models"][0].as_object_mut().unwrap().clone();
        let mut ours = model(&mut scratchy);
        ours.remove("tasks_omlx");
        scratchy["models"] = serde_json::json!([ours]);
        let theirs = model(&mut omlx);
        omlx["models"] = serde_json::json!([{
            "stem": theirs["stem"], "model_id": theirs["model_id"], "built": theirs["built"],
            "tasks_omlx": theirs["tasks_omlx"],
        }]);
        omlx["config"]["rivals_only"] = true.into();
        let joined = super::join(vec![omlx, scratchy]);
        assert_eq!(joined["config"]["rivals_only"], false);
        assert_eq!(
            joined["models"][0]["tasks_omlx"],
            whole["models"][0]["tasks_omlx"]
        );
        assert_eq!(joined["models"][0]["tasks"], whole["models"][0]["tasks"]);
        let run: Run = serde_json::from_value(joined).unwrap();
        assert!(
            !run.config.rivals_only
                && !super::numbers::Engine::Omlx
                    .tasks(&run.models[0])
                    .is_empty()
        );
    }

    /// Drawn against an oMLX setup, a model that ran it has it as its rival; one that did not keeps
    /// its own.
    #[test]
    fn against_a_setup_makes_it_the_rival_where_it_ran() {
        use super::numbers::Engine;
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &runs[0].models[0];
        assert_eq!(
            super::tasks::rival_of(m, "rag").map(Engine::key),
            Some("omlx")
        );
        let untouched = super::against(&runs, Engine::OmlxSpec);
        let m = &untouched[0].models[0];
        assert_eq!(
            super::tasks::rival_of(m, "rag").map(Engine::key),
            Some("omlx")
        );
        runs[0].models[0].tasks_omlx_spec = runs[0].models[0].tasks_omlx.clone();
        let spec = super::against(&runs, Engine::OmlxSpec);
        let m = &spec[0].models[0];
        assert_eq!(
            super::tasks::rival_of(m, "rag").map(Engine::key),
            Some("omlx_spec")
        );
        assert!(
            Engine::Omlx.tasks(m).iter().all(|c| c.workload != "rag"),
            "oMLX's own rag cells are left out of that view"
        );
    }

    /// A borrowed rival says where it came from wherever it is drawn: in the summary's label, and
    /// beside the pair's charts and curves, not in the detail table alone.
    #[test]
    fn a_borrowed_rival_says_which_run_it_came_from() {
        let mut two = fixtures(&[REQUESTS_FIXTURE, REQUESTS_FIXTURE]).into_iter();
        let mut full = two.next().unwrap();
        full.generated_utc =
            serde_json::from_value(serde_json::json!("2026-10-29T00:00:00Z")).unwrap();
        let mut quick = two.next().unwrap();
        quick.generated_utc =
            serde_json::from_value(serde_json::json!("2026-11-02T00:00:00Z")).unwrap();
        // The quick run measured scratchy alone: its oMLX cells are the full run's, lent.
        quick.models[0].tasks_omlx = None;
        let mut runs = vec![full, quick];
        super::borrow_earlier(&mut runs);
        let lent =
            (runs[1].models[0].tasks_omlx.iter().flatten()).any(|c| c.borrowed_from.is_some());
        assert!(lent, "the quick run borrowed the full run's oMLX cells");
        // Prompt counts on both runs' RAG cells, so the summary has buckets to draw.
        for m in runs.iter_mut().map(|r| &mut r.models[0]) {
            for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
                .into_iter()
                .flatten()
            {
                for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                    let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                    c.prompt_tokens = Some(vec![Some(3200); n]);
                    scored(c);
                }
            }
        }
        let machines = super::index(&runs[1..]);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            html.contains("Rival</span><span>oMLX<"),
            "the summary names the rival"
        );
        // The page escapes the apostrophe.
        assert!(
            html.contains("oMLX&#39;s numbers here are from its 10-29 run"),
            "the pair says it"
        );
    }

    /// A model run more than once on a machine names its previous run here, and what differs
    /// from it besides the code. How scratchy moved between runs is the Over time tab's: no table of
    /// its runs in the detail, and no line for the previous run on its curves. The M3 Pro's two
    /// published grid runs of gpt-oss-20b, 10-29 and 11-03.
    #[test]
    fn a_model_run_twice_shows_its_before_and_after() {
        let runs = fixtures(&[
            "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json",
            "apple-m3-pro-2026-10-27T031941Z-f9739363.json",
        ]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        assert!(
            !html.contains("Runs of this model"),
            "no runs table in the detail"
        );
        assert!(
            html.contains("Previous run here"),
            "the previous run is named"
        );
        assert!(
            !html.contains("scratchy, previous"),
            "no previous run's line on the curves"
        );
    }

    /// A workload the page does not know yet keeps its own section and nav link, under its own
    /// name: two of them never collapse into one.
    #[test]
    fn a_workload_the_page_does_not_know_keeps_its_own_section() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        for (cells, to) in [(
            runs[0].models[0].tasks.as_mut().unwrap(),
            ["new-one", "new-two"],
        )] {
            for c in cells.iter_mut() {
                if c.workload == "rag" {
                    c.workload = to[0].into();
                } else if c.workload == "sharegpt" {
                    c.workload = to[1].into();
                }
            }
        }
        let machines = super::index(&runs);
        let shown = super::datasets::shown(&machines, &machines);
        assert!(
            shown.contains(&"new-one") && shown.contains(&"new-two"),
            "{shown:?}"
        );
        let html = render(super::datasets::section(
            "new-two",
            &machines,
            &machines,
            &[],
        ));
        assert!(html.contains("id=\"new-two\""), "its own section");
    }

    /// A dataset's summary is set against the engine its pair is, the first that measured that
    /// dataset: not one that measured only another.
    #[test]
    fn a_datasets_summary_uses_the_pairs_rival() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        // oMLX TurboQuant, ahead of oMLX among the rivals, measured sharegpt only.
        let m = &mut runs[0].models[0];
        let sharegpt: Vec<_> = (m.tasks_omlx.iter().flatten())
            .filter(|c| c.workload == "sharegpt")
            .cloned()
            .collect();
        m.tasks_omlx_tq = Some(sharegpt);
        let m = &runs[0].models[0];
        let pair = super::tasks::rival_of(m, "rag").expect("a rag rival");
        assert_eq!(pair.label(), "oMLX", "not TurboQuant, which ran no rag");
    }

    /// A dataset's summary is the random-token map's look: per machine a row each for prefill
    /// and decode at 1 user and end-to-end time at each users count above it (P, D, 2u, 4u), a
    /// column per model under its class, each square scratchy's median against the rival's over
    /// all of the cell's requests. Read where the run kept its prompt counts.
    #[test]
    fn a_datasets_summary_is_the_grid_maps_look_by_prompt_length() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        // The fixture is from before cells kept prompt counts: give its RAG cells some, two
        // requests in the 2.55k+ bucket and the rest in 2.85k+.
        let m = &mut runs[0].models[0];
        for cells in [m.tasks.as_mut(), m.tasks_omlx.as_mut()]
            .into_iter()
            .flatten()
        {
            for c in cells.iter_mut().filter(|c| c.workload == "rag") {
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(
                    (0..n)
                        .map(|i| Some(if i < 2 { 2700 } else { 3200 }))
                        .collect(),
                );
                c.tpots_ms = Some(vec![Some(20.0); n]);
                scored(c);
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        // A map a scale, EDP per right answer and Raw Performance, a tab each, each its own ratio scale.
        for scale in ["edp-per-right-answer", "raw-performance"] {
            assert!(
                html.contains(&format!("id=\"rag-summary-{scale}-scale\"")),
                "its own ratio scale: {scale}"
            );
            assert!(
                html.contains(&format!("target=\"rag-summary-{scale}\"")),
                "a switch to {scale}"
            );
        }
        // The rows the random-token map has, for this machine's users counts.
        for row in [">P<", ">D<", ">2u<", ">4u<"] {
            assert!(html.contains(row), "no {row} row");
        }
        // The model's class, and under it the model, as the random-token map has them.
        assert!(
            html.contains(">Sliding window<"),
            "the class over its model"
        );
        assert!(html.contains(">gpt-oss-20b<"), "the model under its class");
        // A column a bucket under its model, the random-token map's four.
        for b in super::buckets::MUSIQUE {
            let label = b.0.replace('<', "&#60;");
            assert!(html.contains(&format!(">{label}<")), "no {} column", b.0);
        }
        // Squares of the grid's size: 4 rows by 4 buckets for its one model, in each of the two maps.
        let squares = html.matches("width: 2.25rem; height: 2.25rem").count();
        assert_eq!(squares, 2 * 4 * 4);
        assert!(
            html.contains("in favor of") && html.contains(">scratchy</span>"),
            "a ratio against its rival"
        );
        assert!(
            html.contains("Workload</span><span>2.85k+ @"),
            "its bucket in its tooltip"
        );
        // And each side's accuracy there, so a thin square says it is thin.
        assert!(
            html.contains("#6929c4, #8a3ffc); color: #fff\">100%</span>")
                && html.contains("#005d5d, #007d79); color: #fff\">100%</span>"),
            "the 2.55k+ bucket's two a side, both right"
        );
        // A bucket neither engine sent a request to says so, not that one side has no timing.
        assert!(html.contains("no requests this long"), "the <2.3k bucket");
        assert!(!html.contains("no timing on one side"));
    }

    /// A summary square with no ratio says which engine it is missing: one that sent no request
    /// that long, or one whose requests that long kept no timing.
    #[test]
    fn a_summary_square_names_the_side_with_no_timing() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        // scratchy's RAG requests all at 2,400 prompt tokens; oMLX's all at 3,200.
        for (cells, len) in [(m.tasks.as_mut(), 2400), (m.tasks_omlx.as_mut(), 3200)] {
            for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                c.prompt_tokens = Some(vec![Some(len); n]);
                c.tpots_ms = Some(vec![Some(20.0); n]);
                scored(c);
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("oMLX sent no request this long"), "2.3k+");
        let ours = html.contains("scratchy sent no request this long");
        assert!(ours, "2.85k+");
        // Requests that long, none of whose decode was timed: a one-token answer has no TPOT.
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        let both = [m.tasks.as_mut(), m.tasks_omlx.as_mut()];
        for c in both.into_iter().flatten().flatten() {
            let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
            if c.workload == "rag" {
                c.prompt_tokens = Some(vec![Some(3200); n]);
                c.tpots_ms = Some(vec![Some(20.0); n]);
                scored(c);
            }
        }
        let omlx = m.tasks_omlx.iter_mut().flatten();
        for c in omlx.filter(|c| c.workload == "rag" && c.conc == 1) {
            c.tpots_ms = Some(vec![None; c.ttfts_ms.as_ref().map_or(0, Vec::len)]);
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("oMLX timed none of its"), "decode at 2.85k+");
    }

    /// A run from before cells kept prompt counts has no buckets to draw: its summary says so,
    /// rather than drawing a map of empty squares.
    #[test]
    fn a_summary_of_runs_without_prompt_counts_says_so() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains("by prompt length from runs that kept each request"));
        assert_eq!(html.matches("width: 2.25rem; height: 2.25rem").count(), 0);
    }

    /// A dataset's accuracy cell is no dataset of its own: the page lists no section for it. Its
    /// result is a row of MuSiQue's detail table, not a line or a box under the summary map.
    #[test]
    fn the_accuracy_cell_is_musiques_not_a_section() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        let cell = |acc: f64| -> super::data::TaskCell {
            serde_json::from_value(serde_json::json!({"workload": "rag-accuracy", "conc": 4,
                "completed": 400, "num_tasks": 400, "accuracy": acc,
                "capped_answers": 0, "median_ttft_ms": 4000.0}))
            .unwrap()
        };
        m.tasks.as_mut().unwrap().push(cell(0.48));
        m.tasks_omlx.as_mut().unwrap().push(cell(0.45));
        let machines = super::index(&runs);
        let shown = super::datasets::shown(&machines, &machines);
        assert!(!shown.contains(&"rag-accuracy"), "{shown:?}");
        assert!(shown.contains(&"rag"));
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            !html.contains("Accuracy, 400 tasks at 4 users"),
            "no accuracy line under the map"
        );
        assert!(
            html.contains(">MuSiQue, scored<"),
            "its row in the timing table"
        );
        // The accuracy view spreads the summary map's squares, and the accuracy cell is none of
        // them: with the map's cells timed, there is no box to draw.
        assert!(
            !html.contains("<strong>MuSiQue accuracy</strong>"),
            "no box from the accuracy cell"
        );
    }

    /// MuSiQue's 1-user cell answers on its own, for the decode it times; above 1 user its
    /// answers are forced (#1208). Each row says which, the section is plain "MuSiQue", and only
    /// the 1-user cell's scored answers are a square of the accuracy box: a forced cell's are not.
    #[test]
    fn musiques_one_user_cell_is_named_natural_and_its_square_alone_is_scored() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let tasks = runs[0].models[0].tasks.as_mut().unwrap();
        for c in tasks
            .iter_mut()
            .filter(|c| c.workload == "rag" && c.conc == 1)
        {
            c.accuracy = Some(0.375);
            c.num_tasks = Some(8);
            score(c, |k| k < 3);
        }
        tasks.push(
            serde_json::from_value(serde_json::json!({
                "workload": "rag-accuracy", "conc": 4, "completed": 400, "num_tasks": 400,
                "accuracy": 0.48, "capped_answers": 0,
                "median_ttft_ms": 4000.0,
            }))
            .unwrap(),
        );
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            html.contains(">MuSiQue, natural answers<"),
            "the 1-user row"
        );
        assert!(html.contains(">MuSiQue, timed<"), "the rows above 1 user");
        assert!(
            !html.contains("MuSiQue, timed multi-document"),
            "the section is MuSiQue's, not its timed cells'"
        );
        // Its 3 of 8 right is the one square: the timed rows above 1 user are none.
        assert!(
            html.contains("<strong>38%</strong> (38–38%)"),
            "the 1-user cell's square alone"
        );
    }

    /// MuSiQue's accuracy cell keeps its timings as a row of the detail table, beside the cells
    /// at each users count, and its requests' energy, right answers and wrong, in what they cost.
    #[test]
    fn musiques_accuracy_cell_is_a_row_of_its_table() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let cell: super::data::TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag-accuracy", "conc": 4, "completed": 400, "num_tasks": 400,
            "accuracy": 0.48, "capped_answers": 0,
            "median_ttft_ms": 4000.0, "median_e2el_ms": 7500.0, "mean_output_tokens": 23.0,
            "accuracy_by_group": {"2": 0.53, "3": 0.46, "4": 0.38},
            "task_right": [true, false, false, false], "task_joules": [20.0, 30.0, 25.0, 900.0],
        }))
        .unwrap();
        runs[0].models[0].tasks.as_mut().unwrap().push(cell);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(html.contains(">MuSiQue, scored<"), "its timings' own row");
        assert!(
            html.contains(">MuSiQue, timed<"),
            "a timed row named for what it is"
        );
        // Its requests' joules are what its answers cost, right and wrong apart; each outcome
        // says what it is.
        assert!(html.contains("What answers cost"), "the energy boxes");
        assert!(html.contains(">right answers<") && html.contains(">wrong answers<"));
        assert!(!html.contains(">right<"), "an outcome read as a direction");
    }

    /// A dataset's section is three tabs (Summary, Latency distributions, Over time), each its own
    /// panel, under the machine and model strips; the detail of the chosen pair is below the tabs,
    /// always shown, not a tab of its own.
    #[test]
    fn a_datasets_section_is_three_tabs_and_the_detail_below() {
        let runs = fixtures(&[REQUESTS_FIXTURE]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        let at = |s: &str| html.find(s).unwrap_or_else(|| panic!("no {s}"));
        let tab = |t: &str| at(&format!("target=\"rag-{}\"", super::slug(t)));
        assert!(tab("Summary") < tab("Latency distributions"));
        assert!(tab("Latency distributions") < tab("Over time"));
        assert!(
            !html.contains("target=\"rag-detail\""),
            "the detail is no tab"
        );
        // The latency tab chooses its own machine and model, inside it, as main's does.
        let latency = at("id=\"rag-latency-distributions\" data-panel");
        let over_time = at("id=\"rag-over-time\" data-panel");
        let picker = at("id=\"rag-latency-machines\"");
        assert!(
            latency < picker && picker < over_time,
            "the latency tab's own buttons"
        );
        assert!(at("id=\"rag-latency-models\"") < over_time);
        assert!(latency < at(" versus ") && at(" versus ") < over_time);
        // The detail below the tabs, its own buttons over it.
        let detail = at("id=\"rag-detail-machines\"");
        assert!(over_time < detail && detail < at("data-pair=\"rag-detail\""));
    }

    /// Every machine and model class of the lineup gets a button, in both the latency tab and the
    /// detail, as main's latency tab has them: one with nothing measured yet says so.
    #[test]
    fn every_machine_and_class_has_a_button_though_it_ran_nothing() {
        let runs = fixtures(&[
            REQUESTS_FIXTURE,
            "apple-m4-max-2026-10-13T221900Z-2683d8c3.json",
            "apple-m5-max-2026-10-14T111352Z-987b06a2.json",
        ]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        for which in ["latency", "detail"] {
            for chip in ["apple-m3-pro", "apple-m4-max", "apple-m5-max"] {
                assert!(
                    html.contains(&format!("value=\"rag-{which}-machine-{chip}\"")),
                    "no {chip} in the {which} buttons"
                );
            }
            for class in ["sliding-window", "mamba-2", "gated-deltanet", "dense"] {
                assert!(
                    html.contains(&format!("value=\"rag-{which}-model-{class}\"")),
                    "no {class} in the {which} buttons"
                );
            }
        }
        // The M4 Max ran no MuSiQue: its pair says so.
        assert!(html.contains("not run yet"));
        // Each button names the model it shows, not its class: gpt-oss-20b, not Sliding window.
        assert!(
            html.contains(">gpt-oss-20b</cds-tab>"),
            "a button named for its model"
        );
        assert!(
            !html.contains(">Sliding window</cds-tab>"),
            "a class name on a button"
        );
        // The script finds the pairs it hides and shows: every pair carries the attribute it
        // looks for, so choosing a button shows the pair it names and no other.
        for which in ["latency", "detail"] {
            // The script's selector, as the page writes it inside its script tag.
            let selector = format!("[data-pair=\"rag-{which}\"]");
            assert!(
                html.contains(&selector),
                "the {which} script looks for {selector}"
            );
            let attribute = format!("\" data-pair=\"rag-{which}\"");
            assert_eq!(
                html.matches(&attribute).count(),
                3 * 4,
                "every {which} pair carries it"
            );
        }
        assert!(
            !html.contains("data-{which}"),
            "an attribute name left unformatted"
        );
    }

    #[test]
    fn a_page_of_random_token_runs_only_still_draws() {
        let runs = fixtures(&["apple-m3-pro-2026-10-27T031941Z-f9739363.json"]);
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        let at = |s: &str| html.find(s).unwrap_or_else(|| panic!("no {s}"));
        assert!(at("Random tokens") < at("Summary"));
        assert!(at("Summary") < at("Latency distributions"));
        assert!(html.contains("Apple M3 Pro"));
        // The model detail: the grid's maps and the users curves, per model.
        assert!(html.contains("gpt-oss-20b on Apple M3 Pro"));
    }

    #[test]
    fn a_run_with_grid_and_dataset_cells_draws_each_from_its_own() {
        // One run with both kinds: no fixture has both, so the grid-only run's gpt-oss-20b
        // scaling joins REQUESTS_FIXTURE's gpt-oss-20b here.
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let grid = fixtures(&["apple-m3-pro-2026-10-27T031941Z-f9739363.json"]);
        let from = (grid[0].models.iter())
            .find(|m| m.stem == "gpt-oss-20b")
            .expect("gpt-oss in the grid run");
        runs[0].models[0].scaling = from.scaling.clone();
        let machines = super::index(&runs);
        assert_eq!(
            super::datasets::shown(&machines, &machines).last(),
            Some(&super::datasets::RANDOM)
        );
        let random = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        let rag = render(super::datasets::section("rag", &machines, &machines, &[]));
        // Each section drew, from its own cells.
        assert!(
            random.contains("Random tokens") && random.contains("4096"),
            "the grid's section drew"
        );
        assert!(
            rag.contains("multi-document QA, MuSiQue"),
            "the dataset's section drew"
        );
        assert!(
            !random.contains("MuSiQue"),
            "the grid's section reads no dataset"
        );
        assert!(
            !rag.contains("4096"),
            "a dataset's section reads no grid shape"
        );
    }

    #[test]
    fn a_cells_requests_read_per_repeat_and_untimed_ones_drop_out() {
        use super::data::{Cell, RequestTiming};
        let c: Cell = serde_json::from_value(serde_json::json!({
            "axis": "grid", "rung": "1024x64", "conc": 2,
            "median_ttft_ms": 900.0, "median_tpot_ms": 20.0, "output_throughput": 50.0,
            "completed": 4, "unstreamed_requests": 1,
            "requests": {"rep": [0, 0, 1, 1], "ttft_ms": [100.0, 200.0, 300.0, null],
                         "tpot_ms": [15.0, 16.0, 17.0, null], "e2el_ms": [1.0, 2.0, 3.0, 4.0],
                         "output_tokens": [64, 64, 64, 64]},
        }))
        .unwrap();
        let rs = c.requests.as_ref().unwrap();
        let ttft: Vec<_> = rs.of(RequestTiming::Ttft).collect();
        assert_eq!(
            ttft,
            [
                (0, Some(100.0)),
                (0, Some(200.0)),
                (1, Some(300.0)),
                (1, None)
            ]
        );
        let mut timed: Vec<f64> = ttft.iter().filter_map(|(_, v)| *v).collect();
        timed.sort_by(f64::total_cmp);
        assert_eq!(super::quantile(&timed, 50.0), Some(200.0));
        assert_eq!(super::quantile(&timed, 25.0), Some(150.0));
        assert_eq!(super::quantile(&[], 50.0), None);
        // A run from before the run file kept requests reads as none.
        let old: Cell = serde_json::from_value(serde_json::json!({
            "axis": "grid", "rung": "1024x64", "conc": 2, "median_ttft_ms": 900.0,
            "median_tpot_ms": 20.0, "output_throughput": 50.0, "completed": 4,
            "unstreamed_requests": 0,
        }))
        .unwrap();
        assert!(old.requests.is_none());
    }

    use super::{Run, slug};

    /// The runs the tests read: copies of published runs, trimmed, that no data PR touches.
    pub(super) const FIXTURES: &str = "tests/fixtures/metal";

    /// A model's own grid section maps its energy beside prefill and decode, joules an output
    /// token at 1 user; the overview keeps its three.
    #[test]
    fn a_models_grid_maps_its_energy_and_the_overview_does_not() {
        let names: Vec<&str> = super::MODEL_GRID_METRICS.iter().map(|gm| gm.name).collect();
        assert_eq!(names, ["Prefill", "Decode", "End-to-end Latency", "Energy"]);
        let energy = super::MODEL_GRID_METRICS[3];
        assert!(matches!(energy.metric, super::numbers::Metric::Energy));
        assert!(matches!(energy.load, super::Load::Alone));
        assert!(energy.about.contains("not DRAM"), "what the counters cover");
        assert!(super::GRID_METRICS.iter().all(|gm| gm.name != "Energy"));
    }

    /// A grid measures a metric where scratchy has it in any cell: energy only from a run whose
    /// cells kept it, so a run from before draws no empty energy map.
    #[test]
    fn a_grid_draws_its_energy_only_where_its_run_kept_it() {
        let name = "apple-m3-pro-2026-10-27T031941Z-f9739363.json";
        let text = fixture_text(name);
        let run: Run = serde_json::from_str(&text).unwrap();
        let m = &run.models[0];
        let g = super::ShapeGrid::of(m, &run, super::Slice::Answer(64)).expect("a map");
        assert!(g.measures(super::numbers::Metric::Ttft));
        assert!(
            !g.measures(super::numbers::Metric::Energy),
            "no energy kept"
        );
        // The same run, its cells with their energy.
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for c in v["models"][0]["scaling"].as_array_mut().unwrap() {
            c["energy"] = serde_json::json!({"soc_j": 100.0, "window_s": 10.0,
                "j_per_request": 2.0, "j_per_output_token": 0.03});
        }
        let run: Run = serde_json::from_value(v).unwrap();
        let g = super::ShapeGrid::of(&run.models[0], &run, super::Slice::Answer(64)).unwrap();
        assert!(g.measures(super::numbers::Metric::Energy));
    }

    /// A later run of scratchy alone, without the frozen rung, shows the engines and the frozen
    /// launches of the run before it, each marked with that run's time, and only its own scratchy
    /// cells and cold and warm launches.
    #[test]
    fn a_run_of_scratchy_alone_keeps_the_last_engines_and_frozen_launches() {
        use super::data::{BORROWED_FROZEN, Run, Scenario};
        use super::numbers::Engine;
        let name = "apple-m5-max-2026-10-14T111352Z-987b06a2.json";
        let text = fixture_text(name);
        let mut later: serde_json::Value = serde_json::from_str(&text).unwrap();
        later["generated_utc"] = "2026-10-21T12:00:00Z".into();
        for m in later["models"].as_array_mut().unwrap() {
            let m = m.as_object_mut().unwrap();
            m.retain(|k, _| !(k.starts_with("scaling_omlx") || k.starts_with("cache_ladder_omlx")));
            m["cache_ladder"]
                .as_array_mut()
                .unwrap()
                .retain(|r| r["scenario"] != "frozen");
            m["scaling"].as_array_mut().unwrap().truncate(3);
        }
        let earlier: Run = serde_json::from_str(&text).unwrap();
        let later: Run = serde_json::from_value(later).unwrap();
        let mut runs = vec![later, earlier];
        super::borrow_earlier(&mut runs);
        let [later, earlier] = &runs[..] else {
            unreachable!()
        };
        for (new, old) in later.models.iter().zip(&earlier.models) {
            let from = old.borrowed.is_empty().then_some(&earlier.generated_utc);
            for e in [Engine::OmlxTq, Engine::Omlx] {
                assert_eq!(
                    e.cells(new).len(),
                    e.cells(old).len(),
                    "{} {}",
                    new.stem,
                    e.key()
                );
                assert_eq!(new.borrowed.get(e.key()), from);
            }
            let frozen = |m: &super::data::Model| {
                (Engine::Scratchy.ladder(m).iter())
                    .filter(|r| r.scenario == Scenario::Frozen)
                    .count()
            };
            assert_eq!(frozen(new), frozen(old));
            assert_eq!(new.borrowed.get(BORROWED_FROZEN), from);
            // scratchy's own cells are the later run's three, never the earlier run's.
            assert_eq!(Engine::Scratchy.cells(new).len(), 3);
            assert!(
                old.borrowed.is_empty(),
                "{}: the earlier run measured its own",
                old.stem
            );
        }
    }

    /// An engine measured at another shape (here, a run with other prompt lengths) is not
    /// carried into a later run: its cells are other cells. scratchy's frozen launches still are.
    #[test]
    fn an_engine_measured_at_another_shape_is_not_carried() {
        use super::data::{BORROWED_FROZEN, Run};
        use super::numbers::Engine;
        let name = "apple-m5-max-2026-10-14T111352Z-987b06a2.json";
        let text = fixture_text(name);
        let mut later: serde_json::Value = serde_json::from_str(&text).unwrap();
        later["generated_utc"] = "2026-10-21T12:00:00Z".into();
        later["config"]["scaling"]["grid_input"] = serde_json::json!([128, 1024, 4096, 32768]);
        for m in later["models"].as_array_mut().unwrap() {
            let m = m.as_object_mut().unwrap();
            m.retain(|k, _| !(k.starts_with("scaling_omlx") || k.starts_with("cache_ladder_omlx")));
            m["cache_ladder"]
                .as_array_mut()
                .unwrap()
                .retain(|r| r["scenario"] != "frozen");
        }
        let earlier: Run = serde_json::from_str(&text).unwrap();
        let later: Run = serde_json::from_value(later).unwrap();
        let mut runs = vec![later, earlier];
        super::borrow_earlier(&mut runs);
        for m in &runs[0].models {
            for e in [Engine::OmlxTq, Engine::Omlx] {
                assert!(e.cells(m).is_empty(), "{} {}", m.stem, e.key());
                assert!(!m.borrowed.contains_key(e.key()));
            }
            assert!(m.borrowed.contains_key(BORROWED_FROZEN), "{}", m.stem);
        }
    }

    /// A quick run after a full run borrows the full run's engines: the quick run's 64-token
    /// answers are the full run's users × prompt map, and the full run's 512- and 2048-token
    /// answers ran at 1 user only, so they are not cells the quick run compares.
    /// A rival's MuSiQue cells are borrowed only from a run that drew its tasks the same way: a
    /// run that samples all of MuSiQue's hops does not take an older run's 2-hop RAG cells as its
    /// rival's. Its other workloads' tasks did not change, so their cells are still borrowed.
    #[test]
    fn a_rival_is_not_borrowed_across_a_change_in_sampling() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        let mut full: serde_json::Value = serde_json::from_str(&text).unwrap();
        full["generated_utc"] = "2026-10-24T12:00:00Z".into();
        let ours = full["models"][0]["tasks"].clone();
        full["models"][0]["tasks_omlx_tq"] = ours;
        let load = |v: &serde_json::Value| -> Run { serde_json::from_value(v.clone()).unwrap() };
        let lent = |sample: Option<&str>| -> std::collections::BTreeSet<String> {
            let mut quick: serde_json::Value = serde_json::from_str(&text).unwrap();
            quick["config"]["scaling"]["task_sample"] = serde_json::json!(sample);
            let mut runs = vec![load(&quick), load(&full)];
            super::borrow_earlier(&mut runs);
            (Engine::OmlxTq.tasks(&runs[0].models[0]).iter())
                .map(|c| c.workload.clone())
                .collect()
        };
        let same = lent(None);
        assert!(
            same.contains("rag") && same.contains("sharegpt"),
            "{same:?}"
        );
        let changed = lent(Some("musique-dev-by-hops"));
        assert!(
            !changed.iter().any(|w| super::datasets::sampled(w)),
            "no 2-hop RAG cell as the rival's: {changed:?}"
        );
        assert!(
            changed.contains("sharegpt") && changed.contains("sharegpt-multi-turn"),
            "ShareGPT's tasks did not change: {changed:?}"
        );
    }

    /// An accuracy cell is borrowed only from a run that asked as many of its tasks: a quick
    /// run's 100 are not a full run's 400, though both are sampled the same way. A run sizes it
    /// apart from the others (`accuracy_tasks`), not by its rounds.
    #[test]
    fn an_accuracy_cell_is_borrowed_only_at_its_own_size() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        let with_accuracy = |n: u32, when: &str, rival: bool| -> Run {
            let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
            v["generated_utc"] = when.into();
            v["config"]["scaling"]["accuracy_tasks"] = n.into();
            let cell = serde_json::json!({"workload": "rag-accuracy", "conc": 4, "completed": n,
                "num_tasks": n, "accuracy": 0.5, "median_ttft_ms": 100.0});
            v["models"][0]["tasks"] = serde_json::json!([cell.clone()]);
            if rival {
                v["models"][0]["tasks_omlx_tq"] = serde_json::json!([cell]);
            }
            serde_json::from_value(v).unwrap()
        };
        for (quick, borrowed) in [(400, true), (100, false)] {
            let full = with_accuracy(400, "2026-10-24T12:00:00Z", true);
            let mut runs = vec![with_accuracy(quick, "2026-10-26T12:00:00Z", false), full];
            super::borrow_earlier(&mut runs);
            let lent = !Engine::OmlxTq.tasks(&runs[0].models[0]).is_empty();
            assert_eq!(lent, borrowed, "a run of {quick} against one of 400");
        }
    }

    /// A MuSiQue cell drawn from its share of the dev set (`--task-share`) is borrowed cut to the
    /// head this run's scratchy cell asked: a quick run's tasks are the first of a full run's
    /// share, and the rival's numbers are over those alone. A cell of another share, or one whose
    /// tasks do not start with this run's, is not borrowed.
    #[test]
    fn a_shared_musique_cell_is_borrowed_cut_to_this_runs_head() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        // Request i of a cell: task t<i> (x<i> where `other`), first token at i + 1 ms, right
        // where i is even.
        let cell = |n: usize, share: &str, other: bool| {
            let id = |i: usize| format!("{}{i}", if other { "x" } else { "t" });
            serde_json::json!({"workload": "rag", "conc": 4, "load": "users",
                "completed": n, "failed": 0, "num_tasks": n, "timed_answers": false,
                "accuracy": 0.5, "capped_answers": 0,
                "task_share": share,
                "task_ids": (0..n).map(id).collect::<Vec<_>>(),
                "task_groups": (0..n).map(|i| 2 + (i % 3)).collect::<Vec<_>>(),
                "task_right": (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>(),
                "ttfts_ms": (0..n).map(|i| (i + 1) as f64).collect::<Vec<_>>(),
                "e2els_ms": (0..n).map(|i| (i + 1) as f64 * 10.0).collect::<Vec<_>>(),
                "median_ttft_ms": (n + 1) as f64 / 2.0})
        };
        let run = |when: &str, ours: serde_json::Value, theirs: Option<serde_json::Value>| -> Run {
            let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
            v["generated_utc"] = when.into();
            v["config"]["scaling"]["task_sample"] = "musique-dev-shares".into();
            v["models"][0]["tasks"] = serde_json::json!([ours]);
            if let Some(t) = theirs {
                v["models"][0]["tasks_omlx_tq"] = serde_json::json!([t]);
            }
            serde_json::from_value(v).unwrap()
        };
        let full = || {
            run(
                "2026-11-14T12:00:00Z",
                cell(805, "3/3", false),
                Some(cell(805, "3/3", false)),
            )
        };
        let borrowed = |quick: serde_json::Value| {
            let mut runs = vec![run("2026-11-16T12:00:00Z", quick, None), full()];
            super::borrow_earlier(&mut runs);
            Engine::OmlxTq.tasks(&runs[0].models[0]).first().cloned()
        };
        let lent = borrowed(cell(100, "3/3", false)).expect("the head of the same share");
        assert_eq!(lent.num_tasks, Some(100));
        assert_eq!(
            lent.median_ttft_ms,
            Some(50.5),
            "over its first 100 requests"
        );
        assert_eq!(lent.accuracy, Some(0.5));
        assert!(lent.borrowed_from.is_some());
        assert!(borrowed(cell(100, "2/3", false)).is_none(), "another share");
        assert!(borrowed(cell(100, "3/3", true)).is_none(), "other tasks");
    }

    /// A cell cut to its head: its per-request numbers, medians and accuracy over those requests
    /// alone; its counts of cut-off answers in proportion; what it kept only as a whole, the whole
    /// cell's. No head longer than the cell, or of nothing.
    #[test]
    fn a_cells_head_is_over_its_first_requests() {
        let c: super::data::TaskCell = serde_json::from_value(serde_json::json!({
            "workload": "rag", "conc": 4, "completed": 5, "failed": 1, "num_tasks": 6,
            "capped_answers": 3, "mean_output_tokens": 30.0, "accuracy": 0.5,
            "task_ids": ["a", "b", "c", "d", "e", "f"],
            "task_groups": [2, 2, 3, 3, 4, 4],
            "task_right": [true, false, false, true, true, true],
            "ttfts_ms": [10.0, 20.0, null, 40.0, 50.0, 60.0],
            "e2els_ms": [100.0, 200.0, null, 400.0, 500.0, 600.0],
            "energy": {"soc_j": 600.0, "window_s": 10.0, "j_per_request": 100.0},
        }))
        .unwrap();
        let h = c.head(4).unwrap();
        assert_eq!(
            (h.num_tasks, h.completed, h.failed),
            (Some(4), Some(3), Some(1))
        );
        assert_eq!(
            h.median_ttft_ms,
            Some(20.0),
            "10, 20 and 40: the failed one has none"
        );
        assert_eq!(h.median_e2el_ms, Some(200.0));
        assert_eq!(h.accuracy, Some(0.5), "the failed one counted wrong");
        let by = h.accuracy_by_group.unwrap();
        assert_eq!((by["2"], by["3"]), (Some(0.5), Some(0.5)));
        assert!(!by.contains_key("4"), "none of its tasks in the head");
        assert_eq!(h.capped_answers, Some(2), "3 of 6, in proportion");
        assert_eq!(h.mean_output_tokens, Some(30.0), "the whole cell's");
        assert_eq!(h.energy, c.energy, "the whole cell's");
        assert_eq!(h.task_ids.as_deref().map(<[String]>::len), Some(4));
        assert!(c.head(7).is_none(), "longer than the cell");
        assert!(c.head(0).is_none(), "of nothing");
    }

    /// Every MuSiQue cell drawn from a share of the dev set is timed and scored alike (#994): each
    /// users count is a square of its engine's accuracy box and of the grid under it, and a row
    /// of what its answers cost.
    #[test]
    fn every_shared_musique_cell_is_an_accuracy_row() {
        let mut runs = fixtures(&[REQUESTS_FIXTURE]);
        let m = &mut runs[0].models[0];
        for (cells, base) in [(m.tasks.as_mut(), 0.40), (m.tasks_omlx.as_mut(), 0.30)] {
            for c in cells.into_iter().flatten().filter(|c| c.workload == "rag") {
                let k = match c.conc {
                    1 => 1,
                    2 => 2,
                    _ => 3,
                };
                c.timed_answers = false;
                c.task_share = Some(format!("{k}/3"));
                c.accuracy = Some(base + 0.01 * f64::from(k));
                c.num_tasks = Some(100);
                // A quarter right a share on scratchy (25, 50, 75%), its rival a quarter less.
                let n = c.ttfts_ms.as_ref().map_or(0, Vec::len);
                let rights = n * k as usize / 4 - if base < 0.4 { n / 4 } else { 0 };
                score(c, |j| j < rights);
                c.task_joules = Some(vec![Some(10.0); n]);
            }
        }
        let machines = super::index(&runs);
        let html = render(super::datasets::section("rag", &machines, &machines, &[]));
        assert!(
            html.contains("<strong>50%</strong> (25–75%)"),
            "scratchy's box over its three users counts' squares"
        );
        assert!(html.contains("<strong>25%</strong> (0–50%)"), "its rival's");
        for chip in ["25%", "50%", "75%"] {
            assert!(
                html.contains(&format!("#6929c4, #8a3ffc); color: #fff\">{chip}</span>")),
                "a grid square a users count: {chip}"
            );
        }
        assert!(
            html.contains("Apple M3 Pro, 1 user<"),
            "an energy row a users count"
        );
        assert!(html.contains("Apple M3 Pro, 4 users<"));
    }

    /// A MuSiQue timeline does not join runs that drew its tasks differently: a change of questions
    /// is not a regression. The ShareGPT line's tasks did not change, so it joins them.
    #[test]
    fn a_timeline_starts_again_where_the_sampling_changed() {
        use super::data::Run;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        let two = |sample: Option<&str>| -> Vec<Run> {
            let mut old: serde_json::Value = serde_json::from_str(&text).unwrap();
            old["generated_utc"] = "2026-10-24T12:00:00Z".into();
            let mut new: serde_json::Value = serde_json::from_str(&text).unwrap();
            new["config"]["scaling"]["task_sample"] = serde_json::json!(sample);
            vec![
                serde_json::from_value(old).unwrap(),
                serde_json::from_value(new).unwrap(),
            ]
        };
        let line = |runs: &[Run], dataset: &str| -> bool {
            let entries: Vec<super::Entry> = (runs.iter())
                .map(|run| super::Entry {
                    run,
                    m: &run.models[0],
                })
                .collect();
            super::task_timeline(&entries, dataset).is_some()
        };
        assert!(line(&two(None), "rag"), "one sampling, one line");
        assert!(
            !line(&two(Some("musique-dev-by-hops")), "rag"),
            "one run since"
        );
        // ShareGPT's tasks did not change, so its line runs on.
        assert!(line(&two(Some("musique-dev-by-hops")), "sharegpt"));
    }

    #[test]
    fn a_quick_runs_dataset_cells_borrow_the_rival_under_the_same_task_cap() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        // An earlier run that timed oMLX TurboQuant on the same workloads (its cells stand in for
        // a full run's: the rule does not look at the numbers).
        let mut full: serde_json::Value = serde_json::from_str(&text).unwrap();
        full["generated_utc"] = "2026-10-24T12:00:00Z".into();
        let ours = full["models"][0]["tasks"].clone();
        full["models"][0]["tasks_omlx_tq"] = ours;
        let quick: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut other_cap = quick.clone();
        other_cap["config"]["scaling"]["task_max_prompt"] = 4096.into();
        let load = |v: &serde_json::Value| -> Run { serde_json::from_value(v.clone()).unwrap() };

        let mut runs = vec![load(&quick), load(&full)];
        super::borrow_earlier(&mut runs);
        let lent = Engine::OmlxTq.tasks(&runs[0].models[0]);
        assert!(
            !lent.is_empty(),
            "the quick run takes the full run's oMLX cells"
        );
        assert!(
            lent.iter()
                .all(|c| c.borrowed_from.as_ref().unwrap().month_day() == "10-24")
        );
        assert!(
            Engine::OmlxTq
                .tasks(&runs[1].models[0])
                .iter()
                .all(|c| c.borrowed_from.is_none()),
            "the full run's own cells are not tagged"
        );

        let mut runs = vec![load(&other_cap), load(&full)];
        super::borrow_earlier(&mut runs);
        assert!(
            Engine::OmlxTq.tasks(&runs[0].models[0]).is_empty(),
            "another task cap means other tasks"
        );

        // A run of more rounds sends more tasks at more users: at 8 rounds a 2-user cell sends 16
        // where the quick run's sends 8, so only the 1-user cells (8 both ways) are the same.
        let mut more_rounds = full.clone();
        more_rounds["config"]["scaling"]["min_rounds_per_cell"] = 8.into();
        let mut runs = vec![load(&quick), load(&more_rounds)];
        super::borrow_earlier(&mut runs);
        let users: std::collections::BTreeSet<u32> = (Engine::OmlxTq.tasks(&runs[0].models[0]))
            .iter()
            .map(|c| c.conc)
            .collect();
        assert_eq!(users, [1].into(), "only the cells of as many tasks");

        // A run that does not say how it sized its cells lends none.
        let mut unsized_run = full.clone();
        unsized_run["config"]["scaling"]
            .as_object_mut()
            .unwrap()
            .remove("min_rounds_per_cell");
        let mut runs = vec![load(&quick), load(&unsized_run)];
        super::borrow_earlier(&mut runs);
        assert!(Engine::OmlxTq.tasks(&runs[0].models[0]).is_empty());
    }

    /// Open-loop cells (`--open-loop`) are neither lent nor borrowed. Their key is a rate step, and
    /// a step is another rate in a quick run and a full one (0.5× against 0.25× at step 1), set
    /// from its own run's scratchy base: a quick open-loop run borrows no rival, and a stacked run
    /// still borrows from the stacked run before an open-loop one.
    #[test]
    fn open_loop_cells_are_neither_lent_nor_borrowed() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-25T150928Z-1bf86114.json";
        let text = fixture_text(name);
        let stacked: serde_json::Value = serde_json::from_str(&text).unwrap();
        // The same cells, as an open-loop run records them: each a rate step.
        let open = |v: &serde_json::Value, when: &str| {
            let mut v = v.clone();
            v["generated_utc"] = when.into();
            for c in v["models"][0]["tasks"].as_array_mut().unwrap() {
                c["load"] = "rate".into();
                c["request_rate"] = 0.2.into();
            }
            v
        };
        let with_rival = |v: &serde_json::Value, when: &str| {
            let mut v = v.clone();
            v["generated_utc"] = when.into();
            let ours = v["models"][0]["tasks"].clone();
            v["models"][0]["tasks_omlx_tq"] = ours;
            v
        };
        let load = |v: &serde_json::Value| -> Run { serde_json::from_value(v.clone()).unwrap() };

        let full_open = with_rival(
            &open(&stacked, "2026-10-24T12:00:00Z"),
            "2026-10-24T12:00:00Z",
        );
        let quick_open = open(&stacked, "2026-10-25T12:00:00Z");
        let mut runs = vec![load(&quick_open), load(&full_open)];
        super::borrow_earlier(&mut runs);
        assert!(
            Engine::OmlxTq.tasks(&runs[0].models[0]).is_empty(),
            "an open-loop run borrows no rival"
        );

        // A stacked full run, then an open-loop full run: a later stacked quick run borrows the
        // stacked one's cells, past the open-loop run's.
        let full_stacked = with_rival(&stacked, "2026-10-23T12:00:00Z");
        let quick_stacked = {
            let mut v = stacked.clone();
            v["generated_utc"] = "2026-10-25T12:00:00Z".into();
            v
        };
        let mut runs = vec![load(&quick_stacked), load(&full_open), load(&full_stacked)];
        super::borrow_earlier(&mut runs);
        let lent = Engine::OmlxTq.tasks(&runs[0].models[0]);
        assert!(!lent.is_empty(), "the stacked run's cells are lent");
        assert!(
            lent.iter()
                .all(|c| c.load.is_none()
                    && c.borrowed_from.as_ref().unwrap().month_day() == "10-23"),
            "from the stacked run, not the open-loop one"
        );
    }

    /// A cell's task count, as the matrix sizes it: users × rounds, at least the fewest; a quarter
    /// in conversations of four turns, at least 2.
    #[test]
    fn a_cells_task_count_is_the_matrix_s() {
        let quick = super::data::TaskSizing {
            rounds: 2,
            min_tasks: 8,
        };
        let full = super::data::TaskSizing {
            rounds: 4,
            min_tasks: 8,
        };
        assert_eq!(quick.count("rag", 1), 8);
        assert_eq!(quick.count("rag", 4), 8);
        assert_eq!(full.count("rag", 4), 16, "Nick's case: 16 against 8");
        assert_eq!(quick.count("sharegpt-multi-turn", 2), 2);
        assert_eq!(full.count("sharegpt-multi-turn", 16), 16);
    }

    /// Two runs that ran a workload at 1 user give it a timeline; the random grid's timelines are
    /// built as before, beside it.
    #[test]
    fn dataset_runs_give_their_workloads_a_timeline() {
        use super::data::Run;
        let read = |name: &str| -> Run { serde_json::from_str(&fixture_text(name)).unwrap() };
        let runs = vec![
            read("apple-m3-pro-2026-10-25T150928Z-1bf86114.json"),
            read("apple-m3-pro-2026-10-26T043309Z-2a9661c3.json"),
        ];
        let machines = super::index(&runs);
        let (_, entries) = (machines["Apple M3 Pro"].models.iter())
            .find(|(s, _)| *s == "granite-4.2-8b")
            .expect("granite ran");
        // Both runs ran sharegpt and rag: a timeline each; a workload neither ran, none.
        assert!(super::task_timeline(entries, "sharegpt").is_some());
        assert!(super::task_timeline(entries, "rag").is_some());
        assert!(super::task_timeline(entries, "longbench").is_none());
        assert!(
            super::task_timeline(&entries[..1], "sharegpt").is_none(),
            "one run is no line"
        );
    }

    #[test]
    fn a_quick_run_after_a_full_run_borrows_its_engines() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json";
        let text = fixture_text(name);
        let mut quick: serde_json::Value = serde_json::from_str(&text).unwrap();
        quick["generated_utc"] = "2026-10-22T12:00:00Z".into();
        quick["config"]["scaling"]["grid_output"] = serde_json::json!([64]);
        for m in quick["models"].as_array_mut().unwrap() {
            let m = m.as_object_mut().unwrap();
            m.retain(|k, _| !(k.starts_with("scaling_omlx") || k.starts_with("cache_ladder_omlx")));
        }
        let full: Run = serde_json::from_str(&text).unwrap();
        let quick: Run = serde_json::from_value(quick).unwrap();
        let mut runs = vec![quick, full];
        super::borrow_earlier(&mut runs);
        let [quick, full] = &runs[..] else {
            unreachable!()
        };
        let mut borrowed = 0;
        for (q, f) in quick.models.iter().zip(&full.models) {
            for e in [Engine::OmlxTq, Engine::Omlx] {
                assert_eq!(e.cells(q).len(), e.cells(f).len(), "{} {}", q.stem, e.key());
                if !e.cells(f).is_empty() {
                    assert_eq!(q.borrowed.get(e.key()), Some(&full.generated_utc));
                    borrowed += 1;
                }
            }
        }
        assert!(borrowed > 0, "the full run measured oMLX on some model");
    }

    /// A rival is borrowed only from a run of the same checkpoint: once a stem names other
    /// weights, the earlier run's rival, its ladder, cells and tasks alike, measured the old ones.
    #[test]
    fn a_rival_is_borrowed_only_from_a_run_of_the_same_checkpoint() {
        use super::numbers::Engine;
        for name in [
            "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json",
            REQUESTS_FIXTURE,
        ] {
            for (id, borrows) in [(None, true), (Some("someone/other-weights"), false)] {
                let mut later: serde_json::Value =
                    serde_json::from_str(&fixture_text(name)).unwrap();
                later["generated_utc"] = "2026-12-01T00:00:00Z".into();
                let m = later["models"][0].as_object_mut().unwrap();
                m.retain(|k, _| !k.ends_with("_omlx"));
                if let Some(id) = id {
                    m.insert("model_id".into(), id.into());
                }
                let mut runs = fixtures(&[name]);
                runs.push(serde_json::from_value(later).unwrap());
                super::borrow_earlier(&mut runs);
                let m = &runs[1].models[0];
                let lent = m.borrowed.contains_key(Engine::Omlx.key()) || m.tasks_omlx.is_some();
                assert_eq!(lent, borrows, "{name}, model_id {id:?}");
            }
        }
    }

    /// A run in the quick-run shape: a 4x4 users x prompt grid at 64-token answers, out to 32k,
    /// with 512- and 2048-token answers at 1 user only. The users curve reads all four users
    /// counts at the base cell (1024 in / 64 out), the overview reads the 64-token map, and the
    /// length curve has every answer length at 1 user.
    #[test]
    fn a_run_in_the_quick_shape_reads_every_view_from_its_own_grid() {
        use super::data::{At, Run};
        use super::numbers::Engine;
        let name = "apple-m5-max-2026-10-14T111352Z-987b06a2.json";
        let mut v: serde_json::Value = serde_json::from_str(&fixture_text(name)).unwrap();
        let (ins, users) = ([128u32, 1024, 4096, 32768], [1u32, 4, 8, 16]);
        v["config"]["scaling"] = serde_json::json!({
            "axes": ["grid"], "grid_input": ins, "grid_output": [64, 512, 2048],
            "grid_conc": users, "grid_users_output": [64],
            "base": {"input": 1024, "output": 64, "conc": 8},
        });
        let cell = |i: u32, o: u32, c: u32| {
            serde_json::json!({"axis": "grid", "rung": format!("{i}x{o}"), "conc": c,
                "median_ttft_ms": 100.0, "median_tpot_ms": 10.0, "output_throughput": 50.0,
                "completed": 12, "total_output_tokens": 12 * o})
        };
        let mut cells = Vec::new();
        for &c in &users {
            for &i in &ins {
                for o in [64u32, 512, 2048] {
                    if c == 1 || o == 64 {
                        cells.push(cell(i, o, c));
                    }
                }
            }
        }
        let m = &mut v["models"][0];
        m["scaling"] = cells.clone().into();
        m["scaling_omlx"] = cells.into();
        let v_capped = v.clone();
        let run: Run = serde_json::from_value(v).unwrap();
        let m = &run.models[0];
        // The users curve: every users count, at the base cell.
        assert!(matches!(
            super::users_from(m, &run),
            super::UsersFrom::Grid {
                input: 1024,
                output: 64
            }
        ));
        let us = super::by_users(m, &run, Engine::Scratchy);
        assert_eq!(us.keys().copied().collect::<Vec<_>>(), users);
        // The overview's map: 64-token answers, 4 users counts x 4 prompts.
        assert_eq!(super::glance_answer(&run), 64);
        let map = super::ShapeGrid::of(m, &run, super::Slice::Answer(64)).expect("a map");
        assert_eq!((map.down.len(), map.across.len()), (4, 4));
        assert!(
            Engine::Scratchy
                .cells(m)
                .iter()
                .all(|c| matches!(c.at, At::Grid { .. }))
        );
        // A Mac that held prompts up to 4096 shows a 4x3 map: no 32k column.
        let mut capped = v_capped;
        capped["config"]["scaling"]["max_prompt"] = 4096.into();
        let run: Run = serde_json::from_value(capped).unwrap();
        let map = super::ShapeGrid::of(&run.models[0], &run, super::Slice::Answer(64)).unwrap();
        assert_eq!(map.across, vec![128, 1024, 4096]);
    }

    /// Splash serves the Qwen models only: its cells are read on the one model that has them, and
    /// never make it the headline rival over oMLX.
    #[test]
    fn splash_cells_are_read_where_it_ran_and_omlx_stays_the_rival() {
        use super::data::Run;
        use super::numbers::Engine;
        let name = "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json";
        let mut v: serde_json::Value = serde_json::from_str(&fixture_text(name)).unwrap();
        let qwen = (v["models"].as_array().unwrap().iter())
            .position(|m| m["stem"] == "qwen3.6-35b-a3b")
            .unwrap();
        let cells = v["models"][qwen]["scaling_omlx"].clone();
        v["models"][qwen]["scaling_splash"] = cells;
        let run: Run = serde_json::from_value(v).unwrap();
        for m in &run.models {
            assert_eq!(
                Engine::Splash.ran(m),
                m.stem == "qwen3.6-35b-a3b",
                "{}",
                m.stem
            );
        }
        let m = &run.models[qwen];
        assert!(!Engine::Splash.cells(m).is_empty());
        assert_eq!(Engine::RIVALS.last().map(|e| e.key()), Some("splash"));
        assert_eq!(Engine::Splash.key(), "splash");
    }

    /// Over time takes every run of a Mac it is given.
    #[test]
    fn over_time_takes_every_run_it_is_given() {
        let names = fixture_names();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let site = site_with("over-time", &names);
        let runs = super::load(&site).map(|l| l.all).expect("the fixtures");
        let machines = super::index(&runs);
        // The M3 Pro fixtures hold two runs of the current round's gpt-oss-20b, a week apart:
        // Over time draws them, not just the newest.
        let m3 = &machines["Apple M3 Pro"];
        let gpt = (m3.models.iter())
            .find(|(s, _)| *s == "gpt-oss-20b")
            .map(|(_, es)| es.len());
        assert_eq!(gpt, Some(2), "gpt-oss-20b runs on the M3 Pro");
        // The random-token section's Over time charts draw from them.
        assert!(!super::over_time_charts(&machines, "Apple M3 Pro").is_empty());
    }

    /// Machines read up from the smallest: a 32 GB base M5 before the 36 GB M3 Pro, the 64 GB
    /// M4 Max and M5 Max after. Below 64 GB a Mac's overview row is the small set, at 64 GB the
    /// large one.
    #[test]
    fn machines_order_by_memory_and_take_their_set_by_it() {
        use super::data::Run;
        let read = |name: &str| -> serde_json::Value {
            serde_json::from_str(&fixture_text(name)).unwrap()
        };
        let mut base = read("apple-m3-pro-2026-10-21T145041Z-a7820fbc.json");
        base["machine"]["chip"] = "Apple M5".into();
        base["machine"]["memory_gb"] = 32.into();
        // Below 64 GB the grid runs 1, 2 and 4 users; the 36 GB M3 Pro's run is from before that.
        base["config"]["scaling"]["grid_conc"] = serde_json::json!([1, 2, 4]);
        base["generated_utc"] = "2026-10-26T20:05:50Z".into();
        let runs: Vec<Run> = [
            base,
            read("apple-m3-pro-2026-10-21T145041Z-a7820fbc.json"),
            read("apple-m4-max-2026-10-13T221900Z-2683d8c3.json"),
            read("apple-m5-max-2026-10-14T111352Z-987b06a2.json"),
        ]
        .into_iter()
        .map(|v| serde_json::from_value(v).unwrap())
        .collect();
        let machines = super::index(&runs);
        assert_eq!(
            super::in_order(&machines),
            ["Apple M5", "Apple M3 Pro", "Apple M4 Max", "Apple M5 Max"]
        );
        // The overview's columns are the full run's recorded lineup, each Mac on its set, and each
        // set's maps the grid of its own newest run: the small set the M5's, not the older M3
        // Pro's, and the large set, with no lineup run of its own, the M5 Max's.
        let lineup = super::lineup(&machines).expect("the M3 Pro's run records its lineup");
        let small = &lineup.shapes[&super::Set::Small];
        assert_eq!(
            (&small.users[..], &small.prompts[..]),
            (&[1, 2, 4][..], &[128, 1024, 4096, 32768][..])
        );
        let large = &lineup.shapes[&super::Set::Large];
        assert_eq!(
            (&large.users[..], &large.prompts[..]),
            (&[1, 2, 4, 8, 16][..], &[128, 1024, 4096][..])
        );
        assert!(lineup.set(36) == super::Set::Small && lineup.set(64) == super::Set::Large);
        // A lineup from before `default_set`: the large set from 64 GB.
        assert!(!lineup.small_everywhere);
        assert_eq!(lineup.model("Dense", 32), Some("granite-4.2-8b"));
        assert_eq!(lineup.model("Dense", 36), Some("granite-4.2-8b"));
        assert_eq!(lineup.model("Dense", 64), Some("granite-4.2-30b"));
    }

    /// A lineup whose newest run records `default_set: "small"`: every Mac's column is the small
    /// model, a 64 GB Mac's too, so the overview compares one model across every chip.
    #[test]
    fn a_small_set_lineup_puts_every_mac_on_the_small_models() {
        use super::data::Run;
        // The M3 Pro's 2026-10-27 run at f9739363, a newer one replaced.
        let read = |name: &str| -> serde_json::Value {
            serde_json::from_str(&fixture_text(name)).unwrap()
        };
        let mut small = read("apple-m3-pro-2026-10-27T031941Z-f9739363.json");
        small["config"]["default_set"] = "small".into();
        let mut big = small.clone();
        big["machine"]["chip"] = "Apple M5 Max".into();
        big["machine"]["memory_gb"] = 128.into();
        let runs: Vec<Run> = [small, big]
            .into_iter()
            .map(|v| serde_json::from_value(v).unwrap())
            .collect();
        let machines = super::index(&runs);
        let lineup = super::lineup(&machines).expect("a lineup");
        assert!(lineup.small_everywhere);
        // This run's class table names them in lower case.
        for gb in [36, 64, 128] {
            assert_eq!(lineup.model("dense", gb), Some("granite-4.2-3b"), "{gb} GB");
            assert_eq!(
                lineup.model("sliding window", gb),
                Some("gpt-oss-20b"),
                "{gb} GB"
            );
        }
    }

    /// A run that named its models (`--models large`) says nothing about the default set: published
    /// after a default small-set run, it leaves every Mac's column on the small model, rather than
    /// flipping the overview back to the large set from 64 GB.
    #[test]
    fn a_run_that_named_its_models_does_not_flip_the_lineup() {
        use super::data::Run;
        // The M3 Pro's 2026-10-27 run at f9739363, a newer one replaced.
        let read = |name: &str| -> serde_json::Value {
            serde_json::from_str(&fixture_text(name)).unwrap()
        };
        let mut small = read("apple-m3-pro-2026-10-27T031941Z-f9739363.json");
        small["config"]["default_set"] = "small".into();
        // The 64 GB Mac's 120B round, run by name, a day later.
        let mut large = small.clone();
        large["machine"]["chip"] = "Apple M5 Max".into();
        large["machine"]["memory_gb"] = 128.into();
        large["generated_utc"] = "2026-10-28T12:00:00Z".into();
        large["config"]["default_set"] = serde_json::Value::Null;
        large["config"]["models_given"] = true.into();
        let runs: Vec<Run> = [small, large]
            .into_iter()
            .map(|v| serde_json::from_value(v).unwrap())
            .collect();
        let machines = super::index(&runs);
        let lineup = super::lineup(&machines).expect("a lineup");
        assert!(lineup.small_everywhere);
        assert_eq!(lineup.model("dense", 128), Some("granite-4.2-3b"));
    }

    /// Over every published run: a cell whose answers came back short of the tokens asked for
    /// carries § and says what share it delivered, and a dead cell never does (#479). Whether
    /// scratchy answers to length is the matrix script's to judge as it measures (`run_cell`);
    /// the page marks whatever it is given.
    #[test]
    fn published_cells_that_stopped_answers_early_are_marked_short() {
        use super::numbers::{Engine, Metric, SHORT, cfmt, marks_note, short};
        let mut by_engine = std::collections::BTreeMap::<&str, usize>::new();
        for f in fixture_names() {
            let mut run: Run =
                serde_json::from_str(&fixture_text(&f)).unwrap_or_else(|e| panic!("{f}: {e}"));
            run.mark_dead();
            run.mark_short();
            for m in &run.models {
                for e in Engine::ALL {
                    for c in e.cells(m) {
                        let Some(share) = short(Some(c)) else {
                            assert!(!cfmt(Some(c), Metric::Tpot).contains(SHORT));
                            continue;
                        };
                        assert!(!c.dead, "a dead cell is never also short");
                        assert!(share < 0.99, "{share}");
                        assert!(
                            cfmt(Some(c), Metric::Tpot).contains(SHORT)
                                || c.median_tpot_ms.is_none()
                        );
                        assert!(
                            marks_note(Some(c), Metric::Tpot).contains("% of the answer tokens")
                        );
                        *by_engine.entry(e.key()).or_default() += 1;
                    }
                }
            }
        }
        eprintln!("short cells by engine: {by_engine:?}");
        assert!(
            by_engine.get("omlx").is_some_and(|&n| n > 0),
            "#479's oMLX cells stop short: {by_engine:?}"
        );
    }

    /// The published runs' cells a dead server measured (#413) are marked, and no other: the
    /// M3 Pro's gemma 4096-token cells from the one its OOM struck in (#412), 4096x16, which still streamed a
    /// few tokens, on. Every engine that stops at EOS early (ollama, oMLX) keeps its numbers, and
    /// so does scratchy's f378699e gemma cell at 16 users, live at 99% of its tokens. A marked
    /// cell counts every request failed, says why, and shows no number.
    #[test]
    fn the_published_cells_of_a_dead_server_and_only_those_are_marked() {
        use super::numbers::{Engine, FAILED, Metric, cfmt, failed, failed_note, partial};
        use crate::DASH;
        let mut runs: Vec<Run> = Vec::new();
        for f in fixture_names() {
            let mut run: Run =
                serde_json::from_str(&fixture_text(&f)).unwrap_or_else(|e| panic!("{f}: {e}"));
            run.mark_dead();
            runs.push(run);
        }
        let mut dead = std::collections::BTreeMap::<(String, String, &str, &str), usize>::new();
        for r in &runs {
            for m in &r.models {
                for e in Engine::ALL {
                    for c in e.cells(m).iter().filter(|c| c.dead) {
                        let all = c.completed.unwrap_or(0) + c.failed.unwrap_or(0);
                        assert_eq!(failed(Some(c)), all, "every request of a dead cell failed");
                        assert!(failed_note(Some(c)).contains("stopped answering"));
                        assert_eq!(cfmt(Some(c), Metric::Ttft), format!("{DASH}{FAILED}"));
                        assert!(!partial(Some(c), Metric::Ttft));
                        let machine = slug(r.machine.chip.as_str());
                        let key = (machine, r.repo.sha8().to_string(), m.stem.as_str(), e.key());
                        *dead.entry(key).or_default() += 1;
                    }
                }
            }
        }
        let want = [
            // The M3 Pro's full run: gpt-oss-20b's server ran out of memory at 4096x2048 (#775),
            // then answered its next two cells, 128x64 and 1024x64 at 4 users, almost empty.
            ("apple-m3-pro", "a7820fbc", "gpt-oss-20b", "scratchy", 3),
            (
                "apple-m3-pro",
                "649ebce2",
                "gemma-4-26b-a4b-it",
                "scratchy",
                3,
            ),
            (
                "apple-m3-pro",
                "cc51e0d8",
                "gemma-4-26b-a4b-it",
                "scratchy",
                3,
            ),
        ];
        let want: std::collections::BTreeMap<_, _> = (want.iter())
            .map(|&(mc, sha, stem, e, n)| ((mc.to_string(), sha.to_string(), stem, e), n))
            .collect();
        assert_eq!(dead, want);
    }

    /// The bench's own verdict on a cell is the one the page takes: a scratchy cell it recorded as
    /// a dead server's (`dead_server`, under half its answer tokens) shows no number, even in a
    /// run that counted its failures itself, where the page judges no cell by its tokens. Without
    /// it the dead server's ~0 tok/s went on the Decode heat map, and as the square furthest from
    /// x1 it took a highlight. A cell the client never finished says so.
    #[test]
    fn the_benchs_dead_server_and_timeout_verdicts_reach_the_page() {
        use super::numbers::{Metric, failed_note, timing};
        let name = "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json";
        let mut json: serde_json::Value = serde_json::from_str(&fixture_text(name)).unwrap();
        json["config"]["failures_counted"] = true.into();
        let cells = json["models"][0]["scaling"].as_array_mut().unwrap();
        // As the bench writes them: a dead server's cell, and one that timed out.
        cells[0]["dead_server"] = true.into();
        cells[0]["failed"] = cells[0]["completed"].clone();
        cells[0]["completed"] = 0.into();
        cells[1] = serde_json::json!({"axis": "grid", "rung": cells[1]["rung"].clone(),
            "conc": cells[1]["conc"].clone(), "completed": 0, "failed": 12, "timed_out": true});
        let mut run: Run = serde_json::from_value(json).unwrap();
        run.mark_dead();
        let scaling = run.models[0].scaling.as_deref().unwrap();
        let (dead, slow, live) = (&scaling[0], &scaling[1], &scaling[2]);
        assert!(dead.dead, "the bench's dead-server verdict is taken");
        assert_eq!(timing(Some(dead), Metric::Throughput), None);
        assert!(failed_note(Some(dead)).contains("stopped answering"));
        assert!(failed_note(Some(slow)).contains("did not finish"));
        assert!(!live.dead && timing(Some(live), Metric::Throughput).is_some());
    }

    /// A run whose bench counted aborted and errored requests itself (#510) keeps what it
    /// recorded: its cells are never re-judged by their answer tokens, however few.
    #[test]
    fn a_run_that_counted_its_failures_is_not_re_judged() {
        let text = fixture_text("apple-m3-pro-2026-10-13T010519Z-cc51e0d8.json");
        let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
        let judged = |json: &serde_json::Value| {
            let mut run: Run = serde_json::from_value(json.clone()).expect("a run");
            run.mark_dead();
            let m = run
                .models
                .iter()
                .find(|m| m.stem == "gemma-4-26b-a4b-it")
                .expect("gemma");
            m.scaling.iter().flatten().filter(|c| c.dead).count()
        };
        assert_eq!(
            judged(&json),
            3,
            "an older run is judged by its answer tokens"
        );
        json["config"]["failures_counted"] = true.into();
        assert_eq!(judged(&json), 0, "a run that counted its failures is not");
    }

    /// A timeline steps through a machine's runs of one shape: scratchy at every run, the rival
    /// only at the run that measured it, so a quick run's carried oMLX is no point of its own.
    #[test]
    fn a_timeline_takes_the_rival_only_from_the_runs_that_measured_it() {
        use super::data::Run;
        use super::numbers::{Engine, Metric};
        let name = "apple-m5-max-2026-10-14T111352Z-987b06a2.json";
        let full: serde_json::Value = serde_json::from_str(&fixture_text(name)).unwrap();
        let quick = |when: &str| {
            let mut v = full.clone();
            v["generated_utc"] = when.into();
            for m in v["models"].as_array_mut().unwrap() {
                m.as_object_mut()
                    .unwrap()
                    .retain(|k, _| !(k.starts_with("scaling_") || k.starts_with("cache_ladder_")));
            }
            v
        };
        let mut runs: Vec<Run> = [
            quick("2026-10-13T12:00:00Z"),
            full.clone(),
            quick("2026-10-15T12:00:00Z"),
        ]
        .into_iter()
        .map(|v| serde_json::from_value(v).unwrap())
        .collect();
        super::borrow_earlier(&mut runs);
        let machines = super::index(&runs);
        let mr = &machines["Apple M5 Max"];
        let (stem, entries) = &mr.models[0];
        let kept: Vec<&super::Entry> = entries.iter().collect();
        assert_eq!(kept.len(), 3, "{stem}");
        let steps = super::timeline_steps(&kept, Some(Engine::OmlxTq), Metric::Throughput);
        assert!(
            steps.iter().all(|s| s.scratchy.is_some()),
            "scratchy at every run"
        );
        let rival: Vec<bool> = steps.iter().map(|s| s.rival.is_some()).collect();
        assert_eq!(
            rival,
            [false, true, false],
            "oMLX only where it was measured"
        );
        // Evenly spaced on the sparkline's log axis.
        let xs: Vec<f64> = steps.iter().map(|s| s.x).collect();
        assert_eq!(xs, [1.0, 2.0, 4.0]);
        // Where scratchy started is the first run with both engines, not the quick run before it.
        let mut steps = steps;
        super::timeline_highlights(&mut steps);
        let labelled: Vec<bool> = steps.iter().map(|s| s.highlight).collect();
        assert_eq!(labelled, [false, true, true]);
        assert_eq!(super::model_timelines(entries).len(), 2);
    }

    /// A published run with one model's memory readings set to `rss` (every launch's peak RSS)
    /// and `mem` (every scaling cell's peak memory), in MiB, for the rule tests below: the run's
    /// other fields stay real, so it loads as one does. Returns the run and the model's index.
    fn with_memory(rss: f64, mem: f64) -> (Run, usize) {
        let mut json: serde_json::Value = serde_json::from_str(&fixture_text(
            "apple-m3-pro-2026-10-21T145041Z-a7820fbc.json",
        ))
        .expect("json");
        let at = (json["models"].as_array().expect("models").iter())
            .position(|m| m["model_id"] == "mlx-community/Qwen3.6-35B-A3B-4bit")
            .expect("qwen3.6-35b-a3b in the run");
        let m = &mut json["models"][at];
        for key in ["cache_ladder", "cache_ladder_omlx"] {
            for rep in m[key].as_array_mut().into_iter().flatten() {
                rep["peak_rss_mib"] = rss.into();
            }
        }
        for key in ["scaling", "scaling_omlx"] {
            for c in m[key].as_array_mut().into_iter().flatten() {
                c["server_mem_peak_mib"] = mem.into();
            }
        }
        let mut run: Run = serde_json::from_value(json).expect("a run");
        run.mark_mem_below_weights();
        (run, at)
    }

    /// A cell whose first token came sooner than its prompt can be read (under 10 ms, or 1 ms a
    /// 100 prompt tokens: oMLX 0.7.3's prefill keepalive timed as the first token, before bench
    /// serve's fix) has no TTFT or TPOT on the page; its end-to-end time stands.
    #[test]
    fn a_first_token_sooner_than_its_prompt_is_no_reading() {
        use super::data::At;
        use super::numbers::{Engine, Metric, timing};
        let mut runs = fixtures(&["apple-m4-max-2026-10-29T013115Z-8385aba7.json"]);
        let m = &mut runs[0].models[0];
        let cells = m.scaling_omlx.as_mut().expect("oMLX's grid");
        let at = (cells.iter())
            .position(|c| matches!(c.at, At::Grid { input: 4096, .. }))
            .expect("a 4096-token cell");
        let e2el = cells[at].median_e2el_ms;
        cells[at].median_ttft_ms = Some(17.0);
        runs[0].mark_ttft_too_soon();
        let c = &runs[0].models[0].scaling_omlx.as_ref().unwrap()[at];
        assert!(c.ttft_too_soon, "17 ms for 4096 tokens");
        assert_eq!(timing(Some(c), Metric::Ttft), None);
        assert_eq!(timing(Some(c), Metric::Tpot), None);
        assert_eq!(c.median_e2el_ms, e2el, "its whole time stands");
        // A short prompt's too: 3 ms for 128 tokens is no prefill either.
        let cells = runs[0].models[0].scaling_omlx.as_mut().unwrap();
        let short = (cells.iter())
            .position(|c| matches!(c.at, At::Grid { input: 128, .. }))
            .expect("a 128-token cell");
        cells[short].median_ttft_ms = Some(3.0);
        runs[0].mark_ttft_too_soon();
        assert!(runs[0].models[0].scaling_omlx.as_ref().unwrap()[short].ttft_too_soon);
        // The Random section says why the square has no ratio.
        let machines = super::index(&runs);
        let html = render(super::datasets::section(
            super::datasets::RANDOM,
            &machines,
            &machines,
            &[],
        ));
        assert!(html.contains("first token timed sooner than its prompt can be read"));
        // A real one is untouched: every other cell of the run.
        let others = (runs[0]
            .models
            .iter()
            .flat_map(|m| Engine::ALL.into_iter().flat_map(move |e| e.cells(m).iter())))
        .filter(|c| c.ttft_too_soon)
        .count();
        assert_eq!(others, 2, "the two set here, and no real one");
    }

    /// Only an engine that serves the MLX checkpoint is judged against its weights: ollama,
    /// llama.cpp and mistral.rs serve their own builds, so a low reading of theirs is still one.
    #[test]
    fn only_an_engine_serving_the_mlx_checkpoint_is_judged_by_its_weights() {
        use super::numbers::{Engine, below_weights};
        let (run, at) = with_memory(0.0, 0.0);
        let m = &run.models[at];
        let low = m.weights().expect("qwen's weights").mib() - 1.0;
        for e in Engine::ALL {
            assert_eq!(
                below_weights(m, e, low),
                e.serves_mlx_checkpoint(),
                "{}",
                e.label()
            );
        }
    }
}
