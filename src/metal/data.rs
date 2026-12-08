//! One run of backends/metal/scripts/bench_metal_matrix.sh, as the page reads it (schema 2).
//! Every field the page needs is typed here, so a file missing one fails the
//! build naming it, rather than rendering a blank.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Deserializer};

use super::numbers::{Engine, below_weights, median};

#[derive(Clone, Deserialize)]
pub struct Run {
    #[serde(rename = "schema")]
    _schema: Schema,
    pub generated_utc: Utc,
    #[serde(rename = "generator")]
    _generator: NonEmpty,
    pub machine: Machine,
    pub repo: Repo,
    pub config: Config,
    pub models: Vec<Model>,
    /// Models the runner left out on this machine, and why (memory).
    #[serde(default)]
    pub skipped_models: Option<Vec<Skipped>>,
    /// The file it was read from, relative to the site's root: where it is published, and what its
    /// runs table row links to.
    #[serde(skip)]
    pub file: PathBuf,
}

/// The least share of its answer tokens a live server delivers to an engine that honours
/// `ignore_eos` ([`Engine::honours_ignore_eos`]), below which the cell measured one that had
/// stopped answering (#413). In every published run, scratchy's live cells deliver 99% or more and
/// its dead ones 0 to 19.8%.
const LIVE_SHARE: f64 = 0.5;

/// The least share of its answer tokens a live cell delivers where every answer ran to length:
/// scratchy's live cells, which honour `ignore_eos`, deliver 99% or more in every published run. A
/// live cell under it stopped answers early, at EOS (#479), so its numbers measure less decode than
/// the cell asked for ([`Cell::short`]).
const FULL_SHARE: f64 = 0.99;

impl Run {
    /// Mark the cells that measured a server which had stopped answering (#413). The bench judges
    /// that itself where it can (`dead_server` on a cell, from a scratchy cell that came back with
    /// under half its answer tokens), and that verdict is the one the page takes. A run file from
    /// before the bench counted such requests as failed (`config.failures_counted`, #510) is
    /// judged here by its answer tokens instead, and only for an engine that honours
    /// `ignore_eos`: one that stops at EOS delivers short answers from a live server too.
    pub fn mark_dead(&mut self) {
        for m in &mut self.models {
            for e in Engine::ALL {
                for c in e.cells_mut(m) {
                    c.dead |= c.dead_server;
                }
            }
        }
        if self.config.failures_counted == Some(true) {
            return;
        }
        let base = self.config.base().and_then(|b| b.output);
        for m in &mut self.models {
            for e in Engine::ALL.into_iter().filter(|e| e.honours_ignore_eos()) {
                for c in e.cells_mut(m) {
                    c.dead |= c.delivered(base).is_some_and(|share| share < LIVE_SHARE);
                }
            }
        }
    }

    /// Mark the live cells whose answers came back short of the tokens asked for (#479): an
    /// engine that ignores `ignore_eos` stops at EOS, so its tok/s, TPOT and E2E latency come from
    /// a shorter decode than the cell's label says. Done as the run loads, after
    /// [`mark_dead`](Self::mark_dead), so a dead cell is never also short. Each cell's end-to-end
    /// time is taken over its requests that did answer to length ([`Cell::answered_e2el_ms`]).
    pub fn mark_short(&mut self) {
        let base = self.config.base().and_then(|b| b.output);
        for m in &mut self.models {
            for e in Engine::ALL {
                for c in e.cells_mut(m) {
                    c.short = (c.delivered(base)).filter(|&share| !c.dead && share < FULL_SHARE);
                    c.answered_e2el_ms =
                        (c.asked(base).zip(c.requests.as_ref())).and_then(|(asked, rs)| {
                            median(
                                rs.answered(RequestTiming::E2el, asked)
                                    .filter_map(|(_, v)| v)
                                    .collect(),
                            )
                        });
                }
            }
        }
    }

    /// Mark the scaling cells whose peak memory reads below the model's own weights (#414): a
    /// process serving them holds at least that much, so the reading can't be all of it. Done as
    /// the run loads, so every chart and table drops the number at once ([`Cell::mem_below_weights`]).
    pub fn mark_mem_below_weights(&mut self) {
        for m in &mut self.models {
            for e in Engine::ALL {
                let below: Vec<bool> = (e.cells(m).iter())
                    .map(|c| (c.server_mem_peak_mib).is_some_and(|mib| below_weights(m, e, mib)))
                    .collect();
                for (c, b) in e.cells_mut(m).iter_mut().zip(below) {
                    c.mem_below_weights = b;
                }
            }
        }
    }
}

/// The newest run that records a lineup (`config.classes`): its classes are the newest lineup, the
/// bench's `CLASSES` when it ran. None before any run records one.
pub fn newest_with_lineup<'a>(runs: impl IntoIterator<Item = &'a Run>) -> Option<&'a Run> {
    (runs.into_iter().filter(|r| r.config.classes.is_some()))
        .max_by(|a, b| a.generated_utc.cmp(&b.generated_utc))
}

/// Keep only the newest lineup in every run, as the runs load. The newest lineup is
/// [`newest_with_lineup`]'s. A class it doesn't have has
/// left the round, and so has a model none of its classes runs: every run drops them, so no map,
/// table or chart shows them, and a change to the bench's lineup needs no change here. Runs spell
/// a class in either case. Before any run records a lineup, every run stays as it is.
pub fn keep_the_newest_lineup(runs: &mut [Run]) {
    let Some(newest) = newest_with_lineup(runs.iter()) else {
        return;
    };
    let lineup = newest.config.classes.clone().unwrap_or_default();
    let classes: Vec<String> = lineup
        .iter()
        .map(|c| c.class.to_ascii_lowercase())
        .collect();
    let stems: Vec<String> = (lineup.iter())
        .flat_map(|c| [c.small.clone(), c.large.clone()])
        .collect();
    for run in runs {
        if let Some(cs) = run.config.classes.as_mut() {
            cs.retain(|c| classes.contains(&c.class.to_ascii_lowercase()));
        }
        run.models.retain(|m| stems.contains(&m.stem));
    }
}

/// The fewest milliseconds a prompt's prefill takes, a 100 of its tokens, and at all: a first token
/// sooner than either was not the prompt's. On the published runs the fastest real reading is 21 ms
/// (granite-4.2-3b, 128 prompt tokens, on the M5 Max), twice [`PREFILL_FLOOR_MS`]; oMLX 0.7.3's
/// keepalive read 2 to 17 ms whatever the prompt.
pub const PREFILL_FLOOR_MS_PER_100: f64 = 1.0;
pub const PREFILL_FLOOR_MS: f64 = 10.0;

impl Run {
    /// Mark the cells whose first token came sooner than its prompt can be read: under
    /// [`PREFILL_FLOOR_MS`], or [`PREFILL_FLOOR_MS_PER_100`] for its prompt tokens. A cell whose
    /// requests answered with almost nothing reads so too, its first token its last. oMLX 0.7.3 streamed a prefill keepalive
    /// that bench serve, before it learned to skip it, timed as the first token, so its TTFT read
    /// milliseconds for thousands of tokens and its TPOT took the prefill in. Done as the run
    /// loads, so every chart and table drops both numbers at once ([`Cell::ttft_too_soon`]); its
    /// end-to-end time is the whole request's, and stands.
    pub fn mark_ttft_too_soon(&mut self) {
        let base = self.config.base().and_then(|b| b.input);
        for m in &mut self.models {
            for e in Engine::ALL {
                for c in e.cells_mut(m) {
                    let prompt = match c.at {
                        At::Grid { input, .. } | At::Input(input) => Some(input),
                        At::Conc(_) | At::Output(_) => base,
                    };
                    c.ttft_too_soon = c.median_ttft_ms.is_some_and(|ms| {
                        let floor =
                            prompt.map_or(0.0, |p| PREFILL_FLOOR_MS_PER_100 * f64::from(p) / 100.0);
                        ms < PREFILL_FLOOR_MS.max(floor)
                    });
                }
            }
        }
    }
}

/// The only schema this page reads.
#[derive(Clone, Deserialize)]
#[serde(try_from = "u32")]
pub struct Schema;

impl TryFrom<u32> for Schema {
    type Error = String;
    fn try_from(v: u32) -> Result<Self, String> {
        if v == 2 {
            Ok(Schema)
        } else {
            Err(format!("schema {v}, this page reads schema 2"))
        }
    }
}

/// A string the runner must have filled in.
#[derive(Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[serde(try_from = "String")]
pub struct NonEmpty(String);

impl TryFrom<String> for NonEmpty {
    type Error = &'static str;
    fn try_from(s: String) -> Result<Self, &'static str> {
        if s.is_empty() {
            Err("empty")
        } else {
            Ok(NonEmpty(s))
        }
    }
}

impl NonEmpty {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NonEmpty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// When a run started, `YYYY-MM-DDTHH:MM:SSZ`.
#[derive(Deserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[serde(try_from = "String")]
pub struct Utc(String);

impl TryFrom<String> for Utc {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        let shape = "dddd-dd-ddTdd:dd:ddZ";
        let ok = s.len() == shape.len()
            && s.bytes().zip(shape.bytes()).all(|(c, p)| {
                if p == b'd' {
                    c.is_ascii_digit()
                } else {
                    c == p
                }
            });
        if ok {
            Ok(Utc(s))
        } else {
            Err(format!("generated_utc {s:?} is not YYYY-MM-DDTHH:MM:SSZ"))
        }
    }
}

impl Utc {
    /// `YYYY-MM-DD`.
    pub fn date(&self) -> &str {
        &self.0[..10]
    }
    /// `MM-DD`.
    pub fn month_day(&self) -> &str {
        &self.0[5..10]
    }
    /// `YYYY-MM-DD HH:MM`.
    pub fn minute(&self) -> String {
        format!("{} {}", &self.0[..10], &self.0[11..16])
    }
    /// `YYYY-MM-DDTHHMMSSZ`, as file names carry it.
    pub fn stamp(&self) -> String {
        format!("{}T{}Z", &self.0[..10], self.0[11..19].replace(':', ""))
    }
}

#[derive(Clone, Deserialize)]
pub struct Machine {
    pub chip: NonEmpty,
    pub cores_total: u32,
    pub cores_performance: Option<u32>,
    pub cores_efficiency: Option<u32>,
    pub memory_gb: u32,
    pub macos: NonEmpty,
    /// The GPU's wired-memory limit the run set, 0 for the macOS default; absent in older runs.
    #[serde(default)]
    pub gpu_wired_limit_mb: Option<u32>,
    /// The power source, as `pmset` said it; absent in older runs.
    #[serde(default)]
    pub power: Option<String>,
}

impl Machine {
    /// What a rival's numbers depend on besides the cells: the macOS, the GPU's wired-memory limit
    /// and the power source. A rivals-only run lends only to a run whose Mac matched it
    /// ([`Config::rivals_only`]).
    pub fn state(&self) -> (&str, Option<u32>, Option<&str>) {
        (
            self.macos.as_str(),
            self.gpu_wired_limit_mb,
            self.power.as_deref(),
        )
    }
}

#[derive(Clone, Deserialize)]
pub struct Repo {
    pub sha: NonEmpty,
}

impl Repo {
    pub fn sha8(&self) -> &str {
        let s = self.sha.as_str();
        &s[..s.len().min(8)]
    }
}

#[derive(Clone, Deserialize)]
pub struct Skipped {
    pub stem: String,
    pub reason: Option<String>,
}

#[derive(Clone, Deserialize)]
pub struct Config {
    pub scenarios: Vec<String>,
    /// The run timed only the rivals it named, no scratchy (`--rivals-only`): it is not a run of
    /// its own on the page, but lends its rivals' numbers to scratchy's runs.
    #[serde(default)]
    pub rivals_only: bool,
    pub cold_priming_launches: Option<u32>,
    pub kv_cache_dtype: Option<String>,
    pub scratchy_serve_args: Option<String>,
    /// scratchy's `--gpu-memory-utilization` where the runner set it for the Mac's memory.
    #[serde(default)]
    pub scratchy_memory_util: Option<f64>,
    pub scaling: Option<Scaling>,
    /// Whether the bench counted a request whose stream ended aborted or errored as failed
    /// (#510); absent before it, where [`Run::mark_dead`] judges by the answer tokens instead.
    #[serde(default)]
    pub failures_counted: Option<bool>,
    /// Every engine with its version and pin; runs before pins have only
    /// `engine_versions` (mlx-lm and ollama).
    #[serde(default)]
    pub engines: Option<Vec<EngineInfo>>,
    #[serde(default)]
    pub engine_versions: Option<BTreeMap<String, Option<String>>>,
    /// Whether every engine matched its pin; absent before pins.
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub pin_problems: Option<Vec<String>>,
    /// Every model the runner measures (`--models full`); the first runs to
    /// record a list kept only the default round, as `default_models`.
    #[serde(default)]
    pub current_models: Option<Vec<String>>,
    /// The lineup this version of the runner measures, one model per architecture class
    /// (`CLASSES` in the bench script); absent in runs from before it.
    #[serde(default)]
    pub classes: Option<Vec<Class>>,
    /// The memory from which a Mac runs the large set of [`Config::classes`], in runs from before
    /// [`Config::default_set`]; in runs that record it, the memory from which the grid's prompts
    /// reach 8192.
    #[serde(default)]
    pub large_from_gb: Option<u32>,
    /// The set every Mac runs by default, whatever its memory (`small`), recorded by a run that took
    /// it; None in a run that named its models ([`Config::models_given`]) and in runs from before
    /// it, which took the large set from [`Config::large_from_gb`].
    #[serde(default)]
    pub default_set: Option<String>,
    /// The run named its models (`--models`), so it says nothing about the default set; absent (so
    /// false) in runs from before it.
    #[serde(default)]
    pub models_given: bool,
    #[serde(default)]
    pub default_models: Option<Vec<String>>,
}

/// One architecture class of the lineup: its model below 64 GB of memory and at 64 GB and above.
#[derive(Deserialize, Clone, PartialEq, Eq)]
pub struct Class {
    pub class: String,
    pub small: String,
    pub large: String,
}

impl Class {
    /// The class's model on a Mac with `memory_gb` of memory: the small one on every Mac where the
    /// lineup's runs say `small_everywhere` ([`Config::default_set`]), else the large one from
    /// `large_from_gb`.
    pub fn model(&self, memory_gb: u32, large_from_gb: u32, small_everywhere: bool) -> &str {
        if !small_everywhere && memory_gb >= large_from_gb {
            &self.large
        } else {
            &self.small
        }
    }
}

#[derive(Clone, Deserialize)]
pub struct EngineInfo {
    pub key: String,
    pub label: String,
    pub installed: Option<bool>,
    pub version: Option<String>,
}

impl Config {
    pub fn base(&self) -> Option<&Base> {
        self.scaling.as_ref().and_then(|s| s.base.as_ref())
    }
}

#[derive(Clone, Deserialize, PartialEq)]
pub struct Scaling {
    /// The sweeps it ran (`grid`, `input`, ...).
    #[serde(default)]
    pub axes: Option<Vec<String>>,
    pub base: Option<Base>,
    pub grid_input: Option<Vec<u32>>,
    pub grid_output: Option<Vec<u32>>,
    /// The grid's users counts; absent in runs from before the grid had its own.
    #[serde(default)]
    pub grid_conc: Option<Vec<u32>>,
    /// The answer lengths the grid ran at above 1 user (`--scale-grid-users-output`); absent
    /// in runs from before it, which ran every `grid_output` at every users count.
    pub grid_users_output: Option<Vec<u32>>,
    /// The longest grid prompt the Mac's memory held (the runner's `--scale-max-prompt`, before
    /// every cell ran): longer
    /// `grid_input` lengths were not run. None: every one was.
    #[serde(default)]
    pub max_prompt: Option<u32>,
    /// The longest grid prompt run above 1 user (the runner's `--scale-max-prompt-users`, before
    /// every cell ran); longer prompts
    /// ran at 1 user only. None: every prompt `max_prompt` allows.
    #[serde(default)]
    pub max_prompt_users: Option<u32>,
    /// The dataset workloads the tasks axis ran, every engine on the same tasks; absent before
    /// the matrix ran datasets, and in a `--random` run.
    #[serde(default)]
    pub workloads: Option<Vec<String>>,
    /// The workloads scratchy alone ran (`rag-spans`, its passage reuse).
    #[serde(default)]
    pub workloads_scratchy: Option<Vec<String>>,
    /// A dataset task's longest prompt, in tokens: a longer one was left out, on every engine.
    #[serde(default)]
    pub task_max_prompt: Option<u32>,
    /// The rounds of its users count a cell ran at least: with `task_min_prompts`, how many tasks
    /// a dataset cell sent, in runs from before each cell recorded it.
    #[serde(default)]
    pub min_rounds_per_cell: Option<u32>,
    #[serde(default)]
    pub task_min_prompts: Option<u32>,
    /// How its RAG cells drew their tasks: `musique-dev-by-hops`, from all of MuSiQue's dev set in
    /// its mix of hops. None in runs from before, which drew from its first 200, all 2-hop: other
    /// questions, easier ones, so neither borrowed from nor joined to a run that samples the whole.
    #[serde(default)]
    pub task_sample: Option<String>,
    /// How many tasks its accuracy cell (`rag-accuracy`) asked, sized apart from the others' rounds:
    /// None in runs from before, and where it ran none.
    #[serde(default)]
    pub accuracy_tasks: Option<u32>,
}

impl Scaling {
    /// How a run sized its dataset cells: its rounds and its fewest tasks a cell, where it says.
    pub fn task_sizing(&self) -> Option<TaskSizing> {
        Some(TaskSizing {
            rounds: self.min_rounds_per_cell?,
            min_tasks: self.task_min_prompts?,
        })
    }
}

/// How a run sized its dataset cells (`run_task_cell`): `users` × `rounds` tasks, at least
/// `min_tasks`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TaskSizing {
    pub rounds: u32,
    pub min_tasks: u32,
}

impl TaskSizing {
    /// How many tasks (conversations, for a workload of several turns a task) a cell of this
    /// workload at `users` sent: `users` × the rounds, at least the fewest; in conversations, that
    /// over their turns, at least 2.
    pub fn count(self, workload: &str, users: u32) -> u32 {
        let n = (users * self.rounds).max(self.min_tasks);
        match super::datasets::of(workload).map_or(1, |d| d.turns) {
            1 => n,
            turns => (n / turns).max(2),
        }
    }
}

/// What a model ran at when a limit lowered it (GLM-4.5-Air: 4 users).
#[derive(Clone, Deserialize)]
pub struct Limits {
    pub base_conc: Option<u32>,
}

/// What one engine served for a model.
#[derive(Clone, Deserialize)]
pub struct Served {
    pub model: Option<String>,
    pub quantization: Option<String>,
}

/// Which version of a model's files a run used.
#[derive(Clone, Deserialize)]
pub struct Files {
    pub revision: Option<String>,
}

/// Some(value) when the field is present, even as null; None when absent.
fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<bool>>, D::Error> {
    Ok(Some(Option::<bool>::deserialize(d)?))
}

/// The shape every non-grid measurement uses.
#[derive(Clone, Deserialize, PartialEq)]
pub struct Base {
    pub input: Option<u32>,
    pub output: Option<u32>,
    pub conc: Option<u32>,
}

#[derive(Clone, Deserialize)]
pub struct Model {
    pub stem: String,
    pub model_id: String,
    pub built: bool,
    pub quant: Option<String>,
    pub footprint: Option<Footprint>,
    pub ollama: Option<Ollama>,
    pub cache_ladder: Option<Vec<Rep>>,
    pub cache_ladder_mlx_lm: Option<Vec<Rep>>,
    pub cache_ladder_ollama: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_omlx: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_omlx_tq: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_omlx_kv8: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_omlx_spec: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_vllm_metal: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_llama_cpp: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_mistralrs: Option<Vec<Rep>>,
    #[serde(default)]
    pub cache_ladder_splash: Option<Vec<Rep>>,
    pub scaling: Option<Vec<Cell>>,
    pub scaling_mlx_lm: Option<Vec<Cell>>,
    pub scaling_ollama: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_omlx: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_omlx_tq: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_omlx_kv8: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_omlx_spec: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_vllm_metal: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_llama_cpp: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_mistralrs: Option<Vec<Cell>>,
    #[serde(default)]
    pub scaling_splash: Option<Vec<Cell>>,
    /// The dataset workloads' cells, per engine: one a workload and users count.
    #[serde(default)]
    pub tasks: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_omlx: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_omlx_tq: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_omlx_kv8: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_omlx_spec: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_mlx_lm: Option<Vec<TaskCell>>,
    #[serde(default)]
    pub tasks_splash: Option<Vec<TaskCell>>,
    /// Per engine key, what it served: the ollama tag or GGUF file and its
    /// quantization, and the files' revision.
    #[serde(default)]
    pub engine_models: Option<BTreeMap<String, Served>>,
    /// Per engine key, why its own memory guard declined this model outright
    /// (oMLX refusing the load), in the engine's words. Engines here never
    /// served, so their cells are absent by refusal, not by omission.
    #[serde(default)]
    pub engine_declined: Option<BTreeMap<String, NonEmpty>>,
    /// The revision of the MLX checkpoint scratchy (and the MLX engines) ran.
    #[serde(default)]
    pub model_files: Option<Files>,
    /// The mlx-lm parity gate: Some(Some(true)) passed, Some(Some(false))
    /// failed (nothing timed), Some(None) not run, None from before the gate.
    #[serde(default, deserialize_with = "present")]
    pub parity_mlx_lm: Option<Option<bool>>,
    /// Why the parity gate did not judge this model, where the runner skipped it on purpose.
    #[serde(default)]
    pub parity_skipped: Option<String>,
    /// The gate's prompts that passed on near-ties, each with the logit gaps of the tokens where
    /// scratchy's answer parted from mlx-lm's top; absent where every answer matched exactly.
    #[serde(default)]
    pub parity_ties: Option<BTreeMap<String, Vec<f64>>>,
    /// The speed-up helper scratchy's server ran (speculative decoding), as its startup line said;
    /// None where the run did not record it.
    #[serde(default)]
    pub spec_decode: Option<SpecDecode>,
    #[serde(default)]
    pub scaling_limits: Option<Limits>,
    /// Only its presence matters: whether scratchy served anything warm.
    pub warm_serving: Option<serde_json::Map<String, serde_json::Value>>,
    /// What an earlier run of this model on this machine filled in, and when that run was made:
    /// an engine this run did not measure (by its key), or scratchy's frozen launches
    /// ([`BORROWED_FROZEN`]). Empty for the numbers this run measured itself.
    #[serde(skip)]
    pub borrowed: BTreeMap<String, Utc>,
}

/// The [`Model::borrowed`] key for scratchy's frozen launches.
pub const BORROWED_FROZEN: &str = "scratchy frozen";

#[derive(Clone, Deserialize)]
pub struct Footprint {
    pub build_seconds: Option<u32>,
    pub binary_bytes: Option<u64>,
}

#[derive(Clone, Deserialize)]
pub struct Ollama {
    pub tag: Option<String>,
    pub quantization: Option<String>,
}

/// The startup scenarios a cache ladder steps through.
#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Scenario {
    /// First launch after memory and scratchy's weights cache are cleared.
    Frozen,
    /// A normal relaunch.
    Cold,
    /// Requests to a server already running.
    Warm,
}

/// One launch (or request) of a cache ladder.
#[derive(Deserialize, Clone)]
pub struct Rep {
    pub scenario: Scenario,
}

/// One dataset workload at one users count, as `scr bench serve --dataset-name <workload>`
/// measured it: answers ending on their own, every engine sent the same tasks.
#[derive(Deserialize, Clone, Debug)]
pub struct TaskCell {
    pub workload: String,
    /// The cell's load key: its users at once, sent stacked. A run that times cells open loop
    /// records `load` too, and then its key is a rate step (1, 2, ... of
    /// `config.scaling.task_rate_steps`), 0 for the 1-user `base` cell the rates are fractions of.
    /// Cells of one key are the same load.
    pub conc: u32,
    /// How the cell was loaded: "rate" (open loop at `request_rate`), "base", or "users" (stacked,
    /// at `conc` users). None where a run did not record it: users, stacked.
    #[serde(default)]
    pub load: Option<String>,
    /// The requests a second it was offered, open loop; None for a closed loop.
    #[serde(default)]
    pub request_rate: Option<f64>,
    pub completed: Option<u32>,
    #[serde(default)]
    pub failed: Option<u32>,
    pub median_ttft_ms: Option<f64>,
    #[serde(default)]
    pub median_e2el_ms: Option<f64>,
    /// The median request's time per output token, and the cell's output tokens a second: its
    /// users curves. None in runs from before the run file kept them.
    #[serde(default)]
    pub median_tpot_ms: Option<f64>,
    #[serde(default)]
    pub output_throughput: Option<f64>,
    /// Answer tokens a task took, on average.
    #[serde(default)]
    pub mean_output_tokens: Option<f64>,
    /// Every answer token the cell's requests delivered.
    #[serde(default)]
    pub total_output_tokens: Option<u64>,
    /// Prompt tokens the server's cache served, on average; None where it sent no count.
    #[serde(default)]
    pub mean_cached_tokens: Option<f64>,
    /// The share of answers right, by the dataset's own text scoring; None where nothing is
    /// scored (chat turns, the shared-prefix questions).
    #[serde(default)]
    pub accuracy: Option<f64>,
    /// Answers that ran to their cap rather than ending on their own.
    #[serde(default)]
    pub capped_answers: Option<u32>,
    /// Tasks sent, the denominator of accuracy (turns, for a conversation workload). None in runs
    /// from before it was recorded.
    #[serde(default)]
    pub num_tasks: Option<u32>,
    /// Whether its answers were forced to one length for timing (`--timed-answers`), so it is
    /// never scored; false for a scored cell and for cells from before it was recorded.
    #[serde(default)]
    pub timed_answers: bool,
    #[serde(default)]
    pub timed_out: bool,
    /// Each request's time to first token and end-to-end time, in the order they were sent; None
    /// for a request that failed. None for a cell that
    /// kept none: runs from before the run file kept them, and the sharegpt workload, which
    /// `bench serve` times as completions.
    #[serde(default)]
    pub ttfts_ms: Option<Vec<Option<f64>>>,
    #[serde(default)]
    pub e2els_ms: Option<Vec<Option<f64>>>,
    /// Each request's prompt tokens, as the server counted them, and its time per output token,
    /// in the order sent: so a cell can be read by prompt length ([`super::buckets`]). None for a
    /// request that failed, sent no count, or answered one token; None for a cell from before.
    #[serde(default)]
    pub prompt_tokens: Option<Vec<Option<u32>>>,
    /// Accuracy by the group its dataset labels its tasks with (MuSiQue's hop count, as a key:
    /// "2", "3", "4"), each over its tasks sent. None in runs from before it was recorded.
    #[serde(default)]
    pub accuracy_by_group: Option<BTreeMap<String, Option<f64>>>,
    /// Each request's task, in the order sent, its group (MuSiQue's hop count), and whether it was
    /// right (None where it was not scored): so a cell can be cut to the tasks another run asked
    /// ([`TaskCell::head`]). None in runs from before they were recorded.
    #[serde(default)]
    pub task_ids: Option<Vec<String>>,
    #[serde(default)]
    pub task_groups: Option<Vec<Option<u32>>>,
    #[serde(default)]
    pub task_right: Option<Vec<Option<bool>>>,
    /// Which share of MuSiQue's dev set the cell drew its tasks from (`bench serve --task-share`,
    /// "2/3"), the head of it it asked: None in runs from before, whose cells drew theirs apart.
    #[serde(default)]
    pub task_share: Option<String>,
    /// Each request's joules, in the order sent: the power log's joules over the cell shared among
    /// the requests in flight (`backends/metal/scripts/cell_energy.py` `per_request`), so a cell's
    /// requests sum to its joules. None for a request that failed, and for a cell from before it
    /// was recorded.
    #[serde(default)]
    pub task_joules: Option<Vec<Option<f64>>>,
    /// Each request's joules before its first token, and after it (`cell_energy.py` `per_phase`):
    /// measured only where the cell's requests ran one at a time, so a sample's joules are one
    /// request's one phase. None for a request that failed, for a cell whose requests overlapped,
    /// and for a cell from before they were recorded.
    #[serde(default)]
    pub task_prefill_joules: Option<Vec<Option<f64>>>,
    #[serde(default)]
    pub task_decode_joules: Option<Vec<Option<f64>>>,
    /// Each request's tokens after its first: what its TPOT divides its decode time by (`bench
    /// serve`'s `task_decode`), so its decode joules read per token over the same tokens. None where
    /// it timed no decode, and for a cell from before it was recorded.
    #[serde(default)]
    pub decode_tokens: Option<Vec<Option<u64>>>,
    #[serde(default)]
    pub tpots_ms: Option<Vec<Option<f64>>>,
    /// When the run this cell was borrowed from was made: a quick run's rival numbers, from the
    /// newest earlier run that measured the same workload at the same users count and task cap.
    /// None for a cell this run measured itself.
    #[serde(skip)]
    pub borrowed_from: Option<Utc>,
    /// What the cell's requests cost in energy, from the power log over the wall clock they ran:
    /// None in runs from before cells kept it.
    #[serde(default)]
    pub energy: Option<Energy>,
    /// How many of its guessed tokens scratchy's speed-up helper kept; None where the server
    /// guessed none, or the run did not record it.
    #[serde(default)]
    pub spec_decode: Option<Drafts>,
}

/// What scratchy's server drafted with (`backends/metal/scripts/bench_metal_matrix.sh`
/// `spec_decode`): the helper (`dflash2`, `mtp`), its repo, and the tokens it guesses a step; or
/// none, and the server's own words why.
#[derive(Clone, Deserialize, Debug, PartialEq)]
pub struct SpecDecode {
    pub drafter: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub drafts_per_step: Option<u32>,
    #[serde(default)]
    pub why: Option<String>,
}

/// A cell's speculative decoding, over its requests: the tokens scratchy's helper guessed, and
/// those the model kept.
#[derive(Clone, Copy, Deserialize, Debug, PartialEq)]
pub struct Drafts {
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
}

/// A cell's energy (`backends/metal/scripts/cell_energy.py`): the CPU, GPU and ANE counters'
/// joules over the window its requests ran, the Mac's idle floor in them, DRAM not; and per
/// request sent, per output token and, on a scored cell, per right answer (None where none was
/// right).
#[derive(Clone, Deserialize, Debug, PartialEq)]
pub struct Energy {
    pub soc_j: f64,
    pub window_s: f64,
    #[serde(default)]
    pub j_per_request: Option<f64>,
    #[serde(default)]
    pub j_per_output_token: Option<f64>,
    #[serde(default)]
    pub j_per_right_answer: Option<f64>,
}

impl TaskCell {
    /// This cell cut to its first `n` requests: the tasks a cell of fewer asked from the same
    /// share of the dev set (`--task-share`), which are the head of this one's. Its per-request
    /// numbers, medians and accuracy are over those alone. What the cell kept only as a whole stays
    /// the whole cell's: its energy, answer and cached tokens a request, output throughput and
    /// drafts; its counts of answers cut off or opened as reasoning, in proportion. None where it
    /// kept no tasks, or fewer than `n`.
    pub fn head(&self, n: usize) -> Option<TaskCell> {
        let whole = self
            .task_ids
            .as_ref()
            .map(Vec::len)
            .filter(|&w| w >= n && n > 0)?;
        fn cut<T: Clone>(v: &Option<Vec<T>>, n: usize) -> Option<Vec<T>> {
            v.as_ref().map(|v| v[..n.min(v.len())].to_vec())
        }
        let median = |v: &Option<Vec<Option<f64>>>| {
            (v.as_ref()).and_then(|v| super::numbers::median(v.iter().flatten().copied().collect()))
        };
        let (ttfts, e2els, tpots) = (
            cut(&self.ttfts_ms, n),
            cut(&self.e2els_ms, n),
            cut(&self.tpots_ms, n),
        );
        let (right, groups) = (cut(&self.task_right, n), cut(&self.task_groups, n));
        let completed = (e2els.as_ref().or(ttfts.as_ref())).map(|v| v.iter().flatten().count());
        // Over the tasks scored, a failed or cut-off one counted wrong, as bench serve scores.
        let share = |rs: &mut dyn Iterator<Item = bool>| {
            let (k, of) = rs.fold((0usize, 0usize), |(k, of), r| (k + usize::from(r), of + 1));
            (of > 0).then(|| k as f64 / of as f64)
        };
        let accuracy = right
            .as_ref()
            .and_then(|r| share(&mut r.iter().flatten().copied()));
        let accuracy_by_group = right.as_ref().zip(groups.as_ref()).map(|(r, g)| {
            let mut by: BTreeMap<String, Vec<bool>> = BTreeMap::new();
            for (r, g) in r.iter().zip(g) {
                if let (Some(r), Some(g)) = (r, g) {
                    by.entry(g.to_string()).or_default().push(*r);
                }
            }
            (by.into_iter())
                .map(|(g, rs)| (g, share(&mut rs.into_iter())))
                .collect()
        });
        let part =
            |k: Option<u32>| k.map(|k| (f64::from(k) * n as f64 / whole as f64).round() as u32);
        Some(TaskCell {
            num_tasks: Some(n as u32),
            completed: completed.map(|c| c as u32),
            failed: completed.map(|c| (n - c) as u32),
            median_ttft_ms: median(&ttfts),
            median_e2el_ms: median(&e2els),
            median_tpot_ms: median(&tpots),
            accuracy: accuracy.or(self.accuracy.filter(|_| right.is_none())),
            accuracy_by_group: accuracy_by_group.or_else(|| self.accuracy_by_group.clone()),
            capped_answers: part(self.capped_answers),
            total_output_tokens: (self.total_output_tokens)
                .map(|t| (t as f64 * n as f64 / whole as f64).round() as u64),
            ttfts_ms: ttfts,
            e2els_ms: e2els,
            tpots_ms: tpots,
            prompt_tokens: cut(&self.prompt_tokens, n),
            task_ids: cut(&self.task_ids, n),
            task_groups: groups,
            task_right: right,
            task_joules: cut(&self.task_joules, n),
            task_prefill_joules: cut(&self.task_prefill_joules, n),
            task_decode_joules: cut(&self.task_decode_joules, n),
            decode_tokens: cut(&self.decode_tokens, n),
            ..self.clone()
        })
    }

    /// Answer tokens a task took, on average: as recorded, or from the cell's total where only
    /// that is (a ShareGPT single-turn cell, timed on the completions path).
    pub fn answer_tokens(&self) -> Option<f64> {
        self.mean_output_tokens.or_else(|| {
            let n = self.completed.filter(|&n| n > 0)?;
            Some(self.total_output_tokens? as f64 / f64::from(n))
        })
    }

    /// Whether it measured anything: some request answered.
    pub fn measured(&self) -> bool {
        self.completed.unwrap_or(0) > 0 && !self.timed_out
    }
}

/// A size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bytes(pub u64);

impl Bytes {
    /// In MiB (2²⁰ bytes), as the runner records memory.
    pub fn mib(self) -> f64 {
        self.0 as f64 / (1u64 << 20) as f64
    }
}

/// Each MLX checkpoint's weights: the `.safetensors` files scratchy and mlx-lm
/// load, summed from the Hugging Face API (main, 2026-10-12). ollama runs its
/// own build of the same model, named on its row.
const WEIGHTS: [(&str, Bytes); 22] = [
    (
        "mlx-community/granite-3.3-2b-instruct-4bit",
        Bytes(1_425_458_043),
    ),
    (
        "mlx-community/Qwen2.5-7B-Instruct-4bit",
        Bytes(4_284_346_255),
    ),
    (
        "mlx-community/gemma-4-26b-a4b-it-4bit",
        Bytes(15_341_205_776),
    ),
    // This round's models, from the same API (main, 2026-10-12).
    ("mlx-community/Qwen3.6-35B-A3B-4bit", Bytes(20_402_204_271)),
    ("mlx-community/Qwen3.6-27B-4bit", Bytes(16_054_541_599)),
    ("mlx-community/gemma-4-31b-it-4bit", Bytes(18_412_016_676)),
    ("mlx-community/GLM-4.5-Air-3bit", Bytes(46_786_574_771)),
    // The one-model-per-class round, small and large, from the same API (main, 2026-10-20).
    // The same files, byte for byte: the project's copy, and the personal repo runs before it name.
    ("scratchery/gpt-oss-20b-4bit", Bytes(11_774_668_888)),
    ("jesusoctavioas/gpt-oss-20b-mlx-4Bit", Bytes(11_774_668_888)),
    ("scratchery/gpt-oss-120b-3bit", Bytes(51_448_416_856)),
    (
        "mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit",
        Bytes(17_775_428_300),
    ),
    (
        "mlx-community/NVIDIA-Nemotron-3-Super-120B-A12B-OptiQ-2bit",
        Bytes(47_460_151_014),
    ),
    (
        "scratchery/Qwen3.5-122B-A10B-OptiQ-2bit-mtp",
        Bytes(48_263_329_425),
    ),
    ("mlx-community/granite-4.1-8b-4bit", Bytes(5_238_406_779)),
    ("mlx-community/granite-4.1-30b-4bit", Bytes(18_041_976_573)),
    ("ibm-granite/granite-4.2-3b-q4-mlx", Bytes(2_059_005_430)),
    ("ibm-granite/granite-4.2-8b-q4-mlx", Bytes(4_945_853_970)),
    ("ibm-granite/granite-4.2-30b-q4-mlx", Bytes(16_469_111_945)),
    // The dense class's small model from 2026-11-19, from the same API (main).
    (
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
        Bytes(1_736_293_090),
    ),
    // The MLA class's model from 2026-11-25, from the same API (main).
    ("mlx-community/GLM-4.7-Flash-4bit", Bytes(16_852_441_819)),
    // The OptiQ checkpoints the bench moved to on 2026-11-30: GLM's with its mtp.safetensors
    // head, which scratchy loads, and gpt-oss-20b's MXFP4 experts.
    ("scratchery/GLM-4.7-Flash-OptiQ-3bit", Bytes(13_862_570_863)),
    (
        "mlx-community/gpt-oss-20b-OptiQ-4bit",
        Bytes(11_623_702_006),
    ),
];

impl Model {
    /// Its checkpoint's weights; every model a run names has them (`load`
    /// fails the build otherwise).
    pub fn weights(&self) -> Option<Bytes> {
        WEIGHTS
            .iter()
            .find(|(id, _)| *id == self.model_id)
            .map(|&(_, b)| b)
    }
}

/// Where in the scaling sweep a cell sits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum At {
    /// Offered concurrent users, at the base shape.
    Conc(u32),
    /// Prompt tokens, at the base answer size and users.
    Input(u32),
    /// Answer tokens, at the base prompt size and users.
    Output(u32),
    /// Prompt × answer tokens, at the cell's own users (`Cell::users`).
    Grid { input: u32, output: u32 },
}

/// One `bench serve` cell of the scaling sweep.
#[derive(Deserialize, Clone)]
#[serde(try_from = "RawCell")]
pub struct Cell {
    pub at: At,
    pub median_ttft_ms: Option<f64>,
    pub median_tpot_ms: Option<f64>,
    /// The median request's send-to-last-token time; None in runs from before the run file kept it.
    pub median_e2el_ms: Option<f64>,
    /// The median send-to-last-token time of the requests that answered to the cell's length,
    /// where the run file kept its requests ([`Run::mark_short`]); None where none did.
    pub answered_e2el_ms: Option<f64>,
    pub output_throughput: Option<f64>,
    pub completed: Option<u32>,
    /// Requests that arrived in one piece and so were left out of TTFT/TPOT;
    /// absent (so 0) in runs from before it existed.
    pub unstreamed_requests: Option<u32>,
    /// Requests that errored or timed out: every number here then covers only
    /// the completed ones. Absent (so 0) in runs from before it existed.
    pub failed: Option<u32>,
    /// The server's peak memory footprint during the cell.
    pub server_mem_peak_mib: Option<f64>,
    /// A grid cell's users at once; None in runs from before the grid had its
    /// own, which ran it at the base users count.
    pub users: Option<u32>,
    /// The answer tokens its requests delivered; None in runs from before
    /// the run file kept it.
    pub total_output_tokens: Option<u64>,
    /// Whether the server it measured had stopped answering, in a run from before the bench
    /// counted that itself ([`Run::mark_dead`]).
    pub dead: bool,
    /// Whether its peak memory reads below the model's own weights ([`Run::mark_mem_below_weights`]),
    /// so it is no reading of the process.
    pub mem_below_weights: bool,
    /// Whether its first token came sooner than its prompt can be read ([`Run::mark_ttft_too_soon`]),
    /// so its TTFT, and the TPOT taken from it, are no reading of the engine.
    #[serde(skip)]
    pub ttft_too_soon: bool,
    /// The client never finished it (the run's `cell_timeout_s`), so every request counts as
    /// failed: too slow, not out of memory.
    pub timed_out: bool,
    /// The bench's verdict that the server it measured answered with almost nothing (a scratchy
    /// cell under half its answer tokens): its requests are recorded failed ([`Run::mark_dead`]).
    pub dead_server: bool,
    /// The share of the answer tokens asked for that a live cell delivered, where its answers came
    /// back short ([`Run::mark_short`]); None where they ran to length or it can't say.
    pub short: Option<f64>,
    /// Every request it sent, over all its repeats; None in runs from before the run file kept them.
    pub requests: Option<Requests>,
    /// What its requests cost in energy, over all its repeats; None in runs from before cells
    /// kept it.
    pub energy: Option<Energy>,
    /// How many of its guessed tokens scratchy's speed-up helper kept, over all its repeats.
    pub spec_decode: Option<Drafts>,
}

/// A cell's requests, in the order each repeat sent them: parallel arrays, one entry a request.
/// A timing is None where the request was not timed: it failed, or (TTFT and TPOT) its answer
/// arrived in one piece.
#[derive(Deserialize, Clone)]
pub struct Requests {
    /// Which of the cell's repeats it was in, from 0; each repeat ran on the same server.
    pub rep: Vec<u32>,
    pub ttft_ms: Vec<Option<f64>>,
    pub tpot_ms: Vec<Option<f64>>,
    pub e2el_ms: Vec<Option<f64>>,
    /// The answer tokens each delivered; empty in runs from before the run file kept them.
    #[serde(default)]
    pub output_tokens: Vec<Option<u64>>,
}

impl Requests {
    /// [`of`](Self::of), less, for the end-to-end time, the requests whose answer came back short
    /// of `asked` tokens: a shorter answer is less work, not a faster one. A request with no count
    /// (a run from before the file kept them) stays in.
    pub fn answered(
        &self,
        t: RequestTiming,
        asked: u32,
    ) -> impl Iterator<Item = (u32, Option<f64>)> + '_ {
        let full = move |i: usize| {
            t != RequestTiming::E2el
                || (self.output_tokens.get(i).copied().flatten())
                    .is_none_or(|n| n >= u64::from(asked))
        };
        (self.of(t).enumerate())
            .filter(move |&(i, _)| full(i))
            .map(|(_, timing)| timing)
    }

    /// Each request's value of one timing, with its repeat.
    pub fn of(&self, t: RequestTiming) -> impl Iterator<Item = (u32, Option<f64>)> + '_ {
        let vs = match t {
            RequestTiming::Ttft => &self.ttft_ms,
            RequestTiming::Tpot => &self.tpot_ms,
            RequestTiming::E2el => &self.e2el_ms,
        };
        self.rep.iter().copied().zip(vs.iter().copied())
    }
}

/// A timing every request has its own value of.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RequestTiming {
    Ttft,
    Tpot,
    E2el,
}

impl RequestTiming {
    pub const ALL: [RequestTiming; 3] = [
        RequestTiming::Ttft,
        RequestTiming::Tpot,
        RequestTiming::E2el,
    ];

    pub fn title(self) -> &'static str {
        match self {
            RequestTiming::Ttft => "time to first token",
            RequestTiming::Tpot => "time per output token",
            RequestTiming::E2el => "end-to-end time",
        }
    }
}

impl Cell {
    /// The answer tokens each of its requests asked for: its rung's, or the run's `base` length.
    pub fn asked(&self, base: Option<u32>) -> Option<u32> {
        match self.at {
            At::Grid { output, .. } | At::Output(output) => Some(output),
            At::Conc(_) | At::Input(_) => base,
        }
    }

    /// The end-to-end time the page scores: over the requests that answered to length where the
    /// run file kept its requests ([`Cell::answered_e2el_ms`]), else the bench's own median.
    pub fn e2el_ms(&self) -> Option<f64> {
        match self.requests {
            Some(_) => self.answered_e2el_ms,
            None => self.median_e2el_ms,
        }
    }

    /// The share of the answer tokens its completed requests asked for that they delivered: its
    /// answer length is its rung's, or the run's `base` one. None where it can't say: no count in
    /// the file, no request completed, or a count of 0 from requests that each got a first token,
    /// which is a server that sent no usage (the bench takes the count from it), not a dead one.
    fn delivered(&self, base: Option<u32>) -> Option<f64> {
        let asked = u64::from(self.asked(base)?) * u64::from(self.completed.filter(|&n| n > 0)?);
        let got = self.total_output_tokens?;
        if got == 0 && self.median_ttft_ms.is_some_and(|t| t > 0.0) && self.median_tpot_ms.is_some()
        {
            return None;
        }
        (asked > 0).then(|| got as f64 / asked as f64)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Axis {
    Conc,
    Input,
    Output,
    Grid,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawRung {
    Users(u32),
    Shape(String),
}

#[derive(Deserialize)]
struct RawCell {
    axis: Axis,
    rung: RawRung,
    median_ttft_ms: Option<f64>,
    median_tpot_ms: Option<f64>,
    #[serde(default)]
    median_e2el_ms: Option<f64>,
    output_throughput: Option<f64>,
    completed: Option<u32>,
    unstreamed_requests: Option<u32>,
    #[serde(default)]
    failed: Option<u32>,
    #[serde(default)]
    server_mem_peak_mib: Option<f64>,
    #[serde(default)]
    conc: Option<u32>,
    #[serde(default)]
    total_output_tokens: Option<u64>,
    #[serde(default)]
    timed_out: bool,
    #[serde(default)]
    dead_server: bool,
    #[serde(default)]
    requests: Option<Requests>,
    #[serde(default)]
    energy: Option<Energy>,
    #[serde(default)]
    spec_decode: Option<Drafts>,
}

impl TryFrom<RawCell> for Cell {
    type Error = String;
    fn try_from(c: RawCell) -> Result<Self, String> {
        let at = match (c.axis, c.rung) {
            (Axis::Conc, RawRung::Users(n)) => At::Conc(n),
            (Axis::Input, RawRung::Users(n)) => At::Input(n),
            (Axis::Output, RawRung::Users(n)) => At::Output(n),
            (Axis::Grid, RawRung::Shape(s)) => {
                let shape = s
                    .split_once('x')
                    .and_then(|(i, o)| Some((i.parse().ok()?, o.parse().ok()?)));
                let (input, output) =
                    shape.ok_or_else(|| format!("grid rung {s:?} is not <input>x<output>"))?;
                At::Grid { input, output }
            }
            (Axis::Conc | Axis::Input | Axis::Output, RawRung::Shape(s)) => {
                return Err(format!("rung {s:?} is not a count"));
            }
            (Axis::Grid, RawRung::Users(n)) => {
                return Err(format!("grid rung {n} is not <input>x<output>"));
            }
        };
        Ok(Cell {
            at,
            median_ttft_ms: c.median_ttft_ms,
            median_tpot_ms: c.median_tpot_ms,
            median_e2el_ms: c.median_e2el_ms,
            answered_e2el_ms: None,
            output_throughput: c.output_throughput,
            completed: c.completed,
            unstreamed_requests: c.unstreamed_requests,
            failed: c.failed,
            server_mem_peak_mib: c.server_mem_peak_mib,
            users: c.conc,
            total_output_tokens: c.total_output_tokens,
            dead: false,
            mem_below_weights: false,
            ttft_too_soon: false,
            timed_out: c.timed_out,
            dead_server: c.dead_server,
            short: None,
            requests: c.requests,
            energy: c.energy,
            spec_decode: c.spec_decode,
        })
    }
}
