//! data/cuda/*.json.gz — the H100 runs the page charts.
//!
//! One file per run, named `<date>-<sha8>.json.gz`: the day of the run and the commit scratchy
//! ran. A run holds both servers' provenance — scratchy and vLLM on the same H100, in the same
//! pod, one after the other — the models with their pinned checkpoints, the cells, and
//! everything the page says about that run alone (the open levers, the notes under a section).
//! A new run is one new file, and nothing on the page speaks for an older one.
//!
//! A schema 1 run is one request at a time. A schema 2 run is a matrix: its latency and throughput
//! cells sit at a concurrency (`conc`, one of its `concurrencies`) as well as a prompt length, and
//! each may leave out a side the run did not measure.
//!
//! A cell this run did not measure itself names where its value comes from (`carried`), and the
//! page tags it. Every struct refuses fields it does not know, so a misspelt key fails the build
//! rather than dropping out of the page.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A whole run.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub schema: u32,
    /// The day of the run, "2026-11-30": the file is named for it.
    pub date: String,
    /// The GPU both servers ran on: "NVIDIA H100 80GB HBM3".
    pub gpu: String,
    /// Where: the node pool, the driver, one pod per model.
    pub host: String,
    /// The prompt lengths the cells sit at, by name ("128": 128), each above 0.
    pub contexts: BTreeMap<String, u32>,
    /// The matrix's rows, the requests in flight at once, ascending: schema 2 only. A schema 1
    /// run has none and reads as `[1]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub concurrencies: Vec<u32>,
    /// The output tokens every request asks for: schema 2 only (a schema 1 run asked 128).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u32>,
    pub vllm: Provenance,
    pub scratchy: Provenance,
    pub models: Vec<Model>,
    #[serde(default)]
    pub cells: Vec<Cell>,
    /// The PRs merged on scratchy's side since the previous run, "#978"; None for a first run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<String>,
    /// What those PRs did, one row each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moved: Vec<Moved>,
    /// The work still open where vLLM leads, or a comparison the page cannot make yet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levers: Vec<Lever>,
    /// Paragraphs under a section, after its charts.
    #[serde(default)]
    pub notes: Notes,
}

/// One side's provenance: when, what and how its half of the run ran.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub measured: String,
    /// vLLM's version, "0.31.0".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// scratchy's commit, the full sha: the file is named for its first eight characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// The image the side served from, with its digest; None when it was installed in the pod.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    pub harness: String,
}

impl Provenance {
    /// The commit's first eight characters, as the run's file is named.
    pub fn sha8(&self) -> &str {
        self.commit.as_deref().map_or("", |c| &c[..c.len().min(8)])
    }
}

/// One model the run served: its stem, and the checkpoint both servers loaded.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// scratchy's model stem, "qwen3.8-27b-text-only": the cells name it.
    pub model: String,
    /// The name the page shows, "Qwen3.8-27B".
    pub name: String,
    pub checkpoint: String,
    pub revision: String,
    pub quant: String,
    /// How many of the coherence prompts agree with vLLM's greedy answer, "5/5".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<String>,
    /// The `cuda` binary scratchy served this model from, the one its image holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary: Option<Binary>,
}

/// A built binary: its digest and size.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Binary {
    pub sha256: String,
    pub size_bytes: u64,
}

/// One row of "What moved": a change and what it did, in numbers.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Moved {
    pub pr: String,
    pub what: String,
}

/// One row of "Open levers": where, and the work.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lever {
    pub lever: String,
    pub work: String,
}

/// Each section's closing paragraphs.
#[derive(Default, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Notes {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latency: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub start: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memory: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub throughput: Vec<String>,
    /// Under "Open levers": what comes next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levers: Vec<String>,
    /// Under the matrix: why a row or a side is absent, for example.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matrix: Vec<String>,
}

/// What a cell measures.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Deserialize, Serialize)]
pub enum Metric {
    /// Time to first token, ms.
    #[serde(rename = "ttft_ms")]
    Ttft,
    /// Time per output token, ms.
    #[serde(rename = "tpot_ms")]
    Tpot,
    /// Output tokens per second.
    #[serde(rename = "tok_s")]
    TokS,
    /// From an empty pod to the first answer, s.
    #[serde(rename = "start_s")]
    Start,
    /// The GPU memory the server held at its peak, MiB.
    #[serde(rename = "peak_gpu_mib")]
    PeakGpu,
    /// The container image, MB.
    #[serde(rename = "image_mb")]
    Image,
}

impl Metric {
    pub fn label(self) -> &'static str {
        match self {
            Metric::Ttft => "time to first token",
            Metric::Tpot => "time per output token",
            Metric::TokS => "throughput",
            Metric::Start => "start time",
            Metric::PeakGpu => "peak GPU memory",
            Metric::Image => "image size",
        }
    }

    /// The short name a table column or tile carries it under.
    pub fn short(self) -> &'static str {
        match self {
            Metric::Ttft => "TTFT",
            Metric::Tpot => "TPOT",
            Metric::TokS => "tok/s",
            Metric::Start => "start",
            Metric::PeakGpu => "peak GPU",
            Metric::Image => "image",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Metric::Ttft | Metric::Tpot => "ms",
            Metric::TokS => "tok/s",
            Metric::Start => "s",
            Metric::PeakGpu => "MiB",
            Metric::Image => "MB",
        }
    }

    /// Whether more is better: throughput only.
    pub fn higher_is_better(self) -> bool {
        self == Metric::TokS
    }

    /// Whether its cells sit at a prompt length (`context`), or name a scenario instead.
    pub fn has_context(self) -> bool {
        matches!(self, Metric::Ttft | Metric::Tpot | Metric::TokS)
    }
}

/// How a start, image or memory cell was set up.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scenario {
    /// Start time from the engine's image, the weights already on disk: a new replica.
    ImageStaged,
    /// Start time from the engine's image, the weights downloaded first.
    ImageDownload,
    /// Start time installing the engine in a minimal pod, today's path.
    Install,
    /// The image as a node pulls it.
    Compressed,
    /// The image as it sits on disk.
    Unpacked,
    /// Each server's own default memory budget.
    Default,
    /// vLLM's KV cache cut to one 8,192-token request, as scratchy reserves.
    KvMatched,
}

impl Scenario {
    pub fn label(self) -> &'static str {
        match self {
            Scenario::ImageStaged => "image, weights staged",
            Scenario::ImageDownload => "image, weights downloaded",
            Scenario::Install => "install in a minimal pod",
            Scenario::Compressed => "compressed",
            Scenario::Unpacked => "unpacked",
            Scenario::Default => "default",
            Scenario::KvMatched => "KV cache matched",
        }
    }

    /// start.sh's name for a start scenario: `s1`, `s2`, `s3`.
    pub fn of_start(s: &str) -> Option<Scenario> {
        match s {
            "s1" => Some(Scenario::ImageStaged),
            "s2" => Some(Scenario::ImageDownload),
            "s3" => Some(Scenario::Install),
            _ => None,
        }
    }

    /// The metric a scenario belongs to.
    pub fn metric(self) -> Metric {
        match self {
            Scenario::ImageStaged | Scenario::ImageDownload | Scenario::Install => Metric::Start,
            Scenario::Compressed | Scenario::Unpacked => Metric::Image,
            Scenario::Default | Scenario::KvMatched => Metric::PeakGpu,
        }
    }
}

/// How a start found the engine's image on its node. A cold pull and a cached image are different
/// starts, so a start cell's key carries it and every run behind the cell had the same one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Pull {
    /// The node pulled the image.
    Cold,
    /// The node already had the image ("already present on machine"): nothing was pulled.
    Cached,
}

impl Pull {
    /// A run's pull, from its phases' `image_cached`.
    pub fn of(image_cached: bool) -> Pull {
        if image_cached {
            Pull::Cached
        } else {
            Pull::Cold
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Pull::Cold => "cold pull",
            Pull::Cached => "image cached",
        }
    }
}

/// One cell: both servers' value at one model, metric, and prompt length and concurrency or
/// scenario, with every run behind each headline. A schema 1 cell is one request at a time.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub model: String,
    pub metric: Metric,
    /// The prompt length, one of the run's `contexts`: latency and throughput cells only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// The setup: start, image and memory cells only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<Scenario>,
    /// How every run behind both headlines found its image: start cells only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pull: Option<Pull>,
    /// The requests in flight at once, one of the run's `concurrencies`: written only above 1, so
    /// a schema 1 file round-trips unchanged.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub conc: u32,
    /// Each side's headline. A schema 2 latency or throughput cell may leave one side out, which
    /// reads as NaN: not measured, never 0. JSON has no NaN, so only an absent side is one.
    #[serde(default = "unmeasured", skip_serializing_if = "is_unmeasured")]
    pub vllm: f64,
    #[serde(default = "unmeasured", skip_serializing_if = "is_unmeasured")]
    pub scratchy: f64,
    /// Every run behind each headline, in run order: each headline is its side's mean. A side not
    /// measured has none.
    pub reps: Reps,
    /// Each side's 99th-percentile TTFT or TPOT, ms, the mean over its runs as the headline is:
    /// TTFT and TPOT cells of a schema 2 run only. The data file's alone; the page draws nothing
    /// from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99: Option<P99>,
    /// Where the start time went, per side: start cells only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phases: Option<SidePhases>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Where the values come from when this run did not measure them: a file, a comment URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carried: Option<String>,
}

fn one() -> u32 {
    1
}

fn is_one(n: &u32) -> bool {
    *n == 1
}

fn unmeasured() -> f64 {
    f64::NAN
}

fn is_unmeasured(v: &f64) -> bool {
    v.is_nan()
}

/// Each side's p99, absent where the side was not measured.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct P99 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vllm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratchy: Option<f64>,
}

/// The runs behind a cell's headlines, per side.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reps {
    pub vllm: Vec<f64>,
    pub scratchy: Vec<f64>,
}

/// A start cell's runs, per side, in the order of its `reps`: each run's phases, so the page
/// shows where each start's time went. Every run has the cell's `pull`.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SidePhases {
    pub vllm: Vec<Phases>,
    pub scratchy: Vec<Phases>,
}

/// Where one side's start time went, s: from the pod's creation to the first answer. Which phases
/// a scenario's clock counts is [`Scenario::clock`]'s.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Phases {
    /// Whether the node already had the image ("already present on machine"), so nothing was
    /// pulled.
    pub image_cached: bool,
    /// Pod created → scheduled.
    pub schedule: f64,
    /// The kubelet's "Pulling" → "Pulled".
    pub pull: f64,
    /// Container start → the engine ready to run (the install scenario only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install: Option<f64>,
    /// Download start → the pinned files present and checked (the download and install
    /// scenarios).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<f64>,
    /// Server process start → `GET /v1/models` answers.
    pub server_init: f64,
    /// The France request sent → its answer back.
    pub first_answer: f64,
    /// The part of a wall clock no phase covers (the container start after the pull, the
    /// downloader's own setup, the gaps between stamps): the download and install scenarios.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unaccounted: Option<f64>,
}

impl Phases {
    /// Every phase, named, in order; a phase the scenario has none of is absent.
    pub fn named(&self) -> Vec<(&'static str, f64)> {
        let mut out = vec![("schedule", self.schedule), ("pull", self.pull)];
        out.extend(self.install.map(|v| ("install", v)));
        out.extend(self.weights.map(|v| ("weights", v)));
        out.extend([
            ("server init", self.server_init),
            ("first answer", self.first_answer),
        ]);
        out
    }

    /// The phases `scenario`'s clock counts, summed: the staged start leaves the download out
    /// (it ran before the clock), the download and install scenarios run on the wall clock.
    pub fn clock(&self, scenario: Scenario) -> f64 {
        let counted = self.schedule + self.pull + self.server_init + self.first_answer;
        match scenario {
            Scenario::ImageStaged => counted,
            Scenario::ImageDownload => counted + self.weights.unwrap_or(0.0),
            _ => counted + self.weights.unwrap_or(0.0) + self.install.unwrap_or(0.0),
        }
    }
}

impl Cell {
    /// How many times better scratchy is than vLLM at this cell: faster, smaller, or more
    /// tokens per second. NaN where a side was not measured.
    pub fn ratio(&self) -> f64 {
        if self.metric.higher_is_better() {
            self.scratchy / self.vllm
        } else {
            self.vllm / self.scratchy
        }
    }
}
