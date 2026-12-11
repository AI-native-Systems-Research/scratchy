//! data/spyre/*.json.gz — the A/B sweeps the page charts.
//!
//! One file per sweep, named `<date>-<sha8>.json.gz`: the day of the sweep and
//! the commit scratchy's side ran. A sweep holds both stacks' measurements:
//! torch-spyre and scratchy are measured by their own harnesses (the
//! file says which), so a cell is a bucket, not a matched prompt — compare
//! ratios, not absolutes. It also holds everything the page says about that
//! sweep alone (what moved since the last one, the levers left, the notes
//! under a section, a target): a new sweep is one new file, and nothing on
//! the page speaks for an older one. `.claude/skills/spyre-bench` is how to
//! write one.
//!
//! Every struct refuses fields it does not know, so a misspelt key fails the
//! build rather than dropping out of the page.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::charts::{Better, NOISE};

/// A whole A/B sweep.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sweep {
    pub schema: u32,
    /// The day of the sweep, "2026-10-17": the file is named for it.
    pub date: String,
    /// The context buckets the cells sit in, and the prompt tokens each
    /// bucket means on scratchy's side ("~1k": 1051 — the lengths the two
    /// harnesses used differ, so a bucket is the honest unit).
    #[serde(default)]
    pub contexts: BTreeMap<String, u32>,
    pub torch_spyre: Provenance,
    pub triton_scratchy: Provenance,
    pub cells: Vec<Cell>,
    /// Why torch-spyre has no value at a stem scratchy served, by the
    /// stem's name ([`stem_name`]): "torch-spyre does not boot it: …". Each
    /// reason is stated here once, for every cell of its stem in [`Sweep::solo`].
    #[serde(default)]
    pub torch_absent: BTreeMap<String, String>,
    /// The cells only scratchy measured, at stems [`Sweep::torch_absent`]
    /// gives a reason for. They have no ratio: the heat map draws them hatched,
    /// with scratchy's value and torch-spyre's reason.
    #[serde(default)]
    pub solo: Vec<Solo>,
    /// The PRs merged on scratchy's side since the previous sweep,
    /// "#563–#583"; None for a first sweep.
    #[serde(default)]
    pub since: Option<String>,
    /// What those PRs did, one row each.
    #[serde(default)]
    pub moved: Vec<Moved>,
    /// The work still open where torch-spyre leads (or a target is unmet).
    #[serde(default)]
    pub levers: Vec<Lever>,
    /// Paragraphs under a section, after its charts.
    #[serde(default)]
    pub notes: Notes,
    /// A cell's target, beyond parity: a headline tile of its own.
    #[serde(default)]
    pub target: Option<Target>,
}

/// One row of "What moved": a change and what it did, in numbers.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Moved {
    /// The PR, or PRs: "#566–#568".
    pub pr: String,
    pub what: String,
}

/// One row of "Open levers": where, and the work.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lever {
    /// The cell or theme: "8b 10k decode".
    pub lever: String,
    pub work: String,
}

/// Each section's closing paragraphs.
#[derive(Default, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Notes {
    #[serde(default)]
    pub decode: Vec<String>,
    #[serde(default)]
    pub prefill: Vec<String>,
    #[serde(default)]
    pub conc: Vec<String>,
    #[serde(default)]
    pub fp8: Vec<String>,
}

/// What one cell should reach, and why: the page sets it beside today's
/// value there.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// The tile's heading: "8b moonshot · short-context ITL".
    pub label: String,
    pub model: String,
    pub dtype: Dtype,
    pub metric: Metric,
    #[serde(default = "one")]
    pub conc: u32,
    /// The tensor-parallel degree the target's cell ran at (`Cell::tp`).
    #[serde(default = "one")]
    pub tp: u32,
    pub context: String,
    /// In the metric's unit (ms, or tok/s).
    pub value: f64,
    /// Where the target comes from: "cost-model peak 204.8 GB/s — …".
    pub why: String,
}

/// One side's provenance: when, where and how its half of the sweep ran.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub measured: String,
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub commit: Option<String>,
    pub harness: String,
}

impl Provenance {
    /// The commit's first eight characters, as the sweep's file is named.
    pub fn sha8(&self) -> &str {
        self.commit.as_deref().map_or("", |c| &c[..c.len().min(8)])
    }
}

/// What a cell measures.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub enum Metric {
    /// Inter-token latency, ms.
    #[serde(rename = "itl_ms")]
    Itl,
    /// Time to first token, ms.
    #[serde(rename = "ttft_ms")]
    Ttft,
    /// Decoded tokens per second.
    #[serde(rename = "tok_s")]
    TokS,
    /// A request's end-to-end latency, from sending it to its last token,
    /// ms: what a batched cell is judged by ([`crate::charts::LoadRow`]).
    #[serde(rename = "e2el_ms")]
    E2el,
}

impl Metric {
    pub fn label(self) -> &'static str {
        match self {
            Metric::Itl => "decode ITL",
            Metric::Ttft => "prefill TTFT",
            Metric::TokS => "throughput",
            Metric::E2el => "end-to-end latency",
        }
    }

    /// The short name a table column or tile carries it under.
    pub fn short(self) -> &'static str {
        match self {
            Metric::Itl => "ITL",
            Metric::Ttft => "TTFT",
            Metric::TokS => "tok/s",
            Metric::E2el => "E2EL",
        }
    }

    /// Its value axis's title: its name and unit.
    pub fn axis_title(self) -> &'static str {
        match self {
            Metric::Itl => "ITL ms",
            Metric::Ttft => "TTFT ms",
            Metric::TokS => "tok/s",
            Metric::E2el => "E2EL ms",
        }
    }

    pub fn better(self) -> Better {
        match self {
            Metric::TokS => Better::Higher,
            Metric::Itl | Metric::Ttft | Metric::E2el => Better::Lower,
        }
    }
}

/// The weights a cell ran.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    Fp16,
    Fp8,
}

impl Dtype {
    pub fn label(self) -> &'static str {
        match self {
            Dtype::Fp16 => "fp16",
            Dtype::Fp8 => "fp8",
        }
    }
}

/// One measured cell: both stacks' value at one model, dtype, metric,
/// tensor-parallel degree, concurrency and context bucket. The file states a
/// cell's values one of two ways, never both: `torch` and `scratchy` as one
/// number each (every sweep before the sampled ones), or `samples`, each
/// stack's values boot by boot — and then the page derives the values (each
/// stack's median) and the ratio's 95% interval from them.
#[derive(Clone, Deserialize)]
#[serde(try_from = "RawCell")]
pub struct Cell {
    pub model: String,
    pub dtype: Dtype,
    pub metric: Metric,
    /// The batch: requests decoded at once (1 when the file leaves it out).
    pub conc: u32,
    /// The tensor-parallel degree the cell ran at: the cards the model was
    /// sharded across, both stacks serving it that wide. 1 — the default, and
    /// what every file before the tp sweeps wrote — is the model whole on one
    /// card.
    pub tp: u32,
    /// The context bucket the cell sits in ("~1k"); a concurrency sweep's
    /// cells carry none.
    pub context: Option<String>,
    /// torch-spyre's value: as the file states it, or the median of its samples.
    pub torch: f64,
    /// scratchy's value: as the file states it, or the median of its samples.
    pub scratchy: f64,
    /// The 95% interval of [`Cell::ratio`], from the samples: present when both
    /// stacks were measured over at least two boots.
    pub interval: Option<(f64, f64)>,
    pub note: Option<String>,
}

/// Each stack's samples at one cell, boot by boot, in the metric's unit: a
/// boot's list holds one value per request (a TTFT, a request's median
/// inter-token latency) or one per pass (a throughput).
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Samples {
    pub torch: Vec<Vec<f64>>,
    pub scratchy: Vec<Vec<f64>>,
}

/// A cell as the file writes it; [`Cell`] is what the page reads.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCell {
    model: String,
    dtype: Dtype,
    metric: Metric,
    #[serde(default = "one")]
    conc: u32,
    #[serde(default = "one")]
    tp: u32,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    torch: Option<f64>,
    #[serde(default)]
    scratchy: Option<f64>,
    #[serde(default)]
    samples: Option<Samples>,
    #[serde(default)]
    note: Option<String>,
}

fn one() -> u32 {
    1
}

impl TryFrom<RawCell> for Cell {
    type Error = String;

    fn try_from(raw: RawCell) -> Result<Cell, String> {
        let RawCell {
            model,
            dtype,
            metric,
            conc,
            tp,
            context,
            torch,
            scratchy,
            samples,
            note,
        } = raw;
        let at = format!("{model} {}", metric.short());
        let (torch, scratchy, interval) = match (torch, scratchy, samples) {
            (Some(t), Some(s), None) => (t, s, None),
            (None, None, Some(samples)) => {
                for (side, boots) in [("torch", &samples.torch), ("scratchy", &samples.scratchy)] {
                    if boots.is_empty() || boots.iter().any(Vec::is_empty) {
                        return Err(format!(
                            "{at}: {side}'s samples need at least one boot, and \
                             every boot at least one value"
                        ));
                    }
                    if boots.iter().flatten().any(|v| !(v.is_finite() && *v > 0.0)) {
                        return Err(format!(
                            "{at}: every {side} sample must be measured and above 0"
                        ));
                    }
                }
                let t = median(samples.torch.iter().flatten().copied().collect());
                let s = median(samples.scratchy.iter().flatten().copied().collect());
                let interval = (samples.torch.len() >= 2 && samples.scratchy.len() >= 2)
                    .then(|| ratio_interval(metric.better(), &samples));
                (t, s, interval)
            }
            (_, _, Some(_)) => {
                return Err(format!(
                    "{at}: a cell states its samples or its two values, never both"
                ));
            }
            _ => {
                return Err(format!(
                    "{at}: a cell needs both `torch` and `scratchy`, or `samples`"
                ));
            }
        };
        Ok(Cell {
            model,
            dtype,
            metric,
            conc,
            tp,
            context,
            torch,
            scratchy,
            interval,
            note,
        })
    }
}

/// A stem's name, `<model>-<fp16|fp8>-tp<W>`: a results folder's name, and the
/// key [`Sweep::torch_absent`] states a stem's reason under.
pub fn stem_name(model: &str, dtype: Dtype, tp: u32) -> String {
    format!("{model}-{}-tp{tp}", dtype.label())
}

/// A cell only scratchy measured: torch-spyre could not run its stem,
/// and [`Sweep::torch_absent`] says why. The file states scratchy's
/// samples, boot by boot; the page reads their median.
#[derive(Clone, Deserialize)]
#[serde(try_from = "RawSolo")]
pub struct Solo {
    pub model: String,
    pub dtype: Dtype,
    pub metric: Metric,
    /// The batch: requests decoded at once (1 when the file leaves it out).
    pub conc: u32,
    /// The tensor-parallel degree the cell ran at ([`Cell::tp`]).
    pub tp: u32,
    /// The context bucket the cell sits in ("~1k").
    pub context: String,
    /// scratchy's value: the median of its samples.
    pub scratchy: f64,
}

/// A scratchy-only cell as the file writes it; [`Solo`] is what the page reads.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSolo {
    model: String,
    dtype: Dtype,
    metric: Metric,
    #[serde(default = "one")]
    conc: u32,
    #[serde(default = "one")]
    tp: u32,
    context: String,
    /// scratchy's samples, boot by boot, as [`Samples::scratchy`].
    scratchy: Vec<Vec<f64>>,
}

impl TryFrom<RawSolo> for Solo {
    type Error = String;

    fn try_from(raw: RawSolo) -> Result<Solo, String> {
        let RawSolo {
            model,
            dtype,
            metric,
            conc,
            tp,
            context,
            scratchy,
        } = raw;
        let at = format!("{model} {} (scratchy only)", metric.short());
        if scratchy.is_empty() || scratchy.iter().any(Vec::is_empty) {
            return Err(format!(
                "{at}: its samples need at least one boot, and every boot at least one value"
            ));
        }
        if scratchy
            .iter()
            .flatten()
            .any(|v| !(v.is_finite() && *v > 0.0))
        {
            return Err(format!("{at}: every sample must be measured and above 0"));
        }
        Ok(Solo {
            scratchy: median(scratchy.into_iter().flatten().collect()),
            model,
            dtype,
            metric,
            conc,
            tp,
            context,
        })
    }
}

impl Solo {
    /// The stem the cell belongs to, as [`Sweep::torch_absent`] names it.
    pub fn stem(&self) -> String {
        stem_name(&self.model, self.dtype, self.tp)
    }
}

/// Where a cell leaves the two stacks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// scratchy is faster.
    Ahead,
    /// torch-spyre is faster.
    Behind,
    /// The measurements cannot tell the two apart.
    Even,
}

impl Cell {
    /// How many times faster scratchy is than torch-spyre at this cell.
    pub fn ratio(&self) -> f64 {
        self.metric
            .better()
            .faster(Some(self.scratchy), Some(self.torch))
            .unwrap_or(f64::NAN)
    }

    /// Who the cell says is faster: by the ratio's 95% interval where the cell
    /// has one (ahead or behind only when the whole interval is), by the
    /// [`NOISE`] band where it has a single value a side.
    pub fn verdict(&self) -> Verdict {
        let (lo, hi) = self
            .interval
            .unwrap_or_else(|| (self.ratio() / (1.0 + NOISE), self.ratio() * (1.0 + NOISE)));
        if lo > 1.0 {
            Verdict::Ahead
        } else if hi < 1.0 {
            Verdict::Behind
        } else {
            Verdict::Even
        }
    }
}

/// The median of a set of values (the mean of the middle two when even).
fn median(mut vs: Vec<f64>) -> f64 {
    vs.sort_by(f64::total_cmp);
    let n = vs.len();
    if n % 2 == 1 {
        vs[n / 2]
    } else {
        (vs[n / 2 - 1] + vs[n / 2]) / 2.0
    }
}

/// The bootstrap's resamples: enough that the interval's ends move by well
/// under a percent between seeds.
const RESAMPLES: usize = 4000;

/// The 95% interval of the ratio of the two stacks' medians, by a two-level
/// bootstrap: each resample draws each stack's boots with replacement, then
/// each drawn boot's values with replacement, so the interval carries the
/// spread between boots as well as within one. The generator is seeded, so
/// the same samples give the same interval on every build.
fn ratio_interval(better: Better, samples: &Samples) -> (f64, f64) {
    let mut rng = SplitMix(0x5eed_5b1e);
    let mut ratios: Vec<f64> = (0..RESAMPLES)
        .map(|_| {
            let t = median(resample(&mut rng, &samples.torch));
            let s = median(resample(&mut rng, &samples.scratchy));
            better.faster(Some(s), Some(t)).unwrap_or(f64::NAN)
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    let at = |q: f64| ratios[((ratios.len() - 1) as f64 * q).round() as usize];
    (at(0.025), at(0.975))
}

/// One resample of a stack: its boots drawn with replacement, then each drawn
/// boot's values drawn with replacement, pooled.
fn resample(rng: &mut SplitMix, boots: &[Vec<f64>]) -> Vec<f64> {
    let mut out = Vec::new();
    for _ in 0..boots.len() {
        let boot = &boots[rng.below(boots.len())];
        for _ in 0..boot.len() {
            out.push(boot[rng.below(boot.len())]);
        }
    }
    out
}

/// A small seeded generator (SplitMix64), for a bootstrap that builds the
/// same every time.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform index below `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// One perf PR's progress entry, `progress/<pr>.json.gz`, landed on the site
/// branch beside the PR: the cells its merge gate measured, main against the PR, on one
/// pod, back to back. The sweep files stay the record; a progress entry
/// layers on top of them, and the page pairs each of its values with the
/// newest sweep's torch cell — torch-spyre is never re-measured for one.
///
/// Every struct refuses fields it does not know, so a misspelt key fails the
/// build rather than dropping out of the page.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    pub schema: u32,
    /// The PR the file is named for: `progress/<pr>.json.gz`.
    pub pr: u32,
    /// The PR's title as merged.
    pub title: String,
    /// The PR head commit that was measured, full sha.
    pub head: String,
    /// The main commit it was measured against, full sha.
    pub base: String,
    /// The day the PR merged, "2026-10-21": the page orders entries by it.
    pub merged: String,
    /// The one pod both sides ran on, back to back.
    pub pod: String,
    /// How the cells were measured: the script, its cell set, its gate.
    pub harness: String,
    /// Exactly the cells the PR measured — no filler.
    pub cells: Vec<ProgressCell>,
}

/// One cell a progress entry measured: main's and the PR's value at one
/// point of the sweep grid.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgressCell {
    pub model: String,
    pub dtype: Dtype,
    pub metric: Metric,
    #[serde(default = "one")]
    pub conc: u32,
    /// The tensor-parallel degree the cell ran at (`Cell::tp`).
    #[serde(default = "one")]
    pub tp: u32,
    /// The context bucket the cell sits in ("~1k").
    pub context: String,
    /// main's value at the cell.
    pub main: f64,
    /// The PR's value at the cell.
    pub pr: f64,
    /// Every run behind each headline, in run order. Each headline is its
    /// side's last run — the steady-state law the sweep cells follow — and
    /// the build checks it, so a headline can never cherry-pick a rep.
    pub reps: Reps,
    #[serde(default)]
    pub note: Option<String>,
}

/// The runs behind a progress cell's headlines, per side.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reps {
    pub main: Vec<f64>,
    pub pr: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::{Cell, NOISE, Verdict};

    /// An ITL cell (lower is better) with `values` as its value fields.
    fn cell(values: &str) -> Result<Cell, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{ "model": "m", "dtype": "fp16", "metric": "itl_ms", "context": "~1k", {values} }}"#
        ))
    }

    /// Three boots of `n` values each, boot `b` request `r` at
    /// `base + spread * ((b * n + r) % 7) / 6` — a repeatable spread.
    fn boots(base: f64, spread: f64, n: usize) -> String {
        let boot = |b: usize| {
            (0..n)
                .map(|r| format!("{}", base + spread * ((b * n + r) % 7) as f64 / 6.0))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!("[[{}], [{}], [{}]]", boot(0), boot(1), boot(2))
    }

    #[test]
    fn a_cell_states_its_values_or_its_samples_never_both_never_neither() {
        let both = cell(
            r#""torch": 2.0, "scratchy": 1.0, "samples": { "torch": [[2.0]], "scratchy": [[1.0]] }"#,
        );
        assert!(both.err().unwrap().to_string().contains("never both"));
        let neither = cell(r#""note": "n""#);
        assert!(neither.err().unwrap().to_string().contains("needs both"));
        let half = cell(r#""torch": 2.0"#);
        assert!(half.err().unwrap().to_string().contains("needs both"));
    }

    #[test]
    fn a_sample_must_be_measured_and_every_boot_hold_one() {
        let zero = cell(r#""samples": { "torch": [[2.0, 0.0]], "scratchy": [[1.0]] }"#);
        assert!(zero.err().unwrap().to_string().contains("above 0"));
        let empty = cell(r#""samples": { "torch": [[2.0], []], "scratchy": [[1.0]] }"#);
        assert!(
            empty
                .err()
                .unwrap()
                .to_string()
                .contains("at least one value")
        );
    }

    #[test]
    fn a_sampled_cells_values_are_each_stacks_median() {
        let c = cell(
            r#""samples": { "torch": [[30.0, 10.0], [20.0]], "scratchy": [[4.0, 1.0, 3.0, 2.0]] }"#,
        )
        .unwrap();
        assert_eq!(c.torch, 20.0);
        assert_eq!(c.scratchy, 2.5);
        assert_eq!(c.ratio(), 8.0);
    }

    #[test]
    fn a_clear_gap_is_a_verdict_and_an_overlap_is_not() {
        // scratchy at ~20 ms against torch at ~30 ms, each spread over 2 ms:
        // the whole interval sits above 1.
        let gap = cell(&format!(
            r#""samples": {{ "torch": {}, "scratchy": {} }}"#,
            boots(30.0, 2.0, 10),
            boots(20.0, 2.0, 10)
        ))
        .unwrap();
        let (lo, hi) = gap.interval.unwrap();
        assert!(
            lo > 1.0 && lo <= gap.ratio() && gap.ratio() <= hi,
            "{lo} {hi}"
        );
        assert_eq!(gap.verdict(), Verdict::Ahead);
        // The same spread around one centre: no verdict, however many samples.
        let overlap = cell(&format!(
            r#""samples": {{ "torch": {}, "scratchy": {} }}"#,
            boots(20.0, 4.0, 10),
            boots(20.5, 4.0, 10)
        ))
        .unwrap();
        let (lo, hi) = overlap.interval.unwrap();
        assert!(lo < 1.0 && hi > 1.0, "{lo} {hi}");
        assert_eq!(overlap.verdict(), Verdict::Even);
    }

    #[test]
    fn the_interval_is_the_same_on_every_build() {
        let samples = format!(
            r#""samples": {{ "torch": {}, "scratchy": {} }}"#,
            boots(30.0, 6.0, 16),
            boots(26.0, 6.0, 16)
        );
        assert_eq!(
            cell(&samples).unwrap().interval,
            cell(&samples).unwrap().interval
        );
    }

    #[test]
    fn one_boot_a_side_has_no_interval_and_falls_back_to_the_noise_band() {
        let c =
            cell(r#""samples": { "torch": [[20.0, 21.0]], "scratchy": [[20.0, 20.5]] }"#).unwrap();
        assert_eq!(c.interval, None);
        assert!((c.ratio() - 1.0).abs() < NOISE);
        assert_eq!(c.verdict(), Verdict::Even);
        let single = cell(r#""torch": 30.0, "scratchy": 20.0"#).unwrap();
        assert_eq!(single.verdict(), Verdict::Ahead);
    }
}
