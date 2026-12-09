//! The chart machinery the performance pages share: the specs charts.js
//! hands Carbon Charts, the ratio heat maps' colour scale, the "At a glance"
//! small multiples laid out beside it, and the sparkline that fills the gap
//! between two lines — blue where scratchy is ahead, red where it is behind.
//! metal.html and spyre.html render these with their own data; nothing here
//! knows a page's own numbers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use dioxus::prelude::*;
use serde::Serialize;

use crate::carbon::{Alignment, Chip, Definition, Layer, Stack, Tile, TipHeading};

/// Draws every chart from its rendered spec.
pub const CHARTS_JS: &str = include_str!("charts.js");

/// A colour in each of the two Carbon themes a page follows the reader's
/// system setting between, white and g100 (chrome.rs). charts.js hands Carbon
/// Charts the one the page is in; in CSS it is `light-dark()`, which follows
/// the `color-scheme` Carbon's theme classes set.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Themed {
    pub light: &'static str,
    pub dark: &'static str,
}

impl fmt::Display for Themed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "light-dark({}, {})", self.light, self.dark)
    }
}

/// One of Carbon's colour ramps, its grades 10 (lightest) to 100 (darkest).
#[derive(Clone, Copy)]
pub enum Ramp {
    Red,
    Cyan,
    Gray,
}

impl Ramp {
    const fn grades(self) -> [&'static str; 10] {
        match self {
            Ramp::Red => [
                "#fff1f1", "#ffd7d9", "#ffb3b8", "#ff8389", "#fa4d56", "#da1e28", "#a2191f",
                "#750e13", "#520408", "#2d0709",
            ],
            Ramp::Cyan => [
                "#e5f6ff", "#bae6ff", "#82cfff", "#33b1ff", "#1192e8", "#0072c3", "#00539a",
                "#003a6d", "#012749", "#061727",
            ],
            Ramp::Gray => [
                "#f4f4f4", "#e0e0e0", "#c6c6c6", "#a8a8a8", "#8d8d8d", "#6f6f6f", "#525252",
                "#393939", "#262626", "#161616",
            ],
        }
    }

    /// The ramp at GRADE on white, and at the mirrored grade, 100 − GRADE, on
    /// g100, the way Carbon's g100 mirrors white: a colour that stands out
    /// from white by its darkness stands out from g100 by its lightness. On
    /// g100 never lighter than 20: red and cyan 10 are all but white, too
    /// alike to tell faster from slower (OKLab ΔE 3.6, where red and cyan
    /// 100, white's darkest, are 9.4 apart and 20s are 9.7).
    pub const fn at<const GRADE: usize>(self) -> Themed {
        const {
            assert!(
                matches!(GRADE, 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100),
                "Carbon's grades are 10, 20, … 100"
            )
        };
        let dark = if GRADE >= 80 { 20 } else { 100 - GRADE };
        let grades = self.grades();
        Themed {
            light: grades[GRADE / 10 - 1],
            dark: grades[dark / 10 - 1],
        }
    }
}

/// Which way a measurement is better: higher for a rate, lower for a time.
#[derive(Clone, Copy, PartialEq)]
pub enum Better {
    Higher,
    Lower,
}

impl Better {
    /// How many times better scratchy's value is than its rival's.
    pub fn faster(self, scratchy: Option<f64>, other: Option<f64>) -> Option<f64> {
        let (s, o) = (
            scratchy.filter(|v| *v != 0.0)?,
            other.filter(|v| *v != 0.0)?,
        );
        Some(match self {
            Better::Higher => s / o,
            Better::Lower => o / s,
        })
    }
}

/// A series' colour, fixed per role: Carbon's categorical palette in its
/// order, white's on white and g100's on g100, less its cyan (purple 70 / 60,
/// teal 70 / 60, magenta 70 / 40). Cyan is the heat maps' "scratchy faster",
/// which fills the gap between scratchy's line and its rival's, so no line is
/// cyan. A previous run is a grey nearer the page than the series, so it reads
/// as behind.
pub fn colour(class: &str) -> Themed {
    match class {
        "s1" => Themed {
            light: "#6929c4",
            dark: "#8a3ffc",
        },
        "s2" => Themed {
            light: "#005d5d",
            dark: "#007d79",
        },
        "s3" => Themed {
            light: "#9f1853",
            dark: "#ff7eb6",
        },
        _ => Ramp::Gray.at::<40>(),
    }
}

/// What charts.js hands Carbon Charts: which chart, its points, and its
/// options, in Carbon Charts' own field names.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Chart<'a> {
    /// Carbon's GroupedBarChart: a bar per group, side by side, at each key.
    #[serde(rename = "groupedbar")]
    GroupedBar {
        data: Vec<BarPoint<'a>>,
        options: ChartOptions<'a>,
    },
    Heatmap {
        data: Vec<HeatPoint>,
        options: ChartOptions<'a>,
        /// The values are log2(ratio): charts.js shows them as "×1.23".
        ratio: bool,
    },
    /// A sparkline: Carbon's ComboChart, two lines and the fills between them.
    Combo {
        data: Vec<SparkPoint>,
        options: ChartOptions<'a>,
        /// The line series charts.js dashes, which Carbon's options cannot ask for.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        dashed: Vec<&'static str>,
    },
    /// Carbon's BubbleChart: a bubble per spot measurements share, its area their count.
    Bubble {
        data: Vec<BubblePoint<'a>>,
        options: ChartOptions<'a>,
        /// A one-measurement bubble's radius in px: charts.js scales every other from it, by
        /// [`BubblePoint::radius`].
        unit_radius: f64,
    },
}

/// One bubble: its series, where along the bottom axis, its value, and the square root of how
/// many measurements it stands for (Carbon maps `radius` linearly onto px, so its area counts
/// them; charts.js prints the count back in the tooltip).
#[derive(Serialize)]
pub struct BubblePoint<'a> {
    pub group: &'a str,
    pub key: f64,
    pub value: f64,
    pub radius: f64,
}

/// A bubble chart's bubbles: Carbon's `bubble` option.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Bubbles {
    pub radius_maps_to: &'static str,
    pub radius_label: &'static str,
    pub fill_opacity: f64,
}

/// One point of a sparkline. On the two lines, a side's value; on the fills,
/// also the band from the lower line to the upper. A None value breaks the
/// line or fill there.
#[derive(Serialize)]
pub struct SparkPoint {
    pub group: &'static str,
    pub key: f64,
    pub value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    /// On a highlighted step's fill: how many times faster scratchy is there,
    /// which charts.js writes in the fill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor: Option<f64>,
}

/// One measured bar. A None value (present but not measured: no stream)
/// leaves no bar.
#[derive(Clone, Serialize)]
pub struct BarPoint<'a> {
    pub group: &'a str,
    pub key: String,
    pub value: Option<f64>,
}

/// One cell of a heatmap. A highlight has its factor written in it
/// (charts.js).
///
/// `tip` is the cell's tooltip, [`Tip`]: charts.js hands it to Carbon in
/// place of the tooltip Carbon builds itself, which lists the axes and the
/// value in six wrapped lines that never say who won the cell.
#[derive(Serialize)]
pub struct HeatPoint {
    pub x: String,
    pub y: String,
    pub value: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub highlight: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tip: Option<Tip>,
}

/// A heat map cell's tooltip: a heading, then label–value rows — what model,
/// on what machine, at what shapes, each side's value. Structure, not prose:
/// charts.js draws the heading bold and each row as two columns, the label
/// dimmed, so no line wraps.
#[derive(Serialize)]
pub struct Tip {
    /// The verdict on the cell: the metric, the ratio and who it favours, or
    /// why there is none.
    pub head: String,
    /// The winner, when there is one: its series colour and its name, drawn
    /// as a tag after the heading.
    pub tag: Option<(Themed, String)>,
    pub rows: Vec<(&'static str, String)>,
    /// Each side's accuracy, ours first, as a percent string: drawn as one
    /// chip a side in the series colours, `None` where a side was not scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<(Option<String>, Option<String>)>,
}

#[derive(Serialize)]
pub struct ChartOptions<'a> {
    pub title: String,
    pub axes: Axes<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<Colour<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heatmap: Option<HeatmapOptions>,
    pub height: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legend: Option<Enabled>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locale: Option<Locale>,
    #[serde(rename = "comboChartTypes", skip_serializing_if = "Option::is_none")]
    pub combo: Option<Vec<ComboLayer>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Bounds>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bubble: Option<Bubbles>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub line: Option<LineOptions>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub hover: Option<Hover>,
    pub toolbar: Enabled,
}

impl<'a> ChartOptions<'a> {
    /// What every chart sets, its title, axes and height, with no toolbar: a chart sets the rest
    /// it needs over this (`..ChartOptions::new(..)`).
    pub fn new(title: String, axes: Axes<'a>, height: String) -> Self {
        ChartOptions {
            title,
            axes,
            color: None,
            heatmap: None,
            height,
            width: None,
            legend: None,
            locale: None,
            combo: None,
            bounds: None,
            bubble: None,
            line: None,
            hover: None,
            toolbar: Enabled { enabled: false },
        }
    }
}

/// What hovering a chart shows: Carbon's tooltip, and on a line chart its ruler, the line at the
/// pointer's step whose points the tooltip lists. Unset, Carbon shows both.
#[derive(Serialize)]
pub struct Hover {
    pub tooltip: Enabled,
    pub ruler: Enabled,
}

impl Hover {
    /// Neither: for a chart whose points are not one per step across its series.
    pub const NONE: Hover = Hover {
        tooltip: Enabled { enabled: false },
        ruler: Enabled { enabled: false },
    };
}

/// A line chart's options: how Carbon joins its points (a d3 curve's name), and whether it marks
/// each one.
#[derive(Serialize)]
pub struct LineOptions {
    pub curve: &'static str,
    pub points: Enabled,
}

#[derive(Serialize)]
pub struct Axes<'a> {
    pub bottom: Axis<'a>,
    pub left: Axis<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Axis<'a> {
    pub maps_to: &'static str,
    pub title: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ticks: Option<Ticks>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_zero: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain: Option<AxisDomain>,
}

/// An axis's fixed extent.
#[derive(Serialize)]
#[serde(untagged)]
pub enum AxisDomain {
    /// A label axis's labels in order; Carbon puts the first at the left of a
    /// horizontal axis and at the bottom of a vertical one.
    Labels(Vec<String>),
    /// A numeric axis's [from, to]. Given, it is not rounded out: Carbon's
    /// own log range goes to powers of ten (1 to 16 users became 1 to 100,
    /// the line stopping 60% of the way across).
    Values([f64; 2]),
}

/// One layer of a combo chart: a chart type and the series it draws.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComboLayer {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub corresponding_datasets: Vec<&'static str>,
}

/// Which point fields a bounded area fills between. Carbon draws bounds only
/// for an area layer holding a single series.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Bounds {
    pub upper_bound_maps_to: &'static str,
    pub lower_bound_maps_to: &'static str,
}

#[derive(Serialize)]
pub struct Ticks {
    pub values: Vec<f64>,
    /// What to print at each of `values` instead of the number: charts.js
    /// makes these Carbon's tick formatter, which only a function can be.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
}

/// Carbon Charts' colour options: a colour per series, or the steps of a
/// heatmap's quantized scale. Each colour is Themed: charts.js gives Carbon
/// the page's.
#[derive(Serialize)]
#[serde(untagged)]
pub enum Colour<'a> {
    Scale { scale: BTreeMap<&'a str, Themed> },
    Gradient { gradient: Gradient },
}

#[derive(Serialize)]
pub struct Gradient {
    pub colors: &'static [Themed],
}

/// The widest speedup the ratio heatmaps tell apart, either way: ×4 faster
/// and ×0.25 (4× slower). Anything beyond takes the end colour.
pub const RATIO_SPAN: f64 = 4.0;

/// The ratio heatmaps plot log2 of the ratio, so a factor of two is the same
/// distance from ×1 whichever way it goes: ±log2(RATIO_SPAN).
pub const RATIO_RANGE: Domain = Domain {
    min: -2.0,
    max: 2.0,
};

/// The ratio heatmaps' 33 steps, slowest to fastest, from Carbon's red, gray
/// and cyan. 33 equal steps over ±2 put ×0.96 to ×1.04 (about the run-to-run
/// noise band) in the gray 40 middle step. Carbon's own diverging palette
/// fades to white in the middle, down to 1.0:1 against the page and tiles, so
/// the cells near ×1, most of them, vanish; here the steps past the middle
/// start at red/cyan 40 and darken outward to 100, every one at least 2.36:1
/// on white and 2.15:1 on the grey tile (#f4f4f4). On g100 each grade is
/// mirrored (Ramp::at): the middle is gray 60, and the steps past it start at
/// red/cyan 60 and lighten outward to 20, every step from ×2.5 out (80 to 100
/// on white) 20, every one at least 3.6:1 on g100's page (#161616) and 3.0:1
/// on its tile (#262626).
pub const RATIO_STEPS: [Themed; 33] = {
    use Ramp::{Cyan, Gray, Red};
    [
        Red.at::<100>(), // ×0.25 or slower
        Red.at::<90>(),
        Red.at::<90>(),
        Red.at::<80>(),
        Red.at::<80>(),
        Red.at::<70>(),
        Red.at::<70>(),
        Red.at::<70>(),
        Red.at::<60>(),
        Red.at::<60>(),
        Red.at::<60>(),
        Red.at::<50>(),
        Red.at::<50>(),
        Red.at::<50>(),
        Red.at::<40>(),
        Red.at::<40>(),
        Gray.at::<40>(), // ×0.96 to ×1.04, within noise
        Cyan.at::<40>(),
        Cyan.at::<40>(),
        Cyan.at::<50>(),
        Cyan.at::<50>(),
        Cyan.at::<50>(),
        Cyan.at::<60>(),
        Cyan.at::<60>(),
        Cyan.at::<60>(),
        Cyan.at::<70>(),
        Cyan.at::<70>(),
        Cyan.at::<70>(),
        Cyan.at::<80>(),
        Cyan.at::<80>(),
        Cyan.at::<90>(),
        Cyan.at::<90>(),
        Cyan.at::<100>(), // ×4 or faster
    ]
};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HeatmapOptions {
    pub color_legend: ColorLegend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_domain: Option<Domain>,
}

#[derive(Serialize)]
pub struct ColorLegend {
    pub title: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
}

#[derive(Serialize)]
pub struct Domain {
    pub min: f64,
    pub max: f64,
}

/// Carbon's heatmap tooltip lists the axis values, then the cell's value
/// under `locale.translations.total` (Carbon's default: "Total"; it outranks
/// `tooltip.totalLabel`).
#[derive(Serialize)]
pub struct Locale {
    pub translations: Translations,
}

#[derive(Serialize)]
pub struct Translations {
    pub total: String,
}

impl Locale {
    pub fn total(label: String) -> Option<Self> {
        Some(Locale {
            translations: Translations { total: label },
        })
    }
}

#[derive(Serialize)]
pub struct Enabled {
    pub enabled: bool,
}

impl Chart<'_> {
    fn options(&self) -> &ChartOptions<'_> {
        match self {
            Chart::GroupedBar { options, .. }
            | Chart::Heatmap { options, .. }
            | Chart::Combo { options, .. }
            | Chart::Bubble { options, .. } => options,
        }
    }
}

/// A chart's mount point, styled by `mount`: charts.js draws `spec` into it
/// once it nears the screen. Sized already as Carbon sizes it, to the
/// options' height and any width, so a chart drawn late moves nothing.
/// `scale` is the id of the ratio scale a heatmap's squares highlight on hover.
/// A square with no ratio: struck through, on every summary map and grid.
pub const STRIPED: &str = "background: repeating-linear-gradient(135deg, transparent 0 4px, \
                           light-dark(#c6c6c6, #525252) 4px 5px)";

/// A grouped bar chart: a bar per series at each of `keys`, in that order, its values from zero
/// up, each series coloured by its `(name, colour)`. Carbon prints values as given, so each is
/// rounded to the tables' one decimal.
pub fn grouped_bars<'a>(
    data: Vec<BarPoint<'a>>,
    keys: Vec<String>,
    series: impl IntoIterator<Item = (&'a str, Themed)>,
    (title, xlabel, ylabel): (&str, &'a str, &'a str),
    height: &str,
    label: &str,
) -> Element {
    let data = (data.into_iter())
        .map(|p| BarPoint {
            value: p.value.map(|v| (v * 10.0).round() / 10.0),
            ..p
        })
        .collect();
    let spec = Chart::GroupedBar {
        data,
        options: ChartOptions {
            color: Some(Colour::Scale {
                scale: series.into_iter().collect(),
            }),
            ..ChartOptions::new(
                title.to_string(),
                Axes {
                    bottom: Axis {
                        maps_to: "key",
                        title: xlabel,
                        scale_type: Some("labels"),
                        ticks: None,
                        include_zero: None,
                        visible: None,
                        domain: Some(AxisDomain::Labels(keys)),
                    },
                    left: Axis {
                        maps_to: "value",
                        title: ylabel,
                        scale_type: None,
                        ticks: None,
                        include_zero: Some(true),
                        visible: None,
                        domain: None,
                    },
                },
                height.to_string(),
            )
        },
    };
    chart(&spec, label, "width: 100%", None)
}

pub fn chart(spec: &Chart, label: &str, mount: &str, scale: Option<&str>) -> Element {
    let options = spec.options();
    let width = options
        .width
        .as_deref()
        .map(|w| format!("; width: {w}"))
        .unwrap_or_default();
    let height = &options.height;
    let json = serde_json::to_string(spec).unwrap_or_default();
    // A page keeping its charts apart ([`keep_apart`]) carries only the spec's place in its
    // side file; any other, the spec itself.
    let id = KEPT.with(|k| {
        k.borrow_mut().as_mut().map(|specs| {
            specs.push(json.clone());
            specs.len() - 1
        })
    });
    match id {
        Some(id) => rsx! {
            div { role: "img", "aria-label": label, style: "{mount}{width}; height: {height}", "data-scale": scale,
                "data-chart-id": "{id}",
            }
        },
        None => rsx! {
            div { role: "img", "aria-label": label, style: "{mount}{width}; height: {height}", "data-scale": scale,
                "data-chart": json,
            }
        },
    }
}

thread_local! {
    /// The specs of the page being built, where it keeps them apart from its HTML ([`keep_apart`]).
    static KEPT: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

/// Starts keeping each chart's spec apart from the page's HTML: [`chart`] then writes only the
/// spec's id, and [`kept`] gives the specs for the page's side file. Per thread: a page is built
/// on one.
pub fn keep_apart() {
    KEPT.with(|k| *k.borrow_mut() = Some(Vec::new()));
}

/// The specs kept since [`keep_apart`], in id order, as JSON; and stops keeping them, so the
/// next page carries its own inline unless it keeps them apart too.
pub fn kept() -> Vec<String> {
    KEPT.with(|k| k.borrow_mut().take()).unwrap_or_default()
}

/// The overview's ratio scale.
const GLANCE_SCALE: &str = "scale-glance";

thread_local! { static GLANCES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }

/// Starts a page's glance count again, so each build numbers its glances from the first.
pub fn new_page() {
    GLANCES.with(|n| n.set(0));
}

/// A glance's scale id: `scale-glance`, then `scale-glance-2`, `-3` for each later glance on the
/// page ([`new_page`]), so no two share one. Counted per thread: a page is built on one.
fn glance_scale_id() -> String {
    let n = GLANCES.with(|n| {
        n.set(n.get() + 1);
        n.get()
    });
    match n {
        1 => GLANCE_SCALE.to_string(),
        n => format!("{GLANCE_SCALE}-{n}"),
    }
}

/// A zoom button of the ratio scales: small, square, the page's own ink and
/// field, in either theme.
const ZOOM_BUTTON: &str = "width: 1.4rem; height: 1.25rem; padding: 0; font: inherit; line-height: 1; \
                           cursor: pointer; border: 1px solid light-dark(#8d8d8d, #6f6f6f); \
                           border-radius: 2px; background: light-dark(#ffffff, #393939); \
                           color: light-dark(#161616, #f4f4f4)";

/// The ratio heatmaps' colour scale, upright: RATIO_STEPS fastest at the top,
/// labelled at the ends and the middle. Carbon's heatmap only draws its legend
/// as a bar underneath. Under it, the zoom: one octave either way a click,
/// every scale and every ratio map on the page together (charts.js); the
/// labels follow it, ×8 for ×16 at the ends. `data-span` is the build's own
/// span either way, the floor the zoom narrows to and never past.
pub fn ratio_scale(fit: ScaleFit, id: &str) -> Element {
    let rows = RATIO_STEPS.len();
    let middle = rows / 2 + 1;
    let (place, track) = match fit {
        ScaleFit::Beside => (
            // Stretched to the rows beside it: from the top of the first
            // row's grids (below its model names, 1.5rem) to the bottom of
            // the last's (above its two label lines, 2.25rem). Beside a
            // single row, it keeps a readable height.
            "flex: none; align-self: stretch; margin-block: 1.5rem 2.25rem; min-height: 12rem; "
                .to_string(),
            "1fr",
        ),
        ScaleFit::Fill => ("flex: none; align-self: stretch; ".to_string(), "1fr"),
    };
    rsx! {
        div { id: "{id}", "data-span": "{RATIO_RANGE.max}", style: "{place}display: grid; grid-template-columns: 0.75rem max-content; grid-template-rows: repeat({rows}, {track}) max-content; column-gap: 0.5rem; font-size: 0.75rem; line-height: 1",
            // Fastest at the top; `data-step` counts from the slowest, the way
            // the heatmap's colours do, so charts.js can find a square's step.
            for (row, colour) in RATIO_STEPS.iter().rev().enumerate() {
                div { style: "grid-column: 1; grid-row: {row + 1}; background: {colour}",
                    "data-step": "{rows - 1 - row}",
                }
            }
            // Each label of no height, its text hanging from its step's top,
            // centred on its middle, or standing on its bottom: so the labels
            // never size the steps, and stretched over a single row the scale
            // is no taller than its rows (or its minimum height) makes it.
            div { "data-end": "fast", style: "grid-column: 2; grid-row: 1; align-self: start; height: 0; display: flex; align-items: flex-start",
                Definition { alignment: Alignment::Left,
                    definition: "scratchy at least {RATIO_SPAN} times as fast as the engine the map compares it with; anything faster takes this colour too.",
                    strong { "×{RATIO_SPAN}" }
                }
            }
            div { style: "grid-column: 2; grid-row: {middle}; align-self: center; height: 0; display: flex; align-items: center",
                Definition { alignment: Alignment::Left,
                    definition: "The same speed, within run-to-run noise: ×0.96 to ×1.04.",
                    strong { "×1" }
                }
            }
            div { "data-end": "slow", style: "grid-column: 2; grid-row: {rows}; align-self: end; height: 0; display: flex; align-items: flex-end",
                Definition { alignment: Alignment::Left,
                    definition: "scratchy at most a quarter as fast as the engine the map compares it with, {RATIO_SPAN} times slower; anything slower takes this colour too.",
                    strong { "×{1.0 / RATIO_SPAN}" }
                }
            }
            // The zoom, under the swatches. − starts spent: the build's span is
            // the floor, narrower would colour run-to-run noise (the gray
            // middle step) as signal. + stops at ×1024 (charts.js).
            div { style: "grid-column: 1 / -1; grid-row: {rows + 1}; display: flex; gap: 0.25rem; padding-top: 0.5rem",
                button { "data-zoom-out": "", "disabled": "true", aria_label: "Narrow the colour range",
                    title: "Narrow the colour range", style: ZOOM_BUTTON, "−" }
                button { "data-zoom-in": "", aria_label: "Widen the colour range",
                    title: "Widen the colour range", style: ZOOM_BUTTON, "+" }
            }
        }
    }
}

/// Where the ratio scale goes: fixed-size steps beside a model's grids, or
/// stretched to the height of the overview's rows beside it.
#[derive(Clone, Copy, PartialEq)]
pub enum ScaleFit {
    Beside,
    /// Stretched to the whole height of the box it sits in: the one map's grid rows.
    Fill,
}

/// A ratio map's two axes, read like a table: `across` left to right, `down`
/// top to bottom, each its title and its labels in order.
pub struct TableAxes<'a> {
    pub across: (&'a str, Vec<String>),
    pub down: (&'a str, Vec<String>),
}

impl<'a> TableAxes<'a> {
    /// As Carbon's label axes: across on x, down on y.
    pub fn axes(self, visible: Option<bool>) -> Axes<'a> {
        let labels = |maps_to, title, domain: Vec<String>| Axis {
            maps_to,
            title,
            scale_type: Some("labels"),
            ticks: None,
            include_zero: None,
            visible,
            domain: Some(AxisDomain::Labels(domain)),
        };
        let (across, (down, mut rows)) = (self.across, self.down);
        // Carbon draws a vertical axis's first label at the bottom.
        rows.reverse();
        Axes {
            bottom: labels("x", across.0, across.1),
            left: labels("y", down, rows),
        }
    }
}

/// One square of a ratio map: its place on the map's axes, how many times
/// faster scratchy is there (None: no ratio), and whether charts.js writes
/// that factor in it.
pub struct RatioSquare {
    pub across: String,
    pub down: String,
    pub ratio: Option<f64>,
    pub highlight: bool,
    /// The square's tooltip ([`Tip`]).
    pub tip: Option<Tip>,
}

/// A grid of ratios as a tiny heatmap, colour only: no title, axes or
/// legend, what is around it names it. Its box is as wide as it is given and
/// as tall as square cells make it.
pub fn mini_heatmap(
    grid: TableAxes,
    data: Vec<HeatPoint>,
    total_label: String,
    label: &str,
) -> Element {
    let aspect = format!("{} / {}", grid.across.1.len(), grid.down.1.len());
    let spec = Chart::Heatmap {
        data,
        options: ChartOptions {
            color: Some(Colour::Gradient {
                gradient: Gradient {
                    colors: &RATIO_STEPS,
                },
            }),
            heatmap: Some(HeatmapOptions {
                color_legend: ColorLegend {
                    title: String::new(),
                    kind: "quantize",
                },
                color_domain: Some(RATIO_RANGE),
            }),
            width: Some("100%".to_string()),
            legend: Some(Enabled { enabled: false }),
            locale: Locale::total(total_label),
            // Its box decides.
            ..ChartOptions::new(String::new(), grid.axes(Some(false)), "100%".to_string())
        },
        ratio: true,
    };
    chart(
        &spec,
        label,
        &format!("width: 100%; aspect-ratio: {aspect}"),
        Some(GLANCE_SCALE),
    )
}

/// One of a glance's small multiples: `squares` as a mini_heatmap, `name`
/// over the range of its ratios under it, or over `none` when no square has
/// one: so a grid with nothing to show keeps its place and its shape, every
/// square blank. Half its cell (glance_maps), however wide the cell is.
/// `about` says whose grid it is.
pub fn glance_mini(
    grid: TableAxes,
    squares: Vec<RatioSquare>,
    total_label: String,
    name: &str,
    none: &str,
    about: &str,
) -> Element {
    let ratios: Vec<f64> = squares.iter().filter_map(|s| s.ratio).collect();
    let (range, label) = match (
        ratios.iter().copied().reduce(f64::min),
        ratios.iter().copied().reduce(f64::max),
    ) {
        (Some(lo), Some(hi)) => {
            let range = format!("×{lo:.2}–×{hi:.2}");
            let label = format!("{about}: scratchy {range}");
            (range, label)
        }
        _ => (none.to_string(), format!("{about}: {none}")),
    };
    let data = squares
        .into_iter()
        .map(|s| HeatPoint {
            x: s.across,
            y: s.down,
            value: s.ratio.map(log2_ratio),
            highlight: s.highlight,
            tip: s.tip,
        })
        .collect();
    rsx! {
        div { style: "flex: 1 1 0; min-width: 0",
            Stack { gap: 2,
                {mini_heatmap(grid, data, total_label, &label)}
                // Name over range, centred under the grid.
                div { style: "text-align: center",
                    div { strong { "{name}" } }
                    div { "{range}" }
                }
            }
        }
    }
}

/// A glance's heat maps beside their ratio scale: a row per `rows` (a
/// machine on metal.html, a dtype on spyre.html), its name turned upward
/// beside its first tile, then a tile per `columns` (a model), each the
/// column's name over `cell(row, column)`, that row's grids of that model as
/// glance_minis. The cells are one width, `column_width` (metal.html shares
/// the panel's width among them), and on a narrow screen shrink together
/// rather than wrap: so every grid on the page is one size, the columns line
/// up down the rows, and the scale stands beside them all.
pub fn glance_maps(
    rows: &[&str],
    columns: &[&str],
    column_width: &str,
    scale: bool,
    cell: impl Fn(&str, &str) -> Element,
) -> Element {
    let grid = format!(
        "flex: 1 1 auto; min-width: 0; align-self: start; display: grid; \
         grid-template-columns: max-content repeat({}, {column_width}); row-gap: var(--cds-spacing-06)",
        columns.len()
    );
    rsx! {
        // The block a mini map finds its scale in: the page can hold several, one a section.
        div { "data-glance": "", style: "display: flex; gap: 2rem",
            div { style: "{grid}",
                for row in rows {
                    div { style: "grid-column: 1 / -1; display: grid; grid-template-columns: subgrid",
                        // The row's name turned to read upward, spaced from its first tile's left edge by
                        // padding-left, which the half turn puts on the tile's side.
                        div { style: "writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; padding-left: var(--cds-spacing-03)", strong { "{row}" } }
                        // Each model on a tile of the next layer, so neighbouring models read apart.
                        for column in columns {
                            Layer { level: 1,
                                Tile { style: "height: 100%; box-sizing: border-box; min-width: 0",
                                    Stack { gap: 3,
                                        div { style: "text-align: center", "{column}" }
                                        div { style: "display: flex; gap: 0.5rem; align-items: flex-start",
                                            {cell(row, column)}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Its own id, the page's nth glance's: the minis inside find it by their block
            // (charts.js), whose id they carry, so several glances can share a page.
            if scale { {ratio_scale(ScaleFit::Beside, &glance_scale_id())} }
        }
    }
}

/// A ratio as a heatmap value: log2, so a factor of two either way is the
/// same distance from ×1.
pub fn log2_ratio(r: f64) -> f64 {
    (r.log2() * 1000.0).round() / 1000.0
}

/// The run-to-run spread a ratio this close to ×1 sits within: the band the
/// ratio scale's gray middle step holds, so a cell there is even, not ahead.
pub const NOISE: f64 = 0.04;

/// The verdict on a ratio, a heat map cell tooltip's heading: the metric, the
/// ratio, and who it favours — or that the two sides are within noise.
/// "within noise" is the scale's own word for its gray middle step. The
/// winner is handed back apart, as [`Tip`]'s tag: its series colour is the
/// side it is (purple ours, teal theirs).
pub fn verdict(metric: &str, ratio: f64, mine: &str, rival: &str) -> Verdict {
    let lead = if (1.0 - NOISE..=1.0 + NOISE).contains(&ratio) {
        Lead::Even("within noise")
    } else if ratio > 1.0 {
        Lead::Mine
    } else {
        Lead::Rival
    };
    verdict_for(metric, ratio, lead, mine, rival)
}

/// Who a ratio favours, as a caller has decided it: by the noise band
/// ([`verdict`]), or by a sampled cell's interval.
pub enum Lead {
    Mine,
    Rival,
    /// Neither side, in the caller's word for why: "within noise", "not
    /// separable".
    Even(&'static str),
}

/// The tooltip heading for a ratio whose lead is already decided.
pub fn verdict_for(metric: &str, ratio: f64, lead: Lead, mine: &str, rival: &str) -> Verdict {
    match lead {
        Lead::Even(why) => Verdict {
            text: format!("{metric} ×{ratio:.2}, {why}"),
            tag: None,
        },
        Lead::Mine => Verdict {
            text: format!("{metric} ×{ratio:.2} in favor of"),
            tag: Some((colour("s1"), mine.to_string())),
        },
        Lead::Rival => Verdict {
            text: format!("{metric} ×{:.2} in favor of", 1.0 / ratio),
            tag: Some((colour("s2"), rival.to_string())),
        },
    }
}

/// One row of a summary map, as metal.html and spyre.html both read load:
/// prefill (P) and decode (D) with one user, then each request's end-to-end
/// latency with each users count above one ("4u"). Once requests share the
/// device, scheduling only moves a request's wait between its first token and
/// the rest, so their sum is what compares. [`LoadRow::rows`] is the only way
/// to one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadRow {
    Prefill,
    Decode,
    EndToEnd(Shared),
}

/// A users count above one: the load an end-to-end row is read at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shared(u32);

impl Shared {
    pub fn get(self) -> u32 {
        self.0
    }
}

impl LoadRow {
    /// The rows a set of users counts gives, top to bottom: P and D where one
    /// user ran, then an end-to-end row per count above one, ascending.
    pub fn rows(users: impl IntoIterator<Item = u32>) -> Vec<LoadRow> {
        let users: BTreeSet<u32> = users.into_iter().collect();
        let alone = users
            .contains(&1)
            .then_some([LoadRow::Prefill, LoadRow::Decode]);
        let shared = users
            .into_iter()
            .filter(|&u| u > 1)
            .map(|u| LoadRow::EndToEnd(Shared(u)));
        alone.into_iter().flatten().chain(shared).collect()
    }

    /// Its label down the map's side: "P", "D", "4u".
    pub fn label(self) -> String {
        match self {
            LoadRow::Prefill => "P".to_string(),
            LoadRow::Decode => "D".to_string(),
            LoadRow::EndToEnd(u) => format!("{}u", u.get()),
        }
    }

    /// The users count it is read at.
    pub fn users(self) -> u32 {
        match self {
            LoadRow::Prefill | LoadRow::Decode => 1,
            LoadRow::EndToEnd(u) => u.get(),
        }
    }
}

/// What [`verdict`] says: the heading's text, and the winner as [`Tip`]'s tag.
pub struct Verdict {
    pub text: String,
    pub tag: Option<(Themed, String)>,
}

/// The RATIO_STEPS colour a ratio heatmap gives a ratio, as Carbon's quantize
/// scale picks it: RATIO_RANGE in equal slices, beyond it the end colours.
pub fn ratio_step(r: f64) -> usize {
    let n = RATIO_STEPS.len();
    let at = (log2_ratio(r) - RATIO_RANGE.min) / (RATIO_RANGE.max - RATIO_RANGE.min);
    // Truncation is the floor here: clamped to 0 first.
    ((at.max(0.0) * n as f64) as usize).min(n - 1)
}

/// The squares of a ratio map to write their factor in, `most` of them: each colour step's
/// square furthest from ×1, spread evenly from the slowest to the fastest where there are more
/// steps than labels, both ends always in. So the shades a map uses can be read apart.
pub fn ratio_labels<K: Copy + Ord>(squares: &BTreeMap<K, f64>, most: usize) -> BTreeSet<K> {
    let mut by_step: BTreeMap<usize, (K, f64)> = BTreeMap::new();
    for (&at, &r) in squares {
        let kept = by_step.entry(ratio_step(r)).or_insert((at, r));
        if r.log2().abs() > kept.1.log2().abs() {
            *kept = (at, r);
        }
    }
    let used: Vec<K> = by_step.into_values().map(|(at, _)| at).collect();
    if used.len() <= most || most < 2 {
        return used.into_iter().take(most).collect();
    }
    (0..most)
        .map(|k| used[k * (used.len() - 1) / (most - 1)])
        .collect()
}

/// A label's ink on a ratio square of step `step`: light on the dark steps far from ×1, dark on
/// the rest, in light mode; the reverse in dark mode.
pub fn ratio_ink(step: usize) -> &'static str {
    if step.abs_diff(RATIO_STEPS.len() / 2) >= 6 {
        "light-dark(#ffffff, #161616)"
    } else {
        "light-dark(#161616, #ffffff)"
    }
}

/// A [`Tip`] drawn as a tooltip's content, in plain HTML as charts.js draws it in Carbon's: the
/// heading bold, its winner's chip after it, then label–value rows, the label dimmed; and each
/// side's accuracy, a chip a side in its series colour, a dimmed dash where a side was not scored.
pub fn tip_content(tip: &Tip) -> Element {
    rsx! {
        cds-tooltip-content { style: "text-align: left",
            TipHeading { heading: tip.head.clone(), tag: tip.tag.clone() }
            for (label, value) in &tip.rows {
                div { style: "display: flex; justify-content: space-between; gap: 1rem",
                    span { style: "opacity: 0.65", "{label}" }
                    span { "{value}" }
                }
            }
            if let Some((ours, theirs)) = &tip.accuracy {
                div { style: "display: flex; justify-content: space-between; gap: 1rem",
                    span { style: "opacity: 0.65", "Accuracy" }
                    span { style: "display: flex",
                        if let Some(a) = ours {
                            Chip { color: colour("s1"), label: a.clone() }
                        } else {
                            span { style: "opacity: 0.65", "—" }
                        }
                        if let Some(t) = theirs {
                            Chip { color: colour("s2"), label: t.clone() }
                        } else {
                            span { style: "opacity: 0.65", "—" }
                        }
                    }
                }
            }
        }
    }
}

/// A distribution as a box plot draws it: its whiskers' ends, its quartiles and median, and the
/// values past the whiskers it marks as circles, in ascending order.
#[derive(Debug, PartialEq)]
pub struct Spread {
    pub low: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub high: f64,
    pub outliers: Vec<f64>,
}

/// One engine's box on a [`box_plots`] line: its series class (`s1`, `s2`), its name, its
/// spread and the label its furthest outlier carries; or, where it has none, why, written on its
/// line instead. Its tooltip is a [`Tip`].
pub struct BoxMark {
    pub class: &'static str,
    pub name: String,
    pub at: Result<(Spread, Option<String>), String>,
    pub tip: Tip,
}

/// A [`box_plots`] group: its heading, and its rows, each a label and its outcomes, each an
/// outcome's name and its engines' boxes.
pub type BoxGroup = (String, Vec<(String, Vec<(&'static str, Vec<BoxMark>)>)>);

/// Box plots on a log axis, grouped: a panel a group, each with its own axis over the decades its
/// values span, `unit` after each tick; a row a label, split into its outcomes, a line each
/// engine. The box spans the quartiles, a line at the median; its whiskers reach the furthest
/// value inside the fences; circles mark the outliers, the furthest labelled. The first series is
/// a filled box, the rest hollow, so they read apart without colour too. Plain HTML: no chart
/// data to fetch.
pub fn box_plots(groups: &[BoxGroup], unit: &str) -> Element {
    let grid = "light-dark(#e0e0e0, #393939)";
    let surface = "light-dark(#ffffff, #161616)";
    let mut legend: Vec<(&'static str, String)> = Vec::new();
    for m in groups
        .iter()
        .flat_map(|(_, rows)| rows)
        .flat_map(|(_, outs)| outs)
        .flat_map(|(_, ms)| ms)
    {
        if !legend.iter().any(|(c, _)| *c == m.class) {
            legend.push((m.class, m.name.clone()));
        }
    }
    let first = legend.first().map(|(c, _)| *c);
    let fill = move |class: &str| {
        let c = colour(class);
        match Some(class) == first {
            true => format!("background: {c}; border: 2px solid {c}"),
            false => format!("background: {surface}; border: 2px solid {c}"),
        }
    };
    // The median's line: the surface across a filled box, the series' own in a hollow one.
    let median_ink = move |class: &str| match Some(class) == first {
        true => surface.to_string(),
        false => colour(class).to_string(),
    };
    // The legend's outlier circle: no series' own, as it stands for every series'.
    let ring = colour("");
    let tick = |v: f64| match v {
        v if v >= 1000.0 => format!("{}k", crate::thousands((v / 1000.0) as usize)),
        v if v >= 1.0 => format!("{v:.0}"),
        v => format!("{v}"),
    };
    rsx! {
        Stack { gap: 3,
            div { style: "display: flex; flex-wrap: wrap; gap: 1.5rem; font-size: 0.75rem",
                for (class, name) in &legend {
                    span { style: "display: inline-flex; align-items: center; gap: 0.375rem",
                        span { style: "width: 14px; height: 8px; border-radius: 2px; box-sizing: border-box; {fill(class)}" }
                        "{name}"
                    }
                }
                span { style: "display: inline-flex; align-items: center; gap: 0.375rem",
                    span { style: "width: 8px; height: 8px; border-radius: 50%; box-sizing: border-box; border: 2px solid {ring}" }
                    "a request past the whiskers"
                }
            }
            div { style: "display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr)); gap: 1rem 1.5rem; align-items: start",
                for (heading, rows) in groups {
                    {
                        // The panel's decades: from the power of ten at or under its least value
                        // to the one at least half a decade over its greatest, room for its label;
                        // one at least.
                        let values = || (rows.iter()).flat_map(|(_, outs)| outs).flat_map(|(_, ms)| ms)
                            .filter_map(|m| m.at.as_ref().ok())
                            .flat_map(|(s, _)| [s.low, s.high].into_iter().chain(s.outliers.iter().copied()));
                        let lo = values().map(f64::log10).fold(f64::INFINITY, f64::min).floor();
                        let hi = (values().map(f64::log10).fold(f64::NEG_INFINITY, f64::max) + 0.5).ceil();
                        let (lo, hi) = if lo.is_finite() && hi.is_finite() { (lo, hi.max(lo + 1.0)) } else { (0.0, 1.0) };
                        let x = move |v: f64| (v.log10() - lo) / (hi - lo) * 100.0;
                        let pct = move |v: f64| format!("{:.2}%", x(v).clamp(0.0, 100.0));
                        let decades = (hi - lo) as i32;
                        let step = format!("{:.4}%", 100.0 / f64::from(decades));
                        // The rule over a row's first outcome, as over its label.
                        let rule = |k: usize| if k == 0 { format!("border-top: 1px solid {grid}") } else { String::new() };
                        // A label right of its circle, in the half decade the axis leaves it; left,
                        // over the surface, where a lone label is nearer the edge than that.
                        let beside = move |v: f64| if x(v) > 88.0 { format!("transform: translate(calc(-100% - 7px), -50%); background: {surface}") } else { "transform: translate(7px, -50%)".to_string() };
                        rsx! {
                            div { style: "display: grid; grid-template-columns: max-content max-content minmax(0, 1fr); column-gap: 0.5rem; row-gap: 0.125rem; align-items: center",
                                div { style: "grid-column: 1 / -1; font-weight: 600; font-size: 0.875rem; margin-bottom: 0.25rem", "{heading}" }
                                div { style: "grid-column: 1 / 3" }
                                div { style: "position: relative; height: 1rem; font-size: 0.625rem; margin: 0 0.5rem",
                                    for d in 0..=decades {
                                        span { style: "position: absolute; left: {pct(10f64.powf(lo + f64::from(d)))}; transform: translateX(-50%); white-space: nowrap",
                                            "{tick(10f64.powf(lo + f64::from(d)))}"
                                            if d == decades { " {unit}" }
                                        }
                                    }
                                }
                                for (label, outcomes) in rows {
                                    div { style: "grid-row: span {outcomes.len()}; font-size: 0.75rem; white-space: nowrap; align-self: stretch; padding-top: 0.25rem; border-top: 1px solid {grid}", "{label}" }
                                    for (k, (outcome, marks)) in outcomes.iter().enumerate() {
                                        div { style: "font-size: 0.625rem; line-height: 1.1; opacity: 0.75; width: 2.75rem; align-self: stretch; display: flex; align-items: center; {rule(k)}", "{outcome}" }
                                        div { style: "position: relative; height: calc({marks.len()} * 0.875rem + 0.375rem); margin: 0 0.5rem; background: linear-gradient(to right, {grid} 1px, transparent 1px) 0 0 / {step} 100%; border-right: 1px solid {grid}",
                                            for (j, m) in marks.iter().enumerate() {
                                                {
                                                    let top = format!("calc({j} * 0.875rem + 0.625rem)");
                                                    match &m.at {
                                                        Ok((b, extreme)) => {
                                                            let c = colour(m.class);
                                                            let furthest = (b.outliers.iter().copied())
                                                                .max_by(|a, z| (a.ln() - b.median.ln()).abs().total_cmp(&(z.ln() - b.median.ln()).abs()));
                                                            rsx! {
                                                                div { style: "position: absolute; top: {top}; left: {pct(b.low)}; width: calc({pct(b.high)} - {pct(b.low)}); height: 2px; transform: translateY(-50%); background: {c}" }
                                                                div { style: "position: absolute; top: {top}; left: calc({pct(b.q1)} - 1px); width: calc({pct(b.q3)} - {pct(b.q1)} + 2px); height: 10px; transform: translateY(-50%); box-sizing: border-box; border-radius: 2px; {fill(m.class)}" }
                                                                div { style: "position: absolute; top: {top}; left: {pct(b.median)}; width: 2px; height: 6px; transform: translate(-50%, -50%); background: {median_ink(m.class)}" }
                                                                for o in &b.outliers {
                                                                    div { style: "position: absolute; top: {top}; left: {pct(*o)}; width: 8px; height: 8px; border-radius: 50%; box-sizing: border-box; transform: translate(-50%, -50%); background: {surface}; border: 2px solid {c}" }
                                                                }
                                                                if let (Some(f), Some(text)) = (furthest, extreme) {
                                                                    span { style: "position: absolute; top: {top}; left: {pct(f)}; {beside(f)}; font-size: 0.625rem; white-space: nowrap; line-height: 1", "{text}" }
                                                                }
                                                                // The hover target, over the median: a size of its own, as Carbon wraps
                                                                // its trigger in an inline box a width in percent cannot fill.
                                                                cds-tooltip { "align": "top", style: "position: absolute; top: {top}; left: {pct(b.median)}; transform: translate(-50%, -50%); display: flex",
                                                                    div { tabindex: "0", style: "width: 14px; height: 14px" }
                                                                    {tip_content(&m.tip)}
                                                                }
                                                            }
                                                        }
                                                        Err(why) => rsx! {
                                                            div { style: "position: absolute; top: {top}; left: 0.25rem; transform: translateY(-50%); font-size: 0.6875rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: calc(100% - 0.5rem)",
                                                                "{m.name}: {why}"
                                                            }
                                                        },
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

/// One engine's line on a [`median_spans`] row: its series class (`s1`, `s2`), its name, its
/// lowest, median and highest values on a 0 to 100 scale, and its tooltip.
pub struct Span {
    pub class: &'static str,
    pub name: String,
    pub low: f64,
    pub median: f64,
    pub high: f64,
    pub tip: Tip,
}

/// Spans on one 0 to 100% axis, a row a label (a model) and a line an engine: a box from its
/// lowest value to its highest, a line at its median, and the three written beside it, so two
/// engines' rows read against each other at a glance. The first series is a filled box, the rest
/// hollow, so they read apart without colour too. Plain HTML: no chart data to fetch.
pub fn median_spans(rows: &[(String, Vec<Span>)]) -> Element {
    let grid = "light-dark(#e0e0e0, #393939)";
    let surface = "light-dark(#ffffff, #161616)";
    let pct = |v: f64| format!("{:.2}%", v.clamp(0.0, 100.0));
    let mut legend: Vec<(&'static str, String)> = Vec::new();
    for s in rows.iter().flat_map(|(_, spans)| spans) {
        if !legend.iter().any(|(c, _)| *c == s.class) {
            legend.push((s.class, s.name.clone()));
        }
    }
    let first = legend.first().map(|(c, _)| *c);
    let fill = move |class: &str| {
        let c = colour(class);
        match Some(class) == first {
            true => format!("background: {c}; border: 2px solid {c}"),
            false => format!("background: {surface}; border: 2px solid {c}"),
        }
    };
    let median_ink = move |class: &str| match Some(class) == first {
        true => surface.to_string(),
        false => colour(class).to_string(),
    };
    rsx! {
        Stack { gap: 3,
            div { style: "display: flex; flex-wrap: wrap; gap: 1.5rem; font-size: 0.75rem",
                for (class, name) in &legend {
                    span { style: "display: inline-flex; align-items: center; gap: 0.375rem",
                        span { style: "width: 14px; height: 8px; border-radius: 2px; box-sizing: border-box; {fill(class)}" }
                        "{name}"
                    }
                }
            }
            div { style: "display: grid; grid-template-columns: max-content minmax(8rem, 1fr) max-content; column-gap: 0.75rem; row-gap: 0.375rem; align-items: center; max-width: 52rem",
                div {}
                div { style: "position: relative; height: 1rem; font-size: 0.625rem; margin: 0 0.5rem",
                    for t in [0.0, 25.0, 50.0, 75.0, 100.0] {
                        span { style: "position: absolute; left: {pct(t)}; transform: translateX(-50%)", "{t:.0}%" }
                    }
                }
                div { style: "font-size: 0.625rem; opacity: 0.75", "median (lowest–highest)" }
                for (label, spans) in rows {
                    div { style: "font-size: 0.75rem; white-space: nowrap", "{label}" }
                    div { style: "position: relative; height: calc({spans.len()} * 1rem + 0.25rem); margin: 0 0.5rem; background: linear-gradient(to right, {grid} 1px, transparent 1px) 0 0 / 25% 100%; border-right: 1px solid {grid}",
                        for (k, s) in spans.iter().enumerate() {
                            {
                                let top = format!("calc({k} * 1rem + 0.625rem)");
                                rsx! {
                                    div { style: "position: absolute; top: {top}; left: calc({pct(s.low)} - 1px); width: calc({pct(s.high)} - {pct(s.low)} + 2px); height: 10px; transform: translateY(-50%); box-sizing: border-box; border-radius: 2px; {fill(s.class)}" }
                                    div { style: "position: absolute; top: {top}; left: {pct(s.median)}; width: 2px; height: 6px; transform: translate(-50%, -50%); background: {median_ink(s.class)}" }
                                    // The hover target, over the median: a size of its own, as Carbon wraps its
                                    // trigger in an inline box a width in percent cannot fill.
                                    cds-tooltip { "align": "top", style: "position: absolute; top: {top}; left: {pct(s.median)}; transform: translate(-50%, -50%); display: flex",
                                        div { tabindex: "0", style: "width: 14px; height: 14px" }
                                        {tip_content(&s.tip)}
                                    }
                                }
                            }
                        }
                    }
                    div { style: "display: grid; row-gap: 0; font-size: 0.75rem; font-variant-numeric: tabular-nums",
                        for s in spans {
                            div { style: "height: 1rem; line-height: 1rem; white-space: nowrap",
                                strong { "{s.median:.0}%" }
                                " ({s.low:.0}–{s.high:.0}%)"
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One side of a comparison chart: the name of its line, and of its fill
/// where it is the faster of the two.
#[derive(Clone, Copy)]
pub struct Side {
    pub line: &'static str,
    pub fill: &'static str,
}

/// One step along a sparkline's dimension: where, each side's value, and
/// whether it is one of its panel's highlights (its factor written in its
/// fill).
#[derive(Clone, Copy)]
pub struct Step {
    pub x: f64,
    pub scratchy: Option<f64>,
    pub rival: Option<f64>,
    pub highlight: bool,
}

/// The lines' points, and the two fills' points: each fill present where its
/// side is ahead, the two meeting where the lines cross (found on the log
/// x axis, on which the chart draws straight segments).
///
/// Carrying (`carried`, a timeline): through steps only scratchy was measured
/// at, the rival's value carries forward from its last measurement — not a
/// new one. The rival's own line still breaks there; its carried level draws
/// as a second line dataset under `carried`'s name (dashed by charts.js,
/// which Carbon's options cannot ask for), bridging the measured steps either
/// side, and the fills and the highlights' factors follow it, so a step past
/// the rival's newest measurement still pairs with the level it is compared
/// against everywhere else on the page.
pub fn spark_points(
    pts: &[Step],
    better: Better,
    scratchy: Side,
    rival: Side,
    carried: Option<&'static str>,
) -> Vec<SparkPoint> {
    let line = |group, key, value| SparkPoint {
        group,
        key,
        value,
        upper: None,
        lower: None,
        factor: None,
    };
    let band = |group, key, a: f64, b: f64| SparkPoint {
        group,
        key,
        value: Some(a.max(b)),
        upper: Some(a.max(b)),
        lower: Some(a.min(b)),
        factor: None,
    };
    let gap = |group, key| SparkPoint {
        group,
        key,
        value: None,
        upper: None,
        lower: None,
        factor: None,
    };
    // Positive where scratchy is ahead: more tokens a second, or less time.
    let lead = |s: f64, r: f64| match better {
        Better::Higher => s - r,
        Better::Lower => r - s,
    };
    // The rival's value at each step, carried forward where only scratchy was
    // measured: the level of its last measurement, not a new one.
    let eff: Vec<Option<f64>> = {
        let mut last = None;
        pts.iter()
            .map(|st| {
                if st.rival.is_some() {
                    last = st.rival;
                }
                match (carried, st.scratchy, st.rival) {
                    (Some(_), Some(_), None) => last,
                    (_, _, rv) => rv,
                }
            })
            .collect()
    };
    // A step whose rival value is carried, not measured.
    let is_carried = |j: usize| carried.is_some() && pts[j].rival.is_none() && eff[j].is_some();
    let mut out: Vec<SparkPoint> = Vec::new();
    for (
        k,
        &Step {
            x,
            scratchy: sv,
            rival: rv,
            ..
        },
    ) in pts.iter().enumerate()
    {
        out.push(line(scratchy.line, x, sv));
        out.push(line(rival.line, x, rv));
        if let Some(id) = carried {
            if is_carried(k) {
                out.push(line(id, x, eff[k]));
            } else if rv.is_some()
                && ((k > 0 && is_carried(k - 1)) || k + 1 < pts.len() && is_carried(k + 1))
            {
                // The measured step beside a carried one: the dotted line
                // starts at, and comes back to, the line it continues.
                out.push(line(id, x, rv));
            }
        }
    }
    let mut fills: Vec<SparkPoint> = Vec::new();
    for (
        k,
        &Step {
            x,
            scratchy: sv,
            highlight,
            ..
        },
    ) in pts.iter().enumerate()
    {
        let rv = eff[k];
        match (sv, rv) {
            (Some(sv), Some(rv)) => {
                let d = lead(sv, rv);
                let factor = if highlight {
                    better.faster(Some(sv), Some(rv))
                } else {
                    None
                };
                fills.push(if d > 0.0 {
                    SparkPoint {
                        factor,
                        ..band(scratchy.fill, x, sv, rv)
                    }
                } else {
                    gap(scratchy.fill, x)
                });
                fills.push(if d < 0.0 {
                    SparkPoint {
                        factor,
                        ..band(rival.fill, x, sv, rv)
                    }
                } else {
                    gap(rival.fill, x)
                });
                // Where the next step's lead has the other sign, the lines
                // cross between: both fills end there, at no width.
                if k + 1 < pts.len()
                    && let (Some(s1), Some(r1)) = (pts[k + 1].scratchy, eff[k + 1])
                {
                    let d1 = lead(s1, r1);
                    if d * d1 < 0.0 {
                        let x1 = pts[k + 1].x;
                        let t = d / (d - d1);
                        let xc = x * (x1 / x).powf(t);
                        let yc = sv + t * (s1 - sv);
                        fills.push(band(scratchy.fill, xc, yc, yc));
                        fills.push(band(rival.fill, xc, yc, yc));
                    }
                }
            }
            _ => {
                fills.push(gap(scratchy.fill, x));
                fills.push(gap(rival.fill, x));
            }
        }
    }
    out.extend(fills);
    out
}

/// What a sparkline follows: which way its values are better, its axes'
/// titles, which are the tooltip's labels — and whether the rival's line
/// carries forward, dotted, through steps only scratchy was measured at
/// (a timeline: no PR re-measures torch, so its newest measurement is the
/// level a newer scratchy value pairs with).
#[derive(Clone, Copy)]
pub struct SparkAxes {
    pub better: Better,
    pub along: &'static str,
    pub value: &'static str,
    pub carry: bool,
}

/// A sparkline: scratchy's and its rival's values along one dimension, the gap
/// between them filled blue where scratchy is ahead and red where it is behind.
/// Carrying (SparkAxes), the rival's line continues dotted past its last
/// measurement through steps only scratchy was measured at.
pub fn sparkline(
    pts: &[Step],
    axes: SparkAxes,
    scratchy: Side,
    rival: Side,
    names: Option<Vec<String>>,
    height: &str,
    label: &str,
) -> Element {
    // The rival's carried continuation is its own line dataset — Carbon has
    // no way to dash part of one series, so charts.js dashes this one
    // (`dashed`) — in the rival's own colour. The id must live as long as the
    // spec; the build is a one-shot process, so one leak a chart is sound.
    let carried: Option<&'static str> = axes
        .carry
        .then(|| Box::leak(format!("{} (carried)", rival.line).into_boxed_str()) as &'static str);
    let xs: Vec<f64> = pts.iter().map(|p| p.x).collect();
    // From the power of two at or below the first step to the one at or above
    // the last: users and lengths are powers of two already, so they span the
    // chart; model sizes sit inside (Carbon misdraws a log axis given the
    // sizes' own ends, 1.4 to 15.3 GB, and draws 1 to 16 right).
    let range = match (xs.first(), xs.last()) {
        (Some(&a), Some(&b)) => Some(AxisDomain::Values([
            a.log2().floor().exp2(),
            b.log2().ceil().exp2(),
        ])),
        _ => None,
    };
    // The axes' titles are the tooltip's labels; the hidden one's too.
    let bottom = Axis {
        maps_to: "key",
        title: axes.along,
        scale_type: Some("log"),
        ticks: Some(Ticks {
            values: xs,
            labels: names,
        }),
        include_zero: Some(false),
        visible: None,
        domain: range,
    };
    let left = Axis {
        maps_to: "value",
        title: axes.value,
        scale_type: None,
        ticks: None,
        include_zero: Some(false),
        visible: Some(false),
        domain: None,
    };
    let spec = Chart::Combo {
        data: spark_points(pts, axes.better, scratchy, rival, carried),
        dashed: carried.into_iter().collect(),
        options: ChartOptions {
            color: Some(Colour::Scale {
                scale: [
                    (scratchy.line, colour("s1")),
                    (rival.line, colour("s2")),
                    // The heat maps' cyan and red 50.
                    (scratchy.fill, Ramp::Cyan.at::<50>()),
                    (rival.fill, Ramp::Red.at::<50>()),
                ]
                .into_iter()
                .chain(carried.map(|id| (id, colour("s2"))))
                .collect(),
            }),
            legend: Some(Enabled { enabled: false }),
            // Carbon draws an area's bounds only when the layer holds one series.
            combo: Some(vec![
                ComboLayer {
                    kind: "area",
                    corresponding_datasets: vec![scratchy.fill],
                },
                ComboLayer {
                    kind: "area",
                    corresponding_datasets: vec![rival.fill],
                },
                ComboLayer {
                    kind: "line",
                    corresponding_datasets: match carried {
                        Some(id) => vec![scratchy.line, rival.line, id],
                        None => vec![scratchy.line, rival.line],
                    },
                },
            ]),
            bounds: Some(Bounds {
                upper_bound_maps_to: "upper",
                lower_bound_maps_to: "lower",
            }),
            // Users, both lengths and model sizes grow by a factor per step:
            // on a log axis the steps sit evenly.
            ..ChartOptions::new(String::new(), Axes { bottom, left }, height.to_string())
        },
    };
    chart(&spec, label, "width: 100%", None)
}

/// How many of each sparkline panel's steps, at each end, have their factor
/// written in them: the ones scratchy is furthest ahead at, and the ones it
/// is furthest behind at (or least ahead), over every machine, model and
/// metric.
pub const HIGHLIGHTS: usize = 3;

/// Marks one sparkline panel's highlights, from all its steps in order: the
/// HIGHLIGHTS where scratchy is furthest ahead and those where it is furthest
/// behind (or least ahead).
pub fn highlight<'s>(steps: impl Iterator<Item = (Better, &'s mut Step)>) {
    let mut ranked: Vec<(f64, &mut Step)> = steps
        .filter_map(|(better, st)| Some((better.faster(st.scratchy, st.rival)?, st)))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = ranked.len();
    for (k, (_, st)) in ranked.iter_mut().enumerate() {
        if k < HIGHLIGHTS || k + HIGHLIGHTS >= n {
            st.highlight = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Axis, AxisDomain, Better, LoadRow, RATIO_RANGE, RATIO_SPAN, RATIO_STEPS, Ramp, Side, Step,
        TableAxes, ratio_step, spark_points,
    };

    #[test]
    fn a_summary_map_reads_one_user_by_phase_and_load_end_to_end() {
        let labels = |users: Vec<u32>| -> Vec<(String, u32)> {
            LoadRow::rows(users)
                .into_iter()
                .map(|l| (l.label(), l.users()))
                .collect()
        };
        let at = |l: &str, u: u32| (l.to_string(), u);
        assert_eq!(
            labels(vec![8, 1, 4, 4]),
            [at("P", 1), at("D", 1), at("4u", 4), at("8u", 8)]
        );
        // No one-user run, no P or D: they are read alone.
        assert_eq!(labels(vec![2]), [at("2u", 2)]);
        assert!(labels(vec![0]).is_empty(), "no users is no row");
    }

    const SCRATCHY: Side = Side {
        line: "scratchy",
        fill: "scratchy ahead",
    };
    const RIVAL: Side = Side {
        line: "mlx-lm",
        fill: "mlx-lm ahead",
    };

    #[test]
    fn the_fills_switch_where_the_lines_cross() {
        // Ahead at 1 user (10 tok/s against 5), behind at 4 (5 against 10).
        let steps = [
            Step {
                x: 1.0,
                scratchy: Some(10.0),
                rival: Some(5.0),
                highlight: false,
            },
            Step {
                x: 4.0,
                scratchy: Some(5.0),
                rival: Some(10.0),
                highlight: false,
            },
        ];
        let pts = spark_points(&steps, Better::Higher, SCRATCHY, RIVAL, None);
        let fill = |group| -> Vec<(f64, Option<(f64, f64)>)> {
            pts.iter()
                .filter(|p| p.group == group)
                .map(|p| (p.key, p.lower.zip(p.upper)))
                .collect()
        };
        // Halfway along the lead, halfway along the log axis: x = 2, y = 7.5.
        assert_eq!(
            fill(SCRATCHY.fill),
            [
                (1.0, Some((5.0, 10.0))),
                (2.0, Some((7.5, 7.5))),
                (4.0, None)
            ]
        );
        assert_eq!(
            fill(RIVAL.fill),
            [
                (1.0, None),
                (2.0, Some((7.5, 7.5))),
                (4.0, Some((5.0, 10.0)))
            ]
        );
        // For time, less is ahead: the same numbers swap the fills.
        let ttft = spark_points(&steps, Better::Lower, SCRATCHY, RIVAL, None);
        assert!(
            ttft.iter()
                .any(|p| p.group == RIVAL.fill && p.key == 1.0 && p.upper.is_some())
        );
    }

    #[test]
    fn carrying_extends_the_rival_dotted_and_the_fill() {
        // Both stacks measured, then two steps only scratchy was: the rival's
        // line breaks, its carried level draws dotted from the last measured
        // point, and the fill and the highlight's factor follow that level.
        let mut steps = [
            Step {
                x: 1.0,
                scratchy: Some(10.0),
                rival: Some(5.0),
                highlight: false,
            },
            Step {
                x: 2.0,
                scratchy: Some(12.0),
                rival: None,
                highlight: false,
            },
            Step {
                x: 4.0,
                scratchy: Some(14.0),
                rival: None,
                highlight: true,
            },
        ];
        let pts = spark_points(
            &steps,
            Better::Higher,
            SCRATCHY,
            RIVAL,
            Some("mlx-lm (carried)"),
        );
        let at = |group| -> Vec<(f64, Option<f64>)> {
            pts.iter()
                .filter(|p| p.group == group)
                .map(|p| (p.key, p.value))
                .collect()
        };
        // The rival's own line breaks at the steps it was not measured at.
        assert_eq!(at(RIVAL.line), [(1.0, Some(5.0)), (2.0, None), (4.0, None)]);
        // The carried line: a bridge at the last measured point, then the
        // carried level at each step past it.
        assert_eq!(
            at("mlx-lm (carried)"),
            [(1.0, Some(5.0)), (2.0, Some(5.0)), (4.0, Some(5.0))]
        );
        // The fill continues over the carried steps, against that level.
        let fill = |group| -> Vec<(f64, Option<(f64, f64)>)> {
            pts.iter()
                .filter(|p| p.group == group)
                .map(|p| (p.key, p.lower.zip(p.upper)))
                .collect()
        };
        assert_eq!(
            fill(SCRATCHY.fill),
            [
                (1.0, Some((5.0, 10.0))),
                (2.0, Some((5.0, 12.0))),
                (4.0, Some((5.0, 14.0)))
            ]
        );
        // The highlight's factor pairs the newest value with the carried
        // level — the same pairing the page makes everywhere else.
        assert_eq!(
            pts.iter()
                .find(|p| p.group == SCRATCHY.fill && p.key == 4.0)
                .and_then(|p| p.factor),
            Some(14.0 / 5.0)
        );
        // Without carrying, the same steps leave the fill broken and no
        // carried line at all.
        steps[2].highlight = false;
        let plain = spark_points(&steps, Better::Higher, SCRATCHY, RIVAL, None);
        assert!(plain.iter().all(|p| p.group != "mlx-lm (carried)"));
        assert_eq!(
            plain
                .iter()
                .filter(|p| p.group == SCRATCHY.fill)
                .map(|p| (p.key, p.lower.zip(p.upper)))
                .collect::<Vec<_>>(),
            [(1.0, Some((5.0, 10.0))), (2.0, None), (4.0, None)]
        );
    }

    #[test]
    fn ratio_steps_split_the_range_evenly_and_clamp() {
        let last = RATIO_STEPS.len() - 1;
        assert_eq!(ratio_step(1.0), last / 2);
        assert_eq!(ratio_step(RATIO_SPAN), last);
        assert_eq!(ratio_step(1.0 / RATIO_SPAN), 0);
        assert_eq!(ratio_step(100.0), last);
        assert_eq!(ratio_step(0.01), 0);
        // The gray middle step holds the noise band, ×0.96 to ×1.04.
        assert_eq!(ratio_step(0.96), last / 2);
        assert_eq!(ratio_step(1.04), last / 2);
        assert_eq!(ratio_step(1.1), last / 2 + 1);
    }

    #[test]
    fn ratio_range_is_the_span_either_way() {
        assert_eq!(RATIO_RANGE.max, RATIO_SPAN.log2());
        assert_eq!(RATIO_RANGE.min, -RATIO_SPAN.log2());
    }

    #[test]
    fn ratio_steps_mirror_around_a_gray_middle() {
        let n = RATIO_STEPS.len();
        assert_eq!(n % 2, 1);
        assert_eq!(RATIO_STEPS[n / 2], Ramp::Gray.at::<40>());
        assert_eq!(RATIO_STEPS[n / 2].dark, "#6f6f6f");
    }

    /// WCAG's contrast ratio of two "#rrggbb" colours.
    fn contrast(a: &str, b: &str) -> f64 {
        let luminance = |hex: &str| {
            let channel = |at: usize| {
                let v = f64::from(u8::from_str_radix(&hex[at..at + 2], 16).unwrap()) / 255.0;
                if v <= 0.03928 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)
        };
        let (x, y) = (luminance(a), luminance(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn every_ratio_step_stands_out_from_its_themes_page_and_tile() {
        for step in RATIO_STEPS {
            assert!(contrast(step.light, "#ffffff") >= 2.36, "{step:?} on white");
            assert!(
                contrast(step.light, "#f4f4f4") >= 2.15,
                "{step:?} on white's tile"
            );
            assert!(contrast(step.dark, "#161616") >= 3.6, "{step:?} on g100");
            assert!(
                contrast(step.dark, "#262626") >= 3.0,
                "{step:?} on g100's tile"
            );
        }
    }

    #[test]
    fn a_table_reads_its_first_row_on_top() {
        let labels = |ls: &[&str]| ls.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        let axes = TableAxes {
            across: ("context", labels(&["~123", "~1k", "~10k"])),
            down: ("dtype", labels(&["fp16", "fp8"])),
        }
        .axes(None);
        let domain = |a: &Axis| match &a.domain {
            Some(AxisDomain::Labels(ls)) => ls.clone(),
            _ => Vec::new(),
        };
        assert_eq!(domain(&axes.bottom), labels(&["~123", "~1k", "~10k"]));
        // Carbon draws a vertical axis's first label at the bottom.
        assert_eq!(domain(&axes.left), labels(&["fp8", "fp16"]));
    }
}
