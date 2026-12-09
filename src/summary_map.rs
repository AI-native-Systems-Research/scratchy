//! The summary map metal.html and spyre.html both draw: per row group (a machine, or a model and
//! dtype) its rows ([`crate::charts::LoadRow`]: P, D, then end-to-end time under load), per column
//! group (a class or model, or a tensor-parallel degree) its columns (prompt sizes, or context
//! buckets), a square each on the one ratio scale.

use std::collections::{BTreeMap, BTreeSet};

use dioxus::prelude::*;

use crate::carbon::{Alignment, Definition};
use crate::charts::{
    RATIO_STEPS, STRIPED, ScaleFit, Tip, log2_ratio, ratio_ink, ratio_labels, ratio_scale,
    ratio_step, tip_content,
};

/// A summary square's side: the grid's, so one dataset's map is as small as the grid's are.
const SQUARE: &str = "2.25rem";

/// How many of a summary map's squares have their factor written in them, per block — one row
/// group under one column group (one model on one Mac): its slowest and fastest always in, the
/// interesting colour steps between as far as the count goes. A whole-map budget left most
/// blocks unlabelled, their fastest squares reading as if they had lost their ink.
pub const BLOCK_LABELS: usize = 4;

/// A summary map's square: by its row group, row, column group and column, each counted from 0.
pub type MapAt = (usize, usize, usize, usize);

/// One square of a summary map: how many times faster scratchy is and the engine it is set
/// against ("oMLX"), or why it has no ratio; then its tooltip, [`Tip`].
pub struct MapSquare {
    pub ratio: Result<(f64, String), String>,
    pub tip: Tip,
    /// The hatch class of a square whose side gave up (styles.css), in place of the plain stripes.
    pub hatch: Option<&'static str>,
}

/// One row of a summary map: its label (P, D, 2u), its measure's name, and what it measures.
pub struct MapRow {
    pub label: String,
    pub name: String,
    pub about: String,
}

/// A summary map, the random-token grid's, every dataset's and spyre.html's: per row group (a
/// machine) its rows, per column group (a class, or a model) its columns (prompt sizes, or
/// prompt-length buckets), a square each on the one ratio scale, which stands beside them, and
/// each row's slowest and fastest ratio right of it.
pub struct SummaryMap<'a> {
    /// Each column group's name, and under it the models it shows, a line each.
    pub groups: Vec<(&'a str, Vec<String>)>,
    /// The columns under every group.
    pub columns: Vec<String>,
    /// Each row group and its rows, top to bottom.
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

    /// Writes the factor in the squares of each block, one row group under one column group:
    /// each block's slowest and fastest always in, the interesting colour steps between
    /// ([`ratio_labels`], [`BLOCK_LABELS`]), so a block's extremes always read.
    pub fn label_blocks(&mut self) {
        let mut blocks: BTreeMap<(usize, usize), BTreeMap<MapAt, f64>> = BTreeMap::new();
        for (&at, &r) in &self.ratios() {
            blocks.entry((at.0, at.2)).or_default().insert(at, r);
        }
        self.labelled = blocks
            .values()
            .flat_map(|block| ratio_labels(block, BLOCK_LABELS))
            .collect();
    }

    /// The map, its ratio scale's id `scale`.
    pub fn render(&self, scale: &str) -> Element {
        let (groups, n) = (self.groups.len(), self.columns.len());
        let col = |k: usize, c: usize| 3 + k * n + c;
        // The grid's lines: three header lines (group, models, columns), then each row group's rows.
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
