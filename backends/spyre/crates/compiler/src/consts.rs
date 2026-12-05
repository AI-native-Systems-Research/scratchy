// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE LOAD-TIME CONSTANTS' BYTES, DERIVED AT THE BAKE — each derivation a card session's
//! staging reads, run here once and emitted as `static` images
//! (`scratchy_target_spyre::const_image`):
//! - [`LoadConst::card_bytes`] for every entry of a wiring's (and a decode rung's) `load_consts`
//!   list, at every seat of the wiring's world (`scratchy_target_spyre::wiring::seats`);
//! - [`card_statics`] of every paged step of a wiring.
//!
//! A session reads the result (`BakedLoadConst::card`, `BakedPagedStep::statics`) and binds it; no
//! session derives these bytes.
//!
//! ⭐ EACH DISTINCT ROW ONCE. The tables are row-structured, so every image is cut into stick-wide
//! rows, each distinct row is one `static`, and an image is runs over its rows ([`runs_of`]). The
//! binary carries the rows, never the expanded tables.

use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::quote;
use scratchy_target_spyre::bundle_code::collective::{Rank, World};
use scratchy_target_spyre::paged_step::card_statics;
use scratchy_target_spyre::wiring::{LoadConst, PagedStep, seats};
use std::collections::HashMap;

/// The device's stick — the row width an image is cut into.
const ROW_BYTES: usize =
    scratchy_target_spyre::lower_subtile_tape_to_superdsc::STICK_BYTES as usize;

/// An image's runs, as [`runs_of`] finds them: `(first, len, times)` over its row list.
type Runs = Vec<(u32, u32, u32)>;

/// The widest run period [`runs_of`] tries, in rows. This is the search's cost budget
/// (`O(rows · RUN_WINDOW)` on rows that never repeat), not a table's period: a table whose repeat
/// is wider is spelled in shorter runs, with the same bytes.
const RUN_WINDOW: usize = 512;

/// ⭐ AN IMAGE'S ROWS AS RUNS — `(row list, runs)` such that laying each run's span of the list
/// out `times` times, in order, gives back `seq` (row ids). Greedy: at each position, take the
/// period within [`RUN_WINDOW`] whose consecutive repeats cover the most rows (at least two
/// repeats), the shortest on a tie. Rows no period covers join a literal run.
fn runs_of(seq: &[usize]) -> (Vec<usize>, Runs) {
    let mut list: Vec<usize> = Vec::new();
    let mut runs: Runs = Vec::new();
    let mut literal: Option<usize> = None;
    let close = |literal: &mut Option<usize>, list: &[usize], runs: &mut Runs| {
        if let Some(first) = literal.take() {
            runs.push((first as u32, (list.len() - first) as u32, 1));
        }
    };
    let mut i = 0;
    while i < seq.len() {
        let left = seq.len() - i;
        let mut best: Option<(usize, usize)> = None;
        for p in 1..=RUN_WINDOW.min(left / 2) {
            let block = &seq[i..i + p];
            let mut times = 1;
            while (times + 1) * p <= left && &seq[i + times * p..i + (times + 1) * p] == block {
                times += 1;
            }
            if times >= 2 && best.is_none_or(|(bp, bt)| p * times > bp * bt) {
                best = Some((p, times));
                if p * times == left {
                    break;
                }
            }
        }
        match best {
            Some((p, times)) => {
                close(&mut literal, &list, &mut runs);
                runs.push((list.len() as u32, p as u32, times as u32));
                list.extend_from_slice(&seq[i..i + p]);
                i += p * times;
            }
            None => {
                literal.get_or_insert(list.len());
                list.push(seq[i]);
                i += 1;
            }
        }
    }
    close(&mut literal, &list, &mut runs);
    (list, runs)
}

fn ident(prefix: &str, n: usize) -> Ident {
    Ident::new(&format!("{prefix}_{n}"), Span::call_site())
}

/// One card form an emission derived: [`LoadConst::card_bytes`] of `kind` at seat `seat` of a
/// world of `ranks` ranks, as image `image` of dtype `dtype`.
struct DerivedForm {
    kind: LoadConst,
    ranks: u32,
    seat: Option<u32>,
    image: usize,
    dtype: scratchy_target_spyre::DType,
}

/// How one world renders a `load_consts` entry — [`ConstEmitter::load_const`] at that world's
/// type and path.
pub(crate) type ConstRenderer = fn(&mut ConstEmitter, &(u32, LoadConst)) -> TokenStream;

/// ⭐ ONE WORLD'S VIEW OF THE EMISSION'S CONSTANTS — the bake's one emitter, and the renderer of
/// the world whose wiring or rungs are being rendered.
pub(crate) struct WorldConsts<'e> {
    pub(crate) emitter: &'e mut ConstEmitter,
    pub(crate) render: ConstRenderer,
}

impl WorldConsts<'_> {
    /// One `load_consts` entry, rendered at this world's seats.
    pub(crate) fn entry(&mut self, entry: &(u32, LoadConst)) -> TokenStream {
        (self.render)(self.emitter, entry)
    }
}

/// ⭐ EVERY IMAGE THE EMISSION STATES, EACH DISTINCT ROW AND IMAGE ONCE — shared by every wiring
/// and rung of both worlds. A derivation is memoized by its own inputs (the kind, the world's
/// rank count and the seat), so each distinct call runs once per bake.
#[derive(Default)]
pub(crate) struct ConstEmitter {
    rows: HashMap<Vec<u8>, usize>,
    row_items: Vec<TokenStream>,
    images: HashMap<(Vec<usize>, Runs), usize>,
    image_items: Vec<TokenStream>,
    forms: Vec<DerivedForm>,
    seat_lists: HashMap<Vec<(usize, scratchy_target_spyre::DType)>, Ident>,
    seat_items: Vec<TokenStream>,
    /// The bytes every distinct image expands to, the distinct rows' bytes, and the wall time
    /// the emission's derivations and interning took — the report.
    expanded: usize,
    literal: usize,
    spent: std::time::Duration,
}

impl ConstEmitter {
    /// The `static` holding row `r`, defined on first sight.
    fn row(&mut self, r: &[u8]) -> usize {
        if let Some(&i) = self.rows.get(r) {
            return i;
        }
        let i = self.row_items.len();
        let id = ident("__SDSC_CROW", i);
        let n = Literal::usize_unsuffixed(r.len());
        let lit = Literal::byte_string(r);
        self.row_items
            .push(quote! { static #id: [u8; #n] = *#lit; });
        self.rows.insert(r.to_vec(), i);
        self.literal += r.len();
        i
    }

    /// The `static` image of `bytes`, defined on first sight: its rows interned, its runs found.
    fn image(&mut self, bytes: &[u8]) -> usize {
        let seq: Vec<usize> = bytes.chunks(ROW_BYTES).map(|r| self.row(r)).collect();
        let key = runs_of(&seq);
        if let Some(&i) = self.images.get(&key) {
            return i;
        }
        let i = self.image_items.len();
        let (img, rows_id, runs_id) = (
            ident("__SDSC_CIMG", i),
            ident("__SDSC_CIMG_ROWS", i),
            ident("__SDSC_CIMG_RUNS", i),
        );
        let (list, runs) = &key;
        let row_refs = list.iter().map(|&r| {
            let r = ident("__SDSC_CROW", r);
            quote! { &#r }
        });
        let run_toks = runs.iter().map(|&(first, len, times)| {
            let (first, len, times) = (
                Literal::u32_unsuffixed(first),
                Literal::u32_unsuffixed(len),
                Literal::u32_unsuffixed(times),
            );
            quote! {
                ::scratchy_target_spyre::const_image::RowRun { first: #first, len: #len, times: #times }
            }
        });
        let (nrows, nruns) = (
            Literal::usize_unsuffixed(list.len()),
            Literal::usize_unsuffixed(runs.len()),
        );
        self.image_items.push(quote! {
            static #rows_id: [&[u8]; #nrows] = [#(#row_refs),*];
            static #runs_id: [::scratchy_target_spyre::const_image::RowRun; #nruns] =
                [#(#run_toks),*];
            static #img: ::scratchy_target_spyre::const_image::ConstImage =
                ::scratchy_target_spyre::const_image::ConstImage::baked(&#rows_id, &#runs_id);
        });
        self.images.insert(key, i);
        self.expanded += bytes.len();
        i
    }

    /// `kind`'s card form at seat `me` of world `W` — [`LoadConst::card_bytes`]`(me)` — as an
    /// image and its dtype.
    fn card_form<W: World>(
        &mut self,
        kind: LoadConst,
        me: Option<Rank<W>>,
    ) -> (usize, scratchy_target_spyre::DType) {
        let seat = me.map(|r| r.get());
        if let Some(f) = self
            .forms
            .iter()
            .find(|f| f.kind == kind && f.ranks == W::RANKS && f.seat == seat)
        {
            return (f.image, f.dtype);
        }
        let (bytes, dtype, _shape) = kind.card_bytes(me);
        let image = self.image(&bytes);
        self.forms.push(DerivedForm {
            kind,
            ranks: W::RANKS,
            seat,
            image,
            dtype,
        });
        (image, dtype)
    }

    /// ⭐ ONE `load_consts` ENTRY OF A WIRING OF WORLD `W` (`world`, its path) — a
    /// `BakedLoadConst` holding the entry's card form at every seat of `W`.
    pub(crate) fn load_const<W: World>(
        &mut self,
        entry: &(u32, LoadConst),
        world: &TokenStream,
    ) -> TokenStream {
        let start = std::time::Instant::now();
        let &(tid, kind) = entry;
        let forms: Vec<(usize, scratchy_target_spyre::DType)> =
            seats::<W>().map(|me| self.card_form(kind, me)).collect();
        let n = self.seat_items.len();
        let items = &mut self.seat_items;
        let list = self
            .seat_lists
            .entry(forms)
            .or_insert_with_key(|forms| {
                let id = ident("__SDSC_CSEATS", n);
                let len = Literal::usize_unsuffixed(forms.len());
                let refs = forms.iter().map(|&(i, dt)| {
                    let img = ident("__SDSC_CIMG", i);
                    let dt = Ident::new(&format!("{dt:?}"), Span::call_site());
                    quote! { (&#img, ::scratchy_target_spyre::DType::#dt) }
                });
                items.push(quote! {
                    static #id: [::scratchy_target_spyre::wiring::CardForm; #len] = [#(#refs),*];
                });
                id
            })
            .clone();
        let tid = Literal::u32_unsuffixed(tid);
        let kind = crate::bake::load_const_kind_tokens(&kind);
        self.spent += start.elapsed();
        quote! {
            ::scratchy_target_spyre::wiring::BakedLoadConst::baked::<#world>(#tid, #kind, &#list)
        }
    }

    /// ⭐ ONE PAGED STEP'S POOL STATICS — [`card_statics`]`(step)`, as `(tid, image)` pairs in
    /// that call's order: the `statics` of the step's `BakedPagedStep`. A step whose statics do
    /// not derive fails the bake, naming the defect.
    pub(crate) fn step_statics(&mut self, what: &str, step: &PagedStep) -> TokenStream {
        let start = std::time::Instant::now();
        let statics = card_statics(step)
            .unwrap_or_else(|e| panic!("[spyre-consts] {what}: the KV pool's statics: {e}"));
        let pairs: Vec<TokenStream> = statics
            .iter()
            .map(|(tid, bytes)| {
                let img = ident("__SDSC_CIMG", self.image(bytes));
                let tid = Literal::u32_unsuffixed(*tid);
                quote! { (#tid, &#img) }
            })
            .collect();
        self.spent += start.elapsed();
        quote! { &[#(#pairs),*] }
    }

    /// Every `static` the emitted wirings name, and a one-line report of what they cost.
    pub(crate) fn finish(self, what: &str) -> TokenStream {
        eprintln!(
            "[spyre-consts] {what}: {} image(s) expanding to {:.1} MB, carried as {} distinct \
             row(s) = {:.2} MB of literal, derived in {:.3} s",
            self.image_items.len(),
            self.expanded as f64 / 1e6,
            self.row_items.len(),
            self.literal as f64 / 1e6,
            self.spent.as_secs_f64(),
        );
        let (rows, images, seats) = (self.row_items, self.image_items, self.seat_items);
        quote! {
            #(#rows)*
            #(#images)*
            #(#seats)*
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(list: &[usize], runs: &[(u32, u32, u32)]) -> Vec<usize> {
        runs.iter()
            .flat_map(|&(first, len, times)| {
                list[first as usize..(first + len) as usize].repeat(times as usize)
            })
            .collect()
    }

    /// Runs spell back exactly the rows they were found over — periodic, literal and mixed.
    #[test]
    fn runs_spell_back_their_rows() {
        let cases: Vec<Vec<usize>> = vec![
            vec![],
            vec![7],
            vec![1, 2, 3, 4, 5],
            vec![0; 1000],
            (0..900).map(|i| i % 3).collect(),
            [vec![9, 8], (0..600).map(|i| i % 2).collect(), vec![5, 6, 7]].concat(),
            (0..3 * (RUN_WINDOW + 1))
                .map(|i| i % (RUN_WINDOW + 1))
                .collect(),
        ];
        for seq in cases {
            let (list, runs) = runs_of(&seq);
            assert_eq!(expand(&list, &runs), seq);
        }
    }

    /// A constant table compresses to one row and one run.
    #[test]
    fn a_constant_table_is_one_row_and_one_run() {
        let (list, runs) = runs_of(&[4; 64]);
        assert_eq!(list, vec![4]);
        assert_eq!(runs, vec![(0, 1, 64)]);
    }
}
