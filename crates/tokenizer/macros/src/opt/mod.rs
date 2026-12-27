// SPDX-License-Identifier: Apache-2.0
//! The transformations: each rewrites a program into one that gives the same tokens, where
//! an analysis proves it does. Which of them are taken is what [`crate::cost`] says is
//! cheapest of the programs they give between them.

mod cut;
mod memoize;
mod search;
mod tabulate;

use crate::grammar::Grammar;
use crate::ir::Program;
use crate::lower::Merging;
use crate::machine::Machine;
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::passes::prove::Joins;
use crate::text::Text;

pub fn optimize(
    (program, merging): (Program, Merging),
    (grammar, derived, numbers, joins): (&Grammar, &Derived, &Numbers, Option<&Joins>),
    machine: &Machine,
    text: &Text,
) -> Program {
    let mut best: Option<(f64, Program)> = None;
    let grammar_of = (grammar, derived, numbers);
    // The program as it was, and with the words searched that are as long as each of these.
    let search = search::search(&program, &merging, grammar_of, (machine, text));
    let searched = (search.iter())
        .flat_map(|search| [0, 16, 32, 64, 128, 256].map(|from| search.from(&merging, from)))
        .flatten();
    for base in std::iter::once(program.clone()).chain(searched) {
        let cuts = [Some(base.clone()), cut::cut(&base, grammar, joins, text)];
        for cut in cuts.into_iter().flatten() {
            let tabulated = [
                Some(cut.clone()),
                tabulate::tabulate(&cut, grammar, derived),
            ];
            for tabulated in tabulated.into_iter().flatten() {
                let (cycles, candidate) = memoize::memoize(tabulated, machine, text);
                if best.as_ref().is_none_or(|(least, _)| cycles < *least) {
                    best = Some((cycles, candidate));
                }
            }
        }
    }
    best.map_or(program, |(_, program)| program)
}
