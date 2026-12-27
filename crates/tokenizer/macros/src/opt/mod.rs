// SPDX-License-Identifier: Apache-2.0
//! The transformations: each rewrites a program into one that gives the same tokens, where
//! an analysis proves it does. Which of them are taken is what [`crate::cost`] says is
//! cheapest of the programs they give between them.

mod cut;
mod memoize;
mod search;
mod tabulate;

use crate::cost;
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
    let grammar_of = (grammar, derived, numbers);
    // The program as it was, and with the words searched that are as long as each of these.
    let search = search::search(&program, &merging, grammar_of, (machine, text));
    let searched = (search.iter())
        .flat_map(|search| [0, 16, 32, 64, 128, 256].map(|from| search.from(&merging, from)))
        .flatten();
    let bases: Vec<Program> = std::iter::once(program.clone()).chain(searched).collect();
    // A word a program has worked out is kept, so how it works one out is what it does
    // for the words that are new, and which those are depends on the places words are
    // kept in. The places are shaped for the program as it was, with its words cut and
    // not, and with the words the grammar knows tabulated and not; of the programs that
    // work a word out otherwise, the cheapest with those places is taken, and then the
    // places are shaped for it.
    let cut = |base: &Program, cut: bool| match cut {
        true => cut::cut(base, grammar, joins, text),
        false => Some(base.clone()),
    };
    let mut best: Option<(f64, Program)> = None;
    for cuts in [false, true] {
        let Some(plain) = cut(&program, cuts) else {
            continue;
        };
        let tabulated = |cut: &Program, tabulated: bool| match tabulated {
            true => tabulate::tabulate(cut, grammar, derived),
            false => Some(cut.clone()),
        };
        for tabulates in [false, true] {
            let Some(plain) = tabulated(&plain, tabulates) else {
                continue;
            };
            let (_, _, memo) = memoize::memoize(plain, machine, text);
            for base in &bases {
                let candidate = cut(base, cuts).and_then(|cut| tabulated(&cut, tabulates));
                let Some(candidate) = candidate else {
                    continue;
                };
                let kept = memoize::with(&candidate, &memo);
                let cycles = cost::estimate(&kept, machine, text).cycles;
                if best.as_ref().is_none_or(|(least, _)| cycles < *least) {
                    best = Some((cycles, candidate));
                }
            }
        }
    }
    match best {
        Some((_, candidate)) => memoize::memoize(candidate, machine, text).1,
        None => program,
    }
}
