// SPDX-License-Identifier: Apache-2.0
//! The transformations: each rewrites a program into one that gives the same tokens, where
//! an analysis proves it does. Which of them are taken is what [`crate::cost`] says is
//! cheapest of the programs they give between them.

mod chars;
mod cut;
mod memoize;
mod outline;
mod search;
mod tabulate;

use crate::cost;
use crate::grammar::Grammar;
use crate::ir::{Expr, Odds, Program, Stmt};
use crate::lower::Merging;
use crate::machine::Machine;
use crate::maps::{Near, Words};
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::passes::prove::Joins;
use crate::text::Text;

/// Where `body` gives out the token of a word that is one, and leaves.
fn known(body: &[Stmt]) -> Option<usize> {
    let one = |odds: &Odds| match odds {
        Odds::Token { one, more } => (*one, *more) == (1.0, 0.0),
        Odds::Foretold(_) => true,
        _ => false,
    };
    body.iter().position(|stmt| match stmt {
        Stmt::If(Expr::Likely(_, odds), then, otherwise) => {
            let leaves = matches!(then.last(), Some(Stmt::Return | Stmt::Exit(_)));
            one(odds) && leaves && otherwise.is_empty()
        }
        _ => false,
    })
}

/// Whether what is run on a word, `body`, first gives out the token of a word that is one.
fn looks(body: &[Stmt]) -> bool {
    match body {
        [Stmt::Scope(_, inner)] if known(body).is_none() => looks(inner),
        body => known(body).is_some(),
    }
}

/// How a program is made of one that works a word out by merging or by a search: whether
/// the words the grammar knows are looked up, whether a word is cut into its stretches,
/// and whether the stretches the grammar knows are looked up.
#[derive(Clone, Copy)]
struct Form {
    whole: bool,
    cuts: bool,
    stretches: bool,
}

/// How many of the programs that are cheapest with the places shaped for another are given
/// places of their own.
const TAKEN: usize = 3;

/// How closely the model tells what two programs cost apart: one that costs no more than
/// this many times what another does is not known to cost more.
const CLOSE: f64 = 1.01;

pub fn optimize(
    lowered: &dyn Fn(Near) -> (Program, Merging),
    (grammar, derived, numbers, joins): (&Grammar, &Derived, &Numbers, Option<&Joins>),
    machine: &Machine,
    text: &Text,
) -> Program {
    let grammar_of = (grammar, derived, numbers);
    let on = (machine, text);
    // How long a token may be that is kept as a short one, and whether there are marks of
    // which there are: what looking a word up costs with each says, of the program as it reads where it looks its words up itself, and
    // with what it is run on tabulated where it does not.
    let first = lowered(Words::NEAR[0]);
    let nears = Words::NEAR.map(|near| {
        let lowered = match grammar.ignore_merges && near != Words::NEAR[0] {
            true => lowered(near),
            false => first.clone(),
        };
        // What is looked up is a word where a text is split into words, and a stretch
        // of the text where it is not.
        let looked = match (grammar.ignore_merges, grammar.splits) {
            (true, _) => Some(lowered.0.clone()),
            (false, true) => tabulate::tabulate(&lowered.0, grammar, derived, (true, false), near),
            (false, false) => cut::cut(&lowered.0, joins)
                .and_then(|cut| tabulate::tabulate(&cut, grammar, derived, (false, true), near)),
        };
        let cycles = looked.map_or(f64::MAX, |looked| {
            cost::estimate(&looked, machine, text).cycles
        });
        (cycles, near, lowered)
    });
    let Some((_, near, (program, merging))) =
        (nears.into_iter()).min_by(|a, b| a.0.total_cmp(&b.0))
    else {
        unreachable!("there is more than one length to choose from")
    };
    // A character that is a token from the start is taken so where that costs less.
    let cost = |program: &Program| cost::estimate(program, machine, text).cycles;
    let program = match chars::chars(&program, &merging, grammar_of, text) {
        Some(whole) if cost(&whole) < cost(&program) => whole,
        _ => program,
    };
    // The program as it was, and with the words searched that are as long as each of these.
    let search = search::search(&program, &merging, grammar_of, on);
    let searched = (search.iter())
        .flat_map(|search| [0, 16, 32, 64, 128, 256].map(|from| search.from(&merging, from)))
        .flatten();
    let bases: Vec<Program> = std::iter::once(program.clone()).chain(searched).collect();
    let formed = |base: &Program, form: Form| {
        let cut = match form.cuts {
            true => cut::cut(base, joins)?,
            false => base.clone(),
        };
        tabulate::tabulate(&cut, grammar, derived, (form.whole, form.stretches), near)
    };
    // A word a program has worked out is kept, and so is a stretch of a word, so how it
    // works one out is what it does for those that are new, and which those are depends
    // on the places they are kept in. The places for words are shaped for the program as
    // it was, not cut, and those for stretches with them; of the programs that work a
    // word out otherwise, the cheapest with those places is taken, and then the places
    // are shaped for it.
    let none = memoize::Memo::default();
    let words = |base: &Program, whole: bool, from: &memoize::Memo| {
        let form = Form {
            whole,
            cuts: false,
            stretches: false,
        };
        Some(memoize::shaped(&formed(base, form)?, (&none, from), false, on).1)
    };
    let places =
        |base: &Program, form: Form, (words, from): (&memoize::Memo, &memoize::Memo)| match form
            .cuts
        {
            true => Some(memoize::shaped(&formed(base, form)?, (words, from), true, on).1),
            false => Some(words.clone()),
        };
    // The programs, each with what it costs with the places shaped for the program as it
    // was in its form, and those places.
    let mut found: Vec<(f64, usize, Form, memoize::Memo)> = Vec::new();
    for whole in [false, true] {
        let Some(words) = words(&program, whole, &none) else {
            continue;
        };
        for (cuts, stretches) in [(false, false), (true, false), (true, true)] {
            let form = Form {
                whole,
                cuts,
                stretches,
            };
            let Some(memo) = places(&program, form, (&words, &none)) else {
                continue;
            };
            for (at, base) in bases.iter().enumerate() {
                let Some(candidate) = formed(base, form) else {
                    continue;
                };
                let kept = memoize::with(&candidate, &memo);
                let cycles = cost::estimate(&kept, machine, text).cycles;
                found.push((cycles, at, form, memo.clone()));
            }
        }
    }
    // The few that are cheapest so are each given the places shaped for it, and what it
    // then costs says which is taken.
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let taken = found.iter().take(TAKEN).filter_map(|(_, at, form, from)| {
        let words = words(&bases[*at], form.whole, from)?;
        let memo = places(&bases[*at], *form, (&words, from))?;
        let kept = memoize::with(&formed(&bases[*at], *form)?, &memo);
        let cycles = cost::estimate(&kept, machine, text).cycles;
        Some((cycles, kept))
    });
    let taken: Vec<(f64, Program)> = taken.collect();
    // Those the model cannot tell apart differ by what the sample has too little of to
    // say: of them the one is taken that costs least for a long word.
    let least = taken
        .iter()
        .map(|(cycles, _)| *cycles)
        .fold(f64::MAX, f64::min);
    let long = text.of_words(search::LONG.0, search::LONG.1);
    let close = (taken.into_iter())
        .filter(|(cycles, _)| *cycles <= least * CLOSE)
        .map(|(_, kept)| (cost::estimate(&kept, machine, &long).cycles, kept));
    let best = close.min_by(|a, b| a.0.total_cmp(&b.0));
    let best = best.map_or(program, |(_, kept)| kept);
    outline::outline(best, machine, text)
}
