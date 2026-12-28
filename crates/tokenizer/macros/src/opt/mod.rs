// SPDX-License-Identifier: Apache-2.0
//! The transformations: each rewrites a program into one that gives the same tokens, where
//! an analysis proves it does. Which of them are taken is what [`crate::cost`] says is
//! cheapest of the programs they give between them.

mod chars;
mod cut;
mod lanes;
mod memoize;
mod outline;
mod search;
mod tabulate;

use std::collections::BTreeSet;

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
/// the words the grammar knows are looked up, whether a word is cut into its stretches, and
/// whether the stretches the grammar knows are looked up.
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
const CLOSE: f64 = 1.03;

/// The cheapest way to cut a word, and the text as it is cut so where that is not as the
/// grammar's joins say: what a program costs that looks up what it is run on. Of the tables
/// the model cannot tell apart, the one that misses fewest cuts.
fn way(
    program: &Program,
    (grammar, joins, by_text): (&Grammar, Option<&Joins>, &tabulate::Known),
    (machine, text): (&Machine, &Text),
    missing: &dyn Fn(&[cut::Pair]) -> Option<Text>,
) -> Option<(cut::Way, Option<Text>)> {
    let near = Words::NEAR[0];
    let formed = |way: &cut::Way| {
        let cut = cut::cut(program, joins, Some(way))?;
        // One that looks its words up itself has nothing left to be tabulated.
        let tabled = tabulate::tabulate(&cut, by_text, (grammar.splits, true), near);
        Some(tabled.unwrap_or(cut))
    };
    let walk = cut::Walk::default();
    let tables = cut::Table::all(joins?, &text.parted).into_iter();
    let mut ways: Vec<cut::Way> = tables.map(|table| cut::Way { table, walk }).collect();
    ways.sort_by(|a, b| a.table.share.total_cmp(&b.table.share));
    let none = memoize::Memo::default();
    let first = formed(ways.first()?)?;
    let memo = memoize::shaped(&first, (&none, &none), true, (machine, text)).1;
    let cost = |way: &cut::Way, text: &Text| {
        let kept = memoize::with(&formed(way)?, &memo);
        Some(cost::estimate(&kept, machine, text).cycles)
    };
    // What one costs that misses no cut is the least it can: one that costs little more
    // than that with those it misses is no dearer than any other.
    let least = (ways.iter())
        .filter_map(|way| cost(way, text))
        .fold(f64::MAX, f64::min);
    let mut priced = ways.into_iter().filter_map(|way| {
        let missed = missing(&way.table.missed);
        let cycles = cost(&way, missed.as_ref().unwrap_or(text))?;
        Some((cycles, way, missed))
    });
    let mut dearer = Vec::new();
    let near = priced
        .by_ref()
        .find_map(|way| match way.0 <= least * CLOSE {
            true => Some(way),
            false => {
                dearer.push(way);
                None
            }
        });
    let taken = near.or_else(|| dearer.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)));
    let (_, way, missed) = taken?;
    let on = missed.as_ref().unwrap_or(text);
    let walks = cut::Walk::all(grammar.splits).filter_map(|walk| {
        let table = way.table.clone();
        let way = cut::Way { table, walk };
        Some((cost(&way, on)?, way))
    });
    let (_, way) = walks.min_by(|a, b| a.0.total_cmp(&b.0))?;
    Some((way, missed))
}

pub fn optimize(
    lowered: &dyn Fn(Near) -> (Program, Merging),
    (grammar, derived, numbers, joins): (&Grammar, &Derived, &Numbers, Option<&Joins>),
    machine: &Machine,
    text: &Text,
    missing: &dyn Fn(&[cut::Pair]) -> Option<Text>,
) -> Program {
    let grammar_of = (grammar, derived, numbers);
    let by_text = tabulate::Known::of(grammar, derived, text.turns.second);
    let first = lowered(Words::NEAR[0]);
    // How a word is cut, and the text as it is cut so: a cut a table misses costs what the
    // longer stretch does.
    let chosen = way(
        &first.0,
        (grammar, joins, &by_text),
        (machine, text),
        missing,
    );
    let (way, cut_so) = chosen.map_or((None, None), |(way, text)| (Some(way), text));
    let text = cut_so.as_ref().unwrap_or(text);
    let on = (machine, text);
    let cut = |program: &Program| cut::cut(program, joins, way.as_ref());
    // How long a token may be that is kept as a short one: what looking a word up costs with
    // each says, of the program as it reads where it looks its words up itself, and with what
    // it is run on tabulated where it does not.
    let nears = Words::NEAR.map(|near| {
        let lowered = match grammar.ignore_merges && near != Words::NEAR[0] {
            true => lowered(near),
            false => first.clone(),
        };
        // What is looked up is a word where a text is split into words, and a stretch
        // of the text where it is not.
        let looked = match (grammar.ignore_merges, grammar.splits) {
            (true, _) => Some(lowered.0.clone()),
            (false, true) => tabulate::tabulate(&lowered.0, &by_text, (true, false), near),
            (false, false) => cut(&lowered.0)
                .and_then(|cut| tabulate::tabulate(&cut, &by_text, (false, true), near)),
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
    // The program as it was, and with its short words merged in lanes: in as many as each
    // choice of these says.
    let laned = |program: &Program, taken: usize| {
        let counts = lanes::LANES.iter().enumerate();
        let counts = counts.filter(|(at, _)| taken >> at & 1 == 1);
        let counts: Vec<usize> = counts.map(|(_, count)| *count).collect();
        match counts.is_empty() {
            true => Some(program.clone()),
            false => lanes::lanes(program, &merging, numbers, &counts),
        }
    };
    let mut bases: Vec<Program> = (0..1usize << lanes::LANES.len())
        .map_while(|taken| laned(&program, taken))
        .collect();
    let formed = |base: &Program, form: Form| {
        let cut = match form.cuts {
            true => cut(base)?,
            false => base.clone(),
        };
        tabulate::tabulate(&cut, &by_text, (form.whole, form.stretches), near)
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
    // The forms, each with the places shaped for the program as it was in it.
    let mut forms: Vec<(Form, memoize::Memo)> = Vec::new();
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
            forms.extend(places(&program, form, (&words, &none)).map(|memo| (form, memo)));
        }
    }
    // What each of some programs costs in each of some forms with those places.
    type Costed = (f64, usize, usize);
    let costed = |bases: &[Program], some: Vec<(usize, usize)>| -> Vec<Costed> {
        let each = some.into_iter().filter_map(|(at, form)| {
            let (shape, memo) = &forms[form];
            let kept = memoize::with(&formed(&bases[at], *shape)?, memo);
            Some((cost::estimate(&kept, machine, text).cycles, at, form))
        });
        each.collect()
    };
    let cheapest = |found: &mut Vec<Costed>| found.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The form that is cheapest for the program as it was, and in it every other program.
    let mut found = costed(&bases, (0..forms.len()).map(|form| (0, form)).collect());
    cheapest(&mut found);
    let taken = found.first().map_or(0, |(_, _, form)| *form);
    let in_it = |bases: std::ops::Range<usize>| bases.map(|at| (at, taken)).collect();
    found.extend(costed(&bases, in_it(1..bases.len())));
    cheapest(&mut found);
    // The cheapest of them, and the program as it was, with the words searched that are as
    // long as each of these.
    let least = found.first().map_or(0, |(_, at, _)| *at);
    let from = bases.len();
    if let Some(search) = search::search(&program, &merging, grammar_of, on) {
        let tabled = BTreeSet::from([0, least]).into_iter();
        for tabled in tabled.filter_map(|taken| laned(&search.tabled, taken)) {
            let searched =
                [0, 16, 32, 64, 128, 256].map(|from| search.from(&tabled, &merging, from));
            bases.extend(searched.into_iter().flatten());
        }
    }
    found.extend(costed(&bases, in_it(from..bases.len())));
    cheapest(&mut found);
    // And the few that are cheapest in it, in the other forms.
    let few: BTreeSet<usize> = found.iter().take(TAKEN).map(|(_, at, _)| *at).collect();
    let others = (few.into_iter().filter(|at| *at != 0))
        .flat_map(|at| (0..forms.len()).map(move |form| (at, form)))
        .filter(|(_, form)| *form != taken);
    found.extend(costed(&bases, others.collect()));
    cheapest(&mut found);
    // Those the model cannot tell apart differ by what the sample has too little of to
    // say, which is its long words: what the program costs for those alone.
    let told;
    let long = match &text.long {
        Some(long) => long,
        None => {
            told = text.of_words(search::LONG.0, search::LONG.1);
            &told
        }
    };
    let long = |program: &Program| cost::estimate(program, machine, long).cycles;
    let least = found.first().map_or(0.0, |(cycles, ..)| *cycles);
    let close = found.iter().filter(|(cycles, ..)| *cycles <= least * CLOSE);
    let mut close: Vec<Costed> = close
        .filter_map(|(_, at, form)| {
            let (shape, memo) = &forms[*form];
            let kept = memoize::with(&formed(&bases[*at], *shape)?, memo);
            Some((long(&kept), *at, *form))
        })
        .collect();
    cheapest(&mut close);
    // The few that are cheapest for those, and the one that is cheapest for the sample, are
    // each given the places shaped for it, and what it then costs says which is taken.
    let few = close.iter().take(TAKEN).map(|(_, at, form)| (*at, *form));
    let few: BTreeSet<(usize, usize)> = (found.iter().take(1))
        .map(|(_, at, form)| (*at, *form))
        .chain(few)
        .collect();
    let taken = few.into_iter().filter_map(|(at, form)| {
        let (form, from) = &forms[form];
        let words = words(&bases[at], form.whole, from)?;
        let memo = places(&bases[at], *form, (&words, from))?;
        let kept = memoize::with(&formed(&bases[at], *form)?, &memo);
        let cycles = cost::estimate(&kept, machine, text).cycles;
        Some((cycles, kept))
    });
    let taken: Vec<(f64, Program)> = taken.collect();
    let least = (taken.iter())
        .map(|(cycles, _)| *cycles)
        .fold(f64::MAX, f64::min);
    let close = (taken.into_iter())
        .filter(|(cycles, _)| *cycles <= least * CLOSE)
        .map(|(_, kept)| (long(&kept), kept));
    let best = close.min_by(|a, b| a.0.total_cmp(&b.0));
    let best = best.map_or(program, |(_, kept)| kept);
    outline::outline(best, machine, text)
}
