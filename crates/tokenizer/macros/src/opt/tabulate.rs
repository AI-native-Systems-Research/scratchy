// SPDX-License-Identifier: Apache-2.0
//! Tabulation: what a program gives for a word the grammar already knows is read from a
//! table, and the program is not run on it.
//!
//! The analysis is [`crate::passes::derive`]: a token a word can hold is what its own text
//! merges into, so a word that is the text of such a token has that one token, and so has
//! a stretch of a word that no merge reaches out of. The rewrite looks the word, or the
//! stretch, up among those texts, gives out the token if it is one, and runs the program
//! as it was if it is not.

use crate::grammar::Grammar;
use crate::ir::{Build, Odds, Program, Stmt, c};
use crate::maps::{NONE, Words};
use crate::passes::derive::Derived;

/// What is run on each stretch of a word: whether `block` has such a block in it.
fn nested(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Within(..) => true,
        Stmt::If(_, then, otherwise) => nested(then) || nested(otherwise),
        Stmt::Loop(body) | Stmt::Scope(_, body) | Stmt::Given(_, body) => nested(body),
        _ => false,
    })
}

/// What `body` writes, with what the grammar knows looked up before it.
fn write(b: &mut Build, words: &Words, body: &mut dyn FnMut(&mut Build)) {
    b.scope(|b, done| {
        let id = words.get(b);
        b.when(
            id.clone().differs(c(NONE)).odds(Odds::Token {
                one: 1.0,
                more: 0.0,
            }),
            |b| {
                b.push(Stmt::Emit(id));
                b.push(Stmt::Exit(done));
            },
        );
        body(b);
    });
}

/// `program` with what the grammar knows tabulated: the words, unless it looks them up
/// already, and the stretches of a word, where it is run on those. A token of `near` bytes
/// or fewer is kept as a short one.
pub fn tabulate(
    program: &Program,
    grammar: &Grammar,
    derived: &Derived,
    (whole, stretches): (bool, bool),
    near: u64,
) -> Option<Program> {
    let body = program.body.clone();
    if (whole && grammar.ignore_merges) || (stretches && !nested(&body)) {
        return None;
    }
    if !whole && !stretches {
        return Some(program.clone());
    }
    let mut b = Build::on(program.clone());
    let made = |id: usize| derived.atoms[id] || derived.split[id].is_some();
    let pieces: Vec<Option<&[u8]>> = (0..grammar.ids)
        .map(|id| made(id).then(|| &grammar.pieces[id][..]))
        .collect();
    let words = Words::write(&mut b, &pieces, near);
    let mut inner = |b: &mut Build| {
        b.copy(&body, &mut |b, stmt| match stmt {
            Stmt::Within(from, to, inner) if stretches && !nested(inner) => {
                b.within(from.clone(), to.clone(), |b| {
                    write(b, &words, &mut |b| b.copy(inner, &mut |_, _| false));
                });
                true
            }
            _ => false,
        })
    };
    match whole {
        true => write(&mut b, &words, &mut inner),
        false => inner(&mut b),
    }
    Some(b.finish())
}
