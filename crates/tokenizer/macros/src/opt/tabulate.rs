// SPDX-License-Identifier: Apache-2.0
//! Tabulation: what a program gives for a word the grammar already knows is read from a
//! table, and the program is not run on it.
//!
//! The analysis is [`crate::passes::derive`]: a token a word can hold is what its own text
//! merges into, so a word that is the text of such a token has that one token. The rewrite
//! looks the word up among those texts, gives out the token if it is one, and runs the
//! program as it was if it is not.

use crate::grammar::Grammar;
use crate::ir::{Build, Odds, Program, Stmt, c};
use crate::maps::{NONE, Words};
use crate::passes::derive::Derived;

/// What is run on a word, or on each stretch of one: whether `block` has such a block in
/// it.
fn nested(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Within(..) => true,
        Stmt::If(_, then, otherwise) => nested(then) || nested(otherwise),
        Stmt::Loop(body) | Stmt::Scope(_, body) | Stmt::Given(_, body) => nested(body),
        _ => false,
    })
}

/// The block `body` with the words the grammar knows looked up before it.
fn write(b: &mut Build, words: &Words, body: &[Stmt]) {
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
        b.copy(body, &mut |_, _| false);
    });
}

/// `program` with the words the grammar knows tabulated, unless it looks them up already.
pub fn tabulate(program: &Program, grammar: &Grammar, derived: &Derived) -> Option<Program> {
    if grammar.ignore_merges {
        return None;
    }
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let made = |id: usize| derived.atoms[id] || derived.split[id].is_some();
    let pieces: Vec<Option<&[u8]>> = (0..grammar.ids)
        .map(|id| made(id).then(|| &grammar.pieces[id][..]))
        .collect();
    let words = Words::write(&mut b, &pieces);
    if !nested(&body) {
        write(&mut b, &words, &body);
        return Some(b.finish());
    }
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Within(from, to, inner) if !nested(inner) => {
            b.within(from.clone(), to.clone(), |b| write(b, &words, inner));
            true
        }
        _ => false,
    });
    Some(b.finish())
}
