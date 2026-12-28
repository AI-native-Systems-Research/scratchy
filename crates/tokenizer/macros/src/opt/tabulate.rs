// SPDX-License-Identifier: Apache-2.0
//! Tabulation: what a program gives for a word the grammar already knows is read from a
//! table, and the program is not run on it.
//!
//! The analysis is [`crate::passes::derive`]: a token a word can hold is what its own text
//! merges into, so a word that is the text of such a token has that one token, and so has
//! a stretch of a word that no merge reaches out of. The rewrite looks the word, or the
//! stretch, up among those texts, gives out the token if it is one, and runs the program
//! as it was if it is not.

use std::cell::RefCell;
use std::rc::Rc;

use crate::grammar::Grammar;
use crate::ir::{Build, Program, Stmt, Table};
use crate::maps::{Near, Words};
use crate::passes::derive::Derived;

/// The words and their tables, which are the first of a program's.
type Written = Rc<(Words, Vec<Table>)>;

/// What the grammar knows, by its text: the tables are written once for each way to keep the
/// short tokens, and are the same ones in every program that reads them.
pub struct Known<'a> {
    grammar: &'a Grammar<'a>,
    derived: &'a Derived,
    /// How far a word's second eight bytes are turned.
    turn: u32,
    written: RefCell<Vec<(Near, Written)>>,
}

impl<'a> Known<'a> {
    pub fn of(grammar: &'a Grammar<'a>, derived: &'a Derived, turn: u32) -> Self {
        Known {
            grammar,
            derived,
            turn,
            written: RefCell::new(Vec::new()),
        }
    }

    fn written(&self, near: Near) -> Written {
        let before = (self.written.borrow().iter())
            .find(|(kept, _)| *kept == near)
            .map(|(_, written)| written.clone());
        before.unwrap_or_else(|| {
            let (grammar, derived) = (self.grammar, self.derived);
            let made = |id: usize| derived.atoms[id] || derived.split[id].is_some();
            let pieces: Vec<Option<&[u8]>> = (0..grammar.ids)
                .map(|id| made(id).then(|| &grammar.pieces[id][..]))
                .collect();
            let mut b = Build::on(Program::default());
            let words = Words::write(&mut b, &pieces, near, self.turn);
            let written = Rc::new((words, b.finish().tables));
            self.written.borrow_mut().push((near, written.clone()));
            written
        })
    }
}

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
        b.when(words.is(&id), |b| {
            b.push(Stmt::Emit(id));
            b.push(Stmt::Exit(done));
        });
        body(b);
    });
}

/// `program` with what the grammar knows tabulated: the words, unless it looks them up
/// already, and the stretches of a word, where it is run on those. The short
/// tokens are kept as `near` says.
pub fn tabulate(
    program: &Program,
    known: &Known,
    (whole, stretches): (bool, bool),
    near: Near,
) -> Option<Program> {
    let body = program.body.clone();
    if (whole && known.grammar.ignore_merges) || (stretches && !nested(&body)) {
        return None;
    }
    if !whole && !stretches {
        return Some(program.clone());
    }
    let mut b = Build::on(program.clone());
    let written = known.written(near);
    let words = written.0.after(b.tables(&written.1));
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
