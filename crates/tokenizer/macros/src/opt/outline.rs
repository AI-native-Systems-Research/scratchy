// SPDX-License-Identifier: Apache-2.0
//! Outlining: what a program does for the few words it does not give out at once is a
//! function of its own, and what it does for every word is written where the words are
//! found, with no function to go into and come back from.
//!
//! The analysis is of the program. The statements after one that may leave the program
//! are all it still does for a word that did not leave there, where nothing follows the
//! blocks they are in: then leaving any of those blocks is leaving the program, and a
//! function that does those statements and returns does the same. What it has to be given
//! are the locals they use that are set before them. The rewrite makes them that
//! function. After which statement is a different program for each, and the one
//! [`crate::cost`] finds cheapest is taken, the program as it was among them.

use std::collections::BTreeSet;

use crate::cost;
use crate::ir::{Expr, Program, Stmt, Var};
use crate::machine::Machine;
use crate::text::Text;

/// The locals `block` sets, and those it uses in any way.
fn locals(block: &[Stmt], sets: &mut BTreeSet<Var>, uses: &mut BTreeSet<Var>) {
    fn expr(of: &Expr, uses: &mut BTreeSet<Var>) {
        match of {
            Expr::Const(_) | Expr::Least(_) => {}
            Expr::Var(var) => {
                uses.insert(*var);
            }
            Expr::Bin(_, left, right) => {
                expr(left, uses);
                expr(right, uses);
            }
            Expr::Select(condition, then, otherwise) => {
                expr(condition, uses);
                expr(then, uses);
                expr(otherwise, uses);
            }
            Expr::Byte(of)
            | Expr::Eight(of)
            | Expr::Likely(of, _)
            | Expr::Lowest(of)
            | Expr::Highest(of)
            | Expr::Load(_, of)
            | Expr::Read(_, of) => expr(of, uses),
        }
    }
    for stmt in block {
        match stmt {
            Stmt::Set(var, value) => {
                expr(value, uses);
                uses.insert(*var);
                sets.insert(*var);
            }
            Stmt::Store(_, index, value) => {
                expr(index, uses);
                expr(value, uses);
            }
            Stmt::Grow(_, of) | Stmt::Emit(of) => expr(of, uses),
            Stmt::Give(count, ids) => {
                expr(count, uses);
                ids.iter().for_each(|id| expr(id, uses));
            }
            Stmt::If(condition, then, otherwise) => {
                expr(condition, uses);
                locals(then, sets, uses);
                locals(otherwise, sets, uses);
            }
            Stmt::Within(from, to, body) => {
                expr(from, uses);
                expr(to, uses);
                locals(body, sets, uses);
            }
            Stmt::Loop(body)
            | Stmt::Scope(_, body)
            | Stmt::Given(_, body)
            | Stmt::Apart(_, body) => locals(body, sets, uses),
            Stmt::Break | Stmt::Exit(_) | Stmt::Return | Stmt::Fill(..) => {}
        }
    }
}

/// Whether `stmt` may leave the program: return, or leave one of the blocks `open`, which
/// nothing follows.
fn leaves(stmt: &Stmt, open: &[usize]) -> bool {
    let any = |block: &[Stmt]| block.iter().any(|stmt| leaves(stmt, open));
    match stmt {
        Stmt::Return => true,
        Stmt::Exit(name) => open.contains(name),
        Stmt::If(_, then, otherwise) => any(then) || any(otherwise),
        Stmt::Loop(body)
        | Stmt::Scope(_, body)
        | Stmt::Within(_, _, body)
        | Stmt::Given(_, body)
        | Stmt::Apart(_, body) => any(body),
        _ => false,
    }
}

/// `block`, which nothing follows, once for each statement in it that may leave the
/// program and has others after it: with those a function of their own. `set` are the
/// locals set before the block.
fn split(block: &[Stmt], open: &mut Vec<usize>, set: &BTreeSet<Var>) -> Vec<Vec<Stmt>> {
    let mut found = Vec::new();
    let mut before = set.clone();
    for (at, stmt) in block.iter().enumerate() {
        let (head, rest) = block.split_at(at + 1);
        if rest.is_empty() {
            let inner = match stmt {
                Stmt::Scope(name, body) => {
                    open.push(*name);
                    let inner = split(body, open, &before);
                    open.pop();
                    inner
                }
                Stmt::Given(_, body) => split(body, open, &before),
                _ => Vec::new(),
            };
            found.extend(inner.into_iter().map(|body| {
                let last = match stmt {
                    Stmt::Scope(name, _) => Stmt::Scope(*name, body),
                    Stmt::Given(given, _) => Stmt::Given(*given, body),
                    _ => unreachable!("only a block is split"),
                };
                block[..at].iter().cloned().chain([last]).collect()
            }));
            break;
        }
        locals(
            std::slice::from_ref(stmt),
            &mut before,
            &mut BTreeSet::new(),
        );
        if leaves(stmt, open) {
            let mut uses = BTreeSet::new();
            locals(rest, &mut BTreeSet::new(), &mut uses);
            let given = uses.intersection(&before).copied().collect();
            let apart = Stmt::Apart(given, rest.to_vec());
            found.push(head.iter().cloned().chain([apart]).collect());
        }
    }
    found
}

/// `program` with what it does for some of its words a function of its own, where it is
/// cheaper so.
pub fn outline(program: Program, machine: &Machine, text: &Text) -> Program {
    let split = split(&program.body, &mut Vec::new(), &BTreeSet::new());
    let programs = split.into_iter().map(|body| Program {
        body,
        ..program.clone()
    });
    std::iter::once(program.clone())
        .chain(programs)
        .map(|program| (cost::estimate(&program, machine, text).cycles, program))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(program, |(_, program)| program)
}
