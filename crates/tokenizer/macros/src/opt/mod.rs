// SPDX-License-Identifier: Apache-2.0
//! The transformations: each rewrites a program into one that gives the same tokens, where
//! an analysis proves it does and [`crate::cost`] says the result is cheaper.

mod cut;
mod memoize;

use crate::grammar::Grammar;
use crate::ir::Program;
use crate::machine::Machine;
use crate::passes::derive::Derived;
use crate::text::Text;

pub fn optimize(
    program: Program,
    grammar: (&Grammar, &Derived),
    machine: &Machine,
    text: &Text,
) -> Program {
    let program = cut::cut(program, grammar, machine, text);
    memoize::memoize(program, machine, text)
}
