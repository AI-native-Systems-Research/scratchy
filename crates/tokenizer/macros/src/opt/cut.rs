// SPDX-License-Identifier: Apache-2.0
//! Cutting: a word is the stretches between the places no merge reaches across, and its
//! tokens are theirs, one stretch after another.
//!
//! The analysis is [`crate::passes::prove`], of the grammar: the pairs of neighbouring
//! characters some merge joins. The rewrite reads the word a character at a time, and runs
//! the program as it was on each stretch that ends where two characters meet that no merge
//! joins. A program that looks at more than its symbols (a word that is a token being that
//! token) is left as it was.

use crate::cost;
use crate::grammar::Grammar;
use crate::ir::{Build, Expr, LEN, Program, Stmt, byte, c, eight, load, select, var};
use crate::machine::Machine;
use crate::passes::derive::Derived;
use crate::passes::prove::{self, Joins};
use crate::text::Text;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Bit `index` of a table of bits.
fn bit(table: usize, index: Expr) -> Expr {
    (load(table, index.clone() >> c(3)) >> (index & c(7))) & c(1)
}

fn set(bits: &mut [u8], index: usize) {
    bits[index / 8] |= 1 << (index % 8);
}

fn cut_program(program: &Program, grammar: &Grammar, joins: &Joins, text: &Text) -> Program {
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    // The pairs of one-byte characters, each a bit of its own.
    let side = if grammar.byte_level { 256 } else { 128 };
    let mut near = vec![0u8; side * side / 8];
    for before in 0..side {
        for after in 0..side {
            let joined = joins.pairs.contains(&(before as u32, after as u32));
            if joined || !joins.firm[before] || !joins.firm[after] {
                set(&mut near, before * side + after);
            }
        }
    }
    let near = b.table(1, near);
    // Every other pair is a bit where its characters say: one bit may be many pairs', and
    // a stretch is then not ended where it could have been.
    let wide: Vec<&(u32, u32)> = (joins.pairs.iter())
        .filter(|(before, after)| (*before | *after) as usize >= side)
        .collect();
    let bits = (wide.len() * 16).next_power_of_two().max(64);
    let shift = 64 - bits.trailing_zeros() as u64;
    let place = |before: u64, after: u64| {
        ((before.wrapping_mul(MIX)) ^ (after.wrapping_mul(MIX.rotate_left(17) | 1))) >> shift
    };
    let mut far = vec![if joins.wide_firm { 0u8 } else { 0xFF }; bits / 8];
    for (before, after) in wide {
        set(&mut far, place(*before as u64, *after as u64) as usize);
    }
    let far = b.table(1, far);

    let len = var(LEN);
    let wide_of = |lead: &Expr| {
        let two = select(
            lead.clone().lt(c(0xE0)),
            c(2),
            select(lead.clone().lt(c(0xF0)), c(3), c(4)),
        );
        match grammar.byte_level {
            true => c(1),
            false => select(lead.clone().lt(c(0x80)), c(1), two),
        }
    };
    let (start, at) = (b.local(c(0)), b.local(c(0)));
    let characters = (text.span / text.len.max(1.0)).max(1.0);
    b.repeat(|b| {
        let lead = b.local(byte(at.clone()));
        let bytes = b.local(wide_of(&lead));
        let next = b.local(at.clone() + bytes.clone());
        let last = b.local(next.clone().lt(len.clone()).not());
        let after = b.local(byte(next.clone()));
        let joined = b.local(c(0));
        b.when(last.clone().not(), |b| {
            let both = lead.clone() | after.clone();
            b.either(
                both.lt(c(side as u64)),
                |b| {
                    b.set(
                        &joined,
                        bit(near, lead.clone() * c(side as u64) + after.clone()),
                    )
                },
                |b| {
                    let mask = |bytes: Expr| (c(1) << (bytes << c(3))) - c(1);
                    let before = eight(at.clone()) & mask(bytes.clone());
                    let behind = eight(next.clone()) & mask(wide_of(&after));
                    let mixed = (before * c(MIX)) ^ (behind * c(MIX.rotate_left(17) | 1));
                    b.set(&joined, bit(far, mixed >> c(shift)));
                },
            );
        });
        let joins = 1.0 - 1.0 / text.len.max(1.01);
        b.when(joined.not().likely(1.0 - joins), |b| {
            let end = select(last.clone(), len.clone(), next.clone());
            b.within(start.clone(), end, |b| b.copy(&body, &mut |_, _| false));
            b.set(&start, next.clone());
        });
        b.leave_if(last.likely(1.0 / (characters * text.len.max(1.0))));
        b.set(&at, next);
    });
    b.finish()
}

fn returns(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Return => true,
        Stmt::If(_, then, otherwise) => returns(then) || returns(otherwise),
        Stmt::Loop(body) | Stmt::Scope(_, body) | Stmt::Within(_, _, body) => returns(body),
        _ => false,
    })
}

pub fn cut(
    program: Program,
    (grammar, derived): (&Grammar, &Derived),
    machine: &Machine,
    text: &Text,
) -> Program {
    if grammar.ignore_merges || returns(&program.body) {
        return program;
    }
    let Some(joins) = prove::joins(grammar, derived) else {
        return program;
    };
    let candidate = cut_program(&program, grammar, &joins, text);
    let (plain, cut) = (
        cost::estimate(&program, machine, text).cycles,
        cost::estimate(&candidate, machine, text).cycles,
    );
    if cut < plain { candidate } else { program }
}
