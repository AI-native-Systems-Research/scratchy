// SPDX-License-Identifier: Apache-2.0
//! Memoization: a program that is a function of its word alone need not be run on a word
//! it has been run on.
//!
//! The analysis is [`pure`]: the program reads nothing it kept from an earlier word, so
//! the tokens it gives are the same every time for the same bytes. The rewrite keeps, for
//! each of a number of places, a word and its tokens: the word is looked for at the place
//! its bytes say, its tokens are given out if it is there, and if not the program runs as
//! it was and what it gives out is kept. How many places, how long a word and how many
//! tokens a place holds are each a different program, and the one [`crate::cost`] finds
//! cheapest is taken, the program as it was among them.

use crate::cost;
use crate::ir::{Build, Expr, Given, LEN, Life, Program, Stmt, c, eight, read, select, var};
use crate::machine::Machine;
use crate::text::{Text, Units};

/// Whether what `region` gives out depends on its word alone.
fn pure(program: &Program, region: &[Stmt]) -> bool {
    let kept = |array: &usize| program.arrays[*array].life != Life::Scratch;
    fn reads(expr: &Expr, kept: &dyn Fn(&usize) -> bool) -> bool {
        match expr {
            Expr::Const(_) | Expr::Var(_) => false,
            Expr::Read(array, index) => kept(array) || reads(index, kept),
            Expr::Bin(_, left, right) => reads(left, kept) || reads(right, kept),
            Expr::Select(condition, then, otherwise) => {
                reads(condition, kept) || reads(then, kept) || reads(otherwise, kept)
            }
            Expr::Byte(index) | Expr::Eight(index) | Expr::Load(_, index) => reads(index, kept),
            Expr::Likely(value, _) => reads(value, kept),
        }
    }
    fn block(stmts: &[Stmt], kept: &dyn Fn(&usize) -> bool) -> bool {
        stmts.iter().any(|stmt| match stmt {
            Stmt::Set(_, value) | Stmt::Emit(value) => reads(value, kept),
            Stmt::Store(array, index, value) => {
                kept(array) || reads(index, kept) || reads(value, kept)
            }
            Stmt::Grow(_, len) => reads(len, kept),
            Stmt::If(condition, then, otherwise) => {
                reads(condition, kept) || block(then, kept) || block(otherwise, kept)
            }
            Stmt::Loop(body) | Stmt::Scope(_, body) | Stmt::Given(_, body) => block(body, kept),
            Stmt::Within(from, to, body) => {
                reads(from, kept) || reads(to, kept) || block(body, kept)
            }
            Stmt::Break | Stmt::Exit(_) | Stmt::Return => false,
        })
    }
    !block(region, &kept)
}

/// What is run on a word, or on each stretch of one: the innermost such block.
fn region(block: &[Stmt]) -> Option<&[Stmt]> {
    block.iter().find_map(|stmt| match stmt {
        Stmt::Within(_, _, body) => Some(region(body).unwrap_or(body)),
        Stmt::If(_, then, otherwise) => region(then).or_else(|| region(otherwise)),
        Stmt::Loop(body) | Stmt::Scope(_, body) | Stmt::Given(_, body) => region(body),
        _ => None,
    })
}

/// What a place holds: `1 << bits` places, each `keys` eights of a word's bytes and room
/// for `tokens` tokens.
#[derive(Clone, Copy)]
struct Shape {
    bits: u32,
    keys: u64,
    tokens: u64,
}

impl Shape {
    /// How many entries a place is: one that says how long the word is and how many tokens
    /// it has, the word, and its tokens two to an entry.
    fn entries(self) -> u64 {
        1 + self.keys + self.tokens / 2
    }
}

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

fn memoized(program: &Program, shape: Shape, text: &Text) -> Program {
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let places = (shape.entries() as usize) << shape.bits;
    let memo = b.array(
        "the words worked out, each with its tokens",
        8,
        Life::Kept(places),
    );
    // What the region is run on: the words, or the stretches a word was cut into.
    let units = match region(&body) {
        Some(_) => text.pieces(),
        None => &text.words,
    };
    let written = units.written(shape.bits);
    b.program.arrays[memo].used = (written * (shape.entries() * 8) as f64) as usize;
    b.program.arrays[memo].apart = written as usize;
    if region(&body).is_none() {
        b.scope(|b, done| write(b, &body, (memo, done), shape, units));
        return b.finish();
    }
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Within(from, to, inner) if region(inner).is_none() => {
            b.within(from.clone(), to.clone(), |b| {
                b.scope(|b, done| write(b, inner, (memo, done), shape, units));
            });
            true
        }
        _ => false,
    });
    b.finish()
}

/// `body`, memoized in `memo`: leaves the block `done` when the word's tokens are given.
fn write(b: &mut Build, body: &[Stmt], (memo, done): (usize, usize), shape: Shape, units: &Units) {
    let Shape { bits, keys, tokens } = shape;
    let len = var(LEN);
    let fits = units.fits(keys as usize * 8);
    let held = units.covered(keys as usize * 8, tokens as usize) / fits.max(1e-9);
    let known = units.found(bits) * held;
    let more = 1.0 - 1.0 / units.tokens.max(1.01);

    let fits = b.local(len.clone().lt(c(keys * 8 + 1)).likely(fits));
    let place = b.local(c(0));
    let chunks: Vec<Expr> = (0..keys).map(|_| b.local(c(0))).collect();
    b.when(fits.clone(), |b| {
        let mut hash = c(0);
        for (at, chunk) in chunks.iter().enumerate() {
            b.set(chunk, eight(c(at as u64 * 8)));
            hash = hash ^ (chunk.clone() * c(MIX.rotate_left(at as u32 * 8) | 1));
        }
        b.set(&place, (hash >> c(64 - bits as u64)) * c(shape.entries()));
        let head = b.local(read(memo, place.clone()));
        let mut same = (head.clone() & c(0xff)).is(len.clone() + c(1));
        for (at, chunk) in chunks.iter().enumerate() {
            let kept = read(memo, place.clone() + c(1 + at as u64));
            same = same.and(kept.is(chunk.clone()));
        }
        b.when(same.likely(known), |b| {
            let count = b.local(head.clone() >> c(8));
            // One token after another, for as many as there are.
            fn give(
                b: &mut Build,
                at: u64,
                (memo, place, count): (usize, &Expr, &Expr),
                shape: Shape,
                more: f64,
            ) {
                if at == shape.tokens {
                    return;
                }
                let odds = if at == 0 { 1.0 - 1e-6 } else { more };
                b.when(c(at).lt(count.clone()).likely(odds), |b| {
                    let pair = read(memo, place.clone() + c(1 + shape.keys + at / 2));
                    b.push(Stmt::Emit((pair >> c(32 * (at % 2))) & c(0xffff_ffff)));
                    give(b, at + 1, (memo, place, count), shape, more);
                });
            }
            give(b, 0, (memo, &place, &count), shape, more);
            b.push(Stmt::Exit(done));
        });
        // The place is no word's until this one's tokens are all in it.
        b.store(memo, place.clone(), c(0));
        for (at, chunk) in chunks.iter().enumerate() {
            b.store(memo, place.clone() + c(1 + at as u64), chunk.clone());
        }
    });
    let count = b.local(c(0));
    b.scope(|b, scope| {
        b.given(Given::Fresh(bits), |b| {
            b.copy(body, &mut |b, stmt| match stmt {
                Stmt::Emit(id) => {
                    let id = b.local(id.clone());
                    b.push(Stmt::Emit(id.clone()));
                    b.when(fits.clone().and(count.clone().lt(c(tokens))), |b| {
                        let at = b.local(place.clone() + c(1 + keys) + (count.clone() >> c(1)));
                        let first = (count.clone() & c(1)).not();
                        let both = read(memo, at.clone()) | (id.clone() << c(32));
                        b.store(memo, at, select(first, id, both));
                    });
                    b.set(&count, count.clone() + c(1));
                    true
                }
                Stmt::Return => {
                    b.push(Stmt::Exit(scope));
                    true
                }
                _ => false,
            })
        });
    });
    b.when(fits.and(count.clone().lt(c(tokens + 1))), |b| {
        b.store(memo, place, (len + c(1)) | (count << c(8)));
    });
}

/// `program` memoized as is cheapest, or as it was if that is: what it costs, and it.
pub fn memoize(program: Program, machine: &Machine, text: &Text) -> (f64, Program) {
    let plain = cost::estimate(&program, machine, text).cycles;
    if !pure(&program, region(&program.body).unwrap_or(&program.body)) {
        return (plain, program);
    }
    let mut best = (plain, None);
    for bits in 6..=24 {
        for entries in [2u64, 4, 8, 16] {
            for keys in 1..entries - 1 {
                let tokens = (entries - 1 - keys) * 2;
                let shape = Shape { bits, keys, tokens };
                let candidate = memoized(&program, shape, text);
                let cycles = cost::estimate(&candidate, machine, text).cycles;
                if cycles < best.0 {
                    best = (cycles, Some(candidate));
                }
            }
        }
    }
    (best.0, best.1.unwrap_or(program))
}
