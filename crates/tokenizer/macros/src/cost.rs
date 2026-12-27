// SPDX-License-Identifier: Apache-2.0
//! The cost model: how long a program is expected to take for a word, read off the program
//! itself. Nothing is run. Each operation is started when the machine has room for it and
//! done when its inputs are and it has taken its time; a branch costs what the machine
//! loses when it goes the way it was not taken to, as often as it does; a loop costs its
//! body for as many times as it is expected to go round, and no less each time than its own
//! values take to come round. A transformation is taken where this says the program is
//! cheaper for it.

use std::collections::HashMap;

use crate::ir::{Expr, Given, LEN, Life, Odds, Op, Program, Stmt, Var};
use crate::machine::Machine;
use crate::text::{Kind, Text, Units};

/// How many times a loop goes round when nothing says.
const ROUNDS: f64 = 4.0;

/// What a program is expected to cost for one word.
pub struct Estimate {
    pub cycles: f64,
}

pub fn estimate(program: &Program, machine: &Machine, text: &Text) -> Estimate {
    let mut expect = vec![None; program.vars];
    expect[LEN] = Some(text.words.len);
    let mut walk = Walk {
        program,
        machine,
        text,
        units: &text.words,
        kind: text.words.all(),
        rounds: Vec::new(),
        exits: HashMap::new(),
    };
    let mut state = State {
        now: 0.0,
        live: 1.0,
        vars: vec![0.0; program.vars],
        arrays: vec![0.0; program.arrays.len()],
        expect,
        chance: vec![None; program.vars],
        near: Vec::new(),
    };
    walk.block(&program.body, &mut state);
    // What is kept is the system's to give, a page at a time as each is first written.
    let pages = |array: &crate::ir::Array| match array.life {
        Life::Scratch => 0.0,
        Life::Kept(len) => {
            // As many pages as it is, or as its bytes reach in so many places apart.
            let all = ((len * array.width) as f64 / machine.page as f64).ceil();
            let reached = (array.used.min(len * array.width) as f64 / machine.page as f64).ceil();
            reached
                .max(all * (1.0 - (-(array.apart as f64) / all).exp()))
                .min(all)
        }
    };
    let faults: f64 = program.arrays.iter().map(pages).sum::<f64>() * machine.fault;
    Estimate {
        cycles: state.now + faults / text.words.count,
    }
}

#[derive(Clone)]
struct State {
    /// When the next operation is started.
    now: f64,
    /// How likely it is that the program is here at all.
    live: f64,
    /// When each local is known.
    vars: Vec<f64>,
    /// When the last write to each array is done.
    arrays: Vec<f64>,
    /// What each local is expected to be, where that is known.
    expect: Vec<Option<f64>>,
    /// How likely each local is not to be zero, where that is known.
    chance: Vec<Option<f64>>,
    /// The lines read a moment ago: of which table or array, from which local, how far on.
    near: Vec<(bool, usize, Option<Var>, u64)>,
}

impl State {
    /// `this` as often as `odds`, and else `other`.
    fn blend(
        this: State,
        other: State,
        odds: f64,
        near: Vec<(bool, usize, Option<Var>, u64)>,
    ) -> State {
        let mix = |a: f64, b: f64| odds * a + (1.0 - odds) * b;
        let both = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| mix(*a, *b)).collect();
        State {
            now: this.now,
            live: this.live,
            vars: both(&this.vars, &other.vars),
            arrays: both(&this.arrays, &other.arrays),
            expect: (this.expect.iter().zip(&other.expect))
                .map(|(a, b)| Some(mix((*a)?, (*b)?)))
                .collect(),
            chance: (this.chance.iter().zip(&other.chance))
                .map(|(a, b)| a.filter(|_| a == b))
                .collect(),
            near,
        }
    }
}

struct Walk<'a> {
    program: &'a Program,
    machine: &'a Machine,
    text: &'a Text,
    /// What the program is run on, where the walk is.
    units: &'a Units,
    kind: Kind,
    /// How many times each loop that is open goes round.
    rounds: Vec<f64>,
    /// How likely each named block is left from inside.
    exits: HashMap<usize, f64>,
}

/// A local and what is added to it, if `index` is that.
fn based(index: &Expr) -> Option<(Option<Var>, u64)> {
    match index {
        Expr::Const(offset) => Some((None, *offset)),
        Expr::Var(var) => Some((Some(*var), 0)),
        Expr::Bin(Op::Add, base, offset) => match (&**base, &**offset) {
            (Expr::Var(var), Expr::Const(offset)) => Some((Some(*var), *offset)),
            _ => None,
        },
        _ => None,
    }
}

fn leaves(block: &[Stmt]) -> Option<&Stmt> {
    block
        .last()
        .filter(|last| matches!(last, Stmt::Break | Stmt::Return | Stmt::Exit(_)))
}

impl Walk<'_> {
    fn spend(&self, state: &mut State, operations: f64) {
        state.now += state.live * operations / self.machine.width;
    }

    /// A read of entry `index` of a table or an array, `bytes` long in all, of entries
    /// `width` wide: how long it takes.
    fn read(
        &self,
        state: &mut State,
        place: (bool, usize),
        index: &Expr,
        (bytes, width): (usize, usize),
    ) -> f64 {
        let far = self.machine.read(bytes);
        let Some((base, offset)) = based(index) else {
            return far;
        };
        let line = offset * width as u64 / self.machine.line as u64;
        let key = (place.0, place.1, base, line);
        if state.near.contains(&key) {
            return self.machine.near();
        }
        state.near.push(key);
        far
    }

    fn array(&self, array: usize) -> (usize, usize) {
        let found = &self.program.arrays[array];
        match found.life {
            Life::Scratch => (0, found.width),
            Life::Kept(len) => ((len * found.width).min(found.used), found.width),
        }
    }

    /// When `expr` is known.
    fn expr(&mut self, expr: &Expr, state: &mut State) -> f64 {
        let near = self.machine.near();
        match expr {
            Expr::Const(_) => 0.0,
            Expr::Var(var) => state.vars[*var],
            Expr::Likely(value, _) => self.expr(value, state),
            Expr::Bin(op, left, right) => {
                let ready = self.expr(left, state).max(self.expr(right, state));
                self.spend(state, 1.0);
                ready.max(state.now) + if *op == Op::Mul { 3.0 } else { 1.0 }
            }
            Expr::Select(condition, then, otherwise) => {
                let ready = (self.expr(condition, state))
                    .max(self.expr(then, state))
                    .max(self.expr(otherwise, state));
                self.spend(state, 1.0);
                ready.max(state.now) + 1.0
            }
            Expr::Byte(index) | Expr::Eight(index) => {
                let ready = self.expr(index, state);
                self.spend(state, 1.0);
                ready.max(state.now) + near
            }
            Expr::Load(table, index) => {
                let ready = self.expr(index, state);
                let found = &self.program.tables[*table];
                let cycles = self.read(
                    state,
                    (false, *table),
                    index,
                    (found.bytes.len(), found.width),
                );
                self.spend(
                    state,
                    1.0 + (cycles - near) * self.machine.width / self.machine.overlap,
                );
                ready.max(state.now) + cycles
            }
            Expr::Read(array, index) => {
                let ready = self.expr(index, state).max(state.arrays[*array]);
                let cycles = self.read(state, (true, *array), index, self.array(*array));
                self.spend(
                    state,
                    1.0 + (cycles - near) * self.machine.width / self.machine.overlap,
                );
                ready.max(state.now) + cycles
            }
        }
    }

    fn expected(expr: &Expr, state: &State) -> Option<f64> {
        match expr {
            Expr::Const(value) => Some(*value as f64),
            Expr::Var(var) => state.expect[*var],
            Expr::Likely(value, _) => Self::expected(value, state),
            Expr::Bin(Op::Add, left, right) => {
                Some(Self::expected(left, state)? + Self::expected(right, state)?)
            }
            Expr::Bin(Op::Sub, left, right) => {
                Some((Self::expected(left, state)? - Self::expected(right, state)?).max(0.0))
            }
            _ => None,
        }
    }

    fn block(&mut self, block: &[Stmt], state: &mut State) {
        for stmt in block {
            self.stmt(stmt, state);
        }
    }

    fn stmt(&mut self, stmt: &Stmt, state: &mut State) {
        match stmt {
            Stmt::Set(var, value) => {
                state.vars[*var] = self.expr(value, state);
                state.expect[*var] = Self::expected(value, state);
                state.chance[*var] = self.chance(value, state);
                state.near.retain(|(_, _, base, _)| *base != Some(*var));
            }
            Stmt::Store(array, index, value) => {
                let ready = self.expr(index, state).max(self.expr(value, state));
                let (bytes, width) = self.array(*array);
                let cycles = self.read(state, (true, *array), index, (bytes, width));
                self.spend(
                    state,
                    1.0 + (cycles - self.machine.near()) * self.machine.width
                        / self.machine.overlap,
                );
                state.arrays[*array] = state.arrays[*array].max(ready.max(state.now) + 1.0);
            }
            Stmt::Grow(_, len) => {
                self.expr(len, state);
                self.spend(state, 2.0);
            }
            Stmt::If(condition, then, otherwise) => {
                let known = self.expr(condition, state);
                let odds = match self.chance(condition, state) {
                    Some(odds) => odds,
                    None => match (leaves(then), leaves(otherwise), self.rounds.last()) {
                        (Some(Stmt::Break), _, Some(rounds)) => 1.0 / rounds,
                        (_, Some(Stmt::Break), Some(rounds)) => 1.0 - 1.0 / rounds,
                        _ => 0.5,
                    },
                };
                self.spend(state, 1.0);
                let wrong = odds.min(1.0 - odds);
                let lost = self.machine.mispredict + (known - state.now).max(0.0);
                state.now += state.live * wrong * lost;
                let (near, now) = (state.near.clone(), state.now);
                let (mut this, mut other) = (state.clone(), state.clone());
                this.live *= odds;
                other.live *= 1.0 - odds;
                self.block(then, &mut this);
                self.block(otherwise, &mut other);
                let (spent, live) = (this.now + other.now - 2.0 * now, this.live + other.live);
                *state = State::blend(this, other, odds, near);
                (state.now, state.live) = (now + spent, live);
            }
            Stmt::Loop(body) => self.repeat(body, state),
            Stmt::Break | Stmt::Return => state.live = 0.0,
            Stmt::Scope(name, body) => {
                self.block(body, state);
                state.live += self.exits.remove(name).unwrap_or(0.0);
            }
            Stmt::Within(from, to, body) => {
                self.expr(from, state);
                self.expr(to, state);
                self.spend(state, 2.0);
                let outer = state.expect[LEN];
                let (from, to) = (Self::expected(from, state), Self::expected(to, state));
                let _ = (from, to);
                let units = std::mem::replace(&mut self.units, self.text.pieces());
                let kind = std::mem::replace(&mut self.kind, self.units.all());
                state.expect[LEN] = Some(self.kind.len);
                self.block(body, state);
                (self.units, self.kind) = (units, kind);
                state.expect[LEN] = outer;
            }
            Stmt::Given(Given::Fresh(bits), body) => {
                let outer = state.expect[LEN];
                let kind = std::mem::replace(&mut self.kind, self.units.fresh(*bits));
                state.expect[LEN] = Some(self.kind.len);
                self.block(body, state);
                self.kind = kind;
                state.expect[LEN] = outer;
            }
            Stmt::Exit(name) => {
                *self.exits.entry(*name).or_default() += state.live;
                state.live = 0.0;
            }
            Stmt::Emit(id) => {
                self.expr(id, state);
                self.spend(state, 1.0);
            }
        }
    }

    /// How likely `expr` is not to be zero, where the program says: of two things that
    /// must both hold, one is taken to hold no less often for the other holding.
    fn chance(&self, expr: &Expr, state: &State) -> Option<f64> {
        match expr {
            Expr::Likely(_, odds) => Some(self.odds(*odds)),
            Expr::Var(var) => state.chance[*var],
            Expr::Const(value) => Some((*value != 0) as u8 as f64),
            Expr::Bin(Op::Eq, value, zero) if matches!(**zero, Expr::Const(0)) => {
                Some(1.0 - self.chance(value, state)?)
            }
            Expr::Bin(Op::And, left, right) => {
                match (self.chance(left, state), self.chance(right, state)) {
                    (Some(left), Some(right)) => Some(left * right),
                    (one, other) => one.or(other),
                }
            }
            _ => None,
        }
    }

    fn odds(&self, odds: Odds) -> f64 {
        let Kind { len, tokens, one } = self.kind;
        match odds {
            Odds::Is(odds) => odds,
            Odds::Token { one: this, more } => one * this + (1.0 - one) * more,
            Odds::Merged => 1.0 / ((len - tokens).max(0.0) + 1.0),
            Odds::Shifted => 1.0 / ((len + tokens) / 4.0 + 1.0),
            Odds::Tokens => 1.0 / (tokens + 1.0),
            Odds::Bytes => 1.0 / (len / tokens.max(1.0) + 1.0),
            // As many of each length as fall off evenly from how long one is.
            Odds::Within(bytes) => 1.0 - (-(bytes as f64) / len.max(0.01)).exp(),
            Odds::Near(side) => self.text.pairs.near(side),
            Odds::Apart { side, merge, none } => {
                let merges = self.text.pairs.apart(side);
                merges * merge + (1.0 - merges) * none
            }
        }
    }

    /// How likely `block` is left for outside the loop it is the body of, where the
    /// program says. `inside` are the named blocks open in that body: leaving for the end
    /// of one is not leaving the loop.
    fn left(&self, block: &[Stmt], state: &State, inside: &mut Vec<usize>) -> Option<f64> {
        let mut stays = 1.0;
        for stmt in block {
            let leaves = match stmt {
                Stmt::Exit(name) if inside.contains(name) => 0.0,
                Stmt::Break | Stmt::Return | Stmt::Exit(_) => 1.0,
                Stmt::If(condition, then, otherwise) => {
                    let then = self.left(then, state, inside)?;
                    let otherwise = self.left(otherwise, state, inside)?;
                    if then == 0.0 && otherwise == 0.0 {
                        continue;
                    }
                    let odds = self.chance(condition, state)?;
                    odds * then + (1.0 - odds) * otherwise
                }
                Stmt::Scope(name, body) => {
                    inside.push(*name);
                    let left = self.left(body, state, inside);
                    inside.pop();
                    left?
                }
                Stmt::Within(_, _, body) | Stmt::Given(_, body) => {
                    self.left(body, state, inside)?
                }
                _ => 0.0,
            };
            stays *= 1.0 - leaves;
        }
        Some(1.0 - stays)
    }

    /// How many times `body` is started: once more than it goes round in full.
    fn rounds(&self, body: &[Stmt], state: &State) -> f64 {
        if let Some(left) = self.left(body, state, &mut Vec::new()) {
            return 1.0 / left.max(1e-9);
        }
        // Until a local that goes up by one reaches a bound.
        if let Some(Stmt::If(Expr::Bin(Op::Eq, test, zero), then, _)) = body.first()
            && let (Expr::Bin(Op::Lt, at, bound), Expr::Const(0)) = (&**test, &**zero)
            && let (Some(Stmt::Break), Some(at), Some(bound)) = (
                leaves(then),
                Self::expected(at, state),
                Self::expected(bound, state),
            )
        {
            return (bound - at).max(0.0) + 1.0;
        }
        ROUNDS + 1.0
    }

    fn repeat(&mut self, body: &[Stmt], state: &mut State) {
        let rounds = self.rounds(body, state);
        let (live, near) = (state.live, state.near.clone());
        self.rounds.push(rounds);
        // Once for what it does, and once more for what one more round takes.
        let mut first = state.clone();
        self.block(body, &mut first);
        first.live = live;
        let mut second = first.clone();
        self.block(body, &mut second);
        self.rounds.pop();

        // A round is no shorter than what the loop's own values take to come round.
        let round = |before: &[f64], after: &[f64]| {
            (before.iter().zip(after))
                .map(|(before, after)| after - before)
                .fold(0.0, f64::max)
        };
        let around = round(&first.vars, &second.vars).max(round(&first.arrays, &second.arrays));
        let each = (second.now - first.now).max(live * around);
        let more = (rounds - 1.0).max(0.0);
        let stretch = |before: &[f64], after: &[f64]| -> Vec<f64> {
            (before.iter().zip(after))
                .map(|(before, after)| after + (more - 1.0).max(0.0) * (after - before))
                .collect()
        };
        state.now = first.now + more * each;
        state.vars = stretch(&first.vars, &second.vars);
        state.arrays = stretch(&first.arrays, &second.arrays);
        // What a round adds to a local, it adds each round.
        let grown = |at: usize| {
            let (before, after) = (state.expect[at]?, first.expect[at]?);
            Some((before + rounds * (after - before)).max(0.0))
        };
        state.expect = (0..state.expect.len()).map(grown).collect();
        state.live = live;
        state.near = near;
    }
}
