// SPDX-License-Identifier: Apache-2.0
//! The cost model: how long a program is expected to take for a word, read off the program
//! itself. Nothing is run. Each operation is started when the machine has room for it and
//! done when its inputs are and it has taken its time; a branch costs what the machine
//! loses when it goes the way it was not taken to, as often as it does; a loop costs its
//! body for as many times as it is expected to go round, and no less each time than its own
//! values take to come round. A transformation is taken where this says the program is
//! cheaper for it.
//!
//! What a program costs depends on what it is run on, and not evenly: a loop inside a loop
//! costs a long word far more than as many bytes of short ones. So the program is costed
//! for the words of each length apart, [`Units::parted`], as many of each as the text has,
//! and a block that is reached only by some of them, a [`Given`], for those.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use crate::ir::{Expr, Given, Kept, Keys, LEN, Life, Odds, Op, Program, Sought, Stmt, Var};
use crate::machine::Machine;
use crate::text::{Cuts, Kind, Part, Text, Units};

/// The operations a byte of the word is read in: whether the word has it, and whether the
/// text does, are asked first.
const BYTE: f64 = 4.0;
/// The operations the first eight bytes of the word are read in: whether the text has them,
/// how many are the word's, and the rest cut off; and how long after the read they are cut.
/// Of any others where they start is taken off first, and where that is not known when the
/// program is written, whether it is in the text is asked as well.
const EIGHT: f64 = 8.0;
const LATER: f64 = 2.0;
const ANYWHERE: f64 = 4.0;
/// And for the eight that come after eight it has read, which are read with them.
const NEXT: f64 = 4.0;
const CUT: f64 = 1.0;
/// The operations it takes to come to an entry of an array that grows: where it is and how
/// long are read, and the index is asked of; and to one of lanes, whose index is cut.
const GROWN: f64 = 4.0;
const LANE: f64 = 1.0;

/// How many times likelier the rounds of a loop are to be followed by another, on the
/// whole, than one of them is where the loop is taken to be half done, at most.
const FAR: f64 = 2.0;

/// How many times a loop goes round when nothing says.
const ROUNDS: f64 = 4.0;

/// What a program is expected to cost for one word.
pub struct Estimate {
    pub cycles: f64,
}

/// What `program` costs for a word of `text`: of a tokenizer that has run a while, and of
/// one that has only just started, as much the one as the other.
pub fn estimate(program: &Program, machine: &Machine, text: &Text) -> Estimate {
    let cycles = run(program, machine, text);
    let cycles = match &text.start {
        Some(start) => (cycles + run(program, machine, start)) / 2.0,
        None => cycles,
    };
    Estimate { cycles }
}

fn run(program: &Program, machine: &Machine, text: &Text) -> f64 {
    // Once for how often each table is read and how many places a text writes of what is
    // kept, and once more for what the reads then take.
    let (_, read, written) = walk(program, machine, text, None);
    // How many of its bytes a text is expected to reach of each array, and in how many
    // places apart.
    let reach = |(array, written): (&crate::ir::Array, &f64)| match (array.life, array.places) {
        (Life::Scratch | Life::Lanes(_), _) => (0, 0.0),
        (Life::Kept(len), None) => (len * array.width, 1.0),
        (Life::Kept(len), Some(places)) => {
            let bytes = written * (places.entries * array.width) as f64;
            ((bytes as usize).min(len * array.width), *written)
        }
    };
    let reach: Vec<(usize, f64)> = program.arrays.iter().zip(&written).map(reach).collect();
    let held = held(program, machine, &read, &reach, text);
    let (cycles, _, _) = walk(program, machine, text, Some(&held));
    // What is kept is the system's to give, a page at a time as each is first written.
    let pages = |(array, (used, apart)): (&crate::ir::Array, &(usize, f64))| match array.life {
        Life::Scratch | Life::Lanes(_) => 0.0,
        Life::Kept(len) => {
            // As many pages as it is, or as its bytes reach in so many places apart.
            let all = ((len * array.width) as f64 / machine.page as f64).ceil();
            let reached = (*used as f64 / machine.page as f64).ceil();
            reached.max(all * (1.0 - (-apart / all).exp())).min(all)
        }
    };
    let faults = program.arrays.iter().zip(&reach).map(pages).sum::<f64>() * machine.fault;
    cycles + faults / text.words.count
}

/// Where the lines are that the reads of each table and array are of, the tables first and
/// then the arrays.
struct Held {
    /// For each cache: how many of the reads are of a line it still holds.
    levels: Vec<Vec<f64>>,
    /// How many of the reads are the first of their line in a text: no cache holds it.
    first: Vec<f64>,
    /// How long a read takes that no cache holds the line of.
    uncached: f64,
    /// For each cache: how many reads of each table there are while a line stays in it,
    /// where it is not all of what is read that the cache holds.
    reads: Vec<Vec<Option<f64>>>,
    /// How many of the reads of each table are made for every word, and not for a word
    /// that is new alone.
    again: Vec<f64>,
}

/// How many of the reads of each table are of a line a cache still holds, for each cache,
/// given how often a word reads each: `read`, the tables first and then the arrays, and
/// then for each of them again how often it is read for a word that is new.
///
/// A cache holds the lines read lately: what was read in as many words as fill it, of
/// every table together. What a table is read at is a byte, a pair, a token or a word of
/// the text, and those are as frequent as Zipf's law has them: the line read `i`th most
/// often is read `1 / i` as often as the first. So of a table's reads, most are of the few
/// lines that are read most, and those a cache holds though the table is far larger.
fn held(
    program: &Program,
    machine: &Machine,
    read: &[f64],
    reach: &[(usize, f64)],
    text: &Text,
) -> Held {
    let lines = |bytes: usize| (bytes as f64 / machine.line as f64).max(1.0);
    let (read, new) = read.split_at(program.tables.len() + program.arrays.len());
    // What is read at a word is read again when the word comes again, where it is read
    // for every word; a word that is new has not come before.
    let again: Vec<f64> = (program.tables.iter())
        .zip(read.iter().zip(new))
        .map(|(table, (read, new))| match table.keys {
            Keys::Units if *read > 0.0 => 1.0 - new / read,
            _ => 1.0,
        })
        .chain(program.arrays.iter().map(|_| 1.0))
        .collect();
    let sizes: Vec<f64> = (program.tables.iter())
        .map(|table| lines(table.bytes.len()))
        .chain(
            program
                .arrays
                .iter()
                .zip(reach)
                .map(|(array, (used, _))| match array.life {
                    Life::Scratch | Life::Lanes(_) => 0.0,
                    Life::Kept(_) => lines(*used),
                }),
        )
        .collect();
    let reuse: Vec<Option<&crate::text::Reuse>> = (program.tables.iter())
        .map(|table| text.reuse(table.keys))
        .chain(program.arrays.iter().map(|_| None))
        .collect();
    let lined: Vec<bool> = (program.tables.iter())
        .map(|table| table.keys == Keys::Steps)
        .chain(program.arrays.iter().map(|_| false))
        .collect();
    let harmonic = |lines: f64| lines.max(1.0).ln() + 0.577;
    // Of `reads` reads of a table of `size` lines, where nothing says how they come again:
    // the lines read more than once among them.
    let often = |size: f64, reads: f64| (reads / harmonic(size)).min(size);
    // How many different things `reads` reads of a table are of.
    let different = |which: usize, reuse: &crate::text::Reuse, reads: f64| {
        reuse.window(reads * again[which]) + reads * (1.0 - again[which])
    };
    // How many lines `reads` reads of a table are of in all.
    let touched = |which: usize, reads: f64| {
        let size = sizes[which];
        let lines = match reuse[which] {
            // What a sample counts of the reads is the lines they are of.
            Some(reuse) if lined[which] => different(which, reuse, reads),
            // As many different things as the reads are of, each on a line as likely any
            // of the table's as another.
            Some(reuse) => size * (1.0 - (-different(which, reuse, reads) / size).exp()),
            None => {
                let often = often(size, reads);
                often * (1.0 + (size / often.max(1e-9)).max(1.0).ln())
            }
        };
        lines.min(size).min(reads)
    };
    // How many of a table's reads are of a line among those `reads` reads were of.
    let held = |which: usize, reads: f64| {
        let size = sizes[which];
        match reuse[which] {
            Some(reuse) if different(which, reuse, reads) < size => {
                again[which] * reuse.again(reads * again[which])
            }
            Some(_) => 1.0,
            None => {
                let often = often(size, reads);
                let seen = harmonic(often) * often.min(1.0) + often.min(1.0);
                (seen / (harmonic(size) + 1.0)).min(1.0)
            }
        }
    };
    let within = |words: f64| -> f64 {
        (sizes.iter().zip(read).enumerate())
            .filter(|(_, (size, read))| **size > 0.0 && **read > 0.0)
            .map(|(which, (_, read))| touched(which, read * words))
            .sum()
    };
    let all: f64 = (sizes.iter().zip(read))
        .map(|(size, read)| size * (*read > 0.0) as u8 as f64)
        .sum();
    let levels = machine.levels.iter().map(|level| {
        let room = lines(level.bytes);
        if all <= room {
            return f64::INFINITY;
        }
        // As many words as fill the cache: found by halving.
        let (mut low, mut high) = (0.0, 1.0);
        while within(high) < room {
            high *= 2.0;
        }
        for _ in 0..48 {
            let middle = (low + high) / 2.0;
            match within(middle) < room {
                true => low = middle,
                false => high = middle,
            }
        }
        low
    });
    let words: Vec<f64> = levels.collect();
    let reads = (sizes.iter().zip(read).enumerate())
        .map(|(which, (size, read))| {
            let reads = |words: &f64| {
                let reads = read * words;
                let all = reuse[which].is_none_or(|reuse| different(which, reuse, reads) >= *size);
                (*size > 0.0 && words.is_finite() && !all).then_some(reads)
            };
            words.iter().map(reads).collect()
        })
        .collect();
    let levels = (sizes.iter().zip(read).enumerate())
        .map(|(which, (size, read))| {
            (words.iter())
                .map(|words| match *size > 0.0 && words.is_finite() {
                    true => held(which, read * words),
                    false => 1.0,
                })
                .collect()
        })
        .collect();
    // A text of `count` words reads each line it reads for the first time once. Of what is
    // kept of words, the lines are those the text writes.
    let kept = (program.arrays.iter().zip(reach))
        .map(|(array, (used, _))| array.places.map(|_| lines(*used)));
    let first = (sizes.iter().zip(read).enumerate())
        .zip(program.tables.iter().map(|_| None).chain(kept))
        .map(|((which, (size, read)), kept)| {
            let reads = read * text.words.count;
            match *size > 0.0 && reads > 0.0 {
                true => (kept.unwrap_or_else(|| touched(which, reads)) / reads).min(1.0),
                false => 0.0,
            }
        })
        .collect();
    // All the program reads of: its tables, and of what it keeps as much as a text reaches.
    let all = program
        .tables
        .iter()
        .map(|table| table.bytes.len())
        .sum::<usize>()
        + reach.iter().map(|(used, _)| *used).sum::<usize>();
    Held {
        levels,
        first,
        uncached: machine.uncached(all),
        reads,
        again,
    }
}

/// What the program costs for a word, how often a word reads each table and array, and
/// how many places a text writes of each array that keeps words.
fn walk(
    program: &Program,
    machine: &Machine,
    text: &Text,
    held: Option<&Held>,
) -> (f64, Vec<f64>, Vec<f64>) {
    let mut walk = Walk {
        program,
        machine,
        text,
        units: text.words.clone(),
        part: Part::default(),
        kind: text.words.all().kind(),
        given: Vec::new(),
        rounds: Vec::new(),
        exits: HashMap::new(),
        held,
        read: RefCell::new(vec![0.0; 2 * (program.tables.len() + program.arrays.len())]),
        written: RefCell::new(vec![0.0; program.arrays.len()]),
        new: false,
        walked: HashMap::new(),
    };
    let mut state = State {
        now: 0.0,
        live: 1.0,
        cost: 0.0,
        vars: vec![0.0; program.vars],
        arrays: vec![0.0; program.arrays.len()],
        bases: Vec::new(),
        writes: Vec::new(),
        expect: vec![None; program.vars],
        chance: vec![None; program.vars],
        near: Vec::new(),
        eights: Vec::new(),
    };
    // A program that has a function for what it does last is itself written where it is run.
    if !apart(&program.body) {
        walk.spend(&mut state, machine.call);
    }
    walk.among(text.words.clone(), &program.body, &mut state);
    (
        state.cost,
        walk.read.into_inner(),
        walk.written.into_inner(),
    )
}

/// Whether the last thing `block` does is a function of its own.
fn apart(block: &[Stmt]) -> bool {
    match block.last() {
        Some(Stmt::Apart(..)) => true,
        Some(Stmt::Scope(_, body) | Stmt::Given(_, body)) => apart(body),
        _ => false,
    }
}

/// What an index into an array is counted from: nothing, a local, or what is not known.
#[derive(Clone, Copy, PartialEq)]
enum Base {
    Fixed,
    Local(Var),
    Unknown,
}

/// What `index` is counted from, and how far on it is.
fn placed(index: &Expr) -> (Base, i64) {
    match index {
        Expr::Const(offset) => (Base::Fixed, *offset as i64),
        Expr::Var(var) => (Base::Local(*var), 0),
        Expr::Bin(op @ (Op::Add | Op::Sub), base, offset) => match (&**base, &**offset) {
            (Expr::Var(var), Expr::Const(offset)) => {
                let offset = *offset as i64;
                (
                    Base::Local(*var),
                    if *op == Op::Add { offset } else { -offset },
                )
            }
            _ => (Base::Unknown, 0),
        },
        _ => (Base::Unknown, 0),
    }
}

/// How many writes are kept track of by where each was to.
const WRITES: usize = 24;

#[derive(Clone)]
struct State {
    /// When the next operation is started, where the program is here.
    now: f64,
    /// How likely it is that the program is here at all.
    live: f64,
    /// The cycles spent so far for a word: each as often as the program was where it was
    /// spent.
    cost: f64,
    /// When each local is known.
    vars: Vec<f64>,
    /// When the last write to each array is done.
    arrays: Vec<f64>,
    /// When the last write to each array from each base is done, and when the latest
    /// writes are, each to where it was: an entry is read no sooner than it was written,
    /// and two entries counted from the same base are the same one or are not.
    bases: Vec<(usize, Base, f64)>,
    writes: Vec<(usize, Base, i64, f64)>,
    /// What each local is expected to be, where that is known.
    expect: Vec<Option<f64>>,
    /// How likely each local is not to be zero, where that is known.
    chance: Vec<Option<f64>>,
    /// The lines read a moment ago: of which table or array, from which local, how far on.
    near: Vec<(bool, usize, Option<Var>, u64)>,
    /// The places in the word, known to the compiler, that eight bytes were read from, and
    /// when they were.
    eights: Vec<(u64, f64)>,
}

impl State {
    /// When what entry `index` of `array` holds is written.
    fn written(&self, array: usize, index: &Expr) -> f64 {
        let (base, offset) = placed(index);
        if base == Base::Unknown {
            return self.arrays[array];
        }
        let others = (self.bases.iter())
            .filter(|(of, from, _)| *of == array && *from != base)
            .map(|(_, _, ready)| *ready);
        let same = (self.writes.iter())
            .filter(|(of, from, at, _)| (*of, *from, *at) == (array, base, offset))
            .map(|(_, _, _, ready)| *ready);
        others.chain(same).fold(0.0, f64::max)
    }

    /// Entry `index` of `array` is written at `ready`.
    fn write(&mut self, array: usize, index: &Expr, ready: f64) {
        let (base, offset) = placed(index);
        self.arrays[array] = self.arrays[array].max(ready);
        match (self.bases.iter_mut()).find(|(of, from, _)| (*of, *from) == (array, base)) {
            Some((_, _, known)) => *known = known.max(ready),
            None => self.bases.push((array, base, ready)),
        }
        if base != Base::Unknown {
            (self.writes).retain(|(of, from, at, _)| (*of, *from, *at) != (array, base, offset));
            self.writes.push((array, base, offset, ready));
            if self.writes.len() > WRITES {
                self.writes.remove(0);
            }
        }
    }

    /// The local `var` is set to `value`: what was counted from it is counted from what
    /// it now is, where that is so much more or less, and else from what is not known.
    fn moved(&mut self, var: Var, value: &Expr) {
        if let (Base::Local(from), by) = placed(value)
            && from == var
        {
            for (_, base, offset, _) in &mut self.writes {
                if *base == Base::Local(var) {
                    *offset -= by;
                }
            }
            return;
        }
        self.writes
            .retain(|(_, base, _, _)| *base != Base::Local(var));
        let lost: Vec<(usize, f64)> = (self.bases.iter())
            .filter(|(_, base, _)| *base == Base::Local(var))
            .map(|(array, _, ready)| (*array, *ready))
            .collect();
        self.bases.retain(|(_, base, _)| *base != Base::Local(var));
        for (array, ready) in lost {
            match (self.bases.iter_mut())
                .find(|(of, from, _)| (*of, *from) == (array, Base::Unknown))
            {
                Some((_, _, known)) => *known = known.max(ready),
                None => self.bases.push((array, Base::Unknown, ready)),
            }
        }
    }

    /// As often as `wrong`, what comes after a branch is started no sooner than `again`,
    /// when the machine has found that it went the other way: whatever is worked out from
    /// what was at hand before that waits as well.
    fn held_up(&mut self, wrong: f64, again: f64) {
        let later = |ready: &mut f64| *ready += wrong * (again - *ready).max(0.0);
        self.vars.iter_mut().for_each(later);
        self.arrays.iter_mut().for_each(later);
        self.bases.iter_mut().for_each(|(.., ready)| later(ready));
        self.writes.iter_mut().for_each(|(.., ready)| later(ready));
    }

    /// `this` as often as `odds`, and else `other`.
    fn blend(
        this: State,
        other: State,
        odds: f64,
        near: Vec<(bool, usize, Option<Var>, u64)>,
    ) -> State {
        let mix = |a: f64, b: f64| odds * a + (1.0 - odds) * b;
        // What was at hand long before is of use no sooner than the program is there; what
        // only one of the two did is, the other way, done when the program comes.
        let (here, there) = (this.now, other.now);
        let when = |a: f64, b: f64| mix(a.max(here), b.max(there));
        let both = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| when(*a, *b)).collect();
        State {
            now: mix(here, there),
            live: this.live + other.live,
            cost: this.cost,
            vars: both(&this.vars, &other.vars),
            arrays: both(&this.arrays, &other.arrays),
            bases: {
                let of = |bases: &[(usize, Base, f64)], array: usize, base: Base| {
                    let found = bases.iter().find(|(a, b, _)| (*a, *b) == (array, base));
                    found.map_or(0.0, |(.., ready)| *ready)
                };
                let only = (other.bases.iter()).filter(|(array, base, _)| {
                    !(this.bases.iter()).any(|(a, b, _)| (a, b) == (array, base))
                });
                (this.bases.iter().chain(only))
                    .map(|(array, base, _)| {
                        let of = |bases| of(bases, *array, *base);
                        (*array, *base, when(of(&this.bases), of(&other.bases)))
                    })
                    .collect()
            },
            writes: {
                type Write = (usize, Base, i64, f64);
                let is = |a: &Write, b: &Write| (a.0, a.1, a.2) == (b.0, b.1, b.2);
                let of = |writes: &[Write], write: &Write| {
                    let found = writes.iter().find(|other| is(other, write));
                    found.map_or(0.0, |(.., ready)| *ready)
                };
                let only = (other.writes.iter())
                    .filter(|write| !this.writes.iter().any(|other| is(other, write)));
                (this.writes.iter().chain(only))
                    .map(|write| {
                        let ready = when(of(&this.writes, write), of(&other.writes, write));
                        (write.0, write.1, write.2, ready)
                    })
                    .collect()
            },
            expect: (this.expect.iter().zip(&other.expect))
                .map(|(a, b)| Some(mix((*a)?, (*b)?)))
                .collect(),
            chance: (this.chance.iter().zip(&other.chance))
                .map(|(a, b)| a.filter(|_| a == b))
                .collect(),
            near,
            eights: Vec::new(),
        }
    }
}

/// What a round of a loop takes from the one before it: the locals it may read before it
/// sets them, and the arrays it both reads and writes.
#[derive(Default)]
struct Carried {
    vars: BTreeSet<Var>,
    arrays: BTreeSet<usize>,
    /// The arrays read and those written, so far.
    read: BTreeSet<usize>,
    written: BTreeSet<usize>,
}

impl Carried {
    fn of(body: &[Stmt]) -> Self {
        let mut carried = Carried::default();
        carried.block(body, &mut BTreeSet::new());
        carried.arrays = &carried.read & &carried.written;
        carried
    }

    fn expr(&mut self, expr: &Expr, set: &BTreeSet<Var>) {
        match expr {
            Expr::Const(_) => {}
            Expr::Var(var) => {
                if !set.contains(var) {
                    self.vars.insert(*var);
                }
            }
            Expr::Least(array) => {
                self.read.insert(*array);
            }
            Expr::Read(array, index) => {
                self.read.insert(*array);
                self.expr(index, set);
            }
            Expr::Bin(_, left, right) => {
                self.expr(left, set);
                self.expr(right, set);
            }
            Expr::Select(condition, then, otherwise) => {
                for of in [condition, then, otherwise] {
                    self.expr(of, set);
                }
            }
            Expr::Byte(of)
            | Expr::Eight(of)
            | Expr::Likely(of, _)
            | Expr::Lowest(of)
            | Expr::Highest(of)
            | Expr::Load(_, of) => self.expr(of, set),
        }
    }

    /// `set` are the locals the round has set wherever it came from, before `block` and
    /// then after it.
    fn block(&mut self, block: &[Stmt], set: &mut BTreeSet<Var>) {
        for stmt in block {
            match stmt {
                Stmt::Set(var, value) => {
                    self.expr(value, set);
                    set.insert(*var);
                }
                Stmt::Store(array, index, value) => {
                    self.expr(index, set);
                    self.expr(value, set);
                    self.written.insert(*array);
                }
                Stmt::Grow(_, of) | Stmt::Emit(of) => self.expr(of, set),
                Stmt::Give(count, ids) => {
                    self.expr(count, set);
                    ids.iter().for_each(|id| self.expr(id, set));
                }
                Stmt::If(condition, then, otherwise) => {
                    self.expr(condition, set);
                    let mut other = set.clone();
                    self.block(then, set);
                    self.block(otherwise, &mut other);
                    // A way that leaves says nothing of what is set where the two meet.
                    *set = match (leaves(then), leaves(otherwise)) {
                        (Some(_), _) => other,
                        (_, Some(_)) => std::mem::take(set),
                        _ => &*set & &other,
                    };
                }
                Stmt::Within(from, to, body) => {
                    self.expr(from, set);
                    self.expr(to, set);
                    self.block(body, set);
                }
                Stmt::Given(_, body) | Stmt::Apart(_, body) => self.block(body, set),
                // It may be left anywhere in it.
                Stmt::Loop(body) | Stmt::Scope(_, body) => self.block(body, &mut set.clone()),
                Stmt::Fill(..) | Stmt::Break | Stmt::Exit(_) | Stmt::Return => {}
            }
        }
    }
}

struct Walk<'a> {
    program: &'a Program,
    machine: &'a Machine,
    text: &'a Text,
    /// What the program is run on, where the walk is: which of them, and what those are.
    units: Rc<Units>,
    part: Part,
    kind: Kind,
    /// What is known of when the walk is where it is, of the words or the stretch it is in.
    given: Vec<Given>,
    /// How many times each loop that is open goes round.
    rounds: Vec<f64>,
    /// Where the program is when it leaves each named block from inside.
    exits: HashMap<usize, State>,
    /// How many of the reads of each table and array each cache holds, once that is known.
    held: Option<&'a Held>,
    /// How often a word reads each table and array, and then for each of them again how
    /// often it is read for a word that is new.
    read: RefCell<Vec<f64>>,
    /// How many places a text writes of each array that keeps words.
    written: RefCell<Vec<f64>>,
    /// Whether the walk is where only a word that was not found among those kept comes.
    new: bool,
    /// What a block costs among the units it was walked for, for each such unit: the same
    /// wherever it is reached from.
    walked: HashMap<(usize, usize), Walked>,
}

/// What walking a block for its units came to, for each one of them.
struct Walked {
    /// How much later the program is after it, and what it spent.
    took: f64,
    spent: f64,
    lived: f64,
    read: Vec<f64>,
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

impl<'a> Walk<'a> {
    fn spend(&self, state: &mut State, operations: f64) {
        self.wait(state, operations / self.machine.width);
    }

    /// The program comes to where `state` is from where `left` is too, each as often as it
    /// is there. What either spent is counted where it was.
    fn meet(&self, state: &mut State, left: State) {
        let all = state.live + left.live;
        if all <= 0.0 {
            return;
        }
        let (near, eights) = (state.near.clone(), std::mem::take(&mut state.eights));
        let odds = state.live / all;
        *state = State::blend(state.clone(), left, odds, near);
        state.eights = eights;
    }

    /// The program is `cycles` later here, as often as it is here.
    fn wait(&self, state: &mut State, cycles: f64) {
        state.now += cycles;
        state.cost += state.live * cycles;
    }

    /// A read of entry `index` of a table or an array, of entries `width` wide, that takes
    /// `far` where its line was not read a moment ago: how long it takes.
    fn read(
        &self,
        state: &mut State,
        place: (bool, usize),
        index: &Expr,
        (far, width): (f64, usize),
    ) -> f64 {
        // A loop that is open is walked twice, for as many rounds as it goes.
        let often: f64 = self.rounds.iter().map(|rounds| rounds / 2.0).product();
        let which = if place.0 {
            self.program.tables.len()
        } else {
            0
        } + place.1;
        // How likely the line is one read a moment ago.
        let mut lately = 0.0;
        let places = (self.program.arrays.get(place.1)).filter(|_| place.0);
        if let Some((base, offset)) = based(index) {
            let line = offset * width as u64 / self.machine.line as u64;
            let key = (place.0, place.1, base, line);
            if state.near.contains(&key) {
                return self.machine.near();
            }
            state.near.push(key);
        } else if let Some(places) = places.and_then(|array| array.places) {
            // Somewhere in the place of the word: as likely on a line of it that was read
            // as the place's lines were.
            let lines = (places.entries * width).div_ceil(self.machine.line).max(1);
            let of = |(array, which, _, _): &&(bool, usize, Option<Var>, u64)| {
                *array && *which == place.1
            };
            let read = state.near.iter().filter(of).count();
            lately = (read as f64 / lines as f64).min(1.0);
            state
                .near
                .push((true, place.1, None, u64::MAX - read as u64));
        }
        let mut read = self.read.borrow_mut();
        read[which] += state.live * often * (1.0 - lately);
        if self.new {
            let all = read.len() / 2;
            read[all + which] += state.live * often * (1.0 - lately);
        }
        lately * self.machine.near() + (1.0 - lately) * far
    }

    /// How long a read of a table or array takes that is number `which` of them and
    /// `bytes` long, as likely at one place in it as another.
    fn far(&self, which: usize, bytes: usize) -> f64 {
        let Some(held) = self.held else {
            return self.machine.read(bytes);
        };
        let levels = &self.machine.levels;
        let level = |level: usize| levels.iter().position(|other| other.bytes == level);
        // What is read at a word comes again as the words of its length do, a short word
        // far more often than a long one, and so do the steps a search of it takes.
        let keys = self.program.tables.get(which).map(|table| table.keys);
        let met = keys.and_then(|keys| self.text.met(keys, self.kind.len));
        if let (Some(met), Some(all)) = (met, keys.and_then(|keys| self.text.reuse(keys))) {
            let never = |reuse: &crate::text::Reuse| 1.0 - reuse.again(f64::MAX);
            let again = held.again[which];
            let first = held.first[which] * never(met) / never(all).max(1e-9);
            return self.lately(first.min(1.0), &|bytes| {
                let reads = level(bytes).map(|at| held.reads[which][at]);
                match reads {
                    Some(Some(reads)) => again * met.again(reads * again),
                    Some(None) => 1.0,
                    None => 0.0,
                }
            });
        }
        self.lately(held.first[which], &|bytes| {
            level(bytes).map_or(0.0, |at| held.levels[which][at])
        })
    }

    /// How long a read of a table or array takes, where `held` says how many of such
    /// reads are of what was read lately enough to be found among so many bytes of
    /// lines, and `first` of them are the first of their line in a text. Such a read is
    /// of nothing read lately: it is one of those `held` does not count, and no cache
    /// holds it.
    fn lately(&self, first: f64, held: &dyn Fn(usize) -> f64) -> f64 {
        let uncached = self.held.map_or(self.machine.memory, |held| held.uncached);
        let again = |level: usize| (held(level) / (1.0 - first).max(1e-9)).min(1.0);
        first * uncached + (1.0 - first) * self.machine.read_where(&again, uncached)
    }

    /// How long a read of an array takes, and how wide its entries are.
    fn array(&self, array: usize) -> (f64, usize) {
        let found = &self.program.arrays[array];
        let far = match (found.life, found.places) {
            (Life::Scratch | Life::Lanes(_), _) => self.machine.near(),
            // A word that is found at its place was looked for there before: as lately
            // as it would be found among as many places as a cache holds.
            (Life::Kept(len), Some(places)) => {
                self.written.borrow_mut()[array] = self.units.written(places.kept);
                let which = self.program.tables.len() + array;
                // Where only a word that is found comes, its place was read before.
                let there = self.given.contains(&Given::Found(places.kept));
                let of = |bits: u32| {
                    let kept = Kept {
                        bits,
                        ..places.kept
                    };
                    self.units.found(&self.part, kept)
                };
                let (first, all) = match self.held {
                    _ if there => (0.0, of(places.kept.bits).max(1e-9)),
                    Some(held) => (held.first[which], 1.0),
                    None => (0.0, 1.0),
                };
                self.lately(first, &|level| {
                    let held = (level / (places.entries * found.width).max(1)).max(1);
                    match len * found.width <= level {
                        true => 1.0,
                        false => (of(places.kept.bits.min(held.ilog2())) / all).min(1.0),
                    }
                })
            }
            (Life::Kept(len), None) => {
                self.far(self.program.tables.len() + array, len * found.width)
            }
        };
        (far, found.width)
    }

    /// How many operations it takes to come to an entry of an array.
    fn comes(&self, array: usize) -> f64 {
        match self.program.arrays[array].life {
            Life::Scratch => GROWN,
            Life::Lanes(_) => LANE,
            Life::Kept(_) => 0.0,
        }
    }

    /// How many groups the lanes of an array are worked on in.
    fn groups(&self, array: usize) -> f64 {
        match self.program.arrays[array].life {
            Life::Lanes(len) => (len as f64 / self.machine.lanes).max(1.0),
            _ => 1.0,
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
            Expr::Lowest(of) | Expr::Highest(of) => {
                let ready = self.expr(of, state);
                self.spend(state, 2.0);
                ready.max(state.now) + 2.0
            }
            Expr::Least(array) => {
                // The least of each two groups of lanes, down to one group, and of that.
                let groups = self.groups(*array);
                self.spend(state, 2.0 * groups + 1.0);
                let ready = state.arrays[*array].max(state.now);
                ready + near + 2.0 * groups.log2() + self.machine.across
            }
            Expr::Select(condition, then, otherwise) => {
                let ready = (self.expr(condition, state))
                    .max(self.expr(then, state))
                    .max(self.expr(otherwise, state));
                self.spend(state, 1.0);
                ready.max(state.now) + 1.0
            }
            Expr::Byte(index) => {
                let ready = self.expr(index, state);
                self.spend(state, BYTE);
                ready.max(state.now) + near
            }
            Expr::Eight(index) => {
                // Read again from the same place, it is what was read before.
                let place = match **index {
                    Expr::Const(place) => Some(place),
                    _ => None,
                };
                if let Some((_, ready)) = state.eights.iter().find(|read| Some(read.0) == place) {
                    return *ready;
                }
                let ready = self.expr(index, state);
                let before = |read: &(u64, f64)| Some(read.0 + 8) == place;
                self.spend(
                    state,
                    match state.eights.iter().any(before) {
                        true => NEXT,
                        false => {
                            EIGHT
                                + match place {
                                    Some(0) => 0.0,
                                    Some(_) => LATER,
                                    None => ANYWHERE,
                                }
                        }
                    },
                );
                let ready = ready.max(state.now) + near + CUT;
                state.eights.extend(place.map(|place| (place, ready)));
                ready
            }
            Expr::Load(table, index) => {
                let ready = self.expr(index, state);
                let found = &self.program.tables[*table];
                let far = self.far(*table, found.bytes.len());
                let cycles = self.read(state, (false, *table), index, (far, found.width));
                self.spend(
                    state,
                    1.0 + (cycles - near) * self.machine.width / self.machine.overlap,
                );
                ready.max(state.now) + cycles
            }
            Expr::Read(array, index) => {
                let ready = self.expr(index, state).max(state.written(*array, index));
                let cycles = self.read(state, (true, *array), index, self.array(*array));
                self.spend(
                    state,
                    1.0 + self.comes(*array)
                        + (cycles - near) * self.machine.width / self.machine.overlap,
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

    /// `body` for each part of `units`, as many of each as there are.
    fn among(&mut self, units: Rc<Units>, body: &[Stmt], state: &mut State) {
        let key = (body.as_ptr() as usize, Rc::as_ptr(&units) as usize);
        let often: f64 = self.rounds.iter().map(|rounds| rounds / 2.0).product();
        if let Some(walked) = self.walked.get(&key) {
            state.now += walked.took;
            state.cost += state.live * walked.spent;
            for (read, walked) in self.read.borrow_mut().iter_mut().zip(&walked.read) {
                *read += state.live * often * walked;
            }
            state.live *= walked.lived;
            return;
        }
        let read = self.read.borrow().clone();
        let parted = units.parted();
        let outer = (
            std::mem::replace(&mut self.units, units),
            std::mem::take(&mut self.part),
            self.kind,
            std::mem::take(&mut self.given),
        );
        let len = state.expect[LEN];
        let (now, live, cost, near) = (state.now, state.live, state.cost, state.near.clone());
        let mut spent = 0.0;
        let mut blend: Option<State> = None;
        for part in parted {
            let mut this = state.clone();
            this.live = live * part.share();
            (self.kind, self.part) = (part.kind(), part);
            this.expect[LEN] = Some(self.kind.len);
            self.block(body, &mut this);
            spent += this.cost - cost;
            blend = Some(match blend {
                None => this,
                Some(other) => {
                    let all = this.live + other.live;
                    let odds = if all > 0.0 { this.live / all } else { 0.5 };
                    State::blend(this, other, odds, near.clone())
                }
            });
        }
        if let Some(blended) = blend {
            *state = blended;
        }
        (state.cost, state.expect[LEN]) = (cost + spent, len);
        (self.units, self.part, self.kind, self.given) = outer;
        if live > 0.0 {
            let read = (self.read.borrow().iter().zip(&read))
                .map(|(after, before)| (after - before) / (live * often))
                .collect();
            let walked = Walked {
                took: state.now - now,
                spent: spent / live,
                lived: state.live / live,
                read,
            };
            self.walked.insert(key, walked);
        }
    }

    /// The statements of `block`, up to where none of what it is run on is left.
    fn block(&mut self, block: &[Stmt], state: &mut State) {
        for stmt in block {
            if state.live <= 0.0 {
                break;
            }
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
                state.moved(*var, value);
            }
            Stmt::Store(array, index, value) => {
                let ready = self.expr(index, state).max(self.expr(value, state));
                let cycles = self.read(state, (true, *array), index, self.array(*array));
                self.spend(
                    state,
                    1.0 + self.comes(*array)
                        + (cycles - self.machine.near()) * self.machine.width
                            / self.machine.overlap,
                );
                let ready = ready.max(state.now) + 1.0;
                let all = state.arrays[*array];
                state.write(*array, index, ready);
                if matches!(self.program.arrays[*array].life, Life::Lanes(_)) {
                    // What reads all the lanes waits longer for the write that is done last,
                    // and what reads this one does not.
                    state.arrays[*array] = all.max(ready + self.machine.narrow);
                }
            }
            Stmt::Fill(array, _) => self.spend(state, self.groups(*array)),
            Stmt::Grow(_, len) => {
                self.expr(len, state);
                self.spend(state, 2.0);
            }
            // What is chosen is no branch: all of it is worked out.
            Stmt::If(condition, ..) if stmt.chosen().is_some() => {
                let known = self.expr(condition, state);
                for (var, _, value) in stmt.chosen().into_iter().flatten() {
                    let ready = self.expr(value, state).max(known).max(state.vars[var]);
                    self.spend(state, 1.0);
                    state.vars[var] = ready.max(state.now) + 1.0;
                    state.expect[var] = None;
                    state.chance[var] = None;
                    state.near.retain(|(_, _, base, _)| *base != Some(var));
                    state.moved(var, value);
                }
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
                let wrong = match condition {
                    // Those the branch before did not tell apart are what is left.
                    Expr::Likely(_, Odds::Foretold(rest)) => odds.min((1.0 - odds) * rest),
                    // A text is of one script for long, so what is not foretold is where a
                    // word ends.
                    Expr::Likely(_, Odds::Pair(_)) => {
                        let ends = 1.0 / self.kind.chars.max(1.0);
                        (odds / (1.0 - ends).max(1e-9) * ends).min(0.5)
                    }
                    _ => odds.min(1.0 - odds),
                };
                let again = known.max(state.now) + self.machine.mispredict;
                state.held_up(wrong, again);
                self.wait(state, wrong * (again - state.now));
                let (near, cost) = (state.near.clone(), state.cost);
                let eights = state.eights.clone();
                let (mut this, mut other) = (state.clone(), state.clone());
                this.live *= odds;
                other.live *= 1.0 - odds;
                self.block(then, &mut this);
                self.block(otherwise, &mut other);
                // Where the two meet, the program is as often from the one as the other
                // came through.
                let spent = this.cost + other.cost - 2.0 * cost;
                let all = this.live + other.live;
                let from = if all > 0.0 { this.live / all } else { odds };
                *state = State::blend(this, other, from, near);
                state.cost = cost + spent;
                state.eights = eights;
            }
            Stmt::Loop(body) => self.repeat(body, state),
            Stmt::Break | Stmt::Return => state.live = 0.0,
            Stmt::Scope(name, body) => {
                self.block(body, state);
                if let Some(left) = self.exits.remove(name) {
                    self.meet(state, left);
                }
            }
            Stmt::Within(from, to, body) => {
                self.expr(from, state);
                self.expr(to, state);
                self.spend(state, 2.0);
                // Another word, for which nothing is read yet.
                let eights = std::mem::take(&mut state.eights);
                self.among(self.text.reaching(&self.given), body, state);
                state.eights = eights;
            }
            Stmt::Given(given, body) => {
                let part = match *given {
                    Given::Fresh(kept) => self.units.fresh(&self.part, kept),
                    Given::Found(kept) => self.units.sorted(&self.part, kept).0,
                    Given::Longer(bytes) => self.part.longer(bytes),
                    Given::Shorter(bytes) => self.part.shorter(bytes),
                    Given::Several => self.part.several(),
                    Given::Parts => self.part.clone(),
                    Given::Wide => self.part.wide(),
                };
                let outer = (
                    state.expect[LEN],
                    self.kind,
                    std::mem::replace(&mut self.part, part),
                );
                self.kind = self.part.kind();
                state.expect[LEN] = Some(self.kind.len);
                let new = self.new;
                self.new |= matches!(given, Given::Fresh(_));
                self.given.push(*given);
                self.block(body, state);
                self.given.pop();
                self.new = new;
                (state.expect[LEN], self.kind, self.part) = outer;
            }
            Stmt::Exit(name) => {
                let mut left = state.clone();
                if let Some(before) = self.exits.remove(name) {
                    self.meet(&mut left, before);
                }
                self.exits.insert(*name, left);
                state.live = 0.0;
            }
            Stmt::Apart(_, body) => {
                self.spend(state, self.machine.call);
                state.eights.clear();
                self.block(body, state);
            }
            Stmt::Give(count, ids) => {
                self.expr(count, state);
                for id in ids {
                    self.expr(id, state);
                }
                self.spend(state, 2.0 + ids.len() as f64 / 2.0);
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
            Expr::Likely(_, odds) => Some(self.odds(*odds, state)),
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

    /// How often a search of what the program is run on decides `which`.
    fn sought(&self, which: Sought, state: &State) -> f64 {
        (self.text.sought(self.kind.len, which))
            .unwrap_or_else(|| self.odds(which.assumed(), state))
    }

    fn odds(&self, odds: Odds, state: &State) -> f64 {
        let Kind {
            len,
            tokens,
            one,
            chars,
            plain,
            wide,
        } = self.kind;
        match odds {
            Odds::Ends => 1.0 / chars.max(1.0),
            Odds::Goes => 1.0 - 1.0 / chars.max(1.0),
            Odds::Plain => plain,
            Odds::Pair(bytes) => {
                let of = match bytes {
                    2 => wide[0],
                    _ => (wide[1] / (1.0 - wide[0]).max(1e-9)).min(1.0),
                };
                of * (1.0 - 1.0 / chars.max(1.0))
            }
            Odds::Wide => 1.0 - self.part.starts(),
            Odds::Whole { skips: true } => {
                let starts = self.part.starts();
                let wide = [&self.given[..], &[Given::Wide]].concat();
                let len = self.part.wide().kind().len;
                let cut = |cuts: Cuts| cuts.whole / cuts.words.max(1.0);
                starts + (1.0 - starts) * self.text.cuts(&wide, len).map_or(0.0, cut)
            }
            Odds::Cut | Odds::Alone | Odds::Whole { skips: false } => {
                // Where no sample says: cut as every word is, and one stretch if it is no
                // longer than a stretch.
                let cuts = self.text.cuts(&self.given, len).unwrap_or_else(|| {
                    let stretch = self.text.reaching(&self.given).all().kind().chars;
                    let whole = (chars <= stretch) as u8 as f64;
                    Cuts {
                        words: 1.0,
                        chars,
                        stretches: (chars / stretch.max(1.0)).max(1.0),
                        whole,
                    }
                });
                let odds = match odds {
                    Odds::Cut => cuts.stretches / cuts.chars.max(1.0),
                    Odds::Alone => cuts.whole / cuts.stretches.max(1.0),
                    _ => cuts.whole / cuts.words.max(1.0),
                };
                odds.clamp(0.0, 1.0)
            }
            Odds::Is(odds) => odds,
            Odds::Token { one: this, more } => one * this + (1.0 - one) * more,
            Odds::Foretold(_) => one,
            // A local that is not known how large to expect is as the word's bytes.
            Odds::Merged(symbols) => {
                1.0 / ((state.expect[symbols].unwrap_or(len) - tokens).max(0.0) + 1.0)
            }
            Odds::Shifted(symbols) => 1.0 / (state.expect[symbols].unwrap_or(len) / 2.0 + 1.0),
            Odds::Tokens => 1.0 / (tokens + 1.0),
            Odds::Bytes => 1.0 / (len / tokens.max(1.0) + 1.0),
            Odds::Eights => 1.0 / (len / 8.0 + 1.0),
            Odds::Within(bytes) => self.part.within(bytes),
            Odds::Found(kept) => self.units.found(&self.part, kept),
            Odds::More(tokens) => self.part.more(tokens),
            Odds::Near(side) => self.text.pairs.near(side),
            Odds::Makes(side) => self.text.pairs.makes(side),
            Odds::Sought(which) => self.sought(which, state),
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
                Stmt::Within(_, _, body) | Stmt::Given(_, body) | Stmt::Apart(_, body) => {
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
        // Once for what it does, and once more for what one more round takes: a round as
        // far on as half of them are, where what a round adds to a local it adds each
        // round, so the loops inside it go round as often as they do on the whole.
        let mut first = state.clone();
        self.block(body, &mut first);
        first.live = live;
        let mut second = first.clone();
        let half = (rounds / 2.0 - 1.0).max(0.0);
        for (at, expect) in second.expect.iter_mut().enumerate() {
            if let (Some(before), Some(after)) = (state.expect[at], first.expect[at]) {
                *expect = Some((after + half * (after - before)).max(0.0));
            }
        }
        // Such a round may be likelier to be the last than a round is on the whole, which is
        // how many of them there were taken to be.
        let stays = |state: &State| {
            let last = self.left(body, state, &mut Vec::new());
            last.map(|last| (1.0 - 1.0 / rounds.max(1.0)) / (1.0 - last).max(1e-9))
        };
        let stays = match stays(&second) {
            None => 1.0,
            Some(stays) if stays <= FAR => stays,
            // The loop is as good as over there, and no round is run where it is: one more
            // is as the first was, which is where how many there are was taken from.
            Some(_) => {
                second.expect.clone_from(&state.expect);
                stays(&second).unwrap_or(1.0).min(FAR)
            }
        };
        self.block(body, &mut second);
        self.rounds.pop();

        // A round is no shorter than what the loop's own values take to come round: those
        // that are known later than the round is done, by as much more each round.
        // Only what a round takes from the one before it can hold it up so.
        let carried = Carried::of(body);
        let round = |carried: &BTreeSet<usize>, before: &[f64], after: &[f64]| {
            (carried.iter().map(|at| (before[*at], after[*at])))
                .filter(|(_, after)| *after > second.now)
                .map(|(before, after)| after - before)
                .fold(0.0, f64::max)
        };
        let around = round(&carried.vars, &first.vars, &second.vars).max(round(
            &carried.arrays,
            &first.arrays,
            &second.arrays,
        ));
        let took = second.now - first.now;
        let each = took.max(around);
        // What a round spends, and as much more as it waits for those values.
        let spent = (second.cost - first.cost) * stays + live * (each - took);
        let more = (rounds - 1.0).max(0.0);
        let stretch = |before: &[f64], after: &[f64]| -> Vec<f64> {
            (before.iter().zip(after))
                .map(|(before, after)| after + (more - 1.0).max(0.0) * (after - before))
                .collect()
        };
        state.now = first.now + more * each;
        state.cost = first.cost + more * spent;
        state.vars = stretch(&first.vars, &second.vars);
        state.arrays = stretch(&first.arrays, &second.arrays);
        // What the last round wrote, it wrote as much later as the rounds took.
        let later = |array: usize| state.arrays[array] - second.arrays[array];
        state.bases = (second.bases.iter())
            .map(|(array, base, ready)| (*array, *base, ready + later(*array)))
            .collect();
        state.writes = (second.writes.iter())
            .map(|(array, base, offset, ready)| (*array, *base, *offset, ready + later(*array)))
            .collect();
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
