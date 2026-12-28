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
//!
//! A word that is new is one the text may never have been near the place of, and such a
//! place is in no cache. Beside the places there may be marks, a byte for each, that say
//! which word is there but for one in a hundred: they are few and are all lately read, and
//! the place of a word that is not marked is only written, which nothing waits for.
//!
//! A place that has room for a long word is mostly empty for a short one, so the words
//! longer than the places hold may be kept in places of their own, fewer and larger: that
//! too is a program, taken where it is cheaper.
//!
//! Where the program first looks a word up among the tokens and gives out the token it is,
//! what it does after that is as much a function of the word, and is run on the words of
//! more than one token alone. Keeping those words and no others is one more program: a
//! word that is a token is then never looked for among the places, nor takes one.

use std::cell::RefCell;

use super::{CLOSE, known, looks};
use crate::cost;
use crate::ir::{
    Build, Expr, Given, Kept, LEN, Life, Odds, Places, Program, Stmt, c, eight, read, select, var,
};
use crate::machine::Machine;
use crate::mix::{MIX, TURNED, mix_two};
use crate::text::Text;

/// Whether what `region` gives out depends on its word alone.
fn pure(program: &Program, region: &[Stmt]) -> bool {
    let kept = |array: &usize| matches!(program.arrays[*array].life, Life::Kept(_));
    fn reads(expr: &Expr, kept: &dyn Fn(&usize) -> bool) -> bool {
        match expr {
            Expr::Const(_) | Expr::Var(_) => false,
            Expr::Least(array) => kept(array),
            Expr::Read(array, index) => kept(array) || reads(index, kept),
            Expr::Bin(_, left, right) => reads(left, kept) || reads(right, kept),
            Expr::Select(condition, then, otherwise) => {
                reads(condition, kept) || reads(then, kept) || reads(otherwise, kept)
            }
            Expr::Byte(index) | Expr::Eight(index) | Expr::Load(_, index) => reads(index, kept),
            Expr::Likely(value, _) | Expr::Lowest(value) | Expr::Highest(value) => {
                reads(value, kept)
            }
        }
    }
    fn block(stmts: &[Stmt], kept: &dyn Fn(&usize) -> bool) -> bool {
        stmts.iter().any(|stmt| match stmt {
            Stmt::Set(_, value) | Stmt::Emit(value) => reads(value, kept),
            Stmt::Give(count, ids) => reads(count, kept) || ids.iter().any(|id| reads(id, kept)),
            Stmt::Store(array, index, value) => {
                kept(array) || reads(index, kept) || reads(value, kept)
            }
            Stmt::Grow(_, len) => reads(len, kept),
            Stmt::If(condition, then, otherwise) => {
                reads(condition, kept) || block(then, kept) || block(otherwise, kept)
            }
            Stmt::Loop(body)
            | Stmt::Scope(_, body)
            | Stmt::Given(_, body)
            | Stmt::Apart(_, body) => block(body, kept),
            Stmt::Within(from, to, body) => {
                reads(from, kept) || reads(to, kept) || block(body, kept)
            }
            Stmt::Break | Stmt::Exit(_) | Stmt::Return | Stmt::Fill(..) => false,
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

/// What a place holds: `1 << bits` places for the words of more than `above` bytes and of
/// `least` tokens or more, each `keys` eights of a word's bytes and room for `tokens`
/// tokens.
///
/// One entry of a place, its head, says how long the word is and how many tokens it has.
/// In the places of short words the first token is the head's other half and the others
/// come after it, two to an entry, so a place is as small as may be: the word first, the
/// head, and the tokens. In those of long words the other half is what the word mixes to,
/// by which nearly every other word is told apart at once: the head, the word, and the
/// tokens.
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    above: u64,
    bits: u32,
    keys: u64,
    tokens: u64,
    least: u32,
    /// Whether there are marks beside the places.
    marked: bool,
}

impl Shape {
    /// How many entries a place is.
    fn entries(self) -> u64 {
        self.keys + 1 + self.tokens / 2
    }

    /// Which entry of a place is its head, and which is the first of the word.
    fn head(self) -> u64 {
        if self.above == 0 { self.keys } else { 0 }
    }

    fn word(self) -> u64 {
        if self.above == 0 { 0 } else { 1 }
    }

    /// Which entry of a place token `nth` of the word is in, and whether it is the second
    /// half of it.
    fn token(self, nth: Expr) -> (Expr, Expr) {
        let (from, nth) = match self.above {
            0 => (self.keys, nth + c(1)),
            _ => (self.keys + 1, nth),
        };
        (c(from) + (nth.clone() >> c(1)), nth & c(1))
    }

    fn kept(self) -> Kept {
        Kept {
            above: self.above as u32,
            bits: self.bits,
            bytes: self.keys as u32 * 8,
            least: self.least,
            tokens: self.tokens as u32,
        }
    }

    /// This shape, for a place of `entries` entries of which `keys` are the word's.
    fn sized(self, entries: u64, keys: u64) -> Self {
        Shape {
            keys,
            tokens: (entries - 1 - keys) * 2 + (self.above == 0) as u64,
            ..self
        }
    }
}

/// How likely a word that is marked is there: most of the marks another word leaves are not
/// this one's.
const MARKED: f64 = 1.0 - 1e-2;

/// How far what each two eights of a word mix to is turned from the two before.
const PAIRS: u32 = 17;

/// The array of some places, that of their marks, and their shape.
type Memory = (usize, Option<usize>, Shape);

/// The places a word is looked for in, where the program is: whether the word is one they
/// hold, which is its place, and what the place says of it besides its length and tokens.
struct Open {
    memo: usize,
    marks: Option<Mark>,
    shape: Shape,
    fits: Expr,
    place: Expr,
    mark: Expr,
}

impl Open {
    /// What the head of a word's place says once its `count` tokens, of which `first` is
    /// the first, are in it.
    fn head(&self, count: &Expr, first: &Expr) -> Expr {
        let other = match self.shape.above {
            0 => first.clone() << c(32),
            _ => self.mark.clone(),
        };
        (var(LEN) + c(1)) | (count.clone() << c(16)) | other
    }
}

/// Of the marks a word is looked for in, which is its place's, and what it says once the
/// word is there: neither is known until the word is mixed.
type Mark = (usize, Expr, Expr);

/// Of a word that mixes to `mixed`: whether it is marked, among the marks of the places of
/// `shape`. Sets which mark is its place's, and what it says of the word.
fn marked(b: &mut Build, (marks, index, mark): &Mark, shape: Shape, mixed: &Expr) -> Expr {
    let bits = shape.bits as u64;
    b.set(index, mixed.clone() >> c(64 - bits));
    // The bits after those that say which place. None is the mark of no word.
    b.set(mark, (mixed.clone() >> c(56 - bits)) & c(0xff) | c(1));
    let is = read(*marks, index.clone()).is(mark.clone());
    is.odds(Odds::Found(shape.kept()))
}

/// `body` with what it works out kept in places of `shapes`.
fn place(b: &mut Build, body: &[Stmt], shapes: &[Shape], last: bool) {
    // The words of one token are kept too, unless the program gives them out first and
    // the places are shaped for the others.
    let all = !looks(body) || shapes.iter().all(|shape| shape.least <= 1);
    let least = if all { 1 } else { 2 };
    let memos: Vec<Memory> = (shapes.iter())
        .map(|shape| Shape { least, ..*shape })
        .map(|shape| {
            let places = (shape.entries() as usize) << shape.bits;
            let memo = b.array(
                "the words worked out, each with its tokens",
                8,
                Life::Kept(places),
            );
            b.program.arrays[memo].places = Some(Places {
                kept: shape.kept(),
                entries: shape.entries() as usize,
            });
            let marks = shape.marked.then(|| {
                let life = Life::Kept(1 << shape.bits);
                b.array("which word is at each of those places", 1, life)
            });
            (memo, marks, shape)
        })
        .collect();
    match all {
        true => b.scope(|b, done| write(b, body, &memos, (done, last))),
        false => after(b, body, &memos, last),
    }
}

/// `program` with the stretches of a word it works out kept in places of `shapes`.
fn stretched(program: &Program, shapes: &[Shape]) -> Program {
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Within(from, to, inner) if region(inner).is_none() => {
            b.within(from.clone(), to.clone(), |b| place(b, inner, shapes, false));
            true
        }
        _ => false,
    });
    b.finish()
}

/// `program` with the words it works out kept in places of `shapes`.
fn worded(program: &Program, shapes: &[Shape]) -> Program {
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    place(&mut b, &body, shapes, true);
    b.finish()
}

/// `body`, which [`looks`], memoized in `memos` from after it has given out the token of
/// a word that is one.
fn after(b: &mut Build, body: &[Stmt], memos: &[Memory], last: bool) {
    let Some(at) = known(body) else {
        return match body {
            [Stmt::Scope(name, inner)] => b.again(*name, |b| after(b, inner, memos, last)),
            _ => b.scope(|b, done| write(b, body, memos, (done, last))),
        };
    };
    b.scope(|b, done| {
        b.copy(&body[..=at], &mut |b, stmt| match stmt {
            Stmt::Return => {
                b.push(Stmt::Exit(done));
                true
            }
            _ => false,
        });
        b.given(Given::Several, |b| {
            write(b, &body[at + 1..], memos, (done, last))
        });
    });
}

/// Looks for a short word: its bytes are so many eights, each a local. With `last` nothing
/// is done with its tokens but to give them out, and they are given all at once.
fn short(b: &mut Build, (memo, marks, shape): Memory, (done, last): (usize, bool)) -> Open {
    let Shape { bits, keys, .. } = shape;
    let len = var(LEN);
    let bytes = keys as u32 * 8;
    let fits = b.local(len.clone().lt(c(keys * 8 + 1)).odds(Odds::Within(bytes)));
    let place = b.local(c(0));
    let marks: Option<Mark> = marks.map(|marks| (marks, b.local(c(0)), b.local(c(0))));
    b.when(fits.clone(), |b| {
        b.given(Given::Shorter(bytes + 1), |b| {
            let chunks: Vec<Expr> = (0..keys).map(|at| b.local(eight(c(at * 8)))).collect();
            let mut hash = c(0);
            // Two eights at a time, each two turned from the ones before.
            for (at, pair) in chunks.chunks(2).enumerate() {
                let second = pair.get(1).cloned().unwrap_or(c(0));
                let pair = mix_two(pair[0].clone(), second, TURNED);
                hash = match at {
                    0 => pair,
                    at => hash ^ pair.turned(at as u32 * PAIRS),
                };
            }
            let hash = match marks {
                Some(_) => b.local(hash),
                None => hash,
            };
            let is = (marks.as_ref()).map(|marks| marked(b, marks, shape, &hash));
            b.set(&place, (hash >> c(64 - bits as u64)) * c(shape.entries()));
            let look = |b: &mut Build| {
                let head = b.local(read(memo, place.clone() + c(shape.head())));
                let mut same = (head.clone() & c(0xffff)).is(len.clone() + c(1));
                for (at, chunk) in chunks.iter().enumerate() {
                    let kept = read(memo, place.clone() + c(shape.word() + at as u64));
                    same = same.and(kept.is(chunk.clone()));
                }
                let odds = match marks {
                    Some(_) => Odds::Is(MARKED),
                    None => Odds::Found(shape.kept()),
                };
                b.when(same.odds(odds), |b| {
                    let count = b.local((head.clone() >> c(16)) & c(0xffff));
                    // Token `nth`: the first is in the head.
                    let token = |nth: u64| {
                        let entry = match nth {
                            0 => head.clone(),
                            nth => {
                                let after = nth.div_ceil(2);
                                read(memo, place.clone() + c(shape.head() + after))
                            }
                        };
                        match nth % 2 {
                            0 => entry >> c(32),
                            _ => entry & c(0xffff_ffff),
                        }
                    };
                    // One token after another, for as many as there are.
                    fn give(
                        b: &mut Build,
                        nth: u64,
                        (token, count): (&dyn Fn(u64) -> Expr, &Expr),
                        shape: Shape,
                    ) {
                        if nth == shape.tokens {
                            return;
                        }
                        let more = match nth {
                            0 => Odds::Is(1.0 - 1e-6),
                            nth => Odds::More(nth as u32),
                        };
                        b.when(c(nth).lt(count.clone()).odds(more), |b| {
                            b.push(Stmt::Emit(token(nth)));
                            give(b, nth + 1, (token, count), shape);
                        });
                    }
                    match last {
                        true => b.push(Stmt::Give(count, (0..shape.tokens).map(token).collect())),
                        false => give(b, 0, (&token, &count), shape),
                    }
                    b.push(Stmt::Exit(done));
                });
            };
            match is {
                Some(is) => b.when(is, |b| b.given(Given::Found(shape.kept()), look)),
                None => look(b),
            }
            // The place is no word's until this one's tokens are all in it.
            b.store(memo, place.clone() + c(shape.head()), c(0));
            for (at, chunk) in chunks.iter().enumerate() {
                let entry = c(shape.word() + at as u64);
                b.store(memo, place.clone() + entry, chunk.clone());
            }
        });
    });
    Open {
        memo,
        marks,
        shape,
        fits,
        place,
        mark: c(0),
    }
}

/// Looks for a long word: its bytes are read eight at a time, for as many as it has.
fn long(b: &mut Build, (memo, marks, shape): Memory, done: usize) -> Open {
    let Shape {
        above, bits, keys, ..
    } = shape;
    let len = var(LEN);
    let bytes = keys as u32 * 8;
    let over = len
        .clone()
        .lt(c(above + 1))
        .odds(Odds::Within(above as u32))
        .not();
    let under = len.clone().lt(c(keys * 8 + 1)).odds(Odds::Within(bytes));
    let fits = b.local(over.and(under));
    let (place, mark) = (b.local(c(0)), b.local(c(0)));
    let marks: Option<Mark> = marks.map(|marks| (marks, b.local(c(0)), b.local(c(0))));
    // The word's bytes eight at a time, from the first.
    let eights = |b: &mut Build, each: &mut dyn FnMut(&mut Build, &Expr)| {
        let at = b.local(c(0));
        b.repeat(|b| {
            each(b, &at);
            b.set(&at, at.clone() + c(8));
            b.leave_if(at.clone().lt(var(LEN)).not().odds(Odds::Eights));
        });
    };
    let within = |b: &mut Build, body: &mut dyn FnMut(&mut Build)| {
        b.given(Given::Longer(above as u32 + 1), |b| {
            b.given(Given::Shorter(bytes + 1), |b| body(b));
        });
    };
    b.when(fits.clone(), |b| {
        within(b, &mut |b| {
            let hash = b.local(c(0));
            eights(b, &mut |b, at| {
                b.set(&hash, (hash.clone() ^ eight(at.clone())) * c(MIX));
            });
            b.set(
                &place,
                (hash.clone() >> c(64 - bits as u64)) * c(shape.entries()),
            );
            b.set(&mark, hash.clone() << c(32));
            let is = (marks.as_ref()).map(|marks| marked(b, marks, shape, &hash));
            b.scope(|b, other| {
                let odds = match is {
                    Some(is) => {
                        b.when(is.not(), |b| b.push(Stmt::Exit(other)));
                        Odds::Is(MARKED)
                    }
                    None => Odds::Found(shape.kept()),
                };
                let head = b.local(read(memo, place.clone()));
                let same = (head.clone() & c(0xffff_ffff_0000_ffff))
                    .is((len.clone() + c(1)) | mark.clone())
                    .odds(odds);
                b.when(same.not(), |b| b.push(Stmt::Exit(other)));
                eights(b, &mut |b, at| {
                    let kept = read(memo, place.clone() + c(1) + (at.clone() >> c(3)));
                    let differs = kept.differs(eight(at.clone())).likely(1e-6);
                    b.when(differs, |b| b.push(Stmt::Exit(other)));
                });
                let count = b.local((head.clone() >> c(16)) & c(0xffff));
                b.each_ending(c(0), count, Some(Odds::Tokens), |b, nth| {
                    let pair = read(memo, place.clone() + c(1 + keys) + (nth.clone() >> c(1)));
                    let token = (pair >> ((nth.clone() & c(1)) << c(5))) & c(0xffff_ffff);
                    b.push(Stmt::Emit(token));
                });
                b.push(Stmt::Exit(done));
            });
            // The place is no word's until this one's tokens are all in it.
            b.store(memo, place.clone(), c(0));
            eights(b, &mut |b, at| {
                b.store(
                    memo,
                    place.clone() + c(1) + (at.clone() >> c(3)),
                    eight(at.clone()),
                );
            });
        });
    });
    Open {
        memo,
        marks,
        shape,
        fits,
        place,
        mark,
    }
}

/// `body`, memoized in `memos`: leaves the block `done` when the word's tokens are given.
fn write(b: &mut Build, body: &[Stmt], memos: &[Memory], (done, last): (usize, bool)) {
    let open: Vec<Open> = (memos.iter())
        .map(|memory| match memory.2.above {
            0 => short(b, *memory, (done, last)),
            _ => long(b, *memory, done),
        })
        .collect();
    // How many tokens the word has so far, the one before, and the first.
    let (count, last, first) = (b.local(c(0)), b.local(c(0)), b.local(c(0)));
    // What is run is run on the words that none of the places had.
    fn fresh(b: &mut Build, open: &[Open], body: &mut dyn FnMut(&mut Build)) {
        match open.split_first() {
            None => body(b),
            Some((first, rest)) => {
                b.given(Given::Fresh(first.shape.kept()), |b| fresh(b, rest, body));
            }
        }
    }
    b.scope(|b, scope| {
        fresh(b, &open, &mut |b| {
            b.copy(body, &mut |b, stmt| match stmt {
                Stmt::Emit(id) => {
                    let id = b.local(id.clone());
                    b.push(Stmt::Emit(id.clone()));
                    for Open {
                        memo,
                        shape,
                        fits,
                        place,
                        ..
                    } in &open
                    {
                        let room = count.clone().lt(c(shape.tokens));
                        b.when(fits.clone().and(room), |b| {
                            // Two tokens to an entry: the first of them, and then both.
                            let (entry, second) = shape.token(count.clone());
                            let both = last.clone() | (id.clone() << c(32));
                            b.store(
                                *memo,
                                place.clone() + entry,
                                select(second, both, id.clone()),
                            );
                        });
                    }
                    let none = count.clone().is(c(0));
                    b.set(&first, select(none, id.clone(), first.clone()));
                    b.set(&last, id);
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
    for open in &open {
        let room = count.clone().lt(c(open.shape.tokens + 1));
        b.when(open.fits.clone().and(room), |b| {
            let entry = open.place.clone() + c(open.shape.head());
            b.store(open.memo, entry, open.head(&count, &first));
            if let Some((marks, index, mark)) = &open.marks {
                b.store(*marks, index.clone(), mark.clone());
            }
        });
    }
}

/// The places a program keeps what it has worked out in: of the words, and of the
/// stretches of a word that is worked out. Of each there are none, or those of one shape,
/// or of two.
#[derive(Clone, Default)]
pub struct Memo {
    words: Vec<Shape>,
    stretches: Vec<Shape>,
}

/// `program`, which keeps nothing yet, with what it works out kept in `memo`'s places. A
/// stretch is kept before a word is, so that the tokens of a stretch that was kept are the
/// word's as much as those of one that was not.
pub fn with(program: &Program, memo: &Memo) -> Program {
    let stretches = (region(&program.body))
        .filter(|region| !memo.stretches.is_empty() && pure(program, region))
        .map(|_| stretched(program, &memo.stretches));
    let words = !memo.words.is_empty() && pure(program, &program.body);
    let program = stretches.as_ref().unwrap_or(program);
    match words {
        true => worded(program, &memo.words),
        false => program.clone(),
    }
}

/// The places `program`, which keeps nothing yet, keeps its words in, or with `stretches`
/// the stretches of a word, shaped as is cheapest with the other places `memo` has: what
/// the program then costs, and all the places. They are looked for from those `from` has,
/// where it has such.
pub fn shaped(
    program: &Program,
    (memo, from): (&Memo, &Memo),
    stretches: bool,
    (machine, text): (&Machine, &Text),
) -> (f64, Memo) {
    let all = |shapes: &[Shape]| match stretches {
        true => Memo {
            stretches: shapes.to_vec(),
            ..memo.clone()
        },
        false => Memo {
            words: shapes.to_vec(),
            ..memo.clone()
        },
    };
    // What a program costs with places of some shapes, worked out once for each.
    let known: RefCell<Vec<(Vec<Shape>, f64)>> = RefCell::new(Vec::new());
    let cost = |shapes: &[Shape]| {
        if let Some((_, cycles)) = known.borrow().iter().find(|(of, _)| of == shapes) {
            return *cycles;
        }
        let cycles = cost::estimate(&with(program, &all(shapes)), machine, text).cycles;
        known.borrow_mut().push((shapes.to_vec(), cycles));
        cycles
    };
    let kept = match stretches {
        true => region(&program.body),
        false => Some(&program.body[..]),
    };
    let plain = cost(&[]);
    let Some(kept) = kept.filter(|kept| pure(program, kept)) else {
        return (plain, all(&[]));
    };
    let from = match stretches {
        true => &from.stretches,
        false => &from.words,
    };
    // Every word kept, and where the program looks the tokens up first, those of more
    // than one token alone: the places shaped from what they are for every word.
    let every = placed(&cost, plain, (1, from));
    let several = looks(kept).then(|| {
        let from = if every.1.is_empty() { from } else { &every.1 };
        placed(&cost, plain, (2, from))
    });
    let (cycles, shapes) = match several {
        Some(several) if several.0 < every.0 => several,
        _ => every,
    };
    (cycles, all(&shapes))
}

/// How many entries a place may be, and how many of them the word's, for the places of
/// short words and for those of long ones.
fn sizes(long: bool) -> Vec<(u64, u64)> {
    let of = |entries: &[u64], keys: &dyn Fn(u64) -> Vec<u64>| -> Vec<(u64, u64)> {
        (entries.iter())
            .flat_map(|entries| keys(*entries).into_iter().map(move |keys| (*entries, keys)))
            .collect()
    };
    match long {
        false => of(&[4, 8, 16], &|entries| (1..entries).collect()),
        true => of(&[32, 64], &|entries| {
            vec![entries / 4, entries / 2, entries * 3 / 4]
        }),
    }
}

/// The sizes next to that of `shape`: as many entries with the next fewer and the next
/// more of them the word's, and half and twice as many entries with as many the word's or
/// as large a part of them.
fn beside(sizes: &[(u64, u64)], shape: Shape) -> Vec<(u64, u64)> {
    let (entries, keys) = (shape.entries(), shape.keys);
    let of = |entries: u64| sizes.iter().filter(move |size| size.0 == entries);
    let nearest = |entries: u64, keys: u64| of(entries).min_by_key(|size| size.1.abs_diff(keys));
    let mut found: Vec<(u64, u64)> = Vec::new();
    found.extend(of(entries).filter(|size| size.1 < keys).max());
    found.extend(of(entries).filter(|size| size.1 > keys).min());
    for other in [entries / 2, entries * 2] {
        found.extend(nearest(other, keys));
        found.extend(nearest(other, keys * other / entries.max(1)));
    }
    found.dedup();
    found
}

/// The shape places are cheapest with by `cost`, with the places `with` there are
/// already, found from `first` by going to whatever next to a shape is cheaper than it:
/// more or fewer places, or a place of another size. What it costs, and the shape.
fn settle(
    cost: &dyn Fn(&[Shape]) -> f64,
    with: &[Shape],
    first: Shape,
    bits: (u32, u32),
    sizes: &[(u64, u64)],
) -> (f64, Shape) {
    let at = |shape: Shape| {
        let all: Vec<Shape> = with.iter().copied().chain([shape]).collect();
        cost(&all)
    };
    let mut best = (at(first), first);
    loop {
        let before = best.1;
        for more in [true, false] {
            loop {
                let next = Shape {
                    bits: match more {
                        true => best.1.bits + 1,
                        false => best.1.bits.saturating_sub(1),
                    },
                    ..best.1
                };
                if !(bits.0..=bits.1).contains(&next.bits) || next == best.1 {
                    break;
                }
                let cycles = at(next);
                if cycles >= best.0 {
                    break;
                }
                best = (cycles, next);
            }
        }
        let sized = beside(sizes, best.1).into_iter();
        let sized = sized.map(|(entries, keys)| best.1.sized(entries, keys));
        let other = Shape {
            marked: !best.1.marked,
            ..best.1
        };
        for next in sized.chain([other]).collect::<Vec<_>>() {
            let cycles = at(next);
            if cycles < best.0 {
                best = (cycles, next);
            }
        }
        if best.1 == before {
            return best;
        }
    }
}

/// The places for what has `least` tokens or more, shaped as is cheapest, if any are
/// cheaper than none, which costs `plain`: what they cost by `cost`, and the places. They
/// are looked for from `from`, where there are such.
fn placed(
    cost: &dyn Fn(&[Shape]) -> f64,
    plain: f64,
    (least, from): (u32, &[Shape]),
) -> (f64, Vec<Shape>) {
    let first = |above: u64, bits: u32| Shape {
        above,
        bits,
        keys: 0,
        tokens: 0,
        least,
        marked: false,
    };
    let from = |tier: usize, above: u64, otherwise: Shape| match from.get(tier) {
        Some(shape) => Shape {
            above,
            least,
            ..*shape
        },
        None => otherwise,
    };
    let start = from(0, 0, first(0, 12).sized(8, 2));
    let (short, shape) = settle(cost, &[], start, (6, 24), &sizes(false));
    if short >= plain {
        return (plain, Vec::new());
    }
    let above = shape.keys * 8;
    let start = from(1, above, first(above, 8).sized(32, 16));
    let (long, other) = settle(cost, &[shape], start, (4, 12), &sizes(true));
    // A sample has few long words, and one that a text repeats costs far more than its
    // share of them: places for them are done without only where they are known to cost.
    match long <= short * CLOSE {
        true => (long, vec![shape, other]),
        false => (short, vec![shape]),
    }
}
