// SPDX-License-Identifier: Apache-2.0
//! Merging in lanes: a word of few symbols is merged with nothing moved, and with no loop
//! in a merge.
//!
//! The analysis is of the program's bounds. A word of no more bytes than there are lanes
//! has no more symbols than that, one for a byte or for more of them, so where each symbol
//! is, what it and the next make, and which of them are left all fit in an array of so
//! many lanes and one register. A symbol that a merge took is then a bit that is no longer
//! set, and the neighbours of one that is left are the next bits set to either side: what
//! came after need not move up. What two symbols make has fewer bits than a lane, and with
//! the place in the bits below it the least lane is the merge named first, of equals the
//! leftmost, and where it is: so it is found by an operation or two for all the lanes,
//! however many are left. And of the two pairs a merge leaves one half of is the token it
//! made, which no pair in the grid has, so each is asked after in one place, and the one
//! that is not there, at the word's start or its end, is asked after all the same and
//! taken to make nothing.
//!
//! The rewrite merges the words of so many bytes or fewer so, and the others as before.
//! It may tell words of several lengths apart, each merged in as few lanes as it needs.
//! Which lengths is a different program for each, and [`crate::cost`] says which is taken,
//! the program as it was among them.

use crate::ir::{
    Build, Expr, Given, LEN, Life, Odds, Program, Stmt, Var, c, highest, load, lowest, read,
    select, var,
};
use crate::lower::{Merging, Spelled};
use crate::maps::NONE;
use crate::passes::number::Numbers;

/// The numbers of lanes there may be: the symbols that are left are the bits of a register,
/// and their places the low bits of a lane.
pub const LANES: [usize; 4] = [8, 16, 32, 64];

/// Merges a word of at most `count` bytes, whose first symbols `spelled` writes.
fn merge(
    b: &mut Build,
    merging: &Merging,
    (spelled, spelling): (&Spelled, &Stmt),
    count: usize,
) -> Option<()> {
    let places = count.trailing_zeros() as u64;
    let symbols = b.array("the word's symbols, in lanes", 4, Life::Lanes(count));
    let makes = b.array("what each symbol and the next make", 4, Life::Lanes(count));
    b.push(Stmt::Fill(symbols, 0));
    b.push(Stmt::Fill(makes, NONE));
    // The word is spelled as it was, to the lanes.
    let own = b.apart(&[Stmt::Set(spelled.count, c(0)), spelling.clone()]);
    let Some(Stmt::Set(symbol, _)) = own.first() else {
        unreachable!("it was the first")
    };
    let symbol: Var = *symbol;
    b.copy(&own, &mut |b, stmt| match stmt {
        Stmt::Store(array, index, value) if *array == spelled.symbols => {
            b.store(symbols, index.clone(), value.clone());
            true
        }
        _ => false,
    });
    b.each(c(1), var(symbol), |b, i| {
        let before = i.clone() - c(1);
        let (left, right) = (read(symbols, before.clone()), read(symbols, i.clone()));
        let made = merging.pairs.get(b, left, right);
        b.store(makes, before.clone(), (made << c(places)) | before);
    });
    // As many bits as there are symbols.
    let all = c(!0) >> (c(64) - var(symbol));
    let left = b.local(select(var(symbol).is(c(0)), c(0), all));
    let mut written = Some(());
    b.repeat(|b| {
        let least = b.local(Expr::Least(makes));
        // Nothing is made by a pair that makes nothing, wherever it is.
        let none = (NONE << places) & NONE;
        b.leave_if(least.clone().lt(c(none)).not().odds(Odds::Merged(symbol)));
        let place = b.local(least.clone() & c(count as u64 - 1));
        let made = b.local(least >> c(places));
        // The symbol after it is the one that is gone.
        let after = b.local(left.clone() & (c(!1) << place.clone()));
        let gone = b.local(lowest(after.clone()));
        let after = b.local(after.clone() & (after - c(1)));
        let before = b.local(left.clone() & ((c(1) << place.clone()) - c(1)));
        b.set(&left, left.clone() ^ (c(1) << gone.clone()));
        b.store(symbols, place.clone(), made.clone());
        let behind = b.local(highest(before.clone()));
        let next = read(symbols, lowest(after.clone()));
        let last = read(symbols, behind.clone());
        let asked = [
            merging.pairs.made(b, (made.clone(), next), after.not()),
            merging.pairs.made(b, (last, made), before.clone().not()),
        ];
        let [Some(on), Some(back)] = asked else {
            written = None;
            return;
        };
        b.store(makes, gone, c(NONE));
        // Where there is no symbol before, the lane is the one written after it.
        b.store(makes, behind.clone(), (back << c(places)) | behind);
        b.store(makes, place.clone(), (on << c(places)) | place);
    });
    b.repeat(|b| {
        b.leave_if(left.clone().not().odds(Odds::Tokens));
        let token = load(merging.unmap, read(symbols, lowest(left.clone())));
        b.push(Stmt::Emit(token));
        b.set(&left, left.clone() & (left.clone() - c(1)));
    });
    written
}

/// `program` with the words of no more bytes than one of `counts`, which are in order,
/// merged in as many lanes, where it gives a word of bytes its symbols and what they make
/// fits a lane.
pub fn lanes(
    program: &Program,
    merging: &Merging,
    numbers: &Numbers,
    counts: &[usize],
) -> Option<Program> {
    let spelled = merging.spelled.as_ref()?;
    let most = counts.last()?;
    if (numbers.made as u64) >= NONE >> most.trailing_zeros() || !merging.pairs.parted() {
        return None;
    }
    let body = program.body.clone();
    let mut b = Build::on(program.clone());
    let mut written = None;
    b.copy(&body, &mut |b, stmt| match stmt {
        Stmt::Scope(name, inner) if *name == merging.block => {
            let spelling = inner
                .iter()
                .find(|stmt| matches!(stmt, Stmt::Scope(name, _) if *name == spelled.block));
            let Some(spelling) = spelling else {
                return false;
            };
            b.again(*name, |b| {
                written = tiers(b, merging, (spelled, spelling), inner, counts);
            });
            true
        }
        _ => false,
    });
    written.map(|()| b.finish())
}

/// Merges a word in as many lanes as the first of `counts` that is no fewer than its bytes,
/// and as `otherwise` where none is.
fn tiers(
    b: &mut Build,
    merging: &Merging,
    spelled: (&Spelled, &Stmt),
    otherwise: &[Stmt],
    counts: &[usize],
) -> Option<()> {
    let [count, more @ ..] = counts else {
        b.copy(otherwise, &mut |_, _| false);
        return Some(());
    };
    let bytes = *count as u32;
    let few = var(LEN).lt(c(*count as u64 + 1)).odds(Odds::Within(bytes));
    let (mut short, mut long) = (None, None);
    b.either(
        few,
        |b| {
            b.given(Given::Shorter(bytes + 1), |b| {
                short = merge(b, merging, spelled, *count);
            });
        },
        |b| {
            b.given(Given::Longer(bytes + 1), |b| {
                long = tiers(b, merging, spelled, otherwise, more);
            });
        },
    );
    short.and(long)
}
