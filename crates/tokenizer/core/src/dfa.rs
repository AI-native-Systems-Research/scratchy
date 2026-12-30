// SPDX-License-Identifier: Apache-2.0
//! A regular expression as the table it compiles to.
//!
//! The macro compiles a pattern to a deterministic automaton and writes its transitions out; this
//! walks them. There is no regex engine in the program, and nothing to compile when it starts.
//!
//! The table is `regex-automata`'s dense automaton, renumbered: a row per state, a column per
//! class of bytes plus one for the end of the text. A state is its row's offset in the table.
//! Offset 0 is the dead state; the match states come next, up to `last_match`. As in
//! `regex-automata`, a match is reported one transition late: entering a match state on a byte
//! says the match ended before that byte.

use crate::data::U32s;
use crate::units::At;

/// The automaton of some patterns.
///
/// A row is `STRIDE` columns, of which the last is the end of the text; `START` is the state the
/// automaton starts in, and `LAST_MATCH` the last match state. A table in which either is no row
/// does not compile.
pub struct Dfa<const STRIDE: u32, const START: u32, const LAST_MATCH: u32> {
    /// Which column a byte reads.
    classes: [u8; 256],
    transitions: U32s,
    /// Which pattern each match state matched, by row.
    patterns: U32s,
}

/// A search for one of some patterns.
pub trait Search {
    /// The match of the pattern at `at`, as the text's leftmost-first match from there: where it
    /// ends, and which of the patterns it is.
    fn match_at(&self, text: &[u8], at: At) -> Option<(At, usize)>;
}

impl<const STRIDE: u32, const START: u32, const LAST_MATCH: u32> Dfa<STRIDE, START, LAST_MATCH> {
    pub const fn of(classes: [u8; 256], transitions: U32s, patterns: U32s) -> Self {
        const {
            assert!(START.is_multiple_of(STRIDE), "the start is no row");
            assert!(
                LAST_MATCH.is_multiple_of(STRIDE),
                "the last match is no row"
            );
        }
        Self {
            classes,
            transitions,
            patterns,
        }
    }
}

impl<const STRIDE: u32, const START: u32, const LAST_MATCH: u32> Search
    for Dfa<STRIDE, START, LAST_MATCH>
{
    #[inline]
    fn match_at(&self, text: &[u8], at: At) -> Option<(At, usize)> {
        let at = usize::from(at);
        let mut state = START;
        let mut found = None;
        for (offset, byte) in text[at..].iter().enumerate() {
            state = self
                .transitions
                .get((state + self.classes[*byte as usize] as u32) as usize);
            if state <= LAST_MATCH {
                if state == 0 {
                    break;
                }
                found = Some((at + offset, state));
            }
        }
        if state != 0 {
            state = self.transitions.get((state + STRIDE - 1) as usize);
            if state != 0 && state <= LAST_MATCH {
                found = Some((text.len(), state));
            }
        }
        found.map(|(end, state)| {
            let pattern = self.patterns.get((state / STRIDE) as usize);
            (end.into(), pattern as usize)
        })
    }
}
