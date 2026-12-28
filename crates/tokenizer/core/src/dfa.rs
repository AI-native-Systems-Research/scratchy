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

pub struct Dfa {
    /// Which column a byte reads.
    classes: [u8; 256],
    /// The columns of a row. The last one is the end of the text.
    stride: u32,
    start: u32,
    /// The offset of the last match state.
    last_match: u32,
    transitions: U32s,
    /// Which pattern each match state matched, by row.
    patterns: U32s,
}

impl Dfa {
    /// The automaton of `transitions`, whose rows are `STRIDE` columns, that starts in the state at
    /// `START`, and whose last match state is the one at `LAST_MATCH`.
    pub const fn of<const STRIDE: u32, const START: u32, const LAST_MATCH: u32>(
        classes: [u8; 256],
        transitions: U32s,
        patterns: U32s,
    ) -> Self {
        Self {
            classes,
            stride: STRIDE,
            start: START,
            last_match: LAST_MATCH,
            transitions,
            patterns,
        }
    }

    /// The match of the pattern at `at`, as the text's leftmost-first match from there: where it
    /// ends, and which of the patterns it is.
    #[inline]
    pub(crate) fn match_at(&self, text: &[u8], at: usize) -> Option<(usize, u32)> {
        let mut state = self.start;
        let mut found = None;
        for (offset, byte) in text[at..].iter().enumerate() {
            state = self
                .transitions
                .get((state + self.classes[*byte as usize] as u32) as usize);
            if state <= self.last_match {
                if state == 0 {
                    break;
                }
                found = Some((at + offset, state));
            }
        }
        if state != 0 {
            state = self.transitions.get((state + self.stride - 1) as usize);
            if state != 0 && state <= self.last_match {
                found = Some((text.len(), state));
            }
        }
        found.map(|(end, state)| (end, self.pattern(state)))
    }

    /// The row of the state at `state`.
    #[inline(always)]
    pub(crate) fn row(&self, state: u32) -> usize {
        (state / self.stride) as usize
    }

    /// Which of the patterns a match state matched.
    #[inline(always)]
    fn pattern(&self, state: u32) -> u32 {
        self.patterns.get(self.row(state))
    }
}
