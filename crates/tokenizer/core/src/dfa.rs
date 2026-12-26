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
    pub classes: [u8; 256],
    /// The columns of a row. The last one is the end of the text.
    pub stride: u32,
    pub start: u32,
    /// The offset of the last match state.
    pub last_match: u32,
    pub transitions: U32s,
    /// Which pattern each match state matched, by row.
    pub patterns: U32s,
}

impl Dfa {
    /// The match of the pattern at `at`, as the text's leftmost-first match from there: where it
    /// ends, and which of the patterns it is.
    #[inline]
    pub fn match_at(&self, text: &[u8], at: usize) -> Option<(usize, u32)> {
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

    /// Whether a match can start with `byte`. Where it cannot, there is nothing to walk.
    #[inline(always)]
    pub fn starts(&self, byte: u8) -> bool {
        self.transitions
            .get((self.start + self.classes[byte as usize] as u32) as usize)
            != 0
    }

    /// Which of the patterns a match state matched.
    #[inline(always)]
    pub fn pattern(&self, state: u32) -> u32 {
        self.patterns.get((state / self.stride) as usize)
    }
}
