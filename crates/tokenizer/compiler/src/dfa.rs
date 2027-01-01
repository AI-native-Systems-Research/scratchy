// SPDX-License-Identifier: Apache-2.0
//! A pattern compiled to the table `scratchy_tokenizer_core::dfa::Dfa` walks.

use std::collections::HashMap;

use regex_automata::dfa::{Automaton, StartKind, dense};
use regex_automata::util::primitives::StateID;
use regex_automata::util::{start, syntax};
use regex_automata::{Anchored, MatchKind};

use crate::emit::set;
use crate::stages::Fail;

pub(crate) struct Table {
    pub(crate) classes: [u8; 256],
    pub(crate) stride: u32,
    pub(crate) start: u32,
    pub(crate) last_match: u32,
    pub(crate) transitions: Vec<u32>,
    pub(crate) patterns: Vec<u32>,
}

/// The automaton of `patterns` tried in order at one place in a text: the first that matches
/// there is the match, as the alternatives of one pattern are.
pub(crate) fn compile(patterns: &[String]) -> Result<Table, Fail> {
    let dfa = dense::Builder::new()
        .configure(
            dense::Config::new()
                .start_kind(StartKind::Anchored)
                .match_kind(MatchKind::LeftmostFirst)
                .accelerate(false)
                .minimize(true),
        )
        .syntax(syntax::Config::new().unicode(true).utf8(true))
        .build_many(patterns)
        .map_err(|e| format!("a pattern does not compile to an automaton: {e}"))?;

    // The walker starts every search in one state. A pattern that looks behind (`^`, `\b`) starts
    // in a state that depends on the byte before, which this table has no room for.
    let start_after = |byte| {
        dfa.start_state(
            &start::Config::new()
                .anchored(Anchored::Yes)
                .look_behind(byte),
        )
        .map_err(|e| format!("a pattern has no anchored start: {e}"))
    };
    let start = start_after(None)?;
    for byte in [b'a', b' ', b'\n', b'\r', b'0', 0xFF] {
        if start_after(Some(byte))? != start {
            return Err("a pattern that looks behind it (`^`, `\\b`) is not supported".into());
        }
    }

    let classes = dfa.byte_classes();
    let stride = classes.alphabet_len();
    let mut representative = vec![None; stride - 1];
    let mut class_of = [0u8; 256];
    for byte in 0..=255u8 {
        class_of[byte as usize] = classes.get(byte);
        representative[classes.get(byte) as usize].get_or_insert(byte);
    }

    // Every state the start reaches, each with its row of next states.
    let mut index: HashMap<StateID, usize> = HashMap::from([(start, 0)]);
    let mut states = vec![start];
    let mut rows: Vec<Vec<StateID>> = Vec::new();
    while rows.len() < states.len() {
        let state = states[rows.len()];
        if dfa.is_quit_state(state) {
            return Err("a pattern with a Unicode word boundary is not supported".into());
        }
        let mut row: Vec<StateID> = representative
            .iter()
            .map(|byte| dfa.next_state(state, byte.expect("every class has a byte")))
            .collect();
        row.push(dfa.next_eoi_state(state));
        for next in &row {
            if !index.contains_key(next) {
                index.insert(*next, states.len());
                states.push(*next);
            }
        }
        rows.push(row);
    }

    // Rows in the walker's order: the dead state, the match states, the rest.
    let dead = |s: &StateID| dfa.is_dead_state(*s);
    let matches = |s: &StateID| dfa.is_match_state(*s);
    let mut order: Vec<usize> = Vec::new();
    order.extend((0..states.len()).filter(|i| matches(&states[*i])));
    let match_states = order.len();
    order.extend((0..states.len()).filter(|i| !matches(&states[*i]) && !dead(&states[*i])));
    // Row 0 is dead whether or not the pattern can die.
    let mut row_of = vec![0usize; states.len()];
    for (row, state) in order.iter().enumerate() {
        row_of[*state] = row + 1;
    }
    let offset = |state: &StateID| (row_of[index[state]] * stride) as u32;

    let mut transitions = vec![0u32; stride];
    let mut patterns = vec![0u32];
    for state in &order {
        transitions.extend(rows[*state].iter().map(offset));
        if matches(&states[*state]) {
            patterns.push(dfa.match_pattern(states[*state], 0).as_u32());
        }
    }
    Ok(Table {
        classes: class_of,
        stride: stride as u32,
        start: offset(&start),
        last_match: (match_states * stride) as u32,
        transitions,
        patterns,
    })
}

/// [`Table::transitions`] for a text split into one match after another without stopping:
/// `scratchy_tokenizer_core::pre::SplitRegex::words`.
pub(crate) struct Words {
    pub(crate) table: Vec<u32>,
    /// The table's own start and last match state: its rows are not all where the automaton's
    /// are.
    pub(crate) start: u32,
    pub(crate) last_match: u32,
    /// By the row of each match state, a bit each: its match gives back its last character.
    pub(crate) gives_back: Vec<u8>,
    /// The offsets of the copied rows, by what entering one says of the match before
    /// ([`words`]).
    pub(crate) starts_from: u32,
    pub(crate) one_back_from: u32,
    pub(crate) back_from: u32,
    pub(crate) ended_from: u32,
    pub(crate) careful_from: u32,
}

/// An entry of [`Words::table`] before the rows have their places: a state, or a copied row
/// by the set it is in and which row of the set it is.
#[derive(Clone, Copy, PartialEq)]
enum Entry {
    State(u32),
    Starts(usize),
    OneBack(usize),
    Back(usize),
    Ended(usize),
    Careful(usize),
}

/// The automaton as [`Words`].
///
/// A match state that nothing leads on from is where a match ends for certain: the byte that
/// enters it is the first of the next match, so the entry that would enter it instead goes
/// where the start goes on that byte. That a match ended there has to be seen in the entry
/// without work on it, so it goes to a copy of that state's row, and the copies come after the
/// automaton's own rows.
///
/// The walk never ends, so that a walk begun on a guess further on in the text always has
/// something to do: wherever a match ends or the automaton dies, the entry goes to a copy of
/// the row the start goes to on that byte (of the start's own row, if the byte starts no
/// match). There are sets of copies, for what the entry says of the match before:
/// - from `starts_from`: it ended before this byte.
/// - from `one_back_from`: it ended one byte before this byte (below).
/// - from `back_from`: it ended before this byte, and gives back its last character.
/// - from `ended_from`: it ended before this byte, which starts no match.
/// - from `careful_from`: the automaton died here. The match ended where a match state was
///   last entered, or there is none.
///
/// A match that gives back its last character leaves the walk a character behind: the next
/// match starts at that character, which the walk has passed. Where the character is one
/// ASCII byte, the walk need not go back. The state such a match ends from is split by the
/// byte that entered it, so that it knows the character it gives back; and from each of its
/// parts, the entry of a byte that ends the match goes to a copy of the row the automaton is
/// in after it reads that character and this byte from its start. That is the set from
/// `one_back_from`. It is done only where it changes nothing else: the state is not one a
/// match starts in (the match is longer than the character it gives back), and the two bytes
/// read from the start end no match themselves.
pub(crate) fn words(table: &Table, gives_back: &[bool]) -> Words {
    let stride = table.stride as usize;
    let is_match = |state: u32| state != 0 && state <= table.last_match;
    let row = |state: u32| &table.transitions[state as usize..state as usize + stride];
    // The states a match starts in, the start itself first, and which of them each class of
    // byte starts one in.
    let mut starts = vec![table.start];
    let start_of: Vec<Option<usize>> = (0..stride - 1)
        .map(|class| {
            let state = table.transitions[table.start as usize + class];
            (state != 0 && !is_match(state)).then(|| {
                starts
                    .iter()
                    .position(|start| *start == state)
                    .unwrap_or_else(|| {
                        starts.push(state);
                        starts.len() - 1
                    })
            })
        })
        .collect();

    let mut entries: Vec<Entry> = table
        .transitions
        .iter()
        .copied()
        .enumerate()
        .map(|(at, next)| {
            let class = at % stride;
            if class == stride - 1 {
                return Entry::State(next);
            }
            let copy = start_of[class].unwrap_or(0);
            let ends_for_certain = is_match(next) && row(next).iter().all(|after| *after == 0);
            if next == 0 {
                Entry::Careful(copy)
            } else if !ends_for_certain {
                Entry::State(next)
            } else if gives_back[table.patterns[next as usize / stride] as usize] {
                Entry::Back(copy)
            } else if start_of[class].is_some() {
                Entry::Starts(copy)
            } else {
                Entry::Ended(copy)
            }
        })
        .collect();

    // The states to split, each with a class of byte that enters it.
    let ascii = |class: usize| {
        let mut bytes = (0..256usize).filter(|byte| table.classes[*byte] as usize == class);
        bytes.clone().next().is_some() && bytes.all(|byte| byte < 0x80)
    };
    let own = entries.len();
    let mut parts: Vec<(u32, usize)> = Vec::new();
    for state in (0..own).step_by(stride) {
        let row = &entries[state..state + stride - 1];
        let gives = row.iter().any(|entry| matches!(entry, Entry::Back(_)));
        if !gives || starts.contains(&(state as u32)) {
            continue;
        }
        for class in (0..stride - 1).filter(|class| ascii(*class)) {
            let entered = (class..own)
                .step_by(stride)
                .any(|at| entries[at] == Entry::State(state as u32));
            let read =
                matches!(entries[table.start as usize + class], Entry::State(next) if next != 0);
            if entered && read {
                parts.push((state as u32, class));
            }
        }
    }
    for (state, _) in &parts {
        entries.extend_from_within(*state as usize..*state as usize + stride);
    }
    for (at, entry) in entries.iter_mut().enumerate() {
        if let Entry::State(next) = *entry
            && let Some(part) = parts.iter().position(|part| *part == (next, at % stride))
        {
            *entry = Entry::State((own + part * stride) as u32);
        }
    }
    // The rows the automaton is in after a character given back and the byte after it.
    let mut after: Vec<u32> = Vec::new();
    for (part, (_, given)) in parts.iter().enumerate() {
        let Entry::State(first) = entries[table.start as usize + given] else {
            continue;
        };
        for class in 0..stride - 1 {
            let at = own + part * stride + class;
            if matches!(entries[at], Entry::Back(_))
                && let Entry::State(then) = entries[first as usize + class]
                && then != 0
            {
                let row = after
                    .iter()
                    .position(|row| *row == then)
                    .unwrap_or_else(|| {
                        after.push(then);
                        after.len() - 1
                    });
                entries[at] = Entry::OneBack(row);
            }
        }
    }

    // The rows in their places: the automaton's match states come first, and a part of one
    // is a match state as it is, of the same pattern, so it goes with them.
    let part_of = |row: usize| row.checked_sub(own / stride).map(|part| parts[part].0);
    let last = table.last_match as usize / stride;
    let split = |matches: bool| {
        (own / stride..entries.len() / stride)
            .filter(move |row| part_of(*row).is_some_and(is_match) == matches)
    };
    let mut order: Vec<usize> = (0..=last).chain(split(true)).collect();
    let last_match = ((order.len() - 1) * stride) as u32;
    let mut back = vec![0u8; order.len().div_ceil(8)];
    for (place, row) in order.iter().enumerate().skip(1) {
        let state = part_of(*row).map_or(*row, |state| state as usize / stride);
        if gives_back[table.patterns[state] as usize] {
            set(&mut back, place as u32);
        }
    }
    order.extend((last + 1..own / stride).chain(split(false)));
    let mut place = vec![0u32; order.len()];
    for (new, old) in order.iter().enumerate() {
        place[*old] = (new * stride) as u32;
    }
    let moved = |state: u32| place[state as usize / stride];

    let copies = (starts.len() * stride) as u32;
    let starts_from = entries.len() as u32;
    let one_back_from = starts_from + copies;
    let back_from = one_back_from + (after.len() * stride) as u32;
    let (ended_from, careful_from) = (back_from + copies, back_from + 2 * copies);
    let mut words: Vec<u32> = order
        .iter()
        .flat_map(|row| &entries[row * stride..(row + 1) * stride])
        .map(|entry| match *entry {
            Entry::State(state) => moved(state),
            Entry::Starts(copy) => starts_from + (copy * stride) as u32,
            Entry::OneBack(row) => one_back_from + (row * stride) as u32,
            Entry::Back(copy) => back_from + (copy * stride) as u32,
            Entry::Ended(copy) => ended_from + (copy * stride) as u32,
            Entry::Careful(copy) => careful_from + (copy * stride) as u32,
        })
        .collect();
    let copied = |words: &mut Vec<u32>, rows: &[u32]| {
        for state in rows {
            let state = moved(*state) as usize;
            words.extend_from_within(state..state + stride);
        }
    };
    copied(&mut words, &starts);
    copied(&mut words, &after);
    for _ in 0..3 {
        copied(&mut words, &starts);
    }
    Words {
        table: words,
        start: moved(table.start),
        last_match,
        gives_back: back,
        starts_from,
        one_back_from,
        back_from,
        ended_from,
        careful_from,
    }
}

/// The alternatives of a pattern: its text between the `|`s that no group or class holds.
pub(crate) fn alternatives(pattern: &str) -> Vec<String> {
    let (mut depth, mut in_class, mut escaped) = (0usize, false, false);
    let mut parts = vec![String::new()];
    for character in pattern.chars() {
        let part = parts.last_mut().expect("there is always a part");
        if escaped {
            escaped = false;
        } else {
            match character {
                '\\' => escaped = true,
                '[' => in_class = true,
                ']' => in_class = false,
                '(' if !in_class => depth += 1,
                ')' if !in_class => depth = depth.saturating_sub(1),
                '|' if !in_class && depth == 0 => {
                    parts.push(String::new());
                    continue;
                }
                _ => {}
            }
        }
        part.push(character);
    }
    parts
}

/// Whether matches of `pattern`, one after another, leave none of any text out: some alternative
/// matches each character there is on its own, and so matches wherever that character is.
pub(crate) fn leaves_nothing_out(pattern: &str) -> Result<bool, Fail> {
    let (patterns, gives_back) = split_patterns(pattern);
    // One that looks at what is after it may not match there.
    let alone: Vec<String> = (patterns.into_iter().zip(gives_back))
        .filter(|(pattern, back)| !back && !pattern.ends_with(r"\z"))
        .map(|(pattern, _)| pattern)
        .collect();
    let table = compile(&alone)?;
    let to = |state: u32, column: u32| table.transitions[(state + column) as usize];
    Ok(('\0'..=char::MAX).all(|character| {
        let read = (character.encode_utf8(&mut [0; 4]).bytes()).fold(table.start, |state, byte| {
            to(state, table.classes[byte as usize].into())
        });
        (1..=table.last_match).contains(&to(read, table.stride - 1))
    }))
}

/// A split pattern as the patterns [`compile`] takes, and which of them give back their last
/// character.
///
/// These patterns are written for engines with look-ahead, and use one: `\s+(?!\S)`, whitespace
/// up to but not including the space before a word. An automaton cannot look ahead, but it can
/// read the character and give it back: the alternative is `\s+\z` (whitespace to the end of the
/// text, where there is nothing to look at) or else `\s+\s` less its last character.
pub(crate) fn split_patterns(pattern: &str) -> (Vec<String>, Vec<bool>) {
    let mut patterns = Vec::new();
    let mut gives_back = Vec::new();
    for alternative in alternatives(pattern) {
        if alternative == r"\s+(?!\S)" {
            patterns.extend([r"\s+\z".to_string(), r"\s+\s".to_string()]);
            gives_back.extend([false, true]);
        } else {
            patterns.push(alternative);
            gives_back.push(false);
        }
    }
    (patterns, gives_back)
}
