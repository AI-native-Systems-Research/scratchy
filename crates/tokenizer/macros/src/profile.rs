// SPDX-License-Identifier: Apache-2.0
//! A profile: a sample of the text a tokenizer will be given, split into words as the
//! `tokenizer.json` splits it, for [`crate::text::Text::measured`] to read.

use serde_json::Value;

use crate::dfa::{self, Table};
use crate::stages::{flag, kind};

/// The words of `sample`, as the `pre_tokenizer` that is `stanza` gives them.
pub fn words<'t>(stanza: &Value, sample: &'t str) -> Result<Vec<&'t str>, String> {
    split(stanza, vec![sample])
}

fn split<'t>(stanza: &Value, pieces: Vec<&'t str>) -> Result<Vec<&'t str>, String> {
    if stanza.is_null() {
        return Ok(pieces);
    }
    let behavior = stanza["behavior"].as_str().unwrap_or("Isolated");
    match kind(stanza) {
        "Sequence" => (stanza["pretokenizers"].as_array().into_iter().flatten())
            .try_fold(pieces, |pieces, stage| split(stage, pieces)),
        "Split" => match (&stanza["pattern"]["String"], &stanza["pattern"]["Regex"]) {
            (Value::String(on), _) if !on.is_empty() => Ok(pieces
                .into_iter()
                .flat_map(|piece| literal(piece, on, behavior))
                .collect()),
            (_, Value::String(pattern)) => regex(pattern, pieces),
            _ => Ok(pieces),
        },
        "ByteLevel" if flag(stanza, "use_regex") => regex(bitcannon::regexes::GPT2, pieces),
        "Digits" if flag(stanza, "individual_digits") => Ok(pieces
            .into_iter()
            .flat_map(|piece| matches(piece, digit))
            .collect()),
        _ => Ok(pieces),
    }
}

/// `piece` as what is matched and what is between, each a word: `at` says how many bytes
/// of what it is given, from its start, are a match.
fn matches<'t>(piece: &'t str, at: impl Fn(&'t str) -> usize) -> Vec<&'t str> {
    let mut words = Vec::new();
    let (mut from, mut place) = (0, 0);
    while place < piece.len() {
        let matched = at(&piece[place..]);
        if matched == 0 {
            place += piece[place..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        if from < place {
            words.push(&piece[from..place]);
        }
        words.push(&piece[place..place + matched]);
        place += matched;
        from = place;
    }
    if from < piece.len() {
        words.push(&piece[from..]);
    }
    words
}

fn digit(text: &str) -> usize {
    let first = text.chars().next().filter(|c| c.is_numeric());
    first.map_or(0, char::len_utf8)
}

fn literal<'t>(piece: &'t str, on: &str, behavior: &str) -> Vec<&'t str> {
    let isolated = matches(
        piece,
        |text| if text.starts_with(on) { on.len() } else { 0 },
    );
    match behavior {
        "Removed" => isolated.into_iter().filter(|word| *word != on).collect(),
        "MergedWithPrevious" => {
            // What is split on ends the word before it.
            let mut words: Vec<&str> = Vec::new();
            let mut from = 0;
            for word in isolated {
                let start = word.as_ptr().addr() - piece.as_ptr().addr();
                if word == on {
                    words.push(&piece[from..start + word.len()]);
                    from = start + word.len();
                }
            }
            if from < piece.len() {
                words.push(&piece[from..]);
            }
            words
        }
        _ => isolated,
    }
}

fn regex<'t>(pattern: &str, pieces: Vec<&'t str>) -> Result<Vec<&'t str>, String> {
    let (patterns, gives_back) = dfa::split_patterns(pattern);
    let table = dfa::compile(&patterns)?;
    let at = |text: &str| {
        let Some((end, pattern)) = match_at(&table, text.as_bytes()) else {
            return 0;
        };
        // A pattern that reads one character to see what is ahead gives it back.
        match gives_back[pattern as usize] {
            true => text[..end]
                .char_indices()
                .next_back()
                .map_or(0, |(at, _)| at),
            false => end,
        }
    };
    Ok(pieces
        .into_iter()
        .flat_map(|piece| matches(piece, at))
        .collect())
}

/// The match of the automaton at the start of `text`: where it ends, and which of the
/// patterns it is.
fn match_at(table: &Table, text: &[u8]) -> Option<(usize, u32)> {
    let next = |state: u32, column: u32| table.transitions[(state + column) as usize];
    let mut state = table.start;
    let mut found = None;
    for (offset, byte) in text.iter().enumerate() {
        state = next(state, table.classes[*byte as usize] as u32);
        if state <= table.last_match {
            if state == 0 {
                break;
            }
            found = Some((offset, state));
        }
    }
    if state != 0 {
        state = next(state, table.stride - 1);
        if state != 0 && state <= table.last_match {
            found = Some((text.len(), state));
        }
    }
    found.map(|(end, state)| (end, table.patterns[(state / table.stride) as usize]))
}
