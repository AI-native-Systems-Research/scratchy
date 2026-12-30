// SPDX-License-Identifier: Apache-2.0
//! A grammar's tokens laid out by what each starts with, as
//! [`scratchy_tokenizer_core::search::Tokens`] reads them.

use std::collections::{BTreeSet, HashMap, HashSet};

use scratchy_tokenizer_core::search::Tokens;

use crate::HOME;
use crate::emit::Blobs;
use crate::grammar::Grammar;
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;

/// The table, where every byte is one token: elsewhere a word has no such row of tokens, or
/// has it of characters.
pub(crate) fn tokens(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    blobs: &mut Blobs,
) -> Option<String> {
    if !grammar.byte_level() {
        return None;
    }
    let made = numbers.made as usize;
    let id = |number: usize| numbers.unmap[number] as usize;
    let piece = |number: usize| &grammar.pieces[id(number)][..];
    let known: HashMap<&[u8], u32> = (0..made).map(|n| (piece(n), n as u32)).collect();
    if (0..=255u8).any(|byte| !known.contains_key(&[byte][..])) {
        return None;
    }
    let halves: Vec<(u32, u32)> = (0..made)
        .map(|number| match derived.split[id(number)] {
            Some((left, right, _)) => (numbers.of(left).into(), numbers.of(right).into()),
            None => (number as u32, number as u32),
        })
        .collect();
    // A token is numbered by when its merge is named: a half with a higher number is made
    // after it. One made of such a token is as little known, however many times over.
    let mut odd: Vec<bool> = (halves.iter().zip(0..))
        .map(|((left, right), number)| *left > number || *right > number)
        .collect();
    while (0..made).fold(false, |more, number| {
        let (left, right) = halves[number];
        let found = !odd[number] && (odd[left as usize] || odd[right as usize]);
        odd[number] |= found;
        more | found
    }) {}

    // Every start of a token: one that is a token by its number, and any other by one above
    // every token's; with what each goes on to, and the longest token each token starts with.
    let mut starts: HashMap<&[u8], u32> = HashMap::new();
    let mut steps: HashMap<u32, Vec<(u8, u32)>> = HashMap::new();
    let mut shorter: Vec<u32> = (0..made as u32).collect();
    // The starts in the order of the merges that need them: the first are those of the tokens
    // a text is full of, and are laid out together.
    let mut order = Vec::new();
    for (number, shorter) in shorter.iter_mut().enumerate() {
        let piece = piece(number);
        let mut before = known[&piece[..1]];
        for end in 2..=piece.len() {
            let start = &piece[..end];
            let next = (made + starts.len()) as u32;
            let node = match known.get(start) {
                Some(token) => *token,
                None => *starts.entry(start).or_insert(next),
            };
            let of = steps.entry(before).or_insert_with(|| {
                order.push(before);
                Vec::new()
            });
            let step = (piece[end - 1], node);
            if !of.contains(&step) {
                of.push(step);
            }
            before = node;
        }
        let tokens = (1..piece.len()).rev().map(|end| known.get(&piece[..end]));
        if let Some(token) = tokens.flatten().next() {
            *shorter = *token;
        }
    }
    let (bases, len) = bases(&order, &mut steps)?;

    let mut slots = vec![0u64; len];
    let base = |node: u32| bases.get(&node).copied().unwrap_or(LAST);
    let slot = |byte: u8, node: u32, longest: u32| {
        byte as u64 | Tokens::STEP | (base(node) as u64) << Tokens::NEXT | (longest as u64) << 32
    };
    let mut left = Vec::new();
    for byte in 0..=255u8 {
        let node = known[&[byte][..]];
        slots[byte as usize] = slot(byte, node, node);
        left.push((node, node));
    }
    while let Some((node, longest)) = left.pop() {
        for (byte, longer) in steps.get(&node).into_iter().flatten() {
            let token = (*longer as usize) < made;
            let longest = if token { *longer } else { longest };
            slots[(base(node) + *byte as u32) as usize] = slot(*byte, *longer, longest);
            left.push((*longer, longest));
        }
    }
    let sizes: Vec<u32> = (0..made)
        .map(|number| (piece(number).len() as u32) << 1 | if odd[number] { Tokens::ODD } else { 0 })
        .collect();
    let halves: Vec<u32> = halves
        .iter()
        .flat_map(|(left, right)| [*left, *right])
        .collect();
    Some(format!(
        "{HOME}::tables::Tokens {{ steps: {}, sizes: {}, shorter: {}, halves: {} }}",
        blobs.bytes(slots.iter().flat_map(|slot| slot.to_le_bytes()).collect()),
        blobs.u32s(&sizes),
        blobs.u32s(&shorter),
        blobs.u32s(&halves),
    ))
}

/// Where the steps of a start that has none are counted from, and no other's: the step of the
/// start of nothing by the byte before is there, so none is read as one of these.
const LAST: u32 = 1;

/// Where the steps of each start of `order` are counted from, and how many slots there are:
/// each slot is the step of one start alone, as no two are counted from one place.
fn bases(
    order: &[u32],
    steps: &mut HashMap<u32, Vec<(u8, u32)>>,
) -> Option<(HashMap<u32, u32>, usize)> {
    // The start of nothing goes on with every byte, from the first slot.
    let mut taken = vec![true; 256];
    let mut used: HashSet<u32> = HashSet::from([0, LAST]);
    let mut bases = HashMap::new();
    // The slots that are free before the last that is taken.
    let mut holes: BTreeSet<u32> = BTreeSet::new();
    for node in order {
        let of = steps.get_mut(node)?;
        of.sort_unstable();
        let lead = of[0].0 as u32;
        let free = |slot: u32| taken.get(slot as usize).is_none_or(|taken| !taken);
        // The first free slot its first step fits with the rest of them free as well.
        let base = (holes.iter().copied().chain(taken.len() as u32..))
            .filter(|slot| *slot >= lead)
            .map(|slot| slot - lead)
            .find(|base| {
                !used.contains(base) && of[1..].iter().all(|step| free(base + step.0 as u32))
            })?;
        if base >> Tokens::NEXT_BITS != 0 {
            return None;
        }
        used.insert(base);
        bases.insert(*node, base);
        for (byte, _) in of.iter() {
            let slot = base + *byte as u32;
            if slot as usize >= taken.len() {
                holes.extend(taken.len() as u32..slot);
                taken.resize(slot as usize + 1, false);
            }
            taken[slot as usize] = true;
            holes.remove(&slot);
        }
    }
    Some((bases, taken.len() + 256))
}
