// SPDX-License-Identifier: Apache-2.0
//! A grammar written out as the type that is it: its facts and its tables, each a constant.
//!
//! Nothing is chosen here. How a table is laid out is said by what reads it,
//! [`scratchy_tokenizer_core::keyed`], and a key is put where that looks for it.

use std::collections::HashMap;

use scratchy_tokenizer_core::data::EMPTY;
use scratchy_tokenizer_core::keyed::{
    Characters, Joins, MIX, NUMBER, Once, Pairs, Words, character, mix, mix_more,
};

use crate::HOME;
use crate::emit::{Blobs, set};
use crate::grammar::Grammar;
use crate::passes::derive::Derived;
use crate::passes::number::Numbers;
use crate::passes::prove;
use crate::passes::whole;
use crate::scripts;
use crate::stages::Fail;
use crate::steps;

/// The item that is `grammar`, a type named `Grammar`.
pub fn grammar(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    blobs: &mut Blobs,
) -> Result<String, Fail> {
    if grammar.ids >= 1 << NUMBER {
        return Err(format!("a vocabulary of {} tokens", grammar.ids).into());
    }
    let atoms: HashMap<&[u8], u32> = (0..grammar.ids)
        .filter(|id| derived.atoms[*id])
        .map(|id| (&grammar.pieces[id][..], numbers.of(id as u32)))
        .collect();
    let bytes: Vec<u32> = (0..=255u8)
        .map(|byte| atoms.get(&[byte][..]).copied().unwrap_or(EMPTY))
        .collect();
    let others = match grammar.byte_level {
        true => "Bytes".to_string(),
        false => {
            let stand_in = |byte| numbers.of(grammar.id_of(&format!("<0x{byte:02X}>")));
            let spelled = grammar.byte_fallback.then(|| {
                let tokens: Vec<u32> = (0..256).map(stand_in).collect();
                blobs.u32s(&tokens)
            });
            format!(
                "Unknown {{ spelled: {}, token: {}, fused: {} }}",
                option(spelled),
                numbers.of(grammar.unk),
                grammar.fuse_unk
            )
        }
    };
    let joins = prove::joins(grammar, derived).map(|proved| joins(&proved, blobs));
    let (types, body) = scripts::kinds(grammar, derived, blobs);
    Ok(format!(
        "{types}
        pub struct Grammar;
        impl {HOME}::model::Grammar for Grammar {{
            type Alphabet = {HOME}::model::{alphabet};
            const IGNORE_MERGES: bool = {ignore_merges};
            const WORDS: {HOME}::tables::Words = {words};
            const BYTES: {HOME}::tables::U32s = {bytes};
            const CHARACTERS: {HOME}::tables::Characters = {characters};
            const OTHERS: {HOME}::model::Others = {HOME}::model::Others::{others};
            const PAIRS: {HOME}::tables::Pairs = {pairs};
            const TOKENS: ::core::option::Option<{HOME}::tables::Tokens> = {tokens};
            const JOINS: ::core::option::Option<{HOME}::tables::Joins> = {joins};
            const IDS: {HOME}::tables::U32s = {ids};
            const WHOLE: bool = {whole};
            #[inline(always)]
            fn script<E: {HOME}::model::Each>(lead: [u8; 2], each: E) -> E::Out {{
                {body}
            }}
        }}
        ",
        alphabet = if grammar.byte_level { "Bytes" } else { "Text" },
        ignore_merges = grammar.ignore_merges,
        words = words(grammar, derived, blobs)?,
        bytes = blobs.u32s(&bytes),
        characters = characters(grammar, derived, numbers, blobs),
        pairs = pairs(derived, numbers, blobs)?,
        tokens = option(steps::tokens(grammar, derived, numbers, blobs)),
        joins = option(joins),
        ids = blobs.u32s(&numbers.unmap),
        whole = !grammar.splits,
    ))
}

pub fn option(value: Option<String>) -> String {
    match value {
        Some(value) => format!("::core::option::Option::Some({value})"),
        None => "::core::option::Option::None".to_string(),
    }
}

/// The table of `keys`, each what it mixes to, which no other does, and its slot.
///
/// The buckets of most keys are given their turns first, while most slots are free. There are
/// as few slots as hold the keys, and more buckets, and then more slots, only where some
/// bucket has no turn that gives its keys slots of their own.
fn once<const SLOT: usize>(keys: &[(u64, [u64; SLOT])], blobs: &mut Blobs) -> Result<String, Fail> {
    const FREE: u32 = u32::MAX;
    /// How many keys a bucket has, where they are spread evenly.
    const BUCKET: usize = 4;
    if keys.is_empty() {
        return Ok(format!("{HOME}::tables::Once::NONE"));
    }
    let seated = |buckets: u32, bits: u32| {
        let mut within: Vec<Vec<u32>> = vec![Vec::new(); 1 << buckets];
        for (key, (mixed, _)) in keys.iter().enumerate() {
            within[Once::bucket(*mixed, buckets)].push(key as u32);
        }
        let mut order: Vec<usize> = (0..within.len()).collect();
        order.sort_by_key(|bucket| std::cmp::Reverse(within[*bucket].len()));
        let mut slots = vec![FREE; 1 << bits];
        let mut turns = vec![0u16; 1 << buckets];
        let mut places = Vec::new();
        for bucket in order {
            let turn = (0..=u8::MAX).find(|turn| {
                places.clear();
                within[bucket].iter().all(|key| {
                    let place = Once::slot(keys[*key as usize].0, *turn, bits);
                    let free = slots[place] == FREE && !places.contains(&place);
                    places.push(place);
                    free
                })
            })?;
            turns[bucket] = turn as u16;
            for (key, place) in within[bucket].iter().zip(&places) {
                slots[*place] = *key;
                turns[bucket] |= 1 << (8 + Once::mark(keys[*key as usize].0, buckets));
            }
        }
        Some((turns, slots, buckets, bits))
    };
    let least = |count: usize| count.next_power_of_two().trailing_zeros().max(1);
    let (buckets, bits) = (least(keys.len().div_ceil(BUCKET)), least(keys.len()));
    let (turns, slots, buckets, bits) = (0..8)
        .flat_map(|more| (0..3).map(move |fewer| (buckets + fewer, bits + more)))
        .find_map(|(buckets, bits)| seated(buckets, bits))
        .ok_or("two keys that mix to one")?;
    let turns = turns.iter().flat_map(|turn| turn.to_le_bytes()).collect();
    // A free slot is every bit set, which is no key's.
    let slots = slots.iter().flat_map(|key| match keys.get(*key as usize) {
        Some((_, slot)) => *slot,
        None => [u64::MAX; SLOT],
    });
    let slots = slots.flat_map(|part| part.to_le_bytes()).collect();
    Ok(format!(
        "{HOME}::tables::Once {{ turns: {}, slots: {}, buckets: {buckets}, bits: {bits} }}",
        blobs.bytes(turns),
        blobs.bytes(slots)
    ))
}

/// The bytes of a word eight at a time, with zeros after its last.
fn eights(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes.chunks(8).map(|chunk| {
        let mut eight = [0u8; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        u64::from_le_bytes(eight)
    })
}

/// What a word mixes to, as the model works it out.
fn mixed(word: &[u8], by: u64) -> u64 {
    let mut eights = eights(word);
    let (first, second) = (eights.next().unwrap_or(0), eights.next().unwrap_or(0));
    (eights.zip((16..).step_by(8))).fold(
        mix(first, second, by) ^ word.len() as u64,
        |mixed, (eight, at)| mix_more(mixed, eight, at),
    )
}

/// The words that are one token: those whose text merges into it; and, where the grammar
/// looks a word up before it merges it, every other token, which is marked as only a whole
/// word's.
fn words(grammar: &Grammar, derived: &Derived, blobs: &mut Blobs) -> Result<String, Fail> {
    let merges = |id: usize| derived.atoms[id] || derived.split[id].is_some();
    let all: Vec<(usize, &[u8])> = (0..grammar.ids)
        .filter(|id| merges(*id) || grammar.ignore_merges && grammar.insertable[*id])
        .map(|id| (id, &grammar.pieces[id][..]))
        .filter(|(_, piece)| !piece.is_empty())
        .collect();
    let apart = |by: &u64| {
        let mut all: Vec<u64> = all.iter().map(|(_, piece)| mixed(piece, *by)).collect();
        all.sort_unstable();
        all.windows(2).all(|two| two[0] != two[1])
    };
    let turns = 1..u64::from(u64::BITS);
    let multipliers = (3..64).step_by(2).map(|odd| MIX.wrapping_mul(odd));
    let by = (turns.chain(multipliers).find(apart)).ok_or("two tokens of one text")?;
    let kept = |id: usize, piece: &[u8]| {
        let id = id as u64 | if merges(id) { 0 } else { Words::WHOLE as u64 };
        piece.len() as u64 | id << 32
    };
    let (mut short, mut long) = (Vec::new(), Vec::new());
    let mut starts = vec![0u32; grammar.ids];
    let (mut pool, mut longest) = (Vec::new(), 0);
    for (id, piece) in all {
        let (mixed, kept) = (mixed(piece, by), kept(id, piece));
        if piece.len() <= 16 {
            let mut eights = eights(piece);
            let mut eight = || eights.next().unwrap_or(0);
            short.push((mixed, [eight(), eight(), kept, 0]));
        } else {
            starts[id] = pool.len() as u32;
            pool.extend_from_slice(piece);
            longest = longest.max(piece.len());
            long.push((mixed, [mixed, kept]));
        }
    }
    Ok(format!(
        "{HOME}::tables::Words {{ by: {by}, short: {}, long: {}, longest: {longest}, \
         starts: {}, pool: {} }}",
        once(&short, blobs)?,
        once(&long, blobs)?,
        blobs.u32s(&starts),
        blobs.bytes(pool),
    ))
}

fn pairs(derived: &Derived, numbers: &Numbers, blobs: &mut Blobs) -> Result<String, Fail> {
    let mut grid = vec![EMPTY; (Pairs::SIDE * Pairs::SIDE) as usize];
    let mut apart = Vec::new();
    for (id, split) in derived.split.iter().enumerate() {
        let Some((left, right, _)) = *split else {
            continue;
        };
        let (left, right, made) = (numbers.of(left), numbers.of(right), numbers.of(id as u32));
        if (left | right) < Pairs::SIDE {
            grid[(left * Pairs::SIDE + right) as usize] = made;
        } else {
            let slot = Pairs::pair(left, right) | (made as u64) << (2 * NUMBER);
            apart.push((Pairs::mixed(left, right), [slot]));
        }
    }
    Ok(format!(
        "{HOME}::tables::Pairs {{ grid: {}, slots: {} }}",
        blobs.u32s(&grid),
        once(&apart, blobs)?
    ))
}

fn characters(
    grammar: &Grammar,
    derived: &Derived,
    numbers: &Numbers,
    blobs: &mut Blobs,
) -> String {
    let mut found: Vec<(u32, u32, whole::Bytes)> = match grammar.byte_level {
        true => (whole::whole(grammar, derived, numbers).into_iter())
            .map(|(character, (token, after))| (character as u32, token, after))
            .collect(),
        false => (0..grammar.ids)
            .filter(|id| derived.atoms[*id] && grammar.pieces[*id].len() > 1)
            .map(|id| {
                let token = numbers.of(id as u32);
                (character(&grammar.pieces[id]).0, token, Default::default())
            })
            .collect(),
    };
    found.sort_unstable();
    let size = 1usize << Characters::BLOCK;
    let highest = found
        .last()
        .map_or(0, |(character, ..)| *character as usize);
    let mut blocks = vec![0u32; highest / size + 1];
    let mut tokens = vec![EMPTY; size];
    let mut sets = vec![whole::Bytes::default()];
    for (character, token, after) in found {
        let set = match sets.iter().position(|set| *set == after) {
            Some(set) => set,
            // A character for which there is no set left is its bytes, as any may be.
            None if sets.len() == (1 << (u32::BITS - NUMBER)) - 1 => continue,
            None => {
                sets.push(after);
                sets.len() - 1
            }
        };
        let block = &mut blocks[character as usize / size];
        if *block == 0 {
            *block = (tokens.len() / size) as u32;
            tokens.resize(tokens.len() + size, EMPTY);
        }
        tokens[*block as usize * size + character as usize % size] = token | (set as u32) << NUMBER;
    }
    let after = sets.iter().flatten().flat_map(|bits| bits.to_le_bytes());
    format!(
        "{HOME}::tables::Characters {{ blocks: {}, tokens: {}, after: {} }}",
        blobs.u32s(&blocks),
        blobs.u32s(&tokens),
        blobs.bytes(after.collect())
    )
}

fn joins(proved: &prove::Joins, blobs: &mut Blobs) -> String {
    /// How many bits there are for each pair, at least: a sixteenth of the pairs that do not
    /// join are then read as ones that do.
    const APART: usize = 16;
    let mut ascii = vec![0u8; 1 << 11];
    for before in 0..0x80u8 {
        for after in 0..0x80u8 {
            if proved.joined(&[before], &[after]) {
                set(&mut ascii, (before as u32) << 7 | after as u32);
            }
        }
    }
    // A character that may be no symbol of its own joins whatever is beside it.
    let mut bytes = vec![0u8; 1 << 13];
    let firm = |byte: u8| match byte {
        ..0x80 => proved.firm[byte as usize],
        _ => proved.wide_firm,
    };
    for before in 0..=255u8 {
        for after in 0..=255u8 {
            if proved.bytes.contains(&(before, after)) || !firm(before) || !firm(after) {
                set(&mut bytes, (before as u32) << 8 | after as u32);
            }
        }
    }
    let wide = |two: &&(u32, u32)| two.0 >= 0x80 || two.1 >= 0x80;
    let count = proved.pairs.iter().filter(wide).count();
    let bits = (count * APART).next_power_of_two().max(8);
    let mut pairs = vec![0u8; bits / 8];
    for (before, after) in proved.pairs.iter().filter(wide) {
        set(&mut pairs, Joins::spread(*before, *after, bits));
    }
    format!(
        "{HOME}::tables::Joins {{ ascii: {}, bytes: {}, pairs: {} }}",
        blobs.bits(&ascii),
        blobs.bits(&bytes),
        blobs.bits(&pairs)
    )
}
