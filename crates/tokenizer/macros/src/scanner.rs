// SPDX-License-Identifier: Apache-2.0
//! A split pattern written out as the Rust that matches it: a function per character class,
//! and for each alternative, in order, the tests and loops its syntax spells. Nothing is
//! looked up in a table of states; what runs is this code, as rustc compiles it.

use regex_syntax::hir::{Class, Hir, HirKind, Look};

/// The classes of one pattern, each written once.
#[derive(Default)]
struct Classes(Vec<Vec<(u32, u32)>>);

impl Classes {
    fn of(&mut self, class: &Class) -> Option<usize> {
        let ranges: Vec<(u32, u32)> = match class {
            Class::Unicode(class) => class
                .ranges()
                .iter()
                .map(|range| (range.start() as u32, range.end() as u32))
                .collect(),
            Class::Bytes(class) if class.is_ascii() => class
                .ranges()
                .iter()
                .map(|range| (range.start() as u32, range.end() as u32))
                .collect(),
            Class::Bytes(_) => return None,
        };
        Some(
            self.0
                .iter()
                .position(|known| *known == ranges)
                .unwrap_or_else(|| {
                    self.0.push(ranges);
                    self.0.len() - 1
                }),
        )
    }

    /// `fn c{n}(text, p) -> Option<usize>`: how many bytes the character at `p` is, if it is of
    /// the class.
    fn functions(&self, home: &str) -> String {
        let mut functions = String::new();
        for (name, ranges) in self.0.iter().enumerate() {
            let ascii: Vec<String> = ranges
                .iter()
                .filter(|(start, _)| *start < 0x80)
                .map(|(start, end)| format!("{start}..={}", (*end).min(0x7F)))
                .collect();
            let ascii = match ascii.is_empty() {
                true => "false".to_string(),
                false => format!("matches!(byte, {})", ascii.join(" | ")),
            };
            let other: Vec<String> = ranges
                .iter()
                .filter(|(_, end)| *end >= 0x80)
                .map(|(start, end)| format!("({}, {end})", (*start).max(0x80)))
                .collect();
            let other = match other.is_empty() {
                true => "None".to_string(),
                false => format!(
                    "{{
                        static OTHER: [(u32, u32); {}] = [{}];
                        let (character, wide) = {home}::character(text, p);
                        if {home}::among(&OTHER, character) {{ Some(wide) }} else {{ None }}
                    }}",
                    other.len(),
                    other.join(", "),
                ),
            };
            functions += &format!(
                "#[inline(always)]
                fn c{name}(text: &[u8], p: usize) -> Option<usize> {{
                    let byte = *text.get(p)?;
                    if byte < 0x80 {{
                        return if {ascii} {{ Some(1) }} else {{ None }};
                    }}
                    {other}
                }}
                "
            );
        }
        functions
    }
}

fn bare(mut node: &Hir) -> &Hir {
    while let HirKind::Capture(capture) = node.kind() {
        node = &capture.sub;
    }
    node
}

/// An expression that is where a match of `node` and then of `then` ends, if `node` matches at
/// `p`. `then` is an expression of the same kind, of the `p` the match of `node` ends at.
fn matcher(node: &Hir, then: &str, classes: &mut Classes, home: &str) -> Option<String> {
    Some(match bare(node).kind() {
        HirKind::Empty => then.to_string(),
        HirKind::Literal(literal) => format!(
            "if text[p..].starts_with(&{:?}) {{ let p = p + {}; {then} }} else {{ None }}",
            literal.0,
            literal.0.len(),
        ),
        HirKind::Class(class) => format!(
            "match c{}(text, p) {{ Some(wide) => {{ let p = p + wide; {then} }} None => None }}",
            classes.of(class)?,
        ),
        HirKind::Look(Look::End) => format!("if p == text.len() {{ {then} }} else {{ None }}"),
        HirKind::Look(_) => return None,
        HirKind::Concat(nodes) => {
            let mut rest = then.to_string();
            for node in nodes.iter().rev() {
                rest = matcher(node, &rest, classes, home)?;
            }
            rest
        }
        HirKind::Alternation(nodes) => {
            let mut tries = "None".to_string();
            for node in nodes.iter().rev() {
                let one = matcher(node, "then(p)", classes, home)?;
                tries = format!("match {{ {one} }} {{ Some(end) => Some(end), None => {tries} }}");
            }
            format!("{{ let then = |p: usize| -> Option<usize> {{ {then} }}; {tries} }}")
        }
        HirKind::Repetition(repeat) if repeat.greedy => {
            let (least, most) = (repeat.min, repeat.max.unwrap_or(u32::MAX));
            match bare(&repeat.sub).kind() {
                // As many of the class as there are, and then fewer, until what follows
                // matches.
                HirKind::Class(class) => format!(
                    "{{
                        let then = |p: usize| -> Option<usize> {{ {then} }};
                        let (mut p, mut found) = (p, 0u32);
                        while found < {most} && let Some(wide) = c{}(text, p) {{
                            p += wide;
                            found += 1;
                        }}
                        loop {{
                            if found < {least} {{ break None; }}
                            if let Some(end) = then(p) {{ break Some(end); }}
                            if found == {least} {{ break None; }}
                            p = {home}::before(text, p);
                            found -= 1;
                        }}
                    }}",
                    classes.of(class)?,
                ),
                _ if (least, most) == (0, 1) => {
                    let one = matcher(&repeat.sub, "then(p)", classes, home)?;
                    format!(
                        "{{
                            let then = |p: usize| -> Option<usize> {{ {then} }};
                            match {{ {one} }} {{ Some(end) => Some(end), None => then(p) }}
                        }}"
                    )
                }
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// The bytes a match of `node` can start with, as a bit each of 128 for ASCII and one more
/// (bit 128) for any other byte, and whether it can match nothing.
fn first(node: &Hir) -> ([u128; 2], bool) {
    let none = ([0; 2], false);
    let either = |a: [u128; 2], b: [u128; 2]| [a[0] | b[0], a[1] | b[1]];
    match bare(node).kind() {
        HirKind::Empty | HirKind::Look(_) => ([0; 2], true),
        HirKind::Literal(literal) => match literal.0.first() {
            Some(byte @ ..0x80) => ([1 << byte, 0], false),
            Some(_) => ([0, 1], false),
            None => ([0; 2], true),
        },
        HirKind::Class(Class::Unicode(class)) => {
            let mut bytes = [0u128; 2];
            for range in class.ranges() {
                for byte in range.start() as u32..=(range.end() as u32).min(0x7F) {
                    bytes[0] |= 1 << byte;
                }
                bytes[1] |= (range.end() as u32 >= 0x80) as u128;
            }
            (bytes, false)
        }
        HirKind::Class(Class::Bytes(class)) => {
            let mut bytes = [0u128; 2];
            for range in class.ranges() {
                for byte in range.start()..=range.end().min(0x7F) {
                    bytes[0] |= 1 << byte;
                }
                bytes[1] |= (range.end() >= 0x80) as u128;
            }
            (bytes, false)
        }
        HirKind::Concat(nodes) => {
            let mut bytes = [0; 2];
            for node in nodes {
                let (more, nothing) = first(node);
                bytes = either(bytes, more);
                if !nothing {
                    return (bytes, false);
                }
            }
            (bytes, true)
        }
        HirKind::Alternation(nodes) => nodes
            .iter()
            .map(first)
            .fold(none, |all, one| (either(all.0, one.0), all.1 || one.1)),
        HirKind::Repetition(repeat) => {
            let (bytes, nothing) = first(&repeat.sub);
            (bytes, nothing || repeat.min == 0)
        }
        HirKind::Capture(_) => none,
    }
}

/// The body of `fn scan(text: &[u8], at: usize) -> Option<usize>` for the alternatives of a
/// pattern, the first that matches at `at` being the match, or `None` if the pattern has
/// syntax this does not write out.
///
/// The byte at `at` decides which alternatives are tried: those that can start with it, which
/// is known here and is not for rustc to find out.
pub fn scan(patterns: &[String], gives_back: &[bool], home: &str) -> Option<String> {
    let mut classes = Classes::default();
    let mut tries = Vec::new();
    for (pattern, gives_back) in patterns.iter().zip(gives_back) {
        let node = regex_syntax::ParserBuilder::new()
            .build()
            .parse(pattern)
            .ok()?;
        let end = match gives_back {
            true => format!("{home}::before(text, end)"),
            false => "end".to_string(),
        };
        let code = format!(
            "if let Some(end) = {{ let p = at; {} }} {{ return Some({end}); }}\n",
            matcher(&node, "Some(p)", &mut classes, home)?,
        );
        let (bytes, nothing) = first(&node);
        // What can match nothing is tried whatever the byte is.
        tries.push((code, if nothing { [u128::MAX; 2] } else { bytes }));
    }
    // The bytes that the same alternatives can start with are one arm.
    let which = |byte: usize| -> Vec<usize> {
        let (half, bit) = (byte / 128, byte % 128);
        (0..tries.len())
            .filter(|at| tries[*at].1[half] >> bit & 1 == 1)
            .collect()
    };
    let mut arms: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for byte in 0..=128 {
        let tried = which(byte);
        match arms.iter_mut().find(|arm| arm.0 == tried) {
            Some(arm) => arm.1.push(byte),
            None => arms.push((tried, vec![byte])),
        }
    }
    let mut body = String::new();
    for (tried, bytes) in arms {
        let bytes: Vec<String> = bytes
            .iter()
            .map(|byte| {
                if *byte == 128 {
                    "0x80..".to_string()
                } else {
                    byte.to_string()
                }
            })
            .collect();
        let tried: String = tried.iter().map(|at| tries[*at].0.as_str()).collect();
        body += &format!("{} => {{ {tried} }}\n", bytes.join(" | "));
    }
    Some(format!(
        "{}\nmatch *text.get(at)? {{ {body} }}\nNone",
        classes.functions(home)
    ))
}

/// The ASCII bytes of a class, a bit each.
fn ascii(class: &Class) -> u128 {
    first(&Hir::class(class.clone())).0[0]
}

/// `node` as a class repeated `least` to `most` times, greedily.
fn repeated(node: &Hir) -> Option<(u128, u32, u32)> {
    match bare(node).kind() {
        HirKind::Class(class) => Some((ascii(class), 1, 1)),
        HirKind::Literal(literal) if literal.0.len() == 1 && literal.0[0] < 0x80 => {
            Some((1 << literal.0[0], 1, 1))
        }
        HirKind::Repetition(repeat) if repeat.greedy => {
            let (class, 1, 1) = repeated(&repeat.sub)? else {
                return None;
            };
            Some((class, repeat.min, repeat.max.unwrap_or(u32::MAX)))
        }
        _ => None,
    }
}

/// `node` as classes repeated, one after another.
fn sequence(node: &Hir) -> Option<Vec<(u128, u32, u32)>> {
    match bare(node).kind() {
        HirKind::Concat(nodes) => nodes.iter().map(repeated).collect(),
        _ => Some(vec![repeated(node)?]),
    }
}

/// An expression that is whether the byte `b` has its bit in `class`.
fn member(class: u128) -> String {
    let mut ranges = Vec::new();
    let mut byte = 0u32;
    while byte < 128 {
        if class >> byte & 1 == 0 {
            byte += 1;
            continue;
        }
        let start = byte;
        while byte < 128 && class >> byte & 1 == 1 {
            byte += 1;
        }
        ranges.push(format!("(b.wrapping_sub({start}) <= {})", byte - 1 - start));
    }
    match ranges.is_empty() {
        true => "false".to_string(),
        false => ranges.join(" | "),
    }
}

/// The body of `fn stream(text: &[u8], from: usize, give: G) -> usize`: the matches of a
/// pattern from `from`, where one starts, sixty-four bytes at a time for as long as the text is
/// ASCII, and the start of the last one found, whose end is not. `give(word, base, starts)`
/// is called for each block: matches end at each byte after `base` that has its bit in
/// `starts`, the first of them having started at `word`.
///
/// Every start in a block is said by the bytes around it, all sixty-four at once, and a block
/// waits on the one before it for a few bits only. `None` for a pattern that is not of the
/// shape written out here:
///
/// ```text
/// literals | P?L+ | N{1,k} | ' '?O+T* | W*T+ | W+(?!\S) | W+
/// ```
///
/// with letters `L`, digits `N`, white space `W`, line ends `T` among it, everything else `O`,
/// and `P` anything but a line end, a letter or a digit.
pub fn stream(patterns: &[String], gives_back: &[bool]) -> Option<String> {
    let parse = |pattern: &String| {
        regex_syntax::ParserBuilder::new()
            .build()
            .parse(pattern)
            .ok()
    };
    let [lits, word, digits, other, lines, to_end, but_one, space] = patterns else {
        return None;
    };
    if gives_back != [false, false, false, false, false, false, true, false] {
        return None;
    }
    let all = u128::MAX;
    let [(p, 0, 1), (l, 1, u32::MAX)] = sequence(&parse(word)?)?[..] else {
        return None;
    };
    let [(n, 1, cap)] = sequence(&parse(digits)?)?[..] else {
        return None;
    };
    let [(sp, 0, 1), (o, 1, u32::MAX), (t, 0, u32::MAX)] = sequence(&parse(other)?)?[..] else {
        return None;
    };
    let [(w, 0, u32::MAX), (nl, 1, u32::MAX)] = sequence(&parse(lines)?)?[..] else {
        return None;
    };
    let shapes = (to_end == r"\s+\z" && but_one == r"\s+\s")
        && sequence(&parse(space)?)? == [(w, 1, u32::MAX)]
        && sequence(&parse(but_one)?)? == [(w, 1, u32::MAX), (w, 1, 1)];
    let apart = l & n == 0 && l & w == 0 && n & w == 0 && o == !(l | n | w);
    let fits =
        shapes && apart && nl & !w == 0 && t == nl && p == all & !(nl | l | n) && sp == 1 << b' ';
    if !fits {
        return None;
    }
    // What each character that is not ASCII is: one of the others (0), a letter (1), a digit
    // (2) or white space (3). Two bits each, in blocks of 256 characters, each different
    // block written once.
    let ranges = |node: Option<&Hir>| -> Option<Vec<(u32, u32)>> {
        let mut node = bare(node?);
        if let HirKind::Repetition(repeat) = node.kind() {
            node = bare(&repeat.sub);
        }
        match node.kind() {
            HirKind::Class(Class::Unicode(class)) => Some(
                class
                    .ranges()
                    .iter()
                    .map(|range| (range.start() as u32, range.end() as u32))
                    .collect(),
            ),
            _ => None,
        }
    };
    let (word_hir, digits_hir, space_hir) = (parse(word)?, parse(digits)?, parse(space)?);
    let letters = match bare(&word_hir).kind() {
        HirKind::Concat(nodes) => ranges(nodes.get(1)),
        _ => None,
    };
    let mut kinds = vec![0u8; 0x11_0000];
    let each = [
        (1, letters?),
        (2, ranges(Some(&digits_hir))?),
        (3, ranges(Some(&space_hir))?),
    ];
    for (kind, ranges) in each {
        for (start, end) in ranges {
            kinds[start as usize..=end as usize].fill(kind);
        }
    }
    let (mut kind_at, mut kind_blocks) = (Vec::new(), Vec::<Vec<u8>>::new());
    for block in kinds.chunks(256) {
        let packed: Vec<u8> = block
            .chunks(4)
            .map(|four| four.iter().rev().fold(0, |byte, kind| byte << 2 | kind))
            .collect();
        let at = kind_blocks
            .iter()
            .position(|known| *known == packed)
            .unwrap_or_else(|| {
                kind_blocks.push(packed);
                kind_blocks.len() - 1
            });
        kind_at.extend_from_slice(&(at as u16).to_le_bytes());
    }
    let written = |bytes: &[u8]| -> String {
        let escaped: String = bytes.iter().map(|byte| format!("\\x{byte:02x}")).collect();
        format!("b\"{escaped}\"")
    };
    // What a character is by its first two bytes alone, where every character that starts
    // with them is the same: 4 where they are not.
    let mut kind_quick = vec![4u8; 4096];
    for lead in 0xC2..=0xF4u32 {
        for second in 0..64u32 {
            let (start, count) = match lead {
                0xF0.. => ((lead & 0x07) << 18 | second << 12, 4096),
                0xE0.. => ((lead & 0x0F) << 12 | second << 6, 64),
                _ => ((lead & 0x1F) << 6 | second, 1),
            };
            let Some(all) = kinds.get(start as usize..(start + count) as usize) else {
                continue;
            };
            if all.iter().all(|kind| *kind == all[0]) {
                kind_quick[((lead & 0x3F) << 6 | second) as usize] = all[0];
            }
        }
    }
    // The first bytes whose characters are all of one kind, each kind's as a test of a byte:
    // those are told apart sixty-four at a time, with no table.
    let uniform: Vec<String> = (0..4u8)
        .map(|kind| {
            let is = |lead: u32| {
                (0xC2..=0xF4).contains(&lead)
                    && kind_quick[((lead & 0x3F) << 6) as usize..][..64]
                        .iter()
                        .all(|quick| *quick == kind)
            };
            let tests: Vec<String> = (0xC2..=0xF5u32)
                .filter(|lead| is(*lead) && !is(lead - 1))
                .map(|start| {
                    let span = (start..).take_while(|lead| is(*lead)).count() - 1;
                    format!("b.wrapping_sub({start}) <= {span}")
                })
                .collect();
            match tests.is_empty() {
                true => "false".to_string(),
                false => tests.join(" || "),
            }
        })
        .collect();
    let kind_quick = written(&kind_quick);
    // What each character of fewer than four bytes is, a byte each.
    let kind_low = written(&kinds[..0x1_0000]);
    let (kind_at, kind_blocks) = (written(&kind_at), written(&kind_blocks.concat()));
    // The literals, in the order they are tried: a first byte among the others, then letters.
    let lits = regex_syntax::hir::literal::Extractor::new().extract(&parse(lits)?);
    let lits: Vec<&[u8]> = lits.literals()?.iter().map(|lit| lit.as_bytes()).collect();
    let lead = *lits.first()?.first()?;
    let spelled = lits.iter().all(|lit| {
        (2..=3).contains(&lit.len())
            && lit[0] == lead
            && (lit[1..]
                .iter()
                .all(|byte| *byte < 0x80 && l >> byte & 1 == 1)
                || std::str::from_utf8(&lit[1..]).is_ok_and(|rest| {
                    rest.chars().count() == 1 && rest.chars().all(|c| kinds[c as usize] == 1)
                }))
    });
    if !spelled || lead >= 0x80 || o >> lead & 1 == 0 {
        return None;
    }
    let tries: String = lits
        .iter()
        .map(|lit| {
            format!(
                "if rest.starts_with(&{:?}) {{ {} }} else ",
                &lit[1..],
                lit.len()
            )
        })
        .collect();
    let groups = match cap {
        1 => "let groups = n & !cont;".to_string(),
        u32::MAX => "let groups = n & !after(n, was.n);".to_string(),
        _ => {
            let full: Vec<String> = (0..=cap).map(|back| format!("(n << {back})")).collect();
            format!(
                "let full = {};
                let mut groups = n & !after(n, was.n);
                if n & cont == 0 {{
                    // A run that came in from the block before goes on counting from there.
                    let next = ({cap} - digits) % {cap};
                    if was.n && next < n.trailing_ones() {{
                        groups |= 1 << next;
                    }}
                    loop {{
                        let more = (groups << {cap}) & full & !groups;
                        if more == 0 {{ break; }}
                        groups |= more;
                    }}
                    if n >> 63 == 1 {{
                        digits = (1 + groups.leading_zeros()) % {cap};
                    }}
                }} else {{
                    // Digits of several bytes: they are counted one at a time.
                    let (run_starts, mut leads) = (groups, n & !cont);
                    let mut count = if was.n {{ digits }} else {{ 0 }};
                    groups = 0;
                    while leads != 0 {{
                        let bit = leads & leads.wrapping_neg();
                        if run_starts & bit != 0 {{
                            count = 0;
                        }}
                        if count == 0 {{
                            groups |= bit;
                        }}
                        count = (count + 1) % {cap};
                        leads &= leads - 1;
                    }}
                    if n >> 63 == 1 {{
                        digits = count;
                    }}
                }}",
                full.join(" & "),
            )
        }
    };
    Some(format!(
        "#[inline(always)]
        fn masks(block: &[u8; 64]) -> [u64; 8] {{
            let (mut l, mut n, mut w) = ([0u8; 64], [0u8; 64], [0u8; 64]);
            let (mut nl, mut sp, mut lead) = ([0u8; 64], [0u8; 64], [0u8; 64]);
            let mut other = [0u8; 64];
            for at in 0..64 {{
                let b = block[at];
                l[at] = ({l}) as u8;
                n[at] = ({n}) as u8;
                w[at] = ({w}) as u8;
                nl[at] = ({nl}) as u8;
                sp[at] = (b == 32) as u8;
                lead[at] = (b == {lead}) as u8;
                other[at] = b >> 7;
            }}
            [bits(&l), bits(&n), bits(&w), bits(&nl), bits(&sp), bits(&lead), bits(&other), 0]
        }}
        static KIND_AT: &[u8] = {kind_at};
        static KINDS: &[u8] = {kind_blocks};
        static KIND_QUICK: &[u8; 4096] = {kind_quick};
        static KIND_LOW: &[u8; 0x1_0000] = {kind_low};
        /// What the character `cp`, which is not ASCII, is: one of the others (0), a letter
        /// (1), a digit (2) or white space (3).
        #[inline(always)]
        fn kind(cp: u32) -> u8 {{
            let at = (cp >> 8) as usize * 2;
            let half = |at: usize| KIND_AT.get(at).map_or(0, |byte| *byte as usize);
            let block = half(at) | half(at + 1) << 8;
            KINDS.get(block * 64 + (cp as usize >> 2 & 63)).map_or(0, |byte| *byte >> ((cp & 3) * 2) & 3)
        }}
        /// The masks of the block at `base`, which has bytes that are not ASCII: each
        /// character of them is told apart, every byte of it being what the character is,
        /// and every byte of one after its first is marked, last.
        #[inline(never)]
        fn wide(text: &[u8], base: usize, block: &[u8; 64], masks: &mut [u64; 8]) {{
            let mut cont = [0u8; 64];
            for at in 0..64 {{
                cont[at] = (block[at] & 0xC0 == 0x80) as u8;
            }}
            let cont = bits(&cont);
            // The character that starts at `start`, by what it is.
            let kind_at = |start: usize| -> usize {{
                let next = |at: usize| text.get(start + at).map_or(0, |byte| *byte as u32 & 0x3F);
                let lead = text.get(start).map_or(0, |byte| *byte as u32);
                kind(match lead {{
                    0xF0.. => (lead & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3),
                    0xE0.. => (lead & 0x0F) << 12 | next(1) << 6 | next(2),
                    _ => (lead & 0x1F) << 6 | next(1),
                }}) as usize
            }};
            // Where each kind of character starts: none waits on the one before it.
            let mut first = [0u64; 4];
            let mut leads = masks[6] & !cont;
            if leads.count_ones() > 8 {{
                // Many of them: first those whose first byte alone says what they are, all
                // sixty-four bytes at once.
                let mut same = [[0u8; 64]; 4];
                for at in 0..64 {{
                    let b = block[at];
                    same[0][at] = ({same0}) as u8;
                    same[1][at] = ({same1}) as u8;
                    same[2][at] = ({same2}) as u8;
                    same[3][at] = ({same3}) as u8;
                }}
                first = [bits(&same[0]), bits(&same[1]), bits(&same[2]), bits(&same[3])];
                leads &= !(first[0] | first[1] | first[2] | first[3]);
            }}
            while leads != 0 {{
                let at = leads.trailing_zeros() as usize;
                leads &= leads - 1;
                // Its first two bytes say what most are.
                let second = text.get(base + at + 1).map_or(0, |byte| *byte as usize & 0x3F);
                let quick = KIND_QUICK[(block[at] as usize & 0x3F) << 6 | second] as usize;
                let kind = if quick < 4 {{
                    quick
                }} else if block[at] < 0xF0 {{
                    // One of three bytes is looked up as the character it is.
                    let third = text.get(base + at + 2).map_or(0, |byte| *byte as usize & 0x3F);
                    KIND_LOW[(block[at] as usize & 0x0F) << 12 | second << 6 | third] as usize
                }} else {{
                    kind_at(base + at)
                }};
                // Each kept apart, so that none waits on a store of the one before.
                first[1] |= ((kind == 1) as u64) << at;
                first[2] |= ((kind == 2) as u64) << at;
                first[3] |= ((kind == 3) as u64) << at;
            }}
            // One that started in the block before is told of at the first byte here.
            let mut came = [0u64; 4];
            if cont & 1 == 1 {{
                let mut start = base;
                while start > 0 && text[start] & 0xC0 == 0x80 {{
                    start -= 1;
                }}
                came[kind_at(start)] = 1;
            }}
            // Each goes on through the bytes after its first, found by carrying past them.
            let spread = |kind: usize| {{
                let sum = cont.wrapping_add((first[kind] << 1 | came[kind]) & cont);
                first[kind] | cont & !sum
            }};
            masks[0] |= spread(1);
            masks[1] |= spread(2);
            masks[2] |= spread(3);
            masks[6] = 0;
            masks[7] = cont;
        }}
        let masks_at = |base: usize| {{
            let block = text.get(base..)?.first_chunk::<64>()?;
            let mut masks = masks(block);
            if masks[6] != 0 {{
                wide(text, base, block, &mut masks);
            }}
            Some(masks)
        }};
        /// The last byte of the block before: which of these it was.
        #[derive(Clone, Copy, Default)]
        struct Was {{ l: bool, n: bool, w: bool, nl: bool, sp: bool, o: bool, o_start: bool }}
        #[inline(always)]
        fn after(bits: u64, was: bool) -> u64 {{ bits << 1 | was as u64 }}

        let (mut word, mut base) = (from, from);
        let Some(mut block) = masks_at(base) else {{ return from }};
        let mut was = Was::default();
        // How many digits the block before left in a match, whether it ended in the line
        // ends after a run of others, and the starts it found past its end.
        let (mut digits, mut in_tail, mut found_ahead) = (0u32, false, 0u64);
        // Whether the block before ended in a character that started a run of others.
        let mut joining = false;
        let mut first = 1u64;
        loop {{
            let ahead = masks_at(base + 64);
            let [l, n, w, nl, sp, lead, other, cont] = block;
            // The block is the last one read if what comes after it does not say how its
            // own white space ends: no block, one that is not ASCII, one of white space only.
            let last_block = other != 0 || ahead.is_none_or(|[_, _, w, _, _, _, other, _]| other != 0 || w == u64::MAX);
            // It is read up to its first byte that is not ASCII.
            let ascii = other.trailing_zeros();
            let read = 1u64.checked_shl(ascii).map_or(u64::MAX, |bit| bit - 1);
            let (l, n, w, nl, sp, lead) = (l & read, n & read, w & read, nl & read, sp & read, lead & read);
            let cont = cont & read;
            let o = !(l | n | w) & read;
            // What the next block starts with: white space, and a line end in that.
            let (w_ahead, nl_ahead) = match ahead {{
                Some([_, _, w, nl, ..]) if !last_block => {{
                    let run = 1u64.checked_shl(w.trailing_ones()).map_or(u64::MAX, |bit| bit - 1);
                    (w & 1, (w & 1 == 1 && nl & run != 0) as u64)
                }}
                _ => (0, 0),
            }};
            // A run of others starts a match, unless a space before it does.
            let o_start = o & !after(o, was.o) & !after(sp, was.sp);
            // So does a run of letters, unless the one character before it does.
            // That character may be of several bytes: the byte after its last is found by
            // carrying past the others of it.
            let inject = after(o_start, was.o_start) | joining as u64;
            let (carried, joins_on) = (inject & cont).overflowing_add(cont);
            let after_one = (inject | carried) & !cont;
            let l_start = l & !after(l, was.l) & !after(w & !nl, was.w && !was.nl) & !after_one;
            {groups}
            // The line ends right after a run of others are its match's, and the next starts
            // after them.
            let (carried, over) = nl.overflowing_add(after(o, was.o) & nl);
            let (carried, over_too) = carried.overflowing_add(in_tail as u64);
            let (tail, after_tail) = (nl & !carried, carried & !nl);
            // White space is a match to its last line end, then all but its last character, and
            // then that character, alone or the first of what follows.
            let to_line_end = {{
                let (from, run) = (nl.reverse_bits(), w.reverse_bits());
                let through = (from & run).wrapping_add(run).wrapping_add(nl_ahead);
                ((through ^ run) | from).reverse_bits() & w
            }};
            let after_line_end = after(nl, was.nl) & w & !nl & !(to_line_end >> 1 | nl_ahead << 63);
            // That character starts at its first byte, which is found from its last by
            // carrying back past the others of it; one that ends in the next block is told
            // of here, by what comes after it there.
            let last = w & !nl & !(w >> 1 | w_ahead << 63);
            let last = {{
                let (last, cont) = (last.reverse_bits(), cont.reverse_bits());
                ((last & cont).wrapping_add(cont) & !cont | last & !cont).reverse_bits()
            }};
            let ends_ahead = ahead.filter(|_| !last_block).is_some_and(|[_, _, w, _, _, _, _, cont]| {{
                cont & 1 == 1 && 1u64.checked_shl(cont.trailing_ones()).is_none_or(|bit| w & bit == 0)
            }});
            let last = last | ((ends_ahead && w >> 63 == 1) as u64) << (63 - cont.leading_ones().min(63));
            let mut starts = groups | l_start | o_start | (w & !after(w, was.w)) | after_line_end | last;
            starts = starts & !tail | after_tail | found_ahead;
            found_ahead = 0;
            // What white space is last of what is read is not known to its end, in the last
            // block.
            let mut sure = ascii - w.checked_shl(64 - ascii).map_or(0, u64::leading_ones);
            // A literal where a match starts is that match, and the next starts after it.
            let mut literals = lead & o_start;
            while literals != 0 {{
                let at = literals.trailing_zeros();
                literals &= literals - 1;
                if last_block && at + 3 >= ascii {{
                    sure = sure.min(at + 1);
                    break;
                }}
                let rest = &text[base + at as usize + 1..];
                let long: u32 = {tries}{{ 0 }};
                if long != 0 {{
                    match 1u64.checked_shl(at + long) {{
                        Some(bit) => starts |= bit,
                        None => found_ahead |= 1 << (at + long - 64),
                    }}
                }}
            }}
            if last_block {{
                starts &= 1u64.checked_shl(sure).map_or(u64::MAX, |bit| bit - 1);
            }}
            starts &= !first;
            give(word, base, starts);
            if starts != 0 {{
                word = base + 63 - starts.leading_zeros() as usize;
            }}
            let Some(ahead) = ahead.filter(|_| !last_block) else {{ return word }};
            was = Was {{
                l: l >> 63 == 1,
                n: n >> 63 == 1,
                w: w >> 63 == 1,
                nl: nl >> 63 == 1,
                sp: sp >> 63 == 1,
                o: o >> 63 == 1,
                o_start: o_start >> 63 == 1,
            }};
            in_tail = over | over_too;
            joining = joins_on;
            (first, base, block) = (0, base + 64, ahead);
        }}",
        l = member(l),
        kind_at = kind_at,
        kind_quick = kind_quick,
        kind_low = kind_low,
        same0 = uniform[0],
        same1 = uniform[1],
        same2 = uniform[2],
        same3 = uniform[3],
        kind_blocks = kind_blocks,
        n = member(n),
        w = member(w),
        nl = member(nl),
    ))
}
