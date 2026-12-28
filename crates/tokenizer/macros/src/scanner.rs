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

/// The literals `node` is one of, in the order they are tried, if it is nothing else.
fn literals(node: &Hir) -> Option<Vec<Vec<u8>>> {
    let all = regex_syntax::hir::literal::Extractor::new().extract(node);
    let all = all.literals()?;
    (all.iter())
        .map(|literal| literal.is_exact().then(|| literal.as_bytes().to_vec()))
        .collect()
}

/// The words of a pattern that tells letters apart by case: those before and those after.
///
/// `P?A*B+(literals)?` and then `P?A+B*(literals)?`: a run of letters is one word up to the
/// first that is not of `B` after one that is not of `A`, but for where a letter of `A` alone
/// follows one that is of both.
struct Cased {
    /// The ASCII of `P`, of `A` and of `B`.
    before: u128,
    upper: u128,
    lower: u128,
    literals: Vec<Vec<u8>>,
}

impl Cased {
    fn of(one: &Hir, two: &Hir) -> Option<Self> {
        // Each is three classes repeated and then one of the literals, or none.
        type Parts = (Vec<Hir>, [(u128, u32, u32); 3], Vec<Vec<u8>>);
        let parts = |node: &Hir| -> Option<Parts> {
            let HirKind::Concat(nodes) = bare(node).kind() else {
                return None;
            };
            let [before, upper, lower, end] = &nodes[..] else {
                return None;
            };
            let HirKind::Repetition(end) = bare(end).kind() else {
                return None;
            };
            if (end.min, end.max, end.greedy) != (0, Some(1), true) {
                return None;
            }
            let class = |node: &Hir| match bare(node).kind() {
                HirKind::Repetition(repeat) => bare(&repeat.sub).clone(),
                _ => node.clone(),
            };
            Some((
                [before, upper, lower].map(class).to_vec(),
                [repeated(before)?, repeated(upper)?, repeated(lower)?],
                literals(&end.sub)?,
            ))
        };
        let (one, two) = (parts(one)?, parts(two)?);
        const MANY: u32 = u32::MAX;
        let [(before, 0, 1), (upper, 0, MANY), (lower, 1, MANY)] = one.1 else {
            return None;
        };
        let [(_, 0, 1), (_, 1, MANY), (_, 0, MANY)] = two.1 else {
            return None;
        };
        let fits = one.0 == two.0 && one.2 == two.2 && upper & lower == 0;
        (fits && before & (upper | lower) == 0).then_some(Cased {
            before,
            upper,
            lower,
            literals: one.2,
        })
    }
}

/// The body of `fn stream(whole: &str, from: usize, each: &mut F) -> usize`: the matches of a
/// pattern from `from`, where one starts, sixty-four bytes at a time for as long as the text is
/// ASCII, and the start of the last one found, whose end is not. The matches that end in a
/// block are handed over together, as `Ascii` where that block is and every one before it
/// back to where the first of them starts, and else as `Any`.
///
/// Every start in a block is said by the bytes around it, all sixty-four at once, and a block
/// waits on the one before it for a few bits only. `None` for a pattern that is of neither
/// of the shapes written out here:
///
/// ```text
/// literals | P?L+                 | N{1,k} | ' '?O+T* | W*T+ | W+(?!\S) | W+
/// P?A*B+(literals)? | P?A+B*(literals)? | N{1,k} | ' '?O+E* | W*T+ | W+(?!\S) | W+
/// ```
///
/// with letters `L`, digits `N`, white space `W`, line ends `T` among it, everything else `O`,
/// and `P` anything but a line end, a letter or a digit. In the second, [`Cased`], letters are
/// of `A`, of `B` or of both, and `E` is a line end or one of the others.
pub fn stream(patterns: &[String], gives_back: &[bool]) -> Option<String> {
    let parse = |pattern: &String| {
        regex_syntax::ParserBuilder::new()
            .build()
            .parse(pattern)
            .ok()
    };
    let [first_of, word, digits, other, lines, to_end, but_one, space] = patterns else {
        return None;
    };
    if gives_back != [false, false, false, false, false, false, true, false] {
        return None;
    }
    let all = u128::MAX;
    let cased = Cased::of(&parse(first_of)?, &parse(word)?);
    let (p, l) = match &cased {
        Some(cased) => (cased.before, cased.upper | cased.lower),
        None => match sequence(&parse(word)?)?[..] {
            [(p, 0, 1), (l, 1, u32::MAX)] => (p, l),
            _ => return None,
        },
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
    let fits = shapes && apart && nl & !w == 0 && p == all & !(nl | l | n) && sp == 1 << b' ';
    // What goes on a run of line ends after a run of others: none of the others, or some.
    let slash = t & !nl;
    let fits = fits && nl & !t == 0 && slash & !o == 0 && (cased.is_some() || slash == 0);
    if !fits {
        return None;
    }
    // What each character that is not ASCII is: one of the others (0), a letter (1), a digit
    // (2) or white space (3); and where letters are told apart by case a letter that is of
    // both (1), of the first alone (4) or of the second alone (5), and one that is a letter
    // and one of the others as well (6). Four bits each, in blocks of 256 characters, each
    // different block written once.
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
    let nodes = match bare(&word_hir).kind() {
        HirKind::Concat(nodes) => &nodes[..],
        _ => return None,
    };
    let mut kinds = vec![0u8; 0x11_0000];
    match &cased {
        None => {
            for (start, end) in ranges(nodes.get(1))? {
                kinds[start as usize..=end as usize].fill(1);
            }
        }
        Some(_) => {
            // Of each character: whether it is of the first, the second, and may be before.
            let mut of = vec![0u8; 0x11_0000];
            for (bit, node) in [(1, 1), (2, 2), (4, 0)] {
                for (start, end) in ranges(nodes.get(node))? {
                    for of in &mut of[start as usize..=end as usize] {
                        *of |= bit;
                    }
                }
            }
            for (kind, of) in kinds.iter_mut().zip(of) {
                *kind = match of {
                    0b001 => 4,
                    0b010 => 5,
                    0b011 => 1,
                    0b101..=0b111 => 6,
                    _ => 0,
                };
            }
        }
    }
    for (kind, ranges) in [
        (2, ranges(Some(&digits_hir))?),
        (3, ranges(Some(&space_hir))?),
    ] {
        for (start, end) in ranges {
            kinds[start as usize..=end as usize].fill(kind);
        }
    }
    let told = if cased.is_some() { 7 } else { 4u8 };
    let (mut kind_at, mut kind_blocks) = (Vec::new(), Vec::<Vec<u8>>::new());
    for block in kinds.chunks(256) {
        let packed: Vec<u8> = block
            .chunks(2)
            .map(|two| two.iter().rev().fold(0, |byte, kind| byte << 4 | kind))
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
    // with them is the same: 8 where they are not.
    let mut kind_quick = vec![8u8; 4096];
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
    let uniform: Vec<String> = (0..told)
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
    let lits = match &cased {
        Some(cased) => cased.literals.clone(),
        None => literals(&parse(first_of)?)?,
    };
    let lits: Vec<&[u8]> = lits.iter().map(|lit| &lit[..]).collect();
    let lead = *lits.first()?.first()?;
    let spelled = lits.iter().all(|lit| {
        (2..=3).contains(&lit.len())
            && lit[0] == lead
            && (lit[1..]
                .iter()
                .all(|byte| *byte < 0x80 && l >> byte & 1 == 1)
                || std::str::from_utf8(&lit[1..]).is_ok_and(|rest| {
                    let letter = |c: char| matches!(kinds[c as usize], 1 | 4 | 5);
                    rest.chars().count() == 1 && rest.chars().all(letter)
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
    let of = |cased_code: &'static str, code: &'static str| match cased {
        Some(_) => cased_code,
        None => code,
    };
    Some(format!(
        "#[inline(always)]
        fn masks(block: &[u8; 64]) -> [u64; {count}] {{
            let (mut l, mut n, mut w) = ([0u8; 64], [0u8; 64], [0u8; 64]);
            let (mut nl, mut sp, mut lead) = ([0u8; 64], [0u8; 64], [0u8; 64]);
            let mut other = [0u8; 64];
            {more_arrays}
            for at in 0..64 {{
                let b = block[at];
                {more_tests}
                l[at] = ({l}) as u8;
                n[at] = ({n}) as u8;
                w[at] = ({w}) as u8;
                nl[at] = ({nl}) as u8;
                sp[at] = (b == 32) as u8;
                lead[at] = (b == {lead}) as u8;
                other[at] = b >> 7;
            }}
            [bits(&l), bits(&n), bits(&w), bits(&nl), bits(&sp), bits(&lead), bits(&other), 0{more_bits}]
        }}
        static KIND_AT: &[u8] = {kind_at};
        static KINDS: &[u8] = {kind_blocks};
        static KIND_QUICK: &[u8; 4096] = {kind_quick};
        static KIND_LOW: &[u8; 0x1_0000] = {kind_low};
        /// What the character `cp`, which is not ASCII, is: one of the others (0), a letter
        /// (1), a digit (2) or white space (3), or a letter of one case.
        #[inline(always)]
        fn kind(cp: u32) -> u8 {{
            let at = (cp >> 8) as usize * 2;
            let half = |at: usize| KIND_AT.get(at).map_or(0, |byte| *byte as usize);
            let block = half(at) | half(at + 1) << 8;
            KINDS.get(block * 128 + (cp as usize >> 1 & 127)).map_or(0, |byte| *byte >> ((cp & 1) * 4) & 15)
        }}
        /// The masks of the block at `base`, which has bytes that are not ASCII: each
        /// character of them is told apart, every byte of it being what the character is,
        /// and every byte of one after its first is marked, last.
        #[inline(never)]
        fn wide(text: &[u8], base: usize, block: &[u8; 64], masks: &mut [u64; {count}]) {{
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
            let mut first = [0u64; {told}];
            let mut leads = masks[6] & !cont;
            if leads.count_ones() > 8 {{
                // Many of them: first those whose first byte alone says what they are, all
                // sixty-four bytes at once.
                let mut same = [[0u8; 64]; {told}];
                for at in 0..64 {{
                    let b = block[at];
                    {same}
                }}
                for (first, same) in first.iter_mut().zip(&same) {{
                    *first = bits(same);
                    leads &= !*first;
                }}
            }}
            while leads != 0 {{
                let at = leads.trailing_zeros() as usize;
                leads &= leads - 1;
                // Its first two bytes say what most are.
                let second = text.get(base + at + 1).map_or(0, |byte| *byte as usize & 0x3F);
                let quick = KIND_QUICK[(block[at] as usize & 0x3F) << 6 | second] as usize;
                let kind = if quick < 8 {{
                    quick
                }} else if block[at] < 0xF0 {{
                    // One of three bytes is looked up as the character it is.
                    let third = text.get(base + at + 2).map_or(0, |byte| *byte as usize & 0x3F);
                    KIND_LOW[(block[at] as usize & 0x0F) << 12 | second << 6 | third] as usize
                }} else {{
                    kind_at(base + at)
                }};
                // Each kept apart, so that none waits on a store of the one before.
                {firsts}
            }}
            // One that started in the block before is told of at the first byte here.
            let mut came = [0u64; {told}];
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
            masks[1] |= spread(2);
            masks[2] |= spread(3);
            {letters}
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
        struct Was {{ l: bool, n: bool, w: bool, nl: bool, sp: bool, o: bool, o_start: bool{was_more} }}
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
        // Whether the blocks before are ASCII from where `word` is.
        let mut open = true;
        {state}
        let mut first = 1u64;
        loop {{
            let ahead = masks_at(base + 64);
            let [l, n, w, nl, sp, lead, other, cont{names}] = block;
            {hard}
            // The block is the last one read if what comes after it does not say how its
            // own white space ends: no block, one that is not ASCII, one of white space only.
            let last_block = other != 0 || ahead.is_none_or(|[_, _, w, _, _, _, other, ..]| other != 0 || w == u64::MAX);
            // It is read up to its first byte that is not ASCII.
            let ascii = other.trailing_zeros();
            let read = 1u64.checked_shl(ascii).map_or(u64::MAX, |bit| bit - 1);
            let (l, n, w, nl, sp, lead) = (l & read, n & read, w & read, nl & read, sp & read, lead & read);
            let cont = cont & read;
            let o = !(l | n | w) & read;
            {tail_first}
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
            {tail_last}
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
            let ends_ahead = ahead.filter(|_| !last_block).is_some_and(|[_, _, w, _, _, _, _, cont, ..]| {{
                cont & 1 == 1 && 1u64.checked_shl(cont.trailing_ones()).is_none_or(|bit| w & bit == 0)
            }});
            let last = last | ((ends_ahead && w >> 63 == 1) as u64) << (63 - cont.leading_ones().min(63));
            let mut starts = groups | l_start | o_start | (w & !after(w, was.w)) | after_line_end | last{case_start};
            {join}
            // What white space is last of what is read is not known to its end, in the last
            // block.
            let mut sure = ascii - w.checked_shl(64 - ascii).map_or(0, u64::leading_ones);
            {literals}
            while literals != 0 {{
                let at = literals.trailing_zeros();
                literals &= literals - 1;
                {unsure}
                let rest = &text[base + at as usize + 1..];
                let long: u32 = {tries}{{ 0 }};
                if long != 0 {{
                    {found}
                }}
            }}
            if last_block {{
                starts &= 1u64.checked_shl(sure).map_or(u64::MAX, |bit| bit - 1);
            }}
            starts &= !first;
            let ascii = text[base..].first_chunk::<64>().is_some_and(|block| block.is_ascii());
            if open && ascii {{
                each.between::<Ascii>(whole, word, base, starts);
            }} else {{
                each.between::<Any>(whole, word, base, starts);
            }}
            open &= ascii;
            if starts != 0 {{
                word = base + 63 - starts.leading_zeros() as usize;
                open = ascii;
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
                {was_set}
            }};
            in_tail = over;
            joining = joins_on;
            (first, base, block) = (0, base + 64, ahead);
        }}",
        l = member(l),
        kind_at = kind_at,
        kind_quick = kind_quick,
        kind_low = kind_low,
        same = (uniform.iter().enumerate())
            .map(|(kind, test)| format!("same[{kind}][at] = ({test}) as u8;\n"))
            .collect::<String>(),
        firsts = (1..told)
            .map(|kind| format!("first[{kind}] |= ((kind == {kind}) as u64) << at;\n"))
            .collect::<String>(),
        count = if cased.is_some() { 11 } else { 8 },
        more_arrays = of("let (mut u, mut e) = ([0u8; 64], [0u8; 64]);", ""),
        more_tests = match &cased {
            Some(cased) => format!(
                "u[at] = ({}) as u8;\ne[at] = ({}) as u8;",
                member(cased.upper),
                member(slash)
            ),
            None => String::new(),
        },
        more_bits = of(", bits(&u), 0, bits(&e)", ""),
        letters = of(
            "// One that is a letter and one of the others is not read here.
            let (both, upper, lower) = (spread(1), spread(4), spread(5));
            masks[0] |= both | upper | lower;
            masks[6] = spread(6);
            masks[8] |= upper;
            masks[9] = both;",
            "masks[0] |= spread(1);
            masks[6] = 0;",
        ),
        was_more = of(", lower: bool, both: bool", ""),
        state = of(
            "// What of a literal went on past the end of the block before.
            let mut inside_ahead = 0u64;",
            "",
        ),
        names = of(", u, both, e", ""),
        // A letter of the first alone after one that is of both: how much of what is before it
        // is of the match depends on what comes after it, so it is not read here.
        hard = of("let other = other | u & !cont & after(both, was.both);", ""),
        tail_first = of(
            "let (u, both, e) = (u & read, both & read, e & read);
            let lower = l & !u & !both;
            // A line end right after a run of others and all that goes on from there are its
            // match's, and the next starts after them: of each run of those, what is before
            // the first such line end is not.
            let runs = nl | e;
            let not_yet = runs & !(nl & after(o, was.o) | in_tail as u64);
            let ahead_of = not_yet & !not_yet.wrapping_add(not_yet & !(runs << 1));
            let tail = runs & !ahead_of;
            let (after_tail, over) = (after(tail, in_tail) & !tail, tail >> 63 == 1);
            let o = o & !tail;",
            "",
        ),
        tail_last = of(
            "",
            "// The line ends right after a run of others are its match's, and the next starts
            // after them.
            let (carried, over) = nl.overflowing_add(after(o, was.o) & nl);
            let (carried, over_too) = carried.overflowing_add(in_tail as u64);
            let (tail, after_tail) = (nl & !carried, carried & !nl);
            let over = over | over_too;",
        ),
        case_start = of(" | u & !cont & after(lower, was.lower)", ""),
        join = of(
            "// Where a literal ended: one that starts there is not of the match before.
            let mut ended = found_ahead;
            starts = (starts & !tail | after_tail) & !inside_ahead | found_ahead;
            (found_ahead, inside_ahead) = (0, 0);",
            "starts = starts & !tail | after_tail | found_ahead;
            found_ahead = 0;",
        ),
        literals = of(
            "// A literal after a letter is of its match, and the next starts after it.
            let mut literals = lead & after(l, was.l);",
            "// A literal where a match starts is that match, and the next starts after it.
            let mut literals = lead & o_start;",
        ),
        unsure = of(
            "if ended >> at & 1 == 1 {
                continue;
            }
            if last_block && at + 3 >= ascii {
                sure = sure.min(at);
                break;
            }",
            "if last_block && at + 3 >= ascii {
                sure = sure.min(at + 1);
                break;
            }",
        ),
        found = of(
            "let inside = ((1u128 << long) - 1) << at;
            let end = 1u128 << (at + long);
            starts = starts & !(inside as u64) | end as u64;
            ended |= end as u64;
            found_ahead |= (end >> 64) as u64;
            inside_ahead |= (inside >> 64) as u64;",
            "match 1u64.checked_shl(at + long) {
                Some(bit) => starts |= bit,
                None => found_ahead |= 1 << (at + long - 64),
            }",
        ),
        was_set = of("lower: lower >> 63 == 1,\nboth: both >> 63 == 1,", ""),
        kind_blocks = kind_blocks,
        n = member(n),
        w = member(w),
        nl = member(nl),
    ))
}
