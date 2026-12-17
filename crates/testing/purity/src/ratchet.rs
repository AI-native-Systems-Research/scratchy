//! The #1094 meters: the shape laws still checked on values, and the doors through which a
//! value still becomes a type.
//!
//! * **Law asserts** ([`Leaf::P6LawAsserts`]): an `assert!`, `assert_eq!`, `assert_ne!` or
//!   `panic!` in the body of a constructor (`fn new`), an impl's or one a `macro_rules!` body
//!   stamps out. Each is a law checked on numbers where a bound could state it.
//! * **Value→type doors** ([`Leaf::P6ValueDoors`]), of two forms:
//!   - a value constructor (`fn new`) in an impl that also has a typed constructor (`fn of` with
//!     generic parameters): the typed one states the laws as bounds, and the value one lets a
//!     number in past them;
//!   - a `match` arm whose pattern is a literal or a `macro_rules!` metavariable and whose body
//!     passes that same token as a generic argument (`64 => f::<64>()`, `$w => g::<$w>()`): the
//!     arm turns a runtime value into a const.
//!
//! Both count in the library code of the compiler, tensor, layer, decoder-state and target crates.

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

use crate::leaves::Leaf;
use crate::vocab::vocab;

vocab! {
    /// The crates the #1094 meters read, from the repository root.
    pub enum Root {
        Compiler => "crates/compiler/",
        Tensors => "crates/tensors/",
        Layers => "crates/layers/",
        State => "crates/state/",
        Metal => "backends/metal/crates/",
        Spyre => "backends/spyre/crates/",
        SpyreHw => "backends/spyre-hw/crates/",
    }
}

/// Whether the #1094 meters read the file at `rel`, from the repository root.
pub(crate) fn reads(rel: &str) -> bool {
    Root::ALL.iter().any(|r| rel.starts_with(r.text()))
}

/// One #1094 site, before it is placed in its file.
pub struct Found {
    pub(crate) leaf: Leaf,
    pub(crate) owner: String,
    pub(crate) note: String,
}

/// The door of an impl: a `fn new` beside a typed `fn of`.
pub fn door(ty: &str, fns: &[&syn::ImplItemFn], out: &mut Vec<Found>) {
    let typed_of = fns
        .iter()
        .any(|f| f.sig.ident == "of" && !f.sig.generics.params.is_empty());
    if !typed_of {
        return;
    }
    for _ in fns.iter().filter(|f| f.sig.ident == "new") {
        out.push(Found {
            leaf: Leaf::P6ValueDoors,
            owner: format!("{ty}::new"),
            note: format!("a value constructor beside the typed `{ty}::of`"),
        });
    }
}

/// Both kinds of token site in one item's tokens: the asserts of every `fn new` body in them, and
/// every value→const match arm.
pub fn scan_tokens(tokens: TokenStream, owner: &str, out: &mut Vec<Found>) {
    let tts: Vec<TokenTree> = tokens.into_iter().collect();
    news(&tts, owner, out);
    arms(&tts, owner, out);
}

/// Every `fn new … { body }` at any depth of `tts`, with the asserts its body holds.
fn news(tts: &[TokenTree], owner: &str, out: &mut Vec<Found>) {
    let mut i = 0;
    while i < tts.len() {
        if is_ident(&tts[i], "fn") && tts.get(i + 1).is_some_and(|t| is_ident(t, "new")) {
            let body = tts[i + 2..].iter().find_map(|t| match t {
                TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => Some(g),
                _ => None,
            });
            if let Some(body) = body {
                let name = if owner.ends_with("::new") {
                    owner.to_string()
                } else {
                    format!("{owner}::new")
                };
                let mut found = Vec::new();
                asserts(&body.stream().into_iter().collect::<Vec<_>>(), &mut found);
                for what in found {
                    out.push(Found {
                        leaf: Leaf::P6LawAsserts,
                        owner: name.clone(),
                        note: what,
                    });
                }
                if let Some(pos) = tts[i + 2..].iter().position(
                    |t| matches!(t, TokenTree::Group(g) if g.delimiter() == Delimiter::Brace),
                ) {
                    i += 2 + pos + 1;
                    continue;
                }
            }
        }
        if let TokenTree::Group(g) = &tts[i] {
            news(&g.stream().into_iter().collect::<Vec<_>>(), owner, out);
        }
        i += 1;
    }
}

/// The asserts in `tts` at any depth, each named by its macro and its message.
fn asserts(tts: &[TokenTree], out: &mut Vec<String>) {
    for (i, t) in tts.iter().enumerate() {
        if let TokenTree::Ident(id) = t {
            let name = id.to_string();
            if matches!(
                name.as_str(),
                "assert" | "assert_eq" | "assert_ne" | "panic"
            ) && tts.get(i + 1).is_some_and(|t| is_punct(t, '!'))
            {
                let message = tts.get(i + 2).and_then(|t| match t {
                    TokenTree::Group(g) => first_string(g.stream()),
                    _ => None,
                });
                out.push(format!("{name}!({})", message.unwrap_or_default()));
            }
        }
        if let TokenTree::Group(g) = t {
            asserts(&g.stream().into_iter().collect::<Vec<_>>(), out);
        }
    }
}

/// The first string literal at any depth of `tokens`, on one line: an assert's message, or the
/// literal part of a `concat!` one.
fn first_string(tokens: TokenStream) -> Option<String> {
    tokens.into_iter().find_map(|t| match t {
        TokenTree::Literal(l) if l.to_string().starts_with('"') => Some(
            l.to_string()
                .replace("\\\n", " ")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
        ),
        TokenTree::Group(g) => first_string(g.stream()),
        _ => None,
    })
}

/// Every value→const match arm at any depth of `tts`: `PAT => BODY` with `PAT` one literal or one
/// `$metavariable`, and `BODY` passing that token in a turbofish's generic arguments.
fn arms(tts: &[TokenTree], owner: &str, out: &mut Vec<Found>) {
    for i in 0..tts.len() {
        if !(is_joint(&tts[i], '=') && tts.get(i + 1).is_some_and(|t| is_punct(t, '>'))) {
            continue;
        }
        let (pattern, start) = match (
            i.checked_sub(2).map(|j| &tts[j]),
            i.checked_sub(1).map(|j| &tts[j]),
        ) {
            (Some(d), Some(TokenTree::Ident(id))) if is_punct(d, '$') => (format!("${id}"), i - 2),
            (_, Some(TokenTree::Literal(l))) => (l.to_string(), i - 1),
            _ => continue,
        };
        let at_boundary = start == 0
            || is_punct(&tts[start - 1], ',')
            || matches!(&tts[start - 1], TokenTree::Group(_));
        if !at_boundary {
            continue;
        }
        let body: Vec<TokenTree> = tts[i + 2..]
            .iter()
            .take_while(|t| !is_punct(t, ','))
            .cloned()
            .collect();
        let mut flat = Vec::new();
        flatten(&body, &mut flat);
        if turbofish_names(&flat, &pattern) {
            out.push(Found {
                leaf: Leaf::P6ValueDoors,
                owner: owner.to_string(),
                note: format!(
                    "the match arm `{pattern} => …::<{pattern}>` mints a const from a value"
                ),
            });
        }
    }
    for t in tts {
        if let TokenTree::Group(g) = t {
            arms(&g.stream().into_iter().collect::<Vec<_>>(), owner, out);
        }
    }
}

/// The leaf tokens of `tts` in order, as text, with every group's contents inlined.
fn flatten(tts: &[TokenTree], out: &mut Vec<String>) {
    for t in tts {
        match t {
            TokenTree::Group(g) => {
                let (open, close) = match g.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                out.push(open.to_string());
                flatten(&g.stream().into_iter().collect::<Vec<_>>(), out);
                out.push(close.to_string());
            }
            TokenTree::Punct(p) => out.push(p.as_char().to_string()),
            other => out.push(other.to_string()),
        }
    }
}

/// Whether some turbofish `::<…>` in the flat tokens names `pattern` (a literal, or `$name`) among
/// its generic arguments.
fn turbofish_names(flat: &[String], pattern: &str) -> bool {
    let wanted: Vec<&str> = match pattern.strip_prefix('$') {
        Some(name) => vec!["$", name],
        None => vec![pattern],
    };
    let mut i = 0;
    while i + 2 < flat.len() {
        if flat[i] == ":" && flat[i + 1] == ":" && flat[i + 2] == "<" {
            let mut depth = 1;
            let mut j = i + 3;
            let start = j;
            while j < flat.len() && depth > 0 {
                match flat[j].as_str() {
                    "<" => depth += 1,
                    ">" => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            let args = &flat[start..j.saturating_sub(1)];
            if args.windows(wanted.len()).any(|w| w == wanted.as_slice()) {
                return true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    false
}

pub(crate) fn is_ident(t: &TokenTree, s: &str) -> bool {
    matches!(t, TokenTree::Ident(i) if i == s)
}

pub(crate) fn is_punct(t: &TokenTree, c: char) -> bool {
    matches!(t, TokenTree::Punct(p) if p.as_char() == c)
}

pub(crate) fn is_joint(t: &TokenTree, c: char) -> bool {
    matches!(t, TokenTree::Punct(p) if p.as_char() == c && p.spacing() == Spacing::Joint)
}
