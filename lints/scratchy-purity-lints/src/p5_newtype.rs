//! P5, a newtype's inner value has one way in and one way out.

use crate::owner;
use clippy_utils::diagnostics::span_lint_and_help;
use rustc_ast::{FieldDef, ItemKind, MutTy, Mutability, TyKind, VariantData, VisibilityKind};
use rustc_lexer::TokenKind;
use rustc_lint::{EarlyContext, EarlyLintPass};
use rustc_session::{declare_lint, impl_lint_pass};
use rustc_span::hygiene::{ExpnKind, MacroKind};
use rustc_span::{BytePos, Span};
use std::collections::HashSet;
use std::path::Path;

declare_lint! {
    /// P5: a newtype with a `pub` inner field is not a newtype. Its checking constructor is the
    /// only way in and `get()` the only exit, so the field is private.
    pub P5_PUB_NEWTYPE_FIELD,
    Forbid,
    "a newtype whose one field is visible outside it"
}

/// The struct names the token walk flagged, by where each name starts, so the post-expansion
/// pass never reports a struct a second time when a macro's body spells it out literally.
#[derive(Default)]
pub struct P5Newtype {
    walked: HashSet<BytePos>,
}

impl_lint_pass!(P5Newtype => [P5_PUB_NEWTYPE_FIELD]);

pub static LINTS: &[&rustc_lint::Lint] = &[P5_PUB_NEWTYPE_FIELD];

/// The scalar types a named field can hold and still be a newtype spelled with a name.
const SCALARS: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "f32",
    "f64", "bool", "String",
];

/// One token that is not whitespace or a comment: its kind, its text, and its byte offset.
#[derive(Clone, Copy)]
struct Tok<'a> {
    kind: TokenKind,
    text: &'a str,
    at: usize,
}

impl Tok<'_> {
    fn is(&self, text: &str) -> bool {
        self.text == text
    }
}

fn significant(src: &str) -> Vec<Tok<'_>> {
    let mut at = 0;
    let mut toks = Vec::new();
    for token in rustc_lexer::tokenize(src, rustc_lexer::FrontmatterAllowed::No) {
        let len = token.len as usize;
        let skipped = matches!(
            token.kind,
            TokenKind::Whitespace | TokenKind::LineComment { .. } | TokenKind::BlockComment { .. }
        );
        if !skipped {
            toks.push(Tok {
                kind: token.kind,
                text: &src[at..at + len],
                at,
            });
        }
        at += len;
    }
    toks
}

/// How far a token moves the bracket depth. A `>` right after a `-` is an arrow, not a close.
fn depth_step(toks: &[Tok<'_>], i: usize) -> i32 {
    match toks[i].kind {
        TokenKind::OpenParen | TokenKind::OpenBracket | TokenKind::OpenBrace | TokenKind::Lt => 1,
        TokenKind::CloseParen | TokenKind::CloseBracket | TokenKind::CloseBrace => -1,
        TokenKind::Gt => {
            let arrow =
                i > 0 && toks[i - 1].kind == TokenKind::Minus && toks[i - 1].at + 1 == toks[i].at;
            if arrow { 0 } else { -1 }
        }
        _ => 0,
    }
}

/// The index just past the bracketed group that opens at `toks[0]`.
fn group_end(toks: &[Tok<'_>]) -> Option<usize> {
    let mut depth = 0;
    for i in 0..toks.len() {
        depth += depth_step(toks, i);
        if depth == 0 {
            return Some(i + 1);
        }
    }
    None
}

/// The comma-separated parts of the group's inside, `toks` without its brackets. A trailing
/// comma leaves no empty part.
fn split_fields<'t, 'a>(toks: &'t [Tok<'a>]) -> Vec<&'t [Tok<'a>]> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0, 0);
    for i in 0..toks.len() {
        depth += depth_step(toks, i);
        if depth == 0 && toks[i].kind == TokenKind::Comma {
            parts.push(&toks[start..i]);
            start = i + 1;
        }
    }
    if start < toks.len() {
        parts.push(&toks[start..]);
    }
    parts
}

/// A struct's fields, as the token walk reads them.
enum Body<'t, 'a> {
    Tuple(Vec<&'t [Tok<'a>]>),
    Named(Vec<&'t [Tok<'a>]>),
}

/// The body of a struct whose generics or body start at `toks[0]`; `None` for a unit struct.
fn body<'t, 'a>(toks: &'t [Tok<'a>]) -> Option<Body<'t, 'a>> {
    let mut i = 0;
    if toks.first()?.kind == TokenKind::Lt {
        i = group_end(toks)?;
    }
    if toks.get(i)?.kind == TokenKind::OpenParen {
        let end = i + group_end(&toks[i..])?;
        return Some(Body::Tuple(split_fields(&toks[i + 1..end - 1])));
    }
    // A where clause, then the braces; a `;` first is a unit struct.
    let mut depth = 0;
    while let Some(tok) = toks.get(i) {
        if depth == 0 && tok.kind == TokenKind::Semi {
            return None;
        }
        if depth == 0 && tok.kind == TokenKind::OpenBrace {
            let end = i + group_end(&toks[i..])?;
            return Some(Body::Named(split_fields(&toks[i + 1..end - 1])));
        }
        depth += depth_step(toks, i);
        i += 1;
    }
    None
}

/// A field's tokens after its attributes and its visibility, if that visibility is wider than
/// the struct's own module (`pub`, `pub(crate)`, `pub(super)`, `pub(in path)`).
fn visible<'t, 'a>(mut field: &'t [Tok<'a>]) -> Option<&'t [Tok<'a>]> {
    while field.first()?.kind == TokenKind::Pound {
        let open = if field.get(1)?.kind == TokenKind::Bang {
            2
        } else {
            1
        };
        field = &field[open + group_end(&field[open..])?..];
    }
    if !field.first()?.is("pub") {
        return None;
    }
    if field.get(1)?.kind != TokenKind::OpenParen {
        return Some(&field[1..]);
    }
    let end = 1 + group_end(&field[1..])?;
    let scope: Vec<&str> = field[2..end - 1].iter().map(|t| t.text).collect();
    (!matches!(scope.as_slice(), ["self"] | ["in", "self"])).then_some(&field[end..])
}

/// Whether a named field's type, spelled by its tokens, is a scalar: one of `SCALARS`, or
/// `&str` with or without a lifetime.
fn scalar(ty: &[Tok<'_>]) -> bool {
    match ty {
        [one] => SCALARS.contains(&one.text),
        [amp, s] => amp.kind == TokenKind::And && s.is("str"),
        [amp, lt, s] => {
            amp.kind == TokenKind::And
                && matches!(lt.kind, TokenKind::Lifetime { .. })
                && s.is("str")
        }
        _ => false,
    }
}

/// Whether a struct body is a newtype that exposes its inner value: one tuple field wider
/// than private, or one named field of a scalar type wider than private.
fn exposed(body: &Body<'_, '_>) -> bool {
    match body {
        Body::Tuple(fields) => matches!(fields.as_slice(), [f] if visible(f).is_some()),
        Body::Named(fields) => {
            let [field] = fields.as_slice() else {
                return false;
            };
            matches!(visible(field), Some([name, colon, ty @ ..])
                if matches!(name.kind, TokenKind::Ident | TokenKind::RawIdent)
                    && colon.kind == TokenKind::Colon
                    && scalar(ty))
        }
    }
}

/// Every struct in a source file that exposes its newtype's inner value: the byte offset and
/// text of each one's name. Read from tokens, so code no build compiles is read too; a struct a
/// macro names from its input (`struct $name`) is the post-expansion pass's.
pub fn pub_newtypes(src: &str) -> Vec<(usize, &str)> {
    let toks = significant(src);
    (0..toks.len().saturating_sub(1))
        .filter(|&i| toks[i].is("struct") && toks[i].kind == TokenKind::Ident)
        .filter(|&i| matches!(toks[i + 1].kind, TokenKind::Ident | TokenKind::RawIdent))
        .filter(|&i| body(&toks[i + 2..]).is_some_and(|b| exposed(&b)))
        .map(|i| (toks[i + 1].at, toks[i + 1].text))
        .collect()
}

/// Whether a field's visibility reaches past its struct's module.
fn ast_visible(field: &FieldDef) -> bool {
    match &field.vis.kind {
        VisibilityKind::Public => true,
        VisibilityKind::Restricted { path, .. } => !matches!(
            path.segments.as_slice(),
            [s] if s.ident.name == rustc_span::symbol::kw::SelfLower
        ),
        VisibilityKind::Inherited => false,
    }
}

fn ast_scalar(ty: &rustc_ast::Ty) -> bool {
    let one = |ty: &rustc_ast::Ty, names: &[&str]| match &ty.kind {
        TyKind::Path(None, path) => matches!(
            path.segments.as_slice(),
            [s] if s.args.is_none() && names.contains(&s.ident.as_str())
        ),
        _ => false,
    };
    match &ty.kind {
        TyKind::Ref(
            _,
            MutTy {
                ty,
                mutbl: Mutability::Not,
            },
        ) => one(ty, &["str"]),
        _ => one(ty, SCALARS),
    }
}

fn ast_exposed(data: &VariantData) -> bool {
    match data {
        VariantData::Tuple(fields, _) => matches!(fields.as_slice(), [f] if ast_visible(f)),
        VariantData::Struct { fields, .. } => {
            matches!(fields.as_slice(), [f] if ast_visible(f) && ast_scalar(&f.ty))
        }
        VariantData::Unit(_) => false,
    }
}

fn report(cx: &EarlyContext<'_>, span: Span, name: &str) {
    span_lint_and_help(
        cx,
        P5_PUB_NEWTYPE_FIELD,
        span,
        format!(
            "P5: `{name}` exposes its inner value; a newtype's checking constructor is the only way in and get() the only exit"
        ),
        None,
        "make the field private, add a checking constructor (new / of) and get()",
    );
}

/// The token walk reads every file the crate checks, before any item; the post-expansion pass
/// then reports the structs a local `macro_rules!` generates. A struct a derive or another
/// crate's macro generates is not this package's source, and is never reported.
impl EarlyLintPass for P5Newtype {
    fn check_crate(&mut self, cx: &EarlyContext<'_>, _: &rustc_ast::Crate) {
        let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR") else {
            return;
        };
        for file in owner::checked_files(cx, Path::new(&manifest_dir)) {
            let Some(src) = file.src.as_deref() else {
                continue;
            };
            for (at, name) in pub_newtypes(src) {
                let lo = file.start_pos + BytePos(at as u32);
                let span = Span::with_root_ctxt(lo, lo + BytePos(name.len() as u32));
                self.walked.insert(lo);
                report(cx, span, name);
            }
        }
    }

    fn check_item(&mut self, cx: &EarlyContext<'_>, item: &rustc_ast::Item) {
        let ItemKind::Struct(ident, _, data) = &item.kind else {
            return;
        };
        if !item.span.from_expansion() || self.walked.contains(&ident.span.lo()) {
            return;
        }
        let expn = item.span.ctxt().outer_expn_data();
        let local_macro = matches!(expn.kind, ExpnKind::Macro(MacroKind::Bang, _))
            && expn.macro_def_id.is_some_and(|d| d.is_local());
        if local_macro && ast_exposed(data) {
            report(cx, ident.span, ident.as_str());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(src: &str) -> Vec<&str> {
        pub_newtypes(src).into_iter().map(|(_, n)| n).collect()
    }

    #[test]
    fn a_visible_single_tuple_field_is_flagged() {
        assert_eq!(
            names(
                "struct A(pub u32); struct B(pub(crate) usize); pub struct S(pub(super) Vec<u8>);
                 struct I(pub(in crate::m) u8); struct G<T: X<Y = Z>>(pub T) where T: Copy;
                 struct F(#[doc = \"x\"] pub fn(u8) -> u8,);"
            ),
            ["A", "B", "S", "I", "G", "F"]
        );
    }

    #[test]
    fn a_single_named_scalar_field_is_flagged() {
        assert_eq!(
            names(
                "struct C { pub n: u64 } struct T { pub(crate) s: &'static str, }
                 struct W<T> where T: Fn(u8) -> u8 { pub b: bool }
                 struct V { pub s: String }"
            ),
            ["C", "T", "W", "V"]
        );
    }

    #[test]
    fn private_multi_field_unit_and_non_scalar_structs_are_clean() {
        assert!(
            names(
                "struct D(u32); struct P(pub(self) u32); struct Q(pub(in self) u32);
                 struct Two(pub u32, pub u32); struct U; struct Z(); struct E { pub inner: Vec<u8> }
                 struct M { pub a: u8, b: u8 } struct N { n: u64 } struct O { pub p: Option<u32> }
                 struct X<T>(PhantomData<fn() -> (T, u8)>, pub u8);
                 macro_rules! m { ($n:ident) => { struct $n(pub u32); } }
                 // struct K(pub u32);
                 let s = \"struct L(pub u32);\";"
            )
            .is_empty()
        );
    }
}
