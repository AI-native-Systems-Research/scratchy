//! P11, lock and comment hygiene.

use crate::{allows, comments};
use clippy_utils::diagnostics::span_lint_and_help;
use rustc_lint::{EarlyContext, EarlyLintPass, LintContext};
use rustc_session::{declare_lint, declare_lint_pass};
use std::path::Path;

declare_lint! {
    /// P11: no escape-hatch constructors. A checked type has one checking constructor, and it is
    /// the only way in, so a `from_untyped` or `conflated_with_*` beside it is a second way in.
    pub P11_ESCAPE_HATCH_CONSTRUCTOR,
    Forbid,
    "an escape-hatch constructor beside a checked type's checking constructor"
}

declare_lint! {
    /// P11: comments describe the code as it is, in the present tense. A comment that narrates
    /// the code's history (a tombstone, a move) describes code that is no longer there.
    pub P11_TOMBSTONE_COMMENT,
    Forbid,
    "a comment that narrates history instead of describing the code"
}

declare_lint! {
    /// P11: a comment never points at scratch files. A `/tmp/` path is gone on the next boot,
    /// and a plan or report there is not part of the repository.
    pub P11_TMP_PATH_COMMENT,
    Forbid,
    "a comment that cites a /tmp/ path"
}

declare_lint! {
    /// P11: no lint level in a `[lints]` table. For a purity lint, a level set there is a
    /// command-line opt-out of a rule, which a `Forbid` lint can't refuse from source.
    pub P11_LINT_OPT_OUT,
    Forbid,
    "a [lints] table that sets a purity lint's level"
}

declare_lint! {
    /// P11: no `#[allow]` anywhere. An `allow` or `expect` attribute, for any lint, opts the
    /// code under it out of a check; the fix is the design the lint doesn't flag. It is reported
    /// in a macro's expansion too, so an allow a workspace macro emits is caught.
    pub P11_LINT_ALLOW,
    Forbid,
    "an allow or expect attribute, which opts code out of a lint",
    report_in_external_macro
}

declare_lint_pass!(P11 => [P11_ESCAPE_HATCH_CONSTRUCTOR, P11_TOMBSTONE_COMMENT, P11_TMP_PATH_COMMENT, P11_LINT_OPT_OUT, P11_LINT_ALLOW]);

pub static LINTS: &[&rustc_lint::Lint] = &[
    P11_ESCAPE_HATCH_CONSTRUCTOR,
    P11_TOMBSTONE_COMMENT,
    P11_TMP_PATH_COMMENT,
    P11_LINT_OPT_OUT,
    P11_LINT_ALLOW,
];

/// The package's manifest, then the nearest manifest above it with a `[workspace]` table.
fn manifests(manifest_dir: &Path) -> Vec<std::path::PathBuf> {
    let mut found = vec![manifest_dir.join("Cargo.toml")];
    let workspace = manifest_dir
        .ancestors()
        .skip(1)
        .map(|d| d.join("Cargo.toml"))
        .find(|m| {
            std::fs::read_to_string(m).is_ok_and(|t| {
                t.parse::<toml::Table>()
                    .is_ok_and(|t| t.contains_key("workspace"))
            })
        });
    found.extend(workspace);
    found
}

const ALLOW_MSG: &str =
    "P11: a lint allow opts this code out of a check; find the design the lint doesn't flag";
const ALLOW_HELP: &str = "fix what the lint reports, then delete the attribute";

const TOMBSTONE_HELP: &str = "say what the code does now, or delete the comment";
const TMP_HELP: &str =
    "cite the in-tree source, or use a placeholder such as <out-dir> in a command example";

/// The text of a comment token, without its markers.
fn comment_body(token: &str) -> &str {
    if let Some(line) = token.strip_prefix("//") {
        line.strip_prefix(['/', '!']).unwrap_or(line)
    } else {
        let inner = token.strip_prefix("/*").unwrap_or(token);
        let inner = inner.strip_suffix("*/").unwrap_or(inner);
        inner.strip_prefix(['*', '!']).unwrap_or(inner)
    }
}

/// Runs both comment checks over one comment's text, at `span`. `suffix` locates comments that
/// have no span of their own (a manifest's), and is empty otherwise.
pub fn check_comment(cx: &EarlyContext<'_>, span: rustc_span::Span, body: &str, suffix: &str) {
    if let Some(phrase) = comments::tombstone(body) {
        span_lint_and_help(
            cx,
            P11_TOMBSTONE_COMMENT,
            span,
            format!(
                "P11: this comment narrates history (`{}`); comments describe the code as it is, in the present tense{suffix}",
                phrase.trim_end_matches(['`', ' '])
            ),
            None,
            TOMBSTONE_HELP,
        );
    }
    if comments::tmp_path(body).is_some() {
        span_lint_and_help(
            cx,
            P11_TMP_PATH_COMMENT,
            span,
            format!(
                "P11: this comment cites a path under the temp directory; a comment never points at scratch files{suffix}"
            ),
            None,
            TMP_HELP,
        );
    }
}

/// What one file's tokens hold: its comments, the names of the `fn`s it defines and its lint
/// allows (P11), and its doc text (P12), each at its span, or at its byte range in the file for
/// `scan`.
struct Found<At = rustc_span::Span> {
    comments: Vec<(At, String)>,
    fns: Vec<(At, String)>,
    allows: Vec<At>,
    /// Each line of a doc comment, and each `#[doc = ".."]` string whole.
    docs: Vec<(At, String)>,
}

impl<At> Default for Found<At> {
    fn default() -> Self {
        Self { comments: Vec::new(), fns: Vec::new(), allows: Vec::new(), docs: Vec::new() }
    }
}

/// The length of a doc comment's opening marker, `///`, `//!`, `/**` or `/*!`.
const DOC_MARKER: usize = 3;

/// Every comment in one source text, every name a `fn` keyword defines, every lint allow
/// attribute, and every line of doc text, each with its byte range. Read from tokens, so code no
/// build compiles (tests, a disabled feature) is read too.
fn scan(src: &str) -> Found<std::ops::Range<u32>> {
    let mut found = Found::default();
    found.allows = (allows::lint_allows(src).into_iter())
        .map(|r| r.start as u32..r.end as u32)
        .collect();
    let mut offset = 0u32;
    // The last three tokens that are not whitespace or comments, newest last.
    let mut last: [&str; 3] = [""; 3];
    // A run of line comments, one per line with nothing but indentation between them, is one
    // comment: a phrase that wraps from one line to the next is read whole.
    let mut joins = false;
    for token in rustc_lexer::tokenize(src, rustc_lexer::FrontmatterAllowed::No) {
        let len = token.len;
        let text = &src[offset as usize..(offset + len) as usize];
        let range = offset..offset + len;
        offset += len;
        match token.kind {
            rustc_lexer::TokenKind::LineComment { doc_style } | rustc_lexer::TokenKind::BlockComment { doc_style, .. } => {
                let body = comment_body(text);
                if doc_style.is_some() {
                    let mut at = range.start + DOC_MARKER as u32;
                    for line in body.split_inclusive('\n') {
                        let trimmed = line.trim_end_matches(['\n', '\r']).trim_start();
                        let lo = at + (line.len() - line.trim_start().len()) as u32;
                        found.docs.push((lo..lo + trimmed.len() as u32, trimmed.to_owned()));
                        at += line.len() as u32;
                    }
                }
                let line = matches!(token.kind, rustc_lexer::TokenKind::LineComment { .. });
                match found.comments.last_mut().filter(|_| joins && line) {
                    Some((run, joined)) => {
                        run.end = range.end;
                        joined.truncate(joined.trim_end().len());
                        joined.push(' ');
                        joined.push_str(body.trim_start());
                    }
                    None => found.comments.push((range, body.to_owned())),
                }
                joins = line;
                continue;
            }
            rustc_lexer::TokenKind::Whitespace => {
                joins &= text.matches('\n').count() == 1;
                continue;
            }
            rustc_lexer::TokenKind::Ident if last[2] == "fn" => found.fns.push((range, text.to_owned())),
            rustc_lexer::TokenKind::Literal { kind, .. } if matches!(last, ["[" | "(" | ",", "doc", "="]) => {
                if let Some(value) = str_value(text, kind) {
                    found.docs.push((range, value));
                }
            }
            _ => {}
        }
        joins = false;
        last = [last[1], last[2], text];
    }
    found
}

/// The value of a string literal token, with `\n` escapes read as line breaks; `None` for any
/// other literal.
fn str_value(text: &str, kind: rustc_lexer::LiteralKind) -> Option<String> {
    match kind {
        rustc_lexer::LiteralKind::Str { .. } => {
            Some(text.strip_prefix('"')?.strip_suffix('"')?.replace("\\n", "\n"))
        }
        rustc_lexer::LiteralKind::RawStr { n_hashes: Some(n) } => {
            let hashes = "#".repeat(n.into());
            let inner = text.strip_prefix('r')?.strip_prefix(hashes.as_str())?.strip_prefix('"')?;
            Some(inner.strip_suffix(hashes.as_str())?.strip_suffix('"')?.to_owned())
        }
        _ => None,
    }
}

/// One source file's tokens, at their spans in the source map.
fn file_tokens(file: &rustc_span::SourceFile, found: &mut Found) {
    let Some(src) = file.src.as_deref() else {
        return;
    };
    let at = |(r, text): (std::ops::Range<u32>, String)| {
        let lo = file.start_pos + rustc_span::BytePos(r.start);
        (rustc_span::Span::with_root_ctxt(lo, lo + rustc_span::BytePos(r.end - r.start)), text)
    };
    let scanned = scan(src);
    found.comments.extend(scanned.comments.into_iter().map(at));
    found.fns.extend(scanned.fns.into_iter().map(at));
    found.docs.extend(scanned.docs.into_iter().map(at));
    found.allows.extend(scanned.allows.into_iter().map(|r| at((r, String::new())).0));
}

declare_lint_pass!(P11Track => []);

/// Before expansion, while rustc still collects its dep-info: records every file the owner target
/// reads (the package's files and manifests), so cargo re-runs these lints when one of them
/// changes, as it does for the files the crate compiles. The early pass runs after dep-info is
/// written, too late to record them itself.
impl EarlyLintPass for P11Track {
    fn check_crate(&mut self, cx: &EarlyContext<'_>, _: &rustc_ast::Crate) {
        let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR") else {
            return;
        };
        let manifest_dir = Path::new(&manifest_dir);
        let sess = cx.sess();
        let manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap_or_default();
        let owner = comments::owner_target(&manifest, |p| manifest_dir.join(p).exists());
        if !crate_root(sess, manifest_dir).is_some_and(|root| owns_package(sess, &owner, &root)) {
            return;
        }
        let mut depinfo = sess.file_depinfo.borrow_mut();
        for path in comments::package_files(manifest_dir)
            .into_iter()
            .chain(manifests(manifest_dir))
        {
            depinfo.insert(rustc_span::Symbol::intern(&path.to_string_lossy()));
        }
    }
}

/// Whether this crate is its package's owner target, the one that checks the whole package.
fn owns_package(
    sess: &rustc_session::Session,
    owner: &Option<std::path::PathBuf>,
    root: &Path,
) -> bool {
    !sess.opts.test && owner.as_deref() == Some(root)
}

/// The crate root, relative to its package's manifest directory where it is under it.
fn crate_root(sess: &rustc_session::Session, manifest_dir: &Path) -> Option<std::path::PathBuf> {
    let cwd = std::env::current_dir().unwrap_or_default();
    let root = cwd.join(sess.local_crate_source_file()?.local_path()?);
    Some(
        root.strip_prefix(manifest_dir)
            .map(Path::to_path_buf)
            .unwrap_or(root),
    )
}

/// The tokens this crate checks. The package's owner target (`comments::owner_target`) reads
/// every file of the package, compiled or not; a loose single-file crate reads the files it
/// compiles; every other target of a package reads none, since its owner already did.
fn checked_tokens(cx: &EarlyContext<'_>, manifest_dir: &Path) -> Found {
    let sess = cx.sess();
    let cwd = std::env::current_dir().unwrap_or_default();
    let Some(root) = crate_root(sess, manifest_dir) else {
        return Found::default();
    };
    let manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap_or_default();
    let owner = comments::owner_target(&manifest, |p| manifest_dir.join(p).exists());
    let mut found = Found::default();
    if owns_package(sess, &owner, &root) {
        for path in comments::package_files(manifest_dir) {
            if let Ok(file) = sess.source_map().load_file(&path) {
                file_tokens(&file, &mut found);
            }
        }
    } else if comments::loose(&root) {
        for file in sess.source_map().files().iter() {
            let rustc_span::FileName::Real(real) = &file.name else {
                continue;
            };
            let local = !file.is_imported()
                && real
                    .local_path()
                    .is_some_and(|p| comments::scanned(&cwd.join(p), manifest_dir));
            if local {
                file_tokens(file, &mut found);
            }
        }
    }
    found
}

/// A source file's path on this host, absolute.
fn file_path(file: &rustc_span::SourceFile) -> Option<std::path::PathBuf> {
    let rustc_span::FileName::Real(real) = &file.name else {
        return None;
    };
    let (dir, _) = real.embeddable_name(rustc_span::RemapPathScopeComponents::DIAGNOSTICS);
    Some(dir.join(real.local_path()?))
}

/// Whether a file is generated: under this crate's `OUT_DIR`, or under a `target` directory.
fn generated(path: &Path) -> bool {
    std::env::var_os("OUT_DIR").is_some_and(|out| path.starts_with(out))
        || path
            .components()
            .any(|c| c == std::path::Component::Normal("target".as_ref()))
}

/// Whether the package token walk reads this attribute and flags it itself: it sits, as an allow,
/// in a source file outside every `target` and `OUT_DIR`.
fn read_by_token_walk(cx: &EarlyContext<'_>, span: rustc_span::Span) -> bool {
    let file = cx.sess().source_map().lookup_source_file(span.lo());
    let (Some(path), Some(src)) = (file_path(&file), file.src.as_deref()) else {
        return false;
    };
    let (lo, hi) = (
        (span.lo() - file.start_pos).0 as usize,
        (span.hi() - file.start_pos).0 as usize,
    );
    !generated(&path)
        && allows::lint_allows(src)
            .iter()
            .any(|at| at.start <= lo && hi <= at.end)
}

/// The repository this package is in: the nearest directory at or above it holding `.git`.
fn repository(manifest_dir: &Path) -> Option<&Path> {
    manifest_dir.ancestors().find(|d| d.join(".git").exists())
}

/// Whether an attribute the token walk doesn't flag is this repository's to fix: written in
/// generated code (`OUT_DIR`, the source of an `include!`), or emitted by a macro defined in the
/// repository. An allow a dependency's or the compiler's macro emits (a derive's, `thread_local!`'s)
/// is not, even where the macro gives it the span of the item it derives for, as clap's derive
/// does: such a span has no expansion to name the macro, and the source under it has no allow.
fn emitted_here(cx: &EarlyContext<'_>, span: rustc_span::Span, manifest_dir: &Path) -> bool {
    let file = cx.sess().source_map().lookup_source_file(span.lo());
    if file_path(&file).is_some_and(|path| generated(&path)) {
        return true;
    }
    if !span.from_expansion() {
        return false;
    }
    let def_site = span.ctxt().outer_expn_data().def_site;
    if def_site.is_dummy() {
        return false;
    }
    let file = cx.sess().source_map().lookup_source_file(def_site.lo());
    file_path(&file)
        .zip(repository(manifest_dir))
        .is_some_and(|(path, repo)| path.starts_with(repo))
}

fn escape_hatch(name: &str) -> bool {
    name == "from_untyped" || name.starts_with("conflated_with_")
}

impl EarlyLintPass for P11 {
    /// The allows the token walk can't see: those in generated code and those a macro emits.
    fn check_attribute(&mut self, cx: &EarlyContext<'_>, attr: &rustc_ast::Attribute) {
        if !allows::OPT_OUTS
            .iter()
            .any(|name| attr.name().is_some_and(|n| n.as_str() == *name))
        {
            return;
        }
        let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR") else {
            return;
        };
        if !read_by_token_walk(cx, attr.span)
            && emitted_here(cx, attr.span, Path::new(&manifest_dir))
        {
            span_lint_and_help(cx, P11_LINT_ALLOW, attr.span, ALLOW_MSG, None, ALLOW_HELP);
        }
    }

    fn check_crate(&mut self, cx: &EarlyContext<'_>, krate: &rustc_ast::Crate) {
        let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR") else {
            return;
        };
        let manifest_dir = Path::new(&manifest_dir);
        let found = checked_tokens(cx, manifest_dir);
        for (span, body) in &found.comments {
            check_comment(cx, *span, body, "");
        }
        for (span, text) in &found.docs {
            crate::p12::check_doc(cx, *span, text);
        }
        for span in &found.allows {
            span_lint_and_help(cx, P11_LINT_ALLOW, *span, ALLOW_MSG, None, ALLOW_HELP);
        }
        for (span, name) in found.fns.iter().filter(|(_, name)| escape_hatch(name)) {
            span_lint_and_help(
                cx,
                P11_ESCAPE_HATCH_CONSTRUCTOR,
                *span,
                format!(
                    "P11: `{name}` is an escape-hatch constructor; a checked type has one checking constructor, the only way in"
                ),
                None,
                "delete it, and mint the value through the type's checking constructor",
            );
        }
        let manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap_or_default();
        let owner = comments::owner_target(&manifest, |p| manifest_dir.join(p).exists());
        let owns = crate_root(cx.sess(), manifest_dir)
            .is_some_and(|root| owns_package(cx.sess(), &owner, &root));
        if owns {
            let at = krate.spans.inner_span.shrink_to_lo();
            for (line, body) in comments::toml_comments(&manifest) {
                check_comment(cx, at, body, &format!(" (Cargo.toml:{line})"));
            }
            for path in manifests(manifest_dir) {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                for name in comments::lint_opt_outs(&text) {
                    span_lint_and_help(
                        cx,
                        P11_LINT_OPT_OUT,
                        at,
                        format!(
                            "P11: `{}` sets the level of `{name}`; no site opts out of a purity rule",
                            path.display()
                        ),
                        None,
                        "delete the entry, and fix the code the lint flags",
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(src: &str) -> Vec<(&str, String)> {
        scan(src).docs.into_iter().map(|(r, text)| (&src[r.start as usize..r.end as usize], text)).collect()
    }

    #[test]
    fn doc_text_is_read_from_doc_comments_and_doc_attributes_only() {
        let src = "/// a\n//! b\n/** c\n * d */\n// e\n/* f */\n//// g\n#[doc = \"h\\ni\"]\n#[doc = r#\"j\"#]\nfn x() { let doc = \"k\"; }";
        let found = docs(src);
        let texts: Vec<_> = found.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(texts, ["a", "b", "c", "* d ", "h\ni", "j"]);
        assert_eq!(found[0].0, "a");
        assert_eq!(found[3].0, "* d ");
        assert_eq!(found[4].0, "\"h\\ni\"");
    }

    #[test]
    fn a_fence_in_a_plain_comment_or_a_string_is_not_doc_text() {
        let src = "// ```compile_fail\n/* ```compile_fail */\nfn f() -> &'static str { \"```compile_fail\" }";
        assert!(docs(src).is_empty());
    }

    #[test]
    fn fn_names_follow_the_fn_keyword_across_comments() {
        let names: Vec<_> = scan("fn a() {} fn /* c */ b() {} let fn_ = 1;").fns.into_iter().map(|(_, n)| n).collect();
        assert_eq!(names, ["a", "b"]);
    }
}
