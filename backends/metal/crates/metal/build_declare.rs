// SPDX-License-Identifier: Apache-2.0
//! THE KERNEL DECLARATIONS — a kernel's identity, stated once, beside the instantiations it names.
//!
//! A shader states, beside its instantiations, what each family of them is:
//!
//! ```text
//! SCRATCHY_DECLARE(rmsnorm, kernel(RmsNorm), work(Computes), seq_scope(AllRows),
//!                  symbol(rmsnorm_{act}_s_{scale}_specialized), act: MetalDtype, scale: ScaleDtype)
//! ```
//!
//! and, once for every shader (`shaders/baked.h`) or for its own, what each axis's values are:
//!
//! ```text
//! SCRATCHY_AXIS(MetalDtype, f16 = F16, bf16 = Bf16)          // a tag map onto a Rust enum
//! SCRATCHY_AXIS(PackedBits: u32, 2 = B2, 3 = B3, 4 = B4)     // a numeric axis, its enum emitted
//! SCRATCHY_AXIS(CastName = CastDtype, float16 = F16, …)      // another spelling of an enum
//! ```
//!
//! Both expand to nothing (`shaders/baked.h`); this file reads them as text. The instantiations
//! themselves stay where they are: each shader is run through the C preprocessor with
//! `SCRATCHY_LIST_KERNELS` defined, which turns every `SCRATCHY_KERNEL(sym, …)` into a marker, so
//! the list of symbols is exactly the list the shader compiles. The build fails unless:
//! - every listed symbol matches exactly one declaration's `symbol(…)` pattern;
//! - every declaration's symbols are the full product of its axes' values: each family is total,
//!   a function from its axes to a kernel that exists, and never an `Option`;
//! - no kernel sits under a conditional the listing could read otherwise than the bake
//!   ([`guard_conditionals`]): only `#if SCRATCHY_COMPILES(…)` and include guards.
//!
//! Emitted (`$OUT_DIR/kernels.rs`):
//! - per numeric axis, its enum (`new`, `of`, `get`, `ALL`, `VALUES`);
//! - `KernelId`, one variant per `kernel(…)` name, with `seq_scope()` and `work()` from the
//!   declarations naming it (which must agree);
//! - per declaration, `pub const fn <name>(<axes>)` returning its `Kernel` (a tape kernel) or
//!   `Symbol` (a kernel no tape names): one arm an instantiated symbol, its library the shader's
//!   file stem;
//! - per `twin(<relation>, <family>)` clause, `<relation>_twin(function)`: a symbol of the
//!   declaring family to its twin's symbol at the same axes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// What the listing makes of an instantiation (`baked.h`'s listing-mode `SCRATCHY_KERNEL`): the
/// marker, then the symbol.
const MARKER: &str = "@@KERNEL";

/// One `SCRATCHY_DECLARE`.
struct Decl {
    library: String,
    name: String,
    kernel: Option<String>,
    work: Option<String>,
    seq_scope: Option<String>,
    symbol: Vec<Seg>,
    /// Each axis: its name and its values.
    axes: Vec<(String, Axis)>,
    /// `twin(relation, family)` clauses.
    twins: Vec<(String, String)>,
    doc: Vec<String>,
}

/// A piece of a symbol pattern: literal text, or the axis at an index of [`Decl::axes`].
enum Seg {
    Lit(String),
    Hole(usize),
}

/// An axis's values: its Rust type, and each value's tag in a symbol beside its Rust expression.
#[derive(Clone)]
struct Axis {
    ty: String,
    tags: Vec<(String, String)>,
}

/// A numeric axis whose enum this file emits: `SCRATCHY_AXIS(Name: u32, 32 = G32, …)`.
struct NumericAxis {
    name: String,
    doc: Vec<String>,
    /// Each value: its number and its variant.
    values: Vec<(String, String)>,
}

/// `src` with its `//` and `/* */` comments blanked to spaces: every byte at its offset in `src`.
fn strip_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        let end = if b[i..].starts_with(b"//") {
            i + b[i..]
                .iter()
                .position(|&c| c == b'\n')
                .unwrap_or(b.len() - i)
        } else if b[i..].starts_with(b"/*") {
            i + 2
                + b[i + 2..]
                    .windows(2)
                    .position(|w| w == b"*/")
                    .map_or(b.len() - i - 2, |p| p + 2)
        } else {
            i += 1;
            continue;
        };
        for c in &mut out[i..end] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
        i = end;
    }
    String::from_utf8(out).expect("blanking ASCII comment bytes keeps UTF-8")
}

/// The text inside the parenthesis opening at byte `open`, and the byte after its close.
fn balanced(s: &str, open: usize) -> (&str, usize) {
    let mut depth = 0usize;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return (&s[open + 1..open + i], open + i + 1);
                }
            }
            _ => {}
        }
    }
    panic!("SCRATCHY_DECLARE: unbalanced parenthesis");
}

/// `s` split at its commas outside parentheses and brackets, each piece trimmed.
fn top_level_items(s: &str) -> Vec<String> {
    let (mut items, mut depth, mut cur) = (Vec::new(), 0usize, String::new());
    for c in s.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                items.push(cur.trim().to_string());
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        items.push(cur.trim().to_string());
    }
    items
}

/// The `//` comment lines directly above byte `at` of `src`, top first, markers stripped; a
/// section banner (`// ── … ──`) is not a declaration's doc.
fn doc_above(src: &str, at: usize) -> Vec<String> {
    let mut doc: Vec<String> = src[..at]
        .lines()
        .rev()
        .skip(1)
        .map(str::trim)
        .take_while(|l| l.starts_with("//"))
        .map(|l| l.trim_start_matches('/').trim().to_string())
        .filter(|l| !l.starts_with('─'))
        .collect();
    doc.reverse();
    doc
}

/// Every invocation of macro `key` (`"SCRATCHY_DECLARE("`) in `src`, outside comments and
/// `#define`s: its argument text and the byte it starts at.
fn invocations<'a>(code: &'a str, key: &str) -> Vec<(&'a str, usize)> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(off) = code[from..].find(key) {
        let at = from + off;
        let (body, end) = balanced(code, at + key.len() - 1);
        from = end;
        if !code[..at].trim_end().ends_with("#define") {
            found.push((body, at));
        }
    }
    found
}

/// `tag = Variant` items, as (tag, variant).
fn tag_items(items: &[String], at: &str) -> Vec<(String, String)> {
    (items.iter())
        .map(|t| {
            let (tag, v) = (t.split_once('='))
                .unwrap_or_else(|| panic!("{at}: an axis value is `tag = Variant`, not `{t}`"));
            (tag.trim().to_string(), v.trim().to_string())
        })
        .collect()
}

/// Every `SCRATCHY_AXIS` of the file at `path`: the named axes and the numeric axes it declares.
fn read_axes(path: &Path, named: &mut BTreeMap<String, Axis>, numeric: &mut Vec<NumericAxis>) {
    let Ok(src) = std::fs::read_to_string(path) else {
        return;
    };
    let code = strip_comments(&src);
    for (body, at) in invocations(&code, "SCRATCHY_AXIS(") {
        let items = top_level_items(body);
        let place = format!("{}: SCRATCHY_AXIS({})", path.display(), items[0]);
        let tags = tag_items(&items[1..], &place);
        let (name, axis) = if let Some((name, ty)) = items[0].split_once(':') {
            assert_eq!(ty.trim(), "u32", "{place}: a numeric axis is `Name: u32`");
            let name = name.trim().to_string();
            numeric.push(NumericAxis {
                name: name.clone(),
                doc: doc_above(&src, at),
                values: tags.clone(),
            });
            let axis = Axis {
                ty: name.clone(),
                tags: (tags.iter())
                    .map(|(n, v)| (n.clone(), format!("{name}::{v}")))
                    .collect(),
            };
            (name, axis)
        } else {
            let (name, ty) = (items[0].split_once('='))
                .map_or((items[0].trim(), items[0].trim()), |(n, t)| {
                    (n.trim(), t.trim())
                });
            let axis = Axis {
                ty: ty.to_string(),
                tags: (tags.iter())
                    .map(|(t, v)| (t.clone(), format!("{ty}::{v}")))
                    .collect(),
            };
            (name.to_string(), axis)
        };
        assert!(
            named.insert(name.clone(), axis).is_none(),
            "{place}: axis `{name}` is declared twice"
        );
    }
}

/// An axis from its spec in a declaration: a declared axis's name, or `Type[tag = Variant, …]`.
fn axis_of(spec: &str, named: &BTreeMap<String, Axis>, at: &str) -> Axis {
    match spec.split_once('[') {
        Some((ty, rest)) => {
            let body = (rest.strip_suffix(']'))
                .unwrap_or_else(|| panic!("{at}: an axis tag map closes with `]`"));
            let ty = ty.trim();
            Axis {
                ty: ty.to_string(),
                tags: tag_items(&top_level_items(body), at)
                    .into_iter()
                    .map(|(t, v)| (t, format!("{ty}::{v}")))
                    .collect(),
            }
        }
        None => named.get(spec).cloned().unwrap_or_else(|| {
            panic!("{at}: axis type `{spec}` is no SCRATCHY_AXIS, nor a `{spec}[tag = Variant, …]`")
        }),
    }
}

/// Every `SCRATCHY_DECLARE` of the shader `library`, whose source is `src`.
fn declarations(library: &str, src: &str, named: &BTreeMap<String, Axis>) -> Vec<Decl> {
    let code = strip_comments(src);
    let mut decls = Vec::new();
    for (body, at) in invocations(&code, "SCRATCHY_DECLARE(") {
        let items = top_level_items(body);
        let mut d = Decl {
            library: library.to_string(),
            name: items[0].clone(),
            kernel: None,
            work: None,
            seq_scope: None,
            symbol: Vec::new(),
            axes: Vec::new(),
            twins: Vec::new(),
            doc: doc_above(src, at),
        };
        let place = format!("{library}::{}", d.name);
        let mut pattern = None;
        for item in &items[1..] {
            if let Some((axis, spec)) = item.split_once(':') {
                let axis_ty = axis_of(spec.trim(), named, &place);
                d.axes.push((axis.trim().to_string(), axis_ty));
                continue;
            }
            let open = item
                .find('(')
                .unwrap_or_else(|| panic!("{place}: `{item}` is not a clause"));
            let (arg, _) = balanced(item, open);
            let arg = arg.trim().to_string();
            match &item[..open] {
                "kernel" => d.kernel = Some(arg),
                "work" => d.work = Some(arg),
                "seq_scope" => d.seq_scope = Some(arg),
                "symbol" => pattern = Some(arg),
                "twin" => {
                    let (rel, fam) = (arg.split_once(','))
                        .unwrap_or_else(|| panic!("{place}: `twin(relation, family)`"));
                    d.twins
                        .push((rel.trim().to_string(), fam.trim().to_string()));
                }
                other => panic!("{place}: unknown SCRATCHY_DECLARE clause `{other}`"),
            }
        }
        let pattern = pattern.unwrap_or_else(|| panic!("{place}: no symbol(…)"));
        let mut rest = pattern.as_str();
        while let Some(open) = rest.find('{') {
            if open > 0 {
                d.symbol.push(Seg::Lit(rest[..open].to_string()));
            }
            let close = open + rest[open..].find('}').expect("unclosed `{` in symbol(…)");
            let axis = &rest[open + 1..close];
            let ix = (d.axes.iter().position(|(a, _)| a == axis))
                .unwrap_or_else(|| panic!("{place}: `{{{axis}}}` has no axis"));
            d.symbol.push(Seg::Hole(ix));
            rest = &rest[close + 1..];
        }
        if !rest.is_empty() {
            d.symbol.push(Seg::Lit(rest.to_string()));
        }
        let tape = [&d.kernel, &d.work, &d.seq_scope].map(Option::is_some);
        assert!(
            tape.iter().all(|&t| t) || tape.iter().all(|&t| !t),
            "{place}: a tape kernel states kernel(…), work(…) and seq_scope(…) together"
        );
        decls.push(d);
    }
    decls
}

/// `items` as one Rust expression or pattern: the item alone, else their tuple.
fn tuple(items: &[impl AsRef<str>]) -> String {
    match items {
        [one] => one.as_ref().to_string(),
        _ => format!(
            "({})",
            items
                .iter()
                .map(AsRef::as_ref)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The value index of each axis of `sym` under `d`'s pattern, if it matches.
fn matches(d: &Decl, sym: &str) -> Option<Vec<usize>> {
    /// The ways the segments from `seg` on match `rest`, each as its axes' value indices.
    fn go(d: &Decl, seg: usize, rest: &str) -> Option<Vec<(usize, usize)>> {
        let Some(s) = d.symbol.get(seg) else {
            return rest.is_empty().then(Vec::new);
        };
        match s {
            Seg::Lit(l) => go(d, seg + 1, rest.strip_prefix(l.as_str())?),
            Seg::Hole(ix) => (d.axes[*ix].1.tags.iter().enumerate())
                .filter(|(_, (tag, _))| rest.starts_with(tag.as_str()))
                .find_map(|(v, (tag, _))| {
                    let mut vals = go(d, seg + 1, &rest[tag.len()..])?;
                    vals.push((*ix, v));
                    Some(vals)
                }),
        }
    }
    go(d, 0, sym).map(|vals| {
        let mut by_axis = vec![0; d.axes.len()];
        for (ix, v) in vals {
            by_axis[ix] = v;
        }
        by_axis
    })
}

/// The kernel symbols the shader at `path` compiles: its `SCRATCHY_KERNEL`s, through the C
/// preprocessor in listing mode, and its plain (non-template) kernels.
fn listed_symbols(path: &Path, shader_dir: &Path, out_dir: &Path, stub: &Path) -> BTreeSet<String> {
    let out = Command::new("cc")
        .args(["-E", "-P", "-x", "c", "-w", "-DSCRATCHY_LIST_KERNELS"])
        .arg("-isystem")
        .arg(stub)
        .arg("-I")
        .arg(out_dir)
        .arg("-I")
        .arg(shader_dir)
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("listing {}: cc: {e}", path.display()));
    assert!(
        out.status.success(),
        "listing {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("preprocessed shader is UTF-8");
    let mut syms = BTreeSet::new();
    for piece in text.split(MARKER).skip(1) {
        let sym = piece
            .split_whitespace()
            .next()
            .expect("a listed kernel names its symbol");
        syms.insert(sym.to_string());
    }
    syms.extend(plain_kernels(&text));
    syms
}

/// Whether byte `i` of `s` starts or ends an identifier.
fn ident_byte(s: &str, i: usize) -> bool {
    s.as_bytes()
        .get(i)
        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// The plain kernels `text` defines: `kernel void f(` or `[[kernel, …]] void f(`, however spaced,
/// and not a template's (an explicit instantiation is a `SCRATCHY_KERNEL`).
fn plain_kernels(text: &str) -> Vec<String> {
    plain_kernel_sites(text)
        .into_iter()
        .map(|(f, _)| f)
        .collect()
}

/// [`plain_kernels`], each with the byte its `kernel` keyword starts at.
fn plain_kernel_sites(text: &str) -> Vec<(String, usize)> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(off) = text[from..].find("kernel") {
        let at = from + off;
        from = at + "kernel".len();
        if (at > 0 && ident_byte(text, at - 1)) || ident_byte(text, from) {
            continue;
        }
        // Inside an attribute list: past its `]]`.
        let (open, close) = (text[..at].rfind("[["), text[..at].rfind("]]"));
        let mut after = match (open, close) {
            (Some(o), c) if c.is_none_or(|c| c < o) => {
                let Some(end) = text[from..].find("]]") else {
                    break;
                };
                &text[from + end + 2..]
            }
            _ => &text[from..],
        };
        // Any further attribute lists before the return type.
        while let Some(rest) = after.trim_start().strip_prefix("[[") {
            let Some(end) = rest.find("]]") else {
                break;
            };
            after = &rest[end + 2..];
        }
        let Some(rest) = after.trim_start().strip_prefix("void") else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let ident: String = (rest.trim_start().chars())
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let head = text[..at].rfind([';', '}']).map_or(0, |i| i + 1);
        if ident.is_empty() || text[head..at].contains("template") {
            continue;
        }
        found.push((ident, at));
    }
    found
}

/// Every file under `dir`, recursively.
fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir)
        .expect("read a shader directory")
        .flatten()
    {
        let p = e.path();
        if p.is_dir() {
            walk(&p, found);
        } else {
            found.push(p);
        }
    }
}

/// Every `#include <…>` header a shader names, as an empty file under `stub`, so the listing
/// preprocessor resolves them without the Metal toolchain.
fn write_stub_headers(sources: &[PathBuf], stub: &Path) {
    let mut found = BTreeSet::new();
    for p in sources {
        if let Ok(src) = std::fs::read_to_string(p) {
            for l in src.lines() {
                if let Some(rest) = l.trim().strip_prefix("#include <") {
                    found.insert(rest.trim_end_matches('>').to_string());
                }
            }
        }
    }
    for h in found {
        let p = stub.join(&h);
        std::fs::create_dir_all(p.parent().expect("a header has a directory")).expect("stub dir");
        std::fs::write(&p, "").expect("write stub header");
    }
}

/// ⛔ THE LISTING IS THE BAKE'S. The listing preprocesses a shader with no constant defined and
/// every `SCRATCHY_COMPILES(…)` true; the bake compiles one kernel with its constants defined. A
/// kernel under any other conditional could be in one and not the other, so none is: a kernel
/// site — a `SCRATCHY_KERNEL`, a macro whose body holds one, an `#include` of a file holding one,
/// or a plain kernel's definition — sits only under `#if SCRATCHY_COMPILES(…)` (or several, `||`)
/// and include guards, never in an `#else` branch.
fn guard_conditionals(sources: &[PathBuf]) {
    let texts: Vec<(&PathBuf, String)> = (sources.iter())
        .filter_map(|p| Some((p, strip_comments(&std::fs::read_to_string(p).ok()?))))
        .collect();
    // The macros that instantiate kernels — the one the listing turns into the marker, and every
    // macro whose body names one of them — to a fixed point.
    let mut sites: BTreeSet<String> = (texts.iter())
        .flat_map(|(_, text)| defines(text))
        .filter(|(_, body)| body.contains(MARKER))
        .map(|(name, _)| name)
        .collect();
    assert!(
        !sites.is_empty(),
        "no macro expands to the listing's {MARKER} marker"
    );
    loop {
        let before = sites.len();
        for (_, text) in &texts {
            for (name, body) in defines(text) {
                if sites.iter().any(|s| mentions(&body, s)) {
                    sites.insert(name);
                }
            }
        }
        if sites.len() == before {
            break;
        }
    }
    let file_name = |p: &Path| p.file_name().and_then(|s| s.to_str()).map(str::to_string);
    let holders: BTreeSet<String> = (texts.iter())
        .filter(|(_, t)| {
            sites.iter().any(|s| uses(t, s)) || !plain_kernels(&without_defines(t)).is_empty()
        })
        .filter_map(|(p, _)| file_name(p))
        .collect();
    let mut offenders = Vec::new();
    for (path, text) in &texts {
        // Each open conditional: whether a kernel may sit under it.
        let mut open: Vec<bool> = Vec::new();
        let lines: Vec<&str> = text.lines().collect();
        let plain_lines: BTreeSet<usize> = (plain_kernel_sites(text).into_iter())
            .map(|(_, at)| text[..at].matches('\n').count())
            .collect();
        let mut in_define = false;
        for (n, line) in lines.iter().enumerate() {
            let t = line.trim();
            let continued = t.ends_with('\\');
            if in_define {
                in_define = continued;
                continue;
            }
            if let Some(d) = t.strip_prefix('#') {
                let d = d.trim_start();
                if d.starts_with("define") {
                    in_define = continued;
                } else if let Some(cond) = d.strip_prefix("ifndef") {
                    let guard = cond.trim();
                    let next = lines[n + 1..]
                        .iter()
                        .map(|l| l.trim())
                        .find(|l| !l.is_empty());
                    open.push(next.is_some_and(|l| {
                        l.strip_prefix('#')
                            .map(str::trim_start)
                            .and_then(|l| l.strip_prefix("define"))
                            .is_some_and(|l| l.trim() == guard)
                    }));
                } else if let Some(cond) = d.strip_prefix("if") {
                    let mut cond = cond.trim().trim_end_matches('\\').to_string();
                    let mut k = n;
                    while lines[k].trim().ends_with('\\') {
                        k += 1;
                        cond.push_str(lines[k].trim().trim_end_matches('\\'));
                    }
                    open.push(!cond.starts_with("def") && cond.split("||").all(compiles_probe));
                } else if d.starts_with("el") {
                    if let Some(top) = open.last_mut() {
                        *top = false;
                    }
                } else if d.starts_with("endif") {
                    open.pop();
                } else if let Some(inc) = d.strip_prefix("include") {
                    let inc = inc.trim().trim_matches(['"', '<', '>']);
                    let leaf = Path::new(inc).file_name().and_then(|s| s.to_str());
                    if leaf.is_some_and(|l| holders.contains(l)) && open.contains(&false) {
                        offenders.push(format!("{}:{}: {t}", path.display(), n + 1));
                    }
                }
                continue;
            }
            let site = sites.iter().any(|s| uses(line, s)) || plain_lines.contains(&n);
            if site && open.contains(&false) {
                offenders.push(format!("{}:{}: {t}", path.display(), n + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "kernels under a conditional the listing does not read as the bake does (only \
         `#if SCRATCHY_COMPILES(…)` and include guards may hold one):\n  {}",
        offenders.join("\n  ")
    );
}

/// Whether `piece` of an `#if` condition is exactly `SCRATCHY_COMPILES(<symbol>)`, nothing beside
/// it: the one probe the listing reads as true and the bake as true for that kernel alone. Any
/// other term (`&& !defined(…)`, a negation) could hold in one and not the other.
fn compiles_probe(piece: &str) -> bool {
    (piece.trim().strip_prefix("SCRATCHY_COMPILES("))
        .and_then(|rest| rest.strip_suffix(')'))
        .is_some_and(|sym| {
            let sym = sym.trim();
            !sym.is_empty() && sym.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        })
}

/// Every `#define NAME(…) body` of `text` (continuation lines joined), as (NAME, body).
fn defines(text: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let Some(rest) = (line.trim().strip_prefix('#'))
            .map(str::trim_start)
            .and_then(|l| l.strip_prefix("define"))
        else {
            continue;
        };
        let mut body = rest.trim_end_matches('\\').to_string();
        let mut continued = line.trim_end().ends_with('\\');
        while continued {
            let Some(next) = lines.next() else { break };
            continued = next.trim_end().ends_with('\\');
            body.push(' ');
            body.push_str(next.trim_end_matches('\\'));
        }
        let body = body.trim();
        let name: String = (body.chars())
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        found.push((name.clone(), body[name.len()..].to_string()));
    }
    found
}

/// `text` without its `#define`s.
fn without_defines(text: &str) -> String {
    let mut out = String::new();
    let mut in_define = false;
    for line in text.lines() {
        let t = line.trim();
        let continued = t.ends_with('\\');
        if in_define
            || t.strip_prefix('#')
                .is_some_and(|d| d.trim_start().starts_with("define"))
        {
            in_define = continued;
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Whether `text` names the identifier `name`.
fn mentions(text: &str, name: &str) -> bool {
    text.match_indices(name)
        .any(|(i, _)| !(i > 0 && ident_byte(text, i - 1)) && !ident_byte(text, i + name.len()))
}

/// Whether `text` invokes the macro `name` (outside a `#define`).
fn uses(text: &str, name: &str) -> bool {
    let text = without_defines(text);
    text.match_indices(name).any(|(i, _)| {
        !(i > 0 && ident_byte(&text, i - 1)) && text[i + name.len()..].trim_start().starts_with('(')
    })
}

/// The values of the numeric axis `name` (`SCRATCHY_AXIS(name: u32, …)`) the shaders under
/// `shader_dir` declare, in their order: what `build.rs` instantiates a generated header over.
pub fn numeric_axis(shader_dir: &Path, name: &str) -> Vec<u32> {
    let mut files = Vec::new();
    walk(shader_dir, &mut files);
    let (mut named, mut numeric) = (BTreeMap::new(), Vec::new());
    for f in &files {
        read_axes(f, &mut named, &mut numeric);
    }
    let axis = (numeric.iter().find(|a| a.name == name))
        .unwrap_or_else(|| panic!("no numeric SCRATCHY_AXIS `{name}`"));
    (axis.values.iter())
        .map(|(n, _)| n.parse().expect("a numeric axis value is a number"))
        .collect()
}

/// Translate every shader's declarations into `$OUT_DIR/kernels.rs`.
pub fn translate(shaders: &[PathBuf], shader_dir: &Path, out_dir: &Path) {
    let mut sources = Vec::new();
    walk(shader_dir, &mut sources);
    for e in std::fs::read_dir(out_dir).expect("read OUT_DIR").flatten() {
        if e.path().extension().is_some_and(|x| x == "h") {
            sources.push(e.path());
        }
    }
    sources.sort();
    let stub = out_dir.join("declare_stub");
    write_stub_headers(&sources, &stub);
    guard_conditionals(&sources);
    let (mut named, mut numeric) = (BTreeMap::new(), Vec::new());
    for f in &sources {
        read_axes(f, &mut named, &mut numeric);
    }
    let mut decls = Vec::new();
    let mut unmatched = Vec::new();
    // Per declaration: its arms, (axis value indices, symbol).
    let mut arms: Vec<Vec<(Vec<usize>, String)>> = Vec::new();
    for path in shaders {
        let library = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("shader stem")
            .to_string();
        let src = std::fs::read_to_string(path).expect("read shader");
        let own = declarations(&library, &src, &named);
        let first = decls.len();
        arms.extend(own.iter().map(|_| Vec::new()));
        decls.extend(own);
        for sym in listed_symbols(path, shader_dir, out_dir, &stub) {
            let hits: Vec<(usize, Vec<usize>)> = (first..decls.len())
                .filter_map(|i| matches(&decls[i], &sym).map(|v| (i, v)))
                .collect();
            match hits.as_slice() {
                [(i, vals)] => arms[*i].push((vals.clone(), sym)),
                [] => unmatched.push(format!("{library}: {sym}")),
                many => panic!(
                    "{library}: `{sym}` matches {} declarations: {}",
                    many.len(),
                    (many.iter().map(|(i, _)| decls[*i].name.as_str()))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }
        }
    }
    assert!(
        unmatched.is_empty(),
        "kernels no SCRATCHY_DECLARE names:\n  {}",
        unmatched.join("\n  ")
    );
    for (d, a) in decls.iter().zip(&arms) {
        total(d, a);
    }
    std::fs::write(out_dir.join("kernels.rs"), emit(&numeric, &decls, &arms))
        .expect("write kernels.rs");
}

/// ⛔ A FAMILY IS TOTAL: its symbols are every combination of its axes' values, each once — so
/// its function returns a kernel that exists for every argument, and no caller unwraps one.
fn total(d: &Decl, arms: &[(Vec<usize>, String)]) {
    let sizes: Vec<usize> = d.axes.iter().map(|(_, a)| a.tags.len()).collect();
    let mut seen = BTreeMap::new();
    for (vals, sym) in arms {
        if let Some(prior) = seen.insert(vals.clone(), sym) {
            panic!(
                "{}::{}: `{sym}` and `{prior}` are one combination",
                d.library, d.name
            );
        }
    }
    let mut missing = Vec::new();
    let mut combo = vec![0; sizes.len()];
    'all: loop {
        if !seen.contains_key(&combo) {
            let named: Vec<String> = (combo.iter().zip(&d.axes))
                .map(|(&v, (axis, a))| format!("{axis} = {}", a.tags[v].0))
                .collect();
            missing.push(named.join(", "));
        }
        for i in (0..combo.len()).rev() {
            combo[i] += 1;
            if combo[i] < sizes[i] {
                continue 'all;
            }
            combo[i] = 0;
        }
        break;
    }
    assert!(
        missing.is_empty(),
        "{}::{}: not instantiated at {} of its axes' {} combinations — instantiate them, or \
         narrow an axis to the values it is instantiated at:\n  {}",
        d.library,
        d.name,
        missing.len(),
        sizes.iter().product::<usize>(),
        missing.join("\n  ")
    );
}

/// The Rust source of a numeric axis's enum.
fn emit_numeric(s: &mut String, a: &NumericAxis) {
    let name = &a.name;
    for l in &a.doc {
        s.push_str(&format!("/// {l}\n"));
    }
    let variants: Vec<&str> = a.values.iter().map(|(_, v)| v.as_str()).collect();
    let n = variants.len();
    s.push_str(&format!(
        "#[derive(Clone, Copy, PartialEq, Eq, Hash)]\npub enum {name} {{\n    {},\n}}\n\n",
        variants.join(",\n    ")
    ));
    s.push_str(&format!("impl {name} {{\n"));
    s.push_str(&format!(
        "    /// Every value, in its declaration's order.\n    pub const ALL: [Self; {n}] = [{}];\n\n",
        (variants.iter().map(|v| format!("Self::{v}")))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    s.push_str(&format!(
        "    /// Every value's number, in [`Self::ALL`]'s order.\n    pub const VALUES: [u32; {n}] = [{}];\n\n",
        (a.values.iter().map(|(v, _)| v.as_str()))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    s.push_str(&format!(
        "    /// `v` as a [`{name}`]; `None` for a number no kernel is instantiated at.\n    \
         pub const fn new(v: u32) -> Option<Self> {{\n        match v {{\n"
    ));
    for (v, var) in &a.values {
        s.push_str(&format!("            {v} => Some(Self::{var}),\n"));
    }
    s.push_str("            _ => None,\n        }\n    }\n\n");
    s.push_str(&format!(
        "    /// `v` as a [`{name}`], for a const context: a number no kernel is instantiated at \
         fails the build there.\n    pub const fn of(v: u32) -> Self {{\n        match Self::new(v) {{\n            \
         Some(x) => x,\n            None => panic!(\"no kernel is instantiated at this {name}\"),\n        \
         }}\n    }}\n\n"
    ));
    s.push_str("    /// Its number.\n    pub const fn get(self) -> u32 {\n        match self {\n");
    for (v, var) in &a.values {
        s.push_str(&format!("            Self::{var} => {v},\n"));
    }
    s.push_str("        }\n    }\n}\n\n");
    s.push_str(&format!(
        "impl core::fmt::Debug for {name} {{\n    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> \
         core::fmt::Result {{\n        f.debug_tuple(\"{name}\").field(&self.get()).finish()\n    }}\n}}\n\n\
         impl serde::Serialize for {name} {{\n    fn serialize<S: serde::Serializer>(&self, s: S) -> \
         Result<S::Ok, S::Error> {{\n        s.serialize_newtype_struct(\"{name}\", &self.get())\n    }}\n}}\n\n"
    ));
}

/// The Rust source of the declarations' items.
fn emit(numeric: &[NumericAxis], decls: &[Decl], arms: &[Vec<(Vec<usize>, String)>]) -> String {
    let mut kernels: BTreeMap<&str, (&str, &str, &[String])> = BTreeMap::new();
    for d in decls {
        let (Some(k), Some(w), Some(s)) = (&d.kernel, &d.work, &d.seq_scope) else {
            continue;
        };
        let prior = kernels.entry(k).or_insert((w, s, &d.doc));
        assert!(
            (prior.0, prior.1) == (w.as_str(), s.as_str()),
            "kernel({k}): its declarations disagree on work/seq_scope"
        );
    }
    let mut s = String::from(
        "// Generated by `build_declare.rs` from the shaders' `SCRATCHY_DECLARE`s and \
         `SCRATCHY_AXIS`es. Edit those.\n\n",
    );
    for a in numeric {
        emit_numeric(&mut s, a);
    }
    s.push_str(
        "/// One-of identifier for the kernel a `LoweredCommand` invokes: one variant per\n\
         /// `kernel(…)` a shader declares.\n\
         #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]\npub enum KernelId {\n",
    );
    for (k, (_, _, doc)) in &kernels {
        for l in *doc {
            s.push_str(&format!("    /// {l}\n"));
        }
        s.push_str(&format!("    {k},\n"));
    }
    s.push_str("}\n\nimpl KernelId {\n");
    s.push_str("    /// Which rows of a step the kernel reads (its declaration's `seq_scope`).\n");
    s.push_str("    pub const fn seq_scope(self) -> SeqScope {\n        match self {\n");
    for (k, (_, sc, _)) in &kernels {
        s.push_str(&format!("            Self::{k} => SeqScope::{sc},\n"));
    }
    s.push_str("        }\n    }\n\n");
    s.push_str("    /// Whether the kernel only moves values (its declaration's `work`).\n");
    s.push_str("    pub const fn work(self) -> KernelWork {\n        match self {\n");
    for (k, (w, _, _)) in &kernels {
        s.push_str(&format!("            Self::{k} => KernelWork::{w},\n"));
    }
    s.push_str("        }\n    }\n}\n\n");
    let value = |d: &Decl, sym: &str| match &d.kernel {
        Some(k) => format!(
            "Kernel {{ kernel: KernelId::{k}, library: \"{}\", function: \"{sym}\" }}",
            d.library
        ),
        None => format!(
            "Symbol {{ library: \"{}\", function: \"{sym}\" }}",
            d.library
        ),
    };
    let ret = |d: &Decl| {
        if d.kernel.is_some() {
            "Kernel"
        } else {
            "Symbol"
        }
    };
    for (d, arms) in decls.iter().zip(arms) {
        for l in &d.doc {
            s.push_str(&format!("/// {l}\n"));
        }
        let params: Vec<String> = (d.axes.iter())
            .map(|(a, t)| format!("{a}: {}", t.ty))
            .collect();
        s.push_str(&format!(
            "pub const fn {}({}) -> {} {{\n",
            d.name,
            params.join(", "),
            ret(d)
        ));
        if d.axes.is_empty() {
            s.push_str(&format!("    {}\n}}\n\n", value(d, &arms[0].1)));
            continue;
        }
        let names: Vec<&str> = d.axes.iter().map(|(a, _)| a.as_str()).collect();
        s.push_str(&format!("    match {} {{\n", tuple(&names)));
        for (vals, sym) in arms {
            let pat: Vec<&str> = (vals.iter().zip(&d.axes))
                .map(|(&v, (_, a))| a.tags[v].1.as_str())
                .collect();
            s.push_str(&format!("        {} => {},\n", tuple(&pat), value(d, sym)));
        }
        s.push_str("    }\n}\n\n");
    }
    // The twins: per relation, each declaring family's symbol to its twin's at the same axes.
    let mut relations: BTreeMap<&str, Vec<(&Decl, &Decl)>> = BTreeMap::new();
    let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, d) in decls.iter().enumerate() {
        assert!(
            by_name.insert(d.name.as_str(), i).is_none(),
            "family `{}` is declared twice",
            d.name
        );
    }
    for d in decls {
        for (rel, fam) in &d.twins {
            let t = &decls[*(by_name.get(fam.as_str()))
                .unwrap_or_else(|| panic!("{}: twin({rel}, {fam}) names no family", d.name))];
            let same = d.axes.len() == t.axes.len()
                && (d.axes.iter().zip(&t.axes))
                    .all(|((a, x), (b, y))| a == b && x.ty == y.ty && x.tags == y.tags);
            assert!(same, "{}: twin({rel}, {fam}) has other axes", d.name);
            relations.entry(rel).or_default().push((d, t));
        }
    }
    for (rel, pairs) in relations {
        let kinds: BTreeSet<&str> = pairs.iter().map(|(_, t)| ret(t)).collect();
        assert_eq!(
            kinds.len(),
            1,
            "twin relation `{rel}`: its twins are tape kernels or not, all"
        );
        let names: Vec<&str> = pairs.iter().map(|(d, _)| d.name.as_str()).collect();
        s.push_str(&format!(
            "/// The `{rel}` twin of a symbol of {}, at its axes; `None` for any other symbol.\n\
             pub fn {rel}_twin(function: &str) -> Option<{}> {{\n    match function {{\n",
            (names.iter().map(|n| format!("[`{n}`]")))
                .collect::<Vec<_>>()
                .join(", "),
            ret(pairs[0].1)
        ));
        for (d, t) in pairs {
            let twin_of: BTreeMap<&Vec<usize>, &String> = arms[by_name[t.name.as_str()]]
                .iter()
                .map(|(v, s)| (v, s))
                .collect();
            for (vals, sym) in &arms[by_name[d.name.as_str()]] {
                s.push_str(&format!(
                    "        \"{sym}\" => Some({}),\n",
                    value(t, twin_of[vals])
                ));
            }
        }
        s.push_str("        _ => None,\n    }\n}\n\n");
    }
    s
}
