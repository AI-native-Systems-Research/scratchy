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
//! `SCRATCHY_DECLARE` expands to nothing (`shaders/baked.h`); this file reads it as text. The
//! instantiations themselves stay where they are: each shader is run through the C preprocessor
//! with `SCRATCHY_LIST_KERNELS` defined, which turns every `SCRATCHY_KERNEL(sym, …)` into a marker,
//! so the list of symbols is exactly the list the shader compiles. Every listed symbol must match
//! exactly one declaration's `symbol(…)` pattern, and every declaration at least one symbol, or the
//! build fails: a declaration cannot drift from its instantiations.
//!
//! Emitted (`$OUT_DIR/kernels.rs`):
//! - `KernelId`, one variant per `kernel(…)` name, with `seq_scope()` and `work()` from the
//!   declarations naming it (which must agree);
//! - per declaration, `pub const fn <name>(<axes>)` returning its `Kernel` (a tape kernel) or
//!   `Symbol` (a kernel no tape names) — wrapped in `Option` unless every combination of its axes
//!   is instantiated. Its arms are the instantiated symbols; its library is the shader's file stem.
//!   And `<name>_of(function)`, the inverse: a symbol of the family back to its axes.
//!
//! Axis types: see [`axis_values`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// One `SCRATCHY_DECLARE`.
struct Decl {
    library: String,
    name: String,
    kernel: Option<String>,
    work: Option<String>,
    seq_scope: Option<String>,
    symbol: Vec<Seg>,
    axes: Vec<(String, String)>,
    doc: Vec<String>,
}

/// A piece of a symbol pattern: literal text, or the axis at an index of [`Decl::axes`].
enum Seg {
    Lit(String),
    Hole(usize),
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

/// The `//` comment lines directly above byte `at` of `src`, top first, markers stripped.
fn doc_above(src: &str, at: usize) -> Vec<String> {
    let mut doc: Vec<String> = src[..at]
        .lines()
        .rev()
        .skip(1)
        .map(str::trim)
        .take_while(|l| l.starts_with("//"))
        .map(|l| l.trim_start_matches('/').trim().to_string())
        .collect();
    doc.reverse();
    doc
}

/// Every `SCRATCHY_DECLARE` of the shader `library`, whose source is `src`.
fn declarations(library: &str, src: &str) -> Vec<Decl> {
    const KEY: &str = "SCRATCHY_DECLARE(";
    let code = strip_comments(src);
    let mut decls = Vec::new();
    let mut from = 0;
    while let Some(off) = code[from..].find(KEY) {
        let at = from + off;
        let (body, end) = balanced(&code, at + KEY.len() - 1);
        from = end;
        if code[..at].trim_end().ends_with("#define") {
            continue;
        }
        let items = top_level_items(body);
        let name = items[0].clone();
        let mut d = Decl {
            library: library.to_string(),
            name,
            kernel: None,
            work: None,
            seq_scope: None,
            symbol: Vec::new(),
            axes: Vec::new(),
            doc: doc_above(src, at),
        };
        let mut pattern = None;
        for item in &items[1..] {
            if let Some((axis, ty)) = item.split_once(':') {
                d.axes
                    .push((axis.trim().to_string(), ty.trim().to_string()));
                continue;
            }
            let open = item
                .find('(')
                .unwrap_or_else(|| panic!("{library}: `{item}` is not a clause"));
            let (arg, _) = balanced(item, open);
            let arg = arg.trim().to_string();
            match &item[..open] {
                "kernel" => d.kernel = Some(arg),
                "work" => d.work = Some(arg),
                "seq_scope" => d.seq_scope = Some(arg),
                "symbol" => pattern = Some(arg),
                other => panic!("{library}: unknown SCRATCHY_DECLARE clause `{other}`"),
            }
        }
        let pattern = pattern.unwrap_or_else(|| panic!("{library}::{}: no symbol(…)", d.name));
        let mut rest = pattern.as_str();
        while let Some(open) = rest.find('{') {
            if open > 0 {
                d.symbol.push(Seg::Lit(rest[..open].to_string()));
            }
            let close = open + rest[open..].find('}').expect("unclosed `{` in symbol(…)");
            let axis = &rest[open + 1..close];
            let ix = (d.axes.iter().position(|(a, _)| a == axis))
                .unwrap_or_else(|| panic!("{library}::{}: `{{{axis}}}` has no axis", d.name));
            d.symbol.push(Seg::Hole(ix));
            rest = &rest[close + 1..];
        }
        if !rest.is_empty() {
            d.symbol.push(Seg::Lit(rest.to_string()));
        }
        let tape = [&d.kernel, &d.work, &d.seq_scope].map(Option::is_some);
        assert!(
            tape.iter().all(|&t| t) || tape.iter().all(|&t| !t),
            "{library}::{}: a tape kernel states kernel(…), work(…) and seq_scope(…) together",
            d.name
        );
        decls.push(d);
    }
    decls
}

/// The values an axis takes in a symbol, as (symbol text, Rust expression), from its type spec:
/// `Type[tag = Variant, …]` names them; a `bool` takes `false`/`true`; `CastDtype` takes
/// `f16`/`bf16`/`f32`; any other `…Dtype` takes `f16`/`bf16`; a number (`u32`, or a newtype over
/// one, `Type(u32)`, read through its `get`) takes any digits: `None`.
fn axis_values(spec: &str) -> Option<Vec<(String, String)>> {
    let (ty, tags): (&str, Vec<(String, String)>) = match spec.split_once('[') {
        Some((ty, rest)) => {
            let body = rest
                .strip_suffix(']')
                .expect("an axis tag map closes with `]`");
            let tags = (body.split(','))
                .map(|t| {
                    let (tag, v) = t.split_once('=').expect("an axis tag is `tag = Variant`");
                    (tag.trim().to_string(), v.trim().to_string())
                })
                .collect();
            (ty.trim(), tags)
        }
        None => {
            let tags: &[(&str, &str)] = match spec {
                "u32" => return None,
                ty if ty.ends_with("(u32)") => return None,
                "bool" => &[("false", "false"), ("true", "true")],
                "CastDtype" => &[("f16", "F16"), ("bf16", "Bf16"), ("f32", "F32")],
                // A packed-code family's kernels' stem (MLX's `mode` spelling).
                "CodesFormat" => &[("affine", "Affine"), ("mxfp4", "Mxfp4")],
                // Its scales: the checkpoint's float, or E8M0 exponents.
                "KernelScale" => &[("f16", "F16"), ("bf16", "Bf16"), ("e8m0", "E8m0")],
                ty if ty.ends_with("Dtype") => &[("f16", "F16"), ("bf16", "Bf16")],
                ty => panic!("axis type `{ty}` needs a tag map: `{ty}[tag = Variant, …]`"),
            };
            (
                spec,
                tags.iter()
                    .map(|(t, v)| (t.to_string(), v.to_string()))
                    .collect(),
            )
        }
    };
    Some(
        (tags.into_iter())
            .map(|(tag, v)| {
                let expr = if ty == "bool" {
                    v
                } else {
                    format!("{ty}::{v}")
                };
                (tag, expr)
            })
            .collect(),
    )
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

/// `items` as a Rust tuple (type or value), a one-item tuple keeping its trailing comma.
fn tuple_type(items: &[impl AsRef<str>]) -> String {
    match items {
        [one] => format!("({},)", one.as_ref()),
        _ => tuple(items),
    }
}

/// The Rust type of an axis, from its type spec.
fn axis_type(spec: &str) -> &str {
    let ty = spec.split_once('[').map_or(spec, |(ty, _)| ty).trim();
    numeric(ty).flatten().unwrap_or(ty)
}

/// A numeric axis's type spec: `Some(None)` for a `u32`, `Some(Some(T))` for a newtype `T(u32)`.
fn numeric(spec: &str) -> Option<Option<&str>> {
    match spec {
        "u32" => Some(None),
        _ => spec.strip_suffix("(u32)").map(Some),
    }
}

/// An axis's value in a match: the axis itself, or a newtype's number.
fn scrutinee(axis: &str, spec: &str) -> String {
    match numeric(spec) {
        Some(Some(_)) => format!("{axis}.get()"),
        _ => axis.to_string(),
    }
}

/// An axis value as the axis's type: a newtype's number through its const constructor, in a const
/// block, so an instantiation the newtype does not admit fails the build.
fn typed_value(spec: &str, value: &str) -> String {
    match numeric(spec) {
        Some(Some(ty)) => format!("const {{ {ty}::of({value}) }}"),
        _ => value.to_string(),
    }
}

/// The axis values of `sym` under `d`'s pattern, as Rust expressions, if it matches.
fn matches(d: &Decl, sym: &str) -> Option<Vec<String>> {
    /// The ways the segments from `seg` on match `rest`, each as its axis values.
    fn go(d: &Decl, seg: usize, rest: &str) -> Option<Vec<(usize, String)>> {
        let Some(s) = d.symbol.get(seg) else {
            return rest.is_empty().then(Vec::new);
        };
        match s {
            Seg::Lit(l) => go(d, seg + 1, rest.strip_prefix(l.as_str())?),
            Seg::Hole(ix) => {
                let ty = &d.axes[*ix].1;
                let candidates: Vec<(usize, String)> = match axis_values(ty) {
                    Some(values) => (values.into_iter())
                        .filter(|(tag, _)| rest.starts_with(tag.as_str()))
                        .map(|(tag, expr)| (tag.len(), expr))
                        .collect(),
                    None => {
                        assert!(
                            numeric(ty).is_some(),
                            "{}::{}: axis type `{ty}`",
                            d.library,
                            d.name
                        );
                        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
                        (1..=digits)
                            .rev()
                            .map(|n| (n, rest[..n].to_string()))
                            .collect()
                    }
                };
                candidates.into_iter().find_map(|(len, value)| {
                    let mut vals = go(d, seg + 1, &rest[len..])?;
                    vals.push((*ix, value));
                    Some(vals)
                })
            }
        }
    }
    go(d, 0, sym).map(|vals| {
        let mut by_axis = vec![String::new(); d.axes.len()];
        for (ix, v) in vals {
            by_axis[ix] = v;
        }
        by_axis
    })
}

/// The kernel symbols the shader at `path` compiles: its `SCRATCHY_KERNEL`s, through the C
/// preprocessor in listing mode, and its plain (non-template) `kernel void`s.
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
    for piece in text.split("@@KERNEL ").skip(1) {
        let sym = piece
            .split_whitespace()
            .next()
            .expect("a listed kernel names its symbol");
        syms.insert(sym.to_string());
    }
    // A plain kernel: `kernel void f(` or `[[kernel, …]] void f(`, not a template's.
    let mut from = 0;
    while let Some(off) = text[from..].find("kernel") {
        let at = from + off;
        from = at + "kernel".len();
        let after = if text[..at].ends_with("[[") {
            let Some(close) = text[from..].find("]]") else {
                break;
            };
            &text[from + close + 2..]
        } else if text[..at].ends_with(|c: char| c.is_whitespace() || c == ';' || c == '}') {
            &text[from..]
        } else {
            continue;
        };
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
        syms.insert(ident);
    }
    syms
}

/// Every `#include <…>` header any shader names, as an empty file under `stub`, so the listing
/// preprocessor resolves them without the Metal toolchain.
fn write_stub_headers(shader_dir: &Path, stub: &Path) {
    fn walk(dir: &Path, found: &mut BTreeSet<String>) {
        for e in std::fs::read_dir(dir).expect("read shaders/").flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, found);
            } else if let Ok(src) = std::fs::read_to_string(&p) {
                for l in src.lines() {
                    if let Some(rest) = l.trim().strip_prefix("#include <") {
                        found.insert(rest.trim_end_matches('>').to_string());
                    }
                }
            }
        }
    }
    let mut found = BTreeSet::new();
    walk(shader_dir, &mut found);
    for h in found {
        let p = stub.join(&h);
        std::fs::create_dir_all(p.parent().expect("a header has a directory")).expect("stub dir");
        std::fs::write(&p, "").expect("write stub header");
    }
}

/// Translate every shader's declarations into `$OUT_DIR/kernels.rs`.
pub fn translate(shaders: &[PathBuf], shader_dir: &Path, out_dir: &Path) {
    let stub = out_dir.join("declare_stub");
    write_stub_headers(shader_dir, &stub);
    let mut decls = Vec::new();
    let mut unmatched = Vec::new();
    // Per declaration: its arms, (axis values, symbol).
    let mut arms: Vec<Vec<(Vec<String>, String)>> = Vec::new();
    for path in shaders {
        let library = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("shader stem")
            .to_string();
        let src = std::fs::read_to_string(path).expect("read shader");
        let own = declarations(&library, &src);
        let first = decls.len();
        arms.extend(own.iter().map(|_| Vec::new()));
        decls.extend(own);
        for sym in listed_symbols(path, shader_dir, out_dir, &stub) {
            let hits: Vec<(usize, Vec<String>)> = (first..decls.len())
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
        assert!(
            !a.is_empty(),
            "{}::{}: no instantiated symbol matches",
            d.library,
            d.name
        );
    }
    std::fs::write(out_dir.join("kernels.rs"), emit(&decls, &arms)).expect("write kernels.rs");
}

/// The Rust source of the declarations' items.
fn emit(decls: &[Decl], arms: &[Vec<(Vec<String>, String)>]) -> String {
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
        "// Generated by `build_declare.rs` from the shaders' `SCRATCHY_DECLARE`s. Edit those.\n\n",
    );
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
    for (d, arms) in decls.iter().zip(arms) {
        for l in &d.doc {
            s.push_str(&format!("/// {l}\n"));
        }
        let params: Vec<String> = (d.axes.iter())
            .map(|(a, t)| format!("{a}: {}", axis_type(t)))
            .collect();
        let scrutinee: Vec<String> = (d.axes.iter()).map(|(a, t)| scrutinee(a, t)).collect();
        let (ty, ctor) = match &d.kernel {
            Some(k) => ("Kernel", format!("Kernel {{ kernel: KernelId::{k}, ")),
            None => ("Symbol", String::from("Symbol { ")),
        };
        // Total when every axis is a dtype and every combination is instantiated: then the
        // family returns its kernel, else `None` off the instantiated set.
        let combinations = (d.axes.iter())
            .map(|(_, t)| axis_values(t).map(|v| v.len()))
            .try_fold(1usize, |n, k| Some(n * k?));
        let total = combinations == Some(arms.len());
        let (ret, wrap) = if total {
            (ty.to_string(), ("", ""))
        } else {
            (format!("Option<{ty}>"), ("Some(", ")"))
        };
        s.push_str(&format!(
            "pub const fn {}({}) -> {ret} {{\n",
            d.name,
            params.join(", ")
        ));
        let value = |sym: &str| {
            format!(
                "{}{ctor}library: \"{}\", function: \"{sym}\" }}{}",
                wrap.0, d.library, wrap.1
            )
        };
        if let [(_, sym)] = &arms[..]
            && d.axes.is_empty()
        {
            s.push_str(&format!("    {}\n}}\n\n", value(sym)));
            continue;
        }
        s.push_str(&format!("    match {} {{\n", tuple(&scrutinee)));
        for (vals, sym) in arms {
            s.push_str(&format!("        {} => {},\n", tuple(vals), value(sym)));
        }
        if !total {
            s.push_str("        _ => None,\n");
        }
        s.push_str("    }\n}\n\n");
        // The inverse: a symbol of the family back to its axes.
        let types: Vec<&str> = d.axes.iter().map(|(_, t)| axis_type(t)).collect();
        s.push_str(&format!(
            "/// The axes [`{}`] instantiates `function` at, if it is one of its symbols.\n\
             pub fn {}_of(function: &str) -> Option<{}> {{\n    match function {{\n",
            d.name,
            d.name,
            tuple_type(&types)
        ));
        for (vals, sym) in arms {
            let typed: Vec<String> = (vals.iter().zip(&d.axes))
                .map(|(v, (_, t))| typed_value(t, v))
                .collect();
            s.push_str(&format!(
                "        \"{sym}\" => Some({}),\n",
                tuple_type(&typed)
            ));
        }
        s.push_str("        _ => None,\n    }\n}\n\n");
    }
    s
}
