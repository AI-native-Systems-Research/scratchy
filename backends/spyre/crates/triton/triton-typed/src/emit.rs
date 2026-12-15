// SPDX-License-Identifier: Apache-2.0
//! THE TYPED-RUST EMIT PASS FOR TRITON KERNELS: a `@triton.jit` function as a Rust function over
//! the `tl` signatures in `tl.rs`, so rustc type-checks the kernel — the kernel-side twin of the
//! forward's `typed_emit`.
//!
//! One emit rule per construct, never per kernel. A constexpr parameter is a type parameter (its
//! marker, `BLOCK_M` → `BlockM`); a pointer parameter is a `tl::Ptr` of its signature's element
//! type. Every statement's line ends in a comment naming the kernel's file and line, so rustc's
//! error at a line names the `.py` line it came from. A construct with no rule is refused by name
//! and line — a build error, never a skipped statement.
//!
//! Compiled twice from this one file: into the crate, and into its build script.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use triton_frontend::py::ast::{
    AssignTarget, BinOpKind, CmpKind, Expr, FunctionDef, Literal, Stmt, UnaryOpKind,
};

/// A kernel to emit: its source, file name, entry point, and each pointer parameter's Triton
/// signature type (`"*fp16"`).
pub struct KernelSource<'a> {
    pub src: &'a str,
    pub file: &'a str,
    pub entry: &'a str,
    pub pointers: &'a [(&'a str, &'a str)],
}

/// The marker type a constexpr is spelled as: UpperCamelCase (`BLOCK_M` → `BlockM`).
pub fn marker(name: &str) -> String {
    name.split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let lower = p.to_ascii_lowercase();
            let mut c = lower.chars();
            match c.next() {
                Some(f) => f.to_ascii_uppercase().to_string() + c.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

fn element_type(sig: &str) -> Result<&'static str, String> {
    match sig {
        "*fp16" => Ok("tl::F16"),
        "*fp32" => Ok("tl::F32"),
        other => Err(format!(
            "pointer signature `{other}` has no element type rule"
        )),
    }
}

struct Emitter<'a> {
    file: &'a str,
    constexprs: BTreeSet<String>,
    pointers: BTreeMap<String, &'static str>,
    out: String,
}

/// Emit `k`'s entry point as a Rust function.
pub fn emit(k: &KernelSource) -> Result<String, String> {
    let module = triton_frontend::py::parser::parse(k.src)
        .map_err(|e| format!("{}: does not parse: {e}", k.file))?;
    let f = module
        .function(k.entry)
        .ok_or_else(|| format!("{}: no function `{}`", k.file, k.entry))?;
    emit_function(k, f)
}

fn emit_function(k: &KernelSource, f: &FunctionDef) -> Result<String, String> {
    let mut e = Emitter {
        file: k.file,
        constexprs: BTreeSet::new(),
        pointers: BTreeMap::new(),
        out: String::new(),
    };
    let mut generics = Vec::new();
    let mut params = Vec::new();
    for p in &f.params {
        if p.is_constexpr() {
            e.constexprs.insert(p.name.clone());
            generics.push(marker(&p.name));
        } else {
            let sig = k
                .pointers
                .iter()
                .find(|(n, _)| *n == p.name)
                .map(|(_, s)| *s)
                .ok_or_else(|| {
                    format!(
                        "{}:{}: parameter `{}` has no signature type",
                        k.file, p.pos.line, p.name
                    )
                })?;
            let ty = element_type(sig).map_err(|m| format!("{}:{}: {m}", k.file, p.pos.line))?;
            e.pointers.insert(p.name.clone(), ty);
            params.push(format!("p_{}: tl::Ptr<{ty}>", p.name));
        }
    }
    writeln!(
        e.out,
        "/// `{}` from `{}`:{}, as typed Rust.\npub fn {}<{}>({}) {{",
        f.name,
        k.file,
        f.pos.line,
        f.name,
        generics.join(", "),
        params.join(", ")
    )
    .expect("write to a String");
    e.block(&f.body, 1)?;
    e.out.push_str("}\n");
    Ok(e.out)
}

impl Emitter<'_> {
    fn refuse<T>(&self, line: u32, what: impl std::fmt::Display) -> Result<T, String> {
        Err(format!("{}:{line}: {what}", self.file))
    }

    fn line(&mut self, depth: usize, code: &str, line: u32) {
        let pad = "    ".repeat(depth);
        writeln!(self.out, "{pad}{code} // {}:{line}", self.file).expect("write to a String");
    }

    fn block(&mut self, body: &[Stmt], depth: usize) -> Result<(), String> {
        for s in body {
            self.stmt(s, depth)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt, depth: usize) -> Result<(), String> {
        let line = s.pos().line;
        match s {
            Stmt::Assign {
                target: AssignTarget::Name { id, .. },
                value,
                ..
            } => {
                let v = self.expr(value)?;
                self.line(depth, &format!("let v_{id} = {v};"), line);
            }
            Stmt::Expr { value, .. } => {
                let v = self.expr(value)?;
                self.line(depth, &format!("{v};"), line);
            }
            Stmt::For {
                target,
                iter,
                body,
                orelse,
                ..
            } => {
                if !orelse.is_empty() {
                    return self.refuse(line, "a `for ... else` has no rule");
                }
                let Expr::Call {
                    func,
                    args,
                    keywords,
                    ..
                } = iter
                else {
                    return self.refuse(line, "a loop over something other than `tl.range`");
                };
                if func.dotted().as_deref() != Some("tl.range") || !keywords.is_empty() {
                    return self
                        .refuse(line, "a loop over something other than `tl.range(a, b, c)`");
                }
                let a: Vec<String> = args
                    .iter()
                    .map(|x| self.expr(x))
                    .collect::<Result<_, _>>()?;
                if a.len() != 3 {
                    return self.refuse(line, "`tl.range` with other than three arguments");
                }
                self.line(
                    depth,
                    &format!(
                        "for v_{target} in tl::range({}, {}, {}) {{",
                        a[0], a[1], a[2]
                    ),
                    line,
                );
                self.block(body, depth + 1)?;
                self.line(depth, "}", line);
            }
            Stmt::If {
                test, body, orelse, ..
            } => {
                let c = self.expr(test)?;
                self.line(depth, &format!("if {c} {{"), line);
                self.block(body, depth + 1)?;
                if !orelse.is_empty() {
                    self.line(depth, "} else {", line);
                    self.block(orelse, depth + 1)?;
                }
                self.line(depth, "}", line);
            }
            other => {
                return self.refuse(
                    line,
                    format!("statement `{}` has no rule", other.kind_name()),
                );
            }
        }
        Ok(())
    }

    /// A shape or stride list: each entry a constexpr's marker, or the literal 1.
    fn extents(&self, e: &Expr) -> Result<Vec<String>, String> {
        let Expr::List { elts, .. } = e else {
            return self.refuse(e.pos().line, "a shape that is not a list");
        };
        elts.iter()
            .map(|x| match x {
                Expr::Name { id, .. } if self.constexprs.contains(id) => Ok(marker(id)),
                Expr::Constant {
                    value: Literal::Int(1),
                    ..
                } => Ok("tl::U1".to_string()),
                other => self.refuse(
                    other.pos().line,
                    "an extent that is neither a constexpr nor the literal 1",
                ),
            })
            .collect()
    }

    fn dtype(&self, e: &Expr) -> Result<&'static str, String> {
        match e.dotted().as_deref() {
            Some("tl.float16") => Ok("tl::F16"),
            Some("tl.float32") => Ok("tl::F32"),
            _ => self.refuse(e.pos().line, "a dtype with no rule"),
        }
    }

    /// `e` as Rust, parenthesized only where Rust's precedence needs it.
    fn expr(&self, e: &Expr) -> Result<String, String> {
        Ok(self.ranked(e)?.0)
    }

    /// `e` as Rust with its precedence: 1 for `+`/`-`, 2 for `*`, 3 for a unary minus, 4 for an
    /// atom. A binary operand binds looser than its operator (or as loose, on the right: they
    /// associate left) is parenthesized; nothing else is.
    fn ranked(&self, e: &Expr) -> Result<(String, u8), String> {
        let line = e.pos().line;
        let wrap = |(s, p): (String, u8), min: u8| if p < min { format!("({s})") } else { s };
        Ok(match e {
            Expr::BinOp {
                left, op, right, ..
            } => {
                let (sym, p) = match op {
                    BinOpKind::Add => ("+", 1),
                    BinOpKind::Sub => ("-", 1),
                    BinOpKind::Mult => ("*", 2),
                    other => {
                        return self.refuse(
                            line,
                            format!("operator `{}` has no rule", other.py_symbol()),
                        );
                    }
                };
                let l = wrap(self.ranked(left)?, p);
                let r = wrap(self.ranked(right)?, p + 1);
                (format!("{l} {sym} {r}"), p)
            }
            Expr::UnaryOp {
                op: UnaryOpKind::USub,
                operand,
                ..
            } => (format!("-{}", wrap(self.ranked(operand)?, 3)), 3),
            other => (self.atom(other)?, 4),
        })
    }

    fn atom(&self, e: &Expr) -> Result<String, String> {
        let line = e.pos().line;
        Ok(match e {
            Expr::Name { id, .. } if self.constexprs.contains(id) => {
                format!("tl::Idx::of::<{}>()", marker(id))
            }
            Expr::Name { id, .. } if self.pointers.contains_key(id) => format!("p_{id}"),
            Expr::Name { id, .. } => format!("v_{id}"),
            Expr::Constant {
                value: Literal::Int(n),
                ..
            } => format!("tl::Idx::lit({n})"),
            Expr::Constant {
                value: Literal::Float(x),
                ..
            } => format!("tl::Float::new({x:?})"),
            Expr::Compare {
                left,
                op: CmpKind::Gt,
                right,
                ..
            } => {
                format!("tl::gt({}, {})", self.expr(left)?, self.expr(right)?)
            }
            Expr::List { elts, .. } => {
                let v: Vec<String> = elts
                    .iter()
                    .map(|x| self.expr(x))
                    .collect::<Result<_, _>>()?;
                format!("[{}]", v.join(", "))
            }
            Expr::Call {
                func,
                args,
                keywords,
                ..
            } => self.call(func, args, keywords, line)?,
            other => {
                return self.refuse(
                    line,
                    format!("expression `{}` has no rule", other.kind_name()),
                );
            }
        })
    }

    fn call(
        &self,
        func: &Expr,
        args: &[Expr],
        keywords: &[(String, Expr)],
        line: u32,
    ) -> Result<String, String> {
        let kw = |name: &str| keywords.iter().find(|(k, _)| k == name).map(|(_, v)| v);
        if let Some(name) = func.dotted().filter(|d| d.starts_with("tl.")) {
            return match name.as_str() {
                "tl.make_tensor_descriptor" => {
                    let [ptr] = args else {
                        return self.refuse(
                            line,
                            "`make_tensor_descriptor` takes one positional pointer",
                        );
                    };
                    let (Some(shape), Some(strides), Some(block)) =
                        (kw("shape"), kw("strides"), kw("block_shape"))
                    else {
                        return self.refuse(
                            line,
                            "`make_tensor_descriptor` needs shape, strides and block_shape",
                        );
                    };
                    let (s, st, b) = (
                        self.extents(shape)?,
                        self.extents(strides)?,
                        self.extents(block)?,
                    );
                    if s.len() != 2 || st.len() != 2 || b.len() != 2 {
                        return self.refuse(line, "a descriptor of rank other than 2 has no rule");
                    }
                    Ok(format!(
                        "tl::make_tensor_descriptor({}, tl::Shape2::<{}, {}>::new(), tl::Strides2::<{}, {}>::new(), tl::Shape2::<{}, {}>::new())",
                        self.expr(ptr)?,
                        s[0],
                        s[1],
                        st[0],
                        st[1],
                        b[0],
                        b[1]
                    ))
                }
                "tl.exp" | "tl.fdiv" if keywords.is_empty() => {
                    let a: Vec<String> = args
                        .iter()
                        .map(|x| self.expr(x))
                        .collect::<Result<_, _>>()?;
                    Ok(format!("tl::{}({})", &name[3..], a.join(", ")))
                }
                other => self.refuse(line, format!("`{other}` has no rule")),
            };
        }
        let Expr::Attribute { value, attr, .. } = func else {
            return self.refuse(line, "a call of something other than a `tl` op or a method");
        };
        // A method binds tighter than any operator: an operator receiver is parenthesized.
        let recv = match self.ranked(value)? {
            (s, 4) => s,
            (s, _) => format!("({s})"),
        };
        match (attr.as_str(), args) {
            ("load", [offsets]) if keywords.is_empty() => {
                Ok(format!("{recv}.load({})", self.expr(offsets)?))
            }
            ("store", [offsets, v]) if keywords.is_empty() => Ok(format!(
                "{recv}.store({}, {})",
                self.expr(offsets)?,
                self.expr(v)?
            )),
            ("to", [d]) if keywords.is_empty() => Ok(format!("{recv}.to::<{}>()", self.dtype(d)?)),
            (other, _) => self.refuse(line, format!("method `.{other}` has no rule at this arity")),
        }
    }
}
