// SPDX-License-Identifier: Apache-2.0
//! The back end: a [`Program`] as Rust. Each operation of the program is one expression or
//! statement here, and this is all the Rust of a model the compiler can write.

use std::fmt::Write;

use crate::HOME;
use crate::emit::Blobs;
use crate::ir::{Expr, LEN, Life, Op, Program, Stmt, Var};

/// The items of the model whose words' tokens `program` finds: its tables go to `blobs`.
pub fn model(program: &Program, byte_level: bool, blobs: &mut Blobs) -> String {
    let rt = format!("{HOME}::model");
    let tables: Vec<String> = program
        .tables
        .iter()
        .map(|table| blobs.table(table.bytes.to_vec()))
        .collect();
    let mut fields = String::new();
    let mut zeros = String::new();
    for (index, array) in program.arrays.iter().enumerate() {
        let entry = entry(array.width);
        match array.life {
            Life::Scratch => {
                let _ = writeln!(
                    fields,
                    "/// {}\na{index}: ::std::vec::Vec<{entry}>,",
                    array.name
                );
                let _ = writeln!(zeros, "a{index}: ::std::vec::Vec::new(),");
            }
            Life::Lanes(_) => {}
            Life::Kept(len) => {
                let _ = writeln!(
                    fields,
                    "/// {}\na{index}: ::std::boxed::Box<[{entry}; {len}]>,",
                    array.name
                );
                let _ = writeln!(zeros, "a{index}: {rt}::zeroed(),");
            }
        }
    }
    let mut printer = Printer {
        program,
        tables: &tables,
        declared: vec![false; program.vars],
        sets: vec![0; program.vars],
        code: String::new(),
        apart: String::new(),
        inside: None,
    };
    printer.count(&program.body);
    printer.code += "let v0: u64 = end.saturating_sub(at) as u64;\n";
    printer.declared[0] = true;
    printer.block(&program.body);
    let (body, apart) = (printer.code, printer.apart);
    // What is left of a program that has a function for the rest is written where it is run.
    let inline = if apart.is_empty() {
        "#[inline]"
    } else {
        "#[inline(always)]"
    };
    let alphabet = if byte_level { "Bytes" } else { "Text" };
    format!(
        "/// The model of this grammar: the code the compiler wrote for it.
        pub struct Model;

        /// What the model reads and writes besides the text.
        pub struct Memory {{
            {fields}
        }}

        impl ::core::default::Default for Memory {{
            fn default() -> Self {{
                Memory {{ {zeros} }}
            }}
        }}

        impl Model {{
            /// Writes the tokens of the word `text[at..end]` at `to` of `ids`: how far they
            /// are then written.
            {inline}
            fn word(
                text: &[u8],
                at: usize,
                end: usize,
                memory: &mut Memory,
                ids: &mut [u32],
                mut to: usize,
            ) -> usize {{
                {body}
                to
            }}
            {apart}
        }}

        impl {HOME}::model::Model for Model {{
            type Alphabet = {rt}::{alphabet};
            type Memory = Memory;

            #[inline(always)]
            fn words(
                &self,
                text: &[u8],
                (from, last): (usize, usize),
                ends: impl ::core::iter::Iterator<Item = usize>,
                memory: &mut Memory,
                out: &mut {rt}::Out<'_>,
            ) {{
                let (ids, mut to) = out.room(last.saturating_sub(from));
                let mut at = from;
                for end in ends {{
                    to = Self::word(text, at, end, memory, ids, to);
                    at = end;
                }}
                out.written(to);
            }}
        }}
        "
    )
}

fn entry(width: usize) -> &'static str {
    match width {
        1 => "u8",
        2 => "u16",
        4 => "u32",
        _ => "u64",
    }
}

struct Printer<'p> {
    program: &'p Program,
    tables: &'p [String],
    declared: Vec<bool>,
    sets: Vec<usize>,
    code: String,
    /// The function that does what the program does last, where it has one.
    apart: String,
    /// In that function, the named blocks that are open in it: leaving another returns.
    inside: Option<Vec<usize>>,
}

impl Printer<'_> {
    /// How often each local is set: one set once is not mutable.
    fn count(&mut self, block: &[Stmt]) {
        for stmt in block {
            match stmt {
                Stmt::Set(var, _) => self.sets[*var] += 1,
                Stmt::If(_, then, otherwise) => {
                    self.count(then);
                    self.count(otherwise);
                }
                Stmt::Loop(body)
                | Stmt::Scope(_, body)
                | Stmt::Within(_, _, body)
                | Stmt::Given(_, body) => self.count(body),
                _ => {}
            }
        }
    }

    /// How many lanes an array is, if it is one of lanes.
    fn lanes(&self, array: usize) -> Option<usize> {
        match self.program.arrays[array].life {
            Life::Lanes(len) => Some(len),
            _ => None,
        }
    }

    fn block(&mut self, block: &[Stmt]) {
        let mut rest = block;
        while let [stmt, after @ ..] = rest {
            rest = match (stmt, after) {
                // Two eights of the word that follow one another are read at once.
                (Stmt::Set(first, Expr::Eight(one)), [Stmt::Set(second, Expr::Eight(two)), ..])
                    if let (Expr::Const(one), Expr::Const(two)) = (&**one, &**two)
                        && one + 8 == *two
                        && self.once(*first)
                        && self.once(*second) =>
                {
                    let _ = writeln!(
                        self.code,
                        "let (v{first}, v{second}) = \
                         {HOME}::model::sixteen(text, at, end, {one} as usize);"
                    );
                    self.declared[*first] = true;
                    self.declared[*second] = true;
                    &after[1..]
                }
                _ => {
                    self.stmt(stmt);
                    after
                }
            };
        }
    }

    /// Whether a local is set here and nowhere else.
    fn once(&self, var: Var) -> bool {
        self.sets[var] == 1 && !self.declared[var]
    }

    /// `body` as a function that is given the locals `given`, and the call of it.
    fn function(&mut self, given: &[Var], body: &[Stmt]) {
        let vars = self.program.vars;
        let mut inner = Printer {
            program: self.program,
            tables: self.tables,
            declared: vec![false; vars],
            sets: vec![0; vars],
            code: String::new(),
            apart: String::new(),
            inside: Some(Vec::new()),
        };
        inner.count(body);
        inner.declared[0] = true;
        let given: Vec<Var> = given.iter().copied().filter(|var| *var != LEN).collect();
        let mut takes = String::new();
        let mut gives = String::new();
        for var in given {
            inner.declared[var] = true;
            let keyword = if inner.sets[var] > 0 { "mut " } else { "" };
            let _ = write!(takes, "{keyword}v{var}, ");
            let _ = write!(gives, "v{var}, ");
        }
        inner.block(body);
        self.apart = format!(
            "/// The rest of [`Self::word`], for a word it has not given out.
            #[inline(never)]
            fn rest(
                (text, at, end): (&[u8], usize, usize),
                ({takes}): ({}),
                memory: &mut Memory,
                (ids, mut to): (&mut [u32], usize),
            ) -> usize {{
                let v0: u64 = end.saturating_sub(at) as u64;
                {}
                to
            }}",
            "u64, ".repeat(gives.matches(',').count()),
            inner.code
        );
        let _ = writeln!(
            self.code,
            "to = Self::rest((text, at, end), ({gives}), memory, (ids, to));"
        );
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Set(var, value) => {
                let value = self.expr(value);
                // A local is declared where it is first set, which is before every use of it.
                let declares = !std::mem::replace(&mut self.declared[*var], true);
                let keyword = match (declares, self.sets[*var] > 1) {
                    (false, _) => "",
                    (true, false) => "let ",
                    (true, true) => "let mut ",
                };
                let kind = if declares { ": u64" } else { "" };
                let _ = writeln!(self.code, "{keyword}v{var}{kind} = {value};");
            }
            Stmt::Store(array, index, value) => {
                let (index, value) = (self.expr(index), self.expr(value));
                if let Some(len) = self.lanes(*array) {
                    let lane = format!("({index}) as usize % {len}");
                    let _ = writeln!(self.code, "l{array}[{lane}] = {value} as u32;");
                    return;
                }
                let entry = entry(self.program.arrays[*array].width);
                let _ = writeln!(
                    self.code,
                    "{{ let (index, value) = ({index} as usize, {value}); \
                     if let Some(entry) = memory.a{array}.get_mut(index) {{ \
                     *entry = value as {entry}; }} }}"
                );
            }
            Stmt::Grow(array, len) => {
                let len = self.expr(len);
                let _ = writeln!(
                    self.code,
                    "if memory.a{array}.len() < {len} as usize {{ \
                     memory.a{array}.resize({len} as usize, 0); }}"
                );
            }
            Stmt::Fill(array, value) => {
                if let Some(len) = self.lanes(*array) {
                    let _ = writeln!(self.code, "let mut l{array} = [{value:#x}u32; {len}];");
                }
            }
            Stmt::If(condition, ..) if stmt.chosen().is_some() => {
                let condition = self.expr(condition);
                let _ = writeln!(self.code, "let chosen = {condition} != 0;");
                for (var, way, value) in stmt.chosen().into_iter().flatten() {
                    let (var, value) = (self.expr(&Expr::Var(var)), self.expr(value));
                    let (then, otherwise) = if way { (&value, &var) } else { (&var, &value) };
                    let _ = writeln!(
                        self.code,
                        "{var} = ::core::hint::select_unpredictable(chosen, {then}, {otherwise});"
                    );
                }
            }
            Stmt::If(condition, then, otherwise) => {
                let condition = self.expr(condition);
                let _ = writeln!(self.code, "if {condition} != 0 {{");
                self.block(then);
                if !otherwise.is_empty() {
                    self.code += "} else {\n";
                    self.block(otherwise);
                }
                self.code += "}\n";
            }
            Stmt::Loop(body) => {
                self.code += "loop {\n";
                self.block(body);
                self.code += "}\n";
            }
            Stmt::Break => self.code += "break;\n",
            Stmt::Scope(name, body) => {
                let _ = writeln!(self.code, "'s{name}: {{");
                if let Some(inside) = &mut self.inside {
                    inside.push(*name);
                }
                self.block(body);
                if let Some(inside) = &mut self.inside {
                    inside.pop();
                }
                self.code += "}\n";
            }
            Stmt::Within(from, to, body) => {
                let (from, to) = (self.expr(from), self.expr(to));
                let _ = writeln!(
                    self.code,
                    "{{ let (at, end) = (at.saturating_add({from} as usize).min(end), \
                     at.saturating_add({to} as usize).min(end));\n\
                     let v0: u64 = end.saturating_sub(at) as u64;"
                );
                self.block(body);
                self.code += "}\n";
            }
            Stmt::Given(_, body) => self.block(body),
            Stmt::Apart(given, body) => self.function(given, body),
            Stmt::Exit(name) => {
                let here = (self.inside.as_ref()).is_none_or(|inside| inside.contains(name));
                let _ = match here {
                    true => writeln!(self.code, "break 's{name};"),
                    false => writeln!(self.code, "return to;"),
                };
            }
            Stmt::Emit(id) => {
                let id = self.expr(id);
                let _ = writeln!(self.code, "to = {HOME}::model::push(ids, to, {id} as u32);");
            }
            Stmt::Give(count, ids) => {
                let count = self.expr(count);
                let ids: Vec<String> = (ids.iter())
                    .map(|id| format!("{} as u32", self.expr(id)))
                    .collect();
                let ids = ids.join(", ");
                let _ = writeln!(
                    self.code,
                    "to = {HOME}::model::give(ids, to, [{ids}], {count} as usize);"
                );
            }
            Stmt::Return => self.code += "return to;\n",
        }
    }

    fn expr(&self, expr: &Expr) -> String {
        match expr {
            Expr::Const(value) => format!("{value:#x}u64"),
            Expr::Var(var) => format!("v{var}"),
            Expr::Bin(op, left, right) => {
                let (left, right) = (self.expr(left), self.expr(right));
                match op {
                    Op::Add => format!("{left}.wrapping_add({right})"),
                    Op::Sub => format!("{left}.wrapping_sub({right})"),
                    Op::Mul => format!("{left}.wrapping_mul({right})"),
                    Op::And => format!("::core::ops::BitAnd::bitand({left}, {right})"),
                    Op::Or => format!("::core::ops::BitOr::bitor({left}, {right})"),
                    Op::Xor => format!("::core::ops::BitXor::bitxor({left}, {right})"),
                    Op::Shl => format!("{left}.wrapping_shl({right} as u32)"),
                    Op::Shr => format!("{left}.wrapping_shr({right} as u32)"),
                    Op::Lt => format!("(({left} < {right}) as u64)"),
                    Op::Eq => format!("(({left} == {right}) as u64)"),
                    Op::Ne => format!("(({left} != {right}) as u64)"),
                }
            }
            Expr::Select(condition, then, otherwise) => format!(
                "(if {} != 0 {{ {} }} else {{ {} }})",
                self.expr(condition),
                self.expr(then),
                self.expr(otherwise)
            ),
            Expr::Likely(value, _) => self.expr(value),
            Expr::Byte(index) => format!(
                "{HOME}::model::byte(text, at, end, {} as usize)",
                self.expr(index)
            ),
            Expr::Eight(index) => format!(
                "{HOME}::model::eight(text, at, end, {} as usize)",
                self.expr(index)
            ),
            Expr::Load(table, index) => {
                let (name, index) = (&self.tables[*table], self.expr(index));
                match self.program.tables[*table].width {
                    1 => format!("({name}.get({index} as usize).copied().unwrap_or(0) as u64)"),
                    2 => format!("({HOME}::tables::u16_at(&{name}, {index} as usize) as u64)"),
                    4 => format!("({HOME}::tables::u32_at(&{name}, {index} as usize) as u64)"),
                    _ => format!("{HOME}::tables::u64_at(&{name}, {index} as usize)"),
                }
            }
            Expr::Lowest(of) => format!("({}.trailing_zeros() as u64)", self.expr(of)),
            Expr::Highest(of) => format!("(({} | 1).ilog2() as u64)", self.expr(of)),
            Expr::Least(array) => format!("{HOME}::model::least(&l{array})"),
            Expr::Read(array, index) if self.lanes(*array).is_some() => format!(
                "(l{array}[({}) as usize % {}] as u64)",
                self.expr(index),
                self.lanes(*array).unwrap_or(1)
            ),
            Expr::Read(array, index) => format!(
                "(memory.a{array}.get({} as usize).copied().unwrap_or(0) as u64)",
                self.expr(index)
            ),
        }
    }
}
