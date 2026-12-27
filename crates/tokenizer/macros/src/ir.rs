// SPDX-License-Identifier: Apache-2.0
//! The intermediate representation: a tokenizer's model as a program.
//!
//! A [`Program`] says how the tokens of one word are found, in operations small enough that
//! each is one thing a machine does: read a byte of the text, read an entry of a table the
//! compiler wrote, read or write an entry of what the model keeps, add, compare, branch, loop,
//! give out a token. The front end writes the grammar's own meaning as such a program
//! ([`crate::lower`]). The transformations rewrite programs into programs that give the same
//! tokens ([`crate::opt`]): each is an analysis that proves a fact of the program and a
//! rewrite the fact allows, taken where [`crate::cost`] says the program is cheaper for it.
//! The back end prints the result as Rust ([`crate::print`]). Nothing else in the compiler
//! knows what a tokenizer's code looks like.
//!
//! Every value is a `u64`. A comparison is one or zero.

use std::ops;
use std::rc::Rc;

/// A local of the program. The first is its argument: how many bytes the word is.
pub type Var = usize;

/// How many bytes the word is.
pub const LEN: Var = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Lt,
    Eq,
    Ne,
}

/// When a block is reached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Given {
    /// When what the program is run on was not found among `1 << bits` places it is kept
    /// in.
    Fresh(u32),
}

/// How likely a value is not to be zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Odds {
    Is(f64),
    /// As likely as `one` where what the program is run on is one token, and as `more`
    /// where it is more than one.
    Token {
        one: f64,
        more: f64,
    },
    /// Once in as many times as what the program is run on has merges, and once more.
    Merged,
    /// Once in as many times as a quarter of the bytes and tokens of what the program is
    /// run on, and once more: half the symbols it has while it merges.
    Shifted,
    /// Once in as many times as what the program is run on has tokens, and once more.
    Tokens,
    /// Once in as many times as a token of what the program is run on has bytes, and once
    /// more.
    Bytes,
    /// As likely as what the program is run on is this many bytes or fewer.
    Within(u32),
    /// As likely as two neighbouring symbols both have a number below this.
    Near(u32),
    /// Of two neighbouring symbols that do not both have a number below `side`: as likely
    /// as `merge` where they merge, and as `none` where they do not.
    Apart {
        side: u32,
        merge: f64,
        none: f64,
    },
}

#[derive(Clone, Debug)]
pub enum Expr {
    Const(u64),
    Var(Var),
    Bin(Op, Box<Expr>, Box<Expr>),
    /// The second if the first is not zero, and else the third: both are worked out.
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    /// The byte of the word at an index; zero past its end.
    Byte(Box<Expr>),
    /// The eight bytes of the word from an index, the first the lowest; zeros past its end.
    Eight(Box<Expr>),
    /// The value, of which it is known how likely it is not to be zero.
    Likely(Box<Expr>, Odds),
    /// An entry of a table.
    Load(usize, Box<Expr>),
    /// An entry of an array; zero outside it.
    Read(usize, Box<Expr>),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Set(Var, Expr),
    /// Writes an entry of an array; nothing outside it.
    Store(usize, Expr, Expr),
    /// Makes a scratch array at least this many entries.
    Grow(usize, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    Loop(Vec<Stmt>),
    Break,
    /// A block with a name, and leaving the block of that name from anywhere inside it.
    Scope(usize, Vec<Stmt>),
    Exit(usize),
    /// The block, for which the word is the bytes of this one from the first index up to the
    /// second.
    Within(Expr, Expr, Vec<Stmt>),
    /// The block, of which it is known when it is reached.
    Given(Given, Vec<Stmt>),
    /// Gives out a token: its id in the vocabulary.
    Emit(Expr),
    Return,
}

/// What the compiler wrote, and the program only reads: entries of `width` bytes each.
#[derive(Clone, Debug)]
pub struct Table {
    pub width: usize,
    pub bytes: Rc<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    /// Worth nothing once the word is done; as long as it is grown to.
    Scratch,
    /// Kept from word to word and text to text, zeros at first: this many entries.
    Kept(usize),
}

/// What the program reads and writes: entries of `width` bytes each.
#[derive(Clone, Debug)]
pub struct Array {
    pub name: &'static str,
    pub width: usize,
    pub life: Life,
    /// How many of its bytes a text is expected to reach, and in how many places apart.
    pub used: usize,
    pub apart: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub tables: Vec<Table>,
    pub arrays: Vec<Array>,
    /// How many locals there are, the arguments among them.
    pub vars: usize,
    /// How many named blocks there are.
    pub scopes: usize,
    pub body: Vec<Stmt>,
}

/// A program being written: the statements go to the innermost block that is open.
pub struct Build {
    pub program: Program,
    open: Vec<Vec<Stmt>>,
}

impl Default for Build {
    fn default() -> Self {
        Build::on(Program {
            vars: 1,
            ..Program::default()
        })
    }
}

impl Build {
    /// Goes on writing `program`, whose body is put aside: [`Self::finish`] gives only what
    /// is written from here.
    pub fn on(mut program: Program) -> Self {
        program.body.clear();
        Build {
            program,
            open: vec![Vec::new()],
        }
    }

    pub fn table(&mut self, width: usize, bytes: Vec<u8>) -> usize {
        let bytes = Rc::new(bytes);
        self.program.tables.push(Table { width, bytes });
        self.program.tables.len() - 1
    }

    pub fn array(&mut self, name: &'static str, width: usize, life: Life) -> usize {
        let used = usize::MAX;
        self.program.arrays.push(Array {
            name,
            width,
            life,
            used,
            apart: 1,
        });
        self.program.arrays.len() - 1
    }

    pub fn push(&mut self, stmt: Stmt) {
        self.open.last_mut().expect("a block is open").push(stmt);
    }

    /// A new local that is `value`.
    pub fn local(&mut self, value: Expr) -> Expr {
        let var = self.program.vars;
        self.program.vars += 1;
        self.push(Stmt::Set(var, value));
        Expr::Var(var)
    }

    pub fn set(&mut self, local: &Expr, value: Expr) {
        let Expr::Var(var) = local else {
            unreachable!("only a local is set")
        };
        self.push(Stmt::Set(*var, value));
    }

    pub fn store(&mut self, array: usize, index: Expr, value: Expr) {
        self.push(Stmt::Store(array, index, value));
    }

    fn block(&mut self, write: impl FnOnce(&mut Self)) -> Vec<Stmt> {
        self.open.push(Vec::new());
        write(self);
        self.open.pop().expect("the block that was opened")
    }

    pub fn when(&mut self, condition: Expr, then: impl FnOnce(&mut Self)) {
        let then = self.block(then);
        self.push(Stmt::If(condition, then, Vec::new()));
    }

    pub fn either(
        &mut self,
        condition: Expr,
        then: impl FnOnce(&mut Self),
        otherwise: impl FnOnce(&mut Self),
    ) {
        let (then, otherwise) = (self.block(then), self.block(otherwise));
        self.push(Stmt::If(condition, then, otherwise));
    }

    pub fn repeat(&mut self, body: impl FnOnce(&mut Self)) {
        let body = self.block(body);
        self.push(Stmt::Loop(body));
    }

    /// `body` as a block with a name of its own, which `body` is told.
    pub fn scope(&mut self, body: impl FnOnce(&mut Self, usize)) {
        let name = self.program.scopes;
        self.program.scopes += 1;
        let body = self.block(|b| body(b, name));
        self.push(Stmt::Scope(name, body));
    }

    /// `body` as the block of a name there already is, which this one is written for.
    pub fn again(&mut self, name: usize, body: impl FnOnce(&mut Self)) {
        let body = self.block(body);
        self.push(Stmt::Scope(name, body));
    }

    /// Writes `block` again, with every block in it, but for the statements `with` writes
    /// something else for: it says of each whether it did.
    pub fn copy(&mut self, block: &[Stmt], with: &mut dyn FnMut(&mut Build, &Stmt) -> bool) {
        for stmt in block {
            if with(self, stmt) {
                continue;
            }
            match stmt {
                Stmt::If(condition, then, otherwise) => {
                    let then = self.block(|b| b.copy(then, with));
                    let otherwise = self.block(|b| b.copy(otherwise, with));
                    self.push(Stmt::If(condition.clone(), then, otherwise));
                }
                Stmt::Loop(body) => {
                    let body = self.block(|b| b.copy(body, with));
                    self.push(Stmt::Loop(body));
                }
                Stmt::Scope(name, body) => {
                    let body = self.block(|b| b.copy(body, with));
                    self.push(Stmt::Scope(*name, body));
                }
                Stmt::Within(from, to, body) => {
                    let body = self.block(|b| b.copy(body, with));
                    self.push(Stmt::Within(from.clone(), to.clone(), body));
                }
                Stmt::Given(given, body) => {
                    let body = self.block(|b| b.copy(body, with));
                    self.push(Stmt::Given(*given, body));
                }
                other => self.push(other.clone()),
            }
        }
    }

    /// `body`, of which it is known when it is reached.
    pub fn given(&mut self, given: Given, body: impl FnOnce(&mut Self)) {
        let body = self.block(body);
        self.push(Stmt::Given(given, body));
    }

    /// `body`, for which the word is the bytes of this one from `from` up to `to`.
    pub fn within(&mut self, from: Expr, to: Expr, body: impl FnOnce(&mut Self)) {
        let body = self.block(body);
        self.push(Stmt::Within(from, to, body));
    }

    /// Leaves the innermost loop if `condition` is not zero.
    pub fn leave_if(&mut self, condition: Expr) {
        self.push(Stmt::If(condition, vec![Stmt::Break], Vec::new()));
    }

    /// `body` for each value of a new local from `from` up to, not including, `to`.
    pub fn each(&mut self, from: Expr, to: Expr, body: impl FnOnce(&mut Self, &Expr)) {
        self.each_ending(from, to, None, body)
    }

    /// [`Self::each`], of which it may be known how often a round is the last.
    pub fn each_ending(
        &mut self,
        from: Expr,
        to: Expr,
        ends: Option<Odds>,
        body: impl FnOnce(&mut Self, &Expr),
    ) {
        let at = self.local(from);
        self.repeat(|b| {
            let done = at.clone().lt(to).not();
            b.leave_if(match ends {
                Some(ends) => done.odds(ends),
                None => done,
            });
            body(b, &at);
            b.set(&at, at.clone() + c(1));
        });
    }

    pub fn finish(mut self) -> Program {
        self.program.body = self.open.pop().expect("the outermost block");
        self.program
    }
}

/// A constant.
pub fn c(value: u64) -> Expr {
    Expr::Const(value)
}

pub fn var(var: Var) -> Expr {
    Expr::Var(var)
}

pub fn byte(index: Expr) -> Expr {
    Expr::Byte(Box::new(index))
}

pub fn eight(index: Expr) -> Expr {
    Expr::Eight(Box::new(index))
}

pub fn load(table: usize, index: Expr) -> Expr {
    Expr::Load(table, Box::new(index))
}

pub fn read(array: usize, index: Expr) -> Expr {
    Expr::Read(array, Box::new(index))
}

pub fn select(condition: Expr, then: Expr, otherwise: Expr) -> Expr {
    Expr::Select(Box::new(condition), Box::new(then), Box::new(otherwise))
}

impl Expr {
    fn bin(self, op: Op, other: Expr) -> Expr {
        Expr::Bin(op, Box::new(self), Box::new(other))
    }

    pub fn lt(self, other: Expr) -> Expr {
        self.bin(Op::Lt, other)
    }

    pub fn is(self, other: Expr) -> Expr {
        self.bin(Op::Eq, other)
    }

    pub fn differs(self, other: Expr) -> Expr {
        self.bin(Op::Ne, other)
    }

    /// This, known to be other than zero this often.
    pub fn likely(self, odds: f64) -> Expr {
        Expr::Likely(Box::new(self), Odds::Is(odds))
    }

    /// This, other than zero as often as `odds` says.
    pub fn odds(self, odds: Odds) -> Expr {
        Expr::Likely(Box::new(self), odds)
    }

    pub fn and(self, other: Expr) -> Expr {
        self.bin(Op::And, other)
    }

    /// One if this is zero, and zero otherwise.
    pub fn not(self) -> Expr {
        self.is(c(0))
    }
}

macro_rules! operators {
    ($($trait:ident $method:ident $op:ident;)*) => {$(
        impl ops::$trait for Expr {
            type Output = Expr;
            fn $method(self, other: Expr) -> Expr {
                self.bin(Op::$op, other)
            }
        }
    )*};
}

operators! {
    Add add Add;
    Sub sub Sub;
    Mul mul Mul;
    BitAnd bitand And;
    BitOr bitor Or;
    BitXor bitxor Xor;
    Shl shl Shl;
    Shr shr Shr;
}
