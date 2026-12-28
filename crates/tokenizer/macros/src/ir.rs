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
    /// Shifted by the lowest six bits of what it is shifted by.
    Shl,
    Shr,
    /// Shifted up, with the bits that are shifted out put in below.
    Turn,
    Lt,
    Eq,
    Ne,
}

/// When a block is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Given {
    /// When what the program is run on was not found where such are kept.
    Fresh(Kept),
    /// When it was.
    Found(Kept),
    /// For a word of fewer bytes than this, and for one of as many or more.
    Shorter(u32),
    Longer(u32),
    /// For a word of more than one token.
    Several,
    /// For a word that is more than one stretch.
    Parts,
    /// For a word that has a character of more than one byte in its first eight bytes.
    Wide,
}

/// Where the words of more than `above` bytes, of no more than `bytes` bytes and of `least`
/// to `tokens` tokens, are kept with their tokens: each at the one of `1 << bits` places
/// its bytes say.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Kept {
    pub above: u32,
    pub bits: u32,
    pub bytes: u32,
    pub least: u32,
    pub tokens: u32,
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
    /// As likely as what the program is run on is one token, where a branch before went the
    /// same way for all but this part of what is more than one.
    Foretold(f64),
    /// Once in as many times as what the program is run on has merges, and once more:
    /// it has as many symbols as this local is expected to be, and is left with its tokens.
    Merged(Var),
    /// Once in as many times as half of what this local is expected to be, and once more:
    /// half the symbols a word has.
    Shifted(Var),
    /// Once in as many times as what the program is run on has tokens, and once more.
    Tokens,
    /// Once in as many times as a token of what the program is run on has bytes, and once
    /// more.
    Bytes,
    /// As likely as what the program is run on is this many bytes or fewer.
    Within(u32),
    /// Once in as many times as what the program is run on has eights of bytes, and once
    /// more.
    Eights,
    /// As likely as what the program is run on is found where such are kept.
    Found(Kept),
    /// Once in as many times as what the program is run on has characters.
    Ends,
    /// As often as a character of what the program is run on is the last of a stretch.
    Cut,
    /// As often as a stretch of what the program is run on is all of it.
    Alone,
    /// As often as one is not the last of them.
    Goes,
    /// As likely as a character of what the program is run on is one byte.
    Plain,
    /// As likely as one that is more, and is not of fewer bytes than this, is of this many
    /// and so is the one after it.
    Pair(u32),
    /// As likely as what the program is run on has a character of more than one byte in its
    /// first eight bytes.
    Wide,
    /// As likely as what the program is run on is one stretch, or is not cut: where those
    /// are left as they are that have no character of more than one byte in their first
    /// eight bytes.
    Whole {
        skips: bool,
    },
    /// As likely as what the program is run on, having this many tokens or more, has more.
    More(u32),
    /// As likely as two neighbouring symbols both have a number below this.
    Near(u32),
    /// As likely as two that do not are a merge's.
    Makes(u32),
    /// As often as a search of a word decides so.
    Sought(Sought),
}

/// What a search of a word decides. A sample says how often it decides so, of the words in
/// it that are new; where none does, it is taken to be as often as [`Sought::assumed`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sought {
    /// The word is at its end.
    Done,
    /// No tries are left.
    Spent,
    /// The token before was taken, and the longest from here is read.
    Next,
    /// Nothing is known of the token.
    Odd,
    /// A row can go on from where the token ends, and there is a token before it.
    Meets,
    /// The token is taken.
    Fits,
    /// A token that is not taken starts with a shorter one.
    Shorter,
    /// There is no token before to take back.
    Stuck,
    /// A start goes on to no longer one with the word's next byte.
    Ended,
    /// Two tokens asked after both have a low number.
    Near,
    /// Two tokens asked after, not both of a low number, are a merge's.
    Made,
    /// What two tokens make is made before the one of them last taken apart.
    Merges,
    /// Of two tokens, the left is the one made later.
    Later,
    /// A token taken apart is one byte, and the other is taken apart as well.
    Both,
    /// Both tokens are one byte.
    Whole,
}

impl Sought {
    pub const COUNT: usize = 15;

    pub fn assumed(self) -> Odds {
        match self {
            Sought::Done => Odds::Tokens,
            Sought::Ended => Odds::Bytes,
            Sought::Spent | Sought::Odd | Sought::Stuck => Odds::Is(0.0),
            Sought::Next | Sought::Fits | Sought::Shorter => Odds::Is(0.9),
            Sought::Meets => Odds::Is(0.7),
            Sought::Later => Odds::Is(0.5),
            Sought::Both | Sought::Whole => Odds::Is(0.3),
            Sought::Made => Odds::Is(0.2),
            Sought::Near | Sought::Merges => Odds::Is(0.1),
        }
    }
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
    /// The place of the lowest bit that is set, and of the highest: of some bit, where none
    /// is.
    Lowest(Box<Expr>),
    Highest(Box<Expr>),
    /// The least entry of an array of lanes.
    Least(usize),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Set(Var, Expr),
    /// Writes an entry of an array; nothing outside it.
    Store(usize, Expr, Expr),
    /// Makes a scratch array at least this many entries.
    Grow(usize, Expr),
    /// Makes every lane of an array this.
    Fill(usize, u64),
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
    /// The block, which is the last thing the program does, as a function of its own that is
    /// given the values of these locals: leaving any block it is in is returning from it.
    Apart(Vec<Var>, Vec<Stmt>),
    /// Gives out a token: its id in the vocabulary.
    Emit(Expr),
    /// Gives out as many tokens as the first says of those the rest are: no branch is on
    /// how many.
    Give(Expr, Vec<Expr>),
    Return,
}

impl Stmt {
    /// Where a branch does no more than set a local to what is at hand, one way or both,
    /// it is no branch: what is set, whether that is where the condition holds, and to
    /// what. Both ways are worked out and one is chosen, so nothing is lost where it is
    /// not foretold which.
    pub fn chosen(&self) -> Option<Vec<(Var, bool, &Expr)>> {
        /// As many operations, or more than any where something is read.
        fn operations(expr: &Expr) -> usize {
            match expr {
                Expr::Const(_) | Expr::Var(_) => 0,
                Expr::Bin(_, left, right) => {
                    (operations(left).saturating_add(operations(right))).saturating_add(1)
                }
                Expr::Likely(value, _) => operations(value),
                _ => usize::MAX,
            }
        }
        let Stmt::If(_, then, otherwise) = self else {
            return None;
        };
        let ways = [(true, then), (false, otherwise)].into_iter();
        ways.flat_map(|(way, block)| block.iter().map(move |stmt| (way, block.len(), stmt)))
            .map(|(way, many, stmt)| match stmt {
                Stmt::Set(var, value) if many == 1 && operations(value) <= 1 => {
                    Some((*var, way, value))
                }
                _ => None,
            })
            .collect()
    }
}

/// What the compiler wrote, and the program only reads: entries of `width` bytes each.
#[derive(Clone, Debug)]
pub struct Table {
    pub width: usize,
    pub bytes: Rc<Vec<u8>>,
    pub keys: Keys,
}

/// What a table is read at, as far as it says how often a read is of what was read before:
/// two symbols of a word that are neighbours, a token, the word itself, a step from the
/// start of one token to the start of a longer one, or what nothing is known of. Of the
/// steps a sample counts the lines of the table that are read, the table being laid out
/// by what the sample reads; of the others, what each read is at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Keys {
    #[default]
    Any,
    Pairs,
    Tokens,
    Units,
    Steps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    /// Worth nothing once the word is done; as long as it is grown to.
    Scratch,
    /// Kept from word to word and text to text, zeros at first: this many entries.
    Kept(usize),
    /// Worth nothing once the block is done that fills it: this many entries of four
    /// bytes, a power of two, which the machine works on together. An index is cut to it.
    Lanes(usize),
}

/// What the program reads and writes: entries of `width` bytes each.
#[derive(Clone, Debug)]
pub struct Array {
    pub name: &'static str,
    pub width: usize,
    pub life: Life,
    /// For what is kept of each word at the place its bytes say: what that is.
    pub places: Option<Places>,
}

/// What an array keeps of words, each at the place its bytes say: which words, and how
/// many entries a place is.
#[derive(Clone, Copy, Debug)]
pub struct Places {
    pub kept: Kept,
    pub entries: usize,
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
        self.keyed(Keys::Any, width, bytes)
    }

    /// A table that is read at `keys`.
    pub fn keyed(&mut self, keys: Keys, width: usize, bytes: Vec<u8>) -> usize {
        let bytes = Rc::new(bytes);
        self.program.tables.push(Table { width, bytes, keys });
        self.program.tables.len() - 1
    }

    /// Tables that were written for another program: how many there were before them.
    pub fn tables(&mut self, tables: &[Table]) -> usize {
        let before = self.program.tables.len();
        self.program.tables.extend_from_slice(tables);
        before
    }

    pub fn array(&mut self, name: &'static str, width: usize, life: Life) -> usize {
        self.program.arrays.push(Array {
            name,
            width,
            life,
            places: None,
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

    /// `block` with locals of its own: every local it sets is a new one.
    pub fn apart(&mut self, block: &[Stmt]) -> Vec<Stmt> {
        fn sets(block: &[Stmt], new: &mut Vec<(Var, Var)>, vars: &mut usize) {
            for stmt in block {
                match stmt {
                    Stmt::Set(var, _) if !new.iter().any(|(old, _)| old == var) => {
                        new.push((*var, *vars));
                        *vars += 1;
                    }
                    Stmt::If(_, then, otherwise) => {
                        sets(then, new, vars);
                        sets(otherwise, new, vars);
                    }
                    Stmt::Loop(body)
                    | Stmt::Scope(_, body)
                    | Stmt::Within(_, _, body)
                    | Stmt::Given(_, body) => sets(body, new, vars),
                    _ => {}
                }
            }
        }
        fn expr(of: &Expr, new: &[(Var, Var)]) -> Expr {
            let boxed = |of: &Expr| Box::new(expr(of, new));
            match of {
                Expr::Const(value) => Expr::Const(*value),
                Expr::Var(var) => {
                    let found = new.iter().find(|(old, _)| old == var);
                    Expr::Var(found.map_or(*var, |(_, new)| *new))
                }
                Expr::Bin(op, left, right) => Expr::Bin(*op, boxed(left), boxed(right)),
                Expr::Select(condition, then, otherwise) => {
                    Expr::Select(boxed(condition), boxed(then), boxed(otherwise))
                }
                Expr::Byte(index) => Expr::Byte(boxed(index)),
                Expr::Eight(index) => Expr::Eight(boxed(index)),
                Expr::Likely(value, odds) => {
                    let found = |var: &Var| new.iter().find(|(old, _)| old == var);
                    let renamed = |var: &Var| found(var).map_or(*var, |(_, new)| *new);
                    let odds = match odds {
                        Odds::Merged(var) => Odds::Merged(renamed(var)),
                        Odds::Shifted(var) => Odds::Shifted(renamed(var)),
                        odds => *odds,
                    };
                    Expr::Likely(boxed(value), odds)
                }
                Expr::Load(table, index) => Expr::Load(*table, boxed(index)),
                Expr::Read(array, index) => Expr::Read(*array, boxed(index)),
                Expr::Lowest(of) => Expr::Lowest(boxed(of)),
                Expr::Highest(of) => Expr::Highest(boxed(of)),
                Expr::Least(array) => Expr::Least(*array),
            }
        }
        fn stmts(block: &[Stmt], new: &[(Var, Var)]) -> Vec<Stmt> {
            let of = |of: &Expr| expr(of, new);
            let each = |stmt: &Stmt| match stmt {
                Stmt::Set(var, value) => {
                    let found = new.iter().find(|(old, _)| old == var);
                    Stmt::Set(found.map_or(*var, |(_, new)| *new), of(value))
                }
                Stmt::Store(array, index, value) => Stmt::Store(*array, of(index), of(value)),
                Stmt::Grow(array, len) => Stmt::Grow(*array, of(len)),
                Stmt::Fill(array, value) => Stmt::Fill(*array, *value),
                Stmt::If(condition, then, otherwise) => {
                    Stmt::If(of(condition), stmts(then, new), stmts(otherwise, new))
                }
                Stmt::Loop(body) => Stmt::Loop(stmts(body, new)),
                Stmt::Scope(name, body) => Stmt::Scope(*name, stmts(body, new)),
                Stmt::Within(from, to, body) => Stmt::Within(of(from), of(to), stmts(body, new)),
                Stmt::Given(given, body) => Stmt::Given(*given, stmts(body, new)),
                Stmt::Apart(..) => unreachable!("a block is made a function last of all"),
                Stmt::Emit(id) => Stmt::Emit(of(id)),
                Stmt::Give(count, ids) => Stmt::Give(of(count), ids.iter().map(of).collect()),
                Stmt::Break => Stmt::Break,
                Stmt::Exit(name) => Stmt::Exit(*name),
                Stmt::Return => Stmt::Return,
            };
            block.iter().map(each).collect()
        }
        let mut new = Vec::new();
        sets(block, &mut new, &mut self.program.vars);
        stmts(block, &new)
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

pub fn lowest(of: Expr) -> Expr {
    Expr::Lowest(Box::new(of))
}

pub fn highest(of: Expr) -> Expr {
    Expr::Highest(Box::new(of))
}

pub fn select(condition: Expr, then: Expr, otherwise: Expr) -> Expr {
    Expr::Select(Box::new(condition), Box::new(then), Box::new(otherwise))
}

impl Expr {
    fn bin(self, op: Op, other: Expr) -> Expr {
        Expr::Bin(op, Box::new(self), Box::new(other))
    }

    /// This turned up by so many bits.
    pub fn turned(self, by: u32) -> Expr {
        self.bin(Op::Turn, c(by as u64))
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
