// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE OP TAPE — every program the device compile reads, as a typed `static`.
//!
//! The front (the shared pipeline and the Spyre lowering) runs once, in the op tape crate's build
//! script (`scratchy-target-spyre-tape`). Each launch group it lowers is written down as a
//! [`TapeGroup`]: its programs, each under its op's name, every DISTINCT program ([`SdscOp`],
//! compared as the typed value it is) written once as a `static` the groups refer to. The models
//! crate names the tape crate as a build-dependency, so its build script is compiled against those
//! statics: what dxp is handed is `&'static SdscOp`, rustc-built constants, and nothing is lowered
//! a second time.
//!
//! A value is written as the `const` expression that rebuilds it ([`Tokens`]), through its type's
//! `baked` const constructor where its fields are its own; the parts programs share (a node of one
//! shape at another base, a layout, a compute op) are named once ([`TapeWriter::shared`]).
//!
//! ## The programs, in shards
//!
//! rustc evaluates a crate's statics one after another, and the programs are most of the tape's: so
//! they are written in [`TAPE_SHARDS`] crates of their own (`scratchy-target-spyre-tape-shard-<k>`),
//! which compile at once. Each holds its programs in arrays of [`PROGRAMS_PER_CHUNK`] (one array of
//! every program builds one MIR expression; one `static` each pays rustc's per-item cost every
//! time), beside each program's descriptor, a run of the launch groups, each trip
//! naming its program by its [`ProgramIx`] ([`TapeShard`]), and the laws of the dims the
//! descriptors declare (each shard's `dims`, every distinct dim type dealt to one shard, in turn);
//! the tape crate holds what they share. The models crate depends on every shard and finds a
//! program and a group through [`TapeShards`].

use std::collections::HashMap;
use std::sync::PoisonError;

use crate::wire::SdscOp;

/// How many crates the tape's programs are written in: they compile at once.
pub const TAPE_SHARDS: usize = 8;

/// How many programs one `static` array of a shard holds. MEASURED on granite-3.1-2b's tape (42,548
/// programs) in one crate: one `static` per program compiled in 13.1 s; arrays of 32, 256, 1,024
/// and 4,096 programs in 9.1, 8.9, 9.5 and 11.1 s.
pub const PROGRAMS_PER_CHUNK: usize = 256;

/// A program's place on the tape: its index among every distinct program, in first-met order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramIx(u32);

impl ProgramIx {
    /// The program at index `v`.
    pub const fn new(v: u32) -> Self {
        Self(v)
    }

    /// Its index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A program's descriptor on the tape: the place of its [`Dsc`](crate::wire::Dsc) among the
/// distinct descriptors the tape's programs hold, in first-met order. Programs that differ only in
/// their descriptor's name, its bases or their chunk explorer setting share one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DscIx(u32);

impl DscIx {
    /// The descriptor at index `v`.
    pub const fn new(v: u32) -> Self {
        Self(v)
    }

    /// Its index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One shard of the tape: its programs, in arrays of [`PROGRAMS_PER_CHUNK`], with each program's
/// [`DscIx`] in the programs' order, and its launch groups.
#[derive(Clone, Copy, Debug)]
pub struct TapeShard {
    pub chunks: &'static [&'static [SdscOp]],
    pub dscs: &'static [DscIx],
    pub groups: &'static [TapeGroup],
}

/// Every program and launch group of the tape: each shard's, in order.
#[derive(Clone, Copy, Debug)]
pub struct TapeShards {
    shards: [&'static TapeShard; TAPE_SHARDS],
    chunks_per_shard: usize,
    groups_per_shard: usize,
}

impl TapeShards {
    /// The shards, `chunks_per_shard` program arrays and `groups_per_shard` groups to each but the
    /// last.
    pub const fn new(
        shards: [&'static TapeShard; TAPE_SHARDS],
        chunks_per_shard: usize,
        groups_per_shard: usize,
    ) -> Self {
        TapeShards {
            shards,
            chunks_per_shard,
            groups_per_shard,
        }
    }

    /// Program `p`'s shard, and its place among the shard's programs.
    fn at(&self, p: ProgramIx) -> (&'static TapeShard, usize) {
        let per_shard = self.chunks_per_shard * PROGRAMS_PER_CHUNK;
        let p = p.0 as usize;
        (self.shards[p / per_shard], p % per_shard)
    }

    /// Program `p`'s descriptor.
    pub fn dsc_ix(&self, p: ProgramIx) -> DscIx {
        let (shard, i) = self.at(p);
        shard.dscs[i]
    }

    /// Program `p`.
    pub fn get(&self, p: ProgramIx) -> &'static SdscOp {
        let (shard, i) = self.at(p);
        &shard.chunks[i / PROGRAMS_PER_CHUNK][i % PROGRAMS_PER_CHUNK]
    }

    /// Group `g`.
    pub fn group(&self, g: TapeGroupIx) -> &'static TapeGroup {
        let g = g.get() as usize;
        &self.shards[g / self.groups_per_shard].groups[g % self.groups_per_shard]
    }

    /// How many launch groups the tape holds.
    pub fn group_count(&self) -> usize {
        self.shards.iter().map(|s| s.groups.len()).sum()
    }
}

/// One launch group of the tape: its programs, each under its op's name, in launch order — exactly
/// what dxp compiles a group from.
#[derive(Clone, Copy, Debug)]
pub struct TapeGroup {
    pub trips: &'static [(&'static str, ProgramIx)],
}

impl TapeGroup {
    /// Its programs, each under its op's name.
    pub fn trips(
        &self,
        programs: &TapeShards,
    ) -> impl ExactSizeIterator<Item = (&'static str, &'static SdscOp)> {
        let programs = *programs;
        self.trips.iter().map(move |&(n, p)| (n, programs.get(p)))
    }

    /// How much there is to compile: its programs' allocations, a proxy for its compile time that
    /// orders the longest group first.
    pub fn weight(&self, programs: &TapeShards) -> usize {
        self.trips(programs)
            .map(|(_, op)| op.dscs_.dsc().scheduleTree_.len())
            .sum()
    }
}

/// A launch group's place on the tape: the index of its [`TapeGroup`] among the shards' groups, in
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TapeGroupIx(u32);

impl TapeGroupIx {
    /// Group `g` of the shards' groups.
    pub const fn new(g: u32) -> Self {
        TapeGroupIx(g)
    }

    /// Its index among the shards' groups.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for TapeGroupIx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tape group {}", self.0)
    }
}

/// ⭐ THE BUILD'S TAPE, AS A TYPE — what the device compile is specialized for.
///
/// A build names one model, one quant and one chip, so every program the device compile reads is a
/// constant of the build: the front wrote it down as rustc-built data, and the models crate's build
/// script, compiled against it, names it here. A launch group's programs, their descriptors (each
/// declared dim's type law is a shard's `dims::s<N>`) are read through these consts by the group's
/// [`TapeGroupIx`], the one argument a launch genuinely varies by.
pub trait BakedTape {
    /// Every launch group, at its [`TapeGroupIx`], and every program, with its descriptor's
    /// [`DscIx`].
    const SHARDS: TapeShards;

    /// Group `g`.
    fn group(g: TapeGroupIx) -> &'static TapeGroup {
        Self::SHARDS.group(g)
    }

    /// Group `g`'s programs, each under its op's name, in launch order.
    fn trips(g: TapeGroupIx) -> impl ExactSizeIterator<Item = (&'static str, &'static SdscOp)> {
        Self::group(g).trips(&Self::SHARDS)
    }

    /// Group `g`'s programs' descriptors, in launch order.
    fn dscs(g: TapeGroupIx) -> impl ExactSizeIterator<Item = DscIx> {
        Self::group(g)
            .trips
            .iter()
            .map(|&(_, p)| Self::SHARDS.dsc_ix(p))
    }

    /// Every group, at its index.
    fn groups() -> impl ExactSizeIterator<Item = TapeGroupIx> {
        (0..Self::SHARDS.group_count() as u32).map(TapeGroupIx::new)
    }
}

/// One compiled launch group, IN MEMORY — what the emitter hands the macro to bake.
///
/// Made from the compile's plan and packets by the device compile (`scratchy-target-spyre-bake`),
/// the one crate where the compiler that produced them is in scope; read by the glue fill.
#[derive(Clone, Debug, Default)]
pub struct CompiledGroup {
    /// The device image (the first packet). Empty for a group compiled to a job plan alone.
    pub init_binary: Vec<u8>,
    /// `ComputeOnDevice.job_bin_ptr` — where execution starts.
    pub job_bin_ptr: u64,
    /// The finished program-correction flits, or empty when this program needs no correction.
    pub correction: Vec<u8>,
}

/// A value the emitted code needs and only the device compile knows: a hole in the glue the front
/// renders, filled by the models crate from the compiled group it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hole {
    /// The group's `job_bin_ptr`.
    JobBinPtr { group: u32 },
    /// The group's device image, a row of image table `table`.
    Image { group: u32, table: u32 },
    /// Image table `table`: the one `static` its rows name.
    Images { table: u32 },
}

impl Hole {
    /// The text that stands for hole `n` in the rendered glue: one identifier, rendered as itself
    /// and a space, which the filled value's own rendering replaces.
    pub const MARK: &'static str = "__scratchy_tape_hole_";
}

/// `format_args!` onto a `String`, which always takes a write.
macro_rules! put {
    ($out:expr, $($arg:tt)*) => {
        std::fmt::Write::write_fmt($out, format_args!($($arg)*)).expect("a string takes a write")
    };
}
pub(crate) use put;

/// A value as the `const` expression that rebuilds it.
pub trait Tokens {
    /// The expression, onto `out`; the parts it shares with other values named in `w`.
    fn tokens(&self, w: &mut TapeWriter, out: &mut String);
}

/// How a shared part is held: a `const` copied at each use, or a `static` referred to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Const,
    Static,
}

impl Held {
    /// The item's keyword.
    fn item(self) -> &'static str {
        match self {
            Held::Const => "const",
            Held::Static => "static",
        }
    }

    /// What the item's name starts with.
    fn prefix(self) -> char {
        match self {
            Held::Const => 'C',
            Held::Static => 'S',
        }
    }
}

/// A shared part's type: `T` as named, or `&[T]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty<'a> {
    Of(&'a str),
    SliceOf(&'a str),
}

impl Ty<'_> {
    /// Held beyond the call that names it.
    fn owned(self) -> OwnedTy {
        match self {
            Ty::Of(t) => OwnedTy(false, t.into()),
            Ty::SliceOf(t) => OwnedTy(true, t.into()),
        }
    }
}

impl std::fmt::Display for Ty<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ty::Of(t) => f.write_str(t),
            Ty::SliceOf(t) => write!(f, "&[{t}]"),
        }
    }
}

/// A [`Ty`], held: whether it is a slice of the type it names.
#[derive(Clone, Debug, PartialEq, Eq)]
struct OwnedTy(bool, Box<str>);

impl OwnedTy {
    fn ty(&self) -> Ty<'_> {
        match self.0 {
            false => Ty::Of(&self.1),
            true => Ty::SliceOf(&self.1),
        }
    }
}

/// A shared part, as a writer that names parts provisionally spelled it: how it is held, its type
/// and its expression, each part it names in the expression by its provisional mark.
struct Part {
    held: Held,
    ty: OwnedTy,
    expr: std::sync::Arc<str>,
}

/// The parts it has met, by expression, each with how it is held, its type and its provisional
/// number. Two calls naming one expression under two types are two parts: which type a part's item
/// is written with is the first call's, which only the writer that names the parts in order knows.
type Met<K> = HashMap<K, Vec<(Held, OwnedTy, u32)>>;

/// Of `met`'s parts of one expression, the one held as `held` with type `ty`.
fn met_as(parts: Option<&Vec<(Held, OwnedTy, u32)>>, held: Held, ty: Ty<'_>) -> Option<u32> {
    parts?
        .iter()
        .find(|(h, t, _)| *h == held && t.ty() == ty)
        .map(|&(_, _, n)| n)
}

/// ⭐ THE SHARED PARTS OF A TAPE SPELLED BY MANY WRITERS AT ONCE — each distinct part once, under a
/// provisional number ([`TapeWriter::provisional`]). The numbers are the order of a race; the
/// names a tape file carries are given by [`Names::name`], in the order the parts are called for.
///
/// Held in [`INTERNER_PARTS`] parts, each expression in the one its hash picks, so writers meeting
/// different expressions at once never wait on one lock, and writers meeting a part another has
/// already numbered read it at once.
pub struct Interner {
    parts: [std::sync::RwLock<Interned>; INTERNER_PARTS],
    hasher: std::collections::hash_map::RandomState,
    /// The number the next part met, in whichever interner part, is given.
    next: std::sync::atomic::AtomicU32,
}

/// How many parts an [`Interner`] is held in: many more than the threads that spell a tape.
const INTERNER_PARTS: usize = 64;

impl Default for Interner {
    fn default() -> Self {
        Interner {
            parts: std::array::from_fn(|_| Default::default()),
            hasher: Default::default(),
            next: Default::default(),
        }
    }
}

#[derive(Default)]
struct Interned {
    numbers: Met<std::sync::Arc<str>>,
    /// Each part this interner part holds, with its number.
    parts: Vec<(u32, Part)>,
}

impl Interner {
    /// The provisional number of the part held as `held`, of type `ty`, spelled `expr`.
    fn number(&self, held: Held, ty: Ty<'_>, expr: &str) -> u32 {
        use std::hash::BuildHasher as _;
        let at = &self.parts[self.hasher.hash_one(expr) as usize % INTERNER_PARTS];
        let numbered = |i: &Interned| met_as(i.numbers.get(expr), held, ty);
        if let Some(n) = numbered(&at.read().unwrap_or_else(PoisonError::into_inner)) {
            return n;
        }
        let mut i = at.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = numbered(&i) {
            return n;
        }
        let n = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let expr: std::sync::Arc<str> = expr.into();
        i.parts.push((
            n,
            Part {
                held,
                ty: ty.owned(),
                expr: expr.clone(),
            },
        ));
        i.numbers
            .entry(expr)
            .or_default()
            .push((held, ty.owned(), n));
        n
    }
}

/// What opens and closes a provisional part's number in a provisionally spelled text: control
/// characters, which a value's spelling never holds (a string is spelled escaped).
const MARK_OPEN: char = '\u{1}';
const MARK_CLOSE: char = '\u{2}';

/// The tape file being written: the `const` items values share, each once.
///
/// A writer either names each shared part as it is first called for (the default), or spells
/// provisionally ([`TapeWriter::provisional`]): each part by its number in an [`Interner`] many
/// writers share, every call it makes recorded in order ([`TapeWriter::calls`]), so the text of
/// values spelled by many writers at once is the text one writer spelling them in order writes,
/// once a writer that names ([`Names::name`]) takes their calls in that order.
pub struct TapeWriter<'i> {
    mode: Mode<'i>,
    /// Emptied expression buffers, for the next part spelled.
    spare: Vec<String>,
}

enum Mode<'i> {
    Naming {
        items: String,
        /// Each named part's number, by its expression, `const`s' and `static`s' apart.
        named: [HashMap<String, u32>; 2],
    },
    Provisional {
        interner: &'i Interner,
        met: Met<String>,
        calls: Vec<u32>,
    },
}

impl Default for TapeWriter<'_> {
    fn default() -> Self {
        TapeWriter {
            mode: Mode::Naming {
                items: String::new(),
                named: Default::default(),
            },
            spare: Vec::new(),
        }
    }
}

impl<'i> TapeWriter<'i> {
    /// A writer that spells each shared part by its number in `interner`.
    pub fn provisional(interner: &'i Interner) -> Self {
        TapeWriter {
            mode: Mode::Provisional {
                interner,
                met: HashMap::new(),
                calls: Vec::new(),
            },
            spare: Vec::new(),
        }
    }

    /// The expression `expr` spells, of type `ty`, onto `out` as a `const` named once however many
    /// values share it.
    pub fn shared(
        &mut self,
        ty: &str,
        out: &mut String,
        expr: impl FnOnce(&mut Self, &mut String),
    ) {
        self.part(Held::Const, Ty::Of(ty), out, expr);
    }

    /// The expression `expr` spells, of type `ty`, onto `out` as a `static` named once however many
    /// values refer to it — for a value referred to by reference, which a `const` would copy at
    /// each use.
    pub fn shared_static(
        &mut self,
        ty: &str,
        out: &mut String,
        expr: impl FnOnce(&mut Self, &mut String),
    ) {
        self.part(Held::Static, Ty::Of(ty), out, expr);
    }

    fn part(
        &mut self,
        held: Held,
        ty: Ty<'_>,
        out: &mut String,
        expr: impl FnOnce(&mut Self, &mut String),
    ) {
        let mut e = self.spare.pop().unwrap_or_default();
        expr(self, &mut e);
        self.name(held, ty, e, out);
    }

    /// The part held as `held`, of type `ty`, spelled `expr`, onto `out` by its name.
    fn name(&mut self, held: Held, ty: Ty<'_>, mut expr: String, out: &mut String) {
        match &mut self.mode {
            Mode::Naming { items, named } => {
                let count = (named[0].len() + named[1].len()) as u32;
                let n = match named[held as usize].get(expr.as_str()) {
                    Some(&n) => {
                        expr.clear();
                        self.spare.push(expr);
                        n
                    }
                    None => {
                        put!(
                            items,
                            "pub {} {}{count}: {ty} = {expr};\n",
                            held.item(),
                            held.prefix()
                        );
                        named[held as usize].insert(expr, count);
                        count
                    }
                };
                put!(out, "{}{n}", held.prefix());
            }
            Mode::Provisional {
                interner,
                met,
                calls,
            } => {
                let n = match met_as(met.get(expr.as_str()), held, ty) {
                    Some(n) => {
                        expr.clear();
                        self.spare.push(expr);
                        n
                    }
                    None => {
                        let n = interner.number(held, ty, &expr);
                        met.entry(expr).or_default().push((held, ty.owned(), n));
                        n
                    }
                };
                calls.push(n);
                put!(out, "{MARK_OPEN}{n}{MARK_CLOSE}");
            }
        }
    }

    /// `items`, onto `out` as a shared `&'static [T]`, `ty` naming `T`.
    pub fn slice<T: Tokens>(&mut self, ty: &str, items: &[T], out: &mut String) {
        self.part(Held::Const, Ty::SliceOf(ty), out, |w, e| {
            e.push_str("&[");
            list(items, w, e);
            e.push(']');
        });
    }

    /// `items`, onto `out` as a `Cow::Borrowed` of a shared slice.
    pub fn cow<T: Tokens>(&mut self, ty: &str, items: &[T], out: &mut String) {
        out.push_str("Cow::Borrowed(");
        self.slice(ty, items, out);
        out.push(')');
    }

    /// Every shared part a provisional writer called for, in order, each call once.
    pub fn calls(self) -> Vec<u32> {
        match self.mode {
            Mode::Naming { .. } => Vec::new(),
            Mode::Provisional { calls, .. } => calls,
        }
    }

    /// The shared items, then `rest`.
    pub fn finish(self, rest: &str) -> String {
        match self.mode {
            Mode::Naming { mut items, .. } => {
                items.push_str(rest);
                items
            }
            Mode::Provisional { .. } => rest.to_string(),
        }
    }
}

/// ⭐ EACH PROVISIONAL PART'S NAME, as a naming writer gives it ([`Names::name`]).
pub struct Names {
    parts: Vec<Part>,
    names: Vec<Option<Box<str>>>,
}

impl Names {
    /// The names of `interner`'s parts, none given yet.
    pub fn of(interner: Interner) -> Self {
        let mut parts: Vec<Option<Part>> = (0..interner.next.into_inner()).map(|_| None).collect();
        for held in interner.parts {
            for (n, part) in held
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .parts
            {
                parts[n as usize] = Some(part);
            }
        }
        let parts: Vec<Part> = parts
            .into_iter()
            .map(|p| p.expect("every number the interner gave is a part"))
            .collect();
        let names = (0..parts.len()).map(|_| None).collect();
        Names { parts, names }
    }

    /// Each part `calls` calls for, named by `w` in that order: exactly what `w` would have named
    /// had the calls been made on it. A part's own parts are called for before it, so each is
    /// named when its expression is spelled in names.
    pub fn name(&mut self, w: &mut TapeWriter, calls: &[u32]) {
        for &n in calls {
            if self.names[n as usize].is_some() {
                continue;
            }
            let part = &self.parts[n as usize];
            let mut expr = String::with_capacity(part.expr.len());
            self.spell(&part.expr, &mut expr);
            let mut name = String::new();
            w.name(part.held, part.ty.ty(), expr, &mut name);
            self.names[n as usize] = Some(name.into());
        }
    }

    /// `text`, a provisional writer's, onto `out` with each part it names by its name.
    pub fn spell(&self, text: &str, out: &mut String) {
        let mut rest = text;
        while let Some(at) = rest.find(MARK_OPEN) {
            out.push_str(&rest[..at]);
            rest = &rest[at + MARK_OPEN.len_utf8()..];
            let end = rest.find(MARK_CLOSE).expect("a mark is closed");
            let n: usize = rest[..end].parse().expect("a mark holds a number");
            out.push_str(
                self.names[n]
                    .as_deref()
                    .expect("a part is named before it is spelled"),
            );
            rest = &rest[end + MARK_CLOSE.len_utf8()..];
        }
        out.push_str(rest);
    }
}

/// `items`' expressions, comma-separated, onto `out`.
pub fn list<T: Tokens>(items: &[T], w: &mut TapeWriter, out: &mut String) {
    for (i, t) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        t.tokens(w, out);
    }
}

macro_rules! display_tokens {
    ($($t:ty),*) => {$(
        impl Tokens for $t {
            fn tokens(&self, _: &mut TapeWriter, out: &mut String) {
                put!(out, "{self}");
            }
        }
    )*};
}
display_tokens!(u32, u64, i64, usize, bool);

/// A fieldless enum, as its path (its derived `Debug` is its variant's name).
macro_rules! variant_tokens {
    ($($t:ty => $path:literal),* $(,)?) => {$(
        impl Tokens for $t {
            fn tokens(&self, _: &mut TapeWriter, out: &mut String) {
                put!(out, concat!($path, "::{:?}"), self);
            }
        }
    )*};
}
variant_tokens!(
    crate::wire::Dim => "Dim",
    crate::superdsc_opspec::Df => "Df",
    crate::superdsc_opspec::Role => "Role",
    crate::superdsc_opspec::Scale => "Scale",
    crate::superdsc_opspec::Component => "Component",
    crate::superdsc_opspec::OpFunc => "OpFunc",
    crate::superdsc_opspec::EpilogueOpFunc => "EpilogueOpFunc",
    crate::superdsc_opspec::Engine => "Engine",
    crate::wire::QuantizedOperands => "QuantizedOperands",
    crate::wire::IndexHolds => "IndexHolds",
    crate::wire::ChunkExplore => "ChunkExplore",
    crate::sdsc_abstract::StickKind => "StickKind",
);

impl Tokens for &'static str {
    fn tokens(&self, _: &mut TapeWriter, out: &mut String) {
        put!(out, "{self:?}");
    }
}

impl<T: Tokens> Tokens for Option<T> {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        match self {
            Some(t) => {
                out.push_str("Some(");
                t.tokens(w, out);
                out.push(')');
            }
            None => out.push_str("None"),
        }
    }
}

impl<A: Tokens, B: Tokens> Tokens for (A, B) {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push('(');
        self.0.tokens(w, out);
        out.push_str(", ");
        self.1.tokens(w, out);
        out.push(')');
    }
}

impl<T: Tokens, const N: usize> Tokens for [T; N] {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push('[');
        list(self, w, out);
        out.push(']');
    }
}

/// Every type a tape file names, for its `use`.
pub mod prelude {
    pub use super::{DscIx, Hole, ProgramIx, TapeGroup, TapeShard};
    pub use crate::coord::DimCoord;
    pub use crate::extent::Extent;
    pub use crate::op_space::{Extents, OpSpace};
    pub use crate::sdsc_abstract::{DeviceWalk, StickKind, StickLayout};
    pub use crate::superdsc_opspec::{
        Component, Df, Engine, EpilogueOpFunc, ExUnit, ItDim, OpDims, OpFunc, PageExtent,
        PageLanding, Role, Scale, SdscFoldSet,
    };
    pub use crate::wire::{
        AddrFold, AllocName, AllocNode, BackGap, ChunkExplore, ComputeAttrs, ComputeOp,
        ConcreteStart, ConstantInfo, CoordinateMasking, Coordinates, Dim, Dsc, IndexHolds,
        Indirection, LabeledDs, LayoutInfo, LdsRef, MemOrg, NamedConstant, NamedDsc, OpFuncName,
        QuantizedOperands, RoleLayouts, ScheduleTree, SdscOp, Shared, Stick, WireDf,
    };
    pub use crate::work_split::WorkSplit;
    pub use crate::work_split::addr::{
        CoreAddrLaw, CoreStarts, CornerFrame, Fp8KernelKRows, IndexStick,
    };
    pub use std::borrow::Cow;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shared expression is named once, and the second value naming it takes the same const.
    #[test]
    fn a_shared_part_is_written_once() {
        let mut w = TapeWriter::default();
        let (mut a, mut b, mut c) = (String::new(), String::new(), String::new());
        w.slice("u32", &[1u32, 2, 3], &mut a);
        w.slice("u32", &[1u32, 2, 3], &mut b);
        w.slice("u32", &[4u32], &mut c);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(
            w.finish(""),
            "pub const C0: &[u32] = &[1, 2, 3];\npub const C1: &[u32] = &[4];\n"
        );
    }

    /// A value of parts within parts: a `static` naming a slice and a `const` naming the same slice.
    fn nested(n: u32, w: &mut TapeWriter, out: &mut String) {
        w.shared_static("Outer", out, |w, e| {
            e.push_str("Outer(");
            w.slice("u32", &[n, n + 1], e);
            e.push_str(", ");
            w.shared("Inner", e, |w, e| {
                e.push_str("Inner(");
                w.slice("u32", &[n, n + 1], e);
                e.push(')');
            });
            e.push(')');
        });
    }

    /// ⭐ Values spelled provisionally by writers running in any order, their calls named in the
    /// values' order, are the text one writer spelling the values in that order writes.
    #[test]
    fn provisional_writers_named_in_order_write_what_one_writer_writes() {
        let values: [&[u32]; 3] = [&[3, 1], &[1, 7], &[7, 3, 1]];
        let mut one = TapeWriter::default();
        let texts: Vec<String> = values
            .iter()
            .map(|vs| {
                let mut t = String::new();
                for &n in *vs {
                    nested(n, &mut one, &mut t);
                }
                t
            })
            .collect();
        let interner = Interner::default();
        let mut spelled: Vec<(String, Vec<u32>)> = values
            .iter()
            .rev()
            .map(|vs| {
                let mut w = TapeWriter::provisional(&interner);
                let mut t = String::new();
                for &n in *vs {
                    nested(n, &mut w, &mut t);
                }
                (t, w.calls())
            })
            .collect();
        spelled.reverse();
        let mut names = Names::of(interner);
        let mut many = TapeWriter::default();
        for (_, calls) in &spelled {
            names.name(&mut many, calls);
        }
        for ((t, _), want) in spelled.iter().zip(&texts) {
            let mut got = String::new();
            names.spell(t, &mut got);
            assert_eq!(&got, want);
        }
        assert_eq!(many.finish(""), one.finish(""));
    }
}
