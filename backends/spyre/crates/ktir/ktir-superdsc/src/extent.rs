// SPDX-License-Identifier: Apache-2.0
//! ⭐ AN EXTENT IS A NUMBER AND THE DIM IT IS THE VALUE OF.
//!
//! A build names one model, one quant and one arch, so the extents a descriptor iterates are the
//! model's facts, not numbers this crate happened to read. The producer knows which fact each
//! extent is (a config bound, arithmetic over bounds, or a literal): it binds each kernel
//! constexpr at one, and the program's shapes carry them ([`crate::ktir_node::KtirNode::values`]).
//! The door's regions take their extents from those shapes, and every [`ItDim`] takes its extent
//! from the region it indexes, so the dim reaches the descriptor beside its number, one value
//! from the binding to the descriptor.
//!
//! This crate is a leaf with no scratchy dependency, so it cannot name the producer's dims. A
//! named extent carries the producer's own id for its dim ([`DimOf::Named`]), opaque here: the
//! producer numbers its dims and resolves the id where it writes the tape.
//!
//! A dim derived from others (a head-major view's `rows · heads`, a per-head split's quotient) is
//! that derivation over the extents it is derived from ([`Extent::times`], [`Extent::per`]),
//! held once in this crate's table of derivations ([`DimOf::Derived`]), so the dim it is the value
//! of reaches the tape as the same expression its producer or door computed it by.
//!
//! ⛔ EQUALITY, ORDER AND HASHING ARE BY THE NUMBER ALONE. Two programs whose descriptors iterate
//! the same numbers are the same device program whatever dims the producer says they came from,
//! and the tape writes each distinct program once by exactly that comparison (`Tape::group`, by
//! `Eq`/`Hash` on [`SdscOp`](crate::wire::SdscOp)). Comparing the dim too would split one device
//! program into one per dim spelling and compile each again.
//!
//! [`ItDim`]: crate::superdsc_opspec::ItDim

/// The dim an [`Extent`] is the value of. Compares structurally: two dims are one dim when they are
/// the same literal, the same producer id or the same derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimOf {
    /// A constant of the compiler or the target, not a model's: the number is the whole fact.
    Lit,
    /// The producer's dim with this id.
    Named(u32),
    /// The derivation with this index in the build's table of derivations ([`Derivation::of`]).
    Derived(u32),
}

/// How a derived dim is computed from the two extents it is derived from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeriveOp {
    /// Their product.
    Mul,
    /// Their exact quotient.
    Div,
    /// Their ceiling quotient, a partial divisor counted whole (`cdiv`).
    CeilDiv,
    /// The lesser of the two (`min`).
    Min,
}

/// ⭐ A DIM DERIVED FROM TWO OTHERS: the operation and its operands, each a number and its own
/// dim, so a derivation over derivations is a tree the tape spells as the type expression it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Derivation {
    pub op: DeriveOp,
    pub a: (u32, DimOf),
    pub b: (u32, DimOf),
}

/// The build's derivations, each held once: a derived extent names its derivation by its index.
/// Read far more than written (a derivation is interned once and met again at every program that
/// derives it), so the table is read under a shared lock and written under an exclusive one.
#[derive(Default)]
struct Derivations {
    rows: Vec<Derivation>,
    index: std::collections::HashMap<Derivation, u32>,
}

fn derivations() -> &'static std::sync::RwLock<Derivations> {
    static T: std::sync::OnceLock<std::sync::RwLock<Derivations>> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

impl Derivation {
    /// The derivation a [`DimOf::Derived`] names.
    pub fn of(id: u32) -> Derivation {
        derivations()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rows[id as usize]
    }

    /// The derivation's operands, as extents.
    pub fn operands(self) -> (Extent, Extent) {
        let at = |(n, of)| Extent { n, of };
        (at(self.a), at(self.b))
    }

    fn intern(self) -> u32 {
        let held = derivations()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .index
            .get(&self)
            .copied();
        if let Some(id) = held {
            return id;
        }
        let mut t = derivations()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next = t.rows.len() as u32;
        let id = *t.index.entry(self).or_insert(next);
        if id == next {
            t.rows.push(self);
        }
        id
    }
}

/// A number and the dim it is the value of. Compares by the number alone (the module doc says why).
#[derive(Clone, Copy, Debug)]
pub struct Extent {
    n: u32,
    of: DimOf,
}

impl Extent {
    /// The literal `n`.
    pub const fn lit(n: u32) -> Extent {
        Extent { n, of: DimOf::Lit }
    }

    /// `n`, the value of the producer's dim `id`.
    pub const fn named(n: u32, id: u32) -> Extent {
        Extent {
            n,
            of: DimOf::Named(id),
        }
    }

    /// `n`, the value of the derivation `id` ([`Derivation::of`]).
    pub const fn derived(n: u32, id: u32) -> Extent {
        Extent {
            n,
            of: DimOf::Derived(id),
        }
    }

    /// The number.
    pub const fn get(self) -> u32 {
        self.n
    }

    /// The dim the number is the value of.
    pub const fn dim(self) -> DimOf {
        self.of
    }

    /// `self · by`, of the product of the two dims. A product of literals is the literal it is.
    pub fn times(self, by: Extent) -> Extent {
        self.derive(DeriveOp::Mul, by, self.n * by.n)
    }

    /// `self / by`, of the quotient of the two dims: an exact split (`by` divides `self`), as a
    /// per-head width is its row's. A quotient of literals is the literal it is.
    pub fn per(self, by: Extent) -> Extent {
        self.derive(DeriveOp::Div, by, self.n / by.n)
    }

    /// `⌈self / by⌉`, of the ceiling quotient of the two dims: the whole `by`-blocks `self` reaches,
    /// a partial one counted (a context's pages). A quotient of literals is the literal it is.
    pub fn ceil_div(self, by: Extent) -> Extent {
        self.derive(DeriveOp::CeilDiv, by, self.n.div_ceil(by.n))
    }

    /// The lesser of `self` and `other`, of the minimum of the two dims. A minimum of literals is
    /// the literal it is.
    pub fn min(self, other: Extent) -> Extent {
        self.derive(DeriveOp::Min, other, self.n.min(other.n))
    }

    fn derive(self, op: DeriveOp, b: Extent, n: u32) -> Extent {
        if matches!((self.of, b.of), (DimOf::Lit, DimOf::Lit)) {
            return Extent::lit(n);
        }
        let id = Derivation {
            op,
            a: (self.n, self.of),
            b: (b.n, b.of),
        }
        .intern();
        Extent {
            n,
            of: DimOf::Derived(id),
        }
    }

    /// The same extent with every producer dim it names renamed by `rename` — through each
    /// derivation it is, which is derived again over the renamed operands.
    pub fn renamed(self, rename: &mut impl FnMut(Extent) -> Extent) -> Extent {
        match self.of {
            DimOf::Lit => self,
            DimOf::Named(_) => rename(self),
            DimOf::Derived(id) => {
                let d = Derivation::of(id);
                let (a, b) = d.operands();
                let (a, b) = (a.renamed(rename), b.renamed(rename));
                a.derive(d.op, b, self.n)
            }
        }
    }
}

/// The product of `dims`: literal one for none.
pub fn product(dims: &[Extent]) -> Extent {
    match dims.split_first() {
        None => Extent::lit(1),
        Some((first, rest)) => rest.iter().fold(*first, |a, e| a.times(*e)),
    }
}

/// A shape's FLAT FRAME `[rows, cols]`: the rows the product of every axis but the last, the
/// columns the last; a scalar is `[1, 1]`, a vector one row.
pub fn flat_frame(dims: &[Extent]) -> [Extent; 2] {
    let one = Extent::lit(1);
    match dims {
        [] => [one, one],
        [c] => [one, *c],
        [lead @ .., c] => [product(lead), *c],
    }
}

impl PartialEq for Extent {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n
    }
}

impl Eq for Extent {}

impl PartialOrd for Extent {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Extent {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.n.cmp(&other.n)
    }
}

impl std::hash::Hash for Extent {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.n.hash(state);
    }
}

impl crate::tape::Tokens for Extent {
    /// ⭐ ON THE TAPE AN EXTENT IS ITS NUMBER. The number is what the device compile reads; the dim it
    /// is the value of is the tape's `dims` module's type for it, spelled from the dim's structure.
    /// A tape constant naming the dim's id would name the build table's, numbered in the order the
    /// emit's threads declare dims, and would make the tape's text the order of a race, and two
    /// descriptors equal by number two statics.
    fn tokens(&self, _: &mut crate::tape::TapeWriter, out: &mut String) {
        crate::tape::put!(out, "Extent::lit({})", self.n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, RandomState};

    /// The same number of two dims is one extent to every comparison the tape's deduplication
    /// makes.
    #[test]
    fn an_extent_compares_and_hashes_by_its_number() {
        let (a, b) = (Extent::named(2048, 3), Extent::lit(2048));
        assert_eq!(a, b);
        assert_eq!(a.cmp(&b), std::cmp::Ordering::Equal);
        let s = RandomState::new();
        assert_eq!(s.hash_one(a), s.hash_one(b));
        assert_ne!(a, Extent::named(2049, 3));
    }

    /// A derived extent is its derivation over the extents it is derived from, held once; a
    /// derivation of literals is the literal; renaming a derived extent renames its operands.
    #[test]
    fn a_derived_extent_is_its_derivation() {
        let (rows, heads) = (Extent::named(4, 1), Extent::named(32, 2));
        let hm = rows.times(heads);
        assert_eq!(hm.get(), 128);
        let DimOf::Derived(id) = hm.dim() else {
            panic!("a product of named dims is derived");
        };
        assert_eq!(rows.times(heads).dim(), DimOf::Derived(id));
        let d = Derivation::of(id);
        assert_eq!(d.op, DeriveOp::Mul);
        assert_eq!(d.operands().0.dim(), DimOf::Named(1));
        assert_eq!(hm.per(heads).get(), 4);
        assert_eq!(Extent::lit(8).times(Extent::lit(4)).dim(), DimOf::Lit);
        let pages = Extent::named(130, 4).ceil_div(Extent::lit(64));
        assert_eq!(pages.get(), 3);
        let DimOf::Derived(p) = pages.dim() else {
            panic!("a ceiling quotient of a named dim is derived");
        };
        assert_eq!(Derivation::of(p).op, DeriveOp::CeilDiv);
        let least = pages.min(Extent::named(2, 5));
        assert_eq!(least.get(), 2);
        let DimOf::Derived(l) = least.dim() else {
            panic!("a minimum of named dims is derived");
        };
        assert_eq!(Derivation::of(l).op, DeriveOp::Min);
        assert_eq!(Extent::lit(130).ceil_div(Extent::lit(64)).dim(), DimOf::Lit);
        let renamed = hm.renamed(&mut |e| match e.dim() {
            DimOf::Named(n) => Extent::named(e.get(), n + 10),
            _ => e,
        });
        let DimOf::Derived(r) = renamed.dim() else {
            panic!("a renamed derivation is derived");
        };
        let (a, b) = Derivation::of(r).operands();
        assert_eq!((a.dim(), b.dim()), (DimOf::Named(11), DimOf::Named(12)));
    }
}
