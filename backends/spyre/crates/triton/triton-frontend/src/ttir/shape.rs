//! ⭐ AN EXTENT IS A NUMBER AND THE ARITHMETIC OVER THE KERNEL'S CONSTEXPRS IT WAS COMPUTED BY.
//!
//! A kernel's shapes are Python arithmetic over its `tl.constexpr` parameters (`NUM_HEADS *
//! HEAD_SIZE`, `G * P`). The caller binds each parameter to a number; this module keeps, beside
//! every number a shape is built from, which parameters it is a product or exact quotient of
//! ([`Ext`]), and a tensor type's shape keeps one per axis ([`Shape`]). A caller that knows what
//! each parameter is the value of reads every shape of the compiled program as that arithmetic
//! over its own dims, and never matches a number.
//!
//! ⛔ EQUALITY, ORDER AND HASHING ARE BY THE NUMBERS ALONE. Two values of the same shape are the
//! same type whatever arithmetic produced each: every type check, every memo key and the printed
//! program are those of the numbers.
//!
//! The symbolic side is over the kernel's parameters, not the caller's dims, so a module compiled
//! once and shared by every caller of the same numbers is right for each of them.

use std::sync::Arc;

/// A kernel parameter's position in the `@triton.jit` signature, counting every parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParamIx(u32);

impl ParamIx {
    /// The parameter at position `v`.
    pub const fn new(v: u32) -> Self {
        Self(v)
    }

    /// Its position.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// What an extent's number was computed by.
#[derive(Clone, Debug)]
pub enum Derive {
    /// The kernel's `tl.constexpr` parameter at this position, bound by the caller.
    Param(ParamIx),
    /// The product of two extents.
    Mul(Ext, Ext),
    /// The exact quotient of two extents: Python's `//` where the divisor divides.
    Div(Ext, Ext),
}

/// A number and what it was computed by: `None` for a literal of the kernel (or arithmetic this
/// module does not carry: a sum, a difference, a remainder, an inexact floor division).
#[derive(Clone, Debug)]
pub struct Ext {
    n: i64,
    of: Option<Arc<Derive>>,
}

impl Ext {
    /// The literal `n`.
    pub const fn lit(n: i64) -> Ext {
        Ext { n, of: None }
    }

    /// `n`, the value of the kernel's parameter at `ix`.
    pub fn param(n: i64, ix: ParamIx) -> Ext {
        Ext {
            n,
            of: Some(Arc::new(Derive::Param(ix))),
        }
    }

    /// The number.
    pub const fn get(&self) -> i64 {
        self.n
    }

    /// What the number was computed by, `None` for a literal.
    pub fn derive(&self) -> Option<&Derive> {
        self.of.as_deref()
    }

    /// `self · by`. A product of literals is the literal; a factor of literal one is the other
    /// factor.
    pub fn times(&self, by: &Ext) -> Ext {
        let n = self.n * by.n;
        match (&self.of, &by.of) {
            (None, None) => Ext::lit(n),
            (_, None) if by.n == 1 => self.clone(),
            (None, _) if self.n == 1 => by.clone(),
            _ => Ext {
                n,
                of: Some(Arc::new(Derive::Mul(self.clone(), by.clone()))),
            },
        }
    }

    /// `self // by`: the exact quotient where `by` divides `self`, a literal otherwise (a floor
    /// division with a remainder is arithmetic the extent does not carry). A division by literal
    /// one is `self`.
    pub fn floor_div(&self, by: &Ext) -> Ext {
        let n = self.n.div_euclid(by.n);
        if self.n.rem_euclid(by.n) != 0 {
            return Ext::lit(n);
        }
        match (&self.of, &by.of) {
            (None, None) => Ext::lit(n),
            (_, None) if by.n == 1 => self.clone(),
            _ => Ext {
                n,
                of: Some(Arc::new(Derive::Div(self.clone(), by.clone()))),
            },
        }
    }
}

impl PartialEq for Ext {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n
    }
}

impl Eq for Ext {}

/// A tensor type's shape: its numbers, and each axis's [`Ext`]. Reads as the `[i64]` of its
/// numbers; compares, orders and hashes by them alone.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    dims: Vec<i64>,
    of: Vec<Option<Arc<Derive>>>,
}

impl Shape {
    /// The shape over `exts`, one per axis.
    pub fn of(exts: impl IntoIterator<Item = Ext>) -> Shape {
        let (dims, of) = exts.into_iter().map(|e| (e.n, e.of)).unzip();
        Shape { dims, of }
    }

    /// Axis `i`'s extent.
    pub fn ext(&self, i: usize) -> Ext {
        Ext {
            n: self.dims[i],
            of: self.of[i].clone(),
        }
    }

    /// Every axis's extent, in order.
    pub fn exts(&self) -> impl Iterator<Item = Ext> + '_ {
        (0..self.dims.len()).map(|i| self.ext(i))
    }

    /// Whether some axis was computed from the kernel's parameters.
    pub fn is_derived(&self) -> bool {
        self.of.iter().any(Option::is_some)
    }

    /// The shape with axis `i` dropped (a reduction's result).
    pub fn without(&self, i: usize) -> Shape {
        Shape::of(
            self.exts()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, e)| e),
        )
    }

    /// The shape with a literal-one axis inserted at `i` (`expand_dims`).
    pub fn with_unit_at(&self, i: usize) -> Shape {
        let mut exts: Vec<Ext> = self.exts().collect();
        exts.insert(i, Ext::lit(1));
        Shape::of(exts)
    }

    /// The shape's axes in the order `perm` names (`trans`).
    pub fn permuted(&self, perm: &[usize]) -> Shape {
        Shape::of(perm.iter().map(|&p| self.ext(p)))
    }
}

impl From<Vec<i64>> for Shape {
    fn from(dims: Vec<i64>) -> Shape {
        let of = vec![None; dims.len()];
        Shape { dims, of }
    }
}

impl From<&[i64]> for Shape {
    fn from(dims: &[i64]) -> Shape {
        Shape::from(dims.to_vec())
    }
}

impl std::ops::Deref for Shape {
    type Target = [i64];
    fn deref(&self) -> &[i64] {
        &self.dims
    }
}

impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        self.dims == other.dims
    }
}

impl Eq for Shape {}

impl PartialEq<Vec<i64>> for Shape {
    fn eq(&self, other: &Vec<i64>) -> bool {
        &self.dims == other
    }
}

impl PartialEq<[i64]> for Shape {
    fn eq(&self, other: &[i64]) -> bool {
        self.dims == other
    }
}

impl PartialOrd for Shape {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Shape {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dims.cmp(&other.dims)
    }
}

impl std::hash::Hash for Shape {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.dims.hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shape built from parameters is its numbers to every comparison, and keeps each axis's
    /// arithmetic.
    #[test]
    fn a_shape_compares_by_its_numbers_and_keeps_its_arithmetic() {
        let (h, d) = (Ext::param(8, ParamIx(0)), Ext::param(128, ParamIx(1)));
        let s = Shape::of([Ext::lit(1), h.times(&d)]);
        assert_eq!(s, Shape::from(vec![1, 1024]));
        assert_eq!(&*s, &[1, 1024]);
        assert!(s.is_derived());
        assert!(matches!(s.ext(1).derive(), Some(Derive::Mul(..))));
        let g = h.floor_div(&Ext::param(2, ParamIx(2)));
        assert_eq!(g.get(), 4);
        assert!(matches!(g.derive(), Some(Derive::Div(..))));
        assert!(
            Ext::param(7, ParamIx(3))
                .floor_div(&Ext::lit(2))
                .derive()
                .is_none()
        );
        assert!(
            h.times(&Ext::lit(1))
                .derive()
                .is_some_and(|d| matches!(d, Derive::Param(_)))
        );
    }
}
