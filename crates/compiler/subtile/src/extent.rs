// SPDX-License-Identifier: Apache-2.0
//! An extent is a number and the dim it is the value of. A build names one model, so every model
//! fact is a constant of the build, and the subtile IR keeps each extent's symbolic [`Dim`] (a config
//! bound, a literal, or arithmetic over those) beside the number it evaluates to.
//!
//! The graph holds its dims once, in a [`Dims`] table: equal dims intern to one [`DimId`]. A literal
//! names itself — its id is its number — so a literal extent needs no table, and
//! [`Extent::lit`] is how a site says its extent is one.

use crate::lower::ColsDim;
use scratchy_tensors::dim::Dim;
use std::collections::HashMap;

/// A dim of the graph's [`Dims`] table, or a literal, which names itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DimId(Named);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Named {
    Lit(u32),
    Row(u32),
}

impl DimId {
    /// The literal `n`.
    pub const fn lit(n: u32) -> Self {
        Self(Named::Lit(n))
    }

    /// The row of its graph's [`Dims`] it names, or `None` for a literal.
    pub const fn row(self) -> Option<u32> {
        match self.0 {
            Named::Lit(_) => None,
            Named::Row(row) => Some(row),
        }
    }
}

/// A number and the dim it is the value of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    n: u32,
    dim: DimId,
}

impl Extent {
    /// The literal `n`: an extent that is a constant of the compiler or the target, not a model's.
    pub const fn lit(n: u32) -> Self {
        Self {
            n,
            dim: DimId::lit(n),
        }
    }

    /// The number.
    pub const fn len(self) -> u32 {
        self.n
    }

    /// Whether the number is zero.
    pub const fn is_empty(self) -> bool {
        self.n == 0
    }

    /// The dim the number is the value of.
    pub const fn dim(self) -> DimId {
        self.dim
    }
}

/// A model fact whose extent a graph states, by what it is: a consumer that holds only the fact's
/// typed number (an op's rope head dim) names the extent by it ([`Dims::fact`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimFact {
    /// A rope's head dim.
    HeadDim,
}

/// The graph's dims, each held once, the number the graph evaluated each bound it names to, and
/// the extent of each model fact it states.
#[derive(Clone, Debug, Default)]
pub struct Dims {
    rows: Vec<Dim>,
    index: HashMap<Dim, u32>,
    bounds: std::collections::BTreeMap<String, u32>,
    facts: HashMap<(DimFact, u32), Extent>,
}

impl Dims {
    /// `dim`'s id: its row, added if no equal dim has one, or the literal it is.
    pub fn intern(&mut self, dim: Dim) -> DimId {
        if let Dim::Lit(n) = dim
            && let Ok(n) = u32::try_from(n)
        {
            return DimId::lit(n);
        }
        if let Some(&row) = self.index.get(&dim) {
            return DimId(Named::Row(row));
        }
        let row = self.rows.len() as u32;
        self.rows.push(dim.clone());
        self.index.insert(dim, row);
        DimId(Named::Row(row))
    }

    /// The extent `n` of `dim`, `dim` interned. A bound's extent is the graph's number for it.
    pub fn extent(&mut self, dim: Dim, n: u32) -> Extent {
        if let Dim::Bound(name) = &dim {
            self.bounds.entry(name.clone()).or_insert(n);
        }
        Extent {
            n,
            dim: self.intern(dim),
        }
    }

    /// The dim `id` names.
    pub fn dim(&self, id: DimId) -> Dim {
        match id.0 {
            Named::Lit(n) => Dim::Lit(u64::from(n)),
            Named::Row(row) => self.rows[row as usize].clone(),
        }
    }

    /// The number the graph evaluated each bound it has an extent of to, by name: under a
    /// workload rung, its `num_tokens` is the rung's.
    pub fn bounds(&self) -> &std::collections::BTreeMap<String, u32> {
        &self.bounds
    }

    /// States `e` as the extent of `fact` at its number.
    pub fn state(&mut self, fact: DimFact, e: Extent) {
        self.facts.entry((fact, e.n)).or_insert(e);
    }

    /// The extent the graph states for `fact` at the number `n`, if it states one.
    pub fn fact(&self, fact: DimFact, n: u32) -> Option<Extent> {
        self.facts.get(&(fact, n)).copied()
    }

    /// The dim at `row` ([`DimId::row`]).
    pub fn of_row(&self, row: u32) -> Dim {
        self.rows[row as usize].clone()
    }

    /// `e` split `by` ways: the quotient's dim `Div(e, by)`, its number `e / by`.
    pub fn quotient(&mut self, e: Extent, by: u32) -> Extent {
        let dim = Dim::Div(Box::new(self.dim(e.dim)), Box::new(Dim::Lit(u64::from(by))));
        self.extent(dim, e.n / by)
    }

    /// `e` scaled by `mult / div`: the dim `Div(Mul(e, mult), div)`, a factor of one left out.
    pub fn scaled(&mut self, e: Extent, mult: u32, div: u32) -> Extent {
        let mut dim = self.dim(e.dim);
        if mult != 1 {
            dim = Dim::Mul(vec![dim, Dim::Lit(u64::from(mult))]);
        }
        if div != 1 {
            dim = Dim::Div(Box::new(dim), Box::new(Dim::Lit(u64::from(div))));
        }
        let n = u64::from(e.n) * u64::from(mult) / u64::from(div);
        self.extent(dim, n as u32)
    }
}

/// The registry's width for an op whose width is not its own: `e`, its producer stating
/// [`ColsDim::Derived`].
pub fn unstated(e: Extent, stated: ColsDim, op: &str) -> Extent {
    assert_eq!(
        stated,
        ColsDim::Derived,
        "{op}'s width is its operand's or the compiler's, so its producer states no dim for it"
    );
    e
}

/// The registry's width for an op that carries its own: `n`, of the dim its producer `stated`.
pub fn stated(n: u32, stated: ColsDim, op: &str) -> Extent {
    match stated {
        ColsDim::Lit => Extent::lit(n),
        ColsDim::Of(dim) => {
            if let Named::Lit(lit) = dim.0 {
                assert_eq!(lit, n, "{op}'s width {n} stated as the literal {lit}");
            }
            Extent { n, dim }
        }
        ColsDim::Derived => {
            panic!("{op} carries its own width ({n}), so its producer states the dim of it")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_dims_intern_to_one_id() {
        let mut dims = Dims::default();
        let a = dims.intern(Dim::Bound("hidden_size".into()));
        let b = dims.intern(Dim::Bound("hidden_size".into()));
        let c = dims.intern(Dim::Bound("intermediate_size".into()));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(dims.intern(Dim::Lit(4)), DimId::lit(4));
        assert_eq!(dims.dim(a), Dim::Bound("hidden_size".into()));
        assert_eq!(dims.dim(DimId::lit(4)), Dim::Lit(4));
    }

    #[test]
    fn a_bound_extent_is_the_graphs_number_for_it() {
        let mut dims = Dims::default();
        let _ = dims.extent(Dim::Bound("num_tokens".into()), 4);
        let _ = dims.extent(Dim::Mul(vec![Dim::Lit(2), Dim::Bound("x".into())]), 8);
        assert_eq!(dims.bounds().get("num_tokens"), Some(&4));
        assert_eq!(dims.bounds().get("x"), None);
    }

    #[test]
    fn a_quotient_keeps_its_dividend() {
        let mut dims = Dims::default();
        let q = dims.extent(Dim::Bound("intermediate_size".into()), 8192);
        let shard = dims.quotient(q, 4);
        assert_eq!(shard.len(), 2048);
        assert_eq!(
            dims.dim(shard.dim()),
            Dim::Div(
                Box::new(Dim::Bound("intermediate_size".into())),
                Box::new(Dim::Lit(4))
            )
        );
    }
}
