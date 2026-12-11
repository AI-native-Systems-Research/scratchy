// SPDX-License-Identifier: Apache-2.0
//! THE `tl` OPS AS RUST SIGNATURES: a Triton kernel's laws as types, so rustc is the checker.
//!
//! A constexpr extent is a TYPE (a kernel's `BLOCK_M` is its type parameter `BlockM`). A tile is
//! [`Tile<S, D>`]: shape `S`, element type `D`. A descriptor is [`Desc<D, Full, Block>`]. Every op
//! is a generic function whose signature IS its law: `store` takes exactly the descriptor's block
//! shape and element type, `make_tensor_descriptor` takes row-major strides whose leading stride
//! is the full shape's column extent, and elementwise ops take equal shapes. A kernel that breaks
//! one is a type error at its emitted line, which names the kernel's `.py` line.
//!
//! The values are phantoms: these functions are type-checked, never run.

use core::marker::PhantomData;
use core::ops::{Add, Mul, Neg, Sub};

/// An element type.
pub trait DType {}
/// `tl.float16`.
pub enum F16 {}
/// `tl.float32`.
pub enum F32 {}
impl DType for F16 {}
impl DType for F32 {}

/// The literal extent 1 (a unit stride).
pub enum U1 {}

/// A rank-2 shape `[R, C]`.
pub struct Shape2<R, C>(PhantomData<(R, C)>);
/// Rank-2 strides `[S0, S1]`.
pub struct Strides2<S0, S1>(PhantomData<(S0, S1)>);
/// A pointer argument to elements of `D`.
pub struct Ptr<D>(PhantomData<D>);
/// A tensor descriptor over a `Full`-shaped tensor of `D`, moving `Block`-shaped tiles.
pub struct Desc<D, Full, Block>(PhantomData<(D, Full, Block)>);
/// A tile of shape `S` and element type `D`.
pub struct Tile<S, D>(PhantomData<(S, D)>);
/// A scalar index (a loop variable, an offset).
pub struct Idx;
/// A float literal.
pub struct Float(f64);

impl Float {
    /// The literal `v`.
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    /// Its value.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

macro_rules! phantom_copy {
    ($($t:ident<$($p:ident),*>),*) => {$(
        impl<$($p),*> Clone for $t<$($p),*> { fn clone(&self) -> Self { *self } }
        impl<$($p),*> Copy for $t<$($p),*> {}
        impl<$($p),*> $t<$($p),*> {
            /// The phantom value.
            pub const fn new() -> Self { $t(PhantomData) }
        }
        impl<$($p),*> Default for $t<$($p),*> { fn default() -> Self { Self::new() } }
    )*};
}
phantom_copy!(Shape2<R, C>, Strides2<S0, S1>, Ptr<D>, Desc<D, F, B>, Tile<S, D>);
impl Clone for Idx {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Idx {}
impl Clone for Float {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Float {}

impl Idx {
    /// A constexpr extent used as an index value.
    pub const fn of<C>() -> Idx {
        Idx
    }
    /// An integer literal.
    pub const fn lit(_: i64) -> Idx {
        Idx
    }
}
impl Mul for Idx {
    type Output = Idx;
    fn mul(self, _: Idx) -> Idx {
        Idx
    }
}
impl Add for Idx {
    type Output = Idx;
    fn add(self, _: Idx) -> Idx {
        Idx
    }
}

/// `tl.make_tensor_descriptor(ptr, shape=[R, C], strides=[C, 1], block_shape=[BR, BC])`. The law:
/// the tensor is row-major and contiguous, so its leading stride IS its column extent `C` and its
/// trailing stride is 1 — both stated by the parameter types.
pub fn make_tensor_descriptor<D, R, C, BR, BC>(
    _: Ptr<D>,
    _: Shape2<R, C>,
    _: Strides2<C, U1>,
    _: Shape2<BR, BC>,
) -> Desc<D, Shape2<R, C>, Shape2<BR, BC>> {
    Desc::new()
}

impl<D, F, B> Desc<D, F, B> {
    /// `desc.load([r, c])`: one block, of the descriptor's element type.
    pub fn load(self, _: [Idx; 2]) -> Tile<B, D> {
        Tile::new()
    }
    /// `desc.store([r, c], tile)`: the tile must be exactly the descriptor's block, of its element
    /// type.
    pub fn store(self, _: [Idx; 2], _: Tile<B, D>) {}
}

impl<S, D> Tile<S, D> {
    /// `x.to(dtype)`.
    pub fn to<E: DType>(self) -> Tile<S, E> {
        Tile::new()
    }
}

/// Elementwise ops of two tiles: equal shapes, equal element types.
macro_rules! tile_binop {
    ($($tr:ident $f:ident),*) => {$(
        impl<S, D> $tr for Tile<S, D> {
            type Output = Tile<S, D>;
            fn $f(self, _: Tile<S, D>) -> Tile<S, D> { Tile::new() }
        }
        impl<S, D> $tr<Tile<S, D>> for Float {
            type Output = Tile<S, D>;
            fn $f(self, _: Tile<S, D>) -> Tile<S, D> { Tile::new() }
        }
        impl<S, D> $tr<Float> for Tile<S, D> {
            type Output = Tile<S, D>;
            fn $f(self, _: Float) -> Tile<S, D> { Tile::new() }
        }
    )*};
}
tile_binop!(Add add, Sub sub, Mul mul);

impl<S, D> Neg for Tile<S, D> {
    type Output = Tile<S, D>;
    fn neg(self) -> Tile<S, D> {
        Tile::new()
    }
}

/// `tl.exp(x)`.
pub fn exp<S, D: DType>(_: Tile<S, D>) -> Tile<S, D> {
    Tile::new()
}

/// `tl.fdiv(a, b)`: equal shapes, equal element types.
pub fn fdiv<S, D: DType>(_: Tile<S, D>, _: Tile<S, D>) -> Tile<S, D> {
    Tile::new()
}

/// `tl.range(start, stop, step)`: the loop variable is an index. Type-checked, never iterated.
pub fn range(_: Idx, _: Idx, _: Idx) -> core::iter::Empty<Idx> {
    core::iter::empty()
}

/// A comparison of indices (a constexpr `if`).
pub fn gt(_: Idx, _: Idx) -> bool {
    false
}
