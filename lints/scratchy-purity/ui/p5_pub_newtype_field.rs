// Flagged: a single tuple field wider than private, and a single named scalar field.
pub struct A(pub u32);
pub struct B(pub(crate) usize);
pub struct C {
    pub n: u64,
}

// Flagged too: code no build compiles, and a struct a local macro generates.
#[cfg(any())]
mod disabled {
    pub struct Hidden(pub u32);
}

macro_rules! exposed {
    ($name:ident) => {
        pub struct $name(pub u16);
    };
}
exposed!(Rows);

// A macro body that spells its struct out is flagged once, at the body.
macro_rules! literal {
    () => {
        pub struct Spelled(pub u8);
    };
}
literal!();

// Clean: a private field with get(), several fields, a unit struct, a non-scalar named field,
// a field private by pub(self), and a struct a derive or an outside macro generates.
pub struct D(u32);

impl D {
    pub const fn new(n: u32) -> Self {
        Self(n)
    }
    pub const fn get(self) -> u32 {
        self.0
    }
}

pub struct Pair(pub u32, pub u32);
pub struct Unit;
pub struct E {
    pub inner: Vec<u8>,
}
pub struct Mine(pub(self) u32);

fn main() {
    let (a, b, c) = (A(1), B(2), C { n: 3 });
    let (r, s) = (Rows(4), Spelled(5));
    let (p, e, m) = (Pair(6, 7), E { inner: vec![8] }, Mine(9));
    let _ = (a.0, b.0, c.n, r.0, s.0, D::new(1).get(), p.0, p.1, Unit, e.inner, m.0);
}
