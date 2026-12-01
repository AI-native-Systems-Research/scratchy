// Copyright 2025 The Torch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License").
//
//! KTIR core — the IR/parse/data layer of the KTIR CPU stack (its one dependency is the tree's
//! float8 codec, `scratchy_tensors::fp8`, which `codec` re-exports)
//! (RFC 0682): IR types, the MLIR-text parser, affine expressions/maps/sets,
//! dtypes, the tile/memref value types, and the f16 codec. The execution layer
//! (`ktir-cpu`) and the optimizer (`ktir-optimizer`) build on these.
//!
//! Module names mirror the Python `ktir_cpu` package for diffability.

/// ⭐ AN ENUM AND ITS VARIANTS' NAMES, DECLARED ONCE. `variant_name` is each variant's name as Rust
/// spells it, a `&'static str` the compiler wrote from the declaration itself: what a code
/// generator that emits the variant as a path (`Enum::Variant`) names it by, instead of rendering
/// a `Debug` string of it. Unit and tuple variants; a tuple variant's name is the name alone.
#[macro_export]
macro_rules! with_variant_names {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident $( ( $($field:ty),* $(,)? ) )?
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $( $(#[$vmeta])* $variant $( ( $($field),* ) )? ),*
        }

        impl $name {
            /// The variant's name, as its declaration spells it.
            pub const fn variant_name(&self) -> &'static str {
                match self {
                    $( Self::$variant { .. } => stringify!($variant), )*
                }
            }
        }
    };
}

pub mod affine;
pub mod arena;
pub mod attrkey;
pub mod codec;
pub mod consttest;
pub mod ddl_binds;
pub mod dtypes;
pub mod fxhash;
pub mod ir;
pub mod irtype;
pub mod memref;
pub mod opkind;
pub mod tile;
