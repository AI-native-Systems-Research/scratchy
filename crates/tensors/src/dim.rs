// SPDX-License-Identifier: Apache-2.0
//! The symbolic dimension: a config bound, a literal, or a product, quotient or sum of those. The
//! vocabulary every shape in the compiler is spelled in — the front end's classifier, weights
//! manifest and typed-Rust emit pass, and the subtile IR, whose every extent keeps the dim it was
//! evaluated from.

/// A dimension expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    /// Concrete integer literal.
    Lit(u64),
    /// Named bound — resolves to a config.json integer per-model.
    Bound(String),
    /// Product of subterms. Canonically flattened: no nested Mul.
    Mul(Vec<Dim>),
    /// Quotient: `numerator / denominator`. Surfaced today only by
    /// DSL-authored reshape arithmetic (`num_tokens /
    /// vision_merge_factor`), as the typed `Div<A, B>`. `eval_closed_dim` evaluates by
    /// integer division (caller's responsibility to ensure the
    /// dividend is exactly divisible at runtime — the merger
    /// reshape's `total_l / spatial_merge_size**2` is always
    /// exact).
    Div(Box<Dim>, Box<Dim>),
    /// Floor quotient: `numerator // denominator`, a remainder dropped — an arch.json `//`
    /// (qwen2.5-vl pads its vision MLP to `(vision_intermediate_size + 7) // 8 * 8`). A [`Dim::Div`]
    /// is exact; this one is the only quotient that may have a remainder.
    FloorDiv(Box<Dim>, Box<Dim>),
    /// Sum of terms: a packed projection's width, its parts side by side (`gdn_conv_dim`, a
    /// Mamba-2 `in_proj`'s). Canonically flattened like `Mul`: no nested `Add`.
    Add(Vec<Dim>),
    /// Ceiling quotient `⌈numerator / denominator⌉`, a partial block counted whole: the pages a
    /// context of positions reaches (`cdiv`). A [`Dim::FloorDiv`] of `n + d - 1` by a literal `d`
    /// is the same number; this one also spells a symbolic divisor.
    CeilDiv(Box<Dim>, Box<Dim>),
    /// The lesser of two dims (`min`): a walk's pages, the swept or the context's, whichever ends
    /// first.
    Min(Box<Dim>, Box<Dim>),
}
