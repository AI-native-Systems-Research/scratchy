// SPDX-License-Identifier: Apache-2.0
//! Abstract syntax tree for the forward DSL (`dsl/<arch>.py`).
//!
//! The AST mirrors the source body verbatim — no classification,
//! no shape inference, no substitution. It preserves the user's
//! identifiers and loop bounds as symbolic names so later passes
//! can resolve them per-model.

use syn::Ident;

/// Top-level: the body of the `@forward` carrier `def`.
#[derive(Clone, Debug)]
pub struct Ast {
    pub statements: Vec<Stmt>,
}

/// A statement in the DSL body.
#[derive(Clone, Debug)]
pub enum Stmt {
    /// `name = expr`
    Assign {
        target: Ident,
        value: Expr,
        /// The statement's line in its carrier file; `None` for one a compiler pass inserted.
        line: Option<u32>,
    },
    /// `(a, b, c) = expr` — tuple destructuring assignment.
    AssignTuple {
        targets: Vec<Ident>,
        value: Expr,
        /// As [`Stmt::Assign`]'s.
        line: Option<u32>,
    },
    /// `for ivar in range(<bound>):` — symbolic trip count.
    For {
        ivar: Ident,
        start: BoundExpr,
        end: BoundExpr,
        body: Vec<Stmt>,
    },
    /// `if <cond>:` … `else:` … — compile-time
    /// conditional. The condition must be one of a small closed set
    /// of predicates over a loop-induction variable (see
    /// [`BoolExpr`]). Evaluated at unroll time.
    If {
        cond: BoolExpr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
}

/// Boolean predicate shape for `if` conditions. Deliberately narrow
/// — just enough to express layer-indexed dispatch patterns without
/// extending the expression IR with booleans or binary arithmetic.
#[derive(Clone, Debug)]
pub enum BoolExpr {
    /// `ivar % divisor == remainder`.
    Modulo {
        ivar: Ident,
        divisor: BoundExpr,
        remainder: BoundExpr,
    },
    /// `ivar % divisor != remainder`.
    NotModulo {
        ivar: Ident,
        divisor: BoundExpr,
        remainder: BoundExpr,
    },
    /// `ivar < bound`.
    Less { ivar: Ident, bound: BoundExpr },
    /// `ivar in [lit, lit, ...]` / `ivar in <layer set>` — set
    /// membership. The `Modulo` / `Less` shapes can't express a
    /// non-strided subset: Qwen2.5-VL's hand-listed
    /// `fullatt_block_indexes = [7, 15, 23, 31]`, or Nemotron-H's
    /// irregular `hybrid_override_pattern` read as `mamba_layers`.
    In { ivar: Ident, members: InSet },
}

/// The right-hand side of an `in` predicate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InSet {
    /// A closed list of integer literals written in the DSL.
    Lit(Vec<u64>),
    /// A layer set the model's config derives
    /// (the macro crate's `config::ModelParams::layer_sets`), resolved per model.
    Named(Ident),
}

/// A loop bound expression. Always either an integer literal
/// written in the DSL or an identifier that names a symbolic
/// bound supplied per-model (e.g. `num_hidden_layers`).
#[derive(Clone, Debug)]
pub enum BoundExpr {
    Lit(u64),
    Ident(Ident),
}

/// A value-producing expression inside the DSL body.
#[derive(Clone, Debug)]
pub enum Expr {
    /// A bare identifier read, e.g. `hidden_states` or `input_ids`.
    Var(Ident),
    /// A dotted path, e.g. `self_attn.q_proj`. Stored as the
    /// sequence of segments from left to right.
    Path(Vec<Ident>),
    /// `target[index]` — indexing. `target` may be a `Var` or a
    /// `Path`. `index` is restricted to a single identifier (the
    /// enclosing loop variable) at the parse level; validation of
    /// that restriction happens in a later pass.
    Index { target: Box<Expr>, index: Ident },
    /// A named op call, e.g. `gemm(x, w)`.
    Call { op: Ident, args: Vec<Expr> },
    /// `lhs * rhs` (SwiGLU `gate * up`). Tensor × tensor.
    Mul { lhs: Box<Expr>, rhs: Box<Expr> },
    /// `lhs + rhs`. Admitted when the RHS (or LHS) is a scalar
    /// literal — e.g. Gemma's `w + 1.0` on rmsnorm weights. Tensor
    /// + tensor goes through the named `add(a, b)` op instead.
    Add { lhs: Box<Expr>, rhs: Box<Expr> },
    /// A numeric scalar literal (f64). Only valid as an operand to
    /// `Add` / `Mul`; not a standalone assignment.
    ScalarLit(f64),
    /// `sqrt(<bound_name>)` / `sqrt_bf16(<bound_name>)` — a compile-time
    /// scalar whose value is `(bounds[name] as f64).sqrt()`, rounded to
    /// bf16 when `bf16 == true`. Resolved at CFG-build time (where
    /// per-model bounds are known). Used e.g. by Gemma's embedding scale
    /// `embed(ids, w) * sqrt_bf16(hidden_size)`, which HF, vLLM and
    /// mlx-lm all hold as a bf16 tensor.
    SqrtBound { name: Ident, bf16: bool },
    /// `scalar(<name>)` / `recip_scalar(<name>)` — a compile-time
    /// scalar read from `ModelParams.scalars` (non-integer top-level
    /// fields of the model's `config.json`). Resolved at CFG-build
    /// time. `recip == true` folds to `1.0 / scalars[name]`, used
    /// for divisors like Granite's `logits_scaling`.
    ConfigScalar { name: Ident, recip: bool },
    /// `reshape(source, [d0, d1, ...])` — DSL-authored reshape with
    /// an explicit target shape. The target shape is preserved here
    /// for `classify` to thread into [`Program::reshape_targets`]
    /// keyed by the producing `LocalId`; the classified form drops
    /// the target list and becomes
    /// `Expr::Call { op: OpKind::Reshape, args: [source] }`.
    ///
    /// G.5.c surface admitted literals and bare bound names. G.5.f.a
    /// extended each [`DimSpec`] to a binary tree over `*` and `/`
    /// — the merger reshape's `[num_tokens / vision_merge_factor,
    /// vision_merge_hidden]` is its first consumer.
    Reshape {
        source: Box<Expr>,
        target_shape: Vec<DimSpec>,
    },
    /// `(a, b) = split(source, [wa, wb])`: `source`'s columns, the first `wa` then the next `wb`
    /// (`wa + wb` is its width). Admitted only as a tuple assignment's whole RHS; `classify`
    /// threads the widths into [`Program::split_widths`](crate::classified::Program) keyed by
    /// each bound local, and the classified form is
    /// `Expr::Call { op: OpKind::Split, args: [source] }`.
    Split {
        source: Box<Expr>,
        widths: [DimSpec; 2],
    },
}

/// One dim of a [`Expr::Reshape`] target shape. Each leaf is an
/// integer literal or a config-bound name; interior nodes are `*`
/// or `/` over child dims. Closed under arithmetic — at codegen time
/// the bound names + a handful of runtime axes (today: `num_tokens`)
/// numerically evaluate every dim against the per-model `bounds`.
#[derive(Clone, Debug)]
pub enum DimSpec {
    /// Concrete integer dim, e.g. `4`.
    Lit(u64),
    /// Symbolic bound name, e.g. `vision_embed_dim` / `num_tokens`.
    Bound(Ident),
    /// `lhs * rhs` over child dims. Used for `vision_embed_dim *
    /// vision_merge_factor` (closed product) and for any
    /// future bound-product the DSL surfaces.
    Mul(Box<DimSpec>, Box<DimSpec>),
    /// `lhs / rhs` over child dims. The merger reshape needs
    /// `num_tokens / vision_merge_factor`. Today's codegen folds
    /// the divisor to a literal at codegen time (it must close to
    /// a num_tokens-free integer once `bounds` is known); a divisor
    /// containing `num_tokens` is rejected by `decompose_reshape_dim`.
    Div(Box<DimSpec>, Box<DimSpec>),
    /// `lhs + rhs` over child dims: a head's parts side by side (a multi-head latent attention's
    /// query head, `qk_nope_head_dim + qk_rope_head_dim`).
    Add(Box<DimSpec>, Box<DimSpec>),
}
