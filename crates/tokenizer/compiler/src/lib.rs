// SPDX-License-Identifier: Apache-2.0
//! One `tokenizer.json`, written out as the types that are its tokenizer. See `scratchy-tokenizer`.
//!
//! It only transcribes. Each stage the file names is written as the type that is that
//! stage ([`stages`]), a split pattern as its own code ([`scanner`], [`dfa`]), and the model as
//! a type of constants ([`tables`]): the grammar the file is ([`grammar`]), with what its merge
//! list means worked out ([`passes`]). The algorithms are generic Rust in
//! `scratchy-tokenizer-core`, and rustc compiles them for those types.
//!
//! `tokenizer!` is this, run by the compiler for one file. A build script runs it for the many
//! files it finds: one that names a stage there is none of is then an answer and not an end to the
//! build, and tokenizers that have a table alike have it once ([`Tables`]).

mod dfa;
mod emit;
mod grammar;
mod passes;
mod scanner;
mod scripts;
mod stages;
mod steps;
mod tables;

pub use emit::Tables;
pub use scratchy_tokenizer_core::digest::Digest;
pub use scratchy_tokenizer_core::meaning::{Meaning, NotATokenizer};
pub use stages::Fail;

use emit::Blobs;

/// The stages' home, as the generated code names it.
const HOME: &str = "::scratchy_tokenizer";

/// One tokenizer, compiled.
pub struct Compiled {
    /// The items of a module: a `Tokenizer`, and `const fn new() -> Tokenizer`. They name the
    /// [`Self::tables`] as statics, which have to be in scope.
    pub items: String,
    pub tables: Tables,
}

/// The tokenizer that `meaning` is.
pub fn compile(meaning: &Meaning) -> Result<Compiled, Fail> {
    let mut blobs = Blobs::default();
    let stages = stages::stages(meaning.file(), &mut blobs)?;
    let Blobs { tables, items } = blobs;
    // Every table, for `Tokenizer::load` to read.
    let all: String = tables
        .names()
        .map(|name| format!("{name}.bytes(), "))
        .collect();
    let items = format!(
        "static TABLES: [&[u8]; {count}] = [{all}];
        {items}
        pub(crate) type Tokenizer = {HOME}::Pipeline<Vocabulary, AddedTokens, {n}, {l}, {p}, {m}, {d}>;
        pub(crate) const fn new() -> Tokenizer {{
            {HOME}::Pipeline {{ {fields} }}
        }}
        ",
        count = tables.names().count(),
        n = stages.normalizer,
        l = stages.normalized,
        p = stages.pre_tokenizer,
        m = stages.model,
        d = stages.decoder,
        fields = stages.fields,
    );
    Ok(Compiled { items, tables })
}
