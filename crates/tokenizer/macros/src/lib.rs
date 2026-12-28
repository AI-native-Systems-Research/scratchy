// SPDX-License-Identifier: Apache-2.0
//! `tokenizer!`: one `tokenizer.json`, read when the invoking crate is compiled, written out as
//! the types that are its tokenizer. See `scratchy-tokenizer`.
//!
//! The macro only transcribes. Each stage the file names is written as the type that is that
//! stage ([`stages`]), a split pattern as its own code ([`scanner`], [`dfa`]), and the model as
//! a type of constants ([`tables`]): the grammar the file is ([`grammar`]), with what its merge
//! list means worked out ([`passes`]). The algorithms are generic Rust in
//! `scratchy-tokenizer-core`, and rustc compiles them for those types.

mod dfa;
mod emit;
mod grammar;
mod passes;
mod scanner;
mod scripts;
mod source;
mod stages;
mod steps;
mod tables;

use proc_macro::{Group, Literal, TokenStream, TokenTree};
use serde_json::Value;

use emit::Blobs;
use stages::Fail;

/// The stages' home, as the generated code names it.
const HOME: &str = "::scratchy_tokenizer";

/// ```ignore
/// tokenizer!(pub static GEMMA = hub("google/gemma-4-26b-a4b-it", "<the blob's digest>"));
/// tokenizer!(static TINY = file("tests/data/tiny.json"));
/// ```
///
/// `hub` reads a `tokenizer.json` from the Hugging Face cache of the machine that compiles, and
/// only the one the cache stores under that digest. `file` reads a path, relative to the crate's
/// manifest.
#[proc_macro]
pub fn tokenizer(input: TokenStream) -> TokenStream {
    expand(input).unwrap_or_else(|fail| {
        let (Fail::File(why) | Fail::Stage(why)) = fail;
        format!("compile_error!({why:?});")
            .parse()
            .expect("a compile_error! is tokens")
    })
}

fn expand(input: TokenStream) -> Result<TokenStream, Fail> {
    let (declaration, source) = source::parse(input)?;
    build(&declaration, &source).or_else(|fail| match fail {
        // A stage this crate does not have: the static is declared as that stage, and the
        // compiler says it cannot find it.
        Fail::Stage(path) => format!("{declaration}: {path} = ();")
            .parse()
            .map_err(|e| format!("{path} is not a path: {e}").into()),
        file => Err(file),
    })
}

fn build(declaration: &str, source: &source::Source) -> Result<TokenStream, Fail> {
    let path = source.locate()?;
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    drop(text);

    let mut blobs = Blobs::default();
    let stages = stages::stages(&doc, &mut blobs)?;
    let statics: String = blobs
        .0
        .iter()
        .enumerate()
        .map(|(i, table)| {
            let (len, table) = (table.len(), Blobs::name(i));
            format!(
                "static B{i}: {HOME}::tables::Lined<{len}> = {HOME}::tables::Lined::of(*{table});\n"
            )
        })
        .collect();
    // Every table, for `Tokenizer::load` to read.
    let all: String = (0..blobs.0.len())
        .map(|i| format!("B{i}.bytes(), "))
        .collect();
    let statics = format!(
        "{statics}static TABLES: [&[u8]; {}] = [{all}];\n",
        blobs.0.len()
    );
    // The tokenizer's own items go in a module beside the static, named after it.
    let (visibility, name) = declaration
        .split_once("static")
        .ok_or("a declaration with no `static`")?;
    let module = format!("__{}_tokenizer", name.trim().to_lowercase());
    let code = format!(
        "#[doc(hidden)]
        {visibility} mod {module} {{
            // The compiler's word that this module is as old as the file it was read from.
            const _: &[u8] = include_bytes!({path:?});
            {statics}
            {items}
            pub(crate) type Tokenizer = {HOME}::Pipeline<Vocabulary, AddedTokens, {n}, {l}, {p}, {m}, {d}>;
            pub(crate) const fn new() -> Tokenizer {{
                {HOME}::Pipeline {{ {fields} }}
            }}
        }}
        {declaration}: {module}::Tokenizer = {module}::new();",
        items = blobs.1,
        n = stages.normalizer,
        l = stages.normalized,
        p = stages.pre_tokenizer,
        m = stages.model,
        d = stages.decoder,
        path = path.display().to_string(),
        fields = stages.fields,
    );
    let tokens: TokenStream = code
        .parse()
        .map_err(|e| format!("the generated tokenizer is not Rust: {e}"))?;
    Ok(place(tokens, &blobs))
}

/// The tokens with each table's name replaced by the table, as a byte string. A table is tens of
/// megabytes: it goes from the macro to the compiler as one literal, never as source text.
fn place(tokens: TokenStream, blobs: &Blobs) -> TokenStream {
    tokens
        .into_iter()
        .map(|tree| match tree {
            TokenTree::Group(group) => {
                let mut placed = Group::new(group.delimiter(), place(group.stream(), blobs));
                placed.set_span(group.span());
                TokenTree::Group(placed)
            }
            TokenTree::Ident(ident) => match Blobs::index(&ident.to_string()) {
                Some(index) => TokenTree::Literal(Literal::byte_string(&blobs.0[index])),
                None => TokenTree::Ident(ident),
            },
            other => other,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_is_not_there_is_named() {
        let nowhere = source::Source::File("nowhere.json".to_string());
        let Err(Fail::File(why)) = build("static NOWHERE", &nowhere) else {
            panic!("there is no such file");
        };
        assert!(why.starts_with("could not read"), "{why}");
        assert!(why.contains("nowhere.json"), "{why}");
    }
}
