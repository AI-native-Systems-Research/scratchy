// SPDX-License-Identifier: Apache-2.0
//! `tokenizer!`: a compiler for tokenizer grammars. One `tokenizer.json`, read when the
//! invoking crate is compiled, is written out as the Rust that is its tokenizer. See
//! `scratchy-tokenizer`.
//!
//! The model is compiled as a program is:
//!
//! - The front end ([`grammar`], [`passes`], [`lower`]) reads the file's model as a grammar,
//!   a vocabulary and a merge list, and writes what the grammar means as a program in the
//!   intermediate representation ([`ir`]): the plainest program that gives its tokens.
//! - The transformations ([`opt`]) rewrite that program into ones that give the same tokens
//!   and cost less: each is an analysis that proves a fact and a rewrite the fact allows,
//!   taken where the cost model ([`cost`]) says the program is cheaper for it, on the
//!   machine ([`machine`]) and the text ([`text`]) it is compiled for.
//! - The back end ([`print`]) writes the program out as Rust.
//!
//! The stages around the model are each written as the type that is that stage
//! ([`stages`]); a split pattern is compiled to its own code ([`scanner`], [`dfa`]).

mod cost;
mod dfa;
mod emit;
mod grammar;
mod ir;
mod lower;
mod machine;
mod maps;
mod mix;
mod opt;
mod passes;
mod print;
mod profile;
mod scanner;
mod source;
mod stages;
mod text;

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
///
/// ```ignore
/// tokenizer!(static TUNED = file("tokenizer.json"), profile("sample.txt"));
/// ```
///
/// `profile` names a sample of the text the tokenizer will be given, relative to the crate's
/// manifest. The compiler reads how long its words are, how many tokens they have and how
/// often they come again, and chooses by that; with none it takes what the grammar suggests.
/// The tokens are the same either way.
#[proc_macro]
pub fn tokenizer(input: TokenStream) -> TokenStream {
    expand(input).unwrap_or_else(|why| {
        format!("compile_error!({why:?});")
            .parse()
            .expect("a compile_error! is tokens")
    })
}

fn expand(input: TokenStream) -> Result<TokenStream, String> {
    let (declaration, source, profile) = source::parse(input)?;
    match build(&declaration, &source, profile.as_deref()) {
        Ok(tokens) => Ok(tokens),
        Err(Fail::File(why)) => Err(why),
        // A stage this crate does not have: the static is declared as that stage, and the
        // compiler says it cannot find it.
        Err(Fail::Stage(path)) => format!("{declaration}: {path} = ();")
            .parse()
            .map_err(|e| format!("{path} is not a path: {e}")),
    }
}

fn build(
    declaration: &str,
    source: &source::Source,
    profile: Option<&str>,
) -> Result<TokenStream, Fail> {
    let path = source.locate()?;
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    drop(text);

    // The profile: a sample of the text the tokenizer will be given, beside the manifest.
    let sample = match profile {
        None => None,
        Some(profile) => {
            let manifest = std::env::var_os("CARGO_MANIFEST_DIR").ok_or("no CARGO_MANIFEST_DIR")?;
            let at = std::path::PathBuf::from(manifest).join(profile);
            let sample = std::fs::read_to_string(&at)
                .map_err(|e| format!("could not read the profile {}: {e}", at.display()))?;
            Some((at.display().to_string(), sample))
        }
    };
    let sampled = sample.as_ref().map_or(String::new(), |(at, _)| {
        format!("const _: &[u8] = include_bytes!({at:?});")
    });
    let mut blobs = Blobs::default();
    let stages = stages::stages(&doc, sample.as_ref().map(|(_, text)| &**text), &mut blobs)?;
    let statics: String = blobs
        .0
        .iter()
        .enumerate()
        .map(|(i, table)| {
            let (len, table) = (table.len(), Blobs::name(i));
            format!(
                "static B{i}: {HOME}::tables::Lined<{len}> = {HOME}::tables::Lined(*{table});\n"
            )
        })
        .collect();
    // Every table, for `Tokenizer::load` to read.
    let all: String = (0..blobs.0.len()).map(|i| format!("&B{i}.0, ")).collect();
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
            {sampled}
            {statics}
            {items}
            pub type Tokenizer = {HOME}::Pipeline<Vocabulary, AddedTokens, {n}, {p}, {m}, {d}>;
            pub const fn new() -> Tokenizer {{
                {HOME}::Pipeline {{ {fields} }}
            }}
        }}
        {declaration}: {module}::Tokenizer = {module}::new();",
        items = blobs.1,
        n = stages.normalizer,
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
