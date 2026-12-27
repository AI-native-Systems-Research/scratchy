// SPDX-License-Identifier: Apache-2.0
//! `tokenizer!`: one `tokenizer.json`, read when the invoking crate is compiled, written out as
//! a `static` of the stages it names and the tables they read. See `scratchy-tokenizer`.

mod dfa;
mod merges;
mod scanner;
mod source;
mod tables;

use proc_macro::{Group, Literal, TokenStream, TokenTree};
use serde_json::Value;

use tables::{Blobs, Fail};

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
    expand(input).unwrap_or_else(|why| {
        format!("compile_error!({why:?});")
            .parse()
            .expect("a compile_error! is tokens")
    })
}

fn expand(input: TokenStream) -> Result<TokenStream, String> {
    let (declaration, source) = source::parse(input)?;
    match build(&declaration, &source) {
        Ok(tokens) => Ok(tokens),
        Err(Fail::File(why)) => Err(why),
        // A stage this crate does not have: the static is declared as that stage, and the
        // compiler says it cannot find it.
        Err(Fail::Stage(path)) => format!("{declaration}: {path} = ();")
            .parse()
            .map_err(|e| format!("{path} is not a path: {e}")),
    }
}

fn build(declaration: &str, source: &source::Source) -> Result<TokenStream, Fail> {
    let path = source.locate()?;
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    drop(text);

    let mut blobs = Blobs::default();
    let stages = tables::stages(&doc, &mut blobs)?;
    let statics: String = blobs
        .0
        .iter()
        .enumerate()
        .map(|(i, table)| {
            let (len, table) = (table.len(), Blobs::name(i));
            format!("static B{i}: [u8; {len}] = *{table};\n")
        })
        .collect();
    // Every table, for `Tokenizer::load` to read.
    let all: String = (0..blobs.0.len()).map(|i| format!("&B{i}, ")).collect();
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
