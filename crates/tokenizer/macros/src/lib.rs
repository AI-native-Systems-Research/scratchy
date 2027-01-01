// SPDX-License-Identifier: Apache-2.0
//! `tokenizer!`: one `tokenizer.json`, read when the invoking crate is compiled, written out as
//! the types that are its tokenizer by `scratchy-tokenizer-compiler`. See `scratchy-tokenizer`.

mod source;

use proc_macro::{Group, Literal, TokenStream, TokenTree};
use scratchy_tokenizer_compiler::{Fail, Meaning, Tables, compile};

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
    let text =
        std::fs::read(&path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let meaning = Meaning::read(&text, &[]).map_err(|e| format!("{} is {e}", path.display()))?;
    drop(text);

    let compiled = compile(&meaning)?;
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
        }}
        {declaration}: {module}::Tokenizer = {module}::new();",
        statics = compiled
            .tables
            .statics(|name| format!("{PLACEHOLDER}{name}")),
        items = compiled.items,
        path = path.display().to_string(),
    );
    let tokens: TokenStream = code
        .parse()
        .map_err(|e| format!("the generated tokenizer is not Rust: {e}"))?;
    Ok(place(tokens, &compiled.tables))
}

/// What stands, before its name, for a table in the generated source until the literal takes its
/// place.
const PLACEHOLDER: &str = "__scratchy_tokenizer_table_";

/// The tokens with each table's name replaced by the table, as a byte string. A table is tens of
/// megabytes: it goes from the macro to the compiler as one literal, never as source text.
fn place(tokens: TokenStream, tables: &Tables) -> TokenStream {
    let table = |ident: &str| tables.get(ident.strip_prefix(PLACEHOLDER)?);
    tokens
        .into_iter()
        .map(|tree| match tree {
            TokenTree::Group(group) => {
                let mut placed = Group::new(group.delimiter(), place(group.stream(), tables));
                placed.set_span(group.span());
                TokenTree::Group(placed)
            }
            TokenTree::Ident(ident) => match table(&ident.to_string()) {
                Some(table) => TokenTree::Literal(Literal::byte_string(table)),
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
