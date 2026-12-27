// SPDX-License-Identifier: Apache-2.0
//! Which `tokenizer.json` an invocation names, and where it is.

use std::path::PathBuf;

use proc_macro::{Delimiter, TokenStream, TokenTree};

pub enum Source {
    /// A repository of the Hugging Face cache, and the digest its `tokenizer.json` is stored by.
    Hub { repo: String, digest: String },
    /// A path, relative to the invoking crate's manifest.
    File(String),
}

/// `<visibility> static NAME = hub("repo", "digest")` or `… = file("path")`, and then, if
/// there is one, `, profile("path")`: the declaration up to its name, the source, and the
/// path of the profile.
pub fn parse(input: TokenStream) -> Result<(String, Source, Option<String>), String> {
    const FORM: &str = "expected `[pub] static NAME = hub(\"org/repo\", \"digest\")` \
                        or `[pub] static NAME = file(\"path\")`, \
                        and then `, profile(\"path\")` or nothing";
    let mut declaration = String::new();
    let mut trees = input.into_iter();
    for tree in trees.by_ref() {
        if matches!(&tree, TokenTree::Punct(punct) if punct.as_char() == '=') {
            break;
        }
        declaration += &tree.to_string();
        declaration.push(' ');
    }
    let (Some(TokenTree::Ident(kind)), Some(TokenTree::Group(arguments))) =
        (trees.next(), trees.next())
    else {
        return Err(FORM.into());
    };
    let profile = match (trees.next(), trees.next(), trees.next(), trees.next()) {
        (None, ..) => None,
        (
            Some(TokenTree::Punct(comma)),
            Some(TokenTree::Ident(name)),
            Some(TokenTree::Group(path)),
            None,
        ) if comma.as_char() == ',' && name.to_string() == "profile" => {
            Some(string(&path.stream().to_string()).ok_or(FORM)?)
        }
        _ => return Err(FORM.into()),
    };
    if arguments.delimiter() != Delimiter::Parenthesis || !declaration.contains("static") {
        return Err(FORM.into());
    }
    let strings: Vec<String> = arguments
        .stream()
        .into_iter()
        .filter(|tree| !matches!(tree, TokenTree::Punct(punct) if punct.as_char() == ','))
        .map(|tree| string(&tree.to_string()))
        .collect::<Option<_>>()
        .ok_or(FORM)?;
    let source = match (kind.to_string().as_str(), strings.as_slice()) {
        ("hub", [repo, digest]) => Source::Hub {
            repo: repo.clone(),
            digest: digest.clone(),
        },
        ("file", [path]) => Source::File(path.clone()),
        _ => return Err(FORM.into()),
    };
    Ok((declaration, source, profile))
}

/// The text of a plain string literal.
fn string(literal: &str) -> Option<String> {
    let text = literal.strip_prefix('"')?.strip_suffix('"')?;
    (!text.contains('\\')).then(|| text.to_string())
}

impl Source {
    pub fn locate(&self) -> Result<PathBuf, String> {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        match self {
            Source::File(path) => {
                let manifest = var("CARGO_MANIFEST_DIR").ok_or("no CARGO_MANIFEST_DIR")?;
                Ok(manifest.join(path))
            }
            Source::Hub { repo, digest } => {
                // Where `huggingface_hub` keeps its cache.
                let cache = var("HF_HUB_CACHE")
                    .or_else(|| var("HF_HOME").map(|home| home.join("hub")))
                    .or_else(|| var("HOME").map(|home| home.join(".cache/huggingface/hub")))
                    .ok_or("no HF_HUB_CACHE, HF_HOME or HOME to find the Hugging Face cache by")?;
                let snapshots = cache
                    .join(format!("models--{}", repo.replace('/', "--")))
                    .join("snapshots");
                // A snapshot's file is a link to the blob named by its digest.
                let mut found = Vec::new();
                for snapshot in std::fs::read_dir(&snapshots)
                    .into_iter()
                    .flatten()
                    .flatten()
                {
                    let file = snapshot.path().join("tokenizer.json");
                    let Ok(blob) = std::fs::read_link(&file) else {
                        continue;
                    };
                    let name = blob
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default();
                    if name == digest {
                        return Ok(file);
                    }
                    found.push(name.to_string());
                }
                Err(format!(
                    "the Hugging Face cache has no tokenizer.json of {repo} with digest {digest} \
                     (under {}: {})",
                    snapshots.display(),
                    if found.is_empty() {
                        "none at all".to_string()
                    } else {
                        format!("only {}", found.join(", "))
                    }
                ))
            }
        }
    }
}
