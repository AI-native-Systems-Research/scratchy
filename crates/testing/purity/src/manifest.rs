//! The manifest and data-file meters: `[lints]` entries at `allow`, manifest comments, and the
//! hand entries of a model's `*.overrides.json`.

use crate::Site;
use crate::leaves::Leaf;
use crate::lex::{self, Lang};
use crate::rust::comment_sites;
use crate::tree::File;

/// Every site in one `Cargo.toml`.
pub fn scan(file: &File, text: &str, sites: &mut Vec<Site>) {
    let mut site = |leaf: Leaf, owner: String, line: usize, note: String| {
        sites.push(Site {
            leaf,
            file: file.rel.clone(),
            owner,
            line,
            note,
            place: file.place,
        });
    };
    for c in lex::comments(text, Lang::Toml) {
        comment_sites(&c.text, c.line, &mut |leaf, line, note| {
            site(leaf, "(manifest)".to_string(), line, note);
        });
    }
    let code = lex::blank(text, Lang::Toml);
    let mut section = String::new();
    for (k, line) in code.lines().enumerate() {
        let t = line.trim();
        if t.starts_with('[') {
            section = t.trim_matches(|c| c == '[' || c == ']').trim().to_string();
            continue;
        }
        let in_lints = section == "lints"
            || section.starts_with("lints.")
            || section == "workspace.lints"
            || section.starts_with("workspace.lints.");
        if !in_lints {
            continue;
        }
        let Some((key, value)) = t.split_once('=') else {
            continue;
        };
        let value: String = value.chars().filter(|c| !c.is_whitespace()).collect();
        if value == "\"allow\"" || value.contains("level=\"allow\"") {
            let key = key.trim();
            site(
                Leaf::P11LintsTableAllows,
                format!("[{section}] {key}"),
                k + 1,
                format!("`{key} = {}`", value.trim()),
            );
        }
    }
}

/// Every top-level entry of a model's `*.overrides.json`: each is a fact written by hand that the
/// compiler should derive.
pub fn overrides(file: &File, text: &str, sites: &mut Vec<Site>) {
    let json: serde_json::Value =
        serde_json::from_str(text).unwrap_or_else(|e| panic!("{} is not JSON: {e}", file.rel));
    let Some(entries) = json.as_object() else {
        return;
    };
    for key in entries.keys() {
        sites.push(Site {
            leaf: Leaf::P7Overrides,
            file: file.rel.clone(),
            owner: key.clone(),
            line: 1,
            note: format!("`{key}`"),
            place: file.place,
        });
    }
}
