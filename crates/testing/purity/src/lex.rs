//! Comments, lexed out of Rust, C-family kernel sources and TOML, each with the line it starts on.
//! A string or character literal is never read as a comment.

/// The source language, which decides what opens a comment and what a quote means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    /// `//`, nested `/* */`, raw strings and lifetimes.
    Rust,
    /// `//` and `/* */`, Metal and C headers.
    C,
    /// `#` to the end of the line.
    Toml,
}

/// One comment: the line it starts on (1-based) and its text, markers included.
#[derive(Debug)]
pub struct Comment {
    pub(crate) line: usize,
    /// The byte offset it starts at.
    pub(crate) at: usize,
    pub(crate) text: String,
}

/// Every comment in `src`.
pub fn comments(src: &str, lang: Lang) -> Vec<Comment> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut line = 1;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        match lang {
            Lang::Toml => {
                if c == b'"' || c == b'\'' {
                    i = skip_toml_string(b, i, &mut line);
                } else if c == b'#' {
                    let end = line_end(b, i);
                    out.push(Comment {
                        line,
                        at: i,
                        text: src[i..end].to_string(),
                    });
                    i = end;
                } else {
                    i += 1;
                }
            }
            Lang::Rust | Lang::C => {
                if c == b'/' && b.get(i + 1) == Some(&b'/') {
                    let end = line_end(b, i);
                    out.push(Comment {
                        line,
                        at: i,
                        text: src[i..end].to_string(),
                    });
                    i = end;
                } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
                    let start = (i, line);
                    i = skip_block(b, i, lang, &mut line);
                    out.push(Comment {
                        line: start.1,
                        at: start.0,
                        text: src[start.0..i].to_string(),
                    });
                } else if c == b'"' {
                    i = skip_quoted(b, i + 1, b'"', &mut line);
                } else if c == b'\'' {
                    i = skip_apostrophe(b, i, lang, &mut line);
                } else if lang == Lang::Rust && (c == b'r' || c == b'b' || c == b'c') {
                    i = skip_raw_or_ident(b, i, &mut line);
                } else {
                    i += 1;
                }
            }
        }
    }
    out
}

/// `src` with every comment's bytes blanked to spaces, its newlines kept, so a scan of the code
/// never reads prose and every line keeps its number.
pub fn blank(src: &str, lang: Lang) -> String {
    let mut bytes = src.as_bytes().to_vec();
    for c in comments(src, lang) {
        for b in &mut bytes[c.at..c.at + c.text.len()] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn line_end(b: &[u8], i: usize) -> usize {
    b[i..]
        .iter()
        .position(|&c| c == b'\n')
        .map_or(b.len(), |p| i + p)
}

/// Past a block comment opening at `i`; Rust nests them, C does not.
fn skip_block(b: &[u8], mut i: usize, lang: Lang, line: &mut usize) -> usize {
    let mut depth = 0usize;
    while i < b.len() {
        if b[i] == b'\n' {
            *line += 1;
            i += 1;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            depth = if lang == Lang::Rust || depth == 0 {
                depth + 1
            } else {
                depth
            };
            i += 2;
        } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
            depth = depth.saturating_sub(1);
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    i
}

/// Past a literal whose body starts at `i` and ends at an unescaped `close`.
fn skip_quoted(b: &[u8], mut i: usize, close: u8, line: &mut usize) -> usize {
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'\n' => {
                *line += 1;
                i += 1;
            }
            c if c == close => return i + 1,
            _ => i += 1,
        }
    }
    i
}

/// Past a `'`: a character literal, or in Rust a lifetime or label, which has no closing quote.
fn skip_apostrophe(b: &[u8], i: usize, lang: Lang, line: &mut usize) -> usize {
    let escaped = b.get(i + 1) == Some(&b'\\');
    let one_char = b.get(i + 2) == Some(&b'\'');
    if lang == Lang::C || escaped || one_char {
        return skip_quoted(b, i + 1, b'\'', line);
    }
    // A multi-byte character literal: `'é'`.
    let close = b[i + 1..]
        .iter()
        .take(5)
        .position(|&c| c == b'\'')
        .filter(|_| b.get(i + 1).is_some_and(|&c| c >= 0x80));
    close.map_or(i + 1, |p| i + 1 + p + 1)
}

/// Past `r"…"`, `r#"…"#`, `br"…"`, `b"…"`, `c"…"` and the like, or past one identifier byte.
fn skip_raw_or_ident(b: &[u8], i: usize, line: &mut usize) -> usize {
    if i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') {
        return i + 1;
    }
    let mut j = i;
    if b[j] == b'b' || b[j] == b'c' {
        j += 1;
    }
    let raw = b.get(j) == Some(&b'r');
    if raw {
        j += 1;
    }
    let hashes = b[j..].iter().take_while(|&&c| c == b'#').count();
    if b.get(j + hashes) != Some(&b'"') || (!raw && hashes > 0) {
        return if j > i && b.get(j) == Some(&b'"') {
            skip_quoted(b, j + 1, b'"', line)
        } else {
            i + 1
        };
    }
    if !raw {
        return skip_quoted(b, j + 1, b'"', line);
    }
    let mut k = j + hashes + 1;
    while k < b.len() {
        if b[k] == b'\n' {
            *line += 1;
        }
        if b[k] == b'"'
            && b[k + 1..]
                .iter()
                .take(hashes)
                .filter(|&&c| c == b'#')
                .count()
                == hashes
        {
            return k + 1 + hashes;
        }
        k += 1;
    }
    k
}

fn skip_toml_string(b: &[u8], i: usize, line: &mut usize) -> usize {
    let q = b[i];
    let triple = b.get(i + 1) == Some(&q) && b.get(i + 2) == Some(&q);
    if !triple {
        return if q == b'"' {
            skip_quoted(b, i + 1, q, line)
        } else {
            line_end(b, i + 1).min(
                b[i + 1..]
                    .iter()
                    .position(|&c| c == q)
                    .map_or(b.len(), |p| i + 1 + p + 1),
            )
        };
    }
    let mut k = i + 3;
    while k + 2 < b.len() {
        if b[k] == b'\n' {
            *line += 1;
        }
        if b[k] == q && b[k + 1] == q && b[k + 2] == q {
            return k + 3;
        }
        k += 1;
    }
    b.len()
}

#[cfg(test)]
mod tests {
    use super::{Lang, comments};

    #[test]
    fn strings_and_lifetimes_hide_no_comment() {
        let src = "fn f<'a>(x: &'a str) -> char {\n    let s = \"// not\";\n    let r = r#\"/* no */\"#;\n    '/' // yes\n}\n/* block\n   two */\n";
        let found: Vec<(usize, String)> = comments(src, Lang::Rust)
            .into_iter()
            .map(|c| (c.line, c.text))
            .collect();
        assert_eq!(
            found,
            vec![
                (4, "// yes".to_string()),
                (6, "/* block\n   two */".to_string())
            ]
        );
    }

    #[test]
    fn toml_hash_in_a_string_is_not_a_comment() {
        let src = "a = \"#x\" # real\nb = '#'\n";
        let found: Vec<String> = comments(src, Lang::Toml)
            .into_iter()
            .map(|c| c.text)
            .collect();
        assert_eq!(found, vec!["# real".to_string()]);
    }
}
