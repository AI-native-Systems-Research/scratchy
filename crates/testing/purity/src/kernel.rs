//! The kernel-source meters (Metal sources and the C headers beside them): run-time scalar
//! arguments, numbers written into the source, shape errors, and the comment meters.

use crate::leaves::Leaf;
use crate::lex::{self, Lang};
use crate::rust::comment_sites;
use crate::tree::File;
use crate::vocab::vocab;
use crate::{FILE_OWNER, Site};

vocab! {
    /// The scalar types a `constant T&` argument can carry.
    enum KernelScalar {
        Bool => "bool",
        Char => "char",
        UChar => "uchar",
        Short => "short",
        UShort => "ushort",
        Int => "int",
        UInt => "uint",
        Long => "long",
        ULong => "ulong",
        Half => "half",
        Float => "float",
        Int8 => "int8_t",
        UInt8 => "uint8_t",
        Int16 => "int16_t",
        UInt16 => "uint16_t",
        Int32 => "int32_t",
        UInt32 => "uint32_t",
        Int64 => "int64_t",
        UInt64 => "uint64_t",
        Size => "size_t",
    }
}

/// Every site in one kernel source.
pub fn scan(file: &File, text: &str, sites: &mut Vec<Site>) {
    let mut site = |leaf: Leaf, owner: &str, line: usize, note: String| {
        sites.push(Site {
            leaf,
            file: file.rel.clone(),
            owner: owner.to_string(),
            line,
            note,
            place: file.place,
        });
    };
    for c in lex::comments(text, Lang::C) {
        comment_sites(&c.text, c.line, &mut |leaf, line, note| {
            site(leaf, FILE_OWNER, line, note)
        });
    }
    let code = lex::blank(text, Lang::C);
    let line_of = |at: usize| code[..at].bytes().filter(|&b| b == b'\n').count() + 1;

    for (at, name, params) in kernels(&code) {
        for p in params {
            if scalar_ref(&p) {
                site(
                    Leaf::P2KernelScalarArgs,
                    &name,
                    line_of(at),
                    format!("`{p}`"),
                );
            }
        }
    }
    for (at, name, value) in numeric_constants(&code) {
        site(
            Leaf::P2KernelNumericConstants,
            &name,
            line_of(at),
            format!("`{name} = {value}`"),
        );
    }
    for (at, _) in code.match_indices("ERR_SHAPE") {
        site(
            Leaf::P4KernelShapeErrors,
            FILE_OWNER,
            line_of(at),
            "`ERR_SHAPE`".to_string(),
        );
    }
}

/// Every kernel definition: `kernel void name(…)` or `[[kernel]] void name(…)`, with its byte
/// offset, its name and its parameters, whitespace collapsed.
fn kernels(code: &str) -> Vec<(usize, String, Vec<String>)> {
    let mut out = Vec::new();
    for (at, _) in code.match_indices("kernel") {
        let before = code[..at].trim_end();
        let word_before = code[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after = &code[at + "kernel".len()..];
        if word_before || after.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let rest = if before.ends_with("[[") {
            match after.strip_prefix("]]") {
                Some(r) => r,
                None => continue,
            }
        } else {
            after
        };
        let Some(rest) = rest.trim_start().strip_prefix("void") else {
            continue;
        };
        let rest = rest.trim_start();
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            continue;
        }
        let Some(open) = rest[name.len()..].trim_start().strip_prefix('(') else {
            continue;
        };
        out.push((at, name, params(open)));
    }
    out
}

/// The parameters of a list whose `(` has been consumed, split at top-level commas.
fn params(list: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in list.chars() {
        match c {
            '(' | '<' | '[' => depth += 1,
            ')' if depth == 0 => break,
            ')' | '>' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(collapse(&cur));
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        out.push(collapse(&cur));
    }
    out
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether a parameter is `constant [const] <scalar> &…`: a scalar the kernel reads at run time.
fn scalar_ref(param: &str) -> bool {
    let spaced = param.replace('&', " & ");
    let mut words = spaced.split_whitespace();
    if words.next() != Some("constant") {
        return false;
    }
    let mut ty = words.next();
    if ty == Some("const") {
        ty = words.next();
    }
    let Some(ty) = ty else { return false };
    let mut next = words.next();
    if next == Some("const") {
        next = words.next();
    }
    KernelScalar::ALL.iter().any(|s| s.text() == ty) && next == Some("&")
}

/// Every number written into the source as a named constant: `#define NAME <number>`, and
/// `constexpr …`/program-scope `constant …` declarations `NAME = <number>;`.
fn numeric_constants(code: &str) -> Vec<(usize, String, String)> {
    let mut out = Vec::new();
    let mut offset = 0;
    for line in code.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let lead = offset + (line.len() - trimmed.len());
        if let Some(rest) = trimmed.strip_prefix("#define") {
            let mut parts = rest.split_whitespace();
            if let (Some(name), Some(value), None) = (parts.next(), parts.next(), parts.next())
                && !name.contains('(')
                && is_number(value)
            {
                out.push((lead, name.to_string(), value.to_string()));
            }
        } else if trimmed.starts_with("constant ")
            && !trimmed.contains('(')
            && let Some(found) = declaration(trimmed)
        {
            out.push((lead, found.0, found.1));
        }
        offset += line.len();
    }
    for (at, _) in code.match_indices("constexpr") {
        let tail = &code[at..];
        let Some(end) = tail.find(';') else { continue };
        let stmt = &tail[..end + 1];
        let line_start = code[..at].rfind('\n').map_or(0, |p| p + 1);
        if code[line_start..at].trim_start().starts_with("constant ") {
            continue;
        }
        if let Some(found) = declaration(stmt) {
            out.push((at, found.0, found.1));
        }
    }
    out
}

/// `… NAME = <number>;` with no call before the `=`: the name and the number.
fn declaration(stmt: &str) -> Option<(String, String)> {
    let (lhs, rhs) = stmt.split_once('=')?;
    if lhs.contains('(') || rhs.starts_with('=') {
        return None;
    }
    let value = rhs.trim().strip_suffix(';')?.trim();
    if !is_number(value) {
        return None;
    }
    let name = lhs.split_whitespace().next_back()?;
    if !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return None;
    }
    Some((name.to_string(), value.to_string()))
}

/// Whether `s` is one numeric literal, in parentheses or signed or not.
fn is_number(s: &str) -> bool {
    let s = s
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    let s = s.strip_prefix('-').unwrap_or(s);
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let digits = hex.trim_end_matches(['u', 'U', 'l', 'L']);
        return !digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit());
    }
    let body = s.trim_end_matches(['u', 'U', 'l', 'L', 'f', 'F', 'h', 'H']);
    let mut digits = 0;
    for (k, c) in body.chars().enumerate() {
        match c {
            '0'..='9' => digits += 1,
            '.' => {}
            'e' | 'E' if k > 0 => {}
            '+' | '-' if k > 0 => {}
            _ => return false,
        }
    }
    digits > 0
}

#[cfg(test)]
mod tests {
    use super::{is_number, kernels, numeric_constants, scalar_ref};

    #[test]
    fn a_kernel_s_scalar_reference_is_found_and_a_buffer_is_not() {
        let code = "template <typename T>\n[[kernel]] void gemv(device const T* x [[buffer(0)]], constant uint& n [[buffer(1)]], constant const int &k) {}\nkernel void plain(device float* y) {}\n";
        let found = kernels(code);
        assert_eq!(found.len(), 2);
        let scalars: Vec<&String> = found[0].2.iter().filter(|p| scalar_ref(p)).collect();
        assert_eq!(scalars.len(), 2);
        assert!(found[1].2.iter().all(|p| !scalar_ref(p)));
    }

    #[test]
    fn numbers_written_into_a_source_are_found() {
        let code = "#define BM 32\n#define MAX(a, b) a\nconstant constexpr int BN = 64;\nconstexpr uint WM = 2u;\nconstexpr int f(int x) { return x; }\n";
        let names: Vec<String> = numeric_constants(code).into_iter().map(|c| c.1).collect();
        assert_eq!(names, vec!["BM", "BN", "WM"]);
        assert!(is_number("(-1.5e-3f)") && is_number("0xFFu") && !is_number("BM"));
    }
}
