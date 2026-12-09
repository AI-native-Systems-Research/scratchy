//! Renders the GitHub Pages site into _site/:
//!
//!   /                   the landing page
//!   /architectures.html every model architecture's DSL, diffable
//!   /book/              docs/*.md + CONTRIBUTING.md, rendered client-side by zero-md
//!   /metal.html         Metal benchmark runs from data/metal/<machine>/, gzipped JSON
//!   /spyre.html         Spyre A/B sweeps from data/spyre/, gzipped JSON
//!   /cuda.html          CUDA runs against vLLM on an H100 from data/cuda/, gzipped JSON
//!
//! The site lives on the repo's `site` branch, apart from main, and is built
//! from a main checkout with this branch checked out at its `site/`: the docs
//! and DSL files are read from that main checkout, the parent of this crate.
//! Locally, `git worktree add site origin/site` from a main checkout's root
//! (main's .gitignore ignores `/site/`).
//!
//! Every page is rendered here, at build time, with Dioxus's server-side
//! renderer: the browser gets HTML, Carbon's web components, and a few lines
//! of script per page — no wasm.
//!
//! Usage, from the main checkout's root:
//!
//!   cargo run --release --manifest-path site/Cargo.toml            render once
//!   cargo run --release --manifest-path site/Cargo.toml -- serve   render, serve on
//!       http://localhost:8000/, and re-render (pages reload) on every change;
//!       `--port N` picks another port, `--no-open` skips opening a browser
//!   cargo run --release --manifest-path site/Cargo.toml -- cuda-import …  write a CUDA run's
//!       data file from its results folders (src/cuda/import.rs)
//!   cargo run --release --manifest-path site/Cargo.toml -- spyre-import …  write a Spyre
//!       sweep's data file from its results folder (src/spyre/import.rs)

mod archs;
mod book;
mod carbon;
mod charts;
mod chrome;
mod cuda;
mod datafile;
mod highlight;
mod landing;
mod metal;
mod serve;
mod spyre;
mod summary_map;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Where the site's inputs are and where it is written.
pub struct Site {
    /// This crate's folder, the site branch: styles, favicon, content, data.
    pub root: PathBuf,
    /// The main checkout this crate sits in, for the docs and the DSL files.
    pub repo: PathBuf,
    /// _site/ in this crate's folder, rebuilt from empty every run.
    pub out: PathBuf,
}

const STYLES: &str = "styles.css";
const FAVICON: &str = "favicon.png";

/// The static files, in this crate's folder; each is published under its content hash.
const ASSETS: [&str; 2] = [STYLES, FAVICON];

/// A file's published name: `<stem>.<hash>.<ext>`, the hash (64-bit FNV-1a)
/// of its bytes, so the name changes exactly when the file does.
pub fn hashed_name(name: &str, bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    match name.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}.{hash:016x}.{ext}"),
        None => format!("{name}.{hash:016x}"),
    }
}

/// Copies one static file into the site under its hashed name, which it returns.
fn publish(site: &Site, name: &str) -> Result<String, String> {
    let from = site.root.join(name);
    let bytes = fs::read(&from).map_err(|e| format!("{}: {e}", from.display()))?;
    let published = hashed_name(name, &bytes);
    let to = site.out.join(&published);
    fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
    Ok(published)
}

/// What a table or tooltip shows for a number that was not measured.
pub const DASH: &str = "—";

/// `text` as an id or file name: its letters and digits, lowercased, each run joined by a dash.
pub fn slug(text: &str) -> String {
    let lower = text.to_lowercase();
    let parts: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_lowercase() && !c.is_ascii_digit())
        .filter(|p| !p.is_empty())
        .collect();
    parts.join("-")
}

/// `n` with thousands separators, `1,580`.
pub fn thousands(n: usize) -> String {
    thousands_f(n as f64, 0)
}

/// `v` to `decimals` places with thousands separators, `12,345.7`.
pub fn thousands_f(v: f64, decimals: usize) -> String {
    let s = format!("{v:.decimals$}");
    let (sign, s) = s.strip_prefix('-').map_or(("", s.as_str()), |r| ("-", r));
    let (int, frac) = s.split_once('.').map_or((s, None), |(i, f)| (i, Some(f)));
    let mut grouped = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    match frac {
        Some(f) => format!("{sign}{grouped}.{f}"),
        None => format!("{sign}{grouped}"),
    }
}

fn build(site: &Site) -> Result<(), String> {
    match fs::remove_dir_all(&site.out) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", site.out.display())),
    }
    fs::create_dir_all(site.out.join("book"))
        .map_err(|e| format!("{}: {e}", site.out.display()))?;

    let assets = chrome::Published {
        styles: publish(site, STYLES)?,
        favicon: publish(site, FAVICON)?,
    };
    fs::write(site.out.join("index.html"), landing::page(&assets)?).map_err(|e| e.to_string())?;
    book::build(site, &assets)?;
    println!("{}", archs::build(site, &assets)?);
    println!("{}", metal::build(site, &assets)?);
    println!("{}", spyre::build(site, &assets)?);
    println!("{}", cuda::build(site, &assets)?);

    let broken = book::broken_links(site)?;
    if !broken.is_empty() {
        return Err(broken
            .iter()
            .map(|b| format!("broken link: {b}"))
            .chain(["link check failed".to_string()])
            .collect::<Vec<_>>()
            .join("\n"));
    }
    println!("site assembled at {}", site.out.display());
    Ok(())
}

/// What to do, from the command line.
enum Command {
    /// Render the site once.
    Build,
    /// Render, serve, and re-render on every change.
    Serve { port: u16, open: bool },
    /// Write a CUDA run's data file from its results folders.
    CudaImport(cuda::import::Import),
    /// Write a Spyre sweep's data file from its results folder.
    SpyreImport(spyre::import::Import),
}

const USAGE: &str = "usage: scratchy-site [serve [--port N] [--no-open]]\n       \
                     scratchy-site cuda-import <spec> <out dir> [--carried <source>] [--start <file or dir>]... \
                     [--images <file>] <model>=<dir>...\n       \
                     scratchy-site spyre-import <spec> <out dir> <results dir>";

fn parse(args: &[String]) -> Result<Command, String> {
    let Some((first, rest)) = args.split_first() else {
        return Ok(Command::Build);
    };
    if first == "cuda-import" {
        return cuda::import::args(rest).map(Command::CudaImport);
    }
    if first == "spyre-import" {
        return spyre::import::args(rest).map(Command::SpyreImport);
    }
    if first != "serve" {
        return Err(USAGE.to_string());
    }
    let (mut port, mut open) = (8000, true);
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--port" => {
                port = it
                    .next()
                    .and_then(|p| p.parse().ok())
                    .ok_or_else(|| format!("--port needs a port number\n{USAGE}"))?;
            }
            "--no-open" => open = false,
            _ => return Err(USAGE.to_string()),
        }
    }
    Ok(Command::Serve { port, open })
}

fn main() -> ExitCode {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let site = Site {
        repo: root
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| root.join("..")),
        out: root.join("_site"),
        root,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = parse(&args).and_then(|cmd| match cmd {
        Command::Build => build(&site),
        Command::Serve { port, open } => serve::run(&site, port, open),
        Command::SpyreImport(import) => spyre::import::write(&import).map(|p| {
            println!("spyre sweep written: {}", p.display());
        }),
        Command::CudaImport(import) => cuda::import::write(&import).map(|p| {
            println!("cuda run written: {}", p.display());
        }),
    });
    match run {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{hashed_name, thousands_f};

    #[test]
    fn a_published_name_changes_exactly_when_its_bytes_do() {
        let a = hashed_name("styles.css", b"body { color: red }");
        assert_eq!(a, hashed_name("styles.css", b"body { color: red }"));
        assert_ne!(a, hashed_name("styles.css", b"body { color: blue }"));
        assert!(
            a.starts_with("styles.") && a.ends_with(".css") && a.len() == "styles..css".len() + 16
        );
    }

    #[test]
    fn thousands_groups_the_integer_part_only() {
        assert_eq!(thousands_f(1234567.891, 1), "1,234,567.9");
        assert_eq!(thousands_f(999.0, 0), "999");
        assert_eq!(thousands_f(-1000.0, 2), "-1,000.00");
    }
}
