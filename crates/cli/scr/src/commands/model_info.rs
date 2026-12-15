// SPDX-License-Identifier: Apache-2.0
//! `scr model info` — print the workload buckets of compiled scratchy variants.
//!
//! Walks `inventory::iter::<scratchy_forward_compiler::BackboneDumpRegistration>`,
//! invokes each arch's `dump_all` to materialize the per-variant
//! `Vec<BucketDump>`, optionally filters by AND-substring match
//! against `<arch>/<variant_stem>/tp=<n>`, and prints each variant's
//! buckets by the `num_tokens` and `seqlen_k` bounds they serve. No GPU,
//! no weight loading.
//!
//! When stdout is a tty, headers print in bold and the bucket bounds in
//! a dim style — set `NO_COLOR` to opt out.

use std::io::{self, BufWriter, IsTerminal, Write};

use scratchy_forward_compiler::{BackboneDumpRegistration, BucketDump};

use crate::args::{ColorWhen, ModelInfoArgs};

// Inventory submissions of the compiled models are kept alive by the linked worker's
// `extern crate` of its target's models crate,
// which the CLI binary transitively pulls in.

pub async fn run_info(args: ModelInfoArgs) -> anyhow::Result<()> {
    // Write through a locked, buffered stdout and propagate
    // `io::Result`s, so a downstream `head` / `less` closing the pipe
    // turns into a clean `BrokenPipe` we can swallow — instead of
    // `println!` panicking inside `_print`.
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    match run_info_inner(&mut out, &args) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn run_info_inner<W: Write>(out: &mut W, args: &ModelInfoArgs) -> io::Result<()> {
    let needles: Vec<String> = args.filters.iter().map(|s| s.to_lowercase()).collect();
    let style = Style::resolve(args.color);

    let mut shown = 0usize;
    for reg in scratchy_forward_compiler::inventory::iter::<BackboneDumpRegistration> {
        let arch = reg.arch_name;
        for variant in (reg.dump_all)() {
            // Include `tp=N` in the substring-match key so callers can
            // filter on it the same way they filter on arch/variant
            // (e.g. `scr model info qwen 2.5 3b tp=2`).
            let key = format!(
                "{arch}/{}/tp={}",
                variant.variant_stem, variant.tp_world_size
            )
            .to_lowercase();
            if !needles.iter().all(|n| key.contains(n)) {
                continue;
            }
            print_variant(
                out,
                arch,
                variant.variant_stem,
                variant.tp_world_size,
                &variant.buckets,
                &style,
            )?;
            shown += 1;
        }
    }

    if shown == 0 {
        if needles.is_empty() {
            writeln!(out, "(no scratchy variants registered)")?;
        } else {
            writeln!(
                out,
                "(no compiled scratchy variant matched: {:?})",
                args.filters
            )?;
        }
    }
    out.flush()
}

/// Minimal ANSI styler. `on=false` → all helpers return their input
/// unchanged. Honors `NO_COLOR` (https://no-color.org/) and falls
/// back to off when stdout isn't a tty.
struct Style {
    on: bool,
}

impl Style {
    fn resolve(when: ColorWhen) -> Self {
        let on = match when {
            ColorWhen::Always => true,
            ColorWhen::Never => false,
            ColorWhen::Auto => {
                let no_color = std::env::var_os("NO_COLOR").is_some();
                !no_color && std::io::stdout().is_terminal()
            }
        };
        Self { on }
    }

    fn wrap(&self, code: &str, s: &str) -> String {
        if self.on {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }

    fn bold(&self, s: &str) -> String {
        self.wrap("1", s)
    }
    fn dim(&self, s: &str) -> String {
        self.wrap("2", s)
    }
}

fn print_variant<W: Write>(
    out: &mut W,
    arch: &str,
    stem: &str,
    tp_world_size: u8,
    buckets: &[BucketDump],
    style: &Style,
) -> io::Result<()> {
    writeln!(out)?;
    writeln!(
        out,
        "{}",
        style.bold(&format!("══ {arch} / {stem} · tp={tp_world_size} ══"))
    )?;
    writeln!(
        out,
        "  {} {}",
        style.bold("buckets:"),
        style.dim(&format!("{}", buckets.len()))
    )?;
    for b in buckets {
        writeln!(out, "  {}", style.dim(&bucket_label(b)))?;
    }
    Ok(())
}

fn bucket_label(b: &BucketDump) -> String {
    fn fmt_u(v: u64) -> String {
        if v == u64::MAX {
            "∞".to_string()
        } else {
            v.to_string()
        }
    }
    format!(
        "m={}..{} sk={}..{}",
        b.m_min,
        fmt_u(b.m_max_excl),
        b.sk_min,
        fmt_u(b.sk_max_excl),
    )
}
