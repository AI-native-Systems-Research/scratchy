// SPDX-License-Identifier: Apache-2.0

//! Bring-up driver for [`scratchy_target_spyre_card::bundle_run`], so iterating on it does not rebuild
//! the whole CLI.
//!
//! ```bash
//! cargo run --release --example bundle_run_dev --features spyre-hw -- \
//!   <dir> t0=x.bin t1=w.bin --out t2=o.bin
//! ```
//!
//! `--vf` as the FIRST argument runs the same bundle on the host's first VF instead — the VF leg
//! (`bundle_run::run_vf`): the same parse, the same launch body, one open VF.
//!
//! ```bash
//! cargo run --release --example bundle_run_dev --features spyre-hw -- \
//!   --vf <dir> t0=x.bin t1=w.bin --out t2=o.bin
//! ```
//!
//! The three markers that ride on the input list are the same ones `scr bundle run --input` takes:
//! `stick:t<id>=<rows>`, `raw:t<id>` and `const:t<id>=<value>`. An embedding gather, for instance:
//!
//! ```bash
//! ... <dir> t0=tokens_i32.bin raw:t0 t1=table.bin stick:t1=256 t2=out.bin stick:t2=256 \
//!   const:t4294967275=12.0 --out t2=o.bin
//! ```

fn main() -> anyhow::Result<()> {
    // ⭐ WITHOUT A SUBSCRIBER, flex's COMPLETION THREAD has nowhere to write its CB-error lines — the
    // `hmi_syndrome` / `qgi_syndrome` / `job_count` that name WHY a launch was rejected. Every run so
    // far reported a bare `sync rc=-1` for exactly this reason.
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(std::io::stderr)
        .init();

    let argv: Vec<String> = std::env::args().skip(1).collect();
    // `--vf` routes to the VF leg; every other argument is the PF leg's own.
    let vf = argv.first().is_some_and(|a| a == "--vf");
    let args = if vf { &argv[1..] } else { &argv[..] };
    let Some(dir) = args.first() else {
        anyhow::bail!(
            "usage: bundle_run_dev [--vf] <dir> [t<id>=<in>] ... [--out t<id>=<out>] ..."
        );
    };
    let mut inputs: Vec<String> = Vec::new();
    let mut outputs: Vec<String> = Vec::new();
    let mut next_is_out = false;
    for a in &args[1..] {
        if a == "--out" {
            next_is_out = true;
            continue;
        }
        if next_is_out {
            outputs.push(a.clone());
            next_is_out = false;
        } else {
            inputs.push(a.clone());
        }
    }
    if vf {
        scratchy_target_spyre_card::bundle_run::run_vf(std::path::Path::new(dir), &inputs, &outputs)
    } else {
        scratchy_target_spyre_card::bundle_run::run(std::path::Path::new(dir), &inputs, &outputs)
    }
}
