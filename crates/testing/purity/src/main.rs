//! `purity`: pin the metric's leaves and write its score, or report it against a base revision.

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    scratchy_purity::cli(&args)
}
