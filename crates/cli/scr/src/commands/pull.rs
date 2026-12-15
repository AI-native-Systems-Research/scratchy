// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `scr model pull` — download a model from HuggingFace Hub.

use std::path::Path;

use scratchy_core_hub as hub;

use crate::args::PullArgs;

pub async fn run_pull(args: PullArgs) -> anyhow::Result<()> {
    let model = &args.model;
    let path = Path::new(model);

    // Local directory — nothing to download.
    if path.is_dir() {
        println!("Model already available locally: {}", path.display());
        return Ok(());
    }

    // Download from HuggingFace Hub.
    let model = model.clone();
    let hf_token = args.hf_token.clone();

    let result_path =
        tokio::task::spawn_blocking(move || hub::Hub::with_token(hf_token).resolve(&model))
            .await??;

    println!("Model downloaded to: {}", result_path.display());
    Ok(())
}
