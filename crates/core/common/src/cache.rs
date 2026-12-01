// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! On-disk cache locations, defined once for the whole workspace.

use std::path::PathBuf;

/// Base cache directory: `$XDG_CACHE_HOME` if set, else `$HOME/.cache`,
/// else `/tmp` (CI sandboxes with no `HOME`). Honors the user's
/// environment — it does not pin a literal path.
pub fn cache_base_dir() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(x);
    }
    if let Some(h) = std::env::var_os("HOME") {
        return PathBuf::from(h).join(".cache");
    }
    PathBuf::from("/tmp")
}
