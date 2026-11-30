// SPDX-License-Identifier: Apache-2.0
//! Downloading model files from the HuggingFace Hub into the standard Hub
//! cache.
//!
//! Scope is deliberately the eight calls scratchy makes: build a client,
//! address a repo, fetch a file (with or without progress), list the repo's
//! files, and look the cache up without touching the network. Uploads,
//! commits, spaces, buckets and users are out of scope, and that is the
//! whole point — [`hf-hub`] 1.0 needs nineteen mandatory dependencies to
//! serve all of those, including a content-addressed-storage client and a C
//! cryptography toolchain, none of which a model download needs.
//!
//! What the Hub actually promises, established by probing it rather than
//! from documentation:
//!
//! * `GET /<repo>/resolve/<rev>/<file>` answers **302** for LFS-tracked
//!   content, with `x-linked-etag` (SHA-256), `x-linked-size`, and an
//!   absolute off-host CDN `location`.
//! * The same endpoint answers **307** for git-tracked content, with
//!   `x-linked-etag` (a git blob SHA-1) and a *relative* `location`.
//! * Both carry `x-repo-commit`, and so does the **404** for a file the repo
//!   does not have.
//!
//! That contract is held stable by the entire ecosystem — Python
//! `huggingface_hub`, `transformers`, llama.cpp, ollama and every `curl` in
//! every tutorial resolve through it. Xet is the proof: the Hub shipped a
//! whole new transfer protocol and still serves `x-linked-*` on the same
//! response, so clients that ignore `x-xet-hash` keep working.
//!
//! [`hf-hub`]: https://crates.io/crates/hf-hub

pub mod cache;
mod error;

/// The network half: a [`Client`] addressing repos, fetching files into the cache. Behind `fetch`,
/// so a crate that only looks the cache up (a build script finding baked tokenizers) compiles no
/// HTTP or TLS stack.
#[cfg(feature = "fetch")]
mod client;
#[cfg(feature = "fetch")]
mod fetch;
#[cfg(feature = "fetch")]
mod limit;
#[cfg(all(test, feature = "fetch"))]
mod local_hub;

#[cfg(feature = "fetch")]
pub use client::{Client, ClientBuilder, Progress, Repo};
pub use error::{Error, Result};

/// Default revision when none is given.
pub const MAIN: &str = "main";
