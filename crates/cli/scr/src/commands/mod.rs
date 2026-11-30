// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! CLI subcommand implementations.

#[cfg(any(feature = "chat", feature = "serve"))]
pub mod batch;
#[cfg(feature = "bench")]
pub mod bench;
pub mod cache;
#[cfg(any(feature = "chat", feature = "fetch"))]
pub mod chat;
pub mod collect_env;
pub mod completions;
pub mod convert;
#[cfg(feature = "claude")]
pub mod launch;
pub mod model;
pub mod model_info;
#[cfg(feature = "fetch")]
pub mod pull;
#[cfg(feature = "fetch")]
pub mod remote;
#[cfg(feature = "serve")]
pub mod serve;
