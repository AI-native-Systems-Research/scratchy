// SPDX-License-Identifier: Apache-2.0
//! The integration tests that read the C++ toolchain's goldens, as one test binary over the
//! golden plumbing they share (`common`). Each module is a file beside this one, and
//! `common` is their shared plumbing, so every helper in it has a user. A test that needs none of
//! it is a `tests/<name>.rs` of its own, which cargo finds by itself.

mod common;

mod consumer_contract;
mod golden_ktir;
mod golden_sched;
mod grid_unroll;
mod refusals;
