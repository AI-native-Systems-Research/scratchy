// SPDX-License-Identifier: Apache-2.0
//! The models' files: every arch's DSL carrier (`dsl/<arch>.py`) and its checked-in configs
//! (`configs/<arch>/`). They are read at build time, by the build scripts of the crates that depend
//! on this one, from the root this crate's build script publishes (`DEP_SCRATCHY_MODELS_DATA_ROOT`).
//! The crate has no code.
