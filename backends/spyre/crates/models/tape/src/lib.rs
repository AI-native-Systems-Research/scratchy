// SPDX-License-Identifier: Apache-2.0
//! The op tape of the selected models, compiled for spyre: the front's output, run once — what
//! every launch group and program the device compile reads as typed `static`s shares (its shards,
//! `scratchy-target-spyre-tape-shard-<k>`, hold the groups and the programs, each a
//! `&'static SdscOp`, every distinct program once), the holes its glue leaves for the compiled
//! groups ([`HOLES`]), and the glue itself ([`GLUE`], the emitted modules).
//!
//! The models crate names this crate as a BUILD-dependency: its build script is compiled against
//! these statics, compiles each group with dxp and fills the glue ([`ktir_superdsc::tape`]).

use ktir_superdsc::tape::prelude::*;

/// Where the front wrote the emitted modules (this crate's own build output): the models crate's
/// build script fills their holes into its own.
pub const GLUE: &str = concat!(env!("OUT_DIR"), "/glue");

include!(concat!(env!("OUT_DIR"), "/tape.rs"));
