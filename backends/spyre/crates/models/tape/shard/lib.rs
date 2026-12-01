// SPDX-License-Identifier: Apache-2.0
//! One shard of the op tape's programs ([`ktir_superdsc::tape`]): its arrays of programs with each
//! program's descriptor and chunk stages, `SHARD`, and the laws of its share of the descriptors'
//! declared dims, `dims`, written by the tape crate's build script and compiled here, at once with
//! the other shards. What the programs and laws share is the tape crate's.

use ktir_superdsc::tape::prelude::*;

include!(env!("SCRATCHY_TAPE_SHARD"));
