//! Every stable data type in the SDSC pipeline, one per pipeline stage. See `crate::ir` for the
//! full map. `subtile_tape` and `sdsc_op` are re-export shims (those types are owned elsewhere and
//! shared outside this tree); `tile_op` and `tiled_op` re-export `ktir-superdsc`'s.

pub mod sdsc_op;
pub mod subtile_tape;
// ⭐ `tile_op` AND `tiled_op` LIVE IN `ktir-superdsc` — see that crate's `ir` module for why it has
// the same `ir/{island,bridge}` shape. Re-exported as MODULES, so every
// `crate::ir::island::tile_op::TileOp` path in this crate resolves to them.
pub use ktir_superdsc::ir::island::{tile_op, tiled_op};
