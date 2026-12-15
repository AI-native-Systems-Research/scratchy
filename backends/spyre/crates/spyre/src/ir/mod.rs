//! The SuperDSC compilation pipeline, made LITERAL in module structure: every IR level is an
//! `island::*` module (a stable data type), every translation between two levels is a `bridge::x_y`
//! module (a function from one island's type to the next's). The naming is the invariant:
//!
//! ```text
//!   scratchy_subtile::subtile_tape      (SubtileTape — shared with the cuda megakernel pipeline)
//!         │
//!         ▼  bridge::subtile_tape_tile_op                (node_to_tile_ops — PURE SYNTAX)
//!   ktir_superdsc::ir::island::tile_op   (TileOp — "what to compute, at what shape")
//!         │
//!         ▼  ktir_superdsc::ir::bridge::tile_op_tiled_op (the tiler — core-split + time-tiling)
//!   ktir_superdsc::ir::island::tiled_op  (TiledOp — WorkPlan + optional TimeTile)
//!         │
//!         ▼  ktir_superdsc::ir::bridge::tiled_op_sdsc_op (decomposition INTO concrete ops)
//!   ktir_superdsc::superdsc_opspec       (OpSpec/EmittedOp — the wire format)
//! ```
//!
//! Only `bridge::subtile_tape_tile_op` lives in this crate, because its input is a `SubtileTape`
//! node; every other island and bridge is named at its own home.
//!
//! Two rules this structure exists to enforce (both learned the hard way this session):
//!
//! 1. **A `bridge::x_y` module either translates or transforms — never both silently.**
//!    `bridge::subtile_tape_tile_op` is PURE SYNTAX: it reads a node's own `op` kind, `output.region`
//!    shape, and `inputs.len()`, and produces ONE `TileOp` — no branch on row count, no batching
//!    decision, no decomposition. `bridge::tile_op_tiled_op` (the tiler) is NOT pure syntax and that is
//!    correct: scheduling (core-split, time-tiling) is a real decision, but it is CONFINED to this one
//!    bridge, parameterized by an explicit, swappable `splitter` — never smuggled into the syntax
//!    bridge on either side of it.
//!
//! 2. **Decomposition of a composite op (RmsNorm's 6 steps, RoPE's rotate+xc+rs+add, AttnDecode's
//!    fused attention) belongs on `bridge::tiled_op_sdsc_op`, not earlier.** A fused op's tiler
//!    decision (does it fit LX? how many cores?) depends on its AGGREGATE resident footprint, which
//!    the decomposition eventually produces — so the schedule must be decided FIRST (against the whole
//!    composite `TileOp`), and decomposition into concrete ops happens AFTER, informed by that
//!    schedule. Decomposing before tiling would make each piece guess at a schedule the whole
//!    computation hasn't settled on yet.

pub mod bridge;
