//! The SubtileIR-shaped translation (Bridge 1). See `crate::ir` for the full pipeline map and
//! the purity contract each bridge is held to; Bridges 2 and 3 and the span refusal live in
//! `ktir_superdsc::ir::bridge`, beside the islands they translate.
//!
//! `ktir_superdsc::ir::bridge::tiled_op_sdsc_op` (Bridge 3) holds the four PRIMITIVE (one
//! `TileOp` in, one concrete op out, no internal decomposition) TileIR→SdscOp entry points. Composite-op decomposition (RmsNorm's
//! 5-op form with the fused `exx2` head, RoPE's rotate+xc+rs+add, AttnDecode's fused attention,
//! every `lower_*_node`
//! function) still lives in `crate::lower_subtile_tape_to_superdsc` (the live emitter), which
//! calls through to that module's functions as its own primitive-op building blocks — migrating
//! the composite decomposers too would mean relocating the ~13k-line emitter wholesale, not
//! completing the Bridge 3 boundary itself.
//!
//! `ktir_superdsc::ir::bridge::span_overflow` is a Bridge-2-adjacent utility (the span-overflow
//! half of the tiler, ported from torch-spyre — see its own module doc) rather than a fourth
//! bridge stage.

pub mod subtile_tape_tile_op;
