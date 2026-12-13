// SPDX-License-Identifier: Apache-2.0

//! The ported passes. Value in, value out; no pass may touch [`crate::text`].
//!
//! Each module names the C++ file it is ported from and reproduces its
//! DIAGNOSTICS as well as its rewrites -- a refusal is part of the behaviour, and
//! the `vector_add` / `mul` fixtures exist to prove it.

pub mod canonicalize;
pub mod convert_ttir_to_ktdp;
pub mod decompose_dense_constants;
pub mod distribute_work;
pub mod dot_to_linalg;
/// A select on a lane-ramp compare that holds at every lane or none, folded to its operand.
pub mod fold_ramp_selects;
/// The lane ramp `tl.arange(0, n)[None, :]` as a float, recognized once for every pass.
pub mod lane_ramp;
pub mod legalize_types;
pub mod plan_corelets;
/// A contraction against a parameter whose activations are quantized per row, as a contraction of
/// codes (after the output-axis scale moves onto the contraction's output).
pub mod quantize_activations;
/// Each gather of a kernel parameter's rows, recorded for whoever binds the kernel.
pub mod record_gathered_tables;
/// A row vector reshaped into a column, lowered to the identity contraction (early in `make_ktir`).
pub mod relayout_reduced_vectors;
pub mod relayout_row_vectors;
/// A contraction whose kernel is scaled along its output axis, as its output scaled.
pub mod scale_contractions;
/// A row top-k stated as its rounds, selected as the device's top-k pair (runs first in `make_ktir`).
pub mod select_topk;
/// An op over broadcasts, run once over their sources and broadcast (early in `make_ktir`).
pub mod sink_broadcasts;
/// A gather's computed indices, given a compiler-placed index buffer (runs early in `make_ktir`).
pub mod spill_gather_indices;
/// A gathered-block contraction, read in the whole-stick column blocks the cores hold.
pub mod split_gathered_blocks;
/// A lane ramp (`tl.arange`), given a compiler-placed constant buffer (runs first in `make_ktir`).
pub mod stage_lane_ramps;
pub mod to_ktir;
/// The second half of the KTDP -> KTIR stage: `to_ktir`'s rewrites, EMITTED as
/// `ktir_core::ir::IRFunction`.
///
/// This was a top-level `handoff` module, which made the pipeline look like five stages with a
/// bolt-on converter at the end. It is not a stage: it is how the KTDP -> KTIR stage states its
/// output. `to_ktir::lower` is the door; nothing else should call into here.
pub mod to_ktir_emit;
pub mod uniform_grid_corners;
/// The SSA verifier: every operand must resolve to a definition. Called by the
/// pass drivers after each pass, not by the passes themselves.
pub mod verify_defs;
pub mod walk;
