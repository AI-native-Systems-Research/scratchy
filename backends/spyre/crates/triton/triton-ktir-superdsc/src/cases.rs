// SPDX-License-Identifier: Apache-2.0

//! THE TWENTY-SEVEN CONFIGURATIONS, STATED ONCE.
//!
//! A "configuration" is a `.py` fixture plus the `tl.constexpr` values and the launch grid it is
//! compiled at. Three consumers need that tuple: `examples/bake_py` (the dxp bake),
//! `triton-ktir/tests/pure_rust_ktir.rs` (the KTIR diff), and `triton-numeric` (the emulator's
//! NUMERIC check). It lived in `examples/bake_py.rs` and is now here, `pub`, because a
//! configuration restated in two places is a configuration that drifts in one of them -- the
//! failure this crate has already recorded twice (`rope_q32`'s grid became `vec![4, 32]` in one
//! statement of it and 252 of 256 token positions were never written, and it BAKED).
//!
//! ⛔ THE GRID IS PART OF THE CONFIGURATION, NOT A DETAIL. See the `rope_q32` comment below.
//!
//! Nothing here reads a file but the fixture `.py` named in the `KernelSpec`.

use std::collections::HashMap;
use std::path::PathBuf;

use ktir_superdsc::ktir_node::{Elementwise, Program};
use triton_frontend::codegen::{ArgSpec, KernelSpec};
use triton_frontend::semantic::Val;

/// Every configuration name `case` answers to, so a consumer can sweep them rather than
/// restating the list. Order is the table's own.
pub const ALL: &[&str] = &[
    "rmsnorm_granite",
    "rmsnorm_granite_m32",
    "swiglu_mlp_small",
    "swiglu_mlp_flat",
    "swiglu_mlp_granite_flat",
    "swiglu_mlp_tiled_k",
    "swiglu_mlp_granite",
    "swiglu_mlp_granite_tiled_k",
    "rope_q32",
    "rope_kv8",
    "embedding_granite",
    "embedding_granite_bm128",
    "embedding_granite_m32",
    "decoder_layer_one",
    "decoder_layer_one_flat",
    "decoder_two_layers",
    "decoder_two_layers_flat",
    // ⭐ fp8 W8A8, the WEIGHT-QUANTIZED matmul -- scratchy's card-proven chain reached
    // through the arity-3 `matmul_oriented` door (A, W_fp8, w_scale over a view whose
    // `Dtype` is `Fp8E4m3`). `Program::Matmul` is the per-`Program` door, which hands
    // the node's FULL region list, so the 4-parameter kernel reaches the fp8 arm with
    // zero vendored changes. The small twin mirrors `swiglu_mlp_small`'s shape family.
    "matmul_fp8_small",
    // ⭐ RUNG 3 of the address-provenance ladder: the same one-block multiply as `mul`,
    // with the scale a RUNTIME fp32 ARGUMENT instead of a second loaded tensor or a
    // `tl.constexpr`. The measurement twin for the launcher-bound scale registry -- the
    // signature entry is `ArgSpec::Scalar`, which the frontend already lowers to a block
    // arg, so what this row names is where the chain refuses a splat OF an argument.
    "mul_scale_small",
    // ⭐ RUNG 2 IN TWO DIMENSIONS (see the `matmul_tiled` case row): the per-core uniform
    // corner on a 2-D window — the row that names where the PRODUCER stops (the
    // multi-block `tt.dot` refusal in `dot_to_linalg`), so the door's band arm is measured
    // on the elementwise family (`rope_q32`/`rope_kv8`) until that wall moves.
    "matmul_tiled",
    // ⭐ RUNG 4, the gathered CONTRACTION (see the `paged_score_small` case row).
    "paged_score_small",
    // ⭐ PROBE-ONLY (front-b-noise, auditor order 2026-10-26): the on-card noise
    // hash STANDALONE — the sampler's noise section verbatim with `u` and `g`
    // stored as outputs instead of consumed by the draw. 2^20 lanes in ONE
    // whole row (B=1, PAD_V=2^20), the sampler's per-program whole-row width
    // class one power up from gemma-4's 2^19. Rides `Program::Sample`'s door
    // so the probe lowers through the production walk. NOT a production
    // configuration: delete with the probe.
    "hash_noise",
    // ⭐ PROBE-ONLY (front-b-noise, auditor order 2026-10-26, ruling (b)): the
    // INT-BCAST leg — ONE `arith.addi` of a `[1, 512]` dense i32 and a
    // `[1, 1]` Col-broadcast i32, the exact card form the integer door's
    // broadcast admission names as its measurement in flight (see
    // `int_binary`'s doc). B1's probe form at the sampler's own per-row word
    // shape; the verdict is a host bit-for-bit compare of the `[1, 512]` sum.
    // NOT a production configuration: delete with the probe.
    "int_bcast",
    // ⭐ THE PROMPT CHUNK'S KV WRITE, from the card's own kernel (`kernels/` — see the row): a
    // 20-token prompt's 160 index entries, five scatter ops of 32, the first card runs' lead.
    "paged_kv_write_prompt",
    // ⭐ THE PROMPT CHUNK'S ATTENTION, from the card's own kernel: the same 20-token chunk's walk
    // over its one page (see the row).
    "paged_attn_prefill_prompt",
    // ⭐ THE GATHERED MoE at a decode step's one token, from the card's own kernel, at
    // gemma-4-26b-a4b's widths: hidden 2816 in the chunk law's 4 chunks, inter 704, 128 experts,
    // top-8.
    "moe_gathered_decode",
    // ⭐ THE GATHERED MoE over a seven-token prompt chunk at the same widths: every token's entries
    // gathered at once.
    "moe_gathered_prompt",
    // ⭐ THE PERSISTENT MoE over a 64-token prompt chunk, at the same widths: one walk trip an
    // expert.
    "moe_persistent_prompt",
];

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate sits at backends/spyre/crates/triton/triton-ktir-superdsc")
        .to_path_buf()
}

/// A kernel's launch contract, in the same shape `pure_rust_ktir.rs` states it -- so the two
/// cannot drift about what a configuration IS.
pub fn spec(fixture: &str, kernel: &str, ptrs: &[(&str, &str)], ces: &[(&str, Val)]) -> KernelSpec {
    let mut signature = HashMap::new();
    for (k, v) in ptrs {
        signature.insert((*k).to_string(), ArgSpec::parse(v).expect("signature"));
    }
    let mut constexprs = HashMap::new();
    for (k, v) in ces {
        signature.insert(
            (*k).to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert((*k).to_string(), v.clone());
    }
    KernelSpec {
        kernel: kernel.to_string(),
        signature,
        constexprs,
        file: root()
            .join("test-fixtures")
            .join(format!("{fixture}.py"))
            .to_string_lossy()
            .to_string(),
    }
}

/// [`spec`] for one of the card's own kernels (`backends/spyre/kernels/<kernel_file>.py`):
/// the paged step's kernels are the production ones, and a fixture copy would be a second
/// statement of them.
pub fn kernel_spec(
    kernel_file: &str,
    kernel: &str,
    ptrs: &[(&str, &str)],
    ces: &[(&str, Val)],
) -> KernelSpec {
    KernelSpec {
        file: root()
            .ancestors()
            .nth(2)
            .expect("the triton ladder sits in the spyre workspace's crates/")
            .join("kernels")
            .join(format!("{kernel_file}.py"))
            .to_string_lossy()
            .to_string(),
        ..spec(kernel_file, kernel, ptrs, ces)
    }
}

/// `moe_gathered` at gemma-4-26b-a4b's widths over `tokens` tokens: hidden 2816 in the chunk
/// law's 4 chunks, inter 704, 128 experts, top-8 — `tokens · 32` entries over the 32 cores.
fn moe_gathered_case(tokens: i128) -> (KernelSpec, Vec<i64>, Program) {
    // Each of the 4 chunks' `tokens · 8` entries in a block of whole int32 sticks.
    let entries = 4 * ((tokens * 8) as u32).div_ceil(32) * 32;
    (
        kernel_spec(
            "moe",
            "moe_gathered",
            &[
                ("x", "*fp16"),
                ("router_logits", "*fp16"),
                ("gate", "*fp16"),
                ("up", "*fp16"),
                ("down", "*fp16"),
                ("out", "*fp16"),
                ("expert_scale", "*fp16"),
                ("lanes", "*fp16"),
                ("slots", "*fp16"),
                ("spread_g", "*fp16"),
                ("mask_g", "*fp16"),
                ("off_g", "*fp16"),
                ("spread_d", "*fp16"),
                ("mask_d", "*fp16"),
                ("off_d", "*fp16"),
                ("eye_w", "*fp16"),
                ("x_rows", "*i32"),
                ("act_rows", "*i32"),
                ("tok_rows", "*i32"),
                ("ids", "*fp16"),
                ("wts", "*fp16"),
                ("ent_g", "*i32"),
                ("ent_d", "*i32"),
                ("acts", "*fp16"),
                ("xc", "*fp16"),
            ],
            &[
                ("TOKENS", Val::Int(tokens)),
                ("H", Val::Int(2816)),
                ("I", Val::Int(704)),
                ("E", Val::Int(128)),
                ("TOP_K", Val::Int(8)),
                ("CHUNKS", Val::Int(4)),
                ("SLOTS", Val::Int(64)),
                ("ENT", Val::Int(i128::from(entries.div_ceil(64) * 64))),
                ("LOGIT_SCALE", Val::Float(2816f64.powf(-0.5))),
            ],
        ),
        vec![1],
        Program::Moe,
    )
}

/// One configuration: which `.py`, which kernel, the constexprs, the grid, and the node kind.
///
/// The constexprs and grid are the SAME VALUES as `test/experiment1/index.json` and
/// `pure_rust_ktir.rs`'s case table. `Program` is stated, not inferred -- see the crate docs.
pub fn case(name: &str) -> Option<(KernelSpec, Vec<i64>, Program)> {
    Some(match name {
        "rmsnorm_granite" => (
            spec(
                "rmsnorm",
                "rmsnorm_fwd",
                &[
                    ("desc_x", "*fp16"),
                    ("desc_w", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(64)),
                    ("D_MODEL", Val::Int(4096)),
                    ("BLOCK_M", Val::Int(64)),
                    ("EPS", Val::Float(1e-05)),
                    ("INV_D", Val::Float(1.0 / 4096.0)),
                ],
            ),
            vec![1],
            Program::RmsNorm,
        ),
        // THE SAME NORM AT 32 ROWS -- the control for the `mb` FOLD.
        //
        // `rmsnorm_granite` is 64 rows, and 64 rows makes the emitted `mb` axis FOLD by 2 (the fold
        // splits `mb` into chunks of <=32). Measured on card at 64 rows, `rmg`'s mb-broadcast gamma
        // operand is read ROW-INDEXED -- row r fetches gamma's stick r and never advances along the
        // stick axis -- so `out = xn * gamma[r*64 + c%64]` instead of `xn * gamma[c]`. Every other
        // field of that descriptor is identical to granite's own bake (`/work/dump-ktp`), whose norms
        // run at mb<=32 with fold 1, so 32 rows is the ONE configuration that separates "the fold
        // breaks the mb broadcast" from "the mb broadcast is broken at rows>1 regardless of folding".
        // Same D_MODEL, so the stick-major predicate (`cols > 64`) is unchanged and only `mb` moves.
        "rmsnorm_granite_m32" => (
            spec(
                "rmsnorm",
                "rmsnorm_fwd",
                &[
                    ("desc_x", "*fp16"),
                    ("desc_w", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(32)),
                    ("D_MODEL", Val::Int(4096)),
                    ("BLOCK_M", Val::Int(32)),
                    ("EPS", Val::Float(1e-05)),
                    ("INV_D", Val::Float(1.0 / 4096.0)),
                ],
            ),
            vec![1],
            Program::RmsNorm,
        ),
        // SWIGLU AT TWO BLOCKINGS, to separate two problems that look like one.
        //
        // The kernel has two loops: `for n in tl.range(0, D_FF, BLOCK_N)` and, inside it,
        // `for k in tl.range(0, D_MODEL, BLOCK_K)`. Delta 12 of the fixture records that
        // `BLOCK_K == D_MODEL` makes the inner one single-trip and `canonicalize` deletes it.
        // `swiglu_mlp_small` already sets that, so the loop the nested-window guard refuses is
        // the OUTER one -- 4 trips at D_FF=256 / BLOCK_N=64.
        //
        // `_flat` sets BOTH to their full extent, so both loops are single-trip and the program
        // is straight-line. It is a MEASUREMENT, not a proposed fixture: if the refusal moves,
        // the loops were the whole of that blocker; if it does not, they were not.
        "swiglu_mlp_small" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce(128, 256, 64, 128),
            ),
            vec![1],
            Program::Matmul,
        ),
        "swiglu_mlp_flat" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce(128, 256, 256, 128),
            ),
            vec![1],
            Program::Matmul,
        ),
        // GRANITE WIDTH, FLAT. D_FF=12800, so this states a [64, 12800] f16 extent = 1.56 MiB --
        // more than an LX tile. THE POINT IS THAT WE DO NOT MATERIALISE IT: their
        // `WorkPlan::time_tile_for_lx` is the only minter of `TimeTile` and turns "does not fit LX"
        // into a build error, so stating the full extent and letting THEIR tiler slice it is the
        // division of labour their own types describe. This measures whether that actually happens
        // or whether the extent is refused.
        "swiglu_mlp_granite_flat" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce(4096, 12800, 12800, 4096),
            ),
            vec![1],
            Program::Matmul,
        ),
        // SWIGLU AS `pure_rust_ktir.rs` STATES IT -- the BLOCKED forms, kept beside the flat ones
        // so "does un-blocking clear this?" is a question one binary answers twice.
        "swiglu_mlp_tiled_k" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce_m(16, 128, 256, 128, 64),
            ),
            vec![1],
            Program::Matmul,
        ),
        "swiglu_mlp_granite" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce(4096, 12800, 64, 4096),
            ),
            vec![1],
            Program::Matmul,
        ),
        // ⭐⭐ GRANITE WIDTH AT THE BLOCKING WHOSE TILES ACTUALLY FIT A 2 MiB LX, which is the
        // configuration `triton-numeric` gets a NUMBER from. The two above do not: `_flat` refuses
        // at `TensorSplat 1638400 + 1638400 > 2097152` charging a `[64, 12800]` tile and
        // `swiglu_mlp_granite` at `ScfFor 1589248 + 524288 > 2097152` charging a `[64, 4096]` one.
        //
        // ⛔ AND BOTH KNOBS ARE MEASURED, NOT PICKED. Swept with the KTIR executor over zero-filled
        // buffers of the real extents (the LX charge is a function of the tile EXTENTS, so the
        // values are irrelevant to it):
        //
        //   BLOCK_N = 64 is FORCED, by the DOWN-PROJECTION WEIGHT TILE `[D_MODEL, BLOCK_N]` and not
        //   by the activation width. At 128 the charge is `1130496 + 1048576` for a `[4096, 128]`
        //   tile and it refuses at BLOCK_K 2048, 1024 AND 512 -- the same two numbers all three
        //   times, which is what shows the overflow is BLOCK_K-INDEPENDENT. 256 asks for the whole
        //   2097152 B and 320 for 2621440 B. 64 charges 524288 B, and with the `[64, 4096]`
        //   loop-carried `acc` beside it that is 1 MiB of the 2.
        //
        //   BLOCK_K = 2048 is then the LARGEST DIVISOR OF D_MODEL THAT FITS: 4096 refuses (it is
        //   `swiglu_mlp_granite`, above), 2048 / 1024 / 512 all execute. The largest is chosen
        //   deliberately -- it is the FEWEST extra f16 roundings on the gate/up path, i.e. the
        //   blocking that deviates least from the flat one, and `bounds::swiglu` charges the
        //   envelope for every trip so a smaller BLOCK_K would only loosen the gate.
        //
        // ⭐ AND T_k = 2 IS THE SAME TRIP COUNT THE SuperDSC SIDE MEASURED INDEPENDENTLY. Patch
        // `4bff6e74f` ("ONE NODE PER K TRIP", `vendor/PROVENANCE.md`) reports `64x4096x12800` needs
        // T=2 from `plan_k_trips`' own tiler. Two different residency models, the same answer.
        //
        // ⛔ WHAT IT IS NOT: a new kernel. `BLOCK_N`/`BLOCK_K` are TILING knobs of `swiglu_mlp.py`
        // (its delta 12), the computed function is identical, and `gen_numeric_data.py` draws
        // byte-identical bytes for this config and `swiglu_mlp_granite_flat` because
        // `_swiglu_inputs` reads only M/D_MODEL/D_FF.
        //
        // ⛔⛔⛔ AND IT DOES **NOT** BAKE, WHICH IS THE OTHER HALF OF THE MEASUREMENT AND MUST NOT BE
        // READ AS A DEFECT IN EITHER CONSUMER. The two consumers of this kernel want OPPOSITE
        // blockings, and both refusals are about the SAME structural fact from different sides:
        //
        //   * the KTIR EMULATOR has no tiler and runs the program as written against a 2 MiB LX, so
        //     at Granite width it needs the loops to SURVIVE and be MULTI-trip. It refuses `_flat`.
        //   * the SuperDSC WHOLE-FUNCTION DOOR walks the function's TOP LEVEL, so it needs the loops
        //     to be GONE -- `whole_function.rs` refuses an `ktdp.construct_access_tile` window stated
        //     inside an `scf.for` body by name ("A time-tiled program has to be split into one node
        //     per trip, or its windows hoisted"). It refuses every blocked form.
        //
        // MEASURED, and the refusal is BLOCKING-driven and not WIDTH-driven, which is what makes it
        // a structural statement: `KTIR_WHOLE=1 bake_py` gives `swiglu_mlp_flat` ops=5 and
        // `swiglu_mlp_granite_flat` ops=7, while `swiglu_mlp_tiled_k` (128/256!), `swiglu_mlp_granite`
        // and `swiglu_mlp_granite_tiled_k` all REFUSE at `regions` with that identical message.
        //
        // ⭐ AND THE SPLIT IS ALREADY DONE ON THE OTHER SIDE, WHICH IS WHY THIS IS A DIVISION OF
        // LABOUR RATHER THAN A HOLE: `vendor/PROVENANCE.md`'s `4bff6e74f` "ONE NODE PER K TRIP" takes
        // the FLAT Granite program and splits the contraction into T=2 whole matmuls plus explicit
        // adds INSIDE the SuperDSC lowering -- the same trip count this config states in Triton.
        //
        // ⚖️ SO THE NUMERIC NUMBER AND THE dxp NUMBER ARE AT DIFFERENT BLOCKINGS OF ONE KERNEL, AND
        // NEITHER SUBSTITUTES FOR THE OTHER. `dxp_standalone` executes no arithmetic, so a green bake
        // of `_flat` says nothing about its values; the emulator is layout-agnostic, so a green
        // comparison here says nothing about descriptors. What the pair DOES establish is that the
        // FUNCTION `swiglu_mlp.py` computes is right at Granite width, which is a property of the
        // `.py` and not of a blocking -- and that is exactly the claim `_flat` could not make.
        "swiglu_mlp_granite_tiled_k" => (
            spec(
                "swiglu_mlp",
                "swiglu_mlp_fwd",
                SWIGLU,
                &swiglu_ce(4096, 12800, 64, 2048),
            ),
            vec![1],
            Program::Matmul,
        ),
        // ROPE. THE GRID IS ONE WORK ITEM PER TOKEN POSITION -- `vec![N_TOK]` -- and it is ONE
        // DIMENSION, not two.
        //
        // ⛔⛔⛔ IT USED TO BE `vec![4, 32]` / `vec![4, 8]`, AND THAT WAS A SILENT WRONG ANSWER THE
        // MOMENT THE KERNEL BECAME TOKEN-MAJOR. The old kernel took `start_m = program_id(0)` over
        // `N_TOK / BLOCK_M` blocks and `off_h = program_id(1)` over the heads, so a 2-D grid was its
        // launch contract. The token-major kernel reads `pos = tl.program_id(0)` ALONE and puts all
        // `H` heads of a position in one `[H, HALF]` tile, so there is no head axis to launch: with
        // `vec![4, 32]` the head axis became 32 REDUNDANT LAUNCHES of the same work and `pos` only
        // ever reached 0..4 of 256 positions -- 252 positions never written, and it BAKED, because
        // nothing downstream compares a grid against the extent a kernel indexes.
        //
        // `H` still separates the two configurations, but now only through the plane width
        // (`H * HEAD_DIM`), which is exactly what `drive_rope` cross-checks against the output view.
        "rope_q32" => (
            spec("rope", "rope_fwd", ROPE, &rope_ce(32)),
            vec![256],
            Program::Rope,
        ),
        "rope_kv8" => (
            spec("rope", "rope_fwd", ROPE, &rope_ce(8)),
            vec![256],
            Program::Rope,
        ),
        // EMBEDDING. `Program::ScalarMul` is the kind of the one COMPUTE op (`rows * EMB_SCALE`);
        // the gather itself is addressing, and whether this crate has a door for an INDIRECT access
        // tile is what these three measure. BLOCK_M 64 is the Granite launch; the 128 case is the
        // control that isolated the one-stick index tile (`pure_rust_ktir.rs`'s note).
        //
        // ⭐⭐⭐⭐⭐ AND THE TWO GRANITE-WIDTH ONES ARE **EXACT ON CARD**, EACH AS EIGHT OPS. Both bake
        // the SAME descriptor -- `KTIR_WHOLE=1` and the per-`Program` door agree byte-for-byte, and
        // `embedding_granite` and `_bm128` do too, because the emission spans the whole node
        // (`node_rows` = the output view's 256 rows) and BLOCK_M only decides the grid the fold
        // absorbs. That node's index is 256 entries against a 32-entry index STICK, and dxp fills the
        // L3LU IBR with ONE stick transfer -- so `assemble_pointwise_broadcast_gather` CUTS it into one
        // op per stick, each reading index words `[32k, 32k+32)` and writing rows `[32k, 32k+32)` of
        // the output IN PLACE. Card, pod `nickm3-5999dffbdf-t2wcl`, both configurations, all eight
        // row-blocks against the fixture's own `ref_out.bin`:
        //
        //   rows[0:32] .. rows[224:256]   within_2pct_strict = 1.000000   (131072 elements each)
        //   rows[0:256]                   within_2pct_strict = 1.000000   max|err| 0.0625 = the f16 ulp
        //
        // with seven collapsing controls (table staged stick-major 0.000752, output not de-scattered
        // 0.006652, ids staged fp16 0.000751, EMB_SCALE bound 1.0 0.000731, ids REVERSED 0.006532, ids
        // ROTATED by one stick 0.006373, ids reversed WITHIN each stick 0.006518 -- the last two are
        // the cut's own, and they are what prove each leg reads its OWN entry stick).
        //
        // ⛔ BEFORE THE CUT THE ONE-OP FORM WAS A SILENT WRONG ANSWER, which is why the guard stays:
        // every output row `r` held the table row `ids[r mod 32]` names -- rows 0..31 EXACT and the
        // whole `[256, 4096]` at 0.130597 ~= 32/256, with the right rms because a vocabulary's rows are
        // independent `randn` draws. It baked clean, dxp exited 0 and the launch returned rc=0.
        "embedding_granite" => (
            spec(
                "embedding",
                "embedding_fwd",
                EMBEDDING,
                &embedding_ce(256, 64),
            ),
            vec![4],
            Program::ScalarMul,
        ),
        "embedding_granite_bm128" => (
            spec(
                "embedding",
                "embedding_fwd",
                EMBEDDING,
                &embedding_ce(256, 128),
            ),
            vec![2],
            Program::ScalarMul,
        ),
        // ⭐⭐⭐ THE ACCEPTING SIDE, AND THE ONE CONFIGURATION THAT MAKES THE GUARD A GUARD RATHER THAN
        // A WITHDRAWAL. N_TOK = 32 is exactly ONE index stick (`CopyDims::ENTRIES_PER_OP`, the
        // `SenUint32` 32-entry stick), so the descriptor's entries fit the IBR and nothing wraps. Same
        // fixture, same vocabulary, same `EMB_SCALE`, same gather -- the ONLY thing moved is the extent
        // the ceiling is about, which is what makes a pass here attributable.
        //
        // ⛔ AND `BLOCK_M` IS 32 TOO, i.e. grid 1, because the entry count is the NODE's row count and
        // not the block's: a `[32, 4096]` node at BLOCK_M 16 would state 16 entries on its indirect
        // tile and still emit a 32-entry index, so moving BLOCK_M here would measure nothing.
        "embedding_granite_m32" => (
            spec(
                "embedding",
                "embedding_fwd",
                EMBEDDING,
                &embedding_ce(32, 32),
            ),
            vec![1],
            Program::ScalarMul,
        ),
        // THE DECODER BLOCK -- 12 matmuls in one function for one layer, 24 for two, so it is the
        // whole-function door's real case. `Program` is stated only because the signature demands
        // one; `KTIR_WHOLE=1` walks the ops and never reads it.
        //
        // `_flat` sets BLOCK_N = D_FF so the MLP's `for n in tl.range(0, D_FF, BLOCK_N)` is
        // single-trip and `canonicalize` deletes it -- the same measurement `swiglu_mlp_flat` is.
        "decoder_layer_one" => (
            spec(
                "decoder_block",
                "decoder_layer_fwd",
                &dec_ptrs_one(),
                &dec_ce(64),
            ),
            vec![1],
            Program::Matmul,
        ),
        "decoder_layer_one_flat" => (
            spec(
                "decoder_block",
                "decoder_layer_fwd",
                &dec_ptrs_one(),
                &dec_ce(256),
            ),
            vec![1],
            Program::Matmul,
        ),
        "decoder_two_layers" => (
            spec(
                "decoder_block",
                "decoder_two_layers_fwd",
                &dec_ptrs_two(),
                &dec_ce(64),
            ),
            vec![1],
            Program::Matmul,
        ),
        "decoder_two_layers_flat" => (
            spec(
                "decoder_block",
                "decoder_two_layers_fwd",
                &dec_ptrs_two(),
                &dec_ce(256),
            ),
            vec![1],
            Program::Matmul,
        ),
        // ⭐ fp8 W8A8 AT THE SMALL TWIN'S SHAPES -- the whole contract is the four
        // buffers (x f16 [M,K], w PACKED fp8 [N,K], ws f16 [1,N], o f16 [M,N]) and the
        // kernel body's spelled dequant (see the fixture's own delta list). The
        // descriptors block at the swiglu small twin's extents; `BLOCK_K == K` so the
        // contraction is single-tile, which is the whole-kernel contract the fp8 arm of
        // `verify_canonical_matmul_kernel` admits (a K-looped form is a follow-on).
        "matmul_fp8_small" => (
            spec(
                "matmul_fp8",
                "matmul_fp8_fwd",
                &[
                    ("desc_x", "*fp16"),
                    ("desc_w", "*fp8e4nv"),
                    ("desc_ws", "*fp16"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(64)),
                    ("K", Val::Int(128)),
                    // N == BLOCK_N: the single-tile contract (the verifier refuses
                    // `BLOCK_N < N` -- the emitter emits ONE M x N program and discards
                    // the block size, so a multi-block N would be silently collapsed).
                    ("N", Val::Int(128)),
                    ("BLOCK_M", Val::Int(64)),
                    ("BLOCK_K", Val::Int(128)),
                    ("BLOCK_N", Val::Int(128)),
                ],
            ),
            vec![1],
            Program::Matmul,
        ),
        // ⭐ RUNG 3, THE MEASUREMENT. The kernel is `mul` with the second pointer
        // replaced by ONE runtime fp32 scalar (`a * scale`), so the whole case is the
        // scale's provenance: `spec` puts `scale` in the signature as `ArgSpec::Scalar`,
        // which the frontend makes a block arg, and the frontend's `broadcast_pair`
        // splats it to the tile -- a `tt.splat` of a NON-constant, which no fixture
        // before this one ever produced. The chain has since learned to carry that
        // splat all the way to KTIR (a `[1, 1]` view + load beside the `[1024]` ones),
        // and the two doors now ANSWER it differently, which is the measurement: the
        // WHOLE-function door routes the mulf to the scalar-weighted body -- the scale
        // lands in the launcher-bound registry (the 2-byte placement), the rank-1
        // corner (`pid * BLOCK`, the 1-D rung-2 form) resolves as the FLUSH band, and
        // the out-division slices the `[1, 1024]` view 16 × 64, one slice per core
        // (MEASURED: `0_scalarmul_o1`, `numWkSlicesPerDim_` `out: 16`) -- so this row
        // is rung 3's LANDED answer through that door. The PER-OP door still refuses
        // at the pointwise extents law (a `[1, 1]` scale against the output's extent
        // -- the broadcast only the registry can state, which the seeded whole-tensor
        // path cannot express): that refusal is the named, fail-closed before-state
        // this row exists to pin. `Program::Elementwise(Mul)` is stated per the
        // constructor's demand; the whole-function door walks the ops and never
        // reads it.
        "mul_scale_small" => (
            spec(
                "mul_scale",
                "mul_scale_kernel",
                &[("a_ptr", "*fp16"), ("c_ptr", "*fp16"), ("scale", "fp16")],
                &[("n", Val::Int(1024)), ("BLOCK", Val::Int(64))],
            ),
            vec![16],
            Program::Elementwise(Elementwise::Mul),
        ),
        // ⭐ RUNG 2 IN TWO DIMENSIONS. `mul_scale_small` states the per-core uniform
        // corner (`pid * BLOCK`) on a 1-D window; this row states the same rung on a 2-D
        // one -- a tiled matmul whose every window's ROW corner is `pid * BLOCK_M` and
        // whose grid tiles the view exactly (`positions · stride == v_rows`). ⛔ THE ROW
        // NAMES WHERE THE PRODUCER STOPS: `dot_to_linalg` refuses a multi-block `tt.dot`
        // (BM must equal M) long before the door sees the module, so this configuration
        // REFUSES at `make_ktir` by design -- the pinned record of the wall between the
        // band family's elementwise measurement (`rope_q32`, end to end through the
        // whole-function door) and its matmul one. When that wall moves, this row becomes
        // the end-to-end measurement: the door's uniform arm resolves the corner as the
        // band and `matmul_oriented` sweeps `m = out.r_len` = the whole view.
        "matmul_tiled" => (
            spec(
                "matmul_tiled",
                "matmul_tiled_kernel",
                &[("a_ptr", "*fp16"), ("b_ptr", "*fp16"), ("o_ptr", "*fp16")],
                &[
                    ("M", Val::Int(512)),
                    // N == BLOCK_N and K == BLOCK_K: the single-tile contract on the
                    // shared axes (same law as the matmul row above), so the ONLY
                    // per-program term anywhere is the row corner this row exists to
                    // state.
                    ("N", Val::Int(64)),
                    ("K", Val::Int(64)),
                    ("BLOCK_M", Val::Int(64)),
                    ("BLOCK_N", Val::Int(64)),
                    ("BLOCK_K", Val::Int(64)),
                ],
            ),
            // M / BLOCK_M: the grid tiles `a`'s rows exactly, one row band per core.
            vec![8],
            Program::Matmul,
        ),
        // ⭐⭐⭐ RUNG 4 OF THE ADDRESS-PROVENANCE LADDER, THE MEASUREMENT: `q @ gather(k,
        // ids).T` -- a row index read from DEVICE MEMORY, the gathered rows feeding a
        // CONTRACTION. Paged attention's inner step in miniature (the page table chooses
        // the K rows; the score tile contracts them with Q). `embedding.py` covers the
        // gather-reaches-scalarmul half, card-verified through both doors; this row
        // measures the gather-reaches-a-CONTRACTION half. THE V-LEG (SCRATCHY) FORM:
        // `tl.dot(p, v_rows)` with the rows gathered directly and contracted WHERE THEY
        // LIE (row-blocked gathered rows ARE the kernel slot's `[k, n]` residency), no
        // transpose anywhere -- the transposed K leg is refused by `dot_to_linalg`'s
        // paged contract with the arch reason (dxp refuses relayout ops on MPW4), and
        // scratchy's answer to it is the host-presented Kt plane, not a kernel op.
        // K=64 meets BOTH floors: the frontend's own `tl.dot` K>=16 and the vendor matmul
        // emitter's whole-stick K (64 fp16 elements, `assemble_matmul` emits no
        // `coordinateMasking_`); M=8 and HEAD_DIM=64 are the gather's own floors (index
        // vector >= 8, f16 columns >= 16). `Program::Matmul`
        // is stated per the constructor's demand; the whole-function door walks the ops
        // and never reads it.
        "paged_score_small" => (
            spec(
                "paged_score",
                "paged_vmatmul_fwd",
                &[
                    ("desc_p", "*fp16"),
                    ("desc_v", "*fp16"),
                    ("desc_ids", "*i32"),
                    ("desc_o", "*fp16"),
                ],
                &[
                    ("M", Val::Int(8)),
                    ("K", Val::Int(64)),
                    ("V", Val::Int(128)),
                    ("BLOCK_M", Val::Int(8)),
                    ("HEAD_DIM", Val::Int(64)),
                ],
            ),
            vec![1],
            Program::Matmul,
        ),
        // ⭐ PROBE-ONLY (front-b-noise): the noise-hash standalone — see the ALL-list
        // comment. `Program::Sample` rides the sampler's door arm; ONE program, ONE
        // whole row — B=1, PAD_V=2^20 (2^20 lanes in width, not in rows: a B>1 grid
        // mismatches the band/extent laws, see the kernel's docstring). Every
        // constant is a staged table in the kernel's own parameter order: the seed
        // triple + hash constants (7 full-width i32 rows), the lane + fold constants
        // (6 full-width f32 rows), the fp16 FEST-domain clamp cmin (2^-14, full-width
        // fp16 row — the card's log is fp16-only, so the draw narrows for each log
        // and clamps at fp16's smallest normal), then the four outs — u, g
        // ([1,2^20] f32) and ui, gi ([1,2^20] i32, the LegalizeTypes island's
        // fptosi exits). No selection: the walk's Reduce arm cannot lower a wide
        // f32 reduce (the partials law), and the auditor's statistics are
        // host-side reads of u and g.
        // ⭐ spyre-inference's `reshape_and_cache_head_major` writing a 20-token prompt chunk of 8
        // kv heads at head dim 64 into a four-page-per-head pool: 160 index entries, `h · 20 + t`,
        // cut into five scatter ops of 32 for K and for V — the cut a decode step's 8 entries never
        // make. Bind `row_index` raw (int32) and read `k_rows` / `v_rows` back.
        "paged_kv_write_prompt" => (
            kernel_spec(
                "reshape_and_cache_head_major",
                "reshape_and_cache_head_major_kernel",
                &[
                    ("key", "*fp16"),
                    ("value", "*fp16"),
                    ("k_rows", "*fp16"),
                    ("v_rows", "*fp16"),
                    ("row_index", "*i32"),
                ],
                &[
                    ("T", Val::Int(20)),
                    ("NUM_KV_HEADS", Val::Int(8)),
                    ("HEAD_SIZE", Val::Int(64)),
                    ("NUM_ROWS", Val::Int(4 * 8 * 64)),
                ],
            ),
            vec![1],
            Program::PagedKvWrite,
        ),
        // ⭐ spyre-inference's `page_attn_head_major_prefill_kernel` over the same 20-token prompt
        // chunk at granite-3.1-2b's heads (32 query heads over 8 kv heads at head dim 64): its rows
        // gathered by `query_row_index`, its one page read through the page table, the mask
        // stack's causal tile, and the output scattered back by `query_row_index`. One block, so the
        // walk is straight-line.
        "paged_attn_prefill_prompt" => (
            kernel_spec(
                "page_attn_head_major_prefill",
                "page_attn_head_major_prefill_kernel",
                &[
                    ("query", "*fp16"),
                    ("query_row_index", "*i32"),
                    ("k_pages", "*fp16"),
                    ("v_pages", "*fp16"),
                    ("page_index_table", "*i32"),
                    ("mask_stack", "*fp16"),
                    ("out", "*fp16"),
                ],
                &[
                    ("NUM_TOKENS", Val::Int(20)),
                    ("NUM_HEADS", Val::Int(32)),
                    ("NUM_KV_HEADS", Val::Int(8)),
                    ("HEAD_SIZE", Val::Int(64)),
                    ("BLOCK_SIZE", Val::Int(64)),
                    ("NUM_PAGES", Val::Int(4)),
                    ("NUM_BLOCKS", Val::Int(1)),
                    ("PADDED_QUERY_LEN", Val::Int(20)),
                    ("SCALE", Val::Float(0.125)),
                ],
            ),
            vec![1],
            Program::PagedAttn,
        ),
        // `_derive_moe_chunks(2816, 8, 64, 32)` = 4: 44 sticks, and 4 chunks × top-8 = 32 entries
        // spread over the 32 cores.
        "moe_gathered_decode" => moe_gathered_case(1),
        // The prompt ladder's narrowest rung: seven tokens' entries gathered at once.
        "moe_gathered_prompt" => moe_gathered_case(7),
        "moe_persistent_prompt" => (
            kernel_spec(
                "moe",
                "moe_persistent",
                &[
                    ("x", "*fp16"),
                    ("router_logits", "*fp16"),
                    ("gate", "*fp16"),
                    ("up", "*fp16"),
                    ("down", "*fp16"),
                    ("out", "*fp16"),
                    ("expert_scale", "*fp16"),
                    ("lanes", "*fp16"),
                    ("expert_eye", "*fp16"),
                    ("expert_rows", "*i32"),
                ],
                &[
                    ("TOKENS", Val::Int(64)),
                    ("H", Val::Int(2816)),
                    ("I", Val::Int(704)),
                    ("E", Val::Int(128)),
                    ("TOP_K", Val::Int(8)),
                    ("CHUNKS", Val::Int(4)),
                    ("LOGIT_SCALE", Val::Float(2816f64.powf(-0.5))),
                ],
            ),
            vec![1],
            Program::Moe,
        ),
        "hash_noise" => (
            spec(
                "hash_noise_probe",
                "hash_noise_probe",
                &[
                    ("slo_ptr", "*i32"),
                    ("shi_ptr", "*i32"),
                    ("stp_ptr", "*i32"),
                    ("c1_ptr", "*i32"),
                    ("c2_ptr", "*i32"),
                    ("c3_ptr", "*i32"),
                    ("c256_ptr", "*i32"),
                    ("lane_ptr", "*fp32"),
                    ("fm8_ptr", "*fp32"),
                    ("ftop_ptr", "*fp32"),
                    ("fzero_ptr", "*fp32"),
                    ("fhalf_ptr", "*fp32"),
                    ("fm22_ptr", "*fp32"),
                    ("cmin_ptr", "*fp16"),
                    ("u_ptr", "*fp32"),
                    ("g_ptr", "*fp32"),
                    ("ui_ptr", "*i32"),
                    ("gi_ptr", "*i32"),
                ],
                &[("PAD_V", Val::Int(1048576)), ("B", Val::Int(1))],
            ),
            vec![1],
            Program::Sample,
        ),
        // ⭐ THE INT-BCAST PROBE (front-b-noise, ruling (b)): three pointers — `a` the
        // `[1, 512]` dense i32 row, `b` the `[1, 1]` per-row word (the seed word's own
        // shape), `o` the `[1, 512]` i32 sum — one program, one grid slot, no constants
        // (nothing is a splat, so nothing routes to the fp16 scalar-multiply door). The
        // kernel's single `a + b` is the Col-broadcast `addi32toi32` the door's admission
        // measures; PAD_V=512 is the auditor's stated width, B=1 the one-row grid.
        "int_bcast" => (
            spec(
                "int_bcast_probe",
                "int_bcast_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(1))],
            ),
            vec![1],
            Program::Sample,
        ),
        // ⭐ THE INT-MUL-BCAST PROBE (front-b-noise, the wall-5 (B) ruling): the add
        // leg's own shape with the multiply under measurement — `a` the `[1, 512]`
        // dense i32 row, `b` the `[1, 1]` per-row word, `o` the `[1, 512]` i32
        // product, one program, one grid slot, no constants. The kernel's single
        // `a * b` is the Col-broadcast `muli32toi32` the door's `Mul` admission
        // measures (the hash's restaged `[1, 1]` multipliers hc1/hc2/hc3/c256 ride
        // exactly this form); PAD_V=512 the auditor's stated width, B=1 the
        // one-row grid.
        "intmul_bcast" => (
            spec(
                "intmul_bcast_probe",
                "intmul_bcast_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(1))],
            ),
            vec![1],
            Program::Sample,
        ),
        // ⭐ THE INT MULTI-ROW PROBES (front-b-noise, auditor GO 2026-10-27): four cells
        // for attribution, all in the PRODUCTION PID-CORNERED SPELLING — grid `[B]` at
        // B=2, `[1, ·]` blocks, the per-row loads at `[pid, 0]`. The DENSE cells
        // (`[2, 512]` + `[2, 512]`) are the multi-row dense CONTROL (B1 measured
        // `[1, 512]` alone); the COL cells (`[2, 512]` + `[2, 1]`) measure the
        // multi-row `Col` operand mode WALL 9 named — a band-typed rung mints its
        // per-request seed words as `[rows, 1]` against a `[rows, cols]` tile at
        // rows > 1 — for `Add` AND `Mul`, the door's in-flight admission's own
        // measurement. The staged rows and per-row words all DIFFER, so a sprayed
        // word or a wrong stick is a mismatch, never a coincidental pass.
        // NOT production configurations: delete with the probe.
        "intmr_dense_add" => (
            spec(
                "intmr_probe",
                "intmr_dense_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmr_col_add" => (
            spec(
                "intmr_probe",
                "intmr_col_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmr_dense_mul" => (
            spec(
                "intmr_probe",
                "intmr_dense_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmr_col_mul" => (
            spec(
                "intmr_probe",
                "intmr_col_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE INT MB PROBES (front-b-noise wall 10, auditor GO 2026-10-27): the
        // ROW-VECTOR operand mode the 32-row ceiling rung's bake refusal named —
        // the whole-row `[1, PAD_V]` i32 table (the sampler's own `lane` idiom,
        // loaded at `[0, 0]`, program-invariant) against the band-typed
        // `[B, PAD_V]` tile, the hash's `h = lane * hc1 + slo` shape. `Add` and
        // `Mul` at the auditor's width, plus the production-width `[2, 65536]`
        // twins. The Mb flag can only arrive through the band's own derivation
        // (no `linalg.broadcast` exists in-program for a table the shapes
        // already agree on), so these cells measure the derivation AND the door
        // arm together — the exact production path. NOT production
        // configurations: delete with the probe.
        "intmb_add" => (
            spec(
                "intmr_probe",
                "intmb_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmb_mul" => (
            spec(
                "intmr_probe",
                "intmb_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE WIDE TWINS — production PAD_V, the per-core slice width the
        // card-proven b2 fold states (64 sticks per core at {mb:1, out:32}),
        // against the narrow twins' 1 stick per core: decides whether the Mb
        // spray is slice-width-safe exactly as the Col wide twin did at wall 9.
        // NOT production configurations: delete with the probe.
        "intmb_wide_add" => (
            spec(
                "intmr_probe",
                "intmb_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmb_wide_mul" => (
            spec(
                "intmr_probe",
                "intmb_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE MB×COL PROBES — the PRODUCTION form of the hash's multiply:
        // `lane * hc1` has NO dense operand (the whole-row `[1, PAD_V]` table
        // sprays against the per-row `[B, 1]` word), so these measure the two
        // operand modes TOGETHER on top of the dense+Mb cells that isolate
        // the spray. Narrow and production width. NOT production
        // configurations: delete with the probe.
        "intmb_col_add" => (
            spec(
                "intmr_probe",
                "intmb_col_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmb_col_mul" => (
            spec(
                "intmr_probe",
                "intmb_col_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmb_wide_col_add" => (
            spec(
                "intmr_probe",
                "intmb_col_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "intmb_wide_col_mul" => (
            spec(
                "intmr_probe",
                "intmb_col_mul_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ PROBE-ONLY (front-b-noise, auditor order 2026-10-27, ruling (a)): the
        // PRODUCTION NOISE ISLAND at the batched rung's own rows — the sampler's
        // noise-and-score section of `sample_fwd.py` VERBATIM (op for op, staging
        // class for staging class), the selection DROPPED, and the three f32 values
        // the auditor named STORED as outputs: `u` (bit-exact on the host), `g` (the
        // Gumbel draw) and `score`, each closed through its own `fptosi` exit
        // (`hash_noise`'s own island law). At granite-3.1-2b's REAL geometry —
        // PAD_V 65536, the vocab the pad law bounds at 49155. The `b2` row is the
        // intmr-proven width (the multi-row Col admission's own cell geometry); the
        // `b8` row is the batched defect geometry — the rows whose ten uniform
        // `[B, 1]` tables read ZERO at their stick heads before the `d99c3d750f`
        // fix, collapsing the noise to a lane-constant and the pick onto the
        // argmax. (NO `b1` row: at B=1 the `[B, 1]` views are `[1, 1]`, which this
        // door sizes as a 2 B launcher-bound scalar — the solo case is the chat
        // leg's own seat readback, not this probe's.) Reads `g` and `score` OFF THE
        // CARD per row and lane. NOT production configurations: delete with the
        // probe.
        "sample_noise_b2" => (
            spec(
                "sample_noise_probe",
                "sample_noise_probe",
                &[
                    ("logits_ptr", "*fp16"),
                    ("slo_ptr", "*i32"),
                    ("shi_ptr", "*i32"),
                    ("stp_ptr", "*i32"),
                    ("sgate_ptr", "*i32"),
                    ("invt_ptr", "*fp32"),
                    ("ones_ptr", "*fp32"),
                    ("padoff_ptr", "*fp32"),
                    ("hc1_ptr", "*i32"),
                    ("hc2_ptr", "*i32"),
                    ("hc3_ptr", "*i32"),
                    ("c256_ptr", "*i32"),
                    ("lane_ptr", "*fp32"),
                    ("fm8_ptr", "*fp32"),
                    ("ftop_ptr", "*fp32"),
                    ("fzero_ptr", "*fp32"),
                    ("fhalf_ptr", "*fp32"),
                    ("fm22_ptr", "*fp32"),
                    ("cmin_ptr", "*fp16"),
                    ("u_ptr", "*fp32"),
                    ("g_ptr", "*fp32"),
                    ("score_ptr", "*fp32"),
                    ("ui_ptr", "*i32"),
                    ("gi_ptr", "*i32"),
                    ("si_ptr", "*i32"),
                ],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        "sample_noise_b8" => (
            spec(
                "sample_noise_probe",
                "sample_noise_probe",
                &[
                    ("logits_ptr", "*fp16"),
                    ("slo_ptr", "*i32"),
                    ("shi_ptr", "*i32"),
                    ("stp_ptr", "*i32"),
                    ("sgate_ptr", "*i32"),
                    ("invt_ptr", "*fp32"),
                    ("ones_ptr", "*fp32"),
                    ("padoff_ptr", "*fp32"),
                    ("hc1_ptr", "*i32"),
                    ("hc2_ptr", "*i32"),
                    ("hc3_ptr", "*i32"),
                    ("c256_ptr", "*i32"),
                    ("lane_ptr", "*fp32"),
                    ("fm8_ptr", "*fp32"),
                    ("ftop_ptr", "*fp32"),
                    ("fzero_ptr", "*fp32"),
                    ("fhalf_ptr", "*fp32"),
                    ("fm22_ptr", "*fp32"),
                    ("cmin_ptr", "*fp16"),
                    ("u_ptr", "*fp32"),
                    ("g_ptr", "*fp32"),
                    ("score_ptr", "*fp32"),
                    ("ui_ptr", "*i32"),
                    ("gi_ptr", "*i32"),
                    ("si_ptr", "*i32"),
                ],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(8))],
            ),
            vec![8],
            Program::Sample,
        ),
        // ⭐ THE FP32 TWIN of `intmr_col_add` (wall-9 emission diff, auditor order
        // 2026-10-27): the same shapes and pid-cornered spelling, fp32 alone differs —
        // `invt`'s own production class, the Col addressing the auditor states is
        // card-proven at rows > 1. NOT a production configuration: delete with the probe.
        "intmr_f32col_add" => (
            spec(
                "intmr_probe",
                "intmr_f32col_add_probe",
                &[("a_ptr", "*fp32"), ("b_ptr", "*fp32"), ("o_ptr", "*fp32")],
                &[("PAD_V", Val::Int(512)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE WIDE TWIN (wall-9 width leg, auditor order 2026-10-27T02:5xZ): the
        // same kernel at PRODUCTION WIDTH — PAD_V 65536, 2048 out-sticks, the fold
        // the card-proven b2 equality states ({mb:1, out:32}, 64 sticks per core)
        // against the narrow twin's 1 stick per core. The re-leg refuted the
        // both-split diagnosis (the fold moved, the card output did not), and the
        // field-by-field descriptor diff leaves PER-CORE SLICE WIDTH as the only
        // variable: this cell decides whether the Col defect is narrow-slice only
        // (production safe) or the equality passes by luck (urgent). NOT a
        // production configuration: delete with the probe.
        "intmr_f32wide_add" => (
            spec(
                "intmr_probe",
                "intmr_f32col_add_probe",
                &[("a_ptr", "*fp32"), ("b_ptr", "*fp32"), ("o_ptr", "*fp32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE REDUCE-CHAIN TWIN (wall-9, auditor order after the wide leg
        // failed identically): the sampler's own `max → expand_dims → add`
        // chain at production width — the reduce's [2,1] output is DEVICE-
        // written and consumed as the add's Col operand, the exact form of
        // `max_o17` → `equal_o18` in the batched greedy bundle. Decides whether
        // the device-written Col read is self-consistent (the greedy's safety)
        // or row-blind like the host-staged twin (the equality passes by luck —
        // urgent). NOT a production configuration: delete with the probe.
        "intmr_f32maxadd" => (
            spec(
                "intmr_probe",
                "intmr_f32maxadd_probe",
                &[("a_ptr", "*fp32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(65536)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        // ⭐ THE α CELL BASE (front-b-noise convert-door wall, auditor order
        // 2026-10-27): a dense i32 add at `[2, 32]` — ONE STICK PER ROW — baked
        // only as the GEOMETRY base for the card cell that decides the
        // convert door's device law. The baked SDSC is mutated OFF-TREE (the
        // kit's alpha_cell.py, the B1 `i2f_g1` recipe verbatim) to
        // `int32tofp32` unary with Tensor2 at IEEE_FP32, asking the DEVICE
        // whether a 32-ELEMENT slab per row is scheduler-legal — the tension
        // convert_opspec's own comment states (a whole stick of the WIDER
        // format = 32 elems for the i32→f32 pair) against its hardcoded
        // 64-elem `StickExtent::<Fp16>` basis (reduce.rs:41-44's scheduler
        // citation). The kernel is the dense add verbatim — the door CANNOT
        // bake the convert at this width (that refusal IS the wall), so the
        // base bakes the add and the mutation swaps only the op. NOT a
        // production configuration: delete with the probe.
        "intmr_alpha_base" => (
            spec(
                "intmr_probe",
                "intmr_dense_add_probe",
                &[("a_ptr", "*i32"), ("b_ptr", "*i32"), ("o_ptr", "*i32")],
                &[("PAD_V", Val::Int(32)), ("B", Val::Int(2))],
            ),
            vec![2],
            Program::Sample,
        ),
        _ => return None,
    })
}

const SWIGLU: &[(&str, &str)] = &[
    ("desc_x", "*fp16"),
    ("desc_wg", "*fp16"),
    ("desc_wu", "*fp16"),
    ("desc_wd", "*fp16"),
    ("desc_o", "*fp16"),
];

/// SwiGLU's constexprs. `block_n`/`block_k` are explicit because they are the knob under test.
fn swiglu_ce(d_model: i128, d_ff: i128, block_n: i128, block_k: i128) -> Vec<(&'static str, Val)> {
    swiglu_ce_m(64, d_model, d_ff, block_n, block_k)
}

/// [`swiglu_ce`] with the row count stated too -- the debug twin's knob for staying under the
/// matmul util floor (`M × n_dev × k ≥ 2²⁰` bumps a narrow output's sticks).
fn swiglu_ce_m(
    m: i128,
    d_model: i128,
    d_ff: i128,
    block_n: i128,
    block_k: i128,
) -> Vec<(&'static str, Val)> {
    vec![
        ("M", Val::Int(m)),
        ("D_MODEL", Val::Int(d_model)),
        ("D_FF", Val::Int(d_ff)),
        ("BLOCK_M", Val::Int(m)),
        ("BLOCK_N", Val::Int(block_n)),
        ("BLOCK_K", Val::Int(block_k)),
    ]
}

const ROPE: &[(&str, &str)] = &[
    ("desc_x", "*fp16"),
    ("desc_cos", "*fp16"),
    ("desc_sin", "*fp16"),
    ("desc_o", "*fp16"),
];

/// RoPE's constexprs at head count `h` -- Granite-3.3 8B's head_dim 128, so `HALF` is one f16
/// stick.
///
/// NO `BLOCK_M`, and its absence is the token-major kernel's contract rather than an omission:
/// a work item is ONE POSITION and its tile is `[H, HALF]`, so there is no row-block size left to
/// choose. `rope_fwd`'s parameter list is `H, N_TOK, HEAD_DIM, HALF` and nothing else. An extra
/// constexpr would be silently ignored by the front end, which is exactly why it is not passed --
/// a spec that states a knob the kernel does not have is a spec a reader cannot trust.
fn rope_ce(h: i128) -> Vec<(&'static str, Val)> {
    vec![
        ("H", Val::Int(h)),
        ("N_TOK", Val::Int(256)),
        ("HEAD_DIM", Val::Int(128)),
        ("HALF", Val::Int(64)),
    ]
}

const EMBEDDING: &[(&str, &str)] = &[
    ("desc_ids", "*i32"),
    ("desc_table", "*fp16"),
    ("desc_o", "*fp16"),
];

/// The embedding's constexprs at token count `n_tok` and block height `block_m`. Granite's own
/// vocabulary extent (49159, NOT a multiple of 64 -- embedding.py delta 3) and hidden size, from
/// `pure_rust_ktir.rs`.
///
/// ⭐ `n_tok` IS A KNOB BECAUSE THE GATHER'S INDEX HAS A CEILING, and it is the ONE extent that moves
/// the entry count. The emitted descriptor spans the whole node, so its entries are `N_TOK` (one per
/// gathered row) whatever `BLOCK_M` is -- see the `_m32` configuration.
fn embedding_ce(n_tok: i128, block_m: i128) -> Vec<(&'static str, Val)> {
    vec![
        ("N_TOK", Val::Int(n_tok)),
        ("V", Val::Int(49159)),
        ("D_MODEL", Val::Int(4096)),
        ("BLOCK_M", Val::Int(block_m)),
        ("EMB_SCALE", Val::Float(12.0)),
    ]
}

/// The decoder block's constexprs -- `pure_rust_ktir.rs`'s `dec_ce` with BLOCK_N as the knob,
/// because BLOCK_N == D_FF is what makes the MLP's one loop single-trip.
fn dec_ce(block_n: i128) -> Vec<(&'static str, Val)> {
    vec![
        ("M", Val::Int(64)),
        ("D_MODEL", Val::Int(128)),
        ("D_FF", Val::Int(256)),
        ("BLOCK_N", Val::Int(block_n)),
        ("HALF", Val::Int(64)),
        ("EPS", Val::Float(1e-05)),
        ("INV_D", Val::Float(1.0 / 128.0)),
        ("QK_SCALE", Val::Float(0.011271055)), // 0.0078125 * 1.44269504, folded (Python's literal, bit-identical; do NOT substitute std's LOG2_E — its f64 spelling differs)
        ("RM", Val::Float(0.22)),
    ]
}

fn dec_ptrs(names: &[&'static str]) -> Vec<(&'static str, &'static str)> {
    names.iter().map(|p| (*p, "*fp16")).collect()
}

/// One decoder layer's pointer list, in `decoder_layer_fwd`'s own parameter order.
fn dec_ptrs_one() -> Vec<(&'static str, &'static str)> {
    dec_ptrs(&[
        "desc_x",
        "desc_o",
        "desc_n1",
        "desc_wq",
        "desc_wk",
        "desc_wv",
        "desc_wo",
        "desc_mask",
        "desc_cos",
        "desc_sin",
        "desc_n2",
        "desc_wg",
        "desc_wu",
        "desc_wd",
    ])
}

/// Two layers' pointer list, in `decoder_two_layers_fwd`'s own parameter order.
fn dec_ptrs_two() -> Vec<(&'static str, &'static str)> {
    dec_ptrs(&[
        "desc_x",
        "desc_o",
        "desc_n1a",
        "desc_wqa",
        "desc_wka",
        "desc_wva",
        "desc_woa",
        "desc_n2a",
        "desc_wga",
        "desc_wua",
        "desc_wda",
        "desc_n1b",
        "desc_wqb",
        "desc_wkb",
        "desc_wvb",
        "desc_wob",
        "desc_n2b",
        "desc_wgb",
        "desc_wub",
        "desc_wdb",
        "desc_mask",
        "desc_cos",
        "desc_sin",
    ])
}

#[cfg(test)]
mod tests {
    /// `ALL` AND `case` MUST AGREE, or a sweep silently covers less than its name. The forward
    /// direction (every name resolves) catches a typo in the list; there is no mechanical reverse
    /// direction -- `case` is a `match` and Rust cannot enumerate its arms -- so the list's
    /// completeness is asserted by COUNT, which fails the moment an arm is added without the name.
    #[test]
    fn every_name_in_all_resolves() {
        for name in super::ALL {
            assert!(
                super::case(name).is_some(),
                "`{name}` is in ALL but `case` has no arm"
            );
        }
        assert_eq!(
            super::ALL.len(),
            28,
            "a configuration was added or removed: update ALL (and the module title) deliberately"
        );
    }

    /// A name that is NOT a configuration comes back `None` rather than resolving to a neighbour.
    /// The `_ => return None` arm is the fail-closed edge every consumer relies on to tell
    /// "no such config" from "this config refused".
    #[test]
    fn an_unknown_name_is_none() {
        assert!(super::case("rmsnorm").is_none());
        assert!(super::case("").is_none());
        assert!(super::case("decoder_layer_one_FLAT").is_none());
    }

    /// THE FIXTURE A CONFIGURATION NAMES MUST EXIST ON DISK. `spec` builds the path from
    /// `CARGO_MANIFEST_DIR` and nothing reads it until `codegen::compile` does, so a moved or
    /// renamed fixture surfaces as a compile refusal three legs downstream. Checked here instead.
    #[test]
    fn every_configuration_names_a_fixture_that_exists() {
        for name in super::ALL {
            let (spec, grid, _) = super::case(name).expect("a name from ALL");
            assert!(
                std::path::Path::new(&spec.file).is_file(),
                "`{name}` names `{}`, which is not a file",
                spec.file
            );
            assert!(!grid.is_empty(), "`{name}` has an empty grid");
            assert!(
                grid.iter().all(|&e| e > 0),
                "`{name}` has a non-positive grid extent"
            );
        }
    }
}
