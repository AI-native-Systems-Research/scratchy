// SPDX-License-Identifier: Apache-2.0
//! The 26b router's fingerprint rows follow the CONFIG, not a default.
//!
//! The router's load reads `router.proj` at its role's storage — the same
//! storage the fingerprint's packed-width table is built from — so a variant
//! whose merged config leaves the router dense (the fp8 26b's drift file lists
//! `router.proj` in the checkpoint-style `ignore`) lists NO packed row for it
//! and emits NO positive sniff, while the MLX variant keeps its `router.proj` row at the
//! drift-declared 8 bits over the 4-bit section default. The fabrication
//! this replaces (an `unwrap_or(8)` width for every layout) put a row in
//! the fp8 variant's width table that demanded `.scales` from checkpoints
//! shipping a dense bf16 router — the only cached 26b FP8 weights among
//! them — and try_load refused them all ("no compiled model variant
//! matches this checkpoint").
//!
//! This pins the WIRING end-to-end — config + preset + per-(stem, preset)
//! overrides merged, forward-expanded, emitted — by reading the emission
//! this very build produced (the build script writes
//! `$OUT_DIR/gemma4_moe.rs`, which `src/arch/gemma4_moe.rs` includes). Each leg asserts
//! only the variant modules this build actually carries, but at least one
//! 26b variant must be present: a build selecting the stem with every variant
//! missing is a build bug, not a skip.
#![cfg(selected_model = "gemma4-moe/gemma-4-26b-a4b-it")]

/// The `gemma4_moe.rs` emission this build produced.
fn emission() -> String {
    std::fs::read_to_string(concat!(env!("OUT_DIR"), "/gemma4_moe.rs"))
        .expect("the build script writes $OUT_DIR/gemma4_moe.rs")
}

/// One variant module's body: from its `pub mod <name> {` to the next variant's
/// (the emission is a flat list of variant modules, each holding its own
/// `__`-prefixed modules — `__stored`, `__dims`, `__weights` — which are part of
/// its body; the trailing `{` keeps `gemma_4_26b_a4b_it` from matching its
/// preset-suffixed siblings). `None` when this build's quant scope left the
/// variant out.
fn variant_module<'a>(src: &'a str, variant: &str) -> Option<&'a str> {
    let head = format!("pub mod {variant} {{");
    let start = src.find(&head)? + head.len();
    let body = &src[start..];
    let next = (body.match_indices("pub mod "))
        .find(|(at, m)| !body[at + m.len()..].starts_with("__"))
        .map(|(at, _)| at);
    Some(&body[..next.unwrap_or(body.len())])
}

#[test]
fn router_packed_rows_follow_the_config_not_a_default() {
    let src = emission();

    // The fp8 variant (quant/fp8-dynamic-per-channel in scope): the drift
    // file's `ignore` leaves the router dense, so NO packed-width table at all —
    // neither the `__PACKED_ROWS` const nor the `ships_packed_row` sniff
    // may appear anywhere in the module.
    if let Some(fp8) = variant_module(&src, "gemma_4_26b_a4b_it_fp8_dynamic_per_channel") {
        assert!(
            !fp8.contains("__PACKED_ROWS"),
            "the fp8 26b variant lists packed rows but its config leaves every \
             packed role dense — a fabricated row demands `.scales` the \
             checkpoint never ships"
        );
        assert!(
            !fp8.contains("ships_packed_row"),
            "the fp8 26b variant emits the packed positive sniff with no packed \
             rows to sniff"
        );
    }

    // The MLX variant (quant/mlx-affine-b4-g64 in scope): the router stays
    // affine at the drift-declared width — the width table keeps the
    // `router.proj` row the loader dequantizes at, 8 bits over the 4-bit
    // section default, group 64.
    if let Some(mlx) = variant_module(&src, "gemma_4_26b_a4b_it_mlx_affine_b4_g64") {
        assert!(
            mlx.contains("__PACKED_ROWS"),
            "the MLX 26b variant lost its packed-width table"
        );
        assert!(
            mlx.contains("router.proj\""),
            "the MLX 26b variant's packed-width table dropped the router.proj row"
        );
        // The row itself, `PackedRow { stem: "…router.proj", .., code_bits: 8, .., group: 64 }`,
        // matched on whitespace-collapsed tokens so pretty-printing cannot
        // dodge it. A resolver that misses the drift file's
        // `overrides` answers the scheme default (4) here — the
        // emission-level form of the #202 disagreement.
        let toks: Vec<&str> = mlx.split_whitespace().collect();
        let row = toks
            .iter()
            .position(|t| *t == "\"language_model.model.layers.*.router.proj\"")
            .unwrap_or_else(|| panic!("no router.proj row literal in the MLX module"));
        // A field of that row: the token two past its name (`name : value`).
        let field = |name: &str| {
            let at = (toks[row..].iter().position(|t| *t == name))
                .unwrap_or_else(|| panic!("the router.proj row has no `{name}`"));
            toks[row + at + 2]
        };
        assert_eq!(
            field("code_bits"),
            "8",
            "the MLX router row's bits must be the drift-declared 8, not the section default"
        );
        assert_eq!(
            field("group"),
            "64",
            "the MLX router row's group must be the section's 64"
        );
        // And the load call carries the same pair: the router dequant width
        // and the fingerprint row read ONE resolution — its codes 8-bit, its
        // scales one per 64.
        let collapsed = toks.join(" ");
        let load = collapsed
            .split("\"router.proj\" ) ,")
            .nth(1)
            .unwrap_or_else(|| panic!("no router.proj load in the MLX module"));
        let (codes, rest) = load
            .split_once("suffix : \"scales\"")
            .unwrap_or_else(|| panic!("the router.proj load reads no scales"));
        assert!(
            codes.contains("Number :: Uint ( 8u8 )"),
            "the MLX router load must dequant 8-bit codes: {codes}"
        );
        assert!(
            rest.contains("block : [ Some ( 1 ) , Some ( 64 ) ]"),
            "the MLX router load must read one scale per 64"
        );
    }

    // The default (no-preset) variant: a verbatim bf16 model has no packed
    // roles at all — the router's formerly-fabricated row is gone here too.
    if let Some(dense) = variant_module(&src, "gemma_4_26b_a4b_it") {
        assert!(
            !dense.contains("__PACKED_ROWS"),
            "the unquantized 26b variant lists packed rows — verbatim bf16 has \
             none, so any row is fabricated"
        );
    }

    // At least one 26b variant must be in the emission: the stem feature is
    // on, so a build with every variant missing is a build bug, not a skip.
    assert!(
        variant_module(&src, "gemma_4_26b_a4b_it_fp8_dynamic_per_channel").is_some()
            || variant_module(&src, "gemma_4_26b_a4b_it_mlx_affine_b4_g64").is_some()
            || variant_module(&src, "gemma_4_26b_a4b_it").is_some(),
        "no gemma-4-26b-a4b-it variant module in the emission — the stem \
         feature is on, so the build dropped every variant"
    );
}
