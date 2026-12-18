// SPDX-License-Identifier: Apache-2.0
//! The shared pipeline driven through metal's emitter, on checked-in models.

use scratchy_forward_compiler_macro::Scope;
use scratchy_forward_compiler_macro::config::{ModelParams, load_arch_json, load_dir};
use scratchy_forward_compiler_macro::quantization::Storage;
use scratchy_forward_compiler_macro::target::TargetEmitter;
use scratchy_target_metal_compiler::Metal;
use std::path::PathBuf;

/// The repo root, from this crate's manifest dir.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../..")
        .canonicalize()
        .unwrap()
}

/// Metal lowers a preset by its rows: one whose storages are each MLX-affine (its gemm and expert
/// row) or MXFP4 (its expert row), and none stating a storage no row of its computes (fp8, alone
/// or beside affine ones).
#[test]
fn metal_lowers_a_preset_whose_storages_its_rows_compute() {
    let at = |name: &str, params: &[(&str, u32)]| {
        let params = (params.iter()).map(|&(k, v)| (k.to_string(), v)).collect();
        Storage::instantiate(name, params).expect("a storage of schemes.json")
    };
    let affine = |bits, group| at("mlx-affine", &[("bits", bits), ("group_size", group)]);
    let fp8 = at("fp8-per-channel-dynamic", &[]);
    assert!(Metal.lowers_preset(&[affine(4, 64), affine(8, 64)]));
    assert!(Metal.lowers_preset(&[affine(2, 32), affine(3, 128)]));
    assert!(Metal.lowers_preset(&[at("mlx-mxfp4", &[])]));
    assert!(!Metal.lowers_preset(std::slice::from_ref(&fp8)));
    assert!(!Metal.lowers_preset(&[affine(4, 64), fp8]));
    assert!(!Metal.lowers_preset(&[at("fp8-block-128x128-dynamic", &[])]));
}

/// `qwen3.py` drives the full parse → classify → shape → CFG → unroll → schedule → codegen chain
/// to a NON-EMPTY, complete metal emission, without pinning bytes. Numerical equivalence of the
/// emission is covered by the metal models crate's `qwen3_py_parity` e2e gate. The scope names
/// the one model the test means — the emission cannot be empty by accident, so no non-vacuity
/// guard is needed (nor an env var hand-set into the invocation).
#[test]
fn python_costume_emits_the_qwen3_tape() {
    let root = root();
    let arch = "qwen3";
    let configs_dir = root.join("crates/models/arch/configs").join(arch);

    let py_text = std::fs::read_to_string(root.join("crates/models/arch/dsl/qwen3.py")).unwrap();
    let py_carrier =
        scratchy_forward_compiler_macro::parse_python_file(&py_text).expect("python parse");
    let py_tokens = scratchy_forward_compiler_macro::compile_carrier(
        py_carrier,
        &configs_dir,
        None,
        &Scope::stems(&[("qwen3", "qwen3-0.6b")]),
        &Metal,
    )
    .expect("python-costume pipeline");

    let mut py_rendered = String::with_capacity(1 << 20);
    scratchy_forward_compiler_macro::render_tokens(py_tokens, &mut py_rendered);

    // The emission must be COMPLETE, not just big: the flip pinned per-bucket tape symbols + the
    // load/forward entry points. Check the shape, not the bytes — byte-pinning every codegen
    // change would force regenerating a ~67k-line fixture with no extra correctness signal over
    // the numeric e2e gate.
    for marker in [
        "FORWARD_TABLE",
        "fn load",
        "fn forward",
        "q_proj",
        "rope",
        "lm_head",
    ] {
        assert!(
            py_rendered.contains(marker),
            "qwen3 emission lacks `{marker}` — the pipeline emitted an incomplete tape"
        );
    }
}

/// Metal lowers the MLX affine presets alone: a build of every config of an arch with
/// every preset forwarded loads each base's variants exactly `<base>-<preset>` for those presets —
/// a selected preset replaces the dense variant, it doesn't add to it.
#[test]
fn metal_lowers_the_mlx_affine_presets_only() {
    let metal = Metal;
    for (arch, presets) in [
        (
            "llama",
            &["mlx-affine-b4-g64", "mlx-affine-b4-g64-qembed"][..],
        ),
        (
            "qwen2",
            &["mlx-affine-b4-g64", "mlx-affine-b4-g64-qembed"][..],
        ),
    ] {
        let dir = root().join("crates/models/arch/configs").join(arch);
        let spec = load_arch_json(&dir).unwrap_or_else(|e| panic!("{arch} arch.json: {e}"));
        let dense = load_dir(
            &dir,
            &spec,
            &Scope::all().with_quants(Vec::<String>::new()),
            &metal,
        )
        .unwrap_or_else(|e| panic!("load {arch} dense: {e}"));
        let quantized = load_dir(&dir, &spec, &Scope::all(), &metal)
            .unwrap_or_else(|e| panic!("load {arch} with every preset: {e}"));
        let mut want: Vec<String> = (dense.iter())
            .flat_map(|b| {
                presets
                    .iter()
                    .map(move |p| format!("{}-{p}", b.source_stem))
            })
            .collect();
        want.sort();
        let mut got: Vec<String> = quantized.iter().map(|c| c.source_stem.clone()).collect();
        got.sort();
        assert_eq!(got, want, "{arch}: every base × every preset metal lowers");
    }
}

/// A selected preset Metal does not lower leaves every base it applies to dense, and each tracks
/// the preset's fragment: its storages decided that, so an edit to it rebuilds the base.
#[test]
fn a_preset_metal_does_not_lower_is_tracked_by_the_dense_bases() {
    let dir = root().join("crates/models/arch/configs/llama");
    let spec = load_arch_json(&dir).unwrap_or_else(|e| panic!("llama arch.json: {e}"));
    let dense = load_dir(
        &dir,
        &spec,
        &Scope::all().with_quants(Vec::<String>::new()),
        &Metal,
    )
    .unwrap_or_else(|e| panic!("load llama dense: {e}"));
    let fp8 = "fp8-dynamic-per-tensor";
    let scoped = load_dir(
        &dir,
        &spec,
        &Scope::all().with_quants(vec![fp8.to_string()]),
        &Metal,
    )
    .unwrap_or_else(|e| panic!("load llama with {fp8}: {e}"));
    let stems = |models: &[ModelParams]| -> Vec<String> {
        models.iter().map(|m| m.source_stem.clone()).collect()
    };
    assert_eq!(
        stems(&scoped),
        stems(&dense),
        "{fp8} leaves llama dense on metal"
    );
    let fragment = root().join(format!("crates/models/quantization/presets/{fp8}.json"));
    for model in &scoped {
        let tracked = (model.extra_tracked_paths.iter()).map(|p| p.canonicalize().unwrap());
        assert!(
            tracked.collect::<Vec<_>>().contains(&fragment),
            "{} does not track {}",
            model.source_stem,
            fragment.display()
        );
    }
}

/// A model's forward writes the multimodal splice's destination rows exactly when a tape of it
/// binds them, and its input set holds room for them then alone: a Qwen2.5-VL vision tower — no
/// splice — writes none (its set sized none, its forward once wrote them anyway, and every image
/// request failed), and a text decoder, whose embedding the splice follows, writes them every
/// forward.
#[test]
fn a_forward_writes_the_splice_rows_only_where_its_tapes_read_them() {
    let root = root();
    let emit = |arch: &str, dsl: &str, stem: &str| {
        let py = std::fs::read_to_string(root.join("crates/models/arch/dsl").join(dsl)).unwrap();
        let carrier = scratchy_forward_compiler_macro::parse_python_file(&py).expect("parse");
        let tokens = scratchy_forward_compiler_macro::compile_carrier(
            carrier,
            &root.join("crates/models/arch/configs").join(arch),
            None,
            &Scope::stems(&[(arch, stem)]),
            &Metal,
        )
        .unwrap_or_else(|e| panic!("{arch}/{stem}: {e}"));
        let mut rendered = String::with_capacity(1 << 20);
        scratchy_forward_compiler_macro::render_tokens(tokens, &mut rendered);
        rendered.split_whitespace().collect::<String>()
    };
    let writes = |emission: &str| emission.contains("interpreter::metal::MmDstRows{");
    let tower = emit(
        "qwen2-5-vl",
        "qwen2-5-vl.py",
        "qwen2.5-vl-3b-instruct-parity-tiny",
    );
    assert!(
        tower.contains("ForwardInputs{"),
        "the tower emits a forward"
    );
    assert!(!writes(&tower), "a vision tower writes no splice rows");
    let decoder = emit("qwen2", "qwen2.py", "qwen2-7b-parity-tiny");
    assert!(writes(&decoder), "a decoder writes its splice's rows");
}
