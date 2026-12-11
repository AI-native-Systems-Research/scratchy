// SPDX-License-Identifier: Apache-2.0
// `tiled_matmul_trips_do_not_alias_and_advance` drives a real bake; under `spyre-lower` without
// `spyre-hw` that bake lowers every group and compiles none (`superdsc_bake::global()` is `None` by
// feature), so the PLAN it inspects is built with no device compiler on the host:
//
//     cargo test -p scratchy-target-spyre --features spyre-lower --test superdsc_time_tile
//
//! LX-fit TIME-TILING (coarse_tile) gate for the typed SuperDSC IR.
//!
//! Pins the **TimeTile** / **TiledStickExtent** / **SymbolicWhenTiled** witnesses:
//!   (i)   an FFN-sized matmul gets `time_tile Some` with `out_per_time` a whole
//!         multiple of 64 and the per-time per-core resident ≤ `USABLE_LX_BYTES`;
//!   (ii)  the known bmm (384×384×64 batch16, 576 KiB) fits LX in one trip
//!         (time = 1, no TimeTile);
//!   (iii) an impossibly-large matmul (won't fit even tiled to single sticks) is a
//!         Rust `Err` — the `cargo build` failure that replaces on-card
//!         DtException 1535;
//!   (iv)  a tiled op's `bundle.mlir` carries `scf.for` + `affine.apply` +
//!         `isStartAddrSymbolic_:1`, and a time=1 op's `bundle.mlir` is byte-
//!         identical to the historical flat form.
//!
//! Lives in `tests/` (a separate binary using only the public API) so it does
//! not co-compile the crate's feature-gated inline `cpu_golden` test modules,
//! which do not build on a plain `cargo test` here.

use ktir_superdsc::emit;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulCounts;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulDims;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::MatmulHandles;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::RowIsland;
use ktir_superdsc::ir::bridge::tiled_op_sdsc_op::{assemble_reduce, assemble_rmsnorm};
use ktir_superdsc::sdsc_abstract::{KernelTag, Stk};
use ktir_superdsc::superdsc_opspec::{
    Allocation, DataFormat, Df, FP16_BYTES, Fp16, ItDim, OpFunc, Role, Scale, TensorArg,
    TensorArgDecl, USABLE_LX_BYTES, WorkPlan,
};
use scratchy_subtile::extent::Dims;
use scratchy_target_spyre::lower_subtile_tape_to_superdsc as superdsc;

// ── GUARD (the LOOP, 2026-06-25): every emitted `opFuncName` MUST be in dxp's
//    recognized set (dscdefn.cpp `opFuncsToString`), else on-card DtException
//    "Unrecognized opFunc" (designSpaceConfig.cpp:7713). Asserts on the IR
//    (OpFunc::name()), turning a wrong name into a `cargo build`/test failure —
//    NOT a runtime crash. (Observed 2026-06-25: "multiply" → must be "mul";
//    "gelu" → must be "gelufwd".)
#[test]
fn opfunc_names_are_dxp_recognized() {
    // The dxp-recognized opFunc names this emitter can produce (verified on-card
    // against /project_src/deeptools/dsc/dscdefn.cpp `opFuncsToString`).
    const RECOGNIZED: &[&str] = &[
        "matmul",
        "batchmatmul",
        "add",
        "sub",
        "mul",
        "silu",
        "exp",
        "reciprocal",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "gelufwd",
        "mish",
        "tanh",
        "sum",
        "max",
        "mean",
        // ⛔ THESE FOUR WERE MISSING WHILE LIVE ON-CARD BODIES EMIT THEM. Added with the emitters that
        // make them de-facto card-proven: `realdiv` (attention's softmax finalize), `abs`, `maximum` and
        // `minimum` (the fp8 activation-quantize chain's amax/clamp, plus attention's running max). They
        // ride in every baked bundle that runs today, so their absence here was a hole in the guard, not
        // a statement that they are unrecognized.
        "realdiv",
        "abs",
        "maximum",
        "minimum",
        // The fused exx2 reduce head (rmsnorm). Evidence: registered in the dd2 sysconfig's op
        // array (multi_sentient_dd2_sysconfig.json — the same list that carries sum/max/mean and
        // our card-proven quantscalepertokenfp8), plus the vendor's own compiled fixture
        // ddc/ddl_templates/test/sdsc_exx2.json. NOTE dscdefn.cpp's computeTypeToString is the
        // INTERNAL ComputeOpType namespace (fmul/reduce/exx2_32_p1/…) — "mean"/"sum"/"max" are not
        // in it either; the sysconfig array is the opFuncName registry.
        "exx2",
        // The compare/select family of broadcast_ops.ddl (:36-42) — the gemma-4
        // MoE port's rank-vector/one-hot vocabulary. Each name is the
        // `operation_bind`'s own `opFuncName` string in the vendor template,
        // which is the same evidence class as the on-card names above.
        "lesserthan",
        "equal",
        "notequal",
        "where3",
    ];
    // ⚠️ THIS LIST IS HAND-PICKED, WHICH IS WHY OPS COULD GO MISSING. `OpFunc` has 31
    // variants; this loop names 25. A new variant is NOT an E0004 here, so it joins the emitter
    // unguarded — exactly how `realdiv`/`abs`/`maximum`/`minimum` did. Making it exhaustive is the real
    // fix and is deliberately NOT done here: the six left out (`Transpose`, `Restickify`, `Identity`,
    // `Qfp8ch`, `Dl16ToFp32`, `Fp32ToDl16`) would each need their dxp name confirmed against
    // `dscdefn.cpp opFuncsToString`, and asserting a name I have not verified would make this guard lie.
    // Two of the six now have vendor-fixture evidence and are the cheapest to close:
    // `interslicetranspose_fp16` appears in `ddc/ddl_templates/test/sdsc_interslicetranspose.json`, and
    // `identity` in `dxp/test/test_gather_1core/sdsc_1.json`.
    for f in [
        OpFunc::Matmul,
        OpFunc::BatchMatmul,
        OpFunc::Add,
        OpFunc::Subtract,
        OpFunc::Multiply,
        OpFunc::Silu,
        OpFunc::Exp,
        OpFunc::Reciprocal,
        OpFunc::Sqrt,
        OpFunc::Rsqrt,
        OpFunc::Sigmoid,
        OpFunc::Gelu,
        OpFunc::Mish,
        OpFunc::Tanh,
        OpFunc::Sum,
        OpFunc::Max,
        OpFunc::Mean,
        OpFunc::RealDiv,
        OpFunc::Abs,
        OpFunc::Maximum,
        OpFunc::Minimum,
        OpFunc::Exx2,
        OpFunc::LesserThan,
        OpFunc::Equal,
        OpFunc::NotEqual,
        OpFunc::Where3,
    ] {
        assert!(
            RECOGNIZED.contains(&f.name()),
            "OpFunc {f:?} emits opFuncName {:?} which is NOT in dxp's recognized set → \
             on-card DtException 'Unrecognized opFunc' (designSpaceConfig.cpp:7713)",
            f.name()
        );
    }
}

// ── MaterializedStick witness: the DtException-1535 invariant is enforced BY
//    CONSTRUCTION in `TensorArg::new` — a stick dim with a phantom (-1) scale is
//    UNCONSTRUCTIBLE. This asserts on the IR (the ctor result), NOT on generated
//    SDSC text. With this, no downstream emit-time check / JSON grep is needed.
#[test]
fn phantom_scaled_stick_dim_is_unconstructible() {
    let plan = matmul_plan(384, 384, 64, 16, 16, 2);
    let dims = plan.iter_syms(["mb", "in", "x", "y"]);
    // OK: `in` (the stick dim) materialized (Active).
    assert!(
        TensorArg::<4>::new(TensorArgDecl {
            is_input: true,
            name: "ok".into(),
            role: Role::Input,
            scale: [
                Scale::Active,
                Scale::Active,
                Scale::Active,
                Scale::RedNonStick
            ],
            device_dims: dims,
            layout: ["mb", "in", "x", "y"],
            stick: "in",
            allocation: Allocation::Hbm,
        })
        .is_ok(),
        "a materialized stick dim constructs fine"
    );
    // ERR: `in` (the stick dim) phantom-scaled (-1) → would be on-card 1535.
    assert!(
        TensorArg::<4>::new(TensorArgDecl {
            is_input: true,
            name: "bad".into(),
            role: Role::Input,
            scale: [
                Scale::Active,
                Scale::RedNonStick,
                Scale::Active,
                Scale::Active
            ],
            device_dims: dims,
            layout: ["mb", "in", "x", "y"],
            stick: "in",
            allocation: Allocation::Hbm,
        })
        .is_err(),
        "a phantom-scaled stick dim MUST be a build Err (MaterializedStick witness)"
    );
}

// ── GUARDS (the LOOP, 2026-06-25) for the 3 on-card constraints the RMSNorm
//    multi-op compile surfaced — all fixed BY CONSTRUCTION; these pin them so a
//    regression is a test failure, not an on-card DtException:
//      (1) coreIdToDsc_ count == numCoresUsed_  (ModuleStitcher.cpp:216 stitch);
//      (2) a `mean` reduce emits a `scaling_factor` const                (ddl_conversion.cpp:718);
//      (3) that const's value fits 16 bits (fp16 element)               (DSC2ToDataflowIR.cpp:51).
#[test]
fn reduce_and_multiop_invariants() {
    let emitted = assemble_reduce::<ktir_superdsc::collective::TpWorld<1>, _, _>(
        "mean_g",
        "mean",
        64,
        576,
        &emit::rb("r_x", 64, 576),
        &emit::rb("r_acc", 64, 1),
        None,
    )
    .expect("assemble_reduce builds");
    let j: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&emitted.op).unwrap()).unwrap();
    // (1) coreIdToDsc_ spans exactly numCoresUsed_ cores (consistent with the schedule).
    let ncores = j["numCoresUsed_"].as_u64().unwrap();
    let n_coreid = j["coreIdToDsc_"].as_object().unwrap().len() as u64;
    let n_sched = j["coreIdToDscSchedule"].as_object().unwrap().len() as u64;
    assert_eq!(
        n_coreid, ncores,
        "coreIdToDsc_ must span exactly numCoresUsed_ (stitch)"
    );
    assert_eq!(
        n_sched, ncores,
        "coreIdToDscSchedule must span exactly numCoresUsed_ (stitch)"
    );
    // (2)+(3) the mean reduce emits a `scaling_factor` const whose value ≤ 0xFFFF.
    let ci = &j["dscs_"][0]["mean_g"]["constantInfo_"];
    let sf = ci
        .as_object()
        .unwrap()
        .values()
        .find(|c| c["name_"] == "scaling_factor")
        .expect("mean reduce must emit a scaling_factor const (summeanmaxexx2.ddl)");
    // ⛔ #197's fold-manager const format: `data_` is the fold-manager object whose own `data_`
    // keys fold triples and whose word is a DECIMAL STRING, not a flat u64 array. Reading
    // `sf["data_"][0].as_u64()` was silently `None` the moment the wrapper landed.
    let val = sf["data_"]["data_"]["[0, 0, 0]"][0]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .expect("scaling_factor's fold-manager const word (decimal string at [0, 0, 0])");
    assert!(
        val <= 0xFFFF,
        "scaling_factor must be a 16-bit fp16 word, got {val:#x}"
    );

    // multi-op (RMSNorm 5-op): EVERY op's coreIdToDsc_ matches its numCoresUsed_. The chain's HEAD
    // is now the device's own fused `exx2` reduce (the vendor layernorm head borrowed for RMS —
    // rmsnorm.rs's module doc): the former `rmsq`+`rmmean` pair is ONE op, 6 → 5.
    let mut sym = 0i64;
    let ops = assemble_rmsnorm::<ktir_superdsc::collective::TpWorld<1>>(
        RowIsland {
            prefix: "g",
            rows_e: ktir_superdsc::extent::Extent::lit(64),
            cols_e: ktir_superdsc::extent::Extent::lit(576),
            x: "x",
            out_id: ktir_superdsc::place::SynthId::Act(7),
        },
        "w",
        "eps",
        None,
        &mut sym,
        None,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    )
    .expect("the rmsnorm chain lowers — its long-reduce split, when it fires, is the same law");
    assert_eq!(ops.len(), 5, "the exx2 head fuses rmsq+rmmean: 6 ops → 5");
    assert!(
        ops.iter().all(|o| o.op_name != "rmsq_g"),
        "the x² pointwise is GONE — the square happens inside the reduce"
    );
    for op in &ops {
        let jo: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&op.op).unwrap()).unwrap();
        let nc = jo["numCoresUsed_"].as_u64().unwrap();
        let cid = jo["coreIdToDsc_"].as_object().unwrap().len() as u64;
        assert_eq!(
            cid, nc,
            "RMSNorm op {} coreIdToDsc_ != numCoresUsed_",
            op.op_name
        );
    }
    // The head's WIRE FORM. The vendor's own compiled fixture
    // (ddc/ddl_templates/test/sdsc_exx2.json) carries useZeroMean=1 — but it is compile-tested
    // only (its RUN line is `ddl_standalone`, no execution), and 1 is NOT a runnable value:
    //   * opFuncName "exx2" is the ONLY runtime-supported spelling — it is what
    //     updatelibrary.cpp's libMapping resolves to exx2_fwd.smc. A useZeroMean of 1 makes ddc
    //     rewrite the name to `exx2_zeromean` (ddcv1.cpp:2072), a DISTINCT OpFuncs enum with NO
    //     libMapping entry — the runtime's `libMapping.at()` throws on the miss and the op
    //     executes as garbage (green bake, degenerate text; measured on card 2026-10-10). The
    //     vendor's production lowering never emits 1 (decompositions.py:1038 passes `False`);
    //   * constantInfo_ carries BOTH named consts: `exx2scale` (SEN169 bits of 1/cols — the fixture's
    //     own word for a 4096-wide input is 9728 = sen169(2⁻¹²), and summeanmaxexx2.ddl requires the
    //     external const by name or ddc DT_ERRORs "Missing external constant in DSC") and
    //     `useZeroMean` (the RAW integer 0 — NOT a sen169-encoded value, because ddcv1 compares
    //     == 1; the vendor's production spelling).
    let head = ops.first().expect("the exx2 head is the chain's first op");
    assert_eq!(head.op_name, "rmmean_g");
    let jh: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&head.op).unwrap()).unwrap();
    assert_eq!(
        jh["dscs_"][0]["rmmean_g"]["computeOp_"][0]["opFuncName"], "exx2",
        "the head must emit the plain spelling — the only name the runtime smc table resolves"
    );
    let ci = jh["dscs_"][0]["rmmean_g"]["constantInfo_"]
        .as_object()
        .expect("the exx2 head carries its two named consts (summeanmaxexx2.ddl)");
    let const_word = |name: &str| -> u64 {
        ci.values()
            .find(|c| c["name_"] == name)
            .unwrap_or_else(|| panic!("exx2 constantInfo_ must carry {name}"))
            ["data_"]["data_"]["[0, 0, 0]"][0]
            .as_str()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("{name}'s fold-manager word (decimal string at [0, 0, 0])"))
    };
    assert!(
        const_word("exx2scale") <= 0xFFFF,
        "exx2scale must be a single 16-bit sen169 word"
    );
    assert_eq!(
        const_word("useZeroMean"),
        0,
        "useZeroMean must stay the RAW integer 0 — at 1 ddc renames the op to exx2_zeromean, \
         which the runtime's libMapping.at() cannot resolve (card-measured garbage)"
    );
    // The E[x²] LANE READ — the address half of the wire contract. The exx2 output's two
    // half-stick values sit at elements [0..8) (E[x]; computed and unread) and [8..16)
    // (E[x²]) — the vendor's own write AND cross-chunk read-back of the second value both carry
    // `stick_replicated_dim_offset_elements=8` (summeanmaxexx2.ddl:625/:192), and their
    // layernormscale reads it at the same offset (layernormscale_32.ddl:75). So the tail must
    // read rinv at ELEMENT 8: rmxn's rinv operand startAddr = rinv's own base + 8·2B. The first
    // card run of this chain read element 1 instead — the E[x] half, ≈0 for a signed activation
    // row, so the norm multiplied by rsqrt(E[x]+eps) and the model emitted degenerate text. This
    // delta is the build-time pin on that failure class.
    let tensor1_addr = |op_idx: usize| -> u64 {
        let jo: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&ops[op_idx].op).unwrap()).unwrap();
        let name = &ops[op_idx].op_name;
        jo["dscs_"][0][name.as_str()]["scheduleTree_"][1]["startAddressCoreCorelet_"]["data_"]
            ["[0, 0, 0]"]
            .as_str()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("{name}'s Tensor1 startAddr (decimal string)"))
    };
    // rmrsqrt's Tensor1 is rinv at its own base; rmxn's Tensor1 is the SAME synth read at the
    // lane offset. ops: [rmmean, rmeps, rmrsqrt, rmxn, rmg].
    assert_eq!(
        tensor1_addr(3) - tensor1_addr(2),
        8 * FP16_BYTES,
        "rmxn must read rinv at element 8 — the exx2 output's E[x²] half-stick"
    );
}

// ── PINNED-LX rinv — the residency half of the lane-read contract. The `+16B` element-8 read
//    only survives the compile chain when rinv is LX-pinned (`BundleLayout::synth_lx_op_local`): on HBM
//    the L3 EBR floors a sub-stick offset to the stick base and the reader's 2bsplat reads
//    element 0 (rsqrt(E[x]+eps), a saturated constant — the green-bake garbage of the first
//    three card runs). An LX allocate is byte-granular end-to-end, so the offset lands
//    BYTE-exact. This pins the wire shape that mechanism emits.
#[test]
fn rmsnorm_rinv_is_pinned_lx() {
    use ktir_superdsc::placement::{
        BundleLayout, FlitOffset, LX_PIN_END, SegRole, TensorPlacement,
    };
    use scratchy_target_spyre::bundle_code::PlaceId;

    // A minimal layout holding the chain's real operands (x / gamma / eps / out), so
    // `resolve_seg_base` finds placements for them and the chain's own synth declarations
    // (Mean/Meps/Xn in seg3; rinv in the pinned-LX region) fill the rest.
    fn layout_for(rows: u32, cols: u32) -> BundleLayout {
        let mut l = BundleLayout::default();
        let place = |l: &mut BundleLayout, tid: u32, size: u64| {
            l.ids
                .borrow_mut()
                .insert(format!("t{tid}"), PlaceId::Act(tid));
            l.placements.insert(
                tid,
                TensorPlacement {
                    tid,
                    role: SegRole::Intermediate,
                    segment: 0,
                    bank: 0,
                    offset: FlitOffset::mint(0),
                    size,
                },
            );
        };
        let xy = rows as u64 * cols as u64 * FP16_BYTES;
        place(&mut l, 1, xy); // x
        place(&mut l, 2, cols as u64 * FP16_BYTES); // gamma [1, cols]
        place(&mut l, 3, 64 * FP16_BYTES); // eps [1, stick]
        place(&mut l, 7, xy); // out
        l
    }
    let run = |rows: u32| -> Vec<emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> {
        let l = layout_for(rows, 576);
        let mut sym = 0i64;
        assemble_rmsnorm(
            RowIsland {
                prefix: "g",
                rows_e: ktir_superdsc::extent::Extent::lit(rows),
                cols_e: ktir_superdsc::extent::Extent::lit(576),
                x: "t1",
                out_id: ktir_superdsc::place::SynthId::Act(7),
            },
            "t2",
            "t3",
            // The Scale convention — no `γ+1` row, byte-identical to the emission before
            // the OnePlusScale row existed. The oneplus law has its own golden
            // (triton-numeric's `rmsnorm_oneplus`).
            None,
            &mut sym,
            Some(&l),
            &mut ktir_superdsc::placement::LxScope::for_test(),
        )
        .expect("the rmsnorm chain lowers at every rung — a refusal is a broken rung, not a skip")
    };
    let json_of = |op: &emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>| -> (String, serde_json::Value) {
        (
            op.op_name.clone(),
            serde_json::from_str(&serde_json::to_string(&op.op).unwrap()).unwrap(),
        )
    };
    let alloc = |j: &serde_json::Value, dsc: &str, idx: usize| {
        j["dscs_"][0][dsc]["scheduleTree_"][idx].clone()
    };

    // ── m>1 (rows=64): the producer REPLICATES and the reader's slice corner folds ──
    let ops = run(64);
    assert_eq!(ops.len(), 5, "same 5-op chain under a layout");
    let (w_name, wj) = json_of(&ops[2]); // rmrsqrt — rinv's producer
    assert_eq!(w_name, "rmrsqrt_g");
    assert_eq!(
        wj["numCoresUsed_"].as_u64(),
        Some(
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES as u64
        ),
        "an LX-resident output's producer REPLICATES across all cores"
    );
    assert_eq!(
        wj["coreIdToDsc_"].as_object().unwrap().len(),
        <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES as usize
    );
    assert!(
        wj["numWkSlicesPerDim_"]
            .as_object()
            .unwrap()
            .values()
            .all(|v| v.as_u64() == Some(1)),
        "a replicated plan carries NO work-division splits"
    );
    // The allocate: an `lx` component at the PIN, same byte on every core. The pin is a
    // TOP-DOWN op-local slot (#645): the rinv's footprint class reserves
    // [LX_PIN_END − fp, LX_PIN_END), so every norm of the class shares this one address.
    let node = alloc(&wj, "rmrsqrt_g", 1);
    assert_eq!(node["name_"], "allocate-Tensor1_lx");
    assert_eq!(node["component_"], "lx");
    let rinv_fp = 64u64 * 64 * FP16_BYTES; // [rows=64, stick=64] f16 — the class footprint
    for (k, v) in node["startAddressCoreCorelet_"]["data_"]
        .as_object()
        .unwrap()
    {
        assert_eq!(
            v.as_str(),
            Some((LX_PIN_END - rinv_fp).to_string().as_str()),
            "rmrsqrt's rinv pin must be the top-down op-local slot's start, below {LX_PIN_END}, \
             on every core ({k})"
        );
    }
    // The lds: lx-ONLY residency — no HBM copy exists, so no L3 movement is generated.
    let rinv_lds = wj["dscs_"][0]["rmrsqrt_g"]["labeledDs_"][1]["memOrg_"].clone();
    assert!(rinv_lds.get("lx").is_some(), "rinv memOrg_ carries lx");
    assert!(
        rinv_lds.get("hbm").is_none(),
        "rinv memOrg_ must NOT carry hbm — an HBM residency would stage it through the \
         stick-granular L3 path that floors the lane read away"
    );
    // The reader (rmxn, mb-split 32-way at rows=64): rinv at pin + 16, and its per-core
    // slice corner advances by one row-group — the same fold HBM addressing uses, on the
    // per-core private copy the replicated producer wrote.
    let (r_name, rj) = json_of(&ops[3]);
    assert_eq!(r_name, "rmxn_g");
    let rnode = alloc(&rj, "rmxn_g", 1);
    assert_eq!(rnode["component_"], "lx");
    let pin_str = |s: u64| s.to_string();
    let pin = LX_PIN_END - rinv_fp; // the class slot's start (top-down, below LX_PIN_END)
    assert_eq!(
        rnode["startAddressCoreCorelet_"]["data_"]["[0, 0, 0]"].as_str(),
        Some(pin_str(pin + 8 * FP16_BYTES).as_str()),
        "rmxn reads rinv at pin + element-8 byte offset (the E[x²] lane)"
    );
    assert_eq!(
        rnode["startAddressCoreCorelet_"]["data_"]["[1, 0, 0]"].as_str(),
        Some(pin_str(pin + 8 * FP16_BYTES + 2 * 64 * FP16_BYTES).as_str()),
        "core 1's rinv corner = its 2-row work slice (2 rows × one stick) past the pin"
    );

    // ── m=1 (decode, the lever's bucket): the reader is out-split, its rinv corner is 0 —
    //    every reader core reads pin+16 out of its OWN private copy ──
    let ops1 = run(1);
    let (_, rj1) = json_of(&ops1[3]);
    let rnode1 = alloc(&rj1, "rmxn_g", 1);
    // The m=1 run lowers under its OWN layout: the [1,64] class slots at its own top-down
    // address, one stick below the boundary.
    let pin1 = LX_PIN_END - 64 * FP16_BYTES;
    for (k, v) in rnode1["startAddressCoreCorelet_"]["data_"]
        .as_object()
        .unwrap()
    {
        assert_eq!(
            v.as_str(),
            Some(pin_str(pin1 + 8 * FP16_BYTES).as_str()),
            "at m=1 every reader core reads the SAME pinned lane ({k})"
        );
    }
    let (_, wj1) = json_of(&ops1[2]);
    assert_eq!(
        wj1["numCoresUsed_"].as_u64(),
        Some(
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES as u64
        ),
        "the m=1 producer replicates too (a 1-core producer would leave cores 1..31 \
         reading an empty scratchpad)"
    );
}

// ── #645 fix (a): OP-LOCAL PINS SHARE A SLOT PER CLASS ─────────────────────────
//    Two norms of ONE footprint class share ONE top-down slot (pinned above: every
//    same-class rinv resolves to the same address below LX_PIN_END), so a name's bytes
//    survive exactly until the next same-class name's program runs. That is sound by
//    construction: each pin's writer and reader are built by its pair, inside one
//    program's scope, which refuses a second same-class pin. The tests here drive real
//    `assemble_rmsnorm` chains against one layout, and read the pin ledger over the
//    programs with their own descriptors, the way `ktir_groups_via_superdsc` does.

/// The walk tests' fixture: one layout holding both norms' operands — x/gamma/eps shared
/// (placed tensors; the pins are keyed on the OUT), outs `t7` and `t17` — so two real
/// chains mint two DIFFERENT rinv pins of ONE footprint class ([64, 64] f16 = 8192 B)
/// into ONE shared slot.
fn two_norm_layout() -> ktir_superdsc::placement::BundleLayout {
    use ktir_superdsc::placement::{BundleLayout, FlitOffset, SegRole, TensorPlacement};
    use scratchy_target_spyre::bundle_code::PlaceId;

    let mut l = BundleLayout::default();
    let place = |l: &mut BundleLayout, tid: u32, size: u64| {
        l.ids
            .borrow_mut()
            .insert(format!("t{tid}"), PlaceId::Act(tid));
        l.placements.insert(
            tid,
            TensorPlacement {
                tid,
                role: SegRole::Intermediate,
                segment: 0,
                bank: 0,
                offset: FlitOffset::mint(0),
                size,
            },
        );
    };
    let xy = 64u64 * 576 * FP16_BYTES;
    place(&mut l, 1, xy); // x
    place(&mut l, 2, 576 * FP16_BYTES); // gamma [1, cols]
    place(&mut l, 3, 64 * FP16_BYTES); // eps [1, stick]
    place(&mut l, 7, xy); // norm A's out
    place(&mut l, 17, xy); // norm B's out
    l
}

/// One real rmsnorm chain against the fixture's layout: `out` selects the pin (A on `t7`,
/// B on `t17`), and the SAME out again (with a fresh prefix) is the RETURNING name of the
/// interleave tests — `synth_lx_op_local` is idempotent per name, so A′'s chain touches
/// A's pin.
fn norm(
    l: &ktir_superdsc::placement::BundleLayout,
    prefix: &str,
    out: u32,
    sym: &mut i64,
) -> Vec<emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>> {
    // One norm, one program: its own scope.
    norm_in(
        l,
        prefix,
        out,
        sym,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    )
    .expect("the interleave fixture's norm lowers — the LX slot laws it pins need the ops")
}

/// [`norm`] inside a GIVEN program's scope — the shape two norms of one program would take.
fn norm_in(
    l: &ktir_superdsc::placement::BundleLayout,
    prefix: &str,
    out: u32,
    sym: &mut i64,
    scope: &mut ktir_superdsc::placement::LxScope,
) -> Result<
    Vec<emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>>,
    ktir_superdsc::superdsc_error::SuperDscError,
> {
    assemble_rmsnorm(
        RowIsland {
            prefix,
            rows_e: ktir_superdsc::extent::Extent::lit(64),
            cols_e: ktir_superdsc::extent::Extent::lit(576),
            x: "t1",
            out_id: ktir_superdsc::place::SynthId::Act(out),
        },
        "t2",
        "t3",
        None,
        sym,
        Some(l),
        scope,
    )
}

#[test]
fn two_norms_of_one_class_alternate_the_one_shared_slot() {
    use ktir_superdsc::placement::LX_PIN_END;

    let l = two_norm_layout();
    let mut sym = 0i64;
    let a = norm(&l, "a", 7, &mut sym);
    let b = norm(&l, "b", 17, &mut sym);
    assert_eq!((a.len(), b.len()), (5, 5), "two five-op chains");
    // The fixture's own promise: two pin names, ONE footprint class, ONE slot address.
    let pins = l.lx_op_local_pins();
    assert_eq!(pins.len(), 2);
    let pin_of = |n: &str| pins.iter().find(|p| p.0 == n).unwrap();
    assert_eq!(pin_of("t7_rinv").1, 8192, "the [64, 64] f16 class");
    assert_eq!(
        pin_of("t17_rinv").1,
        pin_of("t7_rinv").1,
        "one footprint class"
    );
    assert_eq!(
        pin_of("t17_rinv").2,
        pin_of("t7_rinv").2,
        "one shared top-down slot"
    );
    assert_eq!(pin_of("t7_rinv").2, LX_PIN_END - 8192);
    // The ledger: two programs in order, one name per class each — the pairs' own record.
    let programs = [("rms_a", a.as_slice()), ("rms_b", b.as_slice())];
    let ledger = superdsc::lx_slot_ledger(&programs, Some(&l));
    assert_eq!(ledger.len(), 2, "one ledger row per pin");
    let row_of = |n: &str| ledger.iter().find(|r| r.name == n).unwrap();
    for (pin, prog) in [("t7_rinv", "rms_a"), ("t17_rinv", "rms_b")] {
        let row = row_of(pin);
        assert_eq!(row.class_bytes, 8192);
        assert_eq!(row.slot, pin_of(pin).2);
        assert_eq!(
            row.touched_by,
            vec![(prog.to_string(), false), (prog.to_string(), true)],
            "{pin}: its own program writes it (rmrsqrt) then reads it (rmxn) — no other \
             program touches it"
        );
    }
    // The ledger keys strictly off the layout's pin table: no layout, or a layout that declared
    // none, records nothing.
    assert!(superdsc::lx_slot_ledger(&programs, None).is_empty());
    assert!(superdsc::lx_slot_ledger(&programs, Some(&two_norm_layout())).is_empty());
}

/// ⭐ ONE NAME PER CLASS PER PROGRAM — two same-class norms in ONE program's scope: the second pair
/// is refused AT THE PAIR, naming both pins. One program is one SDSC phase, and dxp may order two
/// chains' descriptors within it either way, so the second writer could land on the first pin
/// before its reader runs. The class set is keyed by footprint bytes (a bake-time value), so the
/// refusal is a named build error, not a per-class field.
#[test]
fn a_second_same_class_pin_in_one_program_refuses_at_the_pair() {
    let l = two_norm_layout();
    let mut sym = 0i64;
    let mut scope = ktir_superdsc::placement::LxScope::for_test();
    norm_in(&l, "a", 7, &mut sym, &mut scope).expect("the program's first norm of the class");
    let Err(ktir_superdsc::superdsc_error::SuperDscError(err)) =
        norm_in(&l, "b", 17, &mut sym, &mut scope)
    else {
        panic!("a second same-class pin in one program must refuse");
    };
    assert!(
        err.contains("both of the 8192-byte class in ONE program"),
        "{err}"
    );
    assert!(
        err.contains("t7_rinv") && err.contains("t17_rinv"),
        "names both: {err}"
    );
}

/// The rule is the PROGRAM's, not the layout's: with no layout to place them in, two same-class
/// norms in one program still refuse at their pins, at the same class.
#[test]
fn a_second_same_class_pin_refuses_without_a_layout_too() {
    let mut scope = ktir_superdsc::placement::LxScope::for_test();
    let norm_no_layout = |out: u32, scope: &mut ktir_superdsc::placement::LxScope| {
        let mut sym = 0i64;
        assemble_rmsnorm::<ktir_superdsc::collective::TpWorld<1>>(
            RowIsland {
                prefix: &format!("n{out}"),
                rows_e: ktir_superdsc::extent::Extent::lit(64),
                cols_e: ktir_superdsc::extent::Extent::lit(576),
                x: "t1",
                out_id: ktir_superdsc::place::SynthId::Act(out),
            },
            "t2",
            "t3",
            None,
            &mut sym,
            None,
            scope,
        )
    };
    norm_no_layout(7, &mut scope).expect("the program's first norm of the class");
    let Err(ktir_superdsc::superdsc_error::SuperDscError(err)) = norm_no_layout(17, &mut scope)
    else {
        panic!("a second same-class pin in one program, layout or not, must refuse");
    };
    assert!(
        err.contains("both of the 8192-byte class in ONE program"),
        "{err}"
    );
    norm_no_layout(17, &mut ktir_superdsc::placement::LxScope::for_test())
        .expect("the same norm in its own program");
}

/// The neighbour: the same two norms as two PROGRAMS (two scopes) — the shared slot alternates.
#[test]
fn same_class_pins_in_two_programs_share_the_slot() {
    let l = two_norm_layout();
    let mut sym = 0i64;
    norm_in(
        &l,
        "a",
        7,
        &mut sym,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    )
    .expect("program A");
    norm_in(
        &l,
        "b",
        17,
        &mut sym,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    )
    .expect("program B");
}

// ── The layout is RUNG-shared (the declare pass pre-declares prefix, bodies and suffix alike), so
//    ANOTHER bundle's pins sit untouched in this bundle's table; the ledger records them as empty.
#[test]
fn the_ledger_records_a_pin_this_bundle_never_touches_as_empty() {
    use ktir_superdsc::place::SynthRole;
    use scratchy_target_spyre::bundle_code::PlaceId;

    let l = two_norm_layout();
    // A third norm of the SAME class, declared into the shared layout the way the declare pass
    // mints another bundle's norm — its own program's pair — and never touched here.
    let _ = norm_in(
        &l,
        "c",
        27,
        &mut 0i64,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    );
    let mut sym = 0i64;
    let (a, b) = (norm(&l, "a", 7, &mut sym), norm(&l, "b", 17, &mut sym));
    let programs = [("rms_a", a.as_slice()), ("rms_b", b.as_slice())];
    let ledger = superdsc::lx_slot_ledger(&programs, Some(&l));
    assert_eq!(
        ledger.len(),
        3,
        "one ledger row per pin in the table, touched or not"
    );
    let orphan = ledger
        .iter()
        .find(|r| r.name == PlaceId::Act(27).synth(SynthRole::Rinv).to_string())
        .unwrap();
    assert_eq!(
        orphan.touched_by,
        Vec::<(String, bool)>::new(),
        "the untouched pin carries an empty row — not a refusal"
    );
    assert_eq!(
        orphan.class_bytes, 8192,
        "the same class as the touched pins, sharing their slot"
    );
}

// ── THE REAL BUNDLE SHAPE the walk guards: an attention chunk's program followed by a
//    trailing norm's — the #645 fix (a) emission order (declare pass first, chunk second,
//    norm's real pass third). The chunk's pins are CORE-LOCAL (per-core scratch), never
//    op-local, so the op-local ledger carries exactly the trailing norm's rinv; the walk's
//    acceptance here is the green test that the guard does not refuse the very bundle the
//    fix exists to enable. The ADMISSION side of the same bundle — the chunk's `lx_form`
//    budgeting against the declared trailing norm — is pinned in ktir-superdsc's
//    `zz_the_hd128_chunk_in_lx.rs` (`a_trailing_norms_slot_still_bounds_the_chunk_that_precedes_it`).

// ── SLICE operand (RoPE prerequisite, proven on-card SLICE_RC=0 2026-06-25): a
//    `.with_offset(n)` operand reads `x[n:]` — its AllocNode startAddr is bumped by
//    `n·2` bytes. Pins that the offset reaches the emitted startAddr.
#[test]
fn slice_operand_offsets_startaddr() {
    let e = emit::assemble_slice_add_gate::<ktir_superdsc::collective::TpWorld<1>>(
        "slice_g", 64, 64, "sx", "so",
    )
    .expect("assemble_slice_add_gate builds");
    let j: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&e.op).unwrap()).unwrap();
    let nodes = &j["dscs_"][0]["slice_g"]["scheduleTree_"];
    let addr = |i: usize| -> u64 {
        nodes[i]["startAddressCoreCorelet_"]["data_"]["[0, 0, 0]"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap()
    };
    // Tensor1 (x_hi = x[64:]) startAddr = Tensor0 base + Tensor1 base-bump + 64*2.
    // The +128 intra-tensor slice offset is the load-bearing bit.
    assert_eq!(
        addr(1) % (1 << 20),
        64 * 2,
        "x[64:] slice must offset startAddr by 64*2 bytes"
    );
}

// ── #50 PER-CORE HBM SEGMENT ADDRESSING ───────────────────────────────────────
// Each I/O arg lives in its OWN 16 GiB HBM segment (SEGMENT_OFFSETS, torch-spyre
// constants.py:44), and within a segment each core's tile starts at its
// work-slice byte offset. These pin: (1) distinct args use distinct segment
// bases; (2) cores of a SPLIT tensor get DISTINCT, correctly-strided addresses;
// (3) an unsplit (reduction-resident) operand shares one address across cores.

/// Parse the per-core startAddr map of allocate node `ldsidx` of op `op_name`.
fn per_core_addrs(
    emitted: &emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>,
    op_name: &str,
    ldsidx: u32,
) -> Vec<u64> {
    let j: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&emitted.op).unwrap()).unwrap();
    let nodes = j["dscs_"][0][op_name]["scheduleTree_"]
        .as_array()
        .unwrap()
        .clone();
    let node = nodes
        .iter()
        .find(|n| n["ldsIdx_"].as_u64().unwrap() as u32 == ldsidx)
        .expect("allocate node for ldsidx");
    let data = node["startAddressCoreCorelet_"]["data_"]
        .as_object()
        .unwrap();
    let cores = data.len();
    (0..cores)
        .map(|c| {
            data[&format!("[{c}, 0, 0]")]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        })
        .collect()
}

#[test]
fn per_core_addresses_use_distinct_segments_and_disjoint_cores() {
    // bmm 384×384×64 batch16, cost split fills 32 cores (mb16×out2). A is INPUT
    // (arg0, seg0), W KERNEL (arg1, seg1), O OUTPUT (arg2, seg2).
    let e = superdsc::assemble_matmul(
        "mm",
        MatmulCounts {
            m: 384,
            n: 384,
            k: 64,
            batch: 16,
        },
        &emit::rb("a", 384, 64),
        &Stk::<KernelTag>::kernel(64_usize, 384_usize, "w"),
        &emit::rb("o", 384, 384),
        None,
    )
    .expect("assemble_matmul builds");
    assert_eq!(e.time, 1, "bmm fits LX in one trip");
    let seg = 0x4_0000_0000u64;
    let a = per_core_addrs(&e, "mm", 0); // INPUT  [mb,in,x,y] split on mb
    let w = per_core_addrs(&e, "mm", 1); // KERNEL [in,out,x] split on out
    let o = per_core_addrs(&e, "mm", 2); // OUTPUT [mb,out,y,x] split on mb+out
    assert_eq!(a.len(), 32);
    // (1) each arg's base is its own 16 GiB segment.
    assert!(
        a.iter().all(|&x| x < seg),
        "INPUT (arg0) in segment 0: {a:?}"
    );
    assert!(
        w.iter().all(|&x| (seg..2 * seg).contains(&x)),
        "KERNEL (arg1) in segment 1"
    );
    assert!(
        o.iter().all(|&x| (2 * seg..3 * seg).contains(&x)),
        "OUTPUT (arg2) in segment 2"
    );
    // (2) the OUTPUT is split on BOTH mb(×16) and out(×2) → all 32 cores DISJOINT.
    let mut uniq: std::collections::BTreeSet<u64> = o.iter().copied().collect();
    assert_eq!(
        uniq.len(),
        32,
        "every core writes a DISTINCT output byte range: {o:?}"
    );
    uniq.clear();
    // (3) the INPUT A [mb,in,x,y] is split only on mb (16) → 16 distinct bases,
    //     each shared by the 2 cores that differ only in the `out` split (A has no
    //     `out` dim, so out-split cores read the SAME A slice).
    let distinct_a = a
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    assert_eq!(
        distinct_a, 16,
        "A split on mb(16) only → 16 distinct per-core slices: {a:?}"
    );
    // Core numbering (WorkSplit::slice_of): the LARGER split is the outer (slower)
    // dim, so mb(×16) is outer and out(×2) is inner. Cores c and c+1 differ only in
    // `out` (which A lacks) → SAME A slice; cores c and c+2 step one `mb` slice.
    assert_eq!(
        a[0], a[1],
        "cores differing only in the out-split read the same A slice"
    );
    // Per-mb-slice stride = per_core_mb(24) * inner_full_product(in*x*y = 64*16, y=1) * 2.
    let stride = 24u64 * (64 * 16) * 2;
    assert_eq!(
        a[2] - a[0],
        stride,
        "A per-mb-slice stride = 24*1024*2 bytes"
    );
}

/// ⭐ THROUGH THE REAL CHAIN, A DENSE MATMUL NODE IS ONE UNTILED DESCRIPTOR — dxp stages it.
///
/// `rows_are_requests` is TRUE: 64 rows that are 64 separate requests may NOT fold to the last row
/// (every row's logits are sampled), so this vocab-wide tail is the widest unbatched matmul a decode
/// batch emits. Every dense matmul is handed to dxp whole, and the bundle still builds.
#[test]
fn an_unbatched_fp16_matmul_is_one_descriptor() {
    // ⛔ THROUGH THE REAL CHAIN, BECAUSE A HAND-BUILT DESCRIPTOR IS NO LONGER A BUNDLE: after the
    // `SubtileIR → KTIR → SuperDSC` split a bundle is built from PROGRAMS (`ktir_groups` on
    // `-Fspyre-emu`, `ktir_groups_via_superdsc` on `-Fspyre-hw`), and an op carrying a descriptor and
    // no program is refused by both. So the fixture is the SubtileIR node, `time` is read off the
    // LOWERED descriptor, and the bundle off the PROGRAMS.
    let ir = single_matmul_ir(64, 16384, 2048);
    let weight_ids: std::collections::HashSet<u32> = [1u32].into_iter().collect();
    let graph = scratchy_triton_splice::GraphExtent::of(
        &ir,
        ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung(
            ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(1).expect("one row is nonzero"),
            ktir_superdsc::sdsc_abstract::RungCap::of_baked_seqs(64)
                .expect("64 requests is nonzero"),
        )
        .expect("64 rows fit a u32"),
        true,
    )
    .unwrap_or_else(|e| panic!("64 requests of one row describe the matmul: {e}"));
    let (programs, layout) =
        superdsc::lower_graph_to_ktir::<ktir_superdsc::collective::TpWorld<1>, _>(
            &ir,
            &weight_ids,
            superdsc::ActiveCap::FULL,
            true,
            // The graph's own extent pair: 64 rows that are 64 requests — one row each.
            graph,
            scratchy_target_spyre::superdsc_bake::ModelName("fixture"),
        )
        .expect("KTIR for a 64x16384x2048 matmul");
    let (dscs, _) = superdsc::lower_graph_to_superdsc::<ktir_superdsc::collective::TpWorld<1>, _>(
        &ir,
        &weight_ids,
        superdsc::ActiveCap::FULL,
        true,
        // Same pair as the KTIR half above: 64 requests of one row.
        graph,
        scratchy_target_spyre::superdsc_bake::ModelName("fixture"),
    )
    .expect("SuperDSC for a 64x16384x2048 matmul");
    let [e] = &dscs[..] else {
        panic!(
            "one matmul node lowers to one descriptor, got {:?}",
            dscs.iter().map(|o| &o.op_name).collect::<Vec<_>>()
        )
    };
    assert_eq!(e.time, 1, "an unbatched fp16 matmul is staged by dxp");
    assert_eq!(superdsc::concrete_trips(e).len(), 1);
    let r = superdsc::emit_bundle(
        &programs,
        Some(&layout),
        superdsc::FoldGrouping::Split,
        superdsc::DumpRoot::NONE,
    );
    assert!(r.is_ok(), "the untiled matmul's bundle builds: {r:?}");
}

/// The LX-overflowing `y`-batched matmul the trip tests drive: the card-validated batched form (a
/// ONE-stick contraction, `in = 64`, at 16 kernel batches: the (ii) bmm) widened in N until its per-core
/// kernel slab overflows LX — at most 32 cores leave every core ≥ 1024 `out` columns, 2 MiB of kernel.
/// A `y`-batched matmul keeps the frontend's LX trips, and a one-stick
/// contraction is the only `y`-batched form the build admits.
fn batched_lx_overflowing_matmul() -> emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>> {
    let (m, n, k, batch) = (64, 32768, 64, 16);
    superdsc::assemble_matmul(
        "matmul_o7",
        MatmulCounts { m, n, k, batch },
        &emit::rb("a", m, k),
        &Stk::<KernelTag>::kernel(k as usize, n as usize, "w"),
        &emit::rb("o", m, n),
        None,
    )
    .expect("assemble_matmul builds")
}

/// The `y`-batched shape the trip tests drove before the one-stick refusal, 64×16384×2048 at two kernel
/// batches: a 32-stick contraction under a `y` batch, the form measured incoherent on granite-3.1-8b.
/// It must stay a build error, and the error must name why.
fn assert_the_multi_stick_batched_matmul_is_refused() {
    let refused = ktir_superdsc::ir::bridge::tiled_op_sdsc_op::try_assemble_matmul_seeded::<
        ktir_superdsc::collective::TpWorld<1>,
    >(
        "matmul_o7",
        MatmulDims {
            m: ktir_superdsc::sdsc_abstract::MatM::of_token_rows(64),
            n: ktir_superdsc::sdsc_abstract::MatN::of_out_features(16384),
            k: ktir_superdsc::sdsc_abstract::MatK::of_in_features(2048),
        },
        2,
        MatmulHandles {
            a: &emit::rb("a", 64, 2048),
            w: &Stk::<KernelTag>::kernel(2048_usize, 16384_usize, "w"),
            o: &emit::rb("o", 64, 16384),
        },
        &mut 0,
        None,
    )
    .err()
    .expect("a y-batched multi-stick contraction must be refused");
    assert!(
        refused.contains(
            "a y-batched (batch 2) shared-kernel matmul contracts 2048 elements, 32 sticks"
        ) && refused.contains("card-validated only at a one-stick contraction"),
        "the refusal names the shape and the reason: {refused}"
    );
}

#[test]
fn tiled_matmul_trips_do_not_alias_and_advance() {
    // The LX-overflowing batched matmul is time>1 (proven tiled in the tiled_bundle_mlir test). Its
    // trips must be addressable — advancing instead of aliasing.
    assert_the_multi_stick_batched_matmul_is_refused();
    let e = batched_lx_overflowing_matmul();
    let e = &e;
    assert!(e.time > 1);
    // Concrete trips: every OUTPUT per-core address is UNIQUE across all trips
    // (#50 — real per-core bases + per-trip stride mean trips never alias).
    let trips = superdsc::concrete_trips(e);
    let mut out_addrs: Vec<u64> = Vec::new();
    for trip in &trips {
        let j: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(trip).unwrap()).unwrap();
        for node in j["dscs_"][0][&e.op_name]["scheduleTree_"]
            .as_array()
            .unwrap()
        {
            // OUTPUT is ldsIdx 2 (A=0, W=1, O=2).
            if node["ldsIdx_"].as_u64().unwrap() == 2 {
                for (_k, v) in node["startAddressCoreCorelet_"]["data_"]
                    .as_object()
                    .unwrap()
                {
                    out_addrs.push(v.as_str().unwrap().parse().unwrap());
                }
            }
        }
    }
    let uniq: std::collections::BTreeSet<u64> = out_addrs.iter().copied().collect();
    assert_eq!(
        uniq.len(),
        out_addrs.len(),
        "no two (trip,core) OUTPUT writes alias"
    );
}

/// `hidden[m, k] @ W[k, n] -> out[m, n]` as a one-node [`SubtileIR`] — the graph the tiled-matmul
/// descriptors under test are lowered from. t0 = activation source, t1 = weight source, t2 = result.
fn single_matmul_ir(m: u32, n: u32, k: u32) -> scratchy_subtile::subtile_ir::SubtileIR {
    use scratchy_subtile::subtile_ir::{
        SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion, TensorShape,
    };
    let tensors = vec![
        TensorShape::lit(m, k),
        TensorShape::lit(k, n),
        TensorShape::lit(m, n),
    ];
    let whole = |t: usize, ts: &[TensorShape]| TensorRegion {
        tensor: TensorId::from_index(t),
        region: ts[t].whole(),
    };
    let node = SubtileNode {
        id: SubtileId::from_index(0),
        op: SubOp::MatmulTile {
            n,
            weight: scratchy_subtile::lower::GemmWeight::Dense,
        },
        inputs: vec![whole(0, &tensors), whole(1, &tensors)],
        output: whole(2, &tensors),
    };
    SubtileIR {
        dims: Dims::default(),
        tensors,
        num_sources: 2,
        nodes: vec![node],
        result: TensorId::from_index(2),
        // Hand-authored fixture: there is no source op list to be the provenance of.
        op_output: Vec::new(),
    }
}

/// Build a validated matmul WorkPlan with an explicit split (mb×out).
fn matmul_plan(m: u32, n: u32, k: u32, batch: u32, mb: u32, out: u32) -> WorkPlan {
    let dims = [
        ItDim {
            dim: ktir_superdsc::wire::Dim::Mb,
            size: ktir_superdsc::extent::Extent::lit(m),
            df: Df::Fp16,
            is_reduction: false,
            is_stick: false,
        },
        ItDim {
            dim: ktir_superdsc::wire::Dim::Out,
            size: ktir_superdsc::extent::Extent::lit(n),
            df: Df::Fp16,
            is_reduction: false,
            is_stick: true,
        },
        ItDim {
            dim: ktir_superdsc::wire::Dim::In,
            size: ktir_superdsc::extent::Extent::lit(k),
            df: Df::Fp16,
            is_reduction: true,
            is_stick: true,
        },
        ItDim {
            dim: ktir_superdsc::wire::Dim::X,
            size: ktir_superdsc::extent::Extent::lit(batch),
            df: Df::Fp16,
            is_reduction: false,
            is_stick: false,
        },
        ItDim {
            dim: ktir_superdsc::wire::Dim::Y,
            size: ktir_superdsc::extent::Extent::lit(1),
            df: Df::Fp16,
            is_reduction: false,
            is_stick: false,
        },
    ];
    WorkPlan::divide(
        &dims,
        ktir_superdsc::superdsc_opspec::CoreBudget::whole(),
        |_, _| {
            ktir_superdsc::work_split::Splits::of(&[
                (ktir_superdsc::wire::Dim::Mb, mb),
                (ktir_superdsc::wire::Dim::Out, out),
            ])
        },
    )
    .unwrap()
}

/// The matmul per-core LX residency (A + W + O), fp16 = 2 B, INCLUDING batch.
fn resident(plan: &WorkPlan, out_per_time: u32) -> u64 {
    let per_core_mb = plan.per_core_extent(ktir_superdsc::wire::Dim::Mb) as u64;
    let k = plan.extent(ktir_superdsc::wire::Dim::In) as u64;
    let batch = plan.extent(ktir_superdsc::wire::Dim::X).max(1) as u64;
    let opt = out_per_time as u64;
    per_core_mb * k * batch * FP16_BYTES
        + k * opt * batch * FP16_BYTES
        + per_core_mb * opt * batch * FP16_BYTES
}

// (i) ── FFN-sized matmul tiles; out_per_time multiple of 64, resident ≤ USABLE ──
#[test]
fn ffn_matmul_time_tiles_to_64_multiple() {
    // 384×2048×2048 batch1, split mb16×out2 → per_core_out=1024 → time=4.
    let plan = matmul_plan(384, 2048, 2048, 1, 16, 2);
    assert_eq!(plan.per_core_extent(ktir_superdsc::wire::Dim::Out), 1024);
    let tt = plan
        .time_tile_for_lx(resident, "out")
        .expect("ffn must tile, not Err")
        .expect("ffn per-core tile overflows LX → Some(TimeTile)");
    assert!(tt.count() > 1);
    assert_eq!(tt.dim().name(), "out");
    let out_per_time = 1024 / tt.count();
    assert_eq!(
        out_per_time % (Fp16::ELEMS_PER_STICK),
        0,
        "TiledStickExtent: 64-aligned"
    );
    assert!(resident(&plan, out_per_time) <= USABLE_LX_BYTES);
    assert_eq!(tt.count(), 4, "smallest fitting time for the ffn up-proj");
}

// (ii) ── the known bmm fits LX in one trip ──
#[test]
fn bmm_fits_lx_in_one_trip() {
    // 384×384×64 batch16, split mb16×out2 → per_core_out=192, resident 576 KiB.
    let plan = matmul_plan(384, 384, 64, 16, 16, 2);
    assert_eq!(plan.per_core_extent(ktir_superdsc::wire::Dim::Out), 192);
    let r = resident(&plan, 192);
    assert_eq!(r, 589_824, "bmm per-core resident incl. batch = 576 KiB");
    assert!(r < USABLE_LX_BYTES);
    assert!(
        plan.time_tile_for_lx(resident, "out").unwrap().is_none(),
        "bmm fits → time=1, no TimeTile"
    );
}

// (iii) ── impossibly-large matmul is a Rust Err (the DtException-1535 guard) ──
#[test]
fn impossibly_large_matmul_is_build_err() {
    // K=49152 batch1: w at out=64 = 49152*64*2 = 6.29 MiB ≫ USABLE_LX → Err even
    // when tiled to single sticks. The whole point: this is a cargo build failure,
    // NEVER an on-card DtException 1535.
    let plan = matmul_plan(64, 4096, 49152, 1, 1, 1);
    assert!(
        plan.time_tile_for_lx(resident, "out").is_err(),
        "a matmul too big to tile on N alone MUST be a build Err"
    );
}

// (iv-a) ── a tiled op's bundle.mlir is a concrete unroll ──
//
// 64×32768×64 at 16 kernel batches (`batched_lx_overflowing_matmul`): a `y`-batched
// matmul keeps the frontend's LX trips, and its per-core resident set (the batch
// factor included) overflows the 1.68 MiB usable LX → MUST time-tile. Its
// contraction is one stick, the only `y`-batched form the build admits. An
// unbatched fp16 matmul is handed to dxp whole
// (`an_unbatched_fp16_matmul_is_one_descriptor`).
// Renders dxp's bundle (`emit_bundle_mlir`): the dump's (`superdsc-dump`), which links deeptools-rs.
#[cfg(feature = "superdsc-dump")]
#[test]
fn tiled_bundle_mlir_is_concrete_unroll() {
    // CONCRETE-UNROLL (task #53): a time=N tiled op pre-unrolls into N FLAT
    // sdsc_execute (no scf.for, no symbols), and N per-trip SdscOps whose tiled-
    // tensor start addresses advance by t·stride. Sidesteps dxp's always-on
    // LoopUnroll (which cloned identical symbol_ids → DtException).
    assert_the_multi_stick_batched_matmul_is_refused();
    let emitted = batched_lx_overflowing_matmul();
    let n = emitted.time;
    assert!(n > 1, "this matmul must time-tile, got time={n}");
    let mlir = superdsc::emit_bundle_mlir(std::slice::from_ref(&emitted));
    // NO loop, NO symbols — just N flat executes over sdsc_0..N-1.json.
    assert!(
        !mlir.contains("scf.for"),
        "concrete-unroll must NOT emit scf.for:\n{mlir}"
    );
    assert!(
        !mlir.contains("affine.apply"),
        "no affine.apply in concrete-unroll"
    );
    assert!(
        !mlir.contains("symbol_ids"),
        "no symbol_ids in concrete-unroll"
    );
    let executes = mlir.matches("sdscbundle.sdsc_execute").count();
    assert_eq!(executes as u32, n, "one flat execute per trip");
    for t in 0..n {
        assert!(
            mlir.contains(&format!("sdsc_filename=\"sdsc_{t}.json\"")),
            "trip {t} file"
        );
    }
    // The per-trip SdscOps: CONCRETE (no isStartAddrSymbolic_, no negative ids),
    // and trip 1 differs from trip 0 (its tiled start addresses are bumped by
    // stride). Robust check: distinct serialized json, neither symbolic.
    let trips = superdsc::concrete_trips(&emitted);
    assert_eq!(trips.len() as u32, n);
    let j0 = serde_json::to_string(&trips[0]).unwrap();
    let j1 = serde_json::to_string(&trips[1]).unwrap();
    assert!(
        !j0.contains("isStartAddrSymbolic_"),
        "concrete trip is not symbolic"
    );
    assert!(!j0.contains("\"-1\""), "no negative symbol ids in the json");
    assert_ne!(
        j0, j1,
        "trip 1 must differ from trip 0 (bumped start addresses)"
    );
}

// (iv-b) ── a time=1 op's bundle.mlir is byte-identical to the historical flat form ──
// dxp's bundle renderer: the dump's (`superdsc-dump`), which links deeptools-rs.
#[cfg(feature = "superdsc-dump")]
#[test]
fn time1_bundle_mlir_is_byte_identical_to_flat() {
    let emitted = superdsc::assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
        "MatMul_0",
        MatmulCounts {
            m: 384,
            n: 384,
            k: 64,
            batch: 16,
        },
        &emit::rb("act", 384, 64),
        &Stk::<KernelTag>::kernel(64_usize, 384_usize, "wt"),
        &emit::rb("out", 384, 384),
        None,
    )
    .expect("assemble_matmul builds");
    assert_eq!(emitted.time, 1, "bmm must NOT time-tile");
    let via_emitted = superdsc::emit_bundle_mlir(&[emitted]);
    let flat = dxp_frontend::input::bundle_mlir(&["sdsc_0.json".to_string()]);
    assert_eq!(
        via_emitted, flat,
        "all-time=1 bundle.mlir must equal the flat form"
    );
    assert!(!via_emitted.contains("scf.for"));
}

// ── DUMP harness (run with `--ignored`): writes the two GATE-1 dxp probe bundles
//    to `superdsc_gate/{fit64,ov4096}` under the `root` below, for an on-card `dxp_standalone --bundle`
//    run. NOT a unit assertion — the de-risk instrument for "does the typed
//    minimal frontend format (time=1) and the time-tiled format clear 1535 on the
//    card?". Per THE LOOP: any residual DtException → a new Rust witness here.
// Writes dxp's input (`write_dxp_input`): the dump's (`superdsc-dump`), which links deeptools-rs.
#[cfg(feature = "superdsc-dump")]
#[test]
#[ignore]
fn dump_gate_bundles() {
    use std::path::Path;
    let root = Path::new("/tmp/superdsc_gate");
    // (A) FITTING 64×64×64 — time=1, no loop. Hypothesis-b probe.
    let fit = superdsc::assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
        "gate1_mm",
        MatmulCounts {
            m: 64,
            n: 64,
            k: 64,
            batch: 1,
        },
        &emit::rb("g1_a", 64, 64),
        &Stk::<KernelTag>::kernel(64_usize, 64_usize, "g1_w"),
        &emit::rb("g1_o", 64, 64),
        None,
    )
    .expect("assemble_matmul builds");
    assert_eq!(fit.time, 1, "64^3 must fit LX in one trip");
    superdsc::write_dxp_input(&root.join("fit64"), &[fit], superdsc::FoldGrouping::Split).unwrap();
    // (B) OVERFLOWING but TILEABLE-ON-`out` — must overflow the full per-core tile
    //     yet fit once `out` is tiled to sticks (i.e. the activation a=per_core_mb·K·2
    //     must itself fit; large-K shapes that need K-PSUM correctly `Err`). Probe
    //     real-ish shapes and bake the FIRST tileable-overflow one.
    let candidates: &[(u32, u32, u32, u32, &str)] = &[
        (384, 49152, 576, 1, "lm_head_smollm2"), // vocab proj, small K=576
        (512, 12288, 768, 1, "wide_outproj"),
        (256, 16384, 1024, 1, "wide_k1024"),
    ];
    let mut wrote_b = false;
    for &(m, n, k, b, label) in candidates {
        let s = superdsc::matmul_cost_split(
            b,
            m,
            n,
            k,
            <ktir_superdsc::device_gen::Gen1 as ktir_superdsc::device_gen::DeviceGen>::CORES,
        );
        let per_core_mb = (m / s.m).max(1) as u64;
        let per_core_out = (n / s.n) as u64;
        let kk = k as u64;
        let full = per_core_mb * kk * 2 + kk * per_core_out * 2 + per_core_mb * per_core_out * 2;
        // resident at single 64-stick out tile (a is FIXED — the tileability gate):
        let stick = per_core_mb * kk * 2 + kk * 64 * 2 + per_core_mb * 64 * 2;
        eprintln!(
            "{label} {m}x{n}x{k} b{b}: split={s:?} per_core_out={per_core_out} full={full} single_stick={stick} usable={USABLE_LX_BYTES}"
        );
        if full > USABLE_LX_BYTES && stick <= USABLE_LX_BYTES {
            let ov = superdsc::assemble_matmul::<ktir_superdsc::collective::TpWorld<1>>(
                "gate1b_mm",
                MatmulCounts { m, n, k, batch: b },
                &emit::rb("gb_a", m, k),
                &Stk::<KernelTag>::kernel(k as usize, n as usize, "gb_w"),
                &emit::rb("gb_o", m, n),
                None,
            )
            .expect("assemble_matmul builds");
            assert!(ov.time > 1, "{label} must time-tile");
            eprintln!("→ BAKING {label} as GATE-1b: time = {}", ov.time);
            superdsc::write_dxp_input(&root.join("ov_tiled"), &[ov], superdsc::FoldGrouping::Split)
                .unwrap();
            wrote_b = true;
            break;
        }
    }
    assert!(
        wrote_b,
        "no tileable-overflow candidate found — widen the probe list"
    );
    // (C) BROADCAST gate: multiply(x[m,cols], v[m,1 broadcast-over-cols]) — the
    //     RmsNorm/RoPE/Attn prerequisite. v's `out`=RedStick → alpha_=0 stick fold
    //     (broadcast read). Tests whether dxp accepts a broadcast operand.
    let bc = emit::assemble_broadcast_mul_gate::<ktir_superdsc::collective::TpWorld<1>>(
        "bcast_mul",
        ktir_superdsc::sdsc_abstract::RowCount::of_token_rows(ktir_superdsc::extent::Extent::lit(
            64,
        )),
        ktir_superdsc::sdsc_abstract::BlockCols::of_feature_cols(
            ktir_superdsc::extent::Extent::lit(256),
        ),
        "bc_x",
        "bc_v",
        "bc_o",
    )
    .expect("assemble_broadcast_mul_gate builds");
    eprintln!("→ BAKING broadcast-mul gate: time={}", bc.time);
    superdsc::write_dxp_input(&root.join("bcast"), &[bc], superdsc::FoldGrouping::Split).unwrap();
    // (D) RMSNORM gate: the full 5-op decomposition (the vendor's spyre_rms_norm formula with the
    //     device's own fused `exx2` head) over [m=64, hidden=576] (SmolLM2 hidden). Tests the
    //     multi-op + broadcast chain (exx2-reduce→add(eps)→rsqrt→broadcast-mul) on-card.
    let mut sym = 0i64;
    let rms = assemble_rmsnorm::<ktir_superdsc::collective::TpWorld<1>>(
        RowIsland {
            prefix: "gate",
            rows_e: ktir_superdsc::extent::Extent::lit(64),
            cols_e: ktir_superdsc::extent::Extent::lit(576),
            x: "rms_x",
            out_id: ktir_superdsc::place::SynthId::Act(7),
        },
        "rms_w",
        "eps",
        None,
        &mut sym,
        None,
        &mut ktir_superdsc::placement::LxScope::for_test(),
    )
    .expect("the card gate's rmsnorm chain lowers — there is nothing to bake otherwise");
    eprintln!("→ BAKING rmsnorm gate: {} ops", rms.len());
    superdsc::write_dxp_input(&root.join("rmsnorm"), &rms, superdsc::FoldGrouping::Split).unwrap();
    // (E) SLICE gate: add(x[:,0:64], x[:,64:128]) — the RoPE slice-operand probe.
    let sl = emit::assemble_slice_add_gate::<ktir_superdsc::collective::TpWorld<1>>(
        "slice_add",
        64,
        64,
        "sl_x",
        "sl_o",
    )
    .expect("assemble_slice_add_gate builds");
    eprintln!("→ BAKING slice-add gate: time={}", sl.time);
    superdsc::write_dxp_input(&root.join("slice"), &[sl], superdsc::FoldGrouping::Split).unwrap();
    eprintln!("wrote fit64, ov_tiled, bcast, rmsnorm, slice");
}
