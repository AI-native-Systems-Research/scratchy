//! The launch map (`placements.json`) — the ONE writer of the format.
//!
//! Pure JSON over `ktir_superdsc`'s own types: the writer carries no dxp edge, so every consumer
//! of the format — the dxp bake (`bake`), the card's replay path, the sweep test — shares this one
//! writer without linking the device compiler.

use crate::Error;

/// ⭐⭐⭐ THE ONE FILE A LAUNCH NEEDS AND `dxp_standalone` DOES NOT PRODUCE — each tensor's
/// `(segment, offset, size)`.
///
/// ⛔ WHY IT CANNOT BE DERIVED FROM THE DIRECTORY. `superdsc_exec::Executor::prepare` allocates ONE
/// device region per tensor segment and keeps `tensor_allocs` POSITIONAL — entry *i* backs the
/// program's logical segment *i*, with a 128 B placeholder even for an empty segment — so a launcher
/// has to know which segment each tensor lives in and at what offset inside it. The descriptors in
/// the directory carry ADDRESSES whose segment bases are symbolic until the launch's correction flits
/// patch them, so the map is not recoverable from them without re-deriving the emitter's own
/// addressing scheme. It IS, however, already computed in this crate's lowering: `layout::for_node`
/// builds it before any op is emitted, and this writes that same value out rather than a second
/// derivation of it.
///
/// The `spyrecode.json` beside it carries the rest (the program allocation, the init image, the
/// corrections and `job_bin_ptr`), so directory + this file is a complete launch input.
pub fn write_placements(
    dir: &std::path::Path,
    layout: &ktir_superdsc::placement::BundleLayout,
) -> Result<(), Error> {
    use std::fmt::Write as _;
    // Order-independent: `write_dir` also creates the directory, and which of the two runs first is
    // not a property this should depend on.
    std::fs::create_dir_all(dir).map_err(|e| Error {
        stage: "bake",
        message: format!("cannot create {}: {e}", dir.display()),
    })?;
    let mut s = String::new();
    // ⛔⛔⛔ THE SYNTHETICS MUST BE IN THE SEGMENT SIZE, and `layout.segment_bytes` DELIBERATELY
    // EXCLUDES THEM — its own comment says so: they are bump-allocated during lowering and "do not
    // exist yet" when the placement high-water is computed. The rmsnorm/silu decompositions mint
    // intermediates (`t{id}_sq`, `t{id}_silu`, ...) into the Intermediate segment DURING emission, so
    // a launch sized from the placements alone gives that segment a region the program stores PAST.
    //
    // MEASURED on the card, `rmsnorm_granite` with seg3 at the placement high-water: the launch is
    // accepted and the device raises a memory-access error on a store —
    // `HMI=STORE addr=0xd00 (26 flits) syndrome=0x1` — which is visible only once a tracing subscriber
    // exists for flex's completion thread. Without one it is a bare `sync rc=-1`.
    let synth = layout.synth.borrow();
    let mut seg_bytes = layout.segment_bytes;
    let intermediate = ktir_superdsc::placement::SegRole::Intermediate.segment();
    if intermediate < seg_bytes.len() {
        seg_bytes[intermediate] = seg_bytes[intermediate].max(synth.high_water());
    }
    s.push_str("{\n  \"segment_bytes\": [");
    for (i, b) in seg_bytes.iter().enumerate() {
        let _ = write!(s, "{}{}", if i == 0 { "" } else { ", " }, b);
    }
    s.push_str("],\n  \"step_bound_segs\": [");
    // ⭐ THE SEGMENTS A STEP WRITES FROM THE HOST — the layout's own fold (`BundleLayout::
    // step_bound_segs`, the ONE statement of the shadow law's verdict), written out so the
    // launcher reads it off the file rather than re-deriving it from the placement rows.
    for (i, b) in layout.step_bound_segs().0.iter().enumerate() {
        let _ = write!(s, "{}{}", if i == 0 { "" } else { ", " }, b);
    }
    s.push_str("],\n  \"places\": [\n");
    for (i, (tid, p)) in layout.placements.iter().enumerate() {
        let _ = writeln!(
            s,
            "    {{\"tid\": {}, \"role\": \"{:?}\", \"segment\": {}, \"bank\": {}, \"offset\": {}, \"size\": {}}}{}",
            tid,
            p.role,
            p.segment,
            p.bank,
            p.offset.get(),
            p.size,
            if i + 1 == layout.placements.len() {
                ""
            } else {
                ","
            }
        );
    }
    s.push_str("  ],\n  \"synth\": [\n");
    for (i, (name, off, size)) in synth.iter().enumerate() {
        let _ = writeln!(
            s,
            "    {{\"name\": \"{}\", \"segment\": {}, \"offset\": {}, \"size\": {}}}{}",
            name,
            intermediate,
            off.get(),
            size,
            if i + 1 == synth.len() { "" } else { "," }
        );
    }
    // ⛔⛔⛔ THE SCALARMUL SCALES, AND WITHOUT THEM A DECODER SILENTLY COMPUTES ITS OWN RESIDUAL.
    //
    // `Program::ScalarMul` does not put its constant in the descriptor: the `i`-th DISTINCT scale is a
    // `[1, 1]` fp16 at the reserved tid `scalarmul_scale_tid(i)` that the HOST binds, and the
    // pointwise `mul` reads it broadcast. A `places` row exists for it — so a launcher sees its
    // segment, offset and 2-byte size — but the row cannot say WHAT GOES IN IT, and the value is a
    // kernel constexpr the directory records nowhere else. Every unbound scale is therefore whatever
    // the segment held, and a zeroed segment makes it 0.
    //
    // MEASURED on card, `decoder_layer_one_flat` with all four scales unbound: the readback is the
    // INPUT `x` at `within_2pct = 1.0000`, max|err| 0.00195 — because `x + attn·RM` and `+ mlp·RM` both
    // scale by `RM = 0` and only the residual survives. It is byte-IDENTICAL with every one of the
    // seven weight tensors set to zero, and the weights themselves read back off the card correctly to
    // one DL16 ULP. So the bundle was right, the binding was right, and the answer was the identity —
    // a clean exit 0 with a plausible dynamic range, which is exactly the failure this file's own
    // header says a launch map exists to prevent.
    //
    // The tid is computed by the SAME function the emitter used (`scalarmul_scale_tid`) rather than
    // restated as `BASE - i`, so the two cannot drift apart.
    s.push_str("  ],\n  \"scalarmul_scales\": [\n");
    let scales = &layout.scalarmul_scales;
    for (i, v) in scales.iter().enumerate() {
        let _ = writeln!(
            s,
            "    {{\"tid\": {}, \"index\": {}, \"value\": {:?}}}{}",
            ktir_superdsc::reserved_tids::scalarmul_scale_tid(i),
            i,
            v,
            if i + 1 == scales.len() { "" } else { "," }
        );
    }
    s.push_str("  ]\n}\n");
    // ⛔⛔⛔ THE fp8 W8A8 CLAMP CONSTS, same gap as the scalarmul scales above. The fp8
    // activation-quantize chain reads three `[1, stick]` fp16 reserved consts — ±448 (E4M3
    // clamp bounds) and 1/448 (the amax reciprocal) — placed by `layout::for_regions` iff
    // a region states `is_fp8`. A `places` row says WHERE they live but not WHAT GOES IN
    // THEM, and scratchy's own producer records the cost of leaving them unbound: "clamp
    // consts never bound ⇒ garbage quant" (every clamp collapses to `min(x, 0)` and the
    // reciprocal to `recip(0) = inf`). The VALUES are the device's own E4M3 constants,
    // fixed by the format, not by any model or launch — so they are written out here for
    // the launcher to bind, the same treatment `scalarmul_scales` gets.
    if layout
        .placements
        .contains_key(&ktir_superdsc::reserved_tids::FP8_INV448_TID)
    {
        use ktir_superdsc::reserved_tids::{FP8_INV448_TID, FP8_NEG448_TID, FP8_POS448_TID};
        // Rewrite the closing brace to append the block, keeping the JSON valid.
        s.truncate(s.len() - "  ]\n}\n".len());
        s.push_str("  ],\n  \"fp8_consts\": [\n");
        let rows = [
            (FP8_POS448_TID, 448.0),
            (FP8_NEG448_TID, -448.0),
            (FP8_INV448_TID, 1.0 / 448.0),
        ];
        for (i, (tid, v)) in rows.iter().enumerate() {
            let _ = writeln!(
                s,
                "    {{\"tid\": {}, \"value\": {}}}{}",
                tid,
                v,
                if i + 1 == rows.len() { "" } else { "," }
            );
        }
        s.push_str("  ]\n}\n");
    }
    std::fs::write(dir.join("placements.json"), s).map_err(|e| Error {
        stage: "bake",
        message: format!(
            "cannot write {}: {e}",
            dir.join("placements.json").display()
        ),
    })
}
