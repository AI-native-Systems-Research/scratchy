// SPDX-License-Identifier: Apache-2.0
//! The per-model launch wiring, as SPYRE'S OWN TYPES — emitted by `#[forward]`
//! as a `static`, never parsed.
//!
//! ⛔ WHAT THIS REPLACES, AND WHY IT IS NOT A FILE FORMAT.
//!
//! Every fact below is a compile-time constant the macro already holds. It used
//! to hold them as the TYPED `SourceBinding` enum, flatten them to JSON strings
//! (`{"id":7,"role":"prefix_k","layer":3}`), bake the string into the binary,
//! and have the worker `serde_json`-parse it back and `match role.as_str()`
//! into the same distinction it started as. A compile-time enum round-tripped
//! through runtime strings, on every model load.
//!
//! That round-trip is not merely wasteful, it is where model facts go to
//! disagree: the string form has no exhaustiveness, so a new role reaches the
//! worker as an unmatched `_ => {}` instead of a compile error, and the
//! `"{disk}.weight"` naming rule it carried could not express a bare
//! `nn.Parameter` (gemma-4's `layer_scalar`) or a non-default decoder root.
//!
//! So the roles are an ENUM here and the macro emits values of it. Adding a
//! role breaks every match that must learn it, at build time, in one place.

use crate::bundle_code as bundle;
use crate::lower_subtile_tape_to_superdsc::{
    FP16_ELEMS_PER_STICK, row_footprint_bytes, row_stick_bytes,
};
pub use ktir_superdsc::element_arrangement::{
    DL16TOFP32_PERMUTATION, ElementArrangement, dl16tofp32_stagger,
};
use ktir_superdsc::sdsc_abstract::SchedulerBlockTokens;
use ktir_superdsc::superdsc_opspec::Df;
use scratchy_tensors::GpuTensor;
pub use scratchy_triton_splice::BankRows;

// The query's extent pair and its two halves, re-exported for the wiring's own emission: the
// models crate (where `#[forward]` expands) names every wiring type through this crate's root,
// and `PagedStep` carries the pair ([`PagedStep::extent`]) — so its literal needs the types in
// reach through the same prefix every other wiring type uses.
pub use ktir_superdsc::sdsc_abstract::{
    ContextPages, HeadWidth, QueryExtent, RotSign, RungCap, RungWidth, SignedSin, SinTable,
};
// The step's head facts, as the model facts state them — `PagedStep`'s literal names them through
// this same prefix.
pub use scratchy_triton_splice::{BlockSize, HeadDim, HeadGeometry, KvHeads, QueryHeads, RotDim};

/// ⭐ A SIN SOURCE'S TABLE FORM, AS BAKED — [`SinTable`] over the bake's `&'static` sign list (a
/// signed table's [`SignedSin::baked`], its width and one sign per stick of it), the fourth field
/// of every [`Wiring::sin_srcs`] entry. The stagers read it; nothing at run time derives it.
pub type BakedSinTable = SinTable<&'static [RotSign]>;

/// The staged tensor of a linear layer, whatever its quant variant.
///
/// ⛔ NOT `LinearLayer::dense_weight()`, WHICH PANICS ON EVERY QUANT VARIANT.
/// That accessor exists for CUTLASS, which only takes dense bf16. Spyre stages
/// BYTES and retiles them for the PT array, so a quantized weight is not a
/// special case here — it is the point (fp8 W8A8 is the bandwidth win). A
/// `Result` rather than a panic because a variant with no single backing
/// tensor (a GGML concat of several) is a real "this model cannot be staged"
/// answer, not a bug to abort on.
pub fn linear_weight(l: &scratchy_layers::layers::LinearLayer) -> anyhow::Result<GpuTensor> {
    use scratchy_layers::layers::LinearLayer as L;
    Ok(match l {
        L::Dense(x) => x.weight,
        L::Fp8(x) => x.weight,
        other => anyhow::bail!(
            "spyre: linear weight variant {} has no single staged tensor",
            std::any::type_name_of_val(other)
        ),
    })
}

/// The fp8 code tensor — the 1-byte payload staged verbatim.
pub fn fp8_weight(l: &scratchy_layers::layers::Fp8AnyLinear) -> GpuTensor {
    use scratchy_layers::layers::Fp8AnyLinear as F;
    match l {
        F::Std(x) => x.weight,
        F::Block(x) => x.weight,
    }
}

/// The fp8 per-channel scale — the sibling of [`fp8_weight`], bound at the
/// `WeightScale` source of the same gemm.
pub fn fp8_scale(l: &scratchy_layers::layers::Fp8AnyLinear) -> GpuTensor {
    use scratchy_layers::layers::Fp8AnyLinear as F;
    match l {
        F::Std(x) => x.weight_scale,
        // The block-scaled variant names it `weight_scale_inv` — it stores the
        // RECIPROCAL, per the block-fp8 checkpoint convention.
        F::Block(x) => x.weight_scale_inv,
    }
}

// ── The MoE bundle tensors, one accessor per (bundle, tensor) ─────────────────
//
// A MoE bundle field holds SEVERAL tensors where every other weight kind holds one, so
// `superdsc_weights`'s per-source arms reach INSIDE the field through these. They return the
// tensor VERBATIM — staging (orientation, device-width pad) is the worker's, decided by the
// source's baked shape, exactly as for a single-tensor weight.

/// The gemma-4 router's dense `[num_experts, hidden]` projection.
pub fn gemma_router_gate(l: &scratchy_layers::layers_moe::GemmaRouterLayer) -> GpuTensor {
    l.gate
}

/// The gemma-4 router's `[num_experts]` per-expert score scale.
pub fn gemma_router_per_expert_scale(
    l: &scratchy_layers::layers_moe::GemmaRouterLayer,
) -> GpuTensor {
    l.per_expert_scale
}

/// The gemma-4 router's `[hidden]` RMSNorm gain on its input.
pub fn gemma_router_scale(l: &scratchy_layers::layers_moe::GemmaRouterLayer) -> GpuTensor {
    l.scale
}

/// The SwitchGLU experts' gate-projection codes, stacked `[E, out, in]`.
pub fn switch_glu_gate_w(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_gate_w
}

/// The SwitchGLU experts' gate-projection per-channel scale, stacked `[E, out, 1]`.
pub fn switch_glu_gate_s(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_gate_scales
}

pub fn switch_glu_up_w(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_up_w
}

pub fn switch_glu_up_s(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_up_scales
}

pub fn switch_glu_down_w(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_down_w
}

pub fn switch_glu_down_s(l: &scratchy_layers::layers_moe::SwitchGluExpertsLayer) -> GpuTensor {
    l.expert_down_scales
}

// ── WHAT THE BAKE PLACED ────────────────────────────────────────────────────

/// The bundle's own answers about what it placed.
///
/// ⛔ THE WORKER USED TO ASK THE ARTIFACT, ONE QUESTION AT A TIME. `load_inner` carried six
/// mutable locals — `prefill_uses_ones`, `prefill_ones_len`, `prefill_uses_identity`,
/// `decode_uses_identity`, `scalarmul_scales_v`, `baked_lm_head_ksplit` — each declared next to
/// the others, assigned inside a `#[cfg(feature = "spyre-hw")]` branch, and read somewhere else
/// entirely. Every one of them needed `#[allow(unused_mut, unused_assignments)]` to compile,
/// which is the shape of the problem: an `#[allow]` was load-bearing, and it is what let
/// `baked_lm_head_ksplit` go on being derived for a bind that no longer existed.
///
/// Asked once, here, where the artifact lives.
#[derive(Clone, Copy, Debug)]
pub struct BakeFacts {
    /// The bundle placed `ONES_REDUCE_TID` — it was emitted with the matmul-by-ones row sum, so
    /// the worker must bind the all-ones seg0 weight. NOT a runtime env: a bundle-vs-env mismatch
    /// leaves the matmul reading an unbound (zero) seg0, and `recip(0) = inf`.
    pub uses_ones_reduce: bool,
    /// Length in f32 elements of that placement (`size / 2`). The fp8-prefill L2 amax enlarges
    /// ONES to `[max(hidden, max fp8-K), stick]`, so binding only `hidden * 64` would leave
    /// down_proj's tail rows reading adjacent seg0 consts. `None` when unplaced — a placed
    /// `ONES_REDUCE` is at least a full stick of pairs, so `None` is exactly "unplaced".
    pub ones_reduce_len: Option<std::num::NonZeroUsize>,
    /// The bundle placed `IDENTITY_TID` — the KV cachewr / GQA-replicate matmul-by-identity.
    pub uses_identity: bool,
    /// granite ScalarMul multipliers; index `i` is const tid `scalarmul_scale_tid(i)`.
    pub scalarmul_scales: &'static [f32],
}

impl BakeFacts {
    /// A bundle that placed nothing — the KTIR-emulator path, which has no SuperDSC layout to
    /// ask. ⛔ NOT A DEFAULT FOR THE CARD PATH: `require_identity` refuses this on decode.
    pub const NONE: BakeFacts = BakeFacts {
        uses_ones_reduce: false,
        ones_reduce_len: None,
        uses_identity: false,
        scalarmul_scales: &[],
    };

    /// Read them off the generated layout.
    pub fn of(layout: &'static bundle::BundleLayout<'static>) -> Self {
        use crate::lower_subtile_tape_to_superdsc as sd;
        let ones = layout.place_of_tid(sd::ONES_REDUCE_TID);
        BakeFacts {
            uses_ones_reduce: ones.is_some(),
            ones_reduce_len: ones.and_then(|p| std::num::NonZeroUsize::new((p.size / 2) as usize)),
            uses_identity: layout.place_of_tid(sd::IDENTITY_TID).is_some(),
            scalarmul_scales: match &layout.scalarmul_scales {
                std::borrow::Cow::Borrowed(v) => v,
                // A generated layout is always `Cow::Borrowed`; the owned arm exists for the
                // emit-side type and cannot outlive this call, so it is not a case to serve.
                std::borrow::Cow::Owned(_) => &[],
            },
        }
    }

    /// ⛔ REFUSE a decode bundle with no identity. Every model with attention references `ident`
    /// unconditionally (`assemble_attn`'s GQA new_k/new_v replication), so a bundle that did not
    /// place it runs those matmuls against an UNINITIALISED buffer — silently wrong attention at
    /// every layer of every step, the "stable but incoherent" class. Not zero-safe, so not a
    /// default.
    pub fn require_identity(&self, what: &str) -> Result<(), String> {
        if self.uses_identity {
            return Ok(());
        }
        Err(format!(
            "superdsc decode bundle {what} did NOT place IDENTITY_TID, but assemble_attn's GQA \
             new_k/new_v replication references it unconditionally for every AttnDecode node — \
             decode would run with an unfilled identity buffer. Refusing to serve: \
             compute_bundle_layout's has_attn placement gate and this lookup have desynced."
        ))
    }

    /// The constant environment for a forward of `rows` rows at this geometry.
    ///
    /// One call instead of the eight-field literal both binders spelled out — and the two of them
    /// drifted twice before, each time leaving a placed constant unfilled on one path only
    /// (`IDENTITY_TID` and `ATTN_ZERO_TID`, both found on card).
    pub fn constant_env(
        &self,
        // ⭐ THE WHOLE WIRING, not just its geometry: the identity and rope-P tables are EMITTED
        // constants that live beside it, and taking them from the same static the geometry came
        // from is what stops a caller pairing one model's dims with another's tables.
        w: &'static Wiring,
        mq_pad: usize,
        // ⛔ THE LAUNCH'S ROWS. `reductions = rows > 1` decides whether the reduce constants are
        // bound at all, so a capacity here binds them on a decode step that never reads them.
        rows: StagedRows,
    ) -> ConstantEnv {
        ConstantEnv {
            hidden: w.geometry.hidden as usize,
            head_dim: w.geometry.head_dim as usize,
            mq_pad,
            uses_ones_reduce: self.uses_ones_reduce,
            ones_reduce_len: self.ones_reduce_len,
            uses_identity: self.uses_identity,
            rows: rows.get(),
            scalarmul_scales: self.scalarmul_scales,
            rope_class_hds: w.rope_class_hds,
            attn_class_hds: w.attn_class_hds,
            rms_invcols: w.rms_invcols,
        }
    }
}

/// ⭐ A BANK'S CHECKPOINT ROWS, STAGED AS ITS KERNEL BINDS THEM ([`Wiring::bank_pads`]) — each of
/// `rows.experts` experts' stated `[rows, cols]` disk rows (`stated`, `elem` bytes an element) copied
/// to the head of its staged `[rows, cols]`, every other byte zero: the staged bank's
/// `[experts · staged rows, staged cols]`.
pub fn stage_bank_rows(
    rows: &BankRows,
    stated: &[u8],
    elem: usize,
) -> Result<crate::host_buf::HostBuf, crate::host_buf::HostBufError> {
    use rayon::prelude::*;
    let [r, c] = rows.stated().map(|v| v.get() as usize);
    let [sr, sc] = rows.staged().map(|v| v.get() as usize);
    let mut out = crate::host_buf::HostBuf::zeroed(rows.staged_elems() as usize * elem)?;
    // One expert a task: each writes only its own staged rows.
    out.par_chunks_mut(sr * sc * elem)
        .zip(stated.par_chunks(r * c * elem))
        .for_each(|(staged, stated)| {
            for (to, from) in staged.chunks_mut(sc * elem).zip(stated.chunks(c * elem)) {
                to[..c * elem].copy_from_slice(from);
            }
        });
    Ok(out)
}

impl Wiring {
    /// ⭐ IS THE RUNG'S RESULT THE PICKED TOKEN ITSELF? — the one question the
    /// worker asks of [`Self::result_dtype`]. An integer result (the device
    /// argmax's `i32` idx stick today) states the device already picked: the
    /// step leaves the result on the device, reads the stick's raw bytes at
    /// this dtype, and the host's row-argmax is replaced by the stick's first
    /// word. Keyed on the DTYPE the result's own producer stated, never on the
    /// op's name — a second kernel with an index result rides the same branch.
    pub const fn result_is_index(&self) -> bool {
        matches!(
            self.result_dtype,
            scratchy_tensors::DType::I32 | scratchy_tensors::DType::U32
        )
    }

    /// The query-row CAPACITY this bundle was baked at — the embedding activation's placement rows.
    ///
    /// ⛔⛔⛔ THIS IS A CAPACITY, NOT THE ROW COUNT OF A LAUNCH, AND IT IS NOT WHAT THE TAPE
    /// STAGES. A decode step fills ONE row; a prompt chunk fills `mq`, which is at most this. I
    /// briefly made `forward_shape` take its `rows` from here on the reasoning that "the bundle
    /// already knows" — it knows how many rows it can HOLD. On granite that is 96, so every decode
    /// forward staged 96 rows of embedding, 96 rotary rows and a 96-row causal mask where one row
    /// was read, and the card stopped responding.
    ///
    /// Kept because the launch row count must be checked AGAINST it: a launch wider than the bake
    /// stages past the placement. That check is [`Wiring::forward_shape`]'s.
    pub fn baked_row_capacity(&self) -> RowCapacity {
        RowCapacity((self.tensor_shapes[self.embed_src as usize].0 as usize).max(1))
    }

    /// THE FORWARD TAPE FOR THIS BUNDLE.
    ///
    /// ⭐ EVERY FIELD IS GENERATED DATA. The shape used to be assembled in the worker out of a
    /// `BundleMeta` the worker had itself built by scanning the artifact; here it is a projection
    /// of the emitted wiring, so there is nothing for a second opinion to disagree with.
    pub fn forward_shape(
        &self,
        // ⛔ THE ROWS THIS LAUNCH FILLS — 1 for a decode step, `mq` for a prompt chunk. NOT the
        // bundle's capacity: see [`Self::baked_row_capacity`], which this is checked against.
        rows: StagedRows,
        n_consts: usize,
    ) -> crate::forward_tape::ForwardShape {
        self.forward_shape_within(
            self.baked_row_capacity(),
            rows,
            self.paged.iter().map(|p| p.step).collect(),
            n_consts,
        )
    }

    /// [`Self::forward_shape`] with the capacity and the paged step supplied by the CALLER rather
    /// than read off this wiring.
    ///
    /// ⭐ WHY A CALLER MAY KNOW BETTER. A decode batch rung is the same tape baked at `B` rows and is
    /// addressed by fingerprint, not through a wiring — so `Wirings.decode` carries every rung's
    /// tensor ids correctly while carrying only the single-request graph's ROW COUNT and step. A
    /// launch on the `B`-row rung is legitimate and [`Self::baked_row_capacity`] answers 1 for it, so
    /// checking against the wiring rejects a correct launch; and its step is the batch's, at the walk
    /// of the body that runs ([`PagedStep::on_batch_body`]).
    ///
    /// ⛔ THE GUARD IS NOT WEAKENED, IT IS POINTED AT THE RIGHT NUMBER. `RowCapacity` still has no
    /// integer door: the only way to obtain one is this wiring's own placement
    /// ([`Self::baked_row_capacity`]) or a baked rung width
    /// ([`RowCapacity::of_baked_rung`]) — both artifact-derived. A caller cannot widen the check by
    /// arithmetic.
    pub fn forward_shape_within(
        &self,
        // The rows the bundle ACTUALLY RUNNING was baked to hold. Equal to
        // [`Self::baked_row_capacity`] whenever the wiring describes that bundle.
        cap: RowCapacity,
        // ⛔ THE ROWS THIS LAUNCH FILLS — 1 for a decode step, `mq` for a prompt chunk.
        rows: StagedRows,
        // The steps of the body that runs — this wiring's own for its own bundle, one per
        // attention class, already at the body's baked walk (`PagedStep::on_sequence_body`).
        paged: Vec<PagedStep>,
        n_consts: usize,
    ) -> crate::forward_tape::ForwardShape {
        assert!(
            cap.admits(rows),
            "forward tape asked for {} row(s) from a bundle baked to hold {}: every host buffer \
             would be staged at a shape the placement cannot take",
            rows.get(),
            cap.stated(),
        );
        crate::forward_tape::ForwardShape {
            rows: rows.get(),
            embed_src: self.embed_src,
            cos_srcs: self.cos_srcs,
            sin_srcs: self.sin_srcs,
            paged,
            n_consts,
            // The phase projects straight off the wiring's own field — the
            // tip's law: `phase: self.phase`, never a second derivation.
            phase: self.phase,
        }
    }
}

/// ⭐⭐⭐ WHETHER A BODY GATHERS — read off its own launch groups ([`Self::of_launch_groups`]), the
/// only door: a fact that differs per BODY, never asked of a bundle or a caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GathersKv(bool);

impl GathersKv {
    /// ⭐⭐⭐ THE **PER-BODY** ANSWER, off the body's own LAUNCH GROUPS — each group's
    /// `bundle::KvShifts::gathered`, which the emitter stamps on the fold group it built the gather into.
    ///
    /// ⛔ WHY A THIRD DOOR RATHER THAN REUSING THE LAYOUT ONE. [`Self::of_layout`] answers about a
    /// BUNDLE: `KV_BLOCK_INDEX_TID` is placed if ANY body of it gathers. A decode bundle holds a whole
    /// sk_bucket ladder of bodies plus their fold-fused twins, and which one a step runs is the
    /// selector's answer from the live context length — so the bundle's placement cannot answer "does
    /// the body I am about to launch gather", and answering it from the bundle is exactly the mistake
    /// this file has now recorded three times (see `superdsc_exec::Executor::step_body`).
    ///
    /// The ops are the right authority for the same reason `latch_paged_geometry` reads `page_slots` off
    /// them: a bake fact rides on the launch group it describes, so it cannot be true of a body that
    /// does not carry it.
    pub fn of_launch_groups(gathered: impl IntoIterator<Item = bool>) -> Self {
        GathersKv(gathered.into_iter().any(|g| g))
    }

    pub const fn get(self) -> bool {
        self.0
    }
}

// ── THE TWO ROW COUNTS, WHICH ARE NOT THE SAME NUMBER ───────────────────────

/// ⭐⭐⭐ THE TOKEN ROWS **ONE LAUNCH STAGES**.
///
/// ⛔ NAMED `StagedRows`, NOT `StagedRows`, BECAUSE THAT NAME IS TAKEN — `sdsc_abstract::
/// LaunchRows` is a borrowed view of a decode batch's rows (which request sits in which slot),
/// an entirely different thing that this same file already imports. Two types with one name, in
/// one module, differing only by crate path is the collision this whole newtype exists to
/// prevent; introducing one while fixing another would be its own joke. One for a decode step, `mq` for a prompt chunk.
///
/// ⛔ THIS IS NOT [`RowCapacity`], AND THE DIFFERENCE HAS NOW COST TWO BUGS IN ONE FILE.
/// A bundle is baked to HOLD some number of rows; a launch FILLS some number, at most that. Both
/// are `usize`, both are called "rows", and granite's decode bundle holds 96 while a decode step
/// fills 1 — so passing the wrong one is not a crash, it is a plausible number:
///
///   * `ForwardShape::rows` took the capacity, so every decode step staged 96 rows of embedding,
///     96 rotary rows and a 96-row causal mask into buffers one row is read from.
///   * `ConstantEnv::rows` took the capacity, so `reductions = rows > 1` was TRUE on the decode
///     path and bound two reduce constants the pre-tape decode binder never bound.
///
/// Both were written by the same hand, in the same file, from the same assumption — which is why
/// the fix is a TYPE and not two corrected call sites. There is no `From<usize>` and no
/// conversion from a capacity: the ways in are [`Self::of_launch`], at the site that knows how
/// many rows it is about to stage, and [`Self::of_rung`], a launch of a rung's every baked row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct StagedRows(usize);

impl StagedRows {
    /// The rows this launch fills. `None` at zero — a forward that stages nothing is not a
    /// forward, and zero is the value this hardware reads as a maximum.
    pub fn of_launch(rows: usize) -> Option<StagedRows> {
        (rows >= 1).then_some(StagedRows(rows))
    }

    /// The rows a launch of a `width`-row rung fills — every one of the rung's baked rows, which
    /// a launch binds whether live or padding. Total: a rung width is nonzero by type.
    pub const fn of_rung(width: RungWidth) -> StagedRows {
        StagedRows(width.count())
    }

    /// Exactly one row — a decode step. Named, so the common case cannot be spelled with a bare
    /// integer that a capacity could also be spelled with.
    pub const ONE: StagedRows = StagedRows(1);

    pub const fn get(self) -> usize {
        self.0
    }
}

/// ⭐ THE ROWS A BUNDLE WAS BAKED TO HOLD — its embedding activation's placement rows.
///
/// ⛔ A CEILING, NOT A COUNT. It answers "how wide a launch may this bundle take", and the only
/// thing it may be used for is checking a [`StagedRows`] against it. It deliberately has no
/// accessor that yields a bare `usize` usable as a row count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowCapacity(usize);

impl RowCapacity {
    /// Does this bundle admit a launch that wide?
    pub const fn admits(self, rows: StagedRows) -> bool {
        rows.0 <= self.0
    }
    /// For diagnostics only — a message saying how wide the bundle is.
    pub const fn stated(self) -> usize {
        self.0
    }

    /// ⭐ THE CAPACITY OF A **BAKED LADDER RUNG**, which is NOT readable from the wiring it runs
    /// through.
    ///
    /// A decode batch rung is the SAME TAPE baked at `B` rows, and the emitter says so outright:
    /// *"a rung is the same tape baked at B rows and is addressed by FINGERPRINT, not through this
    /// wiring"* (`codegen.rs`, the `slot.0` guard). So one `Wirings.decode` describes every rung's
    /// tensor ids correctly while describing only the single-request graph's ROW COUNT — and
    /// [`Wiring::baked_row_capacity`], which reads the embedding placement, therefore answers 1 for
    /// a launch that is legitimately `B` rows wide.
    ///
    /// ⛔ THIS IS THE REGRESSION THAT BROKE BATCHED DECODE. Before the KTIR unification the wiring
    /// slot was last-write-wins, and because rungs bake ASCENDING it happened to hold the WIDEST
    /// rung's wiring — so a batched launch passed the check by accident. Tightening that slot to the
    /// single-request graph (a correct fix: `ktir_decode_cb_*` was stamping `m_cap = 96`, making
    /// every single-token decode compute 96 activation rows) left the batched path checking its
    /// width against a wiring that no longer describes it, and a 2-row launch became
    /// *"forward tape asked for 2 row(s) from a bundle baked to hold 1"*.
    ///
    /// Minted ONLY from a [`RungWidth`](ktir_superdsc::sdsc_abstract::RungWidth) — a width that
    /// came from a manifest's own `RungSeqs`, i.e. from the artifact rather than from a host guess —
    /// so this cannot become a door for waving an arbitrary integer past the guard.
    pub fn of_baked_rung(width: ktir_superdsc::sdsc_abstract::RungWidth) -> RowCapacity {
        RowCapacity(width.count())
    }
}

/// One layer's KV pools — the K and V cache tensors its paged attention gathers from and its KV
/// write scatters into (see [`PagedStep`]).
///
/// ⛔ THE WORKER USED TO REDISCOVER THIS BY SEARCHING. It walked every manifest node for one whose
/// args mentioned the mask tensor and inferred the rest positionally. Emitted directly, it is two
/// integers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerWiring {
    pub prefix_k: u32,
    pub prefix_v: u32,
}

/// Model geometry, baked.
///
/// ⛔ THE WORKER USED TO RE-READ THIS FROM `config.json` AT RUNTIME
/// (`num_attention_heads`, `rope_theta`, `head_dim`, `num_hidden_layers`), each
/// behind an `unwrap_or` default — a SECOND source of truth against the bundle
/// that was lowered from the compiler's own bounds. When the two disagreed the
/// bundle won silently and the output was garbage. Baked from the same bounds
/// the tape was lowered at, they cannot disagree.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Geometry {
    pub hidden: u32,
    pub kv_dim: u32,
    pub vocab: u32,
    pub layers: u32,
    pub head_dim: u32,
    /// ⭐⭐⭐⭐⭐ THE QUERY-HEAD COUNT, baked — `num_attention_heads` from the same
    /// bounds the tape was lowered at.
    ///
    /// ⛔⛔⛔ NOT `hidden / head_dim`, WHICH IS WHAT EVERY HOST STAGING SITE USED TO
    /// DERIVE. That quotient is the head count only when the Q projection is SQUARE
    /// (`hidden == nqh·hd`) — true of granite/llama and false of gemma-4, whose
    /// `hidden` (3840) is not a multiple of any class's `nqh·hd` (16·256 = 4096,
    /// 16·512 = 8192). A host that stages the causal mask or the prefix mask tiled
    /// to `hidden/head_dim` head rows binds only that many of the baked `nqh·mq`
    /// rows — the bind guard refuses OVER-binds only, so the shortfall is silent,
    /// and the ops read the unstaged tail of an ADDITIVE mask as ZERO, i.e. as
    /// "no mask". MEASURED, gemma-4 tiny-allglobal (hidden 128, nqh 4, hd 64):
    /// the causal mask covered heads 0-1 and heads 2-3 ran with NO causal mask,
    /// every layer, prefill — card dump `sc` rows 22..43 unmasked, heads 0-1 exact.
    /// The fix is the count itself, baked here from the bounds, so the staged row
    /// count and the baked placement cannot disagree.
    pub nqh: u32,
    /// Rotary base, as bits — `f32` is not structurally-eq, so a `const`-able
    /// struct cannot hold one and still derive `Eq`. Read via [`Self::rope_theta`].
    pub rope_theta_bits: u32,
}

impl Geometry {
    #[inline]
    pub const fn rope_theta(&self) -> f32 {
        f32::from_bits(self.rope_theta_bits)
    }
}

/// ⭐ WHICH ROTARY TABLE A COS/SIN SOURCE CARRIES — the class of the layer(s) it
/// rotates. A uniform model has ONE class; a hybrid-attention arch (gemma-4:
/// sliding layers vs every-6th global layers) has TWO, and a table built from
/// the wrong one is silent garbage — the rotation multiplies Q/K by wrong
/// frequencies, which is fluent-but-wrong output, not a fault.
///
/// ⛔ NOT A `bool`. `local`/`global` are negations of each other and both are in
/// scope at every construction site — the exact shape that lets one land in the
/// other. The two classes here have DIFFERENT ARITY of parameters (the
/// proportional class carries its own rotated-dim count), which a bool cannot.
///
/// Every class's frequency law, from mlx `rope_utils.py` (the reference):
/// - `Default` — `freq_i = θ^(-2i/hd)` for the full head dim, NeoX pairing
///   (d, d+hd/2).
/// - `Proportional` — mlx `ProportionalRoPE`: `freq_i = θ^(-2i/hd)` for
///   `2i < rotated`, INFINITE past it (the pass-through lanes — identity, the
///   tail stays unrotated). The exponent's denominator is the FULL hd, not
///   `rotated`: that is the class's defining difference.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RotaryKind {
    /// The base class: full rotary at the class's own head dim and θ.
    Default {
        /// The class's head dim — the width of one head in THIS table's
        /// consumers (sliding: `head_dim`; a uniform model: `head_dim`).
        head_dim: u32,
        /// The class's rope base θ.
        theta_bits: u32,
    },
    /// mlx `ProportionalRoPE` — partial rotary whose exponent denominator is
    /// the FULL head dim (gemma-4 global layers: hd 512, rotated 128, θ 1e6).
    Proportional {
        head_dim: u32,
        theta_bits: u32,
        /// How many leading dims of the head actually rotate; the rest are
        /// pass-through (freq = ∞ ⇒ cos 1, sin 0).
        rotated: u32,
    },
}

impl RotaryKind {
    /// The class's head dim — the width one row of its table spans.
    pub const fn head_dim(self) -> u32 {
        match self {
            Self::Default { head_dim, .. } | Self::Proportional { head_dim, .. } => head_dim,
        }
    }

    /// The class's rope base θ, as bits (see [`Geometry::rope_theta_bits`]).
    pub const fn theta(self) -> f32 {
        match self {
            Self::Default { theta_bits, .. } | Self::Proportional { theta_bits, .. } => {
                f32::from_bits(theta_bits)
            }
        }
    }
}

/// The sin table a rope source of class `kind` is staged as, read off the class head dim's rotate
/// ([`ktir_superdsc::sdsc_abstract::RotateHalf::sin_table`]) by the bake and baked beside the
/// source ([`Wiring::sin_srcs`]). A head dim with no factored rotate is a build error naming the
/// model.
pub fn sin_table_of(kind: RotaryKind, model: &str) -> SinTable<Vec<RotSign>> {
    let hd = ktir_superdsc::sdsc_abstract::HeadWidth::of_whole_sticks_at_bake(
        u64::from(kind.head_dim()),
        model,
    );
    match ktir_superdsc::sdsc_abstract::RotateHalf::of(
        hd,
        ktir_superdsc::sdsc_abstract::Lanes::FP16,
    ) {
        Some(rotate) => rotate.sin_table(),
        None => panic!(
            "{model}: rotary class head_dim {} has no factored rotate-half form — its half \
             straddles a stick, so no rope can read its table",
            kind.head_dim()
        ),
    }
}

/// ⭐ THE PAGED STEP — what a paged forward's host fills each step, and the pool it fills it against.
///
/// The attention reads its keys and values out of each layer's K and V POOLS (the cache tensors,
/// head-major `[pages, nkvh, page_slots, hd]`), gathering the pages a request's block table names;
/// the KV writers scatter the step's rows into them first. spyre-inference's own operands carry the
/// step (`crate::paged_step` builds each as their metadata builder does): the PAGE INDEX TABLE
/// (`[walk, 32]` int32, block `i`'s page at column 0), the MASK STACK (`[walk, rows, page_slots]`
/// additive, one tile per walked block), the KV WRITE INDEX (`nkvh` `[rows]` int32 indices, one per
/// kv head), the QUERY ROW INDEX (`[rows]` int32) and `kv_row_pool` (`[pages, nkvh, 1]` int32); a
/// DECODE BATCH's attention reads `rep_row_ids`, `chunk_page_ids` and `mask_by_chunk` instead
/// ([`Self::paged_rows`], [`Self::batch`]). The pools themselves are never re-staged: the device writes them and they
/// persist across steps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PagedStep {
    /// ⭐ THE PAGES THE KERNEL VIEWS — the context's ([`ContextPages`], the attention kernel's own
    /// `NUM_PAGES`), minted with the step from the graph's cache and never re-placed: the one input
    /// every walk of this step is stated over ([`Self::walk_at`]), so the walk the host stages and
    /// the walk the kernel was compiled at are one law over one count.
    pub view: ContextPages,
    /// Pages in each layer's pools — the scheduler's block count. A step not yet placed holds its
    /// context's pool ([`Self::view`]'s pages — the pool law off the card, `pool_pages::of_bake`);
    /// the bake's pool once the step is placed over it ([`Self::over_pool`]).
    pub pages: crate::pool_pages::PoolPages,
    /// Token slots per page — the scheduler's block size.
    pub page_slots: u32,
    /// ⭐ THE CLASS'S HEAD GEOMETRY — the model facts' own value (query and kv heads, the head's
    /// width, and the query width they make, proven at its constructor), so the step states its
    /// kv heads, head width and query width once. Read through [`Self::nkvh`],
    /// [`Self::head_size`] and [`Self::q_width`].
    pub heads: HeadGeometry,
    /// Blocks of the page table this bundle's attention walks — the bake's
    /// `scratchy_triton_splice::walk_pages` for the rung, so at most the context's pages: the
    /// kernel's own `NUM_BLOCKS` type, nonzero by type.
    pub walk: scratchy_triton_splice::WalkBlocks,
    /// What the rows are: one sequence's, or a decode batch's — one token of each of `rows`
    /// sequences, read by `batched_decode_head_major` ([`Self::batch`]).
    pub paged_rows: crate::paged_step::PagedRows,
    /// ⭐ THE QUERY'S EXTENT PAIR — the rung's own `(per-request width, capacity)`, minted once
    /// at the bake from the rung and threaded here so the card stager and the layout state the
    /// per-request laws off the ONE pair the splice already checks against the graph
    /// ([`QueryExtent`]'s own doc). Its held product is the step's query rows ([`Self::rows`]),
    /// so the step states its rows once.
    pub extent: QueryExtent,
    /// The op's own sliding window (`None`: causal): a query at `p` attends `[p − window + 1, p]`.
    /// Every bound on the walk, the mask cutoff and the page table's first active block read this;
    /// minted from the op's mask by [`crate::lower_subtile_tape_to_ktir::paged_step_of_ir`].
    pub window: Option<std::num::NonZeroU32>,
    /// The step's class: its index among the graph's attention geometries
    /// (`scratchy_triton_splice::attn_step_classes`). A uniform model has only class 0 (the tids
    /// above); a hybrid's classes each get their own tables (`PagedStepTids::of_class`,
    /// `paged_window_of_class`).
    pub class: AttnClass,
}

/// ⭐ AN ATTENTION CLASS — a step's index among the graph's distinct attention step geometries
/// (`scratchy_triton_splice::attn_step_classes`'s order): the ONE index its tables' tids
/// (`PagedStepTids::of_class`), its packed windows' (`paged_window_of_class`) and its rolled body
/// (`RolledSuperDsc::bodies`) are all read by.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct AttnClass(u32);

impl AttnClass {
    /// Class 0 — the only class a uniform model has.
    pub const FIRST: AttnClass = AttnClass(0);

    /// The class at `index` of the graph's class list.
    pub const fn of_index(index: usize) -> AttnClass {
        AttnClass(index as u32)
    }

    /// The class's index into every per-class list.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl std::fmt::Display for AttnClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// ⭐ A PAGED STEP BY ITS ROWS' KIND — [`PagedStep::kind`]'s answer, exhaustive.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepKind {
    Sequence(SequenceStep),
    Batch(BatchStep),
}

/// ⭐ ONE SEQUENCE'S STEP — a [`PagedStep`] whose rows are one request's (or a packed rung's windows
/// of requests'). Minted only by [`PagedStep::kind`], so a sequence stager never re-checks the rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SequenceStep(PagedStep);

impl std::ops::Deref for SequenceStep {
    type Target = PagedStep;
    fn deref(&self) -> &PagedStep {
        &self.0
    }
}

/// ⭐ A DECODE BATCH'S STEP — a [`PagedStep`] whose rows are one token of each of its sequences, with
/// the chunking its batched kernel folds the walk by. Minted only by [`PagedStep::kind`], so a batch
/// stager never re-checks the rows nor re-derives the chunking.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BatchStep {
    step: PagedStep,
    chunking: crate::paged_step::BatchChunking,
}

impl BatchStep {
    /// The batch's chunking of its walk.
    pub const fn chunking(&self) -> crate::paged_step::BatchChunking {
        self.chunking
    }
}

impl std::ops::Deref for BatchStep {
    type Target = PagedStep;
    fn deref(&self) -> &PagedStep {
        &self.step
    }
}

/// ⭐ THE ROW POOL'S PAGE — the bytes one page of `kv_row_pool` holds on the card: the run of
/// [`INDEX_RUN_WORDS`](ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS) int32
/// words the decode walk's chained index copies per page. The ONE spelling of the per-page
/// bytes both the pool's placement ([`PagedStep::card_kv_row_pool_bytes`]) and the session's
/// residency ([`crate::pool_pages`]) read.
pub const KV_ROW_POOL_PAGE_BYTES: u64 =
    ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as u64 * 4;

/// ⭐ ONE KV POOL AS THE TAPE STATES IT — its tensor, its columns and its element format
/// ([`scratchy_triton_splice::KvPoolFormat`], read off the writer that fills it by
/// [`scratchy_triton_splice::kv_pool_formats`], the one statement every paged kernel's pool pointers
/// and the layout's placement read).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KvPool {
    pub tid: u32,
    pub cols: u32,
    pub format: scratchy_triton_splice::KvPoolFormat,
}

impl KvPool {
    /// ⭐ THE POOL'S PAGE — the bytes one page of this pool holds on the card: the scheduler's own
    /// block ([`SchedulerBlockTokens::REFERENCE`] slots) of rows, each its format's whole sticks
    /// ([`row_stick_bytes`] at [`scratchy_triton_splice::KvPoolFormat::df`]). The pool is allocated
    /// row-outermost, a flat buffer whose rows sit one after another and are never core-split, so a
    /// row is never the occupancy pad. The ONE statement both the bake's re-placement at its pool and
    /// the session's per-page residency ([`crate::pool_pages`]) read.
    pub fn page_bytes(self) -> u64 {
        u64::from(SchedulerBlockTokens::REFERENCE.get())
            * row_stick_bytes(self.cols, self.format.df())
    }
}

impl PagedStep {
    /// Query rows one forward of this bundle carries — its [`Self::extent`]'s held product, so
    /// the rows cannot disagree with the pair they are the product of.
    pub const fn rows(self) -> u32 {
        self.extent.graph_rows().get()
    }

    /// KV heads per layer — the class's geometry's.
    pub const fn nkvh(self) -> KvHeads {
        self.heads.kv_heads()
    }

    /// The head's width — whether a decode batch's fold may cut a page finer than its kv heads
    /// ([`crate::paged_step::BatchChunking::of`]). The class's geometry's.
    pub const fn head_size(self) -> HeadDim {
        self.heads.head_dim()
    }

    /// The query's row width, `q_heads · head_size` — what a decode batch's fold cuts a query row
    /// into whole sticks by ([`crate::paged_step::BatchChunking::of`]). The class's geometry's.
    pub const fn q_width(self) -> u32 {
        self.heads.q_width()
    }

    /// ⭐ THE STEP'S TABLES' TIDS — its class's own ([`scratchy_triton_splice::PagedStepTids::of_class`],
    /// class 0 on the reserved sentinels). A pure function of [`Self::class`], so the step stores the
    /// class alone: the tids cannot disagree with the class they belong to.
    pub fn tids(self) -> scratchy_triton_splice::PagedStepTids {
        scratchy_triton_splice::PagedStepTids::of_class(self.class.index())
    }

    /// The mask stack's tid ([`Self::tids`]).
    pub fn mask(self) -> u32 {
        self.tids().mask
    }

    /// The page index table's tid ([`Self::tids`]).
    pub fn page_table(self) -> u32 {
        self.tids().page_table
    }

    /// The KV write index's tid ([`Self::tids`]).
    pub fn write_rows(self) -> u32 {
        self.tids().write_rows
    }

    /// The query row index's tid ([`Self::tids`]).
    pub fn query_rows(self) -> u32 {
        self.tids().query_rows
    }

    /// `kv_row_pool`'s tid ([`Self::tids`]).
    pub fn kv_row_pool(self) -> u32 {
        self.tids().kv_row_pool
    }

    /// A decode batch's `rep_row_ids` tid ([`Self::tids`]).
    pub fn rep_rows(self) -> u32 {
        self.tids().rep_rows
    }

    /// A decode batch's `chunk_page_ids` tid ([`Self::tids`]).
    pub fn chunk_pages(self) -> u32 {
        self.tids().chunk_pages
    }

    /// A decode batch's `mask_by_chunk` tid ([`Self::tids`]).
    pub fn chunk_masks(self) -> u32 {
        self.tids().chunk_masks
    }

    /// The int32 zero stick staged beside `kv_row_pool` ([`Self::card_int32_zero_bytes`]).
    pub fn int32_zero(self) -> u32 {
        self.tids().int32_zero
    }

    /// The blocks the scheduler may hand out — every page but the null page
    /// ([`crate::paged_step::page_of_block`]).
    pub const fn host_blocks(self) -> u32 {
        self.pages.get() - 1
    }

    /// The pool's token capacity: every page's slots.
    pub const fn capacity(self) -> usize {
        self.pages.get() as usize * self.page_slots as usize
    }

    /// ⭐ THE STEP OVER THE BAKE'S POOL — this step at the pool's pages
    /// ([`crate::pool_pages::of_bake`]), every other field its own. A graph's step states its
    /// context's pages ([`crate::lower_subtile_tape_to_ktir::paged_step_of_ir`]); the step's pages
    /// are the bake's pool, which may hold fewer pages than the context: no request is scheduled
    /// past the pool (the engine's context law), and the batch rule is checked against it at
    /// placement ([`crate::lower_subtile_tape_to_superdsc::place_kv_pools_at`]).
    pub const fn over_pool(self, pool: crate::pool_pages::PoolPages) -> Self {
        PagedStep {
            pages: pool,
            ..self
        }
    }

    /// The positions the walk covers from its anchor. A step runs on the bundle when its
    /// [`span`](Self::span) fits: a causal step from any start whose end fits, a windowed step by
    /// its window's span.
    pub const fn reach(self) -> usize {
        self.walk.get() as usize * self.page_slots as usize
    }

    /// The positions the step's queries sweep, from the earliest query's anchor block
    /// ([`crate::paged_step::first_active`]) to the step's last position: `rows.end()` for a causal
    /// op, the window's span for a windowed one. What [`crate::paged_step`]'s check admits against
    /// [`Self::reach`].
    pub fn span(self, rows: &crate::paged_step::StepRows) -> usize {
        rows.end() - crate::paged_step::first_active(&self, rows) * self.page_slots as usize
    }

    /// A decode batch's chunking of this bundle's walk (`batched_decode_chunking`), derived from the
    /// rows and the walk so a rung's walk cannot leave a stale chunking behind; `None` for one
    /// sequence's rows.
    pub const fn batch(self) -> Option<crate::paged_step::BatchChunking> {
        match self.paged_rows {
            crate::paged_step::PagedRows::Batch => Some(self.chunking()),
            crate::paged_step::PagedRows::Sequence => None,
        }
    }

    /// The chunking law over this step's rows and walk — read through [`Self::batch`] and
    /// [`Self::kind`], the two places a batch's chunking is asked for.
    const fn chunking(self) -> crate::paged_step::BatchChunking {
        crate::paged_step::BatchChunking::of(
            self.rows(),
            self.walk.get(),
            self.nkvh(),
            self.q_width(),
            self.head_size(),
        )
    }

    /// ⭐ WHAT THIS STEP'S ROWS ARE, AS A TYPE — one sequence's ([`SequenceStep`]) or a decode batch's
    /// ([`BatchStep`], its chunking carried beside it). The ONE mint of either: every stager takes the
    /// kind it stages, so none re-checks the rows.
    pub const fn kind(self) -> StepKind {
        match self.paged_rows {
            crate::paged_step::PagedRows::Sequence => StepKind::Sequence(SequenceStep(self)),
            crate::paged_step::PagedRows::Batch => StepKind::Batch(BatchStep {
                step: self,
                chunking: self.chunking(),
            }),
        }
    }

    /// Whether this bundle's attention reads `kv_row_pool` — spyre-inference's dispatch: the decode
    /// kernel at one query row of one sequence does; the prefill kernel past it and the batched
    /// decode kernel do not.
    pub const fn reads_kv_row_pool(self) -> bool {
        self.rows() == 1 && self.batch().is_none()
    }

    /// The folded-cache row: kv head `h` of the token at `pos` lives at pool row `(page · nkvh + h)
    /// · page_slots + slot`, `page = blocks[pos / page_slots]`, `slot = pos % page_slots`, the
    /// head-major page layout the kernels address. Every stager reads this.
    pub fn cache_row(self, blocks: &[crate::paged_step::PoolPage], pos: usize, h: usize) -> usize {
        let slots = self.page_slots as usize;
        (blocks[pos / slots].get() as usize * self.nkvh().get() as usize + h) * slots + pos % slots
    }

    /// ⭐ THE NULL CACHE ROW — where a row with no request's KV write lands: [`NULL_SLOT`]'s own,
    /// the null page's reserved slot, so nothing an empty slot writes reaches a request's cache
    /// (the empty-slot law, `crate::paged_step`'s [`NULL_SLOT`]). The null spelling every stager
    /// of sparse slots consumes; `cache_row` at the null page's own slot.
    pub const fn null_cache_row(self, h: usize) -> usize {
        let slots = self.page_slots as usize;
        ((crate::paged_step::NULL_SLOT / slots) * self.nkvh().get() as usize + h) * slots
            + crate::paged_step::NULL_SLOT % slots
    }

    /// ⭐ THE WALK'S STEP ON THE CARD — the bytes one trip moves the mask tile, and so the pitch the
    /// card holds the trip's page ids at: the relaunch shifts every step source in the activation
    /// segment by that one step (`loop_fold`'s pitched index table). The stack is stick-major
    /// (`paged_step::card_mask`), so one trip's tile is its rows' sticks in every plane of it, 128 B
    /// a row: one request's `per_request` rows for a sequence's step (`[w, page_slots]` — at one
    /// request the extent's width IS the graph's rows, so the pitch is unchanged there), so page
    /// table row `i` sits at `i · w · 128` B (one int32 stick at decode), and `entries` of them for
    /// a decode batch (`[J, B, 1, 1, page_slots]`: one row per block slot and
    /// sequence, every kv head reading it through the kernel's broadcast), so chunk `c`'s ids sit at
    /// `c · entries · 128` B.
    pub const fn card_walk_step(self) -> u64 {
        let rows = match self.batch() {
            Some(c) => c.entries(),
            None => self.extent.per_request().get(),
        };
        rows as u64 * Df::Fp16.elems_per_stick() as u64 * 2
    }

    /// ⭐ THE WALK IN TRIPS — the splice's one law ([`scratchy_triton_splice::TripWalk::of`]) at the
    /// step's query rows a request, walk and kv heads: the prefill kernel's own `TRIP_BLOCKS` and the
    /// trips its body relaunches. A decode batch walks one row a sequence.
    pub const fn trip_walk(self) -> scratchy_triton_splice::TripWalk {
        let rows = match self.paged_rows {
            crate::paged_step::PagedRows::Sequence => self.extent.per_request().get(),
            crate::paged_step::PagedRows::Batch => 1,
        };
        scratchy_triton_splice::TripWalk::of(rows, self.walk, self.nkvh(), self.head_size())
    }

    /// ⭐ ONE WINDOW'S PAGE TABLE ON THE CARD, in bytes — one row per walked block, each at the
    /// walk's card step ([`Self::card_walk_step`]). The ONE size both the placement
    /// ([`Self::card_placements`]) and the card stager (`paged_step::card_step_sources`) read. A
    /// walk of several blocks a trip ([`Self::trip_walk`]) stages one row a trip, a prefix of it:
    /// the placement holds the pool's whole walk, and a shorter one may take a trip a block.
    pub const fn card_window_table_bytes(self) -> usize {
        self.walk.get() as usize * self.card_walk_step() as usize
    }

    /// ⭐ ONE WINDOW'S MASK STACK, in elements — `[walk · w, page_slots]`, `w` the extent's
    /// per-request width. The ONE count both the placement (at two bytes an fp16 element) and the
    /// card stager read.
    pub const fn card_window_mask_elems(self) -> usize {
        self.walk.get() as usize
            * self.extent.per_request().get() as usize
            * self.page_slots as usize
    }

    /// `kv_row_pool` on the card: each page's run of `nkvh` rows held at
    /// [`KV_ROW_POOL_PAGE_BYTES`] int32 bytes — the run the decode walk's chained index
    /// copies per page — the pool's pages at the one page law.
    pub const fn card_kv_row_pool_bytes(self) -> u64 {
        self.pages.get() as u64 * KV_ROW_POOL_PAGE_BYTES
    }

    /// The int32 zero stick on the card: one run of
    /// [`INDEX_RUN_WORDS`](ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS) i32 zeros,
    /// the add identity the decode walk's chained index copies each run against.
    pub const fn card_int32_zero_bytes(self) -> u64 {
        ktir_superdsc::emit::lower_ktir_to_superdsc::INDEX_RUN_WORDS as u64 * 4
    }

    /// ⭐ THE STEP'S CARD PLACEMENTS — `(tid, seat, bytes)` for every source this bundle's attention
    /// reads, sized for the step's own walk (a body walking fewer blocks stages and reads a
    /// prefix). The one statement the bake places by (`compute_bundle_layout`) and the card stagers
    /// ([`crate::paged_step::card_step_sources`], [`crate::paged_step::card_batch_sources`],
    /// [`crate::paged_step::card_statics`]) stage within; `self` is the bundle's own step, at its
    /// whole walk.
    pub fn card_placements(self) -> Vec<(u32, CardSeat, u64)> {
        let int32_stick = u64::from(scratchy_triton_splice::INT32_STICK);
        let sticks = |words: u64| words.div_ceil(int32_stick) * int32_stick * 4;
        let slots = u64::from(self.page_slots);
        let mut v = vec![(
            self.write_rows(),
            CardSeat::Step,
            sticks(u64::from(self.rows() * self.nkvh().get())),
        )];
        match self.batch() {
            Some(c) => {
                let (chunks, entries) = (u64::from(c.num_chunks), u64::from(c.entries()));
                v.extend([
                    (
                        self.rep_rows(),
                        CardSeat::Step,
                        sticks(u64::from(c.index_rows())),
                    ),
                    (
                        self.chunk_pages(),
                        CardSeat::Step,
                        chunks * self.card_walk_step(),
                    ),
                    (
                        self.chunk_masks(),
                        CardSeat::Step,
                        chunks * entries * slots * 2,
                    ),
                ]);
            }
            None => {
                // One row per window at its own window tid of the step's class
                // (`paged_window_of_class`), each the one-request size, packed in window order
                // after the write rows. Window 0's tids are the class's step tables, so one class
                // at one request is unchanged.
                let w = u64::from(self.extent.per_request().get());
                let windows = u64::from(self.extent.requests().get());
                use scratchy_triton_splice::WindowTable as W;
                let window_tid = |r: u64, table: W| {
                    scratchy_triton_splice::paged_window_of_class(
                        self.class.index(),
                        r as u32,
                        table,
                    )
                };
                for r in 0..windows {
                    v.extend([
                        (
                            window_tid(r, W::PageTable),
                            CardSeat::Step,
                            self.card_window_table_bytes() as u64,
                        ),
                        (
                            window_tid(r, W::Mask),
                            CardSeat::Step,
                            self.card_window_mask_elems() as u64 * 2,
                        ),
                        (window_tid(r, W::QueryRows), CardSeat::Step, sticks(w)),
                    ]);
                }
            }
        }
        // The int32 zero first: its bytes are the pool's page count's for no pool, so it is placed
        // where no page count reaches, and `kv_row_pool` — the pool's pages long — is the last
        // placement of its segment, growing in place at the end.
        if self.reads_kv_row_pool() {
            v.extend([
                (
                    self.int32_zero(),
                    CardSeat::Static,
                    self.card_int32_zero_bytes(),
                ),
                (
                    self.kv_row_pool(),
                    CardSeat::Static,
                    self.card_kv_row_pool_bytes(),
                ),
            ]);
        }
        v
    }

    /// The walk of a body sweeping `swept` slots at `per_request` width: the splice's
    /// [`scratchy_triton_splice::walk_of_sweep`] over [`Self::view`], the step's window and page
    /// size. `None` when `swept` is no whole number of pages or reaches past the view.
    ///
    /// A windowed body walks its own bound
    /// ([`window_walk_blocks`][crate::paged_step::window_walk_blocks]), not the rung's sweep; never
    /// widening. Read through [`Self::staged_walk`], at the bake only.
    fn walk_at(self, swept: u32, per_request: u32) -> Option<scratchy_triton_splice::WalkBlocks> {
        (swept > 0
            && swept.is_multiple_of(self.page_slots)
            && swept / self.page_slots <= self.view.get())
        .then(|| {
            scratchy_triton_splice::walk_of_sweep(
                swept,
                self.rows(),
                self.view.get(),
                per_request,
                self.window,
                self.page_slots,
            )
        })
        .and_then(std::num::NonZeroU32::new)
        .map(scratchy_triton_splice::WalkBlocks::new)
    }

    /// The walk this step is staged at for a body sweeping `swept` slots: the bake's one evaluation
    /// of [`Self::walk_at`] at the step's own extent, recorded on the rung
    /// ([`crate::bundle_code::RungBody::walk`]) so nothing at run time re-derives it. `None` when
    /// `swept` is no walk of the view.
    pub fn staged_walk(self, swept: u32) -> Option<scratchy_triton_splice::WalkBlocks> {
        self.walk_at(swept, self.extent.per_request().get())
    }

    /// The step at a body's baked walk — the bake's view of the body it stages.
    pub const fn at_walk(self, walk: scratchy_triton_splice::WalkBlocks) -> PagedStep {
        PagedStep { walk, ..self }
    }

    /// ⭐ ONE SEQUENCE'S LAUNCH of a `width`-row rung at its body's baked walk — one request of
    /// `width` rows ([`QueryExtent::one_request`]), the step as the kind its launch is, so the
    /// sequence stager takes it without asking. Total: the walk is the bake's
    /// ([`crate::bundle_code::RungBody::walk`]) and the pair is the width's.
    pub const fn on_sequence_body(
        self,
        width: RungWidth,
        walk: scratchy_triton_splice::WalkBlocks,
    ) -> SequenceStep {
        SequenceStep(PagedStep {
            extent: QueryExtent::one_request(width),
            paged_rows: crate::paged_step::PagedRows::Sequence,
            walk,
            ..self
        })
    }

    /// ⭐ A DECODE BATCH'S LAUNCH of a `width`-row rung at its body's baked walk — `width` requests
    /// of one row each ([`QueryExtent::one_row_each`]), its chunking carried beside it. Total.
    pub const fn on_batch_body(
        self,
        width: RungWidth,
        walk: scratchy_triton_splice::WalkBlocks,
    ) -> BatchStep {
        let step = PagedStep {
            extent: QueryExtent::one_row_each(width),
            paged_rows: crate::paged_step::PagedRows::Batch,
            walk,
            ..self
        };
        BatchStep {
            step,
            chunking: step.chunking(),
        }
    }

    /// ⭐ A WAVE'S LAUNCH at its body's baked walk — the packed rung's wiring's OWN pair, kept
    /// verbatim: the bake minted `(w, s)` for this rung ([`QueryExtent`]'s own law) and a wave
    /// launch IS that pair, so only the walk is the body's. Total.
    pub const fn on_body_packed(self, walk: scratchy_triton_splice::WalkBlocks) -> SequenceStep {
        SequenceStep(PagedStep {
            walk,
            paged_rows: crate::paged_step::PagedRows::Sequence,
            ..self
        })
    }
}

/// Where a paged step's card source sits ([`PagedStep::card_placements`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CardSeat {
    /// Beside the activations: staged every step, and moved by a walk's relaunch.
    Step,
    /// In the segment NEITHER relaunch shifts — not a layer's (which moves the weight and KV
    /// segments to that layer's copies) and not a walk's (which moves the step's tables): staged once,
    /// at load, and read at its placement by every layer and every trip.
    Static,
}

/// Everything the worker needs to launch one baked bundle, emitted whole.
pub struct Wiring {
    /// Tensor id of the logits.
    pub result: u32,
    /// ⭐ THE RESULT'S OWN DTYPE — the fact that decides how the worker reads the
    /// rung's answer back ([`Self::result_is_index`] is the one question asked of
    /// it). Stated by the result producer's own kernel signature when a spliced
    /// kernel produced the result, and the f16 row every native lm-head tail
    /// emits otherwise.
    ///
    /// ⛔ THE ROW REMAINS A PLACED TENSOR, READABLE BY TID, when the result is an
    /// index stick: the answer re-point is the greedy contract's redirect of the
    /// ANSWER (the host reads the picked token, not the row it was picked from),
    /// never a deletion of the row. Any consumer that needs the row can still
    /// name its tid and read it; the mint widens it, places it, and leaves every
    /// writer exactly where it was.
    pub result_dtype: scratchy_tensors::DType,
    /// Tensor ids `0..num_sources` are caller-filled.
    pub num_sources: u32,
    /// The AttnDecode runtime length mask, if the model has a maskable decode.
    pub attn_mask: Option<u32>,
    /// The paged steps' sources and pools, one per attention class, class-sorted (widest window
    /// first; see [`PagedStep`]) — a hybrid-attention model's geometries each carry their own
    /// tables, the reference's one `SpyreAttentionMetadataBuilder` per kv-cache group. A uniform
    /// model carries exactly one, at class 0's sentinel tids. EMPTY for a graph with no attention.
    /// Each step carries its own pool statics on the card ([`BakedPagedStep`]).
    pub paged: &'static [BakedPagedStep],
    /// Baked `valid_len - 1`; a worker overrides per generated token.
    pub decode_position: u32,
    /// `[rows, cols]` per tensor id.
    pub tensor_shapes: &'static [(u32, u32)],
    /// The host-gathered hidden row's source id.
    ///
    /// ⛔ THE ANSWER, NOT THE DATA TO COMPUTE IT FROM. This used to be a
    /// `&[Source]` role array that the worker SCANNED at every model load
    /// (`.position(|s| matches!(s, EmbeddedHidden))`) — a compile-time fact
    /// re-derived at runtime, which is the same tell as the JSON `role`
    /// strings this replaced, just with a nicer type. The roles are still an
    /// exhaustive enum where they belong: in the macro, over `SourceBinding`.
    pub embed_src: u32,
    /// Rotary `cos` / `sin` sources as `(id, full column width, rotary class)`.
    /// GQA gives more than one width (Q vs K), so this is a list, not a pair;
    /// a hybrid-attention arch (gemma-4) additionally gives CLASSES different
    /// rotary tables, so every source carries its own [`RotaryKind`]. A SIN source also carries
    /// the table its rope reads ([`BakedSinTable`] — signed for a rotate of stick moves, plain for a
    /// lane factor's), baked here so every stager reads one fact.
    pub cos_srcs: &'static [(u32, u32, RotaryKind)],
    pub sin_srcs: &'static [(u32, u32, RotaryKind, BakedSinTable)],
    /// Per-layer AttnDecode wiring, in layer order.
    pub layers: &'static [LayerWiring],
    pub geometry: Geometry,
    /// The kernel-table class sets: the distinct head dims of ropes that read a P table (empty, or
    /// `[64]`), and the distinct attention head dims, each descending. Rope class `i` is
    /// `rope_p_class_tid(i)`, attention class `i` is `identity_class_tid(i)`; class 0 is the
    /// sentinel.
    ///
    /// ⛔ THE TABLES ARE BUILT AT LOAD, NOT BAKED AS LITERALS — a hybrid model's widest attention
    /// class is `hd = 512` (gemma-4 production), and a 512² table is 262,144 f32 literals for one field,
    /// which is the expansion-cost rule broken in its most expensive form. The bake carries the
    /// class HEAD DIMS (a handful of u32s); `constant_acts` stages each class's table at load
    /// through the SAME shared helpers the emission used (`stage_kernel_table` + `rope_p_entry`),
    /// so the value and the proof still cannot drift — and [`Wiring::verify_kernel_tables`]
    /// cross-checks the class set against the PLACEMENTS the bake made.
    ///
    /// (This replaces the two baked single-table fields `identity: &[f32]` / `rope_p: &[f32]`:
    /// they were staged at the BASE head dim while the placement was sized at the MAX — the
    /// gemma-4 defect, a `[64,64]` table in a `[128,128]` placement with the wide class reading
    /// zeros.)
    pub rope_class_hds: &'static [u32],
    pub attn_class_hds: &'static [u32],
    /// `1/hidden` broadcast over one stick — the mq>1 sum-based amax pre-scale. A pure function of
    /// `hidden`, formerly `vec![1.0 / h as f32; 64]` per forward.
    pub rms_invcols: &'static [f32],
    /// The ScalarMul weight folds the baked programs carry: `(tensor id, multiplier)` for each
    /// matmul weight the worker must scale at load — `(x·W)·s == x·(W·s)`, so the folded
    /// multiplier's device op is gone and the scale rides the staged weight bytes instead
    /// ([`crate::spyre_load`]'s `stage_bound_weights` applies it, the one runtime half of the fold).
    ///
    /// ⛔ THE MULTIPLY IS POST-STAGING, PRE-CARD — the same staged fp16 bytes the un-folded bundle
    /// would have shipped, times the multiplier, once, at load. Not a per-forward cost and not a
    /// requantize: dense weights scale in place, fp8 dequant rows scale their `ws` row.
    pub weight_scale_folds: &'static [(u32, f32)],
    /// EVERY compile-time scalar this program's KTIR reads, in registry order: entry `i` is bound at
    /// `lower_subtile_tape_to_superdsc::scalarmul_scale_tid(i)` as a `[1,1]` fp16 — the model's own
    /// multipliers and RMSNorm epsilons, exactly the set and order `subtile→superdsc` registers.
    ///
    /// ⛔ NOTHING IS SEEDED AND NOTHING EXTRA IS PUSHED, because the INDEX IS THE DEVICE TID. Two
    /// algebraic identities were once seeded at the front for this construction's `linalg.*` `outs`
    /// seeds; those are immediates now, and so are the rmsnorm epsilon and the attention multiplier
    /// that the PROGRAM states (`f32_splat`, `self.scalar`) — the descriptor still reads the epsilon
    /// from this registry, via a carried slot.
    ///
    /// ⛔ IT IS HERE BECAUSE A ScalarMul SCALE REACHES THE DEVICE AS A BOUND `[1,1]` CONST — that is
    /// `subtile→superdsc`'s own mechanism, so those constants appear in `func.arguments` like any
    /// other buffer and BOTH consumers must fill them: the card through [`constant_steps`], the
    /// emulator through its own source binding. `BakeFacts` carries the same list for the card off the
    /// `BundleLayout`; this is the copy the emulator path has, on a program it resolved by fingerprint
    /// rather than through a layout it never asks for.
    pub scalarmul_scales: &'static [f32],
    /// ⭐ THE DENSE fp8 K-PADS — for every arity-3 MatmulTile weight whose contraction k is not a
    /// whole 128-elem SEN143_FP8 stick: `(source id, k_pad)`. The FIRST fp8 model with a
    /// non-legal K is gemma-4-26b (dense GeGLU DOWN, k=2112 → 2176): the quantize chain and the
    /// packed weight both run at `k_pad`, so the worker's staging must WIDEN the on-disk
    /// `[n, k]` buffer's INNER axis to match the retile — a strided rebuild, not the outer-axis
    /// `resize` the N-pad uses. Baked here (from the same `ir` the retile reads) because the
    /// bank/weight orientation is a BAKE fact the worker cannot re-derive from `tensor_shapes`
    /// alone. Empty for every 128-aligned model — granite, g8b
    /// and g12b stage byte-identically.
    pub fp8_k_pads: &'static [(u32, u32)],
    /// ⭐ THE BANKS STAGED WIDER THAN THEIR CHECKPOINT — `(source id, rows)` for every expert bank
    /// whose kernel binds more rows than its checkpoint states
    /// ([`crate::lower_subtile_tape_to_ktir::BundleWiring::bank_pads`]): each expert's stated
    /// `[rows, cols]` disk rows sit at the head of its staged ones, the rest zero. Empty for every
    /// model whose banks bind as stated.
    pub bank_pads: &'static [(u32, BankRows)],
    /// ⭐ THE LOAD-TIME CONSTANTS — `(tid, kind)` for every resident buffer the
    /// graph's own producer minted below the `SourceBinding` layer, staged ONCE
    /// at load, never a per-step source. Each entry carries the card bytes the
    /// bake derived through the kind's builder ([`LoadConst::card_bytes`]) at
    /// every seat of the wiring's world ([`BakedLoadConst`]), as interned rows,
    /// never as expanded literals. A second spliced kernel with staged tables adds one
    /// [`LoadConst`] kind and rides this same field — no new wiring surface, no
    /// per-op field, no consumer that names the op. The ids are the graph's own
    /// tensor ids (the same ids the placement pass places).
    pub load_consts: &'static [BakedLoadConst],
    /// ⭐ THE SAMPLER'S PER-STEP SEAT — `Some` exactly when the rung carries the
    /// token draw (the minted `Sample` node), naming the TWO sources the draw
    /// reads FRESH EVERY DECODE STEP. A NAMED CLASS, never a bare tid pair
    /// riding an arithmetic: the mint inserts the pair at the graph's source
    /// ceiling, and a consumer that recomputed those tids would be a second
    /// derivation free to disagree with the mint (the `weight_copies` one-mint
    /// law). The class is the source gate's own spelling too: the seat's tids
    /// count as filled ONLY when bound THIS STEP — a decode launch without a
    /// fresh seed/inv_t bind REFUSES LOUDLY (the PrefixMask precedent), never
    /// a held default, because a held seed row is a held TOKEN — every
    /// subsequent draw would repeat the same pick wherever temperature was
    /// live. EVERY rung carries one: the bake mints the draw into every rung it
    /// bakes (`mint_sample`, prefill and decode alike), and its codegen fails the
    /// build on a rung that arrives without it — so no launch asks whether a seat
    /// exists.
    pub sample_seat: SampleSeat,
    /// ⭐ THE FORWARD'S OWN PHASE — the same
    /// [`crate::forward_tape::ForwardPhase`] the tape's shape carries, spelled
    /// once here and projected into the shape (`phase: self.phase`, never a
    /// second derivation). `Decode` carries the chained head's stick sources
    /// ([`ChainWiring`], the mint's payload); `Prefill` is every unchained
    /// program, byte-identical behavior to before the mint existed.
    ///
    /// ⛔ THIS ONE FIELD IS THE WORKER'S WHOLE CONTRACT with the chain: on
    /// `Decode`, the per-step embed-row push is REPLACED by the sticks' seed
    /// (the decompose of the token the step feeds, bound through the raw u32
    /// channel) — the gather reads the sticks, never a host-pushed row. The
    /// per-step path STAGES the seed every step: an idempotent restatement of
    /// what the device's own ChainStage wrote (step t feeds the token step
    /// t-1 picked, which is exactly what step t-1's stage wrote into the
    /// sticks), so the first play — the prompt's final token, which no stage
    /// has written yet — is the one that matters. The block path stages the
    /// seed once per block; the device's own stage writes carry every step
    /// after.
    ///
    /// A decode wiring that reaches this field carries `Decode` BY
    /// CONSTRUCTION: the expansion's mint refuses any decode-slot rung that
    /// would not mint (untied embedding, no EmbeddedHidden source), so no
    /// emitted decode wiring exists without the chain.
    pub phase: crate::forward_tape::ForwardPhase,
}

/// The chained head's stick sources — the persistent state the mint threaded
/// between steps ([`Wiring::phase`]'s `Decode` payload). `s_src`/`l_src` are the
/// `[1, CHAIN_IDX_BLOCK]` SENUINT32 sources the ChainStage WRITES each step
/// and the EmbedRowGather READS the next: the slab-gather entry words and the
/// transposed row's own stick ramp. `k` is the entry count
/// (`chain_slab_entries`' answer for the graph's hidden, stated once at the
/// mint): both host seeds compute the s stick's lane pattern
/// `k·(t>>6) + (i mod k)` from it. `hidden` is the graph's own hidden width
/// (the EmbedRowGather node's own field, stated once at the mint): the l
/// seed's LANE RAMP `64·(i mod (hidden/64)) + (t&63)` reads its entry count
/// from it — the one spelling every l-law site shares, never re-derived
/// downstream. `replaces` is the row the chain REPLACED —
/// the caller-filled `[1, hidden]` source whose host filler the chain removed
/// (the tape's ChainSeed steps replaced the EmbedRow push), stated once at
/// the mint and read by the layout stamp's resident excuse and the bake's
/// binding-check arm; the worker never names it.
///
/// `block` is the table columns one rank's gather reads (the mint's own `block`): the widened
/// table's pad at a world of one, a rank's vocabulary block when the projection is split. With the
/// rank a session plays as, it is the rank's [`ChainBlock`] ([`chain_block`]) — the one fact the
/// tables and the seeds both decompose a pick through.
///
/// [`ChainBlock`]: scratchy_subtile::subtile_ir::ChainBlock
#[derive(Clone, Copy, Debug)]
pub struct ChainWiring {
    pub s_src: u32,
    pub l_src: u32,
    pub k: u32,
    pub hidden: u32,
    pub replaces: u32,
    pub block: u32,
}

/// ⭐ THE BLOCK A SESSION'S CHAINED HEAD GATHERS — `width` columns at the origin of the rank `me`
/// plays as; the whole table for a session that plays no rank of a sharded world (`None`, the
/// executor's own `RankSeat` alone, in `scratchy_target_spyre_card::superdsc_exec`). One bake's
/// bundle serves every rank, and the rank lives only in the bytes each rank stages (its tables,
/// its seeds). The bake derives the tables once per seat of its world ([`seats`]), and a session
/// stages its own seat's image ([`BakedLoadConst::card`]).
pub fn chain_block<T: crate::bundle_code::collective::World>(
    width: u32,
    me: Option<crate::bundle_code::collective::Rank<T>>,
) -> scratchy_subtile::subtile_ir::ChainBlock {
    use scratchy_subtile::subtile_ir::ChainBlock;
    me.map_or_else(
        || ChainBlock::whole(width),
        |r| ChainBlock::of_rank(width, r),
    )
}

/// ⭐ THE GRAPH'S OWN CHAIN FACT — read once off the mint by `chain_of_ir`
/// (lower_subtile_tape_to_ktir), the one derivation. `Chained` carries the
/// payload BY TYPE; `Unchained` is every graph the mint did not touch —
/// prefill walks, batch ladder rungs, the symbolic CB batch, the emulator
/// tapes — not a missing anything, the graph's own state: a graph landing
/// there is one of those or a defect to investigate, never a silent
/// fallback. The EMITTER derives the forward phase from the SLOT
/// ([`Wiring::phase`]); this fact is the payload, and the two disagreeing is
/// the E0004 belt at emission.
#[derive(Clone, Copy)]
pub enum ChainFact {
    Chained { chain: ChainWiring },
    Unchained,
}

/// ⭐ A LOAD-TIME CONSTANT'S KIND — the shared builder that makes its bytes.
/// A kind names a BUILDER ([`Self::build`]), never a consumer: this enum is
/// the producer's statement of its host contract, translated once into the
/// generic [`Wiring::load_consts`] list, and everything downstream (the bake's
/// numeric gate, the worker's load staging) iterates the list op-blind,
/// choosing fp32-verbatim vs fp16-convert off the ENTRY'S OWN dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadConst {
    /// One of the sampler's twenty operand tables, by the kernel's operand
    /// order (the table's own position among the node's table inputs — the
    /// row, the seed and the temperature precede them and are never load
    /// constants). Bytes from [`sample_staged_tables`] — the one derivation
    /// every stager reads, so a table defect cannot hide on one leg only.
    /// `arrangement` is
    /// the BAKE'S OWN propagation fact (the propagation pass `ktir_superdsc::emit::whole_function::staggered_sources`): the table the
    /// sampler's staggered pointwise island reads lane-for-lane is staged
    /// ALREADY IN ITS ARRANGEMENT ([`dl16tofp32_stagger`]) — `build()` is pure
    /// in this field, so the worker stages what the bake states and decides
    /// nothing.
    SampleTable {
        vocab: u32,
        /// The RUNG'S OWN ROW COUNT — the mint's own `rows` fact (the solo rung
        /// at 1, every batched rung at its baked width). The ten UNIFORM tables
        /// (the hash multipliers, the wrap-fold's 2^8, the fold's five f32
        /// constants, the FEST clamp) stage the SAME word at EVERY row of a
        /// `[rows, 1]` table — the seed words' own class, so the door's `Col`
        /// operand mode reads row r's stick head like it does a seed word, at
        /// every band height (the auditor's 2026-10-27 ruling). The per-lane
        /// tables ignore it (their shapes are whole-row, functions of the vocab
        /// alone).
        rows: u32,
        operand: u8,
        arrangement: ElementArrangement,
    },
    /// One of the chained head's two decompose tables, by the ChainStage's
    /// operand order (1-based over the stage's table inputs, past the pick
    /// and the two sticks — the same convention as the sampler's nine).
    /// Bytes from [`chain_staged_tables`] — the one derivation every stager
    /// reads, so a table defect cannot hide on one leg only. `k` is the
    /// slab-gather entry count the mint stated into the node
    /// (scratchy-subtile's `chain_slab_entries` — the lane pattern's
    /// modulus; cited not linked, the leaf-crate law), and `hidden` is the
    /// graph's own hidden width (the EmbedRowGather node's own field, stated
    /// at the mint beside it — the l-tab's LANE RAMP
    /// `64·(i mod (hidden/64)) + (t&63)` reads its entry count from it), so
    /// the staging is self-contained: the fill never re-derives either.
    ///
    /// `block` is the mint's own block width ([`ChainWiring::block`]); the rank's origin is bound
    /// when the session stages the table ([`Self::build`]'s `me`).
    ChainStageTable {
        pad_vocab: u32,
        k: u32,
        hidden: u32,
        block: u32,
        operand: u8,
    },
    /// ⭐ A BUFFER A SPLICED KERNEL'S COMPILER PLACED — a lane ramp, an identity, a spilled index
    /// ([`triton_ktir::ir::BufferContents`]). Its values are the module's own record
    /// ([`triton_ktir::ir::BufferContents::initial`]), laid in the `[rows, cols]` frame the door
    /// reads the kernel's parameter at.
    CompilerBuffer {
        contents: triton_ktir::ir::BufferContents,
        rows: u32,
        cols: u32,
    },
}

/// ⭐ A SPLICED KERNEL'S BUFFER IN THE DOOR'S OWN FRAME — dense row-major `[rows, cols]` bytes laid by
/// the row-blocked address law at the dtype's own stick: the stick-padded rows the door's pad-up law
/// walks, a per-row column at each stick head, a one-row table its own bytes.
fn card_frame(bytes: &[u8], dt: scratchy_tensors::DType, rows: u32, cols: u32) -> Vec<u8> {
    let df = match dt {
        scratchy_tensors::DType::I32 => ktir_superdsc::superdsc_opspec::Df::SenUint32,
        scratchy_tensors::DType::F32 => ktir_superdsc::superdsc_opspec::Df::Fp32,
        _ => ktir_superdsc::superdsc_opspec::Df::Fp16,
    };
    let (rows, cols) = (rows as usize, cols as usize);
    let layout = ktir_superdsc::sdsc_abstract::StickLayout::row_blocked_df(rows, cols, df);
    let word = dt.size_bytes();
    let span = layout.dev_off(rows - 1, cols - 1) + 1;
    let mut out = vec![0u8; span.next_multiple_of(layout.lanes()) * word];
    for r in 0..rows {
        for c in 0..cols {
            let (src, dst) = ((r * cols + c) * word, layout.dev_off(r, c) * word);
            out[dst..dst + word].copy_from_slice(&bytes[src..src + word]);
        }
    }
    out
}

/// A compiler buffer's values as its dtype's bytes, row-major.
fn compiler_buffer_values(
    contents: triton_ktir::ir::BufferContents,
) -> (Vec<u8>, scratchy_tensors::DType) {
    use triton_ktir::ir::{FloatElem, Initial};
    match contents.initial() {
        Initial::I32 { values, .. } => (
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            scratchy_tensors::DType::I32,
        ),
        Initial::Float {
            elem: FloatElem::F16,
            values,
            ..
        } => (
            values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect(),
            scratchy_tensors::DType::F16,
        ),
        Initial::Float {
            elem: FloatElem::F32,
            values,
            ..
        } => (
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            scratchy_tensors::DType::F32,
        ),
    }
}

impl LoadConst {
    /// The const's bytes, true dtype, and `[rows, cols]` shape — ONE
    /// derivation per kind, shared by every stager (the bake's numeric gate
    /// and the worker's load staging both call here, so a defect cannot hide
    /// on one leg only). PURE IN THE ARRANGEMENT: a `Dl16ToFp32` entry's bytes
    /// come out already permuted into the stagger the consuming island reads,
    /// so every leg that calls here stages identical bytes by construction.
    ///
    /// `me` is the rank the staging session plays as (`None` alone): the chain's tables are its
    /// rank's [`chain_block`]; every other kind is the same on every rank.
    pub fn build<T: crate::bundle_code::collective::World>(
        &self,
        me: Option<crate::bundle_code::collective::Rank<T>>,
    ) -> (Vec<u8>, scratchy_tensors::DType, [usize; 2]) {
        match *self {
            LoadConst::SampleTable {
                vocab,
                rows,
                operand,
                arrangement,
            } => {
                let (bytes, dt, shape) = sample_staged_tables(vocab, rows)
                    .into_iter()
                    .nth((operand - 1) as usize)
                    .expect("the mint emits operand 1..=20 — the registry's own row");
                let bytes = match (dt, arrangement) {
                    // The stagger is an f32-word-stream fact; an f16 table never carries it.
                    (scratchy_tensors::DType::F32, ElementArrangement::Dl16ToFp32) => {
                        let words: Vec<f32> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|p| f32::from_le_bytes(*p))
                            .collect();
                        dl16tofp32_stagger(&words)
                            .into_iter()
                            .flat_map(|w| w.to_le_bytes())
                            .collect()
                    }
                    _ => bytes,
                };
                (bytes, dt, shape)
            }
            // The fill reads the kind's own `hidden` — the ramp's entry
            // count, the mint's own statement — never re-derived here.
            LoadConst::ChainStageTable {
                pad_vocab,
                k,
                hidden,
                block,
                operand,
            } => {
                let (bytes, dt, shape) =
                    chain_staged_tables(pad_vocab, k, hidden, chain_block(block, me))
                        .into_iter()
                        .nth((operand - 1) as usize)
                        .expect("the mint emits operand 1..=2 — the registry's own row");
                (bytes, dt, shape)
            }
            // The dense form: the record's values, row-major in the frame. The mint proved the
            // record's count is the frame's (`rows · cols`).
            LoadConst::CompilerBuffer {
                contents,
                rows,
                cols,
            } => {
                let (bytes, dt) = compiler_buffer_values(contents);
                (bytes, dt, [rows as usize, cols as usize])
            }
        }
    }

    /// The ten UNIFORM `[rows, 1]` tables — the seeds' own class, by the
    /// kernel's operand order: `hc1`/`hc2`/`hc3`/`c256` (10..=13) and
    /// `fm8`/`ftop`/`fzero`/`fhalf`/`fm22` (15..=19) are 4-byte words, `cmin`
    /// (20) is the fp16 clamp. Every other operand is whole-row (`lane` is
    /// 14) or `[1, BLOCK]` — their staging is verbatim, never spread.
    pub fn is_uniform_col(&self) -> bool {
        match *self {
            LoadConst::SampleTable { operand, .. } => {
                (10..=13).contains(&operand) || (15..=20).contains(&operand)
            }
            // The chain's decompose tables are whole-row multi-stick ramps —
            // never the seeds' one-word-per-row class.
            LoadConst::ChainStageTable { .. } => false,
            // A compiler buffer is laid by its frame's address law in `card_bytes`, never the
            // seeds' spread.
            LoadConst::CompilerBuffer { .. } => false,
        }
    }

    /// ⭐ THE CARD FORM of this const's bytes — [`Self::build`]'s VALUES
    /// arranged the way the card's placements read them. The ten UNIFORM
    /// `[rows, 1]` tables spread to each row's stick head through
    /// [`stage_col_stick_heads`] — the seat's own law, ONE function for every
    /// card stager of the class — and every other table is verbatim (a
    /// whole-row table places exactly its bytes). The bake derives THIS form at
    /// every seat ([`BakedLoadConst`]) and the worker's `bind_load_consts`
    /// stages it; the emulator's legs stage
    /// [`Self::build`]'s dense form, the same split the seat already states
    /// (card: stick heads; emulator: packed at `[rows, 1]`).
    ///
    /// ⛔ A UNIFORM COL TABLE NEVER CARRIES THE STAGGER. The `Dl16ToFp32`
    /// arrangement is a lane-for-lane fact of a whole-row table the staggered
    /// pointwise island reads; a one-word-per-row table has no lane stream to
    /// permute, and a mark on one is a mint/propagation disagreement — refuse
    /// it, never permute the rows' words.
    pub fn card_bytes<T: crate::bundle_code::collective::World>(
        &self,
        me: Option<crate::bundle_code::collective::Rank<T>>,
    ) -> (Vec<u8>, scratchy_tensors::DType, [usize; 2]) {
        let (bytes, dt, shape) = self.build(me);
        // Only the sampler's own tables carry the uniform-col class; every
        // other kind — the chain's decompose ramps — falls through VERBATIM,
        // and a second such kind arrives here by this match failing to
        // compile, never by silently taking the per-row spread.
        let (rows, operand, arrangement) = match *self {
            LoadConst::SampleTable {
                rows,
                operand,
                arrangement,
                ..
            } => (rows, operand, arrangement),
            LoadConst::ChainStageTable { .. } => return (bytes, dt, shape),
            LoadConst::CompilerBuffer { rows, cols, .. } => {
                return (card_frame(&bytes, dt, rows, cols), dt, shape);
            }
        };
        if self.is_uniform_col() {
            if matches!(arrangement, ElementArrangement::Dl16ToFp32) {
                panic!(
                    "the sampler's uniform col table (operand {operand}) carries the \
                     Dl16ToFp32 stagger — a `[rows, 1]` table has no lane stream to permute; \
                     the propagation marked a table the mint knows is per-row"
                );
            }
            let stride = col_row_stride_bytes(dt);
            // The dense form carries row r's word at `r · elem` — the spread
            // reads exactly that element and lands it at the row's stick head.
            let bytes = match dt {
                scratchy_tensors::DType::I32 | scratchy_tensors::DType::F32 => {
                    stage_col_stick_heads::<4>(rows as usize, stride, |r| {
                        bytes[r * 4..r * 4 + 4]
                            .try_into()
                            .expect("a whole i32/f32 element")
                    })
                }
                scratchy_tensors::DType::F16 => {
                    stage_col_stick_heads::<2>(rows as usize, stride, |r| {
                        bytes[r * 2..r * 2 + 2]
                            .try_into()
                            .expect("a whole f16 element")
                    })
                }
                other => panic!(
                    "the sampler's uniform col table (operand {operand}) builds as {other:?} \
                     — no `[rows, 1]` card spelling is stated for that dtype"
                ),
            };
            return (bytes, dt, shape);
        }
        (bytes, dt, shape)
    }
}

/// ⭐ THE SEATS OF WORLD `T`, IN THE ORDER A BAKED CONST HOLDS ITS IMAGES — the one seat of a
/// world of one (`None`, the session alone), else every rank, ascending. [`seat_index`] is its
/// inverse. The bake derives one image per seat over this list, and a session reads its own
/// through [`seat_index`], so the two cannot disagree.
pub fn seats<T: crate::bundle_code::collective::World>()
-> impl Iterator<Item = Option<crate::bundle_code::collective::Rank<T>>> {
    let alone = (!T::SHARDED).then_some(None);
    let ranks = T::SHARDED
        .then(|| crate::bundle_code::collective::ranks::<T>().map(Some))
        .into_iter()
        .flatten();
    alone.into_iter().chain(ranks)
}

/// The position of seat `me` in [`seats`]' list: rank `r`'s at `r`, the session alone's at 0.
pub fn seat_index<T: crate::bundle_code::collective::World>(
    me: Option<crate::bundle_code::collective::Rank<T>>,
) -> usize {
    me.map_or(0, |r| r.get() as usize)
}

/// One seat's card form of a load-time const — its bytes and their true dtype, exactly what
/// [`LoadConst::card_bytes`] returns at that seat (less the shape, which no card stager reads).
pub type CardForm = (
    &'static crate::const_image::ConstImage,
    scratchy_tensors::DType,
);

/// ⭐⭐⭐ ONE LOAD-TIME CONSTANT, AS THE BAKE STAGED IT — the wiring's `(tid, kind)` entry, plus
/// the card's form of it at every seat of the world the wiring was baked for. The forms are
/// [`LoadConst::card_bytes`] run once per seat ([`seats`]) at expansion. A session copies its
/// seat's form ([`Self::card`]); nothing derives it at load.
///
/// The list's length is the world's rank count, proven by [`Self::baked`]. [`Self::card`] reads
/// it at a seat of `T`, and `T` is that world because a session reaches a wiring only through its
/// own world's `Wirings` — the same containment [`chain_block`] already relies on for a chain
/// kind's block width. A `Wiring` does not carry its world as a type.
///
/// Built only by [`Self::baked`], which proves at build that the list holds exactly one form per
/// seat of the world it names.
#[derive(Clone, Copy, Debug)]
pub struct BakedLoadConst {
    tid: u32,
    kind: LoadConst,
    card: &'static [CardForm],
}

impl BakedLoadConst {
    /// Graph tensor `tid`, of kind `kind`. `card` holds world `W`'s card forms, one per seat
    /// ([`seats`]), and a list of any other length fails the build.
    pub const fn baked<W: crate::bundle_code::collective::World>(
        tid: u32,
        kind: LoadConst,
        card: &'static [CardForm],
    ) -> Self {
        assert!(
            card.len() == W::RANKS as usize,
            "a baked load-time const holds one card form per seat of its world"
        );
        Self { tid, kind, card }
    }

    /// The graph tensor the const is.
    pub const fn tid(&self) -> u32 {
        self.tid
    }

    /// The kind whose derivation made the bytes.
    pub const fn kind(&self) -> LoadConst {
        self.kind
    }

    /// The card form for the seat `me` that a session of this wiring's world plays.
    pub fn card<T: crate::bundle_code::collective::World>(
        &self,
        me: Option<crate::bundle_code::collective::Rank<T>>,
    ) -> CardForm {
        self.card[seat_index(me)]
    }
}

/// ⭐ ONE PAGED STEP, AS THE BAKE STAGED IT — the step, plus its pool statics on the card:
/// [`crate::paged_step::card_statics`] of that step, run once at expansion, as `(tid, image)` in
/// that function's order. A session binds the statics; nothing derives them at load.
#[derive(Clone, Copy, Debug)]
pub struct BakedPagedStep {
    pub step: PagedStep,
    pub statics: &'static [(u32, &'static crate::const_image::ConstImage)],
}

/// ⭐ THE CARD'S ROW STRIDE for a `[rows, 1]` table of dtype `dt` — the
/// placement's own reservation, [`row_footprint_bytes`] at one column, so the
/// stager and the reservation cannot drift (the same derivation the seat's
/// `seed_row_words` states in words: 128 B, a whole 32-element u32 stick, for
/// the i32/f32 tables; the fp16 col table's own footprint for `cmin`).
pub fn col_row_stride_bytes(dt: scratchy_tensors::DType) -> usize {
    let df = match dt {
        scratchy_tensors::DType::F32 => Df::Fp32,
        scratchy_tensors::DType::I32 => Df::SenUint32,
        scratchy_tensors::DType::F16 => Df::Fp16,
        other => panic!(
            "no `[rows, 1]` card table of {other:?} — the sampler's col class is i32, f32 and \
             the one fp16 clamp alone"
        ),
    };
    row_footprint_bytes(1, df) as usize
}

/// ⭐⭐⭐ ONE STAGING FUNCTION FOR EVERY `[rows, 1]` CARD TABLE — the seed
/// words' own class (the auditor's 2026-10-27 ruling, Finding 1). A
/// `[rows, 1]` placement reserves ONE WHOLE STICK FOOTPRINT PER ROW
/// ([`col_row_stride_bytes`]), and the Col operand mode reads row r's word at
/// its STICK HEAD — byte `r · stride`. The worker's per-step seat
/// (`sample_binds`) and the bake's ten UNIFORM tables
/// ([`LoadConst::card_bytes`]) stage through THIS fn, so the seat's words and
/// the uniform tables can never disagree about where a row's word lives.
///
/// ⛔ THE DEFECT THIS REPLACES was measured in the code, not on the card: the
/// uniform tables were staged DENSE — `rows` words, row 0's stick alone — so
/// at any rung with `rows > 1` every row past 0 read ZERO at its stick head
/// (a zero hash multiplier folds every row's noise to the same value). The
/// seat already staged the correct `r · seed_row_words` form; this fn is that
/// law, stated once for both stagers.
pub fn stage_col_stick_heads<const N: usize>(
    rows: usize,
    stride_bytes: usize,
    elem: impl Fn(usize) -> [u8; N],
) -> Vec<u8> {
    assert!(
        stride_bytes >= N,
        "a `[rows, 1]` row stride of {stride_bytes} B cannot hold a {N}-byte element — the \
         placement's own reservation law and the element's dtype disagree"
    );
    let mut out = vec![0u8; rows * stride_bytes];
    for r in 0..rows {
        let head = r * stride_bytes;
        out[head..head + N].copy_from_slice(&elem(r));
    }
    out
}

/// ⭐ THE CHAINED HEAD'S TWO DECOMPOSE TABLES — the ChainStage's own host
/// contract, stated ONCE for every stager (the same law as
/// [`sample_staged_tables`]): the bake-time numeric gate and the worker's
/// load-time staging read this same fn, so a table defect cannot hide on one
/// leg only. In the stage's OPERAND ORDER — `stab, ltab` — each entry is
/// `(bytes, dtype, [rows, cols])`:
///
/// * `stab` — row `t`'s LANE PATTERN: lane `i` stages the slab-gather entry
///   word `k·(t>>6) + (i mod k)`, the picked token's quarter of its
///   superword index under the door's K-way page split (core `q` of the
///   gather reads word `q` as entry `q`'s index — the IBR's single-stick
///   modulo law). `k` arrives as the mint's stated entry count, never
///   re-derived here. `k = 1` degenerates to the splat byte-for-byte
///   (`i mod 1 = 0`).
/// * `ltab` — row `t`'s LANE RAMP: the pick's WHOLE l index,
///   `32·chain_l_sticks(hidden)` words, word `i` staging SOURCE STICK
///   `64·(i mod (hidden/64)) + (t&63)` of the transposed row
///   (`chain_l_stick_ramp`, the ONE spelling — self-sized at the stick
///   count, the row gather's `hidden/64` one-stick entries spread over the
///   per-stick cut's index sticks), never a splat. `hidden` arrives as the
///   mint's stated width, never re-derived here.
///
/// The decompose is ONE derivation shared by host and device: the sticks
/// staged here, the mint's reference eval, and the worker's seed (staged per
/// step in the per-step path — idempotent with the device's own writes — and
/// once per block in the block path) all compute `s = t>>6` / `l = t&63`
/// from the same pick and encode `s` in the same `k·s + (i mod k)` lane
/// pattern. Tables are functions of `pad_vocab`, `k`, and `hidden`, constant
/// across decode steps, staged ONCE.
///
/// The SENTINEL (all-NaN row, #666): the device answers `G·4096 + 4160`
/// (`sample_sentinel` — `PAD_V + 4160` at every pad of whole 4096-lane
/// groups, and below it otherwise), so the tables run to `pad_vocab +
/// SAMPLE_SENTINEL_OFFSET + 1` rows to keep that pick's gather IN EXTENT.
/// Past `pad_vocab` every row stages the sentinel's own values — `stab` =
/// the s=0 LANE PATTERN (every lane names a quarter of slab 0, the clamp's
/// bus safety: no special-cased row class), `ltab` = the SENTINEL RAMP
/// (`chain_l_sentinel_ramp` — lanes naming the transposed placement's
/// unwritten zero tail, word 0 = `hidden` the mark: a real pick's word 0 is
/// a lane `≤ 63 < 64 ≤ hidden`, so the mark never collides). The worker's
/// idx-stick readback refuses the sentinel and fails the step that drew it,
/// but under the pipelined decode the next step can already be on the card
/// by then, gathering through these rows — so they are read, and what they
/// buy is bus safety: the gather stages a zero row, never a read past the
/// matrix.
///
/// ⭐ A RANK'S TABLES ARE ITS BLOCK'S (`block`, the session's [`chain_block`]).
/// At a world of one the block is the whole widened table and the rows above
/// are exact. When the vocabulary projection is split, a row whose pick another
/// rank holds stages the sentinel's values too — this rank's ZERO addend,
/// which the analysis's all-reduce sums with the owner's row — and an owned
/// pick decomposes at its column within the block.
///
/// ⛔ THE WORDS ARE THE DEVICE ENCODING — SENUINT32 lane values as u32 LE
/// words, `DType::I32`. The staging door for I32 consts is the VERBATIM
/// one (`raw_ids`' law: LE bytes are the device encoding for raw integer
/// words), never the IEEE→SEN convert `bind_weight` would run.
pub fn chain_staged_tables(
    pad_vocab: u32,
    k: u32,
    hidden: u32,
    block: scratchy_subtile::subtile_ir::ChainBlock,
) -> Vec<(Vec<u8>, scratchy_tensors::DType, [usize; 2])> {
    // The mint stated k; the fill TRUSTS it — and a k outside the law's
    // window would not mis-fill, it would UNNAME (k = 0 dies a divide-by-
    // zero at `i % k`; a k past CHAIN_IDX_BLOCK wraps the entry words past
    // the stick's own lane count). The law's one refusal site is the mint;
    // this guard re-states the window so a caller defect is a named
    // refusal, never an arithmetic casualty.
    assert!(
        (1..=scratchy_subtile::subtile_ir::CHAIN_IDX_BLOCK).contains(&k),
        "chain_staged_tables: k is {k} — the entry count must sit in \
         [1, CHAIN_IDX_BLOCK = {}], the window chain_slab_entries answers in \
         (the mint's stated k; a fill outside the window is a caller defect)",
        scratchy_subtile::subtile_ir::CHAIN_IDX_BLOCK
    );
    let rows =
        pad_vocab as usize + scratchy_subtile::subtile_ir::SAMPLE_SENTINEL_OFFSET as usize + 1;
    let lanes = scratchy_subtile::subtile_ir::CHAIN_IDX_BLOCK as usize;
    // The stab row is the LANE PATTERN, not a splat: lane i names entry
    // k·s + (i mod k) of the weight's slab-major staging, `s` the pick's slab
    // within the rank's block (`chain_s_row`, the one spelling the seeds
    // share). A pick the block does not hold — past the pad at a world of
    // one, outside the rank's columns when the table is split — clamps to
    // s = 0, so every lane stays a quarter of slab 0: the clamp's bus safety
    // under the entry-word encoding.
    let mut stab = Vec::with_capacity(rows * lanes * 4);
    for t in 0..rows as u32 {
        for w in scratchy_subtile::subtile_ir::chain_s_row(k, t, block) {
            stab.extend_from_slice(&w.to_le_bytes());
        }
    }
    // The ltab row is the pick's WHOLE LANE RAMP, not a splat: word `i` names
    // SOURCE STICK `64·(i mod (hidden/64)) + (t&63)` of the transposed row
    // (`chain_l_stick_ramp`, the ONE spelling the tape seed, the worker's
    // twin push, and this fill all share — SELF-SIZED at the stick count, so
    // one row is the whole multi-stick l index the row gather's per-stick cut
    // walks). Past pad_vocab the row is the SENTINEL RAMP
    // (`chain_l_sentinel_ramp`) — words naming the transposed placement's
    // unwritten zero tail, word 0 = `hidden` the mark.
    let l_sticks = scratchy_subtile::subtile_ir::chain_l_sticks(hidden) as usize;
    let l_words = l_sticks * lanes;
    let mut ltab = Vec::with_capacity(rows * l_words * 4);
    for t in 0..rows as u32 {
        let row = scratchy_subtile::subtile_ir::chain_l_row(t, hidden, block);
        // The fill and the shape are ONE law: the ramp is self-sized at the
        // stick count, so a row's length IS the placement's word count —
        // asserted here, never trusted, so the two cannot drift by a silent
        // edit in either spelling.
        assert_eq!(
            row.len(),
            l_words,
            "chain_staged_tables: the l ramp answered {} words for hidden {hidden} — \
             chain_l_sticks says {l_sticks} sticks = {l_words} words; the ONE spelling has \
             drifted",
            row.len()
        );
        for w in row {
            ltab.extend_from_slice(&w.to_le_bytes());
        }
    }
    vec![
        (stab, scratchy_tensors::DType::I32, [rows, lanes]),
        (ltab, scratchy_tensors::DType::I32, [rows, l_words]),
    ]
}

// ⭐ THE TWO CROSS-PINS — the move of `chain_slab_entries` down to
// scratchy-subtile (the leaf-crate law: the mint and both reference arms are
// unconditional subtile code) spells the budget and the cap in a second
// crate. These close the two-spelling hole: a drift in EITHER crate is a
// cargo-build failure of this one.
const _: () = assert!(
    scratchy_subtile::subtile_ir::CHAIN_SLAB_LX_BUDGET
        == ktir_superdsc::superdsc_opspec::VENDOR_LX_SCHED_BYTES,
    "the slab-gather LX budget: scratchy-subtile's spelled const must equal \
     ktir-superdsc's VENDOR_LX_SCHED_BYTES"
);
const _: () = assert!(
    scratchy_subtile::subtile_ir::CHAIN_IDX_BLOCK as u64
        == ktir_superdsc::sdsc_abstract::CopyDims::ENTRIES_PER_OP as u64,
    "the entry cap: CHAIN_IDX_BLOCK (the u32 index stick's width) must equal \
     CopyDims::ENTRIES_PER_OP (the IBR ceiling) — one stick, two spellings"
);
// ⭐ AND THE PIN AGAINST THE LADDER'S OWN DERIVATION: CHAIN_IDX_BLOCK is the leaf
// crate's one honest copy of the SENUINT32 stick width (the leaf cannot depend on
// ktir-superdsc, where the DataFormat table derives it). Both sides compile in this
// one build, so a drift in either spelling fails it here — never at a device read.
const _: () = assert!(
    scratchy_subtile::subtile_ir::CHAIN_IDX_BLOCK as u64
        == <ktir_superdsc::superdsc_opspec::SenUint32 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
            as u64,
    "the u32 index stick: the leaf crate's CHAIN_IDX_BLOCK must equal the ladder's \
     SenUint32 ELEMS_PER_STICK — one stick, one copy each side of the crate edge, \
     pinned here"
);

/// ⭐⭐⭐ THE GATE TABLE'S β IMAGE — the ONE `[rows, 1]` table whose chain crosses the
/// i32→f32 convert, staged at the convert's own device sweep (front-b-noise, auditor
/// ruling 2026-10-27). The table's reservation is the convert's own device width —
/// `DeviceWidth::for_convert(1)` bytes, two u32 sticks per row — and the convert's
/// `[rows, 64]` addressing over it is STICK-BLOCKED —
/// row r's first stick is flat stick `r`, its second flat stick `rows + r` — so the image
/// is the one-stick head staging (row r's gate at byte `r · 128`, the SAME head
/// [`stage_col_stick_heads`] ever wrote, the Col operand mode's own address) followed by
/// the sweep's second sticks, ZERO: the widened words are converted and never read, and a
/// zero-filled reservation is deterministic — no uninitialized tail for the sweep to
/// consume. `head_stride` is the seed words' own one-stick stride
/// ([`col_row_stride_bytes`]); `sweep_stride` is the gate's own reservation
/// (the seat's `gate_row_words`) — both passed in so this fn stages LAWS, never
/// recomputations.
pub fn stage_gate_sweep<const N: usize>(
    rows: usize,
    head_stride: usize,
    sweep_stride: usize,
    elem: impl Fn(usize) -> [u8; N],
) -> Vec<u8> {
    assert!(
        sweep_stride.is_multiple_of(head_stride) && sweep_stride >= head_stride,
        "the gate's sweep stride {sweep_stride} B is not a whole multiple of the head stride \
         {head_stride} B — the stick-blocked image requires the sweep to be whole head-sticks"
    );
    let mut out = stage_col_stick_heads::<N>(rows, head_stride, elem);
    out.resize(rows * sweep_stride, 0);
    out
}

/// ⭐ THE SAMPLER'S PER-STEP SEAT — the named class of the five sources the
/// token draw reads FRESH EVERY DECODE STEP (the seed quadruple's four word
/// tables and inv_t). Derived ONCE off the minted
/// `Sample` node ([`lower_subtile_tape_to_ktir::sample_seat_of_ir`], the same
/// one-derivation law [`LoadConst`] rides) and carried on
/// [`Wiring::sample_seat`]; the mint's own facts, never recomputed.
///
/// ⛔ COUNTED AS FILLED ONLY WHEN BOUND THIS STEP. The source gate treats the
/// seat's tids as a class apart from every other source: a weight is staged
/// once at load, a load-const once at load, and an activation is bound before
/// the launch that reads it — but the seed words and inv_t go STALE the
/// moment a step completes, because the seed's step word is the step's own
/// freshness. A decode launch without a fresh bind of EVERY SEAT OPERAND
/// REFUSES LOUDLY, the PrefixMask precedent, never a held default: a held
/// seed row is a held
/// TOKEN (every subsequent draw repeats the same pick wherever temperature is
/// live), which is the silent-wrong-answer class the whole wiring exists to
/// refuse.
#[derive(Clone, Copy, Debug)]
pub struct SampleSeat {
    /// The SEED WORD sources' tids — the four `[rows, 1]` i32 per-row word
    /// tables of the quadruple `(seed_lo, seed_hi, step, greedy_gate)`,
    /// in that order, each `invt`'s own class (one stick per row, the word
    /// at the stick head), staged EVERY STEP by the worker (the noise itself
    /// is computed on the card from them). ⭐ NO ROW WORD (auditor ruling
    /// 2026-10-27, the P3 localization): the hash key is request-owned
    /// alone — the seed and the request's own step count — so a request
    /// draws the same noise in any baked row of any batched launch. Four
    /// tables, not one `[rows, 4]`: the Col operand mode that broadcasts a
    /// word reads the stick head ALONE (the int-bcast card leg's measured
    /// law), so every word rides its own corner-free table — the
    /// auditor's wall-4 ruling (a).
    pub seed_words: [u32; 4],
    /// The temperature reciprocal's tid — the rung's `[rows, 1]` f32 inv_t
    /// column, staged every step with the seed words.
    pub invt: u32,
    /// The rung's OWN row count — the mint's own `rows` fact (the solo rung at
    /// 1, every batched rung at its baked width), the row count of both
    /// per-row operands and of the draw's grid.
    pub rows: u32,
    /// ⭐ THE LOGITS ROW's tid — the Sample node's `inputs[0]`, the tensor the
    /// mint keeps placed and readable by tid even as it re-points the rung's
    /// RESULT at the idx stick (the pick is `[rows, BLOCK]`, not `rows` rows
    /// of vocab, so reading the result as logits refused every rung at load).
    /// The worker reads the launch's logits through this tid — the same fact
    /// the solo launch reads the pick through; a bake without a draw keeps the
    /// result AS the logits, so that consumer falls back to `result_id`.
    pub row: u32,
    /// The EMITTED vocab — the row's own width, the sentinel threshold the
    /// consumer refuses past.
    pub vocab: u32,
    /// `sample_pad_vocab(vocab)` — the width the f32 tables share.
    pub pad_vocab: u32,
    /// ⭐ THE IDX STICK'S OWN ROW SIZE in i32 words — the readback's typed
    /// byte law. The mint re-points the rung's result at the draw's idx
    /// stick, a `[rows, SAMPLE_BLOCK]` SenUint32 placement, and this is that
    /// stick's own PLACED WIDTH in words (one u32 word per element — not the
    /// `row_footprint_bytes` reservation, whose occupancy pad is a
    /// weight-streaming fact the readback never reads): the worker's
    /// readback reads `rows · idx_row_words · 4` bytes of it and addresses
    /// row r's lane 0 at the stick's own placed width — never a recomputed
    /// `64 · 4`. Minted once at the bake ([`sample_seat_of_ir`]), exactly
    /// `seed_row_words`'s own contract.
    pub idx_row_words: u32,
    /// Every seed word table's ROW STRIDE in i32 words on the CARD — the
    /// placement's own reservation law for a `[rows, 1]` SenUint32 table
    /// (`row_footprint_bytes(1, SenUint32) / 4`, a whole 32-element u32
    /// stick = 32 words, `invt`'s own stride), so the worker's per-row write
    /// and the placement's per-row reservation cannot drift. The word of
    /// row `r` in table `k` lands at word `r · seed_row_words` of that
    /// table's region — the STICK HEAD the Col operand mode reads.
    pub seed_row_words: u32,
    /// ⭐⭐⭐ THE GATE TABLE'S OWN ROW STRIDE in i32 words — the ONE table of
    /// the quadruple whose chain crosses the i32→f32 convert
    /// (`sgate.to(tl.float32)`), so the β ruling (front-b-noise, auditor
    /// 2026-10-27) reserves it at the convert's own device sweep:
    /// `DeviceWidth::for_convert(1)` = 64 words = TWO u32 sticks per row,
    /// against the other three tables' one. The GATE ITSELF still lands at
    /// row r's stick HEAD — byte `r · 128`, the same address the one-stick
    /// law ever stated, because the convert's `[rows, 64]` addressing is
    /// stick-blocked (row r's first stick is flat stick `r`) — and the
    /// widened words past the head are the sweep's own padding: converted,
    /// never read. Staged by [`stage_gate_sweep`] — the worker stages at
    /// this stride directly, the seat's own fact.
    pub gate_row_words: u32,
}

/// ⭐ THE SAMPLER'S TWENTY STAGED TABLES — the kernel's own host contract
/// (`kernels/sample_fwd.py`'s docstring), stated ONCE for every stager: the
/// bake-time numeric gate and the worker's load-time staging read this same
/// fn, so a table defect cannot hide on one leg only (the synth weights' own
/// law). The tables are functions of the vocab alone, constant across decode
/// steps, staged ONCE.
///
/// ⭐ THE SELECTION TABLES ARE F32 — the selection's own dtype. The score is a
/// sum `x·inv_t + g`; comparing it in f16 would round near-ties into ties the
/// host reference never sees, so the whole selection runs f32 and the tables
/// state the SAME numbers the f16 argmax tables carried (#813's own values),
/// re-stated in the wider dtype — exact integers either way.
///
/// ⭐ THE NOISE SECTION'S ELEVEN ARE DTYPE-FAITHFUL TO THE KERNEL'S LOADS:
/// `hc1`/`hc2`/`hc3`/`c256` are i32 (the hash's wrapping-integer class —
/// SenUint32 shares IEEE_FP32's 4-byte geometry, so the staging is verbatim
/// LE words), `lane` and the fold's five constants are f32, and `cmin` is
/// fp16 (2^-14, the smallest normal — the clamp never leaves the fp16 stick;
/// staged through the SEN convert like every fp16 weight, a REAL conversion
/// since SEN169 ≠ IEEE binary16).
///
/// In the kernel's OPERAND ORDER — `bramp, lramp, binc, linc, ones, sixtyfour,
/// padoff, gramp, ginc, hc1, hc2, hc3, c256, lane, fm8, ftop, fzero, fhalf,
/// fm22, cmin` — each entry is `(bytes, dtype, [rows, cols])`:
///
/// * `bramp` — strictly DECREASING in the block index WITHIN EACH GROUP and
///   PERIODIC across groups (`GROUP_BLOCKS - (b % GROUP_BLOCKS)`), so the
///   second `max` lands on the FIRST block holding the row's maximum inside
///   the first maximal group; its lane values top out at 64, exact at
///   ANY vocab. 0 on the pad lanes, which can never win a max the real lanes
///   contest.
/// * `lramp` — strictly decreasing within each block, PERIODIC (`BLOCK - l`),
///   so the third `max` lands on the first lane of that block.
/// * `binc` / `linc` — the INCREASING 0-based block-within-group / lane index
///   tables the one-hot reads the selected numbers back out through
///   (`binc` periodic, `GROUP_BLOCKS` wide); on the pad lanes they stage
///   `GROUP_BLOCKS` / `BLOCK` — the SENTINEL's own values.
/// * `ones` / `sixtyfour` — the `[1, BLOCK]` widen tables: the ones broadcast
///   the selected numbers out to the output stick, the scale row carries the
///   `·64` of the wide integer combine (used twice: once for the block term,
///   once squared for the group term's `·4096`; exact in f32 below 2^24).
/// * `padoff` — THE PAD LAW: 0.0 on `[0, vocab)`, f32::MIN (−FLT_MAX,
///   0xFF7FFFFF) on the pads — the fp32 reduce template's own "negInf"
///   (`summeanmaxexx2_fp32.ddl:71`), NEVER IEEE −inf (an exponent-all-ones
///   lane reads as NaN on the card and poisons the max). The kernel adds it
///   to the score LAST, so a pad lane can never win whatever the row's pad
///   bytes hold (the lm-head's zero-pad columns write 0.0 there every step;
///   NaN rides through, keeping the all-NaN sentinel intact). Carried as a
///   staged table — the same host contract as every other constant — never
///   a V-constexpr mask.
/// * `gramp` — the TWO-LEVEL RAMP's outer level: strictly DECREASING in the
///   group index (`G - g`), constant across each group's 4096 lanes, 0 on the
///   pad lanes. Its ceiling is the group count, which the admission gate
///   keeps ≤ 2048, so the FIRST maximal GROUP wins the first `max` at any
///   vocab the gate admits (a single flat block ramp would need NB = 8192 at
///   gemma-4's PAD_V 524288, past fp16's exact range: that is why the ramp is
///   two-level).
/// * `ginc` — the INCREASING 0-based group index table; `G` on the pad lanes
///   (the sentinel's group half).
/// * `hc1` / `hc2` / `hc3` — the counter hash's multipliers, the staged
///   spellings of `0x9E3779B1` / `0x85EBCA77` / `0xC2B2AE3D` (multiplication
///   by an odd constant is a bijection mod 2^32; the squares between them
///   break the linear structure an xor-shift mix would break on a richer
///   vocabulary). ⭐ `[rows, 1]` — the same word at every row's stick head,
///   THE SEEDS' OWN CLASS (auditor ruling 2026-10-27): the bake stages them
///   at the rung's own rows, so the worker writes nothing for them, and the
///   consuming multiplies read them through the int-bcast operand mode like
///   seed words at every band height — never whole-row splats (the wall-5
///   measured law: a `[1, PAD_V]` splat burns PAD_V·4 B of local store to
///   carry one repeated word).
/// * `c256` — the wrap-fold's 2^8: `h·2^8 mod 2^32` extracts the low 24 bits
///   with no compare (the device has no lane-wise integer compare). `[rows, 1]`,
///   one word per row — the seeds' own class.
/// * `lane` — the per-lane index `0..PAD_V-1` as f32 (exact below 2^24),
///   ingested by the index-cast law — the no-arange law's own reading: a
///   per-lane fact is host-staged, never a splatted interior value. The one
///   GENUINELY per-lane fact of the noise section's eleven: whole-row.
/// * `fm8` / `ftop` / `fzero` / `fhalf` / `fm22` — the fold's constants
///   `2^-8`, `2^23 - 1`, `0`, `0.5`, `2^-22`: the abs fold's scale, the
///   strict-interior reflect point, the floor catch, and the uniform grid's
///   half-ulp and scale — `u = (np + 0.5)·2^-22` lands strictly inside
///   `(0, 1)` on every attainable `np`. `[rows, 1]` each — the seeds' own
///   class, broadcast by their consuming ops.
/// * `cmin` — the fp16 island's clamp `2^-14`, the FEST log's domain guard on
///   both entries (subnormal/FTZ behavior never reached). `[rows, 1]` — the
///   `maximum`'s broadcast operand, the seeds' own class.
///
/// The SENTINEL (all-NaN row, #666): the one-hot falls on the pad lanes,
/// where the tables stage `ginc = G`, `binc = GROUP_BLOCKS`, `linc = BLOCK`,
/// so idx = `G·4096 + GROUP_BLOCKS·64 + BLOCK` =
/// [`scratchy_subtile::subtile_ir::sample_sentinel`], past the last real lane.
///
/// Every selection value is a small exact integer (`G ≤ 2048` by the admission
/// gate; `padoff` stages only 0.0 and −inf); every noise value is either an
/// exact i32 constant or an exact f32/fp16 power of two, so the staging round
/// trips bit-exactly.
///
/// ⭐ THE COL ENTRIES ARE THE VALUE FORM — `rows` words, memref-dense, the
/// spelling the emulator's legs stage (a `[rows, 1]` view over these bytes
/// reads row r's word at `r`). The CARD's placements reserve a whole stick
/// footprint per row and the Col operand mode reads the STICK HEAD, so the
/// worker stages [`LoadConst::card_bytes`] — these same values spread through
/// [`stage_col_stick_heads`], the seat's own law (Finding 1, 2026-10-27: the
/// dense form staged onto the card left every row past 0 reading ZERO).
pub fn sample_staged_tables(
    vocab: u32,
    rows: u32,
) -> Vec<(Vec<u8>, scratchy_tensors::DType, [usize; 2])> {
    let pad_v = scratchy_subtile::subtile_ir::sample_pad_vocab(vocab) as usize;
    let block = scratchy_subtile::subtile_ir::SAMPLE_BLOCK as usize;
    let group_blocks = scratchy_subtile::subtile_ir::SAMPLE_GROUP_BLOCKS as usize;
    let groups = scratchy_subtile::subtile_ir::sample_groups(pad_v as u32) as usize;
    let v = vocab as usize;
    // A whole-row f32 table under a per-lane rule: lane `i < vocab` takes
    // `real(i)`, a pad lane takes `pad`.
    let f32_row = |real: &dyn Fn(usize) -> usize, pad: usize| -> Vec<u8> {
        (0..pad_v)
            .flat_map(|i| {
                let x = if i < v { real(i) } else { pad };
                (x as f32).to_le_bytes()
            })
            .collect()
    };
    // A whole-row i32 splat's per-row form — the hash constants' own value
    // (SenUint32, the same 4-byte geometry as f32; the LE words ARE the device
    // encoding), ONE WORD PER ROW of a `[rows, 1]` table. ⭐ THE WALL-5 MEASURED
    // LAW holds — a uniform constant is never a whole-row splat (which burns
    // PAD_V·4 B of local store to carry one repeated word; ten of them tip the
    // 2 MiB LX) — and ⭐ THE 2026-10-27 RULING restages it as the SEED WORDS'
    // OWN CLASS: `[rows, 1]` at the rung's own row count, the same word at
    // every row's stick head, so the `Col` operand mode reads row r's word
    // exactly as it reads a seed word, at every band height (a `[1, 1]` table
    // at a multi-row rung would demand a scalar broadcast no door states).
    let i32_col =
        |x: i32| -> Vec<u8> { (0..rows as usize).flat_map(|_| x.to_le_bytes()).collect() };
    // A whole-row f32 splat's per-row form — the fold's constants, the same law.
    let f32_col =
        |x: f32| -> Vec<u8> { (0..rows as usize).flat_map(|_| x.to_le_bytes()).collect() };
    vec![
        // bramp: GROUP_BLOCKS - (b % GROUP_BLOCKS), periodic, pads 0.
        (
            f32_row(&|i| group_blocks - (i / block) % group_blocks, 0),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // lramp: BLOCK - l, periodic, pads 0.
        (
            f32_row(&|i| block - i % block, 0),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // binc: the block-within-group index, periodic, pads GROUP_BLOCKS.
        (
            f32_row(&|i| (i / block) % group_blocks, group_blocks),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // linc: the lane index, pads BLOCK.
        (
            f32_row(&|i| i % block, block),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // ones: [1, BLOCK] of 1.0.
        (
            (0..block).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
            scratchy_tensors::DType::F32,
            [1, block],
        ),
        // sixtyfour: [1, BLOCK] of 64.0.
        (
            (0..block).flat_map(|_| 64.0f32.to_le_bytes()).collect(),
            scratchy_tensors::DType::F32,
            [1, block],
        ),
        // padoff: THE PAD LAW — 0.0 on the real lanes, f32::MIN (−FLT_MAX,
        // 0xFF7FFFFF) on the pads. Not an `f32_row` operand: the pad value is
        // −FLT_MAX, not a small integer. ⭐ NEVER IEEE −inf: the hardware's
        // fp32 domain does not use IEEE inf — the fp32 reduce template's own
        // "negInf" seed is 0xFF7FFFFF, a FINITE number
        // (`summeanmaxexx2_fp32.ddl:71`), and an exponent-all-ones lane reads
        // as NaN on the card, so an IEEE −inf staged verbatim poisons the max
        // into NaN. −FLT_MAX loses every max a real lane contests exactly the
        // way −inf does (both are below every finite score), with no NaN to
        // ride through. (#813's f16 pads never hit this: `ieee_to_sen`
        // saturates −inf to SEN's finite minimum on that path.)
        (
            (0..pad_v)
                .flat_map(|i| {
                    let x = if i < v { 0.0 } else { f32::MIN };
                    x.to_le_bytes()
                })
                .collect(),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // gramp: G - g, constant per group, pads 0 — the two-level ramp's
        // outer level.
        (
            f32_row(&|i| groups - i / (block * group_blocks), 0),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // ginc: the group index, pads G — the sentinel's group half.
        (
            f32_row(&|i| i / (block * group_blocks), groups),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // hc1 / hc2 / hc3: the counter hash's multipliers, i32 — the
        // staged spellings of 0x9E3779B1 / 0x85EBCA77 / 0xC2B2AE3D. `[rows, 1]`,
        // the same word at every row's stick head (the seeds' own class): uniform
        // constants broadcast by their consuming multiplies through the int-bcast
        // operand mode, never whole-row splats.
        (
            i32_col(-1640531535),
            scratchy_tensors::DType::I32,
            [rows as usize, 1],
        ),
        (
            i32_col(-2048144777),
            scratchy_tensors::DType::I32,
            [rows as usize, 1],
        ),
        (
            i32_col(-1028477379),
            scratchy_tensors::DType::I32,
            [rows as usize, 1],
        ),
        // c256: the wrap-fold's 2^8, i32 — `[rows, 1]`, one word per row.
        (
            i32_col(256),
            scratchy_tensors::DType::I32,
            [rows as usize, 1],
        ),
        // lane: the per-lane index 0..PAD_V-1 as f32 (exact below 2^24) —
        // every lane its own index, pads included (the hash runs per lane;
        // the pad lanes lose on the pad law, never on the noise).
        (
            (0..pad_v).flat_map(|i| (i as f32).to_le_bytes()).collect(),
            scratchy_tensors::DType::F32,
            [1, pad_v],
        ),
        // fm8 / ftop / fzero / fhalf / fm22: the fold's f32 constants —
        // 2^-8, 2^23 - 1, 0, 0.5, 2^-22. `[rows, 1]`, the same word at every
        // row's stick head (the seeds' own class): uniform constants broadcast
        // by their consuming ops, never whole-row splats.
        (
            f32_col(0.00390625),
            scratchy_tensors::DType::F32,
            [rows as usize, 1],
        ),
        (
            f32_col(8388607.0),
            scratchy_tensors::DType::F32,
            [rows as usize, 1],
        ),
        (
            f32_col(0.0),
            scratchy_tensors::DType::F32,
            [rows as usize, 1],
        ),
        (
            f32_col(0.5),
            scratchy_tensors::DType::F32,
            [rows as usize, 1],
        ),
        (
            f32_col(2f32.powi(-22)),
            scratchy_tensors::DType::F32,
            [rows as usize, 1],
        ),
        // cmin: the fp16 island's clamp 2^-14 (fp16's smallest normal) —
        // fp16, the FEST log's domain guard; staged through the SEN convert
        // like every fp16 weight (a REAL conversion: SEN169 ≠ IEEE binary16).
        // `[rows, 1]` — the same word at every row's stick head, the
        // `maximum`'s broadcast operand in the seeds' own class.
        (
            (0..rows as usize)
                .flat_map(|_| half::f16::from_f32(2f32.powi(-14)).to_le_bytes())
                .collect(),
            scratchy_tensors::DType::F16,
            [rows as usize, 1],
        ),
    ]
}

/// The per-model wiring set: one [`Wiring`] per baked PROGRAM.
///
/// ⛔ NOT ONE WIRING. Tensor ids are numbered per program, so the prefill graph
/// has its own — binding decode ids into a prefill launch is silent corruption,
/// not an error. The worker selects by phase.
pub struct Wirings {
    pub decode: Wiring,
    /// `None` when the model bakes no batched-prefill program.
    pub prefill: Option<Wiring>,
    /// ⭐ THE KV POOL THE BAKE PLACED — its pages (every wiring's [`PagedStep::pages`]) and one
    /// page of this world's pools: the serving step's KV budget and block. Every forward the bake
    /// ships places one; a forward whose decode places none fails the BUILD (the bake's
    /// `Declared::baked_pool`), so a pool-less wiring is unrepresentable.
    pub pool: crate::pool_pages::BakedPool,
}

/// How each rank loads a source — the shared analysis's slice law, re-exported so the tokens
/// `#[forward]` emits name one path and a loader slices through
/// `scratchy_subtile::tensor_parallel::slice_source`, the one implementation of it.
pub use scratchy_subtile::tensor_parallel::SourceShard;

/// ⭐ ONE SHARDED WORLD'S FORWARD, AS `#[forward]` BAKED IT — what a session spanning the cards of
/// world `T` loads instead of the one-rank wiring.
///
/// ⛔ THE WORLD IS THE TYPE. `T` is the build's one `tp/N` world: a session for one world cannot be
/// handed another world's forward, because the two are different types — the shapes it stages, the
/// window its consumes read and the peers it sends to are all `T`'s. No value selects a world at
/// load.
pub struct TpForward<T: crate::bundle_code::collective::World> {
    /// The rank-local decode bundle — the same on every rank (one bake serves the world).
    pub decode: crate::manifest::KtirBundleData,
    /// The rank-local batched-prefill bundle, when the model bakes one.
    pub prefill: Option<crate::manifest::KtirBundleData>,
    /// The world's ladders, as the one-rank bundle group carries its own
    /// ([`crate::manifest::SengraphBundleGroup`]): the decode batch rungs and the prompt ladders —
    /// every rung the one-rank world serves, baked for this world, so a sharded session serves every
    /// prompt length and live request count on its own world's bundles.
    pub decode_rungs: &'static [crate::manifest::DecodeBatchRung],
    /// The world's prompt ladders (a card bake's field, as the bundle group's is:
    /// `prompt-ladders`, turned on by the models crate's `spyre-lower` alone).
    #[cfg(feature = "prompt-ladders")]
    pub prompt: &'static crate::manifest::PromptLadders,
    /// Their launch wirings, numbered by the rank-local forwards' own tensor ids.
    pub wirings: Wirings,
    /// Per source of the one-rank forward (same indices): the slice each rank loads.
    pub sources: &'static [SourceShard],
    /// The world every rank of which runs this forward.
    pub world: core::marker::PhantomData<T>,
}

/// Why rank `me`'s share of a source could not be cut from its checkpoint bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SliceRefusal {
    /// The sharded forward states no slice law for this source.
    NotASource { id: u32, sources: usize },
    /// The whole tensor's bytes are not its one-rank shape's.
    Size { id: u32, bytes: usize, want: usize },
    /// The element width has no byte-exact cut here.
    Element { id: u32, bytes: usize },
    /// The split axis does not divide by the world.
    Indivisible {
        id: u32,
        shard: SourceShard,
        rows: u32,
        cols: u32,
    },
    /// A head-block split of a gemm weight — a law the analysis gives caches, not weights.
    HeadSplitGemm { id: u32 },
    /// The kernel refused the mapping a share is born on. NOT a decision about the
    /// model or its shapes — the errno of an `mmap`, an operational failure like an
    /// I/O error, carried in the cut's own channel because the share's birth is the
    /// cut's.
    Backing {
        id: u32,
        source: crate::host_buf::HostBufError,
    },
}

impl std::fmt::Display for SliceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotASource { id, sources } => write!(
                f,
                "source {id} has no slice law (the sharded forward states {sources})"
            ),
            Self::Size { id, bytes, want } => write!(
                f,
                "source {id} is {bytes} bytes on disk, but its one-rank shape spans {want}"
            ),
            Self::Element { id, bytes } => {
                write!(f, "source {id}: a {bytes}-byte element has no cut")
            }
            Self::Indivisible {
                id,
                shard,
                rows,
                cols,
            } => write!(
                f,
                "source {id} [{rows}, {cols}] does not split {shard:?} across the world"
            ),
            Self::HeadSplitGemm { id } => {
                write!(f, "source {id} is a gemm weight with a head-block split")
            }
            Self::Backing { id, source } => {
                write!(f, "source {id}'s share could not be mapped: {source}")
            }
        }
    }
}

impl std::error::Error for SliceRefusal {}

impl<T: crate::bundle_code::collective::World> TpForward<T> {
    /// ⭐ THE BYTES RANK `me` STAGES FOR SOURCE `id`: its share of the whole checkpoint tensor
    /// `full`, cut by the slice law the analysis derived for that source ([`Self::sources`]) —
    /// `scratchy_subtile::tensor_parallel::slice_source`, the one implementation of it. `full`
    /// is BORROWED: the cut reads the rank's share out of it and builds only that, so a viewed
    /// checkpoint (the mmap) is never materialized whole — a sharded leg once copied the whole
    /// model once per rank here (measured at tp/8: 8 full-model host copies, ~1 s of the boot).
    ///
    /// `whole` is the source's one-rank shape (the one-rank wiring's `tensor_shapes`) and `elem`
    /// its element width. A gemm weight sits on disk as `[n, k]`, the transpose of its logical
    /// `[k, n]`, so its row and column laws trade places on the bytes.
    ///
    /// # Errors
    /// [`SliceRefusal`], by name.
    pub fn slice_source_bytes(
        &self,
        me: crate::bundle_code::collective::Rank<T>,
        id: u32,
        full: &[u8],
        elem: usize,
        whole: (u32, u32),
        is_gemm: bool,
    ) -> Result<Vec<u8>, SliceRefusal> {
        let shard = *self
            .sources
            .get(id as usize)
            .ok_or(SliceRefusal::NotASource {
                id,
                sources: self.sources.len(),
            })?;
        cut_source_bytes::<T>(shard, me, id, full, elem, whole, is_gemm)
    }

    /// ⭐ EVERY RANK'S SHARE OF SOURCE `id` FROM ONE PASS OVER ITS BYTES — the all-ranks
    /// form of [`Self::slice_source_bytes`], the same slice law and the same refusals,
    /// cut by [`scratchy_subtile::tensor_parallel::slice_source_all_ranks`] so each
    /// source byte is read exactly once however wide the world is. The per-rank cuts each
    /// walk the whole source (`W` concurrent boots re-read every checkpoint page `W`
    /// times over — measured at tp/8 as the weights window's whole residual), and the
    /// ranks without the allocator's store slot had to materialize every whole tensor
    /// before cutting; this cut reads the mmap view once, in source order, and builds
    /// every rank's share from that single read. [`AllRanksCut::Whole`] and
    /// [`AllRanksCut::Partial`] name the shared-backing laws the caller serves from one
    /// handle instead of `W` copies.
    ///
    /// # Errors
    /// [`SliceRefusal`], by name.
    pub fn slice_source_bytes_all_ranks(
        &self,
        id: u32,
        full: &[u8],
        elem: usize,
        whole: (u32, u32),
        is_gemm: bool,
    ) -> Result<AllRanksCut, SliceRefusal> {
        let shard = *self
            .sources
            .get(id as usize)
            .ok_or(SliceRefusal::NotASource {
                id,
                sources: self.sources.len(),
            })?;
        cut_source_bytes_all_ranks::<T>(shard, id, full, elem, whole, is_gemm)
    }
}

/// [`TpForward::slice_source_bytes`] once the source's law is known.
fn cut_source_bytes<T: crate::bundle_code::collective::World>(
    shard: SourceShard,
    me: crate::bundle_code::collective::Rank<T>,
    id: u32,
    full: &[u8],
    elem: usize,
    whole: (u32, u32),
    is_gemm: bool,
) -> Result<Vec<u8>, SliceRefusal> {
    use scratchy_subtile::subtile_ir::SourceShape;
    use scratchy_subtile::tensor_parallel::slice_source;
    if shard == SourceShard::Whole {
        return Ok(full.to_vec());
    }
    let (rows, cols) = whole;
    let want = rows as usize * cols as usize * elem;
    if full.len() != want {
        return Err(SliceRefusal::Size {
            id,
            bytes: full.len(),
            want,
        });
    }
    let w = T::RANKS;
    let divides = match shard {
        SourceShard::Whole
        | SourceShard::Partial
        | SourceShard::ColBlocks { .. }
        | SourceShard::RowBlocks { .. } => true,
        SourceShard::Rows => rows.is_multiple_of(w),
        SourceShard::Cols => cols.is_multiple_of(w),
        SourceShard::HeadRows { heads } => {
            heads.get().is_multiple_of(w) && rows.is_multiple_of(heads.get())
        }
        SourceShard::GroupRows { group, .. } => rows.is_multiple_of(group.get()),
        SourceShard::GroupCols { group, .. } => cols.is_multiple_of(group.get()),
    };
    if !divides {
        return Err(SliceRefusal::Indivisible {
            id,
            shard,
            rows,
            cols,
        });
    }
    // The bytes' own layout: a gemm weight's disk order is the transpose of its logical one.
    let (shape, shard) = if is_gemm {
        let disk = SourceShape::lit(cols, rows);
        match shard {
            SourceShard::Rows => (disk, SourceShard::Cols),
            SourceShard::Cols => (disk, SourceShard::Rows),
            SourceShard::ColBlocks { block } => (disk, SourceShard::RowBlocks { block }),
            SourceShard::RowBlocks { block } => (disk, SourceShard::ColBlocks { block }),
            // Rank 0 holds the value and every other rank zeros, in either byte order.
            SourceShard::Whole | SourceShard::Partial => (disk, shard),
            SourceShard::GroupRows { group, block } => {
                (disk, SourceShard::GroupCols { group, block })
            }
            SourceShard::GroupCols { group, block } => {
                (disk, SourceShard::GroupRows { group, block })
            }
            SourceShard::HeadRows { .. } => return Err(SliceRefusal::HeadSplitGemm { id }),
        }
    } else {
        (SourceShape::lit(rows, cols), shard)
    };
    fn cut<const N: usize, T: crate::bundle_code::collective::World>(
        full: &[u8],
        shape: SourceShape,
        shard: SourceShard,
        rank: crate::bundle_code::collective::Rank<T>,
    ) -> Vec<u8> {
        let (elems, _) = full.as_chunks::<N>();
        slice_source(elems, shape, shard, rank).into_flattened()
    }
    match elem {
        1 => Ok(cut::<1, T>(full, shape, shard, me)),
        2 => Ok(cut::<2, T>(full, shape, shard, me)),
        4 => Ok(cut::<4, T>(full, shape, shard, me)),
        bytes => Err(SliceRefusal::Element { id, bytes }),
    }
}

/// ⭐ EVERY RANK'S SHARE OF A SOURCE, from ONE pass over its bytes — the all-ranks form
/// of [`SliceRefusal`]'s cut. `Whole` and `Partial` name the laws whose every-rank share
/// is the SAME bytes (all of it, or the value on rank 0 and zeros elsewhere), so the
/// caller can hand every rank one shared backing instead of the `W` copies the per-rank
/// cut builds; `Split` carries each rank's own buffer.
pub enum AllRanksCut {
    /// Every rank holds all of it — one backing serves every rank.
    Whole,
    /// Rank 0 holds the value and every other rank zeros (as many bytes as the source).
    Partial,
    /// `shares[r]` is rank `r`'s share, each born on a mapping whose drop returns
    /// its pages — the boot wave's carriers never rest in an allocator arena.
    Split(Vec<crate::allocator::HostBytes>),
}

/// [`TpForward::slice_source_bytes_all_ranks`] once the source's law is known.
fn cut_source_bytes_all_ranks<T: crate::bundle_code::collective::World>(
    shard: SourceShard,
    id: u32,
    full: &[u8],
    elem: usize,
    whole: (u32, u32),
    is_gemm: bool,
) -> Result<AllRanksCut, SliceRefusal> {
    use scratchy_subtile::subtile_ir::SourceShape;
    use scratchy_subtile::tensor_parallel::slice_source_all_ranks_into;
    if shard == SourceShard::Whole {
        return Ok(AllRanksCut::Whole);
    }
    let (rows, cols) = whole;
    let want = rows as usize * cols as usize * elem;
    if full.len() != want {
        return Err(SliceRefusal::Size {
            id,
            bytes: full.len(),
            want,
        });
    }
    let w = T::RANKS;
    let divides = match shard {
        SourceShard::Whole
        | SourceShard::Partial
        | SourceShard::ColBlocks { .. }
        | SourceShard::RowBlocks { .. } => true,
        SourceShard::Rows => rows.is_multiple_of(w),
        SourceShard::Cols => cols.is_multiple_of(w),
        SourceShard::HeadRows { heads } => {
            heads.get().is_multiple_of(w) && rows.is_multiple_of(heads.get())
        }
        SourceShard::GroupRows { group, .. } => rows.is_multiple_of(group.get()),
        SourceShard::GroupCols { group, .. } => cols.is_multiple_of(group.get()),
    };
    if !divides {
        return Err(SliceRefusal::Indivisible {
            id,
            shard,
            rows,
            cols,
        });
    }
    if shard == SourceShard::Partial {
        return Ok(AllRanksCut::Partial);
    }
    // The bytes' own layout: a gemm weight's disk order is the transpose of its logical
    // one — the same mapping the per-rank cut applies, rank-independent.
    let (shape, shard) = if is_gemm {
        let disk = SourceShape::lit(cols, rows);
        match shard {
            SourceShard::Rows => (disk, SourceShard::Cols),
            SourceShard::Cols => (disk, SourceShard::Rows),
            SourceShard::ColBlocks { block } => (disk, SourceShard::RowBlocks { block }),
            SourceShard::RowBlocks { block } => (disk, SourceShard::ColBlocks { block }),
            // The caller serves Whole and Partial from one shared backing, in either
            // byte order.
            SourceShard::Whole | SourceShard::Partial => (disk, shard),
            SourceShard::GroupRows { group, block } => {
                (disk, SourceShard::GroupCols { group, block })
            }
            SourceShard::GroupCols { group, block } => {
                (disk, SourceShard::GroupRows { group, block })
            }
            SourceShard::HeadRows { .. } => return Err(SliceRefusal::HeadSplitGemm { id }),
        }
    } else {
        (SourceShape::lit(rows, cols), shard)
    };
    fn cut<const N: usize, T: crate::bundle_code::collective::World>(
        id: u32,
        full: &[u8],
        shape: SourceShape,
        shard: SourceShard,
    ) -> Result<Vec<crate::allocator::HostBytes>, SliceRefusal> {
        let (elems, _) = full.as_chunks::<N>();
        slice_source_all_ranks_into::<[u8; N], T, crate::host_buf::HostBuf>(elems, shape, shard)
            .map_err(|source| SliceRefusal::Backing { id, source })
            .map(|shares| {
                shares
                    .into_iter()
                    .map(crate::allocator::HostBytes::Mapped)
                    .collect()
            })
    }
    let split = match elem {
        1 => cut::<1, T>(id, full, shape, shard)?,
        2 => cut::<2, T>(id, full, shape, shard)?,
        4 => cut::<4, T>(id, full, shape, shard)?,
        bytes => return Err(SliceRefusal::Element { id, bytes }),
    };
    Ok(AllRanksCut::Split(split))
}

impl Wiring {
    /// Element count of tensor `id`.
    #[inline]
    pub fn tensor_len(&self, id: u32) -> usize {
        let (r, c) = self.tensor_shapes[id as usize];
        r as usize * c as usize
    }

    /// The KV capacity the bundle was baked at — its pools' token slots. The classes share one
    /// pool (refused at the mint), so the first step's capacity is every class's.
    #[inline]
    pub fn capacity(&self) -> Option<usize> {
        self.paged.first().map(|p| p.step.capacity())
    }
}

// ── SYNTHETIC CONSTANTS ─────────────────────────────────────────────────────

/// What the synthetic-constant set depends on. Everything here is either model
/// geometry or a fact read off the BAKED bundle's own placements — never an
/// environment variable, and never a phase label.
#[derive(Clone, Copy, Debug)]
pub struct ConstantEnv {
    pub hidden: usize,
    pub head_dim: usize,
    /// Padded query rows this bundle was baked at (1 for decode).
    pub mq_pad: usize,
    /// From the bundle's own placements, not a runtime flag.
    pub uses_ones_reduce: bool,
    /// Baked `ONES_REDUCE` placement length in f32 elements; `None` ⇒ fall back to
    /// `hidden` × the fp16 stick (one stick per hidden column).
    pub ones_reduce_len: Option<std::num::NonZeroUsize>,
    /// From the bundle's own placements.
    pub uses_identity: bool,
    /// ⭐ THE KERNEL-TABLE CLASS SETS (see [`Wiring::rope_class_hds`]). The tables themselves are
    /// BUILT HERE, at load, by [`synthetic_constants`] through the same shared helpers the
    /// emission used — the bake carries only the head dims, because a widest-class `hd=512` table
    /// is 262,144 f32 literals the expansion would otherwise emit.
    pub rope_class_hds: &'static [u32],
    pub attn_class_hds: &'static [u32],
    /// The EMITTED `1/hidden` stick — see [`Wiring::rms_invcols`].
    pub rms_invcols: &'static [f32],
    /// The bundle's BAKED query-row count — 1 for decode, M for batched prefill.
    ///
    /// ⛔ THIS REPLACED A HAND-PASSED `reductions: bool`, which was the one
    /// input here that was a PHASE LABEL rather than a bundle fact. The reduce
    /// constants belong to the multi-row rmsnorm path, and whether a bundle
    /// takes it is `rows > 1` — a number the bake already decided.
    ///
    /// A placement query does NOT work for this one: `RMS_INVCOLS` is placed
    /// under the same guard as `RMS_HALF` ("the tape has any RmsNorm"), so a
    /// decode bundle PLACES it and simply never reads it. Placed is not read.
    pub rows: usize,
    /// Per-index ScalarMul multipliers from `bundle_layout.json`.
    /// ⛔ `'static`, NOT `'a`: a `[1,1]` scalarmul const is ONE ELEMENT of this array, handed out
    /// as a subslice rather than copied into a fresh `vec![sc]` per scale per forward. The array
    /// is already a `static` the macro emitted onto the layout, so the borrow is real.
    pub scalarmul_scales: &'static [f32],
}

// ── THE CONSTANTS THAT ARE LITERALLY CONSTANT ───────────────────────────────
//
// ⛔ THESE WERE `vec![0.5f32; 64]` AND FRIENDS, REBUILT ON EVERY FORWARD. Their
// values depend on nothing — not the model, not the launch, not the bake — so a
// heap allocation per token to hold four known numbers is the "everything is a
// constant" rule broken in the smallest possible way. They are `static` now, and
// [`ConstValues`] is what lets the list hold them beside the computed ones.

/// RMSNorm Newton-rsqrt bound: 0.5, exact in fp16.
static RMS_HALF: [f32; FP16_ELEMS_PER_STICK as usize] = [0.5; FP16_ELEMS_PER_STICK as usize];
/// fp8 E4M3 clamp bounds and the `qfp8ch` amax reciprocal.
static FP8_POS448: [f32; FP16_ELEMS_PER_STICK as usize] = [448.0; FP16_ELEMS_PER_STICK as usize];
static FP8_NEG448: [f32; FP16_ELEMS_PER_STICK as usize] = [-448.0; FP16_ELEMS_PER_STICK as usize];
static FP8_INV448: [f32; FP16_ELEMS_PER_STICK as usize] =
    [1.0 / 448.0; FP16_ELEMS_PER_STICK as usize];

/// A constant's values: BORROWED from the binary when the value is known ahead
/// of the run, OWNED while it is still computed at load.
///
/// ⭐ THE POINT IS THE TYPE, NOT THE ALLOCATION. `Borrowed` is the shape every
/// entry is headed for — the `#[forward]` macro already emits `scalarmul_scales`
/// and the whole `BundleLayout` as `static`s, and these belong beside them. The
/// `Owned` arm is the WORK REMAINING, and it is now visible in the type rather
/// than buried in a `vec!` inside a per-forward function: `IDENTITY` and
/// `ROPE_P` are pure functions of `head_dim`, `RMS_INVCOLS` of `hidden`,
/// `ONES_REDUCE` of the baked placement length. Every one is a bake fact.
///
/// ⛔ `ATTN_ZERO` IS THE ONE THAT IS NOT, and it is worth naming: its LENGTH is
/// `mq_pad * head_dim`, and `mq_pad` is the launch's padded row count. Its
/// values are zeros, so a `static` at the bundle's capacity would serve every
/// launch by slicing — but that is a change to what the bind reads, not a
/// retyping, so it is not folded in here.
/// ONE BIND: which tensor, and the row it gets.
///
/// ⭐ `Cow` IS THE WHOLE POINT. A kernel output is computed per forward and owns its rows; a
/// constant is a table the `#[forward]` macro put in the binary and is borrowed straight into
/// the bind loop, which only ever reads it (`f32_to_f16_le`). Named because the pair appears in
/// eleven signatures and clippy is right that the raw form is unreadable at that count.
pub type Bind = (bundle::PlaceId, std::borrow::Cow<'static, [f32]>);

pub enum ConstValues {
    /// A table the `#[forward]` macro put in the binary.
    Borrowed(&'static [f32]),
    /// A table BUILT AT LOAD — the per-class kernel tables. Their values are pure functions of a
    /// head dim the bake carries, but a widest-class table at `hd=512` is 262,144 f32 literals the
    /// expansion would have to emit, so the bake carries the head dims and the load stages the
    /// bytes through the same shared helpers the emission used. OWNED because no `static` holds
    /// them; the bind loop reads each exactly once per step, the same read pattern `Borrowed` has.
    Owned(Vec<f32>),
    /// `len` copies of one compile-time value.
    ///
    /// ⭐ THE VALUE IS THE CONSTANT; THE LENGTH IS NOT, AND THAT IS THE WHOLE DISTINCTION. Both
    /// members are uniform fills whose extent is decided elsewhere: `ONES_REDUCE`'s comes from the
    /// baked placement (the fp8-prefill L2 amax enlarges it past `hidden`), and `ATTN_ZERO`'s is
    /// `mq_pad · head_dim` — the LAUNCH's padded row count. Emitting them as slices would mean
    /// inventing a bound for the length, so the shape says what is actually known instead.
    Fill { value: f32, len: usize },
}

impl ConstValues {
    /// The values for the bind ABI, BORROWED WHERE THEY CAN BE.
    ///
    /// ⭐ THIS IS WHY THE ENUM EARNS ITS KEEP. `run_step` only ever reads the row (it feeds
    /// `f32_to_f16_le`), so an emitted table has no reason to be copied on the way there — and
    /// the two biggest constants are the `[hd,hd]` identity and rope-P kernels, `2·hd²` floats
    /// that were memcpy'd per token to be read once. A `Fill` still materialises, because `len`
    /// copies of a value is not a slice that exists anywhere.
    pub fn to_cow(&self) -> std::borrow::Cow<'static, [f32]> {
        match self {
            ConstValues::Borrowed(v) => std::borrow::Cow::Borrowed(v),
            ConstValues::Owned(v) => std::borrow::Cow::Owned(v.clone()),
            ConstValues::Fill { value, len } => std::borrow::Cow::Owned(vec![*value; *len]),
        }
    }

    /// The values, materialised.
    pub fn to_vec(&self) -> Vec<f32> {
        match self {
            ConstValues::Borrowed(v) => v.to_vec(),
            ConstValues::Owned(v) => v.clone(),
            ConstValues::Fill { value, len } => vec![*value; *len],
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ConstValues::Borrowed(v) => v.len(),
            ConstValues::Owned(v) => v.len(),
            ConstValues::Fill { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// THE synthetic constants a bundle needs, as `(tid, values)` in bind order.
///
/// ⛔ ONE FILL SITE, AND THE SECOND ONE WAS A REAL BUG TWICE. These were built
/// by hand in `run_prefill_batch` AND in `superdsc_forward_chunk`, and the two
/// lists drifted — twice, in the same way, both found only on-card:
///
///   * `IDENTITY_TID`: its placement and its `uses_identity` flag were both
///     fixed, but the only FILL was inside `run_prefill_batch`, which decode
///     never calls. Decode's identity stayed zero-initialised, silently zeroing
///     every copy-via-matmul-by-identity op it runs (`new_k`/`new_v` GQA
///     replication, kv cachewr).
///   * `ATTN_ZERO_TID`: same shape of gap one level removed — placement and
///     consumer fixed together, the worker BIND still missing for decode, so
///     the pad-row zero-copy read unbound seg0 garbage.
///
/// Both are "declared, gated correctly, and never filled on one of the two
/// paths". A single list makes that unrepresentable: the two callers now differ
/// only in the [`ConstantEnv`] they pass, which is DATA.
pub fn synthetic_constants(env: &ConstantEnv) -> Vec<(u32, ConstValues)> {
    use crate::lower_subtile_tape_to_superdsc as sd;
    use ktir_superdsc::sdsc_abstract::{rope_p_entry, stage_kernel_table};
    let mut out: Vec<(u32, ConstValues)> = Vec::new();
    let (hd, h) = (env.head_dim, env.hidden);

    // RMSNorm Newton-rsqrt bound const: 0.5 (EXACT in fp16). The on-card
    // rmsnorm derives 1.0/1.5/-1.0 from it — exact math, not tunable.
    out.push((sd::RMS_HALF_TID, ConstValues::Borrowed(&RMS_HALF)));

    // fp8 W8A8 activation-quant clamp consts — E4M3 bounds ±448 plus 1/448 for
    // the `qfp8ch` per-token amax→a_scale. Bound unconditionally: the per-step
    // refill skips them on a dense bundle where they are not placed. (Unbound
    // was the "clamp consts never bound ⇒ garbage quant" gap.)
    out.push((sd::FP8_POS448_TID, ConstValues::Borrowed(&FP8_POS448)));
    out.push((sd::FP8_NEG448_TID, ConstValues::Borrowed(&FP8_NEG448)));
    out.push((sd::FP8_INV448_TID, ConstValues::Borrowed(&FP8_INV448)));

    // Multi-row rmsnorm only: at rows == 1 the reduce is a plain reduce-MAX and
    // neither constant is read (a decode bundle still PLACES `RMS_INVCOLS`,
    // which is why this asks the row count and not the placement).
    let reductions = env.rows > 1;
    if reductions {
        // 1/hidden — the mq>1 sum-based amax pre-scale/un-scale (reduce-MAX is
        // unusable on a multi-row tensor, so amax = sum|x| via a multi-row SUM).
        out.push((sd::RMS_INVCOLS_TID, ConstValues::Borrowed(env.rms_invcols)));
    }
    // ⛔ BOTH REDUCE CONSTS ARE GATED THE SAME WAY, not just RMS_INVCOLS.
    // `ONES_REDUCE` and `RMS_INVCOLS` belong to the SAME fact — this bundle
    // takes the multi-row reduce path — so gating them differently would let a
    // decode bundle bind one and not the other. Decode is rows==1 and takes
    // neither; that was the previous behaviour and it is now one condition
    // rather than two omissions.
    if reductions && env.uses_ones_reduce {
        // Bind the FULL baked placement length: the fp8-prefill L2 amax enlarges
        // ONES to cover down_proj (K = intermediate > hidden), and binding only
        // one stick per hidden column leaves the tail rows reading adjacent
        // seg0 consts. The stick is Fp16's own (the ladder's derivation), never
        // a spelled 64.
        let len = match env.ones_reduce_len {
            Some(len) => len.get(),
            None => h * FP16_ELEMS_PER_STICK as usize,
        };
        out.push((sd::ONES_REDUCE_TID, ConstValues::Fill { value: 1.0, len }));
    }
    if env.uses_identity {
        // ⭐ ONE IDENTITY PER ATTENTION CLASS, BUILT AT LOAD. A reserved seg0 tid has no
        // RetileDescriptor, so the host fill IS the device layout, and each class's table is
        // consumed as that class's `[hd_c, hd_c]` matmul KERNEL — staged through the SAME
        // `stage_kernel_table` the emission's addressing law comes from. One table per DISTINCT
        // attention head dim because a hybrid model's single max-hd placement holding a base-hd
        // table zeroes the wide class's upper lanes (the gemma-4 defect, dump-proven).
        for (class, &hd) in env.attn_class_hds.iter().enumerate() {
            let table = stage_kernel_table(hd as usize, |i, j| if i == j { 1.0 } else { 0.0 });
            out.push((sd::identity_class_tid(class), ConstValues::Owned(table)));
        }
    }

    // Zeros for new_k/new_v's PADDING rows [mq..mq_pad), which the emitter
    // clears via a real copy from this tensor.
    out.push((
        sd::ATTN_ZERO_TID,
        ConstValues::Fill {
            value: 0.0,
            len: env.mq_pad * hd,
        },
    ));

    if hd >= 2 {
        // One rope-P per rope class, built at load from the Kani-proven `rope_p_entry` and staged
        // through the kernel layout. Only a one-stick head's rope reads a table; one table per
        // class, never a composite.
        for (class, &hd_c) in env.rope_class_hds.iter().enumerate() {
            if hd_c < 2 {
                continue;
            }
            let table = stage_kernel_table(hd_c as usize, |inn, o| {
                rope_p_entry(hd_c as usize, inn, o) as f32
            });
            out.push((sd::rope_p_class_tid(class), ConstValues::Owned(table)));
        }
    }

    // granite ScalarMul multipliers: `t{scalarmul_scale_tid(i)} = [scale_i]`, a
    // [1,1] fp16 the on-device pointwise `mul` reads. Unbound = 0 = wrong output.
    for i in 0..env.scalarmul_scales.len() {
        // A SUBSLICE of the emitted scales, not a copy of one: the layout already carries this
        // array as a `static`, and a `[1,1]` const is one element of it.
        out.push((
            sd::scalarmul_scale_tid(i),
            ConstValues::Borrowed(&env.scalarmul_scales[i..=i]),
        ));
    }

    out
}

// ── THE CONSTANTS, AS TAPE STEPS ────────────────────────────────────────────

/// One `ToDevice` operand per constant, in bind order.
///
/// Split from [`constant_steps`] so the steps can BORROW this: a step's operand
/// list is a slice, and the caller owns the storage. That is the same shape the
/// generated form takes, where both are `static`.
pub fn constant_operands(
    consts: &[(u32, ConstValues)],
) -> Vec<scratchy_subtile::host_tape::Operand> {
    use scratchy_subtile::host_tape::{Operand, TensorId, Transfer};
    consts
        .iter()
        .map(|(tid, _)| Operand {
            tensor: TensorId(*tid),
            // A constant is produced on the HOST and read by the device, so it
            // goes up. This is the `ToDevice`-output case — the one the first
            // cut of the player could not express.
            transfer: Transfer::ToDevice,
        })
        .collect()
}

/// The constants as a tape: one HOST step per constant (it is computed, not
/// read from a device), each uploading its own output.
///
/// ⛔ `KernelId(i)` INDEXES THE CONSTANT LIST. A constant IS a kernel — a tiny
/// CPU one that fills a buffer — so it needs no new step kind, exactly as a
/// weight load needs none. The launcher's `host_call(KernelId(i))` produces
/// `consts[i]`, and the `ToDevice` output then uploads it.
pub fn constant_steps(
    ops: &[scratchy_subtile::host_tape::Operand],
) -> Vec<scratchy_subtile::host_tape::Step<'_>> {
    use scratchy_subtile::host_tape::{KernelId, Site, Step};
    (0..ops.len())
        .map(|i| Step {
            kernel: KernelId(i as u32),
            site: Site::Host,
            inputs: &[],
            outputs: &ops[i..i + 1],
        })
        .collect()
}

/// The launcher that turns tape steps into the `acts` list a SuperDSC step
/// binds — spyre's `h2d`, for constants.
///
/// ⛔ IT STAGES, THEN UPLOADS, rather than looking the value up on `h2d`. The
/// shortcut (have `h2d` find the constant by tid and skip `host_call`) would
/// work and would be shorter, but it would model a host kernel as doing
/// nothing, and the whole claim being tested is that a constant IS a kernel
/// whose output happens to go up. Staging keeps the two halves distinct, and
/// the tid assertion below then actually checks that the step's kernel and its
/// operand agree — a check the shortcut cannot make because it has no second
/// opinion to compare against.
pub struct ActsLauncher<'a> {
    consts: &'a [(u32, ConstValues)],
    staged: Option<(u32, &'a ConstValues)>,
    /// The binds, in play order — handed to `run_step` verbatim.
    pub acts: Vec<Bind>,
}

/// A tape step named a kernel and an operand that disagree.
#[derive(Debug)]
pub struct LaunchError(pub String);

impl<'a> ActsLauncher<'a> {
    pub fn new(consts: &'a [(u32, ConstValues)]) -> Self {
        Self {
            consts,
            staged: None,
            acts: Vec::with_capacity(consts.len()),
        }
    }
}

impl scratchy_subtile::host_tape::Launcher for ActsLauncher<'_> {
    type Error = LaunchError;

    fn host_call(&mut self, k: scratchy_subtile::host_tape::KernelId) -> Result<(), Self::Error> {
        let c = self
            .consts
            .get(k.0 as usize)
            .ok_or_else(|| LaunchError(format!("no constant kernel {}", k.0)))?;
        self.staged = Some((c.0, &c.1));
        Ok(())
    }

    fn h2d(&mut self, t: scratchy_subtile::host_tape::TensorId) -> Result<(), Self::Error> {
        let (tid, vals) = self
            .staged
            .take()
            .ok_or_else(|| LaunchError(format!("h2d t{} with nothing staged", t.0)))?;
        // The step's OPERAND and its KERNEL must name the same tensor. They are
        // built from one list so they agree by construction — which is exactly
        // why checking is cheap and why a future generated tape, where they
        // come from different emission sites, gets the check for free.
        if tid != t.0 {
            return Err(LaunchError(format!(
                "step uploads t{} but its kernel produced t{tid}",
                t.0
            )));
        }
        self.acts.push((bundle::PlaceId::Act(tid), vals.to_cow()));
        Ok(())
    }

    fn d2h(&mut self, t: scratchy_subtile::host_tape::TensorId) -> Result<(), Self::Error> {
        Err(LaunchError(format!(
            "d2h t{} — the constant tape reads nothing back",
            t.0
        )))
    }

    fn launch(&mut self, k: scratchy_subtile::host_tape::KernelId) -> Result<(), Self::Error> {
        Err(LaunchError(format!(
            "launch {} — the constant tape has no device step",
            k.0
        )))
    }
}

/// Play the constant tape and return the binds, in order.
///
/// This is what the per-forward binder calls instead of pushing
/// [`synthetic_constants`] directly. Same tids, same values, same order —
/// pinned by `playing_the_constant_tape_matches_synthetic_constants`.
pub fn constant_acts(env: &ConstantEnv) -> Result<Vec<Bind>, LaunchError> {
    let consts = synthetic_constants(env);
    let ops = constant_operands(&consts);
    let steps = constant_steps(&ops);
    let mut l = ActsLauncher::new(&consts);
    scratchy_subtile::host_tape::play(
        &scratchy_subtile::host_tape::HostTape { steps: &steps },
        &mut l,
    )?;
    Ok(l.acts)
}

#[cfg(test)]
mod constant_tape_tests {
    use super::*;

    /// ⭐⭐⭐ A CAPACITY CANNOT BE PASSED WHERE A LAUNCH'S ROWS ARE WANTED. That is the whole
    /// point of the two types, and this pins the properties the compiler rests on: there is no
    /// `From<usize>` for `StagedRows` (the only doors are `of_launch` and `ONE`), and
    /// `RowCapacity` yields no bare count at all — only `admits` and a diagnostic `stated`.
    ///
    /// Both bugs this prevents were real and were made twice in one file: a decode step staging 96
    /// rows because it took the bundle's capacity, and the reduce constants binding on decode
    /// because `rows > 1` was asked of that same capacity.
    #[test]
    fn a_staged_width_is_not_a_capacity() {
        let cap = RowCapacity(96);
        let one = StagedRows::ONE;
        assert_eq!(one.get(), 1);
        assert!(cap.admits(one), "a 96-row bundle takes a 1-row launch");
        assert!(
            cap.admits(StagedRows::of_launch(96).unwrap()),
            "and a full one"
        );
        assert!(
            !cap.admits(StagedRows::of_launch(97).unwrap()),
            "but not a wider one"
        );
        // ⛔ Zero is not a launch: it is also the value this hardware reads as a maximum.
        assert!(StagedRows::of_launch(0).is_none());
    }

    use scratchy_subtile::host_tape::{HostTape, KernelId, Launcher, TensorId, play};

    #[derive(Default)]
    struct Trace(Vec<String>);
    impl Launcher for Trace {
        type Error = ();
        fn h2d(&mut self, t: TensorId) -> Result<(), ()> {
            self.0.push(format!("h2d {}", t.0));
            Ok(())
        }
        fn d2h(&mut self, t: TensorId) -> Result<(), ()> {
            self.0.push(format!("d2h {}", t.0));
            Ok(())
        }
        fn launch(&mut self, k: KernelId) -> Result<(), ()> {
            self.0.push(format!("launch {}", k.0));
            Ok(())
        }
        fn host_call(&mut self, k: KernelId) -> Result<(), ()> {
            self.0.push(format!("host {}", k.0));
            Ok(())
        }
    }

    fn env(rows: usize) -> ConstantEnv {
        ConstantEnv {
            hidden: 2048,
            head_dim: 64,
            mq_pad: 64,
            uses_ones_reduce: true,
            ones_reduce_len: None,
            uses_identity: true,
            rows,
            scalarmul_scales: &[1.5, 2.5],
            // A uniform-model class set: one rope class, one attention class, both the base 64 —
            // which resolves to the class-0 sentinels `ROPE_P_TID`/`IDENTITY_TID`, exactly what a
            // single-class model's bind must still name.
            rope_class_hds: &[64],
            attn_class_hds: &[64],
            rms_invcols: Vec::leak(vec![1.0f32 / 2048.0; 64]),
        }
    }

    /// ⭐ THE EQUIVALENCE THAT MAKES THE PORT SAFE: playing the constant tape
    /// visits exactly the tids `synthetic_constants` produces, in exactly that
    /// order. The live binder pushes that list directly today; this proves the
    /// tape formulation is the same sequence before anything is rewired.
    ///
    /// Run for BOTH row regimes, because the set differs between them (the two
    /// reduce constants are multi-row only) — an equivalence that only held for
    /// decode would hide precisely the drift this work is removing.
    #[test]
    fn playing_the_constant_tape_matches_synthetic_constants() {
        for rows in [1usize, 64] {
            let consts = synthetic_constants(&env(rows));
            let ops = constant_operands(&consts);
            let steps = constant_steps(&ops);

            let mut t = Trace::default();
            play(&HostTape { steps: &steps }, &mut t).expect("plays");

            // Every constant is: run its host kernel, then upload it.
            let want: Vec<String> = consts
                .iter()
                .enumerate()
                .flat_map(|(i, (tid, _))| [format!("host {i}"), format!("h2d {tid}")])
                .collect();
            assert_eq!(
                t.0, want,
                "rows={rows}: the tape must visit the same constants, in the same order, \
                 as the list the live binder pushes"
            );
        }
    }

    /// ⭐ THE FUNCTION THE WORKER ACTUALLY CALLS, locked against the list it
    /// replaced. `playing_the_constant_tape_matches_synthetic_constants` pins
    /// the TRACE; this pins the RESULT — the `(name, values)` pairs handed to
    /// `run_step` — so the wired path cannot drift from the direct one.
    #[test]
    fn constant_acts_equals_pushing_the_list_directly() {
        for rows in [1usize, 64] {
            let want: Vec<Bind> = synthetic_constants(&env(rows))
                .into_iter()
                .map(|(tid, v)| (bundle::PlaceId::Act(tid), v.to_cow()))
                .collect();
            let got = constant_acts(&env(rows)).expect("plays");
            assert_eq!(got.len(), want.len(), "rows={rows}: same number of binds");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.0, w.0, "rows={rows}: same bind name, same order");
                assert_eq!(g.1, w.1, "rows={rows}: same values for {}", g.0);
            }
        }
    }

    /// The row regimes really do differ, so the test above is not vacuously
    /// comparing two identical lists. Multi-row adds `RMS_INVCOLS` and
    /// `ONES_REDUCE`; decode has neither.
    #[test]
    fn the_multi_row_regime_adds_exactly_the_two_reduce_constants() {
        use crate::lower_subtile_tape_to_superdsc as sd;
        let ids = |rows| -> Vec<u32> {
            synthetic_constants(&env(rows))
                .into_iter()
                .map(|(t, _)| t)
                .collect()
        };
        let (one, many) = (ids(1), ids(64));
        let extra: Vec<u32> = many.iter().filter(|t| !one.contains(t)).copied().collect();
        assert_eq!(
            extra,
            vec![sd::RMS_INVCOLS_TID, sd::ONES_REDUCE_TID],
            "multi-row adds the reduce pair and nothing else"
        );
    }

    /// ⭐ THE PER-CLASS BIND — a hybrid class set binds one P and one identity PER CLASS, at that
    /// class's own tid, each table staged through `stage_kernel_table` at that class's head dim.
    /// This is the load-time half of the gemma-4 fix: the bake carries the head dims, and the
    /// tables are built HERE (a 512² literal table would be 262k f32 of expansion).
    #[test]
    fn a_hybrid_class_set_binds_one_table_per_class_at_its_own_tid() {
        use crate::lower_subtile_tape_to_superdsc as sd;
        use ktir_superdsc::sdsc_abstract::{rope_p_entry, stage_kernel_table};
        let mut env = env(1);
        env.rope_class_hds = &[128, 64];
        env.attn_class_hds = &[128, 64];
        env.uses_identity = true;
        let consts = synthetic_constants(&env);
        let get = |tid: u32| {
            consts
                .iter()
                .find(|(t, _)| *t == tid)
                .map(|(_, v)| v.to_vec())
        };
        // One P per class, at the class tids (class 0 = the sentinel).
        for (class, hd) in [(0usize, 128u32), (1, 64)] {
            let tid = sd::rope_p_class_tid(class);
            let table = get(tid).unwrap_or_else(|| panic!("rope class {class} (t{tid}) not bound"));
            let want = stage_kernel_table(hd as usize, |inn, o| {
                rope_p_entry(hd as usize, inn, o) as f32
            });
            assert_eq!(table.len(), hd as usize * hd as usize);
            assert_eq!(table, want, "rope class {class}'s table is hd={hd}'s P");
            // The identity, likewise.
            let itid = sd::identity_class_tid(class);
            let itable =
                get(itid).unwrap_or_else(|| panic!("identity class {class} (t{itid}) not bound"));
            let iwant = stage_kernel_table(hd as usize, |i, j| if i == j { 1.0 } else { 0.0 });
            assert_eq!(itable, iwant, "identity class {class}'s table is hd={hd}'s");
        }
        // And the tables are DIFFERENT — the composite-single-P mistake would make class 1's table
        // the max-hd one (the nonzero block in the wrong places for a 64-wide rotation).
        assert_ne!(
            get(sd::rope_p_class_tid(0)).unwrap(),
            get(sd::rope_p_class_tid(1)).unwrap(),
            "the two rope classes bound the SAME P — the composite-single-P defect"
        );
    }

    /// The staged pad lanes spell the sampler's all-NaN answer (#666): an all-NaN row's one-hot
    /// falls on a pad lane, whose `ginc`, `binc` and `linc` read back idx = `ginc·4096 + binc·64 +
    /// linc` — `sample_sentinel`, the host reference's answer, past the vocab (the readback's
    /// refusal) and inside the chain tables' extent (the next step's gather stays in bounds).
    /// At a small vocab, granite's, and gemma-4's power of two, which pads to the next one.
    #[test]
    fn the_staged_pad_lanes_spell_the_all_nan_sentinel() {
        use scratchy_subtile::subtile_ir::{
            SAMPLE_BLOCK, SAMPLE_GROUP_BLOCKS, SAMPLE_SENTINEL_OFFSET, sample_pad_vocab,
            sample_sentinel,
        };
        for vocab in [5u32, 49155, 262144] {
            let tables = sample_staged_tables(vocab, 1);
            // The last lane of a `[1, pad_v]` f32 table is a pad lane at every vocab.
            let pad = |t: usize| {
                let (bytes, dt, _) = &tables[t];
                assert_eq!(*dt, scratchy_tensors::DType::F32);
                let last = bytes.len() - 4;
                f32::from_le_bytes(bytes[last..].try_into().unwrap()) as u32
            };
            let (binc, linc, ginc) = (pad(2), pad(3), pad(8));
            let idx = ginc * (SAMPLE_BLOCK * SAMPLE_GROUP_BLOCKS) + binc * SAMPLE_BLOCK + linc;
            assert_eq!(idx, sample_sentinel(vocab), "vocab {vocab}");
            assert!(
                idx >= vocab,
                "vocab {vocab}: the sentinel is past the vocab"
            );
            assert!(
                idx < sample_pad_vocab(vocab) + SAMPLE_SENTINEL_OFFSET + 1,
                "vocab {vocab}: the chain's tables reach the sentinel's row"
            );
        }
    }
}

#[cfg(test)]
mod bank_pad_tests {
    use super::*;
    use std::num::NonZeroU32;

    fn nz(v: u32) -> NonZeroU32 {
        NonZeroU32::new(v).unwrap()
    }

    /// Each expert's stated rows land at the head of its staged ones, in their order, and every
    /// other element is zero — both pads at once: rows within an expert, columns within a row.
    #[test]
    fn a_banks_stated_rows_lead_their_staged_ones_and_the_rest_is_zero() {
        let rows = BankRows::new(nz(2), [nz(2), nz(3)], [nz(3), nz(4)]).unwrap();
        let stated: Vec<u8> = (1..=12).collect();
        let staged = stage_bank_rows(&rows, &stated, 1).unwrap();
        assert_eq!(
            &staged[..],
            &[
                1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0, 0, //
                7, 8, 9, 0, 10, 11, 12, 0, 0, 0, 0, 0,
            ]
        );
    }

    /// A two-byte element is copied whole.
    #[test]
    fn a_banks_elements_are_copied_whole() {
        let rows = BankRows::new(nz(1), [nz(1), nz(2)], [nz(2), nz(2)]).unwrap();
        let staged = stage_bank_rows(&rows, &[1, 2, 3, 4], 2).unwrap();
        assert_eq!(&staged[..], &[1, 2, 3, 4, 0, 0, 0, 0]);
    }

    /// Staged rows narrower than the stated ones are no bank.
    #[test]
    fn a_staged_extent_narrower_than_its_stated_one_is_no_bank() {
        assert_eq!(BankRows::new(nz(1), [nz(2), nz(2)], [nz(1), nz(2)]), None);
        assert_eq!(BankRows::new(nz(1), [nz(2), nz(2)], [nz(2), nz(1)]), None);
    }
}

#[cfg(test)]
mod tp_slice_tests {
    use super::*;
    use crate::bundle_code::collective::{Rank, TpWorld, ranks};
    type W2 = TpWorld<2>;
    type W4 = TpWorld<4>;

    /// A gemm weight's bytes sit on disk as `[n, k]`: its K-split (`Rows`) takes a column block of
    /// those bytes and its N-split (`Cols`) a row block, each rank its own, and a `Whole` source
    /// passes through untouched — a multi-byte element moving as one.
    #[test]
    fn a_rank_stages_its_block_of_the_disk_bytes() {
        let (r0, r1) = (Rank::<W2>::of::<0>(), Rank::<W2>::of::<1>());
        // Logical [k=2, n=4]; on disk [n=4, k=2], element (n, k) = 10·n + k.
        let disk: Vec<u8> = (0..4u8)
            .flat_map(|n| (0..2u8).map(move |k| 10 * n + k))
            .collect();
        let cut =
            |shard, me| cut_source_bytes::<W2>(shard, me, 7, disk.as_slice(), 1, (2, 4), true);
        assert_eq!(cut(SourceShard::Rows, r0), Ok(vec![0, 10, 20, 30]));
        assert_eq!(cut(SourceShard::Rows, r1), Ok(vec![1, 11, 21, 31]));
        assert_eq!(cut(SourceShard::Cols, r0), Ok(vec![0, 1, 10, 11]));
        assert_eq!(cut(SourceShard::Cols, r1), Ok(vec![20, 21, 30, 31]));
        assert_eq!(cut(SourceShard::Whole, r1), Ok(disk.clone()));
        // A two-byte element moves as one: a norm row [1, 4] split by columns.
        let row: Vec<u8> = (0..8).collect();
        assert_eq!(
            cut_source_bytes::<W2>(SourceShard::Cols, r1, 3, row.as_slice(), 2, (1, 4), false),
            Ok(vec![4, 5, 6, 7])
        );
    }

    /// An uneven vocabulary's padded N-split (`ColBlocks`) is a row block of the disk bytes like
    /// the even one, the last rank's rows past the vocabulary staged zero — the columns its local
    /// projection computes and the all-gather crops.
    #[test]
    fn a_padded_block_stages_zeros_past_the_source() {
        let (r0, r1) = (Rank::<W2>::of::<0>(), Rank::<W2>::of::<1>());
        // Logical [k=2, n=3]; on disk [n=3, k=2], element (n, k) = 10·n + k.
        let disk: Vec<u8> = (0..3u8)
            .flat_map(|n| (0..2u8).map(move |k| 10 * n + k))
            .collect();
        let block = SourceShard::ColBlocks {
            block: std::num::NonZeroU32::new(2).unwrap(),
        };
        let cut = |me| cut_source_bytes::<W2>(block, me, 7, disk.as_slice(), 1, (2, 3), true);
        assert_eq!(cut(r0), Ok(vec![0, 1, 10, 11]));
        assert_eq!(cut(r1), Ok(vec![20, 21, 0, 0]));
    }

    /// Every cut it cannot make byte-exactly is refused by name.
    #[test]
    fn a_cut_it_cannot_make_is_refused() {
        let r0 = Rank::<W2>::of::<0>();
        assert_eq!(
            cut_source_bytes::<W2>(SourceShard::Cols, r0, 1, &[0; 6], 1, (2, 4), false),
            Err(SliceRefusal::Size {
                id: 1,
                bytes: 6,
                want: 8
            })
        );
        assert_eq!(
            cut_source_bytes::<W2>(SourceShard::Cols, r0, 1, &[0; 3], 1, (1, 3), false),
            Err(SliceRefusal::Indivisible {
                id: 1,
                shard: SourceShard::Cols,
                rows: 1,
                cols: 3
            })
        );
        assert_eq!(
            cut_source_bytes::<W2>(SourceShard::Rows, r0, 1, &[0; 24], 3, (2, 4), true),
            Err(SliceRefusal::Element { id: 1, bytes: 3 })
        );
        let heads = SourceShard::HeadRows {
            heads: std::num::NonZeroU32::new(2).unwrap(),
        };
        assert_eq!(
            cut_source_bytes::<W2>(heads, r0, 1, &[0; 8], 1, (2, 4), true),
            Err(SliceRefusal::HeadSplitGemm { id: 1 })
        );
    }

    /// The cut at a wider world: a `[2, 8]` norm row-pair split four ways by columns gives each of
    /// the four ranks its own two-column block, and a split that does not divide by four refuses.
    #[test]
    fn four_ranks_each_stage_their_block() {
        let row: Vec<u8> = (0..16).collect();
        let got: Vec<Vec<u8>> = ranks::<W4>()
            .map(|r| {
                cut_source_bytes::<W4>(SourceShard::Cols, r, 3, row.as_slice(), 1, (2, 8), false)
                    .unwrap()
            })
            .collect();
        assert_eq!(
            got,
            [
                vec![0, 1, 8, 9],
                vec![2, 3, 10, 11],
                vec![4, 5, 12, 13],
                vec![6, 7, 14, 15]
            ]
        );
        let r0 = Rank::<W4>::of::<0>();
        assert!(matches!(
            cut_source_bytes::<W4>(SourceShard::Cols, r0, 3, &[0; 12], 1, (2, 6), false),
            Err(SliceRefusal::Indivisible { .. })
        ));
    }

    /// ⭐ THE ALL-RANKS CUT IS THE PER-RANK CUT, at the bytes, over the same fixtures the
    /// per-rank law is pinned on — every law, both orientations, both element widths,
    /// every world under test. The one-pass scatter cut may change HOW the source is
    /// read, never WHICH bytes a rank holds.
    #[test]
    fn the_all_ranks_cut_is_the_per_rank_cut_at_the_bytes() {
        /// One law over one source: its bytes, element width, one-rank shape, whether it
        /// is a gemm weight (disk order transposed), and the law itself.
        struct Case<'a> {
            bytes: &'a [u8],
            elem: usize,
            whole: (u32, u32),
            is_gemm: bool,
            shard: SourceShard,
        }
        // Logical [k=2, n=4] gemm (disk [n=4, k=2]), a [1, 4] two-byte norm row, a
        // padded [k=2, n=3] gemm (ColBlocks/RowBlocks), and a [2, 8] row-pair.
        let disk: Vec<u8> = (0..4u8)
            .flat_map(|n| (0..2u8).map(move |k| 10 * n + k))
            .collect();
        let row: Vec<u8> = (0..8).collect();
        let padded: Vec<u8> = (0..3u8)
            .flat_map(|n| (0..2u8).map(move |k| 10 * n + k))
            .collect();
        let wide: Vec<u8> = (0..16).collect();
        let block = SourceShard::ColBlocks {
            block: std::num::NonZeroU32::new(2).unwrap(),
        };
        let heads = SourceShard::HeadRows {
            heads: std::num::NonZeroU32::new(2).unwrap(),
        };
        let cases = [
            Case {
                bytes: &disk,
                elem: 1,
                whole: (2, 4),
                is_gemm: true,
                shard: SourceShard::Rows,
            },
            Case {
                bytes: &disk,
                elem: 1,
                whole: (2, 4),
                is_gemm: true,
                shard: SourceShard::Cols,
            },
            Case {
                bytes: &disk,
                elem: 1,
                whole: (2, 4),
                is_gemm: true,
                shard: SourceShard::Whole,
            },
            Case {
                bytes: &row,
                elem: 2,
                whole: (1, 4),
                is_gemm: false,
                shard: SourceShard::Cols,
            },
            Case {
                bytes: &row,
                elem: 2,
                whole: (1, 4),
                is_gemm: false,
                shard: SourceShard::Whole,
            },
            Case {
                bytes: &padded,
                elem: 1,
                whole: (2, 3),
                is_gemm: true,
                shard: block,
            },
            Case {
                bytes: &padded,
                elem: 1,
                whole: (2, 3),
                is_gemm: true,
                shard: SourceShard::RowBlocks {
                    block: std::num::NonZeroU32::new(2).unwrap(),
                },
            },
            Case {
                bytes: &wide,
                elem: 1,
                whole: (2, 8),
                is_gemm: false,
                shard: SourceShard::Cols,
            },
            Case {
                bytes: &wide,
                elem: 1,
                whole: (2, 8),
                is_gemm: false,
                shard: SourceShard::Rows,
            },
            Case {
                bytes: &wide,
                elem: 1,
                whole: (2, 8),
                is_gemm: false,
                shard: SourceShard::Partial,
            },
            Case {
                bytes: &wide,
                elem: 1,
                whole: (4, 4),
                is_gemm: false,
                shard: heads,
            },
        ];
        for Case {
            bytes,
            elem,
            whole,
            is_gemm,
            shard,
        } in cases
        {
            macro_rules! pin {
                ($t:ty) => {{
                    let all =
                        cut_source_bytes_all_ranks::<$t>(shard, 7, bytes, elem, whole, is_gemm);
                    for r in ranks::<$t>() {
                        let per = cut_source_bytes::<$t>(shard, r, 7, bytes, elem, whole, is_gemm);
                        let got = match &all {
                            Ok(AllRanksCut::Split(v)) => {
                                Ok(v[r.get() as usize].as_slice().to_vec())
                            }
                            Ok(AllRanksCut::Whole) => Ok(bytes.to_vec()),
                            Ok(AllRanksCut::Partial) => Ok(if r.get() == 0 {
                                bytes.to_vec()
                            } else {
                                vec![0u8; bytes.len()]
                            }),
                            Err(e) => Err(e.clone()),
                        };
                        assert_eq!(
                            got,
                            per,
                            "{shard:?} elem {elem} whole {whole:?} gemm {is_gemm}: rank {}",
                            r.get()
                        );
                    }
                }};
            }
            pin!(W2);
            pin!(W4);
        }
    }
}
