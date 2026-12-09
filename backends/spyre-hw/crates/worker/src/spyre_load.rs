// SPDX-License-Identifier: Apache-2.0
//! LOADING — resolve the generated wiring, stage the generated weights, build the sessions.
//!
//! ⛔ NOTHING HERE ANALYSES A MODEL. The wiring is a `static` the `#[forward]` macro emitted and
//! `wiring_to_parsed` reads it; the weights arrive already resolved as `BoundWeight`s from the
//! generated loader. What is left is device-side: the budget check, the sessions the launches go
//! through, and the aliases that make them share one model and one KV pool.

use scratchy_core_model::weight::HfModelConfig;
use scratchy_layers::weights::GpuWeights;
use scratchy_target_spyre::HostBytes;
use scratchy_target_spyre::SpyreAllocator;
// `--target sendnn` swaps the KTIR emulator runner for the on-silicon sendnn
// runner; the bundle type + session type are cfg-selected, everything else
// (weight load, dynamic sources, KV loop, sampling) is shared.
#[cfg(feature = "spyre-hw")]
use crate::spyre_types::SuperDscSession;
// The load is role-generic over `SessionRole`, whose supertrait IS the surface — so every card
// door it reads (CPUs, the peer link, the landing slots) resolves through the bound, and no
// trait import is needed to bring the methods into scope.
#[cfg(not(feature = "spyre-hw"))]
use scratchy_target_spyre::manifest::KtirBundle;
#[cfg(feature = "spyre-hw")]
use scratchy_target_spyre::manifest::SengraphBundle;
#[cfg(not(feature = "spyre-hw"))]
use scratchy_target_spyre::runner::SpyreSession;
use scratchy_tensors::DType as SDType;
use tracing::info;
// `debug` is only reached from the card blocks below.
#[cfg(feature = "spyre-hw")]
use tracing::debug;

/// A weight staged for binding: its tensor id, bytes, dtype and shape.
///
/// ⭐ THE BYTES ARE BY PROVENANCE ([`HostBytes`]): a weight the load viewed off the page
/// cache stays a `View` all the way into the executor's bound map — no private copy of the
/// checkpoint exists between the store's mmap and the staging walk that reads it. A weight
/// whose bytes are REWRITTEN before binding (a pad, a fold, a TP rank's cut) arrives
/// `Owned`, the product of that rewrite. The emulator's form; the card binds each weight's
/// boot walk (`weight_walks`).
#[cfg(any(test, not(feature = "spyre-hw")))]
pub(crate) type StagedWeight = (usize, HostBytes, SDType, Vec<usize>);

/// One rung of a bundle's walk ladder, as the emulator loads it: its body's program and each
/// class's baked body record (`RungBody::walk` is the walk that class's step is staged at). A
/// bundle with no ladder is its own one rung, at the walk its wiring states — no records.
#[cfg(not(feature = "spyre-hw"))]
struct EmuRung {
    fp: &'static str,
    bodies: Option<&'static [scratchy_target_spyre::bundle_code::RungBody<'static>]>,
}

/// ⭐⭐ THE KV POOL'S TABLES A **PREFILL** SESSION MUST STAGE FOR ITSELF — `kv_row_pool` and the int32
/// zero beside it, from the PREFILL bundle's own paged step.
///
/// ⛔ NOT COVERED BY [`adopt_from_owner`], AND THAT IS THE WHOLE POINT. The pool is placed as an
/// INTERMEDIATE colour segment (`CardSeat::Static` → `SegRole::Intermediate`) while the alias list is
/// the RESIDENT segments — weights and KV — alone. So a prefill session that staged none gathered its
/// prefix KV through an **unstaged buffer**: a clean launch, and garbage from the first token of every
/// prompt chunk. Measured on the card (granite-2b and -8b, solo and concurrent alike) the moment the
/// prompt trip began reading the pool. Every prefill session therefore stages its own copy, exactly as
/// it already does for the sampler's staged constants, which sit in the same never-aliased segment.
///
/// ⛔ AND IT COMES FROM THE PREFILL BUNDLE'S STEP, NEVER THE DECODE ONE. A decode bundle's rows are
/// its requests' (`PagedRows::Batch`), which reads its pages through `chunk_page_ids` and stages no
/// pool at all — so `card_statics` on the decode step is EMPTY, and deriving a prefill session's
/// statics from it would leave the defect exactly where it was.
///
/// Empty when this model bakes no prefill bundle, or when its prompt trip reads no pool. The bytes
/// are the bake's (`BakedPagedStep::statics`, `card_statics` of each step).
#[cfg(feature = "spyre-hw")]
fn prefill_pool_statics(
    wirings: &'static scratchy_target_spyre::wiring::Wirings,
) -> Vec<(u32, &'static scratchy_target_spyre::const_image::ConstImage)> {
    // ⭐ EVERY CLASS'S OWN STATICS — a hybrid model's classes each read their own
    // `kv_row_pool` (their kv-head counts differ), while the int32 zero stick is one
    // shared tid: staged once, by the first class that names it.
    let wiring = wirings.prefill.as_ref().unwrap_or(&wirings.decode);
    let mut out: Vec<(u32, &'static scratchy_target_spyre::const_image::ConstImage)> = Vec::new();
    for p in wiring.paged {
        for &(tid, image) in p.statics {
            if !out.iter().any(|(t, _)| *t == tid) {
                out.push((tid, image));
            }
        }
    }
    out
}

/// ⭐ EVERYTHING A BORROWING SESSION NEEDS FROM THE OWNER, AS ONE CALL: the resident segments it
/// ADOPTS by alias, and the spilled weight tail it must be handed its own COPY of.
///
/// ⛔ THE TWO ARE NOT INTERCHANGEABLE, which is the whole reason this exists. A resident segment
/// (weights, KV) is placed identically in every rung's bundle, so the borrower can share the owner's
/// region outright and pay nothing. The weight SPILL slot cannot be shared: it is also an
/// intermediate COLOR segment (`WEIGHT_SPILL_SEGS`), so its extent depends on the rung's query width
/// and `alias_seg_from`'s placement-equality check would — correctly — refuse it. The borrower needs
/// its own region holding its own copy, and `write_seg` from offset 0 is what puts it there:
/// `spill_weight_tail` places the tail at offset 0 of the slot precisely so ONE device image is
/// portable to a bundle whose extent for that segment differs.
///
/// ⛔ AND IT IS NOT OPTIONAL FOR ANY SESSION THAT PRODUCES LOGITS. The spilled tail IS the lm_head /
/// tied embedding, and every prefill rung and decode rung runs the suffix. A session that skips this
/// reads a zero-filled weight where the embedding should be: zero logits, so argmax returns token 0.
/// Not a crash — one wrong token from one rung, exactly the failure shape [`scratchy_target_spyre::bundle_code::RESIDENT_SEGMENTS`] warns of.
/// The IMAGE is taken from the owner AFTER its prepare, so it is the converted, re-tiled device bytes
/// and not the host weight layout, which is why this copies a segment rather than re-staging a
/// tensor.
///
/// Carries the cfg of the `SuperDscSession` it takes: that type — and every session-borrowing site
/// below — is CARD-ONLY, so the emulator build has no owner for anything to adopt from.
#[cfg(feature = "spyre-hw")]
fn adopt_from_owner<R: SessionRole>(
    borrower: &mut SuperDscSession<R>,
    owner: &SuperDscSession<R>,
    spill: &[(
        i64,
        scratchy_target_spyre::bundle_code::collective::PerRank<World, Vec<u8>>,
    )],
) -> Result<(), String> {
    for role in scratchy_target_spyre::bundle_code::RESIDENT_SEGMENTS {
        let seg = role.segment() as i64;
        borrower
            .alias_seg_from(owner, seg)
            .map_err(|e| format!("seg{seg} (resident {role:?}) alias failed: {e}"))?;
    }
    for (seg, image) in spill {
        borrower.write_seg_prefix(*seg, image).map_err(|e| {
            format!(
                "seg{seg} (spilled weight tail, {} B per rank) copy failed: {e}",
                image.first().len()
            )
        })?;
    }
    Ok(())
}

/// The segments this bundle spilled weights into and HOW MANY BYTES of each the spill occupies —
/// [`adopt_from_owner`]'s work list, empty for every model whose weights fit one segment.
///
/// Read off the bake's own verdict, `layout.weight_tail`, which the emitter proved equal to its weight
/// placements before baking it (`bake_layout`). The match has no wildcard: a new kind of tail is a
/// compile error here, not a session that silently skips its copy.
///
/// ⛔ THE LENGTH IS NOT A DETAIL — it is what stops this from corrupting the borrower's scratch. The
/// spill slot is ALSO an intermediate color segment, and a prefill rung's intermediates are WIDER
/// than the decode owner's (they scale with the query rows), so the borrower's segment is larger than
/// the owner's. Copying the owner's WHOLE segment image would therefore land the owner's intermediate
/// bytes on top of the borrower's zero-initialised scratch — turning a zeroed slot into arbitrary
/// non-zero data for any tensor read before it is written. Bounding the copy to the tail's own
/// `[0, len)` leaves every borrower's scratch exactly as `prepare` zeroed it.
///
/// Card-only: the emulator path builds no borrowing session, so nothing reads this work list.
#[cfg(feature = "spyre-hw")]
fn spilled_weight_spans(
    layout: &scratchy_target_spyre::bundle_code::BundleLayout<'static>,
) -> Vec<(i64, usize)> {
    use scratchy_target_spyre::bundle_code::WeightTail;
    match layout.weight_tail {
        WeightTail::InPlace => Vec::new(),
        WeightTail::Spilled { segment, bytes } => vec![(segment as i64, bytes as usize)],
    }
}

#[cfg(feature = "spyre-hw")]
use crate::card::pool::*;
use crate::spyre_types::*;
use crate::spyre_worker::*;
use scratchy_serving_worker::error::ExecutorResult;
use scratchy_serving_worker::worker_factory::resolve_model_path;

/// Parsed per-program metadata + the owned manifest (kept alive for the shared
/// session) + model-level dims. No weights, no session — the caller builds those
/// ONCE across both programs (decode + prefill share weight tensor ids).
pub(crate) struct Parsed {
    // ⛔ THE FOUR cfg'd FIELDS ARE EMULATOR-ONLY: they flow to `BundleMeta`'s own emulator-only
    // fields (see there). Everything else is read on both tiers (dims, capacity, result id,
    // the layers list whose length the load log prints).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) embed_src: usize,
    /// The paged steps the wiring states, one per attention class — see `BundleMeta::paged`.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) paged: Vec<scratchy_target_spyre::wiring::PagedStep>,
    /// cos / sin runtime sources as `(source id, full column width, rotary class)`.
    /// GQA gives more than one width (Q vs K); a hybrid-attention arch (gemma-4)
    /// gives classes different tables. Each is filled by tiling the class's own
    /// per-position rotary row across heads.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) cos_srcs: Vec<(usize, usize, scratchy_target_spyre::wiring::RotaryKind)>,
    /// A sin source also carries the table its rope reads (baked, `BakedSinTable`).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) sin_srcs: Vec<(
        usize,
        usize,
        scratchy_target_spyre::wiring::RotaryKind,
        scratchy_target_spyre::wiring::BakedSinTable,
    )>,
    pub(crate) result_id: usize,
    pub(crate) capacity: usize,
    pub(crate) m_cap: usize,
    pub(crate) hidden: usize,
    pub(crate) kv_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) layers: Vec<LayerWiring>,
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) output_ids: Vec<usize>,
    /// See [`crate::spyre_types::BundleMeta::scalarmul_scales`].
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) scalarmul_scales: &'static [f32],
}

/// Parse one embedded [`KtirBundleData`]: manifest + runtime source ids +
/// per-layer AttnDecode wiring + dims. No disk read, no weights, no session.
/// Build the per-program wiring from the GENERATED static — no parsing.
///
/// ⛔ THIS IS `parse_bundle` WITH THE ANALYSIS REMOVED, NOT REWRITTEN. Every
/// value below was already a typed constant in the macro; it was flattened to
/// JSON, baked as a string, and rebuilt here by `serde_json` plus
/// `match role.as_str()` plus a positional scan of the node list. All three
/// steps are gone: roles are an ENUM (so a new one is a compile error, not an
/// unmatched `_`), and per-layer AttnDecode ids are read rather than inferred
/// from "the argument after the prefix-K argument".
pub(crate) fn wiring_to_parsed(
    w: &'static scratchy_target_spyre::wiring::Wiring,
) -> ExecutorResult<Parsed> {
    let capacity = w
        .capacity()
        .ok_or_else(|| werr("wiring has no attn_mask (re-bake with the length mask)"))?;
    let layers: Vec<LayerWiring> = w
        .layers
        .iter()
        .map(|_l| LayerWiring {
            // Emulator-only, like every field of the struct (and the underscored binding:
            // the card reads none of them, so `_l` is unread under spyre-hw): the card
            // keeps the K/V cache RESIDENT and writes this step's V device-side, so no
            // host binding names a cache source or lift id there.
            #[cfg(not(feature = "spyre-hw"))]
            prefix_k_src: _l.prefix_k as usize,
            #[cfg(not(feature = "spyre-hw"))]
            prefix_v_src: _l.prefix_v as usize,
        })
        .collect();
    if layers.is_empty() {
        return Err(werr("wiring carries no per-layer AttnDecode wiring"));
    }
    #[cfg(not(feature = "spyre-hw"))]
    let triples = |v: &'static [(u32, u32, scratchy_target_spyre::wiring::RotaryKind)]| -> Vec<
        (usize, usize, scratchy_target_spyre::wiring::RotaryKind),
    > {
        v.iter()
            .map(|&(i, w, k)| (i as usize, w as usize, k))
            .collect()
    };
    // A sin source carries its table form beside its class, as the wiring bakes it.
    #[cfg(not(feature = "spyre-hw"))]
    let quads = |v: &'static [(
        u32,
        u32,
        scratchy_target_spyre::wiring::RotaryKind,
        scratchy_target_spyre::wiring::BakedSinTable,
    )]|
     -> Vec<(
        usize,
        usize,
        scratchy_target_spyre::wiring::RotaryKind,
        scratchy_target_spyre::wiring::BakedSinTable,
    )> {
        v.iter()
            .map(|&(i, w, k, t)| (i as usize, w as usize, k, t))
            .collect()
    };
    let embed_src = w.embed_src as usize;
    Ok(Parsed {
        #[cfg(not(feature = "spyre-hw"))]
        embed_src,
        #[cfg(not(feature = "spyre-hw"))]
        cos_srcs: triples(w.cos_srcs),
        #[cfg(not(feature = "spyre-hw"))]
        sin_srcs: quads(w.sin_srcs),
        result_id: w.result as usize,
        capacity,
        m_cap: (w.tensor_shapes[embed_src].0 as usize).max(1),
        hidden: w.geometry.hidden as usize,
        kv_dim: w.geometry.kv_dim as usize,
        vocab: w.geometry.vocab as usize,
        layers,
        #[cfg(not(feature = "spyre-hw"))]
        scalarmul_scales: w.scalarmul_scales,
        // The tensor the host reads back after a pass: the result. The KV stays on the device — each
        // layer's write scatters it into the pools its attention gathers from.
        #[cfg(not(feature = "spyre-hw"))]
        output_ids: vec![w.result as usize],
        #[cfg(not(feature = "spyre-hw"))]
        paged: w.paged.iter().map(|p| p.step).collect(),
    })
}

/// The host bytes behind a tensor. Spyre's allocator is a HOST allocator, so a
/// `GpuTensor`'s pointer is host memory and this is a plain view — no copy, no
/// device transfer.
///
/// ⛔ NOT `cfg(not(spyre-hw))`, AND IT NEVER COULD BE. This carried an emulator-only gate while its
/// sole caller, [`stage_bound_weights`], is ungated and needs the bytes on BOTH tiers — the card
/// branch immediately below the call re-binds `bytes` to physically transpose `[n,k]` → `[k,n]` before
/// staging. So the gate made the card build reference a function that did not exist there
/// (`cannot find function gpu_tensor_bytes`, twice), which is why no `spyre-hw` binary has ever linked
/// on this branch. Host bytes are correct at both tiers: the allocator is a host allocator either way,
/// and the card path uploads FROM this buffer rather than reading device memory through it.
pub(crate) fn gpu_tensor_bytes(t: &scratchy_tensors::GpuTensor) -> &[u8] {
    // SAFETY: `t` was produced by the generated binding from a `Weights` field,
    // whose buffer the `GpuWeights` allocator owns and keeps alive for the
    // caller's scope; `size_bytes()` is that buffer's own extent.
    unsafe { std::slice::from_raw_parts(t.as_ptr::<u8>(), t.size_bytes()) }
}

/// Stage every bound weight as TYPED BYTES (no f32 round-trip): f16 verbatim,
/// bf16 narrowed on ingest. Bound VERBATIM (zero-copy, no transpose) — GEMM
/// weights stay on-disk `[out, in] = [n, k]` and the emitter reads them with a
/// transpose-B `indexing_maps`.
///
/// ⭐ THE INPUT IS THE GENERATED BINDING, NOT A MANIFEST. Every entry already
/// names a `Weights` field, so there is no on-disk key to rebuild here. That
/// deleted three things this function used to carry:
///   - the `"{disk}.weight"` / `"{disk}.weight_scale"` naming rule, which could
///     not express a bare `nn.Parameter` (gemma-4's `layer_scalar`) — the
///     reason gemma-4 could not load;
///   - the `raw_cache` + `share_count` machinery, which existed only so a TIED
///     `lm_head` could re-read the embedding's disk tensor. Tying is resolved
///     in the generated loader now, and both fields view ONE buffer, so there
///     is nothing to re-read and nothing to duplicate;
///   - the tie-redirect special case and its "the manifest `disk` is
///     AUTHORITATIVE" comment.
///
/// What remains is staging: orientation, device-width padding, K-splitting and
/// the bf16→f16 narrow — h2d work, which is spyre's to do.
/// The tensor ids of the spilled weight tail — the companion of [`spilled_weight_spans`], which
/// carries the same decision as byte ranges. Both key on the bake's verdict, `layout.weight_tail`:
/// a bound weight is in the tail exactly when it is placed in the slot that verdict names.
/// Card-only, for the same reason [`spilled_weight_spans`] is.
#[cfg(feature = "spyre-hw")]
fn spilled_weight_tail_tids(
    layout: &scratchy_target_spyre::bundle_code::BundleLayout<'static>,
    weight_ids: impl IntoIterator<Item = usize>,
) -> Vec<u32> {
    use scratchy_target_spyre::bundle_code::WeightTail;
    let slot = match layout.weight_tail {
        WeightTail::InPlace => return Vec::new(),
        WeightTail::Spilled { segment, .. } => segment,
    };
    weight_ids
        .into_iter()
        .filter(|id| {
            layout
                .place_of_tid(*id as u32)
                .is_some_and(|p| p.segment == slot)
        })
        .map(|id| id as u32)
        .collect()
}

/// ⭐ THE RUNTIME HALF OF THE SCALARMUL WEIGHT FOLD — scale the fold targets' staged bytes.
///
/// `scalar_mul_weight_folds` recognized, at BUILD time, every multiplier that commutes into a
/// matmul's weight (`(x·W)·s == x·(W·s)`); the wiring carries the `(tensor id, multiplier)` list
/// and this is the whole of the fold at runtime: one elementwise multiply, at load, over the staged
/// bytes this model is about to bind — the card's post-narrowing f16, the emulator's source dtype.
/// The folded `ScalarMul` never becomes a program, so nothing in the run touches the scale again.
///
/// ⛔ ONE ROUNDING, IN f32: each element is widened, scaled, and narrowed once — the same discipline
/// the bf16→f16 narrowing pass follows, so the staged bytes carry `fp16(x)·s` and not a compound of
/// two roundings. The fold is NOT byte-identical to the un-folded tape (which rounded `x·W` before
/// scaling); that is the algebra trading rounding ORDER, and it is why the fold's acceptance gate is
/// token-level agreement, not byte equality.
///
/// ⛔ REFUSES WHAT THE RECOGNITION DID NOT PREVENT: a fold naming a tensor the binding did not
/// stage, or a payload a multiply cannot scale in place (fp8 — that is a requantize; integers).
/// Either is a wiring↔recognition desync, not an input to interpret.
#[cfg(any(test, not(feature = "spyre-hw")))]
fn apply_weight_scale_folds(
    weights: &mut [StagedWeight],
    folds: &[(u32, f32)],
) -> ExecutorResult<()> {
    let ids: Vec<usize> = weights.iter().map(|w| w.0).collect();
    for (at, scale) in fold_positions(&ids, folds)? {
        let (id, bytes, dt, _) = &mut weights[at];
        scale_in_place(*id, bytes, *dt, scale)?;
    }
    Ok(())
}

/// Each fold's target as a position in `ids` (the staged weights' tensor ids).
///
/// ⛔ REFUSES a fold naming a tensor the binding did not stage — a wiring↔binding desync.
#[cfg(any(test, not(feature = "spyre-hw")))]
fn fold_positions(ids: &[usize], folds: &[(u32, f32)]) -> ExecutorResult<Vec<(usize, f32)>> {
    folds
        .iter()
        .map(|&(tid, scale)| {
            ids.iter()
                .position(|&id| id == tid as usize)
                .map(|at| (at, scale))
                .ok_or_else(|| {
                    werr(format!(
                        "ScalarMul weight fold names tensor t{tid}, which the generated binding \
                         did not stage — the wiring and the weight binding disagree about the \
                         sources"
                    ))
                })
        })
        .collect()
}

/// One fold target's staged bytes, scaled by `scale` in place (see
/// [`apply_weight_scale_folds`]).
#[cfg(any(test, not(feature = "spyre-hw")))]
fn scale_in_place(id: usize, bytes: &mut HostBytes, dt: SDType, scale: f32) -> ExecutorResult<()> {
    use rayon::prelude::*;
    {
        // A byte-rewriting fold MATERIALIZES its operand — the mmap a `View` reads is a
        // read-only mapping, so the product must be the weight's own buffer. On the card
        // the narrowing pass has already materialized every float target; this copy is
        // the emulator's alone.
        let bytes = bytes.make_owned();
        // SAFETY-free elementwise scale: every branch below reinterprets the buffer's own bytes as
        // the dtype it already declares, so the length check is the whole of the guard.
        match dt {
            SDType::F16 => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(werr(format!(
                        "fold target t{id} holds {} bytes — not a whole number of f16 elements",
                        bytes.len()
                    )));
                }
                let n = bytes.len() / 2;
                let elems = unsafe {
                    std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut half::f16, n)
                };
                elems
                    .par_iter_mut()
                    .for_each(|e| *e = half::f16::from_f32(e.to_f32() * scale));
            }
            SDType::BF16 => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(werr(format!(
                        "fold target t{id} holds {} bytes — not a whole number of bf16 elements",
                        bytes.len()
                    )));
                }
                let n = bytes.len() / 2;
                let elems = unsafe {
                    std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut half::bf16, n)
                };
                elems
                    .par_iter_mut()
                    .for_each(|e| *e = half::bf16::from_f32(e.to_f32() * scale));
            }
            SDType::F32 => {
                if !bytes.len().is_multiple_of(4) {
                    return Err(werr(format!(
                        "fold target t{id} holds {} bytes — not a whole number of f32 elements",
                        bytes.len()
                    )));
                }
                let n = bytes.len() / 4;
                let elems =
                    unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut f32, n) };
                elems.par_iter_mut().for_each(|e| *e *= scale);
            }
            other => {
                return Err(werr(format!(
                    "ScalarMul weight fold names t{id}, staged as {other:?} — a fold target must \
                     be a float payload the multiply can scale in place. The recognition refuses \
                     fp8 weights at build time, so reaching here means the wiring's fold list and \
                     the lowering's recognition have desynced"
                )));
            }
        }
    }
    Ok(())
}

/// The sharded forward the build's world serves — the type the bake emitted `SUPERDSC_TP` as.
#[cfg(feature = "spyre-hw")]
type WorldForward = scratchy_target_spyre::wiring::TpForward<World>;

/// ⭐ EVERY RANK'S BOOT OF EVERY BOUND WEIGHT, AS ONE READ OF THE CHECKPOINT — the boot traversal
/// the bake composed for the build's world ([`BootTraversal`]: every rank's walk of every staged
/// weight, in the order the owner session's cards stage them, and the read plan over them), each
/// weight bound at the door to its checkpoint tensor (its bytes and the element its header
/// states, [`BootTraversal::bind`]), and one reader playing the plan: every card's boot stream
/// walks its weights from the read windows straight into its ring.
///
/// [`BootTraversal`]: scratchy_target_spyre::boot_plan::BootTraversal
/// [`BootTraversal::bind`]: scratchy_target_spyre::boot_plan::BootTraversal::bind
#[cfg(feature = "spyre-hw")]
fn weight_walks(
    // The traversal's weights' bound sources, in its order ([`SpyreWeights::superdsc_boot`]).
    //
    // [`SpyreWeights::superdsc_boot`]: scratchy_target_spyre::SpyreWeights::superdsc_boot
    bound: Vec<scratchy_target_spyre::BoundWeight>,
    boot: &'static scratchy_target_spyre::boot_plan::BootTraversal<World>,
    alloc: &mut SpyreAllocator,
) -> ExecutorResult<
    scratchy_target_spyre::bundle_code::collective::PerRank<
        World,
        scratchy_target_spyre_card::sdsc_runner::CardWeights,
    >,
> {
    use scratchy_target_spyre::boot_walk::{FloatSource, SourceElement};
    use scratchy_target_spyre_card::superdsc_exec::BootSource;
    let bound_boot = boot
        .bind(bound, |w, bw| {
            let src = match bw.tensor.dtype() {
                SDType::Fp8E4m3 => SourceElement::Fp8,
                SDType::F16 => SourceElement::Float(FloatSource::F16),
                SDType::BF16 => SourceElement::Float(FloatSource::Bf16),
                SDType::F32 => SourceElement::Float(FloatSource::F32),
                other => {
                    return Err(format!(
                        "source {} is a {other:?} checkpoint tensor, which no boot step reads",
                        w.id()
                    ));
                }
            };
            Ok((
                share_from_store(gpu_tensor_bytes(&bw.tensor), Some(&mut *alloc)),
                src,
            ))
        })
        .map_err(|e| werr(format!("the boot's weights: {e}")))?;
    let plan = boot.plan();
    let source_elems: usize = boot.weights().iter().map(|w| w.elems()).sum();
    tracing::info!(
        "[weights] boot read plan: {} window(s) over {} weight(s), {} of {} source element(s) read",
        plan.windows().len(),
        boot.weights().len(),
        plan.read_elems(),
        source_elems
    );
    let feeds = bound_boot
        .start()
        .map_err(|e| werr(format!("the boot reader: {e}")))?;
    feeds.try_map_into(|_, feeds| {
        Ok(boot
            .weights()
            .iter()
            .zip(feeds)
            .map(|(w, feed)| (w.id() as usize, BootSource::Walk(feed)))
            .collect())
    })
}

/// The sharded forward `f`, in the shape the card loader reads a model's bundle in: its decode
/// bundle, its prefill bundle when the bake made one (else the decode bundle's own fingerprint,
/// the loader's "no batched prefill"), and its world's ladders — the same rungs the one-rank world
/// bakes, baked for this world. Leaked: the process serves one model for its life.
#[cfg(feature = "spyre-hw")]
fn sharded_bundle(
    one_rank: &'static SengraphBundle,
    f: &'static WorldForward,
) -> ExecutorResult<&'static SengraphBundle> {
    use scratchy_target_spyre::manifest::{SengraphBundleData, SengraphBundleGroup};
    let g0 = one_rank
        .groups
        .first()
        .ok_or_else(|| werr("the one-rank bundle has no layer group"))?;
    let named = |fp: &str| SengraphBundleData {
        graph_json: Box::leak(format!("{SUPERDSC_SENTINEL}{fp}").into_boxed_str()),
        g2_fingerprint: "",
    };
    let group = SengraphBundleGroup {
        group: 0,
        input_tensor: g0.input_tensor,
        result_tensor: g0.result_tensor,
        prefill: named(f.prefill.as_ref().map_or(f.decode.fp, |p| p.fp)),
        decode: named(f.decode.fp),
        // The world's own ladders: every prompt length and live request count the one-rank world
        // serves, on this world's bundles.
        decode_rungs: f.decode_rungs,
        prompt: f.prompt,
    };
    Ok(Box::leak(Box::new(SengraphBundle {
        groups: Box::leak(Box::new([group])),
    })))
}

/// A whole tensor's bytes out of the allocator's store. ⭐ SHARE, NEVER TAKE — the take
/// removed the store's entry and freed an OWNED buffer at this binding, sound only while
/// staging was the buffer's last reader, an ordering the serial rank walk once guaranteed.
/// Under [`each_rank_parallel`] every rank's walk reads the whole tensors at once, so
/// NOTHING may free one mid-fan-out: the share leaves the entry in the store, where it
/// outlives every walk (the allocator drops with `gw`, after the join). A VIEW clones its
/// keepalive handle — free; an OWNED buffer has no handle, so this binding copies
/// (measured: one 16 MiB synthesized buffer per model, ~6 ms).
fn share_from_store(src: &[u8], alloc: Option<&mut SpyreAllocator>) -> HostBytes {
    match alloc {
        Some(alloc) => alloc
            .share(src.as_ptr(), src.len())
            .unwrap_or_else(|| HostBytes::Owned(src.to_vec())),
        None => HostBytes::Owned(src.to_vec()),
    }
}

/// The emulator's weights: each bound tensor whole, shared out of the allocator's store, in
/// its shape, with the ScalarMul folds applied. The card stages through `weight_walks`.
#[cfg(not(feature = "spyre-hw"))]
pub(crate) fn stage_bound_weights(
    bound: &[scratchy_target_spyre::BoundWeight],
    // ⛔ FOR PLACEMENT EXISTENCE ONLY — never for names: the GENERATED wiring carries the
    // per-id extents the manifest did.
    wiring: &scratchy_target_spyre::wiring::Wiring,
    // The allocator that owns the bound tensors' buffers: staging SHARES each buffer — a
    // VIEW clones its keepalive handle (free), an OWNED buffer copies. The share, never a
    // take, is the LAW: the share leaves the entry in the store, where it outlives every walk.
    mut alloc: Option<&mut SpyreAllocator>,
) -> ExecutorResult<Vec<StagedWeight>> {
    let _t_load = std::time::Instant::now();
    let mut weights: Vec<StagedWeight> = Vec::new();
    let _take_s = 0f64;
    for bw in bound.iter() {
        let is_gemm = bw.is_gemm;
        let s_id = bw.id as usize;
        // ⭐⭐⭐ `[rows, cols]` COMES FROM THE BAKE, NOT FROM THE TENSOR'S OWN DIMS.
        //
        // Everything below — the orientation guard, the device-width pad, the K-split gate, the
        // emitted shape — is written against the BUNDLE's convention: the LOGICAL `[rows = k,
        // cols = n]`. That pair used to come from `manifest.tensors[s.id]`, and
        // `wiring.tensor_shapes` is the same table, generated instead of parsed.
        //
        // ⛔ IT IS NOT `bw.staged_shape()`. That reads the tensor's ON-DISK dims, which for a GEMM
        // weight are `[n, k]` — the same two numbers in the other order, under the same names. The
        // padding call then became `for_output(1, k, n)`, which is not an error but a PLAUSIBLE
        // answer: granite's k (2048 = 32 sticks) already fills the machine so the bump is a no-op,
        // while its n (49155 → 769 PRIME sticks) needs the full-occupancy pad to 51200. The host
        // staged 49155 unpadded columns into a placement sized for 51200:
        //   `stage: kernel weight 't726' host size 201338880 B != ... (209715200 B)`
        // Every other weight in the model was unaffected, because their n is already splittable
        // and padding either axis is the same no-op. Asking the bake removes the question.
        let (rows, cols) = match wiring.tensor_shapes.get(s_id) {
            Some(&(r, c)) => (r as usize, c as usize),
            None => {
                return Err(werr(format!(
                    "sendnn stage: weight source {s_id} has no baked shape in the wiring                      ({} entries) — the generated loader and the generated wiring disagree about                      which sources exist; refusing rather than guessing from the tensor's dims.",
                    wiring.tensor_shapes.len(),
                )));
            }
        };
        // The tensor's own bytes and dtype — the generated binding already
        // resolved WHICH tensor, so this is a share out of the field's buffer
        // and nothing else.
        let bytes = share_from_store(gpu_tensor_bytes(&bw.tensor), alloc.as_deref_mut());
        let dt = bw.tensor.dtype();
        // The KTIR emulator keeps every buffer VERBATIM — a gemm weight as its on-disk
        // `[n, k]`, read with a transpose-B `indexing_maps` (Arg shape `[cols=n, rows=k]`).
        // ⭐ EMU-BLINDNESS (W29, on-card 2026-10-13): that read is layout-preserving, so the
        // emulator CANNOT see a staging-layout defect; a weight's DEVICE layout is the card's
        // contract (`weight_walks`' N-pad and K-pad), pinned there.
        let shape = if is_gemm {
            vec![cols, rows]
        } else {
            vec![rows, cols]
        };
        weights.push((s_id, bytes, dt, shape));
    }
    // ── THE SCALARMUL WEIGHT FOLD'S RUNTIME HALF. Runs AFTER the narrowing on the card (so the
    //    multiply lands on the final f16 bytes — one rounding) and on the source dtype on the
    //    emulator; the folded ScalarMul has no program on either tier, so the scale enters the run
    //    HERE and nowhere else. ──
    apply_weight_scale_folds(&mut weights, wiring.weight_scale_folds)?;
    tracing::debug!(
        "[timing] load_weights ({} tensors) took {:.2}s (of which take/disk {:.2}s; transpose = remainder)",
        weights.len(),
        _t_load.elapsed().as_secs_f64(),
        _take_s,
    );
    Ok(weights)
}

impl<R: SessionRole> SpyreWorker<R> {
    /// Resolve the bundle + load all static weights + derive dims + wiring.
    pub(crate) fn load_inner(&self) -> ExecutorResult<Loaded<R>> {
        // ⭐ THIS WORKER'S CARDS — one per rank of the world this build serves (`World`, one card
        // without a `tp/N`), from `local_rank` up — the WHOLE bring-up (each card's open AND its
        // runtime's build) runs on a background thread spawned NOW, so it overlaps the host-side
        // weight load below; the runtimes arrive BUILT at the join, where the first session
        // needs them. Every session of this worker spans all of them.
        // ⭐ THE WORLD'S CARDS, CLAIMED AND OPENED ONCE: the `World::RANKS`-card subset of
        // senlib's enumeration with the fewest switch crossings — every card claimable at rest,
        // and every card the claim's open refuses is refused AT THE CLAIM, by name
        // (`WorldCards::claim`, the law stated in senlib-rs's `card_claim`). The claim hands
        // back the cards it opened, owned — nothing in the environment chooses the set.
        // ⭐ THE ROLE'S OWN BRING-UP DOORS (S3): the thread's body is the role's — the PF claims
        // and builds its whole world inside it, the VF opens its one card — and the loader below
        // is GENERIC over the role: it joins the thread's product, reads the census's capacity
        // fact off it, and finishes the plan-dependent half (the VF's regions, sized from the
        // ladder's device plans) after the census funds the anchor. The doors' laws live with
        // the impls ([`SessionRole`]); nothing here branches on which role this is.
        #[cfg(feature = "spyre-hw")]
        let bring_up = R::spawn_bring_up();

        let model_dir = resolve_model_path(
            &self.model_path,
            self.config.gguf_file.as_deref(),
            &self.config.hub,
        )?;
        let hf_config = HfModelConfig::from_dir(&model_dir)
            .map_err(|e| werr(format!("config.json in {}: {e}", model_dir.display())))?;

        // Load on-disk weights into a host GpuWeights, then resolve the compiled
        // arch through scratchy's registry (fingerprint) — exactly like the
        // GPU target's worker. NO stem-glob, NO ~/.cache read: the matched
        // ScratchyWeights carries the macro-embedded KTIR bundle.
        let _t_gw = std::time::Instant::now();
        let mut gw = GpuWeights::from_dir(&model_dir, SpyreAllocator::new())
            .map_err(|e| werr(format!("GpuWeights::from_dir: {e}")))?;
        // Startup is dominated by how many times the checkpoint's bytes are moved, so each
        // move is timed separately: this one is disk/page-cache -> host.
        tracing::debug!(
            "[timing] GpuWeights::from_dir took {:.2}s",
            _t_gw.elapsed().as_secs_f64()
        );

        let arch = hf_config.architectures.first().cloned().unwrap_or_default();
        let hf_fp = scratchy_forward_compiler::HfFingerprint {
            rope_scaling_type: hf_config
                .extra
                .get("rope_scaling")
                .and_then(|rs| rs.get("rope_type").or_else(|| rs.get("type")))
                .and_then(|v| v.as_str()),
            rope_scaling_hash: hf_config
                .extra
                .get("rope_scaling")
                .map(scratchy_forward_compiler::hash_json_value),
            rope_theta: hf_config.rope_theta,
        };
        let max_model_len = hf_config.max_position_embeddings.unwrap_or(4096);

        // Fetch the embedded KTIR bundle (spyre's forward representation) for THIS
        // checkpoint — READ-ONLY (fingerprint sniff), leaving every tensor in `gw`
        // for the destructive byte extraction below. spyre's typed `Weights::load`
        // is real (it builds the same fielded struct every target does), but the KTIR
        // runner streams raw weights, so the worker takes spyre's forward path
        // here instead. The fingerprint (`gw` shapes + `hf_fp`) discriminates
        // variants: an arch registers many distinct base models (llama-2-13b …
        // llama-3.2-3b), each with its own bundle + layer count, so the bundle
        // MUST be matched to the loaded checkpoint, not picked by arch name alone.
        // ⭐ ONE MATCHED VARIANT ANSWERS EVERYTHING.
        //
        // This used to be TWO independent registry walks — `resolve_*_bundle`
        // for the bundle, then a hand-rolled disk load for the weights — with
        // a comment claiming it ran "AFTER try_load" while nothing called
        // `try_load` at all. An arch registers many base models, so two walks
        // means two variant matches with nothing checking they agree: the
        // bundle could come from one and the weights from another.
        //
        // `try_load` runs the GENERATED `Weights::load` — the same loader
        // every target uses — and the bundle, the weight binding and the embed
        // table are all read off THAT model.
        let _t_try = std::time::Instant::now();
        // `SCRATCHY_LOAD_TIME`: arm before the load records, print after it —
        // the whole instrument lives inside the pass this times.
        scratchy_layers::load_time::arm();
        let model =
            scratchy_target_spyre::try_load(&mut gw, (), arch.as_str(), 1, 0, max_model_len, hf_fp)
                .map_err(|e| werr(format!("try_load {arch:?}: {e}")))?;
        let model = match model {
            scratchy_forward_compiler::ArchLoad::Loaded(m) => m,
            // The arch is compiled; the checkpoint just doesn't match any of its
            // variants, so widening the model feature won't help — the
            // quantization layout or shapes are the mismatch.
            scratchy_forward_compiler::ArchLoad::NoVariantMatched => {
                return Err(werr(format!(
                    "the {arch:?} arch is compiled for spyre, but no compiled model variant \
                     matches this checkpoint — its shapes or quantization layout differ from \
                     every (model stem, quant preset) pair in this build"
                )));
            }
            scratchy_forward_compiler::ArchLoad::ArchNotCompiled => {
                return Err(werr(format!(
                    "no compiled spyre model matched the {arch:?} checkpoint — \
                     build the CLI with this model's feature \
                     (e.g. --features spyre,model/llama-3.2-1b)"
                )));
            }
        };
        // `try_load` runs the GENERATED loader over every tensor, so it is a whole pass
        // across the checkpoint in its own right — timed apart from the raw byte extraction
        // that follows it.
        let try_load_elapsed = _t_try.elapsed();
        tracing::debug!(
            "[timing] try_load ({arch}) took {:.2}s",
            try_load_elapsed.as_secs_f64()
        );
        // `SCRATCHY_LOAD_TIME`: the same pass decomposed — cast, the allocator's
        // zero-fill and copy, take_cpu's to_vec, transpose — plus the residual those
        // leave (fingerprint match, store ops, struct building). The boot layer
        // between "Using cached model" and the line above is this pass almost whole.
        if scratchy_layers::load_time::enabled() {
            eprintln!("{}", scratchy_layers::load_time::summary(try_load_elapsed));
        }
        #[cfg(not(feature = "spyre-hw"))]
        let bundle: &'static KtirBundle = model
            .ktir_bundle()
            .and_then(|b| b.downcast_ref::<KtirBundle>())
            .ok_or_else(|| werr("the matched model carries no KTIR bundle"))?;
        #[cfg(feature = "spyre-hw")]
        let bundle: &'static SengraphBundle = model
            .sengraph_bundle()
            .and_then(|b| b.downcast_ref::<SengraphBundle>())
            .ok_or_else(|| werr("the matched model carries no sendnn bundle"))?;

        // The embed table for the host-side token gather. Taken FROM THE MODEL:
        // the generated loader already removed it from `gw`, and the key this
        // used to hardcode (`"model.embed_tokens.weight"`) is itself the
        // gemma-4 bug — its decoder root is `model.language_model`.
        let embed_t = model
            .superdsc_embed()
            .ok_or_else(|| werr("the matched model exposes no embedding table"))?
            .map_err(|e| werr(format!("embed table: {e}")))?;
        // ⭐ BY PROVENANCE, NEVER WIDENED. The gather reads ONE row per prompted token
        // ([`EmbedTable`]'s row doors), so the table is the loader's own bytes at their
        // on-disk dtype — a VIEW of the shard's mapping when the load aliased one (the
        // common case: no page faults, no resident byte, until a prompted token's row is
        // read), the one owned copy a materialized buffer needs otherwise. A
        // whole-vocabulary f32 image — 768 MiB resident for the process life at
        // granite-8b, for rows only prompts touch — is a form the table's type cannot
        // express.
        let embed_table = scratchy_target_spyre::forward_tape::EmbedTable::new(
            share_from_store(gpu_tensor_bytes(&embed_t), Some(gw.allocator_mut())),
            embed_t.dtype(),
            embed_t.dim(1),
        );

        // Parse the decode + prefill manifests (sources/wiring/dims). For KTIR the
        // bundle carries decode + optional prefill directly; for sendnn the
        // LAYER-GROUP bundle carries N groups sharing the full manifest (baked
        // per-group), so parse group 0's decode/prefill manifest (== the full one).
        // KTIR bakes one decode program PER CAP BUCKET (all share weight ids — same graph,
        // different prefix cap), so parse every one. sendnn bakes a single group-0 program.
        // ⭐ NO PARSING. The wiring is a GENERATED static on the loaded model —
        // the launch facts as typed values, from the bake's one walk of the bindings.
        // ⛔ NOT `sendnn`-GATED. The wiring is GENERATED data, emitted for every spyre build, and
        // `stage_bound_weights` reads its `tensor_shapes` on both paths — that is where the staged
        // `[rows, cols]` comes from now that the manifest no longer supplies it. Gating it left the
        // KTIR-only build referencing a binding that did not exist.
        let one_rank: &'static scratchy_target_spyre::wiring::Wirings = model
            .superdsc_wiring()
            .and_then(|w| w.downcast_ref::<scratchy_target_spyre::wiring::Wirings>())
            .ok_or_else(|| werr("the matched model exposes no launch wiring"))?;
        // ⭐ THE WORLD'S FORWARD. A build that bakes a sharded world (`tp/<W>`) serves it: every rank
        // runs the forward the bake sharded for that world — its own bundles, its own wiring, the
        // slice law each source loads by; never the one-rank forward, whose shapes are the whole
        // model's. The forward's type IS the world (`TpForward<World>`), so the bake's static and
        // this read agree by type. A model whose bake skipped the world (its `[spyre-tp]` warning
        // names why) ships none, and this binary cannot serve it.
        #[cfg(feature = "spyre-hw")]
        let sharded: Option<&'static WorldForward> =
            if <World as scratchy_target_spyre::bundle_code::collective::World>::SHARDED {
                let baked = model
                    .superdsc_tp()
                    .and_then(|t| t.downcast_ref::<&'static [WorldForward]>())
                    .copied()
                    .ok_or_else(|| werr("the matched model exposes no sharded worlds"))?;
                Some(baked.first().ok_or_else(|| {
                    werr(format!(
                        "this model baked no {}-rank forward — its `[spyre-tp]` build warning \
                     names why",
                        <World as scratchy_target_spyre::bundle_code::collective::World>::RANKS
                    ))
                })?)
            } else {
                None
            };
        #[cfg(feature = "spyre-hw")]
        let wirings: &'static scratchy_target_spyre::wiring::Wirings =
            sharded.map_or(one_rank, |f| &f.wirings);
        // The emulator serves one card: its wiring is the one-rank forward's.
        #[cfg(not(feature = "spyre-hw"))]
        let wirings: &'static scratchy_target_spyre::wiring::Wirings = one_rank;
        #[cfg(feature = "spyre-hw")]
        let bundle: &'static SengraphBundle = match sharded {
            Some(f) => sharded_bundle(bundle, f)?,
            None => bundle,
        };
        let (dparsed_owned, pparsed) = {
            let d = wiring_to_parsed(&wirings.decode)?;
            // A model with no batched-prefill program simply has none; the
            // chunked path below already handles `None`.
            let p = match wirings.prefill.as_ref() {
                Some(p) => Some(wiring_to_parsed(p)?),
                None => None,
            };
            (d, p)
        };
        // Model-level dims are identical across cap buckets, so the first is the reference.
        let dparsed = &dparsed_owned;

        // NOT overlapped, and the measurement is why. Starting the decode bundle load before
        // `load_weights` gained nothing on startup (still 20s) and cost decode 11.6 -> 11.3 tok/s.
        // Building a session ALLOCATES, so beginning it ahead of the prefill session's seg1
        // reservation reorders the allocation the reservation exists to control -- the same effect
        // that is worth 1.8 tok/s between orderings here, showing up smaller.
        // Load weights ONCE (all programs/groups share ids) as typed bytes.
        //
        // ⭐ FROM THE GENERATED BINDING, NOT FROM DISK NAMES. Each entry names
        // a `Weights` FIELD (`w.self_attn_q_proj[3]`), so nothing here rebuilds
        // an on-disk key. That deletes the `"{disk}.weight"` rule, the
        // `raw_cache`/share-count machinery it needed, and the tie-redirect
        // special case — the generated loader already resolved all three.
        #[cfg(not(feature = "spyre-hw"))]
        let bound = model
            .superdsc_weights()
            .ok_or_else(|| werr("the matched model exposes no weight binding"))?
            .map_err(|e| werr(format!("weight binding: {e}")))?;
        #[cfg(not(feature = "spyre-hw"))]
        tracing::info!(
            "[weights] superdsc_weights returned {} bound weight(s); wiring has {} tensor shape(s)",
            bound.len(),
            wirings.decode.tensor_shapes.len()
        );
        // ⭐ ONE WEIGHT SET PER CARD: a world of one stages every weight whole; rank `r` of a sharded
        // world stages its share of each, by the slice law the analysis derived for that source.
        // Each rank's weights are WALKS ([`weight_walks`]): one read of the checkpoint, every
        // card's boot stream walking its weights from the read windows into its ring, as the
        // bake's boot traversal states them.
        //
        // The decode session owns the weights, so its bundle is the dxp-compiled bundle for the
        // decode slot's fingerprint, carried IN THIS BINARY (`#[forward]` compiled it at build
        // time and `inventory::submit!`ed the value).
        #[cfg(feature = "spyre-hw")]
        let g0 = bundle
            .groups
            .first()
            .expect("superdsc bundle has one group");
        #[cfg(feature = "spyre-hw")]
        let decode_fp = g0
            .decode
            .graph_json
            .strip_prefix(SUPERDSC_SENTINEL)
            .ok_or_else(|| werr("superdsc bundle decode-slot missing SUPERDSC_BUNDLE: sentinel"))?;
        #[cfg(feature = "spyre-hw")]
        let decode_code = scratchy_target_spyre::bundle_code::bundle::<World>(decode_fp)
            .ok_or_else(|| {
                werr(format!(
                    "no SuperDSC bundle compiled into this binary for fp={decode_fp} — the emit \
                     either had no dxp_standalone to run (a cardless build) or ran for a different \
                     model. Registered: {:?}",
                    scratchy_target_spyre::bundle_code::registered_fps::<World>(),
                ))
            })?;
        // The boot traversal of this binary's world and its weights' bound sources, one list from
        // the bake.
        #[cfg(feature = "spyre-hw")]
        let scratchy_target_spyre::BootBinding {
            traversal: boot,
            sources,
        } = model.superdsc_boot();
        #[cfg(feature = "spyre-hw")]
        let bound = sources.map_err(|e| werr(format!("weight binding: {e}")))?;
        #[cfg(feature = "spyre-hw")]
        let weights = weight_walks(bound, boot, gw.allocator_mut())?;
        #[cfg(feature = "spyre-hw")]
        tracing::info!(
            "[weights] walking {} weight(s) on each of {} card(s)",
            weights.first().len(),
            <World as scratchy_target_spyre::bundle_code::collective::World>::RANKS
        );
        #[cfg(not(feature = "spyre-hw"))]
        let weights = stage_bound_weights(&bound, &wirings.decode, Some(gw.allocator_mut()))?;
        // ⭐ THE LOAD CONSTS RIDE IN WITH THE WEIGHTS. The minted draw's twenty staged tables
        // (and the chained head's decompose tables) are sources the bake states once at load —
        // `Wiring::load_consts` — staged here at their TRUE dtypes exactly as the numeric gate
        // stages them (`LoadConst::build`, the memref-faithful form). Without them the draw reads
        // zero ramps and zero widen tables and answers token 0, every step. Both bundles mint the
        // draw at the same tids with the same tables; a tid two bundles state DIFFERENTLY cannot
        // live in one resident session, so it refuses rather than keep either.
        #[cfg(not(feature = "spyre-hw"))]
        let weights = {
            let mut weights = weights;
            let mut staged: std::collections::HashMap<u32, Vec<u8>> =
                std::collections::HashMap::new();
            let consts = wirings
                .decode
                .load_consts
                .iter()
                .chain(wirings.prefill.iter().flat_map(|p| p.load_consts.iter()));
            for c in consts {
                let (tid, kind) = (c.tid(), c.kind());
                // The emulator serves one card: no rank's block, the whole table. It stages the
                // dense form, which the bake does not carry, so it derives it here.
                let (bytes, dt, shape) =
                    kind.build::<scratchy_target_spyre::bundle_code::collective::TpWorld<1>>(None);
                match staged.get(&tid) {
                    Some(prev) if *prev != bytes => {
                        return Err(werr(format!(
                            "load const t{tid} is stated differently by the decode and prefill \
                             bundles — one resident session holds one value per tensor id"
                        )));
                    }
                    Some(_) => {}
                    None => {
                        staged.insert(tid, bytes.clone());
                        weights.push((tid as usize, HostBytes::Owned(bytes), dt, shape.to_vec()));
                    }
                }
            }
            tracing::info!(
                "[weights] staged {} load const(s) for the session",
                staged.len()
            );
            // ⭐ THE KV POOLS ARE NEVER STAGED. Every layer's K and V pool is a resident tensor the
            // device writes (the paged KV write's scatter) and reads (the page walk's gathers) from
            // step to step, and a step reads only rows its own request wrote — the mask stack keeps
            // every other row out — so the session's own zeroed allocation is the pool's starting
            // state. Staging zeros instead would touch every page of a pool sized to the model's
            // whole context. The decode and prefill programs share one session and therefore must
            // name the SAME pools.
            if let Some(p) = &pparsed {
                for (d, q) in dparsed.layers.iter().zip(&p.layers) {
                    if (d.prefix_k_src, d.prefix_v_src) != (q.prefix_k_src, q.prefix_v_src) {
                        return Err(werr(format!(
                            "the decode and prefill programs name different KV pools (t{}/t{} vs \
                             t{}/t{}) — one session holds one pool per layer",
                            d.prefix_k_src, d.prefix_v_src, q.prefix_k_src, q.prefix_v_src
                        )));
                    }
                }
            }
            tracing::info!(
                "[weights] {} KV pool(s) of {} slots resident in the session",
                2 * dparsed.layers.len(),
                dparsed.capacity
            );
            weights
        };
        // ⭐ THE CHECKPOINT'S HOST TEARDOWN LEAVES THE BOOT PATH HERE. `gw`'s last read is the
        // staging above; its drop unmaps the store's safetensors mappings and frees the
        // allocator's buffers — a `munmap` pass measured as the WHOLE silent window between this
        // load's last log and the engine's "Model:" line (SIGSTOP mid-gap on the frozen load
        // thread, caught in `Arc<Mmap>::drop_slow` → `__munmap`; 2b fp8, nickm3, 2026-11-11:
        // 105–160 ms). Nothing downstream observes the drop: every byte the sessions read is a
        // view whose keepalive `Arc<Mmap>` outlives `gw` by the zero-copy load's law, so the
        // teardown may run concurrently with the session and ladder work below. Detached — if
        // the process exits first, the mapping dies with the address space; no order to keep.
        // A spawn failure drops the closure (and `gw`) right here on this thread: the
        // pre-change behavior, never a leak.
        std::thread::Builder::new()
            .name("checkpoint-drop".into())
            .spawn(move || drop(gw))
            .ok();
        // NOTE: the RoPE rotate-half permutation P (ROPE_P_TID) is NOT a checkpoint weight. It
        // is a synthetic constant in each session's own seg0 ACTIVATION segment, bound once
        // before prepare (`wiring::session_constants`) — in seg1 a borrowing session would read
        // the owner's aliased weights, leaving its synthetic P at ZERO.

        // KTIR: ONE resident session over [prefill rungs, decode rungs]. sendnn: N layer-group
        // [prefill, decode] sessions (the host threads the hidden state group→group).
        // Program order: the prefill rungs first, then the decode rungs, each ascending by reach —
        // so decode rung `j`'s program index is `prefill_rungs.len() + j`.
        #[cfg(not(feature = "spyre-hw"))]
        let (session, (decode_first, decode_wider), prefill_rungs) = {
            // ⭐ THE PROGRAMS COME OUT OF THE REGISTRY, BY FINGERPRINT. `#[forward]` submitted them
            // as const data; the bundle names which set is this model's. That is the same resolver
            // the ladder rungs and the re-rolled siblings already use, so a program is found in one
            // place.
            let groups = |fp: &str| -> ExecutorResult<
                &'static [scratchy_target_spyre::bundle_code::LaunchGroup<
                    'static,
                    scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                >],
            > {
                let code = scratchy_target_spyre::bundle_code::bundle::<
                    scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                >(fp)
                .ok_or_else(|| {
                    werr(format!(
                        "no KTIR programs compiled into this binary for fp={fp} — the emit ran for \
                         a different model, or without the lowering. Registered: {:?}",
                        scratchy_target_spyre::bundle_code::registered_fps::<
                            scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                        >(),
                    ))
                })?;
                Ok(&code.groups)
            };
            // ⭐ THE WALK RUNGS — every body a bundle's ladder names (`RerollMeta::rungs`), with the
            // positions its page walk reaches and each class's baked walk (`RungBody::walk`): one
            // graph walked over fewer or more pages, so the rungs share the weights and the pools by
            // tensor id. Ascending by reach. A bundle with no ladder is its own one rung, at the walk
            // its wiring states (`None`).
            // A bundle's rungs, the narrowest and the wider ones in ladder order — at least one: a
            // rolled bundle's ladder is never empty, and an unrolled bundle is its own one rung.
            let rungs = |fp: &'static str| -> ExecutorResult<(EmuRung, Vec<EmuRung>)> {
                let code = scratchy_target_spyre::bundle_code::bundle::<
                    scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                >(fp)
                .ok_or_else(|| werr(format!("no KTIR bundle registered for fp={fp}")))?;
                let emu_rung = |r: &'static scratchy_target_spyre::bundle_code::LadderRung<
                    'static,
                >| {
                    match r.bodies.first() {
                        Some(b) if !b.body.is_none() => Ok(EmuRung {
                            fp: b.body.as_str(),
                            bodies: Some(&r.bodies[..]),
                        }),
                        _ => Err(werr(format!(
                            "bundle {fp}: a ladder rung of {} slots names no body",
                            r.active_cap.get()
                        ))),
                    }
                };
                // Ascending by reach: the ladder's rungs strictly ascend by type (`BakedLadder`).
                match &code.reroll {
                    Some(meta) => {
                        let (first, wider) = meta.ladder().split_first();
                        Ok((
                            emu_rung(first)?,
                            wider.iter().map(emu_rung).collect::<ExecutorResult<_>>()?,
                        ))
                    }
                    None => Ok((EmuRung { fp, bodies: None }, Vec::new())),
                }
            };
            let prefill_rungs: Vec<EmuRung> = match (pparsed.as_ref(), bundle.prefill.as_ref()) {
                (Some(_), Some(pb)) => {
                    let (first, wider) = rungs(pb.fp)?;
                    std::iter::once(first).chain(wider).collect()
                }
                _ => Vec::new(),
            };
            let (decode_first, decode_wider) = rungs(bundle.decode[0].fp)?;
            let mut programs: Vec<(
                &[scratchy_target_spyre::bundle_code::LaunchGroup<
                    'static,
                    scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                >],
                Vec<u64>,
            )> = Vec::new();
            if let Some(pp) = pparsed.as_ref() {
                for r in &prefill_rungs {
                    programs.push((
                        groups(r.fp)?,
                        pp.output_ids.iter().map(|i| *i as u64).collect(),
                    ));
                }
            }
            for r in std::iter::once(&decode_first).chain(&decode_wider) {
                programs.push((
                    groups(r.fp)?,
                    dparsed.output_ids.iter().map(|i| *i as u64).collect(),
                ));
            }
            let refs: Vec<(
                &[scratchy_target_spyre::bundle_code::LaunchGroup<
                    'static,
                    scratchy_target_spyre::bundle_code::collective::TpWorld<1>,
                >],
                &[u64],
            )> = programs.iter().map(|(g, o)| (*g, o.as_slice())).collect();
            let _t_sess = std::time::Instant::now();
            let s = SpyreSession::new_multi(&refs, weights)
                .map_err(|e| werr(format!("build resident session: {e}")))?;
            // The SECOND move of the checkpoint: host bytes -> resident HBM sticks.
            tracing::debug!(
                "[timing] SpyreSession::new_multi took {:.2}s",
                _t_sess.elapsed().as_secs_f64()
            );
            (s, (decode_first, decode_wider), prefill_rungs)
        };
        // The context the sized pool will actually serve (tokens) — the ONE context law's answer
        // (`resolve_served_context`) over the declaration and what the budget funds, decided in
        // the SuperDsc branch below where budget, page stride and launch rows first meet, and
        // ALWAYS decided there on this tier: every path through the pool sizing either resolves
        // or refuses, so the binding is left UNINITIALIZED on the card tier and the compiler
        // holds that invariant (no dead `usize::MAX` initializer to warn about, no `#[allow]`).
        // `usize::MAX` on the paths that never size a paged pool (the emulator tier), so they
        // report no cap and `kv_max_addressable_tokens` falls back to the baked mask reach alone.
        #[cfg(feature = "spyre-hw")]
        let served_context_v: usize;
        #[cfg(not(feature = "spyre-hw"))]
        let served_context_v: usize = usize::MAX;
        // Where the shared host threads run, read from the cards when they join (below).
        #[cfg(feature = "spyre-hw")]
        let world_cpus_v: scratchy_target_spyre_card::runtime::WorldCpus;
        // ⭐ THE ONE META MINT — stated once above every session the loader builds (the
        // prefix ladder's adoption below mints each rung's own beside its build), so no
        // BundleMeta in this file is spelled a second time.
        let mk_meta =
            |p: Parsed, _prog: usize, wiring: &'static scratchy_target_spyre::wiring::Wiring| {
                BundleMeta {
                    #[cfg(not(feature = "spyre-hw"))]
                    prog: _prog,
                    #[cfg(not(feature = "spyre-hw"))]
                    paged: p.paged,
                    capacity: p.capacity,
                    m_cap: p.m_cap,
                    #[cfg(not(feature = "spyre-hw"))]
                    embed_src: p.embed_src,
                    #[cfg(not(feature = "spyre-hw"))]
                    cos_srcs: p.cos_srcs,
                    #[cfg(not(feature = "spyre-hw"))]
                    sin_srcs: p.sin_srcs,
                    result_id: p.result_id,
                    layers: p.layers,
                    #[cfg(not(feature = "spyre-hw"))]
                    output_ids: p.output_ids,
                    #[cfg(not(feature = "spyre-hw"))]
                    scalarmul_scales: p.scalarmul_scales,
                    #[cfg(not(feature = "spyre-hw"))]
                    phase: wiring.phase,
                    #[cfg(not(feature = "spyre-hw"))]
                    sample_seat: wiring.sample_seat,
                    #[cfg(feature = "spyre-hw")]
                    wiring,
                }
            };
        // The serve span hosting every card's completion threads — built with the runtimes
        // (below), adopted by the leaked runtimes, and carried in `Loaded` so it is released
        // exactly when the model is. NO initializer: the hw session block below is the only
        // path to `Loaded`, so definite assignment itself proves the span is always built.
        #[cfg(feature = "spyre-hw")]
        let serve_span_v: Option<scratchy_target_spyre_card::runtime::ServeSpan<World, R>>;
        #[cfg(feature = "spyre-hw")]
        let session = {
            // ⛔ GUARD (mirror of the build-time flit-cap guard): an EMPTY group
            // graph_json means the lowering REFUSED to emit it (the split still
            // overflowed, or a group failed a guard). Surface it clearly rather
            // than letting DeserializeFromString crash on empty input.
            for grp in bundle.groups {
                if grp.prefill.graph_json.is_empty() || grp.decode.graph_json.is_empty() {
                    return Err(werr(format!(
                        "sendnn layer-group {} sengraph is EMPTY — the build-time lowering refused \
                         to emit it (per-job flit-cap or a per-group guard). See the \
                         `[spyre-sendnn] … layer-group split` build log.",
                        grp.group
                    )));
                }
            }
            if is_superdsc_bundle(bundle) {
                // ── SUPERDSC dxp bundle (the typed-Rust SuperDSC OpSpec emitter). The
                //    lowering owns the 32-core work-division and emits a DIRECTORY of
                //    per-supernode dxp blobs + plan (NOT a DeepTools sengraph JSON); the
                //    codegen stamps the decode-slot `graph_json` with `SUPERDSC_BUNDLE:<fp>`.
                //    Recover the baked dxp dir by `fp` and construct the resident session
                //    (DeepRT/libdxp run-path): KV is DEVICE-RESIDENT, single-stream, one
                //    token/step for the MVP (behaves like Default in every match below). ──
                let (fp, code) = (decode_fp, decode_code);
                // ⭐ THE SEGMENT BUDGET's runtime work list, read BEFORE any session is built (the
                // first of them is constructed below, and `weights` moves into the DECODE session
                // later on): which weights the emitter spilled out of the weight segment, as byte
                // spans to copy and as ids to declare resident. Empty for every model whose weights
                // fit one segment, which makes every use of it below a no-op.
                let spill_spans = spilled_weight_spans(&code.layout);
                let spill_tids =
                    spilled_weight_tail_tids(&code.layout, weights.first().iter().map(|w| w.0));
                // Model dims from the SAME decode parse the other sessions read: vocab +
                // kv_dim. The resident KV pool is `num_blocks` blocks of 64 slots covering
                // the prefix capacity (mask cols) — same block_size the paged path uses.
                let vocab = dparsed.vocab;
                let kv_dim = dparsed.kv_dim;
                // ⭐ THE KV POOL IS THE BAKE'S — every layer's K and V pools, each layer its
                // own region of the KV segment, placed at the decode wiring's own page count
                // (the model's context, or as much of it as one device region holds:
                // `paged_step::pool_slots`). Nothing here sizes it: the OWNER session
                // allocates the regions once, and every other session aliases them.
                // The classes share one pool (the mint refuses otherwise), so the FIRST
                // step's pool facts — pages, page_slots, capacity — are every class's.
                let baked_step = wirings.decode.paged.first().ok_or_else(|| {
                    werr("this bundle states no paged step — its attention has no pools")
                })?;
                let step = &baked_step.step;
                let num_blocks = step.pages.get() as usize;
                let pool_need_bytes = code.layout.kv_pool_bytes();
                // ⭐ THE CONTEXT THIS RUN SERVES — the declared `--max-model-len`, which the pool must
                // hold: a declaration past it is REFUSED, never clamped. An unset flag serves the
                // model's own limit, up to the pool.
                let capacity = step.capacity();
                served_context_v = match self.declared_context {
                    Some(d) if d > capacity => {
                        return Err(werr(format!(
                            "--max-model-len {d} is past the {capacity} positions the bake's KV pool \
                             holds ({} page(s) of {} slots) — serve a shorter context",
                            step.pages.get(),
                            step.page_slots
                        )));
                    }
                    Some(d) => d.max(1),
                    None => max_model_len.min(capacity).max(1),
                };
                //
                // ── THE BATCHED-PREFILL ANCHOR BUNDLE, resolved here because the census below
                // reads its layout — the anchor session's residency is a budget input now, and
                // whether it RESERVES or BORROWS is a capacity decision the budget itself makes. ──
                // Did the prefill reroll bake at all? (fp == the decode fp ⇒ C4 fell back.)
                // ── PLACEMENT ANCHOR = the NARROWEST rung, not the widest ────────────────────────
                // This is the one session built BEFORE the decode session, so its footprint is what
                // positions decode's weight region (see the ownership note below). It used to be the
                // WIDEST rung, which made that footprint track the ladder CEILING: every segment that
                // scales with `mq` roughly doubles when `mq_pad` goes 64→128, measured on the baked
                // layouts as 2798.9 MiB at a 47-row ceiling vs 2993.7 MiB at 96 — with seg1 (weights,
                // 2522.1 MiB) and seg2 (KV) identical in both. So raising the ceiling silently shifted
                // decode's weights ~195 MiB and cost a few percent of BOTH TTFT and decode, on a
                // bundle a short prompt never even runs. Anchoring on the narrowest rung pins the
                // pre-decode footprint at the `mq_pad=64` value for every ceiling — the configuration
                // that measured faster — and the widest rung is then just another borrowing rung
                // built after decode, like all the others.
                // NOT "build decode first": the measurement below says decode's weights landing
                // EARLIER is the slow case (34.7 vs 36.5 tok/s), and decode-first is the earliest of
                // all. The fix is to hold the reservation CONSTANT, not to remove it.
                // ⭐ THE ANCHOR — the first-chunk ladder's narrowest rung (`PromptLadders::first`, never
                // empty by type). Its bundle and its width label come from that one row, so they cannot
                // disagree; a row whose sentinel names no compiled bundle is an INVENTORY DESYNC that
                // refuses, never a fallback onto another bundle under this width.
                let anchor = &g0.prompt.first.narrowest;
                let prefill_code = anchor
                    .bundle
                    .as_str()
                    .strip_prefix(SUPERDSC_SENTINEL)
                    .and_then(scratchy_target_spyre::bundle_code::bundle::<World>)
                    .ok_or_else(|| {
                        werr(format!(
                            "the manifest's anchor prefill rung (m={}) names no bundle compiled into \
                             this binary — an inventory desync between the bake and the manifest",
                            anchor.width.get()
                        ))
                    })?;
                // ── THE LADDER'S STATIC FACTS, RESOLVED ONCE, BEFORE THE JOIN ─────────────────
                // Every rung's sentinel → compiled bundle and its job's derived facts are
                // resolved HERE, one walk each, because TWO readers need them: the fan-outs
                // below (the rungs' host-half builds) and the ladder's DEVICE PLANS (the VF's
                // region budget, stated at the join). Resolving once means no second walk can
                // disagree with the first; the manifest row IS the rung's identity — width,
                // wiring cell, bundle.
                // A validated, UNBUILT prefix rung: the static bundle the background build
                // needs, held until the fan-out below. The sentinel refusal stays on THIS
                // thread — it is a manifest/wiring fact, not a build result.
                struct PrefixRungJob {
                    pmq: u32,
                    seqs: u32,
                    rcode: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, World>,
                    /// ⭐ THE RUNG'S OWN ROW — its width and its wiring (a SOLO rung's
                    /// continuation graph's, a PACKED rung's its OWN pair's). The job's consts
                    /// (the general mint's nine tables, each bundle's own seg3 copy — a packed
                    /// rung's uniform `[rows, 1]` tables stage at the product's rows, the decode
                    /// ladder's law) and the adopted rung's meta both read this one row.
                    rung: &'static scratchy_target_spyre::manifest::PrefixChunkRung,
                    wiring: &'static scratchy_target_spyre::wiring::Wiring,
                }
                // A validated, UNBUILT decode rung: everything the background build needs,
                // held until the fan-out below. `rcode`/`rung_consts` are static bundle facts;
                // the rest are this loop's own derived facts, refused where they were
                // derived.
                struct DecodeRungJob {
                    rn: usize,
                    rung_width: ktir_superdsc::sdsc_abstract::RungWidth,
                    rcode: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, World>,
                    rung_consts: &'static [scratchy_target_spyre::wiring::BakedLoadConst],
                    logits: LogitsGeom,
                }
                /// One decode rung's joined adoption — the rung's ladder rank, the logits
                /// geometry its job carried (the "ready" log is its only reader), and the
                /// built rung or the refusal that names it. The geometry rides whole, never
                /// a flat scalar pair.
                struct DecodeRungAdopted<R: crate::spyre_types::SessionRole> {
                    rn: usize,
                    logits: LogitsGeom,
                    rung: Result<DecodeRung<R>, String>,
                }
                let ladder: Vec<(
                    &'static scratchy_target_spyre::manifest::PromptChunkRung,
                    &'static scratchy_target_spyre::bundle_code::BundleCode<'static, World>,
                )> = g0
                    .prompt
                    .first
                    .wider
                    .iter()
                    .map(|rung| {
                        // A rung the bake shipped whose sentinel names no bundle in this binary
                        // is a binary that does not match its bake — named here, never dropped.
                        let rung_m = rung.width.get();
                        let code = rung
                            .bundle
                            .as_str()
                            .strip_prefix(SUPERDSC_SENTINEL)
                            .and_then(scratchy_target_spyre::bundle_code::bundle::<World>)
                            .unwrap_or_else(|| {
                                panic!(
                                    "prompt-chunk ladder rung m={rung_m}: sentinel did not \
                                     resolve — every rung the bake shipped must load"
                                )
                            });
                        (rung, code)
                    })
                    .collect();
                // ⭐ EVERY PREFIX-CAPABLE RUNG'S JOB — the continuation family's narrowest FIRST (by
                // type: it survives every wave below as the list's first element), then its wider
                // rungs, then the packed ones.
                let job_of = |rung: &'static scratchy_target_spyre::manifest::PrefixChunkRung| {
                    let (pmq, seqs) = (rung.width.get(), rung.seqs.get());
                    let rcode = rung
                        .bundle
                        .as_str()
                        .strip_prefix(SUPERDSC_SENTINEL)
                        .and_then(scratchy_target_spyre::bundle_code::bundle::<World>)
                        .unwrap_or_else(|| {
                            panic!(
                                "prefix-capable prefill (w={pmq}, s={seqs}): sentinel did not \
                                 resolve — every rung the bake shipped must load"
                            )
                        });
                    // ⭐ THE RUNG'S OWN WIRING — the row carries it (a lone continuation's, or a
                    // packed pair's), so the session and its bindings come from one static.
                    PrefixRungJob {
                        pmq,
                        seqs,
                        rcode,
                        rung,
                        wiring: &rung.wiring,
                    }
                };
                let prefix_jobs = NonEmpty {
                    first: job_of(&g0.prompt.continuation.narrowest),
                    rest: g0
                        .prompt
                        .continuation
                        .wider
                        .iter()
                        .chain(g0.prompt.packed)
                        .map(job_of)
                        .collect(),
                };
                let mut decode_jobs: Vec<DecodeRungJob> = Vec::new();
                // ⛔ THE MANIFEST'S `SweptCols` IS DELIBERATELY NOT BOUND. It is the CEILING body's sweep —
                // one number per BATCH WIDTH — and the two host decisions that used to read it are
                // per-BODY (see `DecodeRung`). Binding it to `_` rather than to a name is the point: a
                // named ceiling sitting in this loop is what got copied onto the rung three times.
                for (rung_n, _ceiling_swept, sentinel, rung_consts) in g0.decode_rungs {
                    // ⛔ `RungSeqs::get`, so this reads a BATCH WIDTH and says so. The sibling ladder
                    // (`sk_bucket_rungs`) is keyed by the SWEEP EXTENT `active_cap`; selecting over it with
                    // `>= live` would bind a body baked for a 64-column sweep because four requests are
                    // live, and the fold would cover `active_cap * pages` columns while the deepest row
                    // needs `write_slot + 1`. Both keys were bare `u32` until now.
                    let rn = rung_n.get() as usize;
                    // The one-request rung IS the `decode` session already built and aliased above.
                    if rn <= 1 {
                        continue;
                    }
                    // The manifest's `RungSeqs` IS a baked row count — this is the one boundary where
                    // it becomes the launch-width vocabulary everything below runs on.
                    let Some(rung_width) =
                        ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(rung_n.get())
                    else {
                        continue;
                    };
                    let rcode = sentinel
                        .as_str()
                        .strip_prefix(SUPERDSC_SENTINEL)
                        .and_then(scratchy_target_spyre::bundle_code::bundle::<World>)
                        .unwrap_or_else(|| {
                            panic!(
                                "decode batch rung seqs={rn}: sentinel names no bundle compiled \
                                 into this binary — every rung the bake shipped must load"
                            )
                        });
                    // The rung's own logits placement, read from the bundle it actually runs. Derived,
                    // never assumed: the width is stick-PADDED above the vocab, and the row count is
                    // this rung's `seqs`, so both differ per rung. A rung whose placement does not
                    // describe `rn` whole rows is a LOAD ERROR — a gathered-from guess would read
                    // rows nobody wrote.
                    // ⭐ THE LOGITS TID IS THE SEAT'S `row`. The token-draw mint re-points every
                    // rung's RESULT to the idx stick, so `dparsed.result_id` names the
                    // `[rows, BLOCK]` pick — the placement exists but is not `seqs` rows of vocab.
                    // The wiring's `SampleSeat.row` is the Sample node's inputs[0] — the logits
                    // row the mint deliberately keeps placed and readable by tid — the same fact
                    // the solo launch reads the pick through.
                    let logits_tid = wirings.decode.sample_seat.row;
                    let logits = rcode
                        .layout
                        .place_of_tid(logits_tid)
                        .and_then(|p| LogitsGeom::from_placement(p.size, rung_width, vocab));
                    let logits = logits.unwrap_or_else(|| {
                        panic!(
                            "decode batch rung seqs={rn}: its baked logits placement (t{}) is \
                             missing or is not {rn} whole rows of >= {vocab} — every rung the \
                             bake shipped must load",
                            dparsed.result_id
                        )
                    });
                    // ⛔ THE RUNG'S OWN KINDS, AND EVERY KIND'S ROWS ARE THE RUNG'S OWN —
                    // the auditor's Finding-1 refusal. A kind whose `rows` is
                    // not this rung's width is a manifest that describes a
                    // different rung than the one it rides (the mint's own
                    // `rows` fact is the rung's bake width), and staging it
                    // would leave some rows' stick heads reading ZERO — a
                    // zero hash multiplier folds every row's noise to one
                    // value. Refuse by name, never serve.
                    // `rung_consts` arrives DOUBLE-referenced (the rungs loop
                    // iterates `g0.decode_rungs` by reference, so the tuple's
                    // `&[BakedLoadConst]` field re-borrows) — deref through
                    // `.iter()`, the auditor's fix for the E0277 the chat leg's
                    // pod build measured (this arm cannot compile on mac).
                    for c in rung_consts.iter() {
                        let (tid, kind) = (c.tid(), c.kind());
                        // The rung-rows law is the SAMPLER tables' own — the
                        // chain's decompose tables are functions of the vocab
                        // alone (`chain_staged_tables`), never the rung's
                        // width, so they carry no `rows` to check.
                        if let scratchy_target_spyre::wiring::LoadConst::SampleTable {
                            rows, ..
                        } = kind
                            && rows != rung_n.get()
                        {
                            panic!(
                                "decode batch rung seqs={rn}: its staged constant t{tid} \
                                 carries rows={rows}, not the rung's own {rn} — the kind and \
                                 the rung disagree about the bake width, and the short side's \
                                 rows would read ZERO at their stick heads. REFUSING"
                            );
                        }
                    }
                    decode_jobs.push(DecodeRungJob {
                        rn,
                        rung_width,
                        rcode,
                        rung_consts,
                        logits,
                    });
                }
                // ⭐ THE BRING-UP, JOINED — the thread spawned at the top of the load ran while
                // THIS thread loaded weights from disk: the join costs whichever of the two
                // finished later, never their sum. What arrives is the role's plan-independent
                // product (`SessionRole::Opened`): the PF's whole built world, the VF's opened
                // card. The census reads its capacity fact off it NEXT, and the plan-dependent
                // half — the VF's regions, sized from the ladder's device plans — finishes
                // AFTER the census funds the anchor, one door ([`SessionRole::finish_bring_up`])
                // that never lets this load branch on which role it serves.
                let opened = bring_up
                    .join()
                    .map_err(|_| werr("the card bring-up thread panicked"))?
                    .map_err(werr)?;
                // ⭐ THE CENSUS'S FUNDING FACT, off the OPENED state — every rank's pool and
                // segments are cut the same, so the smallest card bounds them; a role that
                // states no capacity number (`None`) funds no optional residency, its quota
                // door being the allocation's own refusal. Read through the role's door so the
                // census runs before any runtime the role has not built yet.
                let card_capacity = R::capacity_of(&opened).map_err(werr)?;
                // WHAT THE BUNDLE ALREADY OWNS ON THE CARD, charged as `weights_and_overhead` — every
                // segment except the KV one, whose bytes are what we are about to size. The segments are
                // typed (`SEG_INTERMEDIATE`/`SEG_WEIGHT`/`SEG_KV`/`SEG_MASK`), so this reads the KV segment
                // out by name rather than by index arithmetic.
                // ⛔⛔⛔ AND THE WEIGHT SEGMENT'S EXTRA BANKS, WHICH `segment_bytes` DOES NOT COUNT.
                // `segment_bytes[SEG_WEIGHT]` is BANK 0's bytes; a banked bundle's remaining banks are
                // separate device regions of exactly the same kind — resident weights, allocated once
                // and aliased by every borrower. Leaving them out authorises a KV pool against memory
                // the weights already hold: 419 MB for granite-3.1-8b-fp16, and the size of half a
                // model for anything that needs banking to fit at all.
                //
                // Charged ONCE, not per session, precisely because a bank IS aliasable — that is the
                // difference between this and the spilled tail below.
                let bank_bytes: u64 = code.layout.weight_bank_bytes.iter().sum();
                let seg_bytes = code.layout.segment_bytes;
                let non_kv_bytes: u64 = bank_bytes
                    + seg_bytes
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| {
                            *i != scratchy_target_spyre_card::superdsc_exec::SEG_KV.get()
                        })
                        .map(|(_, b)| *b)
                        .sum::<u64>();
                // ⛔⛔⛔ AND THE SPILLED WEIGHT TAIL IS CHARGED ONCE PER SESSION, NOT ONCE.
                //
                // `segment_bytes` describes ONE bundle, so summing it counts every segment a single
                // time. That is right for the segments a borrower ADOPTS ([`scratchy_target_spyre::bundle_code::RESIDENT_SEGMENTS`]: it holds a
                // 128 B placeholder and aliases the owner's region) and WRONG for the spill slot, which
                // cannot be aliased — its co-tenant intermediate colour is m-dependent, so every
                // borrowing session allocates the slot and takes its own COPY of the tail.
                //
                // 🛑 MEASURED on granite-3.1-8b fp16: 27 sessions × 419,430,400 B = 10.55 GiB of device
                // memory that this budget could not see, so it authorised a KV pool against ~10 GiB that
                // was already spoken for. Harmless at `--max-model-len 4096` (the pool wanted 1,980 MB
                // of a far larger budget) and a real OOM the moment the context grows. The tail bytes,
                // not the whole slot: the slot's intermediate colour is allocated per session with or
                // without a spill, so only the tail is new — and only for the sessions BEYOND the owner,
                // which `non_kv_bytes` has already counted once above.
                //
                // The session count is an UPPER BOUND from the declared rung lists rather than the
                // sessions that will actually be built (a rung may fail to build and be skipped, and the
                // ladder is constructed further down, after this budget). Over-charging shrinks the KV
                // pool; under-charging hands out memory that does not exist.
                let tail_bytes: u64 = spill_spans.iter().map(|(_, len)| *len as u64).sum();
                let borrowers = (g0.prompt.first.count() + g0.decode_rungs.len() + 1) as u64;
                let non_kv_bytes = non_kv_bytes + tail_bytes * borrowers;
                // ⛔⛔⛔ AND THE BATCHED-PREFILL ANCHOR'S OWN RESIDENCY — the one session the decode
                // bundle's `segment_bytes` cannot describe. The anchor is a DIFFERENT bundle (the
                // narrowest prefill rung): its intermediate/mask/logits segments are sized for m query
                // rows, it holds its own KV pool — an exact twin of the pool this budget is sizing —
                // and, when it RESERVES, a full spare copy of the weight home (SEG_WEIGHT + every
                // extra bank). Leaving all of that uncounted is what put gemma-4-26b under: the census
                // said 62,601 MB, the allocator was holding ~92 GB when decode's first extra bank asked
                // for 17.06 GB against 10.62 GB free, and the run died at `prepare: weight bank 1`
                // (2026-10-09, wall 9). The anchor's LIVE segments are charged unconditionally — its
                // build is fatal, so they are mandatory — and its SPARE only under the policy below.
                // The optional ladders (prefill rungs past the anchor, decode rungs, the prefix-capable
                // prefill) stay UNCHARGED on purpose — the charging policy predates the
                // every-rung-must-load law and is unchanged here: their builds are FATAL now, so a
                // config whose ladders do not fit dies at build rather than running degraded.
                let (anchor_live_bytes, anchor_spare_bytes) = {
                    let pc = prefill_code;
                    {
                        let weight = scratchy_target_spyre_card::superdsc_exec::SEG_WEIGHT.get();
                        let kv = scratchy_target_spyre_card::superdsc_exec::SEG_KV.get();
                        let live: u64 = pc
                            .layout
                            .segment_bytes
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != weight && *i != kv)
                            .map(|(_, b)| *b)
                            .sum();
                        let spare: u64 = pc.layout.segment_bytes[weight]
                            + pc.layout.weight_bank_bytes.iter().sum::<u64>();
                        (live, spare)
                    }
                };
                // ⛔⛔⛔ AND THE LADDER THE SPARE HAS TO SURVIVE. Every borrowing session still
                // allocates its OWN regions for every segment EXCEPT the two it aliases (seg1/seg2
                // hold 128 B placeholders, and the banks follow seg1), and the prefill ladder
                // builds those on a background thread WHILE the decode session stages — so rung
                // segments land interleaved with decode's own banks. The pool budget above charges
                // none of this ON PURPOSE: a rung that cannot allocate is a WARN and a narrower
                // ladder, never a dead run. The RESERVE decision has no such license. The spare is
                // permanent placement, and granting it against headroom the ladder is about to
                // consume does not degrade the rungs — it kills the OWNER: the rung allocations
                // succeed, and decode's mandatory bank is the allocation that finds the card full.
                //
                // 🛑 MEASURED on gemma-4-31b fp8 (2026-10-14, 4096 ctx × 2 rows): the census said
                // 86,633 MB ≤ the 88,473 MB that --gpu-memory-utilization 0.90 funds, so the anchor
                // RESERVED; the ladder's rungs then took ~24,500 MB of real non-resident segments
                // while decode staged, and the run died at `prepare: weight bank 1 alloc of
                // 15622566400 B failed` with 2,196,278,528 B free — the same `weight bank 1` wall
                // gemma-4-26b hit at wall 9, one census layer further down. Charged here, the 31b
                // borrows and mandatory + ladder + pool fits the tensor domain with room to spare.
                //
                // Charged as the build will allocate it, so the count stays honest in both
                // directions: the entries the ladder loops themselves SKIP are not charged (`rm`
                // and `rn` ≤ 1 name sessions already built, and the narrowest `rm > 1` is the
                // anchor's own bundle — `prefill_code` above — whose live segments
                // `anchor_live_bytes` already charges; the skip is read off the entry list, not a
                // second derivation of `prefill_m`). The prefix-capable prefill and the decode
                // batch rungs build soft after the join and are charged for the same reason: their
                // allocations are real whenever they succeed.
                let seg_weight = scratchy_target_spyre_card::superdsc_exec::SEG_WEIGHT.get();
                let seg_kv = scratchy_target_spyre_card::superdsc_exec::SEG_KV.get();
                let non_resident =
                    |lay: &scratchy_target_spyre::bundle_code::BundleLayout<'static>| {
                        lay.segment_bytes
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != seg_weight && *i != seg_kv)
                            .map(|(_, b)| *b)
                            .sum::<u64>()
                    };
                let ladder_rung_bytes: u64 = g0
                    .prompt
                    .first
                    .wider
                    .iter()
                    .filter_map(|r| r.bundle.as_str().strip_prefix(SUPERDSC_SENTINEL))
                    .filter_map(scratchy_target_spyre::bundle_code::bundle::<World>)
                    .map(|rc| non_resident(&rc.layout))
                    .sum::<u64>()
                    + g0.decode_rungs
                        .iter()
                        .filter(|(rn, _, _, _)| rn.get() > 1)
                        .filter_map(|(_, _, sent, _)| sent.as_str().strip_prefix(SUPERDSC_SENTINEL))
                        .filter_map(scratchy_target_spyre::bundle_code::bundle::<World>)
                        .map(|rc| non_resident(&rc.layout))
                        .sum::<u64>()
                    + g0.prompt
                        .continuation
                        .iter()
                        .chain(g0.prompt.packed)
                        // Every prefix rung builds — solo AND packed: a packed rung's
                        // activations are its product's (s windows of width rows), charged
                        // exactly as the solo rung's are.
                        .filter(|rung| rung.width.get() > 1)
                        .filter_map(|r| r.bundle.as_str().strip_prefix(SUPERDSC_SENTINEL))
                        .filter_map(scratchy_target_spyre::bundle_code::bundle::<World>)
                        .map(|rc| non_resident(&rc.layout))
                        .sum::<u64>();
                // ⛔ DEVICE REGIONS ARE NEVER FREED — `DevAddr`'s own doc: "device memory lives until
                // process exit". The anchor's spare is not a loan the alias later returns:
                // `alias_seg_from` repoints the borrower's descriptors and the borrower's own regions
                // stay on the allocator's books forever. So the spare is PLACEMENT LUXURY — its
                // allocation is what places decode's weight region, worth 1.8 tok/s on
                // granite-3.1-2b, measured — never a load requirement, and it is taken ONLY when the
                // card funds it: mandatory residency plus BOTH KV pools (decode's and the anchor's
                // twin) plus the spare plus the ladder's real rung segments must fit inside what
                // `--gpu-memory-utilization` allots. A model that fails that check BORROWS exactly
                // like every ladder rung — 128 B placeholders now, `adopt_from_owner` onto decode's
                // regions once the owner is built — costing the placement effect, not the run.
                let anchor_mandatory_bytes = non_kv_bytes + anchor_live_bytes;
                // ⭐ THE RESERVE DECISION, over the TYPED capacity: a role that states a number
                // funds the spare exactly when the card pays for it; a role that states none
                // (`None` — the VF, whose quota door is the firmware's Grant-or-Refused) funds
                // no optional residency at all, so its anchor borrows exactly like every rung.
                let anchor_reserves = match card_capacity {
                    Some(capacity) => {
                        (anchor_mandatory_bytes
                            + anchor_spare_bytes
                            + 2 * pool_need_bytes
                            + ladder_rung_bytes)
                            <= (capacity as f64 * self.gpu_memory_utilization) as u64
                    }
                    None => false,
                };
                match card_capacity {
                    Some(capacity) => {
                        tracing::info!(
                            "superdsc paged: prefill anchor {} — its {} MB spare (a twin of the \
                             weight home + a second {} MB KV pool) {} inside the {} MB that \
                             --gpu-memory-utilization {:.2} funds beyond the {} MB of mandatory \
                             residency plus the {} MB the ladder's rungs allocate",
                            if anchor_reserves {
                                "RESERVES"
                            } else {
                                "BORROWS"
                            },
                            anchor_spare_bytes / (1024 * 1024),
                            pool_need_bytes / (1024 * 1024),
                            if anchor_reserves {
                                "fits"
                            } else {
                                "does NOT fit"
                            },
                            (capacity as f64 * self.gpu_memory_utilization) as u64 / (1024 * 1024),
                            self.gpu_memory_utilization,
                            anchor_mandatory_bytes / (1024 * 1024),
                            ladder_rung_bytes / (1024 * 1024),
                        );
                    }
                    None => {
                        tracing::info!(
                            "superdsc paged: prefill anchor BORROWS — its {} MB spare (a twin of \
                             the weight home + a second {} MB KV pool) is not taken: this role \
                             states no card capacity, so the census funds no optional residency \
                             (the quota door is the allocation's own refusal)",
                            anchor_spare_bytes / (1024 * 1024),
                            pool_need_bytes / (1024 * 1024),
                        );
                    }
                }
                // ⭐ THE LADDER'S DEVICE PLANS (S4) — one plan per session this load will
                // attempt, each with the SAME masks that session's own build states: the
                // decode owner and a RESERVING anchor hold every segment; every rung and a
                // BORROWING anchor hold the bake's resident segments alone. A role whose
                // regions are packed from plans (the VF — [`open_regions`] walks every
                // entry) reads them through the finish door below; a role whose allocator
                // places as it walks (the PF) never calls the closure. Stated ONCE, from
                // the ONE resolution of every rung's bundle above and the bake's own
                // resident-segment table — never a second derivation of either.
                //
                // ⭐ THE PLANS ARE STATED FOR A RANK. A sharded bundle's every consume
                // group belongs to exactly ONE rank (`launches_on`: the consume's
                // `plays_at` IS the session), so the launch lists — and the plans their
                // walks state — differ per rank: the closure takes the rank it is stating
                // plans for, and `LaunchLists::of` reads it as the session. A world of one
                // bakes no consume group, so `Some(rank)` filters nothing there — the same
                // reading the executor's own seat gives it at run time.
                let mut ladder_plans = |rank: scratchy_target_spyre::bundle_code::collective::Rank<
                    World,
                >|
                 -> Result<
                    Vec<scratchy_target_spyre_card::plan::DevicePlan>,
                    String,
                > {
                    // The borrowing mask every rung and a borrowing anchor build with, from the
                    // bake's resident-segment table — the same segments the builds' alias lists
                    // name.
                    let mut segs_borrowed = [false; scratchy_target_spyre::bundle_code::NUM_SEGMENTS];
                    for role in scratchy_target_spyre::bundle_code::RESIDENT_SEGMENTS {
                        segs_borrowed[role.segment()] = true;
                    }
                    let mut plans = Vec::new();
                    let mut push = |rung_code: &'static scratchy_target_spyre::bundle_code::BundleCode<
                                        'static,
                                        World,
                                    >,
                                    borrowed: &[bool; scratchy_target_spyre::bundle_code::NUM_SEGMENTS]|
                     -> Result<(), String> {
                        let lists =
                            scratchy_target_spyre_card::superdsc_exec::LaunchLists::of(
                                rung_code,
                                Some(rank),
                            )
                            .map_err(|e| format!("bundle {}: launch lists: {e}", rung_code.fp))?;
                        plans.push(
                            scratchy_target_spyre_card::plan::DevicePlan::of(
                                rung_code,
                                &lists,
                                borrowed,
                            )
                            .map_err(|e| format!("bundle {}: device plan: {e}", rung_code.fp))?,
                        );
                        Ok(())
                    };
                    // The decode owner — the one session that holds every segment.
                    push(code, &[false; scratchy_target_spyre::bundle_code::NUM_SEGMENTS])?;
                    // The anchor — reserving holds every segment, borrowing holds the resident
                    // ones (the census's own decision, read once here).
                    push(
                        prefill_code,
                        if anchor_reserves {
                            &[false; scratchy_target_spyre::bundle_code::NUM_SEGMENTS]
                        } else {
                            &segs_borrowed
                        },
                    )?;
                    // The prefill wider rungs, the prefix-capable rungs (continuation and
                    // packed), and the decode batch rungs — every one a borrower.
                    for (_, rung_code) in &ladder {
                        push(rung_code, &segs_borrowed)?;
                    }
                    for job in std::iter::once(&prefix_jobs.first).chain(prefix_jobs.rest.iter()) {
                        push(job.rcode, &segs_borrowed)?;
                    }
                    for job in &decode_jobs {
                        push(job.rcode, &segs_borrowed)?;
                    }
                    Ok(plans)
                };
                // ⭐ THE JOIN'S OTHER HALF — the runtimes arrive BUILT on the PF (its plans are
                // not its facts: its allocator places as it walks); on the VF this is where the
                // regions the plans sum to are opened and the runtime is built on the serve
                // span over them. One door, both roles.
                //
                // ⭐ OPENED ONCE, FOR THE PROCESS. The sessions land in `Loaded`, which the worker
                // holds for the life of the process (a `Box<dyn Worker>`, so `'static`), and each
                // borrows its card's RUNTIME, which borrows the card: `&'static` is the borrow
                // that outlives them all, given ONCE on the bring-up thread to the cards and
                // here to the runtimes — the same as the bundles this load leaks — so the
                // compiler, not a refcount, checks that no session outlives its runtime and
                // no runtime its card.
                //
                // ⭐ THE RUNTIMES ON THE SERVE SPAN — built per rank on scoped threads
                // pinned to their card's node, `create_scheduler` parking each card's completion
                // threads on the span's scope. The span is hosted by its own thread (the
                // worker's serve span has no frame of its own — the engine calls in from its
                // threads); the runtimes borrow only the leaked cards, never the scope, so they
                // are leaked in turn and every session below borrows them at `&'static`.
                // Dropping `Loaded` drops the span: every card is stopped through its own
                // halt door and the completion threads join, never die with the process.
                let (mut serve_span, built) =
                    R::finish_bring_up(opened, &mut ladder_plans).map_err(werr)?;
                // The plans' walk is DONE — the closure's last use is the door that consumed
                // it, so its borrows of the ladder lists end there (NLL) and the fan-outs
                // below can take the lists. The closure itself holds only shared borrows, so
                // there is nothing to drop.
                let runtimes: Cards<R> = built.map_err(werr)?;
                let cards: &'static Cards<R> = Box::leak(Box::new(runtimes));
                serve_span.adopt(cards);
                serve_span_v = Some(serve_span);
                // ⭐ THIS THREAD BUILDS EVERY SESSION, so it runs where the world's shared work
                // runs before the first one is built: each session's host copies and the
                // activation shadows faulted in below are allocated and first touched there.
                let world_cpus = scratchy_target_spyre_card::runtime::WorldCpus::of(
                    cards.values().map(|c| c.cpus()),
                );
                world_cpus
                    .pin_current_thread()
                    .map_err(|e| werr(format!("the load thread: {e}")))?;
                info!("[spyre-worker] load and decode-loop threads: {world_cpus}");
                world_cpus_v = world_cpus;
                // ⭐ THE CARDS' P2P LINK, BEFORE THE FIRST SESSION LOADS. A sharded world's decode
                // bundle bakes its receive window for that world; every card's base-address table
                // gets every peer's card and its `XSEG` entries every peer's landing slots, so every
                // session below loads against one link per card (`Executor::load` refuses a bundle
                // whose window is elsewhere, and a sharded one on an unlinked card). The door is
                // the surface's — a role with no peer link refuses it by name, and only a sharded
                // bundle reaches it (a world of one bakes no window).
                if let Some(window) =
                    scratchy_target_spyre_card::superdsc_exec::RankSeat::baked_window(code)
                        .map_err(|e| werr(format!("bundle {fp}: {e}")))?
                {
                    cards
                        .first()
                        .link_peers(cards, window)
                        .map_err(|e| werr(e.to_string()))?;
                    info!(
                        "[spyre-worker] linked {} cards over device p2p RDMA, window {window:?}",
                        <World as scratchy_target_spyre::bundle_code::collective::World>::RANKS,
                    );
                }
                info!(
                    "superdsc paged: KV pool {} page(s) of {} slot(s) = {capacity} positions ({} MB), \
                     as the bake placed it; serving {served_context_v} — {} block(s) offered to the \
                     scheduler, page 0 kept for padded rows' writes",
                    step.pages.get(),
                    step.page_slots,
                    pool_need_bytes / (1024 * 1024),
                    step.host_blocks(),
                );
                // What the DECODE bake placed — one call, and its own refusal.
                let df = scratchy_target_spyre::wiring::BakeFacts::of(&code.layout);
                df.require_identity(&code.fp).map_err(werr)?;
                // ⭐ AND THE TAPE IS CHECKED AGAINST THE ARTIFACT, ONCE, HERE. Every tensor the
                // forward would bind must be one this bundle placed. They come from the same bake
                // and so agree "by construction" — which is exactly what was also true of the
                // K-split merge-init zero: a bind for a tid the emitter names nowhere, matching no
                // placement, reported by nothing for as long as it existed.
                // One row: the load-time check only asks WHICH tensors the tape names, and that set
                // does not vary with the row count.
                let unplaced = wirings
                    .decode
                    .forward_shape(scratchy_target_spyre::wiring::StagedRows::ONE)
                    .unplaced(&code.layout);
                if !unplaced.is_empty() {
                    return Err(werr(format!(
                        "superdsc decode bundle {}: the forward tape binds {} tensor(s) this bake \
                         never placed ({}). The wiring and the layout come from ONE bake and have \
                         desynced — refusing to serve rather than skipping the binds.",
                        code.fp,
                        unplaced.len(),
                        unplaced
                            .iter()
                            .map(|id| id.to_string())
                            .collect::<Vec<_>>()
                            .join(", "),
                    )));
                }
                // ── PREFILL-ALL-BUT-LAST: the DISTINCT m=N prefill dxp bundle (C4 stamps its own fp
                //    in the prefill graph slot; lm_head skipped). Build a SECOND SuperDscSession from
                //    it (binding the SAME weights again — 2× resident, the spike cost) so the prompt
                //    runs batched through it, then its seg2 KV is copied to the decode session. If the
                //    prefill slot's fp == the decode fp (the prefill reroll did NOT bake → C4 fell
                //    back), prefill=None ⇒ the worker uses the sequential mq=1 path. ──
                // `prefill_code` (the anchor bundle), `anchor_reserves` (its capacity policy) and the
                // KV pool's own demand were all derived UP AT THE CENSUS — the budget reads them, so
                // they exist before this point. The session build below is their first consumer.
                let mut prefill_ss = {
                    let pcode = prefill_code;
                    {
                        // The baked prefill m (query rows). run_step MUST use exactly this m.
                        //
                        // ⭐⭐⭐⭐⭐ FROM THE MANIFEST'S OWN RUNG ENTRY, NOT from the embed
                        // activation's placement bytes. The old derivation was
                        // `place_of_tid(embed).size / (hidden·2)`, and BOTH of its halves were
                        // wrong on their own:
                        //
                        // 1. THE TID. It read `dparsed.embed_src` — the DECODE program's embed
                        //    tid — against the PREFILL bundle's layout, but tensor ids are PER
                        //    PROGRAM (codegen: "the prefill graph numbers its own"), so on
                        //    gemma-4's allglobal tiny fixture it named the attention Q activation
                        //    `[mq, nqh·hd]` and the division answered `mq·nqh·hd/hidden` = 4× the
                        //    real width (7 read as 28).
                        // 2. THE DIVISOR. Even at the right tid, an activation's placement
                        //    reserves the DEVICE width, `bump_sticks_to_splittable(hidden)` —
                        //    the ≥8-core occupancy pad (`lower_subtile_tape_to_superdsc.rs`'s
                        //    `nbytes`) — so `size / (hidden·2)` is right only while hidden's own
                        //    stick count is already core-splittable. granite's 2048 (32 sticks)
                        //    is; gemma-4's 3840 (60 sticks → padded to 4096) is NOT, and the
                        //    tiny fixture's 128 (2 sticks → padded to 512) is not — the quotient
                        //    overstates the row count by `bump/hidden` (16/15 at production
                        //    scale, 4× on the fixture).
                        //
                        // The mismeasured width went straight into the prefill LADDER as the
                        // anchor rung's label: on the tiny fixture the 7-row bundle registered as
                        // "28", sorted above the 11/15/… rungs, and an 8-token prompt — the
                        // fixture's own request — selected it by the chunk ladder's
                        // smallest-m≥real rule, then ran its attention ops past placements sized
                        // for 7 rows. The manifest's `prefill_rungs` rows already state each
                        // bundle's width at the bake (the same list this anchor was selected
                        // FROM), so the label is read back off the entry the anchor came from —
                        // no second derivation to disagree with the first.
                        let prefill_m = anchor.width.get() as usize;
                        // OWNS ITS WEIGHTS ON PURPOSE — do NOT switch this to `new_borrowing`.
                        // This session is allocated BEFORE the decode session, so its 2.6 GB seg1
                        // reservation is what places decode's own weight region. Making it borrow (a
                        // 128 B placeholder) moved decode's weights ~2.6 GB earlier in HBM and cost
                        // ~1.8 tok/s of DECODE throughput, measured: 36.5 tok/s with this session
                        // owning its weights vs 34.7 with it borrowing. Decode is weight-BANDWIDTH-
                        // bound (2.43 GB per token at ~84 GB/s), so where that region lands is
                        // load-bearing. The effect is NON-LINEAR in session count — 1→2 sessions cost
                        // 1.8 tok/s, 2→7 cost 0.1 — which is the signature of the FIRST allocation
                        // ahead of decode mattering, not of per-session overhead.
                        // The ladder rungs below still borrow, so the ladder stays affordable: this
                        // costs ONE spare weight copy (exactly what the worker held before the ladder
                        // existed), not one per rung.
                        // `pdir` is the NARROWEST rung (see the anchor note above), so this
                        // reservation is the same size at every ladder ceiling.
                        let _t = std::time::Instant::now();
                        // RESERVES seg1 at full size without populating it. The comment above is
                        // still the reason this session must not BORROW: its 2.6 GB reservation places
                        // decode's weight region, worth 1.8 tok/s. But that is the ALLOCATION talking,
                        // not the bytes -- this session is aliased onto decode's copy a few lines
                        // below, so everything staged here was overwritten by a pointer swap. Keeping
                        // the reservation and dropping the write saves the bind + stage (6.97s
                        // measured) and the `weights.clone()` of a ~2.6 GB host buffer with it.
                        //
                        // ⛔ BUT THE RESERVATION IS LUXURY, AND LUXURY IS BUDGETED (wall 9,
                        // 2026-10-09). Device regions are NEVER freed, so the anchor's spare — a
                        // twin of SEG_WEIGHT, every extra bank, and a second KV pool — is permanent
                        // dead placement, and at gemma-4-26b scale (~26 GB of spare on a 96 GiB
                        // tensor domain) it starved decode's own banks: `prepare: weight bank 1
                        // alloc of 17057081344 B failed` with 10.6 GB free. `anchor_reserves`
                        // (decided at the census, against the card's funded capacity) keeps the
                        // measured granite behavior exactly where the card pays for it, and takes
                        // the BORROWING form — identical to every ladder rung: placeholders here,
                        // `adopt_from_owner` onto decode's regions after the owner is built — when
                        // it does not. What that costs is the placement effect, never the run.
                        // ⭐ THE PREFILL WIRING'S OWN CONSTANTS — the general mint puts the
                        // sampler's nine tables in every prefill rung, and they sit in each
                        // session's own seg3 (never aliased), so every prefill session stages
                        // its own copy through the same load-time channel the decode rungs use —
                        // the anchor's from ITS OWN cell.
                        let prefill_consts =
                            scratchy_target_spyre_card::sdsc_runner::SessionConsts::of(
                                &anchor.wiring,
                            );
                        // The pool's own tables, staged per prefill session — see
                        // [`prefill_pool_statics`] for why they cannot be aliased.
                        let anchor_pool = prefill_pool_statics(wirings);
                        let pss = if anchor_reserves {
                            SuperDscSession::<R>::new_reserving(
                                cards,
                                pcode,
                                scratchy_target_spyre_card::sdsc_runner::SessionDims {
                                    vocab,
                                    kv_dim,
                                    num_blocks,
                                },
                                prefill_consts,
                                &anchor_pool,
                                &spill_tids,
                            )
                        } else {
                            SuperDscSession::<R>::new_borrowing_with_consts(
                                cards,
                                pcode,
                                scratchy_target_spyre_card::sdsc_runner::SessionDims {
                                    vocab,
                                    kv_dim,
                                    num_blocks,
                                },
                                &scratchy_target_spyre::bundle_code::RESIDENT_SEGMENTS
                                    .map(|role| role.segment() as i64),
                                prefill_consts,
                                &anchor_pool,
                                &spill_tids,
                            )
                        }
                        .map_err(|e| werr_chain("build SuperDSC PREFILL dxp session", &e))?;
                        info!(
                            "[spyre-worker] sendnn: SUPERDSC PREFILL session ready (bundle {}, \
                             m={prefill_m}, {:.2}s) — batched prompt prefill enabled",
                            pcode.fp,
                            _t.elapsed().as_secs_f64()
                        );
                        pss
                    }
                };
                // LADDER, OVERLAPPED. Building the 20 narrow rungs costs 6.05s (302 ms each,
                // measured) and needs no weights — each one only creates and prepares, then borrows
                // seg1/seg2 by alias. So it runs on a background thread while THIS thread stages the
                // decode session's 8.9 GB, and the cost disappears into work that was happening anyway.
                //
                // Deferring these to the request path instead moved the same 6.05s into TTFT
                // (120ms -> 312ms measured): the first token comes OUT of prefill, so anything built
                // from the prefill path is inside TTFT wherever in the chunk loop it sits. Overlapping
                // at startup is what makes it free rather than merely moved.
                //
                // The fan-out threads only BUILD the rungs' HOST halves (`SuperDscSession` is
                // `Send`); their `prepare`s run in one wave below, after the owner has allocated,
                // and the adoptions (`alias_seg_from` onto the owner's regions) run after it,
                // one thread per session reading the owner — each alias is the placement-equality
                // proof plus the borrower's own descriptor rebuild and bank alias, never a
                // pointer swap. See the ADOPTION wave below. The rungs themselves were
                // resolved ONCE above the join (the ladder's static facts) — the fan-out here
                // consumes that list.
                // ⛔ THE LADDER'S HOST HALF SPAWNS HERE, BEFORE THE OWNER — ITS DEVICE HALF DOES
                // NOT. A rung's build is two halves: the HOST half
                // (`SuperDscSession::build_borrowing_with_consts` — `Executor::load`, the binds,
                // the staging walk) touches NO device state, so it may run while the owner builds;
                // the DEVICE half (`prepare` — the stream, the program and tensor-segment
                // allocations, the H2Ds, the sync) is everything the owner-first laws order, and
                // ALL of it runs in one wave after the owner has allocated (the join below).
                // Spawning the host halves here hides the ladder's whole ~0.5 s of per-bundle work
                // inside the owner's ~1 s build instead of paying it after it (MEASURED 2b fp8,
                // nickm3, 2026-11-11: the three fan-outs summed 0.51 + 0.27 + 0.09 s, all
                // sequential after the owner's build; every device interaction they had now sits
                // in the wave).
                let _t_ladder = std::time::Instant::now();
                // FANNED OUT. One thread building 20 rungs serially is ~6s, and that cost is per
                // BUNDLE (re-roll + ~1558 placements), not per weight byte — so it is the SAME for
                // every model while the staging it hides scales with the weights. granite-3.1-8b
                // stages ~6s and hides it completely; granite-3.1-2b stages ~1.7s and does not, which
                // is why 2b's startup barely moved while 8b's fell by two thirds. Splitting the rungs
                // across threads removes the cost instead of hiding it.
                //
                // The rungs are independent: each is a `build_borrowing_with_consts` on its own bundle dir with no
                // shared state, and every `alias_seg_from` still happens later on the owning thread.
                // Capped at the smaller of the rung count and the core count, so a short ladder does
                // not spawn threads it cannot use.
                let ladder_join = {
                    let nthreads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(ladder.len().max(1));
                    let chunk = ladder.len().div_ceil(nthreads.max(1));
                    let chunks: Vec<
                        Vec<(
                            &'static scratchy_target_spyre::manifest::PromptChunkRung,
                            &'static scratchy_target_spyre::bundle_code::BundleCode<'static, World>,
                        )>,
                    > = if chunk == 0 {
                        Vec::new()
                    } else {
                        ladder.chunks(chunk).map(|c| c.to_vec()).collect()
                    };
                    // Owned copy for the background build: the spilled tail's ids are declared
                    // resident by every session, and these rungs are built off this thread.
                    let ladder_spill = spill_tids.clone();
                    // These are PREFILL rungs (`rung_consts = prefill_consts`), so each stages the
                    // pool's tables for itself ([`prefill_pool_statics`]).
                    let ladder_pool = prefill_pool_statics(wirings);
                    // The cards are the loader's `&'static` borrow, so the background build takes
                    // the reference itself — nothing to clone, nothing kept alive by the build.
                    std::thread::spawn(move || {
                        let workers: Vec<_> = chunks
                            .into_iter()
                            .map(|part| {
                                let rung_spill = ladder_spill.clone();
                                let rung_pool = ladder_pool.clone();
                                std::thread::spawn(move || {
                                    part.into_iter()
                                        .map(|(rung, rcode)| {
                                            // ⭐ THE RUNG'S OWN CONSTANTS — the general mint's
                                            // nine tables, staged through the rung's own seg3,
                                            // from the wiring it was baked under.
                                            let rung_consts =
                                                scratchy_target_spyre_card::sdsc_runner::SessionConsts::of(
                                                    &rung.wiring,
                                                );
                                            let r = SuperDscSession::<R>::build_borrowing_with_consts(
                                                cards,
                                                rcode,
                                                scratchy_target_spyre_card::sdsc_runner::SessionDims {
                                                    vocab,
                                                    kv_dim,
                                                    num_blocks,
                                                },
                                                &[1, 2],
                                                rung_consts,
                                                &rung_pool,
                                                &rung_spill,
                                            );
                                            (rung, r)
                                        })
                                        .collect::<Vec<_>>()
                                })
                            })
                            .collect();
                        workers
                            .into_iter()
                            .flat_map(|w| match w.join() {
                                Ok(v) => v,
                                // A panicked worker re-panics HERE with its own payload — the
                                // original message and location. `unwrap_or_default` would
                                // swallow it and silently serve a ladder missing that worker's
                                // rungs.
                                Err(p) => std::panic::resume_unwind(p),
                            })
                            .collect::<Vec<_>>()
                    })
                };
                // ── PREFIX-CAPABLE PREFILL LADDER ── the bundles a continuation chunk (start>0)
                // runs on. Every ladder rung above is prefix-FREE, so these are the ONLY prefill
                // bundles that can attend resident KV. Borrows seg1+seg2 like the rungs; its host
                // half builds with the prefill ladder's (before the owner) and its prepare rides
                // the same wave, so it cannot affect decode's weight-region placement. A rung
                // that fails to load is a LOAD ERROR — every rung the bake shipped must load.
                // ⭐ THE FAN-OUT IS SPAWNED WITH THE PREFILL LADDER'S, BEFORE THE OWNER — a
                // prefix rung is the same kind of build the prefill rungs are (an independent
                // host-half `build_borrowing_with_consts` over a static bundle, whose device
                // half waits for the owner), so it shares the prefill fan-out's window instead
                // of paying its own after that fan-out's join (MEASURED 2b fp8, nickm3,
                // 2026-11-11: the three fan-outs ran sequentially — prefill 0.51 s, prefix
                // 0.27 s, decode 0.09 s — a summed ~0.9 s of boot; fused, the wall is the
                // slowest single build). The adoption and every refusal run on THIS thread at
                // the join below, in ladder order. The jobs themselves were resolved ONCE
                // above the join (the ladder's static facts) — the fan-out here consumes that
                // list.
                let pool_for_prefix = prefill_pool_statics(wirings);
                // ── BUILD THE PREFIX RUNGS IN PARALLEL ── one thread per rung (a handful at
                // most), inside a detached thread joined at the adoption site below. The jobs
                // are independent host-half `build_borrowing_with_consts` builds over static bundles;
                // `spill_tids` and
                // the pool are CLONED into the thread — a detached spawn cannot borrow this
                // frame.
                let prefix_join = {
                    let spill = spill_tids.clone();
                    let pool = pool_for_prefix.clone();
                    std::thread::spawn(move || {
                        let _t = std::time::Instant::now();
                        // Spawn EVERY rung first, join in a second pass — a `map` that joins
                        // inside the closure is lazy, so it would run each build to completion
                        // before the next thread exists. The prefill ladder's own shape.
                        let built: NonEmpty<Result<SuperDscSession<R>, (u32, String)>> =
                            std::thread::scope(|scope| {
                                let handles = prefix_jobs.as_ref().map(|job| {
                                    let spill = spill.clone();
                                    let pool = pool.clone();
                                    scope.spawn(move || {
                                        SuperDscSession::<R>::build_borrowing_with_consts(
                                            cards,
                                            job.rcode,
                                            scratchy_target_spyre_card::sdsc_runner::SessionDims {
                                                vocab,
                                                kv_dim,
                                                num_blocks,
                                            },
                                            &[1, 2],
                                            scratchy_target_spyre_card::sdsc_runner::SessionConsts::of(
                                                job.wiring,
                                            ),
                                            &pool,
                                            &spill,
                                        )
                                        .map_err(|e| {
                                            (
                                                job.pmq,
                                                format!(
                                                    "prefix-capable prefill (w={}, s={}) session \
                                                         build failed: {e} — every rung the bake \
                                                         shipped must load",
                                                    job.pmq, job.seqs
                                                ),
                                            )
                                        })
                                    })
                                });
                                // A panicked rung thread re-panics with its own payload — the
                                // original message and location, not a replacement string. The
                                // join at the adoption site re-panics this thread's payload on
                                // the owning thread.
                                handles.map(|h| match h.join() {
                                    Ok(r) => r,
                                    Err(p) => std::panic::resume_unwind(p),
                                })
                            });
                        info!(
                            "[spyre-worker] sendnn: prefix rung fan-out: {} rung(s) built in {:.0} ms",
                            prefix_jobs.len(),
                            _t.elapsed().as_secs_f64() * 1e3
                        );
                        (prefix_jobs, built)
                    })
                };
                // ── DECODE BATCH LADDER: one session per baked request count ──
                // Same construction as the prefill ladder: each rung aliases the decode session's
                // weights and page pool, so a rung costs its programs and its activations, never
                // another copy of the model. A rung that fails to load is a LOAD ERROR — every
                // rung the bake shipped must load, so a binary whose batch decode silently runs
                // elsewhere can never serve. ⭐ Fanned out HERE, with the prefill ladder's, for
                // the same reason the prefix rungs are (see `prefix_join` above); the adoption
                // runs at the join below, on this thread. The jobs themselves were resolved
                // ONCE above the join (the ladder's static facts) — the fan-out here consumes
                // that list.
                // ── BUILD THE DECODE RUNGS IN PARALLEL ── one thread per rung, inside a
                // detached thread joined at the adoption site below. The jobs are independent
                // host-half `build_borrowing_with_consts` builds over static bundles; `spill_tids` is
                // CLONED into the
                // thread — a detached spawn cannot borrow this frame.
                let decode_join = {
                    let spill = spill_tids.clone();
                    std::thread::spawn(move || {
                        let _t = std::time::Instant::now();
                        // Spawn EVERY rung first, join in a second pass — a `map` that joins
                        // inside the closure is lazy, so it would run each build to completion
                        // before the next thread exists. The prefill ladder's own shape.
                        let built: Vec<Result<SuperDscSession<R>, (usize, String)>> =
                            std::thread::scope(|scope| {
                                let handles: Vec<_> = decode_jobs
                                    .iter()
                                    .map(|job| {
                                        let spill = spill.clone();
                                        scope.spawn(move || {
                                            SuperDscSession::<R>::build_borrowing_with_consts(
                                                cards,
                                                job.rcode,
                                                scratchy_target_spyre_card::sdsc_runner::SessionDims {
                                                    vocab,
                                                    kv_dim,
                                                    num_blocks,
                                                },
                                                &[1, 2],
                                                // The decode wiring's model tables (a batch rung
                                                // runs under it) and the rung's own staged list.
                                                scratchy_target_spyre_card::sdsc_runner::SessionConsts {
                                                    wiring: &wirings.decode,
                                                    load: job.rung_consts,
                                                },
                                                // A decode rung's rows are its requests', so its
                                                // attention reads its pages through `chunk_page_ids`
                                                // and stages no pool (`PagedStep::reads_kv_row_pool`).
                                                &[],
                                                &spill,
                                            )
                                            .map_err(|e| {
                                                (
                                                    job.rn,
                                                    format!(
                                                        "decode batch rung seqs={} FAILED to build \
                                                         ({e}) — every rung the bake shipped must \
                                                         load",
                                                        job.rn
                                                    ),
                                                )
                                            })
                                        })
                                    })
                                    .collect();
                                handles
                                    .into_iter()
                                    // A panicked rung thread re-panics with its own payload —
                                    // the original message and location, not a replacement
                                    // string. The join at the adoption site re-panics this
                                    // thread's payload on the owning thread.
                                    .map(|h| match h.join() {
                                        Ok(r) => r,
                                        Err(p) => std::panic::resume_unwind(p),
                                    })
                                    .collect()
                            });
                        info!(
                            "[spyre-worker] sendnn: decode rung fan-out: {} rung(s) built in {:.0} ms",
                            decode_jobs.len(),
                            _t.elapsed().as_secs_f64() * 1e3
                        );
                        (decode_jobs, built)
                    })
                };

                let _t_sess = std::time::Instant::now();
                // The DECODE session is the sole OWNER of the resident weights — it is the only one that
                // binds and stages them; the batched-prefill session and every ladder rung borrow seg1
                // from it by alias. So this takes `weights` by MOVE and no copy of that ~2.6 GB host
                // buffer is ever made. It runs WHILE the ladder fan-outs above build their host halves:
                // those touch no device state, and this session's allocations are what the ladder's
                // device half (the prepare wave below) waits for.
                // ⭐ AND THE POOL'S STATICS — `kv_row_pool` and the int32 zero, which the one-request
                // decode kernel's walk reads; every other session's kernels read none. The first
                // step's, as the bake derived them (`BakedPagedStep::statics`).
                let pool_statics = baked_step.statics;
                let mut ss = SuperDscSession::<R>::new(
                    cards,
                    code,
                    scratchy_target_spyre_card::sdsc_runner::SessionDims {
                        vocab,
                        kv_dim,
                        num_blocks,
                    },
                    Some(weights),
                    scratchy_target_spyre_card::sdsc_runner::SessionConsts::of(&wirings.decode),
                    pool_statics,
                    &spill_tids,
                )
                .map_err(|e| werr_chain("build SuperDSC dxp session", &e))?;
                // ⭐ THE LANDING SLOTS, ONCE THE OWNER'S WEIGHT SEGMENT EXISTS. The window is a
                // placement in it, so where peers' sends land is the allocator's answer for THIS
                // session's region — pointed before any step, and checked equal on every rank. The
                // ladder's host halves allocate nothing, so they may already be running: every card
                // has made the same allocations (the anchor's, then this session's) when the window
                // is placed, exactly as before the split.
                // ⭐ THE LANDING SLOTS, through the surface's door — the owner session's,
                // once its weight segment exists (the door's law is the PF body's; a role that
                // serves a world of one states that world's fact there).
                cards
                    .first()
                    .point_landing_slots(cards, &mut ss)
                    .map_err(|e| werr(format!("the receive window's landing slots: {e}")))?;

                // ⭐ THE SPILLED WEIGHT TAIL'S DEVICE IMAGE, read back from the OWNER once its
                // prepare has staged and uploaded it. Every borrowing session gets a copy of this
                // (see `adopt_from_owner`) because the slot it lives in cannot be aliased. Empty —
                // and every line below a no-op — for every model whose weights fit one segment.
                let mut spill_images: Vec<(
                    i64,
                    scratchy_target_spyre::bundle_code::collective::PerRank<World, Vec<u8>>,
                )> = Vec::new();
                for (seg, len) in spill_spans {
                    // One image per rank: a rank's spilled tail is its own shard's.
                    let images = ss.read_seg(seg).map_err(|e| {
                        werr(format!(
                            "reading the DECODE session's seg{seg} (the spilled weight tail, which \
                             every borrowing session needs its own copy of): {e}"
                        ))
                    })?;
                    // A short read is a wiring bug, not something to copy a truncated weight from:
                    // the borrower would then hold a HALF tail and produce plausible-looking wrong
                    // logits. The tail spans [0, len) by construction (`spill_weight_tail`).
                    let images = images.try_map_into(|r, mut image| {
                        if image.len() < len {
                            return Err(werr(format!(
                                "rank {}'s DECODE session's seg{seg} read back only {} B, but its \
                                 spilled weight tail spans {len} B — refusing to hand the \
                                 borrowing sessions a truncated lm_head",
                                r.get(),
                                image.len()
                            )));
                        }
                        image.truncate(len);
                        Ok(image)
                    })?;
                    info!(
                        "[spyre-worker] sendnn: SEGMENT BUDGET: seg{seg} holds a {len} B spilled \
                         weight tail; captured its device image for the borrowing sessions, which \
                         cannot alias that segment"
                    );
                    spill_images.push((seg, images));
                }

                // The pools start zeroed: `prepare` fills the paged KV segment on the device (it has
                // no host image to upload).
                debug!(
                    "[timing] SuperDscSession::new (bind weights + prepare) took {:.2}s",
                    _t_sess.elapsed().as_secs_f64()
                );
                info!(
                    "[spyre-worker] sendnn: SUPERDSC dxp session ready (fp={fp}, vocab {vocab}, \
                     kv_dim {kv_dim}, num_blocks {num_blocks}, pmask reserves {:?} column(s))",
                    ss.pmask_slots,
                );
                // ── SHARE seg2 (the resident KV) between the PREFILL and DECODE sessions ──
                // Both bundles place seg2 identically by construction (kc/vc at nqh·hd·cap·2, the
                // resident kct at nkvh·hd·cap·2 — no term depends on the query-row count m), so
                // batched prefill can write the prompt's KV DIRECTLY into the region decode reads,
                // instead of handing it over with a whole-segment read_seg→write_seg round-trip.
                // That round-trip was 188.7 MB of DMA plus two 90 MiB host memcpys and a 90 MiB
                // zeroed allocation, all serialized around a synchronize() — the single largest
                // item in TTFT (~125–133 ms) and independent of prompt length.
                // Only the PREFILL session's descriptor is repointed; the decode session is not
                // touched, so its addresses, transfer lengths and launched binaries are unchanged.
                // Done AFTER both sessions' prepare (SuperDscSession::new runs it), since prepare
                // zero-inits and H2Ds every segment and would otherwise wipe the shared region.
                // The shim hard-checks full placement equality and refuses loudly on any mismatch.
                // ── ALSO SHARE seg1 (the resident WEIGHTS) ──
                // Each session's `prepare` H2Ds its OWN full copy of seg1, so prefill+decode held the
                // model's weights TWICE on-card: 2,644,627,456 B (642 tensors) duplicated. Nothing in a
                // weight's placement depends on the query-row count `m`, so the two seg1 layouts are
                // byte-identical — VERIFIED against the baked `bundle_layout.json` of the decode body and
                // of every prefill width (63/47/31/15): same 642 tensors, same (offset,size) for all of
                // them, zero differing entries. Weights are read-only in both phases, so the borrower can
                // never write through the alias. The shim re-checks placement equality per tensor in BOTH
                // directions and refuses loudly rather than aliasing a mismatched layout, so a future
                // divergence surfaces at startup instead of as silent garbage.
                // This is also what makes the prefill WIDTH LADDER affordable: one session per rung would
                // otherwise cost another 2.6 GB each.
                // Ordering: both sessions' `prepare` has already run (decode's LAST), so the region the
                // borrower adopts holds freshly-written weights. Aliasing does NOT save prefill's initial
                // H2D — that already happened during its own `prepare` — and it does NOT free anything
                // either: device regions live until process exit (`DevAddr`'s doc), so when the anchor
                // RESERVED, its own regions stay on the allocator's books as the dead placement the
                // census charged; when it BORROWED it only ever held 128 B placeholders, and there was
                // never a second live copy to avoid.
                {
                    adopt_from_owner(&mut prefill_ss, &ss, &spill_images).map_err(|e| {
                        werr(format!(
                            "the PREFILL session could not take the DECODE session's resident \
                             state: {e}"
                        ))
                    })?;
                    info!(
                        "[spyre-worker] sendnn: PREFILL/DECODE now SHARE seg1 (weights) + seg2 \
                         (resident KV) — per-prompt KV handoff eliminated"
                    );
                }
                // Rung builds are the last unmeasured block of startup: each rung's `prepare` is timed
                // but its `create` (re-roll + ~1558 placements) is not, so the ladder's cost has only
                // ever been a residual. Declared HERE, in the same scope as the report below — inside
                // the ladder block they are out of scope by the time it runs.
                // Every rung that ends up serving, ascending by width. The top rung is appended
                // after the join; the narrow ones arrive from the background thread.
                let mut prefill_ladder: Vec<(
                    &'static scratchy_target_spyre::manifest::PromptChunkRung,
                    SuperDscSession<R>,
                )> = Vec::new();
                let mut _n_ladder = 0usize;
                // ── JOIN THE HOST BUILDS, THEN RUN THE LADDER'S DEVICE HALF IN ONE WAVE ── the
                // three fan-outs above built during the owner's window, and their sessions arrive
                // here UNPREPARED (host plans plus staged bytes, nothing on the card): this is
                // where the card first hears about them.
                // ⛔ THE LADDER'S DEVICE PHASE STARTS ONLY ONCE THE OWNER HAS ALLOCATED. A rung
                // prepare allocates on every card, and a background prepare racing the owner's
                // allocation lands the owner's weight segment — and the receive window placed in
                // it — at an address that differs card to card (MEASURED at tp/2 with the world's
                // prefill ladder: windows at 0x98fb19980 and 0xa01b0b480, refused at load).
                // Started here, every card has made the same allocations in the same order when
                // its window is placed, so the world's windows sit at one address by the load
                // order itself — and the rungs' host halves still built while the owner did.
                // ⛔⛔⛔ THE REGION seg1 LANDS IN DECIDES THE DECODE MODE, AND THAT ORDER IS
                // WORTH 1 ms PER TOKEN.
                //
                // MEASURED 2026-08-14, granite-3.1-2b fp8, 16 runs of one prompt: mean ITL is BIMODAL —
                // 25.4-25.7 ms or 26.4-26.7 ms, a 1.0 ms gap with NOTHING between, and the whole per-token
                // histogram shifts rather than a few tokens being slow. `SCRATCHY_SDSC_SEGADDR_DIAG` correlated
                // it 16 for 16 with one thing: which device region seg1 — the WEIGHTS, read by every layer on
                // every token — landed in.
                //     seg1 in region 0x04…  ->  7 runs, ALL 25.4-25.7 ms
                //     seg1 in 0x10…/0x14…   ->  9 runs, ALL 26.4-26.7 ms
                // seg2 (the KV pool) showed NO correlation — region 0x14 appears in both modes. Decode is
                // bandwidth-bound on the weights, so where they land is the whole difference.
                //
                // The ladder's rungs used to be WHOLE builds spawned first, so this session's ~2.6 GB
                // seg1 raced twenty rung allocations across ~18 threads for whichever region the
                // allocator hands out first — and the session that serves EVERY TOKEN lost that race
                // 9 times in 16. Allocating it first makes the fast placement the deterministic one.
                // The rungs ALIAS seg1 from it anyway (`alias_seg_from`, after this wave), so they
                // never wanted a region of their own.
                //
                // ⛔ THE LADDER STILL BUILDS IN PARALLEL — and now BEFORE the owner, because its
                // host half allocates nothing. This wave reorders WHO ALLOCATES FIRST; it does not
                // serialize startup, and the aliasing after it is unchanged.
                let _t_wave = std::time::Instant::now();
                let ladder_built = match ladder_join.join() {
                    Ok(v) => v,
                    // A panicked fan-out thread re-panics HERE with its own payload —
                    // the original message and location, not a replacement string.
                    Err(p) => std::panic::resume_unwind(p),
                };
                let _t_ladder_join = _t_wave.elapsed();
                let (prefix_jobs, prefix_built_sessions) = match prefix_join.join() {
                    Ok(v) => v,
                    Err(p) => std::panic::resume_unwind(p),
                };
                let _t_prefix_join = _t_wave.elapsed();
                let (decode_jobs, decode_built_sessions) = match decode_join.join() {
                    Ok(v) => v,
                    Err(p) => std::panic::resume_unwind(p),
                };
                let _t_joins = _t_wave.elapsed();
                let (ladder_prepared, prefix_prepared, decode_prepared) =
                    std::thread::scope(|scope| {
                        fn joined<R>(hs: Vec<std::thread::ScopedJoinHandle<'_, R>>) -> Vec<R> {
                            hs.into_iter()
                                .map(|h| match h.join() {
                                    Ok(r) => r,
                                    Err(p) => std::panic::resume_unwind(p),
                                })
                                .collect()
                        }
                        // One thread per session, all three families at once — the wave's
                        // concurrency is its SESSION count, the width a one-card boot already
                        // rides, and each session's ranks prepare in rank order on its own
                        // thread (`prepare_in_rank_order`) so the thread count stays there:
                        // fanned per rank, tp/8's wave was 264 prepare threads on one host
                        // driver path and paid 3755 ms for ~a tenth of that in device work.
                        let hl: Vec<_> = ladder_built
                            .into_iter()
                            .map(|(rm, built)| {
                                scope.spawn(move || {
                                    (
                                        rm,
                                        built.and_then(|mut rs| {
                                            rs.prepare_in_rank_order()?;
                                            Ok(rs)
                                        }),
                                    )
                                })
                            })
                            .collect();
                        let hp =
                            prefix_jobs
                                .as_ref()
                                .zip(prefix_built_sessions)
                                .map(|(job, built)| {
                                    scope.spawn(move || {
                                        built.and_then(|mut ps| {
                                            ps.prepare_in_rank_order().map_err(|e| {
                                        (job.pmq, format!(
                                            "prefix-capable prefill (w={}, s={}) session prepare \
                                             failed: {e} — every rung the bake shipped must load",
                                            job.pmq, job.seqs
                                        ))
                                    })?;
                                            Ok(ps)
                                        })
                                    })
                                });
                        let hd: Vec<_> = decode_jobs
                            .iter()
                            .zip(decode_built_sessions)
                            .map(|(job, built)| {
                                scope.spawn(move || {
                                    built.and_then(|mut ds| {
                                        ds.prepare_in_rank_order().map_err(|e| {
                                        (job.rn, format!(
                                            "decode batch rung seqs={} FAILED to prepare ({e}) — \
                                             every rung the bake shipped must load",
                                            job.rn
                                        ))
                                    })?;
                                        Ok(ds)
                                    })
                                })
                            })
                            .collect();
                        (
                            joined(hl),
                            hp.map(|h| match h.join() {
                                Ok(r) => r,
                                Err(p) => std::panic::resume_unwind(p),
                            }),
                            joined(hd),
                        )
                    });
                let _t_all = _t_wave.elapsed();
                info!(
                    "[spyre-worker] sendnn: ladder device half: {} session(s) prepared in {:.0} ms \
                     (joins: ladder {:.0} / prefix {:.0} / decode {:.0} + prepare scope {:.0} ms — \
                     join time past zero is host halves that outran the owner's window)",
                    ladder_prepared.len() + prefix_prepared.len() + decode_prepared.len(),
                    _t_all.as_secs_f64() * 1e3,
                    _t_ladder_join.as_secs_f64() * 1e3,
                    _t_prefix_join.as_secs_f64() * 1e3,
                    _t_joins.as_secs_f64() * 1e3,
                    (_t_all - _t_joins).as_secs_f64() * 1e3,
                );
                // ADOPTION: alias each onto the decode session's regions. The alias is
                // host work on the BORROWER's own segment table (pointer swaps) plus, when
                // the layout spilled a weight tail, that borrower's own device copy — the
                // owner is only ever READ here — so the rungs adopt in parallel, one thread
                // per session, the same width the prepare wave above already rode. The
                // refusals are still reported in ladder order on this thread: every thread
                // returns its failure as a value, and the walk below panics on the first
                // one in rung order, byte-identical to the serial loop it replaces.
                let ladder_adopted: Vec<(
                    &'static scratchy_target_spyre::manifest::PromptChunkRung,
                    Result<SuperDscSession<R>, String>,
                )> = std::thread::scope(|scope| {
                    let handles: Vec<_> = ladder_prepared
                        .into_iter()
                        .map(|(rm, built)| {
                            let ss = &ss;
                            let spill = &spill_images;
                            scope.spawn(move || {
                                (
                                    rm,
                                    built
                                        .map_err(|e| {
                                            format!(
                                                "create failed: {e} — every rung the bake \
                                                     shipped must load"
                                            )
                                        })
                                        .and_then(|mut rs| {
                                            adopt_from_owner(&mut rs, ss, spill)
                                                .map_err(|e| {
                                                    format!(
                                                        "{e} — every rung the bake \
                                                             shipped must load"
                                                    )
                                                })
                                                .map(|()| rs)
                                        }),
                                )
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(r) => r,
                            Err(p) => std::panic::resume_unwind(p),
                        })
                        .collect()
                });
                for (rm, adopted) in ladder_adopted {
                    match adopted {
                        Ok(rs) => {
                            _n_ladder += 1;
                            prefill_ladder.push((rm, rs));
                        }
                        Err(msg) => panic!("prefill ladder rung m={}: {msg}", rm.width.get()),
                    }
                }
                // The ANCHOR is `prefill_ss` itself — built and aliased above, never on the
                // background thread, because its allocation is what places decode's weight region;
                // it joins the first-chunk family beside these rungs below.
                prefill_ladder.sort_by_key(|(r, _)| r.width);
                debug!(
                    "[timing] prefill ladder: {} rung(s) ready in {:.2}s wall — host halves built on \
                     background threads while the owner session built, device halves in the wave \
                     after it",
                    _n_ladder,
                    _t_ladder.elapsed().as_secs_f64(),
                );
                info!(
                    "[spyre-worker] sendnn: PREFILL ladder = {:?} (chunk runs on the smallest rung \
                     that holds it; ceiling {} rows/chunk)",
                    std::iter::once(anchor.width.get())
                        .chain(prefill_ladder.iter().map(|(r, _)| r.width.get()))
                        .collect::<Vec<_>>(),
                    prefill_ladder
                        .last()
                        .map_or(anchor.width.get(), |(r, _)| r.width.get()),
                );
                // ── PREFIX-CAPABLE PREFILL LADDER ── the adoption. The fan-out was spawned with
                // the prefill ladder's, before the owner (host halves only); its prepare ran in
                // the wave above. The adoption runs one thread per session, reading the owner
                // only; refusals and "ready" logs land in ladder order on this thread. Each
                // thread hands back the rung's OWN JOB beside its session — the job already
                // states the rung's identity (width, sequence count, bundle, wiring cell), so
                // the adoption never re-states those facts as a second tuple.
                let prefix_adopted: NonEmpty<(PrefixRungJob, Result<SuperDscSession<R>, String>)> =
                    std::thread::scope(|scope| {
                        let handles = prefix_jobs
                            .zip(prefix_prepared)
                            .map(|(job, built)| {
                                let ss = &ss;
                                let spill = &spill_images;
                                let pmq = job.pmq;
                                let seqs = job.seqs;
                                scope.spawn(move || {
                                    (
                                        job,
                                        built.map_err(|(_, m)| m).and_then(|mut ps| {
                                            adopt_from_owner(&mut ps, ss, spill)
                                                .map_err(|e| {
                                                    format!(
                                                        "prefix-capable prefill (w={pmq}, s={seqs}): \
                                                         {e} — every rung the bake shipped must load"
                                                    )
                                                })
                                                .map(|()| ps)
                                        }),
                                    )
                                })
                            });
                        handles.map(|h| match h.join() {
                            Ok(r) => r,
                            Err(p) => std::panic::resume_unwind(p),
                        })
                    });
                // ⭐ A PROMPT-CHUNK RUNG, minted once: its manifest width as the rung's own
                // `RungWidth`, its session, and the meta of the wiring cell the session was built
                // from. Every row reaching here is a prompt-chunk rung of `PromptLadders`.
                let chunk_rung = |width: ktir_superdsc::sdsc_abstract::RungWidth,
                                  wiring: &'static scratchy_target_spyre::wiring::Wiring,
                                  sess: SuperDscSession<R>|
                 -> ExecutorResult<ChunkRung<R>> {
                    Ok(ChunkRung {
                        width,
                        meta: mk_meta(wiring_to_parsed(wiring)?, 0, wiring),
                        sess,
                    })
                };
                let ready = |job: &PrefixRungJob, adopted: Result<SuperDscSession<R>, String>| {
                    let ps = adopted.unwrap_or_else(|m| panic!("{m}"));
                    info!(
                        "[spyre-worker] sendnn: prefix-capable prefill session ready (w={}, s={}, \
                         bundle {}) — a lone continuation chunk runs on the smallest solo rung \
                         that holds it, a wave of tails on the smallest packed product that holds \
                         them",
                        job.pmq, job.seqs, job.rcode.fp
                    );
                    ps
                };
                // ⭐ THE CONTINUATION FAMILY'S NARROWEST IS THE LIST'S FIRST, BY TYPE — the job built
                // from `PromptLadders::continuation`'s own narrowest; the rest are its wider solo
                // rungs and the packed ones.
                let NonEmpty {
                    first: (narrowest_job, narrowest_adopted),
                    rest: prefix_rest,
                } = prefix_adopted;
                let narrowest_ps = ready(&narrowest_job, narrowest_adopted);
                let mut continuation_wider: Vec<ChunkRung<R>> = Vec::new();
                let mut prefix_built: Vec<PrefixRungBuilt<R>> = Vec::new();
                for (job, adopted) in prefix_rest {
                    let ps = ready(&job, adopted);
                    if job.seqs == 1 {
                        continuation_wider.push(chunk_rung(job.rung.width, job.wiring, ps)?);
                    } else {
                        // ⭐ THE RUNG'S OWN META, minted from the same wiring cell its consts
                        // staged — the wave front's launch reads it, never a representative's.
                        prefix_built.push(PrefixRungBuilt {
                            width: job.pmq as usize,
                            seqs: job.seqs as usize,
                            meta: mk_meta(wiring_to_parsed(job.wiring)?, 0, job.wiring),
                            sess: ps,
                        });
                    }
                }
                let packed = PrefixLadder::of_built(prefix_built);
                // ⭐ BOTH FAMILIES, NEVER EMPTY BY TYPE — the first-chunk family is the anchor and the
                // ladder's wider rungs, the continuation family its narrowest and its wider ones.
                let chunks = ChunkLadder {
                    first: ChunkFamily::of_built(NonEmpty {
                        first: chunk_rung(anchor.width, &anchor.wiring, prefill_ss)?,
                        rest: prefill_ladder
                            .into_iter()
                            .map(|(rung, sess)| chunk_rung(rung.width, &rung.wiring, sess))
                            .collect::<ExecutorResult<Vec<ChunkRung<R>>>>()?,
                    }),
                    continuation: ChunkFamily::of_built(NonEmpty {
                        first: chunk_rung(
                            narrowest_job.rung.width,
                            narrowest_job.wiring,
                            narrowest_ps,
                        )?,
                        rest: continuation_wider,
                    }),
                };
                info!(
                    "[spyre-worker] sendnn: CHUNK ladder — first {:?}, continuation {:?}, packed {:?} \
                     (a chunk runs on the smallest rung of its reach that holds the rows it has \
                     left; a wave of k tails on the smallest packed product holding its widest \
                     tail and k)",
                    chunks.first.widths(),
                    chunks.continuation.widths(),
                    packed.pairs(),
                );
                // ── DECODE BATCH LADDER: one session per baked request count ──
                // Same construction as the prefill ladder: each rung aliases the decode session's
                // weights and page pool, so a rung costs its programs and its activations, never
                // another copy of the model. A rung that fails to load is a LOAD ERROR — every
                // rung the bake shipped must load, so a binary whose batch decode silently runs
                // elsewhere can never serve.
                let mut decode_ladder: Vec<DecodeRung<R>> = Vec::new();
                // The jobs and their fan-out were spawned with the prefill ladder's, before the
                // owner (see `decode_join` above); their prepare ran in the wave above, and the
                // adoption below runs one thread per session, reading the owner only —
                // refusals and "ready" logs land in ladder order on this thread.
                let decode_adopted: Vec<DecodeRungAdopted<R>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = decode_jobs
                        .into_iter()
                        .zip(decode_prepared)
                        .map(|(job, built)| {
                            let ss = &ss;
                            let spill = &spill_images;
                            let rn = job.rn;
                            let rung_width = job.rung_width;
                            let logits = job.logits;
                            scope.spawn(move || {
                                DecodeRungAdopted {
                                    rn,
                                    logits,
                                    rung: built.map_err(|(_, m)| m).and_then(|mut rs| {
                                        adopt_from_owner(&mut rs, ss, spill)
                                            .map_err(|e| {
                                                format!(
                                                    "decode batch rung seqs={rn}: {e} — \
                                                         every rung the bake shipped must load"
                                                )
                                            })
                                            .map(|()| DecodeRung {
                                                seqs: rung_width,
                                                // ⛔ NO `swept` AND NO `gathers_kv` HERE ANY
                                                // MORE — both are per-BODY and this is
                                                // per-bundle; see `DecodeRung`. The launch
                                                // asks `sess.step_body(start)`, which is the
                                                // selector itself. And no `logits` — the
                                                // geometry's only runtime reader was the host
                                                // readback the submit/collect split deleted;
                                                // the load-time refusal above is what stays.
                                                sess: rs,
                                            })
                                    }),
                                }
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(r) => r,
                            Err(p) => std::panic::resume_unwind(p),
                        })
                        .collect()
                });
                for adopted in decode_adopted {
                    let DecodeRungAdopted { rn, logits, rung } = adopted;
                    let rung = rung.unwrap_or_else(|m| panic!("{m}"));
                    info!(
                        "[spyre-worker] sendnn: decode batch rung seqs={} ready \
                         (logits [{}, {}])",
                        rn, logits.rows, logits.width
                    );
                    decode_ladder.push(rung);
                }
                decode_ladder.sort_by_key(|r| r.seqs);
                // ⭐ NO SESSION HOLDS A STEP'S HOST BYTES. Every session's steps pack into the
                // world's one step stage (`stage` below, two slots taken in turn, each pinned on
                // every card), so its pages fault at the first steps that write them and every
                // later step reuses them; the load faults nothing per session for a request's
                // binds.
                // ⭐ THE ACTIVATION SHADOWS' PAGES FAULT AT THE WRITE THAT FIRST TOUCHES THEM. The
                // load faults only what it wrote (the staging walks, the keyed binds); a request's
                // first bind faults its own pages at its own moment, and only those. The eager door
                // that used to live here (#673) faulted every chunk session's WHOLE shadow at load —
                // born at 18-38 ms over 115-160 MB, but the ladder's reservations grew ~12x and
                // rank with the world: measured 2026-11-12 on nickm5, 1.3 GB / 642 ms at k=1 and
                // 10.9 GB / 3.5 s at tp/8, 86% of it per-request bind space no load-time write ever
                // touches — and the host fault path is SERIALIZED at ~2 GB/s no matter the thread
                // count (a 36-thread fault of 10 GB ran at the same 1.5 GB/s one thread does), so
                // the bytes cannot be faulted faster, only fewer. A first ~1k request binds ~3-5 MB
                // per session — milliseconds of demand faults — against seconds of every boot and
                // 10.9 GB of RSS the door cost at tp/8.
                let stage = crate::card::types::StepStage {
                    slots: scratchy_target_spyre_card::step_stage::StepStage::new(cards)
                        .map_err(|e| werr(format!("the step stage: pinning its slots: {e}")))?,
                    scratch: crate::card::forward::LaunchScratch::default(),
                };
                let sb = SuperDscBundle::<R> {
                    decode: ss,
                    decode_rungs: decode_ladder,
                    chunks,
                    packed,
                    stage,
                };
                SendnnSession::SuperDsc(sb)
            } else {
                // ⛔ NOT A SUPERDSC BUNDLE. The sengraph offline_decoder path that used to run these
                // is deleted, so a bundle without the `SUPERDSC_BUNDLE:` sentinel has nothing to
                // run it — say so at LOAD, where the fingerprint and the bake log are still in
                // hand, rather than at the first forward.
                return Err(werr(
                    "sendnn: this bundle is not a SuperDSC bundle (no SUPERDSC_BUNDLE: sentinel on \
                     the decode slot). The sengraph offline_decoder runtime has been removed; \
                     every spyre bake emits the SuperDSC bundle.",
                ));
            }
        };
        // KTIR program routing (prefill=0, decode=1). sendnn routes per group inside
        // forward; keep these for the BundleMeta (decode/prefill phase index).
        #[cfg(feature = "spyre-hw")]
        let decode_prog_base = 1usize;

        // Model-level dims (identical across cap buckets) from the first decode parse.
        let hidden = dparsed.hidden;
        // head_dim from the HF config (cos sources are now full rope width).
        let head_dim = hf_config
            .head_dim()
            .ok_or_else(|| werr("config missing head_dim / num_attention_heads"))?;
        let kv_dim = dparsed.kv_dim; // the info! below prints it
        let vocab = dparsed.vocab;
        // ⭐ ROPE θ FROM THE BAKE.
        //
        // The old comment argued the `unwrap_or(1e4)` was safe because it is
        // HF's spec default and "never fires for any config that carries
        // rope_theta". True, and beside the point: the risk was never a missing
        // field, it was TWO SOURCES. The rotary tables the bundle was lowered
        // with came from the compiler's bounds; re-reading config.json here
        // makes a second answer that can differ (a re-quantized checkpoint, an
        // edited config) with nothing comparing them. Baked, there is one.
        //
        // I hit this exact bug from the other side while baking the wiring: a
        // `bounds`-only lookup missed θ (it is a FLOAT, so it lives in
        // `scalars`) and the `unwrap_or(1e4)` silently emitted θ=10000 for
        // llama-3.2, whose real θ is 500000. Fluent, subtly-wrong output.
        let rope_theta = wirings.decode.geometry.rope_theta();

        #[cfg(feature = "spyre-hw")]
        let (decode, prefill) = {
            let decode = DecodeBuckets::of(
                mk_meta(dparsed_owned, decode_prog_base, &wirings.decode),
                [],
            );
            // ⭐ ON A CARD EVERY PROMPT-CHUNK META LIVES ON ITS CHUNK RUNG, beside the session it
            // was built for ([`ChunkLadder`]); the per-forward prompt list is the emulator's.
            drop(pparsed);
            (decode, Vec::<BundleMeta>::new())
        };
        // ⭐ ONE META PER RUNG, each at its rung's own walk: the wiring is the graph's (every rung
        // binds the same tensors), and the walk is the rung's (`PagedStep::walk`, which sizes the
        // step's page table and mask stack and bounds the positions it may run).
        #[cfg(not(feature = "spyre-hw"))]
        let (decode, prefill) = {
            drop(dparsed_owned);
            drop(pparsed);
            let at_walk = |mut meta: BundleMeta, rung: &EmuRung| {
                // ⭐ EACH CLASS AT ITS RUNG'S BAKED WALK — `RungBody::walk`, the walk the bake
                // minted for the class's step (`PagedStep::staged_walk`), one record per class in
                // the wiring's class order (`rung_bodies` states the order and the count at the
                // bake). Nothing here derives a walk.
                if let Some(bodies) = rung.bodies {
                    for (p, b) in meta.paged.iter_mut().zip(bodies) {
                        *p = p.at_walk(b.walk);
                    }
                }
                meta
            };
            let decode_meta = |j: usize, rung: &EmuRung| -> ExecutorResult<BundleMeta> {
                Ok(at_walk(
                    mk_meta(
                        wiring_to_parsed(&wirings.decode)?,
                        prefill_rungs.len() + j,
                        &wirings.decode,
                    ),
                    rung,
                ))
            };
            let decode = DecodeBuckets::of(
                decode_meta(0, &decode_first)?,
                decode_wider
                    .iter()
                    .enumerate()
                    .map(|(j, rung)| decode_meta(j + 1, rung))
                    .collect::<ExecutorResult<Vec<BundleMeta>>>()?,
            );
            let prefill = match wirings.prefill.as_ref() {
                Some(pw) => prefill_rungs
                    .iter()
                    .enumerate()
                    .map(|(i, rung)| Ok(at_walk(mk_meta(wiring_to_parsed(pw)?, i, pw), rung)))
                    .collect::<ExecutorResult<Vec<BundleMeta>>>()?,
                None => Vec::new(),
            };
            (decode, prefill)
        };
        let reaches = |metas: &mut dyn Iterator<Item = &BundleMeta>| -> Vec<usize> {
            metas.map(|b| b.reach()).collect()
        };
        info!(
            "[spyre-worker] arch {arch} via try_load (decode m={}) prefill={} | {} layers, \
             hidden {hidden}, head_dim {head_dim}, kv_dim {kv_dim}, vocab {vocab}, \
             decode reaches {:?}, prefill reaches {:?}, theta {rope_theta}",
            decode.narrowest().m_cap,
            prefill
                .first()
                .map_or_else(|| "none".to_string(), |p| format!("m={}", p.m_cap)),
            decode.narrowest().layers.len(),
            reaches(&mut decode.iter()),
            reaches(&mut prefill.iter()),
        );

        Ok(Loaded {
            model_dir,
            hf_config,
            embed_table,
            hidden,
            vocab,
            session,
            decode,
            prefill,
            pool: wirings.pool,
            served_context: served_context_v,
            #[cfg(feature = "spyre-hw")]
            world_cpus: world_cpus_v,
            #[cfg(feature = "spyre-hw")]
            _serve_span: serve_span_v
                .expect("the hw load path sets the serve span with the runtimes"),
            #[cfg(not(feature = "spyre-hw"))]
            _role: std::marker::PhantomData,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests — the ScalarMul weight fold's runtime half
// ---------------------------------------------------------------------------

#[cfg(test)]
mod weight_scale_fold_tests {
    use super::*;

    /// One staged weight as `stage_bound_weights` shapes them: `(id, bytes, dtype, dims)`.
    /// The element values go through the SAME one-rounding encode the load path produces
    /// (`f32 → dtype` once), so the test asserts the multiply's effect, not encoding drift.
    fn staged(id: usize, dt: SDType, vals: &[f32]) -> StagedWeight {
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| match dt {
                SDType::F16 => half::f16::from_f32(*v).to_le_bytes().to_vec(),
                SDType::BF16 => half::bf16::from_f32(*v).to_le_bytes().to_vec(),
                SDType::F32 => v.to_le_bytes().to_vec(),
                _ => panic!("test helper stages float payloads only"),
            })
            .collect();
        let dims = vec![1, vals.len()];
        (id, HostBytes::Owned(bytes), dt, dims)
    }

    /// Decode staged bytes back to f32 (the payload already narrowed; widen for comparison).
    fn decoded(dt: SDType, bytes: &[u8]) -> Vec<f32> {
        match dt {
            SDType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            SDType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            SDType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            _ => panic!("test helper decodes float payloads only"),
        }
    }

    /// The multiply is one f32 round-trip per element, on EVERY float payload the load can
    /// stage, and touches NOTHING but the fold targets: granite's 0.22 over f16 (the card's
    /// post-narrowing bytes), bf16, and f32, with an un-named neighbor keeping its bytes.
    #[test]
    fn scales_every_float_payload_with_one_rounding_and_spares_the_unnamed() {
        let vals = [2.0f32, -0.5, 3.25];
        let mut weights = vec![
            staged(0, SDType::F16, &[7.0, 8.0]), // not a fold target
            staged(1, SDType::F16, &vals),
            staged(2, SDType::BF16, &vals),
            staged(3, SDType::F32, &vals),
        ];
        let folds: Vec<(u32, f32)> = [(1u32, 0.22f32), (2, 0.22), (3, 0.22)].to_vec();
        apply_weight_scale_folds(&mut weights, &folds).expect("float payloads fold");
        for (id, dt) in [(1usize, SDType::F16), (2, SDType::BF16), (3, SDType::F32)] {
            let (_, bytes, sdt, _) = &weights[id];
            assert_eq!(*sdt, dt);
            // The pinned discipline: `from_f32(widen(x) * s)` — ONE narrowing, in f32. A
            // fold that instead scaled in the NARROW dtype (or double-rounded) differs in
            // the last bit somewhere across these values and fails here.
            let want: Vec<f32> = vals
                .iter()
                .map(|v| match dt {
                    SDType::F16 => half::f16::from_f32(v * 0.22).to_f32(),
                    SDType::BF16 => half::bf16::from_f32(v * 0.22).to_f32(),
                    _ => v * 0.22,
                })
                .collect();
            assert_eq!(
                decoded(dt, bytes.as_slice()),
                want,
                "t{id} ({dt:?}) kept one rounding"
            );
        }
        let (_, bytes, _, _) = &weights[0];
        assert_eq!(
            decoded(SDType::F16, bytes.as_slice()),
            vec![7.0, 8.0],
            "a tensor no fold names keeps its staged bytes"
        );
    }

    /// A fold naming a tensor the binding did not stage is a wiring↔recognition desync —
    /// refused with the tid in the message, never silently skipped.
    #[test]
    fn refuses_a_fold_naming_an_unstaged_tensor() {
        let mut weights = vec![staged(1, SDType::F16, &[1.0])];
        let err = apply_weight_scale_folds(&mut weights, &[(7u32, 2.0)])
            .expect_err("unstaged fold target");
        assert!(
            err.to_string().contains("t7"),
            "the refusal names the tid: {err}"
        );
        // The staged tensor is untouched — a refusal leaves the bytes alone.
        assert_eq!(decoded(SDType::F16, weights[0].1.as_slice()), vec![1.0]);
    }

    /// An fp8 payload is a requantize, not a scale — the recognition refuses fp8 fold targets
    /// at BUILD time, so an fp8 fold reaching the runtime half can only be a desync. Refused.
    #[test]
    fn refuses_an_fp8_fold_target_as_a_desync() {
        let mut weights = vec![(
            1usize,
            HostBytes::Owned(vec![0u8; 4]),
            SDType::Fp8E4m3,
            vec![1, 4],
        )];
        let err =
            apply_weight_scale_folds(&mut weights, &[(1u32, 2.0)]).expect_err("fp8 fold target");
        assert!(
            err.to_string().contains("desynced"),
            "the refusal says what reaching here means: {err}"
        );
    }
}

#[cfg(test)]
mod weight_tail_tests {
    use scratchy_target_spyre::bundle_code::{WeightTail, bundle, registered_fps};
    /// The one-rank world every model bakes.
    type Alone = scratchy_target_spyre::bundle_code::collective::TpWorld<1>;

    #[test]
    fn every_baked_bundle_keeps_its_weight_tail_in_the_weight_segment() {
        let fps = registered_fps::<Alone>();
        assert!(
            !fps.is_empty(),
            "the build scope names a model, so this binary carries its bundles"
        );
        for fp in fps {
            let code = bundle::<Alone>(fp).expect("a registered fingerprint resolves");
            assert_eq!(
                code.layout.weight_tail,
                WeightTail::InPlace,
                "bundle {fp} spilled its weight tail: its weight set no longer fits one device \
                 region (segment bytes {:?})",
                code.layout.segment_bytes,
            );
        }
    }
}
