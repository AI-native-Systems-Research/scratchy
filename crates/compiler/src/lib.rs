// SPDX-License-Identifier: Apache-2.0
//! Runtime support types the `#[forward]`-emitted code depends on: most importantly
//! [`ForwardCtx`], the ambient-args bundle the emitted forward fn takes.
//!
//! The `#[forward]` / `#[vision_forward]` attribute macros live in
//! [`scratchy_forward_compiler_macro`] — consumer crates import them
//! directly:
//!
//! ```ignore
//! use scratchy_forward_compiler_macro::{forward, vision_forward};
//! ```
//!
//! scratchy-forward-compiler does NOT re-export the proc-macro crate: it is a build-time
//! dependency of scratchy-forward-compiler-macro itself, and a re-export would make the cycle
//! macro → forward → macro.

// `info` is the per-variant bucket view `scr model info` prints.
pub mod info;
pub use info::{BackboneDumpRegistration, BucketDump, VariantDump};

pub use scratchy_ir::{CanonicalParams, KvCacheScales, KvCodec, model_facts};
pub use scratchy_ir::{KvOffset, KvOffsets, RowsExtern};
// A compiled model's per-layer KV geometry (`ScratchyWeights::kv_layer_geometry`), as the macro
// path `::scratchy_forward_compiler::LayerKvGeometry` names it.
pub use scratchy_core_config::LayerKvGeometry;
// Device-runtime code that names the concrete `GpuWeights` / `GpuDevice` lives in the target
// crates, never here: re-exporting it would make the compiler depend UP on a target.

/// Build a `model.layers.<layer>.<suffix>` weight-name string. The
/// emitted `Weights::load_with` body fires one of these per layered
/// accessor, per layer, per canonical (~9 accessors × 32 layers ×
/// 57 canonicals on llama). Routing through a helper fn instead
/// of inlining `format!("model.layers.{}.{suffix}", layer)` keeps
/// the expanded source one line per call site (a fn call) instead
/// of five (the post-expansion `format!` →
/// `::alloc::__export::must_use({ ::alloc::fmt::format(...) })`
/// pipeline). Returns a `String` because
/// the loads (`GatedDeltaNetLayer::load`, a bare tensor's take) take `&str` and the
/// binding outlives the `&str` borrow.
#[inline]
pub fn layer_weight_path(layer: u32, suffix: &str) -> String {
    format!("model.layers.{layer}.{suffix}")
}

// The `<root>.<layer>.<suffix>` decoder + vision-tower path builders are pure
// `String` helpers in the universal leaf crate (scratchy-tensors), so the
// per-target layered loaders can name them without depending on this compiler
// crate. Re-exported here so every `scratchy_forward_compiler::…` reference
// (the codegen macro's emitted `::scratchy_forward_compiler::layer_weight_path_with_root`
// / `vision_block_weight_path`) keeps resolving unchanged.
pub use scratchy_tensors::{layer_weight_path_with_root, vision_block_weight_path};
// Allocator-erased weight-store handle the cross-arch registry fn-pointers
// take. Re-exported so the `#[forward]` macro's emitted `try_load` /
// `try_load_mm` closures name it as `::scratchy_forward_compiler::GpuWeightsHandle`
// — the arch crates dep this compiler crate but not `scratchy-tensors` directly.
pub use scratchy_tensors::GpuWeightsHandle;

/// Deterministic hash of a `serde_json::Value` for `HfFingerprint`
/// content discrimination. Canonicalizes object key order and
/// hashes numbers as f64 bits so manifest-time and runtime produce
/// the same output regardless of how the JSON was parsed.
///
/// Used to distinguish checkpoints whose `rope_scaling` has the same
/// `type` + `max_position_embeddings` but different `short_factor` /
/// `long_factor` vectors (Phi-3.5-mini vs Phi-3-mini-128k,
/// Phi-4-mini-instruct vs Phi-4-mini-reasoning). The macro's
/// `emit_fingerprint_check` bakes the manifest's hash as a `u64`
/// literal; the executor passes the live HF config's hash via
/// `HfFingerprint::rope_scaling_hash`.
pub fn hash_json_value(v: &serde_json::Value) -> u64 {
    use std::hash::{Hash, Hasher};
    fn recurse<H: Hasher>(v: &serde_json::Value, h: &mut H) {
        match v {
            serde_json::Value::Null => 0u8.hash(h),
            serde_json::Value::Bool(b) => {
                1u8.hash(h);
                b.hash(h);
            }
            serde_json::Value::Number(n) => {
                2u8.hash(h);
                // Canonicalize as f64 bits so `10000` vs `10000.0`
                // produce the same hash across JSON parsers.
                let f = n.as_f64().unwrap_or(0.0);
                f.to_bits().hash(h);
            }
            serde_json::Value::String(s) => {
                3u8.hash(h);
                s.hash(h);
            }
            serde_json::Value::Array(arr) => {
                4u8.hash(h);
                arr.len().hash(h);
                for v in arr {
                    recurse(v, h);
                }
            }
            serde_json::Value::Object(obj) => {
                5u8.hash(h);
                let mut keys: Vec<&String> = obj.keys().collect();
                keys.sort();
                keys.len().hash(h);
                for k in keys {
                    k.hash(h);
                    recurse(&obj[k], h);
                }
            }
        }
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    recurse(v, &mut h);
    h.finish()
}

// ── Cross-arch dispatcher ────────────────────────────────────────
//
// Every compiled arch emits an `impl ScratchyWeights for Weights`, its target's extension of it,
// and an `inventory::submit!` of its target's registration row, so `try_load` discovers every
// compiled arch without a hand-written central list.

mod dispatcher;

// The target-neutral contracts: the model facts every loaded model answers, and the pure-config
// `HfFingerprint` the per-variant sniff reads.
pub use dispatcher::{HfFingerprint, KvRow, LentWeight, ScratchyWeights};

// Device-runtime multimodal forward surface (`PixelInput` / `EmbedPatch` /
// `MultimodalForward`). The trait takes the neutral `ForwardDeviceHandle`
// (the per-arch `VisionWrapper` impl recovers the concrete device),
// so it carries no backend coupling and lives here next to the MM registry.
pub mod mm;
#[cfg(feature = "vision")]
pub use mm::MultimodalForward;
pub use mm::{EmbedPatch, PixelInput};

// Cross-arch load registry: the shared `ArchRegistration` row each target wraps and collects, the
// `try_load` walk over a target's registry, the `ArchFacts` every compiled arch states, and the
// MM sibling `ScratchyMmRegistration` / `try_load_mm` / `resolve_mm_metadata`. The fn-pointers
// name the allocator-erased `scratchy_tensors::GpuWeightsHandle` (`try_load` is generic over the
// concrete `GpuWeights<A>` and builds the handle), so the registry holds no backend allocator.
pub mod arch_registry;
pub use arch_registry::{
    ArchFacts, ArchLoad, ArchRegistration, ArchTryLoadFn, TargetRegistration, try_load,
};
pub mod heads;
pub use heads::{
    DFLASH2_BLOCK_LANES, HeadDrafting, HeadRegistration, PublishedDrafter, TargetShape,
    compiles_any_head, draft_head, head_of, heads_of,
};
// MM sibling names `scratchy-vision` (`MmMetadata`), so it's gated on the `vision` CAPABILITY.
#[cfg(feature = "vision")]
pub use arch_registry::{MmTryLoadFn, ScratchyMmRegistration, resolve_mm_metadata, try_load_mm};

/// Re-export `inventory` so the macro-emitted
/// `::scratchy_forward_compiler::inventory::submit!` block for
/// [`BackboneDumpRegistration`] (the neutral `scr model info` dump
/// registry that stays in this crate) resolves without the consuming crate
/// adding its own `inventory` dep.
pub use inventory;
