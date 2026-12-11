// SPDX-License-Identifier: Apache-2.0
//! IBM Spyre (KTIR) backend target for scratchy — a peer of every other
//! target crate.
//!
//! The Spyre AIU executes per-bundle KTIR; there is no GPU device memory, and
//! the hardware-free path runs the same KTIR on the
//! `ktir-emulator` emulator. So the platform-specific seam the rest of scratchy needs
//! from a target — "allocate device memory and put these host bytes on it" — is,
//! for Spyre, a host malloc + memcpy. [`SpyreAllocator`] provides that as the
//! host impl of [`scratchy_tensors::DeviceAllocator`], so `GpuWeights` loads
//! weights through the exact same disk→host pipeline the GPU target uses, with no GPU
//! toolchain pulled in.

pub mod allocator;
/// The KTIR types the emitted programs are made of. Re-exported because the `#[forward]` macro
/// renders those programs as const tokens naming THIS crate's path — the same reason `bundle_code`
/// is re-exported, so a consumer needs no direct dependency on the IR crate to hold a program.
pub use ktir_core as ktir;
/// ⭐ THE BAKED SuperDSC BUNDLE — `scratchy-spyre-bundle`, re-exported here so ONE path names it.
///
/// The `#[forward]` macro emits against this path
/// (`::scratchy_target_spyre::bundle_code::BundleCode { … }`), so its tokens depend on the target crate
/// rather than on where the types happen to live.
pub use scratchy_spyre_bundle as bundle_code;
/// dxp's compiled groups, kept across builds under a key that names the compiler as well as the input.
/// Where a launched op reads and writes KV: the shim launch loop's per-op, per-page offset
/// arithmetic, lifted out of C++. No SDK dependency and no feature gate — it is arithmetic, so it
/// builds and is tested on any host, including one with no Spyre toolchain.
pub mod fold_plan;
pub mod ir;
/// THE MODEL-GEOMETRY DOOR — all that is left of KTIR → SuperDSC on this side, and it is NOT the
/// lowering. `lower()`'s name-keyed dispatch (our naming convention, so ours to read), the two arms
/// that monomorphise a model's head geometry — whose match arms `scratchy-subtile`'s `build.rs`
/// generates from the configs in scope, i.e. OUR model inventory — the two orphan-rule newtypes those
/// arms need. Everything else — the emitter, the assemblers, main's eight
/// `lower_*_node` bodies, the fp8 W8A8 descriptors — is `ktir_superdsc::emit`.
///
/// ⛔ IT WAS CALLED `lower_ktir_to_superdsc`, THE SAME NAME AS THE CRATE MODULE THAT HOLDS THE ACTUAL
/// LOWERING, so the tree had two files by that name and this one read as though the lowering lived
/// here. It does not, and none of what is here can move: an arm set generated from the consumer's
/// configs cannot live in a leaf crate, and it cannot arrive as data either, because the point is that
/// the values become `const` parameters.
pub mod ktir_superdsc_door;
/// SubtileIR → KTIR: the producer half. One KTIR program per node, and no descriptors.
pub mod lower_subtile_tape_to_ktir;
pub mod lower_subtile_tape_to_superdsc;
mod op_abi;
/// The receive-window cut of every collective of a graph, by its seat in the graph's launch tape.
pub mod window_cuts;
// ⚠️ TEMPORARY bake-time instrumentation — strip with its call sites before landing.
mod pc;
pub mod superdsc_bake;
/// Spyre's half of tensor parallelism: the world and split granule the shared analysis takes as
/// input, and the ring schedule its collectives run as.
pub mod tp_plan;
/// Path shims kept from `scratchy-subtile`'s lib so the moved lowering
/// keeps its existing `crate::…` references: the modules themselves
/// live under `ir::island` / `ir::bridge`.
pub mod tile_op {
    pub use crate::ir::island::tile_op::*;
    pub use crate::ir::island::tiled_op::TiledOp;
}
pub mod subtile_tape_to_tile_ir {
    pub use crate::ir::bridge::subtile_tape_tile_op::*;
}
/// The boot's read plan: every rank's walks of every weight, the source cut into windows each
/// read once.
pub mod boot_plan;
/// The boot reader: the plan's windows read once each, past the page cache, into host windows
/// every card's boot stream walks.
pub mod boot_read;
/// One rank's device bytes of one weight read straight from the checkpoint: the slice law, the
/// pads, the narrowing and fold, and the retile, composed into one walk.
pub mod boot_walk;
/// ⭐ A LOAD-TIME CONSTANT'S BYTES AS THE BAKE DERIVED THEM — interned rows and their runs, a
/// `static` a session copies instead of deriving the bytes at boot.
pub mod const_image;
/// THE FORWARD TAPE — one decode step as ordered steps rather than a function
/// body: which host kernels run, what each fills, and where the single device
/// launch sits. The LAUNCHER is the worker's (it owns the session).
pub mod forward_tape;
/// ⭐ THE ONE HOST MAPPING TYPE — page-aligned, born zero, its pages returned at
/// drop. The card's staging shadows and the load's boot-wave weight carriers are
/// the same law: bytes whose scope is their use, leaving with the value.
pub mod host_buf;
pub mod manifest;
pub mod paged_step;
pub mod routed_block;
/// The compiler record a spliced kernel's staged buffers are generated from.
pub use triton_ktir;
/// ⭐ THE POOL-PAGES LAW — how many pages of KV pool a card's budget holds: the budget over
/// the session's residency (fixed bytes plus bytes per page), floored at the model's own
/// context pages. The ONE formula a pool is sized by.
pub mod pool_pages;
/// Bundle execution on the `ktir_emulator` emulator — behind the `runner` feature
/// (it links the emulator). Emit/weight-load paths use [`manifest`] alone.
#[cfg(feature = "spyre-emu")]
pub mod runner;
/// IEEE-fp16 ⟷ SEN169 (DLF16) device-format conversion + the device-tile weight staging walk —
/// ported verbatim from the shim's C++ (which now calls these via `extern "C"`, same link unit).
/// Pure bit arithmetic: no SDK dependency, no feature gate, tested on any host.
pub mod sen_convert;
pub mod stage_weight;
/// The per-model launch wiring as spyre's OWN types, emitted by `#[forward]`
/// as a `static` — the typed replacement for parsing `manifest.json` at load.
pub mod wiring;
pub use allocator::{HostBytes, SpyreAllocator};
/// A loaded model as spyre runs it (`SpyreWeights`), and the registry its loaders live in.
pub mod model;
#[cfg(feature = "boot-traversal")]
pub use model::BootBinding;
pub use model::{BoundWeight, SpyreArchRegistration, SpyreWeights, StagedSource, try_load};

// ── `__gpu` facade for the `#[forward]` macro's spyre path ──
//
// The macro aliases `crate::__gpu` to this crate under `-Fspyre` (the way it
// aliases to every other target's crate under that target) and emits `crate::__gpu::…` for
// the neutral surface its per-arch `Weights::load` / `fingerprint_matches` name.
// We re-export the neutral pieces (NEVER another `targets/` crate — only the
// cfg-free `scratchy-layers` / `scratchy-tensors` leaves):
//   - `weights::GpuWeights<A = SpyreAllocator>` is a defaulted alias, so `crate::__gpu::weights::GpuWeights` resolves with no `<A>`;
//   - `LoadStream` (= `()` host) for the load signatures;
//   - `BackendAllocator` = the host `SpyreAllocator`.
pub use scratchy_tensors::LoadStream;
/// The active backend allocator under `-Fspyre` — the host `SpyreAllocator`.
pub type BackendAllocator = SpyreAllocator;
pub mod weights {
    /// `GpuWeights` defaulted to the host `SpyreAllocator`.
    pub type GpuWeights<A = crate::SpyreAllocator> = scratchy_layers::weights::GpuWeights<A>;
}

// ── `crate::__gpu::…` loader surface ──
//
// The `#[forward]` macro emits one `Weights` struct + one `Weights::load` body,
// the same for every target, written entirely against `crate::__gpu::…`. spyre
// supplies that surface the same way every other target crate does: the layer
// TYPES come from the neutral `scratchy-layers` / `scratchy-quantizations` /
// `scratchy-tensors` leaves; the LOADER `*Ops` traits + `load_layered_*` free fns
// are spyre's own (host, allocator-generic — no GPU kernels), living in the
// modules below. No backend is special-cased in the macro.
pub use scratchy_tensors::{DType, GpuTensor, OwnedTensor, dtype, tensor};
pub mod layers;
pub mod layers_moe;
pub mod layers_quant;
pub mod loaders;
pub mod rotary;
/// The loader `*Ops` extension traits, one glob for the emitted `Weights::load` to open, so its
/// path-syntax `Embedding::load(...)`, `LinearLayer::load_dense(...)`, … calls resolve.
pub mod load_ops {
    pub use crate::layers::{
        EmbeddingOps as _, GatedDeltaNetOps as _, LayerNormOps as _, LinearLayerOps as _,
        RmsNormOps as _,
    };
    pub use crate::layers_moe::{
        DeepSeekV2Fp8BlockMoEOps as _, DeepSeekV2GgmlMoEOps as _, DeepSeekV2MoEOps as _,
        FusedMoEOps as _, Gemma4RouterOps as _, SharedFusedMoEOps as _, SwitchGluExpertsOps as _,
    };
    pub use crate::layers_quant::{
        AffineQuantEmbeddingOps as _, Bnb4bitLoadOps as _, Fp8BlockLoadOps as _, Fp8LoadOps as _,
        MarlinLoadOps as _,
    };
}
// Re-export the `load_layered_*` free fns at the crate root so the macro's
// `crate::__gpu::load_layered_*` calls resolve (mirrors every other target's lib.rs).
pub use loaders::{
    load_layered_embedding, load_layered_fp8_linear, load_layered_layer_norm,
    load_layered_layer_norm_vision, load_layered_linear_affine_dequant_as_dense,
    load_layered_linear_affine_dequant_concat_as_dense, load_layered_linear_affine_quant,
    load_layered_linear_dense, load_layered_linear_dense_concat_packed,
    load_layered_linear_dense_vision, load_layered_linear_nvfp4_quant,
    load_layered_linear_nvfp4_quant_concat, load_layered_rms_norm, load_layered_rms_norm_vision,
};
