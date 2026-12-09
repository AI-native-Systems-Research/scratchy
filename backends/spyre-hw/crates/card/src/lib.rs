// SPDX-License-Identifier: Apache-2.0
//! THE CARD: what runs a baked bundle on a Spyre card — the typed card surface over flex-rs, the
//! resident SuperDSC executor, and the session the worker drives. Everything here needs the card's
//! runtime; nothing in `scratchy-target-spyre` depends on it, so the shared target (lowering, bake,
//! emulator) builds without it.

/// The bake's packed device images, decoded — the metal AOT precedent's load half. Compression runs
/// in the compiler at expansion; this is the door that turns a frame back into the bytes the card
/// receives.
pub mod baked_image;
/// Run a bundle this binary did not bake — see the module docs.
pub mod bundle_run;
/// #603 PR2 — one launch's compute CBs as data: the submit walk's arithmetic
/// single-sourced (`launch_site`), and the replay canvas as a type
/// (`WalkCanvas` — one constructor, from the walk's own enumeration).
pub(crate) mod cb_plan;
/// The BAT entry a send to `to` names — the peer's rank. Public for the transport probes
/// (the VF exchange example): a hand-built send states its destination through this ONE law,
/// never a second statement of "a rank is its entry".
pub use cb_plan::base_addr_entry;
/// The on-card alloc-census window (`alloc-census` feature): flex-rs's zero-alloc
/// proof instrument, framed around the serving loop's collected decode steps.
#[cfg(feature = "alloc-census")]
pub mod census;
/// One card's persistent host thread, and the fan-out that lends each rank's job to its card's.
pub mod host_thread;
/// One card opened alone and exercised once — the probe behind `spyre card info --probe`.
pub mod inspect;
/// The host side of every card transfer: a host buffer pinned on its cards and lent with its iova,
/// or the leading bytes of a page-aligned one.
pub mod pinned;
/// B9 — one session's device allocations as data: the enumeration prepare walks and the VF's
/// open sizes its regions from, one statement serving both roles.
pub mod plan;
/// The typed card surface over flex-rs: streams, device addresses, launches, and the card's
/// memory capacity — `Arc<RuntimeContext>`-backed handles, no C ABI. It links the SDK via
/// flex-rs's cxx-shim.
pub mod runtime;
/// The worker-facing session wrapper over [`superdsc_exec`] (f32 in, f32 logits out).
pub mod sdsc_runner;
/// One step's host inputs, packed once for the world and sent to every card from the same bytes.
pub mod step_stage;
/// The resident SuperDSC executor: allocate the bundle's program + weights + KV pool once, then
/// launch each per-op kernel against the shared resident segments. The `--target sendnn` run path.
pub mod superdsc_exec;
/// 4b — the VF role: one open VF as a scratchy card — the segment pool (B8), the open that
/// sizes its regions from the plan (B9), the stream and runtime that serve [`runtime`]'s
/// role traits over flex-rs's `Vf` scheduler.
pub mod vf;
