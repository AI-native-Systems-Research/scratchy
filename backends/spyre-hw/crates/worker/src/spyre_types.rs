// SPDX-License-Identifier: Apache-2.0
//! THE NOUNS — what a loaded Spyre model IS.
//!
//! `BundleMeta` (one baked bundle: its wiring, its `BakeFacts`, its capacity), `Loaded` (the
//! sessions and the rung ladders), `ReqState` (one request's draw), and the smaller value types the
//! launch path passes around.
//!
//! ⛔ EVERY MODEL FACT IN HERE ARRIVED GENERATED. `BundleMeta` carries the `&'static Wiring` the
//! `#[forward]` macro emitted; nothing in this file inspects a checkpoint, a config, or a manifest.

use std::path::PathBuf;

use scratchy_core_model::weight::HfModelConfig;
// `--target sendnn` swaps the KTIR emulator runner for the on-silicon sendnn
// runner; the bundle type + session type are cfg-selected, everything else
// (weight load, dynamic sources, KV loop, sampling) is shared.
#[cfg(not(feature = "spyre-hw"))]
use scratchy_target_spyre::runner::SpyreSession;

/// One layer's KV pools: the K and V cache tensors its paged attention gathers from and its KV
/// write scatters into. The emulator never stages them — the session's own zeroed allocation is
/// their starting state; the device writes them every step and they persist — nothing re-stages or
/// reads them back.
pub(crate) struct LayerWiring {
    // ⛔ EMULATOR-ONLY (cfg'd): the card keeps its pool through its own placement, so nothing on
    // the spyre-hw arm reads a per-layer pool id. The struct itself stays on both tiers (its len is
    // the layer count the load log prints).
    /// Tensor id of this layer's K pool.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) prefix_k_src: usize,
    /// Tensor id of this layer's V pool.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) prefix_v_src: usize,
}

/// ⭐ THE DECODE BUCKETS, NEVER EMPTY — the widest, and the narrower ones ascending by reach
/// ([`BundleMeta::reach`]). Holding the widest apart makes every selection total: a step reaching
/// past every narrower bucket runs the widest, which serves the whole context the run declares.
pub(crate) struct DecodeBuckets {
    narrower: Vec<BundleMeta>,
    widest: BundleMeta,
}

impl DecodeBuckets {
    /// The buckets of a decode bundle's metas — `first` and the `rest`, so there is at least one:
    /// every bake ships a decode bundle. The widest by reach is held apart, the rest ascend.
    pub(crate) fn of(first: BundleMeta, rest: impl IntoIterator<Item = BundleMeta>) -> Self {
        let mut widest = first;
        let mut narrower = Vec::new();
        for meta in rest {
            if meta.reach() >= widest.reach() {
                narrower.push(std::mem::replace(&mut widest, meta));
            } else {
                narrower.push(meta);
            }
        }
        narrower.sort_by_key(BundleMeta::reach);
        Self { narrower, widest }
    }

    /// ⭐ THE BUCKET A STEP REACHING `need` POSITIONS RUNS — the narrowest that reaches them, else
    /// the widest. THE ONE decode selection.
    pub(crate) fn for_reach(&self, need: usize) -> &BundleMeta {
        self.narrower
            .iter()
            .find(|b| b.reach() >= need)
            .unwrap_or(&self.widest)
    }

    /// The narrowest bucket.
    pub(crate) fn narrowest(&self) -> &BundleMeta {
        self.narrower.first().unwrap_or(&self.widest)
    }

    /// The widest bucket — the wiring a decode batch rung runs under (the card's decode front).
    #[cfg(feature = "spyre-hw")]
    pub(crate) fn widest(&self) -> &BundleMeta {
        &self.widest
    }

    /// Every bucket, ascending by reach.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &BundleMeta> {
        self.narrower.iter().chain(std::iter::once(&self.widest))
    }
}

/// Per-phase metadata for one program (decode m=1 or prefill m=M) inside the
/// shared [`SpyreSession`]. Decode and prefill share weight tensor ids (same
/// graph, different m), so the weights live ONCE in the session; this carries
/// only the per-phase wiring + the program index to address `run_step`.
pub(crate) struct BundleMeta {
    /// Program index in the shared session (see [`SpyreSession::run_step`]).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) prog: usize,
    /// The paged steps this bundle's attention reads — one per attention class, class-sorted —
    /// their page tables, mask stacks and write rows, staged every step from the request's KV
    /// blocks (`scratchy_target_spyre::paged_step`), and the pool they share.
    ///
    /// ⛔ EMULATOR-ONLY (cfg'd): the card's own staging rides its forward tape.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) paged: Vec<scratchy_target_spyre::wiring::PagedStep>,
    /// Prefix capacity (mask cols) — max context length this bundle serves.
    pub(crate) capacity: usize,
    /// Baked query-row count: 1 (decode) or M (batched prefill).
    pub(crate) m_cap: usize,
    // ⛔ THE FOUR BELOW ARE EMULATOR-ONLY (cfg'd): their one spyre-hw reader was the host
    // readback/staging the forward tape replaced — the tape reads sources, rotary tables
    // and the embed row straight off `wiring`, so no card launch consults these copies.
    /// Runtime source ids (shared id space across phases).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) embed_src: usize,
    /// cos / sin sources as `(id, full width, rotary class)` — GQA gives >1
    /// width, and a hybrid-attention arch gives classes different tables.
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
    /// One per layer, in layer order.
    pub(crate) layers: Vec<LayerWiring>,
    /// Tensors read back from each forward: the result. The KV never comes back — the device
    /// writes it into the pools and reads it there.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) output_ids: Vec<usize>,
    /// Every compile-time scalar this bundle's KTIR reads, in registry order — entry `i` is bound at
    /// `scalarmul_scale_tid(i)` as a `[1,1]` tile.
    ///
    /// ⛔ THE EMULATOR MUST BIND THESE OR THE OUTPUT IS SILENTLY WRONG. The programs read
    /// a model constant (a scale, an RMSNorm epsilon or divisor) and the algebraic identities
    /// `0`/`1` off reserved tids rather than baking them as KTIR immediates, because
    /// `dxp_standalone` has no immediate operand and the card path needs a real address. Those tids
    /// are ordinary `func.arguments` of the program the emulator runs too, so an unbound one is a
    /// zero — which turns `x/(1+e)` into `x/e` and every scaled residual into nothing. The card
    /// binds the same list through `wiring::session_constants`; this is the emulator's copy of it.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) scalarmul_scales: &'static [f32],
    /// ⭐ THE WIRING'S OWN PHASE — decode's chained head vs prefill — projected
    /// from `Wiring::phase` at load (`phase: wiring.phase`, never a second
    /// derivation), so the emulator forward's chain-seed staging decides off
    /// the same fact the tape's `ForwardShape` carries. On `Decode` the
    /// per-step embed-row push is REPLACED by the sticks' seed; on `Prefill`
    /// the host pushes the row. Emulator-only: the card path reads the phase
    /// straight off its own `wiring` field below.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) phase: scratchy_target_spyre::forward_tape::ForwardPhase,
    /// ⭐ THE MINTED SAMPLER'S SEAT — the wiring's own (`Wiring::sample_seat`), projected at load
    /// like `phase` above (never a second derivation) — every rung's, since every rung mints the
    /// draw: the emulator forward stages this seat's law every step and reads the pick back through
    /// the re-pointed result. Emulator-only: the card path reads it straight off its own `wiring`
    /// field.
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) sample_seat: scratchy_target_spyre::wiring::SampleSeat,
    /// ⭐ THE GENERATED WIRING THIS BUNDLE WAS BAKED WITH. Everything above it is a copy taken
    /// out of this static on the way through `Parsed`; the forward tape is read straight off it
    /// (`Wiring::forward_shape`) so the shape a forward plays cannot be a second opinion about
    /// what the bake decided.
    #[cfg(feature = "spyre-hw")]
    pub(crate) wiring: &'static scratchy_target_spyre::wiring::Wiring,
}

impl BundleMeta {
    /// The positions this bundle's attention reaches: on the emulator its page walk's
    /// ([`scratchy_target_spyre::wiring::PagedStep::reach`]) — the WIDEST class's, so a step
    /// whose positions end at or below it can run here from any start; on the card, its prefix
    /// capacity.
    pub(crate) fn reach(&self) -> usize {
        #[cfg(not(feature = "spyre-hw"))]
        if let Some(r) = self.paged.iter().map(|p| p.reach()).max() {
            return r;
        }
        self.capacity
    }
}

/// Model-level state shared by both bundles, borrowed alongside a `&mut Bundle`.
///
/// ⛔ NO `kv_dim` HERE, AND ITS ABSENCE IS THE LOCK. A hybrid-attention arch (gemma-4)
/// gives layers DIFFERENT kv widths (sliding `kv_heads*head_dim` vs global
/// `g_kv*g_hd`), so a model-wide kv width is a number no per-layer question may
/// read — and the KTIR path asks none: each layer's K and V pools are resident
/// tensors at their own baked shapes ([`LayerWiring`]), written and read on the
/// device by the layer's paged step.
pub(crate) struct Shared<'a> {
    pub(crate) embed_table: &'a scratchy_target_spyre::forward_tape::EmbedTable,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    // ⛔ NO `rope_theta` HERE — same law as `kv_dim` below on `Loaded`. A hybrid-
    // attention arch has no single θ: each cos/sin source carries its own
    // `RotaryKind` (θ as bits) in the wiring, and the rotary tables are built
    // from that. A model-wide θ here built the WRONG class's table silently.
}

/// Everything [`Worker::load_model`] resolves: model-level shared state + the
/// per-phase bundles. Generation (one token/step) runs through the cheap m=1
/// `decode` bundle; the prompt runs through the batched m=M `prefill` bundle.
/// Role-generic ([`SessionRole`]): the sessions a load builds run on the role its bring-up
/// opened — the PF by default, a VF when the load was told to — and nothing else about the
/// model differs by role.
pub(crate) struct Loaded<R: SessionRole = DefaultRole> {
    /// On-disk model dir (weights + `config.json`); surfaced to `create_worker`.
    pub(crate) model_dir: PathBuf,
    /// Parsed HF `config.json` — the engine needs it for scheduling/cache sizing.
    pub(crate) hf_config: HfModelConfig,
    /// `embed_tokens.weight` `[vocab, hidden]`, by provenance — the per-token gather
    /// reads ONE row per prompted token at the table's on-disk dtype, never a
    /// whole-vocabulary widening.
    pub(crate) embed_table: scratchy_target_spyre::forward_tape::EmbedTable,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    // ⛔ NO `rope_theta` FIELD. The KTIR path builds every rotary table from the
    // per-source `RotaryKind` the wiring carries; the info! at load time prints
    // θ from the wiring's own geometry, where the single answer still lives.
    // A field here invites a reader the classes can disagree with.
    /// KTIR path: ONE resident session holding both programs (weights once).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) session: SpyreSession,
    /// sendnn path: the SuperDSC dxp-bundle session or the offline_decoder
    /// layer-group split — selected from the baked bundle shape.
    #[cfg(feature = "spyre-hw")]
    pub(crate) session: SendnnSession<R>,
    /// m=1 decode program metas, one per rung ([`DecodeBuckets`]): the generation loop runs the
    /// smallest that reaches the current position — on the emulator the page walk's rungs, so a step
    /// walks the fewest pages its context fills. The sendnn path bakes a single bucket, so its ladder
    /// is the full-cap entry.
    pub(crate) decode: DecodeBuckets,
    /// m=M prompt-chunk program metas, ASCENDING by reach — the emulator's page walk's rungs, each
    /// chunk run on the smallest that reaches its context. Empty on a card, where every prompt-chunk
    /// meta lives on its chunk rung beside its session (`ChunkLadder`), and on an emulator build that
    /// bakes none (prefill then walks the decode program, one token per forward).
    pub(crate) prefill: Vec<BundleMeta>,
    /// ⭐ THE KV POOL THE BAKE PLACED — its pages and one page ([`scratchy_target_spyre::wiring::Wirings::pool`]): the ENGINE's final KV budget ([`Worker::determine_available_memory`]) and block ([`Worker::kv_block_bytes`]) read it, so the scheduler's block count is the pool's page count.
    pub(crate) pool: scratchy_target_spyre::pool_pages::BakedPool,
    /// ⭐ THE CONTEXT THIS RUN SERVES, in tokens — the `--max-model-len` declared (else the model's
    /// own limit), which the pool the bake placed must hold: a declaration past the pool is refused at
    /// load, never clamped. `usize::MAX` on the emulator (no cap).
    pub(crate) served_context: usize,
    /// ⭐ WHERE THIS WORKER'S SHARED HOST THREADS RUN — the load thread (pinned when the cards
    /// join) and the decode-loop thread (pinned as its first act, `Worker::pin_driving_thread`):
    /// the node every card sits on, or rank 0's when they span nodes.
    #[cfg(feature = "spyre-hw")]
    pub(crate) world_cpus: scratchy_target_spyre_card::runtime::WorldCpus,
    /// ⭐ THE SERVE SPAN — the scope hosting every card's completion threads, on its own
    /// dedicated thread. Lives HERE so it spans exactly the model's life: dropping `Loaded`
    /// (the worker dropped, however it happened) stops every card through the vendor's
    /// bounded-drain door and then releases the hosting thread, so the completion threads join
    /// rather than die with the process. Held, never read — its [`Drop`] is the whole point
    /// (the same role as `_progress` above on [`SpyreWorker`](crate::spyre_worker::SpyreWorker)).
    #[cfg(feature = "spyre-hw")]
    pub(crate) _serve_span: scratchy_target_spyre_card::runtime::ServeSpan<World, R>,
    /// The role this load's sessions run on — on the emulator tier `R` names no card session
    /// ([`SessionRole`]'s own law: a phantom every type qualifies for), so it is carried,
    /// never read. The fn-pointer marker: it carries the parameter without its auto traits
    /// (the tier's blanket `SessionRole` admits types that are not `Send`, and a load is
    /// `Send` whatever role its phantom names).
    #[cfg(not(feature = "spyre-hw"))]
    pub(crate) _role: std::marker::PhantomData<fn() -> R>,
}

/// Per-request generation state the worker keeps beside `InputBatch`.
pub(crate) struct ReqState {
    // ⛔ THE TOKENS, THE PROMPT LENGTH AND THE TOKEN COUNT ARE NOT HERE: they live in `InputBatch`,
    // the engine's backend-neutral per-request store, beside the block table. A request's keys sit at
    // its own positions, in the pages its block table names, so nothing about its KV is this
    // struct's either.
    /// ⭐ THE REQUEST'S DRAW — the seed and inverse temperature every launch this request's rows
    /// run under, decided ONCE here at admission (nothing re-derives it mid-generation: the seat's
    /// per-step staging is a pure function of this value plus the row's absolute position, the
    /// step salt). `None` is the greedy law — temperature ≤ 0, or a request that arrived with no
    /// sampling params at all — and stages the exact bytes the pre-sampler path did
    /// (quadruple `(0, 0, 0, 0)`, `inv_t = 1.0`).
    ///
    /// ⛔ WHAT IT DOES NOT CARRY IS REFUSED AT THE DERIVATION ([`SampledDraw::of`]), not silently
    /// dropped here: this path's draw is temperature alone, so a request asking for `top_p`,
    /// `top_k`, `min_p`, penalties or `n > 1` is turned away at admission rather than served a
    /// draw that ignores half of what it asked for.
    ///
    /// BOTH TIERS: every reader stages the minted sampler's seat laws, and the bake mints the
    /// draw into the emulator's bundles exactly as into the card's — the emulator's forward
    /// stages the same law per step (packed, at its views' own dtypes) and reads the same idx
    /// stick back.
    pub(crate) draw: Option<SampledDraw>,
}

/// ⭐ ONE REQUEST'S DRAW, in the two numbers the card's noise kernel wants: a
/// 64-bit seed (hashed on-card with the row's step salt and lane) and the
/// inverse temperature the folded lm-head row is scaled by before the noise is
/// added. Carried on [`ReqState::draw`] — one value per request, staged per
/// step by the seat's binders.
///
/// Both tiers stage it: the bake mints the draw into every rung it bakes, the
/// emulator's included (see [`ReqState::draw`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SampledDraw {
    /// The seed of the row's quadruple `(seed_lo, seed_hi, step, 1)` — the
    /// request's own when it arrived seeded, else the FNV-1a of its id (the
    /// `fnv_seed` law: deterministic within a run, no process RNG, so an
    /// unseeded draw is still a reproducible function of the request). The
    /// key is request-owned alone (the P3 localization ruling): no row word,
    /// so a request draws the same noise in any baked row.
    pub(crate) seed: u64,
    /// `1 / T` as f32 — the sampler's own scaling (`score = x·inv_t + g·gate`),
    /// so temperature 1.0 stages the same `1.0` the greedy law does and only
    /// the gate and seed words differ.
    pub(crate) inv_t: f32,
}

impl SampledDraw {
    /// ⭐ THE DRAW A REQUEST'S SAMPLING PARAMS ASK FOR — the ONE derivation, run
    /// at admission. `Ok(None)` is the greedy law (no params, or temperature
    /// ≤ 0 — the exact bytes the pre-sampler path staged). `Ok(Some)` is a draw:
    /// the seeded-or-derived 64-bit seed and `1/T`. `Err` is a request this
    /// path cannot serve honestly.
    ///
    /// ⛔ THE ERRORS ARE THE POINT. This path's on-card draw is TEMPERATURE
    /// ALONE: `top_p`, `top_k`, `min_p`, the three penalties and `n > 1` have
    /// no card leg here. Serving such a request anyway would answer a nucleus
    /// ask with an unfiltered softmax sample — silently wrong in the one
    /// direction nobody can see from the output — so the request is refused at
    /// admission, naming every knob it asked for. The day a knob gains a card
    /// leg, its arm moves from this refusal to the draw.
    pub(crate) fn of(
        req_id: scratchy_core_common::RequestId,
        sp: Option<&scratchy_core_common::SamplingParams>,
    ) -> Result<Option<SampledDraw>, String> {
        let Some(sp) = sp else {
            // No params at all: nothing asked for a draw, and the greedy law is
            // what the seat stages.
            return Ok(None);
        };
        if sp.temperature <= 0.0 {
            // Temperature 0 (and anything below it) is greedy by definition —
            // the gate word's 0, `inv_t` irrelevant.
            return Ok(None);
        }
        let refused: Vec<String> = [
            (sp.top_p != 1.0, format!("top_p={}", sp.top_p)),
            (sp.top_k > 0, format!("top_k={}", sp.top_k)),
            (sp.min_p > 0.0, format!("min_p={}", sp.min_p)),
            (
                sp.presence_penalty != 0.0,
                format!("presence_penalty={}", sp.presence_penalty),
            ),
            (
                sp.frequency_penalty != 0.0,
                format!("frequency_penalty={}", sp.frequency_penalty),
            ),
            (
                sp.repetition_penalty != 1.0,
                format!("repetition_penalty={}", sp.repetition_penalty),
            ),
            (sp.n > 1, format!("n={}", sp.n)),
        ]
        .into_iter()
        .filter(|(on, _)| *on)
        .map(|(_, what)| what)
        .collect();
        if !refused.is_empty() {
            return Err(format!(
                "this Spyre path samples with temperature alone — request {req_id} also asked for \
                 {}, which has no card leg here; refuse rather than serve a draw that ignores it",
                refused.join(", ")
            ));
        }
        Ok(Some(SampledDraw {
            seed: sp
                .seed
                .unwrap_or_else(|| scratchy_core_common::fnv_seed64(req_id)),
            inv_t: (1.0 / sp.temperature) as f32,
        }))
    }
}

#[cfg(feature = "spyre-hw")]
pub(crate) use crate::card::types::*;

// ── ⭐ STEP 5's ROLE PARAMETER, stated once for the whole worker crate. ──
//
// The card tier's sessions are role-generic (the card crate's `SuperDscSession<'_, '_, T, R>`),
// so the worker's session-holding nouns carry `R` too. The bound and the default are TIER facts:
// on hardware `R` is a [`scratchy_target_spyre_card::runtime::CardSurface`] over the build's
// world (the PF by default, the VF named at its bring-up); on the emulator tier the session is
// not a card session, so `R` is a phantom every type qualifies for. ONE bound name, both tiers —
// the `Worker` impl and every generic below state `R: SessionRole` and never a cfg of their own.
//
// On hardware the trait ALSO carries the role's BRING-UP doors (S3): the whole bring-up is
// plan-independent up to the opened card, runs on the thread the loader spawns at the top of
// its load (overlapping the host weight load), and its plan-dependent half — everything the
// ladder's device plans decide — finishes at the join, AFTER the census funds the anchor. The
// two impls are the two roles that exist; the loader is generic over `R` and never branches on
// which it got.
/// A role is `'static` on both tiers — the worker is boxed behind the engine's `Worker`
/// trait object for the process's life, and on hardware the card surface it borrows is
/// `'static` by the same law (the leak at the load's join).
#[cfg(feature = "spyre-hw")]
pub(crate) trait SessionRole:
    scratchy_target_spyre_card::runtime::CardSurface<'static, World> + Sized + 'static
{
    /// ⭐ THE BRING-UP THREAD'S PRODUCT — every card fact the role states before any plan
    /// exists: the PF's whole BUILT world (its allocator places as it walks, so its plans are
    /// nothing), the VF's opened card and its CPUs (its regions are sized from the ladder's
    /// plans, so the plan-dependent half waits for the join).
    type Opened: Send + 'static;

    /// Spawn the bring-up thread — the loader's ONE call; the role's whole plan-independent
    /// bring-up runs inside it, overlapped with the host-side weight load.
    fn spawn_bring_up() -> std::thread::JoinHandle<Result<Self::Opened, String>>;

    /// ⭐ THE CENSUS'S FUNDING FACT, read off the opened state before any runtime exists: the
    /// census decides the anchor's reserve BEFORE the VF's regions can be sized, so the fact
    /// lives here, one door, not on a runtime the role has not built yet. The PF answers the
    /// smallest card's capacity; the VF answers `None` (its quota door is the firmware's own
    /// Grant-or-Refused, never a total — [`scratchy_target_spyre_card::runtime::CardSurface::tensor_capacity`]'s
    /// law), and a census that reads `None` funds no optional residency.
    fn capacity_of(opened: &Self::Opened) -> Result<Option<u64>, String>;

    /// ⭐ THE JOIN'S OTHER HALF — finish the bring-up from the ladder's device plans: the PF's
    /// build is already whole (the plans are not its facts), the VF's regions are opened and
    /// sized from their SUM and the runtime is built on the serve span over them. `plans` is a
    /// closure OVER THE RANK its plans will serve — a sharded bundle's consume groups belong
    /// each to exactly ONE rank (`launches_on`: the consume's `plays_at` IS the session), so
    /// each rank's plan is its own reading of the ladder — so the PF never pays the walk it
    /// does not read.
    fn finish_bring_up(
        opened: Self::Opened,
        plans: &mut dyn FnMut(
            scratchy_target_spyre::bundle_code::collective::Rank<World>,
        )
            -> Result<Vec<scratchy_target_spyre_card::plan::DevicePlan>, String>,
    ) -> Result<scratchy_target_spyre_card::runtime::SpanBuild<World, Self>, String>;
}

/// The PF's bring-up — the whole world, opened and built on its serve span, on the thread the
/// loader spawns. The body is the load's own (moved, not restated): claim the world's cards
/// (the claim opens them, each on its own thread), leak the world for the process, build
/// every runtime on the serve span.
#[cfg(feature = "spyre-hw")]
impl SessionRole for scratchy_target_spyre_card::runtime::CardRuntime<'static, World> {
    type Opened = scratchy_target_spyre_card::runtime::SpanBuild<World, Self>;

    fn spawn_bring_up() -> std::thread::JoinHandle<Result<Self::Opened, String>> {
        std::thread::Builder::new()
            .name("card-bring-up".to_string())
            .spawn(move || -> Result<Self::Opened, String> {
                // ⭐ THE WORLD'S CARDS, CLAIMED AND OPENED ONCE: the `World::RANKS`-card subset
                // of senlib's enumeration with the fewest switch crossings — every card
                // claimable at rest, and every card the claim's open refuses is refused AT THE
                // CLAIM, by name (`WorldCards::claim`). The claim hands back the cards it
                // opened, owned — nothing in the environment chooses the set.
                let table = scratchy_target_spyre_card::runtime::CardTable::enumerate()
                    .map_err(|e| format!("Spyre card table: {e}"))?;
                let world = scratchy_target_spyre_card::runtime::WorldCards::<World>::claim(&table)
                    .map_err(|e| e.to_string())?;
                tracing::info!("[spyre-worker] this world's cards: {}", world.describe());
                // ⭐ THE WHOLE BRING-UP ON ONE THREAD — claim the world (every chosen card
                // opened at once, each on its own thread), leak it for the process, and build
                // every runtime on the serve span, all inside this thread. Spawned by the
                // loader so the cards' opens AND the runtime builds overlap the host-side
                // weight load (the bring-up is device work and allocator init; the weight load
                // is host work — neither waits for the other). The join block in the load
                // receives the span and the BUILT runtimes, or the first refusal, named.
                // ⭐ CLAIMED ONCE, FOR THE PROCESS — the leak's law is stated in full at the
                // load's join block, where the runtimes are leaked to match.
                let world: &'static scratchy_target_spyre_card::runtime::WorldCards<World> =
                    Box::leak(Box::new(world));
                Ok(scratchy_target_spyre_card::runtime::WorldCards::build_on_serve_span(world))
            })
            .expect(
                "spawn the card bring-up thread — a refusal here is boot-time resource \
                 exhaustion, not a load error to route around",
            )
    }

    fn capacity_of(opened: &Self::Opened) -> Result<Option<u64>, String> {
        use scratchy_target_spyre_card::runtime::CardSurface as _;
        let (_, built) = opened;
        let cards = built.as_ref().map_err(|e| e.clone())?;
        // Every rank's pool and segments are cut the same, so the smallest card bounds them —
        // the census's own law, read through the surface's capacity door (a rank that states
        // no number states it for the whole world).
        let mut caps = cards.values().map(|c| c.tensor_capacity());
        let mut smallest = caps.next().expect("a world has at least one card");
        for cap in caps {
            smallest = match (smallest, cap) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            };
        }
        Ok(smallest)
    }

    fn finish_bring_up(
        opened: Self::Opened,
        _plans: &mut dyn FnMut(
            scratchy_target_spyre::bundle_code::collective::Rank<World>,
        )
            -> Result<Vec<scratchy_target_spyre_card::plan::DevicePlan>, String>,
    ) -> Result<scratchy_target_spyre_card::runtime::SpanBuild<World, Self>, String> {
        // The PF's plans are not its facts: its allocator places as it walks, so the whole
        // build finished on the bring-up thread and the join's other half is the value itself.
        Ok(opened)
    }
}

/// The VF's bring-up — the plan-independent half is the role's ONE open statement
/// (`open_world_vfs`: the world's VFs, one per rank in scan order, their token, their CPUs),
/// and the plan-dependent half opens every rank's regions from the ladder's plans and builds
/// the runtimes on the serve span over them (`finish_on_serve_span`).
#[cfg(feature = "spyre-hw")]
impl SessionRole for scratchy_target_spyre_card::vf::VfRuntime<'static, World> {
    type Opened = scratchy_target_spyre_card::vf::VfOpened<World>;

    fn spawn_bring_up() -> std::thread::JoinHandle<Result<Self::Opened, String>> {
        std::thread::Builder::new()
            .name("card-bring-up".to_string())
            .spawn(move || {
                scratchy_target_spyre_card::vf::open_world_vfs::<
                    { scratchy_target_spyre::bundle_code::collective::BUILD_RANKS },
                >()
                .map_err(|e| format!("VF bring-up: {e:#}"))
            })
            .expect(
                "spawn the card bring-up thread — a refusal here is boot-time resource \
                 exhaustion, not a load error to route around",
            )
    }

    fn capacity_of(_opened: &Self::Opened) -> Result<Option<u64>, String> {
        // The role states no capacity number — the quota door is the firmware's own
        // Grant-or-Refused, never a total to budget a fraction against. A census that reads
        // `None` funds no optional residency: the anchor borrows, exactly like every rung.
        Ok(None)
    }

    fn finish_bring_up(
        opened: Self::Opened,
        plans: &mut dyn FnMut(
            scratchy_target_spyre::bundle_code::collective::Rank<World>,
        )
            -> Result<Vec<scratchy_target_spyre_card::plan::DevicePlan>, String>,
    ) -> Result<scratchy_target_spyre_card::runtime::SpanBuild<World, Self>, String> {
        // Every rank's own plans — the consume groups each belong to exactly one rank, so the
        // walk is stated per rank and the regions each card opens are its own reading.
        let plans = scratchy_target_spyre::bundle_code::collective::PerRank::try_from_fn(plans)?;
        scratchy_target_spyre_card::vf::finish_on_serve_span::<World>(opened, &plans)
    }
}

#[cfg(not(feature = "spyre-hw"))]
pub(crate) trait SessionRole: 'static {}
#[cfg(not(feature = "spyre-hw"))]
impl<T: 'static> SessionRole for T {}

/// The role the tier's sessions run on when a caller names none — the PF's runtime on hardware,
/// a placeholder on the emulator (where `R` is never read).
#[cfg(feature = "spyre-hw")]
pub(crate) type DefaultRole = scratchy_target_spyre_card::runtime::CardRuntime<'static, World>;
#[cfg(not(feature = "spyre-hw"))]
pub(crate) type DefaultRole = std::convert::Infallible;
