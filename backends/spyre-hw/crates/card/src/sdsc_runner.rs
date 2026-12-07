// SPDX-License-Identifier: Apache-2.0
//! Execute an emitted **SuperDSC** bundle on the real IBM Spyre AIU — the `--target sendnn` silicon
//! run path, as the worker sees it.
//!
//! This is the worker-facing wrapper: f32 host buffers in, a submitted step's landing out, names
//! as `t{id}` (the SubtileIR tensor id). The work is [`crate::superdsc_exec`]'s, which drives the
//! card through the typed flex-rs surface in [`crate::runtime`].
//!
//! ⛔ THE SENGRAPH PATH IS GONE. The offline_decoder `GraphLoader`/`Predict` families (`SpyreSession`
//! / `GroupedSession` and their C++ shim) were the pre-SuperDSC bring-up path and had no live
//! caller: the worker routes every sendnn bundle to `SuperDsc`. Under `sendnn` the only bundle that
//! runs is the dxp-compiled SuperDSC bundle.

use crate::superdsc_exec::{
    DeferredRead, Executor, ForwardLatch, KvDim, NewTokens, PoolPages, SegIdx, SeqPos, Vocab,
};
/// The worker's [`LaunchEnd`] machinery names which suffix a forward launches, and how its step
/// reaches the card, by these enums' paths through this module — re-exported, never restated.
pub use crate::superdsc_exec::{StepForm, SuffixLaunch};
use anyhow::{Result, anyhow};
use tracing::debug;

use crate::step_stage::{Seat, StagePack, StageSlot, StepSource, StepStage};
use ktir_superdsc::collective::{PerRank, Rank};

/// ⭐ ONE STEP'S HOST INPUTS — every channel a launch binds, borrowed for the step and packed
/// once for the whole world into the step stage ([`crate::step_stage::StepStage`]):
/// * `tables` — the host kernels' tables (embedding rows, rotary tables, the mask stack), each
///   written in the card's own fp16 ([`scratchy_target_spyre::forward_tape::CardTable`]);
/// * `f16` — IEEE-f16 bytes, re-encoded to SEN169 at the pack;
/// * `i32` — the index tables, RAW LE words laid by their law, verbatim;
/// * `seeds` — the chained head's seeds, the one input NOT the same on every card: rank `r` sends
///   the words of ITS OWN vocabulary block ([`scratchy_target_spyre::forward_tape::ChainSeed::words`]).
pub struct StepBinds<'s, 't> {
    pub tables: &'s [(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::HostTable<'t>,
    )],
    pub f16: &'s [(scratchy_target_spyre::bundle_code::PlaceId, Vec<u8>)],
    pub i32: &'s [(
        scratchy_target_spyre::bundle_code::PlaceId,
        &'t dyn scratchy_target_spyre::forward_tape::WordTable,
    )],
    pub seeds: &'s [(
        scratchy_target_spyre::bundle_code::PlaceId,
        scratchy_target_spyre::forward_tape::ChainSeed,
    )],
}

/// ⭐ ONE STEP'S BINDS, PACKED ONCE FOR THE WORLD — the one pack body every door runs. Every
/// bind is measured against its placement by the one door that mints what a pack accepts
/// ([`Executor::place_step`]): the lead's for an input every card shares (every card places a
/// step's inputs identically — one bundle, SPMD), each card's own for its seed. One body, so a
/// new channel or a new guard cannot land on one step shape and skip the other.
///
/// ⛔ An index table and a seed ride [`StepSource::Index`] / [`StepSource::Words`], NEVER the fp16
/// re-encode: `ieee_to_sen_bytes` reads each 4-byte index entry as two fp16 values and rewrites
/// both — turning block 37 into a different, valid, arbitrary block.
fn pack_binds<T: ktir_superdsc::collective::Tp>(
    ranks: &PerRank<T, Executor<'_, '_, T>>,
    pack: &mut StagePack<'_, T>,
    b: &StepBinds<'_, '_>,
) -> Result<()> {
    // BIND TIMING (SCRATCHY_SDSC_PHASE_TIME, the executor's phase-breakdown flag): the pack runs
    // BEFORE the forward's doorbells, so the preamble_h2d/compute/read split cannot see it.
    let t_bind = std::time::Instant::now();
    // Each card's own seed words, held for the pack (the only source converted per card).
    let seeds: Vec<_> = b
        .seeds
        .iter()
        .flat_map(|(id, seed)| {
            ranks.values().map(move |e| {
                let me = e.tp_identity();
                (e, *id, me, seed.words(me))
            })
        })
        .collect();
    let lead = ranks.first();
    let every = b
        .tables
        .iter()
        .map(|(id, t)| (*id, StepSource::Table(t)))
        .chain(b.f16.iter().map(|(id, v)| (*id, StepSource::F16(v))))
        .chain(b.i32.iter().map(|&(id, v)| (id, StepSource::Index(v))))
        .map(|(id, src)| (lead, id, src, Seat::Every));
    let own = seeds
        .iter()
        .map(|(e, id, me, words)| (*e, *id, StepSource::Words(words), Seat::Own(*me)));
    // The first bind that cannot be placed ends the walk, and the step with it.
    let mut unplaced = Ok(());
    let binds = every
        .chain(own)
        .map_while(|(e, id, src, seat)| match e.place_step(id, src) {
            Ok(placed) => Some(placed.map(|placed| (placed, seat))),
            Err(err) => {
                unplaced = Err(err);
                None
            }
        })
        .flatten();
    let grown = pack.pack(binds);
    unplaced?;
    grown.map_err(|e| anyhow!("the step stage: growing the slot: {e}"))?;
    if std::env::var_os("SCRATCHY_SDSC_PHASE_TIME").is_some() {
        let elems: usize = b
            .tables
            .iter()
            .map(|(_, t)| {
                use scratchy_target_spyre::forward_tape::CardTable;
                scratchy_target_spyre::forward_tape::card_elems(t.layout())
            })
            .sum();
        eprintln!(
            "[sdsc-host] bind_loop={:.2} ms  ({} tables, {elems} sen written; {} f16 acts; {} KB \
             packed for the world)",
            t_bind.elapsed().as_secs_f64() * 1e3,
            b.tables.len(),
            b.f16.len(),
            pack.packed_bytes() >> 10,
        );
    }
    Ok(())
}

/// ⭐ ONE SUBMITTED STEP'S LANDING, PER CARD — rank `r`'s [`ForwardLatch`] for the forward that
/// step submitted on card `r`. The lead's (rank 0's) is the step's own landing when nobody reads
/// a pick: the launch stream retires the forward in order, so its latch firing IS the step having
/// landed. Every peer's is consumed at a pick's collect
/// ([`SuperDscSession::finish_deferred_read_with`]) — each peer parks its OWN forward of the
/// step, never a whole-stream drain behind it.
///
/// A [`PerRank`] behind a private field: minted only over the world's ranks (one latch per card
/// the step spans, by type — no length to check, no index to agree on), so [`Self::lead`] is
/// total and the peer settle is rank-to-rank by [`PerRank::get`], never a zip of two lists that
/// could disagree.
pub struct StepLanding<T: ktir_superdsc::collective::World> {
    forwards: PerRank<T, ForwardLatch>,
}

impl<T: ktir_superdsc::collective::World> StepLanding<T> {
    /// Mint from the parallel submits — one latch per rank, in rank order
    /// (`each_parallel` lends over the ranks and answers in that order); the mint
    /// walks the ranks taking each one's own submit, so the landing is
    /// one-per-card BY TYPE and no caller can build it of the wrong length or
    /// order.
    fn mint(submits: &mut dyn Iterator<Item = Result<ForwardLatch>>) -> Result<Self> {
        Ok(Self {
            forwards: PerRank::try_from_fn(|_| {
                submits
                    .next()
                    .expect("each_parallel answers one submit per rank")
            })?,
        })
    }

    /// The lead card's (rank 0's) forward latch — a readless step's queue-arm form: the
    /// landing the lead card's step queue takes when nobody reads this step's pick.
    /// Total: rank 0 is below every world, by type.
    pub fn lead(&self) -> &ForwardLatch {
        self.forwards.get(Rank::<T>::of::<0>())
    }

    /// Rank `r`'s forward latch — total by [`PerRank`]'s own law.
    pub fn get(&self, r: Rank<T>) -> &ForwardLatch {
        self.forwards.get(r)
    }
}

/// ⭐ WHAT ONE SUBMITTED STEP OWES ITS CALLER — the typed landing (design §3.2: a step is
/// submitted, not run). The doorbells ring and the host returns; what the step owes rides this
/// value to whoever drains it, in submission order:
/// * `Nothing` — nobody reads this step's pick (a prompt's middle chunk, a discarded tail): the
///   step owes NOTHING. A VALUE, not a refusal — the type states the case, so no reader can
///   fail a step for owing nothing.
/// * `Picks` — the step's pick is read (a prompt's final chunk, a decode step): the idx-stick
///   read is already deferred onto the ring exactly like a decode's, and the step owes that
///   pick, collected through the one collect door whenever its caller drains.
pub enum ForwardLanding {
    Nothing,
    Picks(DeferredRead),
}

/// The three model extents every constructor here forwards unchanged — one value because they are
/// always read from the same parse and passed together, and separately they pushed `new_inner` past the
/// argument limit. Typed wrappers (`Vocab`/`KvDim`/`PoolPages`) are minted from these downstream.
#[derive(Clone, Copy)]
pub struct SessionDims {
    pub vocab: usize,
    pub kv_dim: usize,
    pub num_blocks: usize,
}

/// LE f16 bytes → f32.
fn f16_le_to_f32(bytes: &[u8]) -> Vec<f32> {
    // `as_chunks` over `chunks_exact`: the chunk width is a CONSTANT, so this yields `&[u8; 2]` and the
    // element indexing below cannot be out of bounds by construction (clippy::chunks_exact_to_as_chunks).
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes(*c).to_f32())
        .collect()
}

/// A resident SUPERDSC session: the dxp-compiled bundle loaded from its AoT cache directory and run
/// through the flex runtime. Weights pack into resident device segments and the KV grows in a
/// resident pool; a submitted step ([`SuperDscSession::submit_bound`]) appends `n_new` NEW
/// positions at `[seq_pos..seq_pos+n_new)` and hands back its landing — what the card owes, not
/// the last new position's logits.
pub struct SuperDscSession<'a, 'c, T: ktir_superdsc::collective::Tp> {
    /// ⭐ ONE EXECUTOR PER CARD THE FORWARD SPANS, in rank order — one for a world of one, `W` for a
    /// sharded world's ranks, all driven by THIS session in one process. Every step is submitted on
    /// every card before any card is waited on (a rank's collective waits on its peers' sends, so a
    /// host that waited on one card first would stall the others' sends behind it), and every
    /// host-staged input is staged on every card (the forward is SPMD: each rank stages the same
    /// activations, its weights are its own shard). The token comes back from rank 0's suffix — the
    /// ranks' replicated values are bit-identical, the canonical reduction order's promise.
    ///
    /// Rank `r`'s executor BORROWS card `r`'s runtime for `'c`, and that runtime borrows its
    /// CARD for `'a`: the cards are opened once, by their owner, and the compiler checks that no
    /// session outlives its runtime (`'c`) and no runtime outlives its card (`'a`).
    ranks: PerRank<T, Executor<'a, 'c, T>>,
    /// Logits column count.
    pub vocab: usize,
    /// One resident K/V row width (= kv_heads·head_dim).
    pub kv_dim: usize,
    /// ⛔ THE BROADCAST PREFIX MASK'S EXTENT, from the bundle's own placement — see
    /// [`Executor::pmask_slots`]. NOT `cap`: `cap` is the resident POOL's slot count (what the KV probes
    /// read back at), and using it for the mask is what over-bound the mask by 4x on every prompt.
    /// `None` ⇒ the bundle placed no broadcast mask, and staging one must be REFUSED, not guessed.
    pub pmask_slots: Option<usize>,
}

/// One card's resident weights, `(source id, device-dtype source)` each
/// ([`crate::superdsc_exec::BootSource`]): bytes in hand, by provenance (a weight the load viewed
/// off its mmap stays a `View` through the bind), or the feed that cuts and stages the rank's
/// share when the boot stream reaches it.
pub type CardWeights = Vec<(usize, crate::superdsc_exec::BootSource)>;

/// The resident weights of every card a session spans — one set per rank, rank `r`'s its own shard.
/// The OWNER session's only; a borrower binds none (`None`), so "one set per card" is a type, never a
/// count to check.
pub type RankWeights<T> = Option<PerRank<T, CardWeights>>;

/// ⭐ A SESSION'S CONSTANTS — everything besides its weights that it binds ONCE, before prepare,
/// resident like a weight (each is a function of the graph alone, so no step ever sends one):
///
/// * the wiring's model tables, from which the session builds the synthetic constants ITS OWN
///   bundle placed ([`scratchy_target_spyre::wiring::session_constants`] — the identity and
///   rope-P class tables, the rmsnorm and fp8 sticks, the uniform fills, the scalar multipliers);
/// * `load` — a staged load-constant list (the tables a spliced kernel declares as sources): the
///   wiring's own ([`Self::of`]), or a decode rung's.
///
/// Both sit in the session's own activation segment, which no alias covers, so a borrowing
/// session binds its own copy exactly as the owner does.
#[derive(Clone, Copy)]
pub struct SessionConsts<'a> {
    pub wiring: &'static scratchy_target_spyre::wiring::Wiring,
    pub load: &'a [scratchy_target_spyre::wiring::BakedLoadConst],
}

impl SessionConsts<'static> {
    /// A session's constants under `wiring`, its staged list the wiring's own.
    pub fn of(wiring: &'static scratchy_target_spyre::wiring::Wiring) -> Self {
        Self {
            wiring,
            load: wiring.load_consts,
        }
    }
}

/// What a session binds before prepare — the private bundle of [`SuperDscSession::new_inner`]'s
/// staged inputs.
struct Staged<'a, T: ktir_superdsc::collective::Tp> {
    /// The resident weights, moved in by the OWNER (the decode session) — one set per card, rank
    /// `r`'s its own shard — and empty for every borrower, which reads the owner's bytes through the
    /// alias.
    weights: RankWeights<T>,
    /// The session's constants — bound once before prepare (see [`SessionConsts`]).
    consts: SessionConsts<'a>,
    /// The KV pool's own tables — bound once, verbatim, by each session whose kernels read them.
    pool_statics: &'a [(u32, &'static scratchy_target_spyre::const_image::ConstImage)],
}

/// ⭐ EVERY RANK'S `f(r, its input)` AT ONCE — one scoped thread per rank, the results in rank
/// order. A sharded world's BUILD work (its staging walks, its per-card session builds) is per
/// rank and independent — each rank's thread touches only its own card and its own input — and
/// run serially the last rank starts a whole world minus one builds after the first (measured at
/// tp/8: staging 4.0 s as eight sequential walks, the dxp session 3.1 s as eight sequential
/// per-card builds; each is ~the single-card wall on its own). A world of one runs on the
/// caller's thread — the same law as [`SuperDscSession::each_parallel`].
///
/// Each rank's `input` is MOVED into its thread: the one way a unique resource (the allocator
/// whose buffers exactly one rank's staging takes) crosses the fan-out without a shared `&mut`.
/// Threads are spawned for EVERY rank first and joined in a second pass (the prefill ladder's
/// own shape); a panicked rank re-panics on the caller with its own payload, and the first error
/// in rank order is the one returned — the same rank the serial map would have stopped at.
/// NUMA pinning is the caller's law (the session builds pin to their card's CPUs; staging runs
/// where the loader ran, as it always has).
pub fn each_rank_parallel<T, I, X, E>(
    inputs: PerRank<T, I>,
    f: impl Fn(ktir_superdsc::collective::Rank<T>, I) -> Result<X, E> + Sync,
) -> Result<PerRank<T, X>, E>
where
    T: ktir_superdsc::collective::World,
    I: Send,
    X: Send,
    E: Send,
{
    use ktir_superdsc::collective::{Rank, ranks};
    let mut slots: Vec<Option<I>> = inputs.into_values().map(Some).collect();
    let mut take_input = |r: Rank<T>| {
        slots[r.get() as usize]
            .take()
            .expect("every rank's input is taken exactly once")
    };
    // A world of one runs on the caller's thread — nothing to fan out over.
    if !T::SHARDED {
        return PerRank::try_from_fn(|r| f(r, take_input(r)));
    }
    let f = &f;
    std::thread::scope(|scope| {
        // Spawn EVERY rank first, join in a second pass — a map that joins inside the spawn
        // loop would run each rank's build to completion before the next thread exists.
        let handles: Vec<_> = ranks::<T>()
            .map(|r| {
                let input = take_input(r);
                std::thread::Builder::new()
                    .name(format!("BuildR{}", r.get()))
                    .spawn_scoped(scope, move || f(r, input))
                    // A spawn refusal at boot is a resource-exhaustion event, not a load error
                    // to route around — the ladder fan-outs' own shape (`scope::spawn` panics).
                    .unwrap_or_else(|err| panic!("rank {}: spawn its build thread: {err}", r.get()))
            })
            .collect::<Vec<_>>();
        // `handles` is in rank order (built over `ranks`), so the consuming iterator joins in
        // rank order — the first error the serial map would have stopped at is the one returned.
        let mut joins = handles.into_iter();
        PerRank::try_from_fn(|_| {
            joins
                .next()
                .expect("one handle per rank")
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
        })
    })
}

impl<'a, 'c, T: ktir_superdsc::collective::Tp> SuperDscSession<'a, 'c, T> {
    /// Load the bundle, bind the weights, and prepare (allocate + upload the resident program,
    /// weights and KV pool).
    ///
    /// ⭐ THE GRAPH'S OWN SOURCE FACTS ARE READ OFF `code`, NEVER ARGUED: the
    /// source count and the resident source ids are stamped on the bundle's
    /// layout at the bake, so a session built here walks exactly the source
    /// range of the graph it runs — a caller cannot hand it another graph's
    /// numbers. Only the spilled weight tail is an argument (a load-time copy
    /// decision the layout cannot make for the caller).
    ///
    /// `consts` are the session's constants ([`SessionConsts`]), bound ONCE here, before prepare,
    /// resident like a weight. A BORROWING rung binds its OWN copy through
    /// [`new_borrowing_with_consts`](Self::new_borrowing_with_consts) — they sit in the
    /// per-session activation segment, which no alias covers.
    ///
    /// `pool_statics` are the KV pool's own int32 tables
    /// ([`scratchy_target_spyre::paged_step::card_statics`], derived by the bake and carried on
    /// each step, [`scratchy_target_spyre::wiring::BakedPagedStep::statics`]) — staged VERBATIM once
    /// here by the session whose bundles read them (the one-request decode's).
    pub fn new(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        weights: RankWeights<T>,
        consts: SessionConsts<'_>,
        pool_statics: &[(u32, &'static scratchy_target_spyre::const_image::ConstImage)],
        spilled_tail: &[u32],
    ) -> Result<Self> {
        Self::new_inner(
            cards,
            code,
            dims,
            Staged {
                weights,
                consts,
                pool_statics,
            },
            &[],
            spilled_tail,
        )
    }

    /// [`new`](Self::new) for a session whose WEIGHTS come from another session by alias — every
    /// rung of the prefill and decode width ladders. It binds no weight: each segment a borrower
    /// takes from the owner ([`scratchy_spyre_bundle::BORROWED_SEGMENTS`]) is declared
    /// dead-on-arrival before prepare, so prepare gives it a placeholder and skips its H2D.
    ///
    /// The caller MUST adopt the owner's regions immediately after this returns — a borrowed
    /// segment left un-aliased holds ONLY the placeholder, so a failed alias must be fatal for this
    /// session, never a warning that leaves it on a stub.
    ///
    /// It binds its own constants all the same ([`SessionConsts`]). The sampler's staged tables are
    /// SOURCES placed in the ACTIVATION segment, which is never aliased (each session's seg3 is
    /// its own region, and the tables' offsets are rung-local: the `[rows, PAD_V]` noise block
    /// packs ahead of them at THIS rung's row count), so a borrower that binds nothing reads ZEROS
    /// where its tables sit. Each rung stages its own copy — a few MB against the rung's programs,
    /// once at load — through the same load-time channel the owner uses.
    pub fn new_borrowing_with_consts(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        consts: SessionConsts<'_>,
        // ⛔ THE POOL'S OWN TABLES, FOR A SESSION WHOSE ATTENTION READS THEM. They are NOT covered by
        // `borrowed`: the pool statics are placed as an INTERMEDIATE colour segment
        // (`CardSeat::Static` -> `SegRole::Intermediate`), and the alias list is the RESIDENT segments
        // (weights, KV) alone — so a borrower that reads `kv_row_pool` and passes none here gathers
        // through an UNSTAGED buffer. That is a clean launch and garbage from the first token, which
        // is what the prompt trip did on the card the moment it began reading the pool. Same reason
        // `consts` are per-session here rather than aliased.
        pool_statics: &[(u32, &'static scratchy_target_spyre::const_image::ConstImage)],
        spilled_tail: &[u32],
    ) -> Result<Self> {
        let mut sess = Self::build_borrowing_with_consts(
            cards,
            code,
            dims,
            consts,
            pool_statics,
            spilled_tail,
        )?;
        sess.prepare()?;
        Ok(sess)
    }

    /// [`new_borrowing_with_consts`](Self::new_borrowing_with_consts) WITHOUT the device half —
    /// the HOST build alone, for a ladder fan-out that calls [`prepare`](Self::prepare) later,
    /// once the owner session has allocated. The split changes nothing the borrowing law demands
    /// of the caller: the `alias_seg_from` adoption still runs after that prepare, on the thread
    /// that owns the owner, in ladder order.
    pub fn build_borrowing_with_consts(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        consts: SessionConsts<'_>,
        pool_statics: &[(u32, &'static scratchy_target_spyre::const_image::ConstImage)],
        spilled_tail: &[u32],
    ) -> Result<Self> {
        Self::build_inner(
            cards,
            code,
            dims,
            Staged {
                weights: None,
                consts,
                pool_statics,
            },
            &scratchy_spyre_bundle::BORROWED_SEGMENTS,
            spilled_tail,
        )
    }

    /// Allocate every segment at FULL size but populate none — no weights bound, so staging no-ops.
    ///
    /// This exists for the batched-prefill session, whose 2.6 GB seg1 reservation is what PLACES the
    /// decode session's weight region: borrowing (a 128 B placeholder) instead moves decode's weights
    /// ~2.6 GB earlier in HBM and costs 1.8 tok/s, measured. The placement effect comes from the
    /// ALLOCATION, not from the bytes — and those bytes are dead, since the session is aliased onto
    /// decode's copy immediately afterwards. So reserving without populating keeps the placement and
    /// drops the bind + stage (6.97s of startup for granite-3.1-8b, measured).
    ///
    /// `consts` — the prefill wiring's own ([`SessionConsts`]). The general mint puts the
    /// sampler's staged tables in EVERY prefill rung too, and they sit in the session's own seg3
    /// (never aliased), so the anchor stages its own copy exactly as a borrowing rung does.
    ///
    /// The SCRATCH is the one segment it does not reserve: its forwards run in the owner's arena
    /// like every other session's ([`scratchy_spyre_bundle::SCRATCH_SEGMENT`]), and the arena — the
    /// world's widest scratch, which the anchor's own usually is — is allocated once, by the owner,
    /// ahead of its weights.
    pub fn new_reserving(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        consts: SessionConsts<'_>,
        // The pool's own tables, for the same reason the borrowing constructor takes them.
        pool_statics: &[(u32, &'static scratchy_target_spyre::const_image::ConstImage)],
        spilled_tail: &[u32],
    ) -> Result<Self> {
        Self::new_inner(
            cards,
            code,
            dims,
            Staged {
                weights: None,
                consts,
                pool_statics,
            },
            &[scratchy_spyre_bundle::SCRATCH_SEGMENT],
            spilled_tail,
        )
    }

    /// Every constructor, composed: the HOST half then the DEVICE half. The ladder fan-outs are
    /// the one caller that splits them (see
    /// [`build_borrowing_with_consts`](Self::build_borrowing_with_consts) and
    /// [`prepare`](Self::prepare)); everyone else gets both halves in the order they always had.
    fn new_inner(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        staged: Staged<'_, T>,
        borrowed: &[scratchy_target_spyre::lower_subtile_tape_to_superdsc::SegRole],
        spilled_tail: &[u32],
    ) -> Result<Self> {
        let mut sess = Self::build_inner(cards, code, dims, staged, borrowed, spilled_tail)?;
        sess.prepare()?;
        Ok(sess)
    }

    /// ⭐ THE HOST HALF of every constructor — `Executor::load`, the source and borrow
    /// declarations, the weight and constant binds, and the staging walk. It touches NO device
    /// state: every allocation, program upload, H2D and sync lives in [`prepare`](Self::prepare),
    /// so what this returns is a plan plus host bytes and nothing on the card. The ladder
    /// fan-outs build their rungs through this half WHILE the owner session builds — the
    /// owner-first laws order the ladder's DEVICE half, not this one.
    fn build_inner(
        cards: &'c PerRank<T, crate::runtime::CardRuntime<'a, T>>,
        code: &'static scratchy_target_spyre::bundle_code::BundleCode<'static, T>,
        dims: SessionDims,
        staged: Staged<'_, T>,
        borrowed: &[scratchy_target_spyre::lower_subtile_tape_to_superdsc::SegRole],
        // The spilled weight tail's tids — the ONE resident slice the layout cannot state: the
        // spill is a load-time copy decision (a weight whose slot also holds an m-dependent
        // intermediate color cannot be aliased, so `adopt_from_owner` copies it into this
        // session's own region), so the LOADER declares it resident here, exactly as it hands it
        // over. Leaving it out is a REFUSED LAUNCH, not a silent wrong answer — the completeness
        // check classifies the un-copied tail `SourceFiller::Nobody` and stops.
        spilled_tail: &[u32],
    ) -> Result<Self> {
        let SessionDims {
            vocab,
            kv_dim,
            num_blocks,
        } = dims;
        let Staged {
            weights,
            consts,
            pool_statics,
        } = staged;
        // ⭐ THE SYNTHETIC CONSTANTS THIS SESSION'S OWN BUNDLE PLACED — built once for the world
        // (every card places one bundle identically) and bound on every rank below.
        let synthetic =
            scratchy_target_spyre::wiring::session_constants(consts.wiring, &code.layout);
        let load_consts = consts.load;
        // The owner binds rank r's weight set on card r; a borrower binds none on any.
        let weights: PerRank<T, CardWeights> = match weights {
            Some(w) => w,
            None => PerRank::from_fn(|_| CardWeights::new()),
        };
        // ⭐ EVERY RANK'S BUILD AT ONCE — [`each_rank_parallel`]: a rank's HOST build (its
        // executor load, its binds, its stage) touches only its own card and its own weight set,
        // so the ranks build concurrently instead of the last card starting a whole world minus
        // one builds after the first (measured at tp/8: the dxp session alone was 3.1 s of
        // sequential per-card builds). The DEVICE half ([`prepare`](Self::prepare)) is a separate
        // wave the ladder laws order. The per-card alloc order (anchor → owner → rungs) is PER
        // CARD and each rank's thread keeps its own card's order; cross-card order was never
        // constrained — device memory is per card.
        let ranks: PerRank<T, Executor<'a, 'c, T>> =
            each_rank_parallel(weights, |r, card_weights| -> Result<Executor<'a, 'c, T>> {
                let card = cards.get(r);
                // This rank's build thread runs on its card's NUMA node before it touches the card
                // (its doorbell and its host writes stay on the card's socket) — the same law as
                // [`SuperDscSession::each_parallel`]'s submits. A world of one runs this closure on
                // the caller's thread, already where the world's shared work runs, and skips the pin.
                if <T as ktir_superdsc::collective::World>::SHARDED {
                    card.cpus()
                        .pin_current_thread()
                        .map_err(anyhow::Error::from)?;
                }
                let mut exec = Executor::load(
                    card,
                    code,
                    Vocab(vocab),
                    KvDim(kv_dim),
                    PoolPages(num_blocks as i64),
                )?;
                // ⭐ THE GRAPH'S OWN SOURCE FACTS — the count and the resident ids are stamped on the
                // layout this session's `code` carries, so the completeness walk covers exactly the
                // source range of the graph being run: prefix-KV caches and load-const tables excused
                // by the bundle's own list, the spilled tail by the caller's, and nothing else.
                exec.declare_sources(
                    code.layout.num_sources,
                    code.layout
                        .resident_source_tids
                        .iter()
                        .copied()
                        .chain(spilled_tail.iter().copied()),
                );
                // BORROWED segments must be declared BEFORE prepare — afterwards the full region is already
                // allocated and transferred, so the flag would be a silent no-op (the executor refuses).
                for role in borrowed {
                    let seg = role.segment() as i64;
                    let s = SegIdx::checked(seg)
                        .ok_or_else(|| anyhow!("mark_borrowed: segment {seg} out of range"))?;
                    exec.mark_borrowed(s)?;
                }

                // Bind every weight to its input `t{id}` as device-dtype bytes. Prepare packs them, so they
                // must be bound before prepare. Ownership MOVES in — no copy anywhere on this path: a
                // VIEW moves as its keepalive handle and the staging walk reads the mmap itself.
                let t_bind = std::time::Instant::now();
                let n_bound = card_weights.len();
                for (id, src) in card_weights {
                    exec.bind_weight(
                        scratchy_target_spyre::bundle_code::PlaceId::Act(id as u32),
                        src,
                    );
                }
                // ⭐ THE STAGED CONSTANTS ride the same law: bound once, before
                // prepare, into the same weight channel `stage_weights` converts and
                // uploads — a table the owner never binds reads as ZEROS on card, and
                // the kernel composes its answer from zeros (measured: the argmax
                // mint's first card run answered token 0 — EOS — on every decode
                // step, while the build's own numeric gate passed, because the gate's
                // emulator binds its own sources and never crosses this seat).
                exec.bind_load_consts(load_consts)?;
                // ⭐ THE SYNTHETIC CONSTANTS ride the weight channel too — their values, narrowed
                // to SEN by the boot stream when its budget grants them, into placements every one
                // of which this bundle made (`session_constants` lists exactly those). Every rank
                // binds the world's one copy. Bound here, they are resident: no step sends one
                // (`place_step` places nothing for a boot-bound id).
                for (tid, values) in &synthetic {
                    exec.bind_weight(
                        scratchy_target_spyre::bundle_code::PlaceId::Act(*tid),
                        crate::superdsc_exec::BootSource::Values(values.clone()),
                    );
                }
                // The pool's int32 tables ride the same verbatim channel as an i32 load constant: their LE
                // words ARE the device's.
                for &(tid, image) in pool_statics {
                    exec.bind_const_fp32(
                        scratchy_target_spyre::bundle_code::PlaceId::Act(tid),
                        image,
                    )?;
                }
                let n_staged = n_bound + load_consts.len() + synthetic.len() + pool_statics.len();
                debug!(
                    "[timing] bind weights loop took {:.2}s",
                    t_bind.elapsed().as_secs_f64()
                );

                // Convert + stage the bound weights into host staging NOW, on this thread, while the
                // background device prewarm is still bringing the card up — this takes the ~1s parallel
                // IEEE→SEN convert off the prepare critical path. Bytes reaching the device are identical;
                // pure scheduling.
                //
                // NOTHING BOUND is the same situation as BORROWED: with no weights this call only zero-fills
                // a host shadow of a segment that is about to be replaced by an alias. A BORROWER THAT
                // BINDS STAGED CONSTANTS still stages: `stage_weights` gives every borrowed segment its
                // 128 B placeholder, so the only shadow this writes is the ACTIVATION segment's — the one
                // holding this session's own load-const tables, which no alias can deliver (the tables are
                // per-session placements, and a rung's seg3 is its own region).
                if n_staged == 0 {
                    debug!(
                        "[timing] weight bind + stage SKIPPED (nothing bound — segments reserved, \
                     populated by alias)"
                    );
                } else {
                    let t_stage = std::time::Instant::now();
                    exec.stage_weights()?;
                    debug!(
                        "[timing] weight stage took {:.2}s",
                        t_stage.elapsed().as_secs_f64()
                    );
                }

                Ok(exec)
            })?;
        let exec = ranks.first();
        Ok(Self {
            vocab: exec.vocab.0,
            kv_dim: exec.kv_dim.0,
            pmask_slots: exec.pmask_slots(),
            ranks,
        })
    }

    /// ⭐ THE DEVICE HALF — every rank's [`Executor::prepare`]: the stream, the program and
    /// tensor-segment allocations, the sends and the sync. Idempotent, and composed into every
    /// `new*` constructor; the ladder fan-outs call it as a separate wave (see
    /// [`Self::prepare_in_rank_order`]) so a rung's host build hides inside the owner's while the
    /// rung's ALLOCATIONS still happen only after the owner's — the tp-window and weight-region
    /// placement laws are laws about THIS half alone.
    ///
    /// ⭐ A LONE SESSION'S RANKS PREPARE TOGETHER ([`Self::each_parallel`], the host half's own
    /// law): each rank on its card's host thread, on its card's node. Run serially the half re-serializes what the
    /// host fan-out parallelized (measured at tp/2: the owner's two prepares back-to-back cost
    /// 0.34 s of boot).
    pub fn prepare(&mut self) -> Result<()> {
        self.each_parallel(|e| e.prepare()).map(drop)
    }

    /// [`Self::prepare`] with the WAVE's rank schedule: ranks in rank order, on the caller's
    /// thread. A wave's concurrency is its SESSION count — one thread per rung, the width a
    /// one-card boot already rides (a k=1 wave is this exact shape and is the fastest measured) —
    /// so a session preparing among many walks its ranks in order instead of fanning them:
    /// fanned, tp/8's wave was 33 sessions × 8 ranks = 264 prepare threads on one host driver
    /// path, measured 3755 ms for ~a tenth of that in per-card device work; in rank order the
    /// thread count stays at the session count and the cards queue the same device work.
    pub fn prepare_in_rank_order(&mut self) -> Result<()> {
        self.each(|e| e.prepare()).map(drop)
    }

    /// ⭐ RANK 0 — the card whose readback a step returns. In a sharded world every value the host
    /// reads (the picked token, the logits row) is replicated across the ranks — the forward ends in
    /// the whole hidden state on every rank, so each rank's suffix computes the same row — so one
    /// rank answers for all.
    fn lead(&mut self) -> &mut Executor<'a, 'c, T> {
        self.ranks.first_mut()
    }

    /// Apply `f` on EVERY card, rank order, stopping at the first refusal (named by its rank in a
    /// sharded world).
    fn each<R>(
        &mut self,
        mut f: impl FnMut(&mut Executor<'a, 'c, T>) -> Result<R>,
    ) -> Result<Vec<R>> {
        use ktir_superdsc::collective::World;
        self.ranks
            .iter_mut()
            .map(|(r, e)| {
                f(e).map_err(|err| {
                    if <T as World>::SHARDED {
                        err.context(format!("rank {}", r.get()))
                    } else {
                        err
                    }
                })
            })
            .collect()
    }

    /// ⭐ [`Self::each`] ON EVERY CARD AT ONCE — rank 0's `f` on the calling thread, every peer's
    /// on its card's host thread ([`crate::host_thread`]), the results in rank order. A sharded
    /// step's host work (its refill, its CB render, its doorbell) is per card and independent, and
    /// run serially the last card starts a whole `W - 1` submits after the first, stalling every
    /// collective that waits on it (measured at tp/8: ~2.2 ms a rank, the eighth card's doorbell
    /// 18 ms into the step). A world of one is the same law with no peers: its card's share runs
    /// where the step was packed.
    ///
    /// The caller runs where the world's shared work runs (the worker pins it to the world's CPUs),
    /// and each peer's host thread was pinned to its card's NUMA node (`CardRuntime::cpus`) at
    /// bring-up: a step pays no spawn and no pin.
    fn each_parallel<R: Send>(
        &mut self,
        f: impl Fn(&mut Executor<'a, 'c, T>) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        self.each_parallel_with(&mut PerRank::from_fn(|_| ()), |e, ()| f(e))
    }

    /// [`Self::each_parallel`] with a per-card companion: rank `r`'s job also holds `with`'s
    /// rank-`r` entry by `&mut` (a step's submit records its card's latch on the step stage's
    /// slot there), so each card writes only its own — by the [`PerRank`] pairing, never an index.
    fn each_parallel_with<C: Send, R: Send>(
        &mut self,
        with: &mut PerRank<T, C>,
        f: impl Fn(&mut Executor<'a, 'c, T>, &mut C) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        self.each_parallel_into(with, f, |out| out.collect())
    }

    /// [`Self::each_parallel_with`], its rank-ordered results handed to `into` as they stand
    /// instead of gathered: a step's landing takes them straight into its per-rank form.
    fn each_parallel_into<C: Send, R: Send, X>(
        &mut self,
        with: &mut PerRank<T, C>,
        f: impl Fn(&mut Executor<'a, 'c, T>, &mut C) -> Result<R> + Sync,
        into: impl FnOnce(&mut dyn Iterator<Item = Result<R>>) -> Result<X>,
    ) -> Result<X> {
        use ktir_superdsc::collective::World;
        let f = &f;
        let named = move |r: ktir_superdsc::collective::Rank<T>, out: Result<R>| {
            out.map_err(|err| {
                if <T as World>::SHARDED {
                    err.context(format!("rank {}", r.get()))
                } else {
                    err
                }
            })
        };
        let (lead, peers) = self.ranks.split_first_mut();
        let (lead_with, peers_with) = with.split_first_mut();
        let peers = peers.zip(peers_with).map(|((r, e), (_, c))| {
            let host = e.card_host();
            (host, move || named(r, f(e, c)))
        });
        into(&mut crate::host_thread::lend_each(
            || named(Rank::<T>::of::<0>(), f(lead, lead_with)),
            peers,
        )?)
    }

    /// ⭐⭐⭐⭐⭐ WHICH BODY THE NEXT LAUNCH AT `start` WILL RUN, and what it declares — see
    /// [`superdsc_exec::StepBody`]. The host asks this BEFORE it stages anything, because both the
    /// gather's index table and the prefix mask's block form are decisions about the selected body.
    ///
    /// ⛔ `start` IS THE SAME `seq_pos` THE HOST PASSES TO `submit_bound`, and the selection is derived from it
    /// alone — so the body staged for and the body launched are the same body by construction, not by two
    /// call sites agreeing.
    ///
    /// [`superdsc_exec::StepBody`]: crate::superdsc_exec::StepBody
    pub fn step_body(&mut self, start: usize) -> Result<crate::superdsc_exec::StepBody> {
        // Every rank runs the same bundle at the same position, so every rank selects the same body.
        self.lead()
            .step_body(crate::superdsc_exec::SeqPos(start as i64))
    }

    /// ⭐ BIND AND SUBMIT ONE PIPELINED STEP — the step's binds packed ONCE for the world into
    /// the stage's next slot ([`pack_binds`], on the caller, before any doorbell — so no card
    /// rings for a step that failed to bind), then every card's doorbell in one parallel section,
    /// waiting on nothing. Each card's refill sends its runs straight out of that slot and records
    /// its latch on it, so the slot is rewritten only after every card has read it.
    ///
    /// The slot is taken QUIET first ([`StepStage::quiet`]): each card's last send out of it —
    /// the step before the previous one's, which the card played at that step's start — has
    /// executed. Returns the pack's time (the bind row of the step segments) and the step's
    /// landing: rank `r`'s [`ForwardLatch`] for the forward this step submitted on card `r`,
    /// armed on the forward's last submission, so the caller arms the lead card's step queue
    /// with it, probes what the card still owes, and settles every peer at a pick's collect.
    pub fn submit_bound(
        &mut self,
        stage: &mut StepStage<'a, T>,
        b: &StepBinds<'_, '_>,
        n_new: usize,
        seq_pos: usize,
        form: StepForm,
    ) -> Result<(std::time::Duration, StepLanding<T>)> {
        let t_bind = std::time::Instant::now();
        let ranks = &self.ranks;
        let StageSlot { pack, cards } = stage.quiet(|r, sig| {
            ranks
                .get(r)
                .park_on_latch(|dead| sig.wait_or(dead), "the step stage's quiet point")
        })?;
        pack_binds(ranks, pack, b)?;
        let bind = t_bind.elapsed();
        let step = pack.view();
        // ⭐ EVERY CARD'S DOORBELL BEFORE ANY WAIT — this door waits on nothing, so the ranks' steps
        // are all in flight together and their collectives meet on the cards.
        let t0 = std::time::Instant::now();
        let rb_time = std::env::var_os("SCRATCHY_SDSC_RB_TIME").is_some();
        let landing = self.each_parallel_into(
            cards,
            |e, card| {
                let landed = e.submit_step(
                    step,
                    card,
                    NewTokens(n_new as i64),
                    SeqPos(seq_pos as i64),
                    form,
                )?;
                if rb_time {
                    eprintln!(
                        "[sdsc-submit] step {seq_pos}: rank {:?} submit done at {:.2} ms",
                        e.tp_identity().map(|r| r.get()),
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                Ok(landed)
            },
            StepLanding::mint,
        )?;
        Ok((bind, landing))
    }

    /// ⭐ THE LEAD CARD'S STEP QUEUE — the submission-order cadence over the launch stream's
    /// landings. The single submitting thread arms it with each step's landing right after the
    /// submit that carries it (a readless step's forward latch, a read-bearing step's read —
    /// design §3.8.2), and the drain pops the oldest. The depth and busy facts the step
    /// segments read are THE QUEUE'S OWN (`depth`, and the peek of the last-armed landing) —
    /// never a host count restated beside them.
    pub fn lead_steps(&mut self) -> &flex_rs::step::StepQueue<'a> {
        self.lead().steps()
    }

    /// ⭐ RETIRE THE LEAD'S LANDED STEPS THROUGH ONE — pop the lead card's queue oldest-first
    /// until (and including) `through`, the landing the collected step armed. The launch
    /// stream is in order, so a step whose read has landed has every older landing fired:
    /// each pop's park returns immediately, and what the queue keeps is exactly the steps
    /// still outstanding — the depth fact, returned to truth at every collect. Called by the
    /// one collect door, with the collected step's own read as `through`.
    pub fn drain_steps_through(
        &mut self,
        through: &std::sync::Arc<flex_rs::step::Landing>,
    ) -> Result<()> {
        loop {
            let popped = self
                .lead_steps()
                .drain_oldest()
                .map_err(|e| anyhow!("{e}"))?;
            if std::sync::Arc::ptr_eq(&popped, through) {
                return Ok(());
            }
        }
    }

    /// ⭐ #32 (A, C) — ENQUEUE THE STEP'S STICK READ, no drain: the D2H rides the compute
    /// pipeline behind the step's CBs into its own pinned ring slot, and the host keeps working
    /// until the loop's ONE fence (the runner spelling of `Executor::defer_read_tensor_ring`).
    pub fn defer_read_tensor_ring(
        &mut self,
        id: scratchy_target_spyre::bundle_code::PlaceId,
        cap_bytes: usize,
    ) -> Result<DeferredRead> {
        self.lead().defer_read_tensor_ring(id, cap_bytes)
    }

    /// ⭐ #32 (A) — THE LOOP'S ONE FENCE, ZERO-ALLOC: park on this read's own
    /// completion, then hand the landed window
    /// to `f` BY BORROW — no copy, no fresh Vec per step (the runner spelling
    /// of `Executor::finish_deferred_read_with`). `step` is the landing the
    /// step that deferred this read handed back: every PEER settles on its own
    /// forward of that step here — the collect is where a sharded world
    /// retires the step on every card.
    pub fn finish_deferred_read_with<R>(
        &mut self,
        read: &DeferredRead,
        step: &StepLanding<T>,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        // Rank 0's read lands behind its step. Every other rank settles on its OWN forward of
        // that step — NEVER a whole-stream drain: each peer's stream already holds the NEXT step
        // the pipelined loop submitted, and draining it would wait that step out too, so the card
        // would idle through every submit (measured at tp/8: busy at 1% of submits, against
        // tp/1's 99%). The settle is rank-to-rank BY TYPE (the landing is one-per-card by
        // construction), so no index can disagree.
        let out = self.lead().finish_deferred_read_with(read, f)?;
        for (r, e) in self.ranks.iter_mut() {
            if r.get() != 0 {
                e.settle_peer_pick(step.get(r))?;
            }
        }
        Ok(out)
    }

    /// The same fence COMPOSED WITH A COPY — the one-shot owned contract over
    /// [`Self::finish_deferred_read_with`] (the runner spelling of
    /// `Executor::finish_deferred_read_raw`).
    pub fn finish_deferred_read_raw(
        &mut self,
        read: &DeferredRead,
        step: &StepLanding<T>,
    ) -> Result<Vec<u8>> {
        self.finish_deferred_read_with(read, step, |bytes| bytes.to_vec())
    }

    /// ⭐⭐⭐ THE ONCARD HAND-OFF — the sticks a stable decode seating leaves to the card's own
    /// ChainStage writes: the completeness walk's owner for a stick no step binds (see
    /// `Executor::hand_to_card`); a churned seating's re-bind takes it back.
    pub fn hand_to_card(&mut self, id: scratchy_target_spyre::bundle_code::PlaceId) {
        for e in self.ranks.values_mut() {
            e.hand_to_card(id);
        }
    }

    /// Read back a tensor (up to `cap` elems) from its resident segment.
    pub fn read_tensor(
        &mut self,
        id: scratchy_target_spyre::bundle_code::PlaceId,
        cap: usize,
    ) -> Result<Vec<f32>> {
        Ok(f16_le_to_f32(&self.lead().read_tensor(id, cap)?))
    }

    /// ⭐ THE GENERIC RAW-READ VARIANT of [`Self::read_tensor`] — the tensor's
    /// own bytes, VERBATIM, no f16 decode. A step whose rung's result is not
    /// the f16 row reads the result here: the CALLER decodes at the dtype the
    /// wiring's `result_dtype` states (an index stick's raw LE int32 words),
    /// because only the wiring knows it.
    pub fn read_tensor_raw(
        &mut self,
        id: scratchy_target_spyre::bundle_code::PlaceId,
        cap_bytes: usize,
    ) -> Result<Vec<u8>> {
        self.lead().read_tensor_raw(id, cap_bytes)
    }

    /// Zero a whole tensor segment ON THE DEVICE, without a host mirror of it.
    ///
    /// The KV pool must start zeroed (decode computes q·k over a whole page before the validity mask
    /// applies, so uninitialised bytes go through the arithmetic as denormals/NaN). Doing that as
    /// read_seg → write_seg required a host buffer the size of the pool — 960 MB, and 3.84 GB at a
    /// 1024-slot page — to mirror bytes only the device ever reads.
    pub fn zero_seg(&mut self, seg: i64) -> Result<()> {
        let s =
            SegIdx::checked(seg).ok_or_else(|| anyhow!("zero_seg: segment {seg} out of range"))?;
        self.each(|e| e.zero_seg(s)).map(|_| ())
    }

    /// D2H the whole tensor segment as raw sen-fp16 bytes (the prefill→decode KV handoff: read the
    /// PREFILL session's seg2, then hand it to the decode session's alias door).
    pub fn read_seg(&mut self, seg: i64) -> Result<PerRank<T, Vec<u8>>> {
        let s =
            SegIdx::checked(seg).ok_or_else(|| anyhow!("read_seg: segment {seg} out of range"))?;
        // A segment image is a rank's own (its weight shard, its KV heads): one per rank.
        PerRank::try_from_fn(|r| self.ranks.get_mut(r).read_seg(s))
    }

    /// Overwrite the FIRST `images.get(r).len()` bytes of rank `r`'s tensor segment + H2D exactly that window — the
    /// spilled-weight-tail copy, whose source is one bundle's segment and whose destination is
    /// another's of a DIFFERENT extent. See [`Executor::write_seg_prefix`].
    pub fn write_seg_prefix(&mut self, seg: i64, images: &PerRank<T, Vec<u8>>) -> Result<()> {
        let s = SegIdx::checked(seg)
            .ok_or_else(|| anyhow!("write_seg_prefix: segment {seg} out of range"))?;
        // Rank r's image onto card r: a segment image is that rank's own.
        for (r, e) in self.ranks.iter_mut() {
            e.write_seg_prefix(s, images.get(r))?;
        }
        Ok(())
    }

    /// Point THIS session's segment at `owner`'s device region, so the two SHARE it and no copy is
    /// needed. Replaces only this session's descriptor — `owner` is untouched and its behaviour is
    /// bit-for-bit unchanged.
    ///
    /// Used to alias the batched-PREFILL session's seg2 (the resident KV) onto the DECODE session's,
    /// so prefill writes the prompt's KV directly where decode reads it. That deletes the per-prompt
    /// read_seg(2) → write_seg(2) round trip: 188.7 MB of DMA plus two 90 MiB host memcpys and a
    /// 90 MiB zeroed allocation, all serialized around a synchronize (~125–133 ms, prompt-length
    /// independent).
    ///
    /// MUST be called after BOTH sessions have been prepared — prepare zero-inits and H2Ds every
    /// segment, so aliasing earlier would let the owner's prepare wipe the now-shared region.
    /// ⭐ POINT EVERY CARD'S LANDING SLOTS AT ITS RECEIVE WINDOW, then check every rank's window
    /// lands at one address. Called on the OWNER session once it is prepared — its weight segment
    /// holds the window every borrower aliases. A world of one points nothing.
    ///
    /// # Errors
    /// A rank whose slots will not point, or windows that land apart.
    pub fn point_landing_slots(
        &mut self,
        cards: &PerRank<T, crate::runtime::CardRuntime<'_, T>>,
    ) -> Result<()> {
        use ktir_superdsc::collective::World;
        if !<T as World>::SHARDED {
            return Ok(());
        }
        self.each(|e| e.point_landing_slots())?;
        let landing = crate::runtime::refuse_if_windows_apart(cards).map_err(|e| anyhow!("{e}"))?;
        tracing::info!("[spyre-tp] every rank's receive window lands at 0x{landing:x}");
        Ok(())
    }

    pub fn alias_seg_from(&mut self, owner: &SuperDscSession<'a, '_, T>, seg: i64) -> Result<()> {
        let s =
            SegIdx::checked(seg).ok_or_else(|| anyhow!("alias_seg: segment {seg} out of range"))?;
        // Rank r aliases the owner's rank r: both sessions are one executor per rank of `T`.
        for (r, e) in self.ranks.iter_mut() {
            e.alias_seg_from(owner.ranks.get(r), s)?;
        }
        Ok(())
    }

    /// Every rank runs its forwards in the owner's rank's scratch ([`Executor::alias_scratch_from`]).
    pub fn alias_scratch_from(&mut self, owner: &SuperDscSession<'a, '_, T>) -> Result<()> {
        for (r, e) in self.ranks.iter_mut() {
            e.alias_scratch_from(owner.ranks.get(r))?;
        }
        Ok(())
    }
}
