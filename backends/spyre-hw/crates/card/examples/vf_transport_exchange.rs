// SPDX-License-Identifier: Apache-2.0

//! GATE 3 — THE VF TRANSPORT'S CROSS-RANK EXCHANGE, on real VFs. `cards_all_gather` is this
//! probe for the PF role (XSEG landings, BAT entries, wdone counts); this is its VF mirror
//! over the transport STEP6 built: the ONE shared host window every VF maps at link, the
//! firmware's own sync plane (`MultiAiuSignal`/`MultiAiuWait`), and card-DMA bytes end to
//! end — NO HOST CPU touches the window (the no-host-staging law).
//!
//! ```bash
//! cargo run --release --example vf_transport_exchange --features snt1p0 -- [BDF BDF ...]
//! ```
//!
//! Two ranks of a `TpWorld<2>`, each an open VF with its own runtime on ONE scope
//! (`build_on_serve_span`'s shape with plain locals instead of leaks — a probe's span is
//! the probe). The world links through the production door (`CardSurface::link_peers`)
//! with a hand-stated receive window; each rank then runs the SUBMIT WALK'S OWN CB SHAPE
//! (`BatchedCb::Send`/`Wait`, exactly what `cb_plan::site_cbs` mints for an all-gather's
//! cut): per-message F-sends into the peer's slice of the window, each signalling its
//! slot's counter flit, then per-slot waits that pull the landed bytes home by H2D.
//!
//! The exchange runs TWO ROUNDS over the same slots — the counter replay law's proof:
//! the firmware's wait never clears the counter (cumulative counts), so round 2's waits
//! can only pass through the issue-count stamp flex-rs's feeder writes on every canvas
//! submission (commit 1ea79a1's law, exercised on real firmware here).
//!
//! ⭐ THE RIG (measured 2026-12-03, the `nickm-vf` pod on p1-worker-30): the deployment
//! allocates four generic VFs, of which `41:00.2` and `40:00.2` fail at open —
//! `TooManyMsiVectors` (MSI irq count 128 > 32), a PCI-level fact the pod cannot repair —
//! while `1e:00.2` and `bc:00.2` open and close cleanly. `open_world_vfs`'s count law
//! (the scan's order IS the rank order, one VF per rank) therefore cannot serve this pod
//! at any width: the scan enumerates the dead pair first. This probe states the rig's
//! fact instead of the law's: it opens every scanned VF (or only those named on the
//! command line, to skip the ~138 s the dead pair spends refusing), keeps the ones that
//! open, and drives the FIRST TWO ALIVE as the world's ranks — the scan's order among
//! the alive is the rank order, the law's own reading on a deployment whose dead VFs the
//! open itself names.
//!
//! What is asserted, per rank, per round: every landed slot byte-exact against the
//! sender's pattern, at the offset the ONE layout law states (`RecvWindow::slot_offset`
//! — the sender's block, the same on every peer); the waits returned (a stuck wait hangs
//! the 2 s firmware timeout into a group failure, never silently).

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use flex_rs::address::ByteSize;
use flex_rs::memory_region::MemoryType;
use flex_rs::numa::CardCpus;
use flex_rs::scheduler::RunPlace;
use flex_rs::scheduler::vf::VfCard;
use scratchy_target_spyre::bundle_code::collective::{
    CutPayload, Payload, PerRank, RDMA_MESSAGE_CAP_BYTES, Rank, RecvWindow, Sid, Tp, TpWorld,
    WINDOW_SEGMENT, WindowCut, World, ranks,
};
use scratchy_target_spyre::host_buf::HostBuf;
use scratchy_target_spyre_card::base_addr_entry;
use scratchy_target_spyre_card::pinned::{HostLead, HostLeadMut};
use scratchy_target_spyre_card::plan::{AllocSlot, DevicePlan};
use scratchy_target_spyre_card::runtime::{
    BatchedCb, CardStream as _, CardSurface as _, DevAddr, RdmaEnd, RdmaSend,
};
use scratchy_target_spyre_card::superdsc_exec::SEG_INTERMEDIATE;
use scratchy_target_spyre_card::vf::{VfRuntime, open_regions};

/// The world this probe drives: two ranks, two VFs.
type Two = TpWorld<2>;

/// One sender's block of the window: TWO messages at the wire's cap — the multi-message
/// law (each message its own sid, slot, and run, #1429's count law) is part of the proof.
const BLOCK_BYTES: u64 = 2 * RDMA_MESSAGE_CAP_BYTES;
/// The wire's message cap — the width of every F-send this probe submits.
const CAP: u64 = RDMA_MESSAGE_CAP_BYTES;

/// How many times the exchange runs over the same slots — round 2 is the counter replay
/// law's leg (cumulative counters, the feeder's issue-count stamp owns the expected).
const ROUNDS: u32 = 2;

/// The window every rank's sends land in: flit-aligned offset (its own constructor law),
/// one block per rank per cut, as many cuts as the card reserves.
fn window() -> RecvWindow<Two> {
    let block = Payload::new(BLOCK_BYTES).expect("two cap messages are a flit-multiple block");
    RecvWindow::new(1 << 20, block).expect("a two-message block fits the world's cut budget")
}

/// Rank `rank`'s pattern for `round`: distinct per rank, per round, and per message of the
/// block (the `^ (j >> 22) * 0x5B` term flips at every cap boundary, so a message landed
/// on the wrong slot — or round 1's bytes left standing — is a mismatch).
fn pattern(rank: u32, round: u32) -> Vec<u8> {
    (0..BLOCK_BYTES as usize)
        .map(|j| {
            ((j * 7 + 3 + 31 * (rank as usize + 1))
                ^ (j >> 8)
                ^ ((j >> 22) * 0x5B)
                ^ (round as usize * 0x39)) as u8
        })
        .collect()
}

/// One opened VF as the probe holds it: its BDF (the record, and the rig's naming), the
/// card, and its NUMA node's CPUs.
struct Alive {
    bdf: String,
    card: Box<VfCard>,
    cpus: CardCpus,
}

fn main() -> Result<()> {
    // ⭐ WITHOUT A SUBSCRIBER, flex's completion thread has nowhere to write its CB-error
    // lines — the syndrome that names WHY a launch was rejected (same lesson as
    // `bundle_run_dev` / `hazard_concurrency`).
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(std::io::stderr)
        .init();

    let window = window();
    let alive = bring_up()?;
    let [mut rank0, mut rank1] = alive;

    // The world's plans — ONE statement both cards' opens walk (the worker's own law: the
    // plans are the world's, each card's firmware allocates its own regions). Two entries
    // at one segment with DIFFERENT covers are two placements (B8): the source buffer and
    // the landing buffer are different regions.
    let plans = [
        DevicePlan::scratch_segment(BLOCK_BYTES),
        DevicePlan::scratch_segment(window.end()),
    ];
    // The regions' grants ride the runtimes; each rank's card is a local, so
    // its own drop — the goodbye exchange — closes the context at exit.
    let (regions0, grants0, pool0) = open_regions(&mut rank0.card, &plans)
        .with_context(|| format!("rank 0 ({}) regions", rank0.bdf))?;
    let (regions1, grants1, pool1) = open_regions(&mut rank1.card, &plans)
        .with_context(|| format!("rank 1 ({}) regions", rank1.bdf))?;

    // ⭐ THE PROBE'S SERVE SPAN IS THE PROBE ITSELF (`run_vf`'s shape, doubled): both
    // runtimes' feeder threads ride this one scope — `build_on_serve_span`'s shape with
    // plain locals instead of leaks — and join at its close.
    std::thread::scope(|scope| {
        let rt0 = VfRuntime::new(
            &mut rank0.card,
            &regions0,
            grants0,
            pool0,
            rank0.cpus.clone(),
            scope,
        )
        .with_context(|| format!("rank 0 ({}) runtime", rank0.bdf))?;
        let rt1 = VfRuntime::new(
            &mut rank1.card,
            &regions1,
            grants1,
            pool1,
            rank1.cpus.clone(),
            scope,
        )
        .with_context(|| format!("rank 1 ({}) runtime", rank1.bdf))?;
        let mut mints = [Some(rt0), Some(rt1)];
        let per: PerRank<Two, VfRuntime<'_, Two>> = PerRank::from_fn(|r| {
            mints[r.get() as usize]
                .take()
                .expect("one runtime per rank")
        });
        exchange(&per, &plans, window)
    })
}

/// The open: scan, open every candidate (only those named on the command line, when any
/// are — the rig's dead pair spends ~138 s refusing, and naming the alive pair skips it),
/// keep the alive, and drive the FIRST TWO as the world's ranks. See the module doc for
/// why this is the rig's fact, stated where `open_world_vfs`'s count law cannot serve.
fn bring_up() -> Result<[Alive; 2]> {
    let want: Vec<String> = std::env::args().skip(1).collect();
    let scan = flex_rs::scheduler::vf::scan_vfs().context("VF scan")?;
    let token = flex_rs::scheduler::vf::config_vf_token().context("VF token")?;
    let found = scan.cards();
    ensure!(!found.is_empty(), "the scan enumerated no VFs");
    let selected: Vec<usize> = (0..found.len())
        .filter(|&i| {
            want.is_empty()
                || want.iter().any(|w| {
                    found[i]
                        .bdf()
                        .to_string_lossy()
                        .to_lowercase()
                        .contains(&w.to_lowercase())
                })
        })
        .collect();
    println!(
        "[bring-up] {} VF(s) enumerated, {} selected{}",
        found.len(),
        selected.len(),
        if want.is_empty() { " (all)" } else { "" }
    );
    // Open every selected VF CONCURRENTLY — a dead VF's refusal takes ~138 s (the MSI
    // count is read at the interrupt setup, deep in the open), and the dead pair's cost
    // must not serialize behind the alive pair's open.
    let opened: Vec<Alive> = std::thread::scope(|s| {
        let handles: Vec<_> = selected
            .iter()
            .map(|&i| {
                s.spawn(move || -> Result<Alive> {
                    let dev = &found[i];
                    let bdf = dev.bdf().to_string_lossy().into_owned();
                    let t = Instant::now();
                    let card = VfCard::open(dev.group(), dev.bdf(), token.clone())
                        .with_context(|| format!("open {bdf}"))?;
                    let cpus =
                        CardCpus::read(&dev.bdf().to_string_lossy()).context("the VF's CPUs")?;
                    println!("[bring-up] {bdf} open in {:.1}s", t.elapsed().as_secs_f32());
                    Ok(Alive {
                        bdf,
                        card: Box::new(card),
                        cpus,
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| match h.join() {
                Ok(Ok(alive)) => Some(alive),
                Ok(Err(e)) => {
                    println!("[bring-up] REFUSED: {e:#}");
                    None
                }
                Err(_) => {
                    println!("[bring-up] an open thread panicked");
                    None
                }
            })
            .collect()
    });
    ensure!(
        opened.len() >= 2,
        "only {} VF(s) of {} opened — the world needs two alive \
         (the rig's dead pair is named in this example's module doc)",
        opened.len(),
        selected.len(),
    );
    let mut it = opened.into_iter();
    let a = it.next().expect(">= 2 checked above");
    let b = it.next().expect(">= 2 checked above");
    println!(
        "[bring-up] ranks: 0 = {}, 1 = {} (the scan's order among the alive)",
        a.bdf, b.bdf
    );
    Ok([a, b])
}

/// The exchange over the linked world: allocate each rank's source and landing buffers,
/// link the world on the window, then run the rounds.
fn exchange(
    per: &PerRank<Two, VfRuntime<'_, Two>>,
    plans: &[DevicePlan; 2],
    window: RecvWindow<Two>,
) -> Result<()> {
    // ⭐ THE LINK — the production door, once: one rank's call links the world.
    per.get(Rank::<Two>::baked(0))
        .link_peers(per, window)
        .map_err(|e| anyhow::anyhow!("link: {e}"))?;
    println!(
        "[link] world linked on one shared window: mirror {} B per rank, {} counters",
        window.end(),
        Two::RANKS * Two::SLOTS_PER_RANK,
    );

    // Each rank's device buffers, through the alloc door the plans' own reserves state
    // (the pool places an entry by its slot AND its cover — ask exactly the reserve).
    let src_reserve = plans[0].entries()[0].reserve();
    let land_reserve = plans[1].entries()[0].reserve();
    let src: PerRank<Two, DevAddr> = PerRank::try_from_fn(|r| {
        per.get(r)
            .alloc(
                AllocSlot::Segment(SEG_INTERMEDIATE),
                ByteSize(src_reserve),
                MemoryType::Tensor,
            )
            .with_context(|| format!("rank {}'s source buffer", r.get()))
    })?;
    let land: PerRank<Two, DevAddr> = PerRank::try_from_fn(|r| {
        per.get(r)
            .alloc(
                AllocSlot::Segment(SEG_INTERMEDIATE),
                ByteSize(land_reserve),
                MemoryType::Tensor,
            )
            .with_context(|| format!("rank {}'s landing buffer", r.get()))
    })?;

    for round in 0..ROUNDS {
        // ── Stage: each rank's fresh pattern into its source, its landing buffer zeroed
        //    (a vacuous pass is impossible: the patterns are non-zero and round-distinct).
        //    ──
        for r in ranks::<Two>() {
            let pat = pattern(r.get(), round);
            let mut buf = HostBuf::zeroed(pat.len()).context("staging the pattern")?;
            buf.copy_from_slice(&pat);
            let stream = per.get(r).launches();
            stream
                .h2d(HostLead::of(&buf, buf.len()), src.get(r))
                .context("pattern H2D")?;
            stream.fill_zero(land.get(r)).context("landing zero-fill")?;
            stream.synchronize().context("staging synchronize")?;
        }

        // ── The exchange: ONE submit per rank, the submit walk's own CB shape — every
        //    message its own complete send (`RunPlace::ALONE`, #1429's count law), the
        //    CTRL barrier on the first send only, then one wait per slot that pulls the
        //    peer's landed bytes home. Both ranks submit BEFORE either synchronizes —
        //    concurrent SPMD, the production shape. ──
        let t = Instant::now();
        for r in ranks::<Two>() {
            let items = rank_items(r, window, src.get(r), land.get(r));
            per.get(r)
                .launches()
                .submit_batch(&items, true, None)
                .with_context(|| format!("rank {}'s batch ({} items)", r.get(), items.len()))?;
        }
        for r in ranks::<Two>() {
            per.get(r)
                .launches()
                .synchronize()
                .with_context(|| format!("rank {} synchronize after the exchange", r.get()))?;
        }
        let secs = t.elapsed().as_secs_f64();
        let moved = Two::RANKS as u64 * BLOCK_BYTES;
        println!(
            "[round {round}] exchange: {} messages of {} KiB each way, {:.3} ms, {:.2} GB/s",
            Two::RANKS * (BLOCK_BYTES / CAP) as u32,
            CAP / 1024,
            secs * 1e3,
            moved as f64 / secs / 1e9
        );

        // ── Judge: byte-exact, at the layout law's own offsets. ──
        let mut bad = 0usize;
        for r in ranks::<Two>() {
            let peer = r.peers().next().expect("a two-rank world has a peer");
            let mut got = HostBuf::zeroed(window.end() as usize).context("the judge's buffer")?;
            let stream = per.get(r).launches();
            stream
                .d2h(HostLeadMut::of(&mut got, got.len()), land.get(r))
                .context("landing D2H")?;
            stream.synchronize().context("judge synchronize")?;
            let want = pattern(peer.get(), round);
            let payload = CutPayload::<Two>::new(Payload::new(BLOCK_BYTES).unwrap())
                .expect("the block fits the world's cut budget");
            for (slot, m) in payload.landings(WindowCut::of_collective(0)) {
                let at = window.slot_offset(peer, slot) as usize;
                let bytes = m.bytes.get() as usize;
                let got_m = &got[at..at + bytes];
                let want_m = &want[m.offset as usize..m.offset as usize + bytes];
                if got_m != want_m {
                    let first = got_m
                        .iter()
                        .zip(want_m)
                        .position(|(g, w)| g != w)
                        .expect("the slices differ");
                    println!(
                        "[round {round}] rank {}: slot (cut {}, message {}) MISMATCH at +{first}: \
                         got {:#04x} want {:#04x}",
                        r.get(),
                        slot.cut().index(),
                        slot.message(),
                        got_m[first],
                        want_m[first],
                    );
                    bad += 1;
                }
            }
        }
        ensure!(
            bad == 0,
            "ROUND {round} FAILED: {bad} landing(s) mismatched"
        );
        println!(
            "[round {round}] every slot byte-exact on both ranks ({} x {} B landed each way)",
            BLOCK_BYTES / CAP,
            CAP,
        );
    }
    println!(
        "vf_transport_exchange: PASS — {} rounds, both ranks byte-exact, the counter \
         replay law carried round 2 (cumulative counts, the feeder's stamp)",
        ROUNDS
    );
    Ok(())
}

/// One rank's batch: the sends then the waits, the shape `cb_plan::site_cbs` mints for an
/// all-gather's cut — every field stated through the same law the mint reads (`Sid::of`,
/// `base_addr_entry`, `RecvWindow::slot_offset`, `RunPlace::ALONE`), never a second
/// statement of any of them.
fn rank_items(
    me: Rank<Two>,
    window: RecvWindow<Two>,
    src: &DevAddr,
    land: &DevAddr,
) -> Vec<BatchedCb> {
    let peer = me.peers().next().expect("a two-rank world has a peer");
    let payload = CutPayload::<Two>::new(Payload::new(BLOCK_BYTES).unwrap())
        .expect("the block fits the world's cut budget");
    let cut = WindowCut::of_collective(0);
    let mut items = Vec::new();
    // The sends: message `m` of this rank's block, into the peer's slice of the window at
    // THIS rank's block of the cut (the card-symmetric layout law), signalling this rank's
    // sid for the slot. The CTRL barrier rides the first send only — every later send
    // reads the same operand the first already waited for.
    let mut first_send = true;
    for (slot, m) in payload.landings(cut) {
        items.push(BatchedCb::Send(RdmaSend {
            sid: Sid::of(me, slot).get(),
            dest_tid: base_addr_entry(peer),
            bytes: m.bytes,
            source: RdmaEnd {
                base: src.clone(),
                segment: SEG_INTERMEDIATE.get() as u8,
                offset: m.offset,
            },
            window: RdmaEnd {
                base: land.clone(),
                segment: WINDOW_SEGMENT as u8,
                offset: window.slot_offset(me, slot),
            },
            place: RunPlace::ALONE,
            // the one peer's every message is its slot's row head — the mint's own law
            // (`cb_plan::site_cbs`: the exchange's first peer's messages are the heads)
            row_head: true,
            barrier: std::mem::replace(&mut first_send, false),
        }));
    }
    // The waits: one per slot, on the PEER's sid for that slot, pulling the peer's landed
    // message home — from this rank's own slice of the window at the peer's block of the
    // cut, into the landing buffer at the same offset (the one layout law, both ends).
    for (slot, m) in payload.landings(cut) {
        items.push(BatchedCb::Wait {
            sids: vec![Sid::of(peer, slot).get()],
            landings: vec![RdmaEnd {
                base: land.clone(),
                segment: WINDOW_SEGMENT as u8,
                offset: window.slot_offset(peer, slot),
            }],
            bytes: m.bytes,
        });
    }
    items
}
