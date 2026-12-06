// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE WORLD BOOT STREAM'S CARDLESS BYTE-IDENTITY GATE — the streamed windows of a slot
//! equal the monolithic staging of the same weights, byte for byte, at every rank of the
//! real tp/8 world, over the real granite-3.1-8b-fp8 decode bundle's placements, with
//! synthetic checkpoint sources.
//!
//! The stream side is [`scratchy_target_spyre::boot_stream`] itself: windows over the slot's
//! page-covered staged extent, boxes split by each weight's own bake walk, slabs read run by
//! run. The reference side is an INDEPENDENT re-derivation of the load recipe — the wiring's
//! own cut door ([`TpForward::slice_source_bytes`], the materialized share), the pad recipe
//! (`DeviceWidth::for_pointwise` N-pad, the wiring's baked `row_pads` entry), the
//! narrow-then-fold pass, and
//! the two staging arms the card dispatches today ([`stage_weight_tiled`] for tile walks,
//! the linear IEEE → SEN convert for the rest). A window of one law that disagrees with the
//! other fails here, by rank, by weight and by window.
//!
//! The comparison is PER WEIGHT, at bounded memory: one fixture's whole (the reference's
//! cut input) and one per-pass staged reference live at a time — never a rank's
//! materialized slot shadow. The gap law rides every filled window: a byte no weight
//! covers — the gaps between placements, and a placement's own tail past its staged
//! bytes — stays zero.
//!
//! The fixture set is the bundle's own statement: every placement in a weight-carrying slot
//! (the weight segment, its banks, the spill slot) whose id carries a checkpoint source. The
//! reserved receive-window blocks (ids at and past `num_sources`) are never bound — both
//! sides leave their bytes zero inside the compared extent.
//!
//! 🟥 THIS TEST RUNS ON THE POD, not in CI — it walks the real bundle's whole weight slot
//! (minutes at release scale), outside every CI leg's scope. It runs on the staging pod
//! with every PR that touches the stream, under `/usr/bin/time -v`, and its verdict
//! carries the wall time and VmHWM.

#![cfg(all(
    feature = "tp-8",
    compiled_model = "granite::granite_3_1_8b_instruct_fp8_dynamic_per_channel"
))]

use scratchy_target_spyre::boot_stream::{
    BOOT_WINDOW, F16Src, FoldScale, SlotWeight, SourceRead, Stage, WeightSlot, WeightSource,
    convert_axes,
};
use scratchy_target_spyre::bundle_code::collective::{Build, Rank, ranks};
use scratchy_target_spyre::bundle_code::{FLIT_BYTES, FlitOffset, PlaceId, bundle};
use scratchy_target_spyre::lower_subtile_tape_to_superdsc::DeviceWidth;
use scratchy_target_spyre::sen_convert::ieee_to_sen_bytes;
use scratchy_target_spyre::stage_weight::{Element, RetileWalk, stage_weight_tiled};
use scratchy_target_spyre::wiring::{DiskOrder, RowPad, SourceShard, TpForward};

use scratchy_target_spyre_models::granite::granite_3_1_8b_instruct_fp8_dynamic_per_channel::{
    SUPERDSC_TP, SUPERDSC_WIRINGS,
};

// ── THE SYNTHETIC CHECKPOINT ─────────────────────────────────────────────────────────────
//
// Element `e` of weight `id`'s whole tensor is a per-weight counter run through a one-step
// spread: every element of a run is distinct (a mis-cut run cannot pass), no two weights
// repeat a byte pattern, and the values stay off the NaN/Inf exponents.

fn synth(id: u32, e: usize) -> u64 {
    id.wrapping_mul(0x9E37_79B1) as u64 + e as u64
}

/// The read door over one synthetic whole: `width`-byte elements on demand. The reference
/// materializes its wholes through the same door, so both sides read one law.
struct SynthSrc {
    id: u32,
    width: usize,
}

impl SourceRead for SynthSrc {
    fn read_exact_at(&self, buf: &mut [u8], at: usize) -> std::io::Result<()> {
        let e0 = at / self.width;
        if self.width == 1 {
            for (k, b) in buf.iter_mut().enumerate() {
                let h = synth(self.id, e0 + k);
                *b = (h ^ (h >> 8)) as u8;
            }
        } else {
            for (k, c) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let h = synth(self.id, e0 + k);
                c.copy_from_slice(&((h ^ (h >> 16)) as u16).to_le_bytes());
            }
        }
        Ok(())
    }
}

fn synth_whole(id: u32, elems: usize, width: usize) -> Vec<u8> {
    let mut whole = vec![0u8; elems * width];
    SynthSrc { id, width }
        .read_exact_at(&mut whole, 0)
        .expect("the synthetic whole fills its own buffer");
    whole
}

// ── THE FIXTURE ──────────────────────────────────────────────────────────────────────────

/// One weight of the fixture: its placement, the bake's walk (borrowed from the registered
/// static for tile walks, the identity walk for convert ones), the disk order its bytes sit
/// in, the wiring's shapes and slice law, and the synthetic src → dst law both sides share.
struct Fixture {
    offset: FlitOffset,
    id: u32,
    walk: FixtureWalk,
    /// `Some` for a tile walk's element — `None` for a convert weight (no `KernelWeight`).
    elem: Option<Element>,
    /// Where the weight's bytes sit on disk: a kernel weight's are the transpose of its
    /// logical shape, a convert weight's are its logical shape.
    order: DiskOrder,
    whole: (u32, u32),
    local: (u32, u32),
    shard: SourceShard,
    /// The weight's baked row width — the wiring's `row_pads` entry, minted at the bake
    /// (a `RowPad`), taken here as the type. `WeightSource` consumes it unchanged.
    pad: RowPad,
    stage: Stage,
}

enum FixtureWalk {
    Kernel(&'static [(u64, u64)]),
    Convert(Vec<(u64, u64)>),
}

impl Fixture {
    fn axes(&self) -> &[(u64, u64)] {
        match &self.walk {
            FixtureWalk::Kernel(axes) => axes,
            FixtureWalk::Convert(axes) => axes,
        }
    }

    /// The staged bytes this fixture writes — the walk's element count at its element
    /// width, the reference side's own statement of the stream's staged-extent law.
    fn staged_bytes(&self) -> u64 {
        self.axes().iter().map(|&(e, _)| e).product::<u64>() * self.stage.element().bytes() as u64
    }
}

/// The fold a synthetic fixture rides on an f16 weight — every third one, so both fold
/// states are exercised at every shard law.
fn fold_of(id: u32) -> Option<FoldScale> {
    id.is_multiple_of(3).then(|| FoldScale::new(1.9375))
}

// ── THE TEST ─────────────────────────────────────────────────────────────────────────────

#[test]
fn streamed_windows_equal_the_staged_slot() {
    let tp = &SUPERDSC_TP[0];
    let code = bundle::<Build>(tp.decode.fp).expect("the tp decode bundle is registered");
    let one = &SUPERDSC_WIRINGS;
    let layout = &code.layout;

    // ⭐ THE FIXTURE SET — the bundle's own statement of what stages into its weight slots.
    let mut fixtures: Vec<Fixture> = Vec::new();
    for p in layout.places.iter() {
        if !layout.weight_tail.holds_weights(p.segment as usize) {
            continue;
        }
        let PlaceId::Act(id) = p.id else {
            continue;
        };
        if id as usize >= layout.num_sources as usize {
            continue; // a reserved receive-window block — never bound, zero on both sides
        }
        let kernel = layout.kernel_weights.iter().find(|k| k.id == p.id);
        let whole = one.decode.tensor_shapes[id as usize];
        let local = tp.wirings.decode.tensor_shapes[id as usize];
        let pad = tp.wirings.decode.row_pads[id as usize];
        let (walk, elem, stage, order) = match kernel {
            Some(k) => {
                let elem = Element::from_word_length(k.word_length)
                    .expect("the bake's word length is a walk element");
                let stage = match elem {
                    Element::Fp8 => Stage::Fp8,
                    Element::F16 => Stage::F16 {
                        src: F16Src::Bf16,
                        fold: fold_of(id),
                    },
                };
                (
                    FixtureWalk::Kernel(&k.axes),
                    Some(elem),
                    stage,
                    DiskOrder::GemmTransposed,
                )
            }
            None => {
                let total = local.0 as u64 * local.1 as u64;
                (
                    FixtureWalk::Convert(convert_axes(total)),
                    None,
                    Stage::F16 {
                        src: if id.is_multiple_of(2) {
                            F16Src::Bf16
                        } else {
                            F16Src::F16
                        },
                        fold: fold_of(id),
                    },
                    DiskOrder::Logical,
                )
            }
        };
        fixtures.push(Fixture {
            offset: p.offset,
            id,
            walk,
            elem,
            order,
            whole,
            local,
            shard: tp.sources[id as usize],
            pad,
            stage,
        });
    }
    assert!(
        !fixtures.is_empty(),
        "the bundle places no checkpoint weights in its weight slots"
    );

    // ⭐ THE PASSES — every rank of the world at the card's own window (8192 flits, 1 MiB)
    // with a 1 Mi-element box span, and one middle rank through a 512-flit (64 KiB) window
    // with a 4096-element box span: window boundaries mid-weight, boxes split mid-run, the
    // ragged block tails.
    let ragged = ranks::<Build>()
        .nth(3)
        .expect("an eight-rank world has a rank 3");
    let passes: Vec<(Rank<Build>, u32, usize)> = ranks::<Build>()
        .map(|me| (me, BOOT_WINDOW, BOOT_WINDOW as usize * FLIT_BYTES as usize))
        .chain([(ragged, 512, 4096)])
        .collect();

    // The stream side, one slot per pass, built once for the whole comparison.
    let mut slots: Vec<WeightSlot<'_, SynthSrc, Build>> = passes
        .iter()
        .map(|&(me, _, span)| build_slot(&fixtures, me, span))
        .collect();
    assert!(
        slots[0].staged_extent() > 0,
        "a slot of weights stages bytes"
    );

    // ⭐ ONE WEIGHT AT A TIME — the fixture's whole (the reference's cut input) and its
    // per-pass staged reference live only inside this loop body, so the comparison's
    // memory is one whole, one reference and one window at a time — never a rank's
    // materialized slot shadow.
    let mut windows = Windows {
        buf: Vec::new(),
        covered: Vec::new(),
    };
    for f in &fixtures {
        let width = f.stage.src_bytes();
        let elems = f.whole.0 as usize * f.whole.1 as usize;
        let whole = synth_whole(f.id, elems, width);
        for (i, &(me, flits, _)) in passes.iter().enumerate() {
            let reference = stage_reference(tp, me, f, &whole);
            compare_weight(
                &fixtures,
                f,
                &reference,
                me,
                &mut slots[i],
                flits,
                &mut windows,
            );
        }
    }
}

/// The comparison's reusable buffers — one streamed window and its coverage mask, shared
/// by every weight and pass.
struct Windows {
    buf: Vec<u8>,
    covered: Vec<bool>,
}

/// The stream side of one pass: the slot of every fixture's weight, at the rank and box
/// span the pass names.
fn build_slot<'f>(
    fixtures: &'f [Fixture],
    me: Rank<Build>,
    max_span: usize,
) -> WeightSlot<'f, SynthSrc, Build> {
    let weights = fixtures
        .iter()
        .map(|f| {
            let source = WeightSource::new(
                SynthSrc {
                    id: f.id,
                    width: f.stage.src_bytes(),
                },
                f.shard,
                f.whole,
                f.order,
                f.pad,
                me,
                f.stage,
            )
            .expect("no weight-slot gemm carries a head-block split");
            SlotWeight::new(f.offset, RetileWalk { axes: f.axes() }, source)
        })
        .collect();
    WeightSlot::new(weights, max_span)
}

/// One weight at one pass: stream every window that intersects it and compare its slice of
/// each against the reference — then the gap law: every byte of a filled window no weight
/// covers stays zero.
fn compare_weight(
    fixtures: &[Fixture],
    f: &Fixture,
    reference: &[u8],
    me: Rank<Build>,
    slot: &mut WeightSlot<'_, SynthSrc, Build>,
    flits: u32,
    windows: &mut Windows,
) {
    let word = f.stage.element().bytes();
    let base = f.offset.get();
    let staged = f.staged_bytes();
    for window in slot.windows(flits) {
        let bytes = window.bytes();
        // The weight's intersection with the window — this test's own derivation, so the
        // reference never consumes the stream's coverage law.
        let lo = bytes.start.max(base);
        let hi = bytes.end.min(base + staged);
        if lo >= hi {
            continue;
        }
        slot.stage_window(window, &mut windows.buf)
            .expect("the synthetic source reads its own bytes");
        let at = (lo - bytes.start) as usize;
        let e0 = ((lo - base) / word as u64) as usize;
        let e1 = ((hi - base) / word as u64) as usize;
        assert_eq!(
            &windows.buf[at..at + (hi - lo) as usize],
            &reference[e0 * word..e1 * word],
            "rank {}: weight {} (whole {:?}, local {:?}, shard {:?}, pad {}, stage {:?}, walk \
             axes {:?}) is not its staged bytes in window {:?}",
            me.get(),
            f.id,
            f.whole,
            f.local,
            f.shard,
            f.pad.get(),
            f.stage,
            f.axes(),
            bytes
        );
        // ⭐ THE GAP LAW — the bytes of a filled window no weight covers are zero: the
        // window is born zero and only its weights' boxes ever write it. Placements are
        // disjoint, so the covered lengths sum to the bytes any weight holds.
        let mut holds: Vec<(usize, usize)> = Vec::new();
        for g in fixtures {
            let glo = bytes.start.max(g.offset.get());
            let ghi = bytes.end.min(g.offset.get() + g.staged_bytes());
            if glo < ghi {
                holds.push(((glo - bytes.start) as usize, (ghi - glo) as usize));
            }
        }
        let spanned: usize = holds.iter().map(|&(_, l)| l).sum();
        if spanned < windows.buf.len() {
            windows.covered.clear();
            windows.covered.resize(windows.buf.len(), false);
            for &(at, len) in &holds {
                windows.covered[at..at + len].fill(true);
            }
            for (i, &c) in windows.covered.iter().enumerate() {
                if !c {
                    assert_eq!(
                        windows.buf[i],
                        0,
                        "rank {}: the gap byte {i} of window {:?} is not zero",
                        me.get(),
                        bytes
                    );
                }
            }
        }
    }
}

/// The reference staging of one weight at one rank — an independent re-derivation of the
/// load recipe: the wiring's own cut door over the materialized whole, the pad recipe on
/// the share, the narrow-then-fold pass, and the card's own staging arm. The weight's own
/// staged bytes, exactly as the monolithic boot writes them at its placement.
fn stage_reference(tp: &TpForward<Build>, me: Rank<Build>, f: &Fixture, whole: &[u8]) -> Vec<u8> {
    let width = f.stage.src_bytes();
    let share = tp
        .slice_source_bytes(me, f.id, whole, width, f.whole, f.order)
        .expect("the fixture's whole cuts by its own slice law");
    match f.elem {
        Some(elem) => {
            // A tile walk: the padded slab `[n_dev, k_pad]` over the share's own elements
            // (born-zero N-pad rows, born-zero K-pad tails), narrowed and folded, walked by
            // the bake's own axes.
            let (k_l, n_l) = (f.local.0 as usize, f.local.1 as usize);
            let n_dev = DeviceWidth::for_pointwise(f.local.1).get() as usize;
            let k_pad = f.pad.get();
            let mut host = vec![0u8; n_dev * k_pad * width];
            for row in 0..n_l {
                let (s, d) = (row * k_l * width, row * k_pad * width);
                host[d..d + k_l * width].copy_from_slice(&share[s..s + k_l * width]);
            }
            let narrowed;
            let staged: &[u8] = match f.stage {
                Stage::Fp8 => &host,
                Stage::F16 { .. } => {
                    narrowed = narrow_fold(&host, f.stage);
                    &narrowed
                }
            };
            let prod: u64 = f.axes().iter().map(|&(e, _)| e).product();
            let mut out = vec![0u8; prod as usize * elem.bytes()];
            stage_weight_tiled(staged, &mut out, RetileWalk { axes: f.axes() }, elem);
            out
        }
        None => {
            // A convert weight: the linear IEEE → SEN over the share's narrowed bytes — the
            // card's own convert arm, independent of the stream's identity walk.
            let staged = narrow_fold(&share, f.stage);
            let n = f.local.0 as usize * f.local.1 as usize;
            let mut out = vec![0u8; n * 2];
            ieee_to_sen_bytes(&staged, &mut out);
            out
        }
    }
}

/// The narrow-then-fold pass: fp8 verbatim, a 2-byte IEEE source narrowed to f16 (bf16 through
/// the f32 round-trip, f16 itself), then the fold's scale — one rounding each.
fn narrow_fold(src: &[u8], stage: Stage) -> Vec<u8> {
    match stage {
        Stage::Fp8 => src.to_vec(),
        Stage::F16 { src: s16, fold } => src
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| {
                let bits = u16::from_le_bytes(*c);
                let v = match s16 {
                    F16Src::Bf16 => half::f16::from_f32(half::bf16::from_bits(bits).to_f32()),
                    F16Src::F16 => half::f16::from_bits(bits),
                };
                let v = fold.map_or(v, |s| s.apply(v));
                v.to_le_bytes()
            })
            .collect(),
    }
}
