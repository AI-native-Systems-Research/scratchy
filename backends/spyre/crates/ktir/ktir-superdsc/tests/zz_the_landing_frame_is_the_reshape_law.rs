// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE LANDING FRAME IS THE RESHAPE LAW — [`LandingFrame::of`] over the domain grid, its
//! expected outcome derived from the LAW stated here, not from the emitter.
//!
//! The law (the reference's own `kv.index_select(0, page_ids).reshape(...)`):
//! `index_select` keeps the entry axis whole, so the gathered value is
//! `[entries, slab]` and the reshape's `to` must re-frame exactly those bytes:
//!
//! * `total = entries · slab` (a reshape moves no bytes);
//! * the frame's last dim `w` is whole fp16 sticks (a plane of the folded cache
//!   is whole sticks, stick dim last) — anything else is
//!   [`FrameError::NotWholeSticks`];
//! * each entry's plane (`slab` elements) is a whole number of the frame's
//!   `[rows, w]` blocks — a frame whose blocks cross an entry is
//!   [`FrameError::CrossesEntry`];
//! * rank ≥ 3 states its blocks: `Blocks`, and the landing registers them —
//!   except at one stick wide, where a stick-major block IS its rows, so a block
//!   spanning several whole-row entries is those entries back to back: `Flat`;
//!   and except for blocks of one row, which are their rows: the rank-2 frame of
//!   those rows;
//! * rank 2 states none: the landing is the frame's own bytes when there is one
//!   entry or one stick (`Flat`), and one whole-stick permute away otherwise
//!   (`Restickify`).

use ktir_superdsc::superdsc_opspec::{
    Fp8, Fp16, FrameError, GatherEntries, LandingFrame, PagePlane, StickExtent,
};
use std::num::NonZeroU32;

const STICK: u64 = 64;

fn plane(sticks: u32) -> PagePlane {
    PagePlane::of_sticks(nz(sticks))
}

fn nz(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("nonzero")
}

/// The expected outcome of `LandingFrame::of`, derived from the law above.
#[derive(Debug)]
enum Expected {
    Blocks { blocks: u32, rows: u32 },
    Flat { rows: u32 },
    Restickify { t_rows: u32 },
    NotWholeSticks,
    CrossesEntry,
}

fn expect(to: &[i64], sticks: u32, entries: u32) -> Expected {
    let slab = sticks as u64 * STICK;
    let total = entries as u64 * slab;
    let w = to.last().copied().unwrap_or(0) as u64;
    if w == 0 || !w.is_multiple_of(STICK) {
        return Expected::NotWholeSticks;
    }
    if to.len() < 3 {
        // Rank 2 `[T, w]`: the block is the row — each entry's plane is
        // `slab / w` one-row blocks, so `w` must divide the plane.
        if !slab.is_multiple_of(w) {
            return Expected::CrossesEntry;
        }
        let t_rows = total / w;
        if entries > 1 && w > STICK {
            Expected::Restickify {
                t_rows: t_rows as u32,
            }
        } else {
            Expected::Flat {
                rows: (slab / w) as u32,
            }
        }
    } else {
        // Rank ≥ 3: the frame's own `[..., blocks, rows, w]`; each entry's
        // plane must tile into whole blocks and the stated total must agree.
        let rows = to[to.len() - 2] as u64;
        if rows == 1 {
            // One-row blocks are their rows: the `[T, w]` frame of exactly the gathered bytes.
            let to_total: u64 = to.iter().map(|&d| d as u64).product();
            if to_total != total {
                return Expected::CrossesEntry;
            }
            return expect(&[(total / w) as i64, w as i64], sticks, entries);
        }
        let block = rows * w;
        if rows == 0 || block == 0 {
            return Expected::CrossesEntry;
        }
        if !slab.is_multiple_of(block) {
            let to_total: u64 = to.iter().map(|&d| d as u64).product();
            if w == STICK && slab.is_multiple_of(w) && to_total == total {
                return Expected::Flat {
                    rows: (slab / w) as u32,
                };
            }
            return Expected::CrossesEntry;
        }
        let blocks_per_entry = slab / block;
        if total != blocks_per_entry * entries as u64 * block {
            return Expected::CrossesEntry;
        }
        Expected::Blocks {
            blocks: blocks_per_entry as u32,
            rows: rows as u32,
        }
    }
}

#[test]
fn the_landing_frame_is_the_reshape_law_over_the_domain_grid() {
    for &sticks in &[1u32, 2, 128, 256] {
        for &entries in &[1u32, 2, 33] {
            for &w in &[64i64, 128, 192, 256, 1024] {
                let slab = sticks as u64 * STICK;
                // rank 2: [T, w] with the law's own T (and, where the plane
                // has a divisor, a WRONG T to cross the entry)
                let frames: Vec<Vec<i64>> = vec![
                    vec![(entries as u64 * slab / w as u64) as i64, w],
                    vec![entries as i64, (slab / w as u64) as i64, w],
                    vec![entries as i64, 2, (slab / (w as u64 * 2)) as i64, w],
                ];
                for to in frames {
                    let exp = expect(&to, sticks, entries);
                    let got = LandingFrame::of(&to, plane(sticks), nz(entries));
                    match (exp, got) {
                        (Expected::NotWholeSticks, Err(FrameError::NotWholeSticks { .. })) => {}
                        (Expected::CrossesEntry, Err(FrameError::CrossesEntry { .. })) => {}
                        (
                            Expected::Blocks { blocks, rows },
                            Ok(LandingFrame::Blocks {
                                blocks: b,
                                rows: r,
                                w: gw,
                                ..
                            }),
                        ) => {
                            assert_eq!(b.get(), blocks, "{to:?} sticks {sticks} entries {entries}");
                            assert_eq!(
                                r.get(),
                                rows,
                                "{to:?} sticks {stick_} entries {entries}",
                                stick_ = sticks
                            );
                            assert_eq!(gw.elems(), w as u32);
                        }
                        (
                            Expected::Flat { rows },
                            Ok(LandingFrame::Flat { rows: r, w: gw, .. }),
                        ) => {
                            assert_eq!(r.get(), rows, "{to:?} sticks {sticks} entries {entries}");
                            assert_eq!(gw.elems(), w as u32);
                        }
                        (
                            Expected::Restickify { t_rows },
                            Ok(LandingFrame::Restickify {
                                t_rows: t,
                                rows: per_entry,
                                w: gw,
                                ..
                            }),
                        ) => {
                            assert_eq!(t.get(), t_rows, "{to:?} sticks {sticks} entries {entries}");
                            // the stored per-entry rows are the division the law guarantees exact
                            assert_eq!(
                                per_entry.get(),
                                t_rows / entries,
                                "{to:?} sticks {sticks} entries {entries}"
                            );
                            assert_eq!(gw.elems(), w as u32);
                        }
                        (exp, got) => panic!(
                            "{to:?} sticks {sticks} entries {entries}: expected {exp:?}, got {got:?}"
                        ),
                    }
                }
            }
        }
    }
}

/// ⭐ A DIM NO LANDING CAN HOLD is its own named refusal — a negative dim, or a stated extent
/// whose product overflows — never folded into the two shape refusals.
#[test]
fn a_dim_no_landing_holds_refuses_by_name() {
    let err = LandingFrame::of(&[-4, 128], plane(2), nz(4)).expect_err("-4 rows");
    assert!(
        matches!(err, FrameError::NotStatable { dim: -4 }),
        "{err:?}"
    );
    let huge = i64::MAX;
    let err = LandingFrame::of(&[huge, huge, 128], plane(2), nz(2))
        .expect_err("a product that overflows");
    assert!(matches!(err, FrameError::NotStatable { .. }), "{err:?}");
}

/// The width the frame lands: whole sticks by construction — a sub-stick width
/// has no `StickExtent`, so a frame stating one refuses by name.
#[test]
fn a_sub_stick_width_refuses_by_name() {
    let err = LandingFrame::of(&[4, 96], plane(2), nz(4)).expect_err("96 is not whole sticks");
    assert!(
        matches!(
            err,
            FrameError::NotWholeSticks {
                width: 96,
                stick: 64
            }
        ),
        "{err:?}"
    );
    let err = LandingFrame::of(&[2, 3, 130], plane(2), nz(2)).expect_err("130 is not whole sticks");
    assert!(
        matches!(err, FrameError::NotWholeSticks { width: 130, .. }),
        "{err:?}"
    );
}

/// A frame whose blocks cross a gathered entry refuses by name: `index_select`
/// keeps the entry axis whole, so each entry's plane must be a whole number of
/// the frame's blocks.
#[test]
fn a_frame_that_crosses_an_entry_refuses_by_name() {
    // rank 2: a 3-stick plane (192 elements) read 256 wide — 256 does not
    // divide 192, so the frame crosses the entry.
    let err = LandingFrame::of(&[3, 256], plane(3), nz(4))
        .expect_err("256 does not divide the 192-element plane");
    assert!(matches!(err, FrameError::CrossesEntry { .. }), "{err:?}");
    // rank 3: rows that do not tile the plane
    let err = LandingFrame::of(&[4, 5, 64], plane(2), nz(4)).expect_err("5 rows do not tile 8192");
    assert!(matches!(err, FrameError::CrossesEntry { .. }), "{err:?}");
    // rank 3: a stated total that disagrees with the entries it re-frames
    let err = LandingFrame::of(&[8, 2, 64], plane(2), nz(4)).expect_err("8 frames of 4 entries");
    assert!(matches!(err, FrameError::CrossesEntry { .. }), "{err:?}");
}

/// ⭐ ONE STICK WIDE, A BLOCK MAY SPAN ENTRIES — the split-page decode gather (one kv head's
/// page cut into whole-row entries): a `[2, 128, 64]` frame over 8 entries of 2048 elements is
/// those entries' rows back to back, the flat landing. Its near-misses still refuse: two sticks
/// wide (a stick-major block is no longer its rows), entries that are not whole rows, and a frame
/// that does not re-frame exactly the gathered bytes.
#[test]
fn one_stick_wide_a_block_may_span_whole_row_entries() {
    // 8 entries of a 32-stick (2048-element) plane, framed as 2 blocks of [128, 64]
    match LandingFrame::of(&[2, 128, 64], plane(32), nz(8)) {
        Ok(LandingFrame::Flat { entries, rows, w }) => {
            assert_eq!((entries.get(), rows.get(), w.elems()), (8, 32, 64));
        }
        other => panic!("expected the flat landing, got {other:?}"),
    }
    // the q side: 8 one-stick entries framed as [2, 4, 64]
    assert!(matches!(
        LandingFrame::of(&[2, 4, 64], plane(1), nz(8)),
        Ok(LandingFrame::Flat { .. })
    ));
    // two sticks wide: the block's sticks interleave the entries — still crosses
    assert!(matches!(
        LandingFrame::of(&[2, 128, 128], plane(64), nz(8)),
        Err(FrameError::CrossesEntry { .. })
    ));
    // a frame that does not re-frame exactly the gathered bytes
    assert!(matches!(
        LandingFrame::of(&[3, 128, 64], plane(32), nz(8)),
        Err(FrameError::CrossesEntry { .. })
    ));
    // the whole-entry frames are unchanged: one block an entry
    assert!(matches!(
        LandingFrame::of(&[8, 128, 64], plane(128), nz(8)),
        Ok(LandingFrame::Blocks { .. })
    ));
}

/// ⭐ ONE-ROW BLOCKS ARE THEIR ROWS — an expert bank's gathered per-channel scales, one row an
/// entry, framed `[slots, 1, n]` for the spray over each slot's rows: the row-major `[slots, n]`
/// table, restickified as the rank-2 frame is, never registered as blocks. Its near-misses: one
/// stick wide (the flat landing), one entry (the flat landing), a frame that does not re-frame the
/// gathered bytes, and rows above one (the blocks it states).
#[test]
fn one_row_blocks_are_their_rows_rank_two_frame() {
    match LandingFrame::of(&[8, 1, 128], plane(2), nz(8)) {
        Ok(LandingFrame::Restickify {
            entries,
            t_rows,
            rows,
            w,
        }) => {
            assert_eq!(
                (entries.get(), t_rows.get(), rows.get(), w.elems()),
                (8, 8, 1, 128)
            );
        }
        other => panic!("expected the restickify of the rows, got {other:?}"),
    }
    assert!(matches!(
        LandingFrame::of(&[8, 1, 64], plane(1), nz(8)),
        Ok(LandingFrame::Flat { .. })
    ));
    assert!(matches!(
        LandingFrame::of(&[1, 1, 128], plane(2), nz(1)),
        Ok(LandingFrame::Flat { .. })
    ));
    assert!(matches!(
        LandingFrame::of(&[4, 1, 128], plane(2), nz(8)),
        Err(FrameError::CrossesEntry { .. })
    ));
    assert!(matches!(
        LandingFrame::of(&[8, 2, 128], plane(4), nz(8)),
        Ok(LandingFrame::Blocks { .. })
    ));
}

/// ⭐ THE CHUNK ITERATOR'S OWN LAW — every total entry count from 1 to 200
/// chunks into runs of at most one index stick (32 entries), summing back to
/// the total, with contiguous bases in whole index sticks.
#[test]
fn the_chunk_iterator_covers_one_to_two_hundred() {
    let stick = 32u32; // one SenUint32 stick of entries — ENTRIES_PER_OP
    for n in 1..=200u32 {
        let mut sum = 0u32;
        let mut base = 0u32;
        let legs = GatherEntries::chunks(nz(n)).collect::<Vec<_>>();
        assert!(!legs.is_empty(), "n = {n}");
        for (i, (b, run)) in legs.into_iter().enumerate() {
            assert!(run.get() >= 1 && run.get() <= stick, "n = {n} leg {i}");
            assert_eq!(b.entries(), base, "n = {n} leg {i}: bases are contiguous");
            assert!(
                b.entries().is_multiple_of(stick),
                "n = {n} leg {i}: a base is a whole index stick in"
            );
            base += run.get();
            sum += run.get();
        }
        assert_eq!(sum, n, "n = {n}");
    }
}

/// A `GatherEntries` past one index stick is unwritable: the type's only
/// constructor is the chunk iterator, and every run it yields is ≤ the stick.
/// `StickExtent` is the same law for widths (the reuse this build stands on).
#[test]
fn the_extents_are_whole_by_construction() {
    assert_eq!(
        StickExtent::<Fp16>::new(64).unwrap().stick_count(),
        1,
        "the existing StickExtent is the width type"
    );
    assert!(
        StickExtent::<Fp16>::new(65).is_err(),
        "sub-stick widths do not exist"
    );
}

/// ⭐ THE SAME FRAME AT ANOTHER FORMAT — `in_format` keeps the variant, every extent and the legs,
/// and re-types only the width: a 128-wide frame is one fp8 stick; a 64-wide one is not whole fp8
/// sticks, and the width's own type is what refuses it.
#[test]
fn a_frame_in_another_format_keeps_its_blocks_and_the_width_type_refuses() {
    // granite-3.1-8b's decode page read: 8 entries of one [64, 128] block.
    let f16 = LandingFrame::of(&[8, 64, 128], plane(128), nz(8)).expect("the decode page frame");
    let f8: LandingFrame<Fp8> = f16.in_format::<Fp8>().expect("128 is one fp8 stick");
    assert_eq!(f8.entries(), f16.entries());
    assert_eq!(f8.landing_rows(), f16.landing_rows());
    assert_eq!(f8.elems_per_entry(), f16.elems_per_entry());
    assert_eq!(f8.width().elems(), 128);
    assert_eq!(f8.width().stick_count(), 1);
    assert!(matches!(f8, LandingFrame::Blocks { .. }));
    assert_eq!(
        f8.legs()
            .map(|(_, r, o)| (r.get(), o.get()))
            .collect::<Vec<_>>(),
        f16.legs()
            .map(|(_, r, o)| (r.get(), o.get()))
            .collect::<Vec<_>>(),
        "the legs are the same entries at the same element offsets"
    );
    // A 64-wide frame is whole fp16 sticks and not whole fp8 sticks.
    let narrow = LandingFrame::of(&[8, 64, 64], plane(64), nz(8)).expect("a 64-wide page frame");
    assert_eq!(
        narrow.in_format::<Fp8>().map(drop),
        Err(FrameError::NotWholeSticks {
            width: 64,
            stick: 128
        })
    );
}

/// ⭐ A LANDING ADDRESSES AS ITS BLOCKS UNDER EVERY DIVISION — the start of `(block, row, col)` is
/// the block, then the block's stick-major `(row, col)`: a block-granular corner is the block's base
/// (the flat start the gather's division always gave), and a row- or column-split corner lands
/// inside the block's stick planes, never at a flat `row·cols`. granite's decode page: 8 blocks of
/// `[128, 128]` fp16 (two stick planes of `128·64`), and the fp8 page (one stick a row).
#[test]
fn a_page_landing_addresses_as_its_blocks_under_every_division() {
    use ktir_superdsc::superdsc_opspec::{Df, PageLanding};
    let f16 = PageLanding::of(8, 128, 128, Df::Fp16);
    assert_eq!(
        f16.off(3, 0, 0),
        3 * 128 * 128,
        "a block-granular corner is the block's base"
    );
    assert_eq!(
        f16.off(0, 32, 0),
        32 * 64,
        "row 32, stick 0: one stick a row"
    );
    assert_eq!(
        f16.off(0, 32, 64),
        128 * 64 + 32 * 64,
        "row 32, stick 1: the second plane"
    );
    assert_eq!(f16.off(0, 4, 0), 4 * 64, "the prefill core-1 corner");
    assert_eq!(
        f16.declared(),
        None,
        "several blocks declare none of their own"
    );
    let fp8 = PageLanding::of(8, 128, 128, Df::Fp8);
    assert_eq!(
        fp8.off(0, 32, 0),
        32 * 128,
        "one fp8 stick a row: row-major"
    );
    let one = PageLanding::of(1, 128, 128, Df::Fp16);
    assert!(
        one.declared().is_some(),
        "one block several sticks wide declares its block"
    );
    assert_eq!(
        PageLanding::of(1, 128, 64, Df::Fp16).declared(),
        None,
        "one stick declares none"
    );
}
