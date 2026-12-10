//! B9 — ONE SESSION'S DEVICE ALLOCATIONS, AS DATA.
//!
//! A session's runtime must know every region it will allocate BEFORE it allocates one on a
//! role whose regions are opened ahead of its backend (a VF opens and sizes its regions, then
//! serves its runtime over them), while the PF's [`Executor::prepare`](crate::superdsc_exec)
//! has always allocated as it walked. The bridge is not a second walk: it is this plan — the
//! enumeration of a session's device allocations in prepare's own order, sized by the same
//! helpers the walk always read ([`staging_extent`], [`SegmentHold`], `ProgImage::alloc_bytes`)
//! — stated ONCE here and CONSUMED BY PREPARE ITSELF, the WalkCanvas precedent: a plan twin
//! checked at boot would be the second statement this codebase already killed once in
//! `cb_plan`. What prepare allocates IS the plan, by construction; there is no parity left to
//! prove at load.
//!
//! The VF's open reads the plan the other way — [`DevicePlan::entries`], the same sequence
//! walked to size its regions — so the two roles' facts cannot drift either.

use anyhow::{Result, anyhow};
use flex_rs::memory_region::MemoryType;
use scratchy_spyre_bundle::{ProgImage, SegmentHold};
use scratchy_target_spyre::bundle_code::NUM_SEGMENTS;

use crate::runtime::{ByteOffset, ByteSize, Chunk0, DevAddr, prog_offset_base};
use crate::superdsc_exec::{
    LaunchLists, ListSel, SEG_INTERMEDIATE, SEG_KV, SEG_WEIGHT, SegIdx, staging_extent,
};

/// ⭐ THE PROGRAM'S VA SEGMENT — the device's EIGHTH, outside [`SegIdx`]: the executor's
/// model packs 7 tensor segments (`Seg<7>`, indices 0..6) over the device's 8 VA segments,
/// and the vendor's addressing law puts the program in the last one (`compute_pair`'s
/// `Segment::new(7)`, flex-rs's `TENSOR_SEGMENTS` doc: "the XLAT has seven tensor segments
/// (0..=6; the program owns segment 7)"). A `SegIdx` cannot name it BY CONSTRUCTION — the
/// type's own law — so the plan's segment fact is the vendor's own number, stated once here.
pub const PROGRAM_VA_SEGMENT: usize = 7;

/// ⭐ THE DEVICE'S VA SEGMENT COUNT — the executor's 7 packed tensor segments plus the
/// program's ([`PROGRAM_VA_SEGMENT`]): every segment a VF's region table can key by. The
/// count the vendor states for snt1p0 (8 VA segments; ktir-core's `DeviceGen` citation).
pub const VA_SEGMENTS: usize = NUM_SEGMENTS + 1;

/// ⭐ B8 — THE VA SEGMENT SLOT AN ALLOCATION IS FOR. The vendor's VF addressing law makes the
/// slot a real fact, not a label: a VF chunk resolves through the region table's SEGMENT
/// assignment (`compute_pair`: tensor `i` in segment `i`, the program in segment 7), and
/// region id = allocation index — so every window scratchy cuts of segment `i` must carry
/// segment `i`'s region, and the role's alloc door needs to know WHICH segment an allocation
/// serves to place it at all. The PF's placement law is the `FlexAllocator`'s and ignores the
/// slot; the VF's pools by it. Banks are named by the segment they extend (the weight
/// segment's), programs by the list and op that will upload into them (segment 7's).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AllocSlot {
    /// Positional segment `i` — `tensor_allocs[i]`'s region.
    Segment(SegIdx),
    /// Weight bank `b` — bank `b + 1` of the weight segment, which the banks ARE.
    WeightBank(usize),
    /// KV bank `b` past bank 0 — the KV segment's per-layer pools.
    KvBank(usize),
    /// The program allocation of list `sel`'s op `i` — segment 7's region.
    Program(ListSel, usize),
    /// A slotless allocation — a probe's scratch, never a plan entry. The VF's alloc door
    /// refuses it by name (its regions are segment-keyed by the vendor's law); the PF's
    /// ignores the slot entirely.
    Scratch,
}

impl AllocSlot {
    /// The VA segment this slot's allocation serves — the VF's region-keying fact (B8):
    /// `Segment(i)` at `i`, a weight bank at the weight segment, a KV bank at the KV segment,
    /// a program at [`PROGRAM_VA_SEGMENT`]. `None` for the slotless arm: it names no segment
    /// to key by.
    pub fn segment(self) -> Option<usize> {
        match self {
            Self::Segment(i) => Some(i.get()),
            Self::WeightBank(_) => Some(SEG_WEIGHT.get()),
            Self::KvBank(_) => Some(SEG_KV.get()),
            Self::Program(_, _) => Some(PROGRAM_VA_SEGMENT),
            Self::Scratch => None,
        }
    }
}

/// The slot's own name — the region refusals' vocabulary (`Unassigned`/`Exhausted` name
/// the slot the plan walked, so a refusal reads as the plan does).
impl std::fmt::Display for AllocSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Segment(i) => write!(f, "segment {}", i.get()),
            Self::WeightBank(b) => write!(f, "weight bank {}", b + 1),
            Self::KvBank(b) => write!(f, "KV bank {}", b + 1),
            Self::Program(sel, i) => write!(f, "the program of list {sel:?} op {i}"),
            Self::Scratch => write!(f, "a slotless scratch"),
        }
    }
}

/// How the DevAddr a slot stores is cut from the allocation the role's door returned. The
/// whole-allocation case is the common one; the weight regions carry the odd-page stagger law
/// ([`SegmentHold::weight_window`]) — stated here ONCE as data, applied by [`DeviceAlloc::place`]
/// on BOTH roles, computed against the allocation's own base because the stagger depends on
/// where the region landed.
#[derive(Clone, Copy, Debug)]
pub enum AllocCut {
    /// The whole reservation.
    Whole,
    /// The odd-page stagger — [`SegmentHold::weight_window`] of `extent` logical bytes, at the
    /// reservation's own base.
    Stagger { hold: SegmentHold, extent: u64 },
    /// A program's placement facts — the resolved [`ProgImage`] the plan read through the ONE
    /// door (`prog_image`), carried so the upload consumes the same value it sized the
    /// reservation from, never a second read.
    Program { img: ProgImage },
}

/// One session device allocation: its slot, its kind, the bytes the role's alloc door must
/// reserve for it, and how the stored address is cut from that reservation.
#[derive(Clone, Copy, Debug)]
pub struct DeviceAlloc {
    pub(crate) slot: AllocSlot,
    pub(crate) kind: MemoryType,
    /// The bytes the role's alloc door reserves for this slot — computed through the SAME
    /// helpers prepare's loops always read; the plan states results, never a second law.
    pub(crate) reserve: u64,
    pub(crate) cut: AllocCut,
}

impl DeviceAlloc {
    /// The bytes the role's alloc door reserves for this slot — the plan's own statement,
    /// for a consumer that must ask the door for EXACTLY what the plan sized (the VF's
    /// pool places a plan entry by its slot and its cover, so a probe consuming a plan
    /// reads the reserve from the plan, never re-derives the extent).
    pub const fn reserve(&self) -> u64 {
        self.reserve
    }

    /// ⭐ THE ADDRESS THIS SLOT STORES — the allocation the role's door returned, cut as this
    /// slot's law says. The stagger arm is the weight region's own cut, stated here: the
    /// reservation was sized by `weight_region_bytes` at construction, and the window is
    /// `weight_window` of the reservation the door actually placed, so the two cannot disagree.
    pub fn place(&self, whole: DevAddr) -> Result<DevAddr> {
        match self.cut {
            AllocCut::Whole | AllocCut::Program { .. } => Ok(whole),
            AllocCut::Stagger { hold, extent } => {
                let c0 = whole.chunk0().ok_or_else(|| {
                    anyhow!(
                        "a weight region's allocation is not one chunk — the stagger law \
                         (weight_window) reads its base"
                    )
                })?;
                let w = hold.weight_window(extent, c0.offset.0);
                Ok(DevAddr::from_chunk(Chunk0 {
                    offset: ByteOffset(c0.offset.0 + w.skip),
                    size: ByteSize(w.size),
                    ..c0
                }))
            }
        }
    }
}

/// One session's device allocations, in prepare's own order — programs first (list by list,
/// op by op), then the segments in natural order, then the weight banks, then the KV banks.
/// THE order the executor allocates in; a role that pre-sizes from it ([`Self::entries`])
/// and a role that allocates as it walks both read this one sequence.
pub struct DevicePlan {
    allocs: Vec<DeviceAlloc>,
}

impl DevicePlan {
    /// ⭐ THE constructor — the bundle's allocations for a session holding its segments as
    /// `seg_borrowed` says. Every size comes from the law that always stated it:
    /// `prog_image(...).alloc_bytes()` for programs ([`prog_offset_base`] the one base),
    /// `staging_extent(alloc_bytes(...))` for segments, `weight_region_bytes` for the
    /// weight-holding ones, and the KV banks' own extents verbatim. A program whose
    /// `job_bin_ptr` names no bootstrap offset is refused HERE — the same refusal, moved to
    /// the earliest door that reads the fact.
    pub fn of<T: ktir_superdsc::collective::Tp>(
        code: &scratchy_spyre_bundle::BundleCode<'_, T>,
        lists: &LaunchLists<T>,
        seg_borrowed: &[bool; NUM_SEGMENTS],
    ) -> Result<Self> {
        let mut allocs = Vec::new();
        // ── Programs first, in the lists' one enumeration. ──
        for (sel, ops) in lists.lists() {
            for (i, op) in ops.iter().enumerate() {
                let img = op.code.prog_image(prog_offset_base()).ok_or_else(|| {
                    anyhow!(
                        "program job_bin_ptr {:#x} is below PROG_OFFSET_BASE {:#x}",
                        op.code.job_bin_ptr,
                        prog_offset_base()
                    )
                })?;
                allocs.push(DeviceAlloc {
                    slot: AllocSlot::Program(sel, i),
                    kind: MemoryType::Program,
                    reserve: img.alloc_bytes(),
                    cut: AllocCut::Program { img },
                });
            }
        }
        // ── ONE device region per tensor segment, natural order (`Seg::all` IS 0..N). Even an
        //    empty segment gets a 128 B placeholder so `tensor_allocs` stays POSITIONAL. ──
        for (seg, &bytes) in SegIdx::all().zip(code.layout.segment_bytes.iter()) {
            let hold = if seg_borrowed[seg.get()] {
                SegmentHold::Borrowed
            } else {
                SegmentHold::Allocated
            };
            // A segment that holds weights (`WeightTail::holds_weights`: the weight segment and
            // a spilled tail's slot) begins on an odd page; its reservation carries the one
            // stagger page its window may skip. Every other segment's region is born at the
            // page-rounded extent its host shadow is (`staging_extent`'s law).
            let (reserve, cut) = if code.layout.weight_tail.holds_weights(seg.get()) {
                (
                    hold.weight_region_bytes(bytes),
                    AllocCut::Stagger {
                        hold,
                        extent: bytes,
                    },
                )
            } else {
                (staging_extent(hold.alloc_bytes(bytes)), AllocCut::Whole)
            };
            allocs.push(DeviceAlloc {
                slot: AllocSlot::Segment(seg),
                kind: MemoryType::Tensor,
                reserve,
                cut,
            });
        }
        // ── ONE ALLOCATION PER EXTRA WEIGHT BANK, immediately after the weight segment's own —
        //    banks ARE the weight segment, split because a region is capped at 16 GiB while the
        //    addresses are not. ──
        for (b, &bytes) in code.layout.weight_bank_bytes.iter().enumerate() {
            let hold = if seg_borrowed[SEG_WEIGHT.get()] {
                SegmentHold::Borrowed
            } else {
                SegmentHold::Allocated
            };
            allocs.push(DeviceAlloc {
                slot: AllocSlot::WeightBank(b),
                kind: MemoryType::Tensor,
                reserve: hold.weight_region_bytes(bytes),
                cut: AllocCut::Stagger {
                    hold,
                    extent: bytes,
                },
            });
        }
        // ── ONE ALLOCATION PER LAYER PAST BANK 0 — each layer's KV pools are their own extent.
        //    A borrowing session takes the owner's regions and allocates none. ──
        if !seg_borrowed[SEG_KV.get()] {
            for (b, &bytes) in code.layout.kv_bank_bytes.iter().enumerate() {
                allocs.push(DeviceAlloc {
                    slot: AllocSlot::KvBank(b),
                    kind: MemoryType::Tensor,
                    reserve: bytes,
                    cut: AllocCut::Whole,
                });
            }
        }
        Ok(Self { allocs })
    }

    /// The plan's entries, in order — the sequence prepare walks and the VF's open sizes its
    /// regions from (each entry's slot names the VA segment its region serves, B8).
    pub fn entries(&self) -> &[DeviceAlloc] {
        &self.allocs
    }

    /// ⭐ THE SCRATCH PLAN — one segment entry, for a consumer with no bundle (step 5's
    /// `fill_zero_probe` VF leg). A probe's device buffer is a lone region on the role that
    /// sizes its regions from plans (the VF), so the probe states it as the plan it is: the
    /// SAME law [`Self::of`] states for every segment entry — the page-rounded staging
    /// extent, cut whole — stated for the one entry a scratch is, never a second sizing law
    /// at the probe. The segment is the first tensor segment (seg0, the intermediate
    /// segment's own index): a lone buffer's natural home, the segment `SegIdx::all()`
    /// opens first.
    pub fn scratch_segment(bytes: u64) -> Self {
        Self {
            allocs: vec![DeviceAlloc {
                slot: AllocSlot::Segment(SEG_INTERMEDIATE),
                kind: MemoryType::Tensor,
                reserve: staging_extent(bytes),
                cut: AllocCut::Whole,
            }],
        }
    }
}
