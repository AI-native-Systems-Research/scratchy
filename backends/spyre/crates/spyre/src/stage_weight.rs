// SPDX-License-Identifier: Apache-2.0
//! Device-tile weight staging — the pure walk that lays a host weight out in the device TILE
//! layout the PT systolic array reads, lifted out of C++ (`sdsc_stage_weight_tiled`).
//!
//! The walk is DERIVED ENTIRELY from the `RetileDescriptor` the emitter wrote into
//! `bundle_layout.json` `kernel_weights` (itself emitted solely from the Rust `DeviceTileLayout`
//! witness — the same one the per-core address derives from, so producer and consumer cannot
//! diverge). Iterate device coordinates in contiguous `device_size` order (`lin` = device offset);
//! host offset = Σ coord·stride_map. For a `[in,out]` KERNEL: device_size `[out/64, in, 64]`,
//! stride_map `[64, out, 1]` → device(t,i,s) = host(i, t·64+s), the contiguous out-stick-tile
//! layout. No hardcoded geometry.
//!
//! The output is the original walk's byte for byte, for every stride map: one law (device
//! element `lin` reads host `Σ coord·stride`), walked in device order a row at a time with the
//! host offset carried, the rows cut into pieces that run in parallel ([`stage_weight`]).

use crate::sen_convert::{IeeeF16, ieee_to_sen};

/// The element width of one staged weight, decoded ONCE at the FFI boundary.
///
/// - [`Element::Fp8`] (word_length 1): the on-disk fp8 code (E4M3) IS the device format
///   (SEN143_FP8, same bit layout), so the tile walk is a VERBATIM 1-byte gather — no convert.
///   This is the real 1-byte HBM residency (the decode bandwidth win).
/// - [`Element::F16`] (word_length 2): each element converts IEEE-fp16 → SEN169 on the way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Element {
    Fp8,
    F16,
}

impl Element {
    /// Decode the manifest's `word_length`. Anything but 1 or 2 is a manifest the walk was never
    /// written for — refuse at the boundary, don't guess.
    pub fn from_word_length(word_length: u32) -> Option<Element> {
        match word_length {
            1 => Some(Element::Fp8),
            2 => Some(Element::F16),
            _ => None,
        }
    }

    /// The bytes one element of this width occupies, on both sides of the walk.
    pub const fn bytes(self) -> usize {
        match self {
            Element::Fp8 => 1,
            Element::F16 => 2,
        }
    }
}

/// One weight's device-tile walk: (device extent, host-element stride) per device axis —
/// ONE slice, because an axis's extent and its stride are one fact, and two separate lists
/// could disagree in length. A slice, not an owned Vec — the caller owns the descriptor (at
/// runtime that is the bake's [`crate::bundle_code::KernelWeight::axes`]; the C++ shim consumes
/// the serialized `RetileDescriptor`, a separate artifact).
#[derive(Clone, Copy, Debug)]
pub struct RetileWalk<'a> {
    pub axes: &'a [(u64, u64)],
}

impl<'a> RetileWalk<'a> {
    /// Total device elements = prod(extents).
    pub const fn total_elems(&self) -> usize {
        let (mut n, mut i) = (1u64, 0);
        while i < self.axes.len() {
            n *= self.axes[i].0;
            i += 1;
        }
        n as usize
    }

    /// The walk as rows: the innermost device axis's (extent, host stride) — a row — and the
    /// outer axes the rows step over. A rank-0 walk is one row of one element at host 0.
    fn rows(&self) -> ((usize, usize), &'a [(u64, u64)]) {
        match self.axes.split_last() {
            Some((&(run, hstep), outer)) => ((run as usize, hstep as usize), outer),
            None => ((1, 1), &[]),
        }
    }
}

/// Fixtures and harnesses spell walks the way the emitter does — an extent list, then a
/// stride list — and this pairs them into the walk's one slice.
#[cfg(any(test, kani))]
fn axes_of(ds: &[u64], sm: &[u64]) -> Vec<(u64, u64)> {
    ds.iter().zip(sm).map(|(&d, &s)| (d, s)).collect()
}

/// The device bytes one parallel piece of a walk writes, at most — a hand-tuned constant: a
/// piece is whole device rows, and a row wider than this is a piece of its own. Small enough
/// that one weight's walk spreads over every core, large enough that a piece's start (one
/// mixed-radix decode of its first row) is noise against its copy.
pub(crate) const WALK_PIECE_BYTES: usize = 1 << 20;

/// ⭐ THE STAGING WALK: read `host` (the on-disk layout, IEEE-fp16 or fp8 bytes) and write `dev`
/// (the device tile layout, SEN bytes), element `lin` of the device reading host element
/// `Σ coord·stride` — every stride map, one law. The device is written in order, ROW by row (a
/// row is the innermost device axis): a row whose host elements are consecutive (innermost
/// stride 1) is one block copy/convert, any other a strided gather, and the host offset of the
/// next row is carried incrementally (a stride per step, an axis's whole span on carry) — no
/// dot product per row or element. The rows are cut into pieces of [`WALK_PIECE_BYTES`] and
/// the pieces run in parallel ([`walk_rows`]): each piece is a contiguous run of `dev`, so the
/// pieces' writes are disjoint by construction.
///
/// `host` and `dev` are in ELEMENTS of `elem` width: `dev` holds `walk.total_elems()` of them
/// and `host` every offset the walk reaches (the caller has measured it against its fit).
pub fn stage_weight(host: &[u8], dev: &mut [u8], walk: RetileWalk<'_>, elem: Element) {
    use rayon::prelude::*;
    let ((run, _), _) = walk.rows();
    let row = run * elem.bytes();
    let piece_rows = (WALK_PIECE_BYTES / row.max(1)).max(1);
    dev[..walk.total_elems() * elem.bytes()]
        .par_chunks_mut((piece_rows * row).max(1))
        .enumerate()
        .for_each(|(i, out)| walk_rows(host, out, walk, i * piece_rows, elem));
}

/// The walk's rows from device row `first` on, written into `out` (exactly the rows it holds):
/// the first row's coordinate over the outer axes is `first` in their mixed radix, its host
/// offset the dot product of that coordinate once, and every later row's offset carried
/// incrementally. [`stage_weight`] runs it over each of its pieces; a whole walk is the piece
/// that starts at row 0.
fn walk_rows(host: &[u8], out: &mut [u8], walk: RetileWalk<'_>, first: usize, elem: Element) {
    let ((run, hstep), outer) = walk.rows();
    let mut coord = vec![0u64; outer.len()];
    let mut rest = first as u64;
    for (c, &(extent, _)) in coord.iter_mut().zip(outer).rev() {
        *c = rest % extent;
        rest /= extent;
    }
    let mut h: usize = coord
        .iter()
        .zip(outer)
        .map(|(&c, &(_, stride))| (c * stride) as usize)
        .sum();
    for row in out.chunks_exact_mut(run * elem.bytes()) {
        match (elem, hstep) {
            (Element::Fp8, 1) => row.copy_from_slice(&host[h..h + run]),
            (Element::Fp8, _) => {
                for (j, d) in row.iter_mut().enumerate() {
                    *d = host[h + j * hstep];
                }
            }
            (Element::F16, _) => {
                for (j, d) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let at = (h + j * hstep) * 2;
                    let x = u16::from_le_bytes([host[at], host[at + 1]]);
                    *d = ieee_to_sen(IeeeF16::new(x)).get().to_le_bytes();
                }
            }
        }
        for (c, &(extent, stride)) in coord.iter_mut().zip(outer).rev() {
            *c += 1;
            h += stride as usize;
            if *c < extent {
                break;
            }
            *c = 0;
            h -= (stride * extent) as usize;
        }
    }
}

// ── Kani proofs: the walk over SYMBOLIC shapes/strides, which the fixed-shape unit tests below
//    cannot pin. (`sen_convert` needs no Kani — its domain is 2^16 and the unit tests enumerate
//    ALL of it, which is complete verification.) Run with `cargo kani -p scratchy-target-spyre`.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Reference walk: per-element dot-product offset, no fast path — definitionally the layout.
    fn naive(host: &[u8], walk: RetileWalk<'_>, elem: Element) -> Vec<u8> {
        let total = walk.total_elems();
        let mut dev = vec![0u8; total * elem.bytes()];
        let rank = walk.axes.len();
        let mut coord = vec![0u64; rank];
        for lin in 0..total {
            let hoff: usize = coord
                .iter()
                .zip(walk.axes.iter().map(|&(_, s)| s))
                .map(|(&c, &s)| c * s)
                .sum::<u64>() as usize;
            match elem {
                Element::Fp8 => dev[lin] = host[hoff],
                Element::F16 => {
                    let x = u16::from_le_bytes([host[hoff * 2], host[hoff * 2 + 1]]);
                    let v =
                        crate::sen_convert::ieee_to_sen(crate::sen_convert::IeeeF16::new(x)).get();
                    dev[lin * 2..lin * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            for r in (0..rank).rev() {
                coord[r] += 1;
                if coord[r] < walk.axes[r].0 {
                    break;
                }
                coord[r] = 0;
            }
        }
        dev
    }

    /// The walk cut at device row `cut` — `walk_rows` over rows `[0, cut)` from row 0, then over
    /// the rest from row `cut` — exactly as [`stage_weight`] runs its pieces (rayon aside, which
    /// Kani does not model: the pieces are disjoint `dev` chunks, so their order is not in the
    /// claim).
    fn cut_walk(host: &[u8], walk: RetileWalk<'_>, elem: Element, cut: usize) -> Vec<u8> {
        let ((run, _), _) = walk.rows();
        let row = run * elem.bytes();
        let mut dev = vec![0u8; walk.total_elems() * elem.bytes()];
        let (head, tail) = dev.split_at_mut(cut * row);
        walk_rows(host, head, walk, 0, elem);
        walk_rows(host, tail, walk, cut, elem);
        dev
    }

    /// The row walk, cut at ANY row, produces BYTE-IDENTICAL output to the per-element
    /// definition, for every rank-3 shape/stride within bounds — a piece's start decoded from
    /// its row number lands where the carried walk would have, and no stride map reads out of
    /// bounds (an OOB index would be a Kani failure). fp8 exercises the block copy (innermost
    /// stride 1) and the gather (any other).
    #[kani::proof]
    #[kani::unwind(30)]
    fn fast_path_equals_naive_fp8() {
        const R: usize = 3;
        let mut ds = [0u64; R];
        let mut sm = [0u64; R];
        for r in 0..R {
            let d: u64 = kani::any();
            kani::assume((1..=3).contains(&d));
            ds[r] = d;
            let s: u64 = kani::any();
            kani::assume((0..=4).contains(&s));
            sm[r] = s;
        }
        // Host must cover the largest reachable offset: Σ (dim-1)·stride + 1.
        let max_off: u64 = (0..R).map(|r| (ds[r] - 1) * sm[r]).sum::<u64>() + 1;
        let host: Vec<u8> = (0..max_off as u8).collect();
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let cut: usize = kani::any();
        kani::assume(cut <= (ds[0] * ds[1]) as usize);
        assert_eq!(
            cut_walk(&host, walk, Element::Fp8, cut),
            naive(&host, walk, Element::Fp8)
        );
    }

    /// Same equivalence for the f16 branch (row convert vs per-element convert), over symbolic
    /// rank-2 shapes, a symbolic cut and symbolic element bits.
    #[kani::proof]
    #[kani::unwind(12)]
    fn fast_path_equals_naive_f16() {
        const R: usize = 2;
        let mut ds = [0u64; R];
        let mut sm = [0u64; R];
        for r in 0..R {
            let d: u64 = kani::any();
            kani::assume((1..=2).contains(&d));
            ds[r] = d;
            let s: u64 = kani::any();
            kani::assume((0..=3).contains(&s));
            sm[r] = s;
        }
        let max_off: u64 = (0..R).map(|r| (ds[r] - 1) * sm[r]).sum::<u64>() + 1;
        let mut host = vec![0u8; (max_off as usize) * 2];
        for b in host.iter_mut() {
            *b = kani::any();
        }
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let cut: usize = kani::any();
        kani::assume(cut <= ds[0] as usize);
        assert_eq!(
            cut_walk(&host, walk, Element::F16, cut),
            naive(&host, walk, Element::F16)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference walk: per-element, no fast path — what the C++ non-contig branch does.
    fn naive(host: &[u8], walk: RetileWalk<'_>, elem: Element) -> Vec<u8> {
        let wl = match elem {
            Element::Fp8 => 1,
            Element::F16 => 2,
        };
        let total = walk.total_elems();
        let mut dev = vec![0u8; total * wl];
        let rank = walk.axes.len();
        let mut coord = vec![0u64; rank];
        for lin in 0..total {
            let hoff: usize = coord
                .iter()
                .zip(walk.axes.iter().map(|&(_, s)| s))
                .map(|(&c, s)| c * s)
                .sum::<u64>() as usize;
            match elem {
                Element::Fp8 => dev[lin] = host[hoff],
                Element::F16 => {
                    let x = u16::from_le_bytes([host[hoff * 2], host[hoff * 2 + 1]]);
                    let v = ieee_to_sen(IeeeF16::new(x)).get();
                    dev[lin * 2..lin * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            for r in (0..rank).rev() {
                coord[r] += 1;
                if coord[r] < walk.axes[r].0 {
                    break;
                }
                coord[r] = 0;
            }
        }
        dev
    }

    /// The kernel layout the doc comment names: `[in, out] = [4, 8]` host, device
    /// `[out/64→2, in→4, 64→4]` with stride_map `[4, 8, 1]` (stick 4 to keep the test small) —
    /// device(t,i,s) = host(i, t·4+s). Fast path (innermost stride 1) must equal the naive walk.
    #[test]
    fn f16_tile_matches_naive() {
        let (inn, out, stick) = (4u64, 8u64, 4u64);
        let host: Vec<u8> = (0..(inn * out) as u16)
            .flat_map(|i| (0x3C00 + i).to_le_bytes()) // distinct finite fp16 values
            .collect();
        let ds = [out / stick, inn, stick];
        let sm = [stick, out, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::F16);
        assert_eq!(dev, naive(&host, walk, Element::F16));
        // spot-check the permutation itself: device(t=1, i=2, s=3) = host(i=2, o=1·4+3=7)
        let lin = ((inn + 2) * stick + 3) as usize;
        let hoff = (2 * out + 7) as usize;
        let want = ieee_to_sen(IeeeF16::new(0x3C00 + hoff as u16)).get();
        assert_eq!(u16::from_le_bytes([dev[lin * 2], dev[lin * 2 + 1]]), want);
    }

    /// The fp8 packed-tile walk `[n/64, k/2, 64, 2]` / `[64k, 2, k, 1]` — the boot's commonest
    /// walk, a row of TWO BYTES (innermost stride 1: a block copy per row). Scaled to keep the
    /// test fast — the stride law is the claim, not the magnitude.
    #[test]
    fn packed_tile_walk_matches_naive_fp8() {
        let ds = [4u64, 8, 4, 2];
        let sm = [64u64, 2, 16, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        // Distinct bytes: identity is host offset — a wrong law reads a different byte.
        let host: Vec<u8> = (0..ds.iter().product::<u64>() as usize)
            .map(|x| (x % 251) as u8)
            .collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8));
    }

    /// The f16 embedding's shape `[800, 2048, 64]` / `[131072, 1, 2048]`: the innermost device
    /// axis has host stride 2048, so every row is a strided gather. Scaled; both widths.
    #[test]
    fn strided_row_walk_matches_naive() {
        let ds = [3u64, 4, 2];
        let sm = [8u64, 1, 4];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let host8: Vec<u8> = (0..24u8).collect();
        let mut dev8 = vec![0u8; 24];
        stage_weight(&host8, &mut dev8, walk, Element::Fp8);
        assert_eq!(dev8, naive(&host8, walk, Element::Fp8));

        let host16: Vec<u8> = (0..24u16)
            .flat_map(|i| (0x4000 + i).to_le_bytes())
            .collect();
        let mut dev16 = vec![0u8; 48];
        stage_weight(&host16, &mut dev16, walk, Element::F16);
        assert_eq!(dev16, naive(&host16, walk, Element::F16));
    }

    /// The packed tile's shape with f16 elements: every row converts through `ieee_to_sen`
    /// exactly as the naive walk converts it.
    #[test]
    fn packed_tile_walk_matches_naive_f16() {
        let ds = [4u64, 8, 4, 2];
        let sm = [64u64, 2, 16, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let host: Vec<u8> = (0..ds.iter().product::<u64>() as u16)
            .flat_map(|i| (0x3C00 + i).to_le_bytes())
            .collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::F16);
        assert_eq!(dev, naive(&host, walk, Element::F16));
    }

    /// Stride maps that are no permutation of the host — a gapped stride, a broadcast (two
    /// axes at stride 1), a non-1 innermost stride — are the same law and stage exactly the
    /// naive walk. The host stays whole: such a walk can reach offsets past its total, so
    /// neither the walker nor the naive reference may be handed a slice.
    #[test]
    fn gapped_broadcast_and_strided_tail_walks_match_naive() {
        let ds = [4u64, 8, 4, 2];
        let miss_axes = axes_of(&ds, &[64u64, 2, 17, 1]);
        let bcast_axes = axes_of(&[4u64, 8, 4], &[32u64, 1, 1]);
        let tail_axes = axes_of(&[4u64, 8, 4, 2], &[64u64, 2, 16, 3]);
        let host: Vec<u8> = (0..1024usize).map(|x| (x % 251) as u8).collect();
        for axes in [&miss_axes, &bcast_axes, &tail_axes] {
            let walk = RetileWalk { axes };
            let mut dev = vec![0u8; walk.total_elems()];
            stage_weight(&host, &mut dev, walk, Element::Fp8);
            assert_eq!(dev, naive(&host, walk, Element::Fp8));
        }
    }

    /// A walk of many pieces: 4 MiB of fp8 packed tiles, so [`stage_weight`] cuts it into
    /// several [`WALK_PIECE_BYTES`] pieces whose first rows fall mid-axis on every outer axis —
    /// each piece's decoded start must land where the carried walk would have.
    #[test]
    fn a_walk_of_many_pieces_matches_naive() {
        let (n, k) = (64u64 * 16, 4096u64);
        let ds = [n / 64, k / 2, 64, 2];
        let sm = [64 * k, 2, k, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        assert!(walk.total_elems() > 3 * WALK_PIECE_BYTES);
        let host: Vec<u8> = (0..walk.total_elems()).map(|x| (x % 251) as u8).collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8));
    }

    /// A rank-0 walk is one element: host 0 → device 0.
    #[test]
    fn a_rank_zero_walk_stages_its_one_element() {
        let walk = RetileWalk { axes: &[] };
        let host = 0x3C00u16.to_le_bytes();
        let mut dev = [0u8; 2];
        stage_weight(&host, &mut dev, walk, Element::F16);
        assert_eq!(dev, ieee_to_sen(IeeeF16::new(0x3C00)).get().to_le_bytes());
    }

    /// fp8 is a VERBATIM byte gather — no conversion.
    #[test]
    fn fp8_gather_matches_naive_and_converts_nothing() {
        let host: Vec<u8> = (0..128u8).collect();
        let ds = [2u64, 4, 16];
        let sm = [16u64, 32, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8));
        let mut sorted = dev.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted, host,
            "gather must be a permutation of the source bytes"
        );
    }

    /// A non-contiguous innermost axis takes the per-element branch; both element widths.
    #[test]
    fn non_contig_inner_axis() {
        let ds = [4u64, 4];
        let sm = [1u64, 4]; // innermost stride 4 ⇒ no fast path
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        let host8: Vec<u8> = (0..16u8).collect();
        let mut dev8 = vec![0u8; 16];
        stage_weight(&host8, &mut dev8, walk, Element::Fp8);
        assert_eq!(dev8, naive(&host8, walk, Element::Fp8));

        let host16: Vec<u8> = (0..16u16)
            .flat_map(|i| (0x4000 + i).to_le_bytes())
            .collect();
        let mut dev16 = vec![0u8; 32];
        stage_weight(&host16, &mut dev16, walk, Element::F16);
        assert_eq!(dev16, naive(&host16, walk, Element::F16));
    }

    /// ⭐⭐⭐⭐⭐ THE HEAD-MAJOR PERMUTED WALK — the o_proj copy's staging law, pinned against an
    /// INDEPENDENT re-derivation of the feature order. The contract is stated from the MODEL's
    /// semantics, not from the emitter's stride map (which is what these literals would otherwise
    /// just mirror):
    ///
    /// the attention finalize writes `out` SLAB-MAJOR — `out[s·nqh·64 + h·64 + d]` holds head
    /// `h`'s feature `s·64 + d` — so the permuted o_proj copy must put, at every device
    /// contraction position `k`, the weight column of exactly that feature. The kernel reads the
    /// staged buffer through its unchanged `[n/64, k/2, 64, 2]` view, which is itself half the
    /// claim: the restructure moves bytes at STAGING only.
    ///
    /// Geometry: granite-3.1-8b's head dim (hd=128, two feature slabs) scaled to nqh=2 — the
    /// multi-slab head dim is the whole point, so hd stays real.
    #[test]
    fn headmajor_permuted_walk_meets_the_slab_major_order() {
        const HD: u64 = 128;
        const NQH: u64 = 2;
        const K: u64 = NQH * HD; // 256
        const N: u64 = 128;
        // A row-AND-feature-dependent byte pattern: a wrong law reads a different host offset,
        // and with 32k comparisons only a collision-everywhere law could still pass.
        let host: Vec<u8> = (0..N * K)
            .map(|i| ((i / K) * 131 + (i % K) * 197) as u8)
            .collect();
        // The two walks, VERBATIM as the emitter writes them: the fp8 packed tile, and its
        // head-major refinement. `32` is POOL_STICK/2 — the k-pairs in one feature slab.
        let norm_ds = [N / 64, K / 2, 64, 2];
        let norm_sm = [64 * K, 2, K, 1];
        let perm_ds = [N / 64, HD / 64, NQH, 32, 64, 2];
        let perm_sm = [64 * K, 64, HD, 2, K, 1];
        let norm_axes = axes_of(&norm_ds, &norm_sm);
        let norm = RetileWalk { axes: &norm_axes };
        let perm_axes = axes_of(&perm_ds, &perm_sm);
        let perm = RetileWalk { axes: &perm_axes };
        assert_eq!(norm.total_elems(), perm.total_elems());
        let mut norm_dev = vec![0u8; norm.total_elems()];
        let mut perm_dev = vec![0u8; perm.total_elems()];
        stage_weight(&host, &mut norm_dev, norm, Element::Fp8);
        stage_weight(&host, &mut perm_dev, perm, Element::Fp8);

        // The KERNEL-VIEW linear offset — the same addressing for both buffers, which is the
        // "the device program is untouched" half of the claim.
        let lin = |n_stick: u64, k: u64, n_in: u64| -> usize {
            (((n_stick * (K / 2) + k / 2) * 64 + n_in) * 2 + k % 2) as usize
        };
        // The slab-major feature each device k position owns, derived from the MODEL's order:
        // k = s·nqh·64 + h·64 + d is head h's feature s·64 + d, i.e. host feature h·hd + s·64 + d.
        let pi = |k: u64| -> u64 {
            let s = k / (NQH * 64);
            let rem = k % (NQH * 64);
            let h = rem / 64;
            let d = rem % 64;
            h * HD + s * 64 + d
        };
        for n_stick in 0..N / 64 {
            for k in 0..K {
                for n_in in 0..64u64 {
                    let row = 64 * n_stick + n_in;
                    let at = lin(n_stick, k, n_in);
                    assert_eq!(
                        perm_dev[at],
                        host[(row * K + pi(k)) as usize],
                        "perm: device k={k} (row {row}) must hold head-major feature {}'s column",
                        pi(k)
                    );
                    assert_eq!(
                        norm_dev[at],
                        host[(row * K + k) as usize],
                        "norm: device k={k} (row {row}) must hold feature {k}'s column"
                    );
                }
            }
        }
        // ⛔ THE CONTRACTION IDENTITY — the restructure's whole claim as one number: o_proj's
        // output for a row is UNCHANGED. `a_slab` is what the finalize writes (the token-stream
        // activation of feature pi(k), relocated); against the permuted walk it must contract to
        // the same value the token-stream activation contracts to against the normal walk.
        let a_tok: Vec<u32> = (0..K).map(|f| (f * 73 % 251) as u32).collect();
        let a_slab: Vec<u32> = (0..K).map(|k| a_tok[pi(k) as usize]).collect();
        let row = 17u64;
        let (n_stick, n_in) = (row / 64, row % 64);
        let (mut via_perm, mut via_norm) = (0u64, 0u64);
        for k in 0..K {
            let at = lin(n_stick, k, n_in);
            via_perm += u64::from(a_slab[k as usize]) * u64::from(perm_dev[at]);
            via_norm += u64::from(a_tok[k as usize]) * u64::from(norm_dev[at]);
        }
        assert_eq!(
            via_perm, via_norm,
            "the slab-major contraction must equal the token-stream one"
        );
    }

    /// ⭐ AT ONE SLAB THE PERMUTED WALK **IS** THE FP8 PACKED WALK, byte for byte — the property
    /// that makes the mint's multi-slab gate a gate and not a behavior change: an hd=64 model's
    /// o_proj stages identically through either descriptor, so a copy minted by mistake (or a
    /// future caller at one slab) cannot corrupt anything.
    #[test]
    fn headmajor_permuted_walk_degenerates_to_the_fp8_tile_at_one_slab() {
        const HD: u64 = 64;
        const NQH: u64 = 4;
        const K: u64 = NQH * HD; // 256
        const N: u64 = 128;
        let host: Vec<u8> = (0..N * K).map(|i| (i * 37 % 251) as u8).collect();
        let norm_ds = [N / 64, K / 2, 64, 2];
        let norm_sm = [64 * K, 2, K, 1];
        let perm_ds = [N / 64, HD / 64, NQH, 32, 64, 2];
        let perm_sm = [64 * K, 64, HD, 2, K, 1];
        let norm_axes = axes_of(&norm_ds, &norm_sm);
        let norm = RetileWalk { axes: &norm_axes };
        let perm_axes = axes_of(&perm_ds, &perm_sm);
        let perm = RetileWalk { axes: &perm_axes };
        let mut norm_dev = vec![0u8; norm.total_elems()];
        let mut perm_dev = vec![0u8; perm.total_elems()];
        stage_weight(&host, &mut norm_dev, norm, Element::Fp8);
        stage_weight(&host, &mut perm_dev, perm, Element::Fp8);
        assert_eq!(perm_dev, norm_dev);
    }

    #[test]
    fn word_length_is_a_closed_set() {
        assert_eq!(Element::from_word_length(1), Some(Element::Fp8));
        assert_eq!(Element::from_word_length(2), Some(Element::F16));
        assert_eq!(Element::from_word_length(4), None);
    }

    /// ⭐⭐⭐⭐⭐ THE EXPERT BANK'S PACKED SLABS ARE DEVICE-CONTIGUOUS — the property the MoE
    /// gather copy's ENTRY UNIT is. The bank is the expert-major stack `[E·out, in]` (every expert's
    /// `[E, out, in]` bank, its per-expert fp8 files stacked at load, staged as its rows), and the manifest emits the
    /// SAME dense-fp8 descriptor for it at `n = E·out`:
    ///
    /// ```text
    ///   device_size [ (E·out)/64, in/2, 64, 2 ]   stride_map [ 64·in, 2, in, 1 ]
    /// ```
    ///
    /// `host[o·in + i]` with `o ∈ [0, E·out)` resolves every coordinate, and expert e's slab —
    /// host rows `[e·out, (e+1)·out)`, a WHOLE number of 64-row n-sticks — lands at DEVICE
    /// elements `[e·out·in, (e+1)·out·in)` as ONE contiguous range. The bytes inside that range
    /// are the PACKED order (k-pairs interleaved), and that is exactly what the consumer needs:
    /// the range is byte-identical to a STANDALONE retile of expert e alone, which is the layout
    /// a `matmulfp8` kernel operand for that expert states. So one gather entry = one expert's
    /// whole packed slab (`gather_copy_opspec`'s `page` = the slab's stick-rows, `cols` = one
    /// 128-elem fp8 stick), and the scratch the copy fills reads as a legal `[out, in]` fp8
    /// kernel operand with no relayout — if the map ever scattered a slab across the range
    /// boundary, the copy would hand the matmul fragments of two experts from a clean bake.
    ///
    /// Pinned at a tiny26-shaped geometry (E=8 experts, out=128 rows, in=128). The dense
    /// single-expert form is the `e = 0` control the granite on-card run already covers.
    #[test]
    fn the_expert_banks_packed_slabs_are_device_contiguous() {
        let (e, out, inn) = (8u64, 128, 128);
        let n = e * out;
        let ds = [n / 64, inn / 2, 64, 2];
        let sm = [64 * inn, 2, inn, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        // Distinct host bytes: host[o * inn + i] = ((o*inn + i) mod 251) — 251 prime, so a wrong
        // map cannot pass by permutation luck; every element's identity is its own host offset.
        let host: Vec<u8> = (0..(n * inn) as usize).map(|x| (x % 251) as u8).collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8), "fast path = naive");
        // ⭐ THE CLAIM: expert e's device RANGE is byte-identical to the STANDALONE packed retile
        // of that expert's host rows — same descriptor shape, local n-sticks [0, out/64).
        let slab = (out * inn) as usize;
        let one_ds = [out / 64, inn / 2, 64, 2];
        let one_sm = [64 * inn, 2, inn, 1];
        let one_axes = axes_of(&one_ds, &one_sm);
        let one = RetileWalk { axes: &one_axes };
        for e in 0..e as usize {
            let base = e * slab;
            let standalone = naive(&host[base..base + slab], one, Element::Fp8);
            assert_eq!(
                &dev[base..base + slab],
                &standalone,
                "expert {e}'s device range is its standalone packed retile, contiguous at {base}"
            );
        }
    }

    /// ⭐⭐⭐⭐⭐ THE CHUNK-MAJOR EXPERT BANK — the 26b's LX wall, answered on the staging side.
    ///
    /// A whole 26b gate/up slab (704·2816 fp8 ≈ 3.96 MB) exceeds per-core LX under the gather's
    /// whole-entry mb split, so the door cuts the slab into 64-column N-stick CHUNKS and the
    /// manifest stages the bank CHUNK-MAJOR: expert `e`'s chunk `χ` at device elements
    /// `(χ·E + e)·chunk_elems`. The walk is the 6-axis form:
    ///
    /// ```text
    ///   device_size [ chunks, E, chunk_groups, in/2, 64, 2 ]
    ///   stride_map  [ chunk_n·in, n·in, 64·in, 2, in, 1 ]
    /// ```
    ///
    /// against the SAME expert-major host `[E·n, in]` (`host[o·in + i]`). The law this pins has
    /// three halves, each the contract one consumer reads:
    ///
    /// * **CHUNK CONTIGUITY** — expert e's chunk χ is ONE contiguous device range at
    ///   `(χ·E + e)·chunk_elems`, byte-identical to a STANDALONE packed retile of that chunk's
    ///   host rows (expert e's rows `[e·n + χ·chunk_n, +chunk_n)`) — the gather's page unit;
    /// * **INDEX COMPOSITION** — the chunk's expert stride within its chunk plane is exactly
    ///   `chunk_elems` (expert e at `e·chunk_elems` inside plane χ), which is the `skip_addr`
    ///   dxp derives for the raw expert-id index; combined with the per-chunk source base
    ///   `χ·E·chunk_elems` it composes `e·chunk + χ·E·chunk = (χ·E + e)·chunk` EXACTLY;
    /// * **TOTALITY** — `prod(device_size) == E·n·in`, the same element count (and therefore
    ///   the same staged-buffer `nbytes`) as the 4-axis expert-major walk.
    ///
    /// At `chunks == 1` the 4-axis descriptor stays the emitted form (byte-identical), pinned
    /// by the test above; this is the `chunks > 1` sibling, pinned at a 26b-shaped geometry
    /// scaled down to keep the test fast (E=8, n=192 = 3 groups ⇒ 3 chunks of 64 columns,
    /// in=128).
    #[test]
    fn the_chunk_major_expert_bank_places_each_chunk_contiguously() {
        let (e, groups, inn) = (8u64, 3u64, 128u64);
        let out = groups * 64; // ONE EXPERT's slab width — the e-stride's own unit
        let n = e * out; // the bank's whole row count (the host's rows)
        let chunk_groups = 1u64; // the 26b gate/up law: prime group count ⇒ one group per chunk
        let chunks = groups / chunk_groups;
        let chunk_n = chunk_groups * 64;
        let chunk_elems = chunk_n * inn;
        let ds = [chunks, e, chunk_groups, inn / 2, 64, 2];
        let sm = [chunk_n * inn, out * inn, 64 * inn, 2, inn, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        // ⭐ TOTATALITY first: the 6-axis walk covers exactly the bank's own elements.
        assert_eq!(
            ds.iter().product::<u64>(),
            n * inn,
            "prod(device_size) == E·n·in — the staged buffer's size is unchanged"
        );
        // Distinct host bytes: host[o·in + i] = ((o·in + i) mod 251) — identity is offset.
        let host: Vec<u8> = (0..(n * inn) as usize).map(|x| (x % 251) as u8).collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8), "fast path = naive");
        // ⭐ THE CLAIM, both halves: expert e's chunk χ is contiguous at `(χ·E + e)·chunk_elems`
        // and byte-identical to the STANDALONE packed retile of that chunk's host rows — the
        // local form of the 4-axis map at `[chunk_groups, in/2, 64, 2]`.
        let one_ds = [chunk_groups, inn / 2, 64, 2];
        let one_sm = [64 * inn, 2, inn, 1];
        let one_axes = axes_of(&one_ds, &one_sm);
        let one = RetileWalk { axes: &one_axes };
        for chi in 0..chunks as usize {
            for exp in 0..e as usize {
                let dev_base = (chi * e as usize + exp) * chunk_elems as usize;
                let host_base = (exp * out as usize + chi * chunk_n as usize) * inn as usize;
                let standalone = naive(
                    &host[host_base..host_base + chunk_elems as usize],
                    one,
                    Element::Fp8,
                );
                assert_eq!(
                    &dev[dev_base..dev_base + chunk_elems as usize],
                    &standalone,
                    "expert {exp}'s chunk {chi} is its standalone packed retile, contiguous at \
                     ({chi}·E + {exp})·chunk_elems = {dev_base}"
                );
            }
        }
        // ⭐ THE INDEX COMPOSITION: inside plane χ, expert e sits exactly `e·chunk_elems` past
        // the plane's start — pinned by the main loop already (expert e's chunk χ at
        // `(χ·E + e)·chunk_elems` IS `e·chunk_elems` past plane χ's start), and the plane
        // spacing is exactly `E·chunk_elems` — the two terms of
        // `idx·skip_addr + χ·E·chunk_elems = (χ·E + e)·chunk_elems` with no relayout and no
        // index remap.
    }

    /// ⭐⭐⭐⭐⭐ THE GROUP-MAJOR SCALE BANK — the prefill (m>1) door's per-(slot, group) scale
    /// gathers read the bank at the STICK LAW `addr = e·64 + g·E·64` (the copy's derived
    /// `skip_addr` at `page = single_position` is one 64-elem fp16 stick, so the RAW expert
    /// id composes with a GROUP-MAJOR plane base). The manifest's retile —
    ///
    /// ```text
    ///   device_size [ n/64, E, 64 ]     stride_map [ 64, n, 1 ]     stick Fp16
    /// ```
    ///
    /// against the SAME expert-major host `[E·n]` stack (`host[e·n + c]`, expert e's n
    /// scales in one contiguous row). The law this pins has three halves:
    ///
    /// * **STICK CONTIGUITY** — device stick `(g, e)` (64 consecutive elements at
    ///   `(g·E + e)·64`) IS expert e's group-g scale row `host[e·n + g·64 .. +64)`, one
    ///   contiguous host range — the gather's page unit, read whole;
    /// * **INDEX COMPOSITION** — the expert stride within a group plane is exactly 64
    ///   (stick `(g, e)` at `e·64` inside plane g), which is the `skip_addr` the raw
    ///   expert-id index derives; combined with the plane base `g·E·64` it composes
    ///   `e·64 + g·E·64 = (g·E + e)·64` EXACTLY;
    /// * **TOTALITY** — `prod(device_size) == E·n`, the same element count (and therefore
    ///   the same staged-buffer `nbytes`) as the flat decode staging: a restage, not a
    ///   resize.
    ///
    /// At `rows == 1` (decode) NO descriptor is inserted for the scale bank — the flat
    /// staging is byte-identical to before this walk existed (the door's m=1 dequant reads
    /// the bank row-major through the gathered scale scratch). This is the `rows > 1`
    /// sibling, pinned at a 26b-shaped geometry scaled down to keep the test fast (E=8,
    /// n=192 = 3 groups).
    #[test]
    fn the_group_major_scale_bank_places_each_stick_contiguously() {
        let (e, groups) = (8u64, 3u64);
        let n = groups * 64; // ONE EXPERT's scale row — the e-stride's own unit
        let ds = [groups, e, 64];
        let sm = [64, n, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        // ⭐ TOTALITY first: the 3-axis walk covers exactly the bank's own elements.
        assert_eq!(
            ds.iter().product::<u64>(),
            e * n,
            "prod(device_size) == E·n — the staged buffer's size is unchanged"
        );
        // Distinct finite fp16 host values: host[j] = 0x3C00 + j — identity is offset.
        let host: Vec<u8> = (0..(e * n) as u16)
            .flat_map(|i| (0x3C00 + i).to_le_bytes())
            .collect();
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::F16);
        assert_eq!(dev, naive(&host, walk, Element::F16), "fast path = naive");
        // ⭐ THE STICK LAW, both halves: device stick (g, e) is contiguous at (g·E + e)·64
        // and IS expert e's group-g host row — the local form the gather's page reads.
        for g in 0..groups as usize {
            for exp in 0..e as usize {
                let dev_base = (g * e as usize + exp) * 64;
                let host_base = exp * n as usize + g * 64;
                for lane in 0..64usize {
                    let want = ieee_to_sen(IeeeF16::new(0x3C00 + (host_base + lane) as u16)).get();
                    let got = u16::from_le_bytes([
                        dev[(dev_base + lane) * 2],
                        dev[(dev_base + lane) * 2 + 1],
                    ]);
                    assert_eq!(
                        got, want,
                        "stick ({g}, {exp}) lane {lane}: expert {exp}'s group-{g} host row, \
                         contiguous at (g·E + e)·64 = {dev_base}"
                    );
                }
            }
        }
        // ⭐ THE INDEX COMPOSITION: inside plane g, expert e's stick sits exactly `e·64`
        // elements past the plane's start, and the planes are exactly `E·64` apart — the
        // two terms of `e·64 + g·E·64 = (g·E + e)·64` with no relayout and no index remap.
    }

    /// ⭐⭐⭐⭐⭐ THE PADDED-IN CHUNK-MAJOR BANK — the 26b DOWN sibling of the test above, at
    /// the in-pad the door's DOWN projection needs (in=192 → in_pad=256 here; the real door's
    /// 704 → 768). The HOST is the worker's PADDED REBUILD, not the disk buffer: `[E·n,
    /// in_pad]` with each row's `[in, in_pad)` tail zero-filled on the host (marked 0xFF here
    /// so a pad lane can never pass as a real byte — real lanes are `% 251`). The walk is the
    /// same 6-axis chunk-major law with EVERY `in` term at the padded width:
    ///
    /// ```text
    ///   device_size [ chunks, E, chunk_groups, in_pad/2, 64, 2 ]
    ///   stride_map  [ chunk_n·in_pad, out·in_pad, 64·in_pad, 2, in_pad, 1 ]
    /// ```
    ///
    /// Three laws, the padded twins of the sibling's:
    /// * **TOTATALITY AT THE PAD** — `prod(device_size) == E·n·in_pad`, the PADDED count: the
    ///   staging guard the worker's rebuild satisfies (`prod(device_size)·word_length ==
    ///   src.len()`) only closes because BOTH sides state the pad — one rule, the manifest's
    ///   `k` and the worker's rebuild, like the dense K-pad;
    /// * **CHUNK CONTIGUITY AT THE PADDED CHUNK** — expert e's chunk χ is one contiguous
    ///   device range at `(χ·E + e)·chunk_elems` with `chunk_elems = chunk_n·in_pad`,
    ///   byte-identical to the standalone packed retile of that chunk's PADDED host rows;
    /// * **THE PAD LANES ARE STAGED BYTES** — host row o's pad column lands at the same
    ///   packed offset law as a real column, carrying the fill value: the bytes the
    ///   contraction's `0·w` inertness needs to EXIST and be finite, and the count the
    ///   staging guard needs enumerated.
    #[test]
    fn the_padded_in_chunk_major_bank_stages_the_pad_lanes() {
        let (e, groups, inn) = (8u64, 3u64, 192u64); // inn = 1.5 fp8 sticks — the pad's own case
        let in_pad = 256u64;
        let out = groups * 64; // ONE EXPERT's slab width — the e-stride's own unit
        let n = e * out; // the bank's whole row count (the padded host's rows)
        let chunk_groups = 1u64;
        let chunks = groups / chunk_groups;
        let chunk_n = chunk_groups * 64;
        let chunk_elems = chunk_n * in_pad; // the chunk's fp8 elements AT THE PADDED K
        let ds = [chunks, e, chunk_groups, in_pad / 2, 64, 2];
        let sm = [chunk_n * in_pad, out * in_pad, 64 * in_pad, 2, in_pad, 1];
        let walk_axes = axes_of(&ds, &sm);
        let walk = RetileWalk { axes: &walk_axes };
        // ⭐ TOTALITY AT THE PAD: the walk covers exactly the PADDED rebuild's elements.
        assert_eq!(
            ds.iter().product::<u64>(),
            n * in_pad,
            "prod(device_size) == E·n·in_pad — the padded rebuild's own count"
        );
        // The worker's padded rebuild: real lanes are the disk row's bytes (identity is the
        // UNPADDED offset), pad lanes carry the fill marker (0xFF — never a `% 251` value).
        let mut host = vec![0xFFu8; (n * in_pad) as usize];
        for row in 0..n as usize {
            for i in 0..inn as usize {
                host[row * in_pad as usize + i] = ((row * inn as usize + i) % 251) as u8;
            }
        }
        let mut dev = vec![0u8; host.len()];
        stage_weight(&host, &mut dev, walk, Element::Fp8);
        assert_eq!(dev, naive(&host, walk, Element::Fp8), "fast path = naive");
        // ⭐ CHUNK CONTIGUITY AT THE PADDED CHUNK: expert e's chunk χ is its standalone packed
        // retile of the chunk's PADDED host rows, at `(χ·E + e)·chunk_elems`.
        let one_ds = [chunk_groups, in_pad / 2, 64, 2];
        let one_sm = [64 * in_pad, 2, in_pad, 1];
        let one_axes = axes_of(&one_ds, &one_sm);
        let one = RetileWalk { axes: &one_axes };
        for chi in 0..chunks as usize {
            for exp in 0..e as usize {
                let dev_base = (chi * e as usize + exp) * chunk_elems as usize;
                let host_base = (exp * out as usize + chi * chunk_n as usize) * in_pad as usize;
                let standalone = naive(
                    &host[host_base..host_base + chunk_elems as usize],
                    one,
                    Element::Fp8,
                );
                assert_eq!(
                    &dev[dev_base..dev_base + chunk_elems as usize],
                    &standalone,
                    "expert {exp}'s chunk {chi} is its standalone padded packed retile, \
                     contiguous at ({chi}·E + {exp})·chunk_elems = {dev_base}"
                );
            }
        }
        // ⭐ THE PAD LANES ARE STAGED BYTES: host row o's PAD column i (192 ≤ i < 256) lands
        // at the same packed offset law as a real column — `(χ·E + e)·chunk_elems +
        // g·64·in_pad + k_outer·128 + n_in·2 + k_inner` — carrying the fill value, and its
        // real neighbor carries the disk row's own byte.
        let (chi, exp, g, n_in, i_pad, i_real) = (2u64, 1u64, 0u64, 3u64, 200u64, 100u64);
        let row = exp * out + chi * chunk_n + g * 64 + n_in;
        let packed = |i: u64| -> usize {
            ((chi * e + exp) * chunk_elems + g * 64 * in_pad + (i / 2) * 128 + n_in * 2 + i % 2)
                as usize
        };
        assert_eq!(
            host[row as usize * in_pad as usize + i_pad as usize],
            0xFF,
            "the pad lane carries the fill marker"
        );
        assert_eq!(
            dev[packed(i_pad)],
            0xFF,
            "the pad lane is staged at the packed law"
        );
        assert_eq!(
            dev[packed(i_real)],
            ((row * inn + i_real) % 251) as u8,
            "the real lane is the disk row's own byte at the same law"
        );
    }
}
