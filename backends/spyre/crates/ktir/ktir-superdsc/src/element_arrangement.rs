//! ⭐ THE `dl16tofp32` LANE STAGGER — a TARGET-ABI FACT, stated as CONST TABLES.
//!
//! MEASURED on the card (2026-10-26, granite-2b fp8, probe-8): when BOTH operands are addressed
//! STANDARD, the device's `dl16tofp32` writes value-exact but LANE-PERMUTED output — within each
//! 64-element block of the f32 word stream, the sixteen 4-lane groups permute by a 1-bit RIGHT
//! ROTATION of the 4-bit group index: logical lane `4g + r` lands at buffer position
//! `4·ror(g) + r`, `ror(g) = (g>>1) | ((g&1)<<3)`. Lane 1318 lands at buffer 1330; lanes 0-3 and
//! 60-63 are fixed; the map is block-invariant and the global multiset is equal. torch-spyre
//! knows the same fact host-side (`ElementArrangement.DL16_TO_FP32`) and its own KTIR emitter
//! REFUSES to state it as numbers — this module is the statement it never wrote down.
//!
//! The stagger is NOT expressible as strides (it is a bit rotation of a sub-index), so it cannot
//! ride a layout; it is a fact about the OPCODE, and a fact about an opcode is a TARGET-ABI CONST
//! TABLE ROW (the in-place-kernels/write-bindings law): the device-facts table's arrangement
//! field ([`ktir_core::ddl_binds::DEVICE_OPS`]) maps each typed device op
//! to the arrangement its output carries when both operands are standard, and the bake-side
//! propagation ([`crate::emit::whole_function::staggered_sources`]) takes that table as INPUT —
//! never logic of its own. Everything downstream is decided at expansion: the staged tables are
//! EMITTED already in their arrangement ([`crate::wiring`]'s builders are pure in the
//! arrangement), the worker only indexes.
//!
//! ⛔ PADS/REDUCTIONS END IT. A reduction over a staggered operand is order-free (the multiset is
//! unchanged), so the arrangement never escapes a program whose consumers reduce — and a
//! staggered value reaching a host read-back is a build-time refusal at the propagation, never a
//! permuted answer on the card.

/// The element arrangement a value's buffer carries: the order of elements within each
/// 64-element block of the flat word stream.
///
/// A TYPE, not a string: it rides the baked facts ([`crate::wiring::LoadConst`],
/// [`crate::wiring::SampleSeat`]) as a field, so a consumer that stages or binds a buffer
/// states the arrangement it stages — and the propagation's refusals (a staggered value meeting
/// a standard one where order matters) fire at EXPANSION, which is a `cargo build` error.
///
/// The enum lives in [`ktir_core::ddl_binds`] beside the device-facts table whose rows state
/// which op's output carries which arrangement; this module keeps the STAGING over the measured
/// permutation (the table itself is Gen1's, in the device-facts table's home) and re-exports the
/// type so this crate's paths stand.
pub use ktir_core::ddl_binds::ElementArrangement;

/// The 64-entry permutation: `PERMUTATION[i]` is the BUFFER POSITION logical lane `i` of a
/// 64-element block occupies in a [`ElementArrangement::Dl16ToFp32`] buffer. A const table, not
/// a derivation — the stager that writes lane `i` reads this row and never computes. The table
/// is GEN1'S OWN (`<Baked as DeviceGen>::DL16TOFP32_PERMUTATION`, the device-facts table's
/// home, with its measurement citation); this module keeps the STAGING over it.
pub const DL16TOFP32_PERMUTATION: [u8; 64] =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::DL16TOFP32_PERMUTATION;

/// The device's `fp8todl16` octile law: output octile `o` of a widened stick pair holds input
/// octile `FP8TODL16_OCTILES[o]` (Gen1's own table, with its measurement citation, in the
/// device-facts table's home).
pub const FP8TODL16_OCTILES: [u8; 16] =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::FP8TODL16_OCTILES;

/// The device positions one axis of a float8 stick's staged order spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedExtent(u32);

impl StagedExtent {
    const fn new(v: u32) -> Self {
        Self(v)
    }

    /// The one exit back to `u32`: the staged order's own reader, the re-tile that replaces a
    /// stick's lanes with the staging's axes
    /// (`DeviceTileLayout::<Fp8>::disk_order_widen_staged` in `superdsc_opspec`).
    pub(crate) const fn get(self) -> u32 {
        self.0
    }
}

/// The logical lanes from one staged position to the one before — an axis's stride in lanes,
/// the `Σ c·lanes` term of [`FP8TODL16_STAGING`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedLanes(u32);

impl StagedLanes {
    const fn new(v: u32) -> Self {
        Self(v)
    }

    /// The one exit back to `u32`: the staged order's own reader, the re-tile that replaces a
    /// stick's lanes with the staging's axes
    /// (`DeviceTileLayout::<Fp8>::disk_order_widen_staged` in `superdsc_opspec`).
    pub(crate) const fn get(self) -> u32 {
        self.0
    }
}

/// One axis of a float8 stick's staged order: `extent` device positions, each `lanes` logical
/// lanes past the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickAxis {
    pub extent: StagedExtent,
    pub lanes: StagedLanes,
}

/// ⭐ THE STAGING THAT UNDOES THE WIDEN — the order a float8 stick is staged in so `fp8todl16`
/// lands it as its two f16 sticks in logical order: over these axes, outermost first, the device
/// position at coordinates `c` holds logical lane `Σ c·lanes`. Every float8 row a contraction
/// reads only through the widen is staged in it (a bank of kernel rows), so the widened row is the
/// f16 block in order. Derived once from [`FP8TODL16_OCTILES`]; a generation whose table is no
/// stride-expressible deal of octiles fails the build here, by name.
pub const FP8TODL16_STAGING: [StickAxis; 3] = fp8todl16_staging(&FP8TODL16_OCTILES);

/// The sixteen octiles of a 128-lane float8 stick — its two f16 sticks' eight apiece.
const OCTILES: usize = 16;
/// The lanes of one octile.
const OCTILE_LANES: u32 =
    <crate::superdsc_opspec::Fp8 as crate::superdsc_opspec::DataFormat>::ELEMS_PER_STICK
        / OCTILES as u32;

/// The staging over a widen's octile table: staged octile `s` must hold the logical octile the
/// widen lands at the position `s` goes to, `inv[s]`. Staged octile `s = 2m + h` (the octile pair
/// `m`, the half `h`) is stride-expressible when `inv[s] = m·inv[2] + h·inv[1]` for every `s`.
const fn fp8todl16_staging(widen: &[u8; OCTILES]) -> [StickAxis; 3] {
    let mut inv = [OCTILES as u8; OCTILES];
    let mut o = 0;
    while o < OCTILES {
        let s = widen[o] as usize;
        assert!(
            s < OCTILES && inv[s] == OCTILES as u8,
            "the fp8todl16 octile table is no permutation of 16 octiles"
        );
        inv[s] = o as u8;
        o += 1;
    }
    let (pair, half) = (inv[2] as u32, inv[1] as u32);
    let mut s = 0;
    while s < OCTILES {
        assert!(
            inv[s] as u32 == (s as u32 / 2) * pair + (s as u32 % 2) * half,
            "the fp8todl16 octile table deals no octile pair by one stride: its staging is no retile"
        );
        s += 1;
    }
    [
        StickAxis {
            extent: StagedExtent::new(OCTILES as u32 / 2),
            lanes: StagedLanes::new(pair * OCTILE_LANES),
        },
        StickAxis {
            extent: StagedExtent::new(2),
            lanes: StagedLanes::new(half * OCTILE_LANES),
        },
        StickAxis {
            extent: StagedExtent::new(OCTILE_LANES),
            lanes: StagedLanes::new(1),
        },
    ]
}

// ⭐ THE ARRANGEMENT FACT'S HOME — [`ktir_core::ddl_binds::DEVICE_OPS`]: each row states the
// arrangement its op's output carries when both operands are addressed standard, and
// [`ktir_core::ddl_binds::output_arrangement`] is the ONE lookup. The shared propagation takes
// that table as INPUT; it never decides an arrangement by logic of its own
// (the in-place-kernels/write-bindings law: target facts are const tables, never scattered
// match arms). The `fp32todl16` inverse stagger IS measured — shift −1 (convert-probe on the
// card, 2026-11-07, element-exact at [256,2048] and [1,2048]) — but main's table stated NO
// row for it, so the propagation stages it Standard; the row keeps main's behavior with the
// measured fact in its citation, and moving the arrangement field is the Z4 solve's PR, where
// the staging over the measured stagger lands with it.

/// Stage a logical-order f32 word stream into its [`ElementArrangement::Dl16ToFp32`] buffer
/// order: lane `i` of each 64-word block is written at `DL16TOFP32_PERMUTATION[i]`. The ONE
/// staging derivation — the baked load-const tables ([`crate::wiring::LoadConst::build`]) and
/// the worker's per-step noise bind both call here, so the two legs cannot stage differently.
///
/// Block-wise over the FLAT word sequence, the same blocking the device permutes by; a stream
/// whose length is not a 64 multiple keeps its tail verbatim (the tail is past every whole
/// block, and every buffer this tree stages staggered is a whole-block `[·, PAD_V]` row).
pub fn dl16tofp32_stagger(words: &[f32]) -> Vec<f32> {
    let mut out = words.to_vec();
    // `as_chunks_mut` (the const-sized whole-block split, remainder last): every block is a
    // `[f32; 64]` by construction, so the permutation needs no runtime width check.
    let (blocks, _) = out.as_chunks_mut::<64>();
    for block in blocks {
        let logical = *block;
        for (i, word) in logical.iter().enumerate() {
            block[DL16TOFP32_PERMUTATION[i] as usize] = *word;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⛔ THE TABLE IS PINNED AGAINST THE MEASURED MAP (probe-8, granite-2b fp8, 2026-10-26):
    /// the f16 row's lane 1318 (block 20, local lane 38) was measured at buffer position 1330
    /// (local 50) of the f32 widen; lanes 0-3 and 60-63 were measured FIXED; the map was
    /// block-invariant with the global multiset equal. A change to the const constructor that
    /// moves any pinned lane is a regression against the card, caught here at build time.
    #[test]
    fn the_permutation_is_pinned_to_the_measured_map() {
        // Lane 1318 → buffer 1330: within the block, local lane 38 → position 50.
        assert_eq!(
            DL16TOFP32_PERMUTATION[1318 % 64] as usize,
            1330 % 64,
            "the measured stagger put lane 1318 at buffer 1330 — local 38 at 50"
        );
        // Lanes 0-3 (group 0) and 60-63 (group 15) are the rotation's fixed points.
        for (i, &pos) in DL16TOFP32_PERMUTATION.iter().enumerate().take(4) {
            assert_eq!(pos, i as u8, "lane {i} is fixed");
        }
        for (i, &pos) in DL16TOFP32_PERMUTATION.iter().enumerate().skip(60) {
            assert_eq!(pos, i as u8, "lane {i} is fixed");
        }
        // A permutation, not a projection: every buffer position is written exactly once.
        let mut seen = [false; 64];
        for &pos in DL16TOFP32_PERMUTATION.iter() {
            assert!(!seen[pos as usize], "position {pos} written twice");
            seen[pos as usize] = true;
        }
        assert!(seen.iter().all(|&s| s), "every position is written");
    }

    /// ⛔ THE WIDEN'S TABLE IS PINNED AGAINST THE MEASURED MAP (`convert_lanes_probe`'s
    /// `fp8_widen` leg, nickm4, 2026-12-11): a float8 stick staged in lane order widened into f16
    /// lanes `[0..8, 16..24, …, 112..120, 8..16, 24..32, …, 120..128]` — the even octiles, then
    /// the odd. And the staging undoes it: a stick staged over [`FP8TODL16_STAGING`] widens into
    /// every f16 position holding its own logical lane.
    #[test]
    fn the_widen_is_pinned_to_the_measured_map_and_the_staging_undoes_it() {
        let measured: Vec<u8> = (0..8)
            .map(|m| 2 * m)
            .chain((0..8).map(|m| 2 * m + 1))
            .collect();
        assert_eq!(
            FP8TODL16_OCTILES.to_vec(),
            measured,
            "the measured widen: even octiles, then odd"
        );
        // The logical lane each staged position holds, over the staging's axes.
        let mut staged = Vec::new();
        let [a, b, c] = FP8TODL16_STAGING;
        for i in 0..a.extent.get() {
            for j in 0..b.extent.get() {
                for k in 0..c.extent.get() {
                    staged.push(i * a.lanes.get() + j * b.lanes.get() + k * c.lanes.get());
                }
            }
        }
        assert_eq!(staged.len(), 128, "the staging covers one float8 stick");
        for q in 0..128usize {
            let from = 8 * FP8TODL16_OCTILES[q / 8] as usize + q % 8;
            assert_eq!(
                staged[from], q as u32,
                "widened position {q} reads staged {from}"
            );
        }
    }

    /// The staging is the table applied block-wise: a word at logical lane `i` of a block lands
    /// at the table's position, and the multiset is unchanged.
    #[test]
    fn the_staging_writes_lane_i_at_the_baked_index() {
        let logical: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let staged = dl16tofp32_stagger(&logical);
        for block in 0..2 {
            for i in 0..64 {
                assert_eq!(
                    staged[block * 64 + DL16TOFP32_PERMUTATION[i] as usize],
                    (block * 64 + i) as f32,
                    "logical lane {i} of block {block} must sit at the baked index"
                );
            }
        }
        let mut a = staged.clone();
        let mut b = logical.clone();
        a.sort_by(|x, y| x.total_cmp(y));
        b.sort_by(|x, y| x.total_cmp(y));
        assert_eq!(a, b, "the staging permutes, never projects");
    }
}
