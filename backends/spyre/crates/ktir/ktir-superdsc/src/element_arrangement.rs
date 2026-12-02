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

// ⭐ THE ARRANGEMENT FACT'S HOME — [`ktir_core::ddl_binds::DEVICE_OPS`]: each row states the
// arrangement its op's output carries when both operands are addressed standard, and
// [`ktir_core::ddl_binds::output_arrangement`] is the ONE lookup. The shared propagation takes
// that table as INPUT; it never decides an arrangement by logic of its own
// (the in-place-kernels/write-bindings law: target facts are const tables, never scattered
// match arms). The `fp32todl16` inverse stagger is measured — shift −1 (convert-probe on the
// card, 2026-11-07, element-exact at [256,2048] and [1,2048]) — and its row states it; the
// arrangements are the four powers of the rotation, so the solve composes a widen and a narrow
// to the identity and stages a table in whichever power its readers need.

/// Stage a logical-order element stream into its buffer order under `arrangement`: lane `i` of
/// each 64-element block is written at the arrangement's position
/// ([`ktir_core::ddl_binds::arrangement_permutation`], the baked generation's). The ONE staging
/// derivation — the baked load-const tables ([`crate::wiring::LoadConst::build`]), the worker's
/// per-step binds and the emulator's card converts all call here, so no two legs can stage
/// differently. Element-blind: the device permutes positions, so a table of any width stages the
/// same way.
///
/// Block-wise over the FLAT element sequence, the same blocking the device permutes by; a stream
/// whose length is not a 64 multiple keeps its tail verbatim (the tail is past every whole
/// block, and every buffer this tree stages arranged is a whole-block row).
pub fn arrange<T: Copy>(elems: &[T], arrangement: ElementArrangement) -> Vec<T> {
    let table = ktir_core::ddl_binds::arrangement_permutation::<ktir_core::ddl_binds::Baked>(
        arrangement,
    );
    let mut out = elems.to_vec();
    // `as_chunks_mut` (the const-sized whole-block split, remainder last): every block is a
    // `[T; 64]` by construction, so the permutation needs no runtime width check.
    let (blocks, _) = out.as_chunks_mut::<64>();
    for block in blocks {
        let logical = *block;
        for (i, elem) in logical.iter().enumerate() {
            block[table[i] as usize] = *elem;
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

    /// The staging is the table applied block-wise: a word at logical lane `i` of a block lands
    /// at the table's position, and the multiset is unchanged.
    #[test]
    fn the_staging_writes_lane_i_at_the_baked_index() {
        let logical: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let staged = arrange(&logical, ElementArrangement::Dl16ToFp32);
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
