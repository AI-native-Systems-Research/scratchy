# Quant step 4: kernels are selected by matching facts

Parent spec: `docs/superpowers/specs/2026-12-15-quant-spec-codegen.md`, step 4. Step 3
(`docs/superpowers/plans/2026-12-16-quant-step3-tape-facts.md`) is done:
- tape weights carry a `Scheme`;
- each target states its gemm and expert kernels as `stored::Row`s;
- the macro reads storage facts, and a scheme states its exporter's conventions.

## Where the formats still are

- **`codes!` in `scratchy-tensors`.** `CodesFormat::{Affine, Mxfp4}` is a shared table, but only
  Metal reads it: its kernels' symbol stems (`mode`), each scale's binding, and whether codes
  carry an offset. The macro also picked a `CodesFormat` row, by the scale element and the
  offset, to answer "is this affine".
- **Metal's selection (the inventory's 17 identifiers).** These still name a format where they
  should match a row:
  - `MetalCodes::of(CodesFormat)` (rewritable, NAX loader, W4A8 read);
  - `AffineCodesTarget::for_codes`;
  - `WeightBytes::affine`;
  - `GemmRow::Affine`, `HeadWeight::Affine`, `SampledMatmul::Affine` and
    `HeadMatmulConstants.affine`.

  Some invariants are stated twice:
  - `AFFINE_ROW` is built from `AFFINE_BITS × AFFINE_GROUP_SIZES`, then `steps_from_tape`'s
    `fn affine` re-checks the same widths into `AffineBits`/`AffineGroupSize`
    (`Refused::UninstantiatedAffine`, unreachable once the row accepted);
  - `codes!`'s `Affine` row repeats those widths and groups again;
  - `EXPERT_ROWS` pairs each row with a `CodesFormat` by hand.
- **The macro's affine-width machinery.** These compute a width table for affine storages
  only: `affine_rows`, `affine_tensors_of`, `__AFFINE_WIDTHS`, `affine_role_widths`,
  `MixedBitAffine`/`lowers_mixed_bit_affine`. The width they gate is the storage's packing,
  which every packed storage has.
- **Names.** Metal's kernel families (`KernelId::Affine*`, `Affine*Constants`, the allocator's
  `bind_affine_codes`) and Spyre's `matmul_fp8` emitters carry format words. Their `.metal`
  and KTIR symbols are the kernels' own and are left as they are.

## Slices (each gated as step 3's: generated code byte-identical, the ten chats unchanged)

**4a. `codes!` leaves the shared crate.** It moves to Metal (`tape::codes`), as the dequants
Metal's packed-code kernels monomorphize on. The macro answers "affine" from the storage's own
tensors: unsigned codes packed into words, scaled and offset per `[1, group]` block. The
generated struct's codes impl reads the same fact. `scratchy-tensors` holds no format table.

Done. `crates/tensors/src/codes.rs` is now `backends/metal/crates/metal/src/tape/codes.rs`.
`Storage::codes()` is deleted, and `Storage::affine()` reads the storage's codes, scale and
offset. A storage of other widths or groups is left to `schemes.json`'s params and Metal's
row, so the macro no longer holds Metal's instantiated widths.

**4b. One Metal kernel table.** Each `codes!` row declares its `Row` facts beside its kernel
facts: symbol stem, scale binding, offset, the `MetalCodes` entries. `AFFINE_ROW`, `MXFP4_ROW`,
`EXPERT_ROWS` and `MetalCodes::of` are read off it. Matching a scheme against a row yields that
row's typed instantiation, `Codes` (the row with its `AffineBits`/`AffineGroupSize`), so the
match is the one check. `fn affine` and `Refused::UninstantiatedAffine` go, and so do the
widths stated twice.

Done. `codes!` rows state `mode`, `row`, `rewritable`, `nax` and `w4a8`. Each family's scale
binding is read off its row in a const item, so a row of any other scale fails the build. Its
offset is `row.offset`. `CodesFormat::instantiate(&scheme)` is the one mint of `Codes`, which
now holds `AffineBits`/`AffineGroupSize`; `CodesFormat::first_of` takes the first family whose
row computes a scheme. Deleted: `MetalCodes`, `EXPERT_ROWS` (`EXPERT_KERNEL_ROWS` is
`CodesFormat::ROWS`), `Codes::{new, affine, is_affine}`, the `takes*` width lists,
`steps_from_tape`'s `fn affine` and `Refused::UninstantiatedAffine`. `GemmRow`, `HeadWeight` and
`SampledMatmul` keep their `Affine` variants (now carrying the instantiated widths); 4e renames
them with the other kernel-family names.

**4c. The macro's width table reads packing.** Every packed storage lists its tensors' packed
widths from `Storage::packing`, so the fingerprint and Metal's typed handles read a role's
storage rather than an "affine width":
- `affine_rows` / `__AFFINE_WIDTHS` become the packed-width table;
- `MixedBitAffine` becomes a mixed-storage refusal stated by facts;
- `affine_role_widths` becomes the role's storage.

Done. `Storage::packed_width` states a packed storage's codes and scale suffixes, its
`code_bits`/`word_bits` and its group, for any storage that packs its codes under a `[1, group]`
scale. The macro's `PackedRow`s (a stem and that width) replace the `(name, bits, group)`
tuples, and the fingerprint emits `__PACKED_ROWS` of `scratchy_layers::weights::PackedRow`.
`packed_widths_agree_in` holds each row to `codes.last() · word_bits == scales.last() · group ·
code_bits` at the row's own suffixes, and no longer restates the affine bit set. MXFP4 banks are
now listed too (gpt-oss's three expert banks). `ConfigError::MixedBitAffine` /
`lowers_mixed_bit_affine` are `ModuleStorages` / `lowers_module_storages`. `affine_role_widths`
is gone: Metal reads the lm_head's and the embedding's storage through
`CodesFormat::Affine.instantiate`.

**4d. The shared crates' leftover names.** The subtile's test rows (`AFFINE_B4_G64`), the
handoff's and IR's doc words, and `typed::AffineCodes` are renamed by the facts they state.

Done. `typed::AffineCodes` is `typed::PackedCodes`, whose codes are types (`type Bits`,
`type Group`, the handles' own markers). Every storage `Storage::packed_width` states (MXFP4 as
well as affine) implements it on its struct. `Q2`/`Q3` bind `L: PackedCodes<Bits = B, Group = G>`,
so a handle of other codes than its layer's fails the build (a `compile_fail,E0271` doctest), and
the runtime `check_codes`/`CodesMismatch` are deleted. The subtile's test schemes and rows are
named by their facts (`uint_grouped`, `U4_G64_ROW`, `E4M3_PER_CHANNEL`); the doc words state
packing, codes and scales in place of a format's name.

**4e. Metal's kernel-family names.** `KernelId::Affine*`, the `Affine*Constants` structs, the
allocator's codes binding, `static_tape`'s slots and the tape's `GemmRow`/`HeadWeight`/
`SampledMatmul` `Affine` variants (which carry the matched `Codes`) are named by what each
family reads (packed codes, a gather, a matmul). Symbol strings stay the kernels' own.

Done. A family that reads packed codes is `Packed*`: the 21 `KernelId` families (the gather ones
run MXFP4 banks as well), the steps (`PackedQmm`, `PackedGatedQmv`, `PackedEmbed`,
`PackedMatmul`), the nine function-constant structs, `PackedBits`/`PackedGroupSize`, and
`static_tape`'s slots and their bounds (`PackedSlot`, `packed_codes_agree`, `packed_dims_agree`).
`GemmRow`, `HeadWeight` and `SampledMatmul` hold `Packed`. How codes sit in memory
(`AsWritten`/`Offset8`/`Planes`) is `CodesLayout` (`CodesLayoutTarget`), and the allocator
binds it by `bind_codes` (`CodesBindError`). Kept: `CodesFormat::Affine` (the `codes!` row
whose dequant carries an offset), the kernels' symbols and the shader's own constant names
(`AFFINE_CODES_PLANES`, `affine_codes.h`), and the CPU references and tests named after a
symbol.

**4f. Spyre's names.** The `matmul_fp8` emitters and their rows are renamed by facts (e4m3
codes, a per-row scale). Spyre CI gates this slice.

Done. The row Spyre selects its gemm kernel by, `scratchy_triton_splice::FP8_ROW`, is
`E4M3_PER_CHANNEL_ROW` (e4m3 codes, one scale per weight row, e4m3 activations per row), the name
the subtile's test row took in 4d. What remains named `fp8` names the device's own element type
and ops: `Fp8E4m3`, KTIR's `matmulfp8`, the Triton kernel `matmul_fp8_fwd`, and the `ktir-superdsc`
emitters of them (`ktir_matmul_fp8`, `Fp8Dims`, `Fp8KernelKRows`). Those are the kernels' own
names, as Metal's symbols are. Several are `pub` items that deeptools-rs reads from outside this
tree, which is a second reason they keep them.

**4g. A target lowers a preset by its rows.** Metal's `lowers_preset` answers by the preset's
name (`preset.starts_with("mlx-")`). A target lowers a preset when its rows compute every storage
the preset states, so the trait takes the preset's storages, and Metal answers from its gemm and
expert rows.

Done. `TargetEmitter::lowers_preset` takes the storages a preset's fragment states
(`QuantizationConfig::storages`, its scheme's and its sidecar's). Metal lowers a preset when each
storage is its dense row's or a packed-code family's (`CodesFormat::first_of`, the match its expert
banks take). CUDA (tk-rs) lowers one its fp8 row accepts. Spyre keeps the default. The config
loader reads each selected preset once (`read_presets`), and the dense suppression and the overlay
fan-out read the one list of presets the target lowers. A selected preset the target does not
lower leaves the bases it applies to dense, and those bases track its fragment so an edit to it
rebuilds them.

Step 5, the proof point, follows on Spyre.
