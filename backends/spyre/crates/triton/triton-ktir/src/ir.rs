// SPDX-License-Identifier: Apache-2.0

//! THE KTIR VALUE TYPE -- and the ONE module boundary the vendoring decision
//! touches. See the crate docs for the table of which shapes are scratchy's.
//!
//! One IR model serves BOTH ttir and KTIR, which is not a shortcut: MLIR itself
//! has exactly one `Operation` class and distinguishes dialects by the op name.
//! A "ttir value" here is a [`Module`] whose [`OpKind`]s are `Tt*`/`Arith*`; a
//! "KTIR value" is the same [`Module`] after the passes have replaced those with
//! `Ktdp*`/`Ktdf*`/`Linalg*`. Having two structurally identical types would mean
//! a conversion pass that could only ever be the identity.

use std::collections::HashMap;
pub use triton_frontend::ttir::Shape;

//===----------------------------------------------------------------------===//
// Ssa
//===----------------------------------------------------------------------===//

/// AN SSA VALUE'S NAME -- an identity, not a spelling.
///
/// Identical to scratchy's `ktir::ir::Ssa`. The spelling a value had in text is
/// kept out of band in [`Module::hints`], because it is a DIAGNOSTIC, and letting
/// passes read it invites a pass that behaves differently for `%acc` than for
/// `%17`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ssa(pub u32);

impl Ssa {
    pub fn slot(self) -> usize {
        self.0 as usize
    }
}

//===----------------------------------------------------------------------===//
// OpKind
//===----------------------------------------------------------------------===//

/// THE OP VOCABULARY, AS A TYPE. Same shape as scratchy's `OpKind`: one variant
/// per op spelling, so a typo is a compile error rather than a run-time miss.
///
/// [`OpKind::Other`] is the escape hatch and it is NOT a silent one: an op that
/// lands there is refused by name at the first pass that has to understand it
/// (see `passes::census`), which is the fail-closed behaviour. It exists so the
/// parser can READ an unfamiliar op and then refuse it with its real spelling in
/// the message, instead of failing with "unparseable line".
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpKind {
    // --- builtin / structural
    Module,
    TtFunc,
    TtReturn,
    /// `func.func` -- the Triton-free container the scheduler parses.
    FuncFunc,
    /// `func.return`.
    FuncReturn,
    ScfFor,
    ScfYield,
    UnrealizedConversionCast,

    // --- arith
    ArithConstant,
    ArithAddf,
    ArithAddi,
    ArithSubf,
    ArithMulf,
    ArithMuli,
    ArithDivf,
    ArithDivsi,
    ArithDivui,
    ArithRemsi,
    ArithRemui,
    ArithMaxnumf,
    ArithMinnumf,
    ArithCmpi,
    /// A float compare, its predicate the op's `predicate` attribute. Pure, as MLIR's is: a
    /// compare nothing reads is dead.
    ArithCmpf,
    ArithAndi,
    ArithExtf,
    ArithTruncf,
    ArithIndexCast,
    ArithSelect,
    /// `arith.negf` — the silu head's negation. A NAMED variant (the ktir-core
    /// `OpKind` spells it `ArithNegf` too): it is a device-facts key
    /// (`legalize_types::device_form` maps it onto `DeviceOp::Neg`), and a key
    /// carried as a string can miss every row on a typo — the exact anti-pattern
    /// the typed key exists to prevent.
    ArithNegf,
    /// `arith.sitofp` — the integer→float cast. Named for the same reason as
    /// [`OpKind::ArithNegf`]: `device_form` keys the DDL's `int32tofp32` row
    /// off it (guarded on an i32 input, the bind's own domain).
    ArithSitofp,

    // --- math
    MathExp2,
    MathExp,
    MathLog,
    MathLog2,
    MathSqrt,
    /// `math.absf` — named like [`OpKind::ArithNegf`]: a `device_form` key
    /// (`DeviceOp::Abs`).
    MathAbsf,
    /// `math.tanh` — named like [`OpKind::ArithNegf`]: a `device_form` key
    /// (`DeviceOp::Tanh`).
    MathTanh,
    /// `math.rsqrt` — named like [`OpKind::ArithNegf`]: a `device_form` key
    /// (`DeviceOp::Rsqrt`).
    MathRsqrt,

    // --- tensor
    TensorSplat,
    TensorEmpty,
    TensorCollapseShape,
    TensorExpandShape,
    /// `tensor.generate` -- the lane/index vector constructor. No ttir text spells
    /// it: [`crate::passes::to_ktir`] mints it when it converts `tt.make_range`,
    /// and the executor runs its region as one meshgrid-indexed pass.
    TensorGenerate,
    /// `tensor.yield` -- a `tensor.generate` body's terminator.
    TensorYield,

    // --- triton
    TtGetProgramId,
    TtMakeTensorDescriptor,
    TtDescriptorLoad,
    TtDescriptorStore,
    TtDescriptorGather,
    TtDescriptorScatter,
    TtLoad,
    TtStore,
    TtDot,
    TtTrans,
    TtReduce,
    TtReduceReturn,
    TtExpandDims,
    TtBroadcast,
    TtSplat,
    TtMakeRange,
    TtAddptr,
    /// `tt.reshape` -- the flat row-major reinterpretation. See the `from_spelling` arm for
    /// why this one is a named variant.
    TtReshape,

    // --- linalg
    LinalgMatmul,
    LinalgGeneric,
    LinalgReduce,
    LinalgYield,

    // --- ktdp
    KtdpGetComputeTileId,
    KtdpConstructMemoryView,
    KtdpConstructAccessTile,
    KtdpConstructIndirectAccessTile,
    KtdpLoad,
    KtdpStore,
    /// `ktdp.topk_values` — each row's `k` largest along the operand's last axis, descending,
    /// `k` the result's last extent. No ttir text spells it: [`crate::passes::select_topk`] mints
    /// it from the rounds that state it.
    KtdpTopkValues,
    /// `ktdp.topk_indices` — the lanes of [`OpKind::KtdpTopkValues`]'s values, slot for slot,
    /// ties to the lower lane, held in the operand's element type.
    KtdpTopkIndices,
    /// `ktdp.keep_by_index(%v, %i) {value = fill}` — each row of `v` where its lane is one of the
    /// row's `i` (the lanes [`OpKind::KtdpTopkIndices`] holds), and `fill` elsewhere. No ttir text
    /// spells it: [`crate::passes::select_topk`] mints it from the rounds' last marking.
    KtdpKeepByIndex,

    // --- ktdf
    KtdfCoreletPlan,
    KtdfCorelet,

    /// An op this crate has no variant for, kept with its spelling so a refusal
    /// can name it.
    Other(String),
}

impl OpKind {
    /// ⭐ ELEMENTWISE — MLIR's `ElementwiseMappable`: over shaped operands, an `arith` or `math` op
    /// computes each result element from the operands' elements at its own position, whatever the
    /// shape. Read off the dialect, so the set is the dialects' own and no allowlist.
    pub fn is_elementwise(&self) -> bool {
        let s = self.spelling();
        s.starts_with("arith.") || s.starts_with("math.")
    }

    /// The MLIR spelling. The printer and the parser share this table, so a
    /// round trip cannot drift.
    pub fn spelling(&self) -> &str {
        use OpKind::*;
        match self {
            Module => "builtin.module",
            TtFunc => "tt.func",
            TtReturn => "tt.return",
            FuncFunc => "func.func",
            FuncReturn => "func.return",
            ScfFor => "scf.for",
            ScfYield => "scf.yield",
            UnrealizedConversionCast => "builtin.unrealized_conversion_cast",
            ArithConstant => "arith.constant",
            ArithAddf => "arith.addf",
            ArithAddi => "arith.addi",
            ArithSubf => "arith.subf",
            ArithMulf => "arith.mulf",
            ArithMuli => "arith.muli",
            ArithDivf => "arith.divf",
            ArithDivsi => "arith.divsi",
            ArithDivui => "arith.divui",
            ArithRemsi => "arith.remsi",
            ArithRemui => "arith.remui",
            ArithMaxnumf => "arith.maxnumf",
            ArithMinnumf => "arith.minnumf",
            ArithCmpi => "arith.cmpi",
            ArithCmpf => "arith.cmpf",
            ArithAndi => "arith.andi",
            ArithExtf => "arith.extf",
            ArithTruncf => "arith.truncf",
            ArithIndexCast => "arith.index_cast",
            ArithSelect => "arith.select",
            ArithNegf => "arith.negf",
            ArithSitofp => "arith.sitofp",
            MathExp2 => "math.exp2",
            MathExp => "math.exp",
            MathLog => "math.log",
            MathLog2 => "math.log2",
            MathSqrt => "math.sqrt",
            MathAbsf => "math.absf",
            MathTanh => "math.tanh",
            MathRsqrt => "math.rsqrt",
            TensorSplat => "tensor.splat",
            TensorEmpty => "tensor.empty",
            TensorCollapseShape => "tensor.collapse_shape",
            TensorExpandShape => "tensor.expand_shape",
            TensorGenerate => "tensor.generate",
            TensorYield => "tensor.yield",
            TtGetProgramId => "tt.get_program_id",
            TtMakeTensorDescriptor => "tt.make_tensor_descriptor",
            TtDescriptorLoad => "tt.descriptor_load",
            TtDescriptorStore => "tt.descriptor_store",
            TtDescriptorGather => "tt.descriptor_gather",
            TtDescriptorScatter => "tt.descriptor_scatter",
            TtLoad => "tt.load",
            TtStore => "tt.store",
            TtDot => "tt.dot",
            TtTrans => "tt.trans",
            TtReduce => "tt.reduce",
            TtReduceReturn => "tt.reduce.return",
            TtExpandDims => "tt.expand_dims",
            TtBroadcast => "tt.broadcast",
            TtSplat => "tt.splat",
            TtMakeRange => "tt.make_range",
            TtAddptr => "tt.addptr",
            TtReshape => "tt.reshape",
            LinalgMatmul => "linalg.matmul",
            LinalgGeneric => "linalg.generic",
            LinalgReduce => "linalg.reduce",
            LinalgYield => "linalg.yield",
            KtdpGetComputeTileId => "ktdp.get_compute_tile_id",
            KtdpConstructMemoryView => "ktdp.construct_memory_view",
            KtdpConstructAccessTile => "ktdp.construct_access_tile",
            KtdpConstructIndirectAccessTile => "ktdp.construct_indirect_access_tile",
            KtdpLoad => "ktdp.load",
            KtdpStore => "ktdp.store",
            KtdpTopkValues => "ktdp.topk_values",
            KtdpTopkIndices => "ktdp.topk_indices",
            KtdpKeepByIndex => "ktdp.keep_by_index",
            KtdfCoreletPlan => "ktdf.corelet_plan",
            KtdfCorelet => "ktdf.corelet",
            Other(s) => s,
        }
    }

    /// Parse a spelling. Unknown spellings become [`OpKind::Other`] so the
    /// refusal that follows can quote the real name.
    pub fn from_spelling(s: &str) -> OpKind {
        use OpKind::*;
        match s {
            "builtin.module" | "module" => Module,
            "tt.func" => TtFunc,
            "func.func" => FuncFunc,
            "tt.return" => TtReturn,
            "func.return" | "return" => FuncReturn,
            "scf.for" => ScfFor,
            "scf.yield" => ScfYield,
            "builtin.unrealized_conversion_cast" | "unrealized_conversion_cast" => {
                UnrealizedConversionCast
            }
            "arith.constant" => ArithConstant,
            "arith.addf" => ArithAddf,
            "arith.addi" => ArithAddi,
            "arith.subf" => ArithSubf,
            "arith.mulf" => ArithMulf,
            "arith.muli" => ArithMuli,
            "arith.divf" => ArithDivf,
            "arith.divsi" => ArithDivsi,
            "arith.divui" => ArithDivui,
            "arith.remsi" => ArithRemsi,
            "arith.remui" => ArithRemui,
            "arith.maxnumf" => ArithMaxnumf,
            "arith.minnumf" => ArithMinnumf,
            "arith.cmpi" => ArithCmpi,
            "arith.cmpf" => ArithCmpf,
            "arith.andi" => ArithAndi,
            "arith.extf" => ArithExtf,
            "arith.truncf" => ArithTruncf,
            "arith.index_cast" => ArithIndexCast,
            "arith.select" => ArithSelect,
            "arith.negf" => ArithNegf,
            "arith.sitofp" => ArithSitofp,
            "math.exp2" => MathExp2,
            "math.exp" => MathExp,
            "math.log" => MathLog,
            "math.log2" => MathLog2,
            "math.sqrt" => MathSqrt,
            "math.absf" => MathAbsf,
            "math.tanh" => MathTanh,
            "math.rsqrt" => MathRsqrt,
            "tensor.splat" => TensorSplat,
            "tensor.empty" => TensorEmpty,
            "tensor.collapse_shape" => TensorCollapseShape,
            "tensor.expand_shape" => TensorExpandShape,
            "tensor.generate" => TensorGenerate,
            "tensor.yield" => TensorYield,
            "tt.get_program_id" => TtGetProgramId,
            "tt.make_tensor_descriptor" => TtMakeTensorDescriptor,
            "tt.descriptor_load" => TtDescriptorLoad,
            "tt.descriptor_store" => TtDescriptorStore,
            "tt.descriptor_gather" => TtDescriptorGather,
            "tt.descriptor_scatter" => TtDescriptorScatter,
            "tt.load" => TtLoad,
            "tt.store" => TtStore,
            "tt.dot" => TtDot,
            "tt.trans" => TtTrans,
            "tt.reduce" => TtReduce,
            "tt.reduce.return" => TtReduceReturn,
            "tt.expand_dims" => TtExpandDims,
            "tt.broadcast" => TtBroadcast,
            "tt.splat" => TtSplat,
            "tt.make_range" => TtMakeRange,
            "tt.addptr" => TtAddptr,
            // The flat row-major reinterpretation (`semantic.py`'s `reshape`, `can_reorder`
            // false, no attributes -- the destination extents ride the result type). A
            // NAMED variant rather than `Other` because [`crate::from_ttir::OP_SET`] admits
            // it: a censused op carried as `Other` is the exact anti-pattern that module's
            // doc refuses ("we do not model this" and "we model this as Other on purpose"
            // must not look the same).
            "tt.reshape" => TtReshape,
            "linalg.matmul" => LinalgMatmul,
            "linalg.generic" => LinalgGeneric,
            "linalg.reduce" => LinalgReduce,
            "linalg.yield" => LinalgYield,
            "ktdp.get_compute_tile_id" => KtdpGetComputeTileId,
            "ktdp.construct_memory_view" => KtdpConstructMemoryView,
            "ktdp.construct_access_tile" => KtdpConstructAccessTile,
            "ktdp.construct_indirect_access_tile" => KtdpConstructIndirectAccessTile,
            "ktdp.load" => KtdpLoad,
            "ktdp.store" => KtdpStore,
            "ktdp.topk_values" => KtdpTopkValues,
            "ktdp.topk_indices" => KtdpTopkIndices,
            "ktdp.keep_by_index" => KtdpKeepByIndex,
            "ktdf.corelet_plan" => KtdfCoreletPlan,
            "ktdf.corelet" => KtdfCorelet,
            other => Other(other.to_string()),
        }
    }

    /// Does this op carry regions? Used by the parser to decide whether a
    /// trailing `{` opens a body or an attribute dictionary.
    pub fn is_region_carrying(&self) -> bool {
        matches!(
            self,
            OpKind::Module
                | OpKind::TtFunc
                | OpKind::FuncFunc
                | OpKind::ScfFor
                | OpKind::TtReduce
                | OpKind::LinalgGeneric
                | OpKind::LinalgReduce
                | OpKind::KtdfCoreletPlan
                | OpKind::KtdfCorelet
        )
    }

    /// Is this op free of side effects, so DCE may erase it when its results are
    /// unused?
    ///
    /// `ktdp.load` is DELIBERATELY NOT in this set even though it only reads. The
    /// C++ says why, at `FoldTransIntoAccessTileOrder`: "ktdp.load declares no
    /// memory effects, so the greedy driver treats it as potentially
    /// side-effecting and will NOT DCE it". Reproducing the C++'s DCE means
    /// reproducing that, or a dead untransposed read disappears here and survives
    /// there, and the op counts diverge for a reason no diff would explain.
    pub fn is_pure(&self) -> bool {
        use OpKind::*;
        matches!(
            self,
            ArithConstant
                | ArithAddf
                | ArithAddi
                | ArithSubf
                | ArithMulf
                | ArithMuli
                | ArithDivf
                | ArithDivsi
                | ArithDivui
                | ArithRemsi
                | ArithRemui
                | ArithMaxnumf
                | ArithMinnumf
                | ArithCmpi
                | ArithCmpf
                | ArithAndi
                | ArithExtf
                | ArithTruncf
                | ArithIndexCast
                | ArithSelect
                | MathExp2
                | MathExp
                | MathLog
                | MathLog2
                | MathSqrt
                | TensorSplat
                | TensorEmpty
                | TensorCollapseShape
                | TensorExpandShape
                | TensorGenerate
                | TtExpandDims
                | TtBroadcast
                | TtSplat
                | TtMakeRange
                | TtTrans
                | UnrealizedConversionCast
                | KtdpConstructMemoryView
                | KtdpConstructAccessTile
                | KtdpTopkValues
                | KtdpTopkIndices
                | KtdpKeepByIndex
                | LinalgMatmul
        )
    }
}

//===----------------------------------------------------------------------===//
// AttrKey / Attr
//===----------------------------------------------------------------------===//

/// AN ATTRIBUTE'S KEY, AS A TYPE. Same shape as scratchy's `AttrKey`.
///
/// The keys scratchy also declares keep scratchy's variant name, so a swap is a
/// rename table and not a semantic review.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AttrKey {
    /// `value` -- an `arith.constant`'s payload.
    Value,
    /// `axis` -- `tt.reduce` / `tt.expand_dims`.
    Axis,
    /// `order` -- `tt.trans`.
    Order,
    /// `dimensions` -- `linalg.reduce`.
    Dimensions,
    /// `indexing_maps` -- `linalg.generic`.
    IndexingMaps,
    /// `iterator_types` -- `linalg.generic`.
    IteratorTypes,
    /// `sizes` -- `ktdp.construct_memory_view` static sizes.
    Shape,
    /// `strides` -- `ktdp.construct_memory_view` static strides.
    Strides,
    /// `coordinate_set` -- the memory view's range set.
    CoordinateSet,
    /// `memory_space`.
    MemorySpace,
    /// `access_tile_set`.
    AccessTileSet,
    /// `access_tile_order`.
    AccessTileOrder,
    /// `base_map`.
    BaseMap,
    /// `pattern` -- `ktdf.corelet_plan`.
    Pattern,
    /// `work_division` -- `ktdf.corelet_plan`.
    WorkDivision,
    /// `index` -- `ktdf.corelet`.
    Index,
    /// `data_bounds` -- `ktdf.corelet`.
    DataBounds,
    /// `output_partition` -- `ktdf.corelet`.
    OutputPartition,
    /// `pt_rows` -- `ktdf.corelet`.
    PtRows,
    /// `xrf_capacity` -- `ktdf.corelet`.
    XrfCapacity,
    /// `role` -- `ktdf.corelet`.
    Role,
    /// `ring_send` -- `ktdf.corelet`.
    RingSend,
    /// `ring_recv` -- `ktdf.corelet`.
    RingRecv,
    /// `sym_name` -- the function's `@name`.
    SymName,
    /// `grid` -- the 1-D launch extent the scheduler reads off `func.func`.
    Grid,
    /// `reassociation` -- `tensor.collapse_shape`/`expand_shape`.
    Reassociation,
    /// `spyre.folded_grid_loop` -- THE LAUNCH CONTRACT: launch exactly `work_items`
    /// compute tiles, because the loop's zero-trip guard was folded away.
    FoldedGridLoop,
    /// `spyre.unrolled_grid_loop` -- THE TRIP CONTRACT: `grid` was regridded to
    /// `[num_cores]` by `fold_grid_work_loop`'s unroll arm and the body carries
    /// `work_items / num_cores` copies per core, so every count of position-shaped
    /// things downstream must multiply by the trip factor. `IntList [num_cores,
    /// work_items]`.
    UnrolledGridLoop,
    /// `spyre.partition_clones` -- THE STAGING CONTRACT `unroll_grid_positions` mints with
    /// its clone arguments: which parameter window the host stages at each clone, so a
    /// launcher (or the emulator harness) can bind them. Decoded by [`PartitionClone::all`];
    /// never read as a raw list.
    PartitionClones,
    /// `spyre.canonical_verified` -- DotToLinalg's P1.0 trust tag.
    CanonicalVerified,
    /// `noinline`.
    Noinline,
    /// `predicate` -- `arith.cmpi` / `arith.cmpf`'s comparison keyword (`slt`, `oge`).
    ///
    /// # THIS IS A BARE KEYWORD IN MLIR, NOT AN ATTRIBUTE, AND MISSING IT IS SILENT
    ///
    /// `arith.cmpi slt, %a, %b : i32` prints the predicate as part of the assembly form
    /// with no `= ` and no dictionary, exactly like `tt.get_program_id`'s axis. So a
    /// generic attribute reader finds nothing and the op arrives with NO predicate --
    /// which for a consumer that maps `slt` onto a `lesserthan` opFuncName means every
    /// comparison silently becomes the same one. It is modelled here so the consumer can
    /// read a field, and refused by name when absent.
    Predicate,
    /// Any attribute this crate has no variant for, kept verbatim.
    Other(String),
}

impl AttrKey {
    pub fn spelling(&self) -> &str {
        use AttrKey::*;
        match self {
            Value => "value",
            Axis => "axis",
            Order => "order",
            Dimensions => "dimensions",
            IndexingMaps => "indexing_maps",
            IteratorTypes => "iterator_types",
            Shape => "sizes",
            Strides => "strides",
            CoordinateSet => "coordinate_set",
            MemorySpace => "memory_space",
            AccessTileSet => "access_tile_set",
            AccessTileOrder => "access_tile_order",
            BaseMap => "base_map",
            Pattern => "pattern",
            WorkDivision => "work_division",
            Index => "index",
            DataBounds => "data_bounds",
            OutputPartition => "output_partition",
            PtRows => "pt_rows",
            XrfCapacity => "xrf_capacity",
            Role => "role",
            RingSend => "ring_send",
            RingRecv => "ring_recv",
            SymName => "sym_name",
            Grid => "grid",
            Reassociation => "reassociation",
            FoldedGridLoop => "spyre.folded_grid_loop",
            UnrolledGridLoop => "spyre.unrolled_grid_loop",
            PartitionClones => "spyre.partition_clones",
            CanonicalVerified => "spyre.canonical_verified",
            Noinline => "noinline",
            Predicate => "predicate",
            Other(s) => s,
        }
    }

    pub fn from_spelling(s: &str) -> AttrKey {
        use AttrKey::*;
        match s {
            "value" => Value,
            "axis" => Axis,
            "order" => Order,
            "dimensions" => Dimensions,
            "indexing_maps" => IndexingMaps,
            "iterator_types" => IteratorTypes,
            "sizes" => Shape,
            "strides" => Strides,
            "coordinate_set" => CoordinateSet,
            "memory_space" => MemorySpace,
            "access_tile_set" => AccessTileSet,
            "access_tile_order" => AccessTileOrder,
            "base_map" => BaseMap,
            "pattern" => Pattern,
            "work_division" => WorkDivision,
            "index" => Index,
            "data_bounds" => DataBounds,
            "output_partition" => OutputPartition,
            "pt_rows" => PtRows,
            "xrf_capacity" => XrfCapacity,
            "role" => Role,
            "ring_send" => RingSend,
            "ring_recv" => RingRecv,
            "sym_name" => SymName,
            "grid" => Grid,
            "reassociation" => Reassociation,
            "spyre.folded_grid_loop" => FoldedGridLoop,
            "spyre.unrolled_grid_loop" => UnrolledGridLoop,
            "spyre.partition_clones" => PartitionClones,
            "spyre.canonical_verified" => CanonicalVerified,
            "noinline" => Noinline,
            "predicate" => Predicate,
            other => Other(other.to_string()),
        }
    }
}

/// A floating-point constant, kept as BITS plus its width.
///
/// NOT an `f64`. A splat constant's whole job here is to survive
/// `LegalizeTypes`'s re-round to IEEE half and then be PRINTED the way MLIR
/// prints it, and an `f64` round trip through decimal is exactly where
/// `1.275630e-01` becomes `1.2756e-01`. Bits compare and hash exactly, which a
/// float does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FloatBits {
    pub bits: u64,
    pub width: u32,
}

impl FloatBits {
    pub fn f32(v: f32) -> FloatBits {
        FloatBits {
            bits: v.to_bits() as u64,
            width: 32,
        }
    }

    pub fn f16_from_f32(v: f32) -> FloatBits {
        FloatBits {
            bits: f32_to_f16_bits(v) as u64,
            width: 16,
        }
    }

    pub fn as_f64(self) -> f64 {
        match self.width {
            16 => f16_bits_to_f32(self.bits as u16) as f64,
            32 => f32::from_bits(self.bits as u32) as f64,
            _ => f64::from_bits(self.bits),
        }
    }

    /// Re-round to IEEE half, the way `LegalizeTypes::convertF32ValueAttr` does
    /// (`APFloat::convert(IEEEhalf, rmNearestTiesToEven)`).
    pub fn to_f16(self) -> FloatBits {
        if self.width == 16 {
            return self;
        }
        FloatBits::f16_from_f32(self.as_f64() as f32)
    }

    pub fn is_zero(self) -> bool {
        // Both signed zeros.
        let mask = match self.width {
            16 => 0x7fff,
            32 => 0x7fff_ffff,
            _ => u64::MAX >> 1,
        };
        self.bits & mask == 0
    }
}

/// A parsed attribute. Same variants as scratchy's `Attr`, owned rather than
/// arena-borrowed (see the crate docs for why).
#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    Unit,
    Int(i64),
    IntList(Vec<i64>),
    Float(FloatBits),
    Str(String),
    StrList(Vec<String>),
    Bool(bool),
    /// A dense constant that is a SPLAT: one value, fanned out to `ty`.
    SplatFloat(FloatBits),
    /// An affine map, as its printed body (`"(d0, d1) -> (d1, d0)"`).
    ///
    /// Kept as text ON PURPOSE, and it is the one place this module does. The passes
    /// ported here only ever build identity maps, permutations of them, and the three
    /// fixed `linalg.generic` maps; no pass inspects a map's interior — the one reader
    /// (`dot_to_linalg`'s `weight_is_n_by_k`) compares whole strings against its own
    /// `TRANSPOSED_B_MAPS` const. scratchy has a real `AffineMap` (1378 lines of
    /// `affine.rs`) and a swap adopts it — which is exactly why this stays behind
    /// [`Attr`] instead of being spread through the passes.
    AffineMap(String),
    AffineMapList(Vec<String>),
    /// An affine set (`ktdp` coordinate/tile sets), same reasoning as
    /// [`Attr::AffineMap`].
    AffineSet(String),
    /// A verbatim attribute this crate does not model, kept so it round-trips.
    Verbatim(String),
}

impl Attr {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Attr::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_int_list(&self) -> Option<&[i64]> {
        match self {
            Attr::IntList(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Attr::Str(s) => Some(s),
            _ => None,
        }
    }
    /// The single float of a scalar or splat float attribute.
    pub fn as_float(&self) -> Option<FloatBits> {
        match self {
            Attr::Float(f) | Attr::SplatFloat(f) => Some(*f),
            _ => None,
        }
    }
}

/// One clone argument of `unroll_grid_positions`' clone protocol: a grid position whose
/// window of a grid-partitioned parameter sits at a NONZERO row corner reads (or writes)
/// it through a fresh function argument instead, with the tile rebased to row 0. The
/// host stages `param`'s rows `[row_corner, row_corner + rows)` at the clone's rows
/// `[0, rows)` -- the column window `[col_corner, col_corner + cols)` is NOT rebased, so
/// it is the same columns on both sides -- and, for a parameter the kernel stores to,
/// reads that window back out of the clone after the run.
///
/// Positions, not SSA names: an argument's position is the identity a launcher binds by,
/// and `to_ktir_emit::lower` keeps the function's arguments in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionClone {
    /// The clone's position in the function's argument list.
    pub clone_arg: usize,
    /// The position of the kernel parameter it clones.
    pub param_arg: usize,
    /// The row the position's window starts at in `param`; it starts at row 0 in the clone.
    pub row_corner: i64,
    pub rows: i64,
    pub col_corner: i64,
    pub cols: i64,
}

impl PartitionClone {
    /// Fields per clone in the `spyre.partition_clones` list.
    const FIELDS: usize = 6;

    /// The `spyre.partition_clones` payload for `clones`, in the order given.
    pub fn encode(clones: &[PartitionClone]) -> Attr {
        Attr::IntList(
            clones
                .iter()
                .flat_map(|c| {
                    [
                        c.clone_arg as i64,
                        c.param_arg as i64,
                        c.row_corner,
                        c.rows,
                        c.col_corner,
                        c.cols,
                    ]
                })
                .collect(),
        )
    }

    /// Every clone `func` records, in argument order -- empty when the clone protocol did
    /// not fire. A malformed payload is an error, never a shorter list: binding a prefix of
    /// the clones would leave the rest unstaged and the run would still produce numbers.
    pub fn all(func: &Op) -> crate::Result<Vec<PartitionClone>> {
        let Some(attr) = func.attr(&AttrKey::PartitionClones) else {
            return Ok(Vec::new());
        };
        let list = attr.as_int_list().ok_or_else(|| {
            crate::Refusal::new(
                "partition_clones",
                format!("`spyre.partition_clones` is not an int list: {attr:?}"),
            )
        })?;
        let (clones, rest) = list.as_chunks::<{ Self::FIELDS }>();
        if !rest.is_empty() {
            return Err(crate::Refusal::new(
                "partition_clones",
                format!(
                    "`spyre.partition_clones` holds {} ints, not a whole number of {}-field clones",
                    list.len(),
                    Self::FIELDS
                ),
            ));
        }
        clones
            .iter()
            .map(
                |c @ &[clone_arg, param_arg, row_corner, rows, col_corner, cols]| {
                    let pos = |v: i64| {
                        usize::try_from(v).map_err(|_| {
                            crate::Refusal::new(
                                "partition_clones",
                                format!("negative argument position {v} in {c:?}"),
                            )
                        })
                    };
                    Ok(PartitionClone {
                        clone_arg: pos(clone_arg)?,
                        param_arg: pos(param_arg)?,
                        row_corner,
                        rows,
                        col_corner,
                        cols,
                    })
                },
            )
            .collect()
    }
}

//===----------------------------------------------------------------------===//
// IrType
//===----------------------------------------------------------------------===//

/// An element type. Same role as scratchy's `DType`, narrowed to what this
/// backend's fixtures actually carry -- a wider set is a variant away.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F16,
    F32,
    I1,
    I32,
    /// `si32` -- MLIR's SIGNED integer spelling.
    ///
    /// # A SEPARATE VARIANT, NOT AN ALIAS FOR `I32`, AND THE REASON IS MEASURED
    ///
    /// MLIR drops Triton's signedness in most positions (`i32`), but NOT inside a
    /// `!tt.tensordesc<>` block type -- and `ConvertTTIRToKTDP` carries that spelling
    /// through onto the memory view it builds, so `embedding_granite`'s KTIR contains
    /// `ktdp.construct_memory_view ... : memref<256xsi32>`. Collapsing it to `I32` would
    /// print `memref<256xi32>` on a round trip, which is a different type spelling from
    /// the one the C++ emitted; keeping the variant means the reader and the printer agree
    /// with the toolchain instead of with each other.
    SI32,
    I64,
    Index,
    /// `f8E4M3FN` -- OCP E4M3, the ONE fp8 variant this backend carries, and the one
    /// scratchy's W8A8 chain is card-proven on (`DType::Fp8E4m3`, `ktir_matmul_fp8.rs`).
    /// It exists in this enum for the WEIGHT VIEW only: a Triton kernel loads an fp8
    /// weight through a descriptor whose memref elem is `f8E4M3FN`, and the view's
    /// `AttrKey::Dtype` -- the attribute `ktir-superdsc`'s `regions()` reads to set
    /// `is_fp8` -- must carry it or the arity-3 fp8 door refuses ("the weight view
    /// declares f16 but the program binds 3 input(s)"). A COMPUTED value is never fp8
    /// here: the frontend refuses a mixed `tl.dot(f16, fp8)` (`semantic.py`'s "Both
    /// operands must be same dtype"), so the kernel widens with `.to(tl.float16)` and
    /// the load's RESULT type is f16 already -- which is also scratchy's own contract
    /// (`KTIR_ELEM` types even the fp8 weight load's result F16; `ktdp.load` widens on
    /// read via `TileStorage::Fp8E4m3`).
    ///
    /// # 1 BYTE PER ELEMENT, AND THE SPELLING IS THE DEVICE'S
    ///
    /// MLIR spells it `f8E4M3FN` (triton-frontend parses and mangles it; Triton's
    /// Python name is `fp8e4nv`). One byte per element, packed -- that IS the residency
    /// the device reads, so a host stage for an fp8 weight is byte-per-element at
    /// 128-element sticks, half an f16 stage's size. E5M2 (`f8E5M2`) is deliberately NOT
    /// a variant: nothing in scratchy's chain is proven on it and a second fp8 spelling
    /// would be an invitation to spell a view the device cannot read.
    Fp8E4m3,
}

impl DType {
    pub fn spelling(self) -> &'static str {
        match self {
            DType::F16 => "f16",
            DType::F32 => "f32",
            DType::I1 => "i1",
            DType::I32 => "i32",
            DType::SI32 => "si32",
            DType::I64 => "i64",
            DType::Index => "index",
            DType::Fp8E4m3 => "f8E4M3FN",
        }
    }
    pub fn from_spelling(s: &str) -> Option<DType> {
        Some(match s {
            "f16" => DType::F16,
            "f32" => DType::F32,
            "i1" => DType::I1,
            "i32" => DType::I32,
            "si32" => DType::SI32,
            "i64" => DType::I64,
            "index" => DType::Index,
            "f8E4M3FN" => DType::Fp8E4m3,
            _ => return None,
        })
    }
    /// An fp8 view IS a float view -- it names what the bytes MEAN, not a different
    /// kind of arithmetic. `is_float` gates where a float is legal, and the fp8 weight
    /// view must not be excluded from those positions by accident while its RESULT
    /// values stay f16.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::F32 | DType::Fp8E4m3)
    }
}

/// `ShapedType::kDynamic`, spelled `?`. Same sentinel MLIR uses, so a dynamic
/// extent stays representable rather than being guessed at.
pub const DYNAMIC: i64 = i64::MIN;

/// A VALUE'S TYPE, AS A TYPE -- same shape as scratchy's `IrType`, extended with
/// the two Triton wrapper types the descriptor path needs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IrType {
    /// `tensor<D0xD1x...xE>`
    Tensor {
        dims: Shape,
        elem: DType,
    },
    /// `memref<D0xD1x...xE>`
    MemRef {
        dims: Shape,
        elem: DType,
    },
    /// `!ktdp.access_tile<D0x...xindex>`
    AccessTile {
        dims: Shape,
    },
    /// `!tt.ptr<E>`
    Ptr {
        elem: DType,
    },
    /// `!tt.tensordesc<D0x...xE>` -- the BLOCK shape, which is what the
    /// descriptor patterns read (never the load's result type; a rank-reduced
    /// load would otherwise build a tile that mismatches the view).
    TensorDesc {
        dims: Shape,
        elem: DType,
    },
    Index,
    Scalar(DType),
    /// A type this crate does not model, kept verbatim so it round-trips.
    Verbatim(String),
}

impl IrType {
    pub fn dims(&self) -> Option<&[i64]> {
        match self {
            IrType::Tensor { dims, .. }
            | IrType::MemRef { dims, .. }
            | IrType::AccessTile { dims }
            | IrType::TensorDesc { dims, .. } => Some(dims),
            _ => None,
        }
    }

    pub fn elem(&self) -> Option<DType> {
        match self {
            IrType::Tensor { elem, .. }
            | IrType::MemRef { elem, .. }
            | IrType::TensorDesc { elem, .. }
            | IrType::Ptr { elem } => Some(*elem),
            IrType::Scalar(e) => Some(*e),
            IrType::Index => Some(DType::Index),
            IrType::AccessTile { .. } | IrType::Verbatim(_) => None,
        }
    }

    pub fn rank(&self) -> usize {
        self.dims().map(|d| d.len()).unwrap_or(0)
    }

    /// The same type over a different element type. This is how `LegalizeTypes`
    /// retypes an f32 result to f16 without touching the shape.
    pub fn with_elem(&self, e: DType) -> IrType {
        match self {
            IrType::Tensor { dims, .. } => IrType::Tensor {
                dims: dims.clone(),
                elem: e,
            },
            IrType::MemRef { dims, .. } => IrType::MemRef {
                dims: dims.clone(),
                elem: e,
            },
            IrType::TensorDesc { dims, .. } => IrType::TensorDesc {
                dims: dims.clone(),
                elem: e,
            },
            IrType::Scalar(_) => IrType::Scalar(e),
            other => other.clone(),
        }
    }

    /// The shape with each axis's arithmetic over the kernel's constexprs, for a shaped type.
    pub fn shape(&self) -> Option<&Shape> {
        match self {
            IrType::Tensor { dims, .. }
            | IrType::MemRef { dims, .. }
            | IrType::AccessTile { dims }
            | IrType::TensorDesc { dims, .. } => Some(dims),
            _ => None,
        }
    }

    pub fn with_dims(&self, d: impl Into<Shape>) -> IrType {
        let d = d.into();
        match self {
            IrType::Tensor { elem, .. } => IrType::Tensor {
                dims: d,
                elem: *elem,
            },
            IrType::MemRef { elem, .. } => IrType::MemRef {
                dims: d,
                elem: *elem,
            },
            IrType::AccessTile { .. } => IrType::AccessTile { dims: d },
            IrType::TensorDesc { elem, .. } => IrType::TensorDesc {
                dims: d,
                elem: *elem,
            },
            other => other.clone(),
        }
    }

    pub fn num_elements(&self) -> Option<i64> {
        let d = self.dims()?;
        if d.contains(&DYNAMIC) {
            return None;
        }
        Some(d.iter().product())
    }

    pub fn has_static_shape(&self) -> bool {
        self.dims().map(|d| !d.contains(&DYNAMIC)).unwrap_or(true)
    }

    /// Is this a COMPUTE-DOMAIN f32 -- an f32 scalar or an f32-elemented tensor?
    /// `LegalizeTypes::isComputeF32`.
    pub fn is_compute_f32(&self) -> bool {
        matches!(
            self,
            IrType::Scalar(DType::F32)
                | IrType::Tensor {
                    elem: DType::F32,
                    ..
                }
        )
    }

    /// Does this carry f32 but sit OUT OF SCOPE for `LegalizeTypes` -- a ptr,
    /// tensordesc or memref? `LegalizeTypes::isOutOfScopeF32`.
    pub fn is_out_of_scope_f32(&self) -> bool {
        matches!(
            self,
            IrType::Ptr { .. } | IrType::TensorDesc { .. } | IrType::MemRef { .. }
        )
    }

    /// `getElementTypeOrSelf`.
    pub fn element_or_self(&self) -> Option<DType> {
        self.elem()
    }
}

//===----------------------------------------------------------------------===//
// Op / Region / Func / Module
//===----------------------------------------------------------------------===//

/// A block argument list: an entry block's `(%a: T, %b: T)`.
///
/// An argument IS an SSA value, exactly as in scratchy's `IRFunction::arguments`.
pub type BlockArgs = Vec<(Ssa, IrType)>;

/// A region: block arguments plus a flat op list.
///
/// One block per region. MLIR allows more; NOTHING in the nine ported passes
/// produces a multi-block region, and a form no pass emits is a form no test
/// covers -- so it is refused at the parser rather than half-modelled.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Region {
    pub args: BlockArgs,
    pub ops: Vec<Op>,
}

/// A single operation.
///
/// [`Op::results`] is a LIST, where scratchy's `Operation::result` is one
/// `Option<Ssa>` plus a `result_names` attribute. `scf.for` with five `iter_args`
/// defines five values and every pass here rewires them individually, so the list
/// is the form that makes "rewired result 3 but not result 4" a normal edit
/// instead of an attribute update. A swap to scratchy's shape moves the tail into
/// `result_names`.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub kind: OpKind,
    pub results: Vec<Ssa>,
    pub result_types: Vec<IrType>,
    pub operands: Vec<Ssa>,
    pub attrs: Vec<(AttrKey, Attr)>,
    pub regions: Vec<Region>,
}

impl Op {
    pub fn new(kind: OpKind) -> Op {
        Op {
            kind,
            results: Vec::new(),
            result_types: Vec::new(),
            operands: Vec::new(),
            attrs: Vec::new(),
            regions: Vec::new(),
        }
    }

    pub fn with_result(mut self, v: Ssa, ty: IrType) -> Op {
        self.results.push(v);
        self.result_types.push(ty);
        self
    }

    pub fn with_operands(mut self, ops: impl IntoIterator<Item = Ssa>) -> Op {
        self.operands.extend(ops);
        self
    }

    pub fn with_attr(mut self, k: AttrKey, v: Attr) -> Op {
        self.set_attr(k, v);
        self
    }

    pub fn with_region(mut self, r: Region) -> Op {
        self.regions.push(r);
        self
    }

    pub fn attr(&self, k: &AttrKey) -> Option<&Attr> {
        self.attrs.iter().find(|(key, _)| key == k).map(|(_, v)| v)
    }

    pub fn set_attr(&mut self, k: AttrKey, v: Attr) {
        match self.attrs.iter_mut().find(|(key, _)| *key == k) {
            Some(slot) => slot.1 = v,
            None => self.attrs.push((k, v)),
        }
    }

    pub fn remove_attr(&mut self, k: &AttrKey) {
        self.attrs.retain(|(key, _)| key != k);
    }

    pub fn result(&self) -> Option<Ssa> {
        self.results.first().copied()
    }

    pub fn result_type(&self) -> Option<&IrType> {
        self.result_types.first()
    }

    /// EVERY op inside this one, regions included, in program order.
    pub fn ops_deep(&self) -> Vec<&Op> {
        let mut out = Vec::new();
        fn walk<'o>(ops: &'o [Op], out: &mut Vec<&'o Op>) {
            for o in ops {
                out.push(o);
                for r in &o.regions {
                    walk(&r.ops, out);
                }
            }
        }
        for r in &self.regions {
            walk(&r.ops, &mut out);
        }
        out
    }
}

/// A top-level module: one function per entry, plus the SSA-name hints the text
/// instruments use.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    /// The module's own ops. Normally one [`OpKind::TtFunc`].
    pub ops: Vec<Op>,
    /// Module-level attributes, e.g. DotToLinalg's `spyre.canonical_verified`.
    pub attrs: Vec<(AttrKey, Attr)>,
    /// The next unused [`Ssa`] id. A pass that creates a value takes one from
    /// here, so two passes cannot mint the same name.
    pub next_ssa: u32,
    /// `Ssa -> the spelling it had in text`, PURELY a diagnostic.
    ///
    /// Out of band, and out of [`Op`], on purpose: a pass that could read a
    /// value's name could behave differently for `%acc` than for `%17`, and the
    /// C++ it is ported from cannot -- MLIR's own names are regenerated on every
    /// print. The printer uses these to make a golden diff legible; no pass may.
    pub hints: HashMap<Ssa, String>,
    /// ⭐ EACH DESCRIPTOR'S SHAPE, AS THE KERNEL COMPUTED IT — the front end's
    /// `ValueInfo::described` of every `tt.make_tensor_descriptor` result whose `shape=` is
    /// compile-time: the numbers its shape operands state, with their arithmetic. Out of band like
    /// [`Module::hints`]: the descriptor's type holds the block and its operands the numbers.
    /// `convert_ttir_to_ktdp` gives the memory view it builds this shape.
    pub described: HashMap<Ssa, Shape>,
    /// ⭐ THE BUFFERS THE COMPILER ADDED TO THE KERNEL'S PARAMETERS, in parameter order, after the
    /// kernel's own — the one statement of them. Whoever binds the kernel binds each from this list
    /// by its [`BufferContents`], never by counting parameters. Written by
    /// [`crate::passes::stage_lane_ramps`] and [`crate::passes::spill_gather_indices`].
    pub compiler_buffers: Vec<CompilerBuffer>,
    /// ⭐ EACH GATHER OF A KERNEL PARAMETER'S ROWS — the parameter every `tt.descriptor_gather`
    /// reads rows of, at the rows and element type it reads them, in program order. Written once
    /// by [`crate::passes::record_gathered_tables`], after every pass that reshapes a gather:
    /// whoever binds the kernel reads how its tables are gathered from here.
    pub gathered_tables: Vec<GatheredTable>,
    /// ⭐ THE KERNEL'S OWN ARGUMENTS, as the front end states them
    /// ([`triton_frontend::ttir::KernelArg`]): each parameter at its own place, a scaled weight's
    /// scales after every parameter the kernel names, in this order — ahead of every
    /// [`Module::compiler_buffers`] entry. Whoever binds the kernel binds each weight's codes and
    /// scales from here.
    pub args: Vec<triton_frontend::ttir::KernelArg>,
}

/// One parameter the compiled kernel takes: its own argument, or a buffer the compiler added.
///
/// The kernel's signature is the one list [`Module::parameters`] states — every binder walks it
/// in order, never a positional count of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter {
    /// One of the kernel's own arguments, at its place ([`Module::args`]).
    Kernel(triton_frontend::ttir::KernelArg),
    /// One buffer the compiler appended, after them ([`Module::compiler_buffers`]).
    Compiler(CompilerBuffer),
}

impl Module {
    /// Every parameter the compiled kernel takes, in signature order: its own arguments first,
    /// then the buffers the compiler appended.
    pub fn parameters(&self) -> impl Iterator<Item = Parameter> + '_ {
        self.args.iter().copied().map(Parameter::Kernel).chain(
            self.compiler_buffers
                .iter()
                .copied()
                .map(Parameter::Compiler),
        )
    }
}

/// One gather of a kernel parameter's rows ([`Module::gathered_tables`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatheredTable {
    /// The parameter's position in the kernel's signature.
    pub param: usize,
    /// The rows the gather reads.
    pub rows: u32,
    /// Their element type.
    pub elem: DType,
}

/// One parameter the compiler appended to a kernel, and what its buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilerBuffer {
    param: Ssa,
    contents: BufferContents,
}

/// What a compiler-appended buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferContents {
    /// `[entries]` int32 a gather's computed indices are stored to and read back from
    /// ([`crate::passes::spill_gather_indices`]): the kernel writes it, so it is bound empty.
    Index(IndexEntries),
    /// A lane ramp, int32 `start, start + 1, …` ([`crate::passes::stage_lane_ramps`]): a
    /// compile-time constant the kernel only reads, so it is bound holding exactly these values.
    Lanes(LaneRamp),
    /// The `[n, n]` identity of a float element type ([`crate::passes::relayout_row_vectors`]): a
    /// compile-time constant the kernel only reads.
    Identity(Square),
    /// The `[n, n]` diagonal clamp of a float element type
    /// ([`crate::passes::relayout_reduced_vectors`]): the type's largest finite value on the
    /// diagonal, its lowest off it, so `min(x, clamp)` keeps every finite `x` on the diagonal and
    /// is the lowest value everywhere else. A compile-time constant the kernel only reads.
    DiagonalClamp(Square),
}

/// A float element type a compiler constant holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatElem {
    F16,
    F32,
}

impl FloatElem {
    /// `elem`, when it is a float type.
    pub fn of(elem: DType) -> Option<Self> {
        match elem {
            DType::F16 => Some(FloatElem::F16),
            DType::F32 => Some(FloatElem::F32),
            _ => None,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            FloatElem::F16 => DType::F16,
            FloatElem::F32 => DType::F32,
        }
    }

    /// The type's largest finite value — `65504` in f16, `f32::MAX` — as the f32 that holds it
    /// exactly. Its lowest finite value is its negation.
    pub const fn largest(self) -> f32 {
        match self {
            FloatElem::F16 => 65504.0,
            FloatElem::F32 => f32::MAX,
        }
    }
}

/// The `[n, n]` square of a float element type a compiler matrix constant fills (an identity, a
/// diagonal clamp).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Square {
    n: std::num::NonZeroU32,
    elem: FloatElem,
}

impl Square {
    /// The `[n, n]` square of `elem`, when `n` is a positive `u32`. `const`, so a compile-time
    /// record of one (a generated load-constant list) is minted through this same law.
    pub const fn new(n: i64, elem: FloatElem) -> Option<Self> {
        if n <= 0 || n > u32::MAX as i64 {
            return None;
        }
        match std::num::NonZeroU32::new(n as u32) {
            Some(n) => Some(Self { n, elem }),
            None => None,
        }
    }

    pub const fn n(self) -> std::num::NonZeroU32 {
        self.n
    }

    pub const fn elem(self) -> FloatElem {
        self.elem
    }
}

/// A compiler buffer's contents when it is bound: its shape, and its values in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub enum Initial {
    /// int32 values.
    I32 { shape: Vec<usize>, values: Vec<i32> },
    /// float values of `elem`.
    Float {
        shape: Vec<usize>,
        elem: FloatElem,
        values: Vec<f32>,
    },
}

impl CompilerBuffer {
    pub(crate) fn index(param: Ssa, entries: IndexEntries) -> Self {
        Self {
            param,
            contents: BufferContents::Index(entries),
        }
    }

    pub(crate) fn lanes(param: Ssa, ramp: LaneRamp) -> Self {
        Self {
            param,
            contents: BufferContents::Lanes(ramp),
        }
    }

    pub(crate) fn identity(param: Ssa, id: Square) -> Self {
        Self {
            param,
            contents: BufferContents::Identity(id),
        }
    }

    pub(crate) fn diagonal_clamp(param: Ssa, id: Square) -> Self {
        Self {
            param,
            contents: BufferContents::DiagonalClamp(id),
        }
    }

    /// The kernel parameter this buffer binds to.
    pub fn param(&self) -> Ssa {
        self.param
    }

    /// What the buffer holds.
    pub fn contents(&self) -> BufferContents {
        self.contents
    }
}

impl BufferContents {
    /// What the buffer is bound holding: an index buffer empty (zeros — the kernel writes it before
    /// it reads it), a lane ramp its values, an identity its ones on the diagonal, a diagonal clamp
    /// its type's largest finite value on the diagonal and lowest off it. The one statement every
    /// binder reads.
    pub fn initial(self) -> Initial {
        match self {
            BufferContents::Index(n) => {
                let n = n.get() as usize;
                Initial::I32 {
                    shape: vec![n],
                    values: vec![0; n],
                }
            }
            BufferContents::Lanes(r) => {
                let shape = vec![r.count().get() as usize];
                match r.elem() {
                    None => Initial::I32 {
                        shape,
                        values: r.values().collect(),
                    },
                    Some(elem) => Initial::Float {
                        shape,
                        elem,
                        values: r.values().map(|v| v as f32).collect(),
                    },
                }
            }
            BufferContents::Identity(id) => id.diagonal(1.0, 0.0),
            BufferContents::DiagonalClamp(id) => {
                let m = id.elem().largest();
                id.diagonal(m, -m)
            }
        }
    }
}

impl Square {
    /// The square's `[n, n]` matrix holding `on` on the diagonal and `off` everywhere else.
    fn diagonal(self, on: f32, off: f32) -> Initial {
        let n = self.n().get() as usize;
        Initial::Float {
            shape: vec![n, n],
            elem: self.elem(),
            values: (0..n * n)
                .map(|k| if k / n == k % n { on } else { off })
                .collect(),
        }
    }
}

/// The lane ramp `start, start + 1, …, start + len - 1` — `tl.arange(start, start + len)` — held as
/// int32, or as the float values an exact `sitofp` of it would produce ([`LaneRamp::as_float`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneRamp {
    start: i32,
    len: std::num::NonZeroU32,
    elem: Option<FloatElem>,
}

impl LaneRamp {
    /// The ramp `start..end`, when it is non-empty and its values fit int32. `const`, so a
    /// compile-time record of one (a generated load-constant list) is minted through this same law.
    pub const fn new(start: i64, end: i64) -> Option<Self> {
        let (lo, hi) = (i32::MIN as i64, i32::MAX as i64);
        if start < lo || start > hi || end < lo || end > hi || end <= start {
            return None;
        }
        match std::num::NonZeroU32::new((end - start) as u32) {
            Some(len) => Some(Self {
                start: start as i32,
                len,
                elem: None,
            }),
            None => None,
        }
    }

    /// The same ramp held as `elem` values — the constant an `arith.sitofp` to `elem` of it IS —
    /// when every value is EXACT in `elem` (fp16: `|v| <= 2048`; fp32: `|v| <= 2^24`). `None` when
    /// some value would round: the convert then stays an op.
    pub const fn as_float(self, elem: FloatElem) -> Option<Self> {
        let exact: i64 = match elem {
            FloatElem::F16 => 1 << 11,
            FloatElem::F32 => 1 << 24,
        };
        let first = self.start as i64;
        let last = first + self.len.get() as i64 - 1;
        if first.abs() <= exact && last.abs() <= exact {
            Some(Self {
                elem: Some(elem),
                ..self
            })
        } else {
            None
        }
    }

    /// The element type the buffer holds: int32, or the float the ramp was folded to.
    pub const fn elem(self) -> Option<FloatElem> {
        self.elem
    }

    pub const fn start(self) -> i32 {
        self.start
    }

    /// How many values the ramp holds.
    pub const fn count(self) -> std::num::NonZeroU32 {
        self.len
    }

    /// Its values, in order — the buffer's contents.
    pub fn values(self) -> impl Iterator<Item = i32> {
        (0..self.len.get()).map(move |i| self.start.wrapping_add(i as i32))
    }
}

/// How many int32 indices a compiler-placed index buffer holds: at least one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntries(std::num::NonZeroU32);

impl IndexEntries {
    /// The count, when it is a positive `u32`. `const`, so a compile-time record of one (a generated
    /// load-constant list) is minted through this same law.
    pub const fn new(n: i64) -> Option<Self> {
        if n <= 0 || n > u32::MAX as i64 {
            return None;
        }
        match std::num::NonZeroU32::new(n as u32) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl Module {
    pub fn new() -> Module {
        Module::default()
    }

    /// Mint a fresh SSA name.
    pub fn fresh(&mut self) -> Ssa {
        let v = Ssa(self.next_ssa);
        self.next_ssa += 1;
        v
    }

    /// A fresh name that carries `hint` as its diagnostic spelling. MLIR derives
    /// a rewritten value's printed name from the value it replaced, and matching
    /// that is what makes the golden diff readable.
    pub fn fresh_named(&mut self, hint: &str) -> Ssa {
        let v = self.fresh();
        self.hints.insert(v, hint.to_string());
        v
    }

    pub fn hint(&self, v: Ssa) -> String {
        match self.hints.get(&v) {
            Some(s) => s.clone(),
            None => format!("{}", v.0),
        }
    }

    /// The single kernel function, or an error saying what was found -- the same
    /// contract `triton-superdsc-lower`'s `Module::kernel` had when it read text.
    pub fn kernel(&self) -> crate::Result<&Op> {
        let funcs: Vec<&Op> = self
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::TtFunc || o.kind == OpKind::FuncFunc)
            .collect();
        match funcs.len() {
            1 => Ok(funcs[0]),
            0 => Err(crate::Refusal::new(
                "ktir",
                "no tt.func/func.func in this module",
            )),
            n => Err(crate::Refusal::new(
                "ktir",
                format!(
                    "expected exactly one kernel function, found {n}: {}",
                    funcs
                        .iter()
                        .map(|o| o
                            .attr(&AttrKey::SymName)
                            .and_then(|a| a.as_str())
                            .unwrap_or("<unnamed>")
                            .to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )),
        }
    }

    pub fn kernel_mut(&mut self) -> crate::Result<&mut Op> {
        let n = self
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::TtFunc || o.kind == OpKind::FuncFunc)
            .count();
        if n != 1 {
            // Re-use the immutable path's diagnostic so the two cannot drift.
            self.kernel()?;
        }
        Ok(self
            .ops
            .iter_mut()
            .find(|o| o.kind == OpKind::TtFunc || o.kind == OpKind::FuncFunc)
            .unwrap())
    }

    /// EVERY op in the module, regions included, in program order.
    pub fn ops_deep(&self) -> Vec<&Op> {
        let mut out = Vec::new();
        fn walk<'o>(ops: &'o [Op], out: &mut Vec<&'o Op>) {
            for o in ops {
                out.push(o);
                for r in &o.regions {
                    walk(&r.ops, out);
                }
            }
        }
        walk(&self.ops, &mut out);
        out
    }

    /// How many of each [`OpKind`] the module contains, regions included.
    ///
    /// THE CENSUS. A wrong count IS the bug, so the golden tests assert on this
    /// rather than on a hand-picked op.
    pub fn census(&self) -> Vec<(String, usize)> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for op in self.ops_deep() {
            *counts.entry(op.kind.spelling().to_string()).or_insert(0) += 1;
        }
        let mut v: Vec<(String, usize)> = counts.into_iter().collect();
        v.sort();
        v
    }

    /// The op that defines `v`, searched depth-first over the whole module.
    pub fn def_of(&self, v: Ssa) -> Option<&Op> {
        self.ops_deep().into_iter().find(|o| o.results.contains(&v))
    }

    /// `v`'s type, from its defining op or from a block argument list.
    pub fn type_of(&self, v: Ssa) -> Option<IrType> {
        for op in self.ops_deep() {
            if let Some(i) = op.results.iter().position(|r| *r == v) {
                return op.result_types.get(i).cloned();
            }
            for r in &op.regions {
                if let Some((_, t)) = r.args.iter().find(|(a, _)| *a == v) {
                    return Some(t.clone());
                }
            }
        }
        None
    }

    /// A ONE-SHOT definition/type index over the module AS IT STANDS.
    ///
    /// `def_of`/`type_of` are whole-module scans, and the passes call them per
    /// operand from per-op loops -- quadratic at kernel scale (~160k ops). This
    /// snapshot turns that into hash lookups for the duration of one pass phase:
    /// build it, resolve through it, drop it. It carries no invariant the module
    /// must maintain (it is NOT stored on the module), so a pass that MUTATES
    /// mid-phase builds a new one -- the same law as `walk::paths`' collect-first
    /// shape, and the reason it is returned rather than cached.
    pub fn def_index(&self) -> DefIndex {
        let mut defs: HashMap<Ssa, usize> = HashMap::with_capacity(self.next_ssa as usize);
        let mut tys = HashMap::with_capacity(self.next_ssa as usize);
        fn walk(
            ops: &[Op],
            defs: &mut HashMap<Ssa, usize>,
            tys: &mut HashMap<Ssa, IrType>,
            offset: &mut usize,
        ) {
            for o in ops {
                let here = *offset;
                *offset += 1;
                for (r, t) in o.results.iter().zip(o.result_types.iter()) {
                    defs.insert(*r, here);
                    tys.insert(*r, t.clone());
                }
                for reg in &o.regions {
                    for (a, t) in reg.args.iter() {
                        tys.insert(*a, t.clone());
                    }
                    walk(&reg.ops, defs, tys, offset);
                }
            }
        }
        let mut offset = 0usize;
        walk(&self.ops, &mut defs, &mut tys, &mut offset);
        // Owning copies, not borrows: a pass phase holds this index ACROSS the
        // mutations it applies (the descriptor walk splices while reading shape
        // constants), so a borrowing index would fight the borrow checker for no
        // semantic gain -- the ops it points at are identified by PATH, resolved
        // through `walk::at`, never held.
        //
        // ⛔ HEADS, NOT OPS. A whole-`Op` copy carries its regions, so copying every op of a
        // nested module copied each subtree once per enclosing op -- the function op alone
        // is the whole module -- and the fixed-point passes rebuild this index every trip.
        // MEASURED: the copy was the largest single cost of `to_ktir` on a 256-row attention
        // chunk. A definition's consumers read its kind, operands, results and attributes;
        // [`OpHead`] is exactly that, so a reader that wanted the body does not compile.
        let ops: Vec<OpHead> = self.ops_deep().into_iter().map(OpHead::of).collect();
        DefIndex {
            defs,
            tys,
            ops: Some(ops),
        }
    }
}

/// An op WITHOUT its regions — what a [`DefIndex`] hands back for a definition.
#[derive(Clone, Debug, PartialEq)]
pub struct OpHead {
    pub kind: OpKind,
    pub results: Vec<Ssa>,
    pub result_types: Vec<IrType>,
    pub operands: Vec<Ssa>,
    pub attrs: Vec<(AttrKey, Attr)>,
}

impl OpHead {
    fn of(o: &Op) -> OpHead {
        OpHead {
            kind: o.kind.clone(),
            results: o.results.clone(),
            result_types: o.result_types.clone(),
            operands: o.operands.clone(),
            attrs: o.attrs.clone(),
        }
    }

    pub fn attr(&self, k: &AttrKey) -> Option<&Attr> {
        self.attrs.iter().find(|(key, _)| key == k).map(|(_, v)| v)
    }

    pub fn result(&self) -> Option<Ssa> {
        self.results.first().copied()
    }

    pub fn result_type(&self) -> Option<&IrType> {
        self.result_types.first()
    }
}

/// The resolved-by-hash twin of [`Module::def_of`] / [`Module::type_of`] over one
/// module snapshot. Definitions shadow exactly as the depth-first scan does --
/// the LAST walk visit wins in both, since a module's SSA names are unique by
/// construction (`Module::fresh`).
pub struct DefIndex {
    defs: HashMap<Ssa, usize>,
    tys: HashMap<Ssa, IrType>,
    ops: Option<Vec<OpHead>>,
}

impl DefIndex {
    pub fn def_of(&self, v: Ssa) -> Option<&OpHead> {
        let i = self.defs.get(&v).copied()?;
        self.ops.as_ref()?.get(i)
    }

    pub fn type_of(&self, v: Ssa) -> Option<IrType> {
        self.tys.get(&v).cloned()
    }
}

//===----------------------------------------------------------------------===//
// f16 <-> f32, by bits
//===----------------------------------------------------------------------===//

/// f32 -> IEEE half, round-nearest-ties-to-even. This is `APFloat::convert(
/// APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven)`, which is what
/// `LegalizeTypes::convertF32ValueAttr` calls, so the re-rounded constant a
/// ported `LegalizeTypes` produces is bit-identical to the C++'s.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN. A NaN keeps a non-zero payload so it stays a NaN.
        let m = (mant >> 13) as u16;
        return sign | 0x7c00 | if mant != 0 { m.max(1) } else { 0 };
    }

    // Unbiased exponent, re-biased for half (15).
    let he = exp - 127 + 15;
    if he >= 0x1f {
        return sign | 0x7c00; // overflow -> inf
    }
    if he <= 0 {
        // Subnormal half, or zero. Shift the implicit 1 back in and round.
        if he < -10 {
            return sign; // rounds to zero
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - he) as u32;
        let mut half = (m >> shift) as u16;
        // Round to nearest, ties to even, from the bits shifted out.
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }

    let mut h = ((he as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1; // may carry into the exponent, which is correct
    }
    sign | h
}

/// IEEE half bits -> f32, exact (every half is representable).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = ((h as u32) & 0x03ff) << 13;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half -> normal f32: renormalize.
        let mut e = 0u32;
        let mut m = mant;
        while m & 0x0080_0000 == 0 {
            m <<= 1;
            e += 1;
        }
        m &= !0x0080_0000;
        return f32::from_bits(sign | ((127 - 15 - e + 1) << 23) | m);
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | mant);
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | mant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_matches_mlir_printing_of_the_flash_scale() {
        // THE constant the attention fixture carries: sm_scale * 1.44269504 with
        // sm_scale = 1/sqrt(128). ttir has it as f32 `0.127517432`; the C++ KTIR
        // prints the f16 as `1.275630e-01`. If our re-round differs by one ULP the
        // golden diff fails on a constant, which is the bug this pins.
        let f32v = 0.127_517_43_f32;
        let h = FloatBits::f32(f32v).to_f16();
        assert_eq!(h.width, 16);
        // The nearest f16 is 0.1275634765625: exponent -3 (biased 12) with mantissa
        // 21, i.e. 0x3015. MLIR prints it `1.275630e-01`.
        assert_eq!(h.bits, 0x3015, "f16 bits of the flash qk_scale");
        let back = h.as_f64();
        assert!((back - 0.1275634765625).abs() < 1e-12, "got {back}");
    }

    #[test]
    fn f16_specials_survive() {
        // -inf is the flash kernel's m_i init, printed `0xFC00`.
        let ninf = FloatBits {
            bits: 0xFC00,
            width: 16,
        };
        assert!(ninf.as_f64().is_infinite() && ninf.as_f64() < 0.0);
        assert_eq!(FloatBits::f16_from_f32(1.0).bits, 0x3c00);
        assert_eq!(FloatBits::f16_from_f32(0.0).bits, 0x0000);
        assert!(FloatBits::f16_from_f32(0.0).is_zero());
        assert!(!FloatBits::f16_from_f32(1.0).is_zero());
    }

    #[test]
    fn ties_go_to_even() {
        // 1 + 2^-11 is exactly halfway between 1.0 (0x3c00) and the next half
        // (0x3c01); ties-to-even must pick 0x3c00.
        let halfway = 1.0_f32 + 2.0_f32.powi(-11);
        assert_eq!(f32_to_f16_bits(halfway), 0x3c00);
        // 1 + 3*2^-11 is halfway between 0x3c01 and 0x3c02 -> even is 0x3c02.
        let halfway2 = 1.0_f32 + 3.0 * 2.0_f32.powi(-11);
        assert_eq!(f32_to_f16_bits(halfway2), 0x3c02);
    }

    #[test]
    fn out_of_scope_f32_is_not_compute_f32() {
        // The distinction LegalizeTypes' island gate turns on: a memref<f32> must
        // never be retyped, or its bytes are reinterpreted as f16.
        let t = IrType::Tensor {
            dims: vec![64].into(),
            elem: DType::F32,
        };
        assert!(t.is_compute_f32() && !t.is_out_of_scope_f32());
        let m = IrType::MemRef {
            dims: vec![64].into(),
            elem: DType::F32,
        };
        assert!(!m.is_compute_f32() && m.is_out_of_scope_f32());
        let p = IrType::Ptr { elem: DType::F32 };
        assert!(!p.is_compute_f32() && p.is_out_of_scope_f32());
    }

    #[test]
    fn ktdp_load_is_not_pure_so_dce_leaves_it_where_the_cpp_does() {
        assert!(!OpKind::KtdpLoad.is_pure());
        assert!(OpKind::ArithConstant.is_pure());
    }

    /// A float compare is its own kind, pure as MLIR's `arith.cmpf` is, so DCE takes a compare
    /// nothing reads — the slot compares a top-k selection leaves, for one.
    #[test]
    fn a_float_compare_is_its_own_pure_kind() {
        assert_eq!(OpKind::from_spelling("arith.cmpf"), OpKind::ArithCmpf);
        assert_eq!(OpKind::ArithCmpf.spelling(), "arith.cmpf");
        assert!(OpKind::ArithCmpf.is_pure());
    }
}
