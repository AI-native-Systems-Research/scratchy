// SPDX-License-Identifier: Apache-2.0
//! THE WIRE LAYER — the SuperDSC type itself, and the ONLY types here that derive [`Serialize`].
//!
//! ⭐ THE SUPERDSC IR IS TWO LAYERS, AND THIS IS THE OUTER ONE. The typed core
//! ([`crate::superdsc_opspec`]) carries the witnesses and derives nothing; these structs are the
//! JSON dxp reads, and `emit_sdsc` is the sole bridge between them. That split is
//! `superdsc_opspec`'s own stated design — it is why the extraction's first move, the typed core,
//! could not bring `Dsc`/`SdscOp` with it.
//!
//! ⛔ THE EXTRACTION PLAN SAID THIS COULD ONLY MOVE WITH `emit_sdsc`. It is wrong, and the
//! correction is what lets the crate own the SuperDSC type early: every struct below is pure data
//! with `pub` fields, and the three generators take extents plus a [`StickLayout`] — nothing here
//! names a placement, a bundle or a tape. So `emit_sdsc` can go on constructing these values from
//! the other side of the boundary until it moves in its turn.
//!
//! ⛔ TRAILING UNDERSCORES ON KEYS ARE MANDATORY — DeepTools reads them verbatim.

// ⛔ THIS TRAVELLED WITH THE STRUCTS; IT IS NOT A NEW SUPPRESSION. Every field name below IS the
// JSON key DeepTools reads (`coreIdToWkSlice_`, `maxDimSizes_`, `dsType_`, …), so renaming one to
// snake_case renames it on the wire. `lower_subtile_tape_to_superdsc.rs:31` carries exactly this
// module-level attribute for exactly these structs; it moves where they moved.
#![allow(non_snake_case)]

use crate::coord::DimCoord;
use crate::op_space::{Extents, OpSpace};
use crate::sdsc_abstract::{DeviceWalk, StickLayout};
use crate::superdsc_error::SuperDscError;
use crate::superdsc_opspec::{
    ArgView, Component, DeviceAxis, Df, DimName, EpilogueOpFunc, ExUnit, OpFunc, OpSpec, Role,
    Scale, SdscFoldSet, WalkAxis, WorkPlan,
};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::NonZeroU32;

// ───────────────────────────────────────────────────────────────────────────
// SuperDSC JSON wire structs — the FRONTEND-MINIMAL field set mirroring
// torch-spyre `compute_ops.py generate_sdsc`. These are the ONLY types that
// derive `Serialize`; the typed `OpSpec`/`TensorArg`/`WorkPlan` core (the
// witnesses) lowers into them via `emit_sdsc`. The over-CONSTRAINING fields
// (register-file memOrg, hand-set fold factors, hand-set exUnit) are unset
// BY CONSTRUCTION upstream — they cannot reach these structs. Trailing
// underscores on keys are MANDATORY (DeepTools reads them verbatim).
// ───────────────────────────────────────────────────────────────────────────

/// `{"factor_": N, "label_": "core"}` — a fold (core/corelet/time) descriptor.
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FoldProp {
    pub factor_: i64,
    pub label_: &'static str,
}

/// An iteration space as the descriptor writes it: `name_`, then each dim the op iterates under its
/// slot, in the slot order torch-spyre writes (`in_`, `out_`, `mb_`, `x_`, `y_`). A dim the op does not
/// iterate is OMITTED, never written as a `-1` filler: torch-spyre's real frontend `N_` emits only the
/// dims an op uses (`{name_:"n", out_:64}`, verified on compiled `torch.rsqrt`/`add`/`mul`), and the
/// fillers were the last difference between scratchy's rsqrt SDSC and torch-spyre's. scratchy iterates
/// none of the `i`/`j`/`ij` slots, so they are not representable. The space carries none of the
/// scheduler's maps (`rowSplit_`, `peSfpSplit_`, `paddingSizes_`, the symbolic-dim maps): it is
/// unpadded by construction, and the `coreletSplit_` dxp's corelet split writes is the split's,
/// written beside it ([`Rewrite::corelet_split`]).
struct WrittenSpace {
    name: &'static str,
    extents: Extents,
}

impl Serialize for WrittenSpace {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = ser.serialize_map(None)?;
        m.serialize_entry("name_", self.name)?;
        for d in [Dim::In, Dim::Out, Dim::Mb, Dim::X, Dim::Y] {
            if let Some(e) = self.extents.get(d) {
                m.serialize_entry(d.slot(), &e)?;
            }
        }
        m.end()
    }
}

/// `coreletSplit_`: the dim a per-core space is split along across a core's corelets, and each
/// corelet's (equal) share of it, `{dim: [share; corelets]}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreletShares {
    pub dim: Dim,
    pub share: u64,
    pub corelets: u32,
}

impl Serialize for CoreletShares {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        struct Each(u64, u32);
        impl Serialize for Each {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.collect_seq((0..self.1).map(|_| self.0))
            }
        }
        let mut m = ser.serialize_map(Some(1))?;
        m.serialize_entry(&self.dim, &Each(self.share, self.corelets))?;
        m.end()
    }
}

// ⛔ `pub fn ex_unit(op_func: &str)` WAS HERE AND IS DELETED, NOT DEPRECATED.
//
// It answered `"pt"` for `"matmul" | "batchmatmul"` and `_ => "sfp"`, and its own doc called itself a
// deprecated string helper "kept only so any out-of-module caller still resolves". There were NO
// callers, in this crate or anywhere in the workspace — so it resolved nothing and only waited to be
// found. Three ways it was wrong for whoever found it:
//
//   1. It CONTRADICTED the typed [`OpFunc::ex_unit`] it deferred to. `OpFunc::Transpose.ex_unit()` is
//      `"pt"`; this returned `"sfp"` for its wire name `interslicetranspose_fp16`, because that name
//      is neither of the two it matched.
//   2. The names that actually reach JSON for a quantized matmul are `matmulfp8` / `matmulint8` /
//      `batchmatmulfp8` / `batchmatmulint8` (see `emit_sdsc`'s `opFuncName`), and none of the four
//      matches the bare spellings — so all four would have taken the `_` arm and reported the SFP
//      unit for a PT-unit matmul.
//   3. The `_ => "sfp"` was a SILENT default over an open string domain: a typo answered confidently.
//
// `OpFunc::ex_unit` is the sole producer, returns a sealed `ExUnit` newtype with no public
// constructor, and is exhaustive over the enum. There is nothing a string version can do that is not
// either that call or a bug.

/// Affine-fold leaf for `dim_prop_func` entries. The fixture uses `{"Affine":
/// {alpha_,beta_}}` for linear per-index maps, `{"Const":{}}` for a fixed value,
/// and `{"Map":{}}` for an explicit `data_` lookup table (per-core addresses).
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FoldFunc {
    Affine { alpha_: i64, beta_: i64 },
    Const {},
    Map {},
}

/// `memOrg_` component presence for one tensor. FRONTEND-MINIMAL: torch-spyre
/// `compute_ops.py` emits ONLY `{"isPresent": 1}` per component — the size/pad/
/// offset/allocateNode fields are scheduler outputs (over-specifying them was a
/// DtException 1535 source). Just the presence flag here.
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemPresence {
    pub isPresent: u8,
}

/// `memOrg_` = the components a tensor is resident in. SEALED to EXACTLY hbm/lx
/// (witness: NO register-file key like `pelrf` can be added — the frontend never
/// emits one; the L3 scheduler assigns l0/ptxrf/pelrf). Serializes to the minimal
/// `{"hbm":{"isPresent":1},"lx":{"isPresent":1}}` (or hbm-only / lx-only).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemOrg {
    hbm: Option<MemPresence>,
    lx: Option<MemPresence>,
}
impl MemOrg {
    /// Whether the tensor is resident in HBM (`LabeledDsInfo::isHbmPinned`).
    pub fn in_hbm(&self) -> bool {
        self.hbm.is_some()
    }
    /// Whether the tensor is resident in LX.
    pub fn in_lx(&self) -> bool {
        self.lx.is_some()
    }
    /// Default residency: present in BOTH hbm and lx (the matmul/pointwise case).
    pub fn hbm_lx() -> Self {
        MemOrg {
            hbm: Some(MemPresence { isPresent: 1 }),
            lx: Some(MemPresence { isPresent: 1 }),
        }
    }
    /// HBM-only (index tensors must reside in HBM — no LX indirect addressing).
    pub fn hbm_only() -> Self {
        MemOrg {
            hbm: Some(MemPresence { isPresent: 1 }),
            lx: None,
        }
    }
    /// LX-only (an op-local scratchpad dataspace).
    pub fn lx_only() -> Self {
        MemOrg {
            hbm: None,
            lx: Some(MemPresence { isPresent: 1 }),
        }
    }
}
// Custom Serialize so absent components are simply omitted (never a `null`),
// matching torch-spyre's conditional dict; and so NO register-file key exists.
impl Serialize for MemOrg {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        MemOrgEntries {
            hbm: self.hbm.as_ref(),
            lx: self.lx.as_ref(),
            load_ibr: None,
            store_ibr: None,
        }
        .serialize(ser)
    }
}

/// A `memOrg_`'s entries, each omitted when absent: the residency, then the index buffers dxp's L3
/// schedule allocates a paged DSC's index tensor in (no register file).
struct MemOrgEntries<'a> {
    hbm: Option<&'a MemPresence>,
    lx: Option<&'a MemPresence>,
    load_ibr: Option<&'a MemPresence>,
    store_ibr: Option<&'a MemPresence>,
}

impl Serialize for MemOrgEntries<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let entries = [
            ("hbm", self.hbm),
            ("lx", self.lx),
            ("l3luibr", self.load_ibr),
            ("l3suibr", self.store_ibr),
        ];
        let n = entries.iter().filter(|(_, p)| p.is_some()).count();
        let mut m = ser.serialize_map(Some(n))?;
        for (key, p) in entries {
            if let Some(p) = p {
                m.serialize_entry(key, p)?;
            }
        }
        m.end()
    }
}

/// A dim scratchy lays a tensor out over. Its wire form is dxp's name for it; dims order as their
/// names do, which is the order dxp's dim-keyed maps take.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Dim {
    In,
    Mb,
    Out,
    X,
    Y,
}

impl Dim {
    pub const COUNT: usize = 5;
    pub const ALL: [Dim; Dim::COUNT] = [Dim::In, Dim::Mb, Dim::Out, Dim::X, Dim::Y];

    /// Whether this is `other`: `==`, as a `const fn`.
    pub const fn is(self, other: Dim) -> bool {
        self as usize == other as usize
    }

    /// dxp's name for the dim.
    pub const fn name(self) -> &'static str {
        match self {
            Dim::In => "in",
            Dim::Mb => "mb",
            Dim::Out => "out",
            Dim::X => "x",
            Dim::Y => "y",
        }
    }

    /// The dim's slot in a written iteration space (`<name>_`).
    pub const fn slot(self) -> &'static str {
        match self {
            Dim::In => "in_",
            Dim::Mb => "mb_",
            Dim::Out => "out_",
            Dim::X => "x_",
            Dim::Y => "y_",
        }
    }

    /// The dim the emitter names `name`: the emitter's dims are names, and this is where one
    /// becomes a [`Dim`]. A name that is none of the five is an emit error.
    pub fn of_name(name: &str) -> Result<Dim, SuperDscError> {
        Dim::ALL
            .into_iter()
            .find(|d| d.name() == name)
            .ok_or_else(|| SuperDscError(format!("a dim scratchy does not lay out over: {name}")))
    }

    /// [`Dim::of_name`] over a layout.
    pub fn of_names(names: &[&str]) -> Result<Vec<Dim>, SuperDscError> {
        names.iter().map(|n| Dim::of_name(n)).collect()
    }
}

impl std::fmt::Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Serialize for Dim {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(self.name())
    }
}

impl Serialize for Role {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(self.ds_type())
    }
}

impl Serialize for Scale {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_i64(self.to_i64())
    }
}

impl Serialize for ExUnit {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(self.as_str())
    }
}

impl Serialize for Component {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(self.name())
    }
}

/// A dataspace's element format as `labeledDs_` writes it: its `wordLength`, then its
/// `dataFormat_`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WireDf(pub Df);

impl Serialize for WireDf {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = ser.serialize_map(Some(2))?;
        m.serialize_entry("wordLength", &self.0.word_length())?;
        m.serialize_entry("dataFormat_", self.0.dataformat())?;
        m.end()
    }
}

/// One tensor descriptor in `labeledDs_`, its `ldsIdx_` its place there ([`Dsc::labeled`]).
/// FRONTEND-MINIMAL: torch-spyre emits
/// only `{ldsIdx_, dsName_, dsType_, scale_, wordLength, dataFormat_, memOrg_}`.
/// The dropped fields (density_/segment_/isStatic_/level/hbm*Size_/lx*Size_/…)
/// are scheduler-filled — emitting them mis-sized the LX chunk (1535). `scale_`:
/// 1 = active, -1 = reduction (non-stick), -2 = stick-aligned reduction (sealed
/// to the `Scale` enum upstream — never a free integer).
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LabeledDs {
    pub dsType_: Role,
    pub scale_: Cow<'static, [Scale]>,
    /// `wordLength` and `dataFormat_`, both the tensor's [`Df`]'s.
    #[serde(flatten)]
    pub df: WireDf,
    pub memOrg_: MemOrg,
}

/// The allocations dxp's L3 schedule makes for a paged DSC's index tensor past its HBM residency
/// (`createStoreIndexTensorToLx`, `createStoreIndexTensorToIbr`), each a `memOrg_` entry made by
/// its allocation alone (`memOrg_[c].allocateNode_ = …`), so with nothing present (`isPresent` 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexCopies {
    /// A copy in LX (`lx`).
    pub lx: bool,
    /// The L3 load unit's index buffer (`l3luibr`).
    pub load_ibr: bool,
    /// The L3 store unit's index buffer (`l3suibr`).
    pub store_ibr: bool,
}

/// A labeled dataspace's name, `Tensor<place>`: its place in `labeledDs_` (`dsName_`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorName(pub u32);

impl TensorName {
    /// The most dataspaces an op labels: its operands.
    pub const MAX: usize = 16;

    /// Every name, `Tensor0` through `Tensor15`.
    const NAMES: [&'static str; TensorName::MAX] = [
        "Tensor0", "Tensor1", "Tensor2", "Tensor3", "Tensor4", "Tensor5", "Tensor6", "Tensor7",
        "Tensor8", "Tensor9", "Tensor10", "Tensor11", "Tensor12", "Tensor13", "Tensor14",
        "Tensor15",
    ];

    /// The name as text.
    pub const fn as_str(self) -> &'static str {
        TensorName::NAMES[self.0 as usize]
    }
}

impl std::fmt::Display for TensorName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for TensorName {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(self)
    }
}

/// A compute op's reference to a labeled dataspace, `Tensor<i>-idx<i>`: its name at its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LdsRef(pub u32);

impl LdsRef {
    /// The dataspace it names, its place in `labeledDs_`.
    pub const fn place(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for LdsRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-idx{}", TensorName(self.0), self.0)
    }
}

impl Serialize for LdsRef {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(self)
    }
}

/// A labeled dataspace under its `ldsIdx_`, its place in `labeledDs_`, resident in LX too if a
/// later stage stages it there (`in_lx`), and allocated where `copies` says.
struct IndexedLds<'a> {
    ldsIdx_: u32,
    lds: &'a LabeledDs,
    in_lx: bool,
    copies: IndexCopies,
}

impl Serialize for IndexedLds<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let lds = self.lds;
        const PRESENT: MemPresence = MemPresence { isPresent: 1 };
        const ABSENT: MemPresence = MemPresence { isPresent: 0 };
        let copies = self.copies;
        let lx = if self.in_lx {
            Some(&PRESENT)
        } else {
            lds.memOrg_.lx.as_ref()
        };
        assert!(
            !(copies.lx && lx.is_some()),
            "an index's LX copy is its only LX entry"
        );
        let mem_org = MemOrgEntries {
            hbm: lds.memOrg_.hbm.as_ref(),
            lx: lx.or(copies.lx.then_some(&ABSENT)),
            load_ibr: copies.load_ibr.then_some(&ABSENT),
            store_ibr: copies.store_ibr.then_some(&ABSENT),
        };
        let mut m = ser.serialize_map(None)?;
        m.serialize_entry("ldsIdx_", &self.ldsIdx_)?;
        m.serialize_entry("dsName_", &TensorName(self.ldsIdx_))?;
        m.serialize_entry("dsType_", &lds.dsType_)?;
        m.serialize_entry("scale_", &lds.scale_)?;
        m.serialize_entry("wordLength", &lds.df.0.word_length())?;
        m.serialize_entry("dataFormat_", lds.df.0.dataformat())?;
        m.serialize_entry("memOrg_", &mem_org)?;
        m.end()
    }
}

/// `computeOp_` entry. `exUnit` is a sealed `ExUnit` value from `OpFunc::ex_unit`
/// only (witness #6) — never hand-set on a matmul.
///
/// FRONTEND-MINIMAL, like `LabeledDs` above: torch-spyre's real frontend emits ONLY the
/// 6 core fields + the four labeledDs lists — VERIFIED on compiled `torch.rsqrt`/
/// `F.rms_norm`/`add`/`mul` (every op = `exUnit/opFuncName/attributes_/location/
/// inputLabeledDs/outputLabeledDs`, NOTHING else). The scheduler-filled fields the
/// vendor's hand-built fixtures carry (`auxLoopName`/`isAtMainLoop`/`isAtTop`/`level`/
/// `coreExclude`/`coreClExclude`/`opConsts`) are NOT ours to emit, on two independent
/// witnesses: (1) the real frontend omits them and computes rsqrt CORRECTLY on-card —
/// a prior me ADDED them citing the dxp `sdsc_silu.json` fixture, but an explicit
/// `auxLoopName: ""` plausibly tells dxp "no aux loop" → suppresses the SFP
/// Newton-Raphson refine (rsqrt→1/x); (2) the dev stack's new SDSC-JSON validator
/// rejects them outright ("Unrecognized field") — MEASURED: the tiny26 bake's dxp
/// refused the vendor topk pair's verbatim fixture row, the only emission that ever
/// carried them (same validator class as the `location: "invalid"` rejection in
/// `emit`). `interimLabeledDs`/`indirectAccessIndexLabeledDs` are the frontend's own
/// conditional lists — skip-if-empty, populated when a paged op names them.
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputeOp {
    pub exUnit: ExUnit,
    pub opFuncName: OpFuncName,
    pub attributes_: ComputeAttrs,
    pub location: &'static str,                 // "Inner"
    pub inputLabeledDs: Cow<'static, [LdsRef]>, // ["Tensor0-idx0", …]
    #[serde(skip_serializing_if = "<[LdsRef]>::is_empty")]
    pub interimLabeledDs: Cow<'static, [LdsRef]>,
    pub outputLabeledDs: Cow<'static, [LdsRef]>,
    #[serde(skip_serializing_if = "<[LdsRef]>::is_empty")]
    pub indirectAccessIndexLabeledDs: Cow<'static, [LdsRef]>,
}
/// A compute op's `opFuncName`: its op function, a matmul's spelled with its quantized operands'
/// format (`bmm.ddl`'s `matmulfp8`/`matmulint8`/`batchmatmulfp8`/`batchmatmulint8`), or a fused
/// epilogue's aux op. Written as dxp's name for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpFuncName(FuncName);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FuncName {
    Op(OpFunc),
    /// A matmul or batch matmul over quantized operands.
    Quantized(OpFunc, QuantizedOperands),
    Epilogue(EpilogueOpFunc),
}

/// The format of a quantized matmul's operands, its `opFuncName`'s suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantizedOperands {
    Fp8,
    Int8,
}

impl OpFuncName {
    /// `op`'s name, over operands of format `operands` (its first non-output operand's): a matmul
    /// over fp8 or int8 operands is that matmul's quantized kernel; every other op is its own name.
    pub fn of_op(op: OpFunc, operands: Option<Df>) -> Self {
        let quantized = match operands {
            Some(Df::Fp8) => Some(QuantizedOperands::Fp8),
            Some(Df::SenInt8) => Some(QuantizedOperands::Int8),
            _ => None,
        };
        match (op, quantized) {
            (OpFunc::Matmul | OpFunc::BatchMatmul, Some(q)) => {
                OpFuncName(FuncName::Quantized(op, q))
            }
            _ => OpFuncName(FuncName::Op(op)),
        }
    }

    /// A fused epilogue's aux op.
    pub fn of_epilogue(op: EpilogueOpFunc) -> Self {
        OpFuncName(FuncName::Epilogue(op))
    }

    /// The op function, unless this is a fused epilogue's aux op.
    pub fn op(self) -> Option<OpFunc> {
        match self.0 {
            FuncName::Op(op) | FuncName::Quantized(op, _) => Some(op),
            FuncName::Epilogue(_) => None,
        }
    }

    /// The format of a quantized matmul's operands, which its name ends with; `None` for every
    /// other op.
    pub fn quantized(self) -> Option<QuantizedOperands> {
        match self.0 {
            FuncName::Quantized(_, q) => Some(q),
            FuncName::Op(_) | FuncName::Epilogue(_) => None,
        }
    }

    /// One of the ops `topk.ddl` serves, whose core-to-core chain carries the k largest values seen
    /// so far (`isTopkLikeOpFunc`, dsc/dscdefn.cpp:164: `topkindex`, `topkvalue`, `maskbyindex`,
    /// `keepbyindex`). Of the four, scratchy's op functions have the pair and the keep
    /// ([`OpFunc::in_topk_template`]).
    pub fn is_topk_like(self) -> bool {
        matches!(self.0, FuncName::Op(op) if op.in_topk_template())
    }
}

impl std::fmt::Display for OpFuncName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            FuncName::Op(op) => f.write_str(op.name()),
            FuncName::Quantized(op, q) => {
                f.write_str(op.name())?;
                f.write_str(match q {
                    QuantizedOperands::Fp8 => "fp8",
                    QuantizedOperands::Int8 => "int8",
                })
            }
            FuncName::Epilogue(op) => f.write_str(op.name()),
        }
    }
}

impl Serialize for OpFuncName {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(self)
    }
}

#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputeAttrs {
    /// The op's mode format, written as its `dataFormat_`.
    #[serde(rename = "dataFormat_", serialize_with = "dataformat")]
    pub df: Df,
    pub fidelity_: &'static str, // "regular"
}

/// `df` as its `dataFormat_`.
fn dataformat<S: serde::Serializer>(df: &Df, ser: S) -> Result<S::Ok, S::Error> {
    ser.serialize_str(df.dataformat())
}

/// `primaryDsInfo_` entry (per role INPUT/KERNEL/OUTPUT): the tile layout.
/// Matches torch-spyre: `layoutDimOrder_`, `stickDimOrder_`, `stickSize_` only
/// (no `stickRepl_` — torch-spyre does not emit it).
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayoutInfo {
    pub layoutDimOrder_: Cow<'static, [Dim]>,
    /// `stickDimOrder_` and `stickSize_`.
    #[serde(flatten)]
    pub stick: Stick,
}

/// `primaryDsInfo_`: each role's layout, one per role, in role order (the order dxp's role-keyed
/// map takes).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct RoleLayouts(Cow<'static, [(Role, LayoutInfo)]>);

impl RoleLayouts {
    /// The layouts `entries`, each role once, in role order.
    pub const fn baked(entries: &'static [(Role, LayoutInfo)]) -> RoleLayouts {
        RoleLayouts(Cow::Borrowed(entries))
    }

    /// `role`'s layout, if it has one.
    pub fn get(&self, role: &Role) -> Option<&LayoutInfo> {
        self.0.iter().find(|(r, _)| r == role).map(|(_, l)| l)
    }

    /// Whether `role` has a layout.
    pub fn contains_key(&self, role: &Role) -> bool {
        self.get(role).is_some()
    }

    /// `role`'s layout, the first it is given; a later one for the same role is dropped.
    pub fn insert_first(&mut self, role: Role, layout: LayoutInfo) {
        if self.contains_key(&role) {
            return;
        }
        let entries = self.0.to_mut();
        let at = entries.partition_point(|(r, _)| *r < role);
        entries.insert(at, (role, layout));
    }

    /// Each role and its layout, in role order, as the entries they are.
    pub fn entries(&self) -> std::slice::Iter<'_, (Role, LayoutInfo)> {
        self.0.iter()
    }

    /// Each role and its layout, in role order.
    pub fn iter(&self) -> impl Iterator<Item = (&Role, &LayoutInfo)> {
        self.0.iter().map(|(r, l)| (r, l))
    }

    /// The roles, in order.
    pub fn keys(&self) -> impl Iterator<Item = &Role> {
        self.0.iter().map(|(r, _)| r)
    }

    /// The layouts, in role order.
    pub fn values(&self) -> impl Iterator<Item = &LayoutInfo> {
        self.0.iter().map(|(_, l)| l)
    }

    /// How many roles have a layout.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether no role has one.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Index<&Role> for RoleLayouts {
    type Output = LayoutInfo;
    fn index(&self, role: &Role) -> &LayoutInfo {
        self.get(role)
            .unwrap_or_else(|| panic!("no layout for role {}", role.ds_type()))
    }
}

impl Serialize for RoleLayouts {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_map(self.iter())
    }
}

/// A role's stick (`stickDimOrder_` + `stickSize_`): one dim's run of one format's elements, or one of
/// the two 2-D sticks the emitter writes. Each dim appears in a stick once. It carries the FORMAT, never a
/// size: every size is [`Stick::dims`]'s, a `const fn` of the format and the chip's flit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stick(StickForm);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StickForm {
    /// One stick of `Df` along the dim.
    Along(Dim, Df),
    /// The transpose output's inter-slice block.
    TransposeBlock,
    /// The fp8 matmul kernel's packed stick.
    Fp8Kernel,
}

/// A stick's dims and their elements, in `stickDimOrder_` order: one or two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickDims {
    dims: [(Dim, u32); 2],
    len: usize,
}

impl StickDims {
    const fn one(dim: Dim, elems: u32) -> StickDims {
        StickDims {
            dims: [(dim, elems), (dim, elems)],
            len: 1,
        }
    }

    const fn two(dims: [(Dim, u32); 2]) -> StickDims {
        StickDims { dims, len: 2 }
    }

    /// The elements of one stick, over every dim of it.
    pub const fn elems(&self) -> u32 {
        let mut n = 1;
        let mut i = 0;
        while i < self.len {
            n *= self.dims[i].1;
            i += 1;
        }
        n
    }
}

impl std::ops::Deref for StickDims {
    type Target = [(Dim, u32)];
    fn deref(&self) -> &[(Dim, u32)] {
        &self.dims[..self.len]
    }
}

impl Stick {
    /// One stick of `df` along `dim`.
    pub const fn along(dim: Dim, df: Df) -> Stick {
        Stick(StickForm::Along(dim, df))
    }

    /// The transpose output's 8×8 inter-slice block, `["out", "mb"]` / `[8, 8]`.
    pub const TRANSPOSE_BLOCK: Stick = Stick(StickForm::TransposeBlock);

    /// The fp8 matmul kernel's packed stick, `["in", "out"]` / `[2, 64]`: an fp16 stick's columns,
    /// each holding as many fp8 rows as one fp16 word packs.
    pub const FP8_KERNEL: Stick = Stick(StickForm::Fp8Kernel);

    /// Each dim of the stick and its elements, in `stickDimOrder_` order.
    pub const fn dims(&self) -> StickDims {
        match self.0 {
            StickForm::Along(dim, df) => StickDims::one(dim, df.elems_per_stick()),
            StickForm::TransposeBlock => StickDims::two([(Dim::Out, 8), (Dim::Mb, 8)]),
            StickForm::Fp8Kernel => StickDims::two([
                (Dim::In, Df::Fp16.word_length() / Df::Fp8.word_length()),
                (Dim::Out, Df::Fp16.elems_per_stick()),
            ]),
        }
    }
}

/// ⭐ EVERY STICK IS ONE FLIT: the transpose block is one fp16 stick, the packed fp8 kernel one fp8
/// stick, and a run along one dim its format's.
const _: () = {
    assert!(Stick::TRANSPOSE_BLOCK.dims().elems() == Df::Fp16.elems_per_stick());
    assert!(Stick::FP8_KERNEL.dims().elems() == Df::Fp8.elems_per_stick());
    let mut i = 0;
    while i < Df::ALL.len() {
        let df = Df::ALL[i];
        assert!(Stick::along(Dim::Out, df).dims().elems() == df.elems_per_stick());
        i += 1;
    }
};

impl Serialize for Stick {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        struct Column<'a, T: Serialize>(&'a [(Dim, u32)], fn(&(Dim, u32)) -> T);
        impl<T: Serialize> Serialize for Column<'_, T> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.collect_seq(self.0.iter().map(self.1))
            }
        }
        let mut m = ser.serialize_map(Some(2))?;
        let dims = self.dims();
        m.serialize_entry("stickDimOrder_", &Column(&dims, |&(d, _)| d))?;
        m.serialize_entry("stickSize_", &Column(&dims, |&(_, n)| n))?;
        m.end()
    }
}

/// `scheduleTree_` allocate node: a per-tensor HBM (or LX) buffer. FRONTEND-
/// MINIMAL, matching torch-spyre's `generate_sdsc` allocate node: `nodeType_`,
/// `name_`, `prev_`, `ldsIdx_`, `component_`, `layoutDimOrder_`, `maxDimSizes_`,
/// the indirect-access fields, `startAddressCoreCorelet_`, `coordinates_`, and
/// `backGapCore_` ONLY when a back-gap is present. The mechanical defaults the
/// bmm SCHEDULER fixture carried (numBuffers_/constIdx_/nonUnifiedAllocInHBM_/…)
/// are dropped — they are scheduler outputs. `isStartAddrSymbolic_` is emitted
/// ONLY for symbolic HBM addresses; `relatedIndirectAccessAlloc_`/
/// `indexTensorType_` ONLY for indirect access (`skip_serializing_if` on the
/// `Option`s keeps byte-faithfulness for both presence and absence).
///
/// ⭐ EVERY FIELD dxp's SCHEDULER REQUIRES IS ONE ONLY ITS OWN AUTHORITY CAN MINT: the start
/// address fold comes from the [`AddrMint`] of the [`ScheduleTree`] the node is built into (so its
/// core/corelet factors are that tree's fold set's), and the coordinates come from
/// [`build_coordinates`] over a real operand (so `coordInfo` holds one entry per dim of it).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AllocNode {
    pub nodeType_: &'static str, // "allocate"
    pub ldsIdx_: u32,
    pub component_: Component,
    /// Present (as `0`) on a gather's value tensor, as IBM's paged fixture writes it.
    pub isStartAddrSymbolic_: Option<ConcreteStart>,
    pub layoutDimOrder_: Cow<'static, [Dim]>,
    // Opaque: the ONLY way to build one is `StickLayout::device_walk` (from the same layout as the start),
    // so a walk that disagrees with the start — or has the wrong rank — is unconstructable. Serializes to
    // the `[-1; rank]` / pinned-extents array dxp reads.
    pub maxDimSizes_: DeviceWalk,
    /// `indirectAllocType_`, `relatedIndirectAccessAlloc_` and `indexTensorType_`.
    pub indirection: Indirection,
    pub startAddressCoreCorelet_: AddrFold,
    /// ⭐ The walk's back gap — present exactly when the view states a pitch ([`BackGap`]).
    pub backGapCore_: Option<BackGap>,
    pub coordinates_: Coordinates, // {coordInfo:{…}, coreIdToWkSlice_:{}}
    /// ⭐ The blocks an HBM operand states it is ([`Blocks`]), which the tape proves its start law
    /// against. Not on the wire: dxp reads the start, and the start is what this proves.
    pub blocks: Option<Blocks>,
}

/// ⭐ AN OPERAND LAID AS BLOCKS — one after another along `dim`, each `stride` elements: a bank's
/// experts, a page gather's pages, a batched transpose's batches. Stated where the view is built
/// ([`crate::superdsc_opspec::TensorArg::with_blocks`]) from the block's own extents, so `stride`
/// carries the model's dims; the tape spells it as a type over the model's facts and proves the
/// node's start law steps `dim` by exactly it ([`AllocNode::block_step`]). A start law that reads a
/// block's dim as another axis is a failed `cargo build`, never a read of a neighbour's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Blocks {
    dim: Dim,
    stride: crate::extent::Extent,
}

impl Blocks {
    /// Blocks along `dim` of `stride` elements: minted by
    /// [`crate::superdsc_opspec::TensorArg::with_blocks`] over a view that has `dim`, and
    /// re-stated by the tape as the constant a bake minted.
    pub const fn baked(dim: Dim, stride: crate::extent::Extent) -> Blocks {
        Blocks { dim, stride }
    }
}

/// The core key HBM's back gap is stated under: dxp reads an HBM view's gap at core `-1`
/// (`dsc/dsc2.cpp:3943-3945`, `DT_CHECK(dimGap.count(-1))`), and the vendor inductor writes the
/// same (`{"-1": str(gap)}`). Named once; the serializer and the fixtures read it.
pub const HBM_GAP_CORE: &str = "-1";

/// ⭐ `backGapCore_` — an HBM view's per-axis BACK GAP: the elements past an axis's WHOLE swept
/// extent the walk skips before the next outer step
/// ([`crate::superdsc_opspec::DeviceAxis::Pitch`]).
///
/// READ, NEVER RE-DERIVED: the only constructors ([`BackGap::of_hbm_view`] and the per-trip
/// [`BackGap::of_axes`]) take each pitch's gap as [`crate::superdsc_opspec::Pitch::past`] built
/// it, once, where the pitch was stated — so the gap is never re-computed at emit, a gap that
/// disagrees with the view's pitch is unconstructable, and the reader has no arithmetic left to
/// fail on. It cannot meet an LX view either: no LX view carries a pitch (the residency half of
/// the law, refused at both of its writers, `TensorArg::with_pitch` and
/// `AnyTensorArg::set_allocation`).
///
/// THE WIRE (`dsc/dsc2.cpp:1782-1791`, `coreGap[std::stoi(core)] = std::stoi(gap.string_value())`):
/// `{"<axis>": {"-1": "<gap>"}}` — HBM keyed at core [`HBM_GAP_CORE`], the gap a JSON STRING (a
/// number reads `""` and `stoi` throws, naming no field). The axis is the pitch's own
/// [`DimName`]; its wire spelling is read here, at serialization, and nowhere else.
///
/// Held as one slot per [`Dim`], indexed by it (dims order as their wire names do, the order the
/// wire map takes), so a baked descriptor states it as a constant ([`BackGap::baked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackGap([Option<NonZeroU32>; Dim::COUNT]);

impl BackGap {
    /// The back gap of a view: each [`crate::superdsc_opspec::Pitch::gap`] under the axis it was
    /// stated on. `None` when no axis states a pitch — the descriptor then carries no
    /// `backGapCore_` at all. Infallible: there is no refusal left to reach.
    pub fn of_hbm_view(v: &ArgView<'_>) -> Option<BackGap> {
        BackGap::of_axes(v.device_extent)
    }

    /// The back gap of a view's axes — what [`Self::of_hbm_view`] reads, and what a time-tiled
    /// trip restates over its per-trip axes ([`crate::superdsc_opspec::Pitch::per_trip`]). Each
    /// pitch carries its own axis ([`crate::superdsc_opspec::Pitch::dim`]), so the gap is keyed
    /// by the pitch itself, never by a layout position read beside it.
    pub fn of_axes(axes: &[DeviceAxis]) -> Option<BackGap> {
        let mut gaps = [None; Dim::COUNT];
        for axis in axes {
            match axis {
                DeviceAxis::Pitch(p) => gaps[p.dim().dim() as usize] = Some(p.gap()),
                DeviceAxis::Swept | DeviceAxis::Window(_) => {}
            }
        }
        gaps.iter().any(Option::is_some).then_some(BackGap(gaps))
    }

    /// A baked descriptor's back gap: each dim's gap, in elements of that dim. A zero gap is no
    /// pitch ([`crate::superdsc_opspec::Pitch::past`]), so it cannot be baked.
    pub const fn baked(gaps: [Option<u32>; Dim::COUNT]) -> BackGap {
        let mut out = [None; Dim::COUNT];
        let mut i = 0;
        while i < Dim::COUNT {
            if let Some(g) = gaps[i] {
                out[i] = Some(NonZeroU32::new(g).expect("a back gap is never zero"));
            }
            i += 1;
        }
        BackGap(out)
    }

    /// The gap on axis `A`, in elements of that axis.
    pub fn gap<A: WalkAxis>(&self) -> Option<NonZeroU32> {
        self.at(DimName::of::<A>().dim())
    }

    /// The gap on `dim`, in elements of it.
    pub fn at(&self, dim: Dim) -> Option<NonZeroU32> {
        self.0[dim as usize]
    }

    /// Each dim that states a gap, with its gap, in the wire map's order.
    pub fn iter(&self) -> impl Iterator<Item = (Dim, NonZeroU32)> + '_ {
        Dim::ALL
            .into_iter()
            .zip(self.0)
            .filter_map(|(d, g)| g.map(|g| (d, g)))
    }
}

impl Serialize for BackGap {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(self.iter().count()))?;
        for (axis, gap) in self.iter() {
            m.serialize_entry(
                axis.name(),
                &BTreeMap::from([(HBM_GAP_CORE, gap.get().to_string())]),
            )?;
        }
        m.end()
    }
}

/// `isStartAddrSymbolic_: 0`: the start addresses are concrete byte addresses, which every start
/// address here is ([`AddrFold`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConcreteStart;

impl Serialize for ConcreteStart {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_u8(0)
    }
}

/// An allocate node's name, `allocate-Tensor<operand>_<component>`: the operand it allocates and
/// the memory it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocName {
    pub operand: u32,
    pub component: Component,
}

impl Serialize for AllocName {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(self)
    }
}

impl std::fmt::Display for AllocName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "allocate-Tensor{}_{}", self.operand, self.component)
    }
}

/// How an allocation is addressed: directly, or as one side of a gather's pair, each side naming
/// the other's node (`relatedIndirectAccessAlloc_`). Only the index side has a tensor type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Indirection {
    /// `no_indirection`.
    None,
    /// `value_tensor`: read through the index tensor `index`.
    Value { index: AllocName },
    /// `index_tensor`: the indices the value tensor `value` is read through.
    Index { value: AllocName, holds: IndexHolds },
}

/// What an index tensor holds (`indexTensorType_`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexHolds {
    /// `index`: entry numbers, which dxp's gather-index conversion turns into addresses.
    Indices,
    /// `address`: addresses, once converted (`allocateAndModifyGather`).
    Addresses,
}

impl Indirection {
    /// Its keys, written into the allocate node's map.
    fn write_entries<M: serde::ser::SerializeMap>(&self, m: &mut M) -> Result<(), M::Error> {
        match self {
            Indirection::None => m.serialize_entry("indirectAllocType_", "no_indirection"),
            Indirection::Value { index } => {
                m.serialize_entry("indirectAllocType_", "value_tensor")?;
                m.serialize_entry("relatedIndirectAccessAlloc_", &index.to_string())
            }
            Indirection::Index { value, holds } => {
                m.serialize_entry("indirectAllocType_", "index_tensor")?;
                m.serialize_entry("relatedIndirectAccessAlloc_", &value.to_string())?;
                m.serialize_entry(
                    "indexTensorType_",
                    match holds {
                        IndexHolds::Indices => "index",
                        IndexHolds::Addresses => "address",
                    },
                )
            }
        }
    }
}

/// ⭐ A DESCRIPTOR's `scheduleTree_` — ONE allocate node per operand of the op it was built from,
/// every node's start-address fold minted from this tree's own fold set.
///
/// Built only by [`ScheduleTree::of_operands`], over an [`OpSpec`], which always has an output
/// ([`OpSpec::new`] takes it): so a tree is never empty, which dxp_standalone otherwise refuses at
/// `allocNode` (`dsc2.cpp:3999`, OBSERVED on card 2026-06-25). And the op's own
/// `coreFoldProp_`/`coreletFoldProp_` are read off the SAME set ([`Self::core_fold`],
/// [`Self::corelet_fold`]), so a node's factors and the op's cannot differ — the FoldManager's
/// `Different cardinality between json and caller` (`foldInfrastructure.h:2775`).
///
/// Reads go through the node slice (`Deref`); edits through [`ScheduleTree::edit`]'s [`NodeEdit`]s,
/// which reach a node's addresses and stick coordinate but never the node itself — so a node
/// cannot be added, removed or replaced.
///
/// An empty tree cannot be written — its fields are private, and the only door takes an op:
/// ```compile_fail,E0451
/// use ktir_superdsc::wire::ScheduleTree;
/// let empty = ScheduleTree { folds: todo!(), nodes: Vec::new() }; // E0451: private fields
/// ```
/// Nor can a node be pushed after the tree is built (the slice it derefs to has no `push`):
/// ```compile_fail,E0599
/// fn grow(t: &mut ktir_superdsc::wire::ScheduleTree, n: ktir_superdsc::wire::AllocNode) {
///     t.push(n); // E0599: no method `push` on `[AllocNode]`
/// }
/// ```
/// Nor can a node be replaced by one from another tree (the tree derefs to `&[AllocNode]` only):
/// ```compile_fail,E0594
/// fn swap(t: &mut ktir_superdsc::wire::ScheduleTree, n: &ktir_superdsc::wire::AllocNode) {
///     t[0] = n.clone(); // E0594: cannot assign through a `&` reference
/// }
/// ```
/// An op's fold props are a [`TreeFold`], which only a tree mints:
/// ```compile_fail,E0423
/// use ktir_superdsc::wire::{FoldProp, TreeFold};
/// let f = TreeFold(FoldProp { factor_: 7, label_: "core" }); // E0423: private constructor
/// ```
/// And a start fold's factors are private — the addresses are open, the factors are not:
/// ```compile_fail,E0616
/// fn retarget(a: &mut ktir_superdsc::wire::AddrFold) {
///     a.dim_prop_attr.clear(); // E0616: private field
/// }
/// ```
/// `coordinates_` is a [`Coordinates`], which only [`build_coordinates`] makes:
/// ```compile_fail,E0451
/// let c = ktir_superdsc::wire::Coordinates { coord_info: Default::default() }; // E0451: private
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScheduleTree {
    folds: SdscFoldSet,
    nodes: Cow<'static, [AllocNode]>,
}

impl ScheduleTree {
    /// Build the tree over `op`'s operands: `node(i, mint)` makes operand `i`'s allocate node, its
    /// start-address fold from `mint` — the only source of one, carrying this tree's `folds`.
    pub fn of_operands<E>(
        op: &OpSpec,
        folds: &SdscFoldSet,
        mut node: impl FnMut(usize, &AddrMint<'_>) -> Result<(AllocNode, u64), E>,
    ) -> Result<(ScheduleTree, Vec<u64>), E> {
        let mint = AddrMint { folds };
        let (nodes, bases): (Vec<AllocNode>, Vec<u64>) = (0..op.args().len())
            .map(|i| node(i, &mint))
            .collect::<Result<Vec<_>, E>>()?
            .into_iter()
            .unzip();
        Ok((
            ScheduleTree {
                folds: *folds,
                nodes: Cow::Owned(nodes),
            },
            bases,
        ))
    }

    /// The op's `coreFoldProp_`, from the fold set every node's start fold was minted from.
    pub fn core_fold(&self) -> TreeFold {
        TreeFold(FoldProp {
            factor_: self.folds.core_fold() as i64,
            label_: "core",
        })
    }

    /// The op's `coreletFoldProp_`, from the same set.
    pub fn corelet_fold(&self) -> TreeFold {
        TreeFold(FoldProp {
            factor_: self.folds.corelet_fold() as i64,
            label_: "corelet",
        })
    }

    /// Node `at`'s [`AllocNode::block_step`]: what the tape's `const` proof of a baked descriptor's
    /// stated blocks reads.
    pub const fn block_step(&self, at: usize) -> Option<u64> {
        let nodes: &[AllocNode] = match &self.nodes {
            Cow::Borrowed(nodes) => nodes,
            Cow::Owned(nodes) => nodes.as_slice(),
        };
        nodes[at].block_step()
    }
}

impl std::ops::Deref for ScheduleTree {
    type Target = [AllocNode];
    fn deref(&self) -> &[AllocNode] {
        &self.nodes
    }
}

impl<'a> IntoIterator for &'a ScheduleTree {
    type Item = &'a AllocNode;
    type IntoIter = std::slice::Iter<'a, AllocNode>;
    fn into_iter(self) -> Self::IntoIter {
        self.nodes.iter()
    }
}

/// One node of a [`ScheduleTree`], open for the edits a built descriptor takes — its start
/// ADDRESSES (a relaunch shift, a trip advance). It hands out no `&mut AllocNode`, so a node
/// cannot be replaced, and none of its fold factors can be reached; a time tile's edits of its
/// shape — its stick coordinate's per-time extent and its back gap at a trip's sweep — are
/// [`ShapeEdit`]'s.
pub struct NodeEdit<'a> {
    node: &'a AllocNode,
    base: &'a mut u64,
}

impl NodeEdit<'_> {
    /// The node's operand index (`ldsIdx_`).
    pub fn operand(&self) -> usize {
        self.node.ldsIdx_ as usize
    }

    /// The node's memory component.
    pub fn component(&self) -> Component {
        self.node.component_
    }

    /// The allocation's base, open for a shift every core's start takes with it.
    pub fn start_base(&mut self) -> &mut u64 {
        self.base
    }
}

/// One node of a [`ScheduleTree`], open for the edits a time tile makes of its SHAPE: its stick
/// coordinate's per-time extent and its back gap at a trip's sweep.
pub struct ShapeEdit<'a>(&'a mut AllocNode);

impl ShapeEdit<'_> {
    /// The node's operand index (`ldsIdx_`).
    pub fn operand(&self) -> usize {
        self.0.ldsIdx_ as usize
    }

    /// Rewrite the stick coordinate at its per-time extent ([`Coordinates::divide_stick`]).
    pub fn divide_stick(&mut self, out_per_time: i64, eps: i64) {
        self.0.coordinates_.divide_stick(out_per_time, eps);
    }

    /// Restate the node's back gap at a time-tiled trip's — [`BackGap::of_axes`] over the trip's
    /// axes, whose pitch on the tiled axis was re-built by
    /// [`crate::superdsc_opspec::Pitch::per_trip`].
    pub fn restate_back_gap(&mut self, gap: Option<BackGap>) {
        self.0.backGapCore_ = gap;
    }
}

impl ScheduleTree {
    /// Every node's shape, open for a time tile's edit ([`ShapeEdit`]).
    pub fn edit_shapes(&mut self) -> impl Iterator<Item = ShapeEdit<'_>> {
        self.nodes.to_mut().iter_mut().map(ShapeEdit)
    }
}

/// A node of a [`ScheduleTree`] placed at its allocation's base: the node, and each core's start.
#[derive(Clone, Copy, Debug)]
pub struct PlacedNode<'a> {
    pub node: &'a AllocNode,
    pub starts: crate::work_split::addr::CoreStarts,
}

impl<'a> PlacedNode<'a> {
    /// The allocation's base: core 0's start, the lowest of every core's.
    pub const fn base(&self) -> u64 {
        self.starts.base()
    }

    /// Core `core`'s start byte address under the op's split `work`.
    pub const fn at(&self, work: crate::work_split::WorkSplit, core: u32) -> u64 {
        self.starts.at(work, core)
    }

    /// The start byte address on each core of the node's core fold under the op's split `work`,
    /// core `c`'s at `c`.
    pub fn per_core(
        &self,
        work: crate::work_split::WorkSplit,
    ) -> impl ExactSizeIterator<Item = u64> + use<'a> {
        let starts = self.starts;
        (0..self.node.startAddressCoreCorelet_.cores()).map(move |c| starts.at(work, c))
    }

    /// The node as its op writes it, unrewritten: each core's start its law's over the op's
    /// split `work`.
    pub fn written(&self, work: crate::work_split::WorkSplit) -> impl Serialize + use<'a> {
        WrittenNode {
            node: self.node,
            starts: self.starts,
            work,
            rewrite: NodeRewrite::Kept,
            corelets: None,
            extra: (),
        }
    }
}

impl std::ops::Deref for PlacedNode<'_> {
    type Target = AllocNode;
    fn deref(&self) -> &AllocNode {
        self.node
    }
}

/// A core or corelet fold prop of an op — minted only by its [`ScheduleTree`], so it is the factor
/// every allocate node of that tree carries. Reads as the [`FoldProp`] it serializes as.
#[derive(Serialize, Clone, Debug, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct TreeFold(FoldProp);

impl std::ops::Deref for TreeFold {
    type Target = FoldProp;
    fn deref(&self) -> &FoldProp {
        &self.0
    }
}

/// The ONE source of a [`AddrFold`]: handed to a node's builder by [`ScheduleTree::of_operands`],
/// carrying the tree's fold set.
pub struct AddrMint<'a> {
    folds: &'a SdscFoldSet,
}

/// A node's `coordinates_` — built only by [`build_coordinates`], over an operand, so `coordInfo`
/// holds one entry per dim of it. An operand has at least one dim (ranks 1–4), so the scheduler's
/// `There must be at least one valid candidate` (`L3DlOpsScheduler.cpp:1195`, OBSERVED on card
/// 2026-06-25) is unreachable. Serializes as `{coordInfo, coreIdToWkSlice_: {}}`.
///
/// It also carries its operand's STICK dim and the core split that dim's entry was written with,
/// recorded by [`build_coordinates`] from the same per-dim rule: an operand's stick is one of its
/// layout dims ([`crate::superdsc_opspec::TensorArg::new`] finds its index), so the stick always
/// has an entry, and a time-tiled rewrite reads the split it was built with, never a re-parse of
/// the JSON.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Coordinates {
    /// `coordInfo`: per dim, its coordinate where the operand has the dim.
    dims: [Option<DimCoord>; Dim::COUNT],
    stick: StickFold,
}

/// The stick dim of a [`Coordinates`] and the core split its `coordInfo` entry was built with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StickFold {
    dim: Dim,
    nsplits: i64,
}

impl Coordinates {
    /// `coordInfo`: each dim of the operand with its coordinate, in dim order.
    pub fn dims(&self) -> impl Iterator<Item = (Dim, &DimCoord)> {
        Dim::ALL
            .into_iter()
            .filter_map(|d| self.dims[d as usize].as_ref().map(|c| (d, c)))
    }

    /// Rewrite the STICK dim's `coordInfo` entry of a time-tiled node at its PER-TIME extent: the
    /// [`DimCoord::natural`] `size` (the core step and the stick-group count) must reflect
    /// `out_per_time`, not the full per-core extent. Mirrors compute_ops.py reading
    /// `iteration_space[dim] // work_slices[dim]` AFTER coarse_tile divided the iteration space. The
    /// split is the one this entry was built with; the natural-stride form is the time-tiled
    /// rewrite's (never a RowBlocked reduce: a tiled operand ranges its stick dim).
    pub fn divide_stick(&mut self, out_per_time: i64, eps: i64) {
        let StickFold { dim, nsplits } = self.stick;
        self.dims[dim as usize] = Some(DimCoord::natural(
            out_per_time,
            nsplits,
            eps,
            /*is_stick_dim=*/ true,
            /*is_stick_reduction=*/ false,
            /*group_stride=*/ eps,
        ));
    }
}

/// `coordinates_`: `{coordInfo, coreIdToWkSlice_: {}}` — the core→slice map always empty, dxp
/// deriving it itself. `coordInfo`'s keys are in dim order, which is their names' order.
impl Serialize for Coordinates {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeStruct};
        struct Info<'a>(&'a Coordinates);
        impl Serialize for Info<'_> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.collect_map(self.0.dims().map(|(d, c)| (d, WrittenCoord(c))))
            }
        }
        struct Empty;
        impl Serialize for Empty {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.serialize_map(Some(0))?.end()
            }
        }
        let mut m = ser.serialize_struct("Coordinates", 2)?;
        m.serialize_field("coordInfo", &Info(self))?;
        m.serialize_field("coreIdToWkSlice_", &Empty)?;
        m.end()
    }
}

/// One dim's `coordInfo` entry, its keys in name order: `{elemArr, folds: {dim_prop_attr,
/// dim_prop_func}, padding: "nopad", spatial, temporal}`, each fold an `{"Affine": {alpha_, beta_:
/// 0}}` function and a `{factor_, label_}` attribute.
struct WrittenCoord<'a>(&'a DimCoord);

impl Serialize for WrittenCoord<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        struct Attrs<'a>(&'a DimCoord);
        impl Serialize for Attrs<'_> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.collect_seq(self.0.folds().map(|f| FoldProp {
                    factor_: f.card,
                    label_: f.label.name(),
                }))
            }
        }
        struct Funcs<'a>(&'a DimCoord);
        impl Serialize for Funcs<'_> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                ser.collect_seq(self.0.folds().map(|f| FoldFunc::Affine {
                    alpha_: f.alpha,
                    beta_: 0,
                }))
            }
        }
        struct Folds<'a>(&'a DimCoord);
        impl Serialize for Folds<'_> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                let mut m = ser.serialize_map(Some(2))?;
                m.serialize_entry("dim_prop_attr", &Attrs(self.0))?;
                m.serialize_entry("dim_prop_func", &Funcs(self.0))?;
                m.end()
            }
        }
        let c = self.0;
        let mut m = ser.serialize_map(Some(5))?;
        m.serialize_entry("elemArr", &c.elem_arr())?;
        m.serialize_entry("folds", &Folds(c))?;
        m.serialize_entry("padding", "nopad")?;
        m.serialize_entry("spatial", &DimCoord::SPATIAL)?;
        m.serialize_entry("temporal", &DimCoord::TEMPORAL)?;
        m.end()
    }
}

/// The `startAddressCoreCorelet_` fold: `dim_prop_func` = `[Map, Const, Const]`
/// over `[core, corelet, time]`, with the per-core HBM byte address in `data_`
/// keyed `"[c, 0, 0]"` (SPACES, per torch-spyre `_start_addr_data`). The
/// `[core, corelet]` factors are COPIED from the tree's [`SdscFoldSet`] by its [`AddrMint`]
/// (witness (c)); they are private and have no setter, so a factor that diverges from the op's
/// `coreFoldProp_`/`coreletFoldProp_` is unrepresentable. It holds the allocation's ONE base and
/// its per-core law ([`crate::work_split::addr::CoreStarts`]); each core's address is that law's `const fn` of the op's
/// split, never a stored list. The base stays open ([`NodeEdit`]): a relaunch shift and a trip
/// advance move it, never a factor or a core's offset.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AddrFold {
    /// The tree's fold set: `dim_prop_attr`'s `[core, corelet, time]` factors.
    folds: SdscFoldSet,
    /// `data_`'s law: each core's start past the allocation's base (which is its tree's,
    /// [`ScheduleTree::placed_at`]).
    law: crate::work_split::addr::CoreAddrLaw,
}

impl AddrFold {
    /// The allocation's starts at `base`.
    pub const fn starts(&self, base: u64) -> crate::work_split::addr::CoreStarts {
        crate::work_split::addr::CoreStarts::new(base, self.law)
    }

    /// The cores of its core fold.
    pub fn cores(&self) -> u32 {
        self.folds.core_fold()
    }

    /// `dim_prop_func`: `[Map, Const, Const]` over `[core, corelet, time]` (torch-spyre's).
    pub const DIM_PROP_FUNC: [FoldFunc; 3] =
        [FoldFunc::Map {}, FoldFunc::Const {}, FoldFunc::Const {}];

    /// `dim_prop_attr`: the fold set's `[core, corelet, time]` factors.
    pub fn dim_prop_attr(&self) -> [FoldProp; 3] {
        let f = self.folds;
        [
            FoldProp {
                factor_: f.core_fold() as i64,
                label_: "core",
            },
            FoldProp {
                factor_: f.corelet_fold() as i64,
                label_: "corelet",
            },
            FoldProp {
                factor_: f.time_fold() as i64,
                label_: "time",
            },
        ]
    }
}

impl AddrMint<'_> {
    /// Build the address fold, copying the core/corelet/time factors STRAIGHT from
    /// the tree's folds (witness (c)); each core's start is `starts`' law over the op's split, and
    /// `starts`' base the node's place in its tree (the second of the pair).
    /// CONCRETE-address path (`isStartAddrSymbolic_` absent) — the time=1 case.
    pub fn concrete(&self, starts: crate::work_split::addr::CoreStarts) -> (AddrFold, u64) {
        (
            AddrFold {
                folds: *self.folds,
                law: starts.law(),
            },
            starts.base(),
        )
    }
}

/// `sdscFolds_` — the time-fold descriptor: one dim, the affine identity over the op's `time` steps,
/// its one leaf (`data_`, `{"[0]": "0"}`) 0. A `const` fact of the time fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SdscFolds {
    time: u32,
}

impl SdscFolds {
    /// The folds over `time` steps.
    pub const fn over(time: u32) -> SdscFolds {
        SdscFolds { time }
    }

    /// `dim_prop_func`: the affine identity.
    pub const fn dim_prop_func(&self) -> [FoldFunc; 1] {
        [FoldFunc::Affine {
            alpha_: 1,
            beta_: 0,
        }]
    }

    /// `dim_prop_attr`: the time fold.
    pub const fn dim_prop_attr(&self) -> [FoldProp; 1] {
        [FoldProp {
            factor_: self.time as i64,
            label_: "time",
        }]
    }

    /// `data_`'s leaf at the map-dim coordinates `key`: 0 at `[0]`, the one leaf it holds, and 0
    /// where it holds none.
    pub const fn leaf(&self, _key: &[u32]) -> i64 {
        0
    }
}

impl Serialize for SdscFolds {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        struct Data;
        impl Serialize for Data {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeMap;
                let mut m = ser.serialize_map(Some(1))?;
                m.serialize_entry("[0]", "0")?;
                m.end()
            }
        }
        let mut m = ser.serialize_struct("SdscFolds", 3)?;
        m.serialize_field("dim_prop_func", &self.dim_prop_func())?;
        m.serialize_field("dim_prop_attr", &self.dim_prop_attr())?;
        m.serialize_field("data_", &Data)?;
        m.end()
    }
}

/// One `dscs_` entry — the per-DesignSpaceConfig tile schedule. FRONTEND-MINIMAL,
/// matching torch-spyre's `generate_sdsc` inner dict: `numCoresUsed_`,
/// `numCoreletsUsed_:1`, `coreIdsUsed_`, `N_`, `coordinateMasking_`,
/// `maskingConstId_`, `dataStageParam_`, `primaryDsInfo_`, `scheduleTree_`,
/// `labeledDs_`, `constantInfo_`, `computeOp_`. The bmm SCHEDULER fixture's
/// extras (unpadN_/T_/Tel_/P_/Pel_/B_/ChipD_/CoreD_/CoreletD_/pdsRelation_/pcfg_/
/// dscN_/numCoreletsUsed_DSC2_/ChipletD_/auxLoopOrder_/dimToSymbolMapping_/
/// gtrIdsUsed_/l0TetheredMode_/scheduleTreeHeadDenId_/loopOrder_/loopProperties_)
/// are all scheduler outputs — DROPPED. `coreIdToDscSchedule` stays (op-level).
///
/// Its `numCoresUsed_` and `coreIdsUsed_` are its op's split's ([`SdscOp::work`]), written from it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Dsc {
    pub numCoreletsUsed_: u32, // 1 (ACTIVE_CORELETS) — frontend constant
    /// The op's iteration: `N_` and `dataStageParam_["0"]` (its `ss_` and `el_`, a core's last
    /// space being its every space) are written from it and the op's split ([`OpSpace::n`],
    /// [`OpSpace::per_core`]), never held.
    pub space: OpSpace,
    /// `coordinateMasking_` and `maskingConstId_`: the op's one masked dim, if it masks one.
    pub masking: Option<CoordinateMasking>,
    pub primaryDsInfo_: RoleLayouts,
    /// Never empty, every node's start fold from the op's own fold set ([`ScheduleTree`]).
    pub scheduleTree_: ScheduleTree,
    pub labeledDs_: Cow<'static, [LabeledDs]>,
    pub constantInfo_: ConstantInfo,
    pub computeOp_: Cow<'static, [ComputeOp]>,
}

/// A padded reduce's coordinate masking ([`crate::superdsc_opspec::SamvCoordinateMask`]): along
/// `dim`, the `valid` lanes are read and the `pad` lanes past them take the constant at id
/// `constant` of the op's `constantInfo_` (its `samv-maskvalue`). scratchy masks at most one dim of
/// an op, in one run: `{"<dim>": [[valid, pad]]}` and `maskingConstId_: constant` on the wire, `{}`
/// and `-1` for an op that masks none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoordinateMasking {
    pub dim: Dim,
    pub valid: u32,
    pub pad: u32,
    pub constant: u32,
}

/// `coordinateMasking_`.
struct WrittenMasking(Option<CoordinateMasking>);

impl Serialize for WrittenMasking {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = ser.serialize_map(None)?;
        if let Some(c) = self.0 {
            m.serialize_entry(&c.dim, &[[c.valid, c.pad]])?;
        }
        m.end()
    }
}

impl Dsc {
    /// Each labeled dataspace with its `ldsIdx_`, its place in `labeledDs_`.
    pub fn labeled(&self) -> impl Iterator<Item = (u32, &LabeledDs)> {
        (0u32..).zip(self.labeledDs_.iter())
    }

    /// ⭐ EVERY EXTENT THE DESCRIPTOR DECLARES, AND WHERE ITS NUMBER IS READ: each iteration dim's
    /// size, then each node's stated block stride. The tape spells each as a type over the model's
    /// facts and proves the number it is read at is that type's.
    pub fn declared(&self) -> impl Iterator<Item = (Declared, crate::extent::Extent)> + '_ {
        let dims = self
            .space
            .dims()
            .iter()
            .enumerate()
            .map(|(i, d)| (Declared::Dim(i), d.size));
        let blocks = self
            .scheduleTree_
            .iter()
            .enumerate()
            .filter_map(|(at, n)| n.blocks.map(|b| (Declared::Blocks(at), b.stride)));
        dims.chain(blocks)
    }
}

/// Where a descriptor's declared extent is read ([`Dsc::declared`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declared {
    /// Iteration dim `i`'s size: `space.dims()[i].size`.
    Dim(usize),
    /// The block stride of schedule-tree node `at`, which its start law steps by
    /// ([`ScheduleTree::block_step`]).
    Blocks(usize),
}

/// One named external constant of an op: one word, in `df`, the same at every coordinate of the
/// op's fold space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NamedConstant {
    /// The name the op's DDL reads it by.
    pub name: &'static str,
    /// Its `dataFormat_`.
    pub df: Df,
    pub word: u32,
}

/// `constantInfo_`: an op's named external constants, in the order they take their ids.
///
/// With none, torch-spyre's `generate_constant_info` writes the string `"{}"` and a dict only when
/// populated. VERIFIED on the real frontend (compiled `torch.rsqrt` + `F.rms_norm`): rsqrt/add/mul
/// write `"constantInfo_": "{}"`, the `mean` op's scaling factor a dict. The empty object `{}` is
/// falsy in dxp's Python (`if constantInfo_:`), so the SFP constant-table / Newton-Raphson-refine
/// setup is skipped and transcendentals collapse to their seed (rsqrt→1/x, sqrt→identity): the
/// 35×-magnitude rmsnorm bug. The truthy string makes dxp run the setup.
///
/// The vendor top-k pair is the exception: both its fixtures ship the falsy empty object, which is
/// correct for it — `topk.ddl` reads no external constant and has no refinement to run
/// ([`OpFunc::is_topk_pair`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstantInfo(Constants);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Constants {
    /// None: `"{}"`.
    NoneTruthy,
    /// None, for the top-k pair: `{}`.
    NoneFalsy,
    /// At least one.
    Named(Cow<'static, [NamedConstant]>),
}

impl ConstantInfo {
    /// `op`'s constants, `constants` in id order.
    pub fn new(op: OpFunc, constants: Vec<NamedConstant>) -> Self {
        ConstantInfo(match (constants.is_empty(), op.is_topk_pair()) {
            (false, _) => Constants::Named(Cow::Owned(constants)),
            (true, false) => Constants::NoneTruthy,
            (true, true) => Constants::NoneFalsy,
        })
    }

    /// The constants, in id order.
    pub fn constants(&self) -> &[NamedConstant] {
        match &self.0 {
            Constants::Named(c) => c,
            Constants::NoneTruthy | Constants::NoneFalsy => &[],
        }
    }

    /// As an op over the fold space `folds` writes it: `{"<id>": {dataFormat_, data_, name_}}`, ids
    /// and keys in key order, each constant's `data_` a FoldManager over the op's folds.
    ///
    /// `data_` is the post-2026-09 dxp contract: `sdscJsonValidate.cpp::validate_constant_info`
    /// admits only `{name_, dataFormat_, data_}` and `validate_fold_manager` requires `data_` to be
    /// an object with `dim_prop_func` / `dim_prop_attr` arrays. `dsc2.cpp` imports it over the full
    /// fold space, `[coreFoldProp_, coreletFoldProp_, *sdscFoldProps_]` (dsc2.cpp:1012-1021),
    /// checking each prop's size against its `factor_` — so the factors are the op's own, read off
    /// its schedule tree's fold set, and a corelet split's factor is the constant's too. The value
    /// lands at coordinate `"[0, 0, 0]"` as a decimal string in a one-element array: the dtype is
    /// `FoldManager<std::vector<int64_t>>`, and json11's bare-number path truncates at int width
    /// (import_utils.h: 0xFF7FFFFF came back as -2147483648). Shape as the golden
    /// `ddc/ddl_templates/test/sdsc_mean.json` (`"data_": {"[0, 0, 0]": ["65534"]}`).
    pub fn written(&self, folds: SdscFoldSet) -> impl Serialize + '_ {
        WrittenConstants { info: self, folds }
    }
}

struct WrittenConstants<'a> {
    info: &'a ConstantInfo,
    folds: SdscFoldSet,
}

impl Serialize for WrittenConstants<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let constants = match &self.info.0 {
            Constants::NoneTruthy => return ser.serialize_str("{}"),
            Constants::NoneFalsy => &[][..],
            Constants::Named(c) => c,
        };
        let mut m = ser.serialize_map(Some(constants.len()))?;
        for id in in_decimal_order(constants.len()) {
            m.serialize_entry(
                &format_args!("{id}"),
                &WrittenConstant {
                    constant: constants[id],
                    folds: self.folds,
                },
            )?;
        }
        m.end()
    }
}

struct WrittenConstant {
    constant: NamedConstant,
    folds: SdscFoldSet,
}

impl Serialize for WrittenConstant {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        struct Word(u32);
        impl Serialize for Word {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                let mut m = ser.serialize_map(Some(1))?;
                m.serialize_entry("[0, 0, 0]", &[format_args!("{}", self.0)])?;
                m.end()
            }
        }
        struct Fold(u32, SdscFoldSet);
        impl Serialize for Fold {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                let folds = self.1;
                let prop = |factor: u32, label| FoldProp {
                    factor_: i64::from(factor),
                    label_: label,
                };
                let mut m = ser.serialize_map(Some(3))?;
                m.serialize_entry("data_", &Word(self.0))?;
                m.serialize_entry(
                    "dim_prop_attr",
                    &[
                        prop(folds.core_fold(), "core"),
                        prop(folds.corelet_fold(), "corelet"),
                        prop(folds.time_fold(), "time"),
                    ],
                )?;
                m.serialize_entry(
                    "dim_prop_func",
                    &[FoldFunc::Const {}, FoldFunc::Const {}, FoldFunc::Const {}],
                )?;
                m.end()
            }
        }
        let c = self.constant;
        let mut m = ser.serialize_map(Some(3))?;
        m.serialize_entry("dataFormat_", c.df.dataformat())?;
        m.serialize_entry("data_", &Fold(c.word, self.folds))?;
        m.serialize_entry("name_", c.name)?;
        m.end()
    }
}

/// `0..n` in the order of their decimal names (`0, 1, 10, 11, …, 19, 2, 20, 3, …`): the order a
/// map keyed by them is written in.
fn in_decimal_order(n: usize) -> impl Iterator<Item = usize> {
    // Each step is the next name in a preorder walk of the decimal prefix tree below `n`.
    let mut next = (n > 0).then_some(0);
    std::iter::from_fn(move || {
        let at = next?;
        next = if at == 0 {
            (n > 1).then_some(1)
        } else if at * 10 < n {
            Some(at * 10)
        } else {
            let mut up = at;
            while up % 10 == 9 || up + 1 >= n {
                up /= 10;
                if up == 0 {
                    break;
                }
            }
            (up != 0).then_some(up + 1)
        };
        Some(at)
    })
}

/// ⭐⭐⭐ WHETHER THE L3 SCHEDULE'S CHUNK-PARAMETER EXPLORER RUNS ON A GROUP (`enableChunkExplore`) —
/// what a program needs of it, DECIDED by the emitter where it admits the program's shape
/// (`emit_sdsc`'s gathered-KERNEL guard) and carried on the program ([`SdscOp::explore`]); a group
/// is one dxp compile, so it is the group's ([`Self::of_group`]). dxp's L3 chunk stage reads it.
///
/// dxp's `DISABLE_ABOVE_LX_CHUNK_EXPLORE=1` (`L3DlOpsScheduler::run`) was how a group set
/// `enableChunkExplore = false`, and ONE shape needs that: a KERNEL read through a gather index (the
/// token-plane gathered expert gemm, `GatherIndex::of_expert_planes`). `calculateFlopPerByte`
/// (L3DlOpsScheduler.cpp:2417) runs only inside the exploration and demands an LX `memOrg_` entry plus
/// an LX allocate node for every HBM-pinned labeledDs, which an index never has (`allocAllMem` stages
/// arithmetic operands only), so with the explorer on that group refuses
/// (`Expect LX in labeledDs memOrg_.`, :2498).
///
/// ⛔⛔⛔ AND THE EXPLORER IS HOW EVERY OTHER GROUP GETS ITS LX CHUNKING. Setting the knob on every
/// child — what this replaced — compiled every group of every model without it. MEASURED on
/// granite-3.1-2b fp16 (cores 48-95, no cargo live, back to back), the knob dropped from every group
/// vs set on every group: TTFT p64 154.9 → 113.0 ms, 3700 tokens 1092.9 → 672.0 ms, 35300 tokens
/// 18100.6 → 8846.3 ms, ITL back to the pre-knob build's; on granite-3.1-8b fp16 at a 10,086-token
/// prompt the decode step's score group went 97.4 → 43.3 ms and ITL p50 305.9 → 233.1 ms. Same
/// descriptors in both builds — only dxp's schedule moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChunkExplore {
    /// The explorer runs — dxp's default, and what every program without a gathered kernel
    /// compiles under.
    Run,
    /// The explorer is off for the compile of the group holding the program, and ONLY that group.
    Skip,
}

impl ChunkExplore {
    /// The group's setting: [`Self::Skip`] if ANY of its trips needs it, else [`Self::Run`].
    pub fn of_group<'a>(trips: impl IntoIterator<Item = &'a SdscOp>) -> ChunkExplore {
        if trips.into_iter().any(|op| op.explore == ChunkExplore::Skip) {
            ChunkExplore::Skip
        } else {
            ChunkExplore::Run
        }
    }
}

/// Top-level SuperDSC op (one `sdsc_{idx}.json`, serialized `{ "{op}_{id}": .. }`).
/// FRONTEND-MINIMAL, matching torch-spyre's `generate_sdsc` outer dict:
/// `sdscFoldProps_` (time=1), `sdscFolds_`, `coreFoldProp_`, `coreletFoldProp_`
/// (factor 1), `numCoresUsed_`, `coreIdToDsc_`, `numWkSlicesPerDim_`,
/// `coreIdToWkSlice_`, `coreIdToDscSchedule`, `dscs_`. The bmm SCHEDULER fixture's
/// extras (folded_sdsc_name_/fold_coord_/unpadN_/N_ at the op level, datadscs_/
/// opFuncsUsed_/target_/symbolDefinitions_/ldsShareInfo_/prodConsList/
/// inputSymbolsAndTags_/dimToSymbolMappingOpcodeCorrection_) are scheduler
/// outputs — DROPPED.
///
/// It holds no fact another field decides: `sdscFoldProps_` and `sdscFolds_` (one time fold),
/// `coreFoldProp_` and `coreletFoldProp_` are the schedule tree's fold set's ([`Self::folds`]), and
/// `coreIdToDscSchedule` is one DSC-0 step on each of the fold's cores ([`Self::core_schedule`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SdscOp {
    /// The op's division over cores. `numCoresUsed_`, `coreIdToDsc_` (each core to the op's one
    /// descriptor), `numWkSlicesPerDim_` and `coreIdToWkSlice_` are written from it
    /// ([`WrittenWork`]); every per-core slice is its `const fn`, never a stored table.
    pub work: crate::work_split::WorkSplit,
    pub dscs_: NamedDsc,
    /// Each allocate node's base, node `i`'s at `i`: what places the descriptor's node SHAPES —
    /// what a relaunch shift and a trip advance move, while the descriptor stays the one every
    /// trip of the op shares.
    pub bases: Cow<'static, [u64]>,
    /// The chunk explorer setting the program needs ([`ChunkExplore`]): the emitter's, where it
    /// admits a gathered KERNEL.
    pub explore: ChunkExplore,
}

/// A value held ONCE and referred to by every holder: an op tape's constant, or one shared
/// allocation — so a trip of an op, or a relaunch, holds the op's descriptor without a copy of it.
/// Equal, hashed and written as the value it refers to.
pub enum Shared<T: ?Sized + 'static> {
    /// A constant of the op tape.
    Baked(&'static T),
    /// The one allocation its holders share.
    Held(std::sync::Arc<T>),
}

impl<T: ?Sized> std::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Shared::Baked(t) => t,
            Shared::Held(t) => t,
        }
    }
}

impl<T: ?Sized> Clone for Shared<T> {
    fn clone(&self) -> Self {
        match self {
            Shared::Baked(t) => Shared::Baked(t),
            Shared::Held(t) => Shared::Held(std::sync::Arc::clone(t)),
        }
    }
}

impl<T: ?Sized + PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: ?Sized + Eq> Eq for Shared<T> {}

impl<T: ?Sized + std::hash::Hash> std::hash::Hash for Shared<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (**self).hash(h);
    }
}

impl<T: ?Sized + std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: ?Sized + Serialize> Serialize for Shared<T> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        (**self).serialize(ser)
    }
}

impl<T: Clone> Shared<T> {
    /// The value, for an edit: this holder's own from now on (a copy only when another holder
    /// still refers to it).
    pub fn make_mut(&mut self) -> &mut T {
        if let Shared::Baked(t) = self {
            *self = Shared::Held(std::sync::Arc::new((*t).clone()));
        }
        match self {
            Shared::Held(t) => std::sync::Arc::make_mut(t),
            Shared::Baked(_) => unreachable!("made held above"),
        }
    }
}

/// `dscs_`: an op's one descriptor, under its name (`[{"<name>": {…}}]`). Every trip of the op and
/// every relaunch of it refers to the one descriptor ([`Shared`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NamedDsc {
    pub name: Shared<str>,
    pub dsc: Shared<Dsc>,
}

impl NamedDsc {
    pub fn new(name: String, dsc: Dsc) -> Self {
        Self {
            name: Shared::Held(std::sync::Arc::from(name)),
            dsc: Shared::Held(std::sync::Arc::new(dsc)),
        }
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn dsc(&self) -> &Dsc {
        &self.dsc
    }
    pub fn dsc_mut(&mut self) -> &mut Dsc {
        self.dsc.make_mut()
    }
}

/// The descriptor named `name`, as a one-entry map reads: a different name panics.
impl std::ops::Index<&str> for NamedDsc {
    type Output = Dsc;
    fn index(&self, name: &str) -> &Dsc {
        assert_eq!(&*self.name, name, "no descriptor named {name}");
        &self.dsc
    }
}

/// What dxp's frontend makes of an op, written over it as the op is written ([`SdscOp::written`]):
/// its corelet split, and its gathers rewritten onto converted addresses. The op itself is never
/// edited or copied.
pub trait Rewrite {
    /// The split of the op's per-core space across its cores' corelets (`doCoreletSplitSdsc`), if
    /// it has one.
    fn corelet_split(&self) -> Option<CoreletShares>;
    /// What becomes of the allocate node `node`.
    fn node(&self, node: AllocName) -> NodeRewrite;
    /// The L3 schedule's chunk loops, written after the allocate nodes, if they are made before
    /// dxp gets the op.
    fn chunk_loops(&self) -> Option<&ChunkLoops> {
        None
    }
    /// The data stages a later stage adds past stage `"0"`, written as entries of
    /// `dataStageParam_`.
    fn data_stages<M: serde::ser::SerializeMap>(&self, _m: &mut M) -> Result<(), M::Error> {
        Ok(())
    }
    /// Whether the dataspace `lds` is now resident in LX too (`memOrg_[LX].isPresent`): the L3
    /// schedule stages an HBM dataspace through LX.
    fn in_lx(&self, _lds: u32) -> bool {
        false
    }
    /// The allocations the L3 schedule makes for the dataspace `lds` past its residency: a paged
    /// DSC's index tensor's LX copy and index buffers (`processHbmPagedTensors`).
    fn index_copies(&self, _lds: u32) -> IndexCopies {
        IndexCopies::default()
    }
    /// When dxp gets the op after its L3 schedule: the group tags the schedule's multicast loads
    /// use (`gtrIdsUsed_`), in id order. The descriptor then also carries `numCoreletsUsed_DSC2_`,
    /// which the schedule's `prepDsc` sets to the corelets the split leaves and DDC reads.
    fn l3_scheduled(&self) -> Option<&std::collections::BTreeSet<u32>> {
        None
    }
    /// The schedule tree as dxp's L3 schedule leaves it, written in place of the emitted allocate
    /// nodes and the chunk loops when dxp gets the op after it; `None` writes those. Each emitted
    /// node is written through `emitted` ([`EmittedTree::node`]).
    fn schedule<S: serde::ser::SerializeSeq>(
        &self,
        _emitted: EmittedTree<'_>,
        _seq: &mut S,
    ) -> Option<Result<(), S::Error>> {
        None
    }
    /// The descriptor as a later stage leaves it, written whole as `dscs_`'s entry when dxp gets
    /// the op after that stage (after DDC); `None` writes the emitted descriptor as the other
    /// hooks rewrite it.
    fn dsc(&self) -> Option<impl Serialize + '_> {
        None::<()>
    }
    /// The SuperDsc's `datastageBasedElemOff` as a later stage leaves it (DDC sets it for a
    /// restickify), written after the op's fields when that stage ran; `None` writes nothing.
    fn datastage_based_elem_off(&self) -> Option<bool> {
        None
    }
}

/// Entries a later stage writes into an emitted allocate node after the emitter's own: what dxp's
/// L3 schedule adds to it.
pub trait NodeEntries {
    fn write_entries<M: serde::ser::SerializeMap>(&self, m: &mut M) -> Result<(), M::Error>;
}

/// No entries.
impl NodeEntries for () {
    fn write_entries<M: serde::ser::SerializeMap>(&self, _: &mut M) -> Result<(), M::Error> {
        Ok(())
    }
}

/// The emitted allocate nodes of an op, as a [`Rewrite::schedule`] writes them.
#[derive(Clone, Copy)]
pub struct EmittedTree<'a> {
    tree: &'a ScheduleTree,
    bases: &'a [u64],
    work: crate::work_split::WorkSplit,
    corelets: Option<u32>,
}

impl<'a> EmittedTree<'a> {
    /// The emitted nodes, in order.
    pub fn nodes(&self) -> &'a [AllocNode] {
        &self.tree.nodes
    }

    /// Emitted node `at` as `rewrite` makes it, with `extra`'s entries after its own.
    pub fn node<R: Rewrite, E: NodeEntries>(
        &self,
        rewrite: &R,
        at: usize,
        extra: E,
    ) -> impl Serialize + use<'a, R, E> {
        let node = &self.tree.nodes[at];
        let starts = node.startAddressCoreCorelet_.starts(self.bases[at]);
        WrittenNode {
            node,
            starts,
            work: self.work,
            rewrite: rewrite.node(AllocName {
                operand: node.ldsIdx_,
                component: node.component_,
            }),
            corelets: self.corelets,
            extra,
        }
    }
}

/// The chunk loops dxp's L3 scheduler puts under a DSC's schedule tree head
/// (`L3DlOpsScheduler::createChunkLoopNodes`, LX double-buffered): one loop per dim from the core
/// stage to the chunk stage, outermost first, each the next one's parent, and below the innermost
/// the block the rest of the schedule is built in (`lx_below_schedule`). No loop walks a window:
/// a window is a padded dim's, and an [`OpSpace`] has no padding.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ChunkLoops {
    /// The loops' dims, outermost first; each dim once.
    outer_to_inner: Vec<Dim>,
}

impl ChunkLoops {
    /// The data stage a chunk loop starts from: the core stage (`dataStageCoreIdx`).
    pub const CORE_STAGE: u32 = 0;
    /// The data stage a chunk loop counts to: the chunk stage (`dataStageChunkIdx`).
    pub const CHUNK_STAGE: u32 = 1;
    /// The block below the innermost loop (`lxBelowBlockNodeName`).
    pub const BELOW: &'static str = "lx_below_schedule";

    /// Loops over `outer_to_inner`, outermost first. Only the device compile's loop-order builder
    /// (dxp's `stage::loops`) makes one, and it places each of the dataspaces' dims exactly once:
    /// it collects each dim once, places a dim only by taking it from the ones left, and ends with
    /// none left (`verifyLoopOrder`'s two laws, by construction).
    pub fn new(outer_to_inner: Vec<Dim>) -> Self {
        ChunkLoops { outer_to_inner }
    }

    pub fn outer_to_inner(&self) -> &[Dim] {
        &self.outer_to_inner
    }

    /// A chunk loop's name, `loop_ds<core>_ds<chunk>_<dim>`.
    pub fn loop_name(dim: Dim) -> impl std::fmt::Display {
        LoopName(dim)
    }

    /// A chunk loop's own fields as dxp's exporter writes them (`dsc2::LoopNode`), after the
    /// fields every node has: from the core stage to the chunk stage over `dim`, not parametric,
    /// no symbolic count.
    pub fn write_loop_entries<M: serde::ser::SerializeMap>(
        m: &mut M,
        dim: Dim,
    ) -> Result<(), M::Error> {
        Self::write_stage_loop_entries(m, dim, ChunkLoops::CORE_STAGE, ChunkLoops::CHUNK_STAGE)
    }

    /// A loop's own fields as dxp's exporter writes them (`dsc2::LoopNode`), after the fields
    /// every node has: from data stage `num` to data stage `den` over `dim`, not parametric, no
    /// symbolic count.
    pub fn write_stage_loop_entries<M: serde::ser::SerializeMap>(
        m: &mut M,
        dim: Dim,
        num: u32,
        den: u32,
    ) -> Result<(), M::Error> {
        m.serialize_entry("numId_", &num)?;
        m.serialize_entry("denId_", &den)?;
        m.serialize_entry("parametricLoop_", &0)?;
        m.serialize_entry("parametricIterCount_", &-1)?;
        m.serialize_entry("parametricLdsIdx_", &-1)?;
        m.serialize_entry(
            "dims_",
            &[LoopDim {
                dim_: dim,
                kind_: "unpadded",
            }],
        )?;
        m.serialize_entry("loopCountSymbolIds_", &BTreeMap::<String, ()>::new())
    }

    /// The schedule-tree nodes, as dxp's exporter writes them: each loop, then the block below.
    pub fn nodes(&self) -> impl Iterator<Item = ChunkNode<'_>> {
        let dims = &self.outer_to_inner;
        (0..=dims.len()).map(move |at| ChunkNode { dims, at })
    }
}

/// One node of [`ChunkLoops`]: the loop over `dims[at]`, or the block below the loops when `at`
/// is past the last.
#[derive(Clone, Copy, Debug)]
pub struct ChunkNode<'a> {
    dims: &'a [Dim],
    at: usize,
}

/// A chunk loop's name, `loop_ds<num>_ds<den>_<dim>`.
struct LoopName(Dim);

impl std::fmt::Display for LoopName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "loop_ds{}_ds{}_{}",
            ChunkLoops::CORE_STAGE,
            ChunkLoops::CHUNK_STAGE,
            self.0.name()
        )
    }
}

/// A node named by its [`Display`](std::fmt::Display).
struct NamedBy<T>(T);

impl<T: std::fmt::Display> Serialize for NamedBy<T> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_str(&self.0)
    }
}

/// A node's name: a loop's, or the block's.
enum ChunkNodeName {
    Loop(Dim),
    Below,
}

impl std::fmt::Display for ChunkNodeName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChunkNodeName::Loop(dim) => LoopName(*dim).fmt(f),
            ChunkNodeName::Below => f.write_str(ChunkLoops::BELOW),
        }
    }
}

/// A loop's dim, `{"dim_": <dim>, "kind_": "unpadded"}`.
#[derive(Serialize)]
struct LoopDim {
    dim_: Dim,
    kind_: &'static str,
}

impl ChunkNode<'_> {
    fn name(&self) -> ChunkNodeName {
        self.dims
            .get(self.at)
            .map_or(ChunkNodeName::Below, |&d| ChunkNodeName::Loop(d))
    }
}

/// A chunk node's fields as dxp's exporter writes them (`dsc2::LoopNode`, `dsc2::BlockNode`).
impl Serialize for ChunkNode<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let empty: [(); 0] = [];
        let none = BTreeMap::<String, ()>::new();
        let prev = match self.at {
            0 => None,
            at => Some(ChunkNodeName::Loop(self.dims[at - 1])),
        };
        let mut m = ser.serialize_map(None)?;
        match self.dims.get(self.at) {
            Some(&dim) => {
                m.serialize_entry("nodeType_", "loop")?;
                m.serialize_entry("name_", &NamedBy(ChunkNodeName::Loop(dim)))?;
                match &prev {
                    Some(p) => m.serialize_entry("prev_", &NamedBy(p))?,
                    None => m.serialize_entry("prev_", "")?,
                }
                m.serialize_entry("relevantComps_", &none)?;
                let next = ChunkNode {
                    dims: self.dims,
                    at: self.at + 1,
                };
                m.serialize_entry("next_", &[NamedBy(next.name())])?;
                ChunkLoops::write_loop_entries(&mut m, dim)?;
            }
            None => {
                m.serialize_entry("nodeType_", "block")?;
                m.serialize_entry("name_", ChunkLoops::BELOW)?;
                match &prev {
                    Some(p) => m.serialize_entry("prev_", &NamedBy(p))?,
                    None => m.serialize_entry("prev_", "")?,
                }
                m.serialize_entry("relevantComps_", &none)?;
                m.serialize_entry("next_", &empty)?;
            }
        }
        m.end()
    }
}

/// What dxp's frontend makes of one allocate node (`allocateAndModifyGather`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRewrite {
    /// As the emitter wrote it.
    Kept,
    /// A gather's index tensor, pointed at the addresses its indices convert to: every start
    /// address moved by the shift, and holding addresses (`indexTensorType_: "address"`).
    ConvertedIndex(StartShift),
    /// A gather's value tensor, now read through converted addresses: every start address 0.
    ReadThroughAddresses,
}

/// How far an allocation's start addresses move, in bytes, the same on every core, so a
/// distributed tensor keeps its per-core offsets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StartShift(i128);

impl StartShift {
    /// The shift that moves `from` to `to`.
    pub fn between(from: u64, to: u64) -> Self {
        StartShift(i128::from(to) - i128::from(from))
    }
    pub const fn get(self) -> i128 {
        self.0
    }
    /// `at`, moved by this much.
    pub fn apply(self, at: u64) -> u64 {
        u64::try_from(i128::from(at) + self.0).expect("a shifted start address is an address")
    }
}

/// An op as the emitter wrote it.
#[derive(Clone, Copy, Debug)]
pub struct AsEmitted;

impl Rewrite for AsEmitted {
    fn corelet_split(&self) -> Option<CoreletShares> {
        None
    }
    fn node(&self, _: AllocName) -> NodeRewrite {
        NodeRewrite::Kept
    }
}

impl SdscOp {
    /// This op written with `rewrite` over it. With a corelet split (`doCoreletSplitSdsc`), the op
    /// is on the split's corelets per core: its per-core space split along the split's dim in both
    /// stages, its fold space (and so every constant's, [`ConstantInfo::written`]) over the
    /// corelets, and every allocation's start address mapped over them, each corelet of a core at
    /// its core's address. Each allocate node is written as `rewrite` makes it.
    pub fn written<R: Rewrite>(&self, rewrite: R) -> Written<'_, R> {
        Written { op: self, rewrite }
    }

    /// Node `at` of its schedule tree, placed at its base.
    pub fn placed_at(&self, at: usize) -> PlacedNode<'_> {
        let node = &self.dscs_.dsc().scheduleTree_.nodes[at];
        PlacedNode {
            node,
            starts: node.startAddressCoreCorelet_.starts(self.bases[at]),
        }
    }

    /// Every node of its schedule tree, placed at its base, in order.
    pub fn placed(
        &self,
    ) -> impl DoubleEndedIterator<Item = PlacedNode<'_>> + ExactSizeIterator + Clone + '_ {
        (0..self.bases.len()).map(|at| self.placed_at(at))
    }

    /// Every node's base, open for its per-node edits ([`NodeEdit`]); the descriptor stays shared.
    pub fn edit(&mut self) -> impl Iterator<Item = NodeEdit<'_>> {
        let nodes: &[AllocNode] = &self.dscs_.dsc.scheduleTree_.nodes;
        nodes
            .iter()
            .zip(self.bases.to_mut().iter_mut())
            .map(|(node, base)| NodeEdit { node, base })
    }

    /// The fold set its schedule tree's nodes were minted from.
    pub fn folds(&self) -> SdscFoldSet {
        self.dscs_.dsc().scheduleTree_.folds
    }

    /// `coreFoldProp_`: the tree's core fold, the factor every allocate node's start fold carries.
    pub fn core_fold(&self) -> TreeFold {
        self.dscs_.dsc().scheduleTree_.core_fold()
    }

    /// `coreletFoldProp_`, as emitted (before any corelet split).
    pub fn corelet_fold(&self) -> TreeFold {
        self.dscs_.dsc().scheduleTree_.corelet_fold()
    }

    /// `sdscFoldProps_`: its one time fold.
    pub fn sdsc_fold_props(&self) -> [FoldProp; 1] {
        self.sdsc_folds().dim_prop_attr()
    }

    /// `sdscFolds_`: the identity over its time fold.
    pub fn sdsc_folds(&self) -> SdscFolds {
        SdscFolds::over(self.folds().time_fold())
    }

    /// `coreIdToDscSchedule`'s cores: one DSC-0 step (`[-1, 0, 0, 0]`) on each.
    pub fn core_schedule(&self) -> CoreSteps {
        CoreSteps {
            cores: self.folds().core_fold().max(1),
        }
    }

    /// `N_`: the op's whole iteration space ([`OpSpace::n`]).
    pub fn n(&self) -> Extents {
        self.dscs_.dsc().space.n()
    }

    /// `dataStageParam_["0"]`'s `ss_` and `el_`: one core's space under the op's split
    /// ([`OpSpace::per_core`]).
    pub fn per_core(&self) -> Extents {
        self.dscs_.dsc().space.per_core(self.work)
    }
}

/// [`SdscOp::written`].
pub struct Written<'a, R> {
    op: &'a SdscOp,
    rewrite: R,
}

impl Serialize for SdscOp {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        self.written(AsEmitted).serialize(ser)
    }
}

/// The op's fields in the emitter's order.
impl<R: Rewrite> Serialize for Written<'_, R> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let op = self.op;
        let split = self.rewrite.corelet_split();
        let split_corelet_fold = split.map(|s| FoldProp {
            factor_: i64::from(s.corelets),
            label_: "corelet",
        });
        let mut m = ser.serialize_struct("SdscOp", 10)?;
        m.serialize_field("sdscFoldProps_", &op.sdsc_fold_props())?;
        m.serialize_field("sdscFolds_", &op.sdsc_folds())?;
        m.serialize_field("coreFoldProp_", &op.core_fold())?;
        let corelet_fold = op.corelet_fold();
        m.serialize_field(
            "coreletFoldProp_",
            split_corelet_fold.as_ref().unwrap_or(&corelet_fold.0),
        )?;
        let work = op.work;
        m.serialize_field("numCoresUsed_", &work.cores())?;
        m.serialize_field("coreIdToDsc_", &WrittenWork::Dscs(work))?;
        m.serialize_field("numWkSlicesPerDim_", &WrittenWork::Slices(work))?;
        m.serialize_field("coreIdToWkSlice_", &WrittenWork::CoreSlices(work))?;
        m.serialize_field("coreIdToDscSchedule", &CoreDscSchedule(op.core_schedule()))?;
        match self.rewrite.dsc() {
            Some(dsc) => m.serialize_field("dscs_", &[OneEntry(&op.dscs_.name, dsc)])?,
            None => m.serialize_field(
                "dscs_",
                &[OneEntry(
                    &op.dscs_.name,
                    WrittenDsc {
                        dsc: &op.dscs_.dsc,
                        bases: &op.bases,
                        work: op.work,
                        rewrite: &self.rewrite,
                        split,
                    },
                )],
            )?,
        }
        if let Some(elem_off) = self.rewrite.datastage_based_elem_off() {
            m.serialize_field("datastageBasedElemOff", &elem_off)?;
        }
        m.end()
    }
}

/// An op's split's wire maps, each core under its decimal name in name order and each dim under
/// its name in dim order (the order of dxp's string-keyed maps).
enum WrittenWork {
    /// `coreIdToDsc_`: each core to the op's one descriptor, 0.
    Dscs(crate::work_split::WorkSplit),
    /// `numWkSlicesPerDim_`.
    Slices(crate::work_split::WorkSplit),
    /// `coreIdToWkSlice_`: each core's slice of each dim.
    CoreSlices(crate::work_split::WorkSplit),
}

impl Serialize for WrittenWork {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        /// One core's slice of each dim.
        struct CoreSlice(crate::work_split::WorkSplit, u32);
        impl Serialize for CoreSlice {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                let CoreSlice(work, core) = *self;
                ser.collect_map(
                    work.dims()
                        .filter_map(|(d, _)| work.slice_of(core, d).map(|s| (d.name(), s))),
                )
            }
        }
        match *self {
            WrittenWork::Dscs(work) => {
                ser.collect_map(work.core_ids_by_name().map(|c| (c.to_string(), 0u32)))
            }
            WrittenWork::Slices(work) => {
                let mut m = ser.serialize_map(None)?;
                for (d, s) in work.dims() {
                    m.serialize_entry(d.name(), &s)?;
                }
                m.end()
            }
            WrittenWork::CoreSlices(work) => ser.collect_map(
                work.core_ids_by_name()
                    .map(|c| (c.to_string(), CoreSlice(work, c))),
            ),
        }
    }
}

/// `{key: value}`.
struct OneEntry<K, V>(K, V);

impl<K: Serialize, V: Serialize> Serialize for OneEntry<K, V> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = ser.serialize_map(Some(1))?;
        m.serialize_entry(&self.0, &self.1)?;
        m.end()
    }
}

/// A descriptor's fields in the emitter's order; its constants are written over the fold set its
/// schedule tree was built from, as the split leaves it ([`ConstantInfo::written`]).
struct WrittenDsc<'a, R> {
    dsc: &'a Dsc,
    bases: &'a [u64],
    work: crate::work_split::WorkSplit,
    rewrite: &'a R,
    split: Option<CoreletShares>,
}

impl<R: Rewrite> Serialize for WrittenDsc<'_, R> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let dsc = self.dsc;
        let tree = &dsc.scheduleTree_;
        let corelets = self.split.map(|s| s.corelets);
        let folds = corelets.map_or(tree.folds, |c| tree.folds.over_corelets(c));
        let per_core = dsc.space.per_core(self.work);
        let mut m = ser.serialize_struct("Dsc", 12)?;
        m.serialize_field("numCoresUsed_", &self.work.cores())?;
        m.serialize_field(
            "numCoreletsUsed_",
            &corelets.unwrap_or(dsc.numCoreletsUsed_),
        )?;
        m.serialize_field("coreIdsUsed_", self.work.core_ids())?;
        m.serialize_field(
            "N_",
            &WrittenSpace {
                name: "n",
                extents: dsc.space.n(),
            },
        )?;
        m.serialize_field("coordinateMasking_", &WrittenMasking(dsc.masking))?;
        m.serialize_field(
            "maskingConstId_",
            &dsc.masking.map_or(-1, |m| i64::from(m.constant)),
        )?;
        m.serialize_field(
            "dataStageParam_",
            &WrittenStages {
                zero: WrittenStage {
                    ss_: SplitSpace {
                        space: WrittenSpace {
                            name: "core",
                            extents: per_core,
                        },
                        coreletSplit_: self.split,
                    },
                    el_: SplitSpace {
                        space: WrittenSpace {
                            name: "core",
                            extents: per_core,
                        },
                        coreletSplit_: self.split,
                    },
                },
                rewrite: self.rewrite,
            },
        )?;
        m.serialize_field("primaryDsInfo_", &dsc.primaryDsInfo_)?;
        m.serialize_field(
            "scheduleTree_",
            &WrittenTree {
                tree,
                bases: self.bases,
                work: self.work,
                rewrite: self.rewrite,
                corelets,
            },
        )?;
        m.serialize_field("labeledDs_", &WrittenLabeled(dsc, self.rewrite))?;
        m.serialize_field("constantInfo_", &dsc.constantInfo_.written(folds))?;
        m.serialize_field("computeOp_", &dsc.computeOp_)?;
        if let Some(gtr) = self.rewrite.l3_scheduled() {
            m.serialize_field(
                "numCoreletsUsed_DSC2_",
                &corelets.unwrap_or(dsc.numCoreletsUsed_),
            )?;
            if !gtr.is_empty() {
                m.serialize_field("gtrIdsUsed_", gtr)?;
            }
        }
        m.end()
    }
}

/// `labeledDs_`, each under its place.
struct WrittenLabeled<'a, R>(&'a Dsc, &'a R);

impl<R: Rewrite> Serialize for WrittenLabeled<'_, R> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_seq(self.0.labeled().map(|(ldsIdx_, lds)| IndexedLds {
            ldsIdx_,
            lds,
            in_lx: self.1.in_lx(ldsIdx_),
            copies: self.1.index_copies(ldsIdx_),
        }))
    }
}

/// `dataStageParam_`: stage `"0"`, then the stages the rewrite adds.
struct WrittenStages<'a, R> {
    zero: WrittenStage,
    rewrite: &'a R,
}

impl<R: Rewrite> Serialize for WrittenStages<'_, R> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = ser.serialize_map(None)?;
        m.serialize_entry("0", &self.zero)?;
        self.rewrite.data_stages(&mut m)?;
        m.end()
    }
}

/// `dataStageParam_["0"]`.
#[derive(Serialize)]
struct WrittenStage {
    ss_: SplitSpace,
    el_: SplitSpace,
}

/// A per-core space, with its split across corelets (`coreletSplit_`) if it has one.
#[derive(Serialize)]
struct SplitSpace {
    #[serde(flatten)]
    space: WrittenSpace,
    #[serde(skip_serializing_if = "Option::is_none")]
    coreletSplit_: Option<CoreletShares>,
}

/// `scheduleTree_`: each node as the rewrite makes it.
struct WrittenTree<'a, R> {
    tree: &'a ScheduleTree,
    bases: &'a [u64],
    work: crate::work_split::WorkSplit,
    rewrite: &'a R,
    corelets: Option<u32>,
}

impl<R: Rewrite> Serialize for WrittenTree<'_, R> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = ser.serialize_seq(None)?;
        let emitted = EmittedTree {
            tree: self.tree,
            bases: self.bases,
            work: self.work,
            corelets: self.corelets,
        };
        if let Some(written) = self.rewrite.schedule(emitted, &mut seq) {
            written?;
            return seq.end();
        }
        for at in 0..self.tree.nodes.len() {
            seq.serialize_element(&emitted.node(self.rewrite, at, ()))?;
        }
        if let Some(loops) = self.rewrite.chunk_loops() {
            for node in loops.nodes() {
                seq.serialize_element(&node)?;
            }
        }
        seq.end()
    }
}

impl AllocNode {
    /// The element offset the node's start law moves a core by for one of its stated blocks: what
    /// the tape proves equal to the blocks' stride. `None` where the node states no blocks, or no
    /// core's slice moves along their dim.
    pub const fn block_step(&self) -> Option<u64> {
        match self.blocks {
            Some(b) => self.startAddressCoreCorelet_.law.along(b.dim, 1),
            None => None,
        }
    }

    /// `name_`: `allocate-Tensor<ldsIdx_>_<component_>` (its `prev_` is always empty).
    pub fn name(&self) -> AllocName {
        AllocName {
            operand: self.ldsIdx_,
            component: self.component_,
        }
    }
}

/// An allocate node's fields in the emitter's order. A converted index holds addresses and its
/// start addresses move; a value read through them starts at 0 (`allocateAndModifyGather`); split
/// over corelets, its start address's corelet dim is a map over them (`doCoreletSplitSdsc`). A later
/// stage's entries follow (`extra`).
struct WrittenNode<'a, E> {
    node: &'a AllocNode,
    /// Each core's start: the node's law at its base in its tree.
    starts: crate::work_split::addr::CoreStarts,
    /// The op's split, each core's start address its law's over it.
    work: crate::work_split::WorkSplit,
    rewrite: NodeRewrite,
    corelets: Option<u32>,
    extra: E,
}

impl<E: NodeEntries> Serialize for WrittenNode<'_, E> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let n = self.node;
        let indirection = match (self.rewrite, n.indirection) {
            (
                NodeRewrite::ConvertedIndex(_),
                Indirection::Index {
                    value,
                    holds: IndexHolds::Indices,
                },
            ) => Indirection::Index {
                value,
                holds: IndexHolds::Addresses,
            },
            (NodeRewrite::ConvertedIndex(_), _) => {
                panic!("only an index tensor's indices are converted to addresses")
            }
            (NodeRewrite::Kept | NodeRewrite::ReadThroughAddresses, i) => i,
        };
        let mut m = ser.serialize_map(None)?;
        m.serialize_entry("nodeType_", n.nodeType_)?;
        m.serialize_entry("name_", &n.name())?;
        m.serialize_entry("prev_", "")?;
        m.serialize_entry("ldsIdx_", &n.ldsIdx_)?;
        m.serialize_entry("component_", &n.component_)?;
        if let Some(symbolic) = &n.isStartAddrSymbolic_ {
            m.serialize_entry("isStartAddrSymbolic_", symbolic)?;
        }
        m.serialize_entry("layoutDimOrder_", &n.layoutDimOrder_)?;
        m.serialize_entry("maxDimSizes_", &n.maxDimSizes_)?;
        indirection.write_entries(&mut m)?;
        m.serialize_entry(
            "startAddressCoreCorelet_",
            &WrittenStart {
                fold: &n.startAddressCoreCorelet_,
                starts: self.starts,
                work: self.work,
                rewrite: self.rewrite,
                corelets: self.corelets,
            },
        )?;
        if let Some(gap) = &n.backGapCore_ {
            m.serialize_entry("backGapCore_", gap)?;
        }
        m.serialize_entry("coordinates_", &n.coordinates_)?;
        self.extra.write_entries(&mut m)?;
        m.end()
    }
}

/// A start-address fold, its fields in the emitter's order.
struct WrittenStart<'a> {
    fold: &'a AddrFold,
    starts: crate::work_split::addr::CoreStarts,
    work: crate::work_split::WorkSplit,
    rewrite: NodeRewrite,
    corelets: Option<u32>,
}

impl Serialize for WrittenStart<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let f = self.fold;
        let mut m = ser.serialize_struct("AddrFold", 3)?;
        m.serialize_field(
            "dim_prop_func",
            &CoreletFuncs(&AddrFold::DIM_PROP_FUNC, self.corelets.is_some()),
        )?;
        m.serialize_field(
            "dim_prop_attr",
            &CoreletFactors(&f.dim_prop_attr(), self.corelets),
        )?;
        m.serialize_field(
            "data_",
            &WrittenAddrs {
                fold: f,
                starts: self.starts,
                work: self.work,
                rewrite: self.rewrite,
                corelets: self.corelets.unwrap_or(1),
            },
        )?;
        m.end()
    }
}

/// A start fold's functions over `[core, corelet, time]`; split over corelets, the corelet dim's is
/// a map (`rebuildDim(1, BaseFuncType::Map)`).
struct CoreletFuncs<'a>(&'a [FoldFunc], bool);

impl Serialize for CoreletFuncs<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_seq(self.0.iter().enumerate().map(|(dim, func)| {
            if self.1 && dim == 1 {
                &FoldFunc::Map {}
            } else {
                func
            }
        }))
    }
}

/// A start fold's factors over `[core, corelet, time]`; split, the corelet dim's is the split's.
struct CoreletFactors<'a>(&'a [FoldProp], Option<u32>);

impl Serialize for CoreletFactors<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.collect_seq(self.0.iter().enumerate().map(|(dim, prop)| match self.1 {
            Some(corelets) if dim == 1 => FoldProp {
                factor_: i64::from(corelets),
                label_: prop.label_,
            },
            _ => prop.clone(),
        }))
    }
}

/// The start byte address on each core, the same on each of its `corelets`: on the wire
/// `"[c, corelet, 0]"` → the address as a decimal string (the torch-spyre frontend's form), keys in
/// key order.
struct WrittenAddrs<'a> {
    fold: &'a AddrFold,
    starts: crate::work_split::addr::CoreStarts,
    work: crate::work_split::WorkSplit,
    rewrite: NodeRewrite,
    corelets: u32,
}

impl Serialize for WrittenAddrs<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let corelets = usize::try_from(self.corelets).expect("a corelet count");
        let cores = usize::try_from(self.fold.cores()).expect("a core count");
        let mut m = ser.serialize_map(Some(cores * corelets))?;
        // `"[c, k, 0]"` sorts by `c`'s name, then by `k`'s.
        for core in in_decimal_order(cores) {
            let start = self
                .starts
                .at(self.work, u32::try_from(core).expect("a core"));
            let at = match self.rewrite {
                NodeRewrite::Kept => start,
                NodeRewrite::ConvertedIndex(shift) => shift.apply(start),
                NodeRewrite::ReadThroughAddresses => 0,
            };
            for corelet in in_decimal_order(corelets) {
                m.serialize_entry(
                    &format_args!("[{core}, {corelet}, 0]"),
                    &format_args!("{at}"),
                )?;
            }
        }
        m.end()
    }
}

/// `coreIdToDscSchedule`: one schedule entry `[[-1,0,0,0]]` on each of `cores` cores (the fixture
/// form — a single dsc-0 step per core, no chunk/time sub-schedule).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoreSteps {
    cores: u32,
}

impl CoreSteps {
    /// The one step every core runs: no data DSC, DSC 0, no syncs.
    pub const STEP: [i64; 4] = [-1, 0, 0, 0];

    /// The cores, `0..cores`.
    pub const fn cores(&self) -> u32 {
        self.cores
    }
}

/// [`CoreSteps`] on the wire: each core under its decimal name, in name order.
struct CoreDscSchedule(CoreSteps);

impl Serialize for CoreDscSchedule {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        let cores = self.0.cores as usize;
        ser.collect_map(in_decimal_order(cores).map(|c| (c.to_string(), [CoreSteps::STEP])))
    }
}

/// The `coordinates_` object: `coordInfo` per layout dim (each a [`DimCoord`]) + an empty
/// `coreIdToWkSlice_`. `arg` is the view of the
/// tensor whose layout this allocate node owns; `plan` provides the extents +
/// splits. Mirrors compute_ops.py's per-dim loop: for an ACTIVE dim (scale == 1)
/// the fold uses the per-core extent (size // split) and the split; for a
/// reduction dim, size=1/nsplits=1 with the reduction-stick variant when -2.
pub fn build_coordinates(
    arg: &ArgView<'_>,
    // THE SAME layout `per_core_addr` gets (view_stick_layout, computed once at the call site) — now
    // DRIVES group_stride (StickLayout::group_stride) instead of a parallel hand-derivation from
    // `arg.scale`/`arg.row_blocked`. One proven decision, not two.
    layout: &StickLayout,
    plan: &WorkPlan,
    fp8_matmul: bool,
    is_reduction: bool,
) -> Result<Coordinates, SuperDscError> {
    // Stick width from the operand's device format (fp8/int8 = 128, fp16/bf16 = 64, fp32 = 32) so the
    // coordInfo fold matches the emitted `stickSize_`; else dxp folds the fp8 dataspace at 64 (wrong).
    let eps = arg.df.elems_per_stick() as i64;
    let mut dims = [None; Dim::COUNT];
    // Dim `i`'s per-core size and core split: an ACTIVE dim takes its per-core extent
    // ([`crate::work_split::WorkSplit::per_core_extent`]) and split, a reduced one size 1 over 1.
    // The stick's split below is read by the same rule.
    let fold_of = |i: usize| -> (i64, i64) {
        let d = arg.layout[i];
        if arg.scale[i].is_active() {
            (
                i64::from(plan.per_core_extent_of_name(d)),
                i64::from(plan.split_of_name(d).max(1)),
            )
        } else {
            (1, 1)
        }
    };
    for (i, &name) in arg.layout.iter().enumerate() {
        let d = Dim::of_name(name)?;
        let scale = arg.scale[i];
        let (size, nsplits) = fold_of(i);
        let is_stick = arg.stick == name;
        // The fp8 W8A8 matmul operands use the AIU fp8 PE's NATIVE nested tile geometry (verified against
        // IBM's l0_tethering fixture, extracted via L3DlOpsScheduler_standalone): the WEIGHT's N-stick is
        // sub-tiled 8×8 and its K is 2-packed; the ACTIVATION's K-stick (128) is sub-tiled 8×2×8. A flat
        // single-stick fold (the fp16 shape) makes dsc2's fold-contiguity walk demand a "Loop split"
        // (dsc2.cpp:6379). These generators emit the exact nested folds so the walk stays contiguous.
        // Stick-group step: a RowBlocked tensor `[feat/eps, rows, eps]` interleaves all `rows` INSIDE each
        // stick-group, so consecutive stick-groups sit `rows·eps` apart, NOT `eps`. This is true of EVERY
        // mq>1 stick-major activation — the fp16 rank-2 stick-major (RowBlocked via `for_view_df`) and the
        // fp32 `row_blocked` island — for BOTH the producer (pointwise/rmsnorm write) and the consumer
        // (matmul-A / reduce read), not just the `is_reduction` reduce. Emitting `eps` (contiguous) made a
        // core read each row's 2nd..Nth stick from the NEXT row (row-mixing): the mq>1 matmul/reduce then
        // summed a single stick across 32 consecutive rows (+ zero padding) instead of one row's 32 sticks →
        // Σx²≈0 → amax≈0 → every projection inf. `rows==1` (decode) keeps `eps` byte-identical (rb_rows=1).
        // KERNELS are re-tiled by their RetileDescriptor (not this coordInfo), so they stay `eps`. The
        // `is_stick_reduction` accum collapses to `alpha_=0` regardless, so it also stays `eps`.
        // The stick-GROUP step: ONE call, `StickLayout::group_stride`, replacing the old two-fact
        // hand-derivation (`rb_rows` product + the `arg.row_blocked` gate). Proven fp16-safe /
        // fp32-eligible on the SAME layout `per_core_addr` uses for the start — see its doc.
        let group_stride = if is_stick && !scale.is_stick_reduction() {
            layout.group_stride(is_reduction)
        } else {
            eps
        };
        dims[d as usize] = Some(match (fp8_matmul, arg.role, d) {
            (true, Role::Kernel, Dim::Out) => DimCoord::fp8_kernel_out(size, nsplits),
            (true, Role::Kernel, Dim::In) => DimCoord::fp8_kernel_in(size, nsplits),
            (true, Role::Input, Dim::In) => DimCoord::fp8_input_in(size, nsplits),
            _ => DimCoord::natural(
                size,
                nsplits,
                eps,
                is_stick,
                scale.is_stick_reduction(),
                group_stride,
            ),
        });
    }
    Ok(Coordinates {
        dims,
        stick: StickFold {
            dim: Dim::of_name(arg.stick)?,
            nsplits: fold_of(arg.stick_idx).1,
        },
    })
}

// (The former `lx_chunk_bytes` / `assert_chunk_stick_multiples` emit-time guard is
// GONE: the DtException-1535 chunk-size rule is now enforced BY CONSTRUCTION in
// `TensorArg::new` (the MaterializedStick invariant — a stick dim can't be phantom-
// scaled), so a non-128-multiple LX chunk is unrepresentable. No need to recompute
// `getBufferCapacityForNode` on the generated SDSC and assert on it.)

/// Per-arg HBM SEGMENT base addresses (torch-spyre `constants.py:44`
/// `SEGMENT_OFFSETS`, 16 GiB = `0x4_0000_0000` stride). Each I/O arg lives in its
/// OWN 16 GiB segment keyed by its `arg_index` (== `ldsIdx_` == the tensor's
/// position in `op.args`), so two cores' tiles of DIFFERENT tensors can never
/// alias, and a tiled op's per-trip tiles of the SAME tensor only ever advance
/// WITHIN one segment (task #50 — this is what lets GUARD #14 lift). There are 7
/// segments; an op with >7 distinct dataspaces is a build-time `Err` (we cannot
/// give every tensor a non-aliasing segment), surfaced by [`segment_base`].
pub const SEGMENT_OFFSETS: [u64; 7] = [
    0x0,
    0x4_0000_0000,
    0x8_0000_0000,
    0xC_0000_0000,
    0x10_0000_0000,
    0x14_0000_0000,
    0x18_0000_0000,
];
/// 16 GiB segment stride (torch-spyre `constants.py:55` `SEGMENT_SIZE`).
pub const SEGMENT_SIZE: u64 = 0x4_0000_0000;

/// Decompose an HBM byte address into its `(segment_index, intra_segment_offset)`.
/// Every HBM address our emitter produces is `SEGMENT_OFFSETS[seg] + intra` with
/// `intra < SEGMENT_SIZE` (each dataspace lives in its own 16 GiB segment), so the
/// decomposition is exact: `seg = addr / SEGMENT_SIZE`, `off = addr % SEGMENT_SIZE`,
/// and `SEGMENT_OFFSETS[seg] + off == addr`. This is what lets the SYMBOLIC bundle
/// emit each address as `arith.addi %segbase_{seg}, off` — the torch-spyre
/// `kernel_derived` scheme (`generate_bundle`), whose SHARED per-value operand SSA
/// (vs a fresh `arith.constant` per per-core symbol) is what dxp's symbol machinery
/// accepts. Kani-verified (`hbm_seg_off_reconstructs_address`).
pub fn hbm_seg_off(addr: u64) -> (u64, u64) {
    (addr / SEGMENT_SIZE, addr % SEGMENT_SIZE)
}

/// The HBM segment base for arg `arg_index`. A build-time `Err` (not a panic /
/// silent wrap) when `arg_index >= 7`: there are only 7 non-aliasing segments, so
/// an 8th distinct dataspace would have to share a segment and could alias — that
/// must be a `cargo build` failure, never a silently-wrong on-card address.
pub fn segment_base(arg_index: usize) -> Result<u64, SuperDscError> {
    SEGMENT_OFFSETS.get(arg_index).copied().ok_or_else(|| {
        SuperDscError(format!(
            "per-core HBM addressing: arg_index {arg_index} exceeds the {} available 16 GiB \
             HBM segments (SEGMENT_OFFSETS, torch-spyre constants.py:44). An op with >{} \
             distinct dataspaces cannot give each its own non-aliasing segment — refusing to \
             bake (would alias on-card). Fuse/spill some operands or split the op.",
            SEGMENT_OFFSETS.len(),
            SEGMENT_OFFSETS.len()
        ))
    })
}

/// ⭐ THE THREE dxp-SHAPE FACTS ARE THE TYPES' — every emitted descriptor carries one allocate node per
/// operand, a non-empty `coordInfo` on each, and start folds whose factors are the op's own fold props.
/// (The negative forms are the `compile_fail` blocks on [`ScheduleTree`].)
#[cfg(test)]
mod the_schedule_tree_is_whole_by_construction {
    use crate::ir::bridge::tiled_op_sdsc_op::matmul_opspec;
    use crate::superdsc_opspec::SdscFoldSet;

    /// Over core counts the cost model picks for different shapes — a single-core op and wide ones.
    #[test]
    fn every_node_matches_the_op_and_every_operand_has_one() {
        for (m, n, k) in [(1, 64, 64), (32, 384, 64), (64, 2048, 2048)] {
            let op = matmul_opspec(m, n, k, 1, "a", "w", "o").expect("a legal matmul");
            let folds = SdscFoldSet::new(op.iter.cores_used());
            let sdsc = crate::emit::emit_sdsc("mm_o1", &op, &folds, None).expect("emits");
            let dsc = &sdsc.dscs_["mm_o1"];
            assert_eq!(
                dsc.scheduleTree_.len(),
                op.args().len(),
                "one node per operand"
            );
            let written = serde_json::to_value(&sdsc).expect("serializes");
            let nodes = written["dscs_"][0]["mm_o1"]["scheduleTree_"]
                .as_array()
                .expect("a schedule tree");
            for (node, j) in dsc.scheduleTree_.iter().zip(nodes) {
                let factors: Vec<i64> = j["startAddressCoreCorelet_"]["dim_prop_attr"]
                    .as_array()
                    .expect("a fold")
                    .iter()
                    .map(|f| f["factor_"].as_i64().expect("a factor"))
                    .collect();
                assert_eq!(factors[0], sdsc.core_fold().factor_, "{m}x{n}x{k}: core");
                assert_eq!(
                    factors[1],
                    sdsc.corelet_fold().factor_,
                    "{m}x{n}x{k}: corelet"
                );
                assert!(
                    node.coordinates_.dims().next().is_some(),
                    "{m}x{n}x{k}: {} has its folds",
                    node.name()
                );
            }
        }
    }

    /// A time-tiled rewrite of a node's stick entry keeps the core split the entry was built with —
    /// read from what `build_coordinates` recorded, so no entry can be missing and no split made up.
    #[test]
    fn the_divided_stick_keeps_the_split_it_was_built_with() {
        for (m, n, k) in [(1, 64, 64), (32, 384, 64), (64, 2048, 2048)] {
            let op = matmul_opspec(m, n, k, 1, "a", "w", "o").expect("a legal matmul");
            let folds = SdscFoldSet::new(op.iter.cores_used());
            let sdsc = crate::emit::emit_sdsc("mm_o1", &op, &folds, None).expect("emits");
            for node in &sdsc.dscs_["mm_o1"].scheduleTree_ {
                let factor = |c: &super::Coordinates| {
                    c.dims()
                        .find(|(d, _)| *d == c.stick.dim)
                        .map(|(_, coord)| coord.cores())
                };
                let built = factor(&node.coordinates_);
                let mut divided = node.coordinates_.clone();
                divided.divide_stick(64, 64);
                assert_eq!(factor(&divided), built, "{m}x{n}x{k}: {}", node.name());
                assert_eq!(built, Some(node.coordinates_.stick.nsplits));
            }
        }
    }
}

#[cfg(test)]
mod constants_are_written_in_key_order {
    /// A map keyed by `0..n` writes its keys as their names sort.
    #[test]
    fn ids_follow_their_names() {
        for n in 0..300 {
            let mut names: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            names.sort();
            let walked: Vec<String> = super::in_decimal_order(n).map(|i| i.to_string()).collect();
            assert_eq!(walked, names, "n = {n}");
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The op tape's form of a descriptor (`crate::tape`): each value as the `const` that rebuilds it
// ══════════════════════════════════════════════════════════════════════════════════════════════

use crate::tape::{TapeWriter, Tokens, put};

impl ScheduleTree {
    /// The tree a bake minted, re-stated as the constant it is: `nodes` over `folds` (each node
    /// placed by its op's bases, [`SdscOp::bases`]).
    pub const fn baked(folds: SdscFoldSet, nodes: &'static [AllocNode]) -> ScheduleTree {
        assert!(!nodes.is_empty(), "a tree has a node per operand");
        ScheduleTree {
            folds,
            nodes: Cow::Borrowed(nodes),
        }
    }
}

impl AddrFold {
    /// The fold a bake minted, re-stated as the constant it is.
    pub const fn baked(folds: SdscFoldSet, law: crate::work_split::addr::CoreAddrLaw) -> AddrFold {
        AddrFold { folds, law }
    }
}

impl Coordinates {
    /// The coordinates a bake minted, re-stated as the constant they are: per dim, its
    /// coordinate; the stick dim and the core split its entry was built with.
    pub const fn baked(
        dims: [Option<DimCoord>; Dim::COUNT],
        stick: Dim,
        nsplits: i64,
    ) -> Coordinates {
        assert!(
            dims[stick as usize].is_some(),
            "the stick dim has a coordinate"
        );
        Coordinates {
            dims,
            stick: StickFold {
                dim: stick,
                nsplits,
            },
        }
    }
}

impl MemOrg {
    /// The residency a bake minted, re-stated as the constant it is.
    pub const fn baked(hbm: bool, lx: bool) -> MemOrg {
        const PRESENT: MemPresence = MemPresence { isPresent: 1 };
        MemOrg {
            hbm: if hbm { Some(PRESENT) } else { None },
            lx: if lx { Some(PRESENT) } else { None },
        }
    }
}

impl ConstantInfo {
    /// No constants, written `"{}"` (truthy).
    pub const NONE_TRUTHY: ConstantInfo = ConstantInfo(Constants::NoneTruthy);
    /// No constants, written `{}` (the top-k pair's falsy object).
    pub const NONE_FALSY: ConstantInfo = ConstantInfo(Constants::NoneFalsy);

    /// The constants a bake minted, in id order, re-stated as the constant they are.
    pub const fn baked(constants: &'static [NamedConstant]) -> ConstantInfo {
        assert!(!constants.is_empty(), "named constants are at least one");
        ConstantInfo(Constants::Named(Cow::Borrowed(constants)))
    }
}

impl OpFuncName {
    /// `op`'s own name, re-stated as the constant it is.
    pub const fn baked_op(op: OpFunc) -> OpFuncName {
        OpFuncName(FuncName::Op(op))
    }

    /// The quantized matmul `op` over `operands`, re-stated as the constant it is.
    pub const fn baked_quantized(op: OpFunc, operands: QuantizedOperands) -> OpFuncName {
        OpFuncName(FuncName::Quantized(op, operands))
    }

    /// A fused epilogue's aux op, re-stated as the constant it is.
    pub const fn baked_epilogue(op: EpilogueOpFunc) -> OpFuncName {
        OpFuncName(FuncName::Epilogue(op))
    }
}

impl Tokens for Stick {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        match self.0 {
            StickForm::Along(dim, df) => {
                out.push_str("Stick::along(");
                dim.tokens(w, out);
                out.push_str(", ");
                df.tokens(w, out);
                out.push(')');
            }
            StickForm::TransposeBlock => out.push_str("Stick::TRANSPOSE_BLOCK"),
            StickForm::Fp8Kernel => out.push_str("Stick::FP8_KERNEL"),
        }
    }
}

impl Tokens for LayoutInfo {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("LayoutInfo { layoutDimOrder_: ");
        w.cow("Dim", &self.layoutDimOrder_, out);
        out.push_str(", stick: ");
        self.stick.tokens(w, out);
        out.push_str(" }");
    }
}

impl Tokens for RoleLayouts {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        w.shared("RoleLayouts", out, |w, e| {
            e.push_str("RoleLayouts::baked(");
            w.slice("(Role, LayoutInfo)", &self.0, e);
            e.push(')');
        });
    }
}

impl Tokens for LabeledDs {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("LabeledDs { dsType_: ");
        self.dsType_.tokens(w, out);
        out.push_str(", scale_: ");
        w.cow("Scale", &self.scale_, out);
        out.push_str(", df: WireDf(");
        self.df.0.tokens(w, out);
        put!(
            out,
            "), memOrg_: MemOrg::baked({}, {}) }}",
            self.memOrg_.hbm.is_some(),
            self.memOrg_.lx.is_some()
        );
    }
}

impl Tokens for LdsRef {
    fn tokens(&self, _: &mut TapeWriter, out: &mut String) {
        put!(out, "LdsRef({})", self.0);
    }
}

impl Tokens for OpFuncName {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        match self.0 {
            FuncName::Op(op) => {
                out.push_str("OpFuncName::baked_op(");
                op.tokens(w, out);
            }
            FuncName::Quantized(op, q) => {
                out.push_str("OpFuncName::baked_quantized(");
                op.tokens(w, out);
                out.push_str(", ");
                q.tokens(w, out);
            }
            FuncName::Epilogue(op) => {
                out.push_str("OpFuncName::baked_epilogue(");
                op.tokens(w, out);
            }
        }
        out.push(')');
    }
}

impl Tokens for ComputeOp {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("ComputeOp { exUnit: ");
        self.exUnit.tokens(w, out);
        out.push_str(", opFuncName: ");
        self.opFuncName.tokens(w, out);
        out.push_str(", attributes_: ComputeAttrs { df: ");
        self.attributes_.df.tokens(w, out);
        put!(
            out,
            ", fidelity_: {:?} }}, location: {:?}, inputLabeledDs: ",
            self.attributes_.fidelity_,
            self.location
        );
        w.cow("LdsRef", &self.inputLabeledDs, out);
        out.push_str(", interimLabeledDs: ");
        w.cow("LdsRef", &self.interimLabeledDs, out);
        out.push_str(", outputLabeledDs: ");
        w.cow("LdsRef", &self.outputLabeledDs, out);
        out.push_str(", indirectAccessIndexLabeledDs: ");
        w.cow("LdsRef", &self.indirectAccessIndexLabeledDs, out);
        out.push_str(" }");
    }
}

impl Tokens for NamedConstant {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        put!(out, "NamedConstant {{ name: {:?}, df: ", self.name);
        self.df.tokens(w, out);
        put!(out, ", word: {} }}", self.word);
    }
}

impl Tokens for ConstantInfo {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        match &self.0 {
            Constants::NoneTruthy => out.push_str("ConstantInfo::NONE_TRUTHY"),
            Constants::NoneFalsy => out.push_str("ConstantInfo::NONE_FALSY"),
            Constants::Named(c) => {
                out.push_str("ConstantInfo::baked(");
                w.slice("NamedConstant", c, out);
                out.push(')');
            }
        }
    }
}

impl Tokens for CoordinateMasking {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("CoordinateMasking { dim: ");
        self.dim.tokens(w, out);
        put!(
            out,
            ", valid: {}, pad: {}, constant: {} }}",
            self.valid,
            self.pad,
            self.constant
        );
    }
}

impl Tokens for AllocName {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        put!(out, "AllocName {{ operand: {}, component: ", self.operand);
        self.component.tokens(w, out);
        out.push_str(" }");
    }
}

impl Tokens for Indirection {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        match self {
            Indirection::None => out.push_str("Indirection::None"),
            Indirection::Value { index } => {
                out.push_str("Indirection::Value { index: ");
                index.tokens(w, out);
                out.push_str(" }");
            }
            Indirection::Index { value, holds } => {
                out.push_str("Indirection::Index { value: ");
                value.tokens(w, out);
                out.push_str(", holds: ");
                holds.tokens(w, out);
                out.push_str(" }");
            }
        }
    }
}

impl Tokens for Coordinates {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        w.shared("Coordinates", out, |w, e| {
            e.push_str("Coordinates::baked(");
            self.dims.tokens(w, e);
            e.push_str(", ");
            self.stick.dim.tokens(w, e);
            put!(e, ", {})", self.stick.nsplits);
        });
    }
}

impl Tokens for BackGap {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("BackGap::baked(");
        self.0.map(|g| g.map(NonZeroU32::get)).tokens(w, out);
        out.push(')');
    }
}

/// A node: its shape, every trip of its op sharing it (its base is its tree's).
impl Tokens for AllocNode {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        let f = &self.startAddressCoreCorelet_;
        put!(
            out,
            "AllocNode {{ nodeType_: {:?}, ldsIdx_: {}, component_: ",
            self.nodeType_,
            self.ldsIdx_
        );
        self.component_.tokens(w, out);
        out.push_str(", isStartAddrSymbolic_: ");
        out.push_str(match self.isStartAddrSymbolic_ {
            Some(ConcreteStart) => "Some(ConcreteStart)",
            None => "None",
        });
        out.push_str(", layoutDimOrder_: ");
        w.cow("Dim", &self.layoutDimOrder_, out);
        out.push_str(", maxDimSizes_: ");
        self.maxDimSizes_.tokens(w, out);
        out.push_str(", indirection: ");
        self.indirection.tokens(w, out);
        out.push_str(", startAddressCoreCorelet_: AddrFold::baked(");
        f.folds.tokens(w, out);
        out.push_str(", ");
        f.law.tokens(w, out);
        out.push_str("), backGapCore_: ");
        self.backGapCore_.tokens(w, out);
        out.push_str(", coordinates_: ");
        self.coordinates_.tokens(w, out);
        out.push_str(", blocks: ");
        self.blocks.tokens(w, out);
        out.push_str(" }");
    }
}

/// The blocks, their stride its number: the type the number is the value of is spelled, and
/// proven, by the tape's dims module ([`AllocNode::block_step`]).
impl Tokens for Blocks {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        out.push_str("Blocks::baked(");
        self.dim.tokens(w, out);
        out.push_str(", ");
        self.stride.tokens(w, out);
        out.push(')');
    }
}

impl Tokens for Dsc {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        let tree = &self.scheduleTree_;
        // A `static`, which every program of this descriptor refers to: one value, not a copy each.
        out.push('&');
        w.shared_static("Dsc", out, |w, e| {
            put!(
                e,
                "Dsc {{ numCoreletsUsed_: {}, space: ",
                self.numCoreletsUsed_
            );
            self.space.tokens(w, e);
            e.push_str(", masking: ");
            self.masking.tokens(w, e);
            e.push_str(", primaryDsInfo_: ");
            self.primaryDsInfo_.tokens(w, e);
            e.push_str(", scheduleTree_: ScheduleTree::baked(");
            tree.folds.tokens(w, e);
            e.push_str(", ");
            w.slice("AllocNode", &tree.nodes, e);
            e.push_str("), labeledDs_: ");
            w.cow("LabeledDs", &self.labeledDs_, e);
            e.push_str(", constantInfo_: ");
            self.constantInfo_.tokens(w, e);
            e.push_str(", computeOp_: ");
            w.cow("ComputeOp", &self.computeOp_, e);
            e.push_str(" }");
        });
    }
}

impl SdscOp {
    /// Its expression, onto `out`, its descriptor's spelled by `dsc` where it falls: a writer that
    /// has spelled the descriptor names the same `static` without spelling it again.
    pub fn tokens_with(
        &self,
        w: &mut TapeWriter,
        out: &mut String,
        dsc: impl FnOnce(&mut TapeWriter, &mut String),
    ) {
        out.push_str("SdscOp { work: ");
        self.work.tokens(w, out);
        out.push_str(", dscs_: NamedDsc { name: Shared::Baked(");
        w.shared("&str", out, |_, e| put!(e, "{:?}", &*self.dscs_.name));
        out.push_str("), dsc: Shared::Baked(");
        dsc(w, out);
        out.push_str(") }, bases: Cow::Borrowed(&[");
        crate::tape::list(&self.bases, w, out);
        out.push_str("]), explore: ");
        self.explore.tokens(w, out);
        out.push_str(" }");
    }
}

impl Tokens for SdscOp {
    fn tokens(&self, w: &mut TapeWriter, out: &mut String) {
        self.tokens_with(w, out, |w, out| self.dscs_.dsc.tokens(w, out));
    }
}
