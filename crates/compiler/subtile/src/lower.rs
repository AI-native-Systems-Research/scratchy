// SPDX-License-Identifier: Apache-2.0
//! `LoweringInput` — flat, topologically-ordered, backend-agnostic
//! description of a solved forward.
//!
//! One [`OpDesc`] per op, each naming its op — THE op vocabulary [`SubOp`], at the [`Arch`]
//! stage — row count, and inputs (either a prior op's output or an external source — a
//! weight/activation/extern). It is deliberately a *plain data* mirror
//! of the macro crate's internal `Fuf` + solver `Assignment`: the
//! macro crate (which alone can see those types) does the trivial
//! structural translation and hands the result to
//! [`crate::subtile_ir::lower_region`], so all the decomposition logic
//! lives in this Mac-testable crate.
//!
//! [`fuse_silu_mul`] is a pre-pass that fuses adjacent `Silu` → `Mul`
//! into [`SubOp::SiluMul`] before lowering — the GPU has only the
//! fused arm, so fusion must happen before scheduling places the pair
//! on workers.

use crate::extent::{DimId, Dims, Extent};
use crate::subtile_ir::{Arch, EwKind, NeoX, OpStage, RopeForm, SourceShape, SubOp};
/// The facts a [`Scheme`] and a kernel [`Row`] are stated in, for a target's row tables.
pub use scratchy_tensors::stored as facts;
pub use scratchy_tensors::stored::{BlockLaw, Row, Scheme};

/// One input edge of an op: a prior op's output, or an external source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputRef {
    /// Output of op `ops[idx]` (must be `< this op's index`).
    Op(usize),
    /// External source `sources[idx]` — a weight, activation, or extern.
    Ext(usize),
}

/// ⭐ HOW A GEMM'S WEIGHT IS STORED: THE [`Scheme`] ITS STORAGE STATES, AT THE GEMM'S `(n, k)`.
///
/// Minted only by [`GemmWeight::mint`], the one place the scheme's shape law (each counted side
/// of a block divides the axis it tiles) is checked; nothing downstream re-checks it. A qmv
/// indexes `scales[n][k / group]`, so a `k` that is no whole number of groups would read the next
/// row's scales and produce fluent, wrong output rather than fault.
///
/// It names no format. A target computes the schemes its kernel rows accept
/// ([`scratchy_tensors::stored::Row`]); a pass reads the fact it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmWeight {
    scheme: Scheme,
}

impl GemmWeight {
    /// A dense weight: tiles any shape.
    pub const DENSE: Self = Self {
        scheme: Scheme::DENSE,
    };

    /// A weight of `n` rows and `k` columns stored at `scheme`; `Err` where a block of it does
    /// not tile the axis it covers.
    pub fn mint(scheme: Scheme, n: u32, k: u32) -> Result<Self, BlockLaw> {
        scheme.tiles(n, k)?;
        Ok(Self { scheme })
    }

    pub const fn scheme(&self) -> &Scheme {
        &self.scheme
    }
}

/// Schemes and kernel rows the passes' tests run on, stated as `schemes.json` states them.
#[cfg(test)]
pub(crate) mod test_schemes {
    use scratchy_tensors::stored::{
        ActQuant, ActScale, Axis, Block, BlockRow, CodesElem, CodesRow, Extent, Number, Row,
        ScaleElem, Scheme,
    };

    /// `mlx-affine` at `bits` and `group`: `u{bits}` codes in `u32` words, a scale and an offset
    /// per `[1, group]`.
    pub(crate) const fn affine(bits: u8, group: u32) -> Scheme {
        let block = Some(Block {
            elem: ScaleElem::Checkpoint,
            block: [Extent::Count(1), Extent::Count(group)],
        });
        Scheme {
            codes: CodesElem::Stated {
                elem: Number::Uint(bits),
                word: Number::Uint(32),
            },
            scale: block,
            offset: block,
            act: None,
        }
    }

    /// `fp8-per-channel-dynamic`: `e4m3` codes, a scale per `[1, K]`, the activation quantized per
    /// `[1, K]` at forward time.
    pub(crate) const FP8: Scheme = Scheme {
        codes: CodesElem::Stated {
            elem: E4M3,
            word: E4M3,
        },
        scale: Some(Block {
            elem: ScaleElem::Checkpoint,
            block: [Extent::Count(1), Extent::Whole(Axis::K)],
        }),
        offset: None,
        act: Some(ActQuant {
            elem: E4M3,
            block: [Extent::Count(1), Extent::Whole(Axis::K)],
            scale: ActScale::Computed,
        }),
    };

    const E4M3: Number = Number::Float {
        signed: true,
        exp: 4,
        man: 3,
    };

    /// A row computing [`FP8`].
    pub(crate) const FP8_ROW: Row = Row {
        codes: CodesRow::Stated {
            elem: &[E4M3],
            word: E4M3,
        },
        scale: Some(BlockRow {
            elem: ScaleElem::Checkpoint,
            block: [&[Extent::Count(1)], &[Extent::Whole(Axis::K)]],
        }),
        offset: None,
        act: FP8.act,
    };

    /// A row computing [`affine`] at 4 bits and a group of 64.
    pub(crate) const AFFINE_B4_G64: Row = {
        const BLOCK: BlockRow = BlockRow {
            elem: ScaleElem::Checkpoint,
            block: [&[Extent::Count(1)], &[Extent::Count(64)]],
        };
        Row {
            codes: CodesRow::Stated {
                elem: &[Number::Uint(4)],
                word: Number::Uint(32),
            },
            scale: Some(BLOCK),
            offset: Some(BLOCK),
            act: None,
        }
    };
}

/// Bits per packed weight element. Minted only for widths a kernel family exists for,
/// so a checkpoint declaring an unsupported width is refused at lowering rather than
/// unpacked with the wrong stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct QuantBits(u32);

impl QuantBits {
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Elements of K sharing one scale/bias pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupSize(u32);

impl GroupSize {
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// An MoE expert bundle's storage, AS THE CHECKPOINT DECLARES IT: its [`scratchy_tensors::Codes`]
/// (format, group and code width — one of a storage format's own combinations).
///
/// ⚠️ NOT a minted [`GemmWeight`]: nothing checks the group against the projection's `k` or the width
/// against a kernel family. The expert kernels take the declared storage verbatim, as they always
/// have; minting would refuse configs that bake today.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertQuant {
    codes: scratchy_tensors::Codes,
}

impl ExpertQuant {
    /// A bank stored as `codes`.
    pub const fn of(codes: scratchy_tensors::Codes) -> Self {
        Self { codes }
    }

    pub const fn codes(self) -> scratchy_tensors::Codes {
        self.codes
    }

    pub const fn group(self) -> GroupSize {
        GroupSize(self.codes.group())
    }

    pub const fn bits(self) -> QuantBits {
        QuantBits(self.codes.bits())
    }
}

/// How a [`SubOp::ExpertMatmul`]'s expert bank is stored — [`GemmWeight`]'s counterpart for an
/// expert bundle, AS A TYPE, so a target matches it exhaustively and never reads a dense bank as
/// a quantized one (or the reverse).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertWeight {
    /// Dense bf16 experts, the checkpoint's own tensors. `inputs` = `[rows, routing, bundle]`:
    /// no scale operand.
    Dense,
    /// MLX packed experts, as the checkpoint declares them: its [`ExpertQuant`] codes, MLX-affine
    /// or MXFP4.
    Affine(ExpertQuant),
    /// compressed-tensors fp8-dynamic experts (an fp8 gemm's counterpart): each
    /// expert's per-channel fp8 weight and its `weight_scale`. `inputs` = `[rows, routing, bundle,
    /// scale]`, the scale bound as an affine bank's.
    Fp8Dynamic,
}

/// An op as the front end states it: THE op vocabulary [`SubOp`] at its [`Arch`] stage, before
/// [`crate::subtile_ir::lower_region`] binds the KV-cache witnesses.
pub type ArchOp = SubOp<NeoX, Arch>;

/// The learned constant an op's output carries on top of the input-dependent
/// part — what a per-vector-norm KV codec must remove from a cached K/V before
/// quantizing, or the constant's norm sets its error instead of the signal's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdditiveOffset {
    /// None: a projection, or a norm (which rescales per token, adding nothing).
    Absent,
    /// The op adds its bias source (operand 1) to operand 0.
    Bias,
    /// A view: operand 0's offset, unchanged.
    OfOperand0,
}

impl<F: RopeForm, S: OpStage> SubOp<F, S> {
    /// This op's [`AdditiveOffset`], or `None` for an op a cached K/V is never
    /// produced by. Exhaustive: a new op states its rule before it compiles.
    pub fn additive_offset(&self) -> Option<AdditiveOffset> {
        use SubOp as O;
        match self {
            O::MatmulTile { .. }
            | O::SumReduce { .. }
            | O::RmsNorm { .. }
            | O::RmsNormApply { .. }
            | O::RmsNormUnit { .. } => Some(AdditiveOffset::Absent),
            O::Elementwise(EwKind::BiasAdd) => Some(AdditiveOffset::Bias),
            // A float8 quantize carries its operand's offset: it rounds the values it is given.
            O::Reshape { .. } | O::KvQuantize { .. } => Some(AdditiveOffset::OfOperand0),
            O::Elementwise(
                EwKind::Silu
                | EwKind::Gelu
                | EwKind::Mul
                | EwKind::Add
                | EwKind::QuickGelu
                | EwKind::GeluErf
                | EwKind::Relu2
                | EwKind::Sub,
            )
            | O::RmsNormReduce { .. }
            | O::TanhSoftCap { .. }
            | O::ScalarWeightMul
            | O::GateSplit { .. }
            | O::GateApply
            | O::Concat { .. }
            | O::GateScale
            | O::LoadRows { .. }
            | O::EmbeddingGather { .. }
            | O::VisionRope
            | O::VarlenAttention { .. }
            | O::EncoderAttn { .. }
            | O::GatedDeltaNet
            | O::Mamba2 { .. }
            | O::CaptureHidden { .. }
            | O::DraftConv { .. }
            | O::DraftAttention { .. }
            | O::DraftContextKv { .. }
            | O::DraftWindowStore
            | O::DraftWindowLoad
            | O::DraftSelect
            | expansion_ops!()
            | O::ScalarMul { .. }
            | O::SiluMul
            | O::Mean
            | O::SliceCols { .. }
            | O::MlaRopeQ { .. }
            | O::MlaAppend { .. }
            | O::HeadMatmul { .. }
            | O::MlaAttend { .. }
            | O::AllReduce
            | O::AllGather { .. }
            | O::ReduceScatter { .. }
            | O::RopeRotate { .. }
            | O::RopeAppend { .. }
            | O::KvAppend { .. }
            | O::AttnDecode { .. }
            | O::Sample { .. }
            | O::EmbedRowGather { .. }
            | O::ChainStage { .. } => None,
        }
    }
}

/// The projection (its op index) whose bias the KV operand produced by `ops[op]` carries, or
/// `None` if it carries none: views are followed back to the producer, which
/// [`SubOp::additive_offset`] decides. `Err` names a producer with no rule, or a bias on something
/// not a projection.
pub fn kv_operand_bias(ops: &[OpDesc], op: usize) -> Result<Option<usize>, String> {
    let source = || match ops[op].inputs.first() {
        Some(InputRef::Op(s)) => Ok(*s),
        _ => Err(format!(
            "op {op} ({:?}): operand 0 is not an op",
            ops[op].op
        )),
    };
    match ops[op].op.additive_offset() {
        Some(AdditiveOffset::Absent) => Ok(None),
        Some(AdditiveOffset::OfOperand0) => kv_operand_bias(ops, source()?),
        Some(AdditiveOffset::Bias) => match ops[source()?].op {
            SubOp::MatmulTile { .. } => Ok(Some(source()?)),
            other => Err(format!("op {op}: a KV bias on {other:?}, not a projection")),
        },
        None => Err(format!(
            "op {op} ({:?}) feeds a KV writer but has no additive-offset rule",
            ops[op].op
        )),
    }
}

#[cfg(test)]
mod additive_offset_tests {
    use super::{AdditiveOffset, ArchOp, GemmWeight};
    use crate::subtile_ir::{EwKind, GainConvention, RowScale, SubOp};

    /// Every producer a KV writer's operand has across the arches: Qwen2's
    /// `bias_add(gemm)` carries the bias — marked `Absent` — while projections and the qk-norms
    /// (Qwen3, Gemma) add nothing, and a per-head view carries its source's.
    #[test]
    fn kv_operand_producers_declare_their_offset() {
        let gemm: ArchOp = SubOp::MatmulTile {
            n: 512,
            weight: GemmWeight::DENSE,
        };
        let bias: ArchOp = SubOp::Elementwise(EwKind::BiasAdd);
        assert_eq!(bias.additive_offset(), Some(AdditiveOffset::Bias));
        for centered in [
            gemm,
            SubOp::RmsNorm {
                eps: 1e-6,
                gain: GainConvention::Scale,
            },
            SubOp::RmsNormUnit { eps: 1e-6 },
        ] {
            assert_eq!(centered.additive_offset(), Some(AdditiveOffset::Absent));
        }
        let view: ArchOp = SubOp::Reshape {
            rows: RowScale::Times(std::num::NonZeroU32::new(4).unwrap()),
            cols: 128,
        };
        assert_eq!(view.additive_offset(), Some(AdditiveOffset::OfOperand0));
        let add: ArchOp = SubOp::Elementwise(EwKind::Add);
        assert_eq!(add.additive_offset(), None);
    }
}

/// One op in the forward.
#[derive(Clone, Debug)]
pub struct OpDesc {
    pub op: ArchOp,
    /// Row count (M), with its dim; decode is 1.
    pub m: Extent,
    pub inputs: Vec<InputRef>,
    /// The dim of the op's output width ([`SubOp::out_cols_extent`]).
    pub cols: ColsDim,
}

/// Whose word the dim of an op's output width is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColsDim {
    /// The registry's: the width is an operand's, or one the compiler fixes.
    Derived,
    /// The op carries its width, and the number it carries is a literal.
    Lit,
    /// The op carries its width, the value of this dim.
    Of(DimId),
}

impl OpDesc {
    /// An op whose extents are literals: `m` rows, and the width it carries (if it carries one) a
    /// literal too.
    pub fn literal(op: ArchOp, m: u32, inputs: Vec<InputRef>) -> Self {
        Self {
            op,
            m: Extent::lit(m),
            inputs,
            cols: if op.carries_cols() {
                ColsDim::Lit
            } else {
                ColsDim::Derived
            },
        }
    }
}

/// A whole forward, ready to lower.
#[derive(Clone, Debug)]
pub struct LoweringInput {
    /// External tensors (weights / activations / externs), indexed by
    /// `InputRef::Ext` and by `SourceId` in the produced graph.
    pub sources: Vec<SourceShape>,
    /// The dims every extent of `sources` and `ops` names, each held once; the lowered graph's
    /// table starts as this one.
    pub dims: Dims,
    /// Ops in topological order; op `i` may reference ops `< i`.
    pub ops: Vec<OpDesc>,
    /// Which op's output is the forward's result.
    pub result: usize,
    /// The op whose output the forward exports as its hidden state, when it names one
    /// (`export_hidden`): an MTP drafter's next draft reads its projection, not its final norm.
    pub exported: Option<usize>,
}

impl LoweringInput {
    /// The op whose output is every row's final hidden state: the one the forward exports, else
    /// the one the result's vocabulary projection reads, when the forward ends with one (under a
    /// logit epilogue — Gemma's softcap — too).
    pub fn hidden(&self) -> Option<usize> {
        if let Some(e) = self.exported {
            return Some(e);
        }
        let mut at = self.result;
        loop {
            let od = &self.ops[at];
            match (od.op, od.inputs.first()) {
                (SubOp::MatmulTile { .. } | SubOp::AllRowsMatmul, Some(&InputRef::Op(j))) => {
                    return Some(j);
                }
                (SubOp::TanhSoftCap { .. }, Some(&InputRef::Op(j))) => at = j,
                _ => return None,
            }
        }
    }

    /// The source the result's vocabulary projection contracts against — its `[hidden, vocab]`
    /// table — when the forward ends with an arity-2 projection under single-input logit
    /// epilogues (a scale, Gemma's softcap): the tail the device draw's mints admit.
    pub fn vocab_table(&self) -> Option<usize> {
        let mut at = self.result;
        loop {
            let od = &self.ops[at];
            match (od.op, od.inputs.as_slice()) {
                (SubOp::MatmulTile { .. }, &[_, InputRef::Ext(w)]) => return Some(w),
                (SubOp::ScalarMul { .. } | SubOp::TanhSoftCap { .. }, &[InputRef::Op(j)]) => at = j,
                _ => return None,
            }
        }
    }
}

// ── Silu + Mul → SiluMul fusion ─────────────────────────────────────

/// Fuse each adjacent `Silu` → `Mul(silu, up)` into one
/// [`SubOp::SiluMul`] (SwiGLU). The GPU has only a *fused* `silu_mul`
/// arm (no standalone silu), and fusion must happen **before scheduling**
/// so the pair lands on one worker — the serializer otherwise rejects a
/// standalone `Silu`. A `Silu` is fused only when its output feeds exactly
/// one consumer (that `Mul`) and is not the forward result; everything else
/// is left untouched. Bit-exact: `SiluMul` computes `silu(gate) * up`,
/// identical to the two separate ops, so `eval_dag` is unchanged.
///
/// `Mul` is commutative, so the `Silu`-producing operand becomes `gate` and
/// the other becomes `up` regardless of input order. Op references are
/// re-indexed after the dropped `Silu`s are removed.
pub fn fuse_silu_mul(input: &LoweringInput) -> LoweringInput {
    use std::collections::HashMap;
    let n = input.ops.len();

    // Count consumers of each op output (op inputs across the forward + the
    // result) so a multiply-consumed `Silu` is never duplicated by fusion.
    let mut uses = vec![0u32; n];
    for od in &input.ops {
        for r in &od.inputs {
            if let InputRef::Op(j) = r {
                uses[*j] += 1;
            }
        }
    }
    uses[input.result] += 1;

    // Decide fusions: mul index → (silu index, gate ref, up ref).
    let is_silu = |i: usize| matches!(input.ops[i].op, SubOp::Elementwise(EwKind::Silu));
    let mut fuse_at: HashMap<usize, (usize, InputRef, InputRef)> = HashMap::new();
    let mut dropped = vec![false; n];
    for (j, od) in input.ops.iter().enumerate() {
        if !matches!(od.op, SubOp::Elementwise(EwKind::Mul)) || od.inputs.len() != 2 {
            continue;
        }
        // A fusable operand is a single-use, non-result `Silu` output.
        let fusable = |r: InputRef, dropped: &[bool]| -> Option<usize> {
            if let InputRef::Op(i) = r
                && is_silu(i)
                && uses[i] == 1
                && input.result != i
                && !dropped[i]
            {
                return Some(i);
            }
            None
        };
        let (a, b) = (od.inputs[0], od.inputs[1]);
        let pick = fusable(a, &dropped)
            .map(|si| (si, b))
            .or_else(|| fusable(b, &dropped).map(|si| (si, a)));
        if let Some((si, up)) = pick {
            let gate = input.ops[si].inputs[0];
            fuse_at.insert(j, (si, gate, up));
            dropped[si] = true;
        }
    }
    if fuse_at.is_empty() {
        return input.clone();
    }

    // Old op index → new index, with the dropped `Silu`s removed.
    let mut new_idx = vec![usize::MAX; n];
    let mut next = 0usize;
    for (i, d) in dropped.iter().enumerate() {
        if !d {
            new_idx[i] = next;
            next += 1;
        }
    }
    let remap = |r: InputRef| -> InputRef {
        match r {
            InputRef::Op(j) => {
                debug_assert_ne!(
                    new_idx[j],
                    usize::MAX,
                    "ref to a dropped Silu survived fusion"
                );
                InputRef::Op(new_idx[j])
            }
            InputRef::Ext(e) => InputRef::Ext(e),
        }
    };

    let mut ops: Vec<OpDesc> = Vec::with_capacity(next);
    for (i, od) in input.ops.iter().enumerate() {
        if dropped[i] {
            continue;
        }
        if let Some((_, gate, up)) = fuse_at.get(&i) {
            ops.push(OpDesc {
                op: SubOp::SiluMul,
                m: od.m,
                inputs: vec![remap(*gate), remap(*up)],
                cols: ColsDim::Derived,
            });
        } else {
            ops.push(OpDesc {
                op: od.op,
                m: od.m,
                inputs: od.inputs.iter().map(|r| remap(*r)).collect(),
                cols: od.cols,
            });
        }
    }
    LoweringInput {
        sources: input.sources.clone(),
        dims: input.dims.clone(),
        ops,
        result: new_idx[input.result],
        exported: input.exported.map(|e| new_idx[e]),
    }
}
