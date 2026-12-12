// SPDX-License-Identifier: Apache-2.0
//! Metal's step records — the rows [`lower_subtile_tape_to_metal`] lowers.
//!
//! One [`MetalStep`] per command-emitting step, one variant per kind metal lowers, every field
//! typed: an arena slot cannot stand where a layer goes, nor a head count where a width goes.
//! [`StepRow::Loop`] rolls the rows after it into a layer loop.
//!
//! [`lower_subtile_tape_to_metal`]: super::lowering::lower_subtile_tape_to_metal

pub use super::ids::{
    AffineBits, AffineGroupSize, ArenaSlotIdx, BodyLen, HiddenSize, IntermediateSize, KDim,
    LayerId, LayerStride, LoopIters, NDim, NumExperts, QmvBatchLimit, RowsDivisor, RowsPerToken,
    SourceIx, TopK,
};
pub use scratchy_ir::{BiasStorage, KvOffset, KvOffsets};
use scratchy_subtile::handoff::WeightKind;
/// A KV writer's geometry class on hybrid sliding/global arches is its layer's [`AttnMask`]
/// (`Causal` takes the `GLOBAL_*` consts, `SlidingWindow` the base ones; on uniform arches the two
/// are equal), and a rope pairs a head's lanes as its [`RopeFormTag`] says — the tape's own types.
pub use scratchy_subtile::subtile_ir::{
    AttnMask, ExpertBundle, ExpertProj, GatedAct, KvOperand, RopeFormTag, RouterBundle, UngatedAct,
};

pub use super::lowered::ActivationWidth;

use super::ids::ArenaSlotIdx as Slot;
use super::lowered::{Fence, RuntimeGate};

/// Where a KV writer puts the step's new K and V rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvWrite {
    /// The paged pool.
    Pool,
    /// The pool, and the KV codec's packed store: the codec's encodes of the rows, folded into the
    /// writer (`MetalFusion::KvEncoded`).
    PoolAndPacked,
    /// Nothing: the step ropes its query alone (a model that appends no K/V of its own — a drafter
    /// reading its target's KV). Its K/V operands are the query's slot, unread.
    None,
}

/// An `f32` field compared by bit pattern: two rows are equal iff they bake the same constant.
macro_rules! f32_bits {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name(f32);
        impl $name {
            #[doc = concat!("The [`", stringify!($name), "`] `v`.")]
            pub const fn new(v: f32) -> Self {
                Self(v)
            }
            /// The value it holds.
            pub const fn get(self) -> f32 {
                self.0
            }
        }
        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                self.0.to_bits() == other.0.to_bits()
            }
        }
        impl Eq for $name {}
    )*};
}

f32_bits!(
    /// A norm's gain offset: `rmsnorm(x, w + offset)` (Gemma's zero-centred `1.0`).
    GainOffset,
    /// A scalar multiplier: `x * scale` (granite's embedding and logit scaling).
    Scale,
    /// A norm's epsilon.
    Eps,
);

/// A region of the MoE op scratch — where a value the tape keeps off the arena lives
/// (`op_abi::moe_write`). Where each region sits is the bake's: it depends on the bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRegion {
    RouterNormed,
    RouterLogits,
    SortedExperts,
    TopKIndices,
    TopKScores,
    /// The token rows sorted by expert (grouped bakes only).
    SortedRows,
    ExpertGate,
    ExpertUp,
    ExpertDown,
}

/// The scores a MoE softmax normalizes: every expert's, or the chosen top-k's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeScores {
    Router,
    TopK,
}

/// Where a MoE step's operand rows are: the arena's token rows (read through the expert sort
/// when a bake groups), or a scratch region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRows {
    Tokens(Slot),
    /// The token rows a norm the step absorbed reads (`MetalFusion::NormedQmv`): the step
    /// normalizes each as it loads it. One row, gathered.
    Normed(Slot, RowNorm),
    Scratch(MoeRegion),
}

/// Whether a router normalizes its input into the scratch first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterInput {
    PreNormed,
    Raw,
}

/// A MoE block's geometry, carried by each of its steps: the scratch layout every step binds
/// is a function of it and the bake's bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeBlock {
    pub experts: NumExperts,
    pub top_k: TopK,
    pub inter: IntermediateSize,
    /// The experts' input and output width — the model's hidden size, or a latent MoE's narrower
    /// expert space.
    pub hidden: HiddenSize,
    /// The width of the rows the router reads (the model's hidden size, latent MoE or not).
    pub router_in: HiddenSize,
    pub router: RouterBundle,
    pub bundle: ExpertBundle,
    pub input: RouterInput,
    /// The experts' packed storage, as the block's projection steps lower it: what decides
    /// whether a grouped bake's expert GEMMs run W4A8 (every step of the block must agree).
    pub quant: ExpertQuant,
}

/// An expert bank's storage (its format — which dequant its kernels run — and group, as the
/// bank's [`scratchy_tensors::Codes`] states them) and each projection's code width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertQuant {
    pub codes: scratchy_tensors::Codes,
    pub widths: ExpertWidths,
}

/// The code width each expert projection lowers at — apart when the quantization declares the
/// roles apart (a mixed-width bank). An ungated bank has no gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertWidths {
    pub gate: Option<AffineBits>,
    pub up: AffineBits,
    pub down: AffineBits,
}

impl ExpertWidths {
    /// The one width every projection the bank has shares, if they do.
    pub fn uniform(self) -> Option<AffineBits> {
        (self.gate.is_none_or(|g| g == self.up) && self.up == self.down).then_some(self.up)
    }
}

/// An expert projection's packed width: the MoE op's own (one width for all three
/// projections), or the width the model's quantization declares for this projection.
///
/// ⚠️ THE TWO NEVER COMPARE EQUAL, and that is the baseline's roll behaviour: the rolled and
/// unrolled layouts carry declared widths, a peeled candidate the op's (`MoeBits`), so a peeled
/// Qwen-MoE roll never proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertWidth {
    OpUniform(AffineBits),
    Declared(AffineBits),
}

impl ExpertWidth {
    pub fn bits(self) -> AffineBits {
        match self {
            Self::OpUniform(b) | Self::Declared(b) => b,
        }
    }
}

/// The runtime index buffer an `EmbeddingGather` permutes rows by (Qwen2.5-VL windowing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherIndices {
    /// `vision_window_index`: natural order into window order.
    WindowIndex,
    /// `vision_reverse_indices`: back to natural order.
    ReverseIndices,
}

/// The segment boundaries a `VarlenAttention` attends within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuSeqlens {
    /// The step's per-sequence (per-image) `cu_seqlens_q`.
    Batch,
    /// Qwen2.5-VL full-attention layers: per-image boundaries.
    VisionFull,
    /// Qwen2.5-VL windowed layers: per-window boundaries.
    VisionWindow,
}

/// The elementwise activation a [`MetalStep::Activation`] applies (`activation.metal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryAct {
    /// GELU, tanh approximation.
    GeluTanh,
    /// GELU, exact erf form.
    GeluErf,
    /// `x · σ(1.702x)`.
    QuickGelu,
    /// `relu(x)²`.
    Relu2,
}

/// One command-emitting step. Slot operands are arena colours; `LayerId` is the step's own layer
/// (a rolled body's rows name iteration 0's); an [`ActivationWidth`] is the width of the rows the
/// step writes. Field order per kind: inputs, outputs, layer, shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalStep {
    /// `(out, width)`: token embedding into the hidden.
    Embed(Slot, ActivationWidth),
    /// `(out, group_size, bits, width)`: MLX-affine quantized token embedding.
    AffineEmbed(Slot, AffineGroupSize, AffineBits, ActivationWidth),
    /// `(slot)`: projected vision rows spliced into the embedded hidden, in place.
    SpliceMmEmbeds(Slot),
    /// `(in, out, rows_mult, rows_div)`: a view — no kernel runs; later rows see
    /// `num_tokens / rows_div` rows.
    Reshape(Slot, Slot, RowsPerToken, RowsDivisor),
    /// `(in, out, layer, width, rows_per_token)`.
    RmsNorm(Slot, Slot, LayerId, HiddenSize, RowsPerToken),
    /// `(in, out, layer, offset, width, rows_per_token)`: `rmsnorm(x, w + offset)`.
    ScalarOffsetRmsNorm(Slot, Slot, LayerId, GainOffset, HiddenSize, RowsPerToken),
    /// `(in, out, width, rows_per_token)`: unit-gain RMSNorm.
    RmsNormUnit(Slot, Slot, HiddenSize, RowsPerToken),
    /// `(in, out, layer, width)`: centred (mean-subtracted) RMSNorm.
    MeanSubRmsNorm(Slot, Slot, LayerId, ActivationWidth),
    /// `(in, out, layer, width)`: LayerNorm with bias.
    MeanSubRmsNormBiasAdd(Slot, Slot, LayerId, ActivationWidth),
    /// `(delta, residual, layer, width, rows_per_token)`: `residual += delta`, then
    /// `delta = rmsnorm(residual)`.
    FusedAddRmsNorm(Slot, Slot, LayerId, HiddenSize, RowsPerToken),
    /// `(delta, residual, layer, offset)`: [`MetalStep::FusedAddRmsNorm`] with a gain offset.
    FusedAddRmsNormWithOffset(Slot, Slot, LayerId, GainOffset),
    /// `(delta, residual, out, layer, width)`: `out = (rmsnorm(delta) + residual) * layer_scalar`.
    NormAddScalarMul(Slot, Slot, Slot, LayerId, HiddenSize),
    /// `(delta, residual, out, norm, width)`: `out = rmsnorm(delta) + residual`.
    NormAdd(Slot, Slot, Slot, RowNorm, HiddenSize),
    /// `(in, out, layer)`: multiply by the layer's loaded scalar.
    ScalarWeightMul(Slot, Slot, LayerId),
    /// `(in, out, scale, width)`.
    ScalarMul(Slot, Slot, Scale, ActivationWidth),
    /// `(in, out, layer, n, k)`: dense GEMM.
    Gemm(Slot, Slot, LayerId, NDim, KDim),
    /// MLX-affine GEMM.
    AffineQmm(AffineMatmul),
    /// `(in, out, layer, n, storage)`: row-broadcast projection bias.
    MetalBiasAdd(Slot, Slot, LayerId, NDim, BiasStorage),
    /// `(in, out, layer)`: dense fused gate/up GEMM + `silu(gate) * up`.
    FusedGateUpSiluMul(Slot, Slot, LayerId),
    /// `(in, out, layer)`: dense fused gate/up GEMM + `gelu(gate) * up`.
    FusedGateUpGeluMul(Slot, Slot, LayerId),
    /// `(gate, act)`: one row's MLX-affine gate and up matvecs and `act(gate) * up`, written to
    /// the gate matmul's output. The up projection has the gate's shape; its weight is the step's
    /// second linear site.
    AffineGatedQmv(AffineMatmul, GatedAct),
    /// `(gate, up, out, width)`: `silu(gate) * up`.
    SiluMul(Slot, Slot, Slot, IntermediateSize),
    /// `(gate, up, out)`: `gelu(gate) * up`.
    GeluMul(Slot, Slot, Slot),
    /// `(in, out, width, act)`: an elementwise activation.
    Activation(Slot, Slot, ActivationWidth, UnaryAct),
    /// `(in, out, width)`: final logit softcap.
    TanhSoftCap(Slot, Slot, ActivationWidth),
    /// `(in, out, op, width)`: a row-wise op of the result's logit tail, over the sampled rows'
    /// logits at the front of the buffer.
    SampledLogits(Slot, Slot, LogitOp, ActivationWidth),
    /// `(delta, residual, width)`: `residual += delta`.
    Add(Slot, Slot, ActivationWidth),
    /// `(q, k, v, q_out, k_out, v_out, layer, pairing, class, kv_offsets, write)`: rope + paged KV
    /// write.
    RopeAppend(
        Slot,
        Slot,
        Slot,
        Slot,
        Slot,
        Slot,
        LayerId,
        RopeFormTag,
        AttnMask,
        KvOffsets,
        KvWrite,
    ),
    /// `(q, k, v, q_out, k_out, v_out, layer, pairing, class, write)`: [`MetalStep::RopeAppend`]
    /// with the per-head q/k norms and the v unit norm folded in; in-slots are the raw projections.
    RopeAppendNormed(
        Slot,
        Slot,
        Slot,
        Slot,
        Slot,
        Slot,
        LayerId,
        RopeFormTag,
        AttnMask,
        KvWrite,
    ),
    /// `(k, v, layer, class, offsets, write)`: paged KV write of the un-rotated projections
    /// (and, coded, their encode into the packed store).
    KvAppend(Slot, Slot, LayerId, AttnMask, KvOffsets, KvWrite),
    /// `(q, out, layer, pairing)`: decode attention over the paged cache.
    AttentionViaCache(Slot, Slot, LayerId, RopeFormTag),
    /// `(q, out, layer, pairing)`: sliding-window decode attention.
    SlidingAttentionViaCache(Slot, Slot, LayerId, RopeFormTag),
    /// `(q, out, layer, pairing)`: prefill attention over the paged cache.
    AttentionPrefillPaged(Slot, Slot, LayerId, RopeFormTag),
    /// `(q, out, layer, pairing)`: sliding-window prefill attention.
    SlidingAttentionPrefillPaged(Slot, Slot, LayerId, RopeFormTag),
    /// `(q, k, v, out)`: bidirectional encoder attention.
    EncoderAttention(Slot, Slot, Slot, Slot),
    /// `(q, k, v, out, segments)`: vision variable-length attention.
    VarlenAttention(Slot, Slot, Slot, Slot, CuSeqlens),
    /// `(q, k, q_out, k_out)`: vision 2-D rope.
    VisionRope(Slot, Slot, Slot, Slot),
    /// `(out, source)`: the host-staged rows of `source` (vision pixels, vision position
    /// embeddings, a target model's hidden states).
    LoadRows(Slot, scratchy_ir::RowsExtern),
    /// `(in, out, indices, width)`: row permutation by a runtime index buffer.
    EmbeddingGather(Slot, Slot, GatherIndices, ActivationWidth),
    /// `(qg, q, gate)`: split the doubled q projection into query and gate.
    GateSplit(Slot, Slot, Slot),
    /// `(attn, gate, out)`: `attn * sigmoid(gate)`.
    GateApply(Slot, Slot, Slot),
    /// `(a, b, out, width)`: `out[t] = a[t] ++ b[t]`, each operand `width` wide.
    Concat(Slot, Slot, Slot, ActivationWidth),
    /// `(routed, shared, gate, out)`: `routed + shared * sigmoid(gate)`.
    GateScale(Slot, Slot, Slot, Slot),
    /// `(in, slot)`: `in`'s rows copied into their block of the rows a drafter reads of its
    /// target (Splash `QwenTarget::addCapture`).
    CaptureHidden(Slot, CaptureSlot),
    /// One stage of a DFlash2 drafter's dynamic convolution (Splash `draft_conv`).
    DraftConv(DraftConv),
    /// `(qkv, out, layer)`: a DFlash2 drafter's attention over its ring and its block (Splash
    /// `draft_attention_qkv`, `_split`, `_reduce`, `_reorder`).
    DraftAttention(Slot, Slot, LayerId),
    /// `(kv, layer)`: a DFlash2 drafter's context commit into its ring (Splash
    /// `draft_context_kv_commit` on a cycle's verify rows, `prefill_draft_context_kv` on a
    /// prompt's).
    DraftContextKv(Slot, LayerId),
    /// `context`: a DFlash2 drafter's commit of its context rows into its lanes' context
    /// windows, 4-bit (Splash `prefill_draft_context_store`): a cycle's retained rows, a
    /// prompt's every row.
    DraftWindowStore(Slot),
    /// `context`: a ring rebuild's context rows out of its lanes' windows, written over
    /// `context` (Splash `prefill_draft_context_load`).
    DraftWindowLoad(Slot),
    /// `(logits, selector)`: a DFlash2 drafter's proposals and verify rows (Splash
    /// `draft_select_top16_sharded`, `_edges`, `_dflash`, `draft_verify_rows`).
    DraftSelect(Slot, Slot),
    /// `(qkv, z, a, b, out, layer)`: Gated-DeltaNet linear attention.
    GatedDeltaNet(Slot, Slot, Slot, Slot, Slot, LayerId),
    /// `(zxbcdt, out, layer)`: Mamba-2 selective state-space mixer over the whole in-projection.
    Mamba2(Slot, Slot, LayerId),
    /// `(in, out, offset, in_width, width)`: each `in_width`-wide row's column window
    /// `in[t][offset .. offset + width]`.
    SliceCols(Slot, Slot, ColOffset, ActivationWidth, ActivationWidth),
    /// `(q, out, mla)`: multi-head latent attention's query rotation, each head's rope part
    /// rotated at its row's position, into `out`.
    MlaRopeQ(Slot, Slot, Mla),
    /// `(latent, k_pe, out, layer, mla)`: MLA's cache write — the shared rope key rotated into
    /// `out`, and each row's `[latent | rotated key]` written to the layer's paged cache.
    MlaAppend(Slot, Slot, Slot, LayerId, Mla),
    /// A matmul per head ([`HeadMatmul`]).
    HeadMatmul(HeadMatmul),
    /// `(q_latent, q, out, layer, mla)`: MLA's absorbed attention over the layer's paged cache.
    MlaAttend(Slot, Slot, Slot, LayerId, Mla),
    /// One step of a MoE block.
    Moe(MoeBlock, MoeStep),
    /// `(operand, layer, class)`: the layer's cached `operand` rows staged out of its int8 store
    /// into the dense scratch its attention of `class` reads, at the class's geometry. Its site is
    /// the writer's.
    KvStage(KvOperand, LayerId, AttnMask),
    /// `(q, out, layer, pairing, class)`: the decode attention of `class`, read straight off the
    /// int8 store into `out`. Its site is the writer's.
    AttnPackedKv(Slot, Slot, LayerId, RopeFormTag, AttnMask),
    /// One step of the result matmul's sampled rows: each lowers from how its matmul does (its
    /// site is the matmul's).
    SampleRows(SampledMatmul, SampleRowsStep),
    /// A group of row-wise steps over one width as one command (`MetalFusion::RowProgram`).
    RowProgram(Box<RowProgram>),
    /// A one-row step's decode attention that runs its KV writer (`MetalFusion::RopedAttention`).
    RopedAttention(Box<RopedAttention>),
    /// An MLA attention in its un-absorbed form (`MetalFusion::UnabsorbedMla`).
    MlaUnabsorbed(Box<MlaUnabsorbed>),
}

/// A multi-head latent attention's geometry: the model facts' own value.
pub use scratchy_ir::model_facts::Mla;

/// A column window's first column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColOffset(u32);

impl ColOffset {
    /// The window starting at column `v`.
    pub const fn new(v: u32) -> Self {
        Self(v)
    }

    /// Its first column.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// How a per-head matmul's weight blocks are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadWeight {
    /// Dense rows in the activation dtype.
    Dense,
    /// MLX-affine rows packed `bits` wide in groups of `group_size`.
    Affine {
        group_size: AffineGroupSize,
        bits: AffineBits,
    },
}

/// A matmul per head: head `h` of `input` (the first `k` lanes of each of its `heads` equal
/// parts) times the layer's weight block `h` (`n / heads` rows of `k`), into head `h`'s
/// `n / heads` lanes of `output`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadMatmul {
    pub input: Slot,
    pub output: Slot,
    pub layer: LayerId,
    pub heads: super::ids::NumQHeads,
    pub lanes: HeadLanes,
    pub n: NDim,
    pub weight: HeadWeight,
}

/// A head's part of a per-head matmul's input row: its `stride` lanes, the first `k` of them
/// dotted. Minted only where `0 < k <= stride`, so a head's dot never reads its neighbour's lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadLanes {
    k: KDim,
    stride: super::ids::RowStride,
}

impl HeadLanes {
    /// The lanes of each of `heads` equal parts of a `cols`-wide row, the first `k` dotted; `None`
    /// unless the parts are equal and each holds its `k`.
    pub const fn of(k: u32, cols: u32, heads: u32) -> Option<Self> {
        match heads > 0 && cols.is_multiple_of(heads) && 0 < k && k <= cols / heads {
            true => Some(Self {
                k: KDim::new(k),
                stride: super::ids::RowStride::new(cols / heads),
            }),
            false => None,
        }
    }

    pub const fn k(self) -> KDim {
        self.k
    }

    pub const fn stride(self) -> super::ids::RowStride {
        self.stride
    }
}

/// A captured layer's block of the rows a drafter reads: block `slot` of `slots`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureSlot {
    pub slot: u32,
    pub slots: u32,
}

/// One stage of a DFlash2 drafter's dynamic convolution: `input`'s rows and the rows before them
/// in their block, weighted by the layer's base kernel and the `dynamic` rows, into `output`;
/// the finishing stage adds `residual`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftConv {
    pub input: Slot,
    pub dynamic: Slot,
    pub residual: Option<Slot>,
    pub output: Slot,
    pub layer: LayerId,
}

/// A decode attention and the KV writer it runs: each as it lowers on its own. The row's first
/// `writer_sources` weight sources are the writer's, the rest the attention's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RopedAttention {
    pub writer: MetalStep,
    pub attention: MetalStep,
    pub writer_sources: usize,
}

/// An MLA attention's un-absorbed form: the absorbed attention (its `q_latent` and `q`, into
/// `attended`, over `layer`'s cache) over each sequence's cached prefix alone, and the output
/// unembedding it ends in, of the prefix's attention into the unembedding's buffer. Then the
/// step's own rows: their latents (`latent`, the cache writer's input) decompressed per head into
/// keys, through the query embedding's weight (`keys`, at `embed`), whose rope parts are the
/// writer's rotated keys (`k_pe`), and into values, through the unembedding's weight (`values`);
/// and a dense attention over them at `head`, its softmax continuing the prefix's (from its
/// log-sum-exp), into the unembedding's buffer. The row's weight sources are the unembedding's
/// weight, then the query embedding's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlaUnabsorbed {
    pub q_latent: Slot,
    pub q: Slot,
    pub attended: Slot,
    pub layer: LayerId,
    pub mla: Mla,
    pub latent: Slot,
    pub k_pe: Slot,
    pub unembed: MlaUnembed,
    pub values: super::quantized::QmmN,
    pub keys: super::quantized::QmmN,
    pub head: crate::steel_paged::SteelPagedHead,
    pub embed: LayerId,
}

/// An MLA output unembedding's per-head matmul, its weight's format apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaUnembed {
    pub input: Slot,
    pub output: Slot,
    pub layer: LayerId,
    pub heads: super::ids::NumQHeads,
    pub lanes: HeadLanes,
    pub n: NDim,
}

impl MlaUnabsorbed {
    /// The unembedding of the prefix's attention, as it lowers on its own.
    pub fn unembedding(&self) -> HeadMatmul {
        let MlaUnembed {
            input,
            output,
            layer,
            heads,
            lanes,
            n,
        } = self.unembed;
        let (bits, group_size) = self.values.format();
        HeadMatmul {
            input,
            output,
            layer,
            heads,
            lanes,
            n,
            weight: HeadWeight::Affine { group_size, bits },
        }
    }
}

/// The instructions a row program holds, at most.
pub const ROW_PROGRAM_INSTRS: usize = 16;

/// The registers a row program holds (`row_program.metal`'s `RP_REGS`): one per row it loads and
/// per step.
pub const ROW_PROGRAM_REGISTERS: usize = 12;

/// A row program (`row_program.metal`): its instructions over registers, the activation rows it
/// loads, the buffers it stores, and the layer of each weight it reads — `gains` its norms', in
/// order, then `scalars` its scalar weights'; its site lists the weights in instruction order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowProgram {
    pub instrs: [Option<RowInstr>; ROW_PROGRAM_INSTRS],
    pub inputs: [Option<Slot>; 4],
    pub outputs: [Option<Slot>; 3],
    pub gains: [Option<LayerId>; 8],
    pub scalars: [Option<LayerId>; 2],
    pub width: HiddenSize,
}

/// A row program's instruction; registers, inputs, outputs, gains and scalars by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowInstr {
    Load {
        dst: u8,
        input: u8,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    Norm {
        dst: u8,
        a: u8,
        gain: u8,
        eps: Eps,
        offset: GainOffset,
    },
    ScaleWeight {
        dst: u8,
        a: u8,
        scalar: u8,
    },
    Scale {
        dst: u8,
        a: u8,
        scale: Scale,
    },
    Store {
        output: u8,
        a: u8,
    },
}

/// An MLX-affine matmul: `input · W` into `output`, `W` the layer's `n × k` weight packed `bits`
/// wide in groups of `group_size`; `vector_limit` rows or more take the matrix kernel. `ends`:
/// what its one-row matvec does around the dot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineMatmul {
    pub input: Slot,
    pub output: Slot,
    pub layer: LayerId,
    pub n: NDim,
    pub k: KDim,
    pub group_size: AffineGroupSize,
    pub bits: AffineBits,
    pub vector_limit: QmvBatchLimit,
    pub ends: QmvEnds,
}

/// What a one-row MLX-affine matvec does around its dot: normalize its input as it loads it
/// (`MetalFusion::NormedQmv` — the input is the norm's, the gain its site's `RmsNorm`); then
/// (`MetalFusion::QmvEpilogue`) add its projection's bias, scale the row, and add it into the
/// residual stream its output holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QmvEnds {
    pub norm: Option<RowNorm>,
    pub bias: Option<BiasStorage>,
    pub scale: Option<Scale>,
    pub residual: bool,
}

/// What a gathered expert combine computes as it stores each row (`MetalFusion::CombineEpilogue`):
/// a shared expert's `(rows, gate)` added scaled by σ of the token's gate (`GateScale`), then the
/// add into the residual stream its output buffer holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CombineEnds {
    pub gate_scale: Option<(Slot, Slot)>,
    pub residual: bool,
}

/// The RMSNorm a matvec applies to its input: the norm's layer (its gain's), epsilon and gain
/// offset (`rmsnorm(x, w + offset)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowNorm {
    pub layer: LayerId,
    pub eps: Eps,
    pub offset: GainOffset,
}

/// The steps of a result matmul's sampled rows, in tape order. Together they leave the sampled
/// rows' logits at the front of the output, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleRowsStep {
    /// The sampled rows to the front of the input, in place.
    Gather,
    /// The matmul, of the gathered rows.
    Matmul,
    /// The gathered input put back, in place — or, where the matmul runs over every row, its
    /// sampled rows' logits moved to the front.
    Scatter,
    /// The matmul of every row, over the output — on the steps the other three do not run on.
    AllRows,
}

/// The result matmul a sampled-rows step lowers from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampledMatmul {
    Affine(AffineMatmul),
    /// `(in, out, layer, n, k)`: dense.
    Dense(Slot, Slot, LayerId, NDim, KDim),
}

impl SampledMatmul {
    /// The matmul's input and output.
    pub fn slots(self) -> (Slot, Slot) {
        match self {
            Self::Affine(g) => (g.input, g.output),
            Self::Dense(input, output, ..) => (input, output),
        }
    }

    /// The matmul's input width (`k`) and output width (`n`).
    pub fn widths(self) -> (KDim, NDim) {
        match self {
            Self::Affine(g) => (g.k, g.n),
            Self::Dense(_, _, _, n, k) => (k, n),
        }
    }
}

/// A row-wise op of the result's logit tail ([`MetalStep::SampledLogits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitOp {
    /// `cap * tanh(x / cap)`, the model's final soft cap.
    SoftCap,
    /// `x * scale`.
    Scale(Scale),
}

/// A MoE block's steps. Off-arena values live in [`MoeRegion`]s of the op scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeStep {
    /// `(x, layer, eps)`: the router's pre-norm of `x`.
    RouterNorm(Slot, LayerId, Eps),
    /// `(rows, layer, norm)`: router logits — of the rows RMS-normalized by the epsilon and the
    /// router's scale as they load, with `norm` (`MetalFusion::NormedRouter`, one row only).
    RouterLogits(MoeRows, LayerId, Option<Eps>),
    /// Row softmax, in place.
    Softmax(MoeScores),
    /// The logits' argsort.
    Argsort,
    /// Each row's top-k expert indices.
    TopK,
    /// The logits at the top-k indices.
    GatherScores,
    /// The scores times a constant, in place.
    Scale(Scale),
    /// The scores renormalized to sum to one, in place.
    Renorm,
    /// `(layer)`: each score times its expert's learned scale, in place.
    ExpertScale(LayerId),
    /// `(x)`: the pair rows sorted by expert — no command when the bake gathers.
    Sort(Slot),
    /// One expert projection.
    ExpertMatmul(ExpertMatmul),
    /// `act(gate) * up`, in place on the gate rows.
    GatedAct(GatedAct),
    /// An ungated expert's `act(up)`, in place on the up rows.
    Act(UngatedAct),
    /// The pair rows back in token order — no command: the combine reads each pair's row where
    /// the projection wrote it, through the sort's `pos` when the bake sorted.
    Unsort,
    /// `(out)`: each token's pair rows summed by its scores.
    Combine(Slot),
    /// `(gate, up width, act, routing)`: the gate and up projections and `act(gate) * up` — the
    /// up reads the gate's rows, layer and group size — routing each of the block's tokens first
    /// with `routing` and storing its picks and scores (`MetalFusion::MoeRouted`).
    GateUpAct(ExpertMatmul, ExpertWidth, GatedAct, Option<RouteProgram>),
    /// `(up, act, routing)`: an ungated expert's one in-projection and `act(up)`, routing each of
    /// the block's tokens first with `routing` as [`Self::GateUpAct`] does.
    UpAct(ExpertMatmul, UngatedAct, Option<RouteProgram>),
    /// `(down, out, ends)`: the down projection, the unsort and the combine into `out`, and what
    /// it computes as it stores each row.
    DownCombine(ExpertMatmul, Slot, CombineEnds),
    /// The routing from the router logits to the top-k indices and scores.
    Route(RouteProgram),
}

/// A MoE block's routing from its router logits to each token's top-k experts and their scores,
/// as one command (`moe_route.metal`): the sort, the top-k and their scores always, the rest as
/// the router says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteProgram {
    /// What the logits go through before the sort.
    pub pre: RoutePre,
    /// The top-k scores times a constant (Gemma's `hidden^-0.5`).
    pub scale: Option<Scale>,
    /// What the top-k scores go through next.
    pub post: RoutePost,
    /// Each score times its expert's learned scale, from layer `l`'s router (Gemma).
    pub expert_scale: Option<LayerId>,
    /// The scores times a constant last — after the renorm, which a scale before it would cancel
    /// (Nemotron-H's `routed_scaling_factor`).
    pub post_scale: Option<Scale>,
}

/// What a routing's logits go through before the sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePre {
    /// Nothing — sorted raw (Mixtral's).
    None,
    /// A softmax over every expert (Qwen's shared-expert router).
    Softmax,
    /// A sigmoid in F32, each expert's plus its F32 `e_score_correction_bias` ordering the
    /// top-k picks and the UNBIASED sigmoids read back as the scores (GLM-4 / DeepSeek-V3
    /// `noaux_tc` at `n_group = 1`). The bias, layer `l`'s router bundle's F32 tensor, is
    /// read back by the route command like the router gate.
    SigmoidBias(LayerId),
    /// The router's linear bias added to its logits in F32 (gpt-oss): the biased values order
    /// the top-k picks AND are read back as the scores — a softmax over the top-k then
    /// normalizes them. The bias, layer `l`'s router bundle's F32 tensor (converted from the
    /// checkpoint's BF16 at load), is read back by the route command like the router gate.
    Bias(LayerId),
}

impl RoutePre {
    /// The layer whose router bundle holds the pre's weight, if it reads one.
    pub fn layer(&self) -> Option<LayerId> {
        match *self {
            Self::None | Self::Softmax => None,
            Self::SigmoidBias(l) | Self::Bias(l) => Some(l),
        }
    }
}

/// The top-k scores' last row-wide step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePost {
    None,
    Softmax,
    Renorm,
}

/// One expert projection: its `rows` times the layer's `proj` experts, packed `width` wide in
/// groups of `group_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertMatmul {
    pub rows: MoeRows,
    pub layer: LayerId,
    pub proj: ExpertProj,
    pub group_size: AffineGroupSize,
    pub width: ExpertWidth,
}

impl MetalStep {
    /// The step's layer, for the kinds that carry one.
    pub fn layer(&self) -> Option<LayerId> {
        let mut step = self.clone();
        step.layer_mut().copied()
    }

    /// This step `by` layers on — its row in a later iteration of the loop it is rolled into.
    pub fn advanced(mut self, by: u32) -> Self {
        if let Some(layer) = self.layer_mut() {
            *layer = layer.advance(by);
        }
        // A matvec's folded norm reads its own layer's gain, a row program each weight its own.
        if let MetalStep::AffineQmm(g) | MetalStep::AffineGatedQmv(g, _) = &mut self
            && let Some(norm) = &mut g.ends.norm
        {
            norm.layer = norm.layer.advance(by);
        }
        if let MetalStep::RowProgram(r) = &mut self {
            for l in r.gains.iter_mut().chain(r.scalars.iter_mut()).flatten() {
                *l = l.advance(by);
            }
        }
        // The attention's layer is the step's; its writer's moves with it.
        if let MetalStep::RopedAttention(f) = &mut self {
            f.writer = f.writer.clone().advanced(by);
        }
        // So do an un-absorbed MLA's weights' layers.
        if let MetalStep::MlaUnabsorbed(f) = &mut self {
            f.unembed.layer = LayerId::new(f.unembed.layer.get() + by);
            f.embed = LayerId::new(f.embed.get() + by);
        }
        // Rows a MoE step normalizes read its norm's own layer's gain.
        if let MetalStep::Moe(
            _,
            MoeStep::RouterLogits(MoeRows::Normed(_, norm), ..)
            | MoeStep::ExpertMatmul(ExpertMatmul {
                rows: MoeRows::Normed(_, norm),
                ..
            })
            | MoeStep::GateUpAct(
                ExpertMatmul {
                    rows: MoeRows::Normed(_, norm),
                    ..
                },
                ..,
            )
            | MoeStep::UpAct(
                ExpertMatmul {
                    rows: MoeRows::Normed(_, norm),
                    ..
                },
                ..,
            ),
        ) = &mut self
        {
            norm.layer = norm.layer.advance(by);
        }
        self
    }

    fn layer_mut(&mut self) -> Option<&mut LayerId> {
        use MetalStep as S;
        match self {
            S::RopedAttention(f) => f.attention.layer_mut(),
            S::MlaUnabsorbed(f) => Some(&mut f.layer),
            S::RmsNorm(_, _, l, ..)
            | S::ScalarOffsetRmsNorm(_, _, l, ..)
            | S::MeanSubRmsNorm(_, _, l, _)
            | S::MeanSubRmsNormBiasAdd(_, _, l, _)
            | S::FusedAddRmsNorm(_, _, l, ..)
            | S::FusedAddRmsNormWithOffset(_, _, l, _)
            | S::ScalarWeightMul(_, _, l)
            | S::Gemm(_, _, l, ..)
            | S::AffineQmm(AffineMatmul { layer: l, .. })
            | S::MetalBiasAdd(_, _, l, ..)
            | S::FusedGateUpSiluMul(_, _, l)
            | S::FusedGateUpGeluMul(_, _, l)
            | S::AffineGatedQmv(AffineMatmul { layer: l, .. }, _)
            | S::AttentionViaCache(_, _, l, _)
            | S::SlidingAttentionViaCache(_, _, l, _)
            | S::AttentionPrefillPaged(_, _, l, _)
            | S::SlidingAttentionPrefillPaged(_, _, l, _)
            | S::NormAddScalarMul(_, _, _, l, _)
            | S::NormAdd(_, _, _, RowNorm { layer: l, .. }, _)
            | S::RopeAppend(_, _, _, _, _, _, l, ..)
            | S::RopeAppendNormed(_, _, _, _, _, _, l, ..)
            | S::KvAppend(_, _, l, ..)
            | S::GatedDeltaNet(_, _, _, _, _, l)
            | S::Mamba2(_, _, l)
            | S::MlaAppend(_, _, _, l, _)
            | S::HeadMatmul(HeadMatmul { layer: l, .. })
            | S::MlaAttend(_, _, _, l, _)
            | S::DraftConv(DraftConv { layer: l, .. })
            | S::DraftAttention(_, _, l)
            | S::DraftContextKv(_, l)
            | S::KvStage(_, l, ..)
            | S::AttnPackedKv(_, _, l, ..)
            | S::SampleRows(
                SampledMatmul::Affine(AffineMatmul { layer: l, .. })
                | SampledMatmul::Dense(_, _, l, ..),
                SampleRowsStep::Matmul | SampleRowsStep::AllRows,
            )
            | S::Moe(
                _,
                MoeStep::RouterNorm(_, l, _)
                | MoeStep::RouterLogits(_, l, _)
                | MoeStep::ExpertScale(l)
                | MoeStep::ExpertMatmul(ExpertMatmul { layer: l, .. })
                | MoeStep::GateUpAct(ExpertMatmul { layer: l, .. }, ..)
                | MoeStep::UpAct(ExpertMatmul { layer: l, .. }, ..)
                | MoeStep::DownCombine(ExpertMatmul { layer: l, .. }, ..),
            ) => Some(l),
            S::Moe(
                _,
                MoeStep::Route(RouteProgram {
                    pre: RoutePre::SigmoidBias(l),
                    ..
                }),
            )
            | S::Moe(
                _,
                MoeStep::Route(RouteProgram {
                    expert_scale: Some(l),
                    ..
                }),
            ) => Some(l),
            S::Embed(..)
            | S::AffineEmbed(..)
            | S::SpliceMmEmbeds(..)
            | S::Reshape(..)
            | S::RmsNormUnit(..)
            | S::ScalarMul(..)
            | S::SiluMul(..)
            | S::GeluMul(..)
            | S::Activation(..)
            | S::TanhSoftCap(..)
            | S::SampledLogits(..)
            | S::Add(..)
            | S::EncoderAttention(..)
            | S::VarlenAttention(..)
            | S::VisionRope(..)
            | S::LoadRows(..)
            | S::EmbeddingGather(..)
            | S::GateSplit(..)
            | S::GateApply(..)
            | S::SliceCols(..)
            | S::MlaRopeQ(..)
            | S::Concat(..)
            | S::GateScale(..)
            | S::CaptureHidden(..)
            | S::DraftWindowStore(..)
            | S::DraftWindowLoad(..)
            | S::DraftSelect(..)
            | S::SampleRows(..)
            | S::Moe(..)
            | S::RowProgram(..) => None,
        }
    }
}

/// One row of a metal step tape: a step and the runtime gate every command of it runs under
/// (`None`: always), or a rolled loop over the `body` rows after it (iteration `i` is the body
/// with every layer `i * stride` on).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepRow {
    Step(MetalStep, Option<RuntimeGate>),
    Loop {
        iters: LoopIters,
        body: BodyLen,
        stride: LayerStride,
    },
}

/// One weight of a row's site: its kind (the lowering asks for "the `n`th `kind` weight",
/// [`accessor_slot`]'s rule) and the model source family it binds.
///
/// [`accessor_slot`]: scratchy_subtile::handoff::accessor_slot
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSource {
    pub kind: WeightKind,
    pub ix: SourceIx,
}

/// The rotary table each attention layer CLASS re-ropes cached K with (rope-on-read) — not an
/// operand of any step, so the model hands it to the bake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryTables {
    pub global: SourceIx,
    pub sliding: SourceIx,
}

impl RotaryTables {
    pub fn of(self, is_global: bool) -> SourceIx {
        if is_global { self.global } else { self.sliding }
    }
}

/// One bucket's step tape: the backbone and the lm_head halves, each with one fence and
/// one weight site per row. The default is the empty tape a refused canonical bakes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalStepTape {
    pub backbone: Vec<StepRow>,
    pub backbone_barriers: Vec<Fence>,
    pub backbone_sources: Vec<Vec<RowSource>>,
    /// Per backbone row, the plays short of the whole forward that run it (the metal compiler's
    /// `play_live`).
    pub backbone_live: Vec<super::lowered::PlayLive>,
    pub lm_head: Vec<StepRow>,
    pub lm_head_barriers: Vec<Fence>,
    pub lm_head_sources: Vec<Vec<RowSource>>,
    /// Per lm_head row, likewise: never a play of cache writes alone.
    pub lm_head_live: Vec<super::lowered::PlayLive>,
    /// The source families whose codes some reader reads as the device stores them, never
    /// planes: the head (the one weight a drafter borrows of its target; a tied head is the
    /// table's weight under another name) and the embedding tables the gathers read row-whole.
    /// Resolved per model from the weights themselves, never from where a reader sits, so every
    /// band and bucket holds the same families — one weight, one vote
    /// ([`super::lowering::codes_for`]).
    pub as_stored_sources: Vec<SourceIx>,
}

/// The bytes of weights a forward of a bucket reads ([`MetalStepTape::weight_bytes`]): what it reads
/// whatever its rows — its projections' — and what each row adds, the experts it routes through.
/// What a cycle's time is linear in on a memory-bound decode (Splash fits that line to its timed
/// cycles, runtime/model/VerifyBudget.cpp `line`; a compiler, which times none, counts it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct WeightBytes {
    pub fixed: u64,
    pub per_row: u64,
}

impl WeightBytes {
    /// An MLX-affine `n x k` weight's bytes: its codes, and a bf16 scale and bias a group.
    fn affine(n: u32, k: u32, group_size: AffineGroupSize, bits: AffineBits) -> u64 {
        Self::stored(
            n,
            k,
            scratchy_tensors::CodesFormat::Affine,
            group_size.get(),
            bits,
        )
    }

    /// An `n x k` weight's bytes stored `format` in groups of `group`: its codes, and each
    /// group's scale (a bf16, or MXFP4's E8M0 byte) and, where the format stores one, its bias.
    fn stored(
        n: u32,
        k: u32,
        format: scratchy_tensors::CodesFormat,
        group: u32,
        bits: AffineBits,
    ) -> u64 {
        let (n, k) = (u64::from(n), u64::from(k));
        let scale = match format.scale() {
            scratchy_tensors::CodesScale::Float => 2,
            scratchy_tensors::CodesScale::E8m0 => 1,
        };
        let per_group = scale * (1 + u64::from(format.has_biases()));
        n * k * u64::from(bits.get()) / 8 + n * (k / u64::from(group)) * per_group
    }

    /// One row's experts of `b`: its top-k experts' every projection.
    fn routed(b: &MoeBlock) -> u64 {
        let (inter, hidden) = (b.inter.get(), b.hidden.get());
        let (w, codes) = (b.quant.widths, b.quant.codes);
        let at = |n, k, bits| Self::stored(n, k, codes.format(), codes.group(), bits);
        let expert = (w.gate.map_or(0, |g| at(inter, hidden, g)))
            + at(inter, hidden, w.up)
            + at(hidden, inter, w.down);
        u64::from(b.top_k.get()) * expert
    }
}

impl MetalStepTape {
    /// The weight bytes a forward of this tape reads ([`WeightBytes`]): every projection's once a
    /// layer, and a routed block's experts a row, each loop's body as many times as it iterates.
    /// Norm gains and the like are left out: a row of them is a projection's weight row.
    pub fn weight_bytes(&self) -> WeightBytes {
        let mut total = WeightBytes::default();
        for rows in [&self.backbone, &self.lm_head] {
            // Each open loop's end and its iterations, innermost last.
            let mut loops: Vec<(usize, u64)> = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                loops.retain(|&(end, _)| i < end);
                let times: u64 = loops.iter().map(|&(_, n)| n).product();
                let step = match row {
                    StepRow::Loop { iters, body, .. } => {
                        loops.push((i + 1 + body.get() as usize, u64::from(iters.get())));
                        continue;
                    }
                    StepRow::Step(step, _) => step,
                };
                let (fixed, per_row) = match step {
                    MetalStep::AffineQmm(g)
                    | MetalStep::SampleRows(SampledMatmul::Affine(g), _) => (
                        WeightBytes::affine(g.n.get(), g.k.get(), g.group_size, g.bits),
                        0,
                    ),
                    MetalStep::Gemm(_, _, _, n, k)
                    | MetalStep::SampleRows(SampledMatmul::Dense(_, _, _, n, k), _) => {
                        (2 * u64::from(n.get()) * u64::from(k.get()), 0)
                    }
                    // A block's experts once a layer, at the step that combines them.
                    MetalStep::Moe(b, MoeStep::DownCombine(..) | MoeStep::Combine(_)) => {
                        (0, WeightBytes::routed(b))
                    }
                    _ => (0, 0),
                };
                total.fixed += times * fixed;
                total.per_row += times * per_row;
            }
        }
        total
    }
}
