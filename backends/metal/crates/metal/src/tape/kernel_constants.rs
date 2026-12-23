// SPDX-License-Identifier: Apache-2.0
//! Typed per-kernel function-constants structs.
//!
//! Each kernel family that takes `[[function_constant(N)]]` slots gets
//! one struct. Constructing the struct lists every slot the kernel
//! reads — so adding a slot to a `.metal` source without adding a
//! field here, or vice versa, breaks every call site at compile time.
//!
//! Catches bug class #1 (the `ATTN_PAGED_DEBUG_MODE` slot-99 omission
//! that turned production output into `" pr formal formal ..."`,
//! fixed in commit `b3ddb3b46`).
//!
//! Convention: each struct provides
//! `impl From<Self> for Vec<ConstantValue>` that emits the slots in
//! their declared order — same order as the matching `.metal` header.
//! Lowering arms construct the struct, then `.into()` for assignment
//! to `LoweredCommand::constants`.

use crate::tape::constants::{ConstSlot, ConstantValue};

use crate::tape::ids::{
    AttnDebugMode, AttnScale, AttnWindow, BlockSize, BlocksPerChunk, BucketM, DecodeHeads,
    ElementCount, HeadDim, HiddenSize, IntermediateSize, KDim, KDimI32, KPartitionSizeI32, MDimI32,
    NDim, NDimI32, NumExperts, NumKvHeads, NumQHeads, QSize, RmsNormEps, RopePairOff, RotDim,
    RowStride, SplitK, StagedHeadDim, TopK,
};
use crate::tape::lowered::ActivationWidth;
use crate::tape::quantized::NaxDequant;

/// Append the spans rope-on-read function constants (slot 8 = rotary
/// dim, slots 9 and 15 = the lane pairing, slot 10 = 0/1 master switch) when
/// present. Shared by the attention + rope_append constant builders. When
/// the fields are `None` (every non-spans dispatch) nothing is pushed, so
/// the emitted `Vec<ConstantValue>` — and thus the pipeline cache key —
/// is byte-identical to the pre-spans path. The kernels read these via
/// `is_function_constant_defined`, so omitting them dead-eliminates the
/// in-shader rotation entirely.
fn push_rope_on_read_consts(
    v: &mut Vec<ConstantValue>,
    rot_dim: Option<RotDim>,
    pairing: Option<RopeLanes>,
    rope_on_read: Option<u32>,
) {
    if let Some(rd) = rot_dim {
        v.push(ConstantValue::uint(ConstSlot::new(8), rd.get()));
    }
    if let Some(pairing) = pairing {
        pairing.push(v, ConstSlot::new(9), ConstSlot::new(15));
    }
    if let Some(ror) = rope_on_read {
        v.push(ConstantValue::uint(ConstSlot::new(10), ror));
    }
}

// ── Embed (token gather) ───────────────────────────────────────────

/// `KernelId::Embed` (`embed_<dtype>_specialized`).
pub struct EmbedConstants {
    pub bucket_m: BucketM,
    pub q_size: QSize,
}

impl From<EmbedConstants> for Vec<ConstantValue> {
    fn from(c: EmbedConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.bucket_m.get()),
            ConstantValue::uint(ConstSlot::new(1), c.q_size.get()),
        ]
    }
}

// ── RmsNorm / FusedAddRmsNorm ──────────────────────────────────────

/// `KernelId::RmsNorm` (`rmsnorm_<T_act>_s_<T_scale>_specialized`)
/// and `KernelId::FusedAddRmsNorm` (`fused_add_rmsnorm_<...>`).
/// Constants are identical across the two.
pub struct RmsNormConstants {
    pub bucket_m: BucketM,
    pub q_size: QSize,
    pub rms_norm_eps: RmsNormEps,
    /// Zero-centered (Gemma / Qwen3.5) gain offset: effective gain =
    /// `weight + weight_offset`. `1.0` for `(1 + weight)` arches, `0.0`
    /// for plain RMSNorm. Function constant 3 in `rmsnorm.metal` /
    /// `fused_add_rmsnorm.metal`.
    pub weight_offset: f32,
}

/// The most threads an RMSNorm row's threadgroup runs: a row program's, and a norm's over rows at
/// least this wide.
pub const NORM_THREADS: u32 = 1024;

/// The threads of an RMSNorm row's threadgroup over `width`-wide rows: the power of two covering a
/// row, up to [`NORM_THREADS`]. Its kernel takes them compiled in (slot 4), so each thread's share
/// of the row is a count the compiler knows. Over a row no wider than them, any covering count sums
/// in the same order (a thread holds at most one element; `row_sum`'s extra levels add zeros): a
/// per-head norm's 256-wide rows run 256 threads, the same bits as 1024.
pub fn norm_threads(width: QSize) -> u32 {
    width.get().next_power_of_two().clamp(32, NORM_THREADS)
}

impl From<RmsNormConstants> for Vec<ConstantValue> {
    fn from(c: RmsNormConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.bucket_m.get()),
            ConstantValue::uint(ConstSlot::new(1), c.q_size.get()),
            ConstantValue::float(ConstSlot::new(2), c.rms_norm_eps.get()),
            ConstantValue::float(ConstSlot::new(3), c.weight_offset),
            ConstantValue::uint(ConstSlot::new(4), norm_threads(c.q_size)),
        ]
    }
}

// ── ScalarMul ──────────────────────────────────────────────────────

/// `KernelId::ScalarMul` (`scalar_mul_<T>_specialized`, `elementwise.metal`): the scale (slot 2;
/// slots 0 / 1 are the file's other kernels') and the elements the buffer holds (slot 3) — its
/// dispatch rounds up to whole threadgroups, and a thread past the buffer would scale whatever
/// lies beyond it.
pub struct ScalarMulConstants {
    pub scale: f32,
    pub elements: ElementCount,
}

impl From<ScalarMulConstants> for Vec<ConstantValue> {
    fn from(c: ScalarMulConstants) -> Self {
        vec![
            ConstantValue::float(ConstSlot::new(2), c.scale),
            ConstantValue::uint(ConstSlot::new(3), c.elements.get()),
        ]
    }
}

/// `KernelId::LoadRows` (`copy_rows_<T>`, `elementwise.metal` slot 4): the elements the
/// staged buffer holds.
pub struct CopyRowsConstants {
    pub elements: ElementCount,
}

impl From<CopyRowsConstants> for Vec<ConstantValue> {
    fn from(c: CopyRowsConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(4), c.elements.get())]
    }
}

/// `KernelId::ConcatRows` (`concat_rows_<T>`, `elementwise.metal` slots 6, 7 and 8): the elements
/// the output holds, and the width of the first operand's rows and of the second's.
pub struct ConcatRowsConstants {
    pub elements: ElementCount,
    pub left: ActivationWidth,
    pub right: ActivationWidth,
}

impl From<ConcatRowsConstants> for Vec<ConstantValue> {
    fn from(c: ConcatRowsConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(6), c.elements.get()),
            ConstantValue::uint(ConstSlot::new(7), c.left.get()),
            ConstantValue::uint(ConstSlot::new(8), c.right.get()),
        ]
    }
}

/// `KernelId::MmEmbedSplice` (`mm_embed_splice_<T>`, `elementwise.metal` slot 5): the width of
/// the embedding rows it scatters.
pub struct MmEmbedSpliceConstants {
    pub hidden: HiddenSize,
}

impl From<MmEmbedSpliceConstants> for Vec<ConstantValue> {
    fn from(c: MmEmbedSpliceConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(5), c.hidden.get())]
    }
}

/// `KernelId::VisionGelu` (`gelu_tanh_<T>` / `gelu_erf_<T>` / `quick_gelu_<T>`,
/// `activation.metal`): the elements the buffer holds.
pub struct GeluConstants {
    pub elements: ElementCount,
}

impl From<GeluConstants> for Vec<ConstantValue> {
    fn from(c: GeluConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(0), c.elements.get())]
    }
}

/// `KernelId::EmbeddingGather` (`embedding_gather_rows_<T>`): the elements the output holds and
/// the width of the rows it permutes.
pub struct EmbeddingGatherConstants {
    pub elements: ElementCount,
    pub width: ActivationWidth,
}

impl From<EmbeddingGatherConstants> for Vec<ConstantValue> {
    fn from(c: EmbeddingGatherConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.elements.get()),
            ConstantValue::uint(ConstSlot::new(1), c.width.get()),
        ]
    }
}

// ── RopeAppendNormed ───────────────────────────────────────────────

/// `KernelId::RopeAppendNormed` (`rope_append_normed_<act>_s_<scale>_
/// specialized`). Slots 0..6 identical to [`RopeAppendConstants`];
/// 7 = norm eps, 8 = norm gain offset (Gemma4 full gains -> 0.0).
pub struct RopeAppendNormedConstants {
    /// Staged whole in threadgroup memory: no wider than the staging holds.
    pub head_dim: StagedHeadDim,
    pub num_q_heads: NumQHeads,
    pub num_kv_heads: NumKvHeads,
    pub rot_dim: RotDim,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// How the rope pairs its lanes (slots 6 and 11).
    pub pairing: RopeLanes,
    pub rms_norm_eps: RmsNormEps,
    pub weight_offset: f32,
    /// Spans rope-on-read (slot 9): when `Some(1)`, K-rotation is skipped
    /// for blocks flagged unrotated (store normed-but-unrotated). `None`
    /// → byte-identical emitted Vec (rope.metal folds the gate away).
    pub rope_on_read: Option<u32>,
    /// The int8 encode folded in (slot 10), if the writer writes the int8 store.
    pub int8: Option<KvInt8Constants>,
}

/// A KV writer's folded-in int8 encode (`rope.metal`'s `ROPE_KV_INT8`, `kv_append.metal`'s
/// `KVA_KV_INT8`, slot 10): the writer also encodes its rows into the layer's int8 store.
#[derive(Clone, Copy)]
pub struct KvInt8Constants;

impl KvInt8Constants {
    fn push(int8: Option<Self>, v: &mut Vec<ConstantValue>) {
        v.extend(int8.map(|_| ConstantValue::uint(ConstSlot::new(10), 1)));
    }
}

impl From<RopeAppendNormedConstants> for Vec<ConstantValue> {
    fn from(c: RopeAppendNormedConstants) -> Self {
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(1), c.num_q_heads.get()),
            ConstantValue::uint(ConstSlot::new(2), c.num_kv_heads.get()),
            ConstantValue::uint(ConstSlot::new(3), c.rot_dim.get()),
            ConstantValue::uint(ConstSlot::new(4), c.block_size.get()),
            ConstantValue::uint(ConstSlot::new(5), c.blocks_per_chunk.get()),
        ];
        c.pairing
            .push(&mut v, ConstSlot::new(6), ConstSlot::new(11));
        v.extend([
            ConstantValue::float(ConstSlot::new(7), c.rms_norm_eps.get()),
            ConstantValue::float(ConstSlot::new(8), c.weight_offset),
        ]);
        if let Some(ror) = c.rope_on_read {
            v.push(ConstantValue::uint(ConstSlot::new(9), ror));
        }
        KvInt8Constants::push(c.int8, &mut v);
        v
    }
}

// ── RopeAppend ─────────────────────────────────────────────────────

/// A rope's lane pairing (`rope_pairs.h`): pair `i`, `i` below half the rotary width, rotates
/// lanes `i · step` and `i · step + off`. A writer sets it in `rope.metal`'s `ROPE_PAIR_OFF` and
/// `ROPE_PAIR_STEP` (slots 6 and 11), a rope on read in `ATTN_PAIR_OFF` and `ATTN_PAIR_STEP`
/// (slots 9 and 15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeLanes {
    /// The halves (NeoX), step 1: lane `i` with lane `i + off` (see [`RopePairOff`]).
    Halves(RopePairOff),
    /// Adjacent lanes `(2i, 2i + 1)` (interleaved): step 2, off 1.
    Adjacent,
}

impl RopeLanes {
    /// The pairing's offset at slot `off` and, for a step other than the kernels' default 1, its
    /// step at slot `step`.
    fn push(self, v: &mut Vec<ConstantValue>, off: ConstSlot, step: ConstSlot) {
        match self {
            Self::Halves(o) => v.push(ConstantValue::uint(off, o.get())),
            Self::Adjacent => v.extend([ConstantValue::uint(off, 1), ConstantValue::uint(step, 2)]),
        }
    }
}

/// `KernelId::RopeAppend` (`rope_append_<dtype>_specialized`).
pub struct RopeAppendConstants {
    pub head_dim: HeadDim,
    pub num_q_heads: NumQHeads,
    pub num_kv_heads: NumKvHeads,
    pub rot_dim: RotDim,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// The rotation's lane pairing (slots 6 and 11).
    pub pairing: RopeLanes,
    /// Spans rope-on-read (slot 9): see [`RopeAppendNormedConstants`].
    pub rope_on_read: Option<u32>,
    /// The int8 encode folded in: see [`RopeAppendNormedConstants`].
    pub int8: Option<KvInt8Constants>,
    /// The query alone (slot 15, `ROPE_Q_ONLY`): no K/V rotation or cache write.
    pub query_only: bool,
}

impl From<RopeAppendConstants> for Vec<ConstantValue> {
    fn from(c: RopeAppendConstants) -> Self {
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(1), c.num_q_heads.get()),
            ConstantValue::uint(ConstSlot::new(2), c.num_kv_heads.get()),
            ConstantValue::uint(ConstSlot::new(3), c.rot_dim.get()),
            ConstantValue::uint(ConstSlot::new(4), c.block_size.get()),
            ConstantValue::uint(ConstSlot::new(5), c.blocks_per_chunk.get()),
        ];
        c.pairing
            .push(&mut v, ConstSlot::new(6), ConstSlot::new(11));
        if let Some(ror) = c.rope_on_read {
            v.push(ConstantValue::uint(ConstSlot::new(9), ror));
        }
        KvInt8Constants::push(c.int8, &mut v);
        if c.query_only {
            v.push(ConstantValue::uint(ConstSlot::new(15), 1));
        }
        v
    }
}

/// `KernelId::KvAppend` (`kv_append_<dtype>`, `kv_append.metal`).
pub struct KvAppendConstants {
    pub head_dim: HeadDim,
    pub num_kv_heads: NumKvHeads,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// The folded-in int8 encode, at the rope writer's slot 10.
    pub int8: Option<KvInt8Constants>,
}

impl From<KvAppendConstants> for Vec<ConstantValue> {
    fn from(c: KvAppendConstants) -> Self {
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(1), c.num_kv_heads.get()),
            ConstantValue::uint(ConstSlot::new(2), c.block_size.get()),
            ConstantValue::uint(ConstSlot::new(3), c.blocks_per_chunk.get()),
        ];
        KvInt8Constants::push(c.int8, &mut v);
        v
    }
}

// ── AttentionViaCache (decode) ─────────────────────────────────────

/// `KernelId::AttentionViaCache`
/// (`attention_via_cache_v2_<dtype>_specialized`).
pub struct AttentionViaCacheConstants {
    pub cache: DecodeCache,
    /// gpt-oss attention sinks (slot 21, `ATTN_SINKS`): the layer's per-head sink logits are an
    /// extra softmax column, bound at buffer 16.
    pub sinks: SinkColumn,
    /// Query heads one threadgroup serves (`ATTN_DECODE_HEADS`, slot 16): the largest divisor of
    /// the GQA group that fits the per-lane state, so the walk reads each key once for the whole
    /// group. The dispatch counts `num_q_heads / heads` threadgroups.
    pub heads: DecodeHeads,
    /// What a threadgroup row queries (slot 22, `ATTN_ROW_QUERIES`).
    pub query_rows: QueryRows,
}

impl AttentionViaCacheConstants {
    /// `ATTN_SINKS` (slot 21): the sink column's switch ([`Self::sinks`]).
    pub const SINKS: ConstSlot = ConstSlot::new(21);
    /// `ATTN_DECODE_HEADS` (slot 16): the query heads one threadgroup serves ([`Self::heads`]).
    pub const HEADS: ConstSlot = ConstSlot::new(16);
    /// `ATTN_KV_INT8` (slot 13): the command reads the layer's int8 store.
    pub const INT8: ConstSlot = ConstSlot::new(13);
}

/// What the decode attention's threadgroup rows query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryRows {
    /// One row per sequence: a decode bucket's single token.
    PerSequence,
    /// One row per token, under its sequence's keys up to its own position: a bucket of several
    /// rows, whose steps run several sequences' tokens (decode), or a few of one sequence's (a
    /// verify step's last token and drafts, a short chunk) — every row attends as decoding would.
    PerToken,
}

impl QueryRows {
    /// A bucket of `bucket_m` rows' rows.
    pub fn for_bucket(bucket_m: u32) -> Self {
        match bucket_m {
            1 => Self::PerSequence,
            _ => Self::PerToken,
        }
    }
}

impl From<AttentionViaCacheConstants> for Vec<ConstantValue> {
    fn from(c: AttentionViaCacheConstants) -> Self {
        let mut v = Vec::new();
        c.cache.push(&mut v);
        if c.sinks == SinkColumn::Present {
            v.push(ConstantValue::uint(AttentionViaCacheConstants::SINKS, 1));
        }
        v.push(ConstantValue::uint(
            AttentionViaCacheConstants::HEADS,
            c.heads.get(),
        ));
        push_query_rows(&mut v, c.query_rows);
        v
    }
}

/// How a decode lane holds the rope pairs it re-ropes on read (`ATTN_PAIR_CORESIDENT`, slot 12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairLanes {
    /// Each lane owns its pairs `{d, d + head_dim / 2}`: the rope is in-lane.
    Coresident,
    /// A lane's elements are a contiguous slice, its pairs met by shuffles (the halves) or in
    /// the slice itself (adjacent lanes).
    Sliced,
}

/// A spans model's rope on read (slots 8/9/10/15, and 12): the class's rotated dims, its lane
/// pairing and how a decode lane holds the pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeOnRead {
    pub rot_dim: RotDim,
    pub pairing: RopeLanes,
    pub lanes: PairLanes,
}

/// What a decode attention reads of one class's paged cache (slots 0..=12): the class's
/// geometry, its window, the pool's chunking, and the rope it re-applies on read.
#[derive(Clone, Copy, Debug)]
pub struct DecodeCache {
    pub head_dim: HeadDim,
    pub num_q_heads: NumQHeads,
    pub num_kv_heads: NumKvHeads,
    pub attn_scale: AttnScale,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// `ATTN_WINDOW` (slot 7): the class's sliding window, `0` for a full class.
    pub window: AttnWindow,
    pub rope_on_read: Option<RopeOnRead>,
}

impl DecodeCache {
    fn push(self, v: &mut Vec<ConstantValue>) {
        v.extend([
            ConstantValue::uint(ConstSlot::new(0), self.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(1), self.num_q_heads.get()),
            ConstantValue::uint(ConstSlot::new(2), self.num_kv_heads.get()),
            ConstantValue::float(ConstSlot::new(3), self.attn_scale.get()),
            ConstantValue::uint(ConstSlot::new(4), self.block_size.get()),
            ConstantValue::kv_cap(ConstSlot::new(5)),
            ConstantValue::uint(ConstSlot::new(6), self.blocks_per_chunk.get()),
            ConstantValue::int(ConstSlot::new(7), self.window.get()),
        ]);
        if let Some(r) = self.rope_on_read {
            push_rope_on_read_consts(v, Some(r.rot_dim), Some(r.pairing), Some(1));
            if r.lanes == PairLanes::Coresident {
                v.push(ConstantValue::uint(ConstSlot::new(12), 1));
            }
        }
    }
}

/// `ATTN_ROW_QUERIES` (slot 22), set for a bucket whose rows are tokens.
fn push_query_rows(v: &mut Vec<ConstantValue>, rows: QueryRows) {
    if rows == QueryRows::PerToken {
        v.push(ConstantValue::uint(ConstSlot::new(22), 1));
    }
}

/// `ATTN_KV_INT8` (13), `ATTN_SPLITS` (18) and `ATTN_COMBINE_GROUPS` (25): the int8 decode's and
/// its combine's shared part of the shape.
fn push_int8_split(v: &mut Vec<ConstantValue>, shape: crate::kv_int8::Int8DecodeShape) {
    v.extend([
        ConstantValue::uint(AttentionViaCacheConstants::INT8, 1),
        ConstantValue::uint(ConstSlot::new(18), shape.splits()),
        ConstantValue::uint(ConstSlot::new(25), shape.combine_groups()),
    ]);
}

/// `KernelId::AttentionDecodeInt8` (`attention_decode_gqa_int8`): one split of a KV head's
/// query-head group's int8 decode.
pub struct AttentionDecodeInt8Constants {
    pub cache: DecodeCache,
    pub query_rows: QueryRows,
    pub shape: crate::kv_int8::Int8DecodeShape,
}

impl From<AttentionDecodeInt8Constants> for Vec<ConstantValue> {
    fn from(c: AttentionDecodeInt8Constants) -> Self {
        let mut v = Vec::new();
        c.cache.push(&mut v);
        push_query_rows(&mut v, c.query_rows);
        push_int8_split(&mut v, c.shape);
        v.extend([
            ConstantValue::uint(AttentionViaCacheConstants::HEADS, c.shape.heads()),
            ConstantValue::uint(ConstSlot::new(24), c.shape.key_group()),
        ]);
        v
    }
}

/// `KernelId::AttentionDecodeCombine` (`attention_via_cache_v2_combine`): the merge of an int8
/// decode's splits, the sink column (`ATTN_SINKS`, slot 21) with them on a sinks layer.
pub struct AttentionDecodeCombineConstants {
    pub cache: DecodeCache,
    pub query_rows: QueryRows,
    pub shape: crate::kv_int8::Int8DecodeShape,
    pub sinks: SinkColumn,
}

/// Whether a layer's softmax carries an attention-sinks column (gpt-oss).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkColumn {
    Absent,
    Present,
}

impl From<AttentionDecodeCombineConstants> for Vec<ConstantValue> {
    fn from(c: AttentionDecodeCombineConstants) -> Self {
        let mut v = Vec::new();
        c.cache.push(&mut v);
        if c.sinks == SinkColumn::Present {
            v.push(ConstantValue::uint(AttentionViaCacheConstants::SINKS, 1));
        }
        push_query_rows(&mut v, c.query_rows);
        push_int8_split(&mut v, c.shape);
        v
    }
}

/// `KernelId::KvStage` (`kv_stage_<dtype>`, attention.metal slots): the layer's KV geometry.
pub struct KvStageConstants {
    pub head_dim: HeadDim,
    pub num_kv_heads: NumKvHeads,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// The layer's sliding window (`ATTN_WINDOW`, slot 7): 0 for a full-attention layer.
    pub window: AttnWindow,
}

impl From<KvStageConstants> for Vec<ConstantValue> {
    fn from(c: KvStageConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(2), c.num_kv_heads.get()),
            ConstantValue::uint(ConstSlot::new(4), c.block_size.get()),
            ConstantValue::kv_cap(ConstSlot::new(5)),
            ConstantValue::uint(ConstSlot::new(6), c.blocks_per_chunk.get()),
            ConstantValue::int(ConstSlot::new(7), c.window.get()),
            ConstantValue::uint(AttentionViaCacheConstants::INT8, 1),
        ]
    }
}

// ── AttentionPrefillSdpaPaged (sdpa + steel) ───────────────────────

/// `KernelId::AttentionPrefillSdpaPaged` for both the
/// `attention_prefill_sdpa_v2_paged_*` and `attention_steel_paged_*`
/// kernel families.
///
/// Steel kernel reads slot 99 (`ATTN_PAGED_DEBUG_MODE`); the
/// sdpa_vector kernel ignores it. The lowering arm sets
/// `debug_mode = Some(AttnDebugMode(0))` for steel and `None` for sdpa
/// to keep the typed surface honest — Metal pipeline build tolerates
/// extra constants but failing to bind a declared slot is exactly the
/// `b3ddb3b46` regression.
#[derive(Copy, Clone)]
pub struct AttentionPrefillPagedConstants {
    pub head_dim: HeadDim,
    pub num_q_heads: NumQHeads,
    pub num_kv_heads: NumKvHeads,
    pub attn_scale: AttnScale,
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    /// Sliding-window width (`ATTN_WINDOW` / `ATTN_PAGED_WINDOW`,
    /// slot 7). `0` = disabled. Read by BOTH the sdpa_vector paged
    /// kernel and the steel paged kernel (which additionally SKIPS
    /// K-tiles entirely older than the window — O(T·window) prefill).
    pub window: AttnWindow,
    /// `Some(0)` for the steel kernel (production), `None` for the
    /// sdpa_vector kernel (declares no slot 99).
    pub debug_mode: Option<AttnDebugMode>,
    /// Spans rope-on-read (slots 8/9/10/15) — shared by the sdpa-paged,
    /// gqa_shared, steel and NAX kernels (steel reads them as ATTN_PAGED_*, NAX as NAXP_*).
    /// `None` on non-spans dispatch → byte-identical emitted Vec.
    pub rot_dim: Option<RotDim>,
    pub pairing: Option<RopeLanes>,
    pub rope_on_read: Option<u32>,
    /// Spans rope-once-to-scratch (slot 11, `ATTN_K_SCRATCH`) — gqa_shared
    /// only. `Some(1)` makes the gqa_shared kernel read PRE-ROPED K from the
    /// dense scratch (written by `rope_once_gqa_shared`) instead of re-roping
    /// each staged K tile in smem. `None` → no slot 11 emitted (steel/NAX use
    /// their own `ATTN_PAGED_ROR` scratch path; the sdpa-paged + in-kernel-rope
    /// gqa_shared keep the cos_sin path; non-spans is byte-identical).
    pub k_scratch: Option<u32>,
    /// Self-only span masking (slot 14, `ATTN_PAGED_SELFONLY`) — DECOUPLED from
    /// rope-on-read. `Some(1)` makes the steel paged kernel clamp a Relocatable
    /// span query's kb-loop to the span's own first block (block-diagonal), so
    /// the span's K/V is a pure function of its own bytes — the property the
    /// spans design requires for content-addressed reuse — WITHOUT touching the
    /// K-source/rope path. The sliding spans arm needs this because it runs
    /// with `rope_on_read: None` (ROR=0), which had silently gated the seek
    /// off. `None` → slot 14 unset → byte-identical (the seek folds away).
    pub self_only: Option<u32>,
    /// gpt-oss attention sinks (slot 21): `Some(1)` binds the layer's
    /// `[num_heads]` sink-logit tensor (buffer 9) and turns the sink math
    /// on in every kernel of this family (sdpa-paged, gqa_shared, steel,
    /// NAX — each reads the slot under its own `ATTN_PAGED_SINKS` /
    /// `NAXP_SINKS` name). `None` → no slot 21, byte-identical.
    pub sinks: Option<u32>,
    /// Own-rows mode (slot 22, `ATTN_PAGED_DENSE` / `NAXP_DENSE`): `Some(1)` attends each
    /// sequence's own rows alone, their keys and values read token-major from the dense buffers
    /// (keys at binding 7, values at 10 steel / 11 NAX), its softmax seeded per row from the
    /// output's prefix attention and its log-sum-exp (binding 11 steel / 12 NAX). `None` →
    /// byte-identical.
    pub dense: Option<u32>,
    /// Resolved KV geometry — the compile-time continuation/span witness. Its
    /// type is only constructible via
    /// [`KvGeometry::resolve`](crate::tape::continuation_witness::KvGeometry::resolve),
    /// so no lowering arm can build a paged-attention dispatch without going
    /// through the single geometry resolver (a missing kernel migration is then
    /// a build error, not silent garbage).
    pub geom: crate::tape::continuation_witness::KvGeometry,
}

impl AttentionPrefillPagedConstants {
    /// `ATTN_PAGED_TG_BYTES` / `NAXP_TG_BYTES` (slot 23): the threadgroup memory the steel-family
    /// kernels fit their double-buffered layouts to.
    pub const THREADGROUP_BYTES: ConstSlot = ConstSlot::new(23);

    /// The command's [`Self::THREADGROUP_BYTES`]: the target's
    /// [`THREADGROUP_MEMORY_BYTES`](crate::tape::targets::THREADGROUP_MEMORY_BYTES).
    pub fn threadgroup_bytes() -> ConstantValue {
        ConstantValue::uint(
            Self::THREADGROUP_BYTES,
            crate::tape::targets::THREADGROUP_MEMORY_BYTES,
        )
    }
}

impl From<AttentionPrefillPagedConstants> for Vec<ConstantValue> {
    fn from(c: AttentionPrefillPagedConstants) -> Self {
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.head_dim.get()),
            ConstantValue::uint(ConstSlot::new(1), c.num_q_heads.get()),
            ConstantValue::uint(ConstSlot::new(2), c.num_kv_heads.get()),
            ConstantValue::float(ConstSlot::new(3), c.attn_scale.get()),
            ConstantValue::uint(ConstSlot::new(4), c.block_size.get()),
            ConstantValue::kv_cap(ConstSlot::new(5)),
            ConstantValue::uint(ConstSlot::new(6), c.blocks_per_chunk.get()),
            ConstantValue::int(ConstSlot::new(7), c.window.get()),
        ];
        push_rope_on_read_consts(&mut v, c.rot_dim, c.pairing, c.rope_on_read);
        if let Some(ks) = c.k_scratch {
            v.push(ConstantValue::uint(ConstSlot::new(11), ks));
        }
        if let Some(so) = c.self_only {
            v.push(ConstantValue::uint(ConstSlot::new(14), so));
        }
        if let Some(sinks) = c.sinks {
            v.push(ConstantValue::uint(ConstSlot::new(21), sinks));
        }
        if let Some(dense) = c.dense {
            v.push(ConstantValue::uint(ConstSlot::new(22), dense));
        }
        // Per-token `span_ids` index divisor from the KV-geometry witness
        // (slot 13). `== 1` = the per-token contract. Emitted for every
        // paged-attention dispatch; kernels that don't declare slot 13 tolerate
        // the extra constant.
        v.push(ConstantValue::uint(
            ConstSlot::new(13),
            c.geom.span_index_unit(),
        ));
        // The threadgroup budget (slot 23), emitted for every paged-attention dispatch like slot
        // 13; the kernels that don't declare it tolerate the extra constant.
        v.push(AttentionPrefillPagedConstants::threadgroup_bytes());
        if let Some(dm) = c.debug_mode {
            v.push(ConstantValue::uint(ConstSlot::new(99), dm.get()));
        }
        v
    }
}

// ── MLX-affine code storage ──────────────────────────────────────

/// How the MLX-affine packed codes a command reads are stored. On a
/// [`GenClass::stores_b4_codes_offset8`](crate::tape::lowered::GenClass::stores_b4_codes_offset8)
/// target every 4-bit weight's codes are stored XOR 0x88; every kernel
/// that reads them carries this, and on `Offset8` gets `AFFINE_CODES_OFFSET8`
/// (slot 5) to XOR them back. `Planes` is offset-8 codes regrouped a 64-input chunk at a
/// time (`affine_codes.h`: chunk `c`'s [`AFFINE_PLANE_ROW_BYTES`] of every row, row after row),
/// which a kernel reads under `AFFINE_CODES_PLANES` (slot 24, with the chunk's bytes at slot 25)
/// as well; `k` is the rows' input count, which the store needs to regroup them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodesLayout {
    AsWritten,
    Offset8,
    Planes { k: u32 },
}

/// The bytes of a 64-input chunk of one 4-bit row: the unit [`CodesLayout::Planes`] regroups. A
/// planes reader takes it compiled in, as `AFFINE_PLANE_ROW_BYTES` (slot 25, `affine_codes.h`).
pub const AFFINE_PLANE_ROW_BYTES: usize = 32;

/// `AFFINE_CODES_PLANES`' constant slot (`affine_codes.h`).
pub const AFFINE_CODES_PLANES_SLOT: ConstSlot = ConstSlot::new(24);

/// `AFFINE_PLANE_ROW_BYTES`' constant slot (`affine_codes.h`).
pub const AFFINE_PLANE_ROW_BYTES_SLOT: ConstSlot = ConstSlot::new(25);

impl CodesLayout {
    pub fn of(profile: Option<&crate::tape::targets::MetalTargetProfile>, bits: u32) -> Self {
        CodesLayoutTarget::of(profile).for_bits(bits)
    }

    /// Slot 5, set on `Offset8` and `Planes`, so every other pipeline keeps its key.
    pub fn constant(self) -> Option<ConstantValue> {
        match self {
            CodesLayout::Offset8 | CodesLayout::Planes { .. } => {
                Some(ConstantValue::boolean(ConstSlot::new(5), true))
            }
            CodesLayout::AsWritten => None,
        }
    }

    /// Every constant a kernel reading codes stored this way takes: slot 5 on offset-8 storage,
    /// and slots 24 and 25 (a chunk's bytes of a row) besides on planes.
    pub fn constants(self) -> impl Iterator<Item = ConstantValue> {
        let planes = matches!(self, CodesLayout::Planes { .. }).then(|| {
            [
                ConstantValue::boolean(AFFINE_CODES_PLANES_SLOT, true),
                ConstantValue::int(AFFINE_PLANE_ROW_BYTES_SLOT, AFFINE_PLANE_ROW_BYTES as i32),
            ]
        });
        self.constant()
            .into_iter()
            .chain(planes.into_iter().flatten())
    }

    /// Signed (q - 8) codes: offset-8, as planes or not — what the matrix-unit kernels read.
    pub fn signed(self) -> bool {
        matches!(self, CodesLayout::Offset8 | CodesLayout::Planes { .. })
    }

    /// As the device stores a weight's codes for every command ([`Self::of`]): not regrouped
    /// into planes, which a weight takes only when no reader reads it as stored. A weight one
    /// model lends another is read this way by both.
    pub fn plain(self) -> bool {
        !matches!(self, CodesLayout::Planes { .. })
    }

    /// The same codes regrouped into planes, for rows of `k` inputs: offset-8 storage only
    /// (the planes kernels read signed codes), whole 64-input chunks only.
    pub fn planes(self, k: u32) -> Self {
        match self {
            CodesLayout::Offset8 if k.is_multiple_of(64) => CodesLayout::Planes { k },
            codes => codes,
        }
    }

    /// What a command whose kernel reads codes declares, from its baked
    /// constants (slot 5 is `bool` only on such kernels; slot 24 likewise, with its input
    /// count at slot 0, `QMM_K` / `IN_VEC_SIZE`).
    pub fn of_constants(constants: &[ConstantValue]) -> Self {
        let has = |c: ConstantValue| constants.contains(&c);
        let planes = ConstantValue::boolean(AFFINE_CODES_PLANES_SLOT, true);
        match CodesLayout::Offset8.constant() {
            Some(c) if has(c) && has(planes) => {
                let k = (constants.iter()).find(|v| v.index == 0).map(|v| v.bits);
                CodesLayout::Planes {
                    k: k.expect("a planes reader names its input count at slot 0"),
                }
            }
            Some(c) if has(c) => CodesLayout::Offset8,
            _ => CodesLayout::AsWritten,
        }
    }
}

/// A target's code storage, before a weight's width picks its [`CodesLayout`]
/// (only 4-bit codes are ever stored offset-8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodesLayoutTarget {
    offset8_b4: bool,
}

impl CodesLayoutTarget {
    pub fn of(profile: Option<&crate::tape::targets::MetalTargetProfile>) -> Self {
        Self {
            offset8_b4: profile.is_some_and(|t| {
                crate::tape::lowered::GenClass::of(t.generation).stores_b4_codes_offset8()
            }),
        }
    }

    pub fn for_bits(self, bits: u32) -> CodesLayout {
        if self.offset8_b4 && bits == 4 {
            CodesLayout::Offset8
        } else {
            CodesLayout::AsWritten
        }
    }

    /// [`Self::for_bits`] for codes of family `format`: as written unless its kernels read them
    /// rewritten ([`crate::tape::codes::CodesFormat::rewritable`]).
    pub fn for_codes(self, format: crate::tape::codes::CodesFormat, bits: u32) -> CodesLayout {
        match format.rewritable() {
            true => self.for_bits(bits),
            false => CodesLayout::AsWritten,
        }
    }
}

/// How a W4A8 expert GEMM (`quantized_qmm_nax.metal`) reads a format's codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W4a8Weights {
    /// As `int4b_format` operands, straight from memory: MLX-affine 4-bit codes stored offset-8
    /// ([`CodesLayout::Offset8`]), in groups of a [`super::ids::NaxGroupSize`]
    /// (`affine_gather_qmm_w4a8`).
    Int4Offset8,
    /// Decoded a chunk at a time into a simdgroup's own threadgroup tile of int8s (MXFP4's E2M1
    /// codes doubled, exact but past int4's range), in its format's own groups, split over K
    /// (`mxfp4_gather_qmm_w4a8_splitk`). Its 32-row tiles stream the experts' weights faster
    /// than the bf16 GEMM's 64-row ones, but each 32-input group's rescale and the decode cost
    /// its multiply 1.4x the bf16 producer's: a bucket takes it while a prompt half its rows
    /// averages under one 64-row tile an expert ([`super::quantized::NAX_QMM_TILE`]). Base M5,
    /// gpt-oss-20b (32 experts, top 4), TTFT of the bf16 producer against this GEMM: 128 tokens
    /// +25%, 192 +9%, 256 even, 384 −7%, 512 −6%, 1024 −13%.
    StagedE2m1,
}

/// How a NAX expert GEMM fills its W tile (`quantized_qmm_nax.metal`'s `qmm_t_nax_impl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NaxLoader {
    /// MLX's `QuantizedBlockLoader`: one scale a thread a K step, so a group no smaller than the
    /// tile's K (a [`super::ids::NaxGroupSize`]); or the producer schedule, where
    /// [`NaxDequant::for_shape`] measured it faster.
    Block,
    /// The producer schedule at every shape: a fifth simdgroup decodes each half row of 32 E2M1
    /// codes under its groups' scales (`SK % group == 0`) while the four multiply. FP4 has no
    /// block loader: its inline one reads each byte's scale on all four simdgroups between two
    /// barriers. Base M5, gpt-oss-20b's expert shapes (gate/up 5760 x 2880, down 2880 x 2880),
    /// against that loader: 512 rows −5%, 2048 −30%, 8192 −28%.
    Producer,
}

impl NaxLoader {
    /// Whether it reads codes written in groups of `group` (one of their format's own).
    pub const fn takes(self, group: u32) -> bool {
        match self {
            Self::Block => super::ids::NaxGroupSize::new(group).is_some(),
            Self::Producer => true,
        }
    }

    /// The W dequant schedule of an expert GEMM in a bucket whose smallest request holds
    /// `fewest_pairs` token x expert rows.
    pub const fn dequant(self, fewest_pairs: u32, n: u32, k: u32) -> NaxDequant {
        match self {
            Self::Block => NaxDequant::for_pairs(fewest_pairs, n, k),
            Self::Producer => NaxDequant::Producer,
        }
    }
}

// ── MLX-affine matmul ABI ─────────────────────────────────────────

use crate::tape::lowered::KernelId;

/// Where every MLX-affine matmul kernel ([`AFFINE_MATMUL_KERNELS`]) takes its weight's K.
pub const AFFINE_K: ConstSlot = ConstSlot::new(0);
/// Where every MLX-affine matmul kernel takes its weight's N.
pub const AFFINE_N: ConstSlot = ConstSlot::new(1);

/// The kernels an MLX-affine matmul (`PackedMatmul`) lowers to that read its weight: each takes
/// the weight's K and N at [`AFFINE_K`] and [`AFFINE_N`], signed.
pub const AFFINE_MATMUL_KERNELS: &[KernelId] = &[
    KernelId::PackedQmvQuad,
    KernelId::PackedQmvFast,
    KernelId::PackedQmv,
    KernelId::PackedQmvTiny,
    KernelId::PackedQmvWide,
    KernelId::PackedQmmT,
    KernelId::PackedQmmTNax,
    KernelId::PackedQmmTSplitK,
    KernelId::PackedQmmW4a8,
    KernelId::PackedQmmW8a8,
];

/// Of [`AFFINE_MATMUL_KERNELS`], those instantiated for int4 codes alone.
pub const INT4_MATMUL_KERNELS: &[KernelId] = &[KernelId::PackedQmmTSplitK, KernelId::PackedQmmW4a8];

/// Of [`AFFINE_MATMUL_KERNELS`], those on the matrix unit (`quantized_qmm_nax`), instantiated for
/// its groups alone.
pub const NAX_MATMUL_KERNELS: &[KernelId] = &[
    KernelId::PackedQmmTNax,
    KernelId::PackedQmmW4a8,
    KernelId::PackedQmmW8a8,
];

// ── MLX-affine QMV (decode matvec) ────────────────────────────────

/// `KernelId::PackedQmvQuad` / `PackedQmvFast` / `PackedQmv`
/// (`quantized_qmv` library; constants declared as signed `int`).
pub struct PackedQmvConstants {
    pub k: KDimI32,
    pub n: NDimI32,
    pub codes: CodesLayout,
}

impl From<PackedQmvConstants> for Vec<ConstantValue> {
    fn from(c: PackedQmvConstants) -> Self {
        let mut v = vec![
            ConstantValue::int(AFFINE_K, c.k.get()),
            ConstantValue::int(AFFINE_N, c.n.get()),
        ];
        v.extend(c.codes.constants());
        v
    }
}

/// `KernelId::RowProgram` (`row_program.metal`): the width (slot 0), its threads (1), the
/// instruction count (2), and instruction k's word (3 + 3k: op, dst, a, b, weight in 4-bit fields)
/// and floats (4 + 3k an epsilon or a scale, 5 + 3k a gain offset).
impl From<&crate::tape::step::RowProgram> for Vec<ConstantValue> {
    fn from(r: &crate::tape::step::RowProgram) -> Self {
        use crate::tape::step::RowInstr as R;
        let word = |op: u32, dst: u8, a: u8, b: u8, w: u8| {
            op | u32::from(dst) << 4 | u32::from(a) << 8 | u32::from(b) << 12 | u32::from(w) << 16
        };
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), r.width.get()),
            ConstantValue::uint(ConstSlot::new(1), NORM_THREADS),
        ];
        let instrs: Vec<R> = r.instrs.iter().flatten().copied().collect();
        v.push(ConstantValue::uint(ConstSlot::new(2), instrs.len() as u32));
        for (k, instr) in instrs.iter().enumerate() {
            let (w, f, g) = match *instr {
                R::Load { dst, input } => (word(0, dst, input, 0, 0), 0.0, 0.0),
                R::Add { dst, a, b } => (word(1, dst, a, b, 0), 0.0, 0.0),
                R::Norm {
                    dst,
                    a,
                    gain,
                    eps,
                    offset,
                } => (word(2, dst, a, 0, gain), eps.get(), offset.get()),
                R::ScaleWeight { dst, a, scalar } => (word(3, dst, a, 0, scalar), 0.0, 0.0),
                R::Scale { dst, a, scale } => (word(4, dst, a, 0, 0), scale.get(), 0.0),
                R::Store { output, a } => (word(5, output, a, 0, 0), 0.0, 0.0),
            };
            let slot = 3 + 3 * k as u16;
            v.extend([
                ConstantValue::uint(ConstSlot::new(slot), w),
                ConstantValue::float(ConstSlot::new(slot + 1), f),
                ConstantValue::float(ConstSlot::new(slot + 2), g),
            ]);
        }
        v
    }
}

/// The norm a matvec applies to its input as it loads it (`quantized_qmv.metal`'s `QMV_NORMED`):
/// its epsilon (slot 8) and gain offset (9).
impl From<crate::tape::step::RowNorm> for Vec<ConstantValue> {
    fn from(n: crate::tape::step::RowNorm) -> Self {
        vec![
            ConstantValue::float(ConstSlot::new(8), n.eps.get()),
            ConstantValue::float(ConstSlot::new(9), n.offset.get()),
        ]
    }
}

/// A one-row matvec's [`QmvEnds`](crate::tape::step::QmvEnds), compiled in: its norm's
/// ([`RowNorm`](crate::tape::step::RowNorm)'s slots 8 and 9), whether its rows add into the
/// residual (10), take a bias (11), and their scale (12).
impl From<crate::tape::step::QmvEnds> for Vec<ConstantValue> {
    fn from(e: crate::tape::step::QmvEnds) -> Self {
        let norm = e.norm.into_iter().flat_map(Vec::from);
        let residual = e
            .residual
            .then(|| ConstantValue::boolean(ConstSlot::new(10), true));
        let bias = e
            .bias
            .then(|| ConstantValue::boolean(ConstSlot::new(11), true));
        let scale = e
            .scale
            .map(|s| ConstantValue::float(ConstSlot::new(12), s.get()));
        norm.chain(residual).chain(bias).chain(scale).collect()
    }
}

/// `KernelId::NormedGemv` (`gemv_normed_<T>_s_<G>`, `gemm.metal`): the GEMM's one row (slots 0 /
/// 1 / 2: M, N, K) and its folded norm's epsilon (5) and gain offset (6).
pub struct NormedGemvConstants {
    pub n: NDim,
    pub k: KDim,
    pub eps: crate::tape::step::Eps,
    pub offset: crate::tape::step::GainOffset,
}

impl From<NormedGemvConstants> for Vec<ConstantValue> {
    fn from(c: NormedGemvConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), 1),
            ConstantValue::uint(ConstSlot::new(1), c.n.get()),
            ConstantValue::uint(ConstSlot::new(2), c.k.get()),
            ConstantValue::float(ConstSlot::new(5), c.eps.get()),
            ConstantValue::float(ConstSlot::new(6), c.offset.get()),
        ]
    }
}

/// `KernelId::PackedGatherQmvFast` / `PackedGatherQmv` (`affine_gather_qmv[_fast]_*`): the
/// expert matvec's [`PackedQmvConstants`] and which rows it reads (slot 2: the output rows one
/// input row feeds).
pub struct PackedGatherQmvConstants {
    pub qmv: PackedQmvConstants,
    pub rows: GatherRows,
}

/// The rows a MoE gather matvec reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherRows {
    /// Each token's row, once per chosen expert.
    Tokens(TopK),
    /// Each (token, expert) pair's own row.
    Pairs,
}

impl From<PackedGatherQmvConstants> for Vec<ConstantValue> {
    fn from(c: PackedGatherQmvConstants) -> Self {
        let per_row = match c.rows {
            GatherRows::Tokens(k) => k.get(),
            GatherRows::Pairs => 1,
        };
        let mut v: Vec<ConstantValue> = c.qmv.into();
        v.push(ConstantValue::int(ConstSlot::new(2), per_row as i32));
        v
    }
}

/// `KernelId::MoeGateUpAct` (`affine_gather_qmv_gated[_fast]_*`, `Q` =
/// [`GatedGatherQmvConstants`]) and `KernelId::PackedQmvGated` (`affine_qmv_gated[_fast]_*`,
/// `Q` = [`PackedQmvConstants`]): the gate projection's matvec constants (the up's are the same)
/// and the activation (slot 3: 0 SiLU, 1 GELU, 2 SwiGLU-OAI, 3 an ungated expert's relu² of its
/// one projection — the gather form only, binding no up). The gather form additionally takes
/// the gpt-oss gate/up LINEAR biases: the lowering binds them at the kernel's buffer 14 and sets
/// slot 4 (`GATED_LINEAR_BIAS`), which this struct deliberately does NOT own — it is a MoE-bundle
/// fact, not a matvec one, and only the gathered command ever carries it.
pub struct PackedGatedQmvConstants<Q> {
    pub qmv: Q,
    pub act: scratchy_subtile::subtile_ir::ExpertBody,
}

impl<Q: Into<Vec<ConstantValue>>> From<PackedGatedQmvConstants<Q>> for Vec<ConstantValue> {
    fn from(c: PackedGatedQmvConstants<Q>) -> Self {
        use crate::tape::step::{GatedAct, UngatedAct};
        use scratchy_subtile::subtile_ir::ExpertBody;
        let act = match c.act {
            ExpertBody::Gated(GatedAct::Silu) => 0,
            ExpertBody::Gated(GatedAct::Gelu) => 1,
            // gpt-oss SwiGLU-OAI: `y = (clamp(u, ±7)+1) · min(g,7) ·
            // sigmoid(1.702·g)` — the ±7 limits are baked into the kernel's
            // `swiglu_oai_mul_f`, asserted equal to the config's
            // `swiglu_limit` at the bridge.
            ExpertBody::Gated(GatedAct::SwigluOai) => 2,
            ExpertBody::Ungated(UngatedAct::Relu2) => 3,
        };
        let mut v: Vec<ConstantValue> = c.qmv.into();
        v.push(ConstantValue::int(ConstSlot::new(3), act));
        v
    }
}

/// The gated MoE gather's matvec constants: the gather's ([`PackedGatherQmvConstants`]) and where
/// its pairs that share an expert run (slot 21).
pub struct GatedGatherQmvConstants {
    pub gather: PackedGatherQmvConstants,
    pub shared: SharedExperts,
}

impl From<GatedGatherQmvConstants> for Vec<ConstantValue> {
    fn from(c: GatedGatherQmvConstants) -> Self {
        let mut v: Vec<ConstantValue> = c.gather.into();
        v.push(c.shared.constant());
        v
    }
}

/// Where the gated MoE gather runs the (row, expert) pairs that share an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedExperts {
    /// Each pair in its own threadgroup: a bucket of many rows, whose experts take many pairs.
    /// An expert two pairs read costs two reads, but no pair scans the bucket's others.
    Apart,
    /// An expert's pairs one after another in the threadgroup of its first pair, which reads the
    /// expert's weights once: a bucket of a speculative verify step's few rows. Every threadgroup
    /// scans the bucket's every other pair for its expert, so the mode's cost grows with the
    /// square of the pair count while the reads it saves stay the few pairs that share one.
    InFirstPair,
}

impl SharedExperts {
    /// A bucket of `bucket_m` rows baking `pairs` (row, pick) pairs' choice: in the first pair at
    /// a verify-sized bucket of more than one row
    /// (`op_abi::METAL_SHARED_EXPERTS_FROM..=METAL_VERIFY_ROWS`) whose pairs are few enough for
    /// the mode's square-cost scan (`op_abi::METAL_SHARED_EXPERTS_MAX_PAIRS`).
    pub fn for_pairs(bucket_m: u32, pairs: u32) -> Self {
        use crate::op_abi::{
            METAL_SHARED_EXPERTS_FROM, METAL_SHARED_EXPERTS_MAX_PAIRS, METAL_VERIFY_ROWS,
        };
        match (METAL_SHARED_EXPERTS_FROM..=METAL_VERIFY_ROWS).contains(&bucket_m)
            && pairs <= METAL_SHARED_EXPERTS_MAX_PAIRS
        {
            true => Self::InFirstPair,
            false => Self::Apart,
        }
    }

    /// Slot 21: 0 apart, 1 in the first pair.
    pub fn constant(self) -> ConstantValue {
        ConstantValue::int(ConstSlot::new(21), i32::from(self == Self::InFirstPair))
    }
}

/// `KernelId::MoeDownCombine` (`affine_gather_qmv_combine[_fast]_*`): the down projection's
/// [`PackedQmvConstants`] and the experts each token chose (slot 2), whose rows it combines. The
/// gpt-oss down LINEAR biases ride the same rule as the gated kernel's: the lowering binds them
/// at buffer 10 and sets slot 6 (`COMBINE_LINEAR_BIAS`), outside this struct.
pub struct PackedCombineQmvConstants {
    pub qmv: PackedQmvConstants,
    pub top_k: TopK,
    /// What it computes as it stores each row: slot 18 a shared expert's gated rows, slot 19 the
    /// residual add (`COMBINE_GATE_SCALE` / `COMBINE_RESIDUAL`). Unset when it stores the sum alone.
    pub gate_scale: bool,
    pub residual: bool,
    /// Whether each pair's down input row is where a sorted bake's sort put it, read through its
    /// `pos` at buffer 11 (slot 22, `COMBINE_ROWS_SORTED`).
    pub sorted_rows: bool,
}

impl From<PackedCombineQmvConstants> for Vec<ConstantValue> {
    fn from(c: PackedCombineQmvConstants) -> Self {
        let mut v: Vec<ConstantValue> = c.qmv.into();
        v.push(ConstantValue::int(ConstSlot::new(2), c.top_k.get() as i32));
        v.extend(
            c.gate_scale
                .then(|| ConstantValue::boolean(ConstSlot::new(18), true)),
        );
        v.extend(
            c.residual
                .then(|| ConstantValue::boolean(ConstSlot::new(19), true)),
        );
        v.extend(
            c.sorted_rows
                .then(|| ConstantValue::boolean(ConstSlot::new(22), true)),
        );
        v
    }
}

/// `KernelId::PackedQmvWide` — the small-M band matvec. Same K/N
/// slots as the other qmv kernels plus the bucket's M at slot 7
/// (`QMV_WIDE_M`), baked like K/N.
pub struct PackedQmvWideConstants {
    pub k: KDimI32,
    pub n: NDimI32,
    pub m: MDimI32,
    pub codes: CodesLayout,
}

impl From<PackedQmvWideConstants> for Vec<ConstantValue> {
    fn from(c: PackedQmvWideConstants) -> Self {
        let mut v = vec![
            ConstantValue::int(AFFINE_K, c.k.get()),
            ConstantValue::int(AFFINE_N, c.n.get()),
            ConstantValue::int(ConstSlot::new(7), c.m.get()),
        ];
        v.extend(c.codes.constants());
        v
    }
}

// ── MoE routing ───────────────────────────────────────────────────

/// `KernelId::Softmax` (`block_softmax_precise_<T>`, `topk_renorm_<T>`, `softmax.metal`): the
/// scores a row holds.
pub struct SoftmaxConstants {
    pub row: ScoresRow,
}

/// A MoE score row: every expert's, or the chosen top-k's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoresRow {
    Experts(NumExperts),
    TopK(TopK),
}

impl From<SoftmaxConstants> for Vec<ConstantValue> {
    fn from(c: SoftmaxConstants) -> Self {
        let width = match c.row {
            ScoresRow::Experts(e) => e.get(),
            ScoresRow::TopK(k) => k.get(),
        };
        vec![ConstantValue::int(ConstSlot::new(0), width as i32)]
    }
}

/// `KernelId::ArgPartitionTopK` (`c_arg_block_sort_*`): MLX `block_sort` over contiguous rows of
/// the router's experts — slot 0 the sorted axis's size, 1 / 2 its in / out stride, 3 / 4 the row
/// strides.
pub struct ArgsortConstants {
    pub experts: NumExperts,
}

impl From<ArgsortConstants> for Vec<ConstantValue> {
    fn from(c: ArgsortConstants) -> Self {
        let e = c.experts.get() as i32;
        [e, 1, 1, e, e]
            .into_iter()
            .zip(0..)
            .map(|(v, slot)| ConstantValue::int(ConstSlot::new(slot), v))
            .collect()
    }
}

/// `KernelId::SliceTrailingColsU32` (`slice_trailing_cols_u32`) and `KernelId::TakeAlongAxis`
/// (`take_along_axis_2d_contig_<T>`): the router's experts (slot 0) and the top-k it keeps of
/// them (slot 1).
pub struct MoeTopKConstants {
    pub experts: NumExperts,
    pub top_k: TopK,
}

impl From<MoeTopKConstants> for Vec<ConstantValue> {
    fn from(c: MoeTopKConstants) -> Self {
        vec![
            ConstantValue::int(ConstSlot::new(0), c.experts.get() as i32),
            ConstantValue::int(ConstSlot::new(1), c.top_k.get() as i32),
        ]
    }
}

/// `KernelId::MoeRoute` (`moe_route_<T>_bn<bn>`, `moe_route.metal`): the experts a router scores
/// (slot 0), the top-k it keeps (slot 1), and its program — the pre over the experts (slot 2:
/// 0 none, 1 softmax, 2 F32 sigmoid + correction bias, 3 F32 logit + linear bias), the scores'
/// scale (slot 3, set only when they scale), what follows (slot 4: 0 nothing, 1 softmax, 2
/// renorm), the per-expert scale (slot 5), and the last scale (slot 6, set only when they take
/// one).
pub struct MoeRouteConstants {
    pub experts: NumExperts,
    pub top_k: TopK,
    pub program: crate::tape::step::RouteProgram,
}

/// A routing program's pre and post codes, as both routing kernels read them.
fn route_codes(p: &crate::tape::step::RouteProgram) -> (i32, i32) {
    use crate::tape::step::{RoutePost, RoutePre};
    let pre = match p.pre {
        RoutePre::None => 0,
        RoutePre::Softmax => 1,
        RoutePre::SigmoidBias(_) => 2,
        // gpt-oss: the F32 linear router bias added on the fly — the biased values order the
        // top-k picks AND are read back as the gathered scores.
        RoutePre::Bias(_) => 3,
    };
    let post = match p.post {
        RoutePost::None => 0,
        RoutePost::Softmax => 1,
        RoutePost::Renorm => 2,
    };
    (pre, post)
}

impl From<MoeRouteConstants> for Vec<ConstantValue> {
    fn from(c: MoeRouteConstants) -> Self {
        let p = c.program;
        let (pre, post) = route_codes(&p);
        let mut v = vec![
            ConstantValue::int(ConstSlot::new(0), c.experts.get() as i32),
            ConstantValue::int(ConstSlot::new(1), c.top_k.get() as i32),
            ConstantValue::int(ConstSlot::new(2), pre),
        ];
        v.extend(
            p.scale
                .map(|s| ConstantValue::float(ConstSlot::new(3), s.get())),
        );
        v.push(ConstantValue::int(ConstSlot::new(4), post));
        v.push(ConstantValue::int(
            ConstSlot::new(5),
            i32::from(p.expert_scale.is_some()),
        ));
        v.extend(
            p.post_scale
                .map(|s| ConstantValue::float(ConstSlot::new(6), s.get())),
        );
        v
    }
}

/// A routed expert kernel's routing (`MetalFusion::MoeRouted`, `quantized_qmv.metal` slots
/// 13-17 and 20): the experts, and the [`MoeRouteConstants`] program — the pre over the experts
/// (0 none, 1 softmax, 2 F32 sigmoid + correction bias, 3 F32 logit + linear bias), the scores'
/// scale, their last step, the per-expert scale, the last scale.
pub struct RoutedConstants {
    pub experts: NumExperts,
    pub program: crate::tape::step::RouteProgram,
}

impl From<RoutedConstants> for Vec<ConstantValue> {
    fn from(c: RoutedConstants) -> Self {
        let p = c.program;
        let (pre, post) = route_codes(&p);
        let mut v = vec![
            ConstantValue::int(ConstSlot::new(13), c.experts.get() as i32),
            ConstantValue::int(ConstSlot::new(14), pre),
        ];
        v.extend(
            p.scale
                .map(|s| ConstantValue::float(ConstSlot::new(15), s.get())),
        );
        v.push(ConstantValue::int(ConstSlot::new(16), post));
        v.push(ConstantValue::boolean(
            ConstSlot::new(17),
            p.expert_scale.is_some(),
        ));
        v.extend(
            p.post_scale
                .map(|s| ConstantValue::float(ConstSlot::new(20), s.get())),
        );
        v
    }
}

// ── MLX-affine QMM_T (prefill matmul) ─────────────────────────────

/// `KernelId::PackedQmmT` / `PackedQmmTNax`
/// (`quantized_qmm.metal` / `quantized_qmm_nax.metal`; constants
/// declared as signed `int`).
pub struct PackedQmmTConstants {
    pub k: KDimI32,
    pub n: NDimI32,
    pub m: MDimI32,
    pub codes: CodesLayout,
}

impl From<PackedQmmTConstants> for Vec<ConstantValue> {
    fn from(c: PackedQmmTConstants) -> Self {
        let mut v = vec![
            ConstantValue::int(AFFINE_K, c.k.get()),
            ConstantValue::int(AFFINE_N, c.n.get()),
            ConstantValue::int(ConstSlot::new(2), c.m.get()),
        ];
        v.extend(c.codes.constants());
        v
    }
}

/// `KernelId::HeadMatmul` from its matvec/matmul boundary on: `affine_qmm_t` a head
/// (`quantized_qmm.metal`'s QMM_HEADS mode), each
/// head's `k`-lane part of a `heads * in_stride`-wide input row times its `n`-row weight block
/// (slots 6 and 8 beside the matmul's; the matrix unit's `affine_qmm_t_nax` takes them alike).
pub struct PackedHeadQmmTConstants {
    pub qmm: PackedQmmTConstants,
    pub heads: NumQHeads,
    pub in_stride: crate::tape::ids::RowStride,
    /// Slot 7: a head's output lanes, where wider than its `n` (unset: `n`).
    pub out_stride: Option<crate::tape::ids::RowStride>,
}

impl From<PackedHeadQmmTConstants> for Vec<ConstantValue> {
    fn from(c: PackedHeadQmmTConstants) -> Self {
        let mut v: Vec<ConstantValue> = c.qmm.into();
        v.push(ConstantValue::int(ConstSlot::new(6), c.heads.get() as i32));
        if let Some(out) = c.out_stride {
            v.push(ConstantValue::int(ConstSlot::new(7), out.get() as i32));
        }
        v.push(ConstantValue::int(
            ConstSlot::new(8),
            c.in_stride.get() as i32,
        ));
        v
    }
}

// ── MLX-affine QMM_T SplitK ───────────────────────────────────────

/// `KernelId::PackedQmmTSplitK`. The `k_partition_size` slot was the
/// historical mistake — omitting it leaves the partition stride
/// undefined and every layer's prefill output is garbage. Exhaustive
/// struct so it can't be omitted.
pub struct PackedQmmTSplitKConstants {
    pub k: KDimI32,
    pub n: NDimI32,
    pub m: MDimI32,
    pub k_partition_size: KPartitionSizeI32,
    pub codes: CodesLayout,
}

impl From<PackedQmmTSplitKConstants> for Vec<ConstantValue> {
    fn from(c: PackedQmmTSplitKConstants) -> Self {
        let mut v = vec![
            ConstantValue::int(AFFINE_K, c.k.get()),
            ConstantValue::int(AFFINE_N, c.n.get()),
            ConstantValue::int(ConstSlot::new(2), c.m.get()),
            ConstantValue::int(ConstSlot::new(3), c.k_partition_size.get()),
        ];
        v.extend(c.codes.constants());
        v
    }
}

// ── SplitKReduceSum ────────────────────────────────────────────────

/// `KernelId::SplitKReduceSum`
/// (`quantized_splitk_reduce.metal::splitk_reduce_sum_<dtype>`).
pub struct SplitKReduceSumConstants {
    pub bucket_m: BucketM,
    pub n: NDim,
    pub split_k: SplitK,
}

impl From<SplitKReduceSumConstants> for Vec<ConstantValue> {
    fn from(c: SplitKReduceSumConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.bucket_m.get()),
            ConstantValue::uint(ConstSlot::new(1), c.n.get()),
            ConstantValue::uint(ConstSlot::new(2), c.split_k.get()),
        ]
    }
}

// ── SiluMul ────────────────────────────────────────────────────────

/// `KernelId::SiluMul` (`silu_mul.metal::silu_mul_<dtype>`).
/// `n = M * intermediate_size` — total output elements.
pub struct SiluMulConstants {
    pub n: HiddenSize,
}

impl From<SiluMulConstants> for Vec<ConstantValue> {
    fn from(c: SiluMulConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(0), c.n.get())]
    }
}

// ── Multi-head latent attention, its column window and its per-head matmul ─────

/// `KernelId::SliceCols` (`slice_cols_<dtype>`, `slice_cols.metal`).
pub struct SliceColsConstants {
    pub in_cols: ActivationWidth,
    pub offset: crate::tape::step::ColOffset,
    pub cols: ActivationWidth,
    pub elements: ElementCount,
}

impl From<SliceColsConstants> for Vec<ConstantValue> {
    fn from(c: SliceColsConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.in_cols.get()),
            ConstantValue::uint(ConstSlot::new(1), c.offset.get()),
            ConstantValue::uint(ConstSlot::new(2), c.cols.get()),
            ConstantValue::uint(ConstSlot::new(3), c.elements.get()),
        ]
    }
}

/// `KernelId::HeadMatmul` (`head_qmv_*` / `head_mv_*`, `head_matmul.metal`): the heads, the
/// lanes each row dots, a head's output lanes and input part, and an affine weight's group and
/// code width (slots 4 / 5, set for the affine kernels alone).
pub struct HeadMatmulConstants {
    pub heads: NumQHeads,
    pub k: KDim,
    pub n_head: NDim,
    pub in_stride: RowStride,
    /// A threadgroup's simdgroups (slot 6) and the output rows each computes (slot 7).
    pub simdgroups: crate::tape::ids::SimdgroupCount,
    pub rows_per_simdgroup: crate::tape::ids::RowsPerSimdgroup,
    pub affine: Option<(
        crate::tape::ids::PackedGroupSize,
        crate::tape::ids::PackedBits,
    )>,
}

impl From<HeadMatmulConstants> for Vec<ConstantValue> {
    fn from(c: HeadMatmulConstants) -> Self {
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.heads.get()),
            ConstantValue::uint(ConstSlot::new(1), c.k.get()),
            ConstantValue::uint(ConstSlot::new(2), c.n_head.get()),
            ConstantValue::uint(ConstSlot::new(3), c.in_stride.get()),
            ConstantValue::uint(ConstSlot::new(6), c.simdgroups.get()),
            ConstantValue::uint(ConstSlot::new(7), c.rows_per_simdgroup.get()),
        ];
        if let Some((group, bits)) = c.affine {
            v.push(ConstantValue::uint(ConstSlot::new(4), group.get()));
            v.push(ConstantValue::uint(ConstSlot::new(5), bits.get()));
        }
        v
    }
}

/// The paged cache an MLA kernel reads or writes: its block's rows, the chunks it is held in, and
/// the lanes of a row its K store holds (`mla.metal` slots 4 to 6 and 14; slot 5, the block
/// table's stride, is the tape's KV cap rung; slot 23, the block index bits of a block-table
/// entry, is [`crate::UNROTATED_BLOCK_BIT`]'s complement).
#[derive(Clone, Copy)]
pub struct MlaCacheConstants {
    pub block_size: BlockSize,
    pub blocks_per_chunk: BlocksPerChunk,
    pub half_row: crate::tape::ids::HalfRow,
}

/// How an MLA attention spreads over threadgroups: the query heads one serves, and its
/// simdgroups.
#[derive(Clone, Copy)]
pub struct MlaAttendTiling {
    pub heads_per_tg: NumQHeads,
    pub simdgroups: crate::tape::ids::SimdgroupCount,
    /// The partitions each sequence's cached rows split into: one writes the output, more write
    /// partials (each `partial` elements) a merge of `merge_threads` threads a head combines.
    pub parts: crate::tape::ids::KvPartitions,
    pub partial: crate::tape::ids::PartialStride,
    pub merge_threads: crate::tape::ids::ThreadCount,
}

/// The unit a tiled MLA attention's products run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaTileUnit {
    /// Simdgroup MMA (`mla.metal`'s `mla_attend_tiles`).
    Simdgroup,
    /// The matrix unit, M5+ (`mla_nax.metal`'s `mla_attend_tiles_nax`).
    Matrix,
}

impl MlaTileUnit {
    /// The edge of the unit's fragment (`mla.metal` slot 19): a query part's, a row half's and a
    /// page group's lanes are whole fragments.
    const fn fragment(self) -> u32 {
        match self {
            Self::Simdgroup => 8,
            Self::Matrix => 16,
        }
    }

    /// The lanes of one P @ V op (slot 21): the matrix unit's. A simdgroup MMA's is a fragment.
    const fn slice(self) -> Option<u32> {
        match self {
            Self::Simdgroup => None,
            Self::Matrix => Some(32),
        }
    }

    /// The lanes one op of a warp's output takes.
    const fn op_lanes(self) -> u32 {
        match self.slice() {
            Some(slice) => slice,
            None => self.fragment(),
        }
    }

    /// The queries of a block (slot 20): two fragments' rows on a simdgroup MMA, one on the matrix
    /// unit (whose ops' destinations lie as a row of fragments).
    const fn block_rows(self) -> u32 {
        match self {
            Self::Simdgroup => 2 * self.fragment(),
            Self::Matrix => self.fragment(),
        }
    }

    /// The query blocks of a threadgroup (slot 18). The simdgroup MMA's one block's queries fit
    /// its threadgroup memory beside a step's scores, so its warps read them from there.
    /// Hand-tuned: measured on GLM-4.7-Flash's geometry on an M3 Pro, 2048 queries' rows over as
    /// many cached, 16-row pages: one block 24.6 ms a layer, two (their queries read from device
    /// memory) 29.7.
    const fn blocks(self) -> u32 {
        match self {
            Self::Simdgroup => 1,
            Self::Matrix => 4,
        }
    }

    /// The most cached rows a warp scores a step (slot 17): a page group, at most a page. The
    /// simdgroup MMA's two fragments' rows keep a step's scores beside its staged queries in
    /// threadgroup memory. Hand-tuned: measured on GLM-4.7-Flash's geometry on an M3 Pro, 2048
    /// queries' rows over as many cached, 32-row pages: 16 rows 24.0 ms a layer, 32 rows (its
    /// queries read from device memory) 29.5. The matrix unit's are hand-picked, not swept.
    const fn keys(self) -> u32 {
        match self {
            Self::Simdgroup => 2 * self.fragment(),
            Self::Matrix => 32,
        }
    }

    /// The latent lanes of a warp's output, of a `latent`-lane latent: the simdgroup MMA's
    /// [`MLA_TILE_WARP_LANES`] (all of a narrower latent's), the matrix unit's
    /// [`MLA_TILE_MATRIX_OPS`] ops'.
    fn warp_lanes(self, latent: u32) -> u32 {
        match self {
            Self::Simdgroup => latent.min(MLA_TILE_WARP_LANES),
            Self::Matrix => MLA_TILE_MATRIX_OPS * self.op_lanes(),
        }
    }
}

/// The latent lanes of a simdgroup-MMA tiled MLA attention's output one warp accumulates (16
/// queries' worth: a thread's `lanes / 2` f32 registers). Hand-tuned: measured on GLM-4.7-Flash's
/// geometry on a base M5, 2048 queries' rows over as many cached, 32-row page groups: 64 lanes
/// 37.4 ms a layer, 128 lanes 40.8.
const MLA_TILE_WARP_LANES: u32 = 64;

/// The P @ V ops of a matrix-unit tiled MLA attention's warp, each [`MlaTileUnit::slice`] lanes
/// of its output. Hand-picked, not swept.
const MLA_TILE_MATRIX_OPS: u32 = 4;

/// How a tiled MLA attention (a prefill-shaped bucket's) spreads a threadgroup's queries over its
/// warps: its unit's blocks of queries, each `latent / warp_lanes` warps, a warp the output's
/// `warp_lanes` latent lanes and a step's `keys` cached rows (one page group). Only
/// [`Self::new`] makes one, so every tile is of a shape its kernel takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaAttendTiles {
    unit: MlaTileUnit,
    warp_lanes: crate::tape::ids::WarpLanes,
    keys: crate::tape::ids::KeysPerStep,
    warps: crate::tape::ids::SimdgroupCount,
}

impl MlaAttendTiles {
    /// The tile on `unit` of `mla`'s attention over `cache`'s pages. `None` where the unit's
    /// kernel does not take the shape: a latent not of whole warp slices, a row's halves or the
    /// rope part not of whole ops (fragments; the matrix unit's P @ V slices), a page its page
    /// groups do not tile, more warps than a threadgroup holds.
    pub fn new(
        unit: MlaTileUnit,
        mla: &crate::tape::step::Mla,
        cache: &MlaCacheConstants,
    ) -> Option<Self> {
        let latent = mla.latent().get();
        let block_size = cache.block_size.get();
        let fragment = unit.fragment();
        let op = unit.op_lanes();
        let warp_lanes = unit.warp_lanes(latent);
        let keys = block_size.min(unit.keys());
        let warps = unit.blocks() * latent / warp_lanes.max(1);
        let shaped = warp_lanes.is_multiple_of(op)
            && latent.is_multiple_of(warp_lanes)
            && cache.half_row.get().is_multiple_of(op)
            && mla.rope().get().is_multiple_of(fragment)
            && keys.is_multiple_of(fragment)
            && block_size.is_multiple_of(keys)
            && warps <= crate::tape::lowering::MAX_SIMDGROUPS_PER_THREADGROUP;
        shaped.then_some(Self {
            unit,
            warp_lanes: crate::tape::ids::WarpLanes::new(warp_lanes),
            keys: crate::tape::ids::KeysPerStep::new(keys),
            warps: crate::tape::ids::SimdgroupCount::new(warps),
        })
    }

    /// The unit the tile's products run on.
    pub const fn unit(self) -> MlaTileUnit {
        self.unit
    }

    /// The queries a threadgroup takes.
    pub const fn queries(self) -> crate::tape::ids::TileQueries {
        crate::tape::ids::TileQueries::new(self.unit.block_rows() * self.unit.blocks())
    }

    /// A threadgroup's threads.
    pub fn threads(self) -> crate::tape::ids::ThreadCount {
        crate::tape::ids::ThreadCount::new(32 * self.warps.get())
    }

    /// The kernel's library and symbol at activation dtype `act`.
    pub fn kernel(self, act: crate::tape::lowered::MetalDtype) -> (&'static str, &'static str) {
        use crate::tape::lowered::MetalDtype::Bf16;
        match (self.unit, act) {
            (MlaTileUnit::Simdgroup, Bf16) => ("mla", "mla_attend_tiles_bf16"),
            (MlaTileUnit::Simdgroup, _) => ("mla", "mla_attend_tiles_f16"),
            (MlaTileUnit::Matrix, Bf16) => ("mla_nax", "mla_attend_tiles_nax_bf16"),
            (MlaTileUnit::Matrix, _) => ("mla_nax", "mla_attend_tiles_nax_f16"),
        }
    }

    /// The tile's slots (`mla.metal` 16 to 22).
    fn constants(self) -> impl Iterator<Item = ConstantValue> {
        let u = self.unit;
        [
            Some((16, self.warp_lanes.get())),
            Some((17, self.keys.get())),
            Some((18, u.blocks())),
            Some((19, u.fragment())),
            Some((20, u.block_rows())),
            u.slice().map(|slice| (21, slice)),
            Some((22, crate::tape::targets::THREADGROUP_MEMORY_BYTES)),
        ]
        .into_iter()
        .flatten()
        .map(|(slot, value)| ConstantValue::uint(ConstSlot::new(slot), value))
    }
}

/// How an MLA attention's kernel spreads its work: a row-parallel one's (a decode-shaped bucket's,
/// and its merge's), or a tiled one's.
#[derive(Clone, Copy)]
pub enum MlaAttendKernel {
    Rows(MlaAttendTiling),
    Tiles(MlaAttendTiles),
}

/// The keys an MLA attention reads of each sequence's cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaReach {
    /// Every row up to its query's own: the absorbed form's whole attention.
    Causal,
    /// The cached prefix alone (the rows before the step's own), each `(row, head)`'s log-sum-exp
    /// of its scaled scores written beside its output (slot 24): the un-absorbed form's attention
    /// over the prefix, whose softmax its dense attention over the step's own rows continues.
    Prefix,
}

/// An MLA attention's kernel and its reach.
#[derive(Clone, Copy)]
pub struct MlaAttend {
    pub kernel: MlaAttendKernel,
    pub reach: MlaReach,
}

/// `KernelId::MlaRopeQ` / `MlaAppend` / `MlaAttend` (`mla.metal`): the geometry (slots 0 to 3),
/// the cache (4 to 6, the writer's and the attention's), and the attention's and its merge's: the
/// softmax scale (7) and its kernel's tiling (8 to 12 a row-parallel one's, 16 to 22 a tiled
/// one's) and its reach (24); a row kernel's, its threads and pairing (13, 15).
pub struct MlaConstants {
    pub mla: crate::tape::step::Mla,
    pub cache: Option<MlaCacheConstants>,
    pub attend: Option<MlaAttend>,
    /// A row kernel's: the query rotation's and the cache write's.
    pub row: Option<MlaRowConstants>,
}

/// An MLA row kernel's threads (`mla.metal` slot 13) and its rope's lane pairing (slot 15).
#[derive(Clone, Copy)]
pub struct MlaRowConstants {
    pub threads: crate::tape::ids::ThreadCount,
    pub pairing: MlaPairing,
}

/// How an MLA rope pairs its lanes, as `mla.metal`'s PAIRING slot takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaPairing {
    /// Adjacent lanes `(2i, 2i + 1)`.
    Interleaved,
    /// The rope part's halves `(i, i + rope / 2)` (NeoX).
    Halves,
}

impl MlaPairing {
    /// The pairing of a model's rope, when an MLA kernel takes it: proportional rope pairs across
    /// a whole head, which a latent attention's rope part is not.
    pub fn of(pairing: scratchy_ir::model_facts::RopePairing) -> Option<Self> {
        use scratchy_ir::model_facts::RopePairing as P;
        match pairing {
            P::Interleaved => Some(Self::Interleaved),
            P::Standard => Some(Self::Halves),
            P::Proportional => None,
        }
    }

    const fn slot_value(self) -> u32 {
        match self {
            Self::Interleaved => 0,
            Self::Halves => 1,
        }
    }
}

impl From<MlaConstants> for Vec<ConstantValue> {
    fn from(c: MlaConstants) -> Self {
        let m = c.mla;
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), m.heads().get()),
            ConstantValue::uint(ConstSlot::new(1), m.latent().get()),
            ConstantValue::uint(ConstSlot::new(2), m.nope().get()),
            ConstantValue::uint(ConstSlot::new(3), m.rope().get()),
        ];
        if let Some(cache) = c.cache {
            v.push(ConstantValue::uint(
                ConstSlot::new(4),
                cache.block_size.get(),
            ));
            v.push(ConstantValue::kv_cap(ConstSlot::new(5)));
            v.push(ConstantValue::uint(
                ConstSlot::new(6),
                cache.blocks_per_chunk.get(),
            ));
            v.push(ConstantValue::uint(
                ConstSlot::new(14),
                cache.half_row.get(),
            ));
            v.push(ConstantValue::uint(
                ConstSlot::new(23),
                !crate::UNROTATED_BLOCK_BIT,
            ));
        }
        if let Some(MlaAttend { kernel, reach }) = c.attend {
            v.push(ConstantValue::float(ConstSlot::new(7), m.scale().get()));
            if reach == MlaReach::Prefix {
                v.push(ConstantValue::uint(ConstSlot::new(24), 1));
            }
            match kernel {
                MlaAttendKernel::Rows(t) => {
                    v.push(ConstantValue::uint(ConstSlot::new(8), t.heads_per_tg.get()));
                    v.push(ConstantValue::uint(ConstSlot::new(9), t.simdgroups.get()));
                    v.push(ConstantValue::uint(ConstSlot::new(10), t.parts.get()));
                    v.push(ConstantValue::uint(ConstSlot::new(11), t.partial.get()));
                    v.push(ConstantValue::uint(
                        ConstSlot::new(12),
                        t.merge_threads.get(),
                    ));
                }
                MlaAttendKernel::Tiles(t) => v.extend(t.constants()),
            }
        }
        if let Some(row) = c.row {
            v.push(ConstantValue::uint(ConstSlot::new(13), row.threads.get()));
            v.push(ConstantValue::uint(
                ConstSlot::new(15),
                row.pairing.slot_value(),
            ));
        }
        v
    }
}

// ── GateApply / GateSplit (Qwen3.5 attention output gate) ─────────

/// `KernelId::GateApply` (`gate_apply.metal::gate_apply_<dtype>`).
/// `n = M * num_heads * head_dim` — total output elements. Same single
/// `n` constant as `SiluMulConstants`, kept distinct for clarity.
pub type GateApplyConstants = SiluMulConstants;

/// `KernelId::GateSplit` (`gate_split.metal::gate_split_<dtype>`).
/// `n` = per-output element count (`M * num_heads * head_dim`);
/// `head_dim` / `num_heads` drive the per-head interleaved source index.
pub struct GateSplitConstants {
    pub n: HiddenSize,
    pub head_dim: u32,
    pub num_heads: u32,
}

impl From<GateSplitConstants> for Vec<ConstantValue> {
    fn from(c: GateSplitConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.n.get()),
            ConstantValue::uint(ConstSlot::new(1), c.head_dim),
            ConstantValue::uint(ConstSlot::new(2), c.num_heads),
        ]
    }
}

/// `KernelId::GateScale` (`gate_scale.metal::gate_scale_<dtype>`).
/// `n` = total output elements (`M * hidden_size`); `cols` =
/// `hidden_size` — the gate's row index for the `[T, 1]` broadcast is
/// `gid / cols`.
pub struct GateScaleConstants {
    pub n: HiddenSize,
    pub cols: u32,
}

impl From<GateScaleConstants> for Vec<ConstantValue> {
    fn from(c: GateScaleConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.n.get()),
            ConstantValue::uint(ConstSlot::new(1), c.cols),
        ]
    }
}

// ── PackedEmbed (MLX-affine int4 embedding lookup) ────────────────

/// `KernelId::PackedEmbed`
/// (`quantized_dequantize.metal::affine_embed_<dtype>_gs_<gs>_b_4`).
pub struct PackedEmbedConstants {
    pub hidden_size: HiddenSize,
    pub codes: CodesLayout,
}

impl From<PackedEmbedConstants> for Vec<ConstantValue> {
    fn from(c: PackedEmbedConstants) -> Self {
        let mut v = vec![ConstantValue::uint(ConstSlot::new(0), c.hidden_size.get())];
        v.extend(c.codes.constants());
        v
    }
}

// ── GatherSampledRows / PutSampledRowsBack ───────────────────────

/// `KernelId::GatherSampledRows` and `KernelId::PutSampledRowsBack`
/// share the single-`row_stride` constant layout
/// (`gather_sampled_rows_<dtype>_specialized` and
/// `put_sampled_rows_back_<dtype>_specialized`).
pub struct SampleRowsConstants {
    pub row_stride: RowStride,
}

impl From<SampleRowsConstants> for Vec<ConstantValue> {
    fn from(c: SampleRowsConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(0), c.row_stride.get())]
    }
}

// ── FusedGateUpSiluMul (decode + prefill) ─────────────────────────

/// `KernelId::FusedGateUpSiluMul` decode branch
/// (`fused_gate_up_silu_mul_..._specialized`, decode `bucket_m == 1`).
/// Slots are 3/4/5 — the prefill branch uses 6/7/8, so the two are
/// distinct struct types.
pub struct FusedGateUpSiluMulDecodeConstants {
    pub bucket_m: BucketM,
    pub intermediate_size: IntermediateSize,
    pub q_size: QSize,
    /// GELU (Gemma GeGLU) vs SiLU (SwiGLU) activation. Slot 9; default
    /// false keeps existing SwiGLU dispatches bit-identical.
    pub is_gelu: bool,
}

impl From<FusedGateUpSiluMulDecodeConstants> for Vec<ConstantValue> {
    fn from(c: FusedGateUpSiluMulDecodeConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(3), c.bucket_m.get()),
            ConstantValue::uint(ConstSlot::new(4), c.intermediate_size.get()),
            ConstantValue::uint(ConstSlot::new(5), c.q_size.get()),
            ConstantValue::boolean(ConstSlot::new(9), c.is_gelu),
        ]
    }
}

/// `KernelId::FusedGateUpSiluMul` prefill branch
/// (`fused_gate_up_silu_mul_gemm_steel_..._specialized`).
pub struct FusedGateUpSiluMulPrefillConstants {
    pub bucket_m: BucketM,
    pub intermediate_size: IntermediateSize,
    pub q_size: QSize,
    /// GELU vs SiLU activation. Slot 10; default false.
    pub is_gelu: bool,
}

impl From<FusedGateUpSiluMulPrefillConstants> for Vec<ConstantValue> {
    fn from(c: FusedGateUpSiluMulPrefillConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(6), c.bucket_m.get()),
            ConstantValue::uint(ConstSlot::new(7), c.intermediate_size.get()),
            ConstantValue::uint(ConstSlot::new(8), c.q_size.get()),
            ConstantValue::boolean(ConstSlot::new(10), c.is_gelu),
        ]
    }
}

// ── MoE grouping (`moe_group.metal`) ──────────────────────────────

/// The threads of a `moe_group_offsets` threadgroup (`moe_group.metal` slot 5, `MG_THREADS`, the
/// dispatch's): the first one's histogram strides them over the pairs.
pub const MOE_GROUP_OFFSETS_THREADS: u32 = 256;

// ── Off-tape logits kernels ────────────────────────────────────────

/// `argmax.metal`'s threads a row (slot 2): the threadgroup its dispatch runs,
/// [`crate::argmax::ARGMAX_DEFAULT_TG_SIZE`].
fn argmax_threads() -> ConstantValue {
    ConstantValue::uint(
        ConstSlot::new(2),
        crate::argmax::ARGMAX_DEFAULT_TG_SIZE as u32,
    )
}

/// `argmax.metal` slot 0: the logits per row (and slot 2, its threads).
pub struct ArgmaxConstants {
    pub vocab: crate::tape::ids::LogitsWidth,
}

impl From<ArgmaxConstants> for Vec<ConstantValue> {
    fn from(c: ArgmaxConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.vocab.get()),
            argmax_threads(),
        ]
    }
}

/// `argmax_split` (`argmax.metal`): slot 0 the logits of a row's prefix, slot 1 those of its
/// suffix (and slot 2, its threads).
pub struct ArgmaxSplitConstants {
    pub prefix: crate::tape::ids::LogitsWidth,
    pub suffix: crate::tape::ids::LogitsWidth,
}

impl From<ArgmaxSplitConstants> for Vec<ConstantValue> {
    fn from(c: ArgmaxSplitConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.prefix.get()),
            ConstantValue::uint(ConstSlot::new(1), c.suffix.get()),
            argmax_threads(),
        ]
    }
}

/// `logprobs.metal`: slot 0 the logits per row, slot 1 a threadgroup's threads
/// ([`crate::logprobs::THREADS`]), slot 2 the top tokens an entry scores
/// ([`crate::logprobs::TOP`]).
pub struct LogprobsConstants {
    pub vocab: crate::tape::ids::LogitsWidth,
}

impl From<LogprobsConstants> for Vec<ConstantValue> {
    fn from(c: LogprobsConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.vocab.get()),
            ConstantValue::uint(ConstSlot::new(1), crate::logprobs::THREADS as u32),
            ConstantValue::uint(ConstSlot::new(2), crate::logprobs::TOP as u32),
        ]
    }
}

/// `grammar_mask.metal`: slot 0 the logits per row, slot 1 the allow-bitset row stride, slot 2
/// the threads a row ([`crate::grammar_mask::GRAMMAR_MASK_TG_SIZE`], the dispatch's).
pub struct GrammarMaskConstants {
    pub vocab: crate::tape::ids::LogitsWidth,
    pub words_per_row: crate::tape::ids::BitsetWords,
}

impl From<GrammarMaskConstants> for Vec<ConstantValue> {
    fn from(c: GrammarMaskConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.vocab.get()),
            ConstantValue::uint(ConstSlot::new(1), c.words_per_row.get()),
            ConstantValue::uint(
                ConstSlot::new(2),
                crate::grammar_mask::GRAMMAR_MASK_TG_SIZE as u32,
            ),
        ]
    }
}

/// `sampling.metal`: slot 0 the logits per row, slot 1 whether the telemetry spill is compiled
/// in (`sample_softmax_materialize` / `sample_finalize` only), and on every stage the sampler's
/// own geometry (`crate::sampling`): slot 2 a threadgroup's threads, slot 3 the candidates a row
/// keeps at most, slot 4 the simdgroup width, slot 5 a row's `row_state` words.
pub struct SamplerConstants {
    pub vocab: crate::tape::ids::LogitsWidth,
    pub telemetry: Option<bool>,
}

impl From<SamplerConstants> for Vec<ConstantValue> {
    fn from(c: SamplerConstants) -> Self {
        use crate::sampling::{
            ROW_STATE_LEN, SAMPLER_MAX_CANDIDATES, SAMPLER_TG_SIZE, SAMPLER_WARP_SIZE,
        };
        let vocab = ConstantValue::uint(ConstSlot::new(0), c.vocab.get());
        let telemetry = c
            .telemetry
            .map(|t| ConstantValue::boolean(ConstSlot::new(1), t));
        let geometry = [
            ConstantValue::int(ConstSlot::new(2), SAMPLER_TG_SIZE as i32),
            ConstantValue::int(ConstSlot::new(3), SAMPLER_MAX_CANDIDATES as i32),
            ConstantValue::int(ConstSlot::new(4), SAMPLER_WARP_SIZE as i32),
            ConstantValue::int(ConstSlot::new(5), ROW_STATE_LEN as i32),
        ];
        std::iter::once(vocab)
            .chain(telemetry)
            .chain(geometry)
            .collect()
    }
}

/// `mtp_chain.metal`: slot 0 a multi-token-prediction head's hidden width, slot 1 its drafts a
/// step, slot 2 the width of its rotary cos/sin rows (0: its rope reads positions), slot 3 the
/// threads a sequence ([`crate::mtp_chain::MTP_CHAIN_THREADS`], the dispatch's).
#[derive(Clone, Copy)]
pub struct MtpChainConstants {
    pub hidden: HiddenSize,
    pub drafts: crate::tape::ids::NumDrafts,
    pub rope: crate::tape::ids::RotDim,
}

impl From<MtpChainConstants> for Vec<ConstantValue> {
    fn from(c: MtpChainConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.hidden.get()),
            ConstantValue::uint(ConstSlot::new(1), c.drafts.get()),
            ConstantValue::uint(ConstSlot::new(2), c.rope.get()),
            ConstantValue::uint(ConstSlot::new(3), crate::mtp_chain::MTP_CHAIN_THREADS),
        ]
    }
}

/// `select_rows.metal` slot 0: the threads an op ([`crate::select_rows::SELECT_ROWS_THREADS`],
/// the dispatch's).
pub struct SelectRowsConstants;

impl From<SelectRowsConstants> for Vec<ConstantValue> {
    fn from(_: SelectRowsConstants) -> Self {
        vec![ConstantValue::uint(
            ConstSlot::new(0),
            crate::select_rows::SELECT_ROWS_THREADS,
        )]
    }
}

/// `chain_advance.metal` slot 0: the model's KV block size.
pub struct ChainAdvanceConstants {
    pub block_size: BlockSize,
}

impl From<ChainAdvanceConstants> for Vec<ConstantValue> {
    fn from(c: ChainAdvanceConstants) -> Self {
        vec![ConstantValue::uint(ConstSlot::new(0), c.block_size.get())]
    }
}

// ── Splash's DFlash2 drafter (`dflash2.metal`, `dflash2_select.metal`) ─────────────────────────

/// `dflash2_target_sampling.metal`'s constants: a target's logits width and its drafter's block
/// (`TSAMPLE_*`, slots 0-1), then the policy's geometry (slots 2-5): the shards a row's softmax
/// denominator sums over, the threads of a row's search and its draw's groups, and a proposal
/// position's candidates.
pub struct TargetSamplingConstants {
    pub vocab: crate::tape::ids::LogitsWidth,
    pub rows: u32,
}

impl From<TargetSamplingConstants> for Vec<ConstantValue> {
    fn from(c: TargetSamplingConstants) -> Self {
        use crate::dflash2::{
            CANDIDATES, TARGET_SAMPLING_SHARDS, VOCABULARY_GROUPS, VOCABULARY_THREADS,
        };
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.vocab.get()),
            ConstantValue::uint(ConstSlot::new(1), c.rows),
            ConstantValue::uint(ConstSlot::new(2), TARGET_SAMPLING_SHARDS),
            ConstantValue::uint(ConstSlot::new(3), VOCABULARY_THREADS),
            ConstantValue::uint(ConstSlot::new(4), VOCABULARY_GROUPS),
            ConstantValue::uint(ConstSlot::new(5), CANDIDATES),
        ]
    }
}

/// `dflash2_accept.metal`'s constants (`ACCEPT_*`, slots 0-1): a drafter's block and the token
/// its proposal rows embed; slot 2 a proposal position's candidates
/// ([`crate::dflash2::CANDIDATES`]).
#[derive(Clone, Copy, Debug)]
pub struct DraftAcceptConstants {
    pub rows: u32,
    pub mask: u32,
}

impl From<DraftAcceptConstants> for Vec<ConstantValue> {
    fn from(c: DraftAcceptConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.rows),
            ConstantValue::uint(ConstSlot::new(1), c.mask),
            ConstantValue::uint(ConstSlot::new(2), crate::dflash2::CANDIDATES),
        ]
    }
}

/// `dflash2_capture.metal`'s constants (`CAPTURE_*`, slots 0-3): a target layer's output rows
/// into block `slot` of `slots` of the captured rows.
pub struct CaptureConstants {
    pub hidden: u32,
    pub slot: u32,
    pub slots: u32,
    /// The bucket's elements: its rows times `hidden`.
    pub elements: u32,
}

impl From<CaptureConstants> for Vec<ConstantValue> {
    fn from(c: CaptureConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.hidden),
            ConstantValue::uint(ConstSlot::new(1), c.slot),
            ConstantValue::uint(ConstSlot::new(2), c.slots),
            ConstantValue::uint(ConstSlot::new(3), c.elements),
        ]
    }
}

/// Every `dflash2.metal` kernel's constants: the drafter's geometry and the convolution stage a
/// `draft_conv` runs (`DRAFT_*`, slots 0-10), and the context window's code group
/// ([`crate::dflash2::CONTEXT_GROUP`], slot 11); every kernel of the shader sets every slot.
pub struct DraftConstants {
    pub rows: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub window: u32,
    pub splits: u32,
    pub hidden: u32,
    pub conv_group: u32,
    /// 0: the convolution's preparing stage; 1: its finishing stage (and every other kernel).
    pub conv_finish: u32,
    pub rms_eps: f32,
    pub scale: f32,
}

impl From<DraftConstants> for Vec<ConstantValue> {
    fn from(c: DraftConstants) -> Self {
        vec![
            ConstantValue::uint(ConstSlot::new(0), c.rows),
            ConstantValue::uint(ConstSlot::new(1), c.query_heads),
            ConstantValue::uint(ConstSlot::new(2), c.kv_heads),
            ConstantValue::uint(ConstSlot::new(3), c.head_dim),
            ConstantValue::uint(ConstSlot::new(4), c.window),
            ConstantValue::uint(ConstSlot::new(5), c.splits),
            ConstantValue::uint(ConstSlot::new(6), c.hidden),
            ConstantValue::uint(ConstSlot::new(7), c.conv_group),
            ConstantValue::uint(ConstSlot::new(8), c.conv_finish),
            ConstantValue::float(ConstSlot::new(9), c.rms_eps),
            ConstantValue::float(ConstSlot::new(10), c.scale),
            ConstantValue::uint(ConstSlot::new(11), crate::dflash2::CONTEXT_GROUP as u32),
        ]
    }
}

/// Every `dflash2_select.metal` kernel's constants (`SELECT_*`, slots 0-32; slot 32 the threads of
/// a `draft_select_edges` row, [`crate::dflash2::EDGE_THREADS`], its dispatch's).
pub struct DraftSelectConstants {
    pub vocab: u32,
    pub rows: u32,
    pub positions: u32,
    pub candidates: u32,
    pub rank: u32,
    pub shards: u32,
    pub verify: crate::dflash2::VerifyRows,
    pub lanes: u32,
}

impl From<DraftSelectConstants> for Vec<ConstantValue> {
    fn from(c: DraftSelectConstants) -> Self {
        use crate::dflash2::{PROPOSALS, VERIFY_COST_SEED, VerifyRows};
        // Every row leaves the budget's slots unread.
        let (every_row, slope, intercepts, cost) = match c.verify {
            VerifyRows::EveryRow => (true, 0.0, [0.0; PROPOSALS as usize], VERIFY_COST_SEED),
            VerifyRows::Budget {
                slope,
                intercepts,
                cost,
            } => (false, slope, intercepts, cost),
        };
        let mut v = vec![
            ConstantValue::uint(ConstSlot::new(0), c.vocab),
            ConstantValue::uint(ConstSlot::new(1), c.rows),
            ConstantValue::uint(ConstSlot::new(2), c.positions),
            ConstantValue::uint(ConstSlot::new(3), c.candidates),
            ConstantValue::uint(ConstSlot::new(4), c.rank),
            ConstantValue::uint(ConstSlot::new(5), c.shards),
            ConstantValue::float(ConstSlot::new(6), slope),
        ];
        v.extend(
            (7u16..)
                .zip(intercepts)
                .map(|(s, x)| ConstantValue::float(ConstSlot::new(s), x)),
        );
        v.push(ConstantValue::uint(ConstSlot::new(14), c.lanes));
        v.push(ConstantValue::boolean(ConstSlot::new(15), every_row));
        v.extend(
            (16u16..)
                .zip(cost.get().into_iter().flatten())
                .map(|(s, x)| ConstantValue::float(ConstSlot::new(s), x)),
        );
        v.push(ConstantValue::uint(
            ConstSlot::new(32),
            crate::dflash2::EDGE_THREADS,
        ));
        v
    }
}
