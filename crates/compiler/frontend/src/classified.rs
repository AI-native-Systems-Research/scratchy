// SPDX-License-Identifier: Apache-2.0
//! Classified AST: every free variable reference is tagged as
//! [`ExternKind`], [`WeightId`], or [`LocalId`]. String identifiers
//! live only in the side tables ([`LocalTable`], [`WeightTable`]);
//! the program itself refers to everything by numeric ID.
//!
//! This is the last stage where the caller can still recover the
//! user's original identifiers (via the tables). Passes below here
//! work with IDs only.

use crate::ast::InSet;
use syn::Ident;

/// A local binding. Each assignment statement introduces a fresh
/// `LocalId` even if the target name was previously bound; reads
/// at a site resolve to the *most recent* LocalId for that name at
/// that site (straight-line SSA).
///
/// For-loop induction variables are LocalIds whose scope is the
/// loop body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalId(pub u32);

/// A weight reference, identified by its dotted path. Two DSL
/// reads of `self_attn.q_proj[layer]` resolve to the same `WeightId`
/// (indexing is stored on the expression, not on the id).
pub use scratchy_tensors::compiler_ids::WeightId;

pub use scratchy_tensors::compiler_ids::UnrollIndex;

/// The fixed enum of non-weight parameters. Every model uses the
/// same names and shapes for these; the `#[forward]` /
/// `#[vision_forward]` macros know about them by name.
///
/// Two prelude families share the enum:
///   - **Decoder** (text-side `#[forward]`): `InputIds`, `Positions`,
///     `Rotary`, `RotaryLocal`, `BlockTable`, `KvCache`.
///   - **Vision** (image-side `#[vision_forward]`): `Pixels`,
///     `CuSeqlens`, `Cos`, `Sin`, `GridThw`, `MaxSeqlen`.
///
/// The two preludes are disjoint by design — a vision body can't
/// read `kv_cache` and a decoder body can't read `pixels`. Which
/// names a given DSL body can name is selected by the [`Prelude`]
/// passed into [`crate::classify::classify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternKind {
    InputIds,
    Positions,
    Rotary,
    /// Alternate rotary cache for architectures with dual RoPE bases
    /// (e.g. Gemma3's `rope_local_base_freq` for sliding-attention
    /// layers). Lives on the Weights struct, not ForwardCtx.
    RotaryLocal,
    BlockTable,
    KvCache,
    /// Vision-encoder pixel/patch tensor: per-row patch of shape
    /// `[total_l, in_chans * temporal_patch_size * patch_size²]`
    /// produced by the host-side `patches_from_normalized_chw`
    /// helper. Replaces the decoder's `InputIds` as the encoder's
    /// data input.
    Pixels,
    /// Variable-length attention cumulative-seqlens index, shape
    /// `[num_images + 1]` of i32. Vision encoders run varlen
    /// flash-attn over a concatenated multi-image batch — `CuSeqlens`
    /// is the ragged-batch boundary index, analogous to the paged
    /// `BlockTable` for decoder attention but flat (no paging).
    CuSeqlens,
    /// 2D RoPE cos table, shape `[total_l, head_dim/2]`. Built
    /// host-side from `grid_thw` and uploaded as bf16. Distinct from
    /// decoder `Rotary` because vision RoPE has no positional
    /// extern (positions live in `cos`/`sin` themselves) and is
    /// applied via `vision_rope` rather than `rope_append`.
    Cos,
    /// 2D RoPE sin table, shape mirrors [`Cos`].
    Sin,
    /// Per-image grid `(t, h, w)` triples, shape `[num_images, 3]`
    /// of u32. Drives host-side cu_seqlens / cos / sin builders
    /// (already lifted to `scratchy-vision`); kept as an extern so
    /// future ops like a `windowed_varlen_attention` can read it
    /// directly when the windowed-block dispatch is DSL-visible.
    GridThw,
    /// Scalar i32 — the maximum per-image post-patch token count in
    /// the current batch. Sized as a kernel input to varlen flash-
    /// attn for shared-mem tile sizing. Shape `[]` (rank-0 / scalar).
    MaxSeqlen,
    /// Variable-length attention cu_seqlens for the **full image-frame**
    /// segmentation. Qwen2.5-VL runs full-frame attention for layers
    /// in `fullatt_block_indexes = [7, 15, 23, 31]` — each image is one
    /// segment, so the full-frame cu_seqlens partitions the flat
    /// `[total_L]` tensor at image boundaries (same shape as `CuSeqlens`
    /// but materially different segmentation than the windowed variant).
    /// Shape opaque; rank-1 i32 in practice.
    CuSeqlensFull,
    /// Variable-length attention cu_seqlens for the **windowed**
    /// segmentation. Qwen2.5-VL bins post-merger cells into
    /// 112-px-edge spatial windows (`vit_merger_window_size = 4`
    /// merged cells per side) and emits one segment per window. Used
    /// by the 28-of-32 layers NOT in `fullatt_block_indexes`. Shape
    /// opaque; rank-1 i32.
    CuSeqlensWindow,
    /// Scalar usize — full-frame max segment length (max over image
    /// segments, post-spatial-merge). Mirrors [`MaxSeqlen`] but for
    /// the full-frame variant. Pairs with [`CuSeqlensFull`] in
    /// `varlen_attention` calls at fullatt-layer indices.
    MaxSeqlenFull,
    /// Scalar usize — windowed max segment length. Mirrors
    /// [`MaxSeqlenFull`] but for the windowed variant. Pairs with
    /// [`CuSeqlensWindow`] at non-fullatt layer indices.
    MaxSeqlenWindow,
    /// Per-merged-cell permutation `[L / spatial_merge_size²]` of u32:
    /// natural→window-grouped order. Drives the entry-side
    /// `embedding_gather(x, window_index)` that re-orders tokens so
    /// each varlen-attention window sees a contiguous segment. Built
    /// host-side per request from `grid_thw + window_size`. Opaque
    /// rank-1.
    WindowIndex,
    /// Inverse of [`WindowIndex`] — per-merged-cell permutation
    /// `[L / spatial_merge_size²]` of u32 mapping window-grouped order
    /// back to natural row order. Drives the post-merger-MLP
    /// `embedding_gather(merged, reverse_indices)` that unpermutes
    /// before the splice into the language-model embedding stream.
    /// Opaque rank-1.
    ReverseIndices,
    /// Per-row position index for the SigLIP-style learned position
    /// embedding lookup, shape `[num_tokens]` u32. Built host-side as
    /// `[0..num_pos, 0..num_pos, ...]` (num_pos = `vision_num_positions`)
    /// repeated for each image in the batch — fixed-size SigLIP at
    /// 896² always has `num_tokens % num_pos == 0`. Drives the
    /// vision-prelude `pos_embed(position_ids, embeddings.position_embedding)`
    /// that gathers positional rows from a learned table the same way
    /// `embed(input_ids, embed_tokens)` does on the decoder side. Used
    /// by Gemma3-MM (SigLIP) and any future tower with a learned
    /// positional embedding (LLaVA / InternVL); bypasses the
    /// `Embed` OpKind because that one anchors on `vocab_size` /
    /// `hidden_size` bounds that don't apply to a vision tower.
    PositionIds,
    /// Qwen3.5-VL learned positional embedding, already interpolated
    /// host-side, shape `[num_tokens, vision_embed_dim]` model-dtype.
    /// Qwen3.5-VL's pos-embed is a `fast_pos_embed_interpolate`
    /// (4-corner bilinear over a 48×48 learned grid) that is far
    /// cheaper to compute on the host than to express as a kernel —
    /// so unlike Gemma3's `PositionIds`→`pos_embed` row-gather, this
    /// arch ships the *result* as an extern and the DSL just
    /// `add(pos_embeds, hidden_states)` after patch_embed. Materialized
    /// into a tile by `rows_lowering::materialize_rows` (as [`Pixels`]).
    PosEmbeds,
    /// A target model's final (post-norm) hidden states, `[num_tokens, hidden_size]` — what a
    /// multi-token-prediction head fuses with the next token's embedding. Written by the host
    /// from the target's forward; materialized into a tile by `rows_lowering::materialize_rows`.
    TargetHidden,
}

/// Which DSL prelude (extern + op name set) is in scope when a
/// classified body is built. Every `#[forward]` body uses
/// [`Prelude::Decoder`]; every `#[vision_forward]` body uses
/// [`Prelude::Vision`].
///
/// The two preludes are disjoint, but the downstream IR
/// ([`Program`], the macro crate's `fuf::Fuf`) shares one type and one
/// pipeline — preludes only influence what NAMES the parser /
/// classifier accept on input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Prelude {
    /// Text decoder: input_ids / positions / rotary / kv_cache /
    /// block_table externs; full text-side OpKind set.
    #[default]
    Decoder,
    /// Vision encoder: pixels / cu_seqlens / cos / sin / grid_thw /
    /// max_seqlen externs; vision-extended OpKind set
    /// (VarlenAttention / VisionRope / QuickGelu / GeluErf
    /// reachable in addition to the shared core).
    Vision,
}

impl ExternKind {
    /// Prelude-aware extern lookup. Decoder bodies see the text-side
    /// extern set; vision bodies see the vision-side set. The two
    /// sets are disjoint — `pixels` is unrecognized in a decoder
    /// body and `input_ids` is unrecognized in a vision body, both
    /// raising classify-time errors per the strict-DSL rule.
    pub fn from_name_for(name: &str, prelude: Prelude) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|k| k.prelude() == prelude && k.name() == name)
    }

    /// Every extern.
    const ALL: [Self; 21] = [
        Self::InputIds,
        Self::Positions,
        Self::Rotary,
        Self::RotaryLocal,
        Self::BlockTable,
        Self::KvCache,
        Self::TargetHidden,
        Self::Pixels,
        Self::CuSeqlens,
        Self::Cos,
        Self::Sin,
        Self::GridThw,
        Self::MaxSeqlen,
        Self::CuSeqlensFull,
        Self::CuSeqlensWindow,
        Self::MaxSeqlenFull,
        Self::MaxSeqlenWindow,
        Self::WindowIndex,
        Self::ReverseIndices,
        Self::PositionIds,
        Self::PosEmbeds,
    ];

    /// The prelude whose bodies may read this extern.
    fn prelude(self) -> Prelude {
        match self {
            Self::InputIds
            | Self::Positions
            | Self::Rotary
            | Self::RotaryLocal
            | Self::BlockTable
            | Self::KvCache
            | Self::TargetHidden => Prelude::Decoder,
            Self::Pixels
            | Self::CuSeqlens
            | Self::Cos
            | Self::Sin
            | Self::GridThw
            | Self::MaxSeqlen
            | Self::CuSeqlensFull
            | Self::CuSeqlensWindow
            | Self::MaxSeqlenFull
            | Self::MaxSeqlenWindow
            | Self::WindowIndex
            | Self::ReverseIndices
            | Self::PositionIds
            | Self::PosEmbeds => Prelude::Vision,
        }
    }

    /// The name a body reads this extern by.
    pub fn name(self) -> &'static str {
        match self {
            Self::InputIds => "input_ids",
            Self::Positions => "positions",
            Self::Rotary => "rotary",
            Self::RotaryLocal => "rotary_local",
            Self::BlockTable => "block_table",
            Self::KvCache => "kv_cache",
            Self::TargetHidden => "target_hidden",
            Self::Pixels => "pixels",
            Self::CuSeqlens => "cu_seqlens",
            Self::Cos => "cos",
            Self::Sin => "sin",
            Self::GridThw => "grid_thw",
            Self::MaxSeqlen => "max_seqlen",
            Self::CuSeqlensFull => "cu_seqlens_full",
            Self::CuSeqlensWindow => "cu_seqlens_window",
            Self::MaxSeqlenFull => "max_seqlen_full",
            Self::MaxSeqlenWindow => "max_seqlen_window",
            Self::WindowIndex => "window_index",
            Self::ReverseIndices => "reverse_indices",
            Self::PositionIds => "position_ids",
            Self::PosEmbeds => "pos_embeds",
        }
    }

    /// The extern a body names a host-staged row source by.
    pub fn of_rows(source: scratchy_tensors::compiler_ids::RowsExtern) -> Self {
        use scratchy_tensors::compiler_ids::RowsExtern;
        match source {
            RowsExtern::Pixels => Self::Pixels,
            RowsExtern::PosEmbeds => Self::PosEmbeds,
            RowsExtern::TargetHidden => Self::TargetHidden,
        }
    }
}

/// Where a program states an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// A call by its name in a `#[forward]` body (`head_matmul(x, w)`): [`OpKind::from_name`].
    Call,
    /// A binary operator (`*`).
    Operator,
    /// An expression of its own (`reshape(x, [..])`, `ast::Expr::Reshape`).
    Expression,
    /// None: a lowering pass alone produces it.
    Lowering,
}

/// How an op reads a weight it is given, as a quantization method stores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRead {
    /// A matmul's operand: stored as the method stores a linear.
    Matmul,
    /// A routed-expert bank: stored as the method stores its experts.
    ExpertBank,
    /// An embedding table, its rows gathered: an MLX method's quantized table.
    Table,
    /// As written: a norm's gain, a bias, an attention sink, a state.
    AsWritten,
}

/// Declares [`OpKind`], a row per op: its doc, then in its one `#[op(..)]` every fact its readers
/// take. Every row states every fact, so an op is added in its row alone, and a row missing one
/// fails the build.
///
/// - `name`: the op's DSL name ([`OpKind::as_str`]), and a `Call` op's ident
///   ([`OpKind::from_name`]).
/// - `surface`: where a program states it ([`Surface`]).
/// - `weights`: how it reads a weight it is given ([`OpKind::weight_read`]).
macro_rules! ops {
    (
        $(#[$enum_meta:meta])*
        pub enum OpKind {
            $(
                $(#[doc = $doc:literal])*
                #[op(name: $name:literal, surface: $surface:ident, weights: $weights:ident)]
                $op:ident $(($payload:ty))?,
            )*
        }
    ) => {
        $(#[$enum_meta])*
        pub enum OpKind {
            $($(#[doc = $doc])* $op $(($payload))?,)*
        }

        impl OpKind {
            /// The op a DSL op-call ident names: a [`Surface::Call`] row's.
            pub fn from_name(name: &str) -> Option<Self> {
                $(ops!(@call name, $surface, $op, $name);)*
                None
            }

            /// The op's DSL name.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$op { .. } => $name,)*
                }
            }

            /// Where a program states it.
            pub fn surface(self) -> Surface {
                match self {
                    $(Self::$op { .. } => Surface::$surface,)*
                }
            }

            /// How it reads a weight it is given.
            pub fn weight_read(self) -> WeightRead {
                match self {
                    $(Self::$op { .. } => WeightRead::$weights,)*
                }
            }
        }
    };
    (@call $ident:ident, Call, $op:ident, $name:literal) => {
        if $ident == $name {
            return Some(Self::$op);
        }
    };
    (@call $ident:ident, $surface:ident, $op:ident, $name:literal) => {};
}

ops! {
    /// The fixed enum of DSL op kinds. One variant per op, no
    /// tile-kind sub-variants. Extending the DSL with a new op means
    /// adding one variant here, one shape signature in Phase 4, and
    /// one kernel implementation — nothing else.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum OpKind {
        #[op(name: "embed", surface: Call, weights: Table)]
        Embed,
        #[op(name: "rmsnorm", surface: Call, weights: AsWritten)]
        RmsNorm,
        #[op(name: "gemm", surface: Call, weights: Matmul)]
        Gemm,
        #[op(name: "rope_append", surface: Call, weights: AsWritten)]
        RopeAppend,
        /// RoPE that pairs adjacent elements `(2i, 2i+1)` for rotation
        /// instead of NeoX's `(i, i + half_dim)`. Different element
        /// pairing → genuinely different math, hence its own variant
        /// rather than a flag on `RopeAppend`. Used by Cohere's CommandR
        /// family.
        #[op(name: "rope_append_interleaved", surface: Call, weights: AsWritten)]
        RopeAppendInterleaved,
        /// `(k, v) = kv_append(k, v, kv_cache[layer])` — append K and V to the
        /// layer's paged KV cache AS PROJECTED: the KV writer of an attention
        /// with no positional rotation (Nemotron-H). Both outputs are their
        /// inputs, unchanged; the query never passes through it.
        #[op(name: "kv_append", surface: Call, weights: AsWritten)]
        KvAppend,
        #[op(name: "attention", surface: Call, weights: AsWritten)]
        Attention,
        /// Same signature as `Attention`; picked by the DSL body at
        /// sliding-window attention layers. The distinction is carried
        /// through the FUF so the solver can match distinct Impls
        /// (dense flash-attn vs. window-masked flash-attn).
        #[op(name: "sliding_attention", surface: Call, weights: AsWritten)]
        SlidingAttention,
        /// Full attention with per-head learned sink logits (gpt-oss).
        /// `sink_attention(q, k, v, sinks, kv_cache, block_table)`: same
        /// q/k/v geometry as `Attention`, plus a rank-1 weight
        /// `[num_attention_heads]`. The sink rides to the kernel as a
        /// trailing weight-source input on the shared attention sub-op and
        /// enters the online softmax as one extra column, added UNSCALED
        /// after qk·sm_scale (never multiplied by it) and dropped before
        /// the ·V accumulation. Distinct OpKind (rather than a flag on
        /// `Attention`) so the no-sink kernels compile bit-identically to
        /// the pre-change binaries.
        #[op(name: "sink_attention", surface: Call, weights: AsWritten)]
        SinkAttention,
        /// `SinkSlidingAttention`: [`Self::SinkAttention`] at a
        /// sliding-window layer — the same kernel with the window baked,
        /// exactly as [`Self::SlidingAttention`] relates to
        /// [`Self::Attention`].
        #[op(name: "sink_sliding_attention", surface: Call, weights: AsWritten)]
        SinkSlidingAttention,
        /// RoPE on a query alone, at the row's position: `rope_query(q, positions, rotary)`. A model
        /// that appends no K/V of its own (a drafter reading its target's KV) ropes its query apart.
        #[op(name: "rope_query", surface: Call, weights: AsWritten)]
        RopeQuery,
        /// `shared_attention(q, kv_cache[layer], block_table)`: [`Self::Attention`] over the cache's
        /// KV alone — the step appends none, so every key is one the cache holds, up to the row's used
        /// length. A drafter reads its target's KV with it (the target layer its class reads).
        #[op(name: "shared_attention", surface: Call, weights: AsWritten)]
        SharedAttention,
        /// [`Self::SharedAttention`] at a sliding-window layer, as [`Self::SlidingAttention`] relates
        /// to [`Self::Attention`].
        #[op(name: "shared_sliding_attention", surface: Call, weights: AsWritten)]
        SharedSlidingAttention,
        /// `export_hidden(x)`: the hidden state the forward exports for a reader after it (an MTP
        /// drafter's next draft), in place of the final matmul's input.
        #[op(name: "export_hidden", surface: Call, weights: AsWritten)]
        ExportHidden,
        /// `capture_hidden(x)`: a layer's output rows copied into their column block of the rows a
        /// drafter reads (Splash's target capture, runtime/model/QwenTarget.cpp `addCapture`): the
        /// block of the layer's place in `draft_capture_layers`. Identity: it returns `x`.
        #[op(name: "capture_hidden", surface: Call, weights: AsWritten)]
        CaptureHidden,
        /// `draft_context_kv(kv, k_norm, positions, rotary)`: a DFlash2 drafter's context commit of
        /// one layer (Splash `draft_context_kv_commit` / `prefill_draft_context_kv`): each row's keys
        /// (normed, roped) and values written into the layer's ring at the row's position. Identity: it
        /// returns `kv`.
        #[op(name: "draft_context_kv", surface: Call, weights: AsWritten)]
        DraftContextKv,
        /// `draft_window_store(context, positions)`: a DFlash2 drafter's commit of its context rows
        /// into the lane's context window at their positions, 4-bit (Splash `DFlashContextWindow`,
        /// `DraftAttention::addWindowStore`, runtime/model/DFlashDraft.cpp:118-180), from which a
        /// prefix-cache hit rebuilds the lane's rings. Identity: it returns `context`.
        #[op(name: "draft_window_store", surface: Call, weights: AsWritten)]
        DraftWindowStore,
        /// `draft_window_load(context, positions)`: the context rows of the forward's positions, out
        /// of the lane's context window, written over `context` (Splash `addWindowLoad`, in
        /// `DFlashDraft::addContextRebuild`, DFlashDraft.cpp:184-198). Only a forward rebuilding the
        /// lane's rings plays it: a commit's layers read the rows its store took, exact.
        #[op(name: "draft_window_load", surface: Call, weights: AsWritten)]
        DraftWindowLoad,
        /// `draft_conv(x, dynamic, base)` / `draft_conv(x, dynamic, base, residual)`: one stage of a
        /// DFlash2 drafter's dynamic convolution (Splash `draft_conv`): each channel of a block row
        /// and of the row before it, weighted by the stage's base kernel plus the channel group's
        /// dynamic weight; the second stage (with the residual) adds it.
        #[op(name: "draft_conv", surface: Call, weights: AsWritten)]
        DraftConv,
        /// `draft_attention(qkv, q_norm, k_norm, positions, rotary)`: a DFlash2 drafter's attention
        /// of one layer (Splash `draft_attention_qkv`, `_bf16_split`, `_bf16_reduce`, `_reorder`):
        /// each block row's query over the layer's ring and the block's own rows, every one of which
        /// it sees. `[.., num_attention_heads * head_dim]`.
        #[op(name: "draft_attention", surface: Call, weights: AsWritten)]
        DraftAttention,
        /// `draft_select(logits, selector, predecessor_codebook, successor_codebook)`: a DFlash2
        /// drafter's proposals (Splash `draft_select_top16_sharded`, `_edges`, `_dflash`,
        /// `draft_verify_rows`): each proposal row's top-16 candidates, scored with the codebooks from
        /// the previous choice, walked into the block's proposals, and the rows its target verifies.
        /// Identity: it returns `logits`.
        #[op(name: "draft_select", surface: Call, weights: AsWritten)]
        DraftSelect,
        /// Variable-length attention used by vision encoders (Qwen2-VL,
        /// Qwen2.5-VL, ViT-style towers). Same q/k/v shape as `Attention`
        /// but with a `cu_seqlens` ragged-batch index instead of a paged
        /// `kv_cache + block_table`, and a `max_seqlen` scalar that the
        /// kernel uses to size shared-mem tiles. Inputs:
        /// `(q, k, v, cu_seqlens, max_seqlen)`. Shape-preserving on q.
        /// Distinct OpKind so vision-side Impls (FlashAttention varlen,
        /// windowed varlen) match without fighting text-side Attention's
        /// heads-layout anchoring.
        // The vision tower's ops (`varlen_attention`, `vision_rope`, `quick_gelu`, `gelu_erf`)
        // share the name lookup with the decoder: their names are unused there, and a
        // `#[forward]` body that wrote `varlen_attention(...)` parses but is rejected by the
        // decoder's externs (`cu_seqlens` and `max_seqlen` resolve under `Prelude::Vision` alone).
        #[op(name: "varlen_attention", surface: Call, weights: AsWritten)]
        VarlenAttention,
        #[op(name: "silu", surface: Call, weights: AsWritten)]
        Silu,
        /// Gaussian-Error Linear Unit, tanh approximation:
        /// `0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))`.
        /// Distinct from `GeluErf` and `QuickGelu` — the three differ in
        /// numerics. Locked to tanh-form by its current consumers (the
        /// `(Gelu, Mul)` fusion patterns in Gemma2/3 MLPs).
        #[op(name: "gelu", surface: Call, weights: AsWritten)]
        Gelu,
        /// Quick-GELU: `x * sigmoid(1.702 * x)`. Used by Qwen2-VL's vision
        /// MLP and CLIP/ViT-style towers. Unary elementwise, shape-preserving.
        /// Numerically distinct from `Gelu` (tanh) and `GeluErf` (erf).
        #[op(name: "quick_gelu", surface: Call, weights: AsWritten)]
        QuickGelu,
        /// Erf-form GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`. Used by
        /// SigLIP, BERT, and other vision/text towers that ship their
        /// MLP weights calibrated for the exact-erf form. Unary
        /// elementwise, shape-preserving. Numerically distinct from
        /// tanh-form `Gelu` and `QuickGelu`.
        #[op(name: "gelu_erf", surface: Call, weights: AsWritten)]
        GeluErf,
        /// Squared ReLU: `relu(x)^2` (mlx `nn.relu2`). The non-gated MLP
        /// activation of Nemotron-H's dense, shared-expert and routed-expert
        /// MLPs. Unary elementwise, shape-preserving.
        #[op(name: "relu2", surface: Call, weights: AsWritten)]
        Relu2,
        /// Tanh-based soft-cap: `y = cap * tanh(x / cap)`. Unary
        /// elementwise with an additional scalar argument; shape-
        /// preserving. Used at logit exit for architectures that cap
        /// large pre-softmax magnitudes.
        #[op(name: "tanh_softcap", surface: Call, weights: AsWritten)]
        TanhSoftCap,
        /// Unit-gain RMSNorm — no learnable scale (mlx `RMSNormNoScale`).
        /// Gemma4 `v_norm`: V is rms-normalized per head before the cache
        /// write with NO weight on disk. DSL `rmsnorm_unit(x)`; the Impl
        /// bakes the per-head reduction width from the attention class
        /// (sliding vs global) at fan_out time.
        #[op(name: "rmsnorm_unit", surface: Call, weights: AsWritten)]
        RmsNormUnit,
        /// Multiply by a loaded `[1]`-shaped weight (Gemma4 `layer_scalar`
        /// applied to the hidden state at the end of every layer). DSL
        /// `scalar_weight_mul(x, layer_scalar[layer])`. Distinct from
        /// `ScalarMul` (compile-time constant) and `Mul` (same-shape
        /// elementwise).
        #[op(name: "scalar_weight_mul", surface: Call, weights: AsWritten)]
        ScalarWeightMul,
        #[op(name: "add", surface: Call, weights: AsWritten)]
        Add,
        /// Tensor-tensor elementwise subtract: `sub(x, y) -> x - y`.
        /// Shape-preserving like `Add`. Exists as a math primitive so
        /// the LayerNorm pattern can be written as
        /// `(mean, sub, rmsnorm)` and claimed by a fusion Impl rather
        /// than the DSL hiding the centering math behind a `layer_norm`
        /// opcode. Like `Silu` / `Mul`, has no singleton Impl — every
        /// `Sub` tile must be claimed by a fusion Impl or the solver
        /// reports `UnclaimedTile`.
        #[op(name: "sub", surface: Call, weights: AsWritten)]
        Sub,
        /// Last-dim reduction: `mean(x: [..., D]) -> [..., D]`. The output
        /// is shape-preserving (rather than rank-reducing) because Mean
        /// only ever appears inside the `(mean, sub, rmsnorm)` fusion
        /// pattern claimed by the LayerNorm Impl — the produced tile is
        /// never actually materialized as a standalone kernel, so the
        /// shape system records identity to keep the downstream `sub(x,
        /// mean_x)` legal under same-shape binary elementwise unification.
        /// Like `Silu` / `Mul`, has no singleton Impl.
        #[op(name: "mean", surface: Call, weights: AsWritten)]
        Mean,
        /// Tensor-parallel all-reduce-sum across `tp_world_size` ranks,
        /// in place. Identity-shape: `(x: [...]) -> [...]`. Never appears
        /// in any per-arch DSL — produced exclusively by the lowering
        /// pass that inserts one of these after every `Gemm` whose weight
        /// has shard-kind `ShardDim1` (row-parallel: `o_proj`,
        /// `down_proj`). At `tp_world_size = 1` the pass is a no-op so no
        /// FUF carries this op kind (only tp = 1 is emitted).
        #[op(name: "all_reduce", surface: Lowering, weights: AsWritten)]
        AllReduce,
        /// Tensor-parallel all-gather along the LAST dim of one input
        /// tile across `tp_world_size` ranks. Output shape is the input
        /// shape with the last dim multiplied by `tp_world_size`. Like
        /// `AllReduce`, never appears in any DSL — produced exclusively
        /// by the lowering pass at tp>1. Inserted after the `Gemm` whose
        /// weight is `lm_head` (vocab-parallel `ShardDim0`): the per-rank
        /// matmul produces partial logits `[N, vocab/tp]` and the
        /// AllGather reassembles `[N, vocab]` for the sampler. Mirrors
        /// Python vLLM's `tensor_model_parallel_all_gather` on the
        /// `LogitsProcessor` path. Lowers to `Instruction::AllGather`.
        #[op(name: "all_gather", surface: Lowering, weights: AsWritten)]
        AllGather,
        /// Multimodal embed splice: D2D-copies projected vision-encoder
        /// embeddings into the placeholder rows of the post-embed hidden
        /// states. Identity-shape in-place mutation: `(x: [...]) -> [...]`.
        /// Never appears in any per-arch DSL — produced exclusively by
        /// `tp_lowering::insert_mm_splices`, which walks the FUF post-
        /// `insert_all_reduces` and appends one `MmEmbedSplice` after
        /// every `OpKind::Embed` (or after the `AllReduce` the tp pass
        /// chained onto it). Runs on every rank; at runtime the op is a
        /// no-op for text-only batches (empty `ForwardCtx::embed_patches`).
        ///
        /// Lives at the TP pass's layer (not the DSL) so the splice runs
        /// AFTER the vocab-parallel Embed's AllReduce-sum at tp>1, where
        /// otherwise each rank would overwrite the patch rows and the
        /// AllReduce would multiply the splice by `tp_world_size`. At
        /// tp=1 no AllReduce fires, and the splice sits directly on the
        /// Embed output — same semantics as the pre-refactor
        /// `Instruction::Embed::eval` inline splice.
        ///
        /// CONSTRUCTED ONLY by `tp_lowering::insert_mm_splices`, which runs
        /// only for a target that splices: the op exists on such a target only.
        #[op(name: "mm_embed_splice", surface: Lowering, weights: AsWritten)]
        MmEmbedSplice,
        /// Broadcast-add of a learned per-feature bias vector across the
        /// batch/token dimensions: `bias_add(x: [..., D], b: [D]) -> [..., D]`.
        /// Semantically distinct from `Add` — `Add` is same-shape
        /// elementwise (residual stream), `BiasAdd` is a vector
        /// broadcast-add (affine-transform completion). Kept as its own
        /// op so fusion patterns that fold bias into a GEMM epilog
        /// (`(Gemm, BiasAdd)` → cuBLAS `gemm_bias`) can match distinctly
        /// from patterns that consume residual `Add`.
        #[op(name: "bias_add", surface: Call, weights: AsWritten)]
        BiasAdd,
        /// Elementwise multiplication. Produced by the DSL's `*`
        /// operator (e.g. `gate * up` in the SwiGLU MLP). Not reachable
        /// from `from_name` because `*` is a binary operator at the
        /// parse level rather than a named call.
        #[op(name: "mul", surface: Operator, weights: AsWritten)]
        Mul,
        /// Shape view — reinterprets a tensor under a different rank
        /// without moving or copying data. Element count is preserved;
        /// the codegen maps to `OwnedTensor::reshape` / `TensorView::reshape`
        /// (metadata-only). A DSL `reshape(x, [..])` classifies to it (e.g. a per-head rmsnorm's
        /// `[num_tokens * heads, D]` view of a gemm's `[num_tokens, heads * D]`); the target shape
        /// is stored in [`Program::reshape_targets`] keyed by the new local's id, and the typed-Rust
        /// emit pass types it as the structural regrouping it names. Not exposed to DSL authors via
        /// `from_name` — add an entry there if a future pattern needs
        /// explicit user-written reshape.
        #[op(name: "reshape", surface: Expression, weights: AsWritten)]
        Reshape,
        /// Vision RoPE pair-rotation: `(q', k') = vision_rope(q, k, cos, sin)`.
        /// 2-target tuple-returning; both outputs are shape-preserving on
        /// their respective inputs. Distinct from `RopeAppend` because it
        /// has no `kv_cache` extern (vision encoders have no KV cache —
        /// the encoder runs as one-shot prefill) and no `positions`
        /// extern (vision RoPE indexes off `grid_thw`-derived row/col
        /// positions baked into `cos`/`sin`). Used by Qwen2-VL and
        /// Qwen2.5-VL vision towers; expected reuse by future ViT-RoPE
        /// architectures.
        #[op(name: "vision_rope", surface: Call, weights: AsWritten)]
        VisionRope,
        /// Multi-head latent attention's kv_a split: `[T, kv_lora_rank + qk_rope_head_dim]` into
        /// `(kv_latent: [T, kv_lora_rank], k_pe: [T, qk_rope_head_dim])`, the compressed latent then
        /// the one rope key every head shares. DSL form: `(kv_latent, k_pe) = mla_split(kv_a)`;
        /// tuple-returning, the 2-target binding handled in `Stmt::AssignTuple`.
        #[op(name: "mla_split", surface: Call, weights: AsWritten)]
        MlaSplit,
        /// Multi-head latent attention's cache write: rotates each query head's rope part (its last
        /// `qk_rope_head_dim` lanes, after `qk_nope_head_dim` un-roped ones) and the shared rope key,
        /// pairing lanes `(2i, 2i + 1)`, and writes the token's latent row `[kv_latent | roped k_pe]`
        /// to the layer's paged cache. DSL form: `(q, kv_latent, k_pe) = mla_append(q, kv_latent,
        /// k_pe, positions, rotary, kv_cache[layer])`; `kv_latent` passes through.
        #[op(name: "mla_append", surface: Call, weights: AsWritten)]
        MlaAppend,
        /// Absorbed multi-head latent attention over the cache [`OpKind::MlaAppend`] wrote: each
        /// head's latent query (its no-rope query folded through its key decompression, a
        /// [`OpKind::HeadMatmul`]) and its rotated rope part scored against every cached latent row
        /// up to its position, scaled by `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)`; out, each
        /// head's softmax-weighted latent rows. DSL form: `latent = mla_attention(q_latent, q, k_pe,
        /// kv_cache[layer], block_table)`, `k_pe` the cache writer's output. Output: `[T,
        /// num_attention_heads * kv_lora_rank]`.
        #[op(name: "mla_attention", surface: Call, weights: AsWritten)]
        MlaAttention,
        /// A matmul per head: each of the weight's `H` blocks (`[H, K, N]`) times the first `K` lanes
        /// of its head's part of `x` (`x` is `H` equal parts), into that head's `N` output lanes.
        /// MLX's `MultiLinear`; MLA's query absorption (`embed_q`) and value decompression
        /// (`unembed_out`). DSL form: `y = head_matmul(x, w[layer])`. Output: `[T, H * N]`.
        #[op(name: "head_matmul", surface: Call, weights: Matmul)]
        HeadMatmul,
        /// MoE block — gate routing + top-K fused GEMM for routed experts
        /// plus an optional shared expert. The DSL form is the same across
        /// every MoE arch: `moe_out = moe_block(x, moe[layer])`. Mirrors
        /// HF Python naming (`MixtralSparseMoeBlock`,
        /// `Qwen2MoeSparseMoeBlock`, `DeepseekV2MoE`). The forward math
        /// (no shared / sigmoid-gated shared / scaled-plain-add shared)
        /// is encoded in the loaded layer struct (`FusedMoELayer` /
        /// `SharedFusedMoELayer` / `DeepSeekV2MoELayer` + their FP8/Ggml
        /// flavors), and each is claimed by a distinct `Implementation`
        /// keyed on the rust_type fingerprint of the `moe[layer]` weight
        /// accessor. Shape-preserving.
        #[op(name: "moe_block", surface: Call, weights: ExpertBank)]
        Moe,
        /// Gemma-4 fused MoE block (`Gemma4ForConditionalGeneration` 26B-A4B).
        /// DSL form: `h2 = gemma_moe(router_in, expert_in, router[layer],
        /// experts.switch_glu[layer])`. Unlike [`OpKind::Moe`] it takes TWO
        /// activation inputs (the router runs on the post-attention residual
        /// `router_in`; the experts on the pre-FF2-normed `expert_in`) and TWO
        /// weight bundles (a `GemmaRouterLayer` at base `router` carrying the
        /// 8-bit dequant'd dense gate + per-expert score scale + RMSNorm gain,
        /// and a router-less `SwitchGluExpertsLayer` at base `experts.switch_glu`
        /// carrying the 4-bit GeGLU experts). Routing = folded-temperature
        /// softmax over the top-k scores × per-expert-scale; experts use
        /// GeGLU (not SiLU). No shared expert. Output = `expert_in` shape.
        /// lowered by a target's Gemma MoE arm.
        #[op(name: "gemma_moe", surface: Call, weights: ExpertBank)]
        GemmaMoe,
        /// gpt-oss fused MoE block (`GptOssForCausalLM`, 20b / 120b). DSL
        /// form: `h = gptoss_moe(x, mlp[layer])` — like [`OpKind::Moe`] it
        /// takes ONE activation input and ONE weight bundle, but the router
        /// is linear WITH bias (a dense F32 `[E]` added to the logits before
        /// top-k and read back as the gathered score), the post-gather
        /// normalizer is a softmax over the top-4 (no renorm), and the
        /// experts are SwiGLU-OAI (`y = (clamp(u,±7)+1)·min(g,7)·
        /// sigmoid(1.702·g)`) with per-expert LINEAR biases on gate/up/down.
        /// Resolves to a `GptOssMoELayer` at base `mlp`. Shape-preserving.
        /// lowered by a target's gpt-oss MoE arm.
        #[op(name: "gptoss_moe", surface: Call, weights: ExpertBank)]
        GptOssMoe,
        /// Gated-DeltaNet linear attention (Qwen3.5 / Qwen3-Next). One coarse op
        /// orchestrating the surviving `gdn_*` kernels: causal conv1d(+SiLU) →
        /// split q/k/v → input-dependent gating → recurrent delta-rule scan →
        /// gated RMSNorm. DSL form:
        /// `core = gated_delta_net(qkv, z, a, b, linear_attn[layer])` where
        /// `qkv = in_proj_qkv` `[T, conv_dim]`, `z = in_proj_z` `[T, value_dim]`,
        /// `a/b = in_proj_{a,b}` `[T, num_v_heads]`, and `linear_attn[layer]`
        /// resolves to a `GatedDeltaNetLayer` (conv1d / A_log / dt_bias / norm).
        /// The recurrent + conv state is the ambient `ForwardCtx::recurrent_state`
        /// (non-paged, one slot/seq) selected by `recurrent_state_indices`, read at
        /// the `layer` carried on the `Instruction`. Output: `[T, value_dim]`
        /// (feeds `out_proj`). Used by Qwen3.5 / Qwen3-Next linear layers.
        #[op(name: "gated_delta_net", surface: Call, weights: AsWritten)]
        GatedDeltaNet,
        /// Mamba-2 selective state-space mixer (Nemotron-H). One coarse op over
        /// the WHOLE `in_proj` output: `y = mamba2(zxbcdt, mamba[layer])` where
        /// `zxbcdt` `[T, mamba_in_proj_dim]` = `z`[d_inner] | `xBC`[conv_dim] |
        /// `dt`[num_heads]. Causal conv1d (+bias, +SiLU) on `xBC` → split
        /// `x`|`B`|`C` → `S_h = exp(dt·A)·S_h + dt·x_h⊗B_g`, `y_h = S_h·C_g +
        /// D_h·x_h` → gate-before-norm grouped RMSNorm `rmsnorm_g(silu(z)·y)·w`.
        /// `mamba[layer]` resolves to the same recurrent-mixer bundle as GDN
        /// (`GatedDeltaNetLayer`, with its conv bias and `D`), and the conv/ssm
        /// state is the same ambient one-slot-per-sequence pool. Output
        /// `[T, mamba_d_inner]` (feeds `out_proj`).
        #[op(name: "mamba2", surface: Call, weights: AsWritten)]
        Mamba2,
        /// Qwen3.5 attention output-gate split. Deinterleaves the DOUBLED
        /// `q_proj` output `[T, num_heads*2*head_dim]` (viewed `[T, nh, 2, hd]`)
        /// into `query` (`[:,:,0,:]`) and `gate` (`[:,:,1,:]`), each
        /// `[T, num_heads*head_dim]`. Tuple-returning (`(q, gate) = gate_split(qg)`);
        /// the 2-target binding is handled in `Stmt::AssignTuple` like `MlaSplit`.
        /// Used only by Qwen3.5 full-attention layers (`attn_output_gate=True`).
        #[op(name: "gate_split", surface: Call, weights: AsWritten)]
        GateSplit,
        /// Qwen3.5 attention output gate application: `out = attn * sigmoid(gate)`.
        /// Shape-preserving 2-input elementwise. A fused op because bare `*` and
        /// `sigmoid` are not DSL-callable (`Silu`/`Mul` are synthesis-only).
        #[op(name: "gate_apply", surface: Call, weights: AsWritten)]
        GateApply,
        /// Row concatenation of two same-width tiles: `concat(a, b)` is `[T, W] ++ [T, W] →
        /// [T, 2W]`, `out[t] = a[t] ++ b[t]`. The input fusion of an MTP head
        /// (`fc(concat(norm(embed(tok)), norm(target_hidden)))`); equal widths keep the output
        /// width a product (`2·W`), which every such head has.
        #[op(name: "concat", surface: Call, weights: AsWritten)]
        Concat,
        /// Qwen3.5-MoE shared-expert combine: `out = routed + shared_y *
        /// sigmoid(g)` with `g` `[T, 1]` broadcast across the hidden axis.
        /// 3-input elementwise-with-row-broadcast; a fused op because bare
        /// `*`/`sigmoid` aren't DSL-callable and `Mul`'s shape sig unifies
        /// dims, so `[T, 1] × [T, H]` cannot be expressed with `mul`.
        #[op(name: "gate_scale", surface: Call, weights: AsWritten)]
        GateScale,
        /// Host-staged rows → tile materialization. Synthesized by
        /// `rows_lowering::materialize_rows` between `fuf::unroll` and the solver, one per row
        /// extern the body reads: takes zero FUF inputs and produces a single rank-2 output
        /// `[num_tokens, width]` whose runtime value is the source's `ForwardCtx` view
        /// (`ctx.fwd.pixels`, the interpolated `pos_embeds`, a target's hidden rows).
        ///
        /// Mirrors the role `EmbedRefImpl` plays for `input_ids`: every downstream Impl reads its
        /// inputs as `FufInput::Tile { id, slot }`, so the extern → tile transition has to happen
        /// exactly once, up-front, rather than being hand-unrolled into every per-Impl `fan_out`.
        ///
        /// No DSL surface — `from_name` deliberately omits it. The
        /// lowering pass writes `outputs[0]` directly (same pattern as
        /// `AllGather` and `MmEmbedSplice`); no typed signature names it.
        #[op(name: "load_rows", surface: Lowering, weights: AsWritten)]
        LoadRows(scratchy_tensors::compiler_ids::RowsExtern),
        /// Row-permutation gather: `out = embedding_gather(x, indices)`.
        /// `x` is a rank-2 tile `[L, N]` (any inner-dim factorization);
        /// `indices` is a vision-prelude extern of `[`[`ExternKind::WindowIndex`]`
        /// or [`ExternKind::ReverseIndices`]`]` (rank-1 u32 of length L). Output
        /// is `[L, N]` with row `i` set to `x[indices[i]]`. Distinct OpKind
        /// from `Embed` (which gathers off a learned embedding table) and
        /// from `Reshape` (which is metadata-only) — this is a real
        /// permutation kernel call. Used by Qwen2.5-VL's window-attention
        /// dispatch: tokens + cos/sin tables are gather-permuted into
        /// window order on encoder entry, and the merger output is
        /// gather-permuted back to natural order at exit.
        #[op(name: "embedding_gather", surface: Call, weights: AsWritten)]
        EmbeddingGather,
        /// 2-D non-overlapping average-pool over the patch grid:
        /// `out = avg_pool_2d(x: [L, e]) -> [L / vision_pool_factor, e]`.
        ///
        /// Models the Gemma3-MM SigLIP→text projector, which reshapes the
        /// flat patch grid `[ph², e]` to `[ph, ph, e]`, applies a stride-k
        /// k×k AvgPool2d (k = `vision_pool_kernel`), and flattens back to
        /// `[(ph/k)², e]`. The k² spatial cells contributing to each output
        /// row are NOT contiguous in row-major `[ph², e]` — they're spread
        /// across k different rows separated by `ph` row-strides — so the
        /// pool can't be expressed as `reshape + mean + gather` over
        /// existing ops; it needs its own kernel that walks the 2-D grid.
        ///
        /// Shape: leading dim divides by `vision_pool_factor = k * k`
        /// (`Dim::Div`); trailing dim is preserved. The kernel reads
        /// `vision_patch_grid_side` and `vision_pool_kernel` off
        /// `CanonicalParams` so it can convert flat-row index → (row, col)
        /// and walk the k² source cells per output row.
        #[op(name: "avg_pool_2d", surface: Call, weights: AsWritten)]
        AvgPool2d,
        /// CLIP-class CLS-token strip: `strip_cls(x) -> [L-1, e]`. Removes
        /// the leading CLS row that LLaVA-1.5's CLIP encoder produces.
        #[op(name: "strip_cls", surface: Call, weights: AsWritten)]
        StripCls,
        /// Vision-tower learned positional embedding lookup:
        /// `pos_embed(position_ids, weight) -> [num_tokens, vision_embed_dim]`.
        /// Mirror of [`Self::Embed`] but anchored on
        /// `vision_num_positions` / `vision_embed_dim` instead of
        /// `vocab_size` / `hidden_size`. Used by SigLIP-style encoders
        /// (Gemma3-MM today, LLaVA / InternVL on the horizon) where the
        /// patch-embed Conv2d output gets a learned per-position bias
        /// added before the encoder blocks. The `position_ids` arg is the
        /// vision-prelude [`ExternKind::PositionIds`] extern; the runtime
        /// reuses `kernels::embedding_gather_masked` (the same kernel
        /// `Instruction::Embed` calls) reading `ctx.fwd.position_ids`.
        #[op(name: "pos_embed", surface: Call, weights: AsWritten)]
        PosEmbed,
    }
}

impl OpKind {
    /// A layer's own sliding-window attention over the cache it appends to:
    /// [`Self::SlidingAttention`] and [`Self::SinkSlidingAttention`]. A drafter's
    /// [`Self::SharedSlidingAttention`] reads its target's cache and appends none.
    pub fn slides(self) -> bool {
        matches!(self, Self::SlidingAttention | Self::SinkSlidingAttention)
    }

    /// The op caches its keys rotated, with no rotate-on-read form: its cache's spans cannot be
    /// relocated and re-roped. Multi-head latent attention's rope key is part of its compressed
    /// latent row.
    pub fn ropes_keys_at_write(self) -> bool {
        matches!(self, Self::MlaAppend)
    }
}

/// A classified DSL program.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub statements: Vec<Stmt>,
    /// Ident for each LocalId (for diagnostics and codegen only).
    pub locals: LocalTable,
    /// Path segments for each WeightId (for diagnostics and
    /// runtime weight lookup).
    pub weights: WeightTable,
    /// Target shapes of the DSL's `Reshape` statements, keyed by the
    /// LocalId of the reshape's output (e.g. Qwen3's per-head
    /// `q_norm` view, `[num_tokens * heads, head_dim]`, of a gemm's
    /// `[num_tokens, heads * head_dim]`). The typed-Rust emit pass
    /// types each as the regrouping it names.
    pub reshape_targets: std::collections::HashMap<LocalId, Vec<crate::dim::Dim>>,
    /// `x = as_dim(y, <bound>)`: each such `x`, an alias of `y` whose width is stated as `<bound>`.
    /// No tile, no shape change: a model compiles through one only where the two widths are equal
    /// (the bake checks it), and the typed program types `x` at `<bound>`.
    pub dim_casts: std::collections::HashMap<LocalId, crate::dim::Dim>,
    /// Prelude this program was classified under. `Decoder` for
    /// text-side `#[forward]`, `Vision` for `#[vision_forward]`.
    /// Threaded into codegen for prelude-specific decisions —
    /// safetensors prefix conventions (`model.layers.<L>.<x>` vs
    /// `visual.blocks.<L>.<x>`), reshape `nt` source, etc.
    pub prelude: Prelude,
    /// Decoder-side safetensors prefix to prepend to every text-decoder
    /// safetensors key. Populated by `compile_carrier` from the arch's
    /// representative config (`decoder_safetensors_prefix` JSON field).
    /// `None` for text-only and Qwen-style VL arches; `Some("language_model")`
    /// for Gemma3-MM-style multimodal where HF nests the text decoder
    /// under `language_model.<...>`.
    pub decoder_safetensors_prefix: Option<String>,
    /// DSL-leaf → disk-leaf renames (see
    /// `ModelParams::weight_leaf_renames`). Applied by
    /// `codegen::safetensors_prefix` after segment translation.
    pub weight_leaf_renames: Vec<(String, String)>,
}

impl Program {
    /// Rewrite a dotted DSL weight path under the arch's
    /// `weight_leaf_renames`, keyed by SEGMENT RUN (a whole number of
    /// dot-separated segments), so both trailing renames
    /// (`self_attn.q_proj_global` → `self_attn.q_proj`) and MID-PATH
    /// ones (GLM-4.5: `mlp.shared_expert.down_proj` →
    /// `mlp.shared_experts.down_proj`) express in one mechanism.
    ///
    /// Longest key wins; every occurrence is rewritten. Callers
    /// (`codegen::safetensors_prefix`, `quantization::disk_role_dotted`,
    /// the `_<digit>` leaf warning in lib.rs) mirror this — keep them
    /// in lockstep.
    pub fn rename_dotted(&self, dotted: &str) -> String {
        self.weight_naming().rename_dotted(dotted)
    }

    /// The parts of this program that NAME its weights — see [`WeightNaming`].
    pub fn weight_naming(&self) -> WeightNaming<'_> {
        WeightNaming {
            weights: &self.weights,
            weight_leaf_renames: &self.weight_leaf_renames,
            prelude: self.prelude,
        }
    }
}

/// ⭐ THE PARTS OF A [`Program`] THAT NAME ITS WEIGHTS, AND NOTHING ELSE — no tokens among them, so
/// this view can be read from any thread, which a `&Program` cannot: its `LocalTable` holds
/// `proc_macro2::Ident`s. A bake whose rungs are lowered in parallel names their weights here.
#[derive(Clone, Copy)]
pub struct WeightNaming<'p> {
    pub weights: &'p WeightTable,
    pub weight_leaf_renames: &'p [(String, String)],
    pub prelude: Prelude,
}

impl WeightNaming<'_> {
    /// [`Program::rename_dotted`].
    pub fn rename_dotted(&self, dotted: &str) -> String {
        rename_dotted_under(self.weight_leaf_renames, dotted)
    }
}

/// [`Program::rename_dotted`] under an explicit rename list — for a
/// caller holding the arch spec's renames rather than a `Program` (the
/// fingerprint's sniffed tensor names).
pub fn rename_dotted_under(renames: &[(String, String)], dotted: &str) -> String {
    let mut pairs: Vec<&(String, String)> = renames.iter().collect();
    pairs.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
    let mut out = dotted.to_string();
    for (dsl_leaf, disk_leaf) in pairs {
        // Whole-segment boundaries only: the char before a match
        // (if any) and the char after (if any) must be `.`.
        // Exact match and trailing match both fall out of the
        // suffix arm; a leading segment run falls out of the
        // prefix arm; interior occurrences go through the
        // `.<leaf>.` replace loop.
        if let Some(stripped) = out.strip_suffix(dsl_leaf.as_str())
            && (stripped.is_empty() || stripped.ends_with('.'))
        {
            out = format!("{stripped}{disk_leaf}");
            continue;
        }
        let pat = format!(".{dsl_leaf}.");
        let rep = format!(".{disk_leaf}.");
        while let Some(pos) = out.find(&pat) {
            out.replace_range(pos..pos + pat.len(), &rep);
        }
        if let Some(tail) = out.strip_prefix(&format!("{dsl_leaf}.")) {
            out = format!("{disk_leaf}.{tail}");
        }
    }
    out
}

/// Side table: `LocalId` → debug ident.
#[derive(Clone, Debug, Default)]
pub struct LocalTable {
    entries: Vec<Ident>,
    /// Each local's binding line in its carrier file; `None` for one no DSL statement binds (a loop
    /// variable, an `if`'s merge, a compiler pass's insertion).
    lines: Vec<Option<u32>>,
}

impl LocalTable {
    pub fn push(&mut self, name: Ident) -> LocalId {
        self.push_at(name, None)
    }

    /// [`Self::push`], for a local a DSL statement at `line` binds.
    pub fn push_at(&mut self, name: Ident, line: Option<u32>) -> LocalId {
        let id = LocalId(self.entries.len() as u32);
        self.entries.push(name);
        self.lines.push(line);
        id
    }

    pub fn name(&self, id: LocalId) -> &Ident {
        &self.entries[id.0 as usize]
    }

    /// The carrier line that binds `id`, if a DSL statement does.
    pub fn line(&self, id: LocalId) -> Option<u32> {
        self.lines[id.0 as usize]
    }

    /// Every local the program binds, in binding order.
    pub fn ids(&self) -> impl Iterator<Item = LocalId> + use<> {
        (0..self.entries.len() as u32).map(LocalId)
    }
}

/// Side table: `WeightId` → dotted path segments (plain strings).
///
/// Path segments are stringified at intern time — `proc_macro2::Ident`
/// wraps rustc's thread-local symbol bridge, so reading an Ident off
/// the main thread (e.g. via `Ident::to_string`) panics. Storing
/// `Vec<String>` keeps the classified program Send-safe for the
/// macro's per-model rayon loop.
#[derive(Clone, Debug, Default)]
pub struct WeightTable {
    /// Invariant: paths are unique (interning).
    entries: Vec<Vec<String>>,
}

impl WeightTable {
    /// Insert a path, returning the assigned `WeightId`. Idempotent:
    /// two calls with paths of equal string segments return the same id.
    /// Accepts `Vec<Ident>` and stringifies — call this from the main
    /// thread during classify, while the proc-macro bridge is live.
    pub fn intern(&mut self, path: Vec<Ident>) -> WeightId {
        let path: Vec<String> = path.iter().map(|i| i.to_string()).collect();
        self.intern_str(path)
    }

    pub fn intern_str(&mut self, path: Vec<String>) -> WeightId {
        for (i, existing) in self.entries.iter().enumerate() {
            if existing == &path {
                return WeightId(i as u32);
            }
        }
        let id = WeightId(self.entries.len() as u32);
        self.entries.push(path);
        id
    }

    pub fn path(&self, id: WeightId) -> &[String] {
        &self.entries[id.0 as usize]
    }

    /// Whether any interned path lies strictly under the given segment
    /// prefix (a proper subtree — not the prefix node itself). Drives
    /// the single-owner rule: a struct accessor (e.g. the MoE `mlp`)
    /// must not also load weight paths the DSL claims as ordinary
    /// leaves (e.g. `mlp.shared_expert.*` when the model expresses the
    /// shared expert as DSL gemms + `gate_scale`).
    pub fn has_subtree(&self, prefix: &[&str]) -> bool {
        self.entries
            .iter()
            .any(|p| p.len() > prefix.len() && p.iter().zip(prefix).all(|(s, t)| s == t))
    }

    /// The weight bases the DSL declares a `shared_expert` subtree under (`mlp` for
    /// `mlp.shared_expert.gate_proj`): the bundles whose shared expert the DSL states as ops of
    /// its own, so neither a MoE struct loader nor a target's expert combine may add it again (the
    /// single-owner rule). Ascending.
    pub fn shared_expert_bases(&self) -> Vec<String> {
        (self.entries.iter())
            .filter_map(|p| p.first().cloned())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .filter(|b| self.has_subtree(&[b, "shared_expert"]))
            .collect()
    }

    /// Every weight the program reads, in interning order.
    pub fn ids(&self) -> impl Iterator<Item = WeightId> + use<> {
        (0..self.entries.len() as u32).map(WeightId)
    }

    /// The weight whose path is exactly `segments`, if the program has one.
    pub fn find(&self, segments: &[&str]) -> Option<WeightId> {
        self.entries.iter().enumerate().find_map(|(i, p)| {
            if p.len() == segments.len() && p.iter().zip(segments).all(|(s, t)| s == t) {
                Some(WeightId(i as u32))
            } else {
                None
            }
        })
    }
}

/// A statement in the classified program.
#[derive(Clone, Debug)]
pub enum Stmt {
    /// `target = value` where `target` is a fresh LocalId.
    Assign { target: LocalId, value: Expr },
    /// `(t0, t1, ...) = value` where each `t_i` is a fresh LocalId.
    AssignTuple { targets: Vec<LocalId>, value: Expr },
    /// `for ivar in 0..<bound> { body }`. `ivar` is a fresh LocalId
    /// scoped to the body.
    ///
    /// `loop_carry` enumerates the names that are bound both
    /// *before* the loop and *inside* the body. Each entry is
    /// `(outer, inner)` where `outer` is the LocalId of the outer
    /// binding that body reads see initially, and `inner` is the
    /// LocalId of the body's *last* write to that name. After each
    /// iteration, the unroller re-binds `outer`'s tile to `inner`'s
    /// tile so the next iteration's reads see the iteration's
    /// previous output.
    For {
        ivar: LocalId,
        start: Bound,
        end: Bound,
        body: Vec<Stmt>,
        loop_carry: Vec<(LocalId, LocalId)>,
    },
    /// `if <predicate> { then_body } else { else_body }`. The
    /// predicate is a compile-time-evaluable function of a loop
    /// induction variable and config constants — evaluated at
    /// unroll time, each unrolled iteration descends into exactly
    /// one arm.
    ///
    /// Both arms must bind the same set of names. For each name
    /// bound in either arm, `merge_carry` has one entry
    /// `(merge_id, then_final, else_final)`: reads after the If
    /// resolve to `merge_id`; at unroll time the unroller sets
    /// `local_to_tile[merge_id]` to whichever arm ran. An arm that
    /// doesn't bind the name reuses its pre-If binding's LocalId
    /// as the arm's "final" id.
    If {
        cond: BoolPred,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
        merge_carry: Vec<(LocalId, LocalId, LocalId)>,
    },
}

/// Loop bound: either a literal integer or a symbolic identifier
/// that names a per-model bound (e.g. `num_hidden_layers`). The
/// Ident is preserved here because bound resolution happens later,
/// in Phase 3 when config.json values are loaded.
#[derive(Clone, Debug)]
pub enum Bound {
    Lit(u64),
    Sym(Ident),
}

/// Boolean predicate used as an `if` condition. The predicate
/// enum is deliberately closed and narrow — it exists to express
/// layer-indexed dispatch patterns (Gemma2 alternating
/// sliding/full attention, DeepSeek-V3 "first N layers dense")
/// without extending the expression IR with booleans or general
/// binary arithmetic. Evaluated only at unroll time against
/// concrete loop-var values.
#[derive(Clone, Debug)]
pub enum BoolPred {
    /// `ivar % divisor == remainder`.
    Modulo {
        ivar: LocalId,
        divisor: Bound,
        remainder: Bound,
    },
    /// `ivar % divisor != remainder`.
    NotModulo {
        ivar: LocalId,
        divisor: Bound,
        remainder: Bound,
    },
    /// `ivar < bound`.
    Less { ivar: LocalId, bound: Bound },
    /// `ivar in members` — set membership over a literal list or a
    /// config-derived layer set. See [`crate::ast::BoolExpr::In`].
    In { ivar: LocalId, members: InSet },
}

/// A value-producing expression.
#[derive(Clone, Debug)]
pub enum Expr {
    /// Read of a local binding.
    Local(LocalId),
    /// Read of a non-weight parameter, optionally indexed by a
    /// local (the loop variable).
    Extern {
        kind: ExternKind,
        index: Option<LocalId>,
    },
    /// Read of a weight, optionally indexed by a local.
    Weight {
        id: WeightId,
        index: Option<LocalId>,
    },
    /// Op call.
    Call { op: OpKind, args: Vec<Expr> },
    /// Multiplication (`gate * up`). Tensor × tensor.
    Mul { lhs: Box<Expr>, rhs: Box<Expr> },
    /// Addition (`w + 1.0`) — the classifier resolves this to a
    /// tile-level `OpKind::Add` call with the scalar captured as
    /// `ScalarLit` inside `args`. See [`classify_expr`].
    ///
    /// A numeric scalar literal. Used as an operand to elementwise
    /// ops that admit a scalar broadcast (e.g. Gemma's `w + 1.0`).
    ScalarLit(f64),
    /// `sqrt(<bound_name>)` / `sqrt_bf16(<bound_name>)` — unresolved
    /// compile-time scalar. The CFG builder resolves this to
    /// `ScalarLit(bounds[name].sqrt())` (bf16-rounded when `bf16`)
    /// per-model (so the value becomes concrete before the FUF).
    SqrtBound { name: Ident, bf16: bool },
    /// `scalar(<name>)` / `recip_scalar(<name>)` — unresolved
    /// compile-time scalar read from `ModelParams.scalars`. CFG
    /// builder folds to `ScalarLit(scalars[name])` (or its
    /// reciprocal) per-model.
    ConfigScalar { name: Ident, recip: bool },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog_with_renames(pairs: &[(&str, &str)]) -> Program {
        Program {
            statements: Vec::new(),
            locals: LocalTable::default(),
            weights: WeightTable::default(),
            reshape_targets: Default::default(),
            dim_casts: Default::default(),
            prelude: Prelude::Decoder,
            decoder_safetensors_prefix: None,
            weight_leaf_renames: pairs
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
        }
    }

    /// `rename_dotted` must match WHOLE SEGMENT RUNS — never a
    /// prefix of a longer segment — so `mlp.shared_expert.*`
    /// (GLM-4.5: plural `shared_experts` on disk) renames MID-PATH,
    /// while a leaf merely CONTAINING the key text stays put.
    /// Longest key wins, per the codegen consumers' contract.
    #[test]
    fn rename_dotted_matches_whole_segment_runs() {
        let p = prog_with_renames(&[("moe", "mlp"), ("mlp.shared_expert", "mlp.shared_experts")]);
        // Mid-path run: the GLM-4.5 shared-expert leaves.
        assert_eq!(
            p.rename_dotted("mlp.shared_expert.down_proj"),
            "mlp.shared_experts.down_proj"
        );
        assert_eq!(
            p.rename_dotted("mlp.shared_expert.gate_proj"),
            "mlp.shared_experts.gate_proj"
        );
        // Trailing match still works (Gemma4-style leaf rename).
        assert_eq!(
            p.rename_dotted("self_attn.q_proj_global"),
            "self_attn.q_proj_global"
        );
        let g = prog_with_renames(&[("self_attn.q_proj_global", "self_attn.q_proj")]);
        assert_eq!(
            g.rename_dotted("self_attn.q_proj_global"),
            "self_attn.q_proj"
        );
        assert_eq!(
            g.rename_dotted("model.layers.0.self_attn.q_proj_global"),
            "model.layers.0.self_attn.q_proj"
        );
        // No substring false-positives: a LONGER segment containing
        // the key text is not a match.
        let s = prog_with_renames(&[("norm", "renorm")]);
        assert_eq!(s.rename_dotted("input_layernorm"), "input_layernorm");
        assert_eq!(s.rename_dotted("norm"), "renorm");
        assert_eq!(
            s.rename_dotted("model.layers.0.norm"),
            "model.layers.0.renorm"
        );
        // Leading-segment run (top-level `moe` → `mlp`).
        let m = prog_with_renames(&[("moe", "mlp")]);
        assert_eq!(m.rename_dotted("moe.router"), "mlp.router");
        assert_eq!(m.rename_dotted("moell"), "moell");
    }
}
