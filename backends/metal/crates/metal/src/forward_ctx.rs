// SPDX-License-Identifier: Apache-2.0
//! Ambient runtime args ([`ForwardCtx`]) the `#[forward]`-emitted code takes,
//! plus [`EmbedPatch`] (the multimodal embed-splice descriptor).
//!
//! `ForwardCtx` names the backend-coupled `KvCachePool` / `GdnStatePool`, so it
//! lives in the target crate rather than the cfg-free compiler. The compiler's
//! `ScratchyWeights` trait takes the neutral `scratchy_tensors::ForwardCtxHandle`
//! instead; the per-arch `impl ScratchyWeights` recovers `&ForwardCtx` from it.
//! The generated forward fns and the metal worker name
//! `::scratchy_target_metal::ForwardCtx` directly.
//!
//! The vision fields are unconditional (metal is the only configuration
//! here), the rows a forward samples are its `sampled_rows` (a verify step's
//! every row too, so it needs no speculative flag), and there is no `tp_group`
//! field (metal is single-device).

use crate::TensorView;
use crate::interpreter::metal::StepInputs;
use crate::kv_cache::KvCachePool;
use scratchy_state_decoder_gdn::pool::GdnStatePool;

/// Rows of a forward's final (post-norm) hidden states — the lm_head's input — copied out for
/// the caller, row-major in the model dtype: what a multi-token-prediction head reads next.
#[derive(Clone, Copy)]
pub struct HiddenRowsOut<'a> {
    /// The rows to copy, in order.
    pub rows: &'a [u32],
    /// Where they land (replacing what it held).
    pub out: &'a std::cell::RefCell<Vec<u8>>,
}

/// Ambient runtime args the emitted forward fn needs. The caller builds a
/// `ForwardCtx` per forward call and passes it in. Fields are the union of what
/// any ported kernel needs at invocation time; new kernels can reference new
/// fields, which is the extension point. RoPE caches live on the emitted
/// per-arch `Weights` struct (built inside `Weights::load`), not threaded here.
pub struct ForwardCtx<'a> {
    /// The forward's rows, whole as the caller holds them: a paged decoder's step inputs and the
    /// KV tables they address — which the pool that runs it cuts to the step's shape
    /// ([`crate::interpreter::metal::MetalWorkerPool::tokens`]) — or a vision tower's patch rows'
    /// per-image bounds (it consumes pixels / freqs instead).
    pub step: StepInputs<'a>,
    /// Per-TOKEN SPAN LABEL for block-diagonal span attention (`0` =
    /// shared/query — attends everything; `first_token+1` = a Relocatable span —
    /// attends only `[first_token, q_pos]`). One entry per token (NOT per block),
    /// so a span may begin/end mid-block with no cropping. Borrowed from the
    /// request. `None` ⇒ no spans ⇒ the kernel's span mask is inert.
    pub span_ids: Option<&'a [u32]>,
    pub max_seqlen_q: usize,
    pub max_seqlen_k: usize,
    pub kv_cache: &'a KvCachePool,
    /// Gated-DeltaNet recurrent-state pool for hybrid arches (Qwen3.5 /
    /// Qwen3-Next). The non-paged sibling of `kv_cache`: the
    /// `Instruction::GatedDeltaNet` eval arm reads/writes per-linear-layer
    /// `conv_state`/`ssm_state` here, indexed by [`Self::recurrent_state_indices`].
    /// `None` for non-hybrid arches.
    pub recurrent_state: Option<&'a GdnStatePool<crate::PoolMem>>,
    /// Per-sequence GDN state records, a
    /// [`GdnSeqSlots`](scratchy_state_decoder_gdn::pool::GdnSeqSlots) a sequence flattened to
    /// `GdnSeqSlots::WORDS` i32s (`[num_seqs * 6]` elements, read whole). `None` for non-hybrid
    /// arches.
    pub recurrent_state_indices: Option<&'a [i32]>,
    /// Per-sequence GDN fresh flags, shape `[num_seqs]` u32 — 1 on a
    /// sequence's first (fresh) forward. `None` for non-hybrid arches.
    pub recurrent_is_fresh: Option<&'a [u32]>,
    /// A DFlash2 drafter's rings, the sibling of `recurrent_state`. `None` for every other model.
    pub draft_ring: Option<&'a crate::dflash2::DraftRingPool>,
    /// A DFlash2 drafter's per-forward inputs. `None` for every other model's forward.
    pub draft: Option<crate::interpreter::metal::DraftInputs<'a>>,
    /// Multimodal embed splice. `mm_embeds` carries the projected
    /// vision-encoder output `[total_mm_tokens, hidden]`; `embed_patches`
    /// names the destination ranges in the input-id sequence. Empty
    /// `embed_patches` = text-only batch, no splice. `mm_embeds = None` is
    /// only valid when `embed_patches` is empty.
    pub mm_embeds: Option<TensorView<'a>>,
    pub embed_patches: &'a [EmbedPatch],
    /// Vision-tower 2D RoPE cos table, `[total_L, head_dim/2]` bf16. Built
    /// host-side from `grid_thw` per vision-encoder call. `None` for text-side
    /// forwards.
    pub vision_rope_cos: Option<TensorView<'a>>,
    /// Vision-tower 2D RoPE sin table. Same shape / population as
    /// [`Self::vision_rope_cos`].
    pub vision_rope_sin: Option<TensorView<'a>>,
    /// Vision-tower 2D RoPE **angle** table (`freqs`, f32), `[total_L,
    /// vision_head_dim/2]`. The metal `vision_rope_2d` kernel reads raw
    /// `freqs` and computes cos/sin internally. `None` for text-side forwards.
    pub vision_rope_freqs: Option<TensorView<'a>>,
    /// Vision-tower input patches buffer, `[num_tokens, vision_in_features]`
    /// bf16. The `vision_forward` host wrapper packs per-image CHW pixels into
    /// this rank-2 layout. `None` for text-side forwards.
    pub pixels: Option<TensorView<'a>>,
    /// Qwen3.5-VL learned positional embedding, host-interpolated, `[num_tokens,
    /// vision_embed_dim]`. `None` for text-side calls / towers without one.
    pub pos_embeds: Option<TensorView<'a>>,
    /// A target model's final hidden states, `[num_tokens, hidden_size]` — what an MTP head
    /// fuses with the next token's embedding. `None` for every forward but an MTP head's.
    pub target_hidden: Option<TensorView<'a>>,
    /// Rows of this forward's final hidden states to copy out — the next input of an MTP head.
    /// `None` for every forward no head reads.
    pub hidden_out: Option<HiddenRowsOut<'a>>,
    /// Qwen2.5-VL: cu_seqlens for the per-window segmentation. `None` outside
    /// windowed-attention vision arches; `Some`, the tower's full-attention layers read the
    /// per-image segmentation, its [`StepInputs::Patches`] bounds.
    pub vision_cu_seqlens_window: Option<TensorView<'a>>,
    /// Qwen2.5-VL: max segment length under its per-image bounds, on a windowed tower.
    pub vision_max_seqlen_full: Option<usize>,
    /// Qwen2.5-VL: max segment length under [`Self::vision_cu_seqlens_window`].
    pub vision_max_seqlen_window: Option<usize>,
    /// Qwen2.5-VL: per-merged-cell natural→window-grouped permutation,
    /// `[L / spatial_merge_size²]` u32.
    pub vision_window_index: Option<TensorView<'a>>,
    /// Qwen2.5-VL: inverse of [`Self::vision_window_index`].
    pub vision_reverse_indices: Option<TensorView<'a>>,
    /// SigLIP-style learned positional embedding indices, `[num_tokens]` u32.
    /// Consumed by `Instruction::PosEmbed`. `None` for text-side forwards and
    /// vision arches without a positional embedding.
    pub vision_position_ids: Option<TensorView<'a>>,
    /// The rows the forward samples, `[num_sample_rows]` u32 ascending: each
    /// sequence's last, every row of a sequence verifying drafts. Their logits
    /// lead the forward's logits, in order. Every caller names them
    /// ([`scratchy_core_common::sampled_rows::SampledRows`]).
    pub sampled_rows: &'a [u32],
    /// Bytes earlier forwards wrote on the device, for this one's runtime inputs.
    pub device_inputs: &'a [crate::interpreter::metal::DeviceInput],
    /// `Some`: the host does not wait for this forward
    /// ([`crate::interpreter::metal::Deferral`]).
    pub deferred: Option<&'a crate::interpreter::metal::Deferral>,
    /// What the caller reads of this forward.
    pub reads: crate::interpreter::metal::ForwardReads,
    /// An lm_head play's input (`ForwardReads::LmHead`): final hidden states, row-major in the
    /// model dtype, written into the bucket's backbone slot before it plays. `None` elsewhere.
    pub backbone_rows: Option<&'a [u8]>,
}

/// What a forward played onto another's command buffer reads ([`crate::interpreter::metal::Onto`]):
/// a step's tokens and the KV tables they address, the rows it samples, the bytes earlier forwards
/// wrote on the device, and a block drafter's rings and inputs. Nothing else of a [`ForwardCtx`]
/// — no host rows of a target's hidden states, no vision, multimodal, recurrent-state or span
/// inputs — which only a forward of a command buffer of its own reads: what one stages for the
/// device is bounded by what this holds
/// ([`InputSetLayout::onto_staging`](crate::interpreter::metal::InputSetLayout::onto_staging)).
pub struct OntoCtx<'a>(ForwardCtx<'a>);

impl<'a> OntoCtx<'a> {
    /// A forward over `step`'s tokens, reading `kv_cache` (its KV, or none), sampling
    /// `sampled_rows`, with `device_inputs` written over its host inputs first, the caller reading
    /// `reads` of it.
    pub fn new(
        step: crate::interpreter::metal::StepTokens<'a>,
        (max_seqlen_q, max_seqlen_k): (usize, usize),
        kv_cache: &'a KvCachePool,
        sampled_rows: &'a [u32],
        device_inputs: &'a [crate::interpreter::metal::DeviceInput],
        reads: crate::interpreter::metal::ForwardReads,
    ) -> Self {
        Self(ForwardCtx {
            step: StepInputs::Tokens(step),
            span_ids: None,
            max_seqlen_q,
            max_seqlen_k,
            kv_cache,
            mm_embeds: None,
            embed_patches: &[],
            vision_rope_cos: None,
            vision_rope_sin: None,
            vision_rope_freqs: None,
            pixels: None,
            pos_embeds: None,
            target_hidden: None,
            hidden_out: None,
            vision_cu_seqlens_window: None,
            vision_max_seqlen_full: None,
            vision_max_seqlen_window: None,
            vision_window_index: None,
            vision_reverse_indices: None,
            vision_position_ids: None,
            recurrent_state: None,
            recurrent_state_indices: None,
            recurrent_is_fresh: None,
            draft_ring: None,
            draft: None,
            sampled_rows,
            device_inputs,
            deferred: None,
            reads,
            backbone_rows: None,
        })
    }

    /// The forward a block drafter plays over its rings `ring`, by `draft`.
    pub fn with_draft(
        self,
        ring: &'a crate::dflash2::DraftRingPool,
        draft: crate::interpreter::metal::DraftInputs<'a>,
    ) -> Self {
        Self(ForwardCtx {
            draft_ring: Some(ring),
            draft: Some(draft),
            ..self.0
        })
    }

    /// The forward's context, as every forward's inputs are built from one.
    pub fn ctx(&self) -> &ForwardCtx<'a> {
        &self.0
    }
}

// `EmbedPatch` (the multimodal embed-splice descriptor) is a cfg-free type in
// the compiler, re-exported here so `scratchy_target_metal::EmbedPatch` and the
// `ForwardCtx` field above keep resolving.
pub use scratchy_forward_compiler::EmbedPatch;
