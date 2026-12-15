// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral facts the compiled models and their targets share: the per-canonical
//! [`CanonicalParams`], the KV operand offsets ([`KvOffsets`]) and the KV codecs.

// `ActDtype` / `ScaleDtype` back the `CanonicalParams::ACT_DTYPE` /
// `SCALE_DTYPE` consts. They relocated to the cfg-free
// `scratchy-tensors` core so this cfg-free crate can name them without a
// backend feature.
pub use scratchy_layers::kv_int8::{
    CodedHeads, DenseReason, Fp8Heads, KvCacheScales, KvCodec, KvRows, codec_for,
};
use scratchy_tensors::{ActDtype, ScaleDtype};

pub mod model_facts;

pub use scratchy_tensors::compiler_ids::RowsExtern;

/// How a projection's learned bias is stored — which accessor reads it: a
/// dense `Linear`'s `.bias`, or an MLX-affine `AffineQuantLinear`'s `linear_bias`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BiasStorage {
    Dense,
    Affine,
}

/// The additive offset one KV operand carries when its writer caches it.
///
/// A per-vector-norm KV codec (TurboQuant) quantizes each cached vector
/// relative to its own L2 norm, so its error scales with that norm. An operand
/// that is `projection(x) + bias` has a norm the bias can dominate — Qwen2's
/// `k_proj` bias is 7–137x the input-dependent part on its outlier layers — and
/// the error then swamps the part that tells one key from another. The offset
/// is known exactly, so the codec removes it before quantizing and restores it
/// after; the writer declares it so the codec cannot miss it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvOffset {
    /// A projection, or a norm of one: no additive offset.
    Centered,
    /// The producing projection's learned bias. K's is rotated with the key
    /// (RoPE is linear), so at position `t` the offset is `R_t · b`.
    LinearBias(BiasStorage),
}

/// [`KvOffset`] of the K and V operands of one KV writer. No default: whoever
/// emits a writer classifies each operand by its producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvOffsets {
    pub k: KvOffset,
    pub v: KvOffset,
}

impl KvOffsets {
    /// A writer whose K and V both classify [`KvOffset::Centered`] (bias-free projections, or
    /// norms of them).
    pub const CENTERED: Self = Self {
        k: KvOffset::Centered,
        v: KvOffset::Centered,
    };
}

/// Per-canonical model parameters, implemented by each canonical's `Weights`.
/// Defaults to 0 / 0.0 / -1 for fields the canonical doesn't use.
pub trait CanonicalParams {
    /// ⭐ THE CANONICAL'S FACTS, typed ([`model_facts::ModelFacts`]): the one source every numeric
    /// const below that has a fact is derived from ([`model_facts::raw`]). The generated impl states
    /// only this.
    const FACTS: model_facts::ModelFacts;
    const HEAD_DIM: u32 = model_facts::raw::head_dim(Self::FACTS);
    const NUM_Q_HEADS: u32 = model_facts::raw::num_q_heads(Self::FACTS);
    const NUM_KV_HEADS: u32 = model_facts::raw::num_kv_heads(Self::FACTS);
    const Q_SIZE: usize = model_facts::raw::q_size(Self::FACTS);
    const INTERMEDIATE_SIZE: usize = model_facts::raw::intermediate_size(Self::FACTS);
    const ATTN_SCALE: f32 = model_facts::raw::attn_scale(Self::FACTS);
    const SLIDING_WINDOW: i32 = model_facts::raw::sliding_window(Self::FACTS);
    const FINAL_LOGIT_SOFTCAPPING: f32 = model_facts::raw::final_logit_softcapping(Self::FACTS);
    /// MRoPE (Qwen2-VL / Qwen2.5-VL) section split `[T, H, W]` (rotary
    /// pairs assigned to time / height / width axes; sum equals
    /// `head_dim/2`). `None` for every text-only arch — the rope kernel
    /// takes the legacy 1D-positions fast path. `Some([a,b,c])` selects
    /// the MRoPE path: kernel reads three position values per token
    /// (positions tensor shape `[3, n_tokens]`) and dispatches each
    /// rotary pair through the section that owns it. Default `None` so
    /// existing arches need no override; Qwen2-VL sets it via the
    /// proc-macro emit path. Plan: `~/.claude/plans/distributed-mapping-map.md`.
    const MROPE_SECTION: Option<[u32; 3]> = model_facts::raw::mrope_section(Self::FACTS);
    /// How this model's KV cache is stored, fixed when it is built. A target's
    /// lowering injects the int8 commands, the RuntimeFactory provisions the
    /// stores, and the worker sizes and grows the KV pool, all from this one
    /// value — so the tape, its buffers and the pool always agree.
    const KV_CODEC: KvCodec = Self::FACTS.kv_codec();
    /// The layers that hold KV, ascending, when not every layer does: a
    /// recurrent hybrid's attention layers (its Mamba / Gated-DeltaNet layers
    /// keep recurrent state instead). The KV pool holds tensors for these
    /// layers only and its budget counts them. `None`: every layer holds KV.
    const KV_CACHE_LAYERS: Option<&'static [u32]> = model_facts::raw::kv_cache_layers(Self::FACTS);

    /// RmsNorm epsilon — read from `rms_norm_eps` in the model
    /// config at macro-expand time. The `rmsnorm_*_specialized`
    /// kernels consume this via `[[function_constant]]` baked into
    /// the compiled pipeline. Default is the value Llama / Qwen / Phi
    /// canonically use; per-canonical macro impls override.
    const RMS_NORM_EPS: f32 = Self::FACTS.eps().get();

    /// Paged-KV-cache block stride (the `block_size` function
    /// constant `attention_via_cache_*_specialized` and
    /// `rope_append_*_specialized` consume). Backend-fixed at 16
    /// (vLLM's default); per-canonical override only if a model
    /// chooses a different paging size.
    const BLOCK_SIZE: u32 = model_facts::raw::block_size(Self::FACTS);

    /// The width of a `target_hidden` row a head reads: its target's hidden size, or a DFlash2
    /// drafter's every captured layer's side by side (`backbone_hidden_size`).
    const TARGET_HIDDEN_WIDTH: usize = model_facts::raw::target_hidden_width(Self::FACTS);
    /// Whether a head's target routes each row it verifies through experts of its own
    /// (`target_num_experts`): what a DFlash2 drafter's verify budget prices.
    const TARGET_ROUTES_EXPERTS: bool = model_facts::raw::target_routes_experts(Self::FACTS);

    /// A block-table row stride (in u32s) for callers with no KV pool to read
    /// one from: kernel tests, and the int8 staging grid before a
    /// step has set its width. A served model's stride is its KV pool's
    /// (`KvCachePool::max_blocks_per_seq`, the KV cap rung it runs on).
    const MAX_BLOCKS_PER_SEQ: u32 = 128;

    /// Partial-rope rotation dim — for models where only the first
    /// `ROT_DIM` of `HEAD_DIM` get rotary applied (Qwen2-VL, GPT-J).
    /// Default equals `HEAD_DIM` (full rope, the common case).
    const ROT_DIM: u32 = model_facts::raw::rot_dim(Self::FACTS);

    /// Spans / position-independent KV caching: `BlockKind::Relocatable`
    /// (span) blocks are stored with K UNROTATED by `rope_append`, and the
    /// paged attention kernels re-rope cached K to each reader's position
    /// on read — letting one cached span be reused at any position
    /// (zero-copy block sharing). The target's lowering binds the
    /// per-block unrotated-flag buffer + cos_sin into the attention /
    /// rope_append kernels and emits the rope-on-read function constants.
    /// Non-span requests carry an all-zero flag buffer → the per-block
    /// rotation branch is never taken (parity).
    ///
    /// Not an opt-in: a roped model's own facts state its keys rotated on
    /// read ([`model_facts::KvRope::OnRead`] in a present
    /// [`model_facts::Attention::rope`], which the macro states from the
    /// FUF's rotary inputs), so this is true for every model whose forward
    /// ropes. A model without rope states no rope at all, and this is false
    /// (its lowering omits the rope-on-read constants and buffers). The flag
    /// test's cost on a non-span decode is guarded by the metal target's
    /// `rope_on_read_bench_test`.
    const ROPE_ON_READ: bool = model_facts::raw::rope_on_read(Self::FACTS);

    /// Element dtype this canonical runs its activations in.
    /// Picks between the `_f16_specialized` / `_bf16_specialized`
    /// shader symbols and matching MPS GEMM data type. Default
    /// `ActDtype::Bf16` matches every modern HF Llama / Qwen /
    /// Phi / Mistral checkpoint (`torch_dtype: bfloat16` on disk).
    /// Per-canonical macro
    /// overrides set this from the model config's `torch_dtype`.
    ///
    /// Pre-bf16-rollout default was `F16`; that path lost exponent
    /// range over deep layer chains and produced incoherent outputs
    /// on Llama-3.x. The default is `Bf16` now; arches that ship
    /// fp16 on disk (rare) override.
    const ACT_DTYPE: ActDtype = Self::FACTS.act_dtype();

    /// `hidden_size` (residual-stream width) — distinct from
    /// `Q_SIZE = num_q_heads * head_dim`. On Llama / Qwen2.5 these
    /// happen to be equal because each Q head is `hidden_size /
    /// num_heads`. On Qwen3 (and any GQA / different head_dim
    /// arch) they differ: e.g. Qwen3-30B-A3B has hidden=2048,
    /// num_q=32, head_dim=128 → Q_SIZE=4096. A target
    /// previously baked `W::Q_SIZE` as `AFFINE_EMBED_HIDDEN_SIZE`
    /// and `RMSNORM_HIDDEN_SIZE`, which broke Qwen3 silently. The
    /// macro emits this const from `model.bounds["hidden_size"]`.
    /// Default value is invalid (0) so unset arches surface as
    /// compile-time-detectable bad values rather than silent
    /// corruption.
    const HIDDEN_SIZE: usize = model_facts::raw::hidden_size(Self::FACTS);

    /// On-disk storage dtype for `*.scales` / `*.biases` tensors on
    /// mlx-affine-b4 checkpoints. The affine quant kernels
    /// (`affine_qmv`, `affine_qmm_t`, `affine_qvm`, `affine_gather_qmv`,
    /// `affine_embed`) read these as `T_scale` and cast to `T_act` in-
    /// register. MLX templates `T_scale ∈ {half, bfloat16_t}` natively
    /// (`mlx/.../quantized.h INSTANTIATE_QUANTIZED_FUNCTIONS`);
    /// a target's kernels mirror that surface, picking the right symbol
    /// based on this const.
    ///
    /// `mlx-community` convention varies by arch family (probed across
    /// the cached HF snapshots): Llama-3.x / Qwen2.5 / SmolLM → F16,
    /// Qwen3 family → BF16. Default `F16` matches the
    /// majority-of-checkpoints convention; per-arch macro overrides
    /// flip it to BF16 (Qwen3 family). Sourced from the manifest's
    /// `scale_dtype` field on the matched `mlx-affine-*` preset.
    const SCALE_DTYPE: ScaleDtype = Self::FACTS.scale_dtype();
}
