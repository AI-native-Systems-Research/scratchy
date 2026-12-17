// SPDX-License-Identifier: Apache-2.0
//! Per-forward runtime buffers that the worker re-binds across forwards.
//!
//! Each [`Binding::Runtime`](super::lowered::Binding::Runtime) on the
//! lowered tape names one of these slots. The worker bakes the
//! buffer's pointer into the dispatch at recording time — so the buffers themselves
//! must outlive every call; a step input is a buffer a set ([`InputSets`]), and a dispatch
//! binding one is baked once a set. Each forward's inputs are written into the set its command
//! buffer reads — in place, for one no command buffer reads any more — and the MTL4 compute
//! encoder re-run; no dispatch re-recording happens on the per-forward path.
//!
//! [`RuntimeBindings`] is the Metal analogue of CUDA's `ForwardCtx`:
//! one struct per worker, per-shape buffers sized for the worker's
//! largest bucket. KV cache buffers are split per layer because the
//! lowered tape carries the layer index on `KvCacheK`/`KvCacheV`
//! variants (each layer gets its own `Buffer`); other runtime tensors
//! are global per worker.

use crate::interpreter::metal::__re::{Buffer, MTLBuffer as _};

use super::lowered::RuntimeBindingKind;

/// Per-worker runtime buffers. The worker reads `&Buffer` for each
/// runtime binding while baking its bucket dispatchs; the engine refills
/// `contents()` on every forward.
///
/// All `Vec<Buffer>` fields are indexed by layer id (the `layer`
/// payload on the matching [`RuntimeBindingKind`] variant). The
/// constructor walks model meta + bucket layout to size every field
/// for the worker's largest bucket; the worker itself only borrows.
/// The int8 KV store's buffers (the canonical KV, `crate::kv_int8`): each `[num_layers]`.
#[derive(Clone)]
pub struct Int8KvBuffers {
    pub codes_k: Vec<Buffer>,
    pub codes_v: Vec<Buffer>,
    pub scales_k: Vec<Buffer>,
    pub scales_v: Vec<Buffer>,
    /// The reused per-layer fp16 scratch ([`KvScratch`]).
    pub scratch: KvScratch,
    /// The group-0 blocks every store above is mapped through (`SparseStores::mapped`).
    pub mapped: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// A DFlash2 drafter's runtime buffers (`crate::dflash2`): its rings, a pool of every ring slot
/// per layer (`[num_layers]`), kept across forwards; and a cycle's outputs, and the retained
/// counts its device writes at the head of each commit ([`DeviceInputInto::DraftRetained`]) —
/// written by the device alone, in command-buffer order, so one serves every forward. A cycle's
/// host inputs are a step input set's ([`DraftBindings::inputs`]).
///
/// [`DeviceInputInto::DraftRetained`]: super::DeviceInputInto::DraftRetained
pub struct DraftRuntimeBuffers {
    pub ring_keys: Vec<Buffer>,
    pub ring_values: Vec<Buffer>,
    /// Every ring slot's context window (`RuntimeBindingKind::DraftWindow`), kept across
    /// forwards with the rings.
    pub windows: Buffer,
    pub retained: Buffer,
    /// One buffer per [`crate::dflash2::DraftOutput`] region, in [`DraftOutput::ALL`]'s order.
    ///
    /// [`DraftOutput::ALL`]: crate::dflash2::DraftOutput::ALL
    pub outputs: [Buffer; 6],
}

/// A DFlash2 drafter's bindings: its buffers every forward shares, and its cycle inputs in each
/// step input set, in set order. One value, so a drafter's per-set inputs exist exactly when its
/// shared buffers do.
pub struct DraftBindings {
    pub persistent: DraftRuntimeBuffers,
    pub inputs: PerSet<DraftInputBuffers>,
}

impl DraftRuntimeBuffers {
    /// The buffer of output region `region`.
    pub fn output(&self, region: crate::dflash2::DraftOutput) -> &Buffer {
        let at = (crate::dflash2::DraftOutput::ALL.iter())
            .position(|&r| r == region)
            .expect("every region is in ALL");
        &self.outputs[at]
    }
}

/// An int8 pool's fp16 scratch: one layer's K and V at the pool's capacity, reused by every
/// coded layer of a forward — chunk tables (bound at each layer's `kv_cache_k/v` slot: attention,
/// rope, dequant and quantize all use it) and their backing data (kept alive and resident here).
/// Its contents live within one layer of one forward, so a model whose forwards never overlap this
/// one's stages through it too ([`super::worker::HostArena`]) when its geometry is the same.
#[derive(Clone)]
pub struct KvScratch {
    pub k_table: Buffer,
    pub v_table: Buffer,
    pub k_data: Buffer,
    pub v_data: Buffer,
    /// The bytes of each of K and V, and of one chunk the tables address: the geometry a guest
    /// staging through it must match.
    pub bytes: usize,
    pub chunk_bytes: usize,
}

pub struct RuntimeBindings {
    /// The buffers each forward's inputs are written into: one set a ring slot of the pool's
    /// commits, or the one its forwards played onto another's command buffer read, as the model's
    /// role is ([`InputSets`]).
    pub sets: InputSets,
    /// The most the forwards one [`super::Onto`] plays stage for the onto set, all of them
    /// ([`InputSetLayout::onto_staging`]): the room each of its worker's onto regions takes. None
    /// on a pool whose forwards commit their own command buffers.
    pub onto_staging: StagingBound,
    /// `[num_layers]` u32 — each layer's KV-cache group index, indexing
    /// [`InputSet::slot_mappings`] / [`InputSet::block_tables`]. All-zero on uniform
    /// models (every layer → group 0 → byte-identical to the single-table
    /// path). Set from the model's `HybridKvLayout` on SWA arches.
    pub layer_to_group: Vec<u32>,
    /// Per-layer paged K cache buffers. Shape: `[num_layers]`.
    pub kv_cache_k: Vec<Buffer>,
    /// Per-layer paged V cache buffers. Shape: `[num_layers]`.
    pub kv_cache_v: Vec<Buffer>,
    /// Spans / rope-on-read: per-layer `[num_physical_blocks]` u8 mirror
    /// of the KV pool's `block_is_unrotated` flag (`1` = stored
    /// unrotated). Parallel to `kv_cache_k/v`, direct-indexed by layer.
    /// On `W::ROPE_ON_READ` arches the worker memcpys the flags here each
    /// forward; on every other arch it is a one-element placeholder that
    /// is never bound (so non-spans pays nothing).
    pub block_unrotated_flags: Vec<Buffer>,
    /// The int8 KV store — `Some` exactly when the model's `KV_CODEC` is int8, the only models
    /// whose tapes bind it. The codes are the canonical KV; the per-layer staging fills the
    /// (reused) `kv_cache_k/v` scratch before each prefill attention.
    pub int8: Option<Int8KvBuffers>,
    /// Per-layer GDN conv-state ring buffers (persistent f32 pool),
    /// GLOBAL-layer-indexed like `gdn_state_ssm`. Non-linear (full-attn)
    /// layers hold a dummy buffer that is never bound (the
    /// `GatedDeltaNet` lowering only emits `GdnConvState` on linear
    /// layers). Empty for non-hybrid arches.
    pub gdn_state_conv: Vec<Buffer>,
    /// Per-layer GDN recurrent (ssm) state buffers. Same indexing /
    /// dummy / emptiness contract as [`Self::gdn_state_conv`].
    pub gdn_state_ssm: Vec<Buffer>,
    /// Per-layer GDN draft lanes' conv checkpoints and ssm records
    /// (`scratchy_state_decoder_gdn::pool::DraftLanes`). Same indexing / dummy contract as
    /// [`Self::gdn_state_conv`]; empty for a model that drafts nothing (its tapes bind none).
    pub gdn_lanes_conv: Vec<Buffer>,
    pub gdn_lanes_ssm: Vec<Buffer>,
    /// `[max_m, slots · hidden]` model-dtype — the rows a target captures for the DFlash2 drafter
    /// compiled beside it (`RuntimeBindingKind::DraftCapture`), kept past the forward for the
    /// drafter's commit. 16-byte placeholder on a model no drafter reads.
    pub draft_capture: Buffer,
    /// A DFlash2 drafter's buffers and its cycle inputs in each set — `Some` exactly for a
    /// drafter, the only model whose tapes bind them.
    pub draft: Option<DraftBindings>,
}

/// How many ring slots a pool commits its command buffers through
/// ([`MetalWorkerPool`](super::MetalWorkerPool)): a forward is encoded while the ones before it
/// run — the one in flight, the one queued, and this one.
pub const RING_SLOTS: usize = 3;

/// How a model's forwards reach the device, a fact of the model fixed at expansion
/// ([`InputSetLayout::sets`]): which fixes how many step input sets its pool's workers hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetRole {
    /// Its forwards commit command buffers of their own, through its pool's ring: a set a ring
    /// slot, the host writing each once that slot's last command buffer is done.
    Ring,
    /// Its forwards are only played onto another pool's command buffer (an MTP head's, a block
    /// drafter's: [`super::Onto`]): the one set they read, which the device writes at the head of
    /// each.
    Onto,
}

impl SetRole {
    /// How many step input sets a worker of the role holds.
    pub const fn count(self) -> usize {
        match self {
            Self::Ring => RING_SLOTS,
            Self::Onto => 1,
        }
    }
}

/// One value a step input set of a worker, as many as its role holds ([`SetRole`]), in set order:
/// its sets, a drafter's cycle inputs in each, a dispatch's binding and argument table in each.
pub enum PerSet<T> {
    Ring([T; RING_SLOTS]),
    Onto(T),
}

impl<T> PerSet<T> {
    /// A value a set of a worker of `role`, set `i`'s made by `f(i)`.
    pub fn new(role: SetRole, mut f: impl FnMut(usize) -> T) -> Self {
        match role {
            SetRole::Ring => Self::Ring(std::array::from_fn(f)),
            SetRole::Onto => Self::Onto(f(0)),
        }
    }

    /// A value a set of a worker of `role`, set `i`'s made by `f(i)`; `None` if one is.
    pub fn try_new(role: SetRole, mut f: impl FnMut(usize) -> Option<T>) -> Option<Self> {
        Some(match role {
            SetRole::Ring => {
                let each: Option<Vec<T>> = (0..RING_SLOTS).map(&mut f).collect();
                Self::Ring(each?.try_into().ok()?)
            }
            SetRole::Onto => Self::Onto(f(0)?),
        })
    }

    /// The role whose sets these are.
    pub fn role(&self) -> SetRole {
        match self {
            Self::Ring(_) => SetRole::Ring,
            Self::Onto(_) => SetRole::Onto,
        }
    }

    /// Every set's, in set order.
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Ring(each) => each,
            Self::Onto(one) => std::slice::from_ref(one),
        }
    }

    /// Set `ix`'s: an index its pool minted for its role ([`super::pool::SetIx`]).
    pub fn get(&self, ix: super::pool::SetIx) -> &T {
        &self.as_slice()[ix.get()]
    }

    /// Set `ix`'s, to write.
    pub(super) fn get_mut(&mut self, ix: super::pool::SetIx) -> &mut T {
        let each: &mut [T] = match self {
            Self::Ring(each) => each,
            Self::Onto(one) => std::slice::from_mut(one),
        };
        &mut each[ix.get()]
    }

    /// Every set's, in set order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.as_slice().iter()
    }

    /// Each set's `f` of its value, the same role's.
    pub fn map<'a, U>(&'a self, mut f: impl FnMut(&'a T) -> U) -> PerSet<U> {
        match self {
            Self::Ring(each) => PerSet::Ring(std::array::from_fn(|i| f(&each[i]))),
            Self::Onto(one) => PerSet::Onto(f(one)),
        }
    }
}

/// A worker's step input sets ([`InputSet`]): one a ring slot of its pool's commits, or the one
/// its forwards onto another's command buffer read ([`SetRole`]). A commit's forward reads the set
/// of the ring slot it was committed through, which the host writes once that slot's last command
/// buffer is done; every dispatch binding a step input is baked once a set.
pub type InputSets = PerSet<InputSet>;

/// The buffers one forward's inputs are written into, each sized for the worker's largest
/// bucket, its bytes past what the forward wrote holding the input's padding ([`Input`]).
pub struct InputSet {
    pub input_ids: Input,
    pub positions: Input,
    /// Per-KV-cache-group slot mappings (vLLM hybrid layout): `[num_groups]`, one group for
    /// uniform models, `1 + N` for gemma4 SWA (full + N sliding). A layer binds its group's via
    /// [`RuntimeBindings::layer_to_group`].
    pub slot_mappings: Vec<Input<NoSlot>>,
    pub cu_seqlens_q: Input,
    pub seq_used_k: Input,
    /// Spans block-diagonal attention: `[num_logical_blocks]` u32 SPAN LABEL
    /// per block — `0` = shared/query (attends everything), `k+1` = the k-th
    /// Relocatable span (attends only itself). The prefill attention kernel
    /// reads it as ONE extra mask term (self-only). All-zero (the default and
    /// every non-spans forward) ⇒ the mask is a no-op ⇒ byte-identical.
    pub span_ids: Input,
    /// Per-KV-cache-group block tables, `[num_groups]`, as [`Self::slot_mappings`].
    pub block_tables: Vec<BlockTable>,
    /// `[1]` u32 — the forward's `num_tokens`: the MoE sort's live-pair count reads it.
    pub num_tokens_u32: Input,
    /// `[1]` u32 — the forward's sampled rows' count ([`super::ForwardInputs::sampled_rows`]).
    /// Read by the `gather_sampled_rows`/`put_sampled_rows_back` kernels.
    pub num_sample_rows_u32: Input,
    /// `[num_sample_rows]` u32 — the forward's sampled rows, ascending: Python vLLM's
    /// `logits_indices`. Sized for the worker's largest bucket's `bucket_m`.
    pub sample_indices: Input,
    /// `[num_seqs]` [`GdnSeqSlots`](scratchy_state_decoder_gdn::pool::GdnSeqSlots) — 24 bytes (6
    /// i32s) per batched sequence: its state-pool slot, the snapshot a restore reads its start
    /// state from, the snapshots a save stores into. An all-zero record is a plain step on slot
    /// 0, and a padding sequence past them has no rows (`cu_seqlens_q`'s zeroed tail), so no
    /// kernel runs it.
    pub gdn_state_indices: Input,
    /// `[num_seqs]` u32 — per-sequence fresh flag.
    pub gdn_is_fresh: Input,
    /// `[total_L, vision_head_dim/2]` f32 — vision 2D-RoPE angle table (`freqs`). 16-byte
    /// placeholder on non-vision arches.
    pub vision_rope_freqs: Input,
    /// `[num_tokens, vision_in_features]` model-dtype — vision patch pixel rows. 16-byte
    /// placeholder on non-vision arches.
    pub pixels: Input,
    /// `[num_tokens, vision_embed_dim]` model-dtype — Qwen3.5-VL host-interpolated learned
    /// positional embedding. 16-byte placeholder on non-vision arches and on towers without a
    /// learned positional embedding.
    pub vision_pos_embeds: Input,
    /// `[num_tokens, hidden]` model-dtype — a target model's final hidden states, what an MTP
    /// head reads. 16-byte placeholder on every arch but an MTP head.
    pub target_hidden: Input,
    /// `[max_m, hidden]` model-dtype — projected vision embeddings for the multimodal splice
    /// (text-only batches leave it untouched). 16-byte placeholder on arches without the splice.
    pub mm_embeds: Input,
    /// `[max_m]` u32 — per-`mm_embeds`-row destination text-embedding row (`u32::MAX` = skip).
    pub mm_dst_rows: Input,
    /// `[max_m, ROT_DIM]` model-dtype — per-token MRoPE cos/sin override table (Qwen3.5-VL text
    /// decoder), the band-split rows the macro forward builds. Bound at the rope kernel's cos/sin
    /// slot in place of the static cos/sin source when the attention has an MRoPE section
    /// (`Attention::mrope`). 16-byte placeholder on 1D-rope arches.
    pub mrope_cos_sin: Input,
    /// i32 cu_seqlens for Qwen2.5-VL full-attention layers
    /// (`cu_seqlens_kind = 1`). 16-byte placeholder elsewhere.
    pub vision_cu_seqlens_full: Input,
    /// i32 cu_seqlens for Qwen2.5-VL window-attention layers
    /// (`cu_seqlens_kind = 2`).
    pub vision_cu_seqlens_window: Input,
    /// u32 merged-row window permutation (`EmbeddingGather` kind 0).
    pub vision_window_index: Input,
    /// u32 inverse permutation (`EmbeddingGather` kind 1).
    pub vision_reverse_indices: Input,
    /// u32 SigLIP positional-embedding indices (`PosEmbed` gather).
    pub vision_position_ids: Input,
}

/// A DFlash2 drafter's per-forward inputs in one step input set (`crate::dflash2`), sized for its
/// largest bucket's lanes: each lane's ring slot and policy.
pub struct DraftInputBuffers {
    pub ring_slots: Input,
    pub lane_params: Input,
}

/// The least bytes a buffer of the step inputs takes: a model without an input still binds a
/// buffer there, which its kernels never read.
const LEAST_BUFFER: u64 = 16;

/// The most bytes one command buffer stages for the device to copy at its head (the pool's
/// `Region`s): each write's bytes in whole words at 16-aligned room, each padding one word's
/// room, then the ops copying them ([`crate::select_rows::SelectOp`]), one flush's. Minted where
/// the fact that stops a command buffer's writes is known — the onto set's buffers
/// ([`InputSetLayout::onto_staging`]), a pool owner's deferred steps — and the room its region
/// takes once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingBound(pub usize);

impl StagingBound {
    /// One flush's staging of `writes` (each one's bytes) and `pads` paddings, an op each.
    pub fn of(writes: impl IntoIterator<Item = usize>, pads: usize) -> Self {
        let (mut bytes, mut ops) = (0, pads);
        for len in writes {
            bytes += len.next_multiple_of(16);
            ops += 1;
        }
        let op = size_of::<crate::select_rows::SelectOp>();
        Self(bytes + 16 * pads + (ops * op).next_multiple_of(16))
    }

    /// The most ops it stages: each takes room of the bound.
    pub const fn ops(self) -> usize {
        self.0 / size_of::<crate::select_rows::SelectOp>()
    }

    /// The staging of one flush after another's, on one command buffer.
    pub const fn then(self, next: Self) -> Self {
        Self(self.0 + next.0)
    }
}

/// The bytes of a model's step inputs that follow from the model alone, fixed at expansion
/// (`METAL_INPUT_SET`): each row input's bytes a row, zero for an input the model reads none of.
/// With the pool's rows and block tables ([`InputTables`]), the one statement of what each step
/// input set allocates ([`Self::set`]) and what the memory budget prices ([`Self::sets_bytes`]).
#[derive(Clone, Copy, Debug)]
pub struct InputSetLayout {
    /// How the model's forwards reach the device: how many sets its workers hold.
    pub sets: SetRole,
    /// The compiled ladder's largest bucket's rows, which a DFlash2 drafter's lanes follow.
    pub max_m: u64,
    /// `[vision_head_dim/2]` f32 a row — a vision tower's 2D-RoPE angles.
    pub vision_rope_freqs: u64,
    /// `[vision_in_features]` model-dtype a row — a vision tower's patch rows.
    pub pixels: u64,
    /// `[vision_embed_dim]` model-dtype a row — a vision tower's learned positional embedding.
    pub vision_pos_embeds: u64,
    /// `[target hidden]` model-dtype a row — an MTP head's target hidden rows.
    pub target_hidden: u64,
    /// `[hidden]` model-dtype a row — the multimodal splice's embeddings.
    pub mm_embeds: u64,
    /// One u32 a row — the multimodal splice's destination rows.
    pub mm_dst_rows: u64,
    /// `[ROT_DIM]` model-dtype a row — an MRoPE decoder's cos/sin rows.
    pub mrope_cos_sin: u64,
    /// A DFlash2 drafter's block: its drafts and their anchor (1 on any other model).
    pub draft_rows: u64,
}

/// What a step input set's row and KV inputs follow: the rows of its pool's largest bucket, the KV
/// pool its pool binds, and the serving batch.
#[derive(Clone, Copy, Debug)]
pub struct InputTables {
    /// The pool's largest bucket's rows: no forward brings more. The budget's cap (the pool keeps
    /// the buckets up to it), else the compiled ladder's largest.
    pub max_m: u64,
    /// KV-cache groups: a slot mapping and a block table each.
    pub groups: usize,
    /// Each block table's rows: the most sequences a step brings.
    pub rows: u64,
    /// Each row's blocks: the KV pool's row stride.
    pub stride: u64,
    /// The tokens a full-attention block holds, which a span label covers; 0 for a model without
    /// attention, which reads none.
    pub span_page: u64,
}

/// Each buffer of one step input set's bytes ([`InputSetLayout::bytes_of`]): as [`InputSet`]'s
/// fields, a slot mapping and a block table a KV-cache group.
#[derive(Clone, Copy)]
struct InputSetBytes {
    input_ids: u64,
    positions: u64,
    slot_mapping: u64,
    cu_seqlens_q: u64,
    seq_used_k: u64,
    span_ids: u64,
    block_table: u64,
    num_tokens_u32: u64,
    num_sample_rows_u32: u64,
    sample_indices: u64,
    gdn_state_indices: u64,
    gdn_is_fresh: u64,
    vision_rope_freqs: u64,
    pixels: u64,
    vision_pos_embeds: u64,
    target_hidden: u64,
    mm_embeds: u64,
    mm_dst_rows: u64,
    mrope_cos_sin: u64,
    vision_cu_seqlens_full: u64,
    vision_cu_seqlens_window: u64,
    vision_window_index: u64,
    vision_reverse_indices: u64,
    vision_position_ids: u64,
}

impl InputSetBytes {
    /// The bytes of each input a set holds one of (every one but the slot mappings and block
    /// tables, which it holds a KV-cache group each).
    fn singles(&self) -> [u64; 22] {
        let Self {
            input_ids,
            positions,
            slot_mapping: _,
            cu_seqlens_q,
            seq_used_k,
            span_ids,
            block_table: _,
            num_tokens_u32,
            num_sample_rows_u32,
            sample_indices,
            gdn_state_indices,
            gdn_is_fresh,
            vision_rope_freqs,
            pixels,
            vision_pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
            vision_cu_seqlens_full,
            vision_cu_seqlens_window,
            vision_window_index,
            vision_reverse_indices,
            vision_position_ids,
        } = *self;
        [
            input_ids,
            positions,
            cu_seqlens_q,
            seq_used_k,
            span_ids,
            num_tokens_u32,
            num_sample_rows_u32,
            sample_indices,
            gdn_state_indices,
            gdn_is_fresh,
            vision_rope_freqs,
            pixels,
            vision_pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
            vision_cu_seqlens_full,
            vision_cu_seqlens_window,
            vision_window_index,
            vision_reverse_indices,
            vision_position_ids,
        ]
    }
}

impl InputSetLayout {
    /// A DFlash2 drafter's lanes: the largest bucket's rows, a block each.
    pub const fn lanes(&self) -> u64 {
        self.max_m
            / if self.draft_rows > 0 {
                self.draft_rows
            } else {
                1
            }
    }

    /// Each buffer of one set's bytes over `tables`, each at least [`LEAST_BUFFER`].
    fn bytes_of(&self, tables: InputTables) -> InputSetBytes {
        let m = tables.max_m;
        let b = |bytes: u64| bytes.max(LEAST_BUFFER);
        // Qwen2.5-VL's windowed-attention rows, bounded by the largest bucket: tiny, so every model
        // holds them.
        let window = b((m + 8) * 4);
        let gdn_record = size_of::<scratchy_state_decoder_gdn::pool::GdnSeqSlots>() as u64;
        InputSetBytes {
            input_ids: b(m * 4),
            positions: b(m * 4),
            slot_mapping: b(m * 4),
            cu_seqlens_q: b((m + 1) * 4),
            seq_used_k: b(m * 4),
            // As many labels as a full-attention row reaches: its blocks' tokens.
            span_ids: b(tables.stride * tables.span_page * 4),
            block_table: b(tables.rows * tables.stride * 4),
            num_tokens_u32: b(4),
            num_sample_rows_u32: b(4),
            sample_indices: b(m * 4),
            // A sequence a record, and no more sequences than rows.
            gdn_state_indices: b(m * gdn_record),
            gdn_is_fresh: b(m * 4),
            vision_rope_freqs: b(m * self.vision_rope_freqs),
            pixels: b(m * self.pixels),
            vision_pos_embeds: b(m * self.vision_pos_embeds),
            target_hidden: b(m * self.target_hidden),
            mm_embeds: b(m * self.mm_embeds),
            mm_dst_rows: b(m * self.mm_dst_rows),
            mrope_cos_sin: b(m * self.mrope_cos_sin),
            vision_cu_seqlens_full: window,
            vision_cu_seqlens_window: window,
            vision_window_index: window,
            vision_reverse_indices: window,
            vision_position_ids: window,
        }
    }

    /// The bytes of a drafter's cycle inputs in one set: each lane's ring slot and policy.
    fn draft_bytes(&self) -> (u64, u64) {
        let lanes = self.lanes();
        let params = size_of::<crate::dflash2::DraftLaneParams>() as u64;
        (
            (lanes * 4).max(LEAST_BUFFER),
            (lanes * params).max(LEAST_BUFFER),
        )
    }

    /// One step input set over `tables`, each buffer made by `alloc`, every byte still to pad.
    pub fn set(&self, tables: InputTables, alloc: &mut impl FnMut(u64) -> Buffer) -> InputSet {
        let InputSetBytes {
            input_ids,
            positions,
            slot_mapping,
            cu_seqlens_q,
            seq_used_k,
            span_ids,
            block_table,
            num_tokens_u32,
            num_sample_rows_u32,
            sample_indices,
            gdn_state_indices,
            gdn_is_fresh,
            vision_rope_freqs,
            pixels,
            vision_pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
            vision_cu_seqlens_full,
            vision_cu_seqlens_window,
            vision_window_index,
            vision_reverse_indices,
            vision_position_ids,
        } = self.bytes_of(tables);
        let block_tables = (0..tables.groups)
            .map(|_| BlockTable::new(alloc(block_table), tables.rows as usize))
            .collect();
        let slot_mappings = (0..tables.groups)
            .map(|_| Input::new(alloc(slot_mapping)))
            .collect();
        let mut input = |bytes: u64| Input::new(alloc(bytes));
        InputSet {
            input_ids: input(input_ids),
            positions: input(positions),
            slot_mappings,
            cu_seqlens_q: input(cu_seqlens_q),
            seq_used_k: input(seq_used_k),
            span_ids: input(span_ids),
            block_tables,
            num_tokens_u32: input(num_tokens_u32),
            num_sample_rows_u32: input(num_sample_rows_u32),
            sample_indices: input(sample_indices),
            gdn_state_indices: input(gdn_state_indices),
            gdn_is_fresh: input(gdn_is_fresh),
            vision_rope_freqs: input(vision_rope_freqs),
            pixels: input(pixels),
            vision_pos_embeds: input(vision_pos_embeds),
            target_hidden: input(target_hidden),
            mm_embeds: input(mm_embeds),
            mm_dst_rows: input(mm_dst_rows),
            mrope_cos_sin: input(mrope_cos_sin),
            vision_cu_seqlens_full: input(vision_cu_seqlens_full),
            vision_cu_seqlens_window: input(vision_cu_seqlens_window),
            vision_window_index: input(vision_window_index),
            vision_reverse_indices: input(vision_reverse_indices),
            vision_position_ids: input(vision_position_ids),
        }
    }

    /// A drafter's cycle inputs in one set, each buffer made by `alloc`.
    pub fn draft_inputs(&self, alloc: &mut impl FnMut(u64) -> Buffer) -> DraftInputBuffers {
        let (ring_slots, lane_params) = self.draft_bytes();
        DraftInputBuffers {
            ring_slots: Input::new(alloc(ring_slots)),
            lane_params: Input::new(alloc(lane_params)),
        }
    }

    /// The bytes a worker's step inputs hold over `tables`: its role's sets ([`Self::sets`]),
    /// each with a drafter's cycle inputs when the model is one — what [`Self::set`] and
    /// [`Self::draft_inputs`] allocate, which the memory budget prices beside the KV cache.
    pub fn sets_bytes(&self, tables: InputTables, drafter: bool) -> u64 {
        let bytes = self.bytes_of(tables);
        let groups = tables.groups as u64 * (bytes.slot_mapping + bytes.block_table);
        let draft = match drafter {
            true => {
                let (ring_slots, lane_params) = self.draft_bytes();
                ring_slots + lane_params
            }
            false => 0,
        };
        self.sets.count() as u64 * (bytes.singles().iter().sum::<u64>() + groups + draft)
    }

    /// The most the forwards one [`super::Onto`] plays stage for its set over `tables`, all of
    /// them on one command buffer, which none of them reads until every one is encoded: `plays`
    /// bounds how many there are and the rows and sequences they bring in all ([`OntoPlays`]).
    /// Each stages at most, of an [`crate::OntoCtx`]'s inputs — all a played forward holds —
    /// its tokens, positions, slot mappings, sampled rows and MRoPE rows (and the multimodal
    /// splice's destinations) a row; its cumulative and used KV lengths, its block tables' live
    /// blocks (each row's at most a row's stride) and a drafter's ring slot and lane params a
    /// sequence; and every input of the set written once, at 16-aligned room, and its stale tail
    /// padded once — a block table's, each of its rows.
    pub fn onto_staging(
        &self,
        tables: InputTables,
        drafter: bool,
        plays: OntoPlays,
    ) -> StagingBound {
        let PlayTotals { plays, rows, seqs } = plays.totals(tables);
        if plays == 0 {
            return StagingBound::default();
        }
        let groups = tables.groups as u64;
        let draft = u64::from(drafter);
        // Every write's 16-aligned room and its op, every pad's word and its op: each input of
        // the set, its slot mappings, its block tables' rows, a drafter's two, once each.
        let op = size_of::<crate::select_rows::SelectOp>() as u64;
        let singles = self.bytes_of(tables).singles().len() as u64;
        let inputs = singles + groups + groups * tables.rows + 2 * draft;
        // Its counts' words and `cu_seqlens_q`'s leading zero, and the flush's room.
        let play = inputs * 2 * (16 + op) + 3 * 4 + 16;
        let row = 4 * (3 + groups) + self.mrope_cos_sin + 4.max(self.mm_dst_rows);
        let lane = crate::dflash2::LANE_PARAM_WORDS as u64 * 4;
        let seq = 4 * 2 + groups * tables.stride * 4 + draft * (4 + lane);
        let bytes = plays * play + rows * row + seqs * seq;
        StagingBound(usize::try_from(bytes).expect("an onto region's bytes fit usize"))
    }
}

/// How the forwards one [`super::Onto`] plays onto another's command buffer — a step's — come,
/// a fact of how its pool's owner drafts, fixed at load: what bounds how many there are and the
/// rows and sequences they bring in all ([`InputSetLayout::onto_staging`]). Each is reckoned over
/// the pool's step input tables ([`InputTables`]): its widest forward's rows (`max_m`, its
/// target's prefill cap) and a step's most sequences (`rows`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OntoPlays {
    /// Its forwards are never played onto another's: it commits its own.
    #[default]
    None,
    /// A multi-token-prediction head's passes over a step: pass 1 over the step's rows no draft
    /// reads, then over those a draft can read — each at most the step's — then one pass a
    /// further draft, a row a drafting sequence; `drafts` its most.
    Chained { drafts: usize },
    /// A block drafter's passes over a step: the rebuild of each restored sequence's rings from
    /// its last `window` positions, cut into forwards of the widest bucket's rows; a commit of the
    /// step's rows a snapshot the step saves of a sequence cuts them at — at most
    /// [`GDN_SAVES`](scratchy_state_decoder_gdn::pool::GDN_SAVES) a sequence, as the GDN step
    /// that saves them holds — and the cycle's; and its block draft, `drafts + 1` rows a lane.
    Block { drafts: usize, window: usize },
}

/// What the forwards of one [`super::Onto`] bring in all, at most ([`OntoPlays::totals`]).
struct PlayTotals {
    plays: u64,
    rows: u64,
    seqs: u64,
}

impl OntoPlays {
    /// Its forwards' most, over a pool of `tables`.
    fn totals(self, tables: InputTables) -> PlayTotals {
        let (widest, seqs) = (tables.max_m.max(1), tables.rows);
        match self {
            Self::None => PlayTotals {
                plays: 0,
                rows: 0,
                seqs: 0,
            },
            Self::Chained { drafts } => {
                let (passes, chained) = (drafts as u64 + 1, (drafts as u64).saturating_sub(1));
                PlayTotals {
                    plays: passes,
                    rows: 2 * widest + chained * seqs,
                    seqs: passes * seqs,
                }
            }
            Self::Block { drafts, window } => {
                let rebuilt = seqs * window as u64;
                let chunks = rebuilt.div_ceil(widest);
                let commits = 1 + scratchy_state_decoder_gdn::pool::GDN_SAVES as u64;
                let block = seqs * (drafts as u64 + 1);
                PlayTotals {
                    plays: chunks + commits + 1,
                    // The commits' rows are the step's, cut; no more than the widest forward's.
                    rows: rebuilt + widest + block,
                    // A sequence cut where a rebuild's forward fills is in both.
                    seqs: seqs + chunks + commits * seqs + seqs,
                }
            }
        }
    }
}

impl InputSet {
    /// Every buffer of the set, each once.
    pub fn buffers(&self) -> impl Iterator<Item = &Buffer> {
        let Self {
            input_ids,
            positions,
            slot_mappings,
            cu_seqlens_q,
            seq_used_k,
            span_ids,
            block_tables,
            num_tokens_u32,
            num_sample_rows_u32,
            sample_indices,
            gdn_state_indices,
            gdn_is_fresh,
            vision_rope_freqs,
            pixels,
            vision_pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
            vision_cu_seqlens_full,
            vision_cu_seqlens_window,
            vision_window_index,
            vision_reverse_indices,
            vision_position_ids,
        } = self;
        let one = [
            input_ids,
            positions,
            cu_seqlens_q,
            seq_used_k,
            span_ids,
            num_tokens_u32,
            num_sample_rows_u32,
            sample_indices,
            gdn_state_indices,
            gdn_is_fresh,
            vision_rope_freqs,
            pixels,
            vision_pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
            vision_cu_seqlens_full,
            vision_cu_seqlens_window,
            vision_window_index,
            vision_reverse_indices,
            vision_position_ids,
        ];
        (one.into_iter().map(Input::buffer))
            .chain(slot_mappings.iter().map(Input::buffer))
            .chain(block_tables.iter().map(BlockTable::buffer))
    }
}

/// What a step input's bytes past a forward's own input hold ([`Input`]): the kernels dispatch
/// over the bucket's padded rows and read the padding lanes, so each lane past the input holds a
/// value its reader takes as a no-op. A fact of the input's type, so no write pads an input two
/// ways.
pub trait Padding {
    /// The byte every padding byte holds.
    const BYTE: u8;
}

/// Zero: position 0's row of the rope table, no KV tokens scanned, a readable block.
pub enum Zero {}

impl Padding for Zero {
    const BYTE: u8 = 0;
}

/// `u32::MAX` in every lane: the slot mapping's "write no cache slot" (slot 0 is real storage).
pub enum NoSlot {}

impl Padding for NoSlot {
    const BYTE: u8 = 0xff;
}

/// One step input's buffer, and how many of its leading bytes the last forward wrote: everything
/// past them holds its padding `P`. The buffers are sized for the largest bucket and the longest
/// sequence (a block table: rows × blocks per sequence), while a decode step writes one short row
/// — so a forward re-pads only what the last one wrote past its own, never the whole buffer. A
/// buffer no forward wrote yet is padded whole by its first.
pub struct Input<P: Padding = Zero> {
    buffer: Buffer,
    written: usize,
    _padding: std::marker::PhantomData<P>,
}

impl<P: Padding> Input<P> {
    /// `buffer`, every byte of it still to pad.
    pub fn new(buffer: Buffer) -> Self {
        Self {
            written: buffer.length(),
            buffer,
            _padding: std::marker::PhantomData,
        }
    }

    /// The input's buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Write `src` at the head of the input through `sink`, every byte past it its padding.
    /// `Err`: the bytes `src` needs, more than the buffer holds.
    pub(super) fn write(&mut self, src: &[u8], sink: &mut impl Sink) -> Result<(), usize> {
        self.write_with(src.len(), sink, |out| out.copy_from_slice(src))
    }

    /// Write `len` bytes `fill` makes in place at the head of the input through `sink`, every byte
    /// past them its padding: [`Self::write`] of bytes no caller holds. `Err`: `len`, more than
    /// the buffer holds.
    pub(super) fn write_with(
        &mut self,
        len: usize,
        sink: &mut impl Sink,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), usize> {
        self.cover(len, sink)?;
        if len > 0 {
            sink.put(&self.buffer, 0, len, P::BYTE, fill);
        }
        Ok(())
    }

    /// Take the head `len` bytes as this forward's — written by the device — and pad every byte
    /// past them through `sink`. `Err`: `len`, more than the buffer holds.
    pub(super) fn cover(&mut self, len: usize, sink: &mut impl Sink) -> Result<(), usize> {
        if len > self.buffer.length() {
            return Err(len);
        }
        let stale = std::mem::replace(&mut self.written, len);
        if stale > len {
            sink.pad(&self.buffer, len..stale, P::BYTE);
        }
        Ok(())
    }
}

/// A KV-cache group's block table: `[rows, stride]` u32 block ids, each row its sequence's blocks
/// and zero (the null block) past them — the rows the host builds and the stride the pool's tapes
/// read them at. Each row's written words are its own, so a forward writes only each row's live
/// blocks and re-pads only what the last forward wrote past them, never the row's whole stride
/// (the KV cap rung's width, which follows the pool, not the context).
pub struct BlockTable {
    buffer: Buffer,
    /// Each row's leading words the last forward wrote — every word past them zero — `u32::MAX`
    /// for a row no forward wrote yet, padded whole by the first. A row a buffer's rows, room taken
    /// once.
    written: Vec<u32>,
}

impl BlockTable {
    /// `buffer`, of `rows` rows, every word of it still to pad.
    pub fn new(buffer: Buffer, rows: usize) -> Self {
        Self {
            buffer,
            written: vec![u32::MAX; rows],
        }
    }

    /// The table's buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Write `table`'s rows (`[n, stride]`, `n` its rows), each up to its live words `live` names
    /// ([`LiveBlocks`]), through `sink`; every word past them, and every row past `n` the last
    /// forward wrote, zero. `Err`: the bytes `table` needs, more than the buffer holds.
    pub(super) fn write(
        &mut self,
        table: &[u32],
        stride: usize,
        live: &LiveBlocks<'_>,
        sink: &mut impl Sink,
    ) -> Result<(), usize> {
        let bytes = std::mem::size_of_val(table);
        let rows = table.len().checked_div(stride).unwrap_or(0);
        if bytes > self.buffer.length() || rows > self.written.len() {
            return Err(bytes);
        }
        let word = size_of::<u32>();
        // The rows the buffer holds at this stride.
        let fits = self.buffer.length() / (stride * word).max(1);
        for (i, written) in self.written.iter_mut().take(fits).enumerate() {
            let at = i * stride * word;
            let row = table.get(i * stride..(i + 1) * stride).unwrap_or(&[]);
            let len = live.of(i, row);
            let stale = (*written as usize).min(stride);
            *written = len as u32;
            if stale > len {
                sink.pad(&self.buffer, at + len * word..at + stale * word, 0);
            }
            if len > 0 {
                let live = &row[..len];
                // SAFETY: `u32` has no padding and every byte of it is initialized.
                let src = unsafe {
                    std::slice::from_raw_parts(live.as_ptr().cast::<u8>(), size_of_val(live))
                };
                sink.put(&self.buffer, at, src.len(), 0, |out| {
                    out.copy_from_slice(src)
                });
            }
        }
        Ok(())
    }
}

/// How many leading words of each block-table row a step writes: the blocks its sequence's used
/// KV spans (`seq_used_k` at the model's smallest page, so at least every group's, the most any
/// reader that exits past `seq_used_k` walks), then the blocks the scheduler allotted it past
/// them — its next tokens' (a chain advances into them, `chain_advance.metal`) — up to the first
/// null block. The scheduler's null block (0) pads a row only before its used blocks (a sliding
/// window's evicted head, `scheduler::core::NULL_BLOCK`) and past its last block (the host's
/// row padding), so every word past the first null one past the used blocks is zero: the rows
/// land on the device as the host built them, whole.
pub struct LiveBlocks<'a> {
    /// `[rows]` each sequence's used KV length.
    seq_used_k: &'a [u32],
    /// The smallest page any group's blocks hold, in tokens.
    page: u32,
}

impl<'a> LiveBlocks<'a> {
    pub fn new(seq_used_k: &'a [u32], page: u32) -> Self {
        Self { seq_used_k, page }
    }

    /// The blocks sequence `i`'s used KV spans, at the smallest page: what every reader that
    /// exits past `seq_used_k` walks of its row, at most.
    pub fn used(&self, i: usize) -> usize {
        let kv = self.seq_used_k.get(i).copied().unwrap_or(0);
        kv.div_ceil(self.page.max(1)) as usize
    }

    /// The leading words of `row`, sequence `i`'s, that are not its zero tail.
    fn of(&self, i: usize, row: &[u32]) -> usize {
        let used = self.used(i).min(row.len());
        used + row[used..].iter().take_while(|&&b| b != 0).count()
    }
}

/// Where a step's host writes go: straight into buffers no command buffer reads (a ring slot's
/// set, once that slot's last command buffer is done), or staged for the device to copy at the
/// head of the step's command buffer (the onto set; a deferred step's sampler inputs). Each
/// write's bytes are built once, where they are written.
pub trait Put {
    /// `len` bytes `fill` writes, `at` bytes (a whole word) into `to`; a writer of whole words
    /// pads the last with `byte`.
    fn put(&mut self, to: &Buffer, at: usize, len: usize, byte: u8, fill: impl FnOnce(&mut [u8]));
}

/// A [`Put`] of step inputs, which also re-pads what an earlier forward wrote past this one's
/// ([`Input`]).
pub trait Sink: Put {
    /// `range` of `to`, every byte `byte`.
    fn pad(&mut self, to: &Buffer, range: std::ops::Range<usize>, byte: u8);
}

/// A forward's writes the device makes at the head of its command buffer, after the host's: the
/// bytes earlier forwards wrote on the device, then what a deferred forward picks there
/// ([`crate::select_rows`]). A worker keeps one, cleared for each forward it runs: its room, taken
/// at the worker's spawn for the most a forward makes, is every later forward's.
#[derive(Debug, Default)]
pub struct DeviceWrites {
    pub(super) ops: Vec<DeviceWrite>,
}

/// One of [`DeviceWrites::ops`], in order.
#[derive(Debug)]
pub(super) enum DeviceWrite {
    /// `len` bytes `offset` into `src`, which an earlier forward wrote, to `to` at `at`.
    Copy {
        src: Buffer,
        offset: usize,
        to: Buffer,
        at: usize,
        len: usize,
    },
    /// `count` [`SelectOp`](crate::select_rows::SelectOp)s at `ops` (a GPU address), the bytes
    /// they copy in the region at `region`, run by the pool's `select_rows` after the writes
    /// before them.
    Select { region: u64, ops: u64, count: usize },
}

/// What a dispatch binding a runtime buffer binds: one buffer, or one a step input set
/// ([`RuntimeBindings::bound`]).
pub enum Bound<'a> {
    /// A buffer every forward shares: a cache, a state pool, a drafter's rings.
    Persistent(&'a Buffer),
    /// A step input: the buffer of each set, in set order.
    PerSet(PerSet<&'a Buffer>),
}

impl RuntimeBindings {
    /// A layer's KV-cache group index. Falls back to group 0 when
    /// `layer_to_group` is empty (placeholder/empty runtimes that never
    /// dispatch a paged-cache kernel) or shorter than `layer` — uniform
    /// single-group behavior.
    #[inline]
    fn group_of(&self, layer: super::ids::LayerId) -> usize {
        self.layer_to_group
            .get(layer.get() as usize)
            .map(|&g| g as usize)
            .unwrap_or(0)
    }

    /// The drafter bindings a `Draft*` binding, or a drafter's device input, resolves to: only a
    /// drafter's tape binds them, and its factory always provisions them.
    pub(super) fn drafter(&self) -> &DraftBindings {
        (self.draft.as_ref())
            .expect("a drafter's binding in the tape of a model that is no drafter")
    }

    /// The int8 store a `KvCodes*` / `KvScales*` binding resolves to. Only an int8 model's tape
    /// binds them, and its factory always provisions them, so a miss is a model-meta bug like an
    /// out-of-range `KvCache*` layer.
    fn int8(&self) -> &Int8KvBuffers {
        self.int8
            .as_ref()
            .expect("an int8 KV binding in the tape of a model whose KV codec is dense")
    }

    /// The buffer each set holds of a step input, `input` picking it from a set.
    fn per_set(&self, input: impl Fn(&InputSet) -> &Input) -> Bound<'_> {
        Bound::PerSet(self.sets.map(|set| input(set).buffer()))
    }

    /// Resolve a [`RuntimeBindingKind`] to what the worker bakes into the dispatch: a buffer
    /// every forward shares, or a step input's buffer in each set. The one place a kind is a step
    /// input or not. Panics if a `KvCache*` layer index exceeds the held `Vec` length — that's a
    /// model-meta bug, not a data-driven failure mode.
    pub fn bound(&self, kind: RuntimeBindingKind) -> Bound<'_> {
        use Bound::Persistent;
        // A drafter's cycle input, `input` picking it from a set's.
        let draft_input = |input: fn(&DraftInputBuffers) -> &Input| {
            Bound::PerSet(self.drafter().inputs.map(|set| input(set).buffer()))
        };
        match kind {
            RuntimeBindingKind::InputIds => self.per_set(|s| &s.input_ids),
            RuntimeBindingKind::Positions => self.per_set(|s| &s.positions),
            RuntimeBindingKind::SlotMapping { layer } => {
                let group = self.group_of(layer);
                Bound::PerSet(self.sets.map(|set| set.slot_mappings[group].buffer()))
            }
            RuntimeBindingKind::CuSeqlensQ => self.per_set(|s| &s.cu_seqlens_q),
            RuntimeBindingKind::SeqUsedK => self.per_set(|s| &s.seq_used_k),
            RuntimeBindingKind::SpanIds => self.per_set(|s| &s.span_ids),
            RuntimeBindingKind::BlockTable { layer } => {
                let group = self.group_of(layer);
                Bound::PerSet(self.sets.map(|set| set.block_tables[group].buffer()))
            }
            RuntimeBindingKind::KvCacheK { layer } => {
                Persistent(&self.kv_cache_k[layer.get() as usize])
            }
            RuntimeBindingKind::KvCacheV { layer } => {
                Persistent(&self.kv_cache_v[layer.get() as usize])
            }
            RuntimeBindingKind::BlockUnrotatedFlags { layer } => {
                Persistent(&self.block_unrotated_flags[layer.get() as usize])
            }
            RuntimeBindingKind::KvCodesK { layer } => {
                Persistent(&self.int8().codes_k[layer.get() as usize])
            }
            RuntimeBindingKind::KvCodesV { layer } => {
                Persistent(&self.int8().codes_v[layer.get() as usize])
            }
            RuntimeBindingKind::KvScalesK { layer } => {
                Persistent(&self.int8().scales_k[layer.get() as usize])
            }
            RuntimeBindingKind::KvScalesV { layer } => {
                Persistent(&self.int8().scales_v[layer.get() as usize])
            }
            RuntimeBindingKind::NumTokensU32 => self.per_set(|s| &s.num_tokens_u32),
            RuntimeBindingKind::NumSampleRowsU32 => self.per_set(|s| &s.num_sample_rows_u32),
            RuntimeBindingKind::SampleIndices => self.per_set(|s| &s.sample_indices),
            RuntimeBindingKind::GdnConvState { layer } => {
                Persistent(&self.gdn_state_conv[layer.get() as usize])
            }
            RuntimeBindingKind::GdnSsmState { layer } => {
                Persistent(&self.gdn_state_ssm[layer.get() as usize])
            }
            RuntimeBindingKind::GdnConvLanes { layer } => {
                Persistent(&self.gdn_lanes_conv[layer.get() as usize])
            }
            RuntimeBindingKind::GdnSsmLanes { layer } => {
                Persistent(&self.gdn_lanes_ssm[layer.get() as usize])
            }
            RuntimeBindingKind::GdnStateIndices => self.per_set(|s| &s.gdn_state_indices),
            RuntimeBindingKind::GdnIsFresh => self.per_set(|s| &s.gdn_is_fresh),
            RuntimeBindingKind::VisionRopeFreqs => self.per_set(|s| &s.vision_rope_freqs),
            RuntimeBindingKind::Pixels => self.per_set(|s| &s.pixels),
            RuntimeBindingKind::VisionPosEmbeds => self.per_set(|s| &s.vision_pos_embeds),
            RuntimeBindingKind::TargetHidden => self.per_set(|s| &s.target_hidden),
            RuntimeBindingKind::MmEmbeds => self.per_set(|s| &s.mm_embeds),
            RuntimeBindingKind::MmDstRows => self.per_set(|s| &s.mm_dst_rows),
            RuntimeBindingKind::MropeCosSin => self.per_set(|s| &s.mrope_cos_sin),
            RuntimeBindingKind::VisionCuSeqlensFull => self.per_set(|s| &s.vision_cu_seqlens_full),
            RuntimeBindingKind::VisionCuSeqlensWindow => {
                self.per_set(|s| &s.vision_cu_seqlens_window)
            }
            RuntimeBindingKind::VisionWindowIndex => self.per_set(|s| &s.vision_window_index),
            RuntimeBindingKind::VisionReverseIndices => self.per_set(|s| &s.vision_reverse_indices),
            RuntimeBindingKind::VisionPositionIds => self.per_set(|s| &s.vision_position_ids),
            RuntimeBindingKind::DraftCapture => Persistent(&self.draft_capture),
            RuntimeBindingKind::DraftRingKeys { layer } => {
                Persistent(&self.drafter().persistent.ring_keys[layer.get() as usize])
            }
            RuntimeBindingKind::DraftRingValues { layer } => {
                Persistent(&self.drafter().persistent.ring_values[layer.get() as usize])
            }
            RuntimeBindingKind::DraftRingSlots => draft_input(|d| &d.ring_slots),
            RuntimeBindingKind::DraftWindow => Persistent(&self.drafter().persistent.windows),
            RuntimeBindingKind::DraftRetained => Persistent(&self.drafter().persistent.retained),
            RuntimeBindingKind::DraftLaneParams => draft_input(|d| &d.lane_params),
            RuntimeBindingKind::DraftOutputs(region) => {
                Persistent(self.drafter().persistent.output(region))
            }
        }
    }
}

#[cfg(test)]
impl RuntimeBindings {
    /// A `role` worker's bindings of `num_layers` placeholder KV layers and no state, each step
    /// input `bytes` long (its counts 4), every buffer made by `alloc`.
    pub(super) fn placeholder(
        mut alloc: impl FnMut(u64) -> Buffer,
        num_layers: usize,
        bytes: u64,
        role: SetRole,
    ) -> Self {
        let sets = InputSets::new(role, |_| {
            let slot_mappings = vec![Input::new(alloc(bytes))];
            let block_tables = vec![BlockTable::new(alloc(bytes), bytes as usize / 4)];
            let mut input = |n: u64| Input::new(alloc(n));
            InputSet {
                input_ids: input(bytes),
                positions: input(bytes),
                slot_mappings,
                cu_seqlens_q: input(bytes),
                seq_used_k: input(bytes),
                span_ids: input(bytes),
                block_tables,
                num_tokens_u32: input(4),
                num_sample_rows_u32: input(4),
                sample_indices: input(bytes),
                gdn_state_indices: input(bytes),
                gdn_is_fresh: input(bytes),
                vision_rope_freqs: input(bytes),
                pixels: input(bytes),
                vision_pos_embeds: input(bytes),
                target_hidden: input(bytes),
                mm_embeds: input(bytes),
                mm_dst_rows: input(bytes),
                mrope_cos_sin: input(bytes),
                vision_cu_seqlens_full: input(bytes),
                vision_cu_seqlens_window: input(bytes),
                vision_window_index: input(bytes),
                vision_reverse_indices: input(bytes),
                vision_position_ids: input(bytes),
            }
        });
        Self {
            sets,
            onto_staging: StagingBound(1 << 20),
            layer_to_group: Vec::new(),
            kv_cache_k: (0..num_layers).map(|_| alloc(16)).collect(),
            kv_cache_v: (0..num_layers).map(|_| alloc(16)).collect(),
            block_unrotated_flags: (0..num_layers).map(|_| alloc(16)).collect(),
            int8: None,
            gdn_state_conv: Vec::new(),
            gdn_state_ssm: Vec::new(),
            gdn_lanes_conv: Vec::new(),
            gdn_lanes_ssm: Vec::new(),
            draft_capture: alloc(16),
            draft: None,
        }
    }
}
