// SPDX-License-Identifier: Apache-2.0
//! Per-forward runtime buffers that the worker re-binds across forwards.
//!
//! Each [`Binding::Runtime`](super::lowered::Binding::Runtime) on the
//! lowered tape names one of these slots. The worker bakes the
//! buffer's pointer into the dispatch at recording time — so the buffers themselves
//! must outlive every call. The engine writes new content into each
//! buffer's `contents()` on every forward and re-runs
//! the MTL4 compute encoder; no dispatch re-recording happens on the
//! per-forward path.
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
/// per layer (`[num_layers]`), kept across forwards; and a cycle's per-lane inputs and outputs.
#[derive(Clone)]
pub struct DraftRuntimeBuffers {
    pub ring_keys: Vec<Buffer>,
    pub ring_values: Vec<Buffer>,
    pub ring_slots: Buffer,
    /// Every ring slot's context window (`RuntimeBindingKind::DraftWindow`), kept across
    /// forwards with the rings.
    pub windows: Buffer,
    pub retained: Buffer,
    pub lane_params: Buffer,
    /// One buffer per [`crate::dflash2::DraftOutput`] region, in [`DraftOutput::ALL`]'s order.
    ///
    /// [`DraftOutput::ALL`]: crate::dflash2::DraftOutput::ALL
    pub outputs: [Buffer; 6],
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
    pub input_ids: Buffer,
    pub positions: Buffer,
    pub cu_seqlens_q: Buffer,
    pub seq_used_k: Buffer,
    /// Spans block-diagonal attention: `[num_logical_blocks]` u32 SPAN LABEL
    /// per block — `0` = shared/query (attends everything), `k+1` = the k-th
    /// Relocatable span (attends only itself). The prefill attention kernel
    /// reads it as ONE extra mask term (self-only). All-zero (the default and
    /// every non-spans forward) ⇒ the mask is a no-op ⇒ byte-identical.
    pub span_ids: Buffer,
    /// Per-KV-cache-group slot_mappings and block tables (vLLM hybrid layout).
    /// `[num_groups]`: one group for uniform models, `1 + N` for gemma4 SWA
    /// (full + N sliding). A layer binds its group's buffer via
    /// [`Self::layer_to_group`]. The worker fills each group's buffer from the
    /// scheduler's per-group block IDs (full-class slot_mapping encoded with
    /// the page-unified `GLOBAL_BLOCK_SIZE`, sliding with `BLOCK_SIZE`).
    pub slot_mappings: Vec<Buffer>,
    pub block_tables: Vec<Buffer>,
    /// `[num_layers]` u32 — each layer's KV-cache group index, indexing
    /// [`Self::slot_mappings`] / [`Self::block_tables`]. All-zero on uniform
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
    /// `[1]` u32 — the in-flight forward's `num_tokens`, which the pool writes at the start of
    /// every `forward()`: the MoE sort's live-pair count reads it.
    pub num_tokens_u32: Buffer,
    /// `[1]` u32 — the in-flight forward's sampled rows' count
    /// ([`super::ForwardInputs::sampled_rows`]). Read by the
    /// `gather_sampled_rows`/`put_sampled_rows_back` kernels.
    pub num_sample_rows_u32: Buffer,
    /// `[num_sample_rows]` u32 — the in-flight forward's sampled rows,
    /// ascending: Python vLLM's `logits_indices`. Sized at construction
    /// for the worker's largest bucket's `bucket_m`; the pool writes the
    /// in-flight rows at the start of every forward.
    pub sample_indices: Buffer,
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
    /// `[num_seqs]` [`GdnSeqSlots`](scratchy_state_decoder_gdn::pool::GdnSeqSlots) — 24 bytes (6
    /// i32s) per batched sequence: its state-pool slot, the snapshot a restore reads its start
    /// state from, the snapshots a save stores into. Shared storage; the pool overwrites
    /// `contents()` each forward and zeroes the tail past them: an all-zero record is a plain step
    /// on slot 0, and a padding sequence past them has no rows (`cu_seqlens_q`'s zeroed tail), so
    /// no kernel runs it.
    pub gdn_state_indices: Buffer,
    /// `[num_seqs]` u32 — per-sequence fresh flag. Shared storage.
    pub gdn_is_fresh: Buffer,
    /// `[total_L, vision_head_dim/2]` f32 — vision 2D-RoPE angle table
    /// (`freqs`). Shared storage; the pool overwrites `contents()` each
    /// forward. 16-byte placeholder on non-vision arches.
    pub vision_rope_freqs: Buffer,
    /// `[num_tokens, vision_in_features]` model-dtype — vision patch
    /// pixel rows. Shared storage; overwritten per forward. 16-byte
    /// placeholder on non-vision arches.
    pub pixels: Buffer,
    /// `[num_tokens, vision_embed_dim]` model-dtype — Qwen3.5-VL
    /// host-interpolated learned positional embedding. Shared storage;
    /// overwritten per forward. 16-byte placeholder on non-vision arches
    /// and on towers without a learned positional embedding.
    pub vision_pos_embeds: Buffer,
    /// `[num_tokens, hidden]` model-dtype — a target model's final hidden states, what an MTP
    /// head reads. Shared storage; overwritten per forward. 16-byte placeholder on every arch
    /// but an MTP head.
    pub target_hidden: Buffer,
    /// `[max_m, hidden]` model-dtype — projected vision embeddings for
    /// the multimodal splice. Shared storage; overwritten per forward
    /// (text-only batches leave it untouched). 16-byte placeholder on
    /// arches without the splice.
    pub mm_embeds: Buffer,
    /// `[max_m]` u32 — per-`mm_embeds`-row destination text-embedding row
    /// (`u32::MAX` = skip). Shared storage; overwritten per forward.
    pub mm_dst_rows: Buffer,
    /// `[max_m, ROT_DIM]` model-dtype — per-token MRoPE cos/sin override
    /// table (Qwen3.5-VL text decoder). Shared storage; the pool
    /// overwrites `contents()` each forward with the band-split rows the
    /// macro forward builds. Bound at the rope kernel's cos/sin slot in
    /// place of the static cos/sin source when the attention has an MRoPE section (`Attention::mrope`).
    /// 16-byte placeholder on 1D-rope arches.
    pub mrope_cos_sin: Buffer,
    /// i32 cu_seqlens for Qwen2.5-VL full-attention layers
    /// (`cu_seqlens_kind = 1`). 16-byte placeholder elsewhere.
    pub vision_cu_seqlens_full: Buffer,
    /// i32 cu_seqlens for Qwen2.5-VL window-attention layers
    /// (`cu_seqlens_kind = 2`).
    pub vision_cu_seqlens_window: Buffer,
    /// u32 merged-row window permutation (`EmbeddingGather` kind 0).
    pub vision_window_index: Buffer,
    /// u32 inverse permutation (`EmbeddingGather` kind 1).
    pub vision_reverse_indices: Buffer,
    /// u32 SigLIP positional-embedding indices (`PosEmbed` gather).
    pub vision_position_ids: Buffer,
    /// `[max_m, slots · hidden]` model-dtype — the rows a target captures for the DFlash2 drafter
    /// compiled beside it (`RuntimeBindingKind::DraftCapture`), kept past the forward for the
    /// drafter's commit. 16-byte placeholder on a model no drafter reads.
    pub draft_capture: Buffer,
    /// A DFlash2 drafter's buffers — `Some` exactly for a drafter, the only model whose tapes
    /// bind them.
    pub draft: Option<DraftRuntimeBuffers>,
    /// How much of each input buffer the last forward wrote ([`WrittenExtents`]).
    pub written: WrittenExtents,
}

/// What a runtime input buffer's bytes past a forward's own input must hold: the kernels dispatch
/// over the bucket's padded rows and read the padding lanes, so each lane past the input holds a
/// value its reader takes as a no-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    /// Zero: position 0's row of the rope table, no KV tokens scanned, a readable block.
    Zero,
    /// `u32::MAX` in every lane: the slot mapping's "write no cache slot" (slot 0 is real storage).
    NoSlot,
}

impl Padding {
    fn byte(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::NoSlot => 0xff,
        }
    }
}

/// How many leading bytes of each runtime input buffer the last forward wrote, by the buffer's
/// address: everything past them still holds its [`Padding`]. The buffers are sized for the
/// largest bucket and the longest sequence (a block table: rows × blocks per sequence), while a
/// decode step writes one short row — so a forward re-pads only what the last one wrote, never
/// the whole buffer. A buffer no forward wrote yet is padded whole.
#[derive(Debug, Default)]
pub struct WrittenExtents(std::sync::Mutex<std::collections::HashMap<u64, usize>>);

impl WrittenExtents {
    /// Record `src` for the head of `buffer`, every byte past it the `padding`. `Err`: the bytes
    /// `src` needs, more than the buffer holds.
    pub fn write(
        &self,
        buffer: &Buffer,
        src: &[u8],
        padding: Padding,
        writes: &mut InputWrites,
    ) -> Result<(), usize> {
        self.cover(buffer, src.len(), padding, writes)?;
        if !src.is_empty() {
            writes.stage(buffer, src);
        }
        Ok(())
    }

    /// Record `len` bytes `fill` writes in place, in room staged for the head of `buffer`, every
    /// byte past them the `padding`: [`Self::write`] of bytes no caller holds. `Err`: `len`, more
    /// than the buffer holds.
    pub fn write_with(
        &self,
        buffer: &Buffer,
        len: usize,
        padding: Padding,
        writes: &mut InputWrites,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), usize> {
        self.cover(buffer, len, padding, writes)?;
        if len > 0 {
            writes.stage_with(buffer, len, fill);
        }
        Ok(())
    }

    /// Record the head `len` bytes of `buffer` as this forward's — written by the caller — and
    /// every byte past them the `padding`. `Err`: `len`, more than the buffer holds.
    pub fn cover(
        &self,
        buffer: &Buffer,
        len: usize,
        padding: Padding,
        writes: &mut InputWrites,
    ) -> Result<(), usize> {
        if len > buffer.length() {
            return Err(len);
        }
        let mut written = self.0.lock().expect("written extents");
        let stale = (written.insert(buffer.gpuAddress(), len)).unwrap_or(buffer.length());
        if stale > len {
            let (to, range, byte) = (buffer.clone(), len..stale, padding.byte());
            writes.ops.push(InputWrite::Fill { to, range, byte });
        }
        Ok(())
    }
}

/// A forward's runtime-input writes, made by the device at the head of its command buffer: the
/// forward before it may still be reading those buffers. The host writes only `staged`. A worker
/// keeps one, cleared for each forward it runs: the room its forwards grew stays theirs.
#[derive(Debug, Default)]
pub struct InputWrites {
    pub(super) staged: Vec<u8>,
    pub(super) ops: Vec<InputWrite>,
}

impl InputWrites {
    /// None yet, every byte of room the earlier forwards grew kept.
    pub(super) fn clear(&mut self) {
        self.staged.clear();
        self.ops.clear();
    }

    /// `src`, staged for the head of `to`.
    pub(super) fn stage(&mut self, to: &Buffer, src: &[u8]) {
        let at = self.raw(src);
        let (to, len) = (to.clone(), src.len());
        self.ops.push(InputWrite::Staged { to, at, len });
    }

    /// `len` bytes `fill` writes where they are staged, for the head of `to`.
    pub(super) fn stage_with(&mut self, to: &Buffer, len: usize, fill: impl FnOnce(&mut [u8])) {
        let at = self.reserve(len);
        fill(&mut self.staged[at..at + len]);
        let to = to.clone();
        self.ops.push(InputWrite::Staged { to, at, len });
    }

    /// `src`, staged for the device to read in place: its offset in `staged`.
    pub(super) fn raw(&mut self, src: &[u8]) -> usize {
        let at = self.staged.len().next_multiple_of(16);
        self.staged.resize(at, 0);
        self.staged.extend_from_slice(src);
        at
    }

    /// `len` zeroed bytes staged for the device to read in place, which [`Self::put`] fills: their
    /// offset in `staged`.
    pub(super) fn reserve(&mut self, len: usize) -> usize {
        let at = self.staged.len().next_multiple_of(16);
        self.staged.resize(at + len, 0);
        at
    }

    /// `src` over the staged bytes from `at`, inside room [`Self::reserve`] made: `N` bytes, a
    /// length the compiler knows, so the write is a few stores and no copy call.
    pub(super) fn put<const N: usize>(&mut self, at: usize, src: &[u8; N]) {
        self.staged[at..at + N].copy_from_slice(src);
    }
}

/// One of [`InputWrites::ops`], in order.
#[derive(Debug)]
pub(super) enum InputWrite {
    /// `len` bytes of `staged` from `at`, to the head of `to`.
    Staged { to: Buffer, at: usize, len: usize },
    /// `range` of `to`, every byte `byte`.
    Fill {
        to: Buffer,
        range: std::ops::Range<usize>,
        byte: u8,
    },
    /// `len` bytes `offset` into `src`, which an earlier forward wrote, to `to` at `at`.
    Device {
        src: Buffer,
        offset: usize,
        to: Buffer,
        at: usize,
        len: usize,
    },
    /// `count` [`SelectOp`](crate::select_rows::SelectOp)s `ops_at` bytes into `staged`, their
    /// tables there too, run by `pipeline` after the writes before them.
    Select {
        ops_at: usize,
        count: usize,
        pipeline: crate::off_tape::OffTapePipeline<{ crate::kernel_bindings::SELECT_ROWS }>,
    },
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

    /// The drafter buffers a `Draft*` binding resolves to: only a drafter's tape binds them, and
    /// its factory always provisions them.
    fn draft(&self) -> &DraftRuntimeBuffers {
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

    /// Resolve a [`RuntimeBindingKind`] to the buffer the worker
    /// should bake into the dispatch. Panics if a `KvCache*` layer index
    /// exceeds the held `Vec` length — that's a model-meta bug, not a
    /// data-driven failure mode.
    pub fn buffer_for(&self, kind: RuntimeBindingKind) -> &Buffer {
        match kind {
            RuntimeBindingKind::InputIds => &self.input_ids,
            RuntimeBindingKind::Positions => &self.positions,
            RuntimeBindingKind::SlotMapping { layer } => &self.slot_mappings[self.group_of(layer)],
            RuntimeBindingKind::CuSeqlensQ => &self.cu_seqlens_q,
            RuntimeBindingKind::SeqUsedK => &self.seq_used_k,
            RuntimeBindingKind::SpanIds => &self.span_ids,
            RuntimeBindingKind::BlockTable { layer } => &self.block_tables[self.group_of(layer)],
            RuntimeBindingKind::KvCacheK { layer } => &self.kv_cache_k[layer.get() as usize],
            RuntimeBindingKind::KvCacheV { layer } => &self.kv_cache_v[layer.get() as usize],
            RuntimeBindingKind::BlockUnrotatedFlags { layer } => {
                &self.block_unrotated_flags[layer.get() as usize]
            }
            RuntimeBindingKind::KvCodesK { layer } => &self.int8().codes_k[layer.get() as usize],
            RuntimeBindingKind::KvCodesV { layer } => &self.int8().codes_v[layer.get() as usize],
            RuntimeBindingKind::KvScalesK { layer } => &self.int8().scales_k[layer.get() as usize],
            RuntimeBindingKind::KvScalesV { layer } => &self.int8().scales_v[layer.get() as usize],
            RuntimeBindingKind::NumTokensU32 => &self.num_tokens_u32,
            RuntimeBindingKind::NumSampleRowsU32 => &self.num_sample_rows_u32,
            RuntimeBindingKind::SampleIndices => &self.sample_indices,
            RuntimeBindingKind::GdnConvState { layer } => {
                &self.gdn_state_conv[layer.get() as usize]
            }
            RuntimeBindingKind::GdnSsmState { layer } => &self.gdn_state_ssm[layer.get() as usize],
            RuntimeBindingKind::GdnConvLanes { layer } => {
                &self.gdn_lanes_conv[layer.get() as usize]
            }
            RuntimeBindingKind::GdnSsmLanes { layer } => &self.gdn_lanes_ssm[layer.get() as usize],
            RuntimeBindingKind::GdnStateIndices => &self.gdn_state_indices,
            RuntimeBindingKind::GdnIsFresh => &self.gdn_is_fresh,
            RuntimeBindingKind::VisionRopeFreqs => &self.vision_rope_freqs,
            RuntimeBindingKind::Pixels => &self.pixels,
            RuntimeBindingKind::VisionPosEmbeds => &self.vision_pos_embeds,
            RuntimeBindingKind::TargetHidden => &self.target_hidden,
            RuntimeBindingKind::MmEmbeds => &self.mm_embeds,
            RuntimeBindingKind::MmDstRows => &self.mm_dst_rows,
            RuntimeBindingKind::MropeCosSin => &self.mrope_cos_sin,
            RuntimeBindingKind::VisionCuSeqlensFull => &self.vision_cu_seqlens_full,
            RuntimeBindingKind::VisionCuSeqlensWindow => &self.vision_cu_seqlens_window,
            RuntimeBindingKind::VisionWindowIndex => &self.vision_window_index,
            RuntimeBindingKind::VisionReverseIndices => &self.vision_reverse_indices,
            RuntimeBindingKind::VisionPositionIds => &self.vision_position_ids,
            RuntimeBindingKind::DraftCapture => &self.draft_capture,
            RuntimeBindingKind::DraftRingKeys { layer } => {
                &self.draft().ring_keys[layer.get() as usize]
            }
            RuntimeBindingKind::DraftRingValues { layer } => {
                &self.draft().ring_values[layer.get() as usize]
            }
            RuntimeBindingKind::DraftRingSlots => &self.draft().ring_slots,
            RuntimeBindingKind::DraftWindow => &self.draft().windows,
            RuntimeBindingKind::DraftRetained => &self.draft().retained,
            RuntimeBindingKind::DraftLaneParams => &self.draft().lane_params,
            RuntimeBindingKind::DraftOutputs(region) => self.draft().output(region),
        }
    }
}
