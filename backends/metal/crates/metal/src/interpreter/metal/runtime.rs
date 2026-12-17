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
/// host inputs are a step input set's ([`DraftInputBuffers`]).
///
/// [`DeviceInputInto::DraftRetained`]: super::DeviceInputInto::DraftRetained
#[derive(Clone)]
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
    /// The buffers each forward's inputs are written into, one set a ring slot of the pool's
    /// commits and one its forwards played onto another's command buffer read ([`InputSets`]).
    pub sets: InputSets,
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
    /// A DFlash2 drafter's buffers — `Some` exactly for a drafter, the only model whose tapes
    /// bind them.
    pub draft: Option<DraftRuntimeBuffers>,
}

/// How many ring slots a pool commits its command buffers through
/// ([`MetalWorkerPool`](super::MetalWorkerPool)): a forward is encoded while the ones before it
/// run — the one in flight, the one queued, and this one.
pub const RING_SLOTS: usize = 3;

/// How many step input sets a worker holds: one a ring slot, and the one its forwards played onto
/// another pool's command buffer read ([`super::Onto`]).
pub const INPUT_SETS: usize = RING_SLOTS + 1;

/// A worker's step input sets ([`InputSet`]), one a ring slot of its pool's commits and the last
/// its forwards onto another's command buffer read. A commit's forward reads the set of the ring
/// slot it was committed through, which the host writes once that slot's last command buffer is
/// done; every dispatch binding a step input is baked once a set.
pub struct InputSets([InputSet; INPUT_SETS]);

impl InputSets {
    /// Every set, each built by `set`.
    pub fn new(set: impl FnMut() -> InputSet) -> Self {
        let mut set = set;
        Self(std::array::from_fn(|_| set()))
    }

    /// The set `ix` names.
    pub fn get(&self, ix: super::pool::SetIx) -> &InputSet {
        &self.0[ix.get()]
    }

    /// The set `ix` names, to write.
    pub(super) fn get_mut(&mut self, ix: super::pool::SetIx) -> &mut InputSet {
        &mut self.0[ix.get()]
    }

    /// Every set, in set order.
    pub fn iter(&self) -> impl Iterator<Item = &InputSet> {
        self.0.iter()
    }
}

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
    /// A DFlash2 drafter's cycle inputs — `Some` exactly for a drafter.
    pub draft: Option<DraftInputBuffers>,
}

/// A DFlash2 drafter's per-forward inputs (`crate::dflash2`), sized for its largest bucket's
/// lanes: each lane's ring slot and policy.
pub struct DraftInputBuffers {
    pub ring_slots: Input,
    pub lane_params: Input,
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
            draft,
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
        let draft = (draft.iter()).flat_map(|d| [&d.ring_slots, &d.lane_params]);
        (one.into_iter().chain(draft).map(Input::buffer))
            .chain(slot_mappings.iter().map(Input::buffer))
            .chain(block_tables.iter().map(BlockTable::buffer))
    }

    /// How many writes one forward may make into the set: each input written (or, for a device
    /// head, covered) once, and its stale tail padded once — a block table's, each of its rows.
    pub fn most_writes(&self) -> usize {
        let rows: usize = self.block_tables.iter().map(|t| t.written.len()).sum();
        2 * (self.buffers().count() + rows)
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
    PerSet([&'a Buffer; INPUT_SETS]),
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

    /// The buffer each set holds of a step input, `input` picking it from a set.
    fn per_set(&self, input: impl Fn(&InputSet) -> &Input) -> Bound<'_> {
        Bound::PerSet(std::array::from_fn(|i| input(&self.sets.0[i]).buffer()))
    }

    /// Resolve a [`RuntimeBindingKind`] to what the worker bakes into the dispatch: a buffer
    /// every forward shares, or a step input's buffer in each set. The one place a kind is a step
    /// input or not. Panics if a `KvCache*` layer index exceeds the held `Vec` length — that's a
    /// model-meta bug, not a data-driven failure mode.
    pub fn bound(&self, kind: RuntimeBindingKind) -> Bound<'_> {
        use Bound::Persistent;
        fn draft_inputs(set: &InputSet) -> &DraftInputBuffers {
            (set.draft.as_ref())
                .expect("a drafter's binding in the tape of a model that is no drafter")
        }
        match kind {
            RuntimeBindingKind::InputIds => self.per_set(|s| &s.input_ids),
            RuntimeBindingKind::Positions => self.per_set(|s| &s.positions),
            RuntimeBindingKind::SlotMapping { layer } => {
                let group = self.group_of(layer);
                Bound::PerSet(std::array::from_fn(|i| {
                    self.sets.0[i].slot_mappings[group].buffer()
                }))
            }
            RuntimeBindingKind::CuSeqlensQ => self.per_set(|s| &s.cu_seqlens_q),
            RuntimeBindingKind::SeqUsedK => self.per_set(|s| &s.seq_used_k),
            RuntimeBindingKind::SpanIds => self.per_set(|s| &s.span_ids),
            RuntimeBindingKind::BlockTable { layer } => {
                let group = self.group_of(layer);
                Bound::PerSet(std::array::from_fn(|i| {
                    self.sets.0[i].block_tables[group].buffer()
                }))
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
                Persistent(&self.draft().ring_keys[layer.get() as usize])
            }
            RuntimeBindingKind::DraftRingValues { layer } => {
                Persistent(&self.draft().ring_values[layer.get() as usize])
            }
            RuntimeBindingKind::DraftRingSlots => self.per_set(|s| &draft_inputs(s).ring_slots),
            RuntimeBindingKind::DraftWindow => Persistent(&self.draft().windows),
            RuntimeBindingKind::DraftRetained => Persistent(&self.draft().retained),
            RuntimeBindingKind::DraftLaneParams => self.per_set(|s| &draft_inputs(s).lane_params),
            RuntimeBindingKind::DraftOutputs(region) => Persistent(self.draft().output(region)),
        }
    }
}

#[cfg(test)]
impl RuntimeBindings {
    /// A worker's bindings of `num_layers` placeholder KV layers and no state, each step input
    /// `bytes` long (its counts 4), every buffer made by `alloc`.
    pub(super) fn placeholder(
        mut alloc: impl FnMut(u64) -> Buffer,
        num_layers: usize,
        bytes: u64,
    ) -> Self {
        let sets = InputSets::new(|| {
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
                draft: None,
            }
        });
        Self {
            sets,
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
