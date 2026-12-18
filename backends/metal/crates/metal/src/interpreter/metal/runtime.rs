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
pub struct DraftBindings<K: SetRole> {
    pub persistent: DraftRuntimeBuffers,
    pub inputs: PerSet<K, DraftInputBuffers>,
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

pub struct RuntimeBindings<K: SetRole> {
    /// The buffers each forward's inputs are written into: one set a ring slot of the pool's
    /// commits, or the one its forwards played onto another's command buffer read, as the model's
    /// role `K` is ([`InputSets`]).
    pub sets: InputSets<K>,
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
    pub draft: Option<DraftBindings<K>>,
}

/// How many ring slots a pool commits its command buffers through
/// ([`MetalWorkerPool`](super::MetalWorkerPool)): a forward is encoded while the ones before it
/// run — the one in flight, the one queued, and this one.
pub const RING_SLOTS: usize = 3;

/// How a model's forwards reach the device, a type of the model fixed at expansion
/// ([`super::BakedBuckets::Sets`]): which fixes how many step input sets its pool's workers hold,
/// and which of its pool's entry points exist — a [`RingSets`] pool's commits, an [`OntoSets`]
/// pool's forwards onto another's command buffer — so a forward reading a set its pool holds none
/// of is none a caller can write.
pub trait SetRole: sealed::Sealed + Sized + 'static {
    /// One value a set of a worker of the role, in set order.
    type Each<T>;
    /// How many step input sets a worker of the role holds.
    const COUNT: usize;
    /// What a loaded model of the role is to its worker ([`crate::model::Forwards`]): its entry
    /// points, which only a model of the role has.
    type Forwards: ?Sized + 'static;
    /// Set `i`'s made by `f(i)`, each set's.
    fn each<T>(f: impl FnMut(usize) -> T) -> Self::Each<T>;
    /// Set `i`'s made by `f(i)`, each set's; `None` if one is.
    fn try_each<T>(f: impl FnMut(usize) -> Option<T>) -> Option<Self::Each<T>>;
    /// Every set's, in set order.
    fn slice<T>(each: &Self::Each<T>) -> &[T];
    /// Every set's, in set order, to write.
    fn slice_mut<T>(each: &mut Self::Each<T>) -> &mut [T];
    /// A loaded model of the role, as its worker reaches it.
    fn forwards(forwards: &Self::Forwards) -> crate::model::Forwards<'_>;
}

mod sealed {
    /// Only the two roles a model's forwards reach the device by.
    pub trait Sealed {}
    impl Sealed for super::RingSets {}
    impl Sealed for super::OntoSets {}
}

/// Its forwards commit command buffers of their own, through its pool's ring: a set a ring slot,
/// the host writing each once that slot's last command buffer is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingSets {}

/// Its forwards are only played onto another pool's command buffer (an MTP head's, a block
/// drafter's: [`super::Onto`]): the one set they read, which the device writes at the head of
/// each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OntoSets {}

impl SetRole for RingSets {
    type Each<T> = [T; RING_SLOTS];
    const COUNT: usize = RING_SLOTS;
    type Forwards = dyn crate::model::RingForwards;

    fn each<T>(f: impl FnMut(usize) -> T) -> [T; RING_SLOTS] {
        std::array::from_fn(f)
    }

    fn try_each<T>(f: impl FnMut(usize) -> Option<T>) -> Option<[T; RING_SLOTS]> {
        let each: Vec<T> = (0..RING_SLOTS).map(f).collect::<Option<_>>()?;
        each.try_into().ok()
    }

    fn slice<T>(each: &[T; RING_SLOTS]) -> &[T] {
        each
    }

    fn slice_mut<T>(each: &mut [T; RING_SLOTS]) -> &mut [T] {
        each
    }

    fn forwards(forwards: &Self::Forwards) -> crate::model::Forwards<'_> {
        crate::model::Forwards::Ring(forwards)
    }
}

impl SetRole for OntoSets {
    type Each<T> = [T; 1];
    const COUNT: usize = 1;
    type Forwards = dyn crate::model::OntoForwards;

    fn each<T>(mut f: impl FnMut(usize) -> T) -> [T; 1] {
        [f(0)]
    }

    fn try_each<T>(mut f: impl FnMut(usize) -> Option<T>) -> Option<[T; 1]> {
        Some([f(0)?])
    }

    fn slice<T>(each: &[T; 1]) -> &[T] {
        each
    }

    fn slice_mut<T>(each: &mut [T; 1]) -> &mut [T] {
        each
    }

    fn forwards(forwards: &Self::Forwards) -> crate::model::Forwards<'_> {
        crate::model::Forwards::Onto(forwards)
    }
}

/// One value a step input set of a worker of role `K`, as many as it holds, in set order: its
/// sets, a drafter's cycle inputs in each, a dispatch's binding and argument table in each — and,
/// the ring's own, what each ring slot's command buffer stages through. Only an index its role's
/// pool minted reads one ([`super::pool::SetIx`]).
pub struct PerSet<K: SetRole, T>(K::Each<T>);

impl<K: SetRole, T> PerSet<K, T> {
    /// How many it holds: its role's sets.
    pub const COUNT: usize = K::COUNT;

    /// A value a set, set `i`'s made by `f(i)`.
    pub fn new(f: impl FnMut(usize) -> T) -> Self {
        Self(K::each(f))
    }

    /// A value a set, set `i`'s made by `f(i)`; `None` if one is.
    pub fn try_new(f: impl FnMut(usize) -> Option<T>) -> Option<Self> {
        K::try_each(f).map(Self)
    }

    /// Every set's, in set order.
    pub fn as_slice(&self) -> &[T] {
        K::slice(&self.0)
    }

    /// Set `ix`'s: an index its role's pool minted, of a set it holds.
    pub fn get(&self, ix: super::pool::SetIx<K>) -> &T {
        &self.as_slice()[ix.get()]
    }

    /// Set `ix`'s, to write.
    pub(super) fn get_mut(&mut self, ix: super::pool::SetIx<K>) -> &mut T {
        &mut K::slice_mut(&mut self.0)[ix.get()]
    }

    /// Every set's, in set order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.as_slice().iter()
    }

    /// Each set's `f` of its value.
    pub fn map<'a, U>(&'a self, mut f: impl FnMut(&'a T) -> U) -> PerSet<K, U> {
        let each = self.as_slice();
        PerSet::new(|i| f(&each[i]))
    }
}

/// A worker's step input sets ([`InputSet`]): one a ring slot of its pool's commits, or the one
/// its forwards onto another's command buffer read ([`SetRole`]). A commit's forward reads the set
/// of the ring slot it was committed through, which the host writes once that slot's last command
/// buffer is done; every dispatch binding a step input is baked once a set.
pub type InputSets<K> = PerSet<K, InputSet>;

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

/// How the bytes one command buffer stages for the device to copy at its head lie in their region
/// (the pool's `Region`, written by its `Staged`): each write's whole words, each padding's one
/// word, each selection's table and each flush's ops ([`crate::select_rows::SelectOp`]), every one
/// at 16-aligned room. The one statement of what a staging takes: a region takes its room by it,
/// and [`StagingBound`]'s counts are the most it takes.
#[derive(Debug, Default)]
pub(super) struct Staging {
    /// The bytes taken since the region was last taken.
    used: usize,
}

impl Staging {
    /// Where each staged piece starts: a multiple of it.
    const ALIGN: usize = 16;
    /// What a write is copied in: whole words.
    const WORD: usize = size_of::<u32>();
    /// One op's bytes.
    const OP: usize = size_of::<crate::select_rows::SelectOp>();

    /// Start over: no command buffer reads any of it.
    pub(super) fn take(&mut self) {
        self.used = 0;
    }

    /// The bytes taken since it was last taken.
    #[cfg(test)]
    pub(super) fn used(&self) -> usize {
        self.used
    }

    /// `len` bytes past those taken, 16-aligned: where they start.
    fn room(&mut self, len: usize) -> usize {
        let at = self.used.next_multiple_of(Self::ALIGN);
        self.used = at + len;
        at
    }

    /// A write of `len` bytes: where its whole words start, and how many there are.
    pub(super) fn put(&mut self, len: usize) -> (usize, usize) {
        let words = len.div_ceil(Self::WORD);
        (self.room(Self::WORD * words), words)
    }

    /// A padding: where its one word goes.
    pub(super) fn pad(&mut self) -> usize {
        self.room(Self::WORD)
    }

    /// A selection's table of `len` bytes: where it starts.
    pub(super) fn table(&mut self, len: usize) -> usize {
        self.room(len)
    }

    /// A flush of `count` ops: where they start, and their bytes.
    pub(super) fn ops(&mut self, count: usize) -> (usize, usize) {
        let len = count * Self::OP;
        (self.room(len), len)
    }
}

/// The most bytes one command buffer stages through a region ([`Staging`]): the sum of its pieces'
/// most, each counted at the room [`Staging`] gives it. Minted where the fact that stops a
/// command buffer's writes is known — the onto set's buffers ([`InputSetLayout::onto_staging`]), a
/// pool owner's deferred steps — and the room its region takes once; its bytes leave only through
/// [`Self::bytes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagingBound(usize);

impl StagingBound {
    /// One flush: its ops' room's alignment.
    pub const FLUSH: Self = Self::flushes(1);

    /// `count` writes of `bytes` in all, each its op: each's whole words and its room's alignment.
    pub(crate) const fn writes(count: usize, bytes: usize) -> Self {
        Self(bytes + count * (Staging::WORD - 1 + Staging::ALIGN - 1 + Staging::OP))
    }

    /// `count` paddings, each its word and its op.
    pub(crate) const fn pads(count: usize) -> Self {
        Self(count * (Staging::WORD + Staging::ALIGN - 1 + Staging::OP))
    }

    /// `count` selections' tables of `bytes` in all, each its op.
    pub(crate) const fn tables(count: usize, bytes: usize) -> Self {
        Self(bytes + count * (Staging::ALIGN - 1 + Staging::OP))
    }

    /// `count` selections copying from the device, each its op and no room of its own.
    pub(crate) const fn selections(count: usize) -> Self {
        Self(count * Staging::OP)
    }

    /// `copies` copies of what earlier forwards wrote on the device, of `words` in all: each one's
    /// ops ([`crate::select_rows::CHUNK_WORDS`] words an op, its last a part) and no room of their
    /// own.
    pub(crate) const fn device_counts(copies: usize, words: usize) -> Self {
        Self((copies + words / crate::select_rows::CHUNK_WORDS) * Staging::OP)
    }

    /// Copies of what earlier forwards wrote on the device, `copies` (each one's words), as
    /// [`Self::device_counts`].
    pub fn device(copies: impl IntoIterator<Item = crate::select_rows::Words>) -> Self {
        let (mut count, mut words) = (0, 0);
        for len in copies {
            count += 1;
            words += len.get();
        }
        Self::device_counts(count, words)
    }

    /// One flush's staging of selections: `tables` (each one's words) and `DEVICE` copying from
    /// the device.
    pub fn select<const DEVICE: usize>(
        tables: impl IntoIterator<Item = crate::select_rows::Words>,
    ) -> Self {
        let (mut count, mut bytes) = (0, 0);
        for len in tables {
            count += 1;
            bytes += len.bytes();
        }
        Self::tables(count, bytes)
            .then(Self::selections(DEVICE))
            .then(Self::FLUSH)
    }

    /// `count` flushes: each its ops' room's alignment (their bytes are their writes', pads' and
    /// tables').
    pub(crate) const fn flushes(count: usize) -> Self {
        Self(count * (Staging::ALIGN - 1))
    }

    /// One flush's staging of `writes` (each one's bytes), each its op, and `pads` paddings.
    pub(crate) fn of(writes: impl IntoIterator<Item = usize>, pads: usize) -> Self {
        let (mut count, mut bytes) = (0, 0);
        for len in writes {
            count += 1;
            bytes += len;
        }
        Self::writes(count, bytes)
            .then(Self::pads(pads))
            .then(Self::flushes(1))
    }

    /// The staging of one after another's, on one command buffer.
    pub const fn then(self, next: Self) -> Self {
        Self(self.0 + next.0)
    }

    /// `n` of its stagings, on one command buffer.
    pub(crate) const fn times(self, n: usize) -> Self {
        Self(self.0 * n)
    }

    /// Its bytes: the room its region takes.
    pub(crate) const fn bytes(self) -> usize {
        self.0
    }

    /// The most ops it stages: each takes room of the bound.
    pub(crate) const fn ops(self) -> usize {
        self.0 / Staging::OP
    }
}

/// The bytes of a model's step inputs that follow from the model alone, fixed at expansion
/// (`METAL_INPUT_SET`): each row input's bytes a row, zero for an input the model reads none of.
/// With the pool's rows and block tables ([`InputTables`]), the one statement of what each step
/// input set allocates ([`Self::set`]) and what the memory budget prices ([`Self::sets_bytes`]).
#[derive(Clone, Copy, Debug)]
pub struct InputSetLayout {
    /// How many step input sets its workers hold: its role's ([`SetRole::COUNT`] of
    /// [`super::BakedBuckets::Sets`]).
    pub(crate) sets: usize,
    /// The compiled ladder's largest bucket's rows, which a DFlash2 drafter's lanes follow.
    pub(crate) max_m: u64,
    /// `[vision_head_dim/2]` f32 a row — a vision tower's 2D-RoPE angles.
    pub(crate) vision_rope_freqs: u64,
    /// `[vision_in_features]` model-dtype a row — a vision tower's patch rows.
    pub(crate) pixels: u64,
    /// `[vision_embed_dim]` model-dtype a row — a vision tower's learned positional embedding.
    pub(crate) vision_pos_embeds: u64,
    /// `[target hidden]` model-dtype a row — an MTP head's target hidden rows.
    pub(crate) target_hidden: u64,
    /// `[hidden]` model-dtype a row — the multimodal splice's embeddings.
    pub(crate) mm_embeds: u64,
    /// One u32 a row — the multimodal splice's destination rows.
    pub(crate) mm_dst_rows: u64,
    /// `[ROT_DIM]` model-dtype a row — an MRoPE decoder's cos/sin rows.
    pub(crate) mrope_cos_sin: u64,
    /// A DFlash2 drafter's block: its drafts and their anchor (1 on any other model).
    pub(crate) draft_rows: u64,
}

/// The KV-cache groups of a KV pool: a slot mapping and a block table a step input set holds each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGroups(usize);

impl From<usize> for KvGroups {
    fn from(groups: usize) -> Self {
        Self(groups)
    }
}

/// Whether a step input set holds a DFlash2 drafter's cycle inputs
/// ([`InputSetLayout::draft_inputs`]): a drafter's pool's sets do, every other pool's none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterInputs {
    /// A drafter's: each set holds its lanes' ring slots and policies.
    Held,
    /// Any other model's.
    None,
}

/// What a step input set's row and KV inputs follow: the rows of its pool's largest bucket, the KV
/// pool its pool binds, and the serving batch.
#[derive(Clone, Copy, Debug)]
pub struct InputTables {
    /// The pool's largest bucket's rows: no forward brings more. The budget's cap (the pool keeps
    /// the buckets up to it), else the compiled ladder's largest.
    pub(crate) max_m: u64,
    /// KV-cache groups: a slot mapping and a block table each.
    pub(crate) groups: usize,
    /// Each block table's rows: the most sequences a step brings.
    pub(crate) rows: u64,
    /// Each row's blocks: the KV pool's row stride.
    pub(crate) stride: u64,
    /// The tokens a full-attention block holds, which a span label covers; 0 for a model without
    /// attention, which reads none.
    pub(crate) span_page: u64,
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

/// The bytes a worker's step inputs and staging regions hold beside the KV cache, which the memory
/// budget prices ([`InputSetLayout::sets_bytes`], [`super::ring_staging_bytes`],
/// [`super::onto_staging_bytes`]): summed, they leave only as the budget's `u64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldBytes(u64);

impl HeldBytes {
    pub(crate) const fn of(bytes: u64) -> Self {
        Self(bytes)
    }
}

impl std::ops::Add for HeldBytes {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl From<HeldBytes> for u64 {
    fn from(bytes: HeldBytes) -> Self {
        bytes.0
    }
}

impl InputSetLayout {
    /// The layout of a model whose workers are of role `R` ([`SetRole::COUNT`] sets each), whose
    /// compiled ladder's largest bucket is `MAX_M` rows, whose row inputs take the bytes a row
    /// each const names (zero for an input it reads none of) and whose DFlash2 block is
    /// `DRAFT_ROWS` rows (1 on any other model): each a fact of the model, fixed at expansion.
    pub const fn of<
        R: SetRole,
        const MAX_M: u32,
        const VISION_ROPE_FREQS: u64,
        const PIXELS: u64,
        const VISION_POS_EMBEDS: u64,
        const TARGET_HIDDEN: u64,
        const MM_EMBEDS: u64,
        const MM_DST_ROWS: u64,
        const MROPE_COS_SIN: u64,
        const DRAFT_ROWS: u64,
    >() -> Self {
        Self {
            sets: R::COUNT,
            max_m: MAX_M as u64,
            vision_rope_freqs: VISION_ROPE_FREQS,
            pixels: PIXELS,
            vision_pos_embeds: VISION_POS_EMBEDS,
            target_hidden: TARGET_HIDDEN,
            mm_embeds: MM_EMBEDS,
            mm_dst_rows: MM_DST_ROWS,
            mrope_cos_sin: MROPE_COS_SIN,
            draft_rows: DRAFT_ROWS,
        }
    }

    /// A step input set's row and KV inputs for a pool whose buckets the budget caps at
    /// `bucket_cap` rows (`None`: the compiled ladder's every bucket), over a KV pool of `groups`
    /// and `stride` blocks a row, for a batch of at most `decode_rows` sequences (`None`: a
    /// bucket's every row), whose full-attention blocks hold `span_page` tokens (`None`: a model
    /// without attention, which reads no span labels).
    pub fn tables(
        &self,
        bucket_cap: Option<u32>,
        groups: KvGroups,
        stride: crate::tape::ids::MaxBlocksPerSeq,
        decode_rows: Option<crate::tape::ids::DecodeRows>,
        span_page: Option<scratchy_ir::model_facts::BlockSize>,
    ) -> InputTables {
        let max_m = self.max_m as u32;
        InputTables {
            // The pool keeps the buckets up to the cap.
            max_m: u64::from(bucket_cap.map_or(max_m, |cap| cap.min(max_m))),
            groups: groups.0,
            rows: u64::from(decode_rows.map_or(max_m, |r| r.get().min(max_m))),
            stride: u64::from(stride.get()),
            span_page: span_page.map_or(0, |page| u64::from(page.get())),
        }
    }

    /// A DFlash2 drafter's lanes: the largest bucket's rows, a block each.
    const fn lanes(&self) -> u64 {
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

    /// A drafter's buffers every forward shares, sized for the largest bucket's lanes, each made
    /// by `alloc`: the retained counts its device writes, then a cycle's outputs, a buffer each
    /// [`crate::dflash2::DraftOutput`] region in [`crate::dflash2::DraftOutput::ALL`]'s order.
    pub fn draft_outputs(&self, alloc: &mut impl FnMut(u64) -> Buffer) -> (Buffer, [Buffer; 6]) {
        let lanes = self.lanes();
        let retained = alloc(lanes * 4);
        let outputs = crate::dflash2::DraftOutput::ALL.map(|r| alloc(r.bytes(lanes)));
        (retained, outputs)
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
    pub fn sets_bytes(&self, tables: InputTables, drafter: DrafterInputs) -> HeldBytes {
        let bytes = self.bytes_of(tables);
        let groups = tables.groups as u64 * (bytes.slot_mapping + bytes.block_table);
        let draft = match drafter {
            DrafterInputs::Held => {
                let (ring_slots, lane_params) = self.draft_bytes();
                ring_slots + lane_params
            }
            DrafterInputs::None => 0,
        };
        HeldBytes(self.sets as u64 * (bytes.singles().iter().sum::<u64>() + groups + draft))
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
        drafter: DrafterInputs,
        plays: OntoPlays,
    ) -> StagingBound {
        let PlayTotals {
            plays,
            rows,
            seqs,
            whole,
        } = plays.totals(tables);
        if plays == 0 {
            return StagingBound::default();
        }
        let groups = tables.groups as u64;
        let draft = u64::from(drafter == DrafterInputs::Held);
        let n = |n: u64| usize::try_from(n).expect("an onto region's bytes fit usize");
        // Each play writes and pads each input of the set once — its slot mappings and its block
        // tables' rows each theirs, a drafter's two — its counts' words and `cu_seqlens_q`'s
        // leading zero among the writes, and flushes once.
        let singles = self.bytes_of(tables).singles().len() as u64;
        let inputs = n(singles + groups + groups * tables.rows + 2 * draft);
        let play = (StagingBound::writes(inputs, 3 * 4))
            .then(StagingBound::pads(inputs))
            .then(StagingBound::flushes(1));
        // The bytes the plays' writes hold in all, a row's and a sequence's: their room and ops are
        // the plays'.
        let row = 4 * (3 + groups) + self.mrope_cos_sin + 4.max(self.mm_dst_rows);
        let lane = crate::dflash2::LANE_PARAM_WORDS as u64 * 4;
        let seq = 4 * 2 + groups * tables.stride * 4 + draft * (4 + lane);
        // Then each play's device inputs, in a dispatch of their own ([`DeviceWrites`]): a token a
        // row, a run of hidden rows a sequence, and at most its drafter's whole inputs;
        // the words they copy, at most what the inputs they land in hold of the plays' rows and
        // sequences — a row's id, position, slots, hidden row and rope row, a sequence's used
        // length, Gated-DeltaNet step and retained count — each landing once a play.
        let copies = rows + seqs + plays * whole;
        let row_words = 2 + groups + (self.target_hidden + self.mrope_cos_sin) / 4;
        let device = StagingBound::device_counts(n(copies), n(rows * row_words + 3 * seqs))
            .then(StagingBound::flushes(n(plays)));
        play.times(n(plays))
            .then(StagingBound::writes(0, n(rows * row + seqs * seq)))
            .then(device)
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
    /// further draft, a row a drafting sequence; `drafts` its most. `whole_inputs`: the whole
    /// inputs a pass copies from the device besides its tokens and hidden row runs — the length
    /// of the array its drafter builds them in.
    Chained { drafts: usize, whole_inputs: usize },
    /// A block drafter's passes over a step: the rebuild of each restored sequence's rings from
    /// its last `window` positions, cut into forwards of the widest bucket's rows; a commit of the
    /// step's rows a snapshot the step saves of a sequence cuts them at — at most
    /// [`GDN_SAVES`](scratchy_state_decoder_gdn::pool::GDN_SAVES) a sequence, as the GDN step
    /// that saves them holds — and the cycle's; and its block draft, `drafts + 1` rows a lane.
    /// `whole_inputs`: the most whole inputs one of them copies from the device besides its
    /// hidden row runs — the longest array its drafter builds them in.
    Block {
        drafts: usize,
        window: usize,
        whole_inputs: usize,
    },
}

/// What the forwards of one [`super::Onto`] bring in all, at most ([`OntoPlays::totals`]).
struct PlayTotals {
    plays: u64,
    rows: u64,
    seqs: u64,
    /// The whole inputs one of them copies from the device, at most.
    whole: u64,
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
                whole: 0,
            },
            Self::Chained {
                drafts,
                whole_inputs,
            } => {
                let (passes, chained) = (drafts as u64 + 1, (drafts as u64).saturating_sub(1));
                PlayTotals {
                    plays: passes,
                    rows: 2 * widest + chained * seqs,
                    seqs: passes * seqs,
                    whole: whole_inputs as u64,
                }
            }
            Self::Block {
                drafts,
                window,
                whole_inputs,
            } => {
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
                    whole: whole_inputs as u64,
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
            // Inside the buffer: `cover` took no more than it holds.
            let head = StepCover {
                buffer: &self.buffer,
                bytes: 0..len,
            };
            sink.put(Covered::Step(head), P::BYTE, fill);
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
            // Inside the buffer: what the last forward wrote, at most its bytes.
            let past = StepCover {
                buffer: &self.buffer,
                bytes: len..stale,
            };
            sink.pad(past, P::BYTE);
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
    pub(crate) fn new(buffer: Buffer, rows: usize) -> Self {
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
            // Each inside the buffer: row `i` of the rows it holds at this stride (`fits`).
            if stale > len {
                let past = StepCover {
                    buffer: &self.buffer,
                    bytes: at + len * word..at + stale * word,
                };
                sink.pad(past, 0);
            }
            if len > 0 {
                let live = &row[..len];
                // SAFETY: `u32` has no padding and every byte of it is initialized.
                let src = unsafe {
                    std::slice::from_raw_parts(live.as_ptr().cast::<u8>(), size_of_val(live))
                };
                let row = StepCover {
                    buffer: &self.buffer,
                    bytes: at..at + src.len(),
                };
                sink.put(Covered::Step(row), 0, |out| out.copy_from_slice(src));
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
    pub(crate) fn new(seq_used_k: &'a [u32], page: u32) -> Self {
        Self { seq_used_k, page }
    }

    /// The blocks sequence `i`'s used KV spans, at the smallest page: what every reader that
    /// exits past `seq_used_k` walks of its row, at most.
    pub(crate) fn used(&self, i: usize) -> usize {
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
pub(crate) trait Put {
    /// The bytes `to` covers, which `fill` writes, from a whole word; a writer of whole words pads
    /// the last with `byte`.
    fn put(&mut self, to: Covered<'_>, byte: u8, fill: impl FnOnce(&mut [u8]));
}

/// A [`Put`] of step inputs, which also re-pads what an earlier forward wrote past this one's
/// ([`Input`]).
pub(crate) trait Sink: Put {
    /// The bytes `to` covers, every one `byte`.
    fn pad(&mut self, to: StepCover<'_>, byte: u8);
}

/// Bytes of a step input's buffer a write covers: minted only where the write is laid out inside
/// the buffer — [`Input::cover`]'s head and the bytes past it the last forward wrote, a
/// [`BlockTable::write`]'s rows — so each lies inside its buffer, never checked again.
pub(crate) struct StepCover<'a> {
    buffer: &'a Buffer,
    bytes: std::ops::Range<usize>,
}

impl<'a> StepCover<'a> {
    /// Its whole words: from its first whole word through its last, to the buffer's end at most.
    /// `None` for none.
    pub(crate) fn whole_words(&self) -> Option<Self> {
        let word = size_of::<u32>();
        let start = self.bytes.start.next_multiple_of(word);
        let end = self
            .bytes
            .end
            .next_multiple_of(word)
            .min(self.buffer.length());
        (end > start).then(|| Self {
            buffer: self.buffer,
            bytes: start..start + (end - start) / word * word,
        })
    }

    /// Its buffer, and the bytes it covers there.
    pub(crate) fn parts(&self) -> (&'a Buffer, std::ops::Range<usize>) {
        (self.buffer, self.bytes.clone())
    }
}

/// What a host write covers: a step input's bytes ([`StepCover`]), or the head of a sampler
/// arena's buffer ([`crate::sampling::ArenaHead`]), each bounded inside its buffer where it is
/// minted.
pub(crate) enum Covered<'a> {
    Step(StepCover<'a>),
    Arena(crate::sampling::ArenaHead<'a>),
}

impl<'a> Covered<'a> {
    /// Its buffer, its first byte there, and its length in bytes.
    pub(crate) fn parts(&self) -> (&'a Buffer, usize, usize) {
        match self {
            Self::Step(step) => (step.buffer, step.bytes.start, step.bytes.len()),
            Self::Arena(head) => {
                let (buffer, len) = head.parts();
                (buffer, 0, len)
            }
        }
    }
}

/// A forward's writes the device makes at the head of its command buffer, after the host's: at
/// most three `select_rows` dispatches ([`crate::select_rows`]), each behind the one before — the
/// bytes the host staged for it (a played forward's inputs, a deferred step's sampler inputs),
/// then what earlier forwards wrote on the device, then what a deferred forward picks there; each
/// may land over an earlier one's, never over its own dispatch's (each kind's writes land on rows
/// of their own: a token a row, a hidden run a sequence, a whole input once, a selection an input
/// or chain section). A worker keeps one, refilled for each forward it runs.
#[derive(Debug, Default)]
pub struct DeviceWrites {
    pub(super) staged: Option<Flushed>,
    pub(super) device: Option<Flushed>,
    pub(super) selected: Option<Flushed>,
}

impl DeviceWrites {
    /// None yet.
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Its dispatches, in order.
    pub(super) fn dispatches(&self) -> impl Iterator<Item = &Flushed> {
        (self.staged.iter())
            .chain(&self.device)
            .chain(&self.selected)
    }
}

/// One `select_rows` dispatch of a forward's [`DeviceWrites`]: `count`
/// [`SelectOp`](crate::select_rows::SelectOp)s at `ops` (a GPU address), in the region at
/// `region` whose staged bytes they copy.
#[derive(Clone, Copy, Debug)]
pub(super) struct Flushed {
    pub(super) region: u64,
    pub(super) ops: u64,
    pub(super) count: usize,
}

/// What a dispatch binding a runtime buffer binds: one buffer, or one a step input set
/// ([`RuntimeBindings::bound`]).
pub enum Bound<'a, K: SetRole> {
    /// A buffer every forward shares: a cache, a state pool, a drafter's rings.
    Persistent(&'a Buffer),
    /// A step input: the buffer of each set, in set order.
    PerSet(PerSet<K, &'a Buffer>),
}

impl<K: SetRole> RuntimeBindings<K> {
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
    pub(super) fn drafter(&self) -> &DraftBindings<K> {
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
    fn per_set(&self, input: impl Fn(&InputSet) -> &Input) -> Bound<'_, K> {
        Bound::PerSet(self.sets.map(|set| input(set).buffer()))
    }

    /// Resolve a [`RuntimeBindingKind`] to what the worker bakes into the dispatch: a buffer
    /// every forward shares, or a step input's buffer in each set. The one place a kind is a step
    /// input or not. Panics if a `KvCache*` layer index exceeds the held `Vec` length — that's a
    /// model-meta bug, not a data-driven failure mode.
    pub fn bound(&self, kind: RuntimeBindingKind) -> Bound<'_, K> {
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
impl<K: SetRole> RuntimeBindings<K> {
    /// A worker's bindings of `num_layers` placeholder KV layers and no state, each step input
    /// `bytes` long (its counts 4), every buffer made by `alloc`; its forwards played onto
    /// another's command buffer stage at most `onto`.
    pub(super) fn placeholder(
        mut alloc: impl FnMut(u64) -> Buffer,
        num_layers: usize,
        bytes: u64,
        onto: StagingBound,
    ) -> Self {
        let sets = InputSets::new(|_| {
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
            onto_staging: onto,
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

#[cfg(test)]
mod tests {
    use super::{Staging, StagingBound};

    /// Whatever order a command buffer stages its pieces in, the room its region takes
    /// ([`Staging`]) is no more than its bound counts them at ([`StagingBound`]).
    #[test]
    fn a_staging_takes_no_more_than_its_bound() {
        // A small deterministic generator: every piece kind, every length residue.
        let mut seed = 0x9e37_79b9_u32;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % n) as usize
        };
        for _ in 0..2000 {
            let mut staging = Staging::default();
            let mut bound = StagingBound::default();
            let mut ops = 0;
            for _ in 0..next(24) {
                match next(5) {
                    0 => {
                        let len = next(200);
                        staging.put(len);
                        (ops, bound) = (ops + 1, bound.then(StagingBound::writes(1, len)));
                    }
                    1 => {
                        staging.pad();
                        (ops, bound) = (ops + 1, bound.then(StagingBound::pads(1)));
                    }
                    2 => {
                        let len = 4 * next(50);
                        staging.table(len);
                        (ops, bound) = (ops + 1, bound.then(StagingBound::tables(1, len)));
                    }
                    // A selection copying from the device: its op alone.
                    3 => (ops, bound) = (ops + 1, bound.then(StagingBound::selections(1))),
                    _ => {
                        staging.ops(std::mem::take(&mut ops));
                        bound = bound.then(StagingBound::flushes(1));
                    }
                }
            }
            staging.ops(ops);
            bound = bound.then(StagingBound::flushes(1));
            assert!(
                staging.used() <= bound.bytes(),
                "staged {} bytes past a bound of {}",
                staging.used(),
                bound.bytes()
            );
        }
    }
}
