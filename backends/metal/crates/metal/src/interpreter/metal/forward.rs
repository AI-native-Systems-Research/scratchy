// SPDX-License-Identifier: Apache-2.0
//! `MetalWorkerPool::forward()` types — Phase 5.E.
//!
//! `forward()` itself lives on `MetalWorkerPool` (see [`super::pool`])
//! because it owns checkout/checkin around the encoder lifecycle. The
//! types in this module — [`ForwardInputs`] and [`ForwardError`] — are
//! the user-facing surface of that method, kept separate so `pool.rs`
//! stays focused on the growable/capped checkout machinery.
//!
//! The per-forward path on the
//! Metal side is the hot path: bucket pick → checkout → bind inputs →
//! the MTL4 compute encoder → checkin. Bindings hit the GPU via the
//! buffer pointers baked into the dispatch at recording time (Option B);
//! the engine refills the runtime buffers' `contents()` each call.
//! [`ForwardInputs`] is the "data the engine wants written into those
//! buffers" — the forward path validates each present slice against
//! the worker's per-buffer capacity and copies the bytes through.

use crate::interpreter::metal::__re::MTLCommandBufferStatus;
use crate::select_rows::{DeviceSpan, Words};

use super::worker::WorkerError;
use crate::tape::ids::{MaxBlocksPerSeq, NumTokens, QTokenIdx, RotDim};

/// A forward's token positions, cut to its tokens by [`TokenInputs::new`].
#[derive(Clone, Copy, Debug)]
pub enum Positions<'a> {
    /// One position per token, `[num_tokens]`: every rotary band at the token's one position.
    Flat(&'a [u32]),
    /// MRoPE's (T, H, W) coordinates, `[3, num_tokens]` row-major: an image-bearing step of an
    /// MRoPE arch (Qwen3.5-VL), whose rotary bands each read their own row.
    Mrope(&'a [u32]),
}

impl<'a> Positions<'a> {
    /// The positions a step's request holds for `num_tokens` tokens: MRoPE's `[3, num_tokens]`
    /// rows when it holds three a token (the worker builds those for an image-bearing step of an
    /// MRoPE arch), else one a token.
    pub fn of_step(all: &'a [u32], num_tokens: NumTokens) -> Self {
        let num_tokens = num_tokens.get() as usize;
        if num_tokens > 0 && all.len() == 3 * num_tokens {
            Self::Mrope(all)
        } else {
            Self::Flat(all)
        }
    }

    /// The same positions over the first `num_tokens` tokens.
    fn cut(self, num_tokens: usize) -> Self {
        match self {
            Self::Flat(p) => Self::Flat(&p[..num_tokens]),
            Self::Mrope(p) => Self::Mrope(&p[..3 * num_tokens]),
        }
    }

    /// The tokens they position.
    pub fn num_tokens(self) -> NumTokens {
        NumTokens(self.len() as u32)
    }

    /// How many tokens they position.
    fn len(self) -> usize {
        match self {
            Self::Flat(p) => p.len(),
            Self::Mrope(p) => p.len() / 3,
        }
    }

    /// One position a token — MRoPE's temporal row — what a 1-D rope reads.
    pub fn one_per_token(self) -> &'a [u32] {
        match self {
            Self::Flat(p) => p,
            Self::Mrope(p) => &p[..p.len() / 3],
        }
    }

    /// Token `t`'s (T, H, W) coordinates: its one position in every band when flat.
    pub fn coordinates(self, t: QTokenIdx) -> (u32, u32, u32) {
        let t = t.0 as usize;
        match self {
            Self::Flat(p) => (p[t], p[t], p[t]),
            Self::Mrope(p) => {
                let n = p.len() / 3;
                (p[t], p[n + t], p[2 * n + t])
            }
        }
    }
}

/// A paged step's KV addressing, whole as its request holds it: what [`TokenInputs::new`] cuts
/// to the step's tokens and `[num_seqs, stride]` tables, at the stride of the pool that runs it.
#[derive(Clone, Copy)]
pub struct KvSlots<'a> {
    /// Group 0's KV slot per token, at least the step's tokens.
    pub slot_mapping: &'a [u32],
    /// Each sequence's used KV length, at least the step's sequences.
    pub seqused_k: &'a [u32],
    /// Group 0's block table, at least `[num_seqs, stride]` at the pool's stride; empty for a
    /// step that addresses no paged block (a drafter's, whose rings are its KV).
    pub block_table: &'a [u32],
    /// Sliding KV-cache groups (gemma4 SWA): group `s + 1`'s slot mapping at `s`, as
    /// [`Self::slot_mapping`]. Empty on a model of one group.
    pub sliding_slot_mappings: &'a [&'a [u32]],
    /// Group `s + 1`'s block table at `s`, as [`Self::block_table`].
    pub sliding_block_tables: &'a [&'a [u32]],
}

/// A paged decoder step's inputs, whole as its request holds them: what the pool that runs it
/// cuts to the step's shape ([`TokenStride::tokens`]).
#[derive(Clone, Copy)]
pub struct StepTokens<'a> {
    /// The step's tokens.
    pub num_tokens: NumTokens,
    /// The tokens' ids, at least `num_tokens`.
    pub input_ids: &'a [u32],
    /// The tokens' positions, at least `num_tokens` of them.
    pub positions: Positions<'a>,
    /// `[num_seqs + 1]` cumulative row bounds: they name the step's sequences.
    pub cu_seqlens_q: &'a [u32],
    /// The KV slots and tables the tokens address.
    pub kv: KvSlots<'a>,
}

/// A paged decoder forward's step inputs: its tokens' ids, positions and KV slots, its sequences'
/// row bounds, KV lengths and `[num_seqs, stride]` block tables, every one a borrowed host slice
/// the forward writes into its runtime input buffers (no device buffer carries one). [`Self::new`]
/// is the one place they are cut to the step's shape — its tokens from the step's count, its
/// sequences from `cu_seqlens_q`, its table rows at the stride of the pool that runs it, which
/// alone mints one ([`TokenStride`]) — so every reader reads exactly the step's tokens and rows.
#[derive(Clone, Copy)]
pub struct TokenInputs<'a> {
    input_ids: &'a [u32],
    positions: Positions<'a>,
    cu_seqlens_q: &'a [u32],
    kv: KvSlots<'a>,
    stride: MaxBlocksPerSeq,
}

/// The KV cap rung a pool's tapes read its steps' block tables at: the row stride a step's tables
/// are cut to. Only a pool mints one ([`super::MetalWorkerPool::stride`]), so a step's token inputs
/// are cut at the stride of the pool whose forward reads them.
#[derive(Clone, Copy)]
pub struct TokenStride(MaxBlocksPerSeq);

impl TokenStride {
    /// The stride of a pool whose tapes read its steps' block tables at `stride`.
    pub(super) fn of_pool(stride: MaxBlocksPerSeq) -> Self {
        Self(stride)
    }

    /// `step` cut to its shape at this stride ([`TokenInputs::new`]): the one way a forward's
    /// token inputs are made.
    pub fn tokens(self, step: StepTokens<'_>) -> TokenInputs<'_> {
        TokenInputs::new(step, self.0)
    }
}

impl<'a> TokenInputs<'a> {
    /// `step`, cut to its shape: each per-token input to its tokens, its KV lengths to the
    /// sequences `cu_seqlens_q` bounds, each block table to `[num_seqs, stride]`, `stride` the KV
    /// cap rung the pool's tapes read the tables at.
    fn new(step: StepTokens<'a>, stride: MaxBlocksPerSeq) -> Self {
        let (n, kv) = (step.num_tokens.get() as usize, step.kv);
        let num_seqs = step.cu_seqlens_q.len().saturating_sub(1);
        // A step addressing no paged block names no table, at any stride.
        let rows = if kv.block_table.is_empty() {
            0
        } else {
            num_seqs
        };
        let table = rows * stride.get() as usize;
        Self {
            input_ids: &step.input_ids[..n],
            positions: step.positions.cut(n),
            cu_seqlens_q: step.cu_seqlens_q,
            kv: KvSlots {
                slot_mapping: &kv.slot_mapping[..n],
                seqused_k: &kv.seqused_k[..num_seqs],
                block_table: &kv.block_table[..table],
                ..kv
            },
            stride,
        }
    }

    /// The same step read at `positions` instead: an MRoPE forward's, whose rope reads each
    /// token's own rotary row, at its index.
    pub fn at_positions<'b>(self, positions: Positions<'b>) -> TokenInputs<'b>
    where
        'a: 'b,
    {
        TokenInputs { positions, ..self }
    }

    /// The step's tokens.
    pub fn num_tokens(&self) -> NumTokens {
        NumTokens(self.input_ids.len() as u32)
    }

    /// `[num_tokens]` token ids.
    pub fn input_ids(&self) -> &'a [u32] {
        self.input_ids
    }

    /// The tokens' positions.
    pub fn positions(&self) -> Positions<'a> {
        self.positions
    }

    /// `[num_seqs + 1]` cumulative row bounds of the step's sequences.
    pub fn cu_seqlens_q(&self) -> &'a [u32] {
        self.cu_seqlens_q
    }

    /// `[num_seqs]` used KV length per sequence.
    pub fn seqused_k(&self) -> &'a [u32] {
        self.kv.seqused_k
    }

    /// Every group's block-table row width: the pool's KV cap rung.
    pub fn stride(&self) -> MaxBlocksPerSeq {
        self.stride
    }

    /// Each KV-cache group's `[num_tokens]` slot mapping, in group order (group 0, then the
    /// sliding groups).
    pub fn slot_mappings(&self) -> impl Iterator<Item = &'a [u32]> + use<'a> {
        let n = self.input_ids.len();
        let sliding = self.kv.sliding_slot_mappings.iter().map(move |s| &s[..n]);
        std::iter::once(self.kv.slot_mapping).chain(sliding)
    }

    /// Each KV-cache group's `[num_seqs, stride]` block table, in group order.
    pub fn block_tables(&self) -> impl Iterator<Item = &'a [u32]> + use<'a> {
        let len = self.kv.block_table.len();
        let sliding = self.kv.sliding_block_tables.iter().map(move |t| &t[..len]);
        std::iter::once(self.kv.block_table).chain(sliding)
    }

    /// Group 0's (full attention's) `[num_seqs, stride]` block table.
    pub fn block_table(&self) -> &'a [u32] {
        self.kv.block_table
    }
}

/// A forward's rows as its caller holds them ([`crate::ForwardCtx::step`]): a paged decoder's
/// step, whole, or a vision tower's patch rows.
#[derive(Clone, Copy)]
pub enum StepInputs<'a> {
    /// A paged decoder's step, which the pool that runs it cuts to its shape.
    Tokens(StepTokens<'a>),
    /// A vision tower's patch rows, `cu_seqlens` (`[num_images + 1]`) bounding each image's.
    Patches { cu_seqlens: &'a [u32] },
}

/// A forward's rows: what picks its bucket and segments its attention.
#[derive(Clone, Copy)]
pub enum ForwardRows<'a> {
    /// A paged decoder's step, cut to its shape: its tokens are its rows.
    Tokens(TokenInputs<'a>),
    /// A vision tower's `rows` patch rows, `cu_seqlens` (`[num_images + 1]`) bounding each image's.
    Patches { rows: u32, cu_seqlens: &'a [u32] },
}

impl<'a> ForwardRows<'a> {
    /// The forward's rows: a decoder's tokens, a tower's patches.
    pub fn num_tokens(&self) -> NumTokens {
        match self {
            Self::Tokens(t) => t.num_tokens(),
            Self::Patches { rows, .. } => NumTokens(*rows),
        }
    }

    /// `[num_seqs + 1]` cumulative bounds of the rows' sequences: a decoder's, a tower's images.
    pub fn cu_seqlens_q(&self) -> &'a [u32] {
        match self {
            Self::Tokens(t) => t.cu_seqlens_q(),
            Self::Patches { cu_seqlens, .. } => cu_seqlens,
        }
    }

    /// A decoder's step inputs; `None` on a vision tower.
    pub fn tokens(&self) -> Option<TokenInputs<'a>> {
        match self {
            Self::Tokens(t) => Some(*t),
            Self::Patches { .. } => None,
        }
    }
}

/// One forward step's runtime inputs.
///
/// The bucket chosen at the door ([`super::bucket::bucket`])
/// determines which slices the active tape's commands consume. Buckets
/// that don't reference a particular runtime buffer accept `None` for that field — the
/// forward path only copies fields the caller provides. Validation
/// against the worker's runtime buffer sizes happens before any GPU
/// work is submitted, so a malformed input never partially executes.
///
/// The rows' count ([`Self::num_tokens`]) is the *real* row count for this step. It selects
/// the bucket (smallest `bucket_m >= num_tokens`). The shader still processes
/// `bucket_m` work units — anything past `num_tokens` is padding the
/// worker fills with whatever was last in the runtime buffer; the
/// model owns interpreting the result for `[0, num_tokens)` only.
pub struct ForwardInputs<'a> {
    /// The forward's rows: a paged decoder's step inputs and KV tables, all at once, cut to its
    /// shape — the pool writes each KV-cache group's slot mapping and block table into
    /// `InputSet::slot_mappings[g]` / `block_tables[g]` — or a vision tower's patch rows,
    /// which read pixels / freqs instead. Either names its count and its sequences' bounds.
    pub rows: ForwardRows<'a>,
    /// `[num_logical_blocks]` u32 — per-block SPAN LABEL for block-diagonal
    /// span attention (`0` = shared/query, `k+1` = k-th Relocatable span).
    /// `None` ⇒ no spans ⇒ the kernel's span buffer stays zeroed (mask inert).
    pub span_ids: Option<&'a [u32]>,
    /// `[num_sample_rows]` u32 — the rows the forward samples, ascending: each sequence's last,
    /// every row of a sequence verifying drafts. Python vLLM's `logits_indices`. The forward
    /// leaves their logits at the front of its logits buffer, row `i` sampled row `i`'s. Every
    /// caller names them ([`scratchy_core_common::sampled_rows::SampledRows`]).
    pub sampled_rows: &'a [u32],
    /// `[num_seqs * 6]` i32 — a [`GdnSeqSlots`](scratchy_state_decoder_gdn::pool::GdnSeqSlots)
    /// record per batched sequence (cu_seqlens order), flattened as `GdnSeqSlots::words`. `None`
    /// for non-hybrid arches; required for any bucket that runs `Instruction::GatedDeltaNet`.
    pub gdn_state_indices: Option<&'a [i32]>,
    /// `[num_seqs]` u32 — 1 when the sequence is on its first (fresh)
    /// forward (GDN kernels treat its state as zero). `None` for
    /// non-hybrid arches.
    pub gdn_is_fresh: Option<&'a [u32]>,
    /// Vision 2D-RoPE angle table (`freqs`, f32) as raw bytes. `None`
    /// for non-vision arches; required for any bucket that runs
    /// `Instruction::VisionRope`. Carried as bytes so the worker copies
    /// it verbatim into `InputSet::vision_rope_freqs` regardless
    /// of element dtype.
    pub vision_rope_freqs: Option<&'a [u8]>,
    /// Qwen2.5-VL windowed attention: per-image cu_seqlens for the
    /// FULL-attention layers (`cu_seqlens_kind = 1`): the forward's [`Self::cu_seqlens_q`].
    /// `None` for non-windowed towers.
    pub vision_cu_seqlens_full: Option<&'a [u32]>,
    /// Qwen2.5-VL windowed attention: per-window cu_seqlens for the
    /// window-attention layers (i32 bytes, `cu_seqlens_kind = 2`).
    pub vision_cu_seqlens_window: Option<&'a [u8]>,
    /// Qwen2.5-VL: merged-row window permutation (u32 bytes) read by
    /// `Instruction::EmbeddingGather(kind = 0)`.
    pub vision_window_index: Option<&'a [u8]>,
    /// Qwen2.5-VL: inverse permutation (u32 bytes) read by
    /// `Instruction::EmbeddingGather(kind = 1)`.
    pub vision_reverse_indices: Option<&'a [u8]>,
    /// SigLIP learned positional-embedding indices (u32 bytes) read by
    /// `Instruction::PosEmbed` — `[0..vision_num_positions]` per image.
    /// `None` for towers without a `pos_embed(...)` gather.
    pub vision_position_ids: Option<&'a [u8]>,
    /// Vision patch pixel rows (`[num_tokens, vision_in_features]`,
    /// model dtype) as raw bytes. `None` for non-vision arches;
    /// required for any bucket that runs `LoadRows(Pixels)`.
    pub pixels: Option<&'a [u8]>,
    /// Qwen3.5-VL host-interpolated learned positional embedding
    /// (`[num_tokens, vision_embed_dim]`, model dtype) as raw bytes.
    /// `None` for non-vision arches and towers without a learned
    /// positional embedding; required for any bucket that runs
    /// `LoadRows(PosEmbeds)`. (Field name matches the macro's
    /// emitted `ForwardInputs { .., pos_embeds }` shorthand, which reads
    /// `ctx.pos_embeds`; the worker copies it into
    /// `InputSet::vision_pos_embeds`.)
    pub pos_embeds: Option<&'a [u8]>,
    /// A target model's final hidden states (`[num_tokens, hidden_size]`, model dtype) as raw
    /// bytes. `None` for every forward but an MTP head's; required for any bucket that runs
    /// `LoadRows(TargetHidden)`.
    pub target_hidden: Option<&'a [u8]>,
    /// Projected vision embeddings (`[total_mm, hidden]`, model dtype) as
    /// raw bytes, for the multimodal splice. `None` for text-only
    /// forwards / non-MM arches.
    pub mm_embeds: Option<&'a [u8]>,
    /// Per-`mm_embeds`-row destination text-embedding row (`u32::MAX` =
    /// skip), `[num_tokens]`, as its recipe ([`MmDstRows`]): the pool writes it in place.
    /// `None` for arches without the splice.
    pub mm_dst_rows: Option<MmDstRows<'a>>,
    /// MRoPE per-token cos/sin override table (`[num_tokens, ROT_DIM]`, model dtype), as its
    /// recipe ([`RopeRows`]): the pool writes it into `InputSet::mrope_cos_sin` in place
    /// (the rope kernel reads it in place of the static cos/sin cache, with identity positions).
    /// `Some` only on MRoPE text decoders. `None` for 1D-rope arches.
    pub mrope_cos_sin: Option<RopeRows<'a>>,
    /// A DFlash2 drafter's per-forward inputs; `None` for every other model's forward.
    pub draft: Option<DraftInputs<'a>>,
    /// Bytes earlier forwards wrote on the device, for this one's runtime inputs.
    pub device_inputs: &'a [DeviceInput],
    /// `Some`: the host does not wait for this forward ([`Deferral`]).
    pub deferred: Option<&'a Deferral>,
    /// What the caller reads of this forward.
    pub reads: ForwardReads,
    /// An lm_head play's input ([`ForwardReads::LmHead`]): final hidden states, row-major in the
    /// model dtype, written into the bucket's backbone slot before it plays. `None` elsewhere.
    pub backbone_rows: Option<&'a [u8]>,
}

impl<'a> ForwardInputs<'a> {
    /// The forward's real rows ([`ForwardRows::num_tokens`]).
    pub fn num_tokens(&self) -> NumTokens {
        self.rows.num_tokens()
    }

    /// `[num_seqs + 1]` cumulative bounds of the forward's rows' sequences.
    pub fn cu_seqlens_q(&self) -> &'a [u32] {
        self.rows.cu_seqlens_q()
    }

    /// A decoder's step inputs; `None` on a vision tower.
    pub fn tokens(&self) -> Option<TokenInputs<'a>> {
        self.rows.tokens()
    }

    /// How many rows the forward samples ([`Self::sampled_rows`]).
    pub fn sampled_row_count(&self) -> crate::tape::ids::SampledRowCount {
        crate::tape::ids::SampledRowCount(self.sampled_rows.len() as u32)
    }

    /// The sequences the forward's rows belong to, from [`Self::cu_seqlens_q`]: at least one.
    pub(crate) fn num_seqs(&self) -> usize {
        self.cu_seqlens_q().len().saturating_sub(1).max(1)
    }
}

/// A DFlash2 drafter's per-forward inputs (`crate::dflash2`): its lanes are the forward's
/// sequences, in order.
#[derive(Clone, Copy, Debug)]
pub struct DraftInputs<'a> {
    /// `[num_seqs]` u32 — each lane's ring slot.
    pub ring_slots: &'a [u32],
    /// `[num_seqs]` — each lane's policy for the cycle (a block draft's selection reads it).
    pub lane_params: &'a [crate::dflash2::DraftLaneParams],
    /// The forward is a cycle's context commit over its lanes' verify blocks: the rows each
    /// retained are a device input (`DeviceInputInto::DraftRetained`), its target's acceptance's.
    pub cycle: bool,
}

/// What a forward's caller reads of it: which of its tape's commands it plays
/// ([`crate::tape::lowered::PlayLive`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForwardReads {
    /// Its outputs — logits, final hidden states — and its cache writes.
    #[default]
    Outputs,
    /// Its cache writes alone — KV, recurrent state: its tape plays only the commands they need.
    CacheWrites,
    /// Its result alone: its tape plays only the commands the result needs. A cache it writes
    /// besides is written only where those commands write it; one only other commands write is
    /// left as the forward found it (a DFlash2 drafter's block draft reads its rings and leaves
    /// their commit to the play of its cache writes after its target's verify).
    Result,
    /// A DFlash2 drafter's rings rebuilt from its context window, which a prefix-cache hit
    /// restored (Splash `DFlashDraft::addContextRebuild`): its tape plays only the window's load
    /// and the ring writers after it, over the window's rows.
    Rebuild,
    /// Its logits alone, over final hidden states the caller writes into the bucket's backbone
    /// slot (`ForwardInputs::backbone_rows`): its tape plays only the lm_head half. A prompt's
    /// rows, scored for `prompt_logprobs` a tile at a time after its prefill.
    LmHead,
}

/// A forward the host commits without waiting for it, so the next one is queued while it runs. Its
/// step inputs are written into the set of the ring slot it is committed through, which no
/// command buffer reads by then; what an earlier command buffer may still read is written on the
/// device at the head of its command buffer, and it starts once the forward before it is done.
#[derive(Default)]
pub struct Deferral {
    /// The step's sampler inputs, whose buffers an earlier command buffer may still be sampling
    /// from: written on the device ([`crate::sampling::SamplerArena::defer_step`]).
    pub params: Option<crate::sampling::DeferredParams>,
    /// Inputs that depend on how many drafts the step before it kept, picked on the device after
    /// the writes above ([`crate::select_rows`]), beside its device inputs.
    pub selections: crate::select_rows::Selections,
    in_flight: std::sync::OnceLock<InFlight>,
}

impl Deferral {
    /// This deferral made the next step's, in its own room: no sampler inputs, no selections, never
    /// committed — the selections' room kept.
    pub fn recycle(&mut self) {
        self.params = None;
        self.selections.clear();
        self.in_flight = std::sync::OnceLock::new();
    }

    /// Record the command buffer this forward was committed in.
    pub(super) fn committed(&self, in_flight: InFlight) {
        assert!(
            self.in_flight.set(in_flight).is_ok(),
            "a deferred forward is committed once"
        );
    }

    /// The command buffer this forward was committed in; `None` if it never was.
    pub fn take_in_flight(&mut self) -> Option<InFlight> {
        self.in_flight.take()
    }
}

/// Bytes an earlier forward wrote on the device — in an earlier command buffer, or earlier in this
/// one ([`super::pool::MetalWorkerPool::forward_onto`]) — for one of this forward's runtime inputs:
/// the words of `src` ([`DeviceSpan`], inside the buffer it holds), to `at` bytes into `into`, over
/// what the host wrote there. The device copies it at the head of the forward
/// ([`crate::select_rows`]), the one way it does.
#[derive(Clone, Debug)]
pub struct DeviceInput {
    pub src: DeviceSpan,
    pub into: DeviceInputInto,
    pub at: usize,
}

impl DeviceInput {
    /// `input_ids[flat_index]`: the `u32` token `offset` bytes into `src`.
    pub fn token(src: &super::__re::Buffer, offset: usize, flat_index: usize) -> Self {
        let src = DeviceSpan::word(src, offset.into());
        let at = flat_index * src.words().bytes();
        Self {
            src,
            into: DeviceInputInto::InputIds,
            at,
        }
    }

    /// `len` bytes `offset` into `src`, to the head of `into`.
    pub fn head(
        src: &super::__re::Buffer,
        offset: usize,
        len: usize,
        into: DeviceInputInto,
    ) -> Self {
        Self {
            src: DeviceSpan::new(src, offset.into(), Words::of_bytes(len)),
            into,
            at: 0,
        }
    }

    /// `rows` rows of `target_hidden` from row `row`: `src`'s from row `src_row`, `row_bytes` each.
    pub fn hidden_rows(
        src: &super::__re::Buffer,
        src_row: usize,
        row: usize,
        rows: usize,
        row_bytes: usize,
    ) -> Self {
        Self {
            src: DeviceSpan::new(
                src,
                (src_row * row_bytes).into(),
                Words::of_bytes(rows * row_bytes),
            ),
            into: DeviceInputInto::TargetHidden,
            at: row * row_bytes,
        }
    }
}

/// The runtime input a [`DeviceInput`] lands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceInputInto {
    /// `input_ids`: tokens an earlier forward picked, over the host's placeholders.
    InputIds,
    /// `target_hidden`: a target's final hidden states, for its MTP head. Given no host bytes, the
    /// forward's target hidden rows are these.
    TargetHidden,
    /// `positions`, over the host's placeholders.
    Positions,
    /// The full KV-cache group's `slot_mapping`, over the host's placeholders.
    SlotMapping,
    /// Sliding KV-cache group `n`'s `slot_mapping` (gemma4 SWA: the runtime's group `1 + n`), over
    /// the host's placeholders.
    SlidingSlotMapping(u8),
    /// `seq_used_k`, over the host's placeholders.
    SeqUsedK,
    /// An MRoPE model's rotary cos/sin rows (`mrope_cos_sin`), over the host's placeholders.
    RopeRows,
    /// Each sequence's Gated-DeltaNet step code (`gdn_is_fresh`), over the host's.
    GdnSteps,
    /// A drafter cycle commit's retained counts (`DraftRetained`): its target's acceptance's.
    DraftRetained,
}

/// What one command buffer's commit feedback said, once it has said it. The handler sets it once
/// and no wait consumes it, so every wait on the command buffer, and only on it, sees the same.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delivered {
    /// It ran, for its GPU span.
    Ok(GpuSpan),
    Err(String),
}

/// A command buffer's span on the GPU: its commit feedback's `GPUEndTime - GPUStartTime`, the time
/// the GPU spent on it, apart from the host's encoding and waiting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct GpuSpan(pub std::time::Duration);

/// The GPU span of the command buffer last waited for (f64 seconds' bits), for the worker's forward
/// clock: a forward waits for its command buffer before it returns.
static LAST_GPU_SPAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The GPU span of the command buffer last waited for in this process.
pub fn last_gpu_span() -> GpuSpan {
    let seconds = f64::from_bits(LAST_GPU_SPAN.load(std::sync::atomic::Ordering::Relaxed));
    GpuSpan(std::time::Duration::from_secs_f64(seconds.max(0.0)))
}

/// What a ring slot's command buffers' commit feedback said ([`CommitRecord::deliver`]), kept
/// under the record's lock.
struct Record {
    /// The value of the command buffer last committed from the slot: the one its handler's next
    /// word is about.
    armed: u64,
    /// The value whose word arrived last; `armed` once it has.
    delivered_for: u64,
    /// That word.
    last: Delivered,
    /// Every value of the slot's whose command buffer failed: what a wait on one answers once the
    /// slot has run another. Grows on a failure only.
    failures: Vec<u64>,
}

/// The commit feedback of one ring slot's command buffers, built once with the slot: its handler
/// (built once, added to each commit's options) delivers on a thread of Metal's own, not ordered
/// against the shared event the queue signals after the command buffer — a wait that read it the
/// moment that event fired could find it not yet delivered, and take a failed command buffer for a
/// finished one. A slot is armed for its next command buffer only once its last one's word has
/// arrived ([`Self::drained`]), so each word is its own command buffer's: never charged to the next
/// one, nor lost to it. Its lock and condition variable are made, and first used, when
/// the record is, so no commit or wait allocates them.
pub struct CommitRecord {
    record: std::sync::Mutex<Record>,
    arrived: std::sync::Condvar,
}

/// A [`CommitRecord`] whose last armed command buffer's word has arrived
/// ([`CommitRecord::drained`]): what arms it for the next.
pub(super) struct Drained<'a>(&'a CommitRecord);

impl Drained<'_> {
    /// Arm the slot for the command buffer of `value`, about to be committed: the word on the one
    /// before has arrived, so it is never taken for this one's.
    pub(super) fn arm(self, value: u64) {
        self.0.record.lock().expect("commit record mutex").armed = value;
    }
}

/// What a wait on one command buffer learns from its slot's [`CommitRecord`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum Heard {
    /// Its own word.
    Word(Delivered),
    /// The slot has run another command buffer since; this one ran, its span no longer held.
    RanBefore,
    /// The slot has run another command buffer since; this one failed.
    FailedBefore,
}

impl CommitRecord {
    /// A slot's record, nothing yet committed from it.
    pub(super) fn new() -> std::sync::Arc<Self> {
        let record = Self {
            record: std::sync::Mutex::new(Record {
                armed: 0,
                delivered_for: 0,
                last: Delivered::Ok(GpuSpan::default()),
                failures: Vec::new(),
            }),
            arrived: std::sync::Condvar::new(),
        };
        // std's lock and condition variable allocate on first use: take that use here.
        let guard = record.record.lock().expect("commit record mutex");
        let (guard, _) = (record.arrived)
            .wait_timeout(guard, std::time::Duration::ZERO)
            .expect("commit record mutex");
        drop(guard);
        record.arrived.notify_all();
        std::sync::Arc::new(record)
    }

    /// The handler's word on the command buffer the slot was last armed for.
    pub(super) fn deliver(&self, word: Delivered) {
        let mut record = self.record.lock().expect("commit record mutex");
        let value = record.armed;
        if matches!(word, Delivered::Err(_)) {
            record.failures.push(value);
        }
        record.last = word;
        record.delivered_for = value;
        drop(record);
        self.arrived.notify_all();
    }

    /// Block until the word on the command buffer the slot was last armed for has arrived: at
    /// once for a slot that has committed nothing, and in a steady step, whose wait heard it. The
    /// slot's command buffer is begun again only after this, so nothing of its last commit is still
    /// pending when it is; and only what this returns arms it for the next ([`Drained::arm`]), so
    /// no word is taken for another command buffer's.
    pub(super) fn drained(&self) -> Drained<'_> {
        let armed = self.record.lock().expect("commit record mutex").armed;
        drop(self.heard(armed));
        Drained(self)
    }

    /// What the slot's feedback says of its command buffer of `value`, waiting for the word.
    fn hear(&self, value: u64) -> Heard {
        let record = self.heard(value);
        if record.delivered_for == value {
            Heard::Word(record.last.clone())
        } else if record.failures.contains(&value) {
            Heard::FailedBefore
        } else {
            Heard::RanBefore
        }
    }

    /// The record once the word on `value` has arrived.
    fn heard(&self, value: u64) -> std::sync::MutexGuard<'_, Record> {
        let started = std::time::Instant::now();
        let mut record = self.record.lock().expect("commit record mutex");
        while record.delivered_for < value {
            let (next, timeout) = (self.arrived)
                .wait_timeout(record, std::time::Duration::from_secs(60))
                .expect("commit record mutex");
            record = next;
            if timeout.timed_out() && record.delivered_for < value {
                eprintln!(
                    "[scratchy-target-metal] a command buffer's commit feedback is {:?} late; \
                     waiting for it",
                    started.elapsed(),
                );
            }
        }
        record
    }
}

/// A committed command buffer the host has not waited for.
///
/// A wait on it after its ring slot has run another command buffer (a deferred step's, resolved
/// late) still answers by its own command buffer ([`CommitRecord::hear`]): failed or not. Only its
/// GPU span is no longer held, and no reader misses it: the one reader of [`last_gpu_span`] is a
/// blocking forward, right after its own wait, before anything else is committed.
pub struct InFlight {
    pub(super) event: super::__re::SharedEvent,
    pub(super) value: u64,
    /// Its ring slot's commit feedback, which says how it went.
    pub(super) record: std::sync::Arc<CommitRecord>,
    /// Every registered kernel-time heap's cursor at this command buffer's
    /// commit (`SCRATCHY_METAL_KERNEL_TIME`): its stamps up to here belong to
    /// command buffers this one's wait drains, so the wait prints them. Empty
    /// without the env var.
    pub(super) kernel_time: Vec<(std::sync::Arc<super::mtl4::KernelTimeHeap>, u64)>,
}

// SAFETY: like the pool's (`MetalWorkerPool`), the markers objc2's objects lack: a shared event is
// made to be waited on from any thread, and the record is a mutex.
unsafe impl Send for InFlight {}
unsafe impl Sync for InFlight {}

/// Command buffers waited so far, to label the kernel-time tape of each
/// (`SCRATCHY_METAL_KERNEL_TIME`): the trace's per-forward lines interleave
/// with these by order.
static KERNEL_TIME_CB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl InFlight {
    /// Block until the GPU is done with it and its commit feedback has said how it went. `Err`: the
    /// execution error that feedback reported — a failed command buffer otherwise yields all-zero
    /// outputs silently.
    pub fn wait(&self) -> Result<(), ForwardError> {
        crate::mtl4_dispatch::wait_drained(&self.event, self.value);
        match self.record.hear(self.value) {
            Heard::Word(Delivered::Err(msg)) => {
                eprintln!("[scratchy-target-metal] GPU commit error surfaced: {msg}");
                return Err(ForwardError::ExecutionFailed(MTLCommandBufferStatus::Error));
            }
            Heard::FailedBefore => {
                eprintln!(
                    "[scratchy-target-metal] GPU commit error surfaced (command buffer {})",
                    self.value
                );
                return Err(ForwardError::ExecutionFailed(MTLCommandBufferStatus::Error));
            }
            Heard::Word(Delivered::Ok(GpuSpan(span))) => LAST_GPU_SPAN.store(
                span.as_secs_f64().to_bits(),
                std::sync::atomic::Ordering::Relaxed,
            ),
            Heard::RanBefore => {}
        }
        if !self.kernel_time.is_empty() {
            let cb = KERNEL_TIME_CB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for (heap, end) in &self.kernel_time {
                heap.print_new_since(*end, &format!("cb {cb}"));
            }
        }
        Ok(())
    }
}

/// An MRoPE text decoder's rotary table, emitted as a `static` by its `#[forward]` bake: its rotary
/// width, its `[T, H, W]` band split, `inv_freq[i] = θ^(-2i/rot_dim)` for each rotary pair (exact
/// literals of the angle math `RotaryCache::new_partial_from_gpuweights` uses), and the rope
/// kernel's element type. [`RopeRows`] fills a forward's per-token cos/sin rows from it.
#[derive(Debug)]
pub struct MropeTable {
    pub rot_dim: RotDim,
    /// The `[T, H, W]` rotary-pair split (sums to `rot_dim / 2`): pair `i` rotates under T if
    /// `i < T`, H if `i < T + H`, else W.
    pub section: [u32; 3],
    /// `[rot_dim / 2]` — each rotary pair's inverse frequency.
    pub inv_freq: &'static [f64],
    pub dtype: super::lowered::MetalDtype,
}

/// A forward's per-token MRoPE cos/sin override rows (option (b): per-token table + identity
/// positions), as their recipe: the rows `positions` read off `table`, filled where they are
/// written ([`Self::fill`]).
///
/// The rows are `[n_tokens, rot_dim]` in the table's dtype (the rope kernel's element type), laid
/// out `[cos(0..half) | sin(half..rot_dim)]` per row — byte-identical to a single row of the static
/// `scratchy_layers::rotary::RotaryCache` cos/sin cache, so binding them in place of that cache
/// (with `positions[t] = t`) is a no-op for the kernel math: `angle = pos·inv_freq[i]`, cos/sin
/// in `f64`, then cast through `f32`, so the 1D (text) case matches the static table to the bit.
///
/// A row a token of `positions`: `Flat` (every band at the token's one position, e.g. pure text /
/// decode) or `Mrope` (rows T,H,W). No-scaling only (Qwen3.5-VL is partial-rotary with no
/// rope_scaling).
#[derive(Clone, Copy, Debug)]
pub struct RopeRows<'a> {
    pub positions: Positions<'a>,
    pub table: &'static MropeTable,
}

impl RopeRows<'_> {
    /// The rows' bytes: `[n_tokens, rot_dim]` 2-byte elements.
    pub(crate) fn len(&self) -> usize {
        self.positions.len() * self.table.rot_dim.get() as usize * 2
    }

    /// Write the rows over `out`, exactly [`Self::len`] bytes.
    pub fn fill(&self, out: &mut [u8]) {
        use super::lowered::MetalDtype;
        let MropeTable {
            rot_dim,
            section,
            inv_freq,
            dtype,
        } = *self.table;
        let rot_dim = rot_dim.get() as usize;
        let half = rot_dim / 2;
        let sec0 = section[0] as usize;
        let sec01 = (section[0] + section[1]) as usize;
        let out = &mut out[..self.len()];
        let mut write = |idx: usize, v: f32| {
            let bytes: [u8; 2] = match dtype {
                MetalDtype::F16 => half::f16::from_f32(v).to_bits().to_ne_bytes(),
                MetalDtype::Bf16 => half::bf16::from_f32(v).to_bits().to_ne_bytes(),
            };
            out[idx * 2..idx * 2 + 2].copy_from_slice(&bytes);
        };
        for t in 0..self.positions.len() {
            let (pos_t, pos_h, pos_w) = self.positions.coordinates(QTokenIdx(t as u32));
            let row = t * rot_dim;
            for (i, &inv_f) in inv_freq.iter().enumerate() {
                let pos = if i < sec0 {
                    pos_t
                } else if i < sec01 {
                    pos_h
                } else {
                    pos_w
                };
                let angle = pos as f64 * inv_f;
                write(row + i, angle.cos() as f32);
                write(row + half + i, angle.sin() as f32);
            }
        }
    }
}

/// A forward's multimodal splice destinations (`[num_tokens]` u32, `u32::MAX` = skip), as their
/// recipe: row `k` of the image embeddings `patches` name, in order, goes to text row
/// `token_offset + k` of its patch. Written in place ([`Self::fill`]); every decoder forward
/// writes them, text-only ones all-skip, because the splice command sits in every decoder tape.
#[derive(Clone, Copy, Debug)]
pub struct MmDstRows<'a> {
    /// The forward's rows.
    pub rows: NumTokens,
    pub patches: &'a [crate::forward_ctx::EmbedPatch],
}

impl MmDstRows<'_> {
    /// The destinations' bytes.
    pub(crate) fn len(&self) -> usize {
        self.rows.get() as usize * 4
    }

    /// Write the destinations over `out`, exactly [`Self::len`] bytes.
    pub fn fill(&self, out: &mut [u8]) {
        let mut dst = (self.patches.iter()).flat_map(|p| (0..p.length).map(|k| p.token_offset + k));
        // One pass over the rows, each written once: its patch row's destination, or the skip once
        // the patches are spent.
        for row in out[..self.len()].as_chunks_mut::<4>().0 {
            *row = dst.next().unwrap_or(u32::MAX).to_ne_bytes();
        }
    }
}

/// Errors produced by [`super::pool::MetalWorkerPool::forward`] before
/// or during a forward step.
#[derive(Debug)]
pub enum ForwardError {
    /// `num_tokens == 0`. Selecting a bucket for a no-op step makes
    /// no sense — the engine must guard before calling forward.
    ZeroTokens,
    /// `num_tokens` exceeded every bucket's `bucket_m`. The engine
    /// either needs to chunk the step or the model loader needs to
    /// add a wider bucket.
    NoBucketFits { num_tokens: u32, max_bucket: u32 },
    /// An lm_head play's final hidden states (`ForwardInputs::backbone_rows`) do not fit the
    /// bucket's backbone slot, or the slot is not host-visible (a guest's, a sparse one).
    BackboneRowsUnwritable { bytes: usize, slot_bytes: usize },
    /// One of the input slices was bigger than its runtime buffer.
    /// The runtime buffer was sized at `RuntimeFactory` invocation —
    /// either the factory under-sized it for this bucket or the
    /// caller is staging more elements than the bucket admits.
    BufferTooSmall {
        kind: &'static str,
        bytes_needed: usize,
        bytes_available: usize,
    },
    /// Worker encoding / lookup failed (pipeline lookup, GEMM encode,
    /// arena slot out of range, …).
    Worker(WorkerError),
    /// `commit` + `wait_until_completed` finished with a non-Completed
    /// status. This is the GPU-side failure mode — Metal exposes only
    /// the enum, not the underlying NSError.
    ExecutionFailed(MTLCommandBufferStatus),
    /// A caller-supplied followup hook (e.g. argmax encode + wait
    /// chained on the forward CB's shared event) failed.
    Followup(crate::model::FollowupError),
    /// A step names group-0 block `block`, past the `mapped` its int8 stores are mapped
    /// through: its caller grows them first (`SparseRegistry::reach`), or the forward would read
    /// un-wired memory.
    KvNotMapped { block: u32, mapped: usize },
    /// A step samples `sampled` rows, whose logits its tape writes past its bucket's logits buffer
    /// (sized for the rows a step samples at most, `GpuDevice::max_decode_rows`).
    TooManySampledRows {
        sampled: crate::tape::ids::SampledRowCount,
        overflow: crate::tape::lowered::LogitsOverflow,
    },
    /// A forward that reads more than its cache writes, of `num_tokens` rows, whose bucket
    /// (`bucket_m`) plays its cache writes alone ([`super::MetalBucketSpec::plays_result`]): its
    /// arena holds none of what the rest of its tape writes.
    CacheWritesOnly {
        num_tokens: u32,
        bucket_m: u32,
        reads: ForwardReads,
    },
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroTokens => write!(f, "MetalWorkerPool::forward: num_tokens == 0"),
            Self::BackboneRowsUnwritable { bytes, slot_bytes } => write!(
                f,
                "an lm_head play's {bytes} bytes of final hidden states do not fit its bucket's \
                 host-visible backbone slot ({slot_bytes} bytes)"
            ),
            Self::NoBucketFits {
                num_tokens,
                max_bucket,
            } => write!(
                f,
                "MetalWorkerPool::forward: no bucket fits num_tokens={num_tokens} \
                 (max bucket_m = {max_bucket})"
            ),
            Self::BufferTooSmall {
                kind,
                bytes_needed,
                bytes_available,
            } => write!(
                f,
                "MetalWorkerPool::forward: runtime buffer `{kind}` too small \
                 (needs {bytes_needed} bytes, have {bytes_available})"
            ),
            Self::Worker(e) => write!(f, "MetalWorkerPool::forward: {e}"),
            Self::ExecutionFailed(status) => write!(
                f,
                "MetalWorkerPool::forward: command buffer status = {status:?} (expected Completed)"
            ),
            Self::Followup(msg) => {
                write!(f, "MetalWorkerPool::forward: followup hook failed: {msg}")
            }
            Self::KvNotMapped { block, mapped } => write!(
                f,
                "MetalWorkerPool::forward: block {block} is past the {mapped} blocks the \
                 int8 KV stores are mapped through (`SparseRegistry::reach` them first)"
            ),
            Self::TooManySampledRows { sampled, overflow } => write!(
                f,
                "MetalWorkerPool::forward: the step samples {} rows, whose logits fill {} rows, \
                 past the {} its bucket's logits buffer holds",
                sampled.get(),
                overflow.writes,
                overflow.holds
            ),
            Self::CacheWritesOnly {
                num_tokens,
                bucket_m,
                reads,
            } => write!(
                f,
                "MetalWorkerPool::forward: a forward of {num_tokens} rows reads {reads:?}, but \
                 its bucket of {bucket_m} plays its cache writes alone"
            ),
        }
    }
}

impl std::error::Error for ForwardError {}

impl From<WorkerError> for ForwardError {
    fn from(e: WorkerError) -> Self {
        Self::Worker(e)
    }
}

#[cfg(test)]
mod tests {
    use super::{CommitRecord, Delivered, GpuSpan, Heard, MmDstRows};
    use crate::forward_ctx::EmbedPatch;

    /// `rows` destinations as `fill` writes them over bytes that were not zero.
    fn mm_dst_rows(rows: usize, patches: &[EmbedPatch]) -> Vec<u32> {
        let recipe = MmDstRows {
            rows: crate::tape::ids::NumTokens(rows as u32),
            patches,
        };
        let mut out = vec![0xa5; recipe.len()];
        recipe.fill(&mut out);
        (out.as_chunks::<4>().0.iter())
            .map(|b| u32::from_ne_bytes(*b))
            .collect()
    }

    /// A text-only forward's every row skips the splice — the first too.
    #[test]
    fn text_only_rows_all_skip() {
        assert_eq!(mm_dst_rows(3, &[]), vec![u32::MAX; 3]);
    }

    /// Each patch's rows go to its text rows in order, then every row past them skips; patch rows
    /// past the forward's are dropped.
    #[test]
    fn patch_rows_then_skips() {
        let patches = [
            EmbedPatch {
                token_offset: 2,
                length: 2,
                ..EmbedPatch::default()
            },
            EmbedPatch {
                token_offset: 7,
                length: 1,
                ..EmbedPatch::default()
            },
        ];
        assert_eq!(mm_dst_rows(5, &patches), vec![2, 3, 7, u32::MAX, u32::MAX]);
        assert_eq!(mm_dst_rows(2, &patches), vec![2, 3]);
    }

    /// A wait that starts before the commit feedback arrives, as it can once the shared event has
    /// fired, waits for it, and every wait after sees the same: a failed command buffer is never
    /// taken for a finished one.
    #[test]
    fn a_wait_before_the_feedback_arrives_gets_its_answer() {
        let record = CommitRecord::new();
        record.drained().arm(1);
        let handler = std::thread::spawn({
            let record = std::sync::Arc::clone(&record);
            move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                record.deliver(Delivered::Err("out of memory".into()));
            }
        });
        let failed = Heard::Word(Delivered::Err("out of memory".into()));
        assert_eq!(record.hear(1), failed, "the first wait");
        assert_eq!(record.hear(1), failed, "a later wait");
        handler.join().expect("the handler thread");
    }

    /// A command buffer's failure is still its own once its slot has run another: a wait that comes
    /// after the slot was armed again hears that it failed, and the next one's word stays the next
    /// one's.
    #[test]
    fn a_failure_is_still_reported_after_its_slot_is_armed_again() {
        let record = CommitRecord::new();
        record.drained().arm(1);
        record.deliver(Delivered::Err("out of memory".into()));
        record.drained().arm(4);
        let span = GpuSpan(std::time::Duration::from_micros(7));
        record.deliver(Delivered::Ok(span));
        assert_eq!(
            record.hear(1),
            Heard::FailedBefore,
            "the failed one, waited late"
        );
        assert_eq!(
            record.hear(4),
            Heard::Word(Delivered::Ok(span)),
            "the next one"
        );
        record.drained().arm(7);
        record.deliver(Delivered::Ok(span));
        assert_eq!(
            record.hear(4),
            Heard::RanBefore,
            "a finished one, waited late"
        );
    }

    /// A slot is armed for its next command buffer only once its last one's word arrived: a word
    /// arriving late is still its own command buffer's, never the next one's.
    #[test]
    fn a_slot_is_armed_again_only_after_its_last_word() {
        let record = CommitRecord::new();
        record.drained().arm(1);
        let handler = std::thread::spawn({
            let record = std::sync::Arc::clone(&record);
            move || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                record.deliver(Delivered::Err("out of memory".into()));
            }
        });
        record.drained().arm(4);
        handler.join().expect("the handler thread");
        assert_eq!(
            record.hear(1),
            Heard::Word(Delivered::Err("out of memory".into()))
        );
        let span = GpuSpan(std::time::Duration::from_micros(3));
        record.deliver(Delivered::Ok(span));
        assert_eq!(record.hear(1), Heard::FailedBefore);
        assert_eq!(record.hear(4), Heard::Word(Delivered::Ok(span)));
    }
}
