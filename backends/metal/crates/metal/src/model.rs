// SPDX-License-Identifier: Apache-2.0
//! A loaded model, as metal runs it: [`MetalWeights`] extends the target-neutral
//! [`ScratchyWeights`] with the device-runtime forward surface, and [`MetalArchRegistration`] is
//! the row every metal-compiled arch registers its loaders under. A worker loads through
//! [`try_load`] and holds a `Box<dyn MetalWeights>`.
//!
//! The forward methods take the neutral [`ForwardCtxHandle`] / [`ForwardDeviceHandle`] pointer
//! newtypes; the per-arch impl recovers the concrete `&ForwardCtx` / `&mut GpuDevice` from them.
//! Object-safe (no associated types), so `Box<dyn MetalWeights>` is a plain trait object.

use crate::interpreter::metal::{MetalDtype, Onto};
use crate::tape::ids::NumTokens;
use scratchy_forward_compiler::{
    ArchLoad, ArchRegistration, HfFingerprint, KvCodec, ScratchyWeights, TargetRegistration,
};
use scratchy_tensors::{
    DeviceAllocator, ForwardCtxHandle, ForwardDeviceHandle, LoadStream, OwnedTensor,
};

/// The objc2 types the emitted forward glue names, so an arch crate needs no direct
/// `objc2`/`objc2_metal` dependency.
pub use objc2::runtime::ProtocolObject;
pub use objc2_metal::{MTL4ComputeCommandEncoder, MTLBuffer};
/// The erased handle to the step input set the chain's forwards read (input-id / position /
/// slot-mapping / block-table buffers), which a [`MetalChainBody`] receives: the worker that
/// constructs the body and the emitted `forward_chain_with_encoder` that invokes it both name the
/// concrete `InputSet` and agree on the recovered type. Same object-safety / lifetime story as
/// `ForwardCtxHandle` (shared borrow).
#[derive(Clone, Copy)]
pub struct MetalRuntimeHandle<'a> {
    ptr: *const core::ffi::c_void,
    _marker: core::marker::PhantomData<&'a ()>,
}

impl<'a> MetalRuntimeHandle<'a> {
    /// Wrap a borrow of the concrete `InputSet` as the handle.
    #[inline]
    pub fn new<T>(runtime: &'a T) -> Self {
        Self {
            ptr: runtime as *const T as *const core::ffi::c_void,
            _marker: core::marker::PhantomData,
        }
    }

    /// Recover the concrete `InputSet` reference.
    ///
    /// # Safety
    /// `T` must be the exact concrete type the handle was built from with
    /// [`Self::new`] (the worker's body closure and the emitted chain caller agree on
    /// `crate::interpreter::metal::InputSet`).
    #[inline]
    pub unsafe fn as_ref<T>(self) -> &'a T {
        unsafe { &*(self.ptr as *const T) }
    }
}

/// ⭐ HOW A METAL MODEL'S KV CACHE IS STORED — the shared [`KvCodec`] at the two stores metal has,
/// minted at macro time by [`MetalKvCodec::of`]. Metal stores no float8 KV cache, so a model built
/// with one (`KvCodec::Fp8E4m3`) is a build error by name, and no runtime arm exists for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalKvCodec {
    /// Uncompressed, in the model's own dtype.
    Dense,
    /// int8 codes ([`KvCodec::Int8`]).
    Int8,
}

impl MetalKvCodec {
    /// The shared fact at metal's stores. A const fn: the generated dispatch evaluates it in a
    /// `const` block, so a float8 model's refusal is the build's.
    pub const fn of(codec: KvCodec) -> Self {
        match codec {
            KvCodec::Dense => Self::Dense,
            KvCodec::Int8 => Self::Int8,
            KvCodec::Fp8E4m3(_) => panic!(
                "metal stores no float8 (e4m3) KV cache: a model built with `KvCodec::Fp8E4m3` \
                 is not a metal model"
            ),
        }
    }

    /// The shared fact again, whose name the cache is displayed by.
    pub const fn codec(self) -> KvCodec {
        match self {
            Self::Dense => KvCodec::Dense,
            Self::Int8 => KvCodec::Int8,
        }
    }

    /// Whether the cache is int8 codes.
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8)
    }
}

impl std::fmt::Display for MetalKvCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.codec().fmt(f)
    }
}

/// A loaded model's metal surface. Every metal-compiled arch's `Weights` implements it beside
/// [`ScratchyWeights`].
pub trait MetalWeights: ScratchyWeights {
    /// The loaded variant's `CanonicalParams::KV_CODEC` at metal's stores ([`MetalKvCodec`]): how
    /// its KV cache is stored, fixed when it was built.
    fn kv_codec(&self) -> MetalKvCodec;

    /// The loaded variant's `CanonicalParams::KV_CACHE_LAYERS`: the layers that hold KV when not
    /// every layer does (a recurrent hybrid's attention layers). The worker's KV pool holds
    /// tensors for these only and sizes its budget by them. `None`: every layer holds KV.
    fn kv_cache_layers(&self) -> Option<&'static [u32]>;

    /// Backbone-only forward (skips lm_head).
    ///
    /// # Safety
    /// Same as [`RingForwards::forward`] — caller guarantees `ctx`
    /// tensors and `device` outlive the returned `OwnedTensor`
    /// and that kernel launches on `device.compute_stream` have
    /// completed before the output is read on another stream.
    unsafe fn forward_backbone(
        &self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: u64,
    ) -> OwnedTensor;

    /// The kernels this model runs on its logits outside its tape (argmax,
    /// grammar mask, sampler), baked at expansion with its logits width and
    /// dtype: an [`crate::off_tape::OffTapeKernels`], typed `Any`.
    fn metal_off_tape(&self) -> &'static (dyn core::any::Any + Send + Sync);

    /// The model's baked tape rungs, an [`crate::interpreter::metal::MetalRungs`] typed `Any`
    /// (as [`Self::metal_off_tape`]): the worker picks the rung its pool will run on from them
    /// before the pool exists — the KV pool's block-table width, the memory budget.
    fn metal_rungs(&self) -> &'static (dyn core::any::Any + Send + Sync);

    /// The model's step inputs ([`crate::interpreter::metal::InputSetLayout`]) and their rows and
    /// KV inputs, for a pool whose buckets are capped at `bucket_cap` rows over a KV pool of
    /// `groups` and `stride` blocks a row, for a batch of at most `decode_rows` sequences:
    /// what each of its pool's step input sets allocates, which the worker prices before the pool
    /// exists.
    fn metal_inputs(
        &self,
        bucket_cap: Option<u32>,
        groups: crate::interpreter::metal::KvGroups,
        stride: crate::tape::ids::MaxBlocksPerSeq,
        decode_rows: Option<crate::tape::ids::DecodeRows>,
    ) -> (
        &'static crate::interpreter::metal::InputSetLayout,
        crate::interpreter::metal::InputTables,
    );

    /// Make this model's resident pool hold a guest's arena: `guest` a
    /// [`crate::interpreter::metal::GuestArena`] typed `Any` (as [`Self::metal_rungs`]), what a
    /// model whose forwards follow this one's on its command buffer (an MTP head) needs of it.
    /// Set once, before the pool is built at this model's first forward; refused once the pool
    /// exists — it was sized without the guest.
    fn metal_host(&self, guest: Box<dyn core::any::Any>) -> Result<(), String>;

    /// The packed codes of each weight this model lends a multi-token-prediction head, as its
    /// load placed and stored them (`BindSources::lent_codes`): what a head borrowing them is
    /// lent in place of their bytes on disk (`GpuWeights::lend`).
    fn metal_lent_codes(
        &self,
    ) -> Vec<(&'static str, scratchy_tensors::GpuTensor<crate::MetalHome>)>;

    /// The model's `CanonicalParams::ACT_DTYPE`, so the worker can size
    /// its KV cache without monomorphizing on `W`.
    fn metal_dtype(&self) -> MetalDtype;

    /// The rotary cos/sin rows a forward at `positions` (one a token) reads in place of a
    /// position-indexed cache — an MRoPE model's, its positions then each row's own index — as
    /// their recipe, which the caller fills into room of its own ([`RopeRows::fill`]); `None` for
    /// a model whose rope reads positions.
    ///
    /// [`RopeRows::fill`]: crate::interpreter::metal::RopeRows::fill
    fn metal_rope_rows<'p>(
        &self,
        positions: &'p [u32],
    ) -> Option<crate::interpreter::metal::RopeRows<'p>>;

    /// How the loaded variant's forwards reach the device, its role's ([`SetRole::Forwards`]): its
    /// entry points, which only a model of its role has — a model of its own's commits, or a head's
    /// forwards onto its target's command buffer. A worker reads it once, as it loads the model
    /// ([`Loaded::of`]).
    ///
    /// [`SetRole::Forwards`]: crate::interpreter::metal::SetRole::Forwards
    fn forwards(&self) -> Forwards<'_>;
}

/// A loaded model's entry points, as its role has them ([`MetalWeights::forwards`]): a model whose
/// forwards commit command buffers of their own, or a head whose forwards are only played onto its
/// target's. Each is a trait object of its role's entry points alone, so a forward a model's pool
/// holds no step input set for is none a caller can write.
#[derive(Clone, Copy)]
pub enum Forwards<'a> {
    Ring(&'a (dyn RingForwards + 'static)),
    Onto(&'a (dyn OntoForwards + 'static)),
}

/// The entry points of a model whose forwards commit command buffers of their own
/// ([`crate::interpreter::metal::RingSets`]): its pool's commits.
pub trait RingForwards: Sync {
    /// # Safety
    /// All tensors in `ctx` must be valid GPU memory; `device`
    /// must be the live device. Same invariants as each
    /// per-arch `forward`.
    unsafe fn forward(
        &self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: NumTokens,
    ) -> OwnedTensor;

    /// Metal forward + caller-supplied follow-on hook, run on the forward's encoder after its
    /// dispatches. Used by the executor to fuse argmax onto the forward CB so there's no host-side
    /// sync between forward and sampling.
    ///
    /// `Err` only when the forward's command buffer failed on the GPU (an
    /// out-of-memory, say): the executor fails the step and goes on. A
    /// forward that breaks an invariant still panics.
    ///
    /// # Safety
    /// Same as [`Self::forward`].
    unsafe fn forward_with_metal_followup(
        &self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: NumTokens,
        followup: Option<MetalForwardFollowup<'_>>,
    ) -> Result<TerminalSlot, GpuExecutionFailed>;

    /// Phase 6 spec-decode K-step chain entry point. Opens ONE MTL4
    /// command buffer on the pool's MTL4 queue and invokes `body`
    /// with a [`ChainStepHandle`] (callable K times to encode a
    /// forward step onto the chain encoder), the worker's
    /// `RuntimeBindings` (for runtime buffer addresses), and the
    /// live compute encoder. Caller is responsible for encoding
    /// per-iter argmax + `chain_advance` dispatches between
    /// forwards. One commit, one host wait for the whole chain.
    ///
    /// # Safety
    /// Same as [`Self::forward`]; additionally, `body` must not
    /// retain any references to the encoder past its return.
    unsafe fn metal_chain_with_encoder(
        &self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: NumTokens,
        body: MetalChainBody<'_>,
    ) -> Result<(), crate::interpreter::metal::ForwardError>;
}

/// The entry point of a model whose forwards are only played onto another's command buffer
/// ([`crate::interpreter::metal::OntoSets`]): an MTP head's, a block drafter's.
pub trait OntoForwards: Sync {
    /// Encode a forward onto `encoder` — another model's command buffer, committed through its
    /// pool's ring slot `slot` ([`FollowupOutputs::slot`]), after that model's forward, whose
    /// outputs the context's device inputs read — rather than into a command buffer of its own
    /// ([`crate::interpreter::metal::MetalWorkerPool::forward_onto`]). The returned [`Onto`]
    /// holds the worker the command buffer reads and writes out of the model's pool until it drops,
    /// which must wait until that command buffer is done; [`Onto::then`] encodes the model's next
    /// forwards on it and [`Onto::outputs`] reads what the last left, both through its pool.
    ///
    /// # Safety
    /// Same as [`RingForwards::forward`].
    unsafe fn metal_forward_onto<'w>(
        &'w self,
        ctx: &crate::OntoCtx<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: NumTokens,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        slot: RingSlot,
    ) -> Result<Onto<'w>, crate::interpreter::metal::ForwardError>;
}

/// The ring slot a command buffer is committed through
/// ([`crate::interpreter::metal::MetalWorkerPool::commit`]): what a forward played onto it stages
/// its input writes by ([`OntoForwards::metal_forward_onto`]).
pub type RingSlot = crate::interpreter::metal::SetIx<crate::interpreter::metal::RingSets>;

/// A loaded model, held by its worker as its role's ([`MetalWeights::forwards`]), read once as it
/// loads.
pub enum Loaded {
    Ring(RingModel),
    Onto(OntoModel),
}

impl Loaded {
    /// `model`, as its role has it.
    pub fn of(model: Box<dyn MetalWeights>) -> Self {
        let forwards = match model.forwards() {
            Forwards::Ring(f) => Ok(std::ptr::NonNull::from(f)),
            Forwards::Onto(f) => Err(std::ptr::NonNull::from(f)),
        };
        match forwards {
            Ok(forwards) => Self::Ring(RingModel { model, forwards }),
            Err(forwards) => Self::Onto(OntoModel { model, forwards }),
        }
    }
}

/// A loaded model whose forwards commit command buffers of their own, with its entry points
/// ([`RingForwards`]); everything else of it is its [`MetalWeights`], which it derefs to.
pub struct RingModel {
    model: Box<dyn MetalWeights>,
    /// `model`'s entry points: into the box, which never moves nor is lent mutably while held.
    forwards: std::ptr::NonNull<dyn RingForwards>,
}

/// A loaded model whose forwards are only played onto another's command buffer, with its entry
/// point ([`OntoForwards`]); everything else of it is its [`MetalWeights`], which it derefs to.
pub struct OntoModel {
    model: Box<dyn MetalWeights>,
    /// `model`'s entry point: into the box, which never moves nor is lent mutably while held.
    forwards: std::ptr::NonNull<dyn OntoForwards>,
}

impl RingModel {
    /// Its entry points.
    pub fn forwards(&self) -> &dyn RingForwards {
        // SAFETY: a borrow of `*self.model`'s, which lives (unmoved, shared) as long as `self`.
        unsafe { self.forwards.as_ref() }
    }
}

impl OntoModel {
    /// Its entry point.
    pub fn forwards(&self) -> &dyn OntoForwards {
        // SAFETY: a borrow of `*self.model`'s, which lives (unmoved, shared) as long as `self`.
        unsafe { self.forwards.as_ref() }
    }
}

impl std::ops::Deref for RingModel {
    type Target = dyn MetalWeights;
    fn deref(&self) -> &(dyn MetalWeights + 'static) {
        &*self.model
    }
}

impl std::ops::Deref for OntoModel {
    type Target = dyn MetalWeights;
    fn deref(&self) -> &(dyn MetalWeights + 'static) {
        &*self.model
    }
}

impl AsRef<dyn MetalWeights> for RingModel {
    fn as_ref(&self) -> &(dyn MetalWeights + 'static) {
        &*self.model
    }
}

impl AsRef<dyn MetalWeights> for OntoModel {
    fn as_ref(&self) -> &(dyn MetalWeights + 'static) {
        &*self.model
    }
}

// SAFETY: each holds its box — `Send + Sync`, as `MetalWeights: ScratchyWeights` is — and a shared
// borrow into it, of a `Sync` trait object: sending or sharing it sends or shares those.
unsafe impl Send for RingModel {}
unsafe impl Sync for RingModel {}
unsafe impl Send for OntoModel {}
unsafe impl Sync for OntoModel {}

/// The row every metal-compiled arch registers its loaders under: the shared
/// [`ArchRegistration`], over [`MetalWeights`].
pub struct MetalArchRegistration(pub ArchRegistration<dyn MetalWeights>);

inventory::collect!(MetalArchRegistration);

impl TargetRegistration for MetalArchRegistration {
    type Weights = dyn MetalWeights;
    fn arch(&self) -> &ArchRegistration<dyn MetalWeights> {
        &self.0
    }
}

/// Load the compiled arch that claims `arch_hint` from `gw`, over the metal registry — the shared
/// [`scratchy_forward_compiler::try_load`] walk.
pub fn try_load<A: DeviceAllocator>(
    gw: &mut scratchy_layers::weights::GpuWeights<A>,
    stream: LoadStream,
    arch_hint: &str,
    tp_world_size: u8,
    tp_rank: u8,
    max_model_len: usize,
    hf: HfFingerprint<'_>,
) -> anyhow::Result<ArchLoad<dyn MetalWeights>> {
    scratchy_forward_compiler::try_load::<MetalArchRegistration, A>(
        gw,
        stream,
        arch_hint,
        tp_world_size,
        tp_rank,
        max_model_len,
        hf,
    )
}

/// A metal forward whose command buffer the GPU failed to run (an out-of-memory, say): the one
/// failure `forward_with_metal_followup` returns rather than panics on, so the executor can fail
/// the step and go on. Its text is the pool's error.
#[derive(Debug)]
pub struct GpuExecutionFailed(pub String);

impl std::fmt::Display for GpuExecutionFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuExecutionFailed {}

/// What a [`MetalForwardFollowup`] runs: appends dispatches onto the MTL4 compute encoder the
/// forward was encoded on, reading what the forward left ([`FollowupOutputs`]).
pub type FollowupHook<'a> = dyn FnMut(
        &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        FollowupOutputs<'_>,
    ) -> Result<(), FollowupError>
    + 'a;

/// What a forward's followup ([`MetalForwardFollowup`]) or chain body ([`MetalChainBody`]) failed
/// at, as its caller says it: the forward fails with it ([`ForwardError::Followup`]).
///
/// [`ForwardError::Followup`]: crate::interpreter::metal::ForwardError::Followup
#[derive(Debug)]
pub struct FollowupError(String);

impl From<String> for FollowupError {
    fn from(what: String) -> Self {
        Self(what)
    }
}

impl From<&str> for FollowupError {
    fn from(what: &str) -> Self {
        Self(what.to_owned())
    }
}

impl std::fmt::Display for FollowupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FollowupError {}

/// A Metal forward-encoder tail hook, borrowed from the caller (nothing boxes it), run at most
/// once: [`Self::call`] takes it by value, and nothing else reaches the hook it holds. Run on the
/// same MTL4 compute encoder used to encode the forward, AFTER the forward dispatches and BEFORE
/// `endEncoding`. The callee can append additional dispatches (e.g. argmax sampling, an MTP head's
/// forward) so they run inside the same command buffer with one commit and one host wait.
///
/// MTL4 only.
pub struct MetalForwardFollowup<'a>(&'a mut FollowupHook<'a>);

impl<'a> MetalForwardFollowup<'a> {
    /// The followup that runs `hook`, once.
    pub fn new(hook: &'a mut FollowupHook<'a>) -> Self {
        Self(hook)
    }

    /// Run the hook on `enc`, after the forward that left `outputs` — its one run.
    pub fn call(
        self,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        outputs: FollowupOutputs<'_>,
    ) -> Result<(), FollowupError> {
        (self.0)(enc, outputs)
    }
}

/// What a forward leaves its caller: the bucket's terminal arena slot — the logits of the rows the
/// step samples, at its front, `[rows, width]` in `dtype`; a pooling encoder's hidden states —
/// held by its buffer's reference count, the arena slot the next forward on the worker overwrites.
pub struct TerminalSlot {
    pub(crate) buffer: crate::mtl4_dispatch::Buffer,
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) dtype: crate::dtype::DType,
}

impl TerminalSlot {
    /// A decoder's: in `buffer`, the logits of the `rows` its step samples, `width` wide.
    pub fn logits(
        buffer: crate::mtl4_dispatch::Buffer,
        rows: SampledRowCount,
        width: crate::tape::ids::LogitsWidth,
        dtype: crate::dtype::DType,
    ) -> Self {
        Self {
            buffer,
            rows: rows.get() as usize,
            width: width.get() as usize,
            dtype,
        }
    }

    /// An encoder's: in `buffer`, its hidden state at each of its `rows` tokens, `width` wide.
    pub fn hidden(
        buffer: crate::mtl4_dispatch::Buffer,
        rows: NumTokens,
        width: crate::tape::ids::HiddenSize,
        dtype: crate::dtype::DType,
    ) -> Self {
        Self {
            buffer,
            rows: rows.get() as usize,
            width: width.get() as usize,
            dtype,
        }
    }

    /// The slot's bytes as the host reads them; null where the slot is sparse (private), which a
    /// pool whose owner reads it on the host keeps shared (`TerminalReads::Host`).
    pub fn host_ptr(&self) -> *mut u8 {
        crate::sparse_arena::host_ptr(&self.buffer).cast()
    }

    /// The slot as the neutral [`OwnedTensor`], holding its buffer: what a caller of the shared
    /// `forward` surface reads.
    pub fn into_owned(self) -> OwnedTensor {
        let shape = [self.rows, self.width];
        let bytes = self.rows * self.width * self.dtype.size_bytes();
        // SAFETY: the slot's contents (null where it is private, which the host never reads),
        // `[rows, width]` of `dtype`, held by the buffer the tensor holds.
        let inner =
            unsafe { scratchy_tensors::GpuTensor::new(self.host_ptr().cast(), &shape, self.dtype) };
        crate::owned_metal::owned_from_metal_buffer(inner, self.buffer, bytes)
    }
}

/// What a forward leaves its [`MetalForwardFollowup`].
#[derive(Clone, Copy)]
pub struct FollowupOutputs<'a> {
    /// The bucket's terminal arena slot: the logits of the rows the step samples, at its front,
    /// in order.
    pub logits: &'a ProtocolObject<dyn MTLBuffer>,
    /// The final (post-norm) hidden states, `[num_tokens, hidden]` (the bucket's backbone slot).
    pub hidden: crate::interpreter::metal::RowsOut<'a>,
    /// The rows a DFlash2 head's target captured, `[num_tokens, slots, hidden]`; `None` for a
    /// model that captures none.
    pub captured: Option<crate::interpreter::metal::RowsOut<'a>>,
    /// What the forward's pool shares with its guest ([`crate::interpreter::metal::HostArena`]):
    /// the arena an MTP head's or block drafter's pool is built in, its forwards following this
    /// one's on its command buffer. The pool that ran the forward built it.
    pub hosted: &'a std::sync::Arc<crate::interpreter::metal::HostArena>,
    /// The sampled rows: the logits' row count.
    pub rows: u32,
    /// The logits' row width.
    pub vocab: u32,
    /// The ring slot the forward's command buffer is committed through: what a model played onto
    /// it stages by ([`OntoForwards::metal_forward_onto`]).
    pub slot: RingSlot,
}

/// What the last forward an [`Onto`] encoded onto another model's command buffer leaves, in its
/// worker's buffers: read once that command buffer is done ([`Onto::outputs`]).
#[derive(Clone, Copy)]
pub struct OntoOutputs<'a> {
    /// The final (post-norm) hidden states, `[num_tokens, hidden]` (the bucket's backbone slot).
    pub hidden: &'a ProtocolObject<dyn MTLBuffer>,
    /// The lm_head output (the bucket's terminal arena slot): the logits of the rows the forward
    /// sampled, at its front, `vocab` wide.
    pub logits: &'a ProtocolObject<dyn MTLBuffer>,
    /// The logits' row width.
    pub vocab: crate::tape::ids::LogitsWidth,
    /// What a DFlash2 drafter's last block draft selected; `None` for any other model.
    pub draft_selection: Option<DraftSelection<'a>>,
}

/// A DFlash2 drafter's selection ([`crate::dflash2::DraftOutput`]): its proposals,
/// `[lanes, proposals]` u32; each position's candidates, `[lanes, proposals, candidates]` u32; and
/// a sampling lane's candidate probabilities, `[lanes, proposals, candidates]` f32; each proposal's
/// confidence, `[lanes, proposals]` f32; and the rows of its block each lane's next verify checks,
/// `[lanes]` u32.
#[derive(Clone, Copy)]
pub struct DraftSelection<'a> {
    pub tokens: &'a ProtocolObject<dyn MTLBuffer>,
    pub candidates: &'a ProtocolObject<dyn MTLBuffer>,
    pub q_probs: &'a ProtocolObject<dyn MTLBuffer>,
    pub confidence: &'a ProtocolObject<dyn MTLBuffer>,
    pub verify_rows: &'a ProtocolObject<dyn MTLBuffer>,
}

/// The rows one forward samples (its sampled rows' count): one a sequence, every row of a
/// sequence verifying drafts — the logits it leaves at the front of its output, what a metal
/// tape's runtime gates and sampled-rows grids read.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SampledRowCount(pub u32);

impl SampledRowCount {
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Non-generic view of the emitted MetalWorker for the
/// spec-decode K-step chain body. The body holds an
/// `&dyn ChainStepHandle` and calls `run_forward_step` K times to
/// encode each iter's bucket forward onto the chain encoder.
/// `logits_buf()` returns the bucket's terminal arena slot —
/// the same MTLBuffer is reused across iters, so binding it as
/// argmax's input every iter is correct.
pub trait ChainStepHandle {
    /// Encode one bucket forward dispatch onto the chain encoder, at the tokens its bucket was
    /// chosen for (the bucket is fixed across iters because the K-step decode shape doesn't
    /// change); `sampled_rows` the rows whose logits it leaves, at the front.
    fn run_forward_step(
        &self,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        num_seqs: u32,
        sampled_rows: SampledRowCount,
    ) -> Result<(), String>;

    /// The bucket's terminal arena slot (lm_head output). Stable
    /// across iters within one chain CB.
    fn logits_buf(&self) -> &ProtocolObject<dyn MTLBuffer>;

    /// Logits column count (= compiled-in `METAL_VOCAB_SIZE`).
    fn vocab(&self) -> u32;
}

/// Box for the Phase 6 chain body. Invoked once per chain
/// invocation; drives K forward dispatches via the handle and
/// encodes argmax + chain_advance dispatches between forwards.
/// All dispatches share one MTL4 compute encoder ⇒ one CB ⇒ one
/// commit ⇒ one host wait.
pub type MetalChainBody<'a> = Box<
    dyn FnOnce(
            &dyn ChainStepHandle,
            MetalRuntimeHandle<'_>,
            &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        ) -> Result<(), FollowupError>
        + 'a,
>;
