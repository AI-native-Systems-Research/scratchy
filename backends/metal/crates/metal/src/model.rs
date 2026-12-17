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
/// The erased handle to the worker's per-forward `RuntimeBindings` (input-id / position /
/// KV-cache / GDN buffers), which a [`MetalChainBody`] receives: the worker that constructs the
/// body and the emitted `forward_chain_with_encoder` that invokes it both name the concrete
/// `RuntimeBindings` and agree on the recovered type. Same object-safety / lifetime story as
/// `ForwardCtxHandle` (shared borrow).
#[derive(Clone, Copy)]
pub struct MetalRuntimeHandle<'a> {
    ptr: *const core::ffi::c_void,
    _marker: core::marker::PhantomData<&'a ()>,
}

impl<'a> MetalRuntimeHandle<'a> {
    /// Wrap a borrow of the concrete `RuntimeBindings` as the handle.
    #[inline]
    pub fn new<T>(runtime: &'a T) -> Self {
        Self {
            ptr: runtime as *const T as *const core::ffi::c_void,
            _marker: core::marker::PhantomData,
        }
    }

    /// Recover the concrete `RuntimeBindings` reference.
    ///
    /// # Safety
    /// `T` must be the exact concrete type the handle was built from with
    /// [`Self::new`] (the worker's body closure and the emitted chain caller agree on
    /// `crate::interpreter::metal::RuntimeBindings`).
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

    /// # Safety
    /// All tensors in `ctx` must be valid GPU memory; `device`
    /// must be the live device. Same invariants as each
    /// per-arch `forward`.
    unsafe fn forward(
        &self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: u64,
    ) -> OwnedTensor;

    /// Backbone-only forward (skips lm_head).
    ///
    /// # Safety
    /// Same as [`Self::forward`] — caller guarantees `ctx`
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

    /// Metal forward + caller-supplied follow-on hook chained on
    /// the forward CB's shared event. Used by the executor to
    /// fuse argmax onto the forward CB so there's no host-side
    /// sync between forward and sampling.
    ///
    /// Default impl falls back to plain `forward` and ignores the
    /// hook, for arches that haven't been re-emitted with the
    /// followup glue.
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
        num_tokens: u64,
        followup: Option<MetalForwardFollowup<'_>>,
    ) -> Result<TerminalSlot, GpuExecutionFailed>;

    /// The rotary cos/sin rows a forward at `positions` (one a token) reads in place of a
    /// position-indexed cache — an MRoPE model's, its positions then each row's own index; `None`
    /// for a model whose rope reads positions.
    fn metal_rope_rows(&self, positions: &[u32]) -> Option<Vec<u8>>;

    /// Encode a forward onto `encoder` — another model's command buffer, after that model's forward,
    /// whose outputs the context's device inputs read — rather than into a command buffer of its
    /// own. The returned [`Onto`] holds the worker the command buffer reads and writes out of the
    /// model's pool until it drops, which must wait until that command buffer is done. Callers go
    /// through [`OntoForward::begin`], which keeps the model with it.
    ///
    /// # Safety
    /// Same as [`Self::forward`].
    unsafe fn metal_forward_onto<'w>(
        &'w self,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: u64,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<Onto<'w>, String>;

    /// Encode another forward on the worker `onto` holds — one this model's
    /// [`Self::metal_forward_onto`] took — onto `encoder`, after what is on it; the outputs
    /// [`Self::metal_onto_read`] reads are then its ([`OntoForward::then`]).
    ///
    /// # Safety
    /// Same as [`Self::forward`].
    unsafe fn metal_onto_then(
        &self,
        onto: &mut Onto<'_>,
        ctx: ForwardCtxHandle<'_>,
        num_tokens: u64,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), String>;

    /// What the last forward `onto`'s worker ran — one this model's [`Self::metal_forward_onto`]
    /// took — leaves ([`OntoOutputs`]; [`OntoForward::read`]). Its buffers hold the outputs once the
    /// command buffer it was encoded onto is done.
    fn metal_onto_read<'o>(&self, onto: &'o Onto<'_>) -> OntoOutputs<'o>;

    /// Phase 6 spec-decode K-step chain entry point. Opens ONE MTL4
    /// command buffer on the pool's MTL4 queue and invokes `body`
    /// with a [`ChainStepHandle`] (callable K times to encode a
    /// forward step onto the chain encoder), the worker's
    /// `RuntimeBindings` (for runtime buffer addresses), and the
    /// live compute encoder. Caller is responsible for encoding
    /// per-iter argmax + `chain_advance` dispatches between
    /// forwards. One commit, one host wait for the whole chain.
    ///
    /// Default impl returns `NotImplemented` for arches that
    /// haven't been re-emitted with the Phase 6 glue.
    ///
    /// # Safety
    /// Same as [`Self::forward`]; additionally, `body` must not
    /// retain any references to the encoder past its return.
    unsafe fn metal_chain_with_encoder(
        &self,
        _ctx: ForwardCtxHandle<'_>,
        _device: ForwardDeviceHandle<'_>,
        _num_tokens: u64,
        _body: MetalChainBody<'_>,
    ) -> Result<(), String> {
        Err("metal_chain_with_encoder: not implemented for this arch".into())
    }
}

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

/// A Metal forward-encoder tail hook, borrowed from the caller (nothing boxes it). Invoked once,
/// on the same MTL4 compute encoder used to encode the forward, AFTER the forward dispatches and
/// BEFORE `endEncoding`. The callee can append additional dispatches (e.g. argmax sampling, an MTP
/// head's forward) so they run inside the same command buffer with one commit and one host wait.
/// Receives the MTL4 compute encoder to append dispatches onto and what the forward left
/// ([`FollowupOutputs`]).
///
/// MTL4 only.
pub type MetalForwardFollowup<'a> = &'a mut dyn FnMut(
    &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    FollowupOutputs<'_>,
) -> Result<(), String>;

/// What a forward leaves its caller: the bucket's terminal arena slot — the logits of the rows the
/// step samples, at its front, `[rows, width]` in `dtype`; a pooling encoder's hidden states —
/// held by its buffer's reference count, the arena slot the next forward on the worker overwrites.
pub struct TerminalSlot {
    pub buffer: crate::mtl4_dispatch::Buffer,
    pub rows: usize,
    pub width: usize,
    pub dtype: crate::dtype::DType,
}

impl TerminalSlot {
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
    pub hidden: &'a ProtocolObject<dyn MTLBuffer>,
    /// The rows a DFlash2 head's target captured, `[num_tokens, slots, hidden]`; `None` for a
    /// model that captures none.
    pub captured: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    /// What the forward's pool shares with its guest ([`crate::interpreter::metal::HostArena`]):
    /// the arena an MTP head's or block drafter's pool is built in, its forwards following this
    /// one's on its command buffer. The pool that ran the forward built it.
    pub hosted: &'a std::sync::Arc<crate::interpreter::metal::HostArena>,
    /// The sampled rows: the logits' row count.
    pub rows: u32,
    /// The logits' row width.
    pub vocab: u32,
}

/// The forwards a model encoded onto another model's command buffer on one worker, with the model
/// that encoded them: [`Self::begin`] encodes the first, [`Self::then`] each after it, and
/// [`Self::read`] what the last left. The worker goes back to its model's pool when this drops
/// ([`Onto`]): only a begun forward has one to give back, and it gives it back once.
pub struct OntoForward<'w> {
    model: &'w dyn MetalWeights,
    onto: Onto<'w>,
}

impl<'w> OntoForward<'w> {
    /// Encode `model`'s forward onto `encoder`, after what is on it
    /// ([`MetalWeights::metal_forward_onto`]).
    ///
    /// # Safety
    /// Same as [`MetalWeights::forward`].
    pub unsafe fn begin(
        model: &'w dyn MetalWeights,
        ctx: ForwardCtxHandle<'_>,
        device: ForwardDeviceHandle<'_>,
        num_tokens: u64,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<Self, String> {
        // SAFETY: the caller's.
        let onto = unsafe { model.metal_forward_onto(ctx, device, num_tokens, encoder) }?;
        Ok(Self { model, onto })
    }

    /// Encode another of the model's forwards on the same worker onto `encoder`, after what is on
    /// it ([`MetalWeights::metal_onto_then`]).
    ///
    /// # Safety
    /// Same as [`MetalWeights::forward`].
    pub unsafe fn then(
        &mut self,
        ctx: ForwardCtxHandle<'_>,
        num_tokens: u64,
        encoder: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    ) -> Result<(), String> {
        // SAFETY: the caller's.
        unsafe { (self.model).metal_onto_then(&mut self.onto, ctx, num_tokens, encoder) }
    }

    /// What the last forward left ([`MetalWeights::metal_onto_read`]).
    pub fn read(&self) -> OntoOutputs<'_> {
        self.model.metal_onto_read(&self.onto)
    }
}

/// What the last forward an [`OntoForward`] encoded onto another model's command buffer leaves, in
/// its worker's buffers: read once that command buffer is done.
#[derive(Clone, Copy)]
pub struct OntoOutputs<'a> {
    /// The final (post-norm) hidden states, `[num_tokens, hidden]` (the bucket's backbone slot).
    pub hidden: &'a ProtocolObject<dyn MTLBuffer>,
    /// The lm_head output (the bucket's terminal arena slot): the logits of the rows the forward
    /// sampled, at its front, `vocab` wide.
    pub logits: &'a ProtocolObject<dyn MTLBuffer>,
    /// The logits' row width.
    pub vocab: u32,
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
        ) -> Result<(), String>
        + 'a,
>;
