// SPDX-License-Identifier: Apache-2.0
//! The kernels a model runs outside its tape — greedy argmax, the grammar mask and the sampler on
//! the logits its forward leaves, the spec-decode chain advance, and a multi-token-prediction
//! head's chain between its passes — baked like the tape's kernels ([`crate::aot::bake`]) with the
//! model's logits width, dtype, KV block size and hidden width compiled in. The `#[forward]` macro emits one [`OffTapeKernels`] per model
//! (`ScratchyWeights::metal_off_tape`); the worker builds
//! [`ArgmaxKernels`](crate::argmax::ArgmaxKernels),
//! [`GrammarMaskKernels`](crate::grammar_mask::GrammarMaskKernels),
//! [`SamplerKernels`](crate::sampling::SamplerKernels),
//! [`ChainAdvanceKernel`](crate::chain_advance::ChainAdvanceKernel),
//! [`MtpChainKernel`](crate::mtp_chain::MtpChainKernel) and
//! [`SelectRowsKernel`](crate::select_rows::SelectRowsKernel) from it.

use objc2_foundation::NSString;
use objc2_metal::{MTLDevice as _, MTLLibrary as _};

use crate::kernel_bindings as kb;
use crate::sampling::{CastDtype, SamplerStage};
use crate::shader_cache::{ComputePipelineState, Device, Library, load_baked_library};
use crate::specialized_pipeline_cache::{ConstantValue, PipelineKey};
use crate::stream::MetalStreamError;
use crate::tape::ids::{
    BitsetWords, BlockSize, KDimI32, LogitsWidth, MDimI32, NDimI32, PackedBits, PackedGroupSize,
};
use crate::tape::kernel_constants::{
    ArgmaxConstants, ChainAdvanceConstants, CodesLayout, DraftAcceptConstants,
    GrammarMaskConstants, LogprobsConstants, MtpChainConstants, PackedQmvConstants,
    PackedQmvWideConstants, TargetSamplingConstants,
};
use crate::tape::lowered::{BakedKernel, MetalDtype};
use crate::tape::quantized::{
    DequantDtype, QmvKernel, ScaleDtype, pick_qmv_kernel, pick_qmv_kernel_wide,
    qmv_kernel_static_name,
};

/// A multi-token-prediction head drafting over the first `prefix` token ids of its target's
/// vocabulary, whose lm_head's `rows` rows past them are `hidden` wide: `bits`-bit MLX-affine
/// codes, a `scale`-typed scale and bias a `group` columns. A pass's lm_head reads at most
/// `verify_rows` rows: the head's `spec_verify_rows`, the rows a step's verify holds, which bound
/// its drafting rows (`DraftBudget`). A step drafts over the whole vocabulary while one of its
/// drafting replies has a token past the prefix among its last `window` (`spec_wide_window`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocabSuffix {
    pub prefix: u32,
    pub rows: u32,
    pub hidden: u32,
    pub bits: PackedBits,
    pub group: PackedGroupSize,
    pub scale: ScaleDtype,
    pub verify_rows: u32,
    pub window: u32,
}

impl VocabSuffix {
    /// The matvec of `m` rows (`1..=verify_rows`) over the suffix.
    pub fn qmv_kernel(self, m: u32) -> QmvKernel {
        match m {
            1 => pick_qmv_kernel(self.rows, self.hidden, self.bits.get()),
            _ => pick_qmv_kernel_wide(self.rows, self.hidden, self.bits.get(), m, true),
        }
    }

    /// The bytes of one lm_head row of its codes, and of its scales (and biases).
    pub fn row_bytes(self) -> (usize, usize) {
        let codes = self.hidden as usize * self.bits.get() as usize / 8;
        let scales = (self.hidden / self.group.get()) as usize * self.scale.as_dtype().size_bytes();
        (codes, scales)
    }

    /// The keys of its kernels for `dtype` activations: a matvec for each row count and way of
    /// reading codes, and the argmax across the prefix's logits and the suffix's.
    pub fn kernel_keys(self, dtype: MetalDtype) -> SuffixKernels<Uniform<PipelineKey>> {
        let (dequant, argmax_split) = match dtype {
            MetalDtype::F16 => (DequantDtype::F16, "argmax_split_f16"),
            MetalDtype::Bf16 => (DequantDtype::Bf16, "argmax_split_bf16"),
        };
        let rows = |codes| {
            (1..=self.verify_rows)
                .map(|m| self.qmv_key(dequant, codes, m))
                .collect()
        };
        SuffixKernels {
            suffix: self,
            qmv: ByCodes {
                as_written: rows(CodesLayout::AsWritten),
                offset8: rows(CodesLayout::Offset8),
            },
            argmax: PipelineKey::new(
                "argmax",
                argmax_split,
                vec![
                    ConstantValue::uint(0, self.prefix),
                    ConstantValue::uint(1, self.rows),
                ],
            ),
        }
    }

    /// Its key, `dtype` activations, its codes read as `codes`.
    fn qmv_key(self, dtype: DequantDtype, codes: CodesLayout, m: u32) -> PipelineKey {
        let kernel = self.qmv_kernel(m);
        let name = qmv_kernel_static_name(kernel, dtype, self.scale, self.bits, self.group);
        let (k, n) = (KDimI32(self.hidden as i32), NDimI32(self.rows as i32));
        let constants: Vec<ConstantValue> = match kernel {
            QmvKernel::Wide { .. } => PackedQmvWideConstants {
                k,
                n,
                m: MDimI32(m as i32),
                codes,
            }
            .into(),
            _ => PackedQmvConstants { k, n, codes }.into(),
        };
        PipelineKey::new("quantized_qmv", name, constants)
    }
}

/// One of each way a device's kernels read MLX-affine codes ([`CodesLayout`]).
#[derive(Clone, Copy)]
pub struct ByCodes<T> {
    pub as_written: T,
    pub offset8: T,
}

impl<T> ByCodes<T> {
    /// The kernels reading codes stored as `codes`. A vocabulary suffix reads rows past its
    /// head's prefix, which planes regroup across: its kernels read the lm_head as the device
    /// stores 4-bit codes (`MetalAllocator::codes_layout`), never planes — the target's lm_head
    /// is one of its as-stored sources, which its vote never lowers as planes (`codes_for`).
    pub fn get(&self, codes: CodesLayout) -> &T {
        match codes {
            CodesLayout::AsWritten => &self.as_written,
            CodesLayout::Offset8 => &self.offset8,
            CodesLayout::Planes { .. } => {
                unreachable!("a vocabulary suffix's codes are never stored planes")
            }
        }
    }

    fn map<U>(self, mut f: impl FnMut(T) -> U) -> ByCodes<U> {
        ByCodes {
            as_written: f(self.as_written),
            offset8: f(self.offset8),
        }
    }
}

/// A kind of kernel the host dispatches through an argument table of its own: the shader it is
/// in, every symbol the bake compiles it under, and — a kernel whose binding slots depend on a
/// function constant — that constant's slot and whether this kind of it has it set. `build.rs`
/// generates one per tabled kernel from its `.metal` source ([`crate::kernel_bindings`]).
pub trait TabledKernel: 'static {
    const SHADER: &'static str;
    const SYMBOLS: &'static [&'static str];
    const WHEN: Option<(u16, bool)>;
}

/// A [`TabledKernel`] whose signature declares `N` binding slots: generated beside it, the one
/// `N` it has, so a pipeline of it ([`OffTapePipeline::new`]) is of `N`.
pub trait Tabled<const N: usize>: TabledKernel {}

/// A baked kernel of kind `M`: made only by [`Self::new`], which holds the kernel to `M`'s shader,
/// symbols and constant. In a `static` (where the `#[forward]` macro types a model's kernels) a
/// kernel of another kind fails the build:
///
/// ```compile_fail
/// use scratchy_target_metal::kernel_bindings::Argmax;
/// use scratchy_target_metal::off_tape::Baked;
/// use scratchy_target_metal::tape::lowered::{BakedDictionary, BakedKernel, BakedMetallib};
/// static DICTIONARY: BakedDictionary = BakedDictionary::new(&[]);
/// static METALLIB: BakedMetallib = BakedMetallib { frame: &[], dictionary: &DICTIONARY, len: 0 };
/// // The dual-write argmax (4 slots), typed as the argmax (3).
/// static ARGMAX: Baked<Argmax> = Baked::new(BakedKernel {
///     library: "argmax",
///     function: "argmax_f16_dual_write",
///     constants: &[],
///     metallib: &METALLIB,
///     entry: "",
/// });
/// ```
///
/// where the kernel of its kind builds:
///
/// ```no_run
/// use scratchy_target_metal::kernel_bindings::Argmax;
/// use scratchy_target_metal::off_tape::Baked;
/// use scratchy_target_metal::tape::lowered::{BakedDictionary, BakedKernel, BakedMetallib};
/// static DICTIONARY: BakedDictionary = BakedDictionary::new(&[]);
/// static METALLIB: BakedMetallib = BakedMetallib { frame: &[], dictionary: &DICTIONARY, len: 0 };
/// static ARGMAX: Baked<Argmax> = Baked::new(BakedKernel {
///     library: "argmax",
///     function: "argmax_f16",
///     constants: &[],
///     metallib: &METALLIB,
///     entry: "",
/// });
/// ```
#[derive(Clone, Copy)]
pub struct Baked<M> {
    kernel: BakedKernel,
    _kind: std::marker::PhantomData<M>,
}

const fn str_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

impl<M: TabledKernel> Baked<M> {
    /// `kernel` as a kernel of kind `M`: one of `M`'s symbols in `M`'s shader, baked with `M`'s
    /// constant set as `M` has it. The `#[forward]` macro types each of a model's off-tape kernels
    /// in its `static` ([`OffTapeKernels`]), so a kernel of another kind fails the build there.
    pub const fn new(kernel: BakedKernel) -> Self {
        assert!(
            str_eq(kernel.library, M::SHADER),
            "a baked kernel typed as a kind of another shader's"
        );
        let mut i = 0;
        while i < M::SYMBOLS.len() && !str_eq(kernel.function, M::SYMBOLS[i]) {
            i += 1;
        }
        assert!(
            i < M::SYMBOLS.len(),
            "a baked kernel typed as a kind it is no instantiation of"
        );
        if let Some((slot, set)) = M::WHEN {
            let (mut i, mut bits) = (0, 0);
            while i < kernel.constants.len() {
                if kernel.constants[i].index == slot {
                    bits = kernel.constants[i].bits;
                }
                i += 1;
            }
            assert!(
                (bits != 0) == set,
                "a baked kernel typed as the kind of its constant it was not baked with"
            );
        }
        Self {
            kernel,
            _kind: std::marker::PhantomData,
        }
    }
}

impl<M> std::ops::Deref for Baked<M> {
    type Target = BakedKernel;
    fn deref(&self) -> &BakedKernel {
        &self.kernel
    }
}

/// What an off-tape kernel of kind `M` is in each form [`OffTape`] takes: its key at expansion
/// ([`Uniform`]), its [`Baked`] kernel in the binary ([`Binary`]); `List<M>` a list of them.
pub trait Form {
    type Of<M: TabledKernel>;
    type List<M: TabledKernel>;
}

/// Every kernel as one `K`, whatever its kind: its key at expansion, the tokens naming its baked
/// static in the compiler.
pub struct Uniform<K>(std::marker::PhantomData<K>);

impl<K> Form for Uniform<K> {
    type Of<M: TabledKernel> = K;
    type List<M: TabledKernel> = Vec<K>;
}

/// Every kernel baked and typed by its kind, as the binary holds it.
pub struct Binary;

impl Form for Binary {
    type Of<M: TabledKernel> = Baked<M>;
    type List<M: TabledKernel> = &'static [Baked<M>];
}

/// A [`VocabSuffix`] head's kernels past its prefix: the matvec of a pass's `m` rows over the
/// suffix at `qmv.get(codes)[m - 1]` — its codes read as the device reads them, `verify_rows`
/// of them — and the argmax across the prefix's logits and the suffix's.
pub struct SuffixKernels<F: Form> {
    pub suffix: VocabSuffix,
    pub qmv: ByCodes<F::List<kb::SuffixQmv>>,
    pub argmax: F::Of<kb::ArgmaxSplit>,
}

/// The sampler's stages, in dispatch order: its finalize of kind `Finalize` (with its telemetry
/// spill compiled in or not).
pub struct SamplerStages<F: Form, Finalize: TabledKernel> {
    pub softmax_reduce: F::Of<kb::SampleSoftmaxReduce>,
    pub softmax_materialize: F::Of<kb::SampleSoftmaxMaterialize>,
    /// Descent rounds 1 and 2.
    pub descent: [F::Of<kb::SampleDescentRound>; 2],
    pub count_compact: F::Of<kb::SampleCountCompact>,
    pub finalize: F::Of<Finalize>,
}

/// The sampler's finalize as this build dispatches it: with the telemetry spill under
/// `sampler-telemetry`.
#[cfg(not(feature = "sampler-telemetry"))]
pub type SamplerFinalize = kb::SampleFinalize;
#[cfg(feature = "sampler-telemetry")]
pub type SamplerFinalize = kb::SampleFinalizeSamplerTelemetry;

impl<Finalize: TabledKernel> SamplerStages<Uniform<PipelineKey>, Finalize> {
    /// The keys of the stages for logits `vocab` wide, cast from `cast`, the stages that spill
    /// telemetry compiled with it or not.
    pub fn keys(vocab: LogitsWidth, cast: CastDtype, telemetry: bool) -> Self {
        let key = |s: SamplerStage| s.key(vocab, cast, telemetry);
        Self {
            softmax_reduce: key(SamplerStage::SoftmaxReduce),
            softmax_materialize: key(SamplerStage::SoftmaxMaterialize),
            descent: [
                key(SamplerStage::DescentRound1),
                key(SamplerStage::DescentRound2),
            ],
            count_compact: key(SamplerStage::CountCompact),
            finalize: key(SamplerStage::Finalize),
        }
    }
}

impl<K, Finalize: TabledKernel> SamplerStages<Uniform<K>, Finalize> {
    pub fn map<U>(self, mut f: impl FnMut(K) -> U) -> SamplerStages<Uniform<U>, Finalize> {
        SamplerStages {
            softmax_reduce: f(self.softmax_reduce),
            softmax_materialize: f(self.softmax_materialize),
            descent: self.descent.map(&mut f),
            count_compact: f(self.count_compact),
            finalize: f(self.finalize),
        }
    }
}

#[cfg(test)]
impl<Finalize: TabledKernel> SamplerStages<Uniform<BakedKernel>, Finalize> {
    /// Each stage's baked kernel typed by its kind ([`Baked::new`]): a kernel baked at run time
    /// (`crate::aot::baked_kernels`), as the tests bake theirs.
    pub fn typed(self) -> SamplerStages<Binary, Finalize> {
        SamplerStages {
            softmax_reduce: Baked::new(self.softmax_reduce),
            softmax_materialize: Baked::new(self.softmax_materialize),
            descent: self.descent.map(Baked::new),
            count_compact: Baked::new(self.count_compact),
            finalize: Baked::new(self.finalize),
        }
    }
}

/// One model's off-tape kernels: each a [`PipelineKey`] at expansion, a [`Baked`] kernel of its
/// kind in the binary ([`Form`]).
pub struct OffTape<F: Form> {
    /// Logits per row, compiled into every kernel below.
    pub vocab: LogitsWidth,
    pub argmax: F::Of<kb::Argmax>,
    pub argmax_dual_write: F::Of<kb::ArgmaxDualWrite>,
    /// The OpenAI logprobs of emitted tokens ([`crate::logprobs`]).
    pub logprobs: F::Of<kb::LogprobsTopk>,
    pub grammar_mask: F::Of<kb::GrammarMask>,
    /// The sampler's stages, its finalize without the telemetry spill and with it; the
    /// `sampler-telemetry` feature picks one ([`OffTapeKernels::sampler`]).
    pub sampler: SamplerStages<F, kb::SampleFinalize>,
    pub sampler_telemetry: SamplerStages<F, kb::SampleFinalizeSamplerTelemetry>,
    /// The spec-decode chain advance, the model's KV block size compiled in.
    pub chain_advance: F::Of<kb::ChainAdvance>,
    /// A multi-token-prediction head's chain between its passes; `None` for any other model.
    pub mtp_chain: Option<F::Of<kb::MtpChain>>,
    /// A drafting model's pick of a step's inputs by the step before it; `None` for any other.
    pub select_rows: Option<F::Of<kb::SelectRows>>,
    /// A multi-token-prediction head drafting over a prefix of its target's vocabulary: its
    /// kernels past the prefix; `None` for any other model.
    pub vocab_suffix: Option<SuffixKernels<F>>,
    /// A DFlash2 drafter's acceptance of its target's verify and its pick of its next block's
    /// inputs ([`crate::dflash2::DraftAcceptKernel`]); `None` for any other model.
    pub dflash2_accept: Option<F::Of<kb::Dflash2Accept>>,
    /// The target policy over a DFlash2 cycle's sampled verify rows
    /// ([`crate::dflash2::TargetSamplingKernels`]); `None` for a model no such drafter drafts for.
    pub dflash2_sampling: Option<TargetSampling<F>>,
}

/// A model's part in a DFlash2 cycle: the drafter, which accepts its target's verify; the target,
/// whose policy draws a sampled lane's verify rows over the drafter's block of `block_rows`; or
/// none.
#[derive(Clone, Copy, Debug)]
pub enum Dflash2Role {
    None,
    Drafter(DraftAcceptConstants),
    Target { block_rows: u32 },
}

/// The stages of a DFlash2 cycle's target policy: a row's mass, its distribution's end, its draw.
pub struct TargetSampling<F: Form> {
    pub mass: F::Of<kb::Dflash2SampleMass>,
    pub search: F::Of<kb::Dflash2SampleSearch>,
    pub draw: F::Of<kb::Dflash2SampleDraw>,
}

pub type OffTapeKernels = OffTape<Binary>;

impl OffTape<Uniform<PipelineKey>> {
    /// The keys of the off-tape kernels reading logits `vocab` wide, of activation `dtype`, over a
    /// KV cache paged in blocks of `block_size`; `head`: a multi-token-prediction head's chain;
    /// `drafts`: the model drafts; `vocab_suffix`: a head drafting over a prefix of its target's
    /// vocabulary, the rest of it; `dflash2`: the model's part in a DFlash2 cycle.
    pub fn keys(
        vocab: LogitsWidth,
        dtype: MetalDtype,
        block_size: BlockSize,
        head: Option<MtpChainConstants>,
        drafts: bool,
        vocab_suffix: Option<VocabSuffix>,
        dflash2: Dflash2Role,
    ) -> Self {
        let (accept, block_rows) = match dflash2 {
            Dflash2Role::None => (None, None),
            Dflash2Role::Drafter(accept) => (Some(accept), None),
            Dflash2Role::Target { block_rows } => (None, Some(block_rows)),
        };
        let (argmax, dual_write, logprobs, grammar_mask, cast) = match dtype {
            MetalDtype::F16 => (
                "argmax_f16",
                "argmax_f16_dual_write",
                "logprobs_topk_f16",
                "grammar_mask_f16",
                CastDtype::F16,
            ),
            MetalDtype::Bf16 => (
                "argmax_bf16",
                "argmax_bf16_dual_write",
                "logprobs_topk_bf16",
                "grammar_mask_bf16",
                CastDtype::Bf16,
            ),
        };
        let vocab_suffix = vocab_suffix.map(|suffix| {
            assert_eq!(
                suffix.prefix,
                vocab.get(),
                "a head drafting over a prefix of its target's vocabulary reads logits that wide"
            );
            suffix.kernel_keys(dtype)
        });
        let argmax_key = |f| PipelineKey::new("argmax", f, ArgmaxConstants { vocab }.into());
        let words_per_row = BitsetWords(crate::grammar_mask::words_per_row(vocab.get()));
        let grammar = GrammarMaskConstants {
            vocab,
            words_per_row,
        };
        Self {
            vocab,
            argmax: argmax_key(argmax),
            argmax_dual_write: argmax_key(dual_write),
            logprobs: PipelineKey::new("logprobs", logprobs, LogprobsConstants { vocab }.into()),
            grammar_mask: PipelineKey::new("grammar_mask", grammar_mask, grammar.into()),
            sampler: SamplerStages::keys(vocab, cast, false),
            sampler_telemetry: SamplerStages::keys(vocab, cast, true),
            chain_advance: PipelineKey::new(
                "chain_advance",
                "chain_advance",
                ChainAdvanceConstants { block_size }.into(),
            ),
            mtp_chain: head.map(|c| PipelineKey::new("mtp_chain", "mtp_chain", c.into())),
            select_rows: drafts.then(|| PipelineKey::new("select_rows", "select_rows", Vec::new())),
            vocab_suffix,
            dflash2_accept: accept
                .map(|c| PipelineKey::new("dflash2_accept", "dflash2_accept", c.into())),
            dflash2_sampling: block_rows.map(|rows| {
                let key = |f16, bf16| {
                    let symbol = match dtype {
                        MetalDtype::F16 => f16,
                        _ => bf16,
                    };
                    let constants = TargetSamplingConstants { vocab, rows };
                    PipelineKey::new("dflash2_target_sampling", symbol, constants.into())
                };
                TargetSampling {
                    mass: key("dflash2_sample_mass_f16", "dflash2_sample_mass_bf16"),
                    search: key("dflash2_sample_search_f16", "dflash2_sample_search_bf16"),
                    draw: key("dflash2_sample_draw_f16", "dflash2_sample_draw_bf16"),
                }
            }),
        }
    }
}

impl<K> OffTape<Uniform<K>> {
    pub fn map<U>(self, mut f: impl FnMut(K) -> U) -> OffTape<Uniform<U>> {
        OffTape {
            vocab: self.vocab,
            argmax: f(self.argmax),
            argmax_dual_write: f(self.argmax_dual_write),
            logprobs: f(self.logprobs),
            grammar_mask: f(self.grammar_mask),
            sampler: self.sampler.map(&mut f),
            sampler_telemetry: self.sampler_telemetry.map(&mut f),
            chain_advance: f(self.chain_advance),
            mtp_chain: self.mtp_chain.map(&mut f),
            select_rows: self.select_rows.map(&mut f),
            vocab_suffix: self.vocab_suffix.map(|s| SuffixKernels {
                suffix: s.suffix,
                qmv: s.qmv.map(|rows| rows.into_iter().map(&mut f).collect()),
                argmax: f(s.argmax),
            }),
            dflash2_accept: self.dflash2_accept.map(&mut f),
            dflash2_sampling: self.dflash2_sampling.map(|s| TargetSampling {
                mass: f(s.mass),
                search: f(s.search),
                draw: f(s.draw),
            }),
        }
    }
}

impl OffTapeKernels {
    /// The off-tape kernels `ScratchyWeights::metal_off_tape` hands out (typed there as `Any`:
    /// the trait cannot name this crate).
    pub fn of(
        baked: &'static (dyn std::any::Any + Send + Sync),
    ) -> Result<&'static Self, MetalStreamError> {
        baked
            .downcast_ref()
            .ok_or(MetalStreamError::NotOffTapeKernels)
    }

    /// The sampler stages this build dispatches: with the telemetry spill under
    /// `sampler-telemetry`.
    #[cfg(not(feature = "sampler-telemetry"))]
    pub fn sampler(&self) -> &SamplerStages<Binary, SamplerFinalize> {
        &self.sampler
    }

    /// The sampler stages this build dispatches: with the telemetry spill under
    /// `sampler-telemetry`.
    #[cfg(feature = "sampler-telemetry")]
    pub fn sampler(&self) -> &SamplerStages<Binary, SamplerFinalize> {
        &self.sampler_telemetry
    }
}

/// A baked kernel's pipeline, held with the library it was built from, of a kernel whose
/// signature declares `N` binding slots: `N` is its kind's ([`Self::new`] takes only a
/// [`Baked`] kernel of a kind [`Tabled<N>`]), and it is dispatched only through a
/// [`StepTable<N>`](crate::mtl4_dispatch::StepTable) bound with `N` addresses.
#[derive(Clone, Debug)]
pub struct OffTapePipeline<const N: usize> {
    pipeline: ComputePipelineState,
    _library: Library,
}

impl<const N: usize> OffTapePipeline<N> {
    /// The pipeline of `kernel`, a kernel of a kind whose signature declares `N` slots: a
    /// pipeline of another count does not build.
    ///
    /// ```compile_fail
    /// use scratchy_target_metal::kernel_bindings::{ARGMAX, ArgmaxDualWrite};
    /// use scratchy_target_metal::off_tape::{Baked, OffTapePipeline};
    /// use scratchy_target_metal::shader_cache::Device;
    /// // The dual-write argmax (4 slots) as a pipeline of the argmax's 3.
    /// fn pipeline(device: &Device, kernel: &Baked<ArgmaxDualWrite>) -> OffTapePipeline<ARGMAX> {
    ///     OffTapePipeline::new(device, kernel).unwrap()
    /// }
    /// ```
    ///
    /// ```no_run
    /// use scratchy_target_metal::kernel_bindings::{ARGMAX_DUAL_WRITE, ArgmaxDualWrite};
    /// use scratchy_target_metal::off_tape::{Baked, OffTapePipeline};
    /// use scratchy_target_metal::shader_cache::Device;
    /// fn pipeline(
    ///     device: &Device,
    ///     kernel: &Baked<ArgmaxDualWrite>,
    /// ) -> OffTapePipeline<ARGMAX_DUAL_WRITE> {
    ///     OffTapePipeline::new(device, kernel).unwrap()
    /// }
    /// ```
    pub fn new<M: Tabled<N>>(device: &Device, kernel: &Baked<M>) -> Result<Self, MetalStreamError> {
        let name = format!("{}.{}", kernel.library, kernel.function);
        let fail =
            |what: &str| MetalStreamError::ShaderCompilationFailed(format!("{name}: {what}"));
        let library = load_baked_library(device, kernel.metallib).map_err(|e| fail(&e))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(kernel.entry))
            .ok_or_else(|| fail("function missing"))?;
        let turn = crate::specialized_pipeline_cache::pipeline_build_turn();
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| fail(&format!("pipeline: {e:?}")))?;
        drop(turn);
        Ok(Self {
            pipeline,
            _library: library,
        })
    }
}

impl<const N: usize> std::ops::Deref for OffTapePipeline<N> {
    type Target = ComputePipelineState;
    fn deref(&self) -> &ComputePipelineState {
        &self.pipeline
    }
}
