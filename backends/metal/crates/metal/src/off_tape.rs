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
//! [`MtpChainKernel`](crate::mtp_chain::MtpChainKernel) and the pool's `select_rows` from it.

use objc2_foundation::NSString;
use objc2_metal::{MTLDevice as _, MTLLibrary as _};

use crate::kernel_bindings::{self as kb, sym};
use crate::sampling::CastDtype;
use crate::shader_cache::{ComputePipelineState, Device, Library, load_baked_library};
use crate::specialized_pipeline_cache::{ConstantValue, PipelineKey};
use crate::stream::MetalStreamError;
use crate::tape::ids::{
    BitsetWords, BlockSize, KDimI32, LogitsWidth, MDimI32, NDimI32, PackedBits, PackedGroupSize,
};
use crate::tape::kernel_constants::{
    ArgmaxConstants, ChainAdvanceConstants, CodesLayout, DraftAcceptConstants,
    GrammarMaskConstants, LogprobsConstants, MtpChainConstants, PackedQmvConstants,
    PackedQmvWideConstants, SamplerConstants, TargetSamplingConstants,
};
use crate::tape::lowered::{BakedMetallib, BakedNamespace, MetalDtype};
use crate::tape::quantized::{
    DequantDtype, QmvKernel, QmvSymbol, ScaleDtype, pick_qmv_kernel, pick_qmv_kernel_wide,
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
    pub fn kernel_keys(self, dtype: MetalDtype) -> SuffixKernels<Keys> {
        let (dequant, argmax_split) = match dtype {
            MetalDtype::F16 => (DequantDtype::F16, sym::ArgmaxSplit::ARGMAX_SPLIT_F16),
            MetalDtype::Bf16 => (DequantDtype::Bf16, sym::ArgmaxSplit::ARGMAX_SPLIT_BF16),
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
            argmax: Key {
                symbol: argmax_split,
                constants: vec![
                    ConstantValue::uint(0, self.prefix),
                    ConstantValue::uint(1, self.rows),
                ],
            },
        }
    }

    /// Its key, `dtype` activations, its codes read as `codes`.
    fn qmv_key(self, dtype: DequantDtype, codes: CodesLayout, m: u32) -> Key<kb::SuffixQmv> {
        let kernel = self.qmv_kernel(m);
        let symbol = QmvSymbol {
            kernel,
            dtype,
            scale: self.scale,
            bits: self.bits,
            group: self.group,
        };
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
        Key { symbol, constants }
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
/// in, the type of the symbols the bake compiles it under, and — a kernel whose binding slots
/// depend on a function constant — that constant's slot and whether this kind of it has it set.
/// `build.rs` generates one per tabled kernel from its `.metal` source ([`crate::kernel_bindings`]).
pub trait TabledKernel: 'static {
    const SHADER: &'static str;
    type Symbol: Symbol;
    const WHEN: Option<(u16, bool)>;
}

/// A symbol a kind of kernel is baked under: a type whose values are that kind's symbols alone
/// (`kernel_bindings::sym`), so a kernel named by one is of its kind.
pub trait Symbol: Copy + std::fmt::Debug + Send + Sync + 'static {
    /// Its name in its shader.
    fn name(self) -> &'static str;
    /// It as a Rust expression, as the `#[forward]` macro spells it in a model's `static`.
    fn path(self) -> String;
}

/// A [`TabledKernel`] whose signature declares `N` binding slots: generated beside it, the one
/// `N` it has, so a pipeline of it ([`OffTapePipeline::new`]) is of `N`.
pub trait Tabled<const N: usize>: TabledKernel {}

/// A baked kernel of kind `M`: one of `M`'s symbols ([`TabledKernel::Symbol`]) in `M`'s shader, in
/// the namespace of the metallib its bake compiled it in. Its function is its symbol's, so a
/// kernel of another kind is no `Baked<M>`: in a `static` (where the `#[forward]` macro types a
/// model's kernels) it fails the build.
///
/// ```compile_fail,E0308
/// use scratchy_target_metal::kernel_bindings::{Argmax, sym};
/// use scratchy_target_metal::off_tape::Baked;
/// use scratchy_target_metal::tape::lowered::{BakedDictionary, BakedMetallib, BakedNamespace};
/// static DICTIONARY: BakedDictionary = BakedDictionary::new(&[]);
/// static METALLIB: BakedMetallib = BakedMetallib { frame: &[], dictionary: &DICTIONARY, len: 0 };
/// // The dual-write argmax (4 slots), typed as the argmax (3).
/// static ARGMAX: Baked<Argmax> =
///     Baked::new(sym::ArgmaxDualWrite::ARGMAX_F16_DUAL_WRITE, &METALLIB, BakedNamespace::of::<0>());
/// ```
///
/// where the kernel of its kind builds:
///
/// ```no_run
/// use scratchy_target_metal::kernel_bindings::{Argmax, sym};
/// use scratchy_target_metal::off_tape::Baked;
/// use scratchy_target_metal::tape::lowered::{BakedDictionary, BakedMetallib, BakedNamespace};
/// static DICTIONARY: BakedDictionary = BakedDictionary::new(&[]);
/// static METALLIB: BakedMetallib = BakedMetallib { frame: &[], dictionary: &DICTIONARY, len: 0 };
/// static ARGMAX: Baked<Argmax> =
///     Baked::new(sym::Argmax::ARGMAX_F16, &METALLIB, BakedNamespace::of::<0>());
/// ```
pub struct Baked<M: TabledKernel> {
    symbol: M::Symbol,
    metallib: &'static BakedMetallib,
    namespace: BakedNamespace,
}

impl<M: TabledKernel> Clone for Baked<M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M: TabledKernel> Copy for Baked<M> {}

impl<M: TabledKernel> Baked<M> {
    /// The kernel of `M`'s `symbol` its bake compiled in `namespace` of `metallib`: the `#[forward]`
    /// macro makes each of a model's off-tape kernels so in its `static` ([`OffTapeKernels`]),
    /// from the key it baked ([`Key`]).
    pub const fn new(
        symbol: M::Symbol,
        metallib: &'static BakedMetallib,
        namespace: BakedNamespace,
    ) -> Self {
        Self {
            symbol,
            metallib,
            namespace,
        }
    }

    /// Its function in its shader.
    pub fn function(&self) -> &'static str {
        self.symbol.name()
    }

    /// The metallib its bake compiled it in.
    pub fn metallib(&self) -> &'static BakedMetallib {
        self.metallib
    }

    /// Its function's name in its metallib.
    pub fn entry(&self) -> String {
        self.namespace.entry(self.function())
    }
}

/// A kernel of kind `M` to bake: one of its symbols, and the constants it is baked with.
pub struct Key<M: TabledKernel> {
    pub symbol: M::Symbol,
    pub constants: Vec<ConstantValue>,
}

impl<M: TabledKernel> Key<M> {
    /// The key the bake compiles it under.
    pub fn pipeline_key(&self) -> PipelineKey {
        PipelineKey::new(M::SHADER, self.symbol.name(), self.constants.clone())
    }

    /// Its kernel baked now ([`crate::aot::baked_kernels`]), as kernel tests bake theirs.
    pub fn bake(&self) -> Baked<M> {
        let kernel = crate::aot::baked_kernels(&[self.pipeline_key()])[0];
        Baked::new(self.symbol, kernel.metallib, kernel.namespace)
    }
}

/// What one pass over a model's off-tape [`Key`]s makes of each, whatever its kind.
pub trait EachKey {
    type Out;
    fn key<M: TabledKernel>(&mut self, key: Key<M>) -> Self::Out;
}

/// What an off-tape kernel of kind `M` is in each form [`OffTape`] takes: its key at expansion
/// ([`Keys`]), its [`Baked`] kernel in the binary ([`Binary`]), one `K` whatever its kind
/// ([`Uniform`]); `List<M>` a list of them.
pub trait Form {
    type Of<M: TabledKernel>;
    type List<M: TabledKernel>;
}

/// Every kernel as its [`Key`], typed by its kind.
pub struct Keys;

impl Form for Keys {
    type Of<M: TabledKernel> = Key<M>;
    type List<M: TabledKernel> = Vec<Key<M>>;
}

/// Every kernel as one `K`, whatever its kind: the tokens naming its baked kernel in the compiler.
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

impl<Finalize: TabledKernel<Symbol = sym::SampleFinalize>> SamplerStages<Keys, Finalize> {
    /// The keys of the stages for logits `vocab` wide, cast from `cast`: the stages that spill
    /// telemetry compiled with it as `Finalize` has its constant set.
    pub fn keys(vocab: LogitsWidth, cast: CastDtype) -> Self {
        let telemetry = Finalize::WHEN.is_some_and(|(_, set)| set);
        let constants = |spills: bool| {
            let telemetry = spills.then_some(telemetry);
            SamplerConstants { vocab, telemetry }.into()
        };
        let reduce = match cast {
            CastDtype::F16 => sym::SampleSoftmaxReduce::SAMPLE_SOFTMAX_REDUCE_F16,
            CastDtype::Bf16 => sym::SampleSoftmaxReduce::SAMPLE_SOFTMAX_REDUCE_BF16,
            CastDtype::F32 => sym::SampleSoftmaxReduce::SAMPLE_SOFTMAX_REDUCE_F32,
        };
        let round = |symbol| Key {
            symbol,
            constants: constants(false),
        };
        Self {
            softmax_reduce: Key {
                symbol: reduce,
                constants: constants(false),
            },
            softmax_materialize: Key {
                symbol: sym::SampleSoftmaxMaterialize::SAMPLE_SOFTMAX_MATERIALIZE,
                constants: constants(true),
            },
            descent: [
                round(sym::SampleDescentRound::SAMPLE_DESCENT_ROUND_1),
                round(sym::SampleDescentRound::SAMPLE_DESCENT_ROUND_2),
            ],
            count_compact: Key {
                symbol: sym::SampleCountCompact::SAMPLE_COUNT_COMPACT,
                constants: constants(false),
            },
            finalize: Key {
                symbol: sym::SampleFinalize::SAMPLE_FINALIZE,
                constants: constants(true),
            },
        }
    }
}

impl<Finalize: TabledKernel> SamplerStages<Keys, Finalize> {
    pub fn map<E: EachKey>(self, f: &mut E) -> SamplerStages<Uniform<E::Out>, Finalize> {
        let [round1, round2] = self.descent;
        SamplerStages {
            softmax_reduce: f.key(self.softmax_reduce),
            softmax_materialize: f.key(self.softmax_materialize),
            descent: [f.key(round1), f.key(round2)],
            count_compact: f.key(self.count_compact),
            finalize: f.key(self.finalize),
        }
    }

    /// Each stage's kernel baked now ([`Key::bake`]), as the tests bake theirs.
    #[cfg(test)]
    pub fn bake(&self) -> SamplerStages<Binary, Finalize> {
        SamplerStages {
            softmax_reduce: self.softmax_reduce.bake(),
            softmax_materialize: self.softmax_materialize.bake(),
            descent: self.descent.each_ref().map(Key::bake),
            count_compact: self.count_compact.bake(),
            finalize: self.finalize.bake(),
        }
    }
}

/// One model's off-tape kernels: each a [`Key`] at expansion, a [`Baked`] kernel of its kind in
/// the binary ([`Form`]).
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
    /// The copies a command buffer's head makes from what the host staged: a drafting model's
    /// pick of a step's inputs by the step before it, a deferred step's sampler inputs, a forward
    /// played onto another's command buffer's inputs. Every model's pool runs it.
    pub select_rows: F::Of<kb::SelectRows>,
    /// Whether the model drafts: a step's inputs may depend on how many drafts the step before it
    /// kept, so it may be laid out while that one runs.
    pub drafts: bool,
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

impl OffTape<Keys> {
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
                sym::Argmax::ARGMAX_F16,
                sym::ArgmaxDualWrite::ARGMAX_F16_DUAL_WRITE,
                sym::LogprobsTopk::LOGPROBS_TOPK_F16,
                sym::GrammarMask::GRAMMAR_MASK_F16,
                CastDtype::F16,
            ),
            MetalDtype::Bf16 => (
                sym::Argmax::ARGMAX_BF16,
                sym::ArgmaxDualWrite::ARGMAX_BF16_DUAL_WRITE,
                sym::LogprobsTopk::LOGPROBS_TOPK_BF16,
                sym::GrammarMask::GRAMMAR_MASK_BF16,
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
        let argmax_constants = || ArgmaxConstants { vocab }.into();
        let words_per_row = BitsetWords(crate::grammar_mask::words_per_row(vocab.get()));
        let grammar = GrammarMaskConstants {
            vocab,
            words_per_row,
        };
        Self {
            vocab,
            argmax: Key {
                symbol: argmax,
                constants: argmax_constants(),
            },
            argmax_dual_write: Key {
                symbol: dual_write,
                constants: argmax_constants(),
            },
            logprobs: Key {
                symbol: logprobs,
                constants: LogprobsConstants { vocab }.into(),
            },
            grammar_mask: Key {
                symbol: grammar_mask,
                constants: grammar.into(),
            },
            sampler: SamplerStages::keys(vocab, cast),
            sampler_telemetry: SamplerStages::keys(vocab, cast),
            chain_advance: Key {
                symbol: sym::ChainAdvance::CHAIN_ADVANCE,
                constants: ChainAdvanceConstants { block_size }.into(),
            },
            mtp_chain: head.map(|c| Key {
                symbol: sym::MtpChain::MTP_CHAIN,
                constants: c.into(),
            }),
            select_rows: Key {
                symbol: sym::SelectRows::SELECT_ROWS,
                constants: Vec::new(),
            },
            drafts,
            vocab_suffix,
            dflash2_accept: accept.map(|c| Key {
                symbol: sym::Dflash2Accept::DFLASH2_ACCEPT,
                constants: c.into(),
            }),
            dflash2_sampling: block_rows.map(|rows| {
                let constants = || TargetSamplingConstants { vocab, rows }.into();
                let (mass, search, draw) = match dtype {
                    MetalDtype::F16 => (
                        sym::Dflash2SampleMass::DFLASH2_SAMPLE_MASS_F16,
                        sym::Dflash2SampleSearch::DFLASH2_SAMPLE_SEARCH_F16,
                        sym::Dflash2SampleDraw::DFLASH2_SAMPLE_DRAW_F16,
                    ),
                    MetalDtype::Bf16 => (
                        sym::Dflash2SampleMass::DFLASH2_SAMPLE_MASS_BF16,
                        sym::Dflash2SampleSearch::DFLASH2_SAMPLE_SEARCH_BF16,
                        sym::Dflash2SampleDraw::DFLASH2_SAMPLE_DRAW_BF16,
                    ),
                };
                TargetSampling {
                    mass: Key {
                        symbol: mass,
                        constants: constants(),
                    },
                    search: Key {
                        symbol: search,
                        constants: constants(),
                    },
                    draw: Key {
                        symbol: draw,
                        constants: constants(),
                    },
                }
            }),
        }
    }

    /// Each key as `f` makes it, whatever its kind.
    pub fn map<E: EachKey>(self, f: &mut E) -> OffTape<Uniform<E::Out>> {
        OffTape {
            vocab: self.vocab,
            argmax: f.key(self.argmax),
            argmax_dual_write: f.key(self.argmax_dual_write),
            logprobs: f.key(self.logprobs),
            grammar_mask: f.key(self.grammar_mask),
            sampler: self.sampler.map(f),
            sampler_telemetry: self.sampler_telemetry.map(f),
            chain_advance: f.key(self.chain_advance),
            mtp_chain: self.mtp_chain.map(|k| f.key(k)),
            select_rows: f.key(self.select_rows),
            drafts: self.drafts,
            vocab_suffix: self.vocab_suffix.map(|s| SuffixKernels {
                suffix: s.suffix,
                qmv: s
                    .qmv
                    .map(|rows| rows.into_iter().map(|k| f.key(k)).collect()),
                argmax: f.key(s.argmax),
            }),
            dflash2_accept: self.dflash2_accept.map(|k| f.key(k)),
            dflash2_sampling: self.dflash2_sampling.map(|s| TargetSampling {
                mass: f.key(s.mass),
                search: f.key(s.search),
                draw: f.key(s.draw),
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
    /// ```compile_fail,E0277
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
        let name = format!("{}.{}", M::SHADER, kernel.function());
        let fail =
            |what: &str| MetalStreamError::ShaderCompilationFailed(format!("{name}: {what}"));
        let library = load_baked_library(device, kernel.metallib()).map_err(|e| fail(&e))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(&kernel.entry()))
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
