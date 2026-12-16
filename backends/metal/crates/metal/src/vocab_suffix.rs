// SPDX-License-Identifier: Apache-2.0
//! A multi-token-prediction head's reach past the vocabulary prefix it drafts over
//! ([`VocabSuffix`]): after a pass whose lm_head wrote its prefix's logits, a matvec of the pass's
//! rows over its target's lm_head rows past the prefix, and the argmax across both parts
//! (`argmax_split`), so the step drafts over the whole vocabulary.

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandEncoder as _, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLBuffer as _,
    MTLSize, MTLStages,
};

use crate::argmax::ARGMAX_DEFAULT_TG_SIZE;
use crate::kernel_bindings::{
    AFFINE_QMV, AFFINE_QMV_FAST, AFFINE_QMV_QUAD, AFFINE_QMV_TINY, AFFINE_QMV_WIDE, ARGMAX_SPLIT,
};
use crate::mtl4_dispatch::{Buffer, Device, StepTable};
use crate::off_tape::{OffTapePipeline, VocabSuffix};
use crate::residency::Pinned;
use crate::tape::quantized::qmv_dispatch_shape;

/// The binding slots of a suffix's matvec: every matvec [`VocabSuffix::qmv_kernel`] picks
/// (`affine_qmv`, `_fast`, `_quad`, `_tiny`, `_wide`) declares the same, the build holds them to it.
pub const SUFFIX_QMV: usize = AFFINE_QMV;
const _: () = assert!(
    AFFINE_QMV_FAST == SUFFIX_QMV
        && AFFINE_QMV_QUAD == SUFFIX_QMV
        && AFFINE_QMV_TINY == SUFFIX_QMV
        && AFFINE_QMV_WIDE == SUFFIX_QMV,
    "every matvec a vocabulary suffix picks declares the same binding slots"
);

/// The slots of a suffix's matvec it binds: `w`, `scales`, `biases`, `x`, `y`. The rest are the
/// batch shapes and the gain and bias, which its kernels' constants compile out (`batch_0`, no
/// gain): bound to nothing.
const SUFFIX_QMV_BOUND: usize = 5;

/// A part of a row-major MLX-affine lm_head: its buffer, and the byte offset of its row 0 in it.
pub struct LmHeadPart {
    pub buffer: Buffer,
    pub offset: u64,
}

impl LmHeadPart {
    /// The address of its row `row`, `row_bytes` a row.
    fn row(&self, row: u32, row_bytes: usize) -> u64 {
        self.buffer.gpuAddress() + self.offset + (row as usize * row_bytes) as u64
    }
}

/// A target's whole MLX-affine lm_head: its codes, scales and biases.
pub struct LmHead {
    pub codes: LmHeadPart,
    pub scales: LmHeadPart,
    pub biases: LmHeadPart,
}

/// What a head pass's argmax reads and writes: its `batch` rows of hidden state at `hidden`, the
/// logits its lm_head wrote from them at `prefix_logits`, and its picks at `picked`, its batch
/// read at `batch_const`.
#[derive(Clone, Copy, Debug)]
pub struct PassPick {
    pub hidden: u64,
    pub prefix_logits: u64,
    pub picked: u64,
    pub batch_const: u64,
    pub batch: usize,
}

/// A [`VocabSuffix`] head's matvec over its target's lm_head rows past the prefix and the argmax
/// across both parts, ready to encode after a pass.
pub struct SuffixDraft {
    suffix: VocabSuffix,
    /// Held for the addresses below.
    _lm_head: LmHead,
    /// The address of row `prefix` of the lm_head's codes, scales and biases.
    codes: u64,
    scales: u64,
    biases: u64,
    /// The suffix's logits, `verify_rows` rows of `rows` each.
    logits: Pinned,
    /// The matvec of `m` rows at `m - 1`, with its grid and threadgroup.
    qmv: Vec<(OffTapePipeline<SUFFIX_QMV>, MTLSize, MTLSize)>,
    argmax: OffTapePipeline<ARGMAX_SPLIT>,
    /// The matvec's bindings (codes, scales, biases, hidden, logits) and the argmax's (prefix
    /// logits, picks, batch, suffix logits), bound again for each pass.
    qmv_table: StepTable<SUFFIX_QMV>,
    argmax_table: StepTable<ARGMAX_SPLIT>,
}

impl SuffixDraft {
    /// `qmv`: the matvec of `m` rows at `m - 1`, `suffix.verify_rows` of them, reading `lm_head`'s
    /// codes the way its binding stores them; `argmax`: the argmax across both parts; `logits`:
    /// room, resident, for `verify_rows` rows of the suffix's logits; `device`: what its argument
    /// tables are made on.
    pub fn new(
        device: &Device,
        suffix: VocabSuffix,
        lm_head: LmHead,
        qmv: Vec<OffTapePipeline<SUFFIX_QMV>>,
        argmax: OffTapePipeline<ARGMAX_SPLIT>,
        logits: Pinned,
    ) -> Result<Self, String> {
        if qmv.len() != suffix.verify_rows as usize {
            return Err(format!(
                "{} suffix matvecs for a head verifying {} rows",
                qmv.len(),
                suffix.verify_rows
            ));
        }
        let logits_bytes = (suffix.verify_rows * suffix.rows) as usize * size_of::<u16>();
        if logits.length() < logits_bytes {
            return Err(format!(
                "{} bytes of suffix logits for {logits_bytes}",
                logits.length()
            ));
        }
        let size = |(width, height, depth): (u32, u32, u32)| MTLSize {
            width: width as usize,
            height: height as usize,
            depth: depth as usize,
        };
        let qmv = (qmv.into_iter().zip(1u32..))
            .map(|(pso, m)| {
                let (grid, threads) = qmv_dispatch_shape(suffix.qmv_kernel(m), m, suffix.rows, 1);
                (pso, size(grid), size(threads))
            })
            .collect();
        let (code_bytes, scale_bytes) = suffix.row_bytes();
        Ok(Self {
            codes: lm_head.codes.row(suffix.prefix, code_bytes),
            scales: lm_head.scales.row(suffix.prefix, scale_bytes),
            biases: lm_head.biases.row(suffix.prefix, scale_bytes),
            _lm_head: lm_head,
            suffix,
            logits,
            qmv,
            argmax,
            qmv_table: StepTable::new(device)?,
            argmax_table: StepTable::new(device)?,
        })
    }

    pub fn suffix(&self) -> VocabSuffix {
        self.suffix
    }

    /// After a pass ([`PassPick`]): the matvec of its rows over the suffix, then the argmax across
    /// the prefix's logits and the suffix's into its picks, each behind a fence on what it reads.
    pub fn encode(
        &mut self,
        enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>,
        pick: PassPick,
    ) -> Result<(), String> {
        let (pso, grid, threads) = (pick.batch.checked_sub(1))
            .and_then(|i| self.qmv.get(i))
            .ok_or_else(|| {
                format!(
                    "{} rows, past the head's {} verify rows",
                    pick.batch, self.suffix.verify_rows
                )
            })?;
        let fence = || {
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            )
        };
        let logits = self.logits.gpuAddress();
        let mut qmv = [0; SUFFIX_QMV];
        qmv[..SUFFIX_QMV_BOUND].copy_from_slice(&[
            self.codes,
            self.scales,
            self.biases,
            pick.hidden,
            logits,
        ]);
        fence();
        (self.qmv_table).dispatch(enc, pso, &qmv, *grid, *threads);
        let argmax = [pick.prefix_logits, pick.picked, pick.batch_const, logits];
        fence();
        let one = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        let (groups, threads) = (one(pick.batch), one(ARGMAX_DEFAULT_TG_SIZE));
        (self.argmax_table).dispatch(enc, &self.argmax, &argmax, groups, threads);
        Ok(())
    }
}
