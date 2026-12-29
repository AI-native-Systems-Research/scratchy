// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! `grammar_mask` — constrained-decoding logit mask + Rust dispatcher,
//! baked per model ([`crate::off_tape`]).
//!
//! Forces every token NOT permitted by a request's grammar FSM to `-inf`
//! before the greedy `argmax`, so constrained / guided decoding (JSON
//! schema, regex, EBNF, structural tags) produces only grammar-valid
//! tokens. The allowed set is a dense bitset (1 bit/token, set =
//! allowed), one row per constrained request; `rows[gid]` maps the
//! grammar row to the logits batch row to mask, so a mixed batch (some
//! requests constrained, some free) is handled by dispatching exactly
//! `num_rows` threadgroups and leaving the other logits rows untouched.
//!
//! Mirrors [`crate::argmax`]: a fused [`encode_grammar_mask_into_mtl4`]
//! that appends the mask onto the forward's MTL4 compute encoder right
//! before argmax. The kernel unit tests exercise the same kernel through
//! the shared MTL4 single-op dispatch helper.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::off_tape::OffTapePipeline;
use crate::shader_cache::Device;
use crate::stream::MetalStreamError;
use crate::tape::lowered::BakedKernel;

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Threads per threadgroup; one threadgroup masks one constrained row,
/// striding the threads over the vocab axis (no reduction). The kernel takes
/// them compiled in ([`GrammarMaskConstants`](crate::tape::kernel_constants::GrammarMaskConstants)).
pub const GRAMMAR_MASK_TG_SIZE: usize = 256;

pub struct GrammarMaskKernels {
    pub mask: OffTapePipeline,
}

impl GrammarMaskKernels {
    /// `kernel`: a model's [`OffTapeKernels::grammar_mask`](crate::off_tape::OffTape::grammar_mask).
    pub fn new(device: &Device, kernel: &BakedKernel) -> Result<Self, MetalStreamError> {
        Ok(Self {
            mask: OffTapePipeline::new(device, kernel)?,
        })
    }
}

/// Number of u32 words in a dense vocab bitset row.
#[inline]
pub fn words_per_row(vocab: u32) -> u32 {
    vocab.div_ceil(32)
}

/// MTL4 encoder-tail grammar-mask dispatcher.
///
/// Appends `setComputePipelineState` + `setArgumentTable` +
/// `dispatchThreadgroups(num_rows)` onto a caller-supplied
/// [`objc2_metal::MTL4ComputeCommandEncoder`] — typically the same
/// encoder used to encode the forward, so the mask runs inside the
/// forward CB right before the fused argmax (one commit, one host wait).
///
/// The argument table must be pre-built with:
/// - index 0: logits GPU address        (`[total_n, vocab]`, in/out)
/// - index 1: allow_bits GPU address    (`[num_rows * words_per_row]` u32)
/// - index 2: rows GPU address          (`[num_rows]` u32; grammar row -> logits row)
pub fn encode_grammar_mask_into_mtl4(
    kernels: &GrammarMaskKernels,
    encoder: &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>,
    arg_table: &ProtocolObject<dyn objc2_metal::MTL4ArgumentTable>,
    num_rows: u32,
) -> Result<(), MetalStreamError> {
    crate::argmax::encode_after_forward_into_mtl4(
        &kernels.mask,
        encoder,
        arg_table,
        num_rows,
        GRAMMAR_MASK_TG_SIZE,
        "grammar_mask",
        "num_rows",
    )
}

/// Build a dense allow-bitset row (`words_per_row(vocab)` u32 words) from
/// a list of allowed token ids: bit `t` set iff token `t` is allowed.
/// Token ids `>= vocab` are skipped. Appends into `out` (row-major), so a
/// batch of rows can be packed by calling this once per row.
pub fn push_allow_bitset_row(out: &mut Vec<u32>, allowed: &[u32], vocab: u32) {
    let wpr = words_per_row(vocab) as usize;
    let base = out.len();
    out.resize(base + wpr, 0);
    let row = &mut out[base..base + wpr];
    for &tok in allowed {
        if tok < vocab {
            row[(tok >> 5) as usize] |= 1u32 << (tok & 31);
        }
    }
}
