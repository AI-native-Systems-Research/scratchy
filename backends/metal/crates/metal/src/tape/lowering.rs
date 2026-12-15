// SPDX-License-Identifier: Apache-2.0
//! Lowering pass: a bucket's [`MetalStepTape`] → `LoweredMetalTape`.
//!
//! Pure CPU code. No Metal device required, no kernel dispatch — just
//! a structural translation that:
//!
//! 1. Records each [`StepRow::Loop`] as a `TapeLoop` over its body, which
//!    is lowered ONCE: iteration `i` is the body with every layer advanced
//!    by `i * stride`, applied at load (`Binding::bump_layer`).
//! 2. Emits no command for the metadata-only `Reshape`.
//! 3. For each compute step, picks the right `KernelId`,
//!    derives a `DispatchShape` from `bucket_m` + the kernel's
//!    convention, and produces `Binding`s pointing at arena slots,
//!    typed weight thunks, or runtime buffers.
//!
//! The match over [`MetalStep`] is exhaustive: a new step kind fails to
//! compile here (E0004) until its arm exists.

use crate::tape::facts::{
    attention, base, class, drafter, final_softcap, gdn, intermediate, kernel_drafts,
    kernel_window, masked, proportional, q_heads, rope_on_read, target, vision, vocab,
};
use crate::tape::ids::ArenaSlotIdx as Slot;
use crate::tape::ids::{QSize, RowStride, SourceIx};
use crate::tape::kernel_bindings::{CosSinTable, source};
use crate::tape::kernel_constants::{MetalCodes, QueryRows, norm_threads};
use crate::tape::step::{
    AffineBits, AffineGroupSize, AffineMatmul, AttnMask, BiasStorage, CuSeqlens, ExpertBundle,
    ExpertMatmul, ExpertProj, GainOffset, GatedAct, GatherIndices, HiddenSize, KvOperand, KvWrite,
    LayerId, LogitOp, MetalStep, MetalStepTape, MoeBlock, MoeRegion, MoeRows, MoeScores, MoeStep,
    QmvEnds, RopeFormTag, RotaryTables, RouterInput, RowSource, SampleRowsStep, SampledMatmul,
    StepRow, UnaryAct, UngatedAct,
};
use scratchy_ir::model_facts::{AttnClass, ModelFacts};
use scratchy_subtile::handoff::WeightKind;
use scratchy_subtile::subtile_ir::ExpertBody;
use scratchy_tensors::CodesFormat;

/// Value passed as `ATTN_BLOCKS_PER_CHUNK` to the attention reader's
/// pipeline. `0` selects the direct-addressing fast path: the kernel
/// treats `k_cache[0]` as the layer base and computes
/// `physical_block * kv_blk_stride` directly (no per-block chunk-table
/// load, no modulo). Safe because the worker installs one MTLBuffer per
/// `(layer, K/V)` with `chunk_table[0]` filled to the layer base. The chunked
/// addressing rung ([`super::lowered::KvAddressing::Chunked`]) resolves every block.
fn attention_blocks_per_chunk(chunked: bool) -> u32 {
    if chunked { crate::BLOCKS_PER_CHUNK } else { 0 }
}
use crate::op_abi::GuardRun;
use crate::quantized::{
    DequantDtype, NaxDequant, QmmNNax, QmmTDims, QmmTKernel, QmvKernel, SMALL_M_TILE_COLS,
    ScaleDtype, SmallMTile, W4A8_GROUPED_TILE, W4A8_SMALL_M_ROWS, W4A8_TILE_ROWS, W4a8Act,
    W4a8Gemm, W4a8Rows, W4a8Tile, narrow_matvec, pick_qmm_t_batch_kernel, pick_qmm_t_kernel,
    pick_qmv_kernel, pick_qmv_kernel_wide, qmm_t_dispatch_shape,
    qmm_t_kernel_static_name_with_compute, qmm_w4a8_static_name, qmv_dispatch_shape,
    qmv_kernel_static_name, small_m_kernel_static_name, splitk_reduce_kernel_static_name,
    w4a8_act_quant_static_name, w4a8_quant_static_name, w4a8_scratch_bytes,
};
use crate::specialized_pipeline_cache::ConstantValue;
use crate::tape::targets::{AppleSilicon, MetalTarget};

use crate::tape::lowered::{
    Activation, ActivationWidth, Binding, DecodePartials, DispatchShape, Fence, GatedCommand, Gemm,
    GemmDims, GemmWeight, IntoBaked, KernelId, LogitsRows, LoweredCommand, LoweredMetalTape,
    LoweringError, MScaleAxis, MScaling, MetalDtype, PlayLive, RowTile, RuntimeBindingKind,
    RuntimeGate, SetAxis, SplitSteps, TapeCommand, WeightTensor, baked, baked_commands,
};

/// Where one bucket's tape is baked: the bucket, its two halves' tape
/// indices, and the runtime inputs the bake varies over.
#[derive(Clone, Copy)]
pub struct BakePoint<'a> {
    /// Chunked-addressing attention variant (spec-decode). A PARAMETER,
    /// not process state: the macro bakes both variants from parallel
    /// threads, and a global here was a cross-model probe race.
    pub chunked: bool,
    pub bucket_m: u32,
    /// The fewest rows a request this bucket runs holds: one past the ladder's rung below, since
    /// the door picks the smallest bucket whose rows hold a request ([`bucket`]).
    ///
    /// [`bucket`]: crate::interpreter::metal::bucket
    pub fewest_rows: std::num::NonZeroU32,
    pub num_arena_slots: u32,
    /// The rotary table each attention class re-ropes cached K with (rope-on-read); `None`
    /// when the model has no rotary.
    pub rotary: Option<RotaryTables>,
    /// The KV cap rung: per-sequence block-table capacity, sizing the rope-once
    /// `roped_k_scratch`. The commands that read the block table
    /// take the rung's cap as a variant-bound constant ([`ConstantType::KvCap`]).
    ///
    /// [`ConstantType::KvCap`]: super::constants::ConstantType::KvCap
    pub block_cap: u32,
    pub profile: Option<&'a crate::tape::targets::MetalTargetProfile>,
    /// The chip class the tape serves (`GenClass::for_device` picks it at load).
    pub class: crate::tape::lowered::GenClass,
}

/// The weights a row can bind: its site's sources and the model's class rotary tables.
#[derive(Clone, Copy)]
struct RowSources<'a> {
    index: usize,
    site: &'a [RowSource],
    rotary: Option<RotaryTables>,
}

impl<'a> RowSources<'a> {
    fn of_row(sites: &'a [Vec<RowSource>], index: usize, at: &BakePoint<'_>) -> Self {
        let site = sites.get(index).map_or(&[][..], Vec::as_slice);
        let rotary = at.rotary;
        Self {
            index,
            site,
            rotary,
        }
    }

    /// The `slot`-th `kind` source of the row's site (`handoff::accessor_slot`'s rule).
    fn of(self, kind: WeightKind, slot: u32) -> Result<SourceIx, LoweringError> {
        let mut same = self.site.iter().filter(|s| s.kind == kind);
        let index = self.index;
        let ix = same.nth(slot as usize).map(|s| s.ix);
        ix.ok_or(LoweringError::NoSource { index, kind, slot })
    }

    /// The table the row's rope reads: its site's first cos/sin, or MRoPE's per-forward one.
    fn cos_sin(self, p: &ModelFacts) -> Result<CosSinTable, LoweringError> {
        match p.attention().and_then(|a| a.mrope()) {
            Some(_) => Ok(CosSinTable::Mrope),
            None => self.of(WeightKind::CosSin, 0).map(CosSinTable::Static),
        }
    }

    /// The rotary table a rope-on-read attention of layer class `is_global` re-ropes with.
    fn table(self, is_global: bool) -> Result<SourceIx, LoweringError> {
        let index = self.index;
        let tables = self.rotary.ok_or(LoweringError::NoRotaryTable { index })?;
        Ok(tables.of(is_global))
    }

    /// [`Self::table`] of `class` (`is_global`), when rope-on-read is on (`Some`).
    fn rotary(self, class: Option<bool>) -> Result<Option<SourceIx>, LoweringError> {
        class.map(|g| self.table(g)).transpose()
    }

    /// The row's attention-sink source (gpt-oss), when its site binds
    /// one. Additive-optional: `None` on every non-sink model, so the
    /// sinks-off dispatch is byte-identical to the pre-sinks ABI.
    fn sinks(self) -> Option<SourceIx> {
        self.of(WeightKind::AttnSinks, 0).ok()
    }
}

/// Lower one bucket's step tape, `backbone ++ lm_head`.
///
/// Concatenation matches the cuda interpreter's effective behavior:
/// `forward()` runs backbone then lm_head in sequence for a given
/// bucket. Lowering them as one stream lets the worker bake both
/// halves into the bucket's single dispatch plan, with no extra mid-bucket
/// boundary the caller needs to manage. Loop bodies never span the two
/// halves; if one ever did, the malformed-loop check fires inside the
/// offending half and surfaces the per-half index.
/// Each MLX-affine matmul of `steps` with the weight family its commands bind — its row's first
/// linear source, as the lowering binds it ([`RowSources::of`]) — and the half and row it is.
pub fn affine_matmul_reads(
    steps: &MetalStepTape,
) -> Result<Vec<(TapeHalf, u32, SourceIx, AffineMatmul)>, LoweringError> {
    let halves = [
        (TapeHalf::Backbone, &steps.backbone, &steps.backbone_sources),
        (TapeHalf::LmHead, &steps.lm_head, &steps.lm_head_sources),
    ];
    let mut reads = Vec::new();
    for (half, rows, sites) in halves {
        for (index, row) in rows.iter().enumerate() {
            let (StepRow::Step(MetalStep::AffineQmm(g), _)
            | StepRow::Step(MetalStep::SampleRows(SampledMatmul::Affine(g), _), _)) = row
            else {
                continue;
            };
            let site = sites.get(index).map_or(&[][..], Vec::as_slice);
            let w = RowSources {
                index,
                site,
                rotary: None,
            };
            reads.push((half, index as u32, w.of(WeightKind::Linear, 0)?, *g));
        }
    }
    Ok(reads)
}

pub fn lower_subtile_tape_to_metal(
    steps: &MetalStepTape,
    p: &ModelFacts,
    at: BakePoint<'_>,
) -> Result<LoweredMetalTape, LoweringError> {
    lower_with_rows(steps, p, at).map(|(tape, _)| tape)
}

/// The half of a step tape a row is a row of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TapeHalf {
    Backbone,
    LmHead,
}

/// Which step rows a lowered command was lowered from: its own row, and each row whose command
/// folded into it (a W4A8 pre-pass into its norm, or reused; a paired GEMM), all of one half.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandRows {
    pub half: TapeHalf,
    pub rows: Vec<u32>,
}

/// [`lower_subtile_tape_to_metal`], with each command's [`CommandRows`], in command order.
pub fn lower_with_rows(
    steps: &MetalStepTape,
    p: &ModelFacts,
    at: BakePoint<'_>,
) -> Result<(LoweredMetalTape, Vec<CommandRows>), LoweringError> {
    // One weight, one vote, stated once: the families whose codes some reader reads as the
    // device stores them (`MetalStepTape::as_stored_sources` — the head, the gathered tables),
    // resolved per model from the weights themselves, never from where a reader sits. Every
    // command binding a family's codes reads the family's vote (`CodesReading::codes`), so two readers of
    // one weight cannot vote it two ways — and the load's `MetalAllocator::bind_affine_codes`
    // reuses the weight's one binding.
    let as_stored = AsStoredCodes {
        sources: &steps.as_stored_sources,
    };
    let half =
        |rows, barriers, sources, live| lower(p, rows, barriers, sources, live, &at, &as_stored);
    let LoweredHalf {
        tape: bb,
        logits_rows: bb_logits,
        command_rows: bb_rows,
    } = half(
        &steps.backbone,
        &steps.backbone_barriers,
        &steps.backbone_sources,
        &steps.backbone_live,
    )?;
    let LoweredHalf {
        tape: lh,
        logits_rows: lh_logits,
        command_rows: lh_rows,
    } = half(
        &steps.lm_head,
        &steps.lm_head_barriers,
        &steps.lm_head_sources,
        &steps.lm_head_live,
    )?;
    let writes_kv_cache = |c: &GatedCommand| {
        writer_binds(c, |k| {
            matches!(
                k,
                RuntimeBindingKind::KvCacheK { .. } | RuntimeBindingKind::KvCacheV { .. }
            )
        })
    };
    // A KV writer encodes when it binds the packed store.
    let encodes =
        |c: &GatedCommand| writer_binds(c, |k| matches!(k, RuntimeBindingKind::KvCodesK { .. }));
    if p.kv_codec().is_int8()
        && bb.commands.iter().any(|c| writes_kv_cache(&c))
        && !bb.commands.iter().any(|c| encodes(&c))
    {
        return Err(LoweringError::Int8CompressesNothing);
    }
    let commands = bb.commands.iter().chain(lh.commands.iter());
    let of =
        |half, rows: Vec<Vec<u32>>| rows.into_iter().map(move |rows| CommandRows { half, rows });
    let command_rows = (of(TapeHalf::Backbone, bb_rows))
        .chain(of(TapeHalf::LmHead, lh_rows))
        .collect();
    let tape = LoweredMetalTape {
        bucket_m: at.bucket_m,
        num_arena_slots: at.num_arena_slots,
        live: baked([bb.live, lh.live].concat()),
        commands: baked_commands(commands.collect()).map_err(LoweringError::TooManyCommands)?,
        barrier_before: baked([bb.barrier_before, lh.barrier_before].concat()),
        // The backbone's commands lead this concatenation, so its loop's `start`/`period`
        // still address the same rows. The lm_head tail is appended after and has no loop.
        loops: bb.loops,
        splitk_scratch_bytes: bb.splitk_scratch_bytes.max(lh.splitk_scratch_bytes),
        moe_scratch_bytes: bb.moe_scratch_bytes.max(lh.moe_scratch_bytes),
        decode_partials: bb.decode_partials.max(lh.decode_partials),
        roped_k_scratch_bytes: bb.roped_k_scratch_bytes.max(lh.roped_k_scratch_bytes),
        // A tape without the sampled rows (a one-row bucket, an encoder) writes the logits — or
        // its terminal rows — at every row.
        logits_rows: writes_logits(bb_logits, lh_logits).unwrap_or(LogitsRows::Bucket),
    };
    Ok((tape, command_rows))
}

/// Whether `c` is a KV writer — a rope append, or a coded attention running its writer too
/// ([`ATTN_FOLD`]) — binding `kind`. A query-only rope binds no cache: a drafter reading its
/// target's packed stores writes none, so has none to encode.
fn writer_binds(c: &GatedCommand, kind: fn(&RuntimeBindingKind) -> bool) -> bool {
    let Some(c) = c.dispatch() else {
        return false;
    };
    let writes = match c.kernel {
        KernelId::RopeAppend | KernelId::RopeAppendNormed | KernelId::KvAppend => true,
        KernelId::AttentionDecodeInt8 => c.constants.iter().any(|k| k.index == ATTN_FOLD.0),
        _ => false,
    };
    writes && (c.bindings.iter()).any(|b| matches!(b, Binding::Runtime { kind: k, .. } if kind(k)))
}

/// Whether `c` writes a cache its forward outlives: a KV writer binding the KV pool or its
/// int8 stores, or a command binding a recurrent state (a Gated-DeltaNet or Mamba-2 layer's).
/// A cache-only forward must run every such command ([`LoweringError::CacheWriterSkipped`]).
fn writes_cache(c: &GatedCommand) -> bool {
    use RuntimeBindingKind as RB;
    let kv = |k: &RuntimeBindingKind| {
        matches!(
            k,
            RB::KvCacheK { .. } | RB::KvCacheV { .. } | RB::KvCodesK { .. } | RB::KvCodesV { .. }
        )
    };
    let recurrent = |b: &Binding| {
        matches!(
            b,
            Binding::Runtime {
                kind: RB::GdnConvState { .. }
                    | RB::GdnSsmState { .. }
                    | RB::GdnConvLanes { .. }
                    | RB::GdnSsmLanes { .. },
                ..
            }
        )
    };
    writer_binds(c, kv) || c.command.bindings().any(|b| recurrent(&b))
}

/// A sample-rows step at this bake point, from its matmul's plain lowering `plain` (with its
/// small-M twin), and what it writes of the logits ([`LogitsRows`]; `None`: none of them). The
/// sampler reads the logits of the rows a step samples (`SampleIndices`: each sequence's last,
/// every row of a sequence verifying drafts) at the front of the buffer, in order.
///
/// On a prefill bucket the lm_head's full-M GEMM is mostly waste (~31× at 1024 tokens: ~325 ms of
/// Llama-3.2-3B's TTFT on M4), so where [`slices`] holds, a step that samples fewer rows than it
/// runs (`UnlessEveryRowSampled`) gathers them to the front of the input, runs the matvec at them
/// (a row of logits each) and puts the input back; a step that samples every row
/// (`OnlyIfEveryRowSampled`: a decode step, a verify step of drafting sequences alone) runs the
/// plain matmul, whose rows are its sampled rows. The two gates never both hold, so the all-rows
/// matmul reads the input as the norm left it. Otherwise the plain matmul runs over every row, and
/// on a step that samples fewer the sampled rows' logits move to the front. Every other step's
/// commands pass through.
fn sample_rows(
    p: &ModelFacts,
    step: &MetalStep,
    plain: Vec<GatedCommand>,
    bucket_m: u32,
    w: RowSources<'_>,
    reading: CodesReading<'_>,
) -> Result<(Vec<GatedCommand>, Option<LogitsRows>), LoweringError> {
    use crate::tape::lowered::RuntimeGate::{OnlyIfEveryRowSampled, UnlessEveryRowSampled};
    use SampleRowsStep as R;
    let MetalStep::SampleRows(g, s) = *step else {
        return Ok((plain, None));
    };
    let ((input, output), (k, n)) = (g.slots(), g.widths());
    let sliced = |c| vec![GatedCommand::gated(c, UnlessEveryRowSampled)];
    let sliced_matmul = match g {
        SampledMatmul::Affine(a) if slices(&plain, bucket_m) => Some(a),
        SampledMatmul::Affine(_) | SampledMatmul::Dense(..) => None,
    };
    Ok(match (sliced_matmul, s) {
        (None, R::Matmul) => (plain, Some(LogitsRows::Bucket)),
        (None, R::Gather | R::AllRows) => (Vec::new(), None),
        (None, R::Scatter) => {
            let compact = gather_sampled_rows_command(p, output, RowStride::new(n.get()));
            (sliced(compact), Some(LogitsRows::Bucket))
        }
        (Some(_), R::Gather) => (
            sliced(gather_sampled_rows_command(
                p,
                input,
                RowStride::new(k.get()),
            )),
            None,
        ),
        (Some(a), R::Matmul) => {
            let x = Some(SetAxis::SampledRows(crate::tape::lowered::MScaleAxis::X));
            let ix = w.of(WeightKind::Linear, 0)?;
            let codes = reading.codes(p, ix, a.bits.get(), a.k.get(), a.group_size);
            let qmv = affine_qmv_command(
                p,
                &a,
                1,
                x,
                QmvWeight {
                    layer: a.layer,
                    ix,
                    codes,
                },
                pick_qmv_kernel(a.n.get(), a.k.get(), a.bits.get()),
                Vec::new(),
            );
            let one = LogitsRows::Sampled { tile: RowTile::Row };
            (sliced(qmv), Some(one))
        }
        (Some(_), R::Scatter) => {
            let back = put_sampled_rows_back_command(p, input, RowStride::new(k.get()));
            (sliced(back), None)
        }
        (Some(_), R::AllRows) => {
            let rows = rows_written(&plain, output);
            let all = (plain.into_iter())
                .map(|c| GatedCommand::gated(c.command, OnlyIfEveryRowSampled))
                .collect();
            (all, Some(rows))
        }
    })
}

/// What `commands` write of `slot` — the logits of a step that samples every row it runs, its
/// grid scaled by them: each command's kernel tile ([`RowTile::of`]) where its grid tiles the
/// bucket's rows in it (`⌈bucket_m / tile⌉` threadgroups on the scaled axis), the largest of them
/// ([`LogitsRows::Sampled`]); the bucket's rows ([`LogitsRows::Bucket`]) when a command writing it
/// has no tile in the table, scales no row axis, sets one, or tiles otherwise.
fn rows_written(commands: &[GatedCommand], slot: Slot) -> LogitsRows {
    let binds = |c: &&GatedCommand| {
        (c.command.bindings())
            .any(|b| matches!(b, Binding::ArenaSlot { slot: s, .. } if s == slot.get()))
    };
    // A GEMM's grid is the worker's pick: it has no tile here.
    let tiles = commands.iter().filter(binds).map(|c| {
        let c = c.dispatch()?;
        let tile = RowTile::of(c.kernel)?;
        let Some(MScaling {
            axis,
            bucket_m,
            set_axis: None,
        }) = c.dispatch.m_scaling
        else {
            return None;
        };
        let (x, y, z) = c.dispatch.threadgroups;
        let groups = match axis {
            MScaleAxis::X => x,
            MScaleAxis::Y => y,
            MScaleAxis::Z => z,
        };
        (groups == bucket_m.get().div_ceil(tile.get())).then_some(tile)
    });
    match tiles.collect::<Option<Vec<RowTile>>>() {
        Some(tiles) => LogitsRows::Sampled {
            tile: tiles.into_iter().max().unwrap_or(RowTile::Row),
        },
        None => LogitsRows::Bucket,
    }
}

/// A step's [`LogitsRows`] beside the tape's so far: the bucket's rows if either writes them,
/// else the larger tile.
fn writes_logits(tape: Option<LogitsRows>, step: Option<LogitsRows>) -> Option<LogitsRows> {
    match (tape, step) {
        (Some(LogitsRows::Bucket), _) | (_, Some(LogitsRows::Bucket)) => Some(LogitsRows::Bucket),
        (Some(LogitsRows::Sampled { tile: a }), Some(LogitsRows::Sampled { tile: b })) => {
            Some(LogitsRows::Sampled { tile: a.max(b) })
        }
        (rows, None) | (None, rows) => rows,
    }
}

impl CodesReading<'_> {
    /// How a 4-bit MLX-affine weight's codes are stored for the model `p`, rows of `k` inputs: as the
    /// device stores them ([`AffineCodes::of`]), regrouped into planes ([`AffineCodes::planes`]) on
    /// the wide class's target models, where the W4A8 small-M GEMMs read them (Qwen3.8-27B's verify
    /// shapes, 16 rows, µs as written / planes: gate/up 149 / 139, down 144 / 137, gdn qkv 88 / 80,
    /// lm_head 1356 / 1256; the one-row matvec within ±4%).
    ///
    /// Three laws keep one weight to one vote, stated once each:
    /// - a drafter's weights keep the device's storage — a DFlash2 drafter's projections bound
    ///   planes miscompute (Qwen3.8-27B, replies 6-14 of 16 identical), its cause not found;
    /// - a family some reader reads as-stored (`as_stored.reads(ix)` — the head, a gathered table)
    ///   never lowers as planes: an as-stored reader's vote is never planes, so every other reader
    ///   of that weight consumes it, whichever half it sits in;
    /// - a weight of group size 32 has no W4A8 GEMM, so its small-M steps take the bf16 twin, which
    ///   reads the codes as written: it stays offset-8.
    fn codes(
        &self,
        p: &ModelFacts,
        ix: SourceIx,
        bits: u32,
        k: u32,
        group: AffineGroupSize,
    ) -> super::kernel_constants::AffineCodes {
        let codes = super::kernel_constants::AffineCodes::of(self.profile, bits);
        let planes = !self.as_stored.reads(ix)
            && self.class == crate::tape::lowered::GenClass::M5Wide
            && p.drafter().is_none()
            && group.nax().is_some();
        if planes { codes.planes(k) } else { codes }
    }
}

/// How a tape reads its affine codes: the chip it serves (`profile`, `class`) and the families
/// some reader reads as stored. Every command binding a weight's codes asks it
/// ([`CodesReading::codes`]).
#[derive(Clone, Copy)]
struct CodesReading<'a> {
    profile: Option<&'a crate::tape::targets::MetalTargetProfile>,
    class: crate::tape::lowered::GenClass,
    as_stored: &'a AsStoredCodes<'a>,
}

/// The source families whose codes some reader reads as the device stores them, never planes —
/// the tape's projection of the vote's as-stored law
/// (`MetalStepTape::as_stored_sources`), stated once per model and consumed by [`CodesReading::codes`]
/// wherever a family's codes are bound.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AsStoredCodes<'a> {
    sources: &'a [SourceIx],
}

impl<'a> AsStoredCodes<'a> {
    /// Whether `ix` is one of the as-stored weights.
    fn reads(&self, ix: SourceIx) -> bool {
        self.sources.contains(&ix)
    }
}

/// Whether the sampled rows slice at this bake point: a multi-row bucket whose matmul lowers to
/// one qmm_t command, or the int8 lane's pre-pass + GEMM pair (W4A8 or W8A8) — not qmv (a small
/// bucket), not SplitK's pair, not a small-M twin.
fn slices(plain: &[GatedCommand], bucket_m: u32) -> bool {
    let kernels: Option<Vec<KernelId>> = plain.iter().map(|c| c.command.kernel()).collect();
    bucket_m > 1
        && matches!(
            kernels.as_deref(),
            Some(
                [KernelId::AffineQmmT | KernelId::AffineQmmTNax]
                    | [
                        KernelId::AffineW4a8Quant,
                        KernelId::AffineQmmW4a8 | KernelId::AffineQmmW8a8
                    ]
            )
        )
}

/// The weight a matvec binds: `layer`'s source `ix`, its codes stored as `codes` says.
#[derive(Clone, Copy)]
struct QmvWeight {
    layer: LayerId,
    ix: SourceIx,
    codes: super::kernel_constants::AffineCodes,
}

/// An MLX-affine matmul's matvec (qmv) command over `rows` rows, bound to `layer`'s weight `ix`.
/// The kernel is MLX's `dispatch_qmv` pick for the shape (quad for K∈{64,128}, fast when N%8 = 0 ∧
/// K%512 = 0, else generic; without the wide band — a pre-M5 target — the m≥2 buckets take the
/// fast kernel's fold twin, `_t8`); the grid `(rows, ⌈N/bn⌉, 1)` scales along X with the live
/// token count, or — `set_axis` — is SET to the live sampled rows: the lm_head slice's qmv reads
/// just the gathered sampled rows, one threadgroup row each, instead of sweeping the
/// `⌈bucket_m/32⌉` qmm_t tiles.
fn affine_qmv_command(
    p: &ModelFacts,
    g: &AffineMatmul,
    rows: u32,
    set_axis: Option<SetAxis>,
    weight: QmvWeight,
    kernel: QmvKernel,
    end_weights: Vec<Binding>,
) -> LoweredCommand {
    let QmvWeight { layer, ix, codes } = weight;
    let (n, k) = (g.n.get(), g.k.get());
    let (tg, tpg) = qmv_dispatch_shape(kernel, rows, n, /*B=*/ 1);
    let (kernel_id, constants) = match kernel {
        QmvKernel::Quad { .. } => (
            KernelId::AffineQmvQuad,
            super::kernel_constants::AffineQmvConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                codes,
            }
            .into_baked(),
        ),
        QmvKernel::Fast | QmvKernel::FastFold => (
            KernelId::AffineQmvFast,
            super::kernel_constants::AffineQmvConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                codes,
            }
            .into_baked(),
        ),
        QmvKernel::Generic => (
            KernelId::AffineQmv,
            super::kernel_constants::AffineQmvConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                codes,
            }
            .into_baked(),
        ),
        QmvKernel::Tiny => (
            KernelId::AffineQmvTiny,
            super::kernel_constants::AffineQmvConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                codes,
            }
            .into_baked(),
        ),
        QmvKernel::Wide { .. } => (
            KernelId::AffineQmvWide,
            super::kernel_constants::AffineQmvWideConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                m: super::ids::MDimI32::new(rows as i32),
                codes,
            }
            .into_baked(),
        ),
    };
    let constants = baked(
        constants
            .iter()
            .copied()
            .chain(Vec::from(g.ends))
            .collect::<Vec<ConstantValue>>(),
    );
    let (dtype, scale_dtype) = (dequant_dtype_for(p), scale_dtype_for(p));
    let (x, y) = (g.input.get(), g.output.get());
    let mut bindings = affine_qmm_bindings(x, y, layer, ix);
    bindings.extend(end_weights);
    // The wide kernel's grid is exact for the bucket (nv covers rows)
    // and over-dispatch is safe — the kernel clamps every row index
    // against the baked M — so it takes no m_scaling. The others take
    // the X-axis runtime m_scaling; `set_axis` SETs the live sampled
    // rows for the lm_head slice (a rows=1 path, never Wide).
    let m_scaling = match kernel {
        QmvKernel::Wide { .. } => None,
        _ => Some(crate::tape::lowered::MScaling {
            axis: crate::tape::lowered::MScaleAxis::X,
            bucket_m: super::ids::BucketM::new(rows),
            set_axis,
        }),
    };
    LoweredCommand {
        kernel: kernel_id,
        library: "quantized_qmv",
        function: qmv_kernel_static_name(kernel, dtype, scale_dtype, g.bits, g.group_size),
        constants,
        dispatch: DispatchShape {
            threadgroups: tg,
            threads_per_threadgroup: tpg,
            m_scaling,
        },
        bindings: baked(bindings),
    }
}

/// The weights a matvec's ends read ([`QmvEnds`]): its folded norm's gain at 15 — its site's
/// `RmsNorm` weight at the norm's own layer — and its projection's bias at 16.
fn qmv_end_weights(
    g: &AffineMatmul,
    w: RowSources<'_>,
    layer_offset: u32,
) -> Result<Vec<Binding>, LoweringError> {
    let mut v = Vec::new();
    if let Some(norm) = g.ends.norm {
        let layer = super::ids::LayerId::new(norm.layer.get() + layer_offset);
        let ix = w.of(WeightKind::RmsNorm, 0)?;
        v.push(source(ix, WeightTensor::Weight, layer, 15));
    }
    if let Some(storage) = g.ends.bias {
        let which = match storage {
            BiasStorage::Affine => WeightTensor::AffineLinearBias,
            BiasStorage::Dense => WeightTensor::Bias,
        };
        let layer = super::ids::LayerId::new(g.layer.get() + layer_offset);
        v.push(source(w.of(WeightKind::Linear, 0)?, which, layer, 16));
    }
    Ok(v)
}

/// The sampled rows' gather and put-back kernels, each with its f16 and bf16 symbols.
const GATHER: (KernelId, [&str; 2]) = (
    KernelId::GatherSampledRows,
    [
        "gather_sampled_rows_f16_specialized",
        "gather_sampled_rows_bf16_specialized",
    ],
);
const PUT_BACK: (KernelId, [&str; 2]) = (
    KernelId::PutSampledRowsBack,
    [
        "put_sampled_rows_back_f16_specialized",
        "put_sampled_rows_back_bf16_specialized",
    ],
);

/// The step's sampled rows of `slot` to its front, in order, in place: row `i` swapped with
/// sampled row `i` — the lm_head slice's input, or every row's logits compacted.
pub(crate) fn gather_sampled_rows_command(
    p: &ModelFacts,
    slot: Slot,
    row_stride: RowStride,
) -> LoweredCommand {
    sample_slice_command(p, slot, row_stride, GATHER)
}

/// The gather undone over `slot`, in place: row `i` swapped back to sampled row `i`.
pub(crate) fn put_sampled_rows_back_command(
    p: &ModelFacts,
    slot: Slot,
    row_stride: RowStride,
) -> LoweredCommand {
    sample_slice_command(p, slot, row_stride, PUT_BACK)
}

fn sample_slice_command(
    p: &ModelFacts,
    slot: Slot,
    row_stride: RowStride,
    (kernel, [f16_symbol, bf16_symbol]): (KernelId, [&'static str; 2]),
) -> LoweredCommand {
    // One thread per column, walking the sampled rows in order: the rows
    // move in place, so one thread per row would race (see the shader).
    const THREADS_PER_TG: u32 = 256;
    LoweredCommand {
        kernel,
        library: "sample_rows",
        function: pick_specialized_symbol(f16_symbol, bf16_symbol, p.act_dtype()),
        constants: super::kernel_constants::SampleRowsConstants { row_stride }.into_baked(),
        dispatch: DispatchShape {
            threadgroups: (row_stride.get().div_ceil(THREADS_PER_TG), 1, 1),
            threads_per_threadgroup: (THREADS_PER_TG, 1, 1),
            m_scaling: None,
        },
        bindings: baked(vec![
            Binding::ArenaSlot {
                slot: slot.get(),
                binding_index: 0,
            },
            Binding::Runtime {
                kind: RuntimeBindingKind::SampleIndices,
                binding_index: 1,
            },
            Binding::Runtime {
                kind: RuntimeBindingKind::NumSampleRowsU32,
                binding_index: 2,
            },
        ]),
    }
}

/// `kv_stage`'s threads per threadgroup for a page of `page_rows` rows: a simdgroup a row, up to a
/// threadgroup's [`MAX_SIMDGROUPS_PER_THREADGROUP`]; past it the simdgroups take the rows in turn.
pub fn kv_stage_threads_per_threadgroup(page_rows: u32) -> u32 {
    32 * page_rows.min(MAX_SIMDGROUPS_PER_THREADGROUP)
}

/// Int8 prefill: the per-layer staging command — the layer's cached K (or V) rows for every
/// sequence of the step, decoded and rotated back into the fp16 scratch (`kv_stage`). The grid
/// (block-table width, num_kv_heads, num_seqs) is overridden by the worker per forward; the baked
/// shape is a placeholder.
fn kv_stage_command(
    p: &ModelFacts,
    layer: u32,
    operand: KvOperand,
    mask: AttnMask,
    bucket_m: u32,
) -> Result<LoweredCommand, LoweringError> {
    let global = masked(p, mask)?;
    Ok(LoweredCommand {
        kernel: KernelId::KvStage,
        library: "attention",
        function: pick_specialized_symbol("kv_stage_f16", "kv_stage_bf16", p.act_dtype()),
        constants: super::kernel_constants::KvStageConstants {
            head_dim: super::ids::HeadDim::new(global.head_dim().get()),
            num_kv_heads: super::ids::NumKvHeads::new(global.kv_heads().get()),
            block_size: super::ids::BlockSize::new(global.page().get()),
            blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
            window: super::ids::AttnWindow::new(match mask {
                AttnMask::Causal => 0,
                AttnMask::SlidingWindow { window } => window.get() as i32,
            }),
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (1, global.kv_heads().get(), bucket_m),
            threads_per_threadgroup: (kv_stage_threads_per_threadgroup(global.page().get()), 1, 1),
            m_scaling: None,
        },
        bindings: super::kernel_bindings::KvStageBindingSet {
            kv_layer: super::ids::LayerId::new(layer),
            operand,
        }
        .into_baked(),
    })
}

/// `Binding::Runtime`s for `kinds`, bound from index `first`.
fn runtime_at(first: u8, kinds: impl IntoIterator<Item = RuntimeBindingKind>) -> Vec<Binding> {
    (first..)
        .zip(kinds)
        .map(|(binding_index, kind)| Binding::Runtime {
            kind,
            binding_index,
        })
        .collect()
}

/// A KV writer's folded-in int8 encode ([`KvWrite::PoolAndPacked`]): the layer's int8 store, as
/// the writer's constant and the bindings it adds from 16 (`kv_writer.h`'s
/// `KV_WRITER_INT8_BUFFERS`). `None` for a writer that writes the pool alone.
fn kv_writer_codec(
    write: KvWrite,
    layer: LayerId,
    layer_offset: u32,
) -> Option<(super::kernel_constants::KvInt8Constants, Vec<Binding>)> {
    use RuntimeBindingKind as RB;
    if matches!(write, KvWrite::Pool | KvWrite::None) {
        return None;
    }
    let li = super::ids::LayerId::new(layer.get() + layer_offset);
    let bindings = runtime_at(
        16,
        [
            RB::KvCodesK { layer: li },
            RB::KvScalesK { layer: li },
            RB::KvCodesV { layer: li },
            RB::KvScalesV { layer: li },
        ],
    );
    Some((super::kernel_constants::KvInt8Constants, bindings))
}

/// The slots of a decode attention running its KV writer (`attention.metal`'s
/// `ATTN_FOLD_ROT_DIM` / `ATTN_FOLD_PAIR_OFF`): the writer's rotation, set only on such a command.
const ATTN_FOLD: (u16, u16) = (19, 20);

/// Where a decode attention running its KV writer (`attention.metal`'s `ATTN_FOLD`) binds the
/// writer's buffers, by the writer's binding index (`rope.metal`): `None` where the attention
/// binds that buffer itself — the query it ropes in place, the layer's cache and int8 store.
const FOLD_WRITER_BINDINGS: [(u8, Option<u8>); 12] = [
    (0, None),
    (1, Some(17)),
    (2, Some(18)),
    (3, Some(21)),
    (4, Some(19)),
    (5, Some(13)),
    (6, None),
    (7, None),
    (16, None),
    (17, None),
    (18, None),
    (19, None),
];

/// The decode attention `attention` running its KV `writer`'s work (`MetalFusion::RopedAttention`):
/// its own constants and bindings, the writer's rotation ([`ATTN_FOLD`], from the writer's slots
/// 3 / 6), and the writer's buffers where [`FOLD_WRITER_BINDINGS`]
/// places them. `None` when the writer binds a buffer the table has no place for, or one the
/// attention already binds there to another.
fn roped_attention_command(
    attention: &LoweredCommand,
    writer: &LoweredCommand,
) -> Option<LoweredCommand> {
    let writer_constant = |slot: u16| writer.constants.iter().find(|c| c.index == slot);
    let (rot_dim, pair_off) = (writer_constant(3)?, writer_constant(6)?);
    let mut constants = attention.constants.to_vec();
    constants.extend([
        ConstantValue::uint(ATTN_FOLD.0, rot_dim.bits),
        ConstantValue::uint(ATTN_FOLD.1, pair_off.bits),
    ]);
    let mut bindings = attention.bindings.to_vec();
    for b in writer.bindings.iter() {
        let (_, to) = FOLD_WRITER_BINDINGS
            .iter()
            .find(|(from, _)| *from == b.index())?;
        let Some(to) = *to else {
            continue;
        };
        let moved = b.at(to);
        match attention.bindings.iter().find(|a| a.index() == to) {
            Some(a) if *a == moved => {}
            Some(_) => return None,
            None => bindings.push(moved),
        }
    }
    // The int8 split runs the writer in one threadgroup past its splits.
    let (x, y, z) = attention.dispatch.threadgroups;
    let writer_threadgroup = u32::from(attention.kernel == KernelId::AttentionDecodeInt8);
    Some(LoweredCommand {
        constants: baked(constants),
        bindings: baked(bindings),
        dispatch: DispatchShape {
            threadgroups: (x, y, z + writer_threadgroup),
            ..attention.dispatch
        },
        ..*attention
    })
}

/// The rope-once scratch's bytes, `dims` multiplied wide: refused at the KV cap rung `block_cap`
/// when they exceed the 32-bit sizes its kernels bind.
fn roped_k_bytes(dims: [u32; 5], block_cap: u32) -> Result<u32, LoweringError> {
    let bytes = dims.iter().try_fold(1u64, |b, &d| b.checked_mul(d.into()));
    let bytes = bytes.and_then(|b| u32::try_from(b).ok());
    bytes.ok_or(LoweringError::ScratchTooLarge {
        scratch: super::lowered::RungScratch::RopedK,
        block_cap: super::ids::MaxBlocksPerSeq::new(block_cap),
    })
}

/// The column window a [`slice_cols_command`] copies: `width` columns from `offset` of each
/// `in_width`-wide row.
#[derive(Clone, Copy)]
struct ColWindow {
    offset: crate::tape::step::ColOffset,
    in_width: ActivationWidth,
    width: ActivationWidth,
}

/// `input`'s `width` columns from `offset` of each `in_width`-wide row of its `eff_m` rows, into
/// `out`.
fn slice_cols_command(
    p: &ModelFacts,
    input: Slot,
    out: Slot,
    ColWindow {
        offset,
        in_width,
        width,
    }: ColWindow,
    eff_m: u32,
    bucket_m: u32,
) -> LoweredCommand {
    let n = eff_m * width.get();
    LoweredCommand {
        kernel: KernelId::SliceCols,
        library: "slice_cols",
        function: pick_specialized_symbol("slice_cols_f16", "slice_cols_bf16", p.act_dtype()),
        constants: super::kernel_constants::SliceColsConstants {
            in_cols: in_width,
            offset,
            cols: width,
            elements: super::ids::ElementCount::new(n),
        }
        .into_baked(),
        dispatch: {
            let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
            d.m_scaling = Some(MScaling {
                set_axis: None,
                axis: MScaleAxis::X,
                bucket_m: super::ids::BucketM::new(bucket_m),
            });
            d
        },
        bindings: baked(vec![
            Binding::ArenaSlot {
                slot: input.get(),
                binding_index: 0,
            },
            Binding::ArenaSlot {
                slot: out.get(),
                binding_index: 1,
            },
        ]),
    }
}

/// The simdgroup steel paged attention's Q rows a threadgroup; a NAX instantiation carries its own
/// (`NaxTile::bq`).
const BQ_STEEL: u32 = 32;

/// The rows an MLA attention runs over: its bucket's, the `eff_m` of them it dispatches, and
/// whether the bucket attends chunk by chunk.
#[derive(Clone, Copy)]
struct MlaRows {
    chunked: bool,
    bucket_m: u32,
    eff_m: u32,
}

/// An MLA attention's commands (`mla.metal`, `mla_nax.metal`): the absorbed attention over the
/// layer's cache into `out`, tiled in a prefill-shaped bucket, else row-parallel (partitioned,
/// with its merge, where its keys split). With `lse` (a byte offset of the op scratch) it attends
/// to each sequence's cached prefix alone and writes each (row, head)'s log-sum-exp there: the
/// un-absorbed form's prefix half.
fn mla_attend(
    p: &ModelFacts,
    profile: Option<&crate::tape::targets::MetalTargetProfile>,
    (q_latent, q, out): (u32, u32, u32),
    (mla, kv_layer): (&crate::tape::step::Mla, super::ids::LayerId),
    MlaRows {
        chunked,
        bucket_m,
        eff_m,
    }: MlaRows,
    lse: Option<u32>,
    splitk_scratch_bytes: &mut u32,
) -> Result<Vec<LoweredCommand>, LoweringError> {
    use super::kernel_constants::MlaReach;
    let reach = match lse {
        Some(_) => MlaReach::Prefix,
        None => MlaReach::Causal,
    };
    let lse = |binding_index| {
        lse.map(|byte_offset| Binding::MoeScratch {
            binding_index,
            byte_offset,
        })
    };
    let runtime = |kind, binding_index| Binding::Runtime {
        kind,
        binding_index,
    };
    let cache = mla_cache(p, attention_blocks_per_chunk(chunked))?;
    let attend_bindings = || {
        [
            Binding::ArenaSlot {
                slot: q_latent,
                binding_index: 1,
            },
            Binding::ArenaSlot {
                slot: q,
                binding_index: 2,
            },
            runtime(RuntimeBindingKind::SeqUsedK, 3),
            runtime(RuntimeBindingKind::BlockTable { layer: kv_layer }, 4),
            runtime(RuntimeBindingKind::KvCacheK { layer: kv_layer }, 5),
            runtime(RuntimeBindingKind::KvCacheV { layer: kv_layer }, 6),
            runtime(RuntimeBindingKind::CuSeqlensQ, 7),
        ]
    };
    // A prefill-shaped bucket's queries tile: a threadgroup takes a block of a sequence's
    // queries (its rows' heads, which share every cached row) on the matrix unit where the
    // chip has one and its kernel takes the shape, else on the simdgroup MMA.
    let tiles = (bucket_m > crate::op_abi::METAL_VERIFY_ROWS)
        .then(|| {
            use super::kernel_constants::MlaTileUnit as U;
            let nax = profile.is_some_and(|p| crate::tape::targets::is_nax_capable(p.generation));
            let units = [U::Matrix, U::Simdgroup];
            (units.into_iter())
                .filter(|u| nax || *u == U::Simdgroup)
                .find_map(|u| super::kernel_constants::MlaAttendTiles::new(u, mla, &cache))
        })
        .flatten();
    if let Some(tiles) = tiles {
        let queries = tiles.queries().get();
        let (library, function) = tiles.kernel(p.act_dtype());
        let mut bindings = vec![Binding::ArenaSlot {
            slot: out,
            binding_index: 0,
        }];
        bindings.extend(attend_bindings());
        bindings.extend(lse(9));
        return Ok(vec![LoweredCommand {
            kernel: KernelId::MlaAttend,
            library,
            function,
            constants: super::kernel_constants::MlaConstants {
                mla: *mla,
                cache: Some(cache),
                attend: Some(super::kernel_constants::MlaAttend {
                    kernel: super::kernel_constants::MlaAttendKernel::Tiles(tiles),
                    reach,
                }),
                row: None,
            }
            .into_baked(),
            // One grid-Z layer a sequence: a threadgroup's queries never straddle two.
            dispatch: DispatchShape {
                threadgroups: ((bucket_m * mla.heads().get()).div_ceil(queries), 1, 1),
                threads_per_threadgroup: (tiles.threads().get(), 1, 1),
                m_scaling: Some(crate::tape::lowered::MScaling {
                    set_axis: Some(crate::tape::lowered::SetAxis::Seqs(
                        crate::tape::lowered::MScaleAxis::Z,
                    )),
                    axis: crate::tape::lowered::MScaleAxis::X,
                    bucket_m: super::ids::BucketM::new(bucket_m),
                }),
            },
            bindings: baked(bindings),
        }]);
    }
    let tiling = mla_attend_tiling(mla.heads().get(), mla.latent().get(), bucket_m)?;
    let parts = tiling.parts.get();
    let constants = || {
        super::kernel_constants::MlaConstants {
            mla: *mla,
            cache: Some(cache),
            attend: Some(super::kernel_constants::MlaAttend {
                kernel: super::kernel_constants::MlaAttendKernel::Rows(tiling),
                reach,
            }),
            row: None,
        }
        .into_baked()
    };
    let m_scaling = Some(crate::tape::lowered::MScaling {
        set_axis: None,
        axis: crate::tape::lowered::MScaleAxis::X,
        bucket_m: super::ids::BucketM::new(bucket_m),
    });
    let output = Binding::ArenaSlot {
        slot: out,
        binding_index: 0,
    };
    // A partitioned attention writes its partials, a merge reads them into the output.
    let (written, partials) = match parts {
        1 => (output, None),
        _ => (
            Binding::Scratch { binding_index: 8 },
            Some(4 * bucket_m * mla.heads().get() * parts * tiling.partial.get()),
        ),
    };
    let attend = LoweredCommand {
        kernel: KernelId::MlaAttend,
        library: "mla",
        function: pick_specialized_symbol("mla_attend_f16", "mla_attend_bf16", p.act_dtype()),
        constants: constants(),
        dispatch: DispatchShape {
            threadgroups: (eff_m, mla.heads().get() / tiling.heads_per_tg.get(), parts),
            threads_per_threadgroup: (32 * tiling.simdgroups.get(), 1, 1),
            m_scaling,
        },
        bindings: baked(
            std::iter::once(written)
                .chain(attend_bindings())
                .chain(lse(9))
                .collect(),
        ),
    };
    let Some(bytes) = partials else {
        return Ok(vec![attend]);
    };
    *splitk_scratch_bytes = (*splitk_scratch_bytes).max(bytes);
    let merge = LoweredCommand {
        kernel: KernelId::MlaAttendMerge,
        library: "mla",
        function: pick_specialized_symbol(
            "mla_attend_merge_f16",
            "mla_attend_merge_bf16",
            p.act_dtype(),
        ),
        constants: constants(),
        dispatch: DispatchShape {
            threadgroups: (eff_m, mla.heads().get(), 1),
            threads_per_threadgroup: (tiling.merge_threads.get(), 1, 1),
            m_scaling,
        },
        bindings: baked(
            [output, Binding::Scratch { binding_index: 1 }]
                .into_iter()
                .chain(lse(2))
                .collect(),
        ),
    };
    Ok(vec![attend, merge])
}

/// What [`mla_own_rows`] reads beside the bucket: the un-absorbed step, its cache's geometry, the
/// two decompressions' weights and the op-scratch offset of the prefix's log-sum-exps.
struct MlaOwnRows<'a> {
    f: &'a crate::tape::step::MlaUnabsorbed,
    cache: super::kernel_constants::MlaCacheConstants,
    values: SourceIx,
    keys: SourceIx,
    lse_at: u32,
}

/// The own-rows half of an MLA attention's un-absorbed form
/// ([`MlaUnabsorbed`](crate::tape::step::MlaUnabsorbed)): each row's rotated shared key into its
/// heads' rope parts, the step's latents decompressed per head through the query embedding (the
/// keys' un-rotated parts) and the output unembedding (the values), and the dense attention over
/// them, its softmax continuing the prefix's from `out` (the prefix's unembedded attention) and
/// the log-sum-exps at `lse_at` of the op scratch. The keys and values follow in the op scratch,
/// `heads * head` lanes a row. On a matrix unit the attention is its paged attention's dense mode
/// where that tiles the head, and the decompressions its matmuls where they take the shape.
fn mla_own_rows(
    p: &ModelFacts,
    profile: Option<&crate::tape::targets::MetalTargetProfile>,
    MlaOwnRows {
        f,
        cache,
        values,
        keys,
        lse_at,
    }: MlaOwnRows<'_>,
    (bucket_m, fewest_rows): (u32, std::num::NonZeroU32),
    layer_offset: u32,
    moe_scratch_bytes: &mut u32,
) -> Result<Vec<LoweredCommand>, LoweringError> {
    let (latent_slot, k_pe, q, out) = (
        f.latent.get(),
        f.k_pe.get(),
        f.q.get(),
        f.unembed.output.get(),
    );
    let (mla, kv_layer) = (
        f.mla,
        super::ids::LayerId::new(f.layer.get() + layer_offset),
    );
    use super::ids::{KDimI32, MDimI32, NDimI32, NumQHeads};
    use super::kernel_constants::{AffineCodes, AffineHeadQmmTConstants, AffineQmmTConstants};
    let (heads, latent) = (mla.heads().get(), mla.latent().get());
    let (nope, head) = (mla.nope().get(), mla.q_head());
    let nax = profile.filter(|p| crate::tape::targets::is_nax_capable(p.generation));
    let tile = nax.and_then(|_| crate::steel_paged::NaxTile::dense(head, cache.block_size.get()));
    let runtime = |kind, binding_index| Binding::Runtime {
        kind,
        binding_index,
    };
    // The op scratch past the log-sum-exps: the keys, then the values.
    let rows = bucket_m.next_multiple_of(BQ_STEEL);
    let align = |b: u32| b.next_multiple_of(256);
    let k_at = align(lse_at + 4 * rows * heads);
    let v_at = k_at + align(2 * rows * heads * head);
    *moe_scratch_bytes = (*moe_scratch_bytes).max(v_at + 2 * rows * heads * head);
    let scratch = |byte_offset, binding_index| Binding::MoeScratch {
        binding_index,
        byte_offset,
    };
    let by_rows = |axis| {
        Some(MScaling {
            set_axis: None,
            axis,
            bucket_m: super::ids::BucketM::new(bucket_m),
        })
    };
    let threads = mla_row_threads(heads * mla.rope().get());
    let own_keys = LoweredCommand {
        kernel: KernelId::MlaOwnKeys,
        library: "mla",
        function: pick_specialized_symbol("mla_own_keys_f16", "mla_own_keys_bf16", p.act_dtype()),
        constants: super::kernel_constants::MlaConstants {
            mla,
            cache: None,
            attend: None,
            row: Some(mla_row(p, threads)?),
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (bucket_m, 1, 1),
            threads_per_threadgroup: (threads.get(), 1, 1),
            m_scaling: by_rows(MScaleAxis::X),
        },
        bindings: baked(vec![
            Binding::ArenaSlot {
                slot: k_pe,
                binding_index: 0,
            },
            scratch(k_at, 1),
        ]),
    };
    // A head's decompression: every head reads the whole latent row (stride 0).
    let decompress = |ix: SourceIx,
                      layer: LayerId,
                      (library, function): (&'static str, &'static str),
                      (tg, tpg): ((u32, u32, u32), (u32, u32, u32)),
                      n: u32,
                      out_at: u32,
                      out_stride| {
        let mut bindings =
            affine_weight_bindings(ix, super::ids::LayerId::new(layer.get() + layer_offset))
                .to_vec();
        bindings.extend([
            Binding::ArenaSlot {
                slot: latent_slot,
                binding_index: 3,
            },
            scratch(out_at, 4),
        ]);
        LoweredCommand {
            kernel: KernelId::HeadMatmul,
            library,
            function,
            constants: AffineHeadQmmTConstants {
                qmm: AffineQmmTConstants {
                    k: KDimI32::new(latent as i32),
                    n: NDimI32::new(n as i32),
                    m: MDimI32::new(bucket_m as i32),
                    codes: AffineCodes::AsWritten,
                },
                heads: NumQHeads::new(heads),
                in_stride: RowStride::new(0),
                out_stride,
            }
            .into_baked(),
            dispatch: DispatchShape {
                threadgroups: tg,
                threads_per_threadgroup: tpg,
                m_scaling: by_rows(MScaleAxis::Y),
            },
            bindings: baked(bindings),
        }
    };
    // The keys' un-rotated parts: the query embedding's weight read untransposed, on the matrix
    // unit where it takes the shape.
    let (dequant, scale) = (dequant_dtype_for(p), scale_dtype_for(p));
    let (k_kernel, k_shape) = match nax.and_then(|_| QmmNNax::at(nope, latent, f.keys)) {
        Some(kernel) => (
            ("quantized_qmm_nax", kernel.symbol(dequant, scale)),
            QmmNNax::dispatch(bucket_m, nope, heads),
        ),
        None => (
            ("quantized_qmm", f.keys.symbol(dequant, scale)),
            qmm_t_dispatch_shape(QmmTKernel::Standard, bucket_m, nope, heads),
        ),
    };
    let k = decompress(
        keys,
        f.embed,
        k_kernel,
        k_shape,
        nope,
        k_at,
        Some(RowStride::new(head)),
    );
    // The values: the output unembedding's own matmul, of the step's latents.
    let (bits, group_size) = f.values.format();
    let v_kernel = match nax {
        Some(_) => QmmTKernel::from(pick_qmm_t_batch_kernel(
            bucket_m,
            fewest_rows,
            head,
            latent,
            group_size,
            true,
        )),
        None => QmmTKernel::Standard,
    };
    let v = decompress(
        values,
        f.unembed.layer,
        qmm_t_symbol(p, nax, v_kernel, bits, group_size, head),
        qmm_t_dispatch_shape(v_kernel, bucket_m, head, heads),
        head,
        v_at,
        None,
    );
    let tag = match p.act_dtype() {
        MetalDtype::Bf16 => "bf16",
        _ => "f16",
    };
    // The matrix unit's paged attention, its tile's constants after the family's, its dense values
    // at binding 11 and the log-sum-exps at 12; else the simdgroup steel one's, at 10 and 11.
    let (library, function, bq, threads, v_binding) = match tile {
        Some(t) => (
            "attention_steel_nax_paged",
            t.symbol(tag),
            t.bq(),
            t.threads(),
            11,
        ),
        None => (
            "attention_steel_paged",
            f.head.symbol(p.act_dtype() == MetalDtype::Bf16),
            BQ_STEEL,
            128,
            10,
        ),
    };
    let constants: Vec<ConstantValue> = super::kernel_constants::AttentionPrefillPagedConstants {
        geom: super::continuation_witness::KvGeometry::resolve(
            super::continuation_witness::KvAxis::FullSeqUsed,
        ),
        head_dim: super::ids::HeadDim::new(head),
        num_q_heads: NumQHeads::new(heads),
        num_kv_heads: super::ids::NumKvHeads::new(heads),
        attn_scale: super::ids::AttnScale::new(mla.scale().get()),
        block_size: cache.block_size,
        blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
        window: super::ids::AttnWindow::new(0),
        debug_mode: Some(super::ids::AttnDebugMode::new(0)),
        rot_dim: None,
        pair_off: None,
        rope_on_read: None,
        k_scratch: None,
        self_only: None,
        sinks: None,
        dense: Some(1),
    }
    .into();
    let attend = LoweredCommand {
        kernel: KernelId::AttentionPrefillSdpaPaged,
        library,
        function,
        constants: baked(
            constants
                .into_iter()
                .chain(tile.map(|t| t.constants()).into_iter().flatten())
                .collect(),
        ),
        dispatch: steel_paged_dispatch(heads, bucket_m, bq, threads),
        bindings: baked(vec![
            Binding::ArenaSlot {
                slot: out,
                binding_index: 0,
            },
            Binding::ArenaSlot {
                slot: q,
                binding_index: 1,
            },
            runtime(RuntimeBindingKind::CuSeqlensQ, 2),
            runtime(RuntimeBindingKind::SeqUsedK, 3),
            runtime(RuntimeBindingKind::BlockTable { layer: kv_layer }, 4),
            runtime(RuntimeBindingKind::KvCacheK { layer: kv_layer }, 5),
            runtime(RuntimeBindingKind::KvCacheV { layer: kv_layer }, 6),
            scratch(k_at, 7),
            scratch(v_at, v_binding),
            scratch(lse_at, v_binding + 1),
        ]),
    };
    Ok(vec![own_keys, k, v, attend])
}

/// A command that computes batch row 0 only ([`SeqScope::RowZero`]: the
/// rope-once pair, whose scratch holds one sequence's keys) runs on single-sequence steps only. The step's per-row
/// paged attentions serve steps with several sequences: one reading the
/// cache's roped K as is takes the steps without unrotated span blocks, and
/// one binding cos_sin, re-roping those blocks as it reads, takes the rest (or
/// every such step, when it is alone). A step with a row-zero command and no
/// re-roping per-row twin is refused. Every other command is left as it is.
fn route_by_sequence_count(
    index: usize,
    cmds: Vec<GatedCommand>,
) -> Result<Vec<GatedCommand>, LoweringError> {
    use crate::tape::lowered::RuntimeGate::{
        self, OnlyIfLaneRows, OnlyIfOneSequence, OnlyIfUnrotatedBlocks, UnlessLaneRows,
        UnlessOneSequence, UnlessUnrotatedBlocks,
    };
    use crate::tape::lowered::SeqScope::{AllRows, RowZero};
    // A row-zero command is a dispatch ([`TapeCommand::seq_scope`]).
    let row_zero = cmds
        .iter()
        .find_map(|c| (c.dispatch()).filter(|c| c.seq_scope() == RowZero));
    let Some(row_zero) = row_zero else {
        return Ok(cmds);
    };
    let per_row = |c: &TapeCommand| {
        c.kernel() == Some(KernelId::AttentionPrefillSdpaPaged) && c.seq_scope() == AllRows
    };
    // A paged attention re-ropes where it binds its rotary table (cos_sin) — not wherever it binds a
    // model source: gpt-oss's sinks are one too (slot 9), and counting them made its plain twin read
    // as re-roping, so a step of several sequences ran both twins, the sdpa-paged one ~35x the NAX's.
    let reropes = |c: &TapeCommand| {
        c.bindings().any(|b| {
            matches!(b, Binding::Source { binding_index, .. }
                if binding_index == super::kernel_bindings::PREFILL_ROPE_ON_READ_SLOT)
        })
    };
    let twins = || cmds.iter().map(|c| &c.command).filter(|c| per_row(c));
    if !twins().any(reropes) {
        return Err(LoweringError::RowZeroWithoutPerRowTwin {
            index,
            kernel: row_zero.kernel,
        });
    }
    let plain = twins().any(|c| !reropes(c));
    // A verify step's lanes' attention (`verify_lane_attention`) takes the plain twin's steps
    // whose every sequence holds a lane's rows at most; the plain twin keeps the rest.
    let lane = |c: &TapeCommand| {
        matches!(
            c.kernel(),
            Some(
                KernelId::AttentionVerifyPack
                    | KernelId::AttentionVerifySplit
                    | KernelId::AttentionDecodeCombine
            )
        )
    };
    let lanes = cmds.iter().any(|c| lane(&c.command));
    Ok(cmds
        .into_iter()
        .map(|c| {
            let only: &[RuntimeGate] = match c.command.seq_scope() {
                RowZero => &[OnlyIfOneSequence],
                AllRows if lane(&c.command) => {
                    &[UnlessOneSequence, UnlessUnrotatedBlocks, OnlyIfLaneRows]
                }
                AllRows if !per_row(&c.command) => return c,
                AllRows if !reropes(&c.command) && lanes => {
                    &[UnlessOneSequence, UnlessUnrotatedBlocks, UnlessLaneRows]
                }
                AllRows if !reropes(&c.command) => &[UnlessOneSequence, UnlessUnrotatedBlocks],
                AllRows if plain => &[UnlessOneSequence, OnlyIfUnrotatedBlocks],
                AllRows => &[UnlessOneSequence],
            };
            GatedCommand::gated(c.command, RuntimeGate::and(c.gate, only))
        })
        .collect())
}

/// On a NAX device, the small-M matrix-unit twin of an MLX-affine 4-bit
/// `AffineQmm` in a bucket that can see a `SMALL_M_TOKENS` step: the twin runs
/// on those steps (`OnlyIfSmallMTokens`) and the instruction's own GEMM on
/// every other (`UnlessSmallMTokens`). The twin computes the bare product, so a
/// matmul whose ends were folded into it (its input's norm, its bias, scale or
/// residual add) has none: its own matvec runs on every step.
fn route_small_m(
    p: &ModelFacts,
    step: &MetalStep,
    cmds: Vec<GatedCommand>,
    bucket_m: u32,
    w: RowSources<'_>,
    reading: CodesReading<'_>,
    splitk_scratch_bytes: &mut u32,
) -> Result<Vec<GatedCommand>, LoweringError> {
    let class = reading.class;
    use crate::tape::lowered::RuntimeGate::{OnlyIfSmallMTokens, UnlessSmallMTokens};
    // A sample-rows step lowered its matmul, twin included.
    let (MetalStep::AffineQmm(g) | MetalStep::SampleRows(SampledMatmul::Affine(g), _)) = *step
    else {
        return Ok(cmds);
    };
    let AffineMatmul {
        input: in_slot,
        output: out_slot,
        layer,
        n,
        k,
        group_size: group,
        bits: AffineBits::B4,
        ends:
            QmvEnds {
                norm: None,
                bias: None,
                scale: None,
                residual: false,
            },
        ..
    } = g
    else {
        return Ok(cmds);
    };
    let (in_slot, out_slot, n, k) = (in_slot.get(), out_slot.get(), n.get(), k.get());
    let group_size = group.get();
    // The weight this row's matmul binds — its vote is every reader's (`CodesReading::codes`).
    let ix = w.of(WeightKind::Linear, 0)?;
    // The small-M kernels read the codes as stored, signed (offset-8). The bf16 twin
    // (`AffineQmmSmallM`) reads them row-major only: planes codes take the W4A8 tile below.
    let codes = reading.codes(p, ix, 4, k, group);
    let tile = match SmallMTile::for_bucket(bucket_m) {
        Some(tile) if codes.signed() && n.is_multiple_of(SMALL_M_TILE_COLS) => tile,
        _ => return Ok(cmds),
    };
    // The twin pays where the bucket's own matvec streams the weights more than once. The wide
    // band streams them once a vector tile, and where one tile covers the bucket the twin's
    // padded matrix tile only costs more (`qmv_rows_probe_test`, Qwen3.6-35B-A3B's 4-row bucket,
    // µs base M5 / M5 Max, wide vs twin: lm_head 2182 / 540 vs 2333 / 604, gdn out_proj
    // 70.8 / 31.8 vs 71.1 / 90.1; its 8-row bucket streams them twice, lm_head 4368 / 1049 vs
    // 2369 / 572).
    // A narrow projection's fast matvec runs every step its bucket's rows see
    // (`narrow_matvec`): the twin's padded tile costs it 3x (`narrow_projection_at_verify_buckets`,
    // 48 x 5120 at 16 rows, µs: fast 6.8, twin 25.7).
    if narrow_matvec(n, k, 4, bucket_m) {
        return Ok(cmds);
    }
    let wide = cmds
        .iter()
        .any(|c| c.command.kernel() == Some(KernelId::AffineQmvWide));
    if wide && pick_qmv_kernel_wide(n, k, 4, bucket_m, true).weight_streams(bucket_m) == 1 {
        return Ok(cmds);
    }
    // On a chip of the wide class, a twin of at most one threadgroup a core (of the fewest the class
    // holds) leaves most of them idle, and the bucket's own matvec, of twice its threadgroups, each
    // streaming less, runs the projection sooner: its weights are too few for the second stream to
    // cost what the latency does. A 40-core chip emulated by width at bucket 8, wide against twin µs
    // (`affine_staged_test`): drafter conv proj and each of the shared expert's gate and up 512 x 2048
    // 6.3 / 8.1, GDN a, b 32 x 2048 5.9 / 8.1; at 128 threadgroups the twin is as fast (shared down
    // 2048 x 512, 4.6 / 4.7) and past them faster (out_proj 2048 x 4096, 23.8 / 18.7). A 10-core
    // base M5 at full width runs the twin faster (shared down 22.9 / 16.6), and its class keeps it.
    if wide
        && class == crate::tape::lowered::GenClass::M5Wide
        && n / SMALL_M_TILE_COLS <= crate::tape::lowered::M5_WIDE_MIN_CORES
    {
        return Ok(cmds);
    }
    // On the wide class, a bucket whose own GEMM is W4A8 multiplies the small-M step's rows in a
    // 16-row tile of it (`W4a8Gemm::SmallM`) behind the same pre-pass, which then runs on every
    // step. The bf16 twin re-reads its bf16 rows twice a 16-column tile, 7 bytes a weight byte,
    // and its matrix unit streams them at ~2 TB/s: Qwen3.8-27B's 16-row verify ran every
    // projection at 280-300 GB/s, lm_head included (`small_m_verify_probe_test`, 16 rows in the
    // 64-row bucket, µs bf16 twin / W4A8 16-row: gate/up 17408 x 5120 198 / 151, MLP down
    // 5120 x 17408 212 / 146, gdn qkv 10240 x 5120 117 / 89, gdn z 6144 x 5120 75 / 53, k and v
    // 1024 x 5120 29 / 16, lm_head 248320 x 5120 2406 / 1361; the pre-pass 8-9 a matmul's
    // activation). Unmeasured below the wide class.
    let w4a8 =
        (cmds.iter()).find_map(|c| (c.dispatch()).filter(|c| c.kernel == KernelId::AffineQmmW4a8));
    let small_w4a8 = (w4a8.zip(W4a8Gemm::for_small_m(n, k, bucket_m)))
        .filter(|_| class == crate::tape::lowered::GenClass::M5Wide);
    if let Some((&gemm, kernel)) = small_w4a8 {
        let small_m = LoweredCommand {
            function: kernel.static_name(dequant_dtype_for(p), scale_dtype_for(p), group_size),
            dispatch: DispatchShape {
                threadgroups: (n / kernel.cols(), bucket_m / kernel.rows(), 1),
                threads_per_threadgroup: (32 * kernel.simdgroups(), 1, 1),
                ..gemm.dispatch
            },
            ..gemm
        };
        return Ok(cmds
            .into_iter()
            .map(|c| match c.command.kernel() {
                Some(KernelId::AffineQmmW4a8) => GatedCommand::gated(c.command, UnlessSmallMTokens),
                _ => c,
            })
            .chain([GatedCommand::gated(small_m, OnlyIfSmallMTokens)])
            .collect());
    }
    // On the wide class, a bucket short of the 16-row W4A8 tile (the 8-row bucket, whose own
    // GEMM is the wide matvec) runs its small-M step through the same tile behind a pre-pass of
    // its own, both on that step alone: the pre-pass writes a scratch laid out for the tile's 16
    // rows, the GEMM stores the bucket's (`affine_qmm_w4a8_splitk`, `M < TM`). The bf16 twin's
    // 8-row tile re-reads its bf16 rows twice a 16-column tile (`row8_verify_probe_test`, 8 live
    // rows in the 8-row bucket, µs twin / pre-pass + W4A8 16-row: gate/up 158 / 151, MLP down
    // 170 / 148, o_proj 61 / 53, gdn qkv 97 / 90, gdn z 63 / 53, q+gate 116 / 114, k and v
    // 24 / 17, lm_head 1641 / 1384). The pre-pass is shared by the matmuls of one activation.
    let short = (W4a8Gemm::for_small_m(n, k, bucket_m)).filter(|_| {
        class == crate::tape::lowered::GenClass::M5Wide
            && bucket_m <= W4A8_SMALL_M_ROWS
            && group.nax().is_some()
            && k.is_multiple_of(64)
    });
    if let Some(kernel) = short {
        let (dtype, rows) = (dequant_dtype_for(p), W4A8_SMALL_M_ROWS);
        *splitk_scratch_bytes = (*splitk_scratch_bytes).max(w4a8_scratch_bytes(rows, k));
        let scaling = Some(crate::tape::lowered::MScaling {
            set_axis: None,
            axis: crate::tape::lowered::MScaleAxis::Y,
            bucket_m: super::ids::BucketM::new(bucket_m),
        });
        let quant = LoweredCommand {
            kernel: KernelId::AffineW4a8Quant,
            library: "quantized_qmm_nax",
            function: w4a8_quant_static_name(W4a8Rows::Dense, dtype),
            // The scratch's rows are the tile's: the GEMM reads its chunk scales past them.
            constants: baked(
                [
                    ConstantValue::int(0, k as i32),
                    ConstantValue::int(2, rows as i32),
                ]
                .into_iter()
                .chain(codes.constant())
                .collect(),
            ),
            dispatch: DispatchShape {
                threadgroups: ((k / 64).div_ceil(16), bucket_m, 1),
                threads_per_threadgroup: (128, 1, 1),
                m_scaling: scaling,
            },
            bindings: baked(vec![
                Binding::ArenaSlot {
                    slot: in_slot,
                    binding_index: 0,
                },
                Binding::Scratch { binding_index: 1 },
            ]),
        };
        let mut bindings =
            affine_qmm_bindings(in_slot, out_slot, layer, w.of(WeightKind::Linear, 0)?);
        for b in bindings.iter_mut() {
            if matches!(
                b,
                Binding::ArenaSlot {
                    binding_index: 3,
                    ..
                }
            ) {
                *b = Binding::Scratch { binding_index: 3 };
            }
        }
        let gemm = LoweredCommand {
            kernel: KernelId::AffineQmmW4a8,
            library: "quantized_qmm_nax",
            function: kernel.static_name(dtype, scale_dtype_for(p), group_size),
            constants: super::kernel_constants::AffineQmmTConstants {
                k: super::ids::KDimI32::new(k as i32),
                n: super::ids::NDimI32::new(n as i32),
                m: super::ids::MDimI32::new(bucket_m as i32),
                codes,
            }
            .into_baked(),
            dispatch: DispatchShape {
                threadgroups: (n / kernel.cols(), 1, 1),
                threads_per_threadgroup: (32 * kernel.simdgroups(), 1, 1),
                m_scaling: scaling,
            },
            bindings: baked(bindings),
        };
        // The pre-pass first, so the next matmul of the activation reads its scratch as it is.
        return Ok([GatedCommand::gated(quant, OnlyIfSmallMTokens)]
            .into_iter()
            .chain(
                cmds.into_iter()
                    .map(|c| GatedCommand::gated(c.command, UnlessSmallMTokens)),
            )
            .chain([GatedCommand::gated(gemm, OnlyIfSmallMTokens)])
            .collect());
    }
    // The bf16 twin reads the codes row-major: a planes weight's small-M step keeps the bucket's
    // own matmul.
    if matches!(codes, super::kernel_constants::AffineCodes::Planes { .. }) {
        return Ok(cmds);
    }
    let small_m = LoweredCommand {
        kernel: KernelId::AffineQmmSmallM,
        library: "quantized_qmm_nax",
        function: small_m_kernel_static_name(
            dequant_dtype_for(p),
            scale_dtype_for(p),
            group_size,
            tile,
        ),
        constants: super::kernel_constants::AffineQmmTConstants {
            k: super::ids::KDimI32::new(k as i32),
            n: super::ids::NDimI32::new(n as i32),
            m: super::ids::MDimI32::new(bucket_m as i32),
            codes,
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (n / SMALL_M_TILE_COLS, bucket_m.div_ceil(tile.rows()), 1),
            threads_per_threadgroup: (32 * crate::quantized::SMALL_M_SIMDGROUPS, 1, 1),
            m_scaling: Some(crate::tape::lowered::MScaling {
                set_axis: None,
                axis: crate::tape::lowered::MScaleAxis::Y,
                bucket_m: super::ids::BucketM::new(bucket_m),
            }),
        },
        bindings: baked(affine_qmm_bindings(
            in_slot,
            out_slot,
            layer,
            w.of(WeightKind::Linear, 0)?,
        )),
    };
    Ok(cmds
        .into_iter()
        .map(|c| GatedCommand::gated(c.command, UnlessSmallMTokens))
        .chain([GatedCommand::gated(small_m, OnlyIfSmallMTokens)])
        .collect())
}

/// What a bake knows of every step it runs, as a GDN layer's commands ask it: a one-row
/// bucket's every step is a decode step, and a model without drafts has only plain GDN steps
/// (`GdnStep::is_plain`) — only a verify step records, and only the step after one replays.
#[derive(Clone, Copy)]
struct GdnStepsKnown {
    decode: Option<bool>,
    plain: Option<bool>,
}

impl GdnStepsKnown {
    fn at(p: &ModelFacts, bucket_m: u32) -> Self {
        Self {
            decode: (bucket_m == 1).then_some(true),
            plain: p.spec_drafts().is_none().then_some(true),
        }
    }

    /// How a command that runs on the steps `runs(decode, plain)` accepts runs at this bake: on
    /// every step, under the gate on what the bake does not know, or not at all.
    fn run(self, runs: impl Fn(bool, bool) -> bool) -> GuardRun {
        use crate::tape::lowered::RuntimeGate::{
            All, Any, OnlyIfDecodeStep, OnlyIfPlainGdn, UnlessDecodeStep, UnlessPlainGdn,
        };
        let both = [false, true];
        let ds = self.decode.as_ref().map_or(&both[..], std::slice::from_ref);
        let qs = self.plain.as_ref().map_or(&both[..], std::slice::from_ref);
        let on: Vec<(bool, bool)> = (ds.iter().flat_map(|&d| qs.iter().map(move |&q| (d, q))))
            .filter(|&(d, q)| runs(d, q))
            .collect();
        let decode = |d: bool| {
            if d {
                OnlyIfDecodeStep
            } else {
                UnlessDecodeStep
            }
        };
        let plain = |q: bool| if q { OnlyIfPlainGdn } else { UnlessPlainGdn };
        let only_d = |d: bool| qs.iter().all(|&q| runs(d, q) != runs(!d, q));
        let only_q = |q: bool| ds.iter().all(|&d| runs(d, q) != runs(d, !q));
        GuardRun::Gated(match on.as_slice() {
            [] => return GuardRun::Dropped,
            all if all.len() == ds.len() * qs.len() => None,
            [(d, _), ..] if ds.len() == 2 && on.iter().all(|c| c.0 == *d) && only_d(*d) => {
                Some(decode(*d))
            }
            [(_, q), ..] if qs.len() == 2 && on.iter().all(|c| c.1 == *q) && only_q(*q) => {
                Some(plain(*q))
            }
            [(d, q)] => Some(All(baked(vec![decode(*d), plain(*q)]))),
            three if three.len() == 3 => {
                let (d, q) = (ds.iter().flat_map(|&d| qs.iter().map(move |&q| (d, q))))
                    .find(|&(d, q)| !runs(d, q))
                    .expect("one step of four is off");
                Some(Any(baked(vec![decode(!d), plain(!q)])))
            }
            pairs => Some(Any(baked(
                pairs
                    .iter()
                    .map(|&(d, q)| All(baked(vec![decode(d), plain(q)])))
                    .collect(),
            ))),
        })
    }
}

/// A GDN layer's commands by the steps they serve — the runtime-gate twin pattern
/// `route_small_m` runs for the small-M GEMM — each command gated on what its kernel can run
/// (`GdnStepsKnown::run`):
/// - the one-command decode (`gdn_decode`, where `lower_one` emitted one ahead of the conv, scan
///   and norm): a decode step (every sequence one token) whose GDN steps are all plain;
/// - on a geometry the block-staged pipelined scan covers (`gdn_scan_pipelined`: head_k 128 — 8
///   lanes own 16 state channels each in four float4 granules — and head_v a multiple of its
///   [`GDN_PIPE_ROWS`]-row threadgroups), it: any other plain step, with the SAME bindings as the
///   simd scan and its own dispatch (grid (value_dim/[`GDN_PIPE_ROWS`], 1, 1) scaled by num_seqs
///   on Z, threads (128,1,1));
/// - the simd scan: what those two leave — a step that replays or records among them, which only
///   the conv and the simd scan can run. On a geometry the pipelined scan covers, a plain sequence
///   of more than one row in such a step — a prefill chunk batched beside a verify step — is still
///   the pipelined scan's (its twin `GDN_PIPE_BESIDE_SIMD`, gated on such a sequence being there),
///   and the simd scan skips it (`GDN_SCAN_PLAIN_ROWS_PIPELINED`): every row a prefix-cache
///   snapshot is saved after is the pipelined scan's or a one-row step's last, so the simd scan's
///   row loop carries no save;
/// - the conv and the norm: every step the decode command leaves.
///
/// A model without drafts thus runs main's split: decode steps the decode command (a one-row
/// bucket only it), the rest the conv, scan and norm. The norm that follows reads the scan's `o`
/// scratch, so the scan sits between the two.
fn route_gdn(
    p: &ModelFacts,
    step: &MetalStep,
    cmds: Vec<GatedCommand>,
    bucket_m: u32,
) -> Result<Vec<GatedCommand>, LoweringError> {
    use crate::tape::ids::BucketM;
    use crate::tape::lowered::{MScaleAxis, MScaling, RuntimeGate};
    if !matches!(step, MetalStep::GatedDeltaNet(..) | MetalStep::Mamba2(..)) {
        return Ok(cmds);
    }
    let gdn = gdn(p)?;
    let known = GdnStepsKnown::at(p, bucket_m);
    let library = |c: &GatedCommand| c.dispatch().map(|c| c.library);
    let decodes = cmds.iter().any(|c| library(c) == Some("gdn_decode"));
    let hv = gdn.v_dim().get();
    let pipelines = gdn.k_dim().get() == 128 && hv.is_multiple_of(GDN_PIPE_ROWS);
    let simd = gdn_scan_simd_static_name(dequant_dtype_for(p));
    // A plain step's scan: the simd scan's geometry (0-4) and Mamba-2's selective form (5-7), not
    // its drafts (8) nor their lanes.
    let pipelined = |scan: &LoweredCommand| LoweredCommand {
        kernel: KernelId::GatedDeltaNet,
        library: "gdn_scan_pipelined",
        function: gdn_scan_pipelined_static_name(dequant_dtype_for(p)),
        constants: baked(
            (scan.constants.iter())
                .filter(|c| c.index != GDN_SCAN_DRAFTS_SLOT)
                .copied()
                .chain([ConstantValue::uint(GDN_PIPE_TB_SLOT, GDN_PIPE_TB)])
                .collect(),
        ),
        dispatch: DispatchShape {
            threadgroups: (gdn.v_heads().get() * hv / GDN_PIPE_ROWS, 1, 1),
            threads_per_threadgroup: (128, 1, 1),
            m_scaling: Some(MScaling {
                axis: MScaleAxis::Z,
                bucket_m: BucketM::new(1),
                set_axis: Some(crate::tape::lowered::SetAxis::Seqs(MScaleAxis::Z)),
            }),
        },
        bindings: baked(
            (scan.bindings.iter())
                .filter(|b| {
                    !matches!(
                        b,
                        Binding::Runtime {
                            kind: RuntimeBindingKind::GdnSsmLanes { .. },
                            ..
                        }
                    )
                })
                .copied()
                .collect(),
        ),
    };
    let decoded = |d: bool, q: bool| decodes && d && q;
    let piped = |d: bool, q: bool| pipelines && !d && q;
    let gated = |command: TapeCommand, runs: &dyn Fn(bool, bool) -> bool| match known.run(runs) {
        GuardRun::Gated(gate) => Some(GatedCommand { command, gate }),
        GuardRun::Dropped => None,
    };
    // A bucket wider than a verify lane carrying the verify pair (`gdn_verify`): it runs the steps
    // whose every sequence holds a lane's rows at most, and the commands after it every other step.
    let lane_split =
        bucket_m > GDN_VERIFY_ROWS && cmds.iter().any(|c| library(c) == Some("gdn_verify"));
    let lane_gate = |gate: Option<RuntimeGate>, lane: RuntimeGate| match lane_split {
        true => Some(RuntimeGate::and(gate, &[lane])),
        false => gate,
    };
    let mut out = Vec::with_capacity(cmds.len() + 2);
    for c in cmds {
        if library(&c) == Some("gdn_verify") {
            out.push(GatedCommand {
                command: c.command,
                gate: lane_gate(None, RuntimeGate::OnlyIfLaneRows),
            });
            continue;
        }
        let at = out.len();
        let scan =
            |c: &LoweredCommand| pipelines && c.library == "gdn_scan_varlen" && c.function == simd;
        match c.command {
            TapeCommand::Dispatch(command) if command.library == "gdn_decode" => {
                out.extend(gated(command.into(), &decoded));
            }
            TapeCommand::Dispatch(command) if scan(&command) => {
                let twin = pipelined(&command);
                let simd_runs = |d: bool, q: bool| !decoded(d, q) && !piped(d, q);
                // Beside the simd scan — a step that also replays or records — the pipelined
                // scan still runs every plain sequence of more than one row, a prefill chunk, and
                // the simd scan skips them (`GDN_SCAN_PLAIN_ROWS_PIPELINED`): such a sequence's
                // rows and the snapshots it saves are the pipelined scan's wherever it is batched,
                // so no save ever lands inside the simd scan's row loop. A model without drafts
                // has no such step.
                let beside = LoweredCommand {
                    constants: baked(
                        (twin.constants.iter().copied())
                            .chain([ConstantValue::boolean(GDN_PIPE_BESIDE_SIMD_SLOT, true)])
                            .collect(),
                    ),
                    ..twin
                };
                // A one-row bucket's steps, and a model without drafts, have no such sequence
                // there.
                let beside_gate = match (known.plain, known.decode, known.run(simd_runs)) {
                    (Some(true), _, _) | (_, Some(true), _) | (_, _, GuardRun::Dropped) => None,
                    (_, _, GuardRun::Gated(gate)) => Some(GatedCommand {
                        command: beside.into(),
                        gate: Some(RuntimeGate::and(gate, &[RuntimeGate::OnlyIfPlainGdnRows])),
                    }),
                };
                let simd_scan = LoweredCommand {
                    constants: baked(
                        (command.constants.iter().copied())
                            .chain([ConstantValue::boolean(
                                GDN_SCAN_PLAIN_ROWS_PIPELINED_SLOT,
                                true,
                            )])
                            .collect(),
                    ),
                    ..command
                };
                out.extend(gated(simd_scan.into(), &simd_runs));
                out.extend(gated(twin.into(), &piped));
                out.extend(beside_gate);
            }
            command => out.extend(gated(command, &|d, q| !decoded(d, q))),
        }
        for c in &mut out[at..] {
            c.gate = lane_gate(c.gate, RuntimeGate::UnlessLaneRows);
        }
    }
    Ok(out)
}

/// What a decode attention of the class masked `mask` reads of its cache
/// ([`super::kernel_constants::DecodeCache`]), and the class's rotary table on a spans model.
fn decode_cache(
    p: &ModelFacts,
    of: scratchy_ir::model_facts::AttnClass,
    chunked: bool,
    w: RowSources<'_>,
) -> Result<(super::kernel_constants::DecodeCache, Option<SourceIx>), LoweringError> {
    use super::kernel_constants::{DecodeCache, PairLanes, RopeOnRead};
    use scratchy_ir::model_facts::AttnClass;
    let class = self::class(p, of)?;
    let (window, is_global) = match of {
        AttnClass::Full => (0, true),
        AttnClass::Sliding => (kernel_window(p)?, false),
    };
    let arm = rope_on_read_params(p, is_global);
    let hd = class.head_dim().get();
    let lanes = match pair_coresident_param(arm, hd) {
        Some(_) => PairLanes::Coresident,
        None => PairLanes::Shuffled,
    };
    let rope_on_read = arm.map(|arm| RopeOnRead {
        rot_dim: arm.rot_dim,
        pair_off: arm.pair_off,
        lanes,
    });
    let cache = DecodeCache {
        head_dim: super::ids::HeadDim::new(hd),
        num_q_heads: super::ids::NumQHeads::new(q_heads(p)?),
        num_kv_heads: super::ids::NumKvHeads::new(class.kv_heads().get()),
        attn_scale: super::ids::AttnScale::new(attention(p)?.scale().get()),
        block_size: super::ids::BlockSize::new(class.page().get()),
        blocks_per_chunk: super::ids::BlocksPerChunk::new(attention_blocks_per_chunk(chunked)),
        window: super::ids::AttnWindow::new(window),
        rope_on_read,
    };
    Ok((cache, w.rotary(arm.map(|arm| arm.global))?))
}

/// The class masked `mask` and its int8 decode's cut at the KV cap rung `block_cap`, of the keys
/// a query reads at most: the rung's, within the window.
fn int8_decode_shape(
    p: &ModelFacts,
    mask: AttnMask,
    block_cap: u32,
) -> Result<
    (
        scratchy_ir::model_facts::HeadGeometry,
        crate::kv_int8::Int8DecodeShape,
    ),
    LoweringError,
> {
    let class = masked(p, mask)?;
    let cap = block_cap.saturating_mul(class.page().get());
    let keys = match mask {
        AttnMask::Causal => cap,
        AttnMask::SlidingWindow { window } => cap.min(window.get()),
    };
    let shape =
        crate::kv_int8::Int8DecodeShape::of(class.head_dim().get(), class.gqa().get(), keys);
    Ok((class, shape))
}

/// The int8 decode attention of the class masked `mask` (`attention_decode_gqa_int8`) over layer
/// `layer`'s store, query `q` into `out`, and the combine of its splits' partials
/// (`attention_via_cache_v2_combine`). The cut is [`crate::kv_int8::Int8DecodeShape`]'s, of the
/// keys a query reads at most at the KV cap rung `block_cap` — the rung's, within the window: a
/// threadgroup serves a group of query heads of one KV head, each key's codes read once for
/// them, storing its heads' partials, `[rows, num_q_heads, splits, 2 + head_dim]` floats, which
/// the combine merges into the output — a sinks layer's (gpt-oss) sink column with them. A
/// multi-row bucket's rows are tokens (`ATTN_ROW_QUERIES`, each reading its sequence's keys up to
/// its own).
fn int8_decode_commands(
    p: &ModelFacts,
    chunked: bool,
    w: RowSources<'_>,
    bucket_m: u32,
    block_cap: u32,
    (q, out, layer): (u32, u32, u32),
    mask: AttnMask,
) -> Result<[LoweredCommand; 2], LoweringError> {
    use super::kernel_bindings::{AttentionDecodeCombineBindingSet, AttentionDecodeInt8BindingSet};
    use super::kernel_constants::{
        AttentionDecodeCombineConstants, AttentionDecodeInt8Constants, SinkColumn,
    };
    let (class, shape) = int8_decode_shape(p, mask, block_cap)?;
    let hd = class.head_dim().get();
    let (cache, rope_on_read) = decode_cache(p, mask.class(), chunked, w)?;
    let query_rows = QueryRows::for_bucket(bucket_m);
    let (sinks, kv_layer) = (w.sinks(), super::ids::LayerId::new(layer));
    let symbol = |f16, bf16| pick_specialized_symbol(f16, bf16, p.act_dtype());
    let m_scaling = Some(crate::tape::lowered::MScaling {
        set_axis: None,
        axis: crate::tape::lowered::MScaleAxis::X,
        bucket_m: super::ids::BucketM::new(bucket_m),
    });
    let q_heads = q_heads(p)?;
    let attention = LoweredCommand {
        kernel: KernelId::AttentionDecodeInt8,
        library: "attention",
        function: symbol(
            "attention_decode_gqa_int8_f16_specialized",
            "attention_decode_gqa_int8_bf16_specialized",
        ),
        constants: AttentionDecodeInt8Constants {
            cache,
            query_rows,
            shape,
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (bucket_m, q_heads / shape.heads(), shape.splits()),
            threads_per_threadgroup: (hd, 1, 1),
            m_scaling,
        },
        bindings: AttentionDecodeInt8BindingSet {
            output: super::ids::ArenaSlotIdx::new(out),
            q: super::ids::ArenaSlotIdx::new(q),
            kv_layer,
            rope_on_read,
            query_rows,
        }
        .into_baked(),
    };
    let combine = LoweredCommand {
        kernel: KernelId::AttentionDecodeCombine,
        library: "attention",
        function: symbol(
            "attention_via_cache_v2_combine_f16_specialized",
            "attention_via_cache_v2_combine_bf16_specialized",
        ),
        constants: AttentionDecodeCombineConstants {
            cache,
            query_rows,
            shape,
            sinks: match sinks {
                Some(_) => SinkColumn::Present,
                None => SinkColumn::Absent,
            },
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (bucket_m, q_heads, 1),
            threads_per_threadgroup: (32 * shape.combine_groups(), 1, 1),
            m_scaling,
        },
        bindings: AttentionDecodeCombineBindingSet {
            output: super::ids::ArenaSlotIdx::new(out),
            kv_layer,
            sinks,
        }
        .into_baked(),
    };
    Ok([attention, combine])
}

/// The class of the int8 decode `step` runs, alone or running its KV writer.
fn packed_mask(step: &MetalStep) -> Option<AttnMask> {
    match step {
        MetalStep::AttnPackedKv(.., mask) => Some(*mask),
        MetalStep::RopedAttention(fold) => packed_mask(&fold.attention),
        _ => None,
    }
}

/// The int8 decode split's partials the row's commands write ([`int8_decode_commands`]): a row's
/// bytes, and the steps it runs on as its gate — the command's, or else `row_gate`, the row's —
/// admits them ([`LoweredMetalTape::scratch_bytes`]): gated to decode steps, a row a sequence, the
/// scratch holds the partials of the rows such a step brings; a verify-sized bucket runs it on
/// every step, so it holds every row's.
fn record_decode_partials(
    p: &ModelFacts,
    step: &MetalStep,
    cmds: &[GatedCommand],
    at: &BakePoint<'_>,
    row_gate: Option<RuntimeGate>,
    partials: &mut DecodePartials,
) -> Result<(), LoweringError> {
    let split = |c: &&GatedCommand| {
        c.dispatch()
            .is_some_and(|d| d.kernel == KernelId::AttentionDecodeInt8)
    };
    let Some(c) = cmds.iter().find(split) else {
        return Ok(());
    };
    let Some(mask) = packed_mask(step) else {
        return Ok(());
    };
    let (class, shape) = int8_decode_shape(p, mask, at.block_cap)?;
    let row_bytes = q_heads(p)? * shape.splits() * (class.head_dim().get() + 2) * 4;
    let steps = SplitSteps::of(c.gate.or(row_gate));
    *partials = partials.max(DecodePartials { row_bytes, steps });
    Ok(())
}

/// A gated row's `gate` on every command of it. A command its realization already gated cannot
/// take a second: [`LoweringError::DoubleGate`].
fn row_gate(
    cmds: Vec<GatedCommand>,
    gate: Option<crate::tape::lowered::RuntimeGate>,
    index: usize,
) -> Result<Vec<GatedCommand>, LoweringError> {
    let Some(gate) = gate else { return Ok(cmds) };
    let gated = |c: GatedCommand| match c.gate {
        None => Ok(GatedCommand::gated(c.command, gate)),
        Some(_) => Err(LoweringError::DoubleGate { index }),
    };
    cmds.into_iter().map(gated).collect()
}

/// `norm` (an `RmsNorm` or `FusedAddRmsNorm` command) as its quantizing twin
/// (`rmsnorm_w4a8q_*` / `fused_add_rmsnorm_w4a8q_*`), which also writes the scratch the W4A8
/// pre-pass `quant` writes from the norm's output — the same bytes (`norm_w4a8_quant.h`). Where
/// `quant` reads the slot `norm` writes, over its rows (one a threadgroup, scaled alike with the
/// live rows), under the same gate, and the row fits beside the norm's sum in threadgroup memory.
fn quantizing_norm(norm: &GatedCommand, quant: &GatedCommand) -> Option<GatedCommand> {
    let (n, q) = (norm.dispatch()?, quant.dispatch()?);
    let constant = |c: &LoweredCommand, index| {
        (c.constants.iter())
            .find(|v| v.index == index)
            .map(|v| v.bits)
    };
    let slot = |c: &LoweredCommand, index| {
        c.bindings.iter().find_map(|b| match *b {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } if binding_index == index => Some(slot),
            _ => None,
        })
    };
    // The normed rows: RmsNorm's output, FusedAddRmsNorm's delta.
    let normed = match n.kernel {
        KernelId::RmsNorm => 0,
        KernelId::FusedAddRmsNorm => 1,
        _ => return None,
    };
    let function = quantizing_symbol(n.function)?;
    let (hidden, threads) = (constant(n, 1)?, n.dispatch.threads_per_threadgroup.0);
    let scaling = |c: &LoweredCommand| c.dispatch.m_scaling.map(|s| (s.bucket_m, s.set_axis));
    // The row (2-byte activations) and the row sum's partials in threadgroup memory.
    let fits = 2 * hidden + 4 * threads <= crate::tape::targets::THREADGROUP_MEMORY_BYTES;
    // The 8-row bucket's small-M pre-pass runs on its small-M steps alone (`OnlyIfSmallMTokens`)
    // and its norm on every step: the quantizing norm runs on every step too, the scratch it
    // writes read only on the small-M steps (its other steps' matvecs read the normed rows).
    let gates = norm.gate == quant.gate
        || (norm.gate.is_none() && quant.gate == Some(RuntimeGate::OnlyIfSmallMTokens));
    let same = q.kernel == KernelId::AffineW4a8Quant
        && gates
        && slot(n, normed).is_some_and(|s| slot(q, 0) == Some(s))
        && constant(q, 0) == Some(hidden)
        && constant(n, 0) == Some(n.dispatch.threadgroups.0)
        && n.dispatch.threadgroups.0 == q.dispatch.threadgroups.1
        && scaling(n).is_some()
        && scaling(n) == scaling(q)
        && q.bindings.contains(&Binding::Scratch { binding_index: 1 })
        && fits;
    if !same {
        return None;
    }
    let rows = constant(q, 2)?;
    let constants = (n.constants.iter().copied())
        .chain([ConstantValue::uint(6, rows)])
        .collect();
    let bindings = (n.bindings.iter().copied())
        .chain([Binding::Scratch { binding_index: 3 }])
        .collect();
    Some(GatedCommand::gated_by(
        LoweredCommand {
            function,
            constants: baked(constants),
            bindings: baked(bindings),
            ..*n
        },
        norm.gate,
    ))
}

/// The quantizing twin of an RMSNorm kernel symbol (`rmsnorm.metal`'s `INST_RMSNORM_W4A8Q`,
/// `fused_add_rmsnorm.metal`'s `INST_FUSED_ARN_W4A8Q`).
fn quantizing_symbol(plain: &str) -> Option<&'static str> {
    Some(match plain {
        "rmsnorm_f16_s_f16_specialized" => "rmsnorm_w4a8q_f16_s_f16_specialized",
        "rmsnorm_bf16_s_f16_specialized" => "rmsnorm_w4a8q_bf16_s_f16_specialized",
        "rmsnorm_f16_s_bf16_specialized" => "rmsnorm_w4a8q_f16_s_bf16_specialized",
        "rmsnorm_bf16_s_bf16_specialized" => "rmsnorm_w4a8q_bf16_s_bf16_specialized",
        "fused_add_rmsnorm_f16_s_f16_specialized" => {
            "fused_add_rmsnorm_w4a8q_f16_s_f16_specialized"
        }
        "fused_add_rmsnorm_bf16_s_f16_specialized" => {
            "fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized"
        }
        "fused_add_rmsnorm_f16_s_bf16_specialized" => {
            "fused_add_rmsnorm_w4a8q_f16_s_bf16_specialized"
        }
        "fused_add_rmsnorm_bf16_s_bf16_specialized" => {
            "fused_add_rmsnorm_w4a8q_bf16_s_bf16_specialized"
        }
        _ => return None,
    })
}

/// One command of the lowered stream, with what the tape carries beside it.
struct PlacedCommand {
    gated: GatedCommand,
    /// The fence before it.
    fence: Fence,
    /// The plays short of the whole forward that run it: its row's (a row past the walk's runs
    /// in every play), and a pre-pass runs in every play a row reusing it runs in.
    live: PlayLive,
    /// The rows it was lowered from: its own, and each whose command folded into it.
    rows: Vec<u32>,
}

/// A loop span the walk has entered but not yet left.
struct OpenSpan {
    /// First command of the body, in the emitted command stream.
    cmd_start: usize,
    iters: u32,
    layer_stride: u32,
    /// The body's rows in the STEP stream, for the shape-state replay.
    body: std::ops::Range<usize>,
}

/// Close every span that ends at `at`, recording its `TapeLoop`.
///
/// ⛔ THE SHAPE STATE STILL ADVANCES FOR EVERY ITERATION. The commands are emitted once, but
/// `update_shape_state` threads the row divisor along the tape — so the rows AFTER a loop
/// must see the divisor all of its iterations produce, not one. The body was already walked once
/// (that walk is what emitted it), so the replay is the remaining `iters - 1`.
fn close_spans(
    open: &mut Vec<OpenSpan>,
    at: usize,
    loops: &mut Vec<super::lowered::TapeLoop>,
    commands: &[PlacedCommand],
    rows: &[StepRow],
    m_divisor: &mut u32,
) {
    while let Some(s) = open.pop_if(|s| s.body.end == at) {
        loops.push(super::lowered::TapeLoop {
            start: s.cmd_start as u32,
            period: (commands.len() - s.cmd_start) as u32,
            iters: s.iters,
            layer_stride: s.layer_stride,
        });
        advance_shape(&rows[s.body.clone()], s.iters.saturating_sub(1), m_divisor);
    }
}

/// Replay `update_shape_state` over `rows` `times` times, expanding any nested loops.
fn advance_shape(rows: &[StepRow], times: u32, m_divisor: &mut u32) {
    for _ in 0..times {
        let mut k = 0usize;
        while k < rows.len() {
            match &rows[k] {
                StepRow::Loop { iters, body, .. } => {
                    let body = k + 1..k + 1 + body.get() as usize;
                    advance_shape(&rows[body.clone()], iters.get(), m_divisor);
                    k = body.end;
                }
                StepRow::Step(step, _) => {
                    update_shape_state(step, m_divisor);
                    k += 1;
                }
            }
        }
    }
}

/// Lower one half's step rows.
///
/// `at.bucket_m` is the bucket point this tape is specialized for —
/// the worker's `forward()` only routes batches with `num_tokens`
/// matching this bucket's `[m_min, m_max_excl)` range here.
/// Dispatch shapes that depend on `M` (token-parallel kernels, GEMM
/// outer dim) are computed against `bucket_m`.
///
/// `at.num_arena_slots` is the colored slot count; the lowered tape
/// carries it through verbatim — the worker uses it to size its
/// per-shape-class arena. `sources` is each row's weight site.
///
/// Beside the tape, what its sampled rows' steps write of the logits (`None`: it has none).
fn lower(
    p: &ModelFacts,
    rows: &[StepRow],
    barriers_in: &[Fence],
    sources: &[Vec<RowSource>],
    live_rows: &[PlayLive],
    at: &BakePoint<'_>,
    as_stored: &AsStoredCodes<'_>,
) -> Result<LoweredHalf, LoweringError> {
    let BakePoint {
        chunked,
        bucket_m,
        fewest_rows,
        num_arena_slots,
        block_cap,
        profile,
        class,
        ..
    } = *at;
    let reading = CodesReading {
        profile,
        class,
        as_stored,
    };
    let mut commands: Vec<PlacedCommand> = Vec::with_capacity(rows.len());
    let mut quantized_at: Option<usize> = None;
    // The layer loop, if this tape has one. Set by the `StepRow::Loop` arm below,
    // which records the body instead of unrolling it.
    let mut loops: Vec<super::lowered::TapeLoop> = Vec::new();
    // Loop spans still open at the current walk position, innermost last.
    let mut open_spans: Vec<OpenSpan> = Vec::new();
    let mut scratch = ScratchBytes::default();
    let mut decode_partials = DecodePartials::default();
    // What the sampled rows' steps write of the logits, and the slot they sit in; `None` until
    // one does.
    let mut logits_rows: Option<LogitsRows> = None;
    let mut logits_slot: Option<Slot> = None;
    // The merger's row reduction: `m_divisor` tracks the row-count divisor
    // in force (1 normally, `vision_merge_factor` after the merger
    // reshape). Updated by `update_shape_state` after each step is
    // lowered, so each arm sees the divisor in force AT its position. Text
    // arches never set a non-1 divisor (their reshapes carry
    // `rows_div = 1`), so this is inert outside vision towers.
    let mut m_divisor: u32 = 1;
    let mut i = 0usize;
    // One fence per row, rolled: the loop body's fences serve every
    // iteration (body equivalence is what let the loop roll, so each
    // iteration has the same hazard signature). A row that emits no command —
    // a view, or a step its bake elides (a gathered MoE's sort) — passes its
    // fence on to the next command: the fence orders what came before against
    // what comes after, whichever row dispatches. A step that lowers to several
    // commands (the SplitK matmul pair) gives its flag to the first; the rest get
    // `Coherent` (intra-step scratch RAW).
    let flag_for =
        |idx: usize| -> Fence { barriers_in.get(idx).copied().unwrap_or(Fence::Coherent) };
    let mut carried = Fence::None;
    // The W4A8 pre-pass whose quantization the shared scratch holds: the last command row's, a
    // pre-pass and the GEMMs reading it. A next row whose pre-pass is the same command (the same
    // activation, rows and gate) reads the scratch as it is. Never across a loop's edge.
    let mut quantized: Option<GatedCommand> = None;
    // The last command row's command when it is one RMSNorm (`RmsNorm` / `FusedAddRmsNorm`): a
    // next row's W4A8 pre-pass over its rows folds into it (`quantizing_norm`). Never across a
    // loop's edge.
    let mut norm_at: Option<usize> = None;

    while i < rows.len() {
        let closed = loops.len();
        close_spans(
            &mut open_spans,
            i,
            &mut loops,
            &commands,
            rows,
            &mut m_divisor,
        );
        if loops.len() > closed || matches!(rows[i], StepRow::Loop { .. }) {
            quantized = None;
            norm_at = None;
        }
        // A fence a body's last rows carry past every command reaches the next
        // iteration's first command too.
        if carried != Fence::None {
            for l in &loops[closed..] {
                if let Some(c) = commands.get_mut(l.start as usize) {
                    c.fence = carried.max(c.fence);
                }
            }
        }
        match &rows[i] {
            StepRow::Loop {
                iters,
                body,
                stride,
            } => {
                // ⭐ RECORD THE SPAN, LOWER THE BODY ONCE, WALK ON. Every row is lowered exactly
                // once no matter how deep it sits, so nesting needs a STACK of open spans rather
                // than a special case: gemma-4 rolls an outer six-layer `SSSSSG` cell with an
                // inner loop over the five sliding layers inside it.
                //
                // `layer_offset` is consumed in exactly one pattern — `LayerId::new(*layer +
                // layer_offset)` — and a weight's source family is identical across
                // iterations (the roll proof checks it). So iteration `i` IS this body with every
                // `LayerId` advanced by `i * layer_stride`, which `Binding::bump_layer` applies
                // at load. Materialising the copies here is what made the baked tape 14.3M lines
                // of const literals and pinned rustc's front end for ~46s on one file.
                let body_start = i + 1;
                let body_end = body_start
                    .checked_add(body.get() as usize)
                    .filter(|end| *end <= rows.len())
                    .ok_or_else(|| LoweringError::MalformedLoop {
                        index: i,
                        count: iters.get(),
                        body_len: body.get(),
                        remaining: rows.len().saturating_sub(body_start),
                    })?;
                open_spans.push(OpenSpan {
                    cmd_start: commands.len(),
                    iters: iters.get(),
                    layer_stride: stride.get(),
                    body: body_start..body_end,
                });
                i = body_start;
            }
            StepRow::Step(step, gate) => {
                let w = RowSources::of_row(sources, i, at);
                let step_at = StepAt {
                    chunked,
                    bucket_m,
                    fewest_rows,
                    layer_offset: 0,
                    block_cap,
                    m_divisor,
                };
                let own = lower_one(p, step, w, step_at, &mut scratch, reading)?;
                let own = own.into_iter().map(GatedCommand::ungated).collect();
                let cmds = route_small_m(p, step, own, bucket_m, w, reading, &mut scratch.splitk)?;
                let cmds = route_gdn(p, step, cmds, bucket_m)?;
                let cmds = route_draft_commit(step, cmds);
                record_decode_partials(p, step, &cmds, at, *gate, &mut decode_partials)?;
                let (cmds, rows) = sample_rows(p, step, cmds, bucket_m, w, reading)?;
                logits_rows = writes_logits(logits_rows, rows);
                // Past the sampled rows, a command over their logits other than the logit tail's
                // (a fold the tail joined) runs over the step's every row: the buffer holds them.
                match step {
                    MetalStep::SampleRows(g, _) => logits_slot = Some(g.slots().1),
                    MetalStep::SampledLogits(..) => {}
                    _ => {
                        let binds = |c: &GatedCommand| {
                            (c.command.bindings()).any(|b| {
                                matches!(b, Binding::ArenaSlot { slot, .. }
                                    if Some(Slot::new(slot)) == logits_slot)
                            })
                        };
                        if cmds.iter().any(binds) {
                            logits_rows = writes_logits(logits_rows, Some(LogitsRows::Bucket));
                        }
                    }
                }
                let cmds = row_gate(cmds, *gate, i)?;
                let cmds = route_by_sequence_count(i, cmds)?;
                let mut cmds = cmds;
                update_shape_state(step, &mut m_divisor);
                let reuses = cmds.first().is_some_and(|c| Some(*c) == quantized);
                let mut fused_norm = false;
                let live = live_rows.get(i).copied().unwrap_or(PlayLive::EVERY);
                if !live.cache_writes && cmds.iter().any(writes_cache) {
                    return Err(LoweringError::CacheWriterSkipped { index: i });
                }
                if reuses {
                    cmds.remove(0);
                    if let Some(at) = quantized_at {
                        commands[at].live = commands[at].live.or(live);
                        commands[at].rows.push(i as u32);
                    }
                } else if !cmds.is_empty() {
                    // The 8-row bucket's own wide matvec, and the 16-row bucket's simdgroup GEMM
                    // (16 rows is no multiple of the W4A8 tile's 32), run beside their small-M
                    // pre-pass pair.
                    let gemm = |c: &GatedCommand| {
                        matches!(
                            c.command.kernel(),
                            Some(
                                KernelId::AffineQmmW4a8
                                    | KernelId::AffineQmmW8a8
                                    | KernelId::AffineQmmSmallM
                                    | KernelId::AffineQmvWide
                                    | KernelId::AffineQmmT
                                    | KernelId::AffineQmmTNax
                            )
                        )
                    };
                    quantized = cmds.split_first().and_then(|(first, rest)| {
                        let quant = first.command.kernel() == Some(KernelId::AffineW4a8Quant);
                        (quant && rest.iter().all(gemm)).then_some(*first)
                    });
                    quantized_at = quantized.map(|_| commands.len());
                    // The pre-pass over the rows the norm just before it wrote: the norm writes
                    // the scratch itself, and the pre-pass goes.
                    let folded = quantized.zip(norm_at).and_then(|(quant, at)| {
                        quantizing_norm(&commands[at].gated, &quant).map(|norm| (at, norm))
                    });
                    if let Some((at, norm)) = folded {
                        let c = &mut commands[at];
                        c.gated = norm;
                        c.live = c.live.or(live);
                        c.rows.push(i as u32);
                        // The norm writes the scratch: it waits for the previous reader.
                        c.fence = c.fence.max(Fence::Ordered);
                        quantized_at = Some(at);
                        cmds.remove(0);
                        fused_norm = true;
                    }
                }
                let n_cmds = cmds.len();
                // The hazard fences track arena slots, not the shared scratch: a command that
                // writes it (a W4A8 pre-pass, a split-K partial) must wait for the previous reader.
                let writes_scratch = if !reuses
                    && cmds.first().is_some_and(|c| {
                        (c.command.bindings()).any(|b| matches!(b, Binding::Scratch { .. }))
                    }) {
                    Fence::Ordered
                } else {
                    Fence::None
                };
                if n_cmds >= 1 {
                    let flag = flag_for(i).max(writes_scratch).max(carried);
                    // A GEMM whose pre-pass folded into the norm reads the scratch the norm wrote.
                    let flag = if fused_norm {
                        flag.max(Fence::Coherent)
                    } else {
                        flag
                    };
                    // A step's later commands (a SplitK partial-writer → reduce pair) read what
                    // an earlier one wrote: RAW, Coherent. One no step runs with any before it (a
                    // small-M twin and the GEMM it replaces) is the step's first wherever it runs,
                    // and fences as the step does: its siblings run between the same barriers.
                    commands.extend(cmds.iter().enumerate().map(|(j, &gated)| {
                        let alone = cmds[..j].iter().all(|e| match (e.gate, gated.gate) {
                            (Some(e), Some(c)) => e.excludes(c),
                            _ => false,
                        });
                        PlacedCommand {
                            gated,
                            fence: if alone { flag } else { Fence::Coherent },
                            live,
                            rows: vec![i as u32],
                        }
                    }));
                    carried = Fence::None;
                    let norm = |c: &GatedCommand| {
                        matches!(
                            c.command.kernel(),
                            Some(KernelId::RmsNorm | KernelId::FusedAddRmsNorm)
                        )
                    };
                    norm_at = (n_cmds == 1 && norm(&commands[commands.len() - 1].gated))
                        .then(|| commands.len() - 1);
                } else {
                    carried = carried.max(flag_for(i));
                }
                i += 1;
            }
        }
    }

    close_spans(
        &mut open_spans,
        rows.len(),
        &mut loops,
        &commands,
        rows,
        &mut m_divisor,
    );
    pair_w4a8_gemms(&mut commands, &mut loops, class);
    // ⛔ OUTERMOST FIRST. Spans close innermost-first, but the expander resolves a nest by
    // taking the first loop that starts at a position and recursing into the REST of the list —
    // so an inner loop ahead of its parent would be read as the parent.
    loops.sort_by_key(|l| (l.start, std::cmp::Reverse(l.period)));
    let mut gated = Vec::with_capacity(commands.len());
    let mut barrier_before = Vec::with_capacity(commands.len());
    let mut live_cmds = Vec::with_capacity(commands.len());
    let mut rows_cmds = Vec::with_capacity(commands.len());
    for PlacedCommand {
        gated: command,
        fence,
        live,
        rows,
    } in commands
    {
        gated.push(command);
        barrier_before.push(fence);
        live_cmds.push(live);
        rows_cmds.push(rows);
    }
    let tape = LoweredMetalTape {
        bucket_m,
        num_arena_slots,
        live: baked(live_cmds),
        commands: baked_commands(gated).map_err(LoweringError::TooManyCommands)?,
        barrier_before: baked(barrier_before),
        loops: baked(loops),
        splitk_scratch_bytes: scratch.splitk,
        moe_scratch_bytes: scratch.moe,
        decode_partials,
        roped_k_scratch_bytes: scratch.roped_k,
        logits_rows: logits_rows.unwrap_or(LogitsRows::Bucket),
    };
    Ok(LoweredHalf {
        tape,
        logits_rows,
        command_rows: rows_cmds,
    })
}

/// Two consecutive split-K W4A8 GEMMs of one activation (the same pre-pass scratch, kernel, rows,
/// gate and no barrier between them: a Gated-DeltaNet layer's qkv and z, an attention layer's
/// q and k) run as one dispatch of both tensors' column tiles (`affine_qmm_w4a8_splitk_pair`),
/// Splash's fused decode projection: neither narrow grid alone fills the wide class's cores. Each
/// output is the bits of its own GEMM. Run on the finished command list, the loops' spans and
/// periods shrink with it.
fn pair_w4a8_gemms(
    commands: &mut Vec<PlacedCommand>,
    loops: &mut [super::lowered::TapeLoop],
    class: crate::tape::lowered::GenClass,
) {
    if class != crate::tape::lowered::GenClass::M5Wide {
        return;
    }
    let pair_symbol = |f: &str| -> Option<&'static str> {
        use crate::quantized::{W4a8SplitK, qmm_w4a8_pair_static_name};
        let kernels = (W4a8SplitK::ALL.into_iter().map(W4a8Gemm::SplitK))
            .chain(W4a8SplitK::ALL.into_iter().map(W4a8Gemm::SmallM));
        kernels
            .flat_map(|k| [DequantDtype::F16, DequantDtype::Bf16].map(|d| (k, d)))
            .flat_map(|(k, d)| [ScaleDtype::F16, ScaleDtype::Bf16].map(|s| (k, d, s)))
            .flat_map(|(k, d, s)| [64, 128].map(|g| (k, d, s, g)))
            .find(|&(k, d, s, g)| k.static_name(d, s, g) == f)
            .and_then(|(k, d, s, g)| qmm_w4a8_pair_static_name(k, d, s, g))
    };
    let n_of = |c: &LoweredCommand| (c.constants.iter()).find(|v| v.index == 1).map(|v| v.bits);
    let pairs = |a: &GatedCommand, b: &GatedCommand| -> Option<GatedCommand> {
        let (x, y) = (a.dispatch()?, b.dispatch()?);
        let same = x.kernel == KernelId::AffineQmmW4a8
            && y.kernel == KernelId::AffineQmmW4a8
            && x.function == y.function
            && a.gate == b.gate
            && x.dispatch.threads_per_threadgroup == y.dispatch.threads_per_threadgroup
            && x.dispatch.threadgroups.1 == y.dispatch.threadgroups.1
            && x.dispatch.m_scaling == y.dispatch.m_scaling
            && (x.constants.iter().filter(|v| v.index != 1))
                .eq(y.constants.iter().filter(|v| v.index != 1))
            && x.bindings.contains(&Binding::Scratch { binding_index: 3 })
            && y.bindings.contains(&Binding::Scratch { binding_index: 3 });
        if !same {
            return None;
        }
        let function = pair_symbol(x.function)?;
        let n2 = n_of(y)?;
        let moved = (y.bindings.iter()).filter_map(|b| match *b {
            Binding::Source {
                ix,
                which,
                layer,
                binding_index: i @ 0..=2,
            } => Some(Binding::Source {
                ix,
                which,
                layer,
                binding_index: i + 5,
            }),
            Binding::ArenaSlot {
                slot,
                binding_index: 4,
            } => Some(Binding::ArenaSlot {
                slot,
                binding_index: 8,
            }),
            _ => None,
        });
        let bindings: Vec<Binding> = x.bindings.iter().copied().chain(moved).collect();
        if bindings.len() != x.bindings.len() + 4 {
            return None;
        }
        let constants: Vec<ConstantValue> = (x.constants.iter().copied())
            .chain([ConstantValue::int(9, n2 as i32)])
            .collect();
        let (gx, gy, gz) = x.dispatch.threadgroups;
        Some(GatedCommand::gated_by(
            LoweredCommand {
                function,
                constants: baked(constants),
                bindings: baked(bindings),
                dispatch: DispatchShape {
                    threadgroups: (gx + y.dispatch.threadgroups.0, gy, gz),
                    ..x.dispatch
                },
                ..*x
            },
            a.gate,
        ))
    };
    // A loop's body boundary never splits a pair: a pair straddling one would merge two
    // iterations' commands.
    let edges: std::collections::BTreeSet<usize> = (loops.iter())
        .flat_map(|l| [l.start as usize, (l.start + l.period) as usize])
        .collect();
    // Within a run of commands no barrier separates (the GEMMs of one activation, each beside its
    // twins for the other step shapes), pair the first unpaired GEMM with the next one of its
    // gate that pairs with it.
    let mut keep = vec![true; commands.len()];
    let mut run_start = 0;
    // A run ends before every command a barrier or a loop edge precedes, and at the tape's end.
    let ends = (commands.iter().enumerate().skip(1))
        .filter(|&(at, c)| c.fence != Fence::None || edges.contains(&at))
        .map(|(at, _)| at)
        .chain([commands.len()]);
    for end in ends.collect::<Vec<_>>() {
        for i in run_start..end {
            if !keep[i] || commands[i].gated.command.kernel() != Some(KernelId::AffineQmmW4a8) {
                continue;
            }
            for j in i + 1..end {
                if !keep[j] {
                    continue;
                }
                if let Some(fused) = pairs(&commands[i].gated, &commands[j].gated) {
                    let live = commands[j].live;
                    let paired = std::mem::take(&mut commands[j].rows);
                    let c = &mut commands[i];
                    c.gated = fused;
                    c.live = c.live.or(live);
                    c.rows.extend(paired);
                    keep[j] = false;
                    break;
                }
            }
        }
        run_start = end;
    }
    if keep.iter().all(|&k| k) {
        return;
    }
    // Old index -> new index; loop spans count the commands kept before them.
    let mut new_at = Vec::with_capacity(keep.len() + 1);
    let mut n = 0u32;
    for &k in &keep {
        new_at.push(n);
        n += u32::from(k);
    }
    new_at.push(n);
    for l in loops.iter_mut() {
        let (s, e) = (l.start as usize, (l.start + l.period) as usize);
        l.start = new_at[s];
        l.period = new_at[e] - new_at[s];
    }
    *commands = (std::mem::take(commands).into_iter().zip(&keep))
        .filter_map(|(c, &kept)| kept.then_some(c))
        .collect();
}

/// Abstract-interpret the row count across the step stream so the
/// merger's post-reshape arms recover the row divisor the macro already
/// solved — read from the steps, not re-derived.
///
/// The merger `Reshape` `[num_tokens / vision_merge_factor, vision_merge_hidden]`
/// carries `rows_div = vision_merge_factor`; every op after it operates on
/// `bucket_m / vision_merge_factor` rows. The divisor is SET
/// unconditionally (including back to 1): Qwen2.5-VL reshapes `[L/S², S²·E]`
/// for the window gather and then BACK to `[L, E]` before the encoder blocks —
/// a sticky divisor would shrink every downstream op's `eff_m` by S². Text
/// reshapes carry `rows_div = 1`, so this never fires outside vision towers.
fn update_shape_state(step: &MetalStep, m_divisor: &mut u32) {
    if let MetalStep::Reshape(_, _, _, rows_div) = step {
        let rows_div = &rows_div.get();
        *m_divisor = (*rows_div).max(1);
    }
}

/// A rope-on-read attention arm's rotary params: the kernel fn-consts' `rot_dim` / `pair_off`,
/// and the class whose rotary table the arm's BindingSet binds (the global class's, or the
/// base's).
#[derive(Clone, Copy)]
struct RopeOnReadArm {
    rot_dim: super::ids::RotDim,
    pair_off: super::ids::RopePairOff,
    global: bool,
}

impl RopeOnReadArm {
    /// The kernel's `rope_on_read` fn-const, set on every arm that ropes on read.
    const ON: u32 = 1;
}

/// Spans rope-on-read: the attention arm's rotary params ([`RopeOnReadArm`]). `None` when the
/// attention does not rope on read (non-spans → byte-identical lowering). `is_global` selects the
/// layer class: GLOBAL arms (`AttentionViaCache`/`AttentionPrefillPaged`)
/// use `GLOBAL_ROT_DIM` + proportional pairing; SLIDING arms use the
/// base `ROT_DIM` with full-NeoX `rot_dim/2` pairing. MUST match how
/// `rope_append` rotated that layer.
fn rope_on_read_params(p: &ModelFacts, is_global: bool) -> Option<RopeOnReadArm> {
    // A model whose keys are rotated at write (or that has no rope, or no attention) re-ropes
    // nothing.
    let a = p.attention()?;
    let rope = a
        .rope()
        .filter(|rope| rope.kv_rope() == scratchy_ir::model_facts::KvRope::OnRead)?;
    let class = if is_global { a.global() } else { a.base() };
    let (rd, hd) = (class.rot_dim().get(), class.head_dim().get());
    let pair_off =
        if is_global && rope.pairing() == scratchy_ir::model_facts::RopePairing::Proportional {
            hd / 2
        } else {
            rd / 2
        };
    Some(RopeOnReadArm {
        rot_dim: super::ids::RotDim::new(rd),
        pair_off: super::ids::RopePairOff::new(pair_off),
        global: is_global,
    })
}

/// The sdpa-paged prefill attention: one threadgroup per (q head, query
/// token). Each query token finds its sequence in `cu_seqlens_q` and reads K
/// through that sequence's own block-table row, so it is right for any number
/// of sequences; it leaves grid Z alone (see `MScaling::set_axis`).
fn sdpa_paged_command(
    p: &ModelFacts,
    q_heads: u32,
    constants: super::kernel_constants::AttentionPrefillPagedConstants,
    bindings: super::kernel_bindings::AttentionPrefillPagedBindingSet,
    bucket_m: u32,
) -> LoweredCommand {
    use crate::tape::kernel_identity::{AttentionSdpaPagedBf16, AttentionSdpaPagedF16};
    let dispatch = DispatchShape {
        threadgroups: (q_heads, bucket_m, 1),
        threads_per_threadgroup: (1024, 1, 1),
        m_scaling: Some(crate::tape::lowered::MScaling {
            set_axis: None,
            axis: crate::tape::lowered::MScaleAxis::Y,
            bucket_m: super::ids::BucketM::new(bucket_m),
        }),
    };
    match p.act_dtype() {
        crate::tape::lowered::MetalDtype::Bf16 => {
            LoweredCommand::for_kernel::<AttentionSdpaPagedBf16>(constants, bindings, dispatch)
        }
        crate::tape::lowered::MetalDtype::F16 => {
            LoweredCommand::for_kernel::<AttentionSdpaPagedF16>(constants, bindings, dispatch)
        }
    }
}

/// The splits a verify step's packed attention spreads a sequence's keys over: at 4 sequences of 8
/// rows over ~4000 keys (Qwen3.8-27B, M5 Max, `split_k_verify_attention_times`), 4 splits ran in
/// 273 µs, 8 in 291 and 16 in 256, against 644 for one and 962 for the per-query-head tile.
const VERIFY_SPLITS: u32 = 4;

/// The geometry of a layer class a verify lane attention lowers at.
struct VerifyLaneShape<'a> {
    dtype_tag: &'a str,
    tile: crate::steel_paged::NaxTile,
    class: scratchy_ir::model_facts::HeadGeometry,
    bucket_m: u32,
}

/// A verify step's lanes' attention, in place of the paged NAX attention's `plain` twin (one
/// threadgroup a query head, its 64-row tile holding a lane's 8 rows, the whole context walked
/// serially): `attention_verify_pack_q` packs each KV head's group of query heads' lanes into one
/// tile, `attention_nax_paged_verify_split` reads each KV page once for the group, its keys split
/// [`VERIFY_SPLITS`] ways, storing token-keyed partials `[token][q_head][splits][2 + head_dim]`,
/// and `attention_via_cache_v2_combine` merges them into the output, a threadgroup a (token, query
/// head). Taken where the class's NAX tile runs the wide kernel (`NaxTile::verify_symbols`), the
/// group's lanes fit its Q tile, and the bucket holds at most a tile's rows (the scratch scales
/// with them). `None` keeps the plain twin alone.
fn verify_lane_attention(
    p: &ModelFacts,
    s: VerifyLaneShape<'_>,
    plain: &LoweredCommand,
    moe_scratch_bytes: &mut u32,
) -> Option<[LoweredCommand; 3]> {
    use crate::tape::lowered::{MScaleAxis, MScaling, SetAxis};
    // The class's query heads per KV head, exact by `HeadGeometry`'s law.
    let (q_heads, num_kv_heads) = (s.class.q_heads().get(), s.class.kv_heads().get());
    let gqa = s.class.gqa().get();
    let scale = p.attention()?.scale().get();
    let (pack_sym, split_sym) = s.tile.verify_symbols(s.dtype_tag)?;
    let tile_rows = s.tile.bq();
    let fits = gqa * crate::op_abi::METAL_LANE_VERIFY_ROWS <= tile_rows && s.bucket_m <= tile_rows;
    if !fits {
        return None;
    }
    let (hd, m) = (s.class.head_dim().get(), s.bucket_m);
    // Packed rows, a sequence's tile per KV head (a step brings at most a sequence a row), then
    // the partials, a row's per query head and split.
    let packed_bytes = m * num_kv_heads * tile_rows * hd * 2;
    let partials_bytes = m * q_heads * VERIFY_SPLITS * (hd + 2) * 4;
    *moe_scratch_bytes = (*moe_scratch_bytes).max(packed_bytes + partials_bytes);
    let packed = scratch_at(1, 0);
    let by_seqs = Some(MScaling {
        axis: MScaleAxis::Z,
        bucket_m: super::ids::BucketM::new(m),
        set_axis: Some(SetAxis::Seqs(MScaleAxis::Z)),
    });
    let arena = |b: &Binding, index| matches!(b, Binding::ArenaSlot { binding_index, .. } if *binding_index == index);
    let q = *plain.bindings.iter().find(|b| arena(b, 1))?;
    let out = *plain.bindings.iter().find(|b| arena(b, 0))?;
    let pack = LoweredCommand {
        kernel: KernelId::AttentionVerifyPack,
        function: pack_sym,
        dispatch: DispatchShape {
            threadgroups: (tile_rows, num_kv_heads, m),
            threads_per_threadgroup: (hd, 1, 1),
            m_scaling: by_seqs,
        },
        bindings: baked(vec![
            scratch_at(0, 0),
            q.at(1),
            Binding::Runtime {
                kind: RuntimeBindingKind::CuSeqlensQ,
                binding_index: 2,
            },
        ]),
        ..*plain
    };
    let split = LoweredCommand {
        kernel: KernelId::AttentionVerifySplit,
        function: split_sym,
        constants: baked(
            (plain.constants.iter())
                .copied()
                .chain([ConstantValue::uint(34, VERIFY_SPLITS)])
                .collect(),
        ),
        dispatch: DispatchShape {
            threadgroups: (VERIFY_SPLITS, num_kv_heads, m),
            m_scaling: by_seqs,
            ..plain.dispatch
        },
        bindings: baked(
            (plain.bindings.iter())
                .map(|b| if arena(b, 1) { packed } else { *b })
                .chain([scratch_at(10, packed_bytes)])
                .collect(),
        ),
        ..*plain
    };
    let combine = LoweredCommand {
        kernel: KernelId::AttentionDecodeCombine,
        library: "attention",
        function: pick_specialized_symbol(
            "attention_via_cache_v2_combine_f16_specialized",
            "attention_via_cache_v2_combine_bf16_specialized",
            p.act_dtype(),
        ),
        // The combine's own slots (`attention.metal`): the geometry, ATTN_SPLITS and its
        // simdgroups, ATTN_INT8 unset.
        constants: baked(vec![
            ConstantValue::uint(0, hd),
            ConstantValue::uint(1, q_heads),
            ConstantValue::uint(2, num_kv_heads),
            ConstantValue::float(3, scale),
            ConstantValue::uint(4, s.class.page().get()),
            ConstantValue::kv_cap(5),
            ConstantValue::uint(6, crate::BLOCKS_PER_CHUNK),
            ConstantValue::int(7, 0),
            ConstantValue::uint(18, VERIFY_SPLITS),
            ConstantValue::uint(25, crate::kv_int8::combine_groups(hd)),
        ]),
        dispatch: DispatchShape {
            threadgroups: (m, q_heads, 1),
            threads_per_threadgroup: (32 * crate::kv_int8::combine_groups(hd), 1, 1),
            m_scaling: Some(MScaling {
                axis: MScaleAxis::X,
                bucket_m: super::ids::BucketM::new(m),
                set_axis: None,
            }),
        },
        bindings: baked(vec![
            out,
            scratch_at(super::kernel_bindings::DECODE_PARTIALS_SLOT, packed_bytes),
        ]),
    };
    Some([pack, split, combine])
}

/// The steel/NAX paged prefill attention's grid: one threadgroup per
/// (BQ-block of queries, q head), and one Z-layer per sequence
/// (`tid.z = seq_idx`) so a BQ-block never straddles a sequence boundary.
fn steel_paged_dispatch(q_heads: u32, bucket_m: u32, bq: u32, threads: u32) -> DispatchShape {
    DispatchShape {
        threadgroups: (bucket_m.div_ceil(bq), q_heads, 1),
        threads_per_threadgroup: (threads, 1, 1),
        m_scaling: Some(crate::tape::lowered::MScaling {
            set_axis: Some(crate::tape::lowered::SetAxis::Seqs(
                crate::tape::lowered::MScaleAxis::Z,
            )),
            axis: crate::tape::lowered::MScaleAxis::X,
            bucket_m: super::ids::BucketM::new(bucket_m),
        }),
    }
}

/// Co-resident NeoX-pair lane layout for the decode rope-on-read path
/// (`AttentionViaCacheConstants::pair_coresident`, shader slot 12). Returns
/// `Some(1)` when rope-on-read is active AND the NeoX pairing offset is
/// `head_dim/2` so each lane's `{d, d+head_dim/2}` pair is co-resident —
/// making the on-read rope in-lane (no `simd_shuffle`). Admits BOTH full
/// NeoX (`rot_dim == head_dim`, `pair_off == head_dim/2`) AND proportional
/// rope (`rot_dim < head_dim`, `pair_off == head_dim/2`, gemma4 global
/// hd512/rot128): for proportional the co-resident layout already pairs
/// element `d` with `d + head_dim/2`, and the in-lane kernel skips first-side
/// indices outside the `rot_dim/2` rotary window. The single requirement is
/// `pair_off == head_dim/2` (so the lane's co-resident `+head_dim/2` partner
/// IS the rope pair). `None` whenever rope-on-read is off, which is
/// byte-identical to non-spans.
fn pair_coresident_param(arm: Option<RopeOnReadArm>, head_dim: u32) -> Option<u32> {
    let arm = arm?;
    // The co-resident lane holds `{d, d+head_dim/2}`; that is the rope pair
    // iff `pair_off == head_dim/2` (true for full NeoX AND gemma4's
    // proportional rope, where pair_off is set to head_dim/2 in
    // `rope_on_read_params`). Any other pairing falls back to the shuffle path.
    if arm.pair_off.get() != head_dim / 2 {
        return None;
    }
    // The co-resident lane layout splits its `qk_per_thread =
    // head_dim / 32` elements into two EQUAL halves (`np =
    // qk_per_thread / 2` in `attn_elem_off`), one either side of
    // `head_dim/2`. That integer division truncates when
    // `qk_per_thread` is ODD, so a lane would claim `np` elements
    // from the first half and `qk_per_thread - np` from the second —
    // the union across lanes then reads some elements twice and
    // others never. head_dim 96 (phi-3) is the first shape to hit
    // it: 96/32 = 3. Every head_dim that works today is a multiple
    // of 64 (64/128/256/512 → 2/4/8/16), so this excludes nothing
    // that currently runs.
    if !(head_dim / 32).is_multiple_of(2) {
        return None;
    }
    Some(1)
}

/// Where in a bake one step lowers: the bake point's addressing, bucket and KV cap, the layer its
/// own layers are offset by, and the row-count divisor in force.
#[derive(Clone, Copy)]
struct StepAt {
    chunked: bool,
    bucket_m: u32,
    /// The fewest rows a request this bucket runs holds ([`BakePoint::fewest_rows`]).
    fewest_rows: std::num::NonZeroU32,
    /// Added to each step's own layer at weight-binding time (a rolled body lowers at 0).
    layer_offset: u32,
    /// The rung's per-sequence block-table capacity (`KvCachePool::max_blocks_per_seq`): the
    /// `MaxBlocksPerSeq` constant sites and the rope-once `roped_k_scratch`'s `num_pages`.
    block_cap: u32,
    /// 1, or `vision_merge_factor` past the merger reshape: post-merge ops dispatch over
    /// `bucket_m / m_divisor` rows.
    m_divisor: u32,
}

/// The shared scratch a tape's commands bind, each the running max over the commands that
/// grow it: the split-K partials and W4A8 pre-pass, the MoE and GDN op scratch, the rope-once K.
#[derive(Clone, Copy, Debug, Default)]
struct ScratchBytes {
    splitk: u32,
    moe: u32,
    roped_k: u32,
}

/// One half of a tape lowered: the tape, what its sampled rows' steps write of the logits
/// (`None`: it has none), and per command the step rows it was lowered from.
struct LoweredHalf {
    tape: LoweredMetalTape,
    logits_rows: Option<LogitsRows>,
    command_rows: Vec<Vec<u32>>,
}

/// `commands`, each a [`TapeCommand::Dispatch`].
fn dispatched(
    commands: impl IntoIterator<Item = LoweredCommand>,
) -> Result<Vec<TapeCommand>, LoweringError> {
    Ok(commands.into_iter().map(TapeCommand::Dispatch).collect())
}

/// Lower one step to zero, one, or many `LoweredCommand`s. Most steps
/// produce exactly one; the metadata-only `Reshape` produces zero;
/// `MetalStep::AffineQmm` in the matmul branch produces two when the
/// dispatcher picks `QmmTKernel::SplitK` (the `affine_qmm_t_splitk`
/// kernel writes a `[split_k, M, N]` partial into a shared scratch
/// buffer, then `splitk_reduce_sum` reduces it into the AffineQmm's
/// arena slot).
///
/// `at.layer_offset` is added to each step's own layer at weight-binding
/// time (the cuda interpreter's `let layer = ctx.layer_offset + layer;`).
/// A rolled loop's body is lowered once at offset 0; its later
/// iterations advance the layer at load (`Binding::bump_layer`).
///
/// `scratch.splitk` is the running max of `split_k * M * N *
/// elem_size_bytes(dtype)` across every `AffineQmm` in this tape that
/// picked `SplitK`. The worker uses it to size the shared scratch
/// buffer that `Binding::Scratch` resolves against.
fn lower_one(
    p: &ModelFacts,
    inst: &MetalStep,
    w: RowSources<'_>,
    at: StepAt,
    scratch: &mut ScratchBytes,
    reading: CodesReading<'_>,
) -> Result<Vec<TapeCommand>, LoweringError> {
    let StepAt {
        chunked,
        bucket_m,
        fewest_rows,
        layer_offset,
        block_cap,
        m_divisor,
    } = at;
    let CodesReading {
        profile,
        class: gen_class,
        ..
    } = reading;
    // `eff_m` = the live row count this op operates on at the bucket
    // level. For everything before the merger reshape this is `bucket_m`;
    // for the merger's `[num_tokens / vision_merge_factor, ...]` ops it
    // shrinks by the merge factor. m_scaling's `bucket_m` field stays the
    // FULL bucket so the runtime `num_tokens` rescale is relative to the
    // whole bucket (correct for both partial-bucket prefill and the
    // num_tokens == bucket_m vision golden path).
    let eff_m = bucket_m / m_divisor.max(1);
    use MetalStep as I;

    // A verify-sized bucket's paged attention is the decode kernel's, one query row per token: its
    // few rows each read the whole context, which the paged prefill kernel walks with a handful of
    // threadgroups where the decode kernel splits the keys.
    if bucket_m <= crate::op_abi::METAL_VERIFY_ROWS {
        let decode = match inst {
            I::AttentionPrefillPaged(q, out, layer, pairing) => {
                Some(I::AttentionViaCache(*q, *out, *layer, *pairing))
            }
            I::SlidingAttentionPrefillPaged(q, out, layer, pairing) => {
                Some(I::SlidingAttentionViaCache(*q, *out, *layer, *pairing))
            }
            _ => None,
        };
        if let Some(decode) = decode {
            return lower_one(p, &decode, w, at, scratch, reading);
        }
    }

    let cmd = match inst {
        // ── A one-row decode attention running its KV writer ──
        I::RopedAttention(f) => {
            if bucket_m != 1 {
                return Err(LoweringError::OneRowFold { bucket_m });
            }
            let (writer_site, attention_site) = w.site.split_at(f.writer_sources.min(w.site.len()));
            let mut part = |step: &MetalStep, site| {
                lower_one(p, step, RowSources { site, ..w }, at, scratch, reading)
            };
            let writer = part(&f.writer, writer_site)?;
            let attention = part(&f.attention, attention_site)?;
            let shape = || LoweringError::RopedAttentionShape { index: w.index };
            let ([TapeCommand::Dispatch(writer)], [TapeCommand::Dispatch(attention), rest @ ..]) =
                (writer.as_slice(), attention.as_slice())
            else {
                return Err(shape());
            };
            let fused = roped_attention_command(attention, writer).ok_or_else(shape)?;
            return Ok(std::iter::once(fused.into())
                .chain(rest.iter().cloned())
                .collect());
        }

        // ── A row program: row-wise steps over one width as one command ──
        I::RowProgram(r) => {
            use crate::tape::step::RowInstr as R;
            let arena = |slot: Option<Slot>, binding_index| {
                slot.map(|slot| Binding::ArenaSlot {
                    slot: slot.get(),
                    binding_index,
                })
            };
            let mut bindings: Vec<Binding> = (0u8..)
                .zip(&r.inputs)
                .filter_map(|(k, s)| arena(*s, k))
                .chain((4u8..).zip(&r.outputs).filter_map(|(k, s)| arena(*s, k)))
                .collect();
            // Its site lists the weights in instruction order: a gain binds at 7 + its index, a
            // scalar weight at 15 + its.
            let mut site = 0u32;
            for instr in r.instrs.iter().flatten() {
                let (layer, binding_index) = match *instr {
                    R::Norm { gain, .. } => (r.gains[usize::from(gain)], 7 + gain),
                    R::ScaleWeight { scalar, .. } => (r.scalars[usize::from(scalar)], 15 + scalar),
                    _ => continue,
                };
                let layer = layer.ok_or(LoweringError::RowProgramWeight)?;
                let layer = super::ids::LayerId::new(layer.get() + layer_offset);
                let ix = w.of(WeightKind::RmsNorm, site)?;
                bindings.push(source(ix, WeightTensor::Weight, layer, binding_index));
                site += 1;
            }
            LoweredCommand {
                kernel: KernelId::RowProgram,
                library: "row_program",
                function: row_program_kernel_static_name(p, scale_dtype_for(p)),
                constants: Vec::<ConstantValue>::from(&**r).into_baked(),
                dispatch: DispatchShape {
                    threadgroups: (bucket_m, 1, 1),
                    threads_per_threadgroup: (super::kernel_constants::NORM_THREADS, 1, 1),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                },
                bindings: baked(bindings),
            }
        }

        // ── Token embedding ────────────────────────────────────────
        I::Embed(out_slot, width) => {
            let out_slot = &out_slot.get();
            LoweredCommand {
                kernel: KernelId::Embed,
                library: "embed",
                function: pick_specialized_symbol(
                    "embed_f16_specialized",
                    "embed_bf16_specialized",
                    p.act_dtype(),
                ),
                constants: super::kernel_constants::EmbedConstants {
                    bucket_m: super::ids::BucketM::new(bucket_m),
                    // Embedding-table row stride = the rows the step writes: the residual-stream
                    // width (NOT Q_SIZE — they differ when head_dim != hidden/num_heads, e.g.
                    // Qwen3.5 head_dim=256), or a drafter's target's through its target's table.
                    q_size: super::ids::QSize::new(width.get()),
                }
                .into_baked(),
                // 1D dispatch over the `bucket_m` tokens; one thread per
                // token gathers a row from `embed_tokens.weight`. Scales
                // proportionally with actual M at dispatch time.
                dispatch: {
                    let mut d = DispatchShape::dispatch_1d(bucket_m, THREADS_PER_GROUP);
                    d.m_scaling = Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    });
                    d
                },
                bindings: baked(vec![
                    // out: arena[out_slot]
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    // weight: embed_tokens.weight (layer 0; Embed is not layered)
                    source(
                        w.of(WeightKind::Embedding, 0)?,
                        WeightTensor::Weight,
                        super::ids::LayerId::new(0),
                        1,
                    ),
                    // input_ids
                    Binding::Runtime {
                        kind: RuntimeBindingKind::InputIds,
                        binding_index: 2,
                    },
                ]),
            }
        }

        // ── Standalone RMSNorm ─────────────────────────────────────
        // The step is `RmsNorm(in_slot, out_slot, ...)`. An earlier
        // `(out_slot, in_slot, ...)`
        // pattern here silently swapped the names — the kernel read
        // from a fresh slot and overwrote the upstream tile.
        I::RmsNorm(in_slot, out_slot, layer, hidden_size, m_multiplier) => {
            let (in_slot, out_slot, layer, hidden_size, m_multiplier) = (
                &in_slot.get(),
                &out_slot.get(),
                &layer.get(),
                &hidden_size.get(),
                &m_multiplier.get(),
            );
            LoweredCommand {
                kernel: KernelId::RmsNorm,
                library: "rmsnorm",
                // Symbol names are `rmsnorm_<T_act>_s_<T_scale>_specialized`.
                // `scale_dtype_for(p)` flips between `_s_f16_` (Llama
                // family) and `_s_bf16_` (Qwen3 family) based on the
                // canonical's on-disk scale-storage convention.
                function: rmsnorm_kernel_static_name(p, scale_dtype_for(p)),
                constants: super::kernel_constants::RmsNormConstants {
                    // Total row count = bucket_m * m_multiplier. For
                    // standard residual-stream norms m_multiplier=1
                    // (rows-per-token). For per-head q_norm/k_norm
                    // (Qwen3) m_multiplier=num_q_heads/num_kv_heads —
                    // the input is treated as `[T*heads, head_dim]` and
                    // the kernel needs T*heads RMSNORM_M rows.
                    bucket_m: super::ids::BucketM::new(bucket_m * *m_multiplier),
                    // Per-instruction `hidden_size` — for the standard
                    // residual-stream norm this is the hidden size; for
                    // per-head q_norm/k_norm (Qwen3) it's the head dim.
                    q_size: super::ids::QSize::new(*hidden_size),
                    rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                    weight_offset: p.norm_offset().get(),
                }
                .into_baked(),
                // Dispatch: `bucket_m * m_multiplier` threadgroups at
                // bake time; runtime scaling rule
                // (`worker::scale_tg_for_num_tokens`) computes
                // `scaled = baseline * n / s.bucket_m` where
                // `n = num_tokens`. Setting `baseline = bucket_m * m_mult`
                // and `s.bucket_m = bucket_m` makes `scaled = num_tokens *
                // m_mult` — exactly the per-head row count we need.
                dispatch: DispatchShape {
                    threadgroups: (bucket_m * *m_multiplier, 1, 1),
                    threads_per_threadgroup: (norm_threads(QSize::new(*hidden_size)), 1, 1),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *in_slot,
                        binding_index: 1,
                    },
                    source(
                        w.of(WeightKind::RmsNorm, 0)?,
                        WeightTensor::Weight,
                        super::ids::LayerId::new(*layer + layer_offset),
                        2,
                    ),
                ]),
            }
        }

        // ── Scalar-offset RMSNorm (Gemma `rmsnorm(x, weight + 1.0)`) ─
        // Identical to `RmsNorm` except the `(1 + w)` offset rides the
        // instruction's `offset` field (the DSL's explicit `+ 1.0`),
        // not the model's norm offset. `hidden_size` /
        // `m_multiplier` are baked by `ScalarOffsetRmsNormImpl::fan_out`
        // (residual = HIDDEN_SIZE/1; per-head q/k = head_dim/num_heads).
        I::ScalarOffsetRmsNorm(in_slot, out_slot, layer, offset, hidden_size, m_multiplier) => {
            let (in_slot, out_slot, layer, offset, hidden_size, m_multiplier) = (
                &in_slot.get(),
                &out_slot.get(),
                &layer.get(),
                &offset.get(),
                &hidden_size.get(),
                &m_multiplier.get(),
            );
            LoweredCommand {
                kernel: KernelId::RmsNorm,
                library: "rmsnorm",
                function: rmsnorm_kernel_static_name(p, scale_dtype_for(p)),
                constants: super::kernel_constants::RmsNormConstants {
                    bucket_m: super::ids::BucketM::new(bucket_m * *m_multiplier),
                    q_size: super::ids::QSize::new(*hidden_size),
                    rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                    weight_offset: *offset,
                }
                .into_baked(),
                dispatch: DispatchShape {
                    threadgroups: (bucket_m * *m_multiplier, 1, 1),
                    threads_per_threadgroup: (norm_threads(QSize::new(*hidden_size)), 1, 1),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *in_slot,
                        binding_index: 1,
                    },
                    source(
                        w.of(WeightKind::RmsNorm, 0)?,
                        WeightTensor::Weight,
                        super::ids::LayerId::new(*layer + layer_offset),
                        2,
                    ),
                ]),
            }
        }

        // ── Unit-gain RMSNorm (mlx RMSNormNoScale — Gemma4 v_norm) ─
        // Same row math as `RmsNorm` with gain ≡ 1 and NO weight
        // binding. (hidden_size, m_multiplier) are per-instruction —
        // baked per attention class by `RmsNormUnitImpl::fan_out`
        // (Gemma4: sliding 256×8, global 512×1).
        I::RmsNormUnit(in_slot, out_slot, hidden_size, m_multiplier) => {
            let (in_slot, out_slot, hidden_size, m_multiplier) = (
                &in_slot.get(),
                &out_slot.get(),
                &hidden_size.get(),
                &m_multiplier.get(),
            );
            LoweredCommand {
                kernel: KernelId::RmsNormUnit,
                library: "rmsnorm",
                function: pick_specialized_symbol(
                    "rmsnorm_unit_f16_specialized",
                    "rmsnorm_unit_bf16_specialized",
                    p.act_dtype(),
                ),
                // The unit kernel declares fn-consts 0..2 only (no
                // WEIGHT_OFFSET slot 3); RmsNormConstants sets 0..3 and the
                // extra constant is tolerated.
                constants: super::kernel_constants::RmsNormConstants {
                    bucket_m: super::ids::BucketM::new(bucket_m * *m_multiplier),
                    q_size: super::ids::QSize::new(*hidden_size),
                    rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                    weight_offset: 0.0,
                }
                .into_baked(),
                dispatch: DispatchShape {
                    threadgroups: (bucket_m * *m_multiplier, 1, 1),
                    threads_per_threadgroup: (norm_threads(QSize::new(*hidden_size)), 1, 1),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *in_slot,
                        binding_index: 1,
                    },
                ]),
            }
        }

        // ── Multiply by a loaded [1]-shaped weight (Gemma4 layer_scalar) ─
        // out = in * w[0] over the [M, HIDDEN_SIZE] hidden state.
        // Exact-thread elementwise dispatch like `Add`; the weight
        // loads through the RmsNorm-kind accessor (a 1-element gain).
        I::ScalarWeightMul(in_slot, out_slot, layer) => {
            let (in_slot, out_slot, layer) = (&in_slot.get(), &out_slot.get(), &layer.get());
            LoweredCommand {
                kernel: KernelId::ScalarWeightMul,
                library: "elementwise",
                function: pick_specialized_symbol(
                    "scalar_weight_mul_f16_specialized",
                    "scalar_weight_mul_bf16_specialized",
                    p.act_dtype(),
                ),
                constants: &[],
                dispatch: {
                    let mut d = DispatchShape::dispatch_1d(
                        eff_m * (p.hidden().get() as u32),
                        THREADS_PER_GROUP,
                    );
                    d.m_scaling = Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    });
                    d
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *in_slot,
                        binding_index: 1,
                    },
                    source(
                        w.of(WeightKind::RmsNorm, 0)?,
                        WeightTensor::Weight,
                        super::ids::LayerId::new(*layer + layer_offset),
                        2,
                    ),
                ]),
            }
        }

        // ── Fused residual-add + RMSNorm ───────────────────────────
        I::FusedAddRmsNorm(delta_slot, residual_slot, layer, hidden_size, _m_multiplier) => {
            let (delta_slot, residual_slot, layer, hidden_size) = (
                &delta_slot.get(),
                &residual_slot.get(),
                &layer.get(),
                &hidden_size.get(),
            );
            {
                LoweredCommand {
                    kernel: KernelId::FusedAddRmsNorm,
                    library: "fused_add_rmsnorm",
                    function: fused_add_rmsnorm_kernel_static_name(p, scale_dtype_for(p)),
                    constants: super::kernel_constants::RmsNormConstants {
                        bucket_m: super::ids::BucketM::new(bucket_m),
                        // Per-instruction hidden_size — see I::RmsNorm
                        // arm. FusedAddRmsNorm is always on the residual
                        // stream so it's always the hidden size, but
                        // we plumb it through the field for uniformity.
                        q_size: super::ids::QSize::new(*hidden_size),
                        rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                        weight_offset: p.norm_offset().get(),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, 1, 1),
                        threads_per_threadgroup: (norm_threads(QSize::new(*hidden_size)), 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        // residual: read+write (in-place add target,
                        // norm-input source)
                        Binding::ArenaSlot {
                            slot: *residual_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *delta_slot,
                            binding_index: 1,
                        },
                        source(
                            w.of(WeightKind::RmsNorm, 0)?,
                            WeightTensor::Weight,
                            super::ids::LayerId::new(*layer + layer_offset),
                            2,
                        ),
                    ]),
                }
            }
        }

        // ── FusedAddRmsNorm with per-instruction offset (Gemma3) ───
        // `add(delta, residual)` then `rmsnorm(·, weight + offset)` —
        // gemma3's sandwich norms write the `+ 1.0` explicitly, so the
        // offset rides the instruction field instead of the global
        // the model's norm offset. Always on the residual stream
        // (HIDDEN_SIZE; m=1) — residual adds are never per-head.
        I::FusedAddRmsNormWithOffset(delta_slot, residual_slot, layer, offset) => {
            let (delta_slot, residual_slot, layer, offset) = (
                &delta_slot.get(),
                &residual_slot.get(),
                &layer.get(),
                &offset.get(),
            );
            LoweredCommand {
                kernel: KernelId::FusedAddRmsNorm,
                library: "fused_add_rmsnorm",
                function: fused_add_rmsnorm_kernel_static_name(p, scale_dtype_for(p)),
                constants: super::kernel_constants::RmsNormConstants {
                    bucket_m: super::ids::BucketM::new(bucket_m),
                    q_size: super::ids::QSize::new(p.hidden().get() as u32),
                    rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                    weight_offset: *offset,
                }
                .into_baked(),
                dispatch: DispatchShape {
                    threadgroups: (bucket_m, 1, 1),
                    threads_per_threadgroup: (
                        norm_threads(QSize::new(p.hidden().get() as u32)),
                        1,
                        1,
                    ),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *residual_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *delta_slot,
                        binding_index: 1,
                    },
                    source(
                        w.of(WeightKind::RmsNorm, 0)?,
                        WeightTensor::Weight,
                        super::ids::LayerId::new(*layer + layer_offset),
                        2,
                    ),
                ]),
            }
        }

        // ── Gemma4 post-FFN tail: rmsnorm → add → scalar_weight_mul ─
        I::NormAdd(delta, residual, out, norm, hidden) => {
            let (delta, residual, out, hidden) =
                (&delta.get(), &residual.get(), &out.get(), &hidden.get());
            {
                let rows = super::kernel_constants::RmsNormConstants {
                    bucket_m: super::ids::BucketM::new(bucket_m),
                    q_size: super::ids::QSize::new(*hidden),
                    rms_norm_eps: super::ids::RmsNormEps::new(norm.eps.get()),
                    weight_offset: norm.offset.get(),
                };
                let mut constants: Vec<ConstantValue> = rows.into();
                constants.push(ConstantValue::boolean(
                    super::constants::ConstSlot::new(5),
                    true,
                ));
                let layer = super::ids::LayerId::new(norm.layer.get() + layer_offset);
                let arena = |slot: &u32, binding_index| Binding::ArenaSlot {
                    slot: *slot,
                    binding_index,
                };
                LoweredCommand {
                    kernel: KernelId::NormAddScalarMul,
                    library: "fused_add_rmsnorm",
                    function: norm_add_scalar_mul_kernel_static_name(p, scale_dtype_for(p)),
                    constants: constants.into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, 1, 1),
                        threads_per_threadgroup: (norm_threads(QSize::new(*hidden)), 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        arena(delta, 0),
                        arena(residual, 1),
                        arena(out, 2),
                        source(
                            w.of(WeightKind::RmsNorm, 0)?,
                            WeightTensor::Weight,
                            layer,
                            3,
                        ),
                    ]),
                }
            }
        }
        I::NormAddScalarMul(delta_slot, residual_slot, out_slot, layer, hidden_size) => {
            let (delta_slot, residual_slot, out_slot, layer, hidden_size) = (
                &delta_slot.get(),
                &residual_slot.get(),
                &out_slot.get(),
                &layer.get(),
                &hidden_size.get(),
            );
            {
                LoweredCommand {
                    kernel: KernelId::NormAddScalarMul,
                    library: "fused_add_rmsnorm",
                    function: norm_add_scalar_mul_kernel_static_name(p, scale_dtype_for(p)),
                    // Same fn-const quartet as FusedAddRmsNorm (M, hidden,
                    // eps, weight_offset) — the kernel reuses FUSED_ARN_*.
                    constants: super::kernel_constants::RmsNormConstants {
                        bucket_m: super::ids::BucketM::new(bucket_m),
                        q_size: super::ids::QSize::new(*hidden_size),
                        rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                        weight_offset: p.norm_offset().get(),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, 1, 1),
                        threads_per_threadgroup: (norm_threads(QSize::new(*hidden_size)), 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        // 0: delta (down-proj output; norm input, read)
                        Binding::ArenaSlot {
                            slot: *delta_slot,
                            binding_index: 0,
                        },
                        // 1: residual (read)
                        Binding::ArenaSlot {
                            slot: *residual_slot,
                            binding_index: 1,
                        },
                        // 2: out (write — the new hidden_states)
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 2,
                        },
                        // 3: post-FFN norm gains [hidden] (RmsNorm sub-slot 0)
                        source(
                            w.of(WeightKind::RmsNorm, 0)?,
                            WeightTensor::Weight,
                            super::ids::LayerId::new(*layer + layer_offset),
                            3,
                        ),
                        // 4: layer_scalar [1] (RmsNorm sub-slot 1)
                        source(
                            w.of(WeightKind::RmsNorm, 1)?,
                            WeightTensor::Weight,
                            super::ids::LayerId::new(*layer + layer_offset),
                            4,
                        ),
                    ]),
                }
            }
        }

        // ── Generic dense GEMM ─────────────────────────────────────
        I::Gemm(in_slot, out_slot, layer, n, k)
        | I::SampleRows(SampledMatmul::Dense(in_slot, out_slot, layer, n, k), _) => {
            let (in_slot, out_slot, layer, n, k) = (
                &in_slot.get(),
                &out_slot.get(),
                &layer.get(),
                &n.get(),
                &k.get(),
            );
            // The worker dispatches the kernel `pipeline_for_gemm` picks for `dims`, its grid
            // too. `eff_m` shrinks by the merge factor for the merger's post-reshape GEMMs
            // (`[num_tokens / vision_merge_factor, vision_merge_hidden]`); == bucket_m everywhere
            // else.
            return Ok(vec![TapeCommand::Gemm(Gemm {
                dims: GemmDims {
                    m: eff_m,
                    n: *n,
                    k: *k,
                },
                weight: GemmWeight {
                    ix: w.of(WeightKind::Linear, 0)?,
                    which: WeightTensor::Weight,
                    layer: super::ids::LayerId::new(*layer + layer_offset),
                },
                out: Activation::Arena { slot: *out_slot },
                input: Activation::Arena { slot: *in_slot },
            })]);
        }

        // ── MLX-affine int4 matmul (qmv + qmm_t) ──────────────────
        //
        // `MetalStep::AffineQmm` covers every per-Linear shape on a
        // metal-quantized model. The dispatcher rule mirrors MLX
        // `quantized.cpp:1387 QuantizedMatmul::eval_gpu`:
        //   * `bucket_m < vector_limit` → matvec (qmv_quad / qmv_fast /
        //     qmv) per `dispatch_qmv` (`:1365`) — D∈{64,128} pow2-bits
        //     wins quad, then N%8==0 ∧ K%512==0 wins fast, else generic.
        //   * `bucket_m ≥ vector_limit` → matmul (qmm_t for transpose=true).
        //     SplitK is a sibling of qmm_t Standard for B==1; lands in
        //     C3 alongside its downstream sum-reduce.
        //
        // `vector_limit` (`QmvBatchLimit`) rides on the step, baked from
        // `MetalTarget::qmv_batch_limit(K, N, arch_gen)`.
        //
        // Bindings match the kernel signatures in `quantized_qmv.metal`
        // and `quantized_qmm.metal`:
        //   buffer(0) packed weight   buffer(1) scales   buffer(2) biases
        //   buffer(3) x activations   buffer(4) y output
        // K / N (and M for qmm_t) ride as function constants 0/1(/2)
        // post the C1 refactor; the dispatcher never sets them as
        // setBytes — required for dispatch recording.
        //
        // Every sample-rows step lowers its matmul over every row; `sample_rows` realizes it.
        I::AffineQmm(g) | I::SampleRows(SampledMatmul::Affine(g), _) => {
            let AffineMatmul {
                input: in_slot,
                output: out_slot,
                layer,
                n,
                k,
                group_size: group,
                bits: width_bits,
                vector_limit,
                ends: _,
            } = g;
            let (in_slot, out_slot, layer, n, k, vector_limit) = (
                &in_slot.get(),
                &out_slot.get(),
                &layer.get(),
                &n.get(),
                &k.get(),
                &vector_limit.get(),
            );
            let dtype = dequant_dtype_for(p);
            let scale_dtype = scale_dtype_for(p);
            let n_v = *n;
            let k_v = *k;
            let (group, width_bits) = (*group, *width_bits);
            let (bits_v, gs) = (width_bits.get(), group.get());
            let vl = *vector_limit;
            // The weight this row's matmul binds — its vote is every reader's (`CodesReading::codes`).
            let ix = w.of(WeightKind::Linear, 0)?;

            // A narrow projection at a bucket of up to 64 rows on the matrix unit's chips runs the
            // row-parallel fast matvec (`narrow_matvec`): its few columns give the wide matvec a
            // handful of threadgroups and the NAX GEMM's 64-column tile ONE (Qwen3.8-27B's GDN `a`
            // and `b`, 48 x 5120, at the 64-row bucket its 4-lane verify plays: 108 µs a dispatch,
            // ~10 ms a cycle).
            let is_nax =
                profile.is_some_and(|p| crate::tape::targets::is_nax_capable(p.generation));
            if is_nax && narrow_matvec(n_v, k_v, bits_v, bucket_m) {
                let layer = super::ids::LayerId::new(*layer + layer_offset);
                let codes = reading.codes(p, ix, bits_v, k_v, group);
                affine_qmv_command(
                    p,
                    g,
                    bucket_m,
                    None,
                    QmvWeight {
                        layer,
                        ix: w.of(WeightKind::Linear, 0)?,
                        codes,
                    },
                    QmvKernel::Fast,
                    qmv_end_weights(g, w, layer_offset)?,
                )
            } else if bucket_m < vl {
                // Matvec branch (decode-shape). The MLX-mirrored shape
                // heuristic (qmv_fast when N%8==0 && K%512==0, qmv_quad
                // when K∈{64,128}, else generic) — measured 0.28 ms /
                // 3% TPOT faster than the old cost-CSV pick on
                // single-stream M1 Max (the sweep's per-CB overhead
                // biased it toward generic).
                let layer = super::ids::LayerId::new(*layer + layer_offset);
                let codes = reading.codes(p, ix, g.bits.get(), g.k.get(), g.group_size);
                // MLX gates affine qmv_wide on arch gen >= 15 (quantized.cpp:537-539) —
                // M3 and later (M4 is gen 16, M5 is gen 17). `affine_qmv_wide_ok` mirrors
                // that boundary; M1/M2 keep the fold twin.
                let wide_ok = profile
                    .is_some_and(|pr| crate::tape::targets::affine_qmv_wide_ok(pr.generation));
                // Every matvec-band kernel takes the folded ends (`qmv_fast_impl`,
                // `qmv_impl` and `qmv_quad_impl` since #242, `qmv_wide_impl` since the
                // wide gained them) — at any row count the bucket dispatches it.
                // The small-M band (MLX `qmv_wide`, gen-15+): weight groups are
                // dequantized once and reused across the threadgroup's row tile,
                // so the per-sequence weight re-stream the plain row-parallel qmv
                // pays disappears.
                affine_qmv_command(
                    p,
                    g,
                    bucket_m,
                    None,
                    QmvWeight {
                        layer,
                        ix: w.of(WeightKind::Linear, 0)?,
                        codes,
                    },
                    pick_qmv_kernel_wide(n_v, k_v, bits_v, bucket_m, wide_ok),
                    qmv_end_weights(g, w, layer_offset)?,
                )
            // The matmul band takes no ends: the qmm_t kernels have no norm / bias /
            // residual fold, so the shared fold pass only folds a matmul's ends while its
            // bucket sits in the matvec band (every m ≤ 5: the qmv batch limit's floor
            // is 6, so no shape crosses at those buckets).
            } else if g.ends != QmvEnds::default() {
                return Err(LoweringError::OneRowFold { bucket_m });
            } else {
                // Matmul branch (prefill-shape). `pick_qmm_t_kernel`
                // mirrors MLX `quantized.cpp:1411-1424 + :788-805`:
                //   * `Standard` when split_k ≤ 1 (target ~512 tgs).
                //   * `SplitK` when n_tiles × m_tiles is sparse enough
                //     that splitting K into `split_k` partitions pushes
                //     the total threadgroup count up to roughly 512;
                //     fed by the `splitk_reduce_sum` kernel that
                //     collapses the `[split_k, M, N]` partial to
                //     `[M, N]` in the AffineQmm's out slot.
                // NAX hardware MMA (`affine_qmm_t_nax`, MPP `matmul2d`):
                // M5+/A19+ only — `is_nax_capable` gates on arch gen ≥ 17
                // (MLX `mlx/backend/metal/device.cpp:828`). M4 and earlier
                // lack the unit (M4's `matmul2d` emulates and produces a
                // wrong layout), so `is_nax_capable` is false there.
                // ~3× prefill GEMM speedup on M5.
                // 8-bit weights (Gemma4 MLP projections): NAX has
                // `_b_8_` instantiations (byte-per-element W-loader,
                // same MMA) — the dominant Gemma4 prefill lever (the
                // b8 MLP was ~77% of prefill GPU time on the Standard
                // kernel). 3-bit has `_b_3_` instantiations too (the
                // QuantizedBlockLoader's index math is bits=3-exact;
                // MLX's own qdot bits==3 shifts are vendored into
                // metal_nax.h's dequantize), and 2-bit likewise
                // (`_b_2_`: 4 codes per byte, none straddling).
                // SplitK stays b4-only: the picker takes it only for an int4 width.
                let kernel = pick_qmm_t_kernel(
                    QmmTDims {
                        m: bucket_m,
                        fewest_rows,
                        n: n_v,
                        k: k_v,
                        b: /*B=*/ 1,
                    },
                    group,
                    width_bits,
                    is_nax,
                );
                let (library, function) = qmm_t_symbol(p, profile, kernel, width_bits, group, n_v);
                // The matrix unit's int8 lane: a pre-pass quantizes the activations per
                // (row, 64-chunk) into the shared scratch, then the GEMM multiplies them against
                // the codes — 4-bit offset-8 codes as stored (W4A8), or 8-bit codes as written,
                // recentred to int8 as each chunk stages (W8A8, split over K).
                let codes = reading.codes(p, ix, bits_v, k_v, group);
                let int8_lane = matches!(kernel, QmmTKernel::Nax(_))
                    && group.nax().is_some()
                    && k_v.is_multiple_of(64)
                    && bucket_m.is_multiple_of(W4A8_TILE_ROWS);
                let int8_gemm = match bits_v {
                    // Offset8 already implies b4 (`for_bits`), but state it: the W4A8 GEMM
                    // multiplies int4 codes on the int8 lane — a 3-bit or 2-bit bitstream
                    // would misalign there.
                    4 if int8_lane && codes.signed() => W4a8Tile::for_n(n_v).map(|tile| {
                        // A grid too sparse for the wide class's cores splits K instead.
                        let kernel = W4a8Gemm::for_shape(tile, n_v, k_v, bucket_m, gen_class);
                        (
                            KernelId::AffineQmmW4a8,
                            kernel.static_name(dtype, scale_dtype, gs),
                            kernel.cols(),
                            kernel.simdgroups(),
                        )
                    }),
                    // W8A8 takes the loader's shapes only: its multiply is ~1.5x bf16's, but each
                    // 64-deep chunk's scales cost a float rescale of every output, which the
                    // loader's dequant between barriers matches and the producer's overlapped one
                    // does not. Base M5, µs W8A8 / loader / producer: gpt-oss q 4096 x 2880, 512 rows 924 /
                    // 939 / 845, 2048 rows 3691 / 3563 / 3284; o 2880 x 4096, 512 rows 908 / 960 /
                    // 853, 2048 rows 3718 / 3622 / 3340; GLM-4.7-Flash q_b 5120 x 768 (12 K steps,
                    // the loader's) 2048 rows 1121 / 1161 / 1085.
                    8 if kernel == QmmTKernel::Nax(NaxDequant::Loader)
                        && int8_lane
                        && codes == super::kernel_constants::AffineCodes::AsWritten
                        && n_v.is_multiple_of(crate::quantized::W4A8_SPLIT_K_COLS) =>
                    {
                        Some((
                            KernelId::AffineQmmW8a8,
                            crate::quantized::qmm_w8a8_splitk_static_name(
                                dtype,
                                scale_dtype,
                                gs,
                                crate::quantized::W8A8_SPLIT,
                            ),
                            crate::quantized::W4A8_SPLIT_K_COLS,
                            crate::quantized::W8A8_SPLIT.ways(),
                        ))
                    }
                    _ => None,
                };
                if let Some((gemm_kernel, gemm_function, cols, simdgroups)) = int8_gemm {
                    scratch.splitk = (scratch.splitk).max(w4a8_scratch_bytes(bucket_m, k_v));
                    let rows = || {
                        Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::Y,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        })
                    };
                    let quant = LoweredCommand {
                        kernel: KernelId::AffineW4a8Quant,
                        library: "quantized_qmm_nax",
                        function: w4a8_quant_static_name(W4a8Rows::Dense, dtype),
                        // No N: the matmuls of one activation share its pre-pass.
                        constants: baked(
                            [
                                ConstantValue::int(0, k_v as i32),
                                ConstantValue::int(2, bucket_m as i32),
                            ]
                            .into_iter()
                            .chain(codes.constant())
                            .collect(),
                        ),
                        dispatch: DispatchShape {
                            threadgroups: ((k_v / 64).div_ceil(16), bucket_m, 1),
                            threads_per_threadgroup: (128, 1, 1),
                            m_scaling: rows(),
                        },
                        bindings: baked(vec![
                            Binding::ArenaSlot {
                                slot: *in_slot,
                                binding_index: 0,
                            },
                            Binding::Scratch { binding_index: 1 },
                        ]),
                    };
                    let mut bindings = affine_qmm_bindings(
                        *in_slot,
                        *out_slot,
                        super::ids::LayerId::new(*layer + layer_offset),
                        w.of(WeightKind::Linear, 0)?,
                    );
                    for b in bindings.iter_mut() {
                        if matches!(
                            b,
                            Binding::ArenaSlot {
                                binding_index: 3,
                                ..
                            }
                        ) {
                            *b = Binding::Scratch { binding_index: 3 };
                        }
                    }
                    let gemm = LoweredCommand {
                        kernel: gemm_kernel,
                        library: "quantized_qmm_nax",
                        function: gemm_function,
                        constants: super::kernel_constants::AffineQmmTConstants {
                            k: super::ids::KDimI32::new(k_v as i32),
                            n: super::ids::NDimI32::new(n_v as i32),
                            m: super::ids::MDimI32::new(bucket_m as i32),
                            codes,
                        }
                        .into_baked(),
                        dispatch: DispatchShape {
                            threadgroups: (n_v / cols, bucket_m / W4A8_TILE_ROWS, 1),
                            threads_per_threadgroup: (32 * simdgroups, 1, 1),
                            m_scaling: rows(),
                        },
                        bindings: baked(bindings),
                    };
                    return dispatched(vec![quant, gemm]);
                }
                match kernel {
                    QmmTKernel::Nax(_) | QmmTKernel::Standard => {
                        let (tg, tpg) = qmm_t_dispatch_shape(kernel, bucket_m, n_v, /*B=*/ 1);
                        LoweredCommand {
                            kernel: match kernel {
                                QmmTKernel::Nax(_) => KernelId::AffineQmmTNax,
                                _ => KernelId::AffineQmmT,
                            },
                            library,
                            function,
                            constants: super::kernel_constants::AffineQmmTConstants {
                                k: super::ids::KDimI32::new(k_v as i32),
                                n: super::ids::NDimI32::new(n_v as i32),
                                m: super::ids::MDimI32::new(bucket_m as i32),
                                codes: reading.codes(p, ix, bits_v, k_v, group),
                            }
                            .into_baked(),
                            dispatch: DispatchShape {
                                threadgroups: tg,
                                threads_per_threadgroup: tpg,
                                // qmm_t grid = (n_tiles, m_tiles=ceil(M/tile), B): a
                                // 64-row tile on NAX, 32 on Standard
                                m_scaling: Some(crate::tape::lowered::MScaling {
                                    set_axis: None,
                                    axis: crate::tape::lowered::MScaleAxis::Y,
                                    bucket_m: super::ids::BucketM::new(bucket_m),
                                }),
                            },
                            bindings: baked(affine_qmm_bindings(
                                *in_slot,
                                *out_slot,
                                super::ids::LayerId::new(*layer + layer_offset),
                                w.of(WeightKind::Linear, 0)?,
                            )),
                        }
                    }
                    QmmTKernel::SplitK {
                        split_k,
                        k_partition_size,
                        ..
                    } => {
                        // Two commands:
                        //   (1) qmm_t_splitk writes the `[split_k, M, N]`
                        //       partial into `Binding::Scratch`.
                        //   (2) splitk_reduce_sum reads scratch and
                        //       reduces along axis 0 into the AffineQmm's
                        //       arena slot.
                        let elem_bytes = elem_size_bytes(dtype);
                        let scratch_bytes = split_k
                            .saturating_mul(bucket_m)
                            .saturating_mul(n_v)
                            .saturating_mul(elem_bytes);
                        scratch.splitk = (scratch.splitk).max(scratch_bytes);

                        let (tg, tpg) = qmm_t_dispatch_shape(kernel, bucket_m, n_v, /*B=*/ 1);
                        let qmm_t_cmd = LoweredCommand {
                            kernel: KernelId::AffineQmmTSplitK,
                            library,
                            function,
                            // SplitK needs FOUR function constants:
                            // (0=K, 1=N, 2=M, 3=k_partition_size) per
                            // `quantized_qmm.metal:80-83`. The
                            // standalone `MetalAffineQmmT::execute`
                            // (`quantized.rs:776-781`) emits the same
                            // four; missing `k_partition_size` (slot 3)
                            // leaves the partition stride undefined and
                            // every layer's prefill output is garbage.
                            constants: super::kernel_constants::AffineQmmTSplitKConstants {
                                k: super::ids::KDimI32::new(k_v as i32),
                                n: super::ids::NDimI32::new(n_v as i32),
                                m: super::ids::MDimI32::new(bucket_m as i32),
                                k_partition_size: super::ids::KPartitionSizeI32::new(
                                    k_partition_size as i32,
                                ),
                                codes: reading.codes(p, ix, bits_v, k_v, group),
                            }
                            .into_baked(),
                            dispatch: DispatchShape {
                                threadgroups: tg,
                                threads_per_threadgroup: tpg,
                                // qmm_t SplitK grid = (n_tiles, m_tiles=ceil(M/32), split_k)
                                m_scaling: Some(crate::tape::lowered::MScaling {
                                    set_axis: None,
                                    axis: crate::tape::lowered::MScaleAxis::Y,
                                    bucket_m: super::ids::BucketM::new(bucket_m),
                                }),
                            },
                            bindings: baked(affine_qmm_splitk_bindings(
                                *in_slot,
                                super::ids::LayerId::new(*layer + layer_offset),
                                w.of(WeightKind::Linear, 0)?,
                            )),
                        };

                        // splitk_reduce_sum: bindings (0=output → out_slot,
                        // 1=intermediate → Scratch), function constants
                        // (0=M, 1=N, 2=split_k), 1D dispatch over M*N
                        // output elements.
                        let nthreads = bucket_m.saturating_mul(n_v);
                        let reduce_cmd = LoweredCommand {
                            kernel: KernelId::SplitKReduceSum,
                            library: "quantized_splitk_reduce",
                            function: splitk_reduce_kernel_static_name(dtype),
                            constants: super::kernel_constants::SplitKReduceSumConstants {
                                bucket_m: super::ids::BucketM::new(bucket_m),
                                n: super::ids::NDim::new(n_v),
                                split_k: super::ids::SplitK::new(split_k),
                            }
                            .into_baked(),
                            dispatch: {
                                let mut d = DispatchShape::dispatch_1d(nthreads, THREADS_PER_GROUP);
                                // groups = ceil(bucket_m * n_v / TPG) is linear
                                // in M; proportional scaling shrinks it for
                                // actual num_tokens.
                                d.m_scaling = Some(crate::tape::lowered::MScaling {
                                    set_axis: None,
                                    axis: crate::tape::lowered::MScaleAxis::X,
                                    bucket_m: super::ids::BucketM::new(bucket_m),
                                });
                                d
                            },
                            bindings: baked(vec![
                                Binding::ArenaSlot {
                                    slot: *out_slot,
                                    binding_index: 0,
                                },
                                Binding::Scratch { binding_index: 1 },
                            ]),
                        };
                        return dispatched(vec![qmm_t_cmd, reduce_cmd]);
                    }
                }
            }
        }

        // ── Fused silu(gate) * up for the decomposed q-MLP path ───
        //
        // C4 will start emitting `(AffineQmm gate, AffineQmm up,
        // SiluMul)` from the macro when both gate_proj and up_proj
        // are MLX-affine quantized — `MetalFusedGateUpSiluMulImpl`
        // currently rejects non-Dense storage. SiluMul is the
        // elementwise tail of that decomposition; the gate / up
        // arena slots hold the two AffineQmm outputs and SiluMul
        // writes `silu(gate) * up` into out_slot. `width` (per-row
        // element count) rides on the instruction — baked at macro
        // time from the claim's solved gate/up Gemm N, NOT from
        // the model's intermediate size: one model can carry SwiGLU blocks
        // of different widths (Qwen3.5-MoE's 512-wide shared expert
        // vs a dense MLP), and a zero/mismatched global bound made
        // this dispatch a silent no-op.
        I::SiluMul(gate_slot, up_slot, out_slot, width) => {
            let (gate_slot, up_slot, out_slot, width) = (
                &gate_slot.get(),
                &up_slot.get(),
                &out_slot.get(),
                &width.get(),
            );
            {
                let dtype = dequant_dtype_for(p);
                assert!(
                    *width > 0,
                    "SiluMul: width must be > 0 — a zero width dispatches no threads \
                 and silently passes raw gate_proj output downstream"
                );
                let n = bucket_m * width;
                LoweredCommand {
                    kernel: KernelId::SiluMul,
                    library: "silu_mul",
                    function: silu_mul_static_name(dtype),
                    constants: super::kernel_constants::SiluMulConstants {
                        n: super::ids::HiddenSize::new(n),
                    }
                    .into_baked(),
                    // 1D dispatch over M * intermediate_size output elements,
                    // one thread per element. Threadgroup width clamped to
                    // the pipeline's max at execute time would be cleaner;
                    // for now match the elementwise convention used by
                    // `KernelId::Add` / `KernelId::ScalarMul`. Scales
                    // proportionally with M at dispatch time.
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *gate_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *up_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── Fused gelu_tanh(gate) * up — GeGLU q-MLP tail (Gemma) ──
        //
        // GELU sibling of the `SiluMul` arm above: the decomposed
        // GeGLU MLP emits `(AffineQmm gate, AffineQmm up, GeluMul)`
        // when gate/up are MLX-affine quantized (Gemma2/3/4). Same
        // shapes, same dispatch, gelu_tanh activation.
        I::GeluMul(gate_slot, up_slot, out_slot) => {
            let (gate_slot, up_slot, out_slot) =
                (&gate_slot.get(), &up_slot.get(), &out_slot.get());
            {
                let dtype = dequant_dtype_for(p);
                let n = bucket_m * (intermediate(p)?.get() as u32);
                LoweredCommand {
                    kernel: KernelId::GeluMul,
                    library: "silu_mul",
                    function: gelu_mul_static_name(dtype),
                    constants: super::kernel_constants::SiluMulConstants {
                        n: super::ids::HiddenSize::new(n),
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *gate_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *up_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── Qwen3.5 attention output gate: out = attn * sigmoid(gate) ──
        I::GateApply(attn_slot, gate_slot, out_slot) => {
            let (attn_slot, gate_slot, out_slot) =
                (&attn_slot.get(), &gate_slot.get(), &out_slot.get());
            {
                let dtype = dequant_dtype_for(p);
                // out is [M, num_heads * head_dim]; one thread per element,
                // m_scaling rescales the X axis to the runtime token count.
                let n = bucket_m * base(p)?.q_width();
                LoweredCommand {
                    kernel: KernelId::GateApply,
                    library: "gate_apply",
                    function: gate_apply_static_name(dtype),
                    constants: super::kernel_constants::SiluMulConstants {
                        n: super::ids::HiddenSize::new(n),
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *attn_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *gate_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── Splash's DFlash2 drafter: each kernel dispatched as its host op dispatches it
        //    (~/git/splash runtime/ops/DraftAttention.cpp, runtime/ops/DraftSelector.cpp,
        //    runtime/model/QwenTarget.cpp `addCapture`) ──
        I::CaptureHidden(input, capture) => {
            let input = &input.get();
            {
                let dtype = dequant_dtype_for(p);
                let hidden = p.hidden().get() as u32;
                let n = eff_m * hidden;
                LoweredCommand {
                    kernel: KernelId::CaptureRows,
                    library: "dflash2_capture",
                    function: draft_pick(dtype, "capture_rows_f16", "capture_rows_bf16"),
                    constants: super::kernel_constants::CaptureConstants {
                        hidden,
                        slot: capture.slot,
                        slots: capture.slots,
                        elements: n,
                    }
                    .into_baked(),
                    dispatch: draft_rows_1d(n, bucket_m),
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *input,
                            binding_index: 0,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::DraftCapture,
                            binding_index: 1,
                        },
                    ]),
                }
            }
        }
        I::DraftConv(c) => {
            let dtype = dequant_dtype_for(p);
            let g = draft_geometry(p)?;
            let layer = LayerId::new(c.layer.get() + layer_offset);
            let groups = (g.rows * p.hidden().get() as u32).div_ceil(THREADS_PER_GROUP);
            let arena = |slot: Slot, binding_index| Binding::ArenaSlot {
                slot: slot.get(),
                binding_index,
            };
            LoweredCommand {
                kernel: KernelId::DraftConv,
                library: "dflash2",
                function: draft_pick(dtype, "draft_conv_f16", "draft_conv_bf16"),
                constants: draft_constants(p, c.residual.is_some())?,
                dispatch: draft_lanes_grid(groups, g, bucket_m, 1),
                bindings: baked(vec![
                    arena(c.input, 0),
                    arena(c.dynamic, 1),
                    source(w.of(WeightKind::Tensor, 0)?, WeightTensor::Weight, layer, 2),
                    // The preparing stage adds no residual: it binds its input in its place.
                    arena(c.residual.unwrap_or(c.input), 3),
                    arena(c.output, 4),
                ]),
            }
        }
        I::DraftAttention(qkv, out, layer) => {
            let (qkv, out, layer) = (&qkv.get(), &out.get(), &layer.get());
            {
                let dtype = dequant_dtype_for(p);
                let g = draft_geometry(p)?;
                let layer = LayerId::new(*layer + layer_offset);
                let act = draft_act_bytes(p);
                let s = crate::dflash2::AttentionScratch::at(
                    g,
                    super::ids::BucketM::new(bucket_m),
                    act,
                );
                scratch.moe = (scratch.moe).max(s.total as u32);
                let scratch = |at: u64, binding_index| Binding::MoeScratch {
                    binding_index,
                    byte_offset: at as u32,
                };
                let runtime = |kind, binding_index| Binding::Runtime {
                    kind,
                    binding_index,
                };
                let constants = draft_constants(p, true)?;
                let rope = w.of(WeightKind::CosSin, 0)?;
                // Splash's prepare dispatch: a group per 256 value elements, at least one per
                // (row, head) norm task.
                let prepare_groups = (g.rows * g.kv_heads * g.head_dim)
                    .div_ceil(THREADS_PER_GROUP)
                    .max(g.rows * (g.query_heads + g.kv_heads));
                let reorder_groups =
                    (g.rows * g.query_heads * g.head_dim).div_ceil(THREADS_PER_GROUP);
                let splits = crate::dflash2::ATTENTION_SPLITS;
                return dispatched(vec![
                    LoweredCommand {
                        kernel: KernelId::DraftAttentionQkv,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "draft_attention_qkv_f16_rope_f16",
                            "draft_attention_qkv_bf16_rope_bf16",
                        ),
                        constants,
                        dispatch: draft_lanes_grid(prepare_groups, g, bucket_m, 1),
                        bindings: baked(vec![
                            Binding::ArenaSlot {
                                slot: *qkv,
                                binding_index: 0,
                            },
                            scratch(s.queries, 1),
                            source(
                                w.of(WeightKind::RmsNorm, 0)?,
                                WeightTensor::Weight,
                                layer,
                                2,
                            ),
                            source(
                                w.of(WeightKind::RmsNorm, 1)?,
                                WeightTensor::Weight,
                                layer,
                                3,
                            ),
                            source(rope, WeightTensor::Weight, layer, 4),
                            runtime(RuntimeBindingKind::Positions, 5),
                            scratch(s.query_keys, 6),
                            scratch(s.query_values, 7),
                        ]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftAttentionSplit,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "draft_attention_split_f16",
                            "draft_attention_split_bf16",
                        ),
                        constants,
                        dispatch: draft_lanes_grid(g.kv_heads, g, bucket_m, splits),
                        bindings: baked(vec![
                            scratch(s.queries, 0),
                            runtime(RuntimeBindingKind::DraftRingKeys { layer }, 1),
                            runtime(RuntimeBindingKind::DraftRingValues { layer }, 2),
                            runtime(RuntimeBindingKind::DraftRingSlots, 3),
                            runtime(RuntimeBindingKind::Positions, 4),
                            scratch(s.query_keys, 5),
                            scratch(s.query_values, 6),
                            scratch(s.partials, 7),
                        ]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftAttentionReduce,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "draft_attention_reduce_f16",
                            "draft_attention_reduce_bf16",
                        ),
                        constants,
                        dispatch: draft_lanes_grid(g.kv_heads, g, bucket_m, 1),
                        bindings: baked(vec![scratch(s.queries, 0), scratch(s.partials, 1)]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftAttentionReorder,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "draft_attention_reorder_f16",
                            "draft_attention_reorder_bf16",
                        ),
                        constants,
                        dispatch: draft_lanes_grid(reorder_groups, g, bucket_m, 1),
                        bindings: baked(vec![
                            scratch(s.queries, 0),
                            Binding::ArenaSlot {
                                slot: *out,
                                binding_index: 1,
                            },
                        ]),
                    },
                ]);
            }
        }
        I::DraftContextKv(kv, layer) => {
            let (kv, layer) = (&kv.get(), &layer.get());
            {
                let dtype = dequant_dtype_for(p);
                let g = draft_geometry(p)?;
                let layer = LayerId::new(*layer + layer_offset);
                let constants = draft_constants(p, true)?;
                let runtime = |kind, binding_index| Binding::Runtime {
                    kind,
                    binding_index,
                };
                let head = [
                    Binding::ArenaSlot {
                        slot: *kv,
                        binding_index: 0,
                    },
                    source(
                        w.of(WeightKind::RmsNorm, 0)?,
                        WeightTensor::Weight,
                        layer,
                        1,
                    ),
                    source(w.of(WeightKind::CosSin, 0)?, WeightTensor::Weight, layer, 2),
                    runtime(RuntimeBindingKind::Positions, 3),
                    runtime(RuntimeBindingKind::DraftRingKeys { layer }, 4),
                    runtime(RuntimeBindingKind::DraftRingValues { layer }, 5),
                    runtime(RuntimeBindingKind::DraftRingSlots, 6),
                ];
                let tasks = eff_m * g.kv_heads;
                // A cycle's commit, then a prompt's: `route_draft_commit` gates them apart.
                return dispatched(vec![
                    LoweredCommand {
                        kernel: KernelId::DraftContextCommit,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "draft_context_kv_commit_f16_rope_f16",
                            "draft_context_kv_commit_bf16_rope_bf16",
                        ),
                        constants,
                        dispatch: draft_tasks(tasks, bucket_m),
                        bindings: baked(
                            (head.iter().copied())
                                .chain([
                                    runtime(RuntimeBindingKind::DraftRetained, 7),
                                    runtime(RuntimeBindingKind::CuSeqlensQ, 8),
                                    runtime(RuntimeBindingKind::NumTokensU32, 9),
                                ])
                                .collect(),
                        ),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftContextPrefill,
                        library: "dflash2",
                        function: draft_pick(
                            dtype,
                            "prefill_draft_context_kv_f16_rope_f16",
                            "prefill_draft_context_kv_bf16_rope_bf16",
                        ),
                        constants,
                        dispatch: draft_tasks(tasks, bucket_m),
                        bindings: baked(
                            (head.iter().copied())
                                .chain([
                                    runtime(RuntimeBindingKind::CuSeqlensQ, 7),
                                    runtime(RuntimeBindingKind::NumTokensU32, 8),
                                ])
                                .collect(),
                        ),
                    },
                ]);
            }
        }
        I::DraftWindowStore(context) | I::DraftWindowLoad(context) => {
            let context = &context.get();
            {
                let dtype = dequant_dtype_for(p);
                let constants = draft_constants(p, true)?;
                let runtime = |kind, binding_index| Binding::Runtime {
                    kind,
                    binding_index,
                };
                // One simdgroup per row and 64-value group, eight to a threadgroup (Splash's
                // SPLASH_DRAFT_CONTEXT_SIMDGROUPS).
                let groups = (p.hidden().get() as u32).div_ceil(64);
                let dispatch = draft_tasks((eff_m * groups).div_ceil(8), bucket_m);
                let head = [
                    Binding::ArenaSlot {
                        slot: *context,
                        binding_index: 0,
                    },
                    runtime(RuntimeBindingKind::DraftWindow, 1),
                    runtime(RuntimeBindingKind::Positions, 2),
                    runtime(RuntimeBindingKind::DraftRingSlots, 3),
                ];
                let command = |kernel, f16: &'static str, bf16: &'static str, tail: &[Binding]| {
                    LoweredCommand {
                        kernel,
                        library: "dflash2",
                        function: draft_pick(dtype, f16, bf16),
                        constants,
                        dispatch,
                        bindings: baked(head.iter().chain(tail).copied().collect()),
                    }
                };
                let rows = [
                    runtime(RuntimeBindingKind::CuSeqlensQ, 4),
                    runtime(RuntimeBindingKind::NumTokensU32, 5),
                ];
                return dispatched(match inst {
                    // A cycle's commit, then a prompt's: `route_draft_commit` gates them apart.
                    I::DraftWindowStore(_) => vec![
                        command(
                            KernelId::DraftWindowStoreCommit,
                            "draft_window_store_commit_f16",
                            "draft_window_store_commit_bf16",
                            &[
                                runtime(RuntimeBindingKind::DraftRetained, 4),
                                runtime(RuntimeBindingKind::CuSeqlensQ, 5),
                                runtime(RuntimeBindingKind::NumTokensU32, 6),
                            ],
                        ),
                        command(
                            KernelId::DraftWindowStorePrefill,
                            "prefill_draft_window_store_f16",
                            "prefill_draft_window_store_bf16",
                            &rows,
                        ),
                    ],
                    _ => vec![command(
                        KernelId::DraftWindowLoad,
                        "draft_window_load_f16",
                        "draft_window_load_bf16",
                        &rows,
                    )],
                });
            }
        }
        I::DraftSelect(logits, selector) => {
            let (logits, selector) = (&logits.get(), &selector.get());
            {
                let dtype = dequant_dtype_for(p);
                let g = draft_geometry(p)?;
                let s = crate::dflash2::SelectScratch::at(g, super::ids::BucketM::new(bucket_m));
                scratch.moe = (scratch.moe).max(s.total as u32);
                let lanes = g.lanes(super::ids::BucketM::new(bucket_m)).max(1) as u32;
                let constants = draft_select_constants(p, lanes)?;
                let scratch = |at: u64, binding_index| Binding::MoeScratch {
                    binding_index,
                    byte_offset: at as u32,
                };
                let runtime = |kind, binding_index| Binding::Runtime {
                    kind,
                    binding_index,
                };
                let output = |region, binding_index| {
                    runtime(RuntimeBindingKind::DraftOutputs(region), binding_index)
                };
                use crate::dflash2::{DraftOutput as O, PROPOSALS, SAMPLING_SHARDS};
                let unindexed = LayerId::new(0);
                let rows = lanes * PROPOSALS;
                let one = |groups: u32, threads: u32| DispatchShape {
                    threadgroups: (groups, 1, 1),
                    threads_per_threadgroup: (threads, 1, 1),
                    m_scaling: Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    }),
                };
                return dispatched(vec![
                    LoweredCommand {
                        kernel: KernelId::DraftSelectTop16,
                        library: "dflash2_select",
                        function: draft_pick(
                            dtype,
                            "draft_select_top16_sharded_f16",
                            "draft_select_top16_sharded_bf16",
                        ),
                        constants,
                        dispatch: one(rows * SAMPLING_SHARDS, THREADS_PER_GROUP),
                        bindings: baked(vec![
                            Binding::ArenaSlot {
                                slot: *logits,
                                binding_index: 0,
                            },
                            scratch(s.partial_ids, 1),
                            scratch(s.partial_values, 2),
                        ]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftSelectEdges,
                        library: "dflash2_select",
                        function: draft_pick(
                            dtype,
                            "draft_select_edges_f16",
                            "draft_select_edges_bf16",
                        ),
                        constants,
                        dispatch: one(rows, crate::dflash2::EDGE_THREADS),
                        bindings: baked(vec![
                            scratch(s.partial_ids, 0),
                            scratch(s.partial_values, 1),
                            output(O::Candidates, 2),
                            output(O::Unary, 3),
                            Binding::ArenaSlot {
                                slot: *selector,
                                binding_index: 4,
                            },
                            source(
                                w.of(WeightKind::Tensor, 0)?,
                                WeightTensor::Weight,
                                unindexed,
                                5,
                            ),
                            source(
                                w.of(WeightKind::Tensor, 1)?,
                                WeightTensor::Weight,
                                unindexed,
                                6,
                            ),
                            runtime(RuntimeBindingKind::InputIds, 7),
                            runtime(RuntimeBindingKind::NumTokensU32, 8),
                        ]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftSelectWalk,
                        library: "dflash2_select",
                        function: "draft_select_dflash",
                        constants,
                        dispatch: one(lanes, 1),
                        bindings: baked(vec![
                            output(O::Candidates, 0),
                            output(O::Unary, 1),
                            scratch(s.partial_values, 2),
                            output(O::Tokens, 3),
                            output(O::QProbs, 4),
                            output(O::Confidence, 5),
                            runtime(RuntimeBindingKind::DraftLaneParams, 6),
                            runtime(RuntimeBindingKind::NumTokensU32, 7),
                        ]),
                    },
                    LoweredCommand {
                        kernel: KernelId::DraftVerifyRows,
                        library: "dflash2_select",
                        function: "draft_verify_rows",
                        constants,
                        dispatch: DispatchShape {
                            threadgroups: (1, 1, 1),
                            threads_per_threadgroup: (1, 1, 1),
                            m_scaling: None,
                        },
                        bindings: baked(vec![
                            output(O::Confidence, 0),
                            output(O::VerifyRows, 1),
                            runtime(RuntimeBindingKind::DraftLaneParams, 2),
                            runtime(RuntimeBindingKind::NumTokensU32, 3),
                        ]),
                    },
                ]);
            }
        }

        // ── Qwen3.5-MoE shared-expert combine: out = routed + shared_y * sigmoid(g) ──
        I::GateScale(routed_slot, shared_slot, gate_slot, out_slot) => {
            let (routed_slot, shared_slot, gate_slot, out_slot) = (
                &routed_slot.get(),
                &shared_slot.get(),
                &gate_slot.get(),
                &out_slot.get(),
            );
            {
                let dtype = dequant_dtype_for(p);
                // routed/shared_y/out are [M, hidden] residual-stream tiles
                // (the op sits post-MoE); g is [M, 1], row-broadcast via
                // `row = gid / cols` in the shader. One thread per output
                // element, m_scaling rescales X to the runtime token count
                // (cols stays hidden_size, so the row index is M-invariant).
                let cols = p.hidden().get() as u32;
                let n = bucket_m * cols;
                LoweredCommand {
                    kernel: KernelId::GateScale,
                    library: "gate_scale",
                    function: gate_scale_static_name(dtype),
                    constants: super::kernel_constants::GateScaleConstants {
                        n: super::ids::HiddenSize::new(n),
                        cols,
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *routed_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *shared_slot,
                            binding_index: 2,
                        },
                        Binding::ArenaSlot {
                            slot: *gate_slot,
                            binding_index: 3,
                        },
                    ]),
                }
            }
        }

        // ── Qwen3.5 attention output-gate split (per-head deinterleave) ──
        I::GateSplit(qg_slot, q_slot, gate_slot) => {
            let (qg_slot, q_slot, gate_slot) = (&qg_slot.get(), &q_slot.get(), &gate_slot.get());
            {
                let dtype = dequant_dtype_for(p);
                // Each output is [M, num_heads * head_dim]; one thread per
                // output element writes both the query and gate halves.
                let n = bucket_m * base(p)?.q_width();
                LoweredCommand {
                    kernel: KernelId::GateSplit,
                    library: "gate_split",
                    function: gate_split_static_name(dtype),
                    constants: super::kernel_constants::GateSplitConstants {
                        n: super::ids::HiddenSize::new(n),
                        head_dim: base(p)?.head_dim().get(),
                        num_heads: q_heads(p)?,
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *q_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *gate_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *qg_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── MLX-affine int4 quantized embedding (P6) ─────────────
        //
        // `MetalStep::AffineEmbed` replaces `MetalStep::Embed`
        // when `model.embed_tokens` ships as a quantized triple
        // `(weight=U32, scales, biases)` — i.e. every
        // `mlx-community/*-4bit` checkpoint. The fused
        // `affine_embed_<dtype>_gs_<gs>_b_4` kernel reads
        // `vocab_idx = indices[token_row]` then dequants from row
        // `vocab_idx` of the packed weight + scales + biases in one
        // pass (faithful port of `nn.QuantizedEmbedding.__call__`).
        //
        // 2D dispatch:
        //   threadgroups = (ceil((Q_SIZE/2) / 256), bucket_m, 1)
        //   threads_per_threadgroup = (256, 1, 1)
        // The kernel bounds-checks `index.x * 2 >= hidden_size`,
        // which keeps the partial trailing threadgroup safe when
        // Q_SIZE/2 is not a multiple of 256 (Llama-3.2-3B's
        // Q_SIZE=3072 → bytes_per_row=1536 = 6 × 256, clean; Qwen2
        // 1.5B's Q_SIZE=1536 → 768 = 3 × 256, clean; but
        // e.g. Q_SIZE=2048 → 1024 = 4 × 256, no partial threads —
        // pessimistically still safe).
        //
        // Bindings (mirror `affine_qmm_bindings` ordering for
        // consistency with the standalone `MetalAffineEmbed::execute`):
        //   buffer(0) packed weight   buffer(1) scales   buffer(2) biases
        //   buffer(3) input_ids       buffer(4) out (arena[out_slot])
        // hidden_size rides as `[[function_constant(0)]]`.
        I::AffineEmbed(out_slot, group_size, bits, width) => {
            let out_slot = &out_slot.get();
            {
                let dtype = dequant_dtype_for(p);
                let scale_dtype = scale_dtype_for(p);
                let (group, width_bits) = (*group_size, *bits);
                let bits_v = width_bits.get();
                // AffineEmbed reads rows of the step's width (the residual-stream width, or a
                // drafter's target's through its target's table) — NOT `Q_SIZE` (= num_q_heads *
                // head_dim). Llama-3.x / Qwen2.5 have hidden==Q_SIZE so the pre-existing query width
                // worked by coincidence; Qwen3-30B-A3B has hidden=2048, Q_SIZE=4096 — the wrong
                // width yielded out-of-bounds `gindex` into scales and garbage embed output (silent,
                // no fault).
                let hidden_size = width.get();
                // Grid: bits=4 packs 2 codes/byte (hidden/2 threads), bits=8
                // packs 1 code/byte (hidden threads) — one thread per packed
                // byte. bits=3 packs 8 codes per 3 bytes — one thread per
                // 8-element pack (hidden/8 threads), since the group is
                // byte-anchored (group_size is a multiple of 8). bits=2 packs
                // 4 codes/byte (hidden/4 threads) — the else arm's
                // hidden*bits/8.
                let packs_per_row = if bits_v == 3 {
                    hidden_size / 8
                } else {
                    hidden_size * bits_v / 8
                };
                let groups_x = packs_per_row.div_ceil(THREADS_PER_GROUP);
                LoweredCommand {
                    kernel: KernelId::AffineEmbed,
                    library: "quantized_dequantize",
                    function: affine_embed_kernel_static_name(
                        dtype,
                        scale_dtype,
                        group,
                        width_bits,
                    ),
                    constants: super::kernel_constants::AffineEmbedConstants {
                        hidden_size: super::ids::HiddenSize::new(hidden_size),
                        // A row gather reads each row's codes whole: as the device stores them,
                        // never planes (its table is its own tensor; a tied lm_head is not 4-bit
                        // W4A8 here).
                        codes: super::kernel_constants::AffineCodes::of(profile, bits_v),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (groups_x, bucket_m, 1),
                        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::Y,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        source(
                            w.of(WeightKind::AffineQuantEmbedding, 0)?,
                            WeightTensor::Weight,
                            super::ids::LayerId::new(0),
                            0,
                        ),
                        source(
                            w.of(WeightKind::AffineQuantEmbedding, 0)?,
                            WeightTensor::AffineScales,
                            super::ids::LayerId::new(0),
                            1,
                        ),
                        source(
                            w.of(WeightKind::AffineQuantEmbedding, 0)?,
                            WeightTensor::AffineBiases,
                            super::ids::LayerId::new(0),
                            2,
                        ),
                        Binding::Runtime {
                            kind: RuntimeBindingKind::InputIds,
                            binding_index: 3,
                        },
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 4,
                        },
                    ]),
                }
            }
        }

        // ── Fused gate-up SwiGLU MLP (GEMM + SwiGLU in one dispatch) ──
        //
        // Two specialized variants behind `KernelId::FusedGateUpSiluMul`:
        //
        // - **Decode (`bucket_m == 1`)**: dispatches
        //   `fused_gate_up_silu_mul_decode_*_specialized`, which uses
        //   simd_sum dot products. 256 threads/group = 8 simdgroups
        //   × 32 lanes; one simdgroup owns one output. Threadgroup
        //   grid: `(ceil(N/4), 1, 1)` — `MLP_DECODE_BLOCK_M = 4`
        //   outputs per group.
        //
        // - **Prefill (`bucket_m >= 2`)**: dispatches
        //   `fused_gate_up_silu_mul_gemm_steel_*_specialized` (MLX-
        //   steel pattern, BM=BN=32, BK=16, WM=WN=2). 128
        //   threads/group = 4 simdgroups; each simdgroup carries
        //   2×2 = 4 `simdgroup_*8x8` accumulator frags per gate / up.
        //   Threadgroup grid: `(ceil(N/32), ceil(M/32), 1)`.
        //
        // Bindings are identical for both variants: (out, in, weight)
        // at indices 0/1/2. The kernel splits the packed `[gate|up]`
        // weight `[2*N, K]` internally — gate rows [0, N), up rows
        // [N, 2N). The decode-vs-steel symbol pick happens inline
        // below against `bucket_m`.
        I::FusedGateUpSiluMul(in_slot, out_slot, layer) => {
            let (in_slot, out_slot, layer) = (&in_slot.get(), &out_slot.get(), &layer.get());
            {
                fused_gate_up_mul_cmd(
                    p,
                    *in_slot,
                    *out_slot,
                    super::ids::LayerId::new(*layer + layer_offset),
                    false,
                    bucket_m,
                    w.of(WeightKind::Linear, 0)?,
                )?
            }
        }
        I::AffineGatedQmv(g, act) => {
            if bucket_m != 1 {
                return Err(LoweringError::OneRowFold { bucket_m });
            }
            let (n, k, gs, bits) = (g.n.get(), g.k.get(), g.group_size.get(), g.bits.get());
            let codes = reading.codes(p, w.of(WeightKind::Linear, 0)?, bits, k, g.group_size);
            let constants = super::kernel_constants::AffineGatedQmvConstants {
                qmv: super::kernel_constants::AffineQmvConstants {
                    k: super::ids::KDimI32::new(k as i32),
                    n: super::ids::NDimI32::new(n as i32),
                    codes,
                },
                act: ExpertBody::Gated(*act),
            };
            // `affine_qmv_fast`'s shape rule, for both matvecs — and the block rows the gated
            // kernel then runs (`gated_tile_rows`).
            let fast = crate::tape::quantized::qmv_fast_covers(n, k);
            let suffix = if fast { "_fast" } else { "" };
            let (d, s) = (
                dequant_infix(dequant_dtype_for(p)),
                scale_infix(scale_dtype_for(p)),
            );
            let symbol = format!("affine_qmv_gated{suffix}_{d}_s_{s}_gs_{gs}_b_{bits}");
            let layer = super::ids::LayerId::new(g.layer.get() + layer_offset);
            let mut bindings = affine_qmm_bindings(
                g.input.get(),
                g.output.get(),
                layer,
                w.of(WeightKind::Linear, 0)?,
            );
            bindings.extend(qmv_end_weights(g, w, layer_offset)?);
            let up = affine_weight_bindings(w.of(WeightKind::Linear, 1)?, layer);
            bindings.extend(up.map(|b| match b {
                Binding::Source {
                    ix,
                    which,
                    layer,
                    binding_index,
                } => Binding::Source {
                    ix,
                    which,
                    layer,
                    binding_index: binding_index + 5,
                },
                other => other,
            }));
            LoweredCommand {
                kernel: KernelId::AffineQmvGated,
                library: "quantized_qmv",
                function: leak_symbol(symbol),
                constants: (Vec::<ConstantValue>::from(constants).into_iter())
                    .chain(Vec::from(g.ends))
                    .collect::<Vec<_>>()
                    .into_baked(),
                dispatch: DispatchShape {
                    threadgroups: (1, n / crate::tape::quantized::gated_tile_rows(fast), 1),
                    threads_per_threadgroup: (32, 4, 1),
                    m_scaling: None,
                },
                bindings: baked(bindings),
            }
        }
        // Dense GeGLU (Gemma3 text MLP) — same fused gate/up GEMM +
        // activation-mul kernel as SiLU; the `IS_GELU` fn-const flips
        // the epilogue to gelu_approx (tanh). The quant GeGLU path
        // decomposes to AffineQmm + GeluMul instead.
        I::FusedGateUpGeluMul(in_slot, out_slot, layer) => {
            let (in_slot, out_slot, layer) = (&in_slot.get(), &out_slot.get(), &layer.get());
            {
                fused_gate_up_mul_cmd(
                    p,
                    *in_slot,
                    *out_slot,
                    super::ids::LayerId::new(*layer + layer_offset),
                    true,
                    bucket_m,
                    w.of(WeightKind::Linear, 0)?,
                )?
            }
        }

        // ── RoPE + KV cache append ─────────────────────────────────
        I::RopeAppend(
            _q_slot,
            _k_slot,
            _v_slot,
            q_out_slot,
            k_out_slot,
            v_out_slot,
            layer,
            _pairing,
            class,
            _kv_offsets,
            write,
        ) => {
            let (q_out_slot, k_out_slot, v_out_slot, layer) = (
                &q_out_slot.get(),
                &k_out_slot.get(),
                &v_out_slot.get(),
                &layer.get(),
            );
            {
                let codec = kv_writer_codec(*write, LayerId::new(*layer), layer_offset);
                // 2D dispatch: (M, num_heads) — one threadgroup per
                // (token, head) pair rotates the head's `head_dim` slice
                // and writes K/V to the layer's paged cache page.
                //
                // Geometry class (Gemma4): global tiles use GLOBAL_*
                // (512 head_dim / 1 kv head / rot 128 proportional);
                // sliding tiles use the base consts (256 / 8 / full).
                // Identity on uniform models.
                let is_global = *class == AttnMask::Causal;
                // The global class's page is page-unified: the slot_mapping for a full layer is
                // encoded with it (Gemma4: 32).
                let geometry = self::class(p, class.class())?;
                let (hd, n_kv, rd, bs) = (
                    geometry.head_dim().get(),
                    geometry.kv_heads().get(),
                    geometry.rot_dim().get(),
                    geometry.page().get(),
                );
                // Rotation pairing: standard NeoX pairs lane i with
                // i + rot_dim/2 INSIDE the rot window (full rope and
                // HF-style partial rope, e.g. Qwen3.5 rot 64 of 256).
                // Gemma4's proportional rope (mlx `ProportionalRoPE`)
                // instead rotates the first rot_dim/2 lanes of EACH
                // head half — lane i pairs with i + head_dim/2.
                let pair_off = if is_global && proportional(p)? {
                    hd / 2
                } else {
                    rd / 2
                };
                let n_q_heads = q_heads(p)?;
                let query_only = *write == KvWrite::None;
                // The query alone binds its slot, the rotary table and the positions.
                let bound = |b: &Binding| !query_only || matches!(b.index(), 0 | 3 | 4);
                LoweredCommand {
                    kernel: KernelId::RopeAppend,
                    library: "rope",
                    function: pick_specialized_symbol(
                        "rope_append_f16_specialized",
                        "rope_append_bf16_specialized",
                        p.act_dtype(),
                    ),
                    constants: super::kernel_constants::RopeAppendConstants {
                        head_dim: super::ids::HeadDim::new(hd),
                        num_q_heads: super::ids::NumQHeads::new(q_heads(p)?),
                        num_kv_heads: super::ids::NumKvHeads::new(n_kv),
                        rot_dim: super::ids::RotDim::new(rd),
                        block_size: super::ids::BlockSize::new(bs),
                        blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
                        pair_off: super::ids::RopePairOff::new(pair_off),
                        // Spans: store relocatable K unrotated (skip K-rotation
                        // for flagged blocks). None → byte-identical when off.
                        rope_on_read: if rope_on_read(p)? { Some(1) } else { None },
                        int8: codec.as_ref().map(|(c, _)| *c),
                        query_only,
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, n_q_heads, 1),
                        threads_per_threadgroup: (hd, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(
                        Vec::from(super::kernel_bindings::RopeAppendBindingSet {
                            q_out: super::ids::ArenaSlotIdx::new(*q_out_slot),
                            k_out: super::ids::ArenaSlotIdx::new(*k_out_slot),
                            v_out: super::ids::ArenaSlotIdx::new(*v_out_slot),
                            cos_sin: w.cos_sin(p)?,
                            layer: super::ids::LayerId::new(*layer + layer_offset),
                        })
                        .into_iter()
                        .filter(bound)
                        .chain(codec.into_iter().flat_map(|(_, b)| b))
                        .collect(),
                    ),
                }
            }
        }

        // ── Un-rotated KV cache append (no-RoPE attention) ─────────
        //
        // One threadgroup per (token, kv head), one thread per head
        // element: K and V copied as projected into the layer's paged
        // cache page. Same geometry-class selection as `RopeAppend`.
        I::KvAppend(k_slot, v_slot, layer, class, _offsets, write) => {
            let (k_slot, v_slot, layer) = (&k_slot.get(), &v_slot.get(), &layer.get());
            {
                let codec = kv_writer_codec(*write, LayerId::new(*layer), layer_offset);
                let geometry = self::class(p, class.class())?;
                let (hd, n_kv, bs) = (
                    geometry.head_dim().get(),
                    geometry.kv_heads().get(),
                    geometry.page().get(),
                );
                LoweredCommand {
                    kernel: KernelId::KvAppend,
                    library: "kv_append",
                    function: pick_specialized_symbol(
                        "kv_append_f16",
                        "kv_append_bf16",
                        p.act_dtype(),
                    ),
                    constants: super::kernel_constants::KvAppendConstants {
                        head_dim: super::ids::HeadDim::new(hd),
                        num_kv_heads: super::ids::NumKvHeads::new(n_kv),
                        block_size: super::ids::BlockSize::new(bs),
                        blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
                        int8: codec.as_ref().map(|(c, _)| *c),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, n_kv, 1),
                        threads_per_threadgroup: (hd, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(
                        Vec::from(super::kernel_bindings::KvAppendBindingSet {
                            k: super::ids::ArenaSlotIdx::new(*k_slot),
                            v: super::ids::ArenaSlotIdx::new(*v_slot),
                            layer: super::ids::LayerId::new(*layer + layer_offset),
                        })
                        .into_iter()
                        .chain(codec.into_iter().flat_map(|(_, b)| b))
                        .collect(),
                    ),
                }
            }
        }

        // ── Gemma4 norm-prologue rope: per-head q/k rmsnorm + v unit-
        // norm folded into the rope dispatch ────────────────────────
        I::RopeAppendNormed(
            _q_slot,
            k_slot,
            v_slot,
            q_out_slot,
            _k_out_slot,
            _v_out_slot,
            layer,
            pairing,
            class,
            write,
        ) => {
            let (k_slot, v_slot, q_out_slot, layer) = (
                &k_slot.get(),
                &v_slot.get(),
                &q_out_slot.get(),
                &layer.get(),
            );
            {
                let codec = kv_writer_codec(*write, LayerId::new(*layer), layer_offset);
                assert!(
                    *pairing == RopeFormTag::NeoX,
                    "metal lowering: RopeAppendNormed is NeoX-only (the matcher \
                 requires OpKind::RopeAppend)"
                );
                // Same geometry-class selection as the RopeAppend arm.
                let is_global = *class == AttnMask::Causal;
                let geometry = self::class(p, class.class())?;
                let (hd, n_kv, rd, bs) = (
                    geometry.head_dim().get(),
                    geometry.kv_heads().get(),
                    geometry.rot_dim().get(),
                    geometry.page().get(),
                );
                let staged = super::ids::StagedHeadDim::new(hd)
                    .ok_or(LoweringError::UnstagedHeadDim { head_dim: hd })?;
                let pair_off = if is_global && proportional(p)? {
                    hd / 2
                } else {
                    rd / 2
                };
                let n_q_heads = q_heads(p)?;
                LoweredCommand {
                    kernel: KernelId::RopeAppendNormed,
                    library: "rope",
                    function: rope_append_normed_kernel_static_name(p, scale_dtype_for(p)),
                    constants: super::kernel_constants::RopeAppendNormedConstants {
                        head_dim: staged,
                        num_q_heads: super::ids::NumQHeads::new(n_q_heads),
                        num_kv_heads: super::ids::NumKvHeads::new(n_kv),
                        rot_dim: super::ids::RotDim::new(rd),
                        block_size: super::ids::BlockSize::new(bs),
                        blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
                        pair_off: super::ids::RopePairOff::new(pair_off),
                        rms_norm_eps: super::ids::RmsNormEps::new(p.eps().get()),
                        weight_offset: p.norm_offset().get(),
                        // Spans: store relocatable K NORMED-but-unrotated.
                        rope_on_read: if rope_on_read(p)? { Some(1) } else { None },
                        int8: codec.as_ref().map(|(c, _)| *c),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, n_q_heads, 1),
                        threads_per_threadgroup: (hd, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    // q_out aliases the raw q storage (in-place norm+rotate,
                    // staged through TG memory); k/v bind their RAW slots
                    // read-only — the kernel writes K/V to the cache only.
                    bindings: baked(
                        Vec::from(super::kernel_bindings::RopeAppendNormedBindingSet {
                            q_out: super::ids::ArenaSlotIdx::new(*q_out_slot),
                            k_in: super::ids::ArenaSlotIdx::new(*k_slot),
                            v_in: super::ids::ArenaSlotIdx::new(*v_slot),
                            cos_sin: w.cos_sin(p)?,
                            q_gains: w.of(WeightKind::RmsNorm, 0)?,
                            k_gains: w.of(WeightKind::RmsNorm, 1)?,
                            layer: super::ids::LayerId::new(*layer + layer_offset),
                        })
                        .into_iter()
                        .chain(codec.into_iter().flat_map(|(_, b)| b))
                        .collect(),
                    ),
                }
            }
        }

        // ── Decode-bucket attention (single query token / seq) ─────
        // One decode for both attention classes: the GLOBAL class's geometry
        // (on uniform arches the only one), or the SLIDING class's (Gemma2/3/4
        // local layers), whose `ATTN_WINDOW` function constant carries
        // `p.sliding_window` (the decode kernel skips keys with
        // `kv_len-1 - k >= window`).
        I::AttentionViaCache(q_slot, out_slot, layer, _pairing)
        | I::SlidingAttentionViaCache(q_slot, out_slot, layer, _pairing) => {
            let (q_slot, out_slot, layer) = (&q_slot.get(), &out_slot.get(), &layer.get());
            {
                let attn_class = match inst {
                    I::SlidingAttentionViaCache(..) => AttnClass::Sliding,
                    _ => AttnClass::Full,
                };
                // Spans rope-on-read (the layer's class). All-None when !ROPE_ON_READ.
                let (cache, rope_table) = decode_cache(p, attn_class, chunked, w)?;
                let geometry = self::class(p, attn_class)?;
                // 2D dispatch: (batch, num_q_heads). Each threadgroup
                // computes one head's attention output for one sequence.
                // `bucket_m == batch` for decode buckets.
                //
                // v2 kernel (paged-cache port of MLX sdpa_vector) uses
                // 1024 threads/group = 32 simdgroups × 32 lanes. Each
                // simdgroup processes 1/32 of the K axis with online
                // softmax; no per-token threadgroup_barrier in the K
                // loop. Production path now wires both f16 and bf16 to v2
                // (the v1 2-pass-softmax kernel accumulated bf16 rounding
                // error per layer on Llama-3.2 decode and produced
                // degenerate output after the first decode token).
                let n_q_heads = q_heads(p)?;
                // One threadgroup serves the largest divisor of the GQA group
                // (`DecodeHeads::largest_group`), so the walk reads each key
                // once for the whole group instead of once per query head; the
                // threadgroups count drops to the KV heads' head groups.
                let served = super::ids::DecodeHeads::largest_group(
                    super::ids::HeadDim::new(geometry.head_dim().get()),
                    super::ids::NumQHeads::new(n_q_heads),
                    super::ids::NumKvHeads::new(geometry.kv_heads().get()),
                );
                LoweredCommand {
                    kernel: KernelId::AttentionViaCache,
                    library: "attention",
                    function: pick_specialized_symbol(
                        "attention_via_cache_v2_f16_specialized",
                        "attention_via_cache_v2_bf16_specialized",
                        p.act_dtype(),
                    ),
                    constants: super::kernel_constants::AttentionViaCacheConstants {
                        cache,
                        sinks: match w.sinks() {
                            Some(_) => super::kernel_constants::SinkColumn::Present,
                            None => super::kernel_constants::SinkColumn::Absent,
                        },
                        heads: served,
                        query_rows: QueryRows::for_bucket(bucket_m),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (bucket_m, n_q_heads / served.get(), 1),
                        threads_per_threadgroup: (1024, 1, 1),
                        // AttentionViaCache (decode) — bucket_m == 1 here
                        // (decode bucket). Scaling is a no-op but kept
                        // for uniformity in case decode shares a bucket.
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: super::kernel_bindings::AttentionViaCacheBindingSet {
                        output: super::ids::ArenaSlotIdx::new(*out_slot),
                        q: super::ids::ArenaSlotIdx::new(*q_slot),
                        kv_layer: super::ids::LayerId::new(*layer + layer_offset),
                        rope_on_read: rope_table,
                        sinks: w.sinks(),
                        query_rows: QueryRows::for_bucket(bucket_m),
                    }
                    .into_baked(),
                }
            }
        }

        // ── Prefill-bucket attention reading from the paged KV cache ─
        // The paged variant of `attention_prefill_sdpa_v2_*`. The
        // upstream `RopeAppend` wrote rotated K + raw V into the
        // per-layer paged cache; this kernel reads them through
        // `block_table` indirection. K-axis covers the FULL
        // `seqused_k[seq]` (prefix + new tokens), so the kernel
        // serves chunked-prefill / prefix-cache-hit / multi-turn
        // scenarios that the contiguous prefill kernel cannot
        // (its K-axis = `cu_seqlens_q`, new tokens only).
        //
        // Bindings match the kernel's `set_buffer(i, …)` order:
        // 0 output, 1 Q, 2 cu_seqlens_q, 3 seq_used_k,
        // 4 block_table, 5 K cache (per-layer), 6 V cache (per-layer).
        // Dispatch matches `AttentionPrefillSdpa` (1 Q per
        // threadgroup, head on grid X, Q on grid Y, 1024 threads).
        I::AttentionPrefillPaged(q_slot, out_slot, layer, _pairing)
        | I::SlidingAttentionPrefillPaged(q_slot, out_slot, layer, _pairing) => {
            let (q_slot, out_slot, layer) = (&q_slot.get(), &out_slot.get(), &layer.get());
            {
                // One paged prefill for both attention classes: the GLOBAL class's geometry (on
                // uniform arches the only one), or the SLIDING class's (Gemma's local layers) with its
                // window. A windowed tile kernel skips K-tiles wholly older than the window, making
                // windowed prefill O(T·window).
                let sliding = matches!(inst, I::SlidingAttentionPrefillPaged(..));
                let class = self::class(
                    p,
                    match sliding {
                        true => AttnClass::Sliding,
                        false => AttnClass::Full,
                    },
                )?;
                let (head_dim, num_kv_heads, block_size, window) = if sliding {
                    (
                        class.head_dim().get(),
                        class.kv_heads().get(),
                        class.page().get(),
                        kernel_window(p)?,
                    )
                } else {
                    (
                        class.head_dim().get(),
                        class.kv_heads().get(),
                        class.page().get(),
                        0,
                    )
                };
                let steel_dtype_tag: &str = match p.act_dtype() {
                    crate::tape::lowered::MetalDtype::Bf16 => "bf16",
                    crate::tape::lowered::MetalDtype::F16 => "f16",
                };
                let is_nax =
                    profile.is_some_and(|p| crate::tape::targets::is_nax_capable(p.generation));
                let nax_kernel = is_nax
                    .then(|| crate::steel_paged::NaxTile::of(head_dim, block_size))
                    .flatten();
                // The simdgroup WIDE paged kernel — the pre-NAX steel port of the
                // NAX wide kernel (WN head-dim-slice warps, S exchanged once a
                // step) — takes the head_dims the classic steel kernel cannot
                // (one warp's whole-head O does not fit; `SteelWideTile`): Gemma 4's
                // global layers on M1-M4. Unconditional lookup: on M5+ the NAX kernel
                // above keeps the class (`use_nax` prefers it); earlier GPUs run this one.
                let steel_wide_kernel = crate::steel_paged::SteelWideTile::of(head_dim, block_size);
                // Steel-attention paged kernel — MLX FA-2 algorithm with
                // simdgroup_matrix MMAs (BQ=32, BK=16, BD=128, WM=4). Wins
                // big over the sdpa_vector port for prefill, but at small
                // bucket_m a BQ=32 tile wastes most of its work, so we
                // default-route to SDPA there and steel for bucket_m≥32.
                //
                // Earlier comment claimed a "bisected coherence regression
                // (df84c658d)" — verified false: steel and SDPA emit
                // identical output at every M tested (incl. 2..64 + the
                // BQ=32 / BQ+1 boundary). The "garbage" cited in the bisect
                // was Llama-3.2-3B-Instruct degenerating on bare /v1/
                // completions prompts; same behavior on both kernels and
                // on mlx_lm.server.
                //
                // The four (kernel, dtype) combinations are typed ZSTs in
                // `super::kernel_identity`; routing through `for_kernel<K>`
                // means the (library, function, KERNEL_ID) trio comes from
                // one source. Bug class #8 — drift between the three
                // independent `&'static str` fields — can't recur.
                use crate::steel_paged::steel_paged_symbol;
                // Spans rope-on-read, the class's. All-None when !ROPE_ON_READ.
                let ror = rope_on_read_params(p, !sliding);
                let (ror_rd, ror_po) = (ror.map(|arm| arm.rot_dim), ror.map(|arm| arm.pair_off));
                let ror_on = ror.map(|_| RopeOnReadArm::ON);
                // Steel attention paged needs an instantiation in
                // `attention_steel_paged.metal` for the model's HEAD_DIM
                // (BD template arg). The instantiation list is owned by
                // `scratchy-target-metal/build.rs::STEEL_PAGED_HEAD_DIMS`
                // and exposed here through `steel_paged_symbol()` —
                // `Some(symbol)` means the (dtype, head_dim) combo is
                // built; `None` means we must fall through to SDPA.
                //
                // Routing a HEAD_DIM that's NOT instantiated through
                // steel produces silently-wrong logits (MSL template-
                // instance lookup fails or, worse, links to the wrong
                // `_bd<X>_` symbol — verified on Llama-3.2-1B, HEAD_DIM=64,
                // before the lookup-driven gate landed).
                // NAX matrix-accelerator paged attention (M5+/A19+ only —
                // `is_nax_capable` gates on arch gen ≥ 17). The NAX kernel
                // (`attention_steel_nax_paged`) drives the Apple matrix accelerator via
                // MPP `matmul2d`: ~3.5× the simdgroup steel kernel on the Llama-3B
                // prefill shape (11.8 vs 3.3 TFLOP/s) and on Qwen3.6's head_dim 256
                // (8.5 vs 2.5). Instantiated for head_dims 64 / 128 / 256 over 16-token
                // pages (`nax_paged_kernel`); everything else falls through to the
                // simdgroup steel path below.
                // Class head_dim: 512 has no CLASSIC steel instantiation (one
                // warp's whole-head O does not fit); the WIDE steel kernel covers
                // it over 32-token pages, so Gemma4 global prefill runs it (and
                // anything else the wide table misses still falls back to
                // SDPA-paged).
                let steel_symbol = steel_paged_symbol(steel_dtype_tag, head_dim);
                // Chunked-prefill long-context correctness (the launch-claude bug):
                // the steel/NAX/gqa_shared paged prefill reads pre-roped K from the
                // rope-once-to-scratch buffer (rope-on-read is the universal
                // default). That scratch + the `RopeOnce*` grid MUST cover the WHOLE
                // sequence a continuation chunk attends (computed prefix + new), not
                // just one prefill bucket — else the attention reads past the scratch
                // for prompts > one bucket (~4096 tok) → garbage K → `!!!!`. FIXED by
                // sizing the scratch to `block_cap` blocks (rope-once command
                // construction below) and overriding the `RopeOnce*` grid to the live
                // block-table width in the worker (worker.rs, the `kv_stage_max_blocks`
                // pattern). Steel stays ON (the fast kernel).
                let use_steel =
                    (steel_symbol.is_some() || nax_kernel.is_some() || steel_wide_kernel.is_some())
                        && bucket_m >= BQ_STEEL;
                // Prefer the NAX kernel when its symbol is present AND steel is
                // selected. Its grid uses BQ=64 (vs steel's BQ=32); both kernels
                // share the same bindings/constants and a per-(BQ-block, q_head)
                // grid with seq on Z.
                let use_nax = use_steel && nax_kernel.is_some();
                // The wide steel kernel is the non-NAX hd512 arm: same bindings and
                // constants as the classic steel kernel, its own library/symbol and
                // 512-thread grid (its BQ is 32, the classic's).
                let use_steel_wide = use_steel && !use_nax && steel_wide_kernel.is_some();
                let bq_steel = match nax_kernel.filter(|_| use_nax) {
                    Some(nax) => nax.bq(),
                    None => match steel_wide_kernel.filter(|_| use_steel_wide) {
                        Some(wide) => wide.bq(),
                        None => BQ_STEEL,
                    },
                };
                // GQA-cooperative fallback selection (see the longer comment at the
                // dispatch site below). Computed early so `constants.k_scratch` (slot
                // 11) can be set when the gqa_shared kernel reads pre-roped K from
                // the rope-once scratch. Taken only where no steel-family kernel has
                // an instantiation (head_dim 512 over pages other than 32, or
                // buckets below BQ_STEEL).
                let gqa = q_heads(p)? / num_kv_heads.max(1);
                let use_gqa_shared = !sliding
                    && !use_steel
                    && (8..=32).contains(&gqa)
                    && head_dim.is_multiple_of(32)
                    && head_dim <= 512
                    && block_size <= 64;
                // Spans rope-once-to-scratch on the gqa_shared path: K is roped ONCE
                // into the shared scratch by a preceding RopeOnceGqaShared command,
                // and the attention reads pre-roped K (slot 7 = scratch, ATTN_K_SCRATCH
                // set) with no per-tile smem rotation. The gqa_shared twin of
                // nax_spans/steel_spans below.
                let rope_once = rope_on_read(p)?;
                let gqa_shared_spans = use_gqa_shared && rope_once;
                let nax_spans = use_nax && rope_once;
                let steel_spans = use_steel && !use_nax && rope_once;
                // The sliding class's simdgroup steel spans reads pre-roped K from the scratch with
                // rope-on-read off, so the kb-loop span seek runs on its own gate (`self_only`): a
                // Relocatable span must not attend the preamble at any sliding layer, or its K/V is
                // not a pure function of its bytes (the spans reuse contract).
                let sliding_steel_spans = sliding && steel_spans;
                let constants = super::kernel_constants::AttentionPrefillPagedConstants {
                    // Paged prefill attends the whole cached sequence on a
                    // continuation chunk → FullSeqUsed. Resolved once here; the
                    // witness is a required field so no arm can skip it.
                    geom: super::continuation_witness::KvGeometry::resolve(
                        super::continuation_witness::KvAxis::FullSeqUsed,
                    ),
                    // The class's: GLOBAL or SLIDING on hybrid arches; identity on uniform
                    // models (see the decode arm note).
                    head_dim: super::ids::HeadDim::new(head_dim),
                    num_q_heads: super::ids::NumQHeads::new(q_heads(p)?),
                    num_kv_heads: super::ids::NumKvHeads::new(num_kv_heads),
                    attn_scale: super::ids::AttnScale::new(attention(p)?.scale().get()),
                    // The class's block size (page-unified; Gemma4 global: 32).
                    block_size: super::ids::BlockSize::new(block_size),
                    // Prefill kernels (steel + sdpa paged) stay at the standard
                    // BPC; the steel loader (paged_loader.h) has its own chunk
                    // arithmetic that hasn't been adapted to the BPC=0 fast
                    // path. Decode reader (AttentionViaCache) is the only kernel
                    // currently consulting `attention_blocks_per_chunk(chunked)`.
                    blocks_per_chunk: super::ids::BlocksPerChunk::new(crate::BLOCKS_PER_CHUNK),
                    // The sliding class's window; 0 (full attention) folds every window branch
                    // away. Every kernel here reads slot 7.
                    window: super::ids::AttnWindow::new(window),
                    // Steel kernel reads slot 99; omitting it leaves Metal
                    // undefined and the kernel can hit a diagnostic path
                    // (the b3ddb3b46 regression). sdpa_vector ignores it.
                    debug_mode: if use_steel {
                        Some(super::ids::AttnDebugMode::new(0))
                    } else {
                        None
                    },
                    rot_dim: ror_rd,
                    pair_off: ror_po,
                    rope_on_read: if sliding_steel_spans { None } else { ror_on },
                    // Slot 11: gqa_shared reads pre-roped K from the scratch.
                    k_scratch: if gqa_shared_spans { Some(1) } else { None },
                    self_only: if sliding_steel_spans { Some(1) } else { None },
                    // gpt-oss sinks: the const mirrors the binding's presence —
                    // one field the whole family (steel/NAX/gqa_shared/sdpa and
                    // their per-row twins, via the `..constants` spreads below)
                    // inherits.
                    sinks: w.sinks().map(|_| 1),
                    dense: None,
                };
                // Spans (rope-once-to-scratch): when a steel-family kernel (NAX
                // matrix-accel OR simdgroup steel) OR the GQA-cooperative shared
                // kernel is selected AND rope-on-read is active, K is roped ONCE
                // into the shared scratch by a preceding RopeOnce{Nax,Steel,
                // GqaShared} command, and the attention reads pre-roped K from the
                // scratch at slot 7 (no per-tile rotation, no cos_sin in the
                // attention). The remaining sdpa-paged path keeps the in-kernel
                // cos_sin path.
                //
                // The scratch holds ONE sequence's keys (it has no batch
                // dimension: at `num_pages = block_cap` one sequence is already
                // ~268 MB), so the rope-once pair runs only on single-sequence
                // steps (`OnlyIfOneSequence`). A step with several sequences runs
                // a per-row twin instead (`UnlessOneSequence`): the same attention
                // reading K from the cache through each sequence's own block-table
                // row and re-roping flagged (bit-31) blocks in-kernel — sdpa-paged
                // for steel/NAX, gqa_shared without the scratch for gqa_shared.
                // `route_by_sequence_count` attaches the gates.
                // NAX, simdgroup steel, and gqa_shared all read pre-roped K from the
                // shared `Binding::RopedKScratch` at slot 7 (the rope-once-to-scratch
                // pattern); they share the scratch-source binding flag.
                let roped_k_scratch = nax_spans || steel_spans || gqa_shared_spans;
                // The attention's bindings: K from the rope-once scratch, or from
                // the cache, with cos_sin to re-rope unrotated span blocks when
                // `reropes`.
                let rotary = w.rotary(ror.map(|arm| arm.global))?;
                let sinks = w.sinks();
                let bindings_for = |scratch: bool, reropes: bool| {
                    super::kernel_bindings::AttentionPrefillPagedBindingSet {
                        output: super::ids::ArenaSlotIdx::new(*out_slot),
                        q: super::ids::ArenaSlotIdx::new(*q_slot),
                        kv_layer: super::ids::LayerId::new(*layer + layer_offset),
                        rope_on_read: if reropes { rotary } else { None },
                        nax_roped_k_scratch: scratch,
                        sinks,
                    }
                };
                let bindings = bindings_for(roped_k_scratch, !roped_k_scratch);
                // The per-row twins' constants, neither reading the scratch: the
                // plain twin reads the cache's roped K as is (rope-on-read off);
                // the re-roping twin is sdpa-paged or gqa_shared (no steel debug
                // slot), re-roping span blocks in-kernel.
                let plain_constants = super::kernel_constants::AttentionPrefillPagedConstants {
                    rope_on_read: None,
                    k_scratch: None,
                    self_only: None,
                    ..constants
                };
                let reroping_constants = super::kernel_constants::AttentionPrefillPagedConstants {
                    debug_mode: None,
                    k_scratch: None,
                    rope_on_read: ror_on,
                    self_only: None,
                    ..constants
                };
                let q_heads = q_heads(p)?;
                let sdpa_paged = |constants, bindings| {
                    sdpa_paged_command(p, q_heads, constants, bindings, bucket_m)
                };
                // GQA-cooperative fallback: when steel can't take the shape (head_dim
                // 512 has no steel instantiation — TG memory) AND the GQA ratio is
                // high, the per-(q_head, query) sdpa_vector kernel re-streams
                // identical K/V `gqa`× from device. The gqa_shared kernel stages each
                // paged K/V block through threadgroup memory once per query and fans
                // it out to all heads (one simdgroup per head). Gemma4 global layers
                // (512 hd, 16:1) went from ~350 ms/layer to bandwidth-proportional on
                // T=2930. Gated to gqa >= 8 so low-GQA arches keep the proven
                // sdpa_vector path. (`gqa` / `use_gqa_shared` / `gqa_shared_spans`
                // were computed above so `constants.k_scratch` could be set.)
                if use_steel {
                    // Symbol came from the codegen'd table above
                    // (`steel_symbol.is_some()` is the gate). Build the
                    // command directly instead of going through
                    // `for_kernel::<K>` — there's no typed ZST for steel
                    // because BD lives in the symbol name; see the
                    // comment in `kernel_identity.rs`.
                    //
                    // NAX (matrix-accelerator) wins when it has an instantiation
                    // (M5+, `nax_paged_kernel`); it shares the simdgroup steel
                    // kernel's bindings/constants and swaps the library/function
                    // pair and the thread count. The WIDE steel kernel is next
                    // (pre-NAX hd512). Falls back to the simdgroup
                    // `attention_steel_paged` symbol otherwise.
                    let (library, function, threads) = match nax_kernel.filter(|_| use_nax) {
                        Some(nax) => (
                            "attention_steel_nax_paged",
                            nax.symbol(steel_dtype_tag),
                            nax.threads(),
                        ),
                        None => match steel_wide_kernel.filter(|_| use_steel_wide) {
                            Some(wide) => (
                                "attention_steel_wide_paged",
                                crate::steel_paged::SteelWideTile::symbol(steel_dtype_tag),
                                wide.threads(),
                            ),
                            None => (
                                "attention_steel_paged",
                                steel_symbol.expect("steel_symbol is Some when use_steel is true"),
                                128,
                            ),
                        },
                    };
                    // The NAX or wide kernel's tile reaches it as constants (slots 30..=33).
                    let tile = match nax_kernel.filter(|_| use_nax) {
                        Some(nax) => Some(nax.constants()),
                        None => steel_wide_kernel
                            .filter(|_| use_steel_wide)
                            .map(|wide| wide.constants()),
                    };
                    let with_tile = |c: super::kernel_constants::AttentionPrefillPagedConstants| {
                        let c: Vec<ConstantValue> = c.into();
                        baked(c.into_iter().chain(tile.into_iter().flatten()).collect())
                    };
                    let attn_cmd = LoweredCommand {
                        kernel: KernelId::AttentionPrefillSdpaPaged,
                        library,
                        function,
                        constants: with_tile(constants),
                        dispatch: steel_paged_dispatch(q_heads, bucket_m, bq_steel, threads),
                        bindings: bindings.into_baked(),
                    };
                    if roped_k_scratch {
                        // Three commands: (1) RopeOnce{Nax,Steel} ropes the cache's K
                        // into the shared scratch (sized per-layer below); (2) the
                        // steel/NAX attention reads pre-roped K from the scratch;
                        // (3) its sdpa-paged twin for steps with several sequences.
                        // Pick the rope-once kernel matching the selected attention
                        // kernel: NAX → `rope_once_nax`; the wide steel kernel (hd
                        // 512, 32-token pages) → its bs32 `rope_once_steel` twin
                        // (the classic library's is bs16 — the page sizes must
                        // match, the scratch layout is [pages, heads, PAGE, bd]);
                        // classic simdgroup steel (hd 64/96/128/256, incl. SmolLM
                        // hd64) → `rope_once_steel`.
                        let (rope_kernel, rope_library, rope_sym) = if use_nax {
                            (
                                KernelId::RopeOnceNax,
                                "attention_steel_nax_paged",
                                crate::steel_paged::NaxTile::rope_once_symbol(steel_dtype_tag),
                            )
                        } else if use_steel_wide {
                            (
                                KernelId::RopeOnceSteel,
                                "attention_steel_wide_paged",
                                crate::steel_paged::SteelWideTile::rope_once_symbol(
                                    steel_dtype_tag,
                                ),
                            )
                        } else {
                            (
                                KernelId::RopeOnceSteel,
                                "attention_steel_paged",
                                crate::steel_paged::rope_once_steel_symbol(
                                    steel_dtype_tag,
                                    head_dim,
                                )
                                .expect(
                                    "rope_once_steel_symbol is Some when use_steel is true \
                                 (steel head_dim instantiated)",
                                ),
                            )
                        };
                        let elem_bytes = match p.act_dtype() {
                            crate::tape::lowered::MetalDtype::Bf16 => 2u32,
                            crate::tape::lowered::MetalDtype::F16 => 2u32,
                        };
                        // Size the rope-once scratch to the PER-SEQUENCE block capacity
                        // (the rung's cap), not one prefill bucket: a chunked-prefill
                        // continuation attends the whole sequence, so the scratch must
                        // hold every logical block the attention reads. The grid's y is
                        // the step's block-table width, which the worker sets per step.
                        let bucket_pages = bucket_m.div_ceil(block_size);
                        let num_pages = block_cap.max(bucket_pages);
                        let scratch_bytes = roped_k_bytes(
                            [num_pages, num_kv_heads, block_size, head_dim, elem_bytes],
                            block_cap,
                        )?;
                        scratch.roped_k = (scratch.roped_k).max(scratch_bytes);
                        // Grid: x = num_kv_heads * BLOCK_SIZE * (rot_dim/2),
                        // y = one logical block per row (the bucket's, until the worker sets the step's).
                        let rot_half = ror_rd.map(|r| r.get() / 2).unwrap_or(0).max(1);
                        let rope_threads = num_kv_heads * block_size * rot_half;
                        let rope_cmd = LoweredCommand {
                            kernel: rope_kernel,
                            library: rope_library,
                            function: rope_sym,
                            constants: constants.into_baked(),
                            dispatch: DispatchShape {
                                threadgroups: (rope_threads.div_ceil(64), bucket_pages, 1),
                                threads_per_threadgroup: (64, 1, 1),
                                // The worker sets y to the step's block-table width.
                                m_scaling: None,
                            },
                            bindings: super::kernel_bindings::RopeOnceNaxBindingSet {
                                kv_layer: super::ids::LayerId::new(*layer + layer_offset),
                                table: w.table(!sliding)?,
                            }
                            .into_baked(),
                        };
                        let plain = LoweredCommand {
                            constants: with_tile(plain_constants),
                            bindings: bindings_for(false, false).into_baked(),
                            ..attn_cmd
                        };
                        let reroping = sdpa_paged(reroping_constants, bindings_for(false, true));
                        // A verify step's lanes take the packed split attention in the plain twin's
                        // place (`route_by_sequence_count` gates the two).
                        let lanes = (nax_kernel.filter(|_| use_nax && !sliding && sinks.is_none()))
                            .and_then(|tile| {
                                verify_lane_attention(
                                    p,
                                    VerifyLaneShape {
                                        dtype_tag: steel_dtype_tag,
                                        tile,
                                        class,
                                        bucket_m,
                                    },
                                    &plain,
                                    &mut scratch.moe,
                                )
                            });
                        let mut cmds = vec![rope_cmd, attn_cmd, plain];
                        cmds.extend(lanes.into_iter().flatten());
                        cmds.push(reroping);
                        return dispatched(cmds);
                    }
                    attn_cmd
                } else if use_gqa_shared {
                    let gqa_shared = |constants: super::kernel_constants::AttentionPrefillPagedConstants,
                                  bindings: super::kernel_bindings::AttentionPrefillPagedBindingSet| {
                    LoweredCommand {
                        kernel: KernelId::AttentionPrefillSdpaPaged,
                        library: "attention",
                        function: pick_specialized_symbol(
                            "attention_prefill_sdpa_gqa_shared_f16_specialized",
                            "attention_prefill_sdpa_gqa_shared_bf16_specialized",
                            p.act_dtype(),
                        ),
                        constants: constants.into_baked(),
                        dispatch: DispatchShape {
                            // One TG per (kv_head, query); `32 × gqa`
                            // threads = one simdgroup per q-head (gqa <=
                            // 32 keeps this within the 1024-thread cap).
                            threadgroups: (num_kv_heads, bucket_m, 1),
                            threads_per_threadgroup: (32 * gqa, 1, 1),
                            m_scaling: Some(crate::tape::lowered::MScaling {
                                set_axis: None,
                                axis: crate::tape::lowered::MScaleAxis::Y,
                                bucket_m: super::ids::BucketM::new(bucket_m),
                            }),
                        },
                        bindings: bindings.into_baked(),
                    }
                };
                    let attn_cmd = gqa_shared(constants, bindings);
                    if gqa_shared_spans {
                        // Three commands: (1) RopeOnceGqaShared ropes the cache's K
                        // into the shared scratch (dense, logical-block indexed);
                        // (2) the gqa_shared attention reads pre-roped K from the
                        // scratch (slot 7, ATTN_K_SCRATCH set) with no per-tile smem
                        // rotation; (3) its twin without the scratch, re-roping K
                        // in smem, for steps with several sequences. head_dim 512
                        // (gemma4 global) has no steel/NAX instantiation, so this is
                        // the path launch-claude takes.
                        let rope_sym =
                            crate::steel_paged::rope_once_gqa_shared_symbol(steel_dtype_tag)
                                .expect("rope_once_gqa_shared_symbol is Some for f16/bf16");
                        // f16 and bf16 are both 2 B/elem.
                        let elem_bytes = 2u32;
                        // Size the rope-once scratch to the PER-SEQUENCE block capacity
                        // (the rung's cap), not one prefill bucket: a chunked-prefill
                        // continuation attends the whole sequence, so the scratch must
                        // hold every logical block the attention reads. The grid's y is
                        // the step's block-table width, which the worker sets per step.
                        let bucket_pages = bucket_m.div_ceil(block_size);
                        let num_pages = block_cap.max(bucket_pages);
                        let scratch_bytes = roped_k_bytes(
                            [num_pages, num_kv_heads, block_size, head_dim, elem_bytes],
                            block_cap,
                        )?;
                        scratch.roped_k = (scratch.roped_k).max(scratch_bytes);
                        // Grid: x = num_kv_heads * BLOCK_SIZE * (rot_dim/2),
                        // y = one logical block per row (the bucket's, until the worker sets the step's).
                        // Same decode as the rope_once_gqa_shared kernel's gid.x.
                        let rot_half = ror_rd.map(|r| r.get() / 2).unwrap_or(0).max(1);
                        let rope_threads = num_kv_heads * block_size * rot_half;
                        let rope_cmd = LoweredCommand {
                            kernel: KernelId::RopeOnceGqaShared,
                            library: "attention",
                            function: rope_sym,
                            constants: constants.into_baked(),
                            dispatch: DispatchShape {
                                threadgroups: (rope_threads.div_ceil(64), bucket_pages, 1),
                                threads_per_threadgroup: (64, 1, 1),
                                // The worker sets y to the step's block-table width.
                                m_scaling: None,
                            },
                            // Same 5 bindings as RopeOnceNax (scratch out, block
                            // table, k_cache, seq_used_k, class-resolved cos_sin).
                            bindings: super::kernel_bindings::RopeOnceNaxBindingSet {
                                kv_layer: super::ids::LayerId::new(*layer + layer_offset),
                                table: w.table(!sliding)?,
                            }
                            .into_baked(),
                        };
                        let plain = gqa_shared(plain_constants, bindings_for(false, false));
                        let reroping = gqa_shared(reroping_constants, bindings_for(false, true));
                        return dispatched(vec![rope_cmd, attn_cmd, plain, reroping]);
                    }
                    attn_cmd
                } else {
                    sdpa_paged(constants, bindings)
                }
            }
        }

        // ── Plain residual add ─────────────────────────────────────
        I::Add(delta_slot, residual_slot, width) => {
            let (delta_slot, residual_slot) = (&delta_slot.get(), &residual_slot.get());
            LoweredCommand {
                kernel: KernelId::Add,
                library: "elementwise",
                function: pick_specialized_symbol(
                    "residual_add_f16_specialized",
                    "residual_add_bf16_specialized",
                    p.act_dtype(),
                ),
                // Token-parallel kernel reads element count from dispatch
                // shape; no function constants.
                constants: &[],
                // Token-parallel; reduction is per-element so the dispatch
                // covers `M * width` elements, `width` the step's own (the
                // residual stream's). `eff_m` is bucket_m for these
                // block-residual adds (they precede the merger reshape).
                dispatch: {
                    let mut d = DispatchShape::dispatch_1d(eff_m * width.get(), THREADS_PER_GROUP);
                    d.m_scaling = Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    });
                    d
                },
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *residual_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *delta_slot,
                        binding_index: 1,
                    },
                ]),
            }
        }

        // ── Scalar-multiply broadcast ──────────────────────────────
        I::ScalarMul(in_slot, out_slot, scale, width) => {
            let (in_slot, out_slot, scale) = (&in_slot.get(), &out_slot.get(), &scale.get());
            LoweredCommand {
                kernel: KernelId::ScalarMul,
                library: "elementwise",
                function: pick_specialized_symbol(
                    "scalar_mul_f16_specialized",
                    "scalar_mul_bf16_specialized",
                    p.act_dtype(),
                ),
                constants: super::kernel_constants::ScalarMulConstants {
                    scale: *scale,
                    elements: super::ids::ElementCount::new(eff_m * width.get()),
                }
                .into_baked(),
                // A scalar-multiply must cover the FULL activation row.
                // `width` is the step's own: vocab for granite's
                // `logits * 1/logits_scaling`; HIDDEN on the residual-stream
                // `embed * embedding_multiplier` and `branch *
                // residual_multiplier` muls.
                //
                // The previous `bucket_m * query width` scaled only the first
                // `Q_SIZE` columns of each row. For granite that is 4096 of
                // vocab=49159 — ~89% of every logits row kept its raw
                // `logits_scaling`× magnitude, so argmax was dominated by the
                // unscaled tail: degenerate repetition on short prompts, and
                // on longer prompts argmax→token 0 (the shared bos=eos=pad id)
                // → an immediate EOS stop → empty output. A PARTIAL scalar-
                // multiply is NOT argmax-invariant. `activation_broadcast`
                // takes a typed `ActivationWidth`, so passing the query width here
                // is now a COMPILE error — the bug is unrepresentable, not
                // guarded at runtime.
                dispatch: DispatchShape::activation_broadcast(
                    eff_m,
                    *width,
                    super::ids::BucketM::new(bucket_m),
                ),
                bindings: baked(vec![
                    Binding::ArenaSlot {
                        slot: *out_slot,
                        binding_index: 0,
                    },
                    Binding::ArenaSlot {
                        slot: *in_slot,
                        binding_index: 1,
                    },
                    // The scalar `scale` is baked into a function
                    // constant on the specialized pipeline (Phase 5.B);
                    // no runtime binding needed.
                ]),
            }
        }

        // ── The logit tail over the sampled rows (Gemma's soft cap, Granite's scale) ──
        //
        // The sampled rows' logits sit at the buffer's front: one row of the
        // grid a row, Y SET to the live sampled rows, so the tail writes them
        // alone — the rows the logits buffer holds.
        I::SampledLogits(in_slot, out_slot, op, width) => {
            let (in_slot, out_slot) = (&in_slot.get(), &out_slot.get());
            {
                let width = width.get();
                let (kernel, symbols, constants, [input, output]) = match op {
                    LogitOp::SoftCap => (
                        KernelId::TanhSoftCap,
                        ["tanh_soft_cap_sampled_f16", "tanh_soft_cap_sampled_bf16"],
                        ConstantValue::float(1, final_softcap(p)?.get()),
                        [0, 1],
                    ),
                    LogitOp::Scale(scale) => (
                        KernelId::ScalarMul,
                        ["scalar_mul_sampled_f16", "scalar_mul_sampled_bf16"],
                        ConstantValue::float(2, scale.get()),
                        [1, 0],
                    ),
                };
                let [f16, bf16] = symbols;
                LoweredCommand {
                    kernel,
                    library: "elementwise",
                    function: pick_specialized_symbol(f16, bf16, p.act_dtype()),
                    constants: baked(vec![constants, ConstantValue::uint(6, width)]),
                    dispatch: DispatchShape {
                        threadgroups: (width.div_ceil(THREADS_PER_GROUP), bucket_m, 1),
                        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
                        m_scaling: Some(MScaling {
                            axis: MScaleAxis::Y,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                            set_axis: Some(SetAxis::SampledRows(MScaleAxis::Y)),
                        }),
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: input,
                        },
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: output,
                        },
                    ]),
                }
            }
        }

        // ── Final logit softcapping (Gemma2/Gemma4) ────────────────
        //
        // `out = cap * tanh(x / cap)` with cap =
        // `p.final_logit_softcapping` baked as constant 1.
        // Runs on the logits (`width` = vocab); token-parallel
        // exact-thread dispatch like `Add` — a one-row bucket's, whose
        // row is the one it samples.
        I::TanhSoftCap(in_slot, out_slot, width) => {
            let (in_slot, out_slot) = (&in_slot.get(), &out_slot.get());
            {
                LoweredCommand {
                    kernel: KernelId::TanhSoftCap,
                    library: "elementwise",
                    function: pick_specialized_symbol(
                        "tanh_soft_cap_f16_specialized",
                        "tanh_soft_cap_bf16_specialized",
                        p.act_dtype(),
                    ),
                    // Slot 1: elementwise.metal's fn-const indices are
                    // file-scoped (slot 0 = BIAS_ADD_NUM_COLS).
                    constants: baked(vec![ConstantValue::float(1, final_softcap(p)?.get())]),
                    // Final logit softcap runs over the logits row (`width` =
                    // vocab). Same typed broadcast as the granite ScalarMul:
                    // passing head geometry is a compile error.
                    dispatch: DispatchShape::activation_broadcast(
                        eff_m,
                        *width,
                        super::ids::BucketM::new(bucket_m),
                    ),
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 1,
                        },
                    ]),
                }
            }
        }

        // ── Per-row bias broadcast (singleton, non-synth path) ────
        //
        // Emitted by `MetalBiasAddImpl` for Qwen2-style QKV biases
        // when the synth pre-attn megakernel doesn't claim the chain
        // (today: M ≥ 2 prefill). One bias-add dispatch per BiasAdd
        // tile; the synth path will subsume these at M=1 once the
        // matcher absorbs biases (P2).
        //
        // Binding contract (matches `bias_add_<dtype>_specialized` in
        // `elementwise.metal`):
        //   buffer(0) = input  [M, N]            T_act r
        //   buffer(1) = bias   [N]               T_act r
        //   buffer(2) = output [M, N]            T_act w
        //
        // `WeightTensor::Bias` resolves dense `<prefix>.bias`;
        // `WeightTensor::AffineLinearBias` resolves MLX-affine's
        // `linear_bias` (Qwen2 4bit ships this). The `BiasStorage` on
        // the step picks which arm — the macro knows the
        // weight's StorageFormat at FUF construction time.
        I::MetalBiasAdd(in_slot, out_slot, layer, n, storage) => {
            let (in_slot, out_slot, layer, n) =
                (&in_slot.get(), &out_slot.get(), &layer.get(), &n.get());
            {
                LoweredCommand {
                    kernel: KernelId::BiasAdd,
                    library: "elementwise",
                    function: pick_specialized_symbol(
                        "bias_add_f16_specialized",
                        "bias_add_bf16_specialized",
                        p.act_dtype(),
                    ),
                    constants: baked(vec![ConstantValue::uint(0, *n)]),
                    dispatch: {
                        // `eff_m * n` baseline (eff_m shrinks by the merge factor
                        // for the merger's post-reshape bias_adds); m_scaling
                        // keeps the FULL bucket_m so the runtime num_tokens
                        // rescale stays relative to the whole bucket.
                        let mut d = DispatchShape::dispatch_1d(eff_m * *n, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: 0,
                        },
                        source(
                            w.of(WeightKind::Linear, 0)?,
                            match storage {
                                BiasStorage::Affine => WeightTensor::AffineLinearBias,
                                BiasStorage::Dense => WeightTensor::Bias,
                            },
                            super::ids::LayerId::new(*layer + layer_offset),
                            1,
                        ),
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── The KV codec (int8): its row's guard gates every command ──
        I::KvStage(operand, layer, mask) => {
            return dispatched([kv_stage_command(
                p,
                layer.get() + layer_offset,
                *operand,
                *mask,
                bucket_m,
            )?]);
        }
        // The decode attention of its class, reading the int8 store, and the combine of its
        // splits' partials.
        I::AttnPackedKv(q, out, layer, _pairing, mask) => {
            let (q, out) = (&q.get(), &out.get());
            {
                let layer = layer.get() + layer_offset;
                return dispatched(int8_decode_commands(
                    p,
                    chunked,
                    w,
                    bucket_m,
                    block_cap,
                    (*q, *out, layer),
                    *mask,
                )?);
            }
        }
        I::Moe(block, step) => {
            let is_nax =
                profile.is_some_and(|p| crate::tape::targets::is_nax_capable(p.generation));
            let at = MoeBake {
                bucket_m,
                fewest_rows,
                layer_offset,
                is_nax,
                f16_compute: profile.is_some_and(|p| {
                    crate::tape::targets::bf16_simdgroup_is_slow_path(p.generation)
                }),
                codes: super::kernel_constants::AffineCodesTarget::of(profile),
            };
            return lower_moe_step(p, block, *step, w, at, &mut scratch.moe);
        }

        // ── Multi-head latent attention, its column window and its per-head matmul ──
        I::SliceCols(input, out, offset, in_width, width) => slice_cols_command(
            p,
            *input,
            *out,
            ColWindow {
                offset: *offset,
                in_width: *in_width,
                width: *width,
            },
            eff_m,
            bucket_m,
        ),
        I::HeadMatmul(hm) => lower_head_matmul(
            p,
            profile,
            hm,
            w,
            eff_m,
            (bucket_m, fewest_rows),
            layer_offset,
        )?,
        I::MlaRopeQ(q, out, mla) => {
            let (q, out) = (&q.get(), &out.get());
            {
                let threads = mla_row_threads(mla.q_head());
                LoweredCommand {
                    kernel: KernelId::MlaRopeQ,
                    library: "mla",
                    function: pick_specialized_symbol(
                        "mla_rope_q_f16",
                        "mla_rope_q_bf16",
                        p.act_dtype(),
                    ),
                    constants: super::kernel_constants::MlaConstants {
                        mla: *mla,
                        cache: None,
                        attend: None,
                        row: Some(mla_row(p, threads)?),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (eff_m, mla.heads().get(), 1),
                        threads_per_threadgroup: (threads.get(), 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *q,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *out,
                            binding_index: 1,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::Positions,
                            binding_index: 2,
                        },
                        mla_cos_sin(w, 3)?,
                    ]),
                }
            }
        }
        I::MlaAppend(latent, k_pe, out, layer, mla) => {
            let (latent, k_pe, out, layer) = (&latent.get(), &k_pe.get(), &out.get(), &layer.get());
            {
                let kv_layer = super::ids::LayerId::new(*layer + layer_offset);
                let runtime = |kind, binding_index| Binding::Runtime {
                    kind,
                    binding_index,
                };
                let threads = mla_row_threads(mla.row());
                LoweredCommand {
                    kernel: KernelId::MlaAppend,
                    library: "mla",
                    function: pick_specialized_symbol(
                        "mla_append_f16",
                        "mla_append_bf16",
                        p.act_dtype(),
                    ),
                    constants: super::kernel_constants::MlaConstants {
                        mla: *mla,
                        cache: Some(mla_cache(p, crate::BLOCKS_PER_CHUNK)?),
                        attend: None,
                        row: Some(mla_row(p, threads)?),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (eff_m, 1, 1),
                        threads_per_threadgroup: (threads.get(), 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *latent,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *k_pe,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *out,
                            binding_index: 2,
                        },
                        runtime(RuntimeBindingKind::Positions, 3),
                        mla_cos_sin(w, 4)?,
                        runtime(RuntimeBindingKind::SlotMapping { layer: kv_layer }, 5),
                        runtime(RuntimeBindingKind::KvCacheK { layer: kv_layer }, 6),
                        runtime(RuntimeBindingKind::KvCacheV { layer: kv_layer }, 7),
                    ]),
                }
            }
        }
        I::MlaAttend(q_latent, q, out, layer, mla) => {
            let (q_latent, q, out, layer) = (&q_latent.get(), &q.get(), &out.get(), &layer.get());
            {
                let kv_layer = super::ids::LayerId::new(*layer + layer_offset);
                return dispatched(mla_attend(
                    p,
                    profile,
                    (*q_latent, *q, *out),
                    (mla, kv_layer),
                    MlaRows {
                        chunked,
                        bucket_m,
                        eff_m,
                    },
                    None,
                    &mut scratch.splitk,
                )?);
            }
        }
        // ── MLA's un-absorbed form: the prefix's absorbed attention and its unembedding, then
        // the step's own rows' keys, values and dense attention ──
        I::MlaUnabsorbed(f) => {
            let (q_latent, q, attended) = (f.q_latent.get(), f.q.get(), f.attended.get());
            let mla = &f.mla;
            let (values, keys) = (w.of(WeightKind::Linear, 0)?, w.of(WeightKind::Linear, 1)?);
            let kv_layer = super::ids::LayerId::new(f.layer.get() + layer_offset);
            // The prefix's log-sum-exps lead the op scratch.
            let lse_at = 0;
            let prefix = mla_attend(
                p,
                profile,
                (q_latent, q, attended),
                (mla, kv_layer),
                MlaRows {
                    chunked,
                    bucket_m,
                    eff_m,
                },
                Some(lse_at),
                &mut scratch.splitk,
            )?;
            let unembedding = f.unembedding();
            let unembed = lower_head_matmul(
                p,
                profile,
                &unembedding,
                w,
                eff_m,
                (bucket_m, fewest_rows),
                layer_offset,
            )?;
            let cache = mla_cache(p, attention_blocks_per_chunk(chunked))?;
            let own = mla_own_rows(
                p,
                profile,
                MlaOwnRows {
                    f,
                    cache,
                    values,
                    keys,
                    lse_at,
                },
                (bucket_m, fewest_rows),
                layer_offset,
                &mut scratch.moe,
            )?;
            return dispatched(
                prefix
                    .into_iter()
                    .chain(std::iter::once(unembed))
                    .chain(own),
            );
        }
        // ── Qwen3.5 Gated-DeltaNet: conv1d → gating → scan → gated-RMSNorm ──
        //
        // One coarse op lowers to FOUR compute commands that pass f32
        // intermediates through the bucket's `moe_scratch` (reused as
        // generic op-scratch). The final `core` lands in the model-dtype
        // arena `out_slot` (read by the out_proj gemm). Persistent
        // conv/ssm state binds from `GdnStatePool` via Runtime bindings
        // (the KV-cache pattern); per-forward slot indices + is_fresh
        // come from the worker. `lower` supplies barrier_before=true for
        // commands 1.. (intra-instruction RAW on conv_out/g/beta/o +
        // the in-place state rings), so each stage sees the prior one's
        // writes. Math is the golden-tested cpu_golden recurrence.
        I::GatedDeltaNet(qkv_slot, z_slot, a_slot, b_slot, out_slot, layer) => {
            let (qkv_slot, z_slot, a_slot, b_slot, out_slot, layer) = (
                &qkv_slot.get(),
                &z_slot.get(),
                &a_slot.get(),
                &b_slot.get(),
                &out_slot.get(),
                &layer.get(),
            );
            {
                use crate::tape::ids::{BucketM, LayerId};
                use crate::tape::lowered::{MScaleAxis, MScaling};
                let global_layer = *layer + layer_offset;
                let layer_id = LayerId::new(global_layer);
                let dtype = dequant_dtype_for(p);
                let g = gdn(p)?;
                let (nk, nv) = (g.k_heads().get(), g.v_heads().get());
                let (hk, hv) = (g.k_dim().get(), g.v_dim().get());
                let kernel = g.conv_kernel().get();
                let conv_dim = g.conv_dim().get() as u32;
                let value_dim = nv * hv;
                let scale = (hk as f32).powf(-0.5);

                // One source for the whole bundle; `which` picks the sub-tensor.
                let ix = w.of(WeightKind::GatedDeltaNet, 0)?;
                let weight = |which, binding_index| source(ix, which, layer_id, binding_index);
                let runtime = |kind: RuntimeBindingKind, binding_index: u8| Binding::Runtime {
                    kind,
                    binding_index,
                };
                let arena = |slot: &u32, binding_index| Binding::ArenaSlot {
                    slot: *slot,
                    binding_index,
                };
                // A plain step's: the one-command decode keeps no draft state.
                let scan_constants = || {
                    vec![
                        ConstantValue::uint(0, nk),
                        ConstantValue::uint(1, nv),
                        ConstantValue::uint(2, hk),
                        ConstantValue::uint(3, hv),
                        ConstantValue::float(4, scale),
                    ]
                };
                // head_k a multiple of 32: lanes split it (`gdn_scan_simd`, `gdn_decode`).
                let simd_scan = hk.is_multiple_of(32) && hv.is_multiple_of(4);

                // A layer's step in one command, a threadgroup of 1024 per (sequence, key head): its
                // conv channels, its value heads' scan and their norm (`gdn_decode`, `gdn_verify`).
                // The scan's constants (0-4), the conv width (5), the norm's eps (6), then `extra`;
                // `gdn_decode`'s bindings (0-13), then — a model that drafts, at `gdn_verify` — its
                // draft lanes (14, 15).
                let fused =
                    |library, function, extra: &[ConstantValue], lanes: bool, tgs_y: u32| {
                        let mut constants = scan_constants();
                        constants.extend([
                            ConstantValue::uint(5, kernel),
                            ConstantValue::float(6, p.eps().get()),
                        ]);
                        constants.extend_from_slice(extra);
                        let mut bindings = vec![
                            arena(out_slot, 0),
                            arena(qkv_slot, 1),
                            arena(z_slot, 2),
                            arena(a_slot, 3),
                            arena(b_slot, 4),
                            weight(WeightTensor::GdnConv1d, 5),
                            runtime(RuntimeBindingKind::GdnConvState { layer: layer_id }, 6),
                            runtime(RuntimeBindingKind::GdnSsmState { layer: layer_id }, 7),
                            runtime(RuntimeBindingKind::CuSeqlensQ, 8),
                            runtime(RuntimeBindingKind::GdnStateIndices, 9),
                            runtime(RuntimeBindingKind::GdnIsFresh, 10),
                            weight(WeightTensor::GdnALog, 11),
                            weight(WeightTensor::GdnDtBias, 12),
                            weight(WeightTensor::GdnNorm, 13),
                        ];
                        if lanes {
                            bindings.extend([
                                runtime(RuntimeBindingKind::GdnConvLanes { layer: layer_id }, 14),
                                runtime(RuntimeBindingKind::GdnSsmLanes { layer: layer_id }, 15),
                            ]);
                        }
                        LoweredCommand {
                            kernel: KernelId::GatedDeltaNet,
                            library,
                            function,
                            constants: baked(constants),
                            dispatch: DispatchShape {
                                threadgroups: (1, tgs_y, 1),
                                threads_per_threadgroup: (1024, 1, 1),
                                m_scaling: Some(MScaling {
                                    axis: MScaleAxis::Z,
                                    bucket_m: BucketM::new(1),
                                    set_axis: Some(crate::tape::lowered::SetAxis::Seqs(
                                        MScaleAxis::Z,
                                    )),
                                }),
                            },
                            bindings: baked(bindings),
                        }
                    };

                // A decode step's token — every sequence's one — is one command, not three a
                // barrier apart (`gdn_decode`). Its shader's static asserts are these bounds.
                // `route_gdn` runs it on plain decode steps and the commands below on the rest; where
                // it runs every step — a one-row bucket of a model without drafts — it runs alone.
                let per_key = nv / nk.max(1);
                let decode = (simd_scan
                    && nv.is_multiple_of(nk)
                    && 2 * hk + per_key * hv <= 1024
                    && (per_key * hv).is_multiple_of(32)
                    && hv.is_multiple_of(32)
                    && hv <= 256
                    && kernel <= 8)
                    .then(|| fused("gdn_decode", gdn_decode_static_name(dtype), &[], false, nk));
                if let Some(decode) = decode
                    && GdnStepsKnown::at(p, bucket_m).run(|d, q| d && q) == GuardRun::Gated(None)
                {
                    return dispatched(vec![decode]);
                }

                // A bucket of at most GDN_VERIFY_ROWS rows holds no sequence of more: every step it
                // runs — a verify step's token and drafts, a few sequences' decode tokens, a short
                // plain chunk — is one command (`gdn_verify`), each row's conv, norms and gates
                // computed once for its threadgroup and handed to the scan and the norm in
                // threadgroup memory, where the three commands below pass them through device
                // scratch a barrier apart. Its shader's static asserts are these bounds. A
                // threadgroup a (sequence, key head, VALUE head) — `tgid.y` over `nv`, 2× the key
                // heads' fill on a model whose value heads outnumber them.
                // Its rows are a SEQUENCE's (`cu_seqlens`, a threadgroup a sequence): at most a verify
                // lane's (GDN_VERIFY_ROWS) at every verify-sized bucket, which holds up to
                // `DFLASH2_BLOCK_LANES` such lanes; a bucket of fewer rows bounds them tighter.
                let seq_rows = bucket_m.min(GDN_VERIFY_ROWS);
                let verify = (simd_scan
                    && nv.is_multiple_of(nk)
                    && 2 * hk + hv <= 1024
                    && hv == 128
                    && kernel <= 8
                    && (2..=crate::op_abi::METAL_VERIFY_ROWS).contains(&bucket_m)
                    && kernel_drafts(p) < GDN_VERIFY_ROWS
                    && seq_rows + kernel_drafts(p) < 32
                    && seq_rows * (2 * hk + 2 * hv) * 4
                        + (2 * seq_rows + kernel_drafts(p) + 1 + 3 * seq_rows) * 4
                        <= crate::tape::targets::THREADGROUP_MEMORY_BYTES)
                    .then(|| {
                        let rows = [
                            ConstantValue::uint(7, seq_rows),
                            ConstantValue::uint(8, kernel_drafts(p)),
                        ];
                        let lanes = p.spec_drafts().is_some();
                        // The q and k channels' conv state, written once every value head's
                        // threadgroup has read their seed: the command after, a barrier apart, a
                        // threadgroup a (sequence, key head).
                        let qk_state = fused(
                            "gdn_verify",
                            gdn_verify_qk_state_static_name(dtype),
                            &rows,
                            lanes,
                            nk,
                        );
                        let verify = fused(
                            "gdn_verify",
                            gdn_verify_static_name(dtype),
                            &rows,
                            lanes,
                            nv,
                        );
                        vec![verify, qk_state]
                    });
                // At most a lane's rows a bucket: every sequence is within the verify command's. A
                // wider bucket (a 2-4-lane verify's) may also carry a sequence of more rows, a short
                // prompt's one chunk: the verify command runs a step whose sequences hold a lane's rows
                // at most, and the commands below every other (`route_gdn`, the lane-rows gates).
                let verify = match verify {
                    Some(v) if bucket_m <= GDN_VERIFY_ROWS => return dispatched(v),
                    v => v,
                };

                let layout = GdnScratchLayout::compute(bucket_m, conv_dim, nv, value_dim);
                scratch.moe = (scratch.moe).max(layout.total);

                let mut cmds = Vec::with_capacity(5);
                cmds.extend(decode);

                // 1. Causal depthwise conv1d (+SiLU), varlen + stateful.
                cmds.push(recurrent_conv(
                    p,
                    g,
                    ConvReads {
                        input: arena(qkv_slot, 1),
                        conv_w: weight(WeightTensor::GdnConv1d, 2),
                        sliced: None,
                    },
                    layer_id,
                    layout.conv_out,
                    bucket_m,
                )?);

                // 2. The gating and the delta-rule scan → o (f32 scratch).
                cmds.extend(recurrent_scan(
                    p,
                    g,
                    ScanForm::DeltaRule {
                        a: *a_slot,
                        b: *b_slot,
                    },
                    bucket_m,
                    (ix, layer_id),
                    layout,
                ));

                // 3. Gated RMSNorm → core (model-dtype arena out_slot), per value head.
                cmds.push(recurrent_norm(
                    p,
                    (hv, nv),
                    bucket_m,
                    [
                        arena(out_slot, 0),
                        arena(z_slot, 2),
                        weight(WeightTensor::GdnNorm, 3),
                    ],
                    layout.o,
                    None,
                ));

                // The verify pair first: `route_gdn` gates it on the lane rows, the rest off them.
                if let Some(verify) = verify {
                    return dispatched(verify.into_iter().chain(cmds));
                }
                return dispatched(cmds);
            }
        }

        // ── Nemotron-H Mamba-2: conv1d → selective scan → gate-before-norm ──
        //
        // The GDN commands in their Mamba-2 forms (`gdn_*.metal`), over the same op scratch and
        // the same one-slot-per-sequence conv/ssm state (`W::GDN_*` carry the Mamba-2 geometry:
        // groups as key heads, heads as value heads, `[head_dim, state]` per head). `zxbcdt` is
        // the whole in-projection row `z | xBC | dt`: the conv reads its `xBC` columns, the
        // scan (or the gating ahead of the per-thread scan) its `dt` columns, the norm its `z`
        // columns. A decode step is the same commands over one row a sequence.
        I::Mamba2(zx_slot, out_slot, layer) => {
            let (zx_slot, out_slot, layer) = (&zx_slot.get(), &out_slot.get(), &layer.get());
            {
                let layer_id = super::ids::LayerId::new(*layer + layer_offset);
                let g = gdn(p)?;
                let (groups, heads) = (g.k_heads().get(), g.v_heads().get());
                let conv_dim = g.conv_dim().get() as u32;
                let d_inner = heads * g.v_dim().get();
                // The in-projection row: z [d_inner] | xBC [conv_dim] | dt [heads].
                let row = d_inner + conv_dim + heads;
                let ix = w.of(WeightKind::GatedDeltaNet, 0)?;
                let weight = |which, binding_index| source(ix, which, layer_id, binding_index);
                let zx = |binding_index| Binding::ArenaSlot {
                    slot: *zx_slot,
                    binding_index,
                };
                let layout = GdnScratchLayout::compute(bucket_m, conv_dim, heads, d_inner);
                scratch.moe = (scratch.moe).max(layout.total);
                let mut cmds = vec![recurrent_conv(
                    p,
                    g,
                    ConvReads {
                        input: zx(1),
                        conv_w: weight(WeightTensor::GdnConv1d, 2),
                        sliced: Some((
                            ColumnSlice {
                                stride: row,
                                offset: d_inner,
                            },
                            weight(WeightTensor::GdnConvBias, 7),
                        )),
                    },
                    layer_id,
                    layout.conv_out,
                    bucket_m,
                )?];
                cmds.extend(recurrent_scan(
                    p,
                    g,
                    ScanForm::Selective {
                        zx: *zx_slot,
                        dt: ColumnSlice {
                            stride: row,
                            offset: d_inner + conv_dim,
                        },
                    },
                    bucket_m,
                    (ix, layer_id),
                    layout,
                ));
                // The norm per group of d_inner / n_groups, z the row's leading columns.
                let out = Binding::ArenaSlot {
                    slot: *out_slot,
                    binding_index: 0,
                };
                cmds.push(recurrent_norm(
                    p,
                    (d_inner / groups, groups),
                    bucket_m,
                    [out, zx(2), weight(WeightTensor::GdnNorm, 3)],
                    layout.o,
                    Some(row),
                ));
                return dispatched(cmds);
            }
        }

        // ── Vision LayerNorm-with-bias (Qwen3.5-VL ViT norm1/norm2/
        //    merger.norm) ────────────────────────────────────────────
        //
        // ── Weight-only LayerNorm (ModernBERT `norm_bias=False`) ─────
        //
        // Faithful to the cuda `Instruction::MeanSubRmsNorm` eval
        // (`kernels::cohere_layer_norm`): `(x-mean)*rsqrt(var+eps)*weight`
        // with NO bias term. Shares the `vision_layernorm` kernel; the
        // `LN_HAS_BIAS=0` function constant suppresses the bias read,
        // and binding index 3 points at the WEIGHT buffer so the
        // argument is a valid allocation the kernel never dereferences
        // (Metal requires the binding to exist even when unread).
        //
        // Faithful to the cuda `Instruction::MeanSubRmsNormBiasAdd` eval
        // (`instr.rs`): one fused `(x-mean)*rsqrt(var+eps)*weight + bias`
        // pass over the row-width. The `vision_layernorm` kernel does one
        // threadgroup per row; `LN_HIDDEN` is the step's own residual
        // width (= vision_embed_dim at every norm site) and
        // `LN_M` / the grid are `eff_m` (= bucket_m here — all three
        // norms precede the merger reshape). Weight + bias resolve from
        // one `LayerNorm` source, mirroring the multi-tensor `GatedDeltaNet` binding pattern.
        I::MeanSubRmsNorm(in_slot, out_slot, layer, width)
        | I::MeanSubRmsNormBiasAdd(in_slot, out_slot, layer, width) => {
            let (in_slot, out_slot, layer) = (&in_slot.get(), &out_slot.get(), &layer.get());
            {
                // The bias flag (`LN_HAS_BIAS`) and binding 3's tensor: the
                // weight-only norm binds its weight there, never read.
                let (kind, has_bias, slot3) = match inst {
                    I::MeanSubRmsNorm(..) => (WeightKind::RmsNorm, 0, WeightTensor::Weight),
                    _ => (WeightKind::LayerNorm, 1, WeightTensor::Bias),
                };
                let layer_id = super::ids::LayerId::new(*layer + layer_offset);
                let gain = norm_gain_dtype(p, &kind);
                let ix = w.of(kind, 0)?;
                LoweredCommand {
                    kernel: KernelId::VisionLayerNorm,
                    library: "vision_layernorm",
                    function: vision_layernorm_static_name(p.act_dtype(), gain),
                    constants: baked(vec![
                        ConstantValue::uint(0, eff_m),
                        ConstantValue::uint(1, width.get()),
                        ConstantValue::float(2, p.eps().get()),
                        ConstantValue::uint(3, has_bias),
                    ]),
                    dispatch: DispatchShape {
                        threadgroups: (eff_m, 1, 1),
                        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: 1,
                        },
                        source(ix, WeightTensor::Weight, layer_id, 2),
                        source(ix, slot3, layer_id, 3),
                    ]),
                }
            }
        }

        // ── Standalone elementwise activations (`activation.metal`) ──
        //
        // Flat token-parallel; `n` = bucket-level element count
        // `eff_m * width`, so the vision merger's post-reshape gelu
        // (`eff_m = bucket_m / vision_merge_factor`, `width =
        // vision_merge_hidden`) shrinks rows by the merge factor for
        // free. Every kernel guards `gid >= n`, so the m_scaling tail
        // and any padding rows are no-ops. `n` is baked
        // (`GeluConstants`). The flavors coexist in one tape (MoonViT:
        // tanh GELU in the blocks, erf GELU in the projector).
        I::Activation(in_slot, out_slot, width, act) => {
            let (in_slot, out_slot) = (&in_slot.get(), &out_slot.get());
            {
                let n_elems = eff_m * width.get();
                let (f16, bf16) = match act {
                    UnaryAct::GeluTanh => ("gelu_tanh_f16", "gelu_tanh_bf16"),
                    UnaryAct::GeluErf => ("gelu_erf_f16", "gelu_erf_bf16"),
                    UnaryAct::QuickGelu => ("quick_gelu_f16", "quick_gelu_bf16"),
                    UnaryAct::Relu2 => ("relu2_f16", "relu2_bf16"),
                };
                LoweredCommand {
                    kernel: KernelId::VisionGelu,
                    library: "activation",
                    function: pick_specialized_symbol(f16, bf16, p.act_dtype()),
                    constants: gelu_constants(n_elems),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n_elems, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: 1,
                        },
                    ]),
                }
            }
        }

        // ── Row concatenation: out[t] = a[t] ++ b[t] ───────────────
        //
        // An MTP head's input fusion. One thread per output element over `eff_m * 2 * width`;
        // m_scaling shrinks the grid to live num_tokens and the kernel's `gid >= n` guard caps
        // the tail.
        I::Concat(a_slot, b_slot, out_slot, width) => {
            let (a_slot, b_slot, out_slot) = (&a_slot.get(), &b_slot.get(), &out_slot.get());
            {
                let n_elems = eff_m * 2 * width.get();
                LoweredCommand {
                    kernel: KernelId::ConcatRows,
                    library: "elementwise",
                    function: concat_rows_static_name(p.act_dtype()),
                    constants: super::kernel_constants::ConcatRowsConstants {
                        elements: super::ids::ElementCount::new(n_elems),
                        width: *width,
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n_elems, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *a_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *b_slot,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── Host-staged rows materialization ──────────────────────
        //
        // Faithful to the cuda `Instruction::LoadRows` eval (a D2D copy of the source's
        // `ForwardCtx` view into a fresh tile). Here the rows live in the source's runtime
        // extern (overwritten per forward); `copy_rows` blits them into the arena `out_slot`
        // the first consumer reads. `n` = `eff_m * width` (LoadRows is a prelude op, so
        // eff_m == bucket_m); m_scaling shrinks the grid to live num_tokens and the kernel's
        // `gid >= n` guard caps the tail.
        I::LoadRows(out_slot, source) => {
            let out_slot = &out_slot.get();
            {
                use scratchy_ir::RowsExtern;
                let (width, kind) = match source {
                    RowsExtern::Pixels => {
                        (vision(p)?.in_features().get(), RuntimeBindingKind::Pixels)
                    }
                    // VISION_Q_SIZE (= vision_num_heads * vision_head_dim) is the residual-stream
                    // width the interpolated positional embedding is added to.
                    RowsExtern::PosEmbeds => {
                        (vision(p)?.q_width(), RuntimeBindingKind::VisionPosEmbeds)
                    }
                    RowsExtern::TargetHidden => {
                        (target(p)?.hidden().get(), RuntimeBindingKind::TargetHidden)
                    }
                };
                let n_elems = eff_m * width as u32;
                LoweredCommand {
                    kernel: KernelId::LoadRows,
                    library: "elementwise",
                    function: copy_rows_static_name(p.act_dtype()),
                    constants: super::kernel_constants::CopyRowsConstants {
                        elements: super::ids::ElementCount::new(n_elems),
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n_elems, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::Runtime {
                            kind,
                            binding_index: 1,
                        },
                    ]),
                }
            }
        }

        // ── Vision 2D NeoX RoPE (Qwen3.5-VL ViT) ────────────────────
        //
        // `vision_rope_2d` rotates ONE tensor per dispatch, so q and k
        // get one command each. The kernel reads `freqs` (f32, the
        // VisionRopeFreqs runtime extern) and computes cos/sin
        // internally; output and input are DISTINCT arena slots
        // (VisionRopeImpl declares no `output_alias`, so liveness
        // coloring keeps them separate — required because the kernel
        // reads a rotate_half `partner` element, so in-place would race
        // across threadgroups). Faithful to the cuda
        // `Instruction::VisionRope` eval (rotate_half on `[L, H, D]`).
        I::VisionRope(q_slot, k_slot, q_out_slot, k_out_slot) => {
            let (q_slot, k_slot, q_out_slot, k_out_slot) = (
                &q_slot.get(),
                &k_slot.get(),
                &q_out_slot.get(),
                &k_out_slot.get(),
            );
            {
                let hd = vision(p)?.head_dim().get();
                let nh = vision(p)?.heads().get();
                // N_ELEMS guard = L * H * D = eff_m * VISION_Q_SIZE (rope is
                // a per-block op, so eff_m == bucket_m). m_scaling rescales
                // the grid to the live num_tokens; the function-constant
                // guard caps it at the baked bucket level.
                let n_elems = eff_m * vision(p)?.q_width() as u32;
                let consts = || {
                    vec![
                        ConstantValue::uint(0, hd),
                        ConstantValue::uint(1, nh),
                        ConstantValue::uint(2, n_elems),
                    ]
                };
                let dispatch = || {
                    let mut d = DispatchShape::dispatch_1d(n_elems, THREADS_PER_GROUP);
                    d.m_scaling = Some(crate::tape::lowered::MScaling {
                        set_axis: None,
                        axis: crate::tape::lowered::MScaleAxis::X,
                        bucket_m: super::ids::BucketM::new(bucket_m),
                    });
                    d
                };
                let interleaved = vision(p)?.pairing()
                    == scratchy_ir::model_facts::VisionRopePairing::Interleaved;
                let rope_cmd = |out_slot: u32, in_slot: u32| LoweredCommand {
                    kernel: KernelId::VisionRope,
                    library: "vision_rope_2d",
                    function: vision_rope_2d_static_name(p.act_dtype(), interleaved),
                    constants: baked(consts()),
                    dispatch: dispatch(),
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: in_slot,
                            binding_index: 1,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::VisionRopeFreqs,
                            binding_index: 2,
                        },
                    ]),
                };
                return dispatched(vec![
                    rope_cmd(*q_out_slot, *q_slot),
                    rope_cmd(*k_out_slot, *k_slot),
                ]);
            }
        }

        // ── Vision bidirectional varlen attention (Qwen3.5-VL ViT) ──
        //
        // Faithful to the cuda `Instruction::VarlenAttention` eval
        // (cacheless, non-causal, per-segment SDPA, scale =
        // VISION_ATTN_SCALE). Qwen3.5-VL emits `CuSeqlens::Batch`, so
        // the segment boundaries come from the existing `CuSeqlensQ`
        // runtime binding (the vision wrapper writes the per-image
        // cu_seqlens into `ForwardCtx::cu_seqlens_q`). `VA_NUM_SEGS` is
        // baked to `bucket_m` — a safe upper bound: the kernel's
        // segment-search loop breaks at the first containing segment
        // (O(1) for the common full-image case), and zero-padded
        // cu_seqlens entries past the real segments form empty ranges
        // that never match. q/k/v/out are `[L, H, D]` token-major.
        // ── Encoder (bidirectional) self-attention — ModernBERT ──────
        //
        // Faithful to the cuda `Instruction::EncoderAttention` eval:
        // flash attention with `is_causal=false`, no softcap, no
        // sliding window, RoPE already applied upstream. That is the
        // SAME computation the vision tower's varlen attention does,
        // so it rides the same kernel: an encoder forward IS a
        // prefill, and `CuSeqlensQ` is exactly the prefill sequence
        // boundary buffer, so one segment per sequence falls out
        // without a new runtime binding. Geometry comes from the TEXT
        // consts (`head_dim`/`num_attention_heads`/`attn_scale`), not
        // the vision ones.
        I::EncoderAttention(q_slot, k_slot, v_slot, out_slot) => {
            let (q_slot, k_slot, v_slot, out_slot) =
                (&q_slot.get(), &k_slot.get(), &v_slot.get(), &out_slot.get());
            {
                let hd = base(p)?.head_dim().get();
                let nh = q_heads(p)?;
                LoweredCommand {
                    kernel: KernelId::VisionVarlenAttn,
                    library: "vision_varlen_attn",
                    function: vision_varlen_attn_static_name(p.act_dtype()),
                    constants: baked(vec![
                        ConstantValue::uint(0, hd),
                        ConstantValue::uint(1, nh),
                        ConstantValue::uint(2, bucket_m),
                        ConstantValue::uint(3, eff_m),
                        ConstantValue::float(4, attention(p)?.scale().get()),
                    ]),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(eff_m * nh, 64);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *q_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *k_slot,
                            binding_index: 2,
                        },
                        Binding::ArenaSlot {
                            slot: *v_slot,
                            binding_index: 3,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::CuSeqlensQ,
                            binding_index: 4,
                        },
                    ]),
                }
            }
        }

        I::VarlenAttention(q_slot, k_slot, v_slot, out_slot, segments) => {
            let (q_slot, k_slot, v_slot, out_slot) =
                (&q_slot.get(), &k_slot.get(), &v_slot.get(), &out_slot.get());
            {
                // `Batch`: single per-image segmentation in `cu_seqlens_q`
                // (Qwen3.5-VL / LocateAnything / Qwen2-VL). `VisionFull` /
                // `VisionWindow`: Qwen2.5-VL windowed attention — the full-attention layers
                // read per-image boundaries, the window layers per-window
                // boundaries; both arrive as dedicated runtime externs. The
                // kernel is identical across kinds (its segment-search walks
                // whatever cu_seqlens it's bound to; `VA_NUM_SEGS` stays the
                // bucket_m upper bound and zero-padded tail entries form
                // empty ranges).
                let cu_binding = match segments {
                    CuSeqlens::Batch => RuntimeBindingKind::CuSeqlensQ,
                    CuSeqlens::VisionFull => RuntimeBindingKind::VisionCuSeqlensFull,
                    CuSeqlens::VisionWindow => RuntimeBindingKind::VisionCuSeqlensWindow,
                };
                let hd = vision(p)?.head_dim().get();
                let nh = vision(p)?.heads().get();
                LoweredCommand {
                    kernel: KernelId::VisionVarlenAttn,
                    library: "vision_varlen_attn",
                    function: vision_varlen_attn_static_name(p.act_dtype()),
                    constants: baked(vec![
                        ConstantValue::uint(0, hd),
                        ConstantValue::uint(1, nh),
                        // Safe upper bound on segment count (= max tokens);
                        // padded cu_seqlens entries are empty no-ops.
                        ConstantValue::uint(2, bucket_m),
                        // VA_N_TOKENS guard (= bucket_m; m_scaling shrinks the
                        // grid to live num_tokens, the guard caps the tail).
                        ConstantValue::uint(3, eff_m),
                        ConstantValue::float(4, vision(p)?.scale().get()),
                    ]),
                    dispatch: {
                        // 1 thread per (query token, head); 64 threads/tg.
                        let mut d = DispatchShape::dispatch_1d(eff_m * nh, 64);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *q_slot,
                            binding_index: 1,
                        },
                        Binding::ArenaSlot {
                            slot: *k_slot,
                            binding_index: 2,
                        },
                        Binding::ArenaSlot {
                            slot: *v_slot,
                            binding_index: 3,
                        },
                        Binding::Runtime {
                            kind: cu_binding,
                            binding_index: 4,
                        },
                    ]),
                }
            }
        }

        // ── Row gather by runtime index buffer (Qwen2.5-VL) ────────
        //
        // `out[i, :] = src[indices[i], :]` over the CURRENT logical
        // tile shape — the DSL reshapes to `[L/S², S²·E]` around the
        // `WindowIndex` gather so window permutation moves whole merge
        // groups, and runs `ReverseIndices` on the `[L/S², d_model]` merger
        // output. Mirrors the cuda `kernels::embedding_gather` row
        // semantics; indices come from the `vision_window_index` /
        // `vision_reverse_indices` runtime externs.
        I::EmbeddingGather(in_slot, out_slot, indices, width) => {
            let (in_slot, out_slot) = (&in_slot.get(), &out_slot.get());
            {
                let idx_binding = match indices {
                    GatherIndices::WindowIndex => RuntimeBindingKind::VisionWindowIndex,
                    GatherIndices::ReverseIndices => RuntimeBindingKind::VisionReverseIndices,
                };
                let n_elems = eff_m * width.get();
                LoweredCommand {
                    kernel: KernelId::EmbeddingGather,
                    library: "embedding_gather",
                    function: embedding_gather_static_name(p.act_dtype()),
                    constants: super::kernel_constants::EmbeddingGatherConstants {
                        elements: super::ids::ElementCount::new(n_elems),
                        width: *width,
                    }
                    .into_baked(),
                    dispatch: {
                        let mut d = DispatchShape::dispatch_1d(n_elems, THREADS_PER_GROUP);
                        d.m_scaling = Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::X,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        });
                        d
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *out_slot,
                            binding_index: 0,
                        },
                        Binding::ArenaSlot {
                            slot: *in_slot,
                            binding_index: 1,
                        },
                        Binding::Runtime {
                            kind: idx_binding,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }

        // ── Metadata-only: no Metal dispatch ───────────────────────
        I::Reshape(..) => {
            // A view: no device memory moves. The rows after it see its
            // shape through `update_shape_state`.
            return dispatched(Vec::new());
        }

        // ── Multimodal embed splice (VL text decoder) ──────────────
        //
        // Scatter the projected vision embeddings into the text
        // embedding stream at the image-placeholder rows. Faithful to
        // the cuda `Instruction::SpliceMmEmbeds` eval (a per-patch D2D
        // memcpy), but expressed as one scatter kernel: each source row
        // `s` of `mm_embeds` is copied to text-embedding row
        // `dst_rows[s]` (or skipped when `dst_rows[s] == u32::MAX`,
        // which covers text-only batches AND the padding tail past
        // `total_mm`). `slot` is the Embed-output arena tile (in/out —
        // `MmEmbedSpliceImpl` aliases its output onto this input).
        // Grid (a row's columns, `bucket_m` rows: total_mm <= num_tokens <=
        // bucket_m), m_scaled to the live rows — no thread reads a padding
        // row's destination. HIDDEN_SIZE is the residual width (the `Embed`
        // arm's; mm_embeds rows are HIDDEN_SIZE wide).
        I::SpliceMmEmbeds(slot) => {
            let slot = &slot.get();
            {
                let hidden = p.hidden().get() as u32;
                LoweredCommand {
                    kernel: KernelId::MmEmbedSplice,
                    library: "elementwise",
                    function: mm_embed_splice_static_name(p.act_dtype()),
                    constants: super::kernel_constants::MmEmbedSpliceConstants {
                        hidden: HiddenSize::new(hidden),
                    }
                    .into_baked(),
                    dispatch: DispatchShape {
                        threadgroups: (hidden.div_ceil(THREADS_PER_GROUP), bucket_m, 1),
                        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
                        m_scaling: Some(crate::tape::lowered::MScaling {
                            set_axis: None,
                            axis: crate::tape::lowered::MScaleAxis::Y,
                            bucket_m: super::ids::BucketM::new(bucket_m),
                        }),
                    },
                    bindings: baked(vec![
                        Binding::ArenaSlot {
                            slot: *slot,
                            binding_index: 0,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::MmEmbeds,
                            binding_index: 1,
                        },
                        Binding::Runtime {
                            kind: RuntimeBindingKind::MmDstRows,
                            binding_index: 2,
                        },
                    ]),
                }
            }
        }
    };

    dispatched([cmd])
}

/// Default 1D threads-per-threadgroup. Matches Metal's preferred
/// width on Apple Silicon (32-wide simdgroups × 8 = 256). The Phase
/// 5.B specialized-pipeline cache may pick a different value per
/// kernel + bucket once measured.
const THREADS_PER_GROUP: u32 = 256;

/// Output tile dim for the prefill matrix variant
/// (`fused_gate_up_silu_mul_gemm_steel_*_specialized`). 4 simdgroups
/// per threadgroup × WM*WN = 2*2 placement → 32×32 output tile.
/// Matches `STEEL_BM`/`STEEL_BN` in `shaders/fused_gate_up_silu_mul.metal`.
const MLP_STEEL_TILE: u32 = 32;

/// Threads per threadgroup for the steel matrix variant.
/// `WM * WN * 32 = 2 * 2 * 32 = 128`.
const MLP_STEEL_THREADS: u32 = 128;

/// Output rows per threadgroup for the M=1 decode variant
/// (`fused_gate_up_silu_mul_decode_*_specialized`). Matches the
/// MLX gemv port's `blockM = BM*SM*TM = 4`.
const MLP_DECODE_BLOCK_M: u32 = 4;

/// A DFlash2 drafter kernel's symbol at the activation dtype.
fn draft_pick(dtype: DequantDtype, f16: &'static str, bf16: &'static str) -> &'static str {
    match dtype {
        DequantDtype::F16 => f16,
        DequantDtype::Bf16 => bf16,
    }
}

/// The drafter's geometry its kernels index by: its block (its drafts and their anchor) and its
/// attention's heads.
fn draft_geometry(p: &ModelFacts) -> Result<crate::dflash2::DraftGeometry, LoweringError> {
    let base = base(p)?;
    Ok(crate::dflash2::DraftGeometry {
        rows: kernel_drafts(p) + 1,
        query_heads: base.q_heads().get(),
        kv_heads: base.kv_heads().get(),
        head_dim: base.head_dim().get(),
    })
}

/// The activation's bytes per element.
fn draft_act_bytes(p: &ModelFacts) -> u64 {
    match dequant_dtype_for(p) {
        DequantDtype::F16 | DequantDtype::Bf16 => 2,
    }
}

/// Every `dflash2.metal` command's constants (`DraftConstants`); `finish` is a convolution's stage.
fn draft_constants(
    p: &ModelFacts,
    finish: bool,
) -> Result<&'static [ConstantValue], LoweringError> {
    let g = draft_geometry(p)?;
    Ok(super::kernel_constants::DraftConstants {
        rows: g.rows,
        query_heads: g.query_heads,
        kv_heads: g.kv_heads,
        head_dim: g.head_dim,
        // The kernel's ABI spells "no sliding window" as 0.
        window: p
            .attention()
            .and_then(|a| a.window())
            .map_or(0, |w| w.get()),
        splits: crate::dflash2::ATTENTION_SPLITS,
        hidden: p.hidden().get() as u32,
        conv_group: drafter(p)?.conv_group().get(),
        conv_finish: u32::from(finish),
        rms_eps: p.eps().get(),
        scale: attention(p)?.scale().get(),
    }
    .into_baked())
}

/// Every `dflash2_select.metal` command's constants at a bucket of `lanes` lanes
/// (`DraftSelectConstants`): Splash's selector, and its verify rows' model, its target's
/// ([`VerifyRows::of_target`](crate::dflash2::VerifyRows::of_target)).
fn draft_select_constants(
    p: &ModelFacts,
    lanes: u32,
) -> Result<&'static [ConstantValue], LoweringError> {
    use crate::dflash2::{CANDIDATES, PROPOSALS, SAMPLING_SHARDS, VerifyRows};
    use scratchy_ir::model_facts::TargetRouting;
    Ok(super::kernel_constants::DraftSelectConstants {
        vocab: vocab(p)?.get() as u32,
        rows: draft_geometry(p)?.rows,
        positions: PROPOSALS,
        candidates: CANDIDATES,
        rank: drafter(p)?.selector_rank().get(),
        shards: SAMPLING_SHARDS,
        verify: VerifyRows::of_target(target(p)?.routing() == TargetRouting::Experts),
        lanes,
    }
    .into_baked())
}

/// A drafter grid of `x` groups by the bucket's lanes (set to the step's sequences) by `z`, of 256
/// threads.
fn draft_lanes_grid(
    x: u32,
    g: crate::dflash2::DraftGeometry,
    bucket_m: u32,
    z: u32,
) -> DispatchShape {
    use crate::tape::lowered::{MScaleAxis, MScaling, SetAxis};
    DispatchShape {
        threadgroups: (
            x,
            g.lanes(super::ids::BucketM::new(bucket_m)).max(1) as u32,
            z,
        ),
        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
        m_scaling: Some(MScaling {
            axis: MScaleAxis::Y,
            bucket_m: super::ids::BucketM::new(bucket_m),
            set_axis: Some(SetAxis::Seqs(MScaleAxis::Y)),
        }),
    }
}

/// A grid of one 256-thread group per task, scaled with the step's rows.
fn draft_tasks(tasks: u32, bucket_m: u32) -> DispatchShape {
    use crate::tape::lowered::{MScaleAxis, MScaling};
    DispatchShape {
        threadgroups: (tasks.max(1), 1, 1),
        threads_per_threadgroup: (THREADS_PER_GROUP, 1, 1),
        m_scaling: Some(MScaling {
            axis: MScaleAxis::X,
            bucket_m: super::ids::BucketM::new(bucket_m),
            set_axis: None,
        }),
    }
}

/// A one-thread-per-element grid over `n` elements, scaled with the step's rows.
fn draft_rows_1d(n: u32, bucket_m: u32) -> DispatchShape {
    use crate::tape::lowered::{MScaleAxis, MScaling};
    let mut d = DispatchShape::dispatch_1d(n, THREADS_PER_GROUP);
    d.m_scaling = Some(MScaling {
        set_axis: None,
        axis: MScaleAxis::X,
        bucket_m: super::ids::BucketM::new(bucket_m),
    });
    d
}

/// A drafter's context commit runs Splash's two writers apart (`lower_one`): a cycle's commit of
/// its lanes' retained verify rows, else a prompt's rows — into its rings and into its windows
/// alike.
fn route_draft_commit(step: &MetalStep, cmds: Vec<GatedCommand>) -> Vec<GatedCommand> {
    use crate::tape::lowered::RuntimeGate::{self, OnlyIfDraftCycle, UnlessDraftCycle};
    if !matches!(
        step,
        MetalStep::DraftContextKv(..) | MetalStep::DraftWindowStore(..)
    ) {
        return cmds;
    }
    cmds.into_iter()
        .map(|GatedCommand { command, gate }| {
            let by = match command.kernel() {
                Some(KernelId::DraftContextCommit | KernelId::DraftWindowStoreCommit) => {
                    OnlyIfDraftCycle
                }
                _ => UnlessDraftCycle,
            };
            let gate = Some(RuntimeGate::and(gate, baked(vec![by])));
            GatedCommand { command, gate }
        })
        .collect()
}

/// The rotary table an MLA rope reads, at `binding_index`: its row's site's cos/sin.
fn mla_cos_sin(w: RowSources<'_>, binding_index: u8) -> Result<Binding, LoweringError> {
    let ix = w.of(WeightKind::CosSin, 0)?;
    Ok(source(
        ix,
        WeightTensor::Weight,
        LayerId::new(0),
        binding_index,
    ))
}

/// The paged cache an MLA kernel addresses: the model's KV page, in chunks of `blocks_per_chunk`
/// blocks (0: one base), each row its K and V halves (the facts' latent rows, the pool's
/// geometry).
fn mla_cache(
    p: &ModelFacts,
    blocks_per_chunk: u32,
) -> Result<super::kernel_constants::MlaCacheConstants, LoweringError> {
    Ok(super::kernel_constants::MlaCacheConstants {
        block_size: super::ids::BlockSize::new(base(p)?.page().get()),
        blocks_per_chunk: super::ids::BlocksPerChunk::new(blocks_per_chunk),
        half_row: super::ids::HalfRow::new(super::facts::latent(p)?.half_row()),
    })
}

/// An MLA row kernel's threads and its rope's pairing, the facts' own.
fn mla_row(
    p: &ModelFacts,
    threads: super::ids::ThreadCount,
) -> Result<super::kernel_constants::MlaRowConstants, LoweringError> {
    let pairing = super::kernel_constants::MlaPairing::of(super::facts::rope(p)?.pairing())
        .ok_or(LoweringError::ModelLacks(super::lowered::Lacked::Rope))?;
    Ok(super::kernel_constants::MlaRowConstants { threads, pairing })
}

/// How an MLA attention spreads over threadgroups: each serves the largest divisor of the heads
/// up to [`MLA_HEADS_PER_TG`], over as many simdgroups (up to 32, a power of two) as merge their
/// latent partials in [`MLA_MERGE_BYTES`] of threadgroup memory. A decode-shaped bucket (up to
/// [`crate::op_abi::METAL_VERIFY_ROWS`] rows, each a whole context) splits each sequence's cached
/// rows into [`MLA_DECODE_PARTS`] partitions, whose partials — each its softmax max and sum, then
/// its latent lanes, f32 — a merge combines; a prefill-shaped one has rows enough to fill the GPU
/// unsplit. A `latent` too wide for one simdgroup's partials in the budget has no tiling.
pub fn mla_attend_tiling(
    heads: u32,
    latent: u32,
    bucket_m: u32,
) -> Result<super::kernel_constants::MlaAttendTiling, LoweringError> {
    let served = (1..=MLA_HEADS_PER_TG.min(heads))
        .rev()
        .find(|d| heads.is_multiple_of(*d))
        .unwrap_or(1);
    let lanes = 4 * latent;
    let simdgroups = (0..=MAX_SIMDGROUPS_PER_THREADGROUP.ilog2())
        .rev()
        .map(|p| 1u32 << p)
        .find(|sg| sg * lanes <= MLA_MERGE_BYTES)
        .ok_or(LoweringError::MlaMergeOverflow {
            latent,
            budget: MLA_MERGE_BYTES,
        })?;
    let parts = match bucket_m <= crate::op_abi::METAL_VERIFY_ROWS {
        true => MLA_DECODE_PARTS,
        false => 1,
    };
    Ok(super::kernel_constants::MlaAttendTiling {
        heads_per_tg: super::ids::NumQHeads::new(served),
        simdgroups: super::ids::SimdgroupCount::new(simdgroups),
        parts: super::ids::KvPartitions::new(parts),
        partial: super::ids::PartialStride::new(latent + 2),
        merge_threads: super::ids::ThreadCount::new(MLA_MERGE_THREADS),
    })
}

/// The threads an MLA row kernel (the query rotation, the cache write) runs a threadgroup: a lane
/// each of a `lanes`-wide row, rounded to a power of two, up to [`MLA_ROW_THREADS`]; past it each
/// thread takes several.
fn mla_row_threads(lanes: u32) -> super::ids::ThreadCount {
    super::ids::ThreadCount::new(lanes.next_power_of_two().clamp(32, MLA_ROW_THREADS))
}

/// The most threads an MLA row kernel runs a threadgroup.
const MLA_ROW_THREADS: u32 = 1024;

/// The partitions a decode-shaped bucket's MLA attention splits each sequence's cached rows into.
/// Hand-tuned: measured on GLM-4.7-Flash on an M3 Pro (1024-token decode: 8 partitions 53.1
/// tok/s, 16 51.8, 32 49.1).
const MLA_DECODE_PARTS: u32 = 8;

/// The threads of an MLA merge threadgroup: one head's latent lanes, several a thread.
const MLA_MERGE_THREADS: u32 = 256;

/// The most query heads an MLA attention threadgroup serves. Hand-tuned: a head's query and
/// output lanes of a cached row are a thread's registers, and more than one spills them (measured
/// on GLM-4.7-Flash on an M3 Pro, 1024-token decode: 1 head 51.8 tok/s, 2 46.8, 4 42.7, at 16
/// partitions).
const MLA_HEADS_PER_TG: u32 = 1;

/// The threadgroup memory an MLA attention's merge holds its simdgroups' latent partials in: half
/// a threadgroup's memory, a hand-picked budget.
const MLA_MERGE_BYTES: u32 = crate::tape::targets::THREADGROUP_MEMORY_BYTES / 2;

/// The most simdgroups a threadgroup runs: a threadgroup's most threads
/// ([`crate::tape::targets::MAX_THREADS_PER_THREADGROUP`]) over a simdgroup's 32 lanes.
pub(crate) const MAX_SIMDGROUPS_PER_THREADGROUP: u32 =
    crate::tape::targets::MAX_THREADS_PER_THREADGROUP / 32;

// The attention's threadgroup memory: its simdgroups' latent partials (`tg_o`, within
// MLA_MERGE_BYTES by the tiling) and each served head's softmax max and sum per simdgroup (`tg_m`,
// `tg_l`, f32). At the most heads and simdgroups the tiling picks, they fit a threadgroup.
const _: () = assert!(
    MLA_MERGE_BYTES + 2 * 4 * MLA_HEADS_PER_TG * MAX_SIMDGROUPS_PER_THREADGROUP
        <= crate::tape::targets::THREADGROUP_MEMORY_BYTES,
    "MLA attention: the merge budget and the softmax partials overflow a threadgroup"
);

/// A per-head matmul threadgroup's simdgroups, and the output rows each computes. Hand-picked, not
/// swept.
const HEAD_MATMUL_SIMDGROUPS: u32 = 8;
const HEAD_MATMUL_ROWS_PER_SG: u32 = 4;

/// A picked qmm_t kernel's library and symbol at `p`'s activations and an affine weight's codes
/// (`bits` in groups of `group`) over `n` output columns. The matrix unit's tile aligns N to 64
/// columns, the others to 32. On M1, whose bf16 simdgroup MMA is emulation (~1.7× slower than
/// f16), a bf16 model's int4 standard and split-K matmuls compute in f16: they read bf16, cast on
/// the tile populate and store bf16, so the residual stream is unchanged. The mixed-compute
/// (`_c_f16_`) kernels are instantiated for int4 alone, and the matrix unit has hardware bf16.
fn qmm_t_symbol(
    p: &ModelFacts,
    profile: Option<&crate::tape::targets::MetalTargetProfile>,
    kernel: QmmTKernel,
    bits: AffineBits,
    group: AffineGroupSize,
    n: u32,
) -> (&'static str, &'static str) {
    let dtype = dequant_dtype_for(p);
    let (library, tile) = match kernel {
        QmmTKernel::Nax(_) => ("quantized_qmm_nax", kernel.tile()),
        QmmTKernel::Standard | QmmTKernel::SplitK { .. } => ("quantized_qmm", kernel.tile()),
    };
    let f16_compute = profile
        .is_some_and(|p| crate::tape::targets::bf16_simdgroup_is_slow_path(p.generation))
        && dtype == DequantDtype::Bf16
        && !matches!(kernel, QmmTKernel::Nax(_))
        && bits == AffineBits::B4;
    let compute = match f16_compute {
        true => DequantDtype::F16,
        false => dtype,
    };
    let function = qmm_t_kernel_static_name_with_compute(
        kernel,
        dtype,
        compute,
        scale_dtype_for(p),
        bits,
        group,
        n.is_multiple_of(tile),
    );
    (library, function)
}

/// A per-head matmul's command: the affine kernel over packed blocks, or the dense one. From an
/// affine weight's matvec/matmul boundary on (the device's `MetalTarget::qmv_batch_limit` at a
/// head's shape), the matmul: `qmm_t`'s tile a head (grid z) — the matrix unit's where the chip
/// has one —, its weight block read once a row tile rather than once a row.
fn lower_head_matmul(
    p: &ModelFacts,
    profile: Option<&crate::tape::targets::MetalTargetProfile>,
    hm: &crate::tape::step::HeadMatmul,
    w: RowSources<'_>,
    eff_m: u32,
    (bucket_m, fewest_rows): (u32, std::num::NonZeroU32),
    layer_offset: u32,
) -> Result<LoweredCommand, LoweringError> {
    use crate::tape::step::HeadWeight;
    let layer = super::ids::LayerId::new(hm.layer.get() + layer_offset);
    let ix = w.of(WeightKind::Linear, 0)?;
    let heads = hm.heads.get();
    let n = hm.n.get();
    let n_head = n / heads;
    let k = hm.lanes.k().get();
    if let HeadWeight::Affine { group_size, bits } = hm.weight
        && let Some(profile) = profile
        && bucket_m >= AppleSilicon::qmv_batch_limit(k, n_head, profile.generation)
        // The standard tile's K loop takes whole 32-lane steps.
        && k.is_multiple_of(32)
    {
        // The matrix unit's tile where the chip has one and it takes the shape, else the standard
        // one.
        let is_nax = crate::tape::targets::is_nax_capable(profile.generation);
        let kernel = QmmTKernel::from(pick_qmm_t_batch_kernel(
            bucket_m,
            fewest_rows,
            n_head,
            k,
            group_size,
            is_nax,
        ));
        let (tg, tpg) = qmm_t_dispatch_shape(kernel, bucket_m, n_head, heads);
        let (library, function) = qmm_t_symbol(p, Some(profile), kernel, bits, group_size, n_head);
        return Ok(LoweredCommand {
            // The head matmul's command: its weight is read as written, the matvec's way.
            kernel: KernelId::HeadMatmul,
            library,
            function,
            constants: super::kernel_constants::AffineHeadQmmTConstants {
                qmm: super::kernel_constants::AffineQmmTConstants {
                    k: super::ids::KDimI32::new(k as i32),
                    n: super::ids::NDimI32::new(n_head as i32),
                    m: super::ids::MDimI32::new(bucket_m as i32),
                    codes: super::kernel_constants::AffineCodes::AsWritten,
                },
                heads: super::ids::NumQHeads::new(heads),
                in_stride: hm.lanes.stride(),
                out_stride: None,
            }
            .into_baked(),
            dispatch: DispatchShape {
                threadgroups: tg,
                threads_per_threadgroup: tpg,
                m_scaling: Some(crate::tape::lowered::MScaling {
                    set_axis: None,
                    axis: crate::tape::lowered::MScaleAxis::Y,
                    bucket_m: super::ids::BucketM::new(bucket_m),
                }),
            },
            bindings: baked(affine_qmm_bindings(
                hm.input.get(),
                hm.output.get(),
                layer,
                ix,
            )),
        });
    }
    let (function, affine, mut bindings) = match hm.weight {
        HeadWeight::Affine { group_size, bits } => (
            head_qmv_static_name(p.act_dtype(), scale_dtype_for(p)),
            Some((group_size, bits)),
            affine_weight_bindings(ix, layer).to_vec(),
        ),
        HeadWeight::Dense => (
            pick_specialized_symbol("head_mv_f16", "head_mv_bf16", p.act_dtype()),
            None,
            vec![source(ix, WeightTensor::Weight, layer, 0)],
        ),
    };
    bindings.extend([
        Binding::ArenaSlot {
            slot: hm.input.get(),
            binding_index: 3,
        },
        Binding::ArenaSlot {
            slot: hm.output.get(),
            binding_index: 4,
        },
    ]);
    Ok(LoweredCommand {
        kernel: KernelId::HeadMatmul,
        library: "head_matmul",
        function,
        constants: super::kernel_constants::HeadMatmulConstants {
            heads: super::ids::NumQHeads::new(heads),
            k: hm.lanes.k(),
            n_head: super::ids::NDim::new(n / heads),
            in_stride: hm.lanes.stride(),
            simdgroups: super::ids::SimdgroupCount::new(HEAD_MATMUL_SIMDGROUPS),
            rows_per_simdgroup: super::ids::RowsPerSimdgroup::new(HEAD_MATMUL_ROWS_PER_SG),
            affine,
        }
        .into_baked(),
        dispatch: DispatchShape {
            threadgroups: (
                eff_m,
                n.div_ceil(HEAD_MATMUL_SIMDGROUPS * HEAD_MATMUL_ROWS_PER_SG),
                1,
            ),
            threads_per_threadgroup: (32, HEAD_MATMUL_SIMDGROUPS, 1),
            m_scaling: Some(crate::tape::lowered::MScaling {
                set_axis: None,
                axis: crate::tape::lowered::MScaleAxis::X,
                bucket_m: super::ids::BucketM::new(bucket_m),
            }),
        },
        bindings: baked(bindings),
    })
}

/// `head_qmv_<act>_s_<scale>`.
fn head_qmv_static_name(act: MetalDtype, scale: ScaleDtype) -> &'static str {
    match (act, scale) {
        (MetalDtype::F16, ScaleDtype::F16) => "head_qmv_f16_s_f16",
        (MetalDtype::F16, ScaleDtype::Bf16) => "head_qmv_f16_s_bf16",
        (MetalDtype::Bf16, ScaleDtype::F16) => "head_qmv_bf16_s_f16",
        (MetalDtype::Bf16, ScaleDtype::Bf16) => "head_qmv_bf16_s_bf16",
    }
}

/// Pick the f16-or-bf16 specialization for a kernel that follows the
/// `<base>_<dtype>_specialized` naming convention, so each lowering arm
/// spells out only the two symbol names it owns.
fn pick_specialized_symbol(
    f16_symbol: &'static str,
    bf16_symbol: &'static str,
    dtype: MetalDtype,
) -> &'static str {
    match dtype {
        MetalDtype::F16 => f16_symbol,
        MetalDtype::Bf16 => bf16_symbol,
    }
}

/// Static `&'static str` for the `silu_mul_<dtype>` symbol exported
/// by `silu_mul.metal`. Same `&'static str` constraint as the qmv /
/// qmm name helpers — `LoweredCommand::function` can't allocate.
fn silu_mul_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "silu_mul_f16",
        DequantDtype::Bf16 => "silu_mul_bf16",
    }
}

/// `gelu_mul_<dtype>` sibling (decomposed GeGLU tail) — same
/// `silu_mul.metal` library.
fn gelu_mul_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gelu_mul_f16",
        DequantDtype::Bf16 => "gelu_mul_bf16",
    }
}

/// `swiglu_oai_mul_<dtype>` sibling (gpt-oss SwiGLU-OAI decomposed tail) —
/// same `silu_mul.metal` library.
fn swiglu_oai_mul_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "swiglu_oai_mul_f16",
        DequantDtype::Bf16 => "swiglu_oai_mul_bf16",
    }
}

fn gate_apply_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gate_apply_f16",
        DequantDtype::Bf16 => "gate_apply_bf16",
    }
}

fn gate_split_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gate_split_f16",
        DequantDtype::Bf16 => "gate_split_bf16",
    }
}

fn gate_scale_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gate_scale_f16",
        DequantDtype::Bf16 => "gate_scale_bf16",
    }
}

// ── Gated-DeltaNet kernel symbol pickers ──────────────────────────
// The conv1d / gating / gated-RMSNorm kernels read model-dtype inputs
// (`x`/`a`/`b`/`z`/weights) and write f32 scratch (or, for the final
// RMSNorm, the model-dtype arena `out_slot`). The scan reads ALL-f32
// scratch (conv_out/g/beta/ssm/o), so it is always the `_f32`
// instantiation regardless of the model dtype.
fn gdn_conv1d_varlen_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_conv1d_varlen_f16",
        DequantDtype::Bf16 => "gdn_conv1d_varlen_bf16",
    }
}

fn gdn_gating_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_gating_f16",
        DequantDtype::Bf16 => "gdn_gating_bf16",
    }
}

fn gdn_scan_simd_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_scan_simd_f16",
        DequantDtype::Bf16 => "gdn_scan_simd_bf16",
    }
}

/// Tokens per block the pipelined GDN prefill scan stages. Kernel P's
/// default; the TB sweep on qwen3.6-27b (T ∈ {1024, 2048, 4096}) put every
/// TB ∈ {8, 12, 16, 24} within run-to-run variance of each other.
const GDN_PIPE_TB: u32 = 12;

/// Value rows a threadgroup of the pipelined GDN prefill scan owns: 128 threads, 8 lanes a row,
/// two rows a thread.
const GDN_PIPE_ROWS: u32 = 32;

fn gdn_scan_pipelined_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_scan_pipelined_f16",
        DequantDtype::Bf16 => "gdn_scan_pipelined_bf16",
    }
}

fn gdn_decode_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_decode_f16",
        DequantDtype::Bf16 => "gdn_decode_bf16",
    }
}

/// The most rows a bucket of `gdn_verify` steps holds (its shader's `GDN_VER_ROWS`, at most 8: a
/// simdgroup a row's norms): the verify-sized buckets.
const GDN_VERIFY_ROWS: u32 = crate::op_abi::METAL_LANE_VERIFY_ROWS;

fn gdn_verify_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_verify_f16",
        DequantDtype::Bf16 => "gdn_verify_bf16",
    }
}

fn gdn_verify_qk_state_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_verify_qk_state_f16",
        DequantDtype::Bf16 => "gdn_verify_qk_state_bf16",
    }
}

fn gdn_rms_norm_gated_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_rms_norm_gated_f16",
        DequantDtype::Bf16 => "gdn_rms_norm_gated_bf16",
    }
}

/// The simdgroup form of [`gdn_rms_norm_gated_static_name`]'s kernel (see
/// [`recurrent_norm`] for when the lowering picks it).
fn gdn_rms_norm_gated_simd_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "gdn_rms_norm_gated_simd_f16",
        DequantDtype::Bf16 => "gdn_rms_norm_gated_simd_bf16",
    }
}

/// Dtype the gain/bias buffers of a norm bundle actually hold on the
/// device — the LOADER decides it, so it follows the bundle kind:
///
/// * `RmsNorm` gains go through `RmsNormOps::load`'s `take_as_dtype`,
///   pinned to the canonical's `SCALE_DTYPE` (ModernBERT: f16 gains
///   under bf16 activations).
/// * `LayerNorm` gains/biases go through `layer_norm_load`'s plain
///   `take`, which casts to the model's activation dtype (every ViT
///   norm today).
///
/// Reading one as the other is a bit-reinterpretation, not a rounding
/// error: an f16 0.575 read as bf16 is 7.3e-05.
fn norm_gain_dtype(p: &ModelFacts, bundle: &WeightKind) -> ScaleDtype {
    match bundle {
        WeightKind::RmsNorm => scale_dtype_for(p),
        WeightKind::LayerNorm => match p.act_dtype() {
            MetalDtype::F16 => ScaleDtype::F16,
            MetalDtype::Bf16 => ScaleDtype::Bf16,
        },
        other => panic!("norm_gain_dtype: {other:?} is not a norm bundle"),
    }
}

/// `vision_layernorm.metal` host-name picker,
/// `vision_layernorm_<T_act>_s_<T_scale>`. The gain dtype comes from
/// [`norm_gain_dtype`], NOT from the activation.
fn vision_layernorm_static_name(dtype: MetalDtype, scale: ScaleDtype) -> &'static str {
    match (dtype, scale) {
        (MetalDtype::F16, ScaleDtype::F16) => "vision_layernorm_f16_s_f16",
        (MetalDtype::F16, ScaleDtype::Bf16) => "vision_layernorm_f16_s_bf16",
        (MetalDtype::Bf16, ScaleDtype::F16) => "vision_layernorm_bf16_s_f16",
        (MetalDtype::Bf16, ScaleDtype::Bf16) => "vision_layernorm_bf16_s_bf16",
    }
}

/// `activation.metal`'s constants for `n` elements.
fn gelu_constants(n: u32) -> &'static [ConstantValue] {
    let elements = super::ids::ElementCount::new(n);
    super::kernel_constants::GeluConstants { elements }.into_baked()
}

/// `embedding_gather.metal` host-name picker (row gather by a runtime
/// u32 index buffer — Qwen2.5-VL window permutation / inverse).
/// Lower a fused gate/up GEMM + activation-mul (`silu` or `gelu`) to
/// the `fused_gate_up_silu_mul` library. Shared by `FusedGateUpSiluMul`
/// (SwiGLU, `is_gelu = false`) and `FusedGateUpGeluMul` (dense GeGLU —
/// Gemma3 text, `is_gelu = true`); the `IS_GELU` fn-const (slot 9
/// decode / 10 prefill) flips the kernel epilogue. Dispatch / bindings
/// are identical across activations. `layer` is the bound weight's layer (the step's, past the
/// tape's layer offset).
fn fused_gate_up_mul_cmd(
    p: &ModelFacts,
    in_slot: u32,
    out_slot: u32,
    layer: super::ids::LayerId,
    is_gelu: bool,
    bucket_m: u32,
    ix: SourceIx,
) -> Result<LoweredCommand, LoweringError> {
    let inter = intermediate(p)?.get() as u32;
    let (threadgroups, threads_per_threadgroup) = if bucket_m == 1 {
        // Decode (MLX gemv port): blockM = BM*SM*TM = 4 outputs per
        // threadgroup, 256 threads/group = BN*SN = 8 simdgroups × 32 lanes.
        ((inter.div_ceil(MLP_DECODE_BLOCK_M), 1, 1), (256, 1, 1))
    } else {
        // Prefill (MLX-steel matrix variant): 32×32 output tile, 128
        // threads = 4 simdgroups × 32 lanes.
        let tg_x = inter.div_ceil(MLP_STEEL_TILE);
        let tg_y = bucket_m.div_ceil(MLP_STEEL_TILE);
        ((tg_x, tg_y, 1), (MLP_STEEL_THREADS, 1, 1))
    };
    // Both activations share the `fused_gate_up_silu_mul` symbols; the
    // decode (slots 3/4/5/9) and steel (6/7/8/10) variants keep distinct
    // fn-const slots so they don't clash when the library is loaded.
    let function = if bucket_m == 1 {
        pick_specialized_symbol(
            "fused_gate_up_silu_mul_decode_f16_specialized",
            "fused_gate_up_silu_mul_decode_bf16_specialized",
            p.act_dtype(),
        )
    } else {
        pick_specialized_symbol(
            "fused_gate_up_silu_mul_gemm_steel_f16_specialized",
            "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
            p.act_dtype(),
        )
    };
    let constants: Vec<ConstantValue> = if bucket_m == 1 {
        super::kernel_constants::FusedGateUpSiluMulDecodeConstants {
            bucket_m: super::ids::BucketM::new(bucket_m),
            intermediate_size: super::ids::IntermediateSize::new(inter),
            // gate/up gemm K-dim = MLP input width = HIDDEN_SIZE, not
            // Q_SIZE (differ when head_dim != hidden/heads, e.g. Qwen3.5).
            q_size: super::ids::QSize::new(p.hidden().get() as u32),
            is_gelu,
        }
        .into()
    } else {
        super::kernel_constants::FusedGateUpSiluMulPrefillConstants {
            bucket_m: super::ids::BucketM::new(bucket_m),
            intermediate_size: super::ids::IntermediateSize::new(inter),
            q_size: super::ids::QSize::new(p.hidden().get() as u32),
            is_gelu,
        }
        .into()
    };
    Ok(LoweredCommand {
        kernel: KernelId::FusedGateUpSiluMul,
        library: "fused_gate_up_silu_mul",
        function,
        constants: baked(constants),
        dispatch: DispatchShape {
            threadgroups,
            threads_per_threadgroup,
            m_scaling: if bucket_m == 1 {
                None
            } else {
                Some(crate::tape::lowered::MScaling {
                    set_axis: None,
                    axis: crate::tape::lowered::MScaleAxis::Y,
                    bucket_m: super::ids::BucketM::new(bucket_m),
                })
            },
        },
        bindings: baked(vec![
            Binding::ArenaSlot {
                slot: out_slot,
                binding_index: 0,
            },
            Binding::ArenaSlot {
                slot: in_slot,
                binding_index: 1,
            },
            source(ix, WeightTensor::Weight, layer, 2),
        ]),
    })
}

fn embedding_gather_static_name(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "embedding_gather_rows_f16",
        MetalDtype::Bf16 => "embedding_gather_rows_bf16",
    }
}

/// `vision_rope_2d.metal` host-name picker. `interleaved` selects the
/// adjacent-pair (GPT-J / MoonViT) entry points over the NeoX
/// rotate_half ones — driven by the vision tower's rope pairing (the
/// `vision_rope_style` config key).
fn vision_rope_2d_static_name(dtype: MetalDtype, interleaved: bool) -> &'static str {
    match (dtype, interleaved) {
        (MetalDtype::F16, false) => "vision_rope_2d_f16",
        (MetalDtype::Bf16, false) => "vision_rope_2d_bf16",
        (MetalDtype::F16, true) => "vision_rope_2d_interleaved_f16",
        (MetalDtype::Bf16, true) => "vision_rope_2d_interleaved_bf16",
    }
}

/// `vision_varlen_attn.metal` host-name picker.
fn vision_varlen_attn_static_name(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "vision_varlen_attn_f16",
        MetalDtype::Bf16 => "vision_varlen_attn_bf16",
    }
}

/// `elementwise.metal` `copy_rows` host-name picker (LoadRows blit).
fn copy_rows_static_name(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "copy_rows_f16",
        MetalDtype::Bf16 => "copy_rows_bf16",
    }
}

/// `elementwise.metal` `concat_rows` host-name picker (row concatenation).
fn concat_rows_static_name(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "concat_rows_f16",
        MetalDtype::Bf16 => "concat_rows_bf16",
    }
}

/// `elementwise.metal` `mm_embed_splice` host-name picker (MM splice).
fn mm_embed_splice_static_name(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "mm_embed_splice_f16",
        MetalDtype::Bf16 => "mm_embed_splice_bf16",
    }
}

/// Convert the lowering-side dtype enum to the kernel-dispatcher one.
/// `MetalDtype` is the lowering vocabulary; `DequantDtype` is what
/// `quantized.rs` speaks (and what `qmv_kernel_static_name` /
/// `qmm_t_kernel_static_name` consume). Same two cases either way —
/// the duplicate enum exists because the kernel-dispatcher crate
/// can't depend on lowering types.
fn dequant_dtype_for(p: &ModelFacts) -> DequantDtype {
    match p.act_dtype() {
        MetalDtype::F16 => DequantDtype::F16,
        MetalDtype::Bf16 => DequantDtype::Bf16,
    }
}

/// Scale-storage dtype the kernel reads `*.scales` / `*.biases` device
/// pointers as — the on-disk dtype for the affine quant per-group
/// params. Reads `p.scale_dtype()`, populated from each arch's
/// quantization manifest (default F16; Qwen3 family overrides to BF16
/// because their mlx-community 4bit checkpoints ship BF16 scales).
fn scale_dtype_for(p: &ModelFacts) -> ScaleDtype {
    p.scale_dtype()
}

/// Bindings shared by every `MetalStep::AffineQmm` lowering's qmv
/// and qmm_t Standard kernels — both bind buffers 0..4 in the same
/// order: (packed weight, scales, biases, x in, y out). Worker
/// resolves the `Affine*` `WeightTensor` arms via
/// `LinearLayer::AffineQuant` (`worker.rs:1414`).
fn affine_qmm_bindings(
    in_slot: u32,
    out_slot: u32,
    layer: super::ids::LayerId,
    ix: SourceIx,
) -> Vec<Binding> {
    let mut v = affine_weight_bindings(ix, layer).to_vec();
    v.extend([
        Binding::ArenaSlot {
            slot: in_slot,
            binding_index: 3,
        },
        Binding::ArenaSlot {
            slot: out_slot,
            binding_index: 4,
        },
    ]);
    v
}

/// An MLX-affine projection's packed weight, scales and biases at bindings 0..3.
fn affine_weight_bindings(ix: SourceIx, layer: super::ids::LayerId) -> [Binding; 3] {
    use WeightTensor as T;
    let at = |which, binding_index| source(ix, which, layer, binding_index);
    [
        at(T::Weight, 0),
        at(T::AffineScales, 1),
        at(T::AffineBiases, 2),
    ]
}

/// Bindings for `affine_qmm_t_splitk`: same first four bindings as
/// `affine_qmm_bindings` (packed weight, scales, biases, x in) but
/// the `y` output (binding 4) is the shared `Binding::Scratch`
/// buffer instead of an arena slot — the kernel writes the
/// `[split_k, M, N]` partial here, and the follow-up
/// `splitk_reduce_sum` reads it.
fn affine_qmm_splitk_bindings(
    in_slot: u32,
    layer: super::ids::LayerId,
    ix: SourceIx,
) -> Vec<Binding> {
    let mut v = affine_weight_bindings(ix, layer).to_vec();
    v.extend([
        Binding::ArenaSlot {
            slot: in_slot,
            binding_index: 3,
        },
        Binding::Scratch { binding_index: 4 },
    ]);
    v
}

/// Byte width of one element in the activation dtype the worker
/// allocates the SplitK scratch buffer against. F16 / Bf16 = 2 bytes.
fn elem_size_bytes(dtype: DequantDtype) -> u32 {
    match dtype {
        DequantDtype::F16 | DequantDtype::Bf16 => 2,
    }
}

/// Format the kernel symbol name for a `MetalStep::RmsNorm`
/// lowering. Matches the `INST_RMSNORM` instantiations in
/// `shaders/rmsnorm.metal` — `rmsnorm_<T_act>_s_<T_scale>_specialized`.
/// Mirrors P10b's in-register cast pattern: RMSNorm gains stay in their on-disk
/// dtype on the device, the kernel reads them through a `T_scale`
/// pointer and casts to `T_act` in registers.
fn rmsnorm_kernel_static_name(p: &ModelFacts, scale_dtype: ScaleDtype) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype) {
        (MetalDtype::F16, S::F16) => "rmsnorm_f16_s_f16_specialized",
        (MetalDtype::Bf16, S::F16) => "rmsnorm_bf16_s_f16_specialized",
        (MetalDtype::F16, S::Bf16) => "rmsnorm_f16_s_bf16_specialized",
        (MetalDtype::Bf16, S::Bf16) => "rmsnorm_bf16_s_bf16_specialized",
    }
}

/// As [`rmsnorm_kernel_static_name`] for `MetalStep::FusedAddRmsNorm`.
/// Symbol naming: `fused_add_rmsnorm_<T_act>_s_<T_scale>_specialized`,
/// matching the `INST_FUSED_ARN` instantiations in
/// `shaders/fused_add_rmsnorm.metal`.
fn fused_add_rmsnorm_kernel_static_name(p: &ModelFacts, scale_dtype: ScaleDtype) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype) {
        (MetalDtype::F16, S::F16) => "fused_add_rmsnorm_f16_s_f16_specialized",
        (MetalDtype::Bf16, S::F16) => "fused_add_rmsnorm_bf16_s_f16_specialized",
        (MetalDtype::F16, S::Bf16) => "fused_add_rmsnorm_f16_s_bf16_specialized",
        (MetalDtype::Bf16, S::Bf16) => "fused_add_rmsnorm_bf16_s_bf16_specialized",
    }
}

/// `MetalStep::RowProgram` symbol: the activation dtype and the norms' gain dtype. A one-row
/// bucket's is the one-row gemv; a multi-row bucket's the per-row variant (`gemv_normed_rows_*`),
/// one threadgroup per (row block, token).
fn normed_gemv_kernel_static_name(
    p: &ModelFacts,
    scale_dtype: ScaleDtype,
    bucket_m: super::ids::BucketM,
) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype, bucket_m.get() == 1) {
        (MetalDtype::F16, S::F16, true) => "gemv_normed_f16_s_f16",
        (MetalDtype::Bf16, S::F16, true) => "gemv_normed_bf16_s_f16",
        (MetalDtype::F16, S::Bf16, true) => "gemv_normed_f16_s_bf16",
        (MetalDtype::Bf16, S::Bf16, true) => "gemv_normed_bf16_s_bf16",
        (MetalDtype::F16, S::F16, false) => "gemv_normed_rows_f16_s_f16",
        (MetalDtype::Bf16, S::F16, false) => "gemv_normed_rows_bf16_s_f16",
        (MetalDtype::F16, S::Bf16, false) => "gemv_normed_rows_f16_s_bf16",
        (MetalDtype::Bf16, S::Bf16, false) => "gemv_normed_rows_bf16_s_bf16",
    }
}

fn row_program_kernel_static_name(p: &ModelFacts, scale_dtype: ScaleDtype) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype) {
        (MetalDtype::F16, S::F16) => "row_program_f16_s_f16",
        (MetalDtype::Bf16, S::F16) => "row_program_bf16_s_f16",
        (MetalDtype::F16, S::Bf16) => "row_program_f16_s_bf16",
        (MetalDtype::Bf16, S::Bf16) => "row_program_bf16_s_bf16",
    }
}

/// `MetalStep::NormAddScalarMul` symbol — the norm-THEN-add mirror
/// of `fused_add_rmsnorm_kernel_static_name`; same dtype enumeration,
/// same `fused_add_rmsnorm` library.
fn norm_add_scalar_mul_kernel_static_name(p: &ModelFacts, scale_dtype: ScaleDtype) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype) {
        (MetalDtype::F16, S::F16) => "norm_add_scalar_mul_f16_s_f16_specialized",
        (MetalDtype::Bf16, S::F16) => "norm_add_scalar_mul_bf16_s_f16_specialized",
        (MetalDtype::F16, S::Bf16) => "norm_add_scalar_mul_f16_s_bf16_specialized",
        (MetalDtype::Bf16, S::Bf16) => "norm_add_scalar_mul_bf16_s_bf16_specialized",
    }
}

/// `MetalStep::RopeAppendNormed` symbol — same dtype enumeration as
/// the rmsnorm/fused_add_rmsnorm families (T_scale = on-disk gain
/// dtype), `rope` library.
fn rope_append_normed_kernel_static_name(p: &ModelFacts, scale_dtype: ScaleDtype) -> &'static str {
    use ScaleDtype as S;
    match (p.act_dtype(), scale_dtype) {
        (MetalDtype::F16, S::F16) => "rope_append_normed_f16_s_f16_specialized",
        (MetalDtype::Bf16, S::F16) => "rope_append_normed_bf16_s_f16_specialized",
        (MetalDtype::F16, S::Bf16) => "rope_append_normed_f16_s_bf16_specialized",
        (MetalDtype::Bf16, S::Bf16) => "rope_append_normed_bf16_s_bf16_specialized",
    }
}

/// Format the kernel symbol name for an `AffineEmbed` lowering.
/// Matches the `DEFINE_AFFINE_EMBED_B{2,3,4,8}` macro invocations in
/// `shaders/quantized_dequantize.metal`
/// (`affine_embed_<dtype>_s_<scale_dtype>_gs_<gs>_b_<bits>`). bits=8 is
/// for MLX-native mixed/dynamic quant (OptiQ) 8-bit embeddings; bits=3
/// for GLM-4.5-Air-3bit's quantized embed; bits=2 for
/// gpt-oss-mlx-2Bit's quantized embed.
fn affine_embed_kernel_static_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: AffineGroupSize,
    bits: AffineBits,
) -> &'static str {
    let (group_size, bits) = (group_size.get(), bits.get());
    let (d, s) = (dequant_infix(dtype), scale_infix(scale_dtype));
    leak_symbol(format!("affine_embed_{d}_s_{s}_gs_{group_size}_b_{bits}"))
}

// ────────────────────────────────────────────────────────────────────
// Metal MoE lowering (`MetalStep::Moe`)
// ────────────────────────────────────────────────────────────────────

/// Per-bucket MoE scratch layout. Each region is 256-byte aligned
/// (Apple Silicon `MTLBuffer.offset` alignment for general buffer
/// bindings). Offsets are stamped into `Binding::MoeScratch` on the
/// emitted commands; the worker (§3a) allocates one shared
/// `moe_scratch` buffer of `total` bytes and binds at the offsets.
#[derive(Clone, Copy, Debug)]
struct MoeScratchLayout {
    router_logits: u32,
    sorted_full: u32,
    topk_inds: u32,
    topk_scores: u32,
    gate_out: u32,
    up_out: u32,
    down_out: u32,
    // Grouped-GEMM prefill regions (all 0 when `grouped == false` — then
    // the layout is byte-identical to the matvec path). `mpad_max` =
    // bucket_m*top_k + (BM-1)*num_experts is the static padded-row bound.
    grp_count: u32,       // [num_experts] u32   histogram
    grp_offset: u32,      // [num_experts] u32   padded exclusive-scan
    grp_total: u32,       // [1] u32             actual padded row count
    grp_fill: u32,        // [num_experts] u32   scatter running counters
    grp_pos: u32,         // [bucket_m*top_k] u32  pair → padded row
    grp_indices_pad: u32, // [mpad_max] u32      per-row expert (sentinel-filled)
    grp_x_pad: u32,       // [mpad_max, hidden]  gathered expert input
    grp_gate_pad: u32,    // [mpad_max, moe_inter] (act reuses this in place)
    grp_up_pad: u32,      // [mpad_max, moe_inter]
    grp_down_pad: u32,    // [mpad_max, hidden]
    mpad_max: u32,
    total: u32,
}

fn align_256(n: u32) -> u32 {
    (n + 255) & !255
}

/// A column slice of a wider activation row — Mamba-2's `xBC` / `dt` within its in-projection
/// row: the row's stride and the slice's first column, as a recurrent kernel's optional
/// `(stride, offset)` constant pair at `slot`, `slot + 1`.
#[derive(Clone, Copy, Debug)]
struct ColumnSlice {
    stride: u32,
    offset: u32,
}

impl ColumnSlice {
    fn constants(self, slot: u16) -> [ConstantValue; 2] {
        [
            ConstantValue::uint(slot, self.stride),
            ConstantValue::uint(slot + 1, self.offset),
        ]
    }
}

/// What a recurrent mixer's conv reads: its input rows, its conv weight, and — `sliced` — the
/// column slice of a wider row it convolves with that slice's bias.
struct ConvReads {
    input: Binding,
    conv_w: Binding,
    sliced: Option<(ColumnSlice, Binding)>,
}

/// A recurrent mixer's causal depthwise conv1d (+SiLU), varlen + stateful (`gdn_conv1d_varlen`),
/// into the f32 scratch `conv_out`: over GDN's qkv rows, or over the `xBC` column slice of
/// Mamba-2's in-projection rows with its conv bias (`sliced`). One thread a (sequence, channel,
/// [`GdnConvBlock`](super::ids::GdnConvBlock)-token block) — grid (num_seqs[set via set_axis=X], ceil(conv_dim/tg_y),
/// ceil(bucket_m/block) [scaled by num_tokens]; blocks past a sequence's end early out).
fn recurrent_conv(
    p: &ModelFacts,
    g: scratchy_state_decoder_gdn::geometry::Gdn,
    reads: ConvReads,
    layer: super::ids::LayerId,
    conv_out: u32,
    bucket_m: u32,
) -> Result<LoweredCommand, LoweringError> {
    let ConvReads {
        input,
        conv_w,
        sliced,
    } = reads;
    use crate::tape::ids::BucketM;
    use crate::tape::lowered::{MScaleAxis, MScaling};
    let runtime = |kind, binding_index| Binding::Runtime {
        kind,
        binding_index,
    };
    let conv_dim = g.conv_dim().get() as u32;
    let mut constants = vec![
        ConstantValue::uint(0, conv_dim),
        ConstantValue::uint(1, g.conv_kernel().get()),
        ConstantValue::uint(5, kernel_drafts(p)),
    ];
    let mut bindings = vec![
        Binding::MoeScratch {
            binding_index: 0,
            byte_offset: conv_out,
        },
        input,
        conv_w,
        runtime(RuntimeBindingKind::GdnConvState { layer }, 3),
        runtime(RuntimeBindingKind::CuSeqlensQ, 4),
        runtime(RuntimeBindingKind::GdnStateIndices, 5),
        runtime(RuntimeBindingKind::GdnIsFresh, 6),
    ];
    // A model that drafts checkpoints its verify rows in their sequences' draft lanes.
    if p.spec_drafts().is_some() {
        bindings.push(runtime(RuntimeBindingKind::GdnConvLanes { layer }, 8));
    }
    // The no-race contract is the block's type (`GdnConvBlock::covering`).
    let (kernel, drafts) = (g.conv_kernel().get(), kernel_drafts(p));
    let block = super::ids::GdnConvBlock::covering(kernel, drafts)
        .ok_or(LoweringError::GdnConvBlockShort { kernel, drafts })?;
    if let Some((slice, bias)) = sliced {
        constants.extend(slice.constants(2));
        constants.push(ConstantValue::boolean(4, true));
        bindings.push(bias);
    }
    constants.push(ConstantValue::uint(6, block.get()));
    let tg_y = conv_dim.clamp(1, THREADS_PER_GROUP);
    Ok(LoweredCommand {
        kernel: KernelId::GatedDeltaNet,
        library: "gdn_conv1d_varlen",
        function: gdn_conv1d_varlen_static_name(dequant_dtype_for(p)),
        constants: baked(constants),
        dispatch: DispatchShape {
            threadgroups: (1, conv_dim.div_ceil(tg_y), bucket_m.div_ceil(block.get())),
            threads_per_threadgroup: (1, tg_y, 1),
            // Z scales with the step's tokens (one layer per block of them, always at
            // least any one sequence's blocks — blocks past a sequence's end early out); set_axis
            // SETS X = num_seqs.
            m_scaling: Some(MScaling {
                axis: MScaleAxis::Z,
                bucket_m: BucketM::new(bucket_m),
                set_axis: Some(crate::tape::lowered::SetAxis::Seqs(MScaleAxis::X)),
            }),
        },
        bindings: baked(bindings),
    })
}

/// The scans' constant slot of the drafts each sequence of a verify step carries
/// (`GDN_SCAN_DRAFTS`): what a plain step's kernels, which keep no draft state, do not take.
const GDN_SCAN_DRAFTS_SLOT: u16 = 8;

/// The simd scan's constant slot that says the pipelined scan runs every plain sequence of more
/// than one row (`GDN_SCAN_PLAIN_ROWS_PIPELINED`): set on a geometry the pipelined scan covers.
const GDN_SCAN_PLAIN_ROWS_PIPELINED_SLOT: u16 = 9;

/// The pipelined scan's constant slots of its block (`GDN_PIPE_TB`) and of its twin beside the
/// simd scan (`GDN_PIPE_BESIDE_SIMD`), which takes only plain sequences of more than one row:
/// past the simd scan's, whose slots below its drafts it shares.
const GDN_PIPE_TB_SLOT: u16 = 10;
const GDN_PIPE_BESIDE_SIMD_SLOT: u16 = 11;

/// How a recurrent mixer's scan gates and updates its state: GDN's gated delta rule, its gate
/// inputs `a` / `b` their own `[T, heads]` activations; Mamba-2's selective scan, `dt` a column
/// slice of its in-projection row `zx`, with the `D` skip.
#[derive(Clone, Copy, Debug)]
enum ScanForm {
    DeltaRule { a: u32, b: u32 },
    Selective { zx: u32, dt: ColumnSlice },
}

/// A recurrent mixer's gating and scan of the f32 scratch `conv_out` into the f32 scratch `o`,
/// over the pool's ssm state. head_k a multiple of 32 (and head_v of 4): one command, mlx-lm's
/// simdgroup-per-value-dim mapping (`gdn_scan_simd`, the gating inline). The mapping is
/// sequence-serial either way, but a simdgroup's 32 lanes split head_k (dots via `simd_sum`)
/// where `gdn_scan_varlen`'s CUDA-faithful mapping runs serial head_k loops per token in ONE
/// thread — measured 505 ms of a 788 ms Qwen3.6-35B 2048-token prefill forward (64%,
/// ~8 µs/token/layer) on the per-thread kernel. Other geometries: the gating into `g` / `beta`
/// (1-D over `[num_tokens · heads]`, scaling X), then the per-thread scan, always its `_f32`
/// instantiation (all its I/O is f32 scratch). Both scans: grid Z = num_seqs.
fn recurrent_scan(
    p: &ModelFacts,
    g: scratchy_state_decoder_gdn::geometry::Gdn,
    form: ScanForm,
    bucket_m: u32,
    (ix, layer): (SourceIx, super::ids::LayerId),
    layout: GdnScratchLayout,
) -> Vec<LoweredCommand> {
    use crate::tape::ids::BucketM;
    use crate::tape::lowered::{MScaleAxis, MScaling};
    let (nk, nv) = (g.k_heads().get(), g.v_heads().get());
    let (hk, hv) = (g.k_dim().get(), g.v_dim().get());
    let dtype = dequant_dtype_for(p);
    let (a, b, dt) = match form {
        ScanForm::DeltaRule { a, b } => (a, b, None),
        ScanForm::Selective { zx, dt } => (zx, zx, Some(dt)),
    };
    let weight = |which, binding_index| source(ix, which, layer, binding_index);
    let arena = |slot, binding_index| Binding::ArenaSlot {
        slot,
        binding_index,
    };
    let scratch = |binding_index, byte_offset| Binding::MoeScratch {
        binding_index,
        byte_offset,
    };
    let runtime = |kind, binding_index| Binding::Runtime {
        kind,
        binding_index,
    };
    // The selective scan's flag; its scale is unread.
    let mut scan_constants = vec![
        ConstantValue::uint(0, nk),
        ConstantValue::uint(1, nv),
        ConstantValue::uint(2, hk),
        ConstantValue::uint(3, hv),
        ConstantValue::float(4, (hk as f32).powf(-0.5)),
        ConstantValue::uint(GDN_SCAN_DRAFTS_SLOT, kernel_drafts(p)),
    ];
    scan_constants.extend(dt.map(|_| ConstantValue::boolean(5, true)));
    let state = [
        runtime(RuntimeBindingKind::GdnSsmState { layer }, 4),
        runtime(RuntimeBindingKind::CuSeqlensQ, 5),
        runtime(RuntimeBindingKind::GdnStateIndices, 6),
        runtime(RuntimeBindingKind::GdnIsFresh, 7),
    ];
    let seqs = Some(MScaling {
        axis: MScaleAxis::Z,
        bucket_m: BucketM::new(1),
        set_axis: Some(crate::tape::lowered::SetAxis::Seqs(MScaleAxis::Z)),
    });
    // `inputs` at 2 and 3, the ssm state at 4..=7, then `tail`, then (selective) `D` at `skip`,
    // then — a model that drafts — the draft lanes' records at `skip + 1`.
    let scan = |function,
                constants,
                inputs: [Binding; 2],
                tail: &[Binding],
                skip: u8,
                dispatch: (_, _)| {
        let mut bindings = vec![scratch(0, layout.o), scratch(1, layout.conv_out)];
        bindings.extend(inputs.into_iter().chain(state).chain(tail.iter().copied()));
        bindings.extend(dt.map(|_| weight(WeightTensor::GdnSkip, skip)));
        if p.spec_drafts().is_some() {
            bindings.push(runtime(RuntimeBindingKind::GdnSsmLanes { layer }, skip + 1));
        }
        LoweredCommand {
            kernel: KernelId::GatedDeltaNet,
            library: "gdn_scan_varlen",
            function,
            constants: baked(constants),
            dispatch: DispatchShape {
                threadgroups: dispatch.0,
                threads_per_threadgroup: dispatch.1,
                m_scaling: seqs,
            },
            bindings: baked(bindings),
        }
    };
    if hk.is_multiple_of(32) && hv.is_multiple_of(4) {
        scan_constants.extend(dt.into_iter().flat_map(|dt| dt.constants(6)));
        let gating = [
            weight(WeightTensor::GdnALog, 8),
            weight(WeightTensor::GdnDtBias, 9),
        ];
        let function = gdn_scan_simd_static_name(dtype);
        let dispatch = ((1, nv * hv / 4, 1), (32, 4, 1));
        let inputs = [arena(a, 2), arena(b, 3)];
        return vec![scan(
            function,
            scan_constants,
            inputs,
            &gating,
            10,
            dispatch,
        )];
    }
    let mut gating_constants = vec![
        ConstantValue::uint(0, bucket_m * nv),
        ConstantValue::uint(1, nv),
    ];
    if let Some(dt) = dt {
        gating_constants.push(ConstantValue::boolean(2, true));
        gating_constants.extend(dt.constants(3));
    }
    let gating = LoweredCommand {
        kernel: KernelId::GatedDeltaNet,
        library: "gdn_gating",
        function: gdn_gating_static_name(dtype),
        constants: baked(gating_constants),
        dispatch: {
            let mut d = DispatchShape::dispatch_1d(bucket_m * nv, THREADS_PER_GROUP);
            d.m_scaling = Some(MScaling {
                axis: MScaleAxis::X,
                bucket_m: BucketM::new(bucket_m),
                set_axis: None,
            });
            d
        },
        bindings: baked(vec![
            scratch(0, layout.g),
            scratch(1, layout.beta),
            arena(a, 2),
            arena(b, 3),
            weight(WeightTensor::GdnALog, 4),
            weight(WeightTensor::GdnDtBias, 5),
        ]),
    };
    let inputs = [scratch(2, layout.g), scratch(3, layout.beta)];
    let tgx = hv.clamp(1, THREADS_PER_GROUP);
    let dispatch = ((hv.div_ceil(tgx), nv, 1), (tgx, 1, 1));
    vec![
        gating,
        scan(
            "gdn_scan_varlen_f32",
            scan_constants,
            inputs,
            &[],
            8,
            dispatch,
        ),
    ]
}

/// The simdgroup form's rows a threadgroup: the simdgroups a 128-thread covering threadgroup
/// holds, and the divisor that keeps the X-axis `m_scaling` exact (see [`recurrent_norm`]).
const NORM_ROWS_PER_TG: u32 = 4;

/// A recurrent mixer's gated RMSNorm (`gdn_rms_norm_gated`) of the f32 scratch `o` into the
/// model-dtype `out` (bindings `[out, z, weight]`): rows of `width` (`per_token` a token), one threadgroup a row of the power
/// of two covering `width` (any power of two ≥ width sums in the same order); scales X. GDN
/// norms per value head after the gate; Mamba-2 (`z_stride` = its in-projection row, `z` that
/// row's leading columns) gates first and norms per group, its weight spanning the row.
///
/// A `width` that is a power of two in [32, 256] dispatches the simdgroup form
/// (`gdn_rms_norm_gated_simd`, bit-identical — see the shader): one simdgroup a row,
/// `width / 32` strided elements a lane, `rows_per_tg` rows a threadgroup. Four rows a
/// threadgroup when `per_token` is a multiple of four, so the X-axis `m_scaling` (which scales
/// the baked baseline by `ceil(baseline · n / bucket_m)`) covers exactly the live rows: the
/// baseline `rows / 4` is exact, and `per_token · n` stays divisible by four. Otherwise one row
/// a threadgroup — the baseline is the row count itself, exact as before. Anything else (a
/// non-power-of-two width, or one outside [32, 256]) keeps the threadgroup form and its
/// covering dispatch.
fn recurrent_norm(
    p: &ModelFacts,
    (width, per_token): (u32, u32),
    bucket_m: u32,
    [out, z, norm_w]: [Binding; 3],
    o: u32,
    z_stride: Option<u32>,
) -> LoweredCommand {
    use crate::tape::ids::BucketM;
    use crate::tape::lowered::{MScaleAxis, MScaling};
    let rows = bucket_m * per_token;
    let mut constants = vec![
        ConstantValue::uint(0, width),
        ConstantValue::uint(1, rows),
        ConstantValue::float(2, p.eps().get()),
    ];
    if let Some(stride) = z_stride {
        constants.extend([
            ConstantValue::uint(3, stride),
            ConstantValue::uint(4, per_token),
            ConstantValue::boolean(5, true),
        ]);
    }
    // The simdgroup form's eligibility and rows-a-threadgroup, as one decision
    // the shader's layout contract rests on (see the doc above). The width's
    // bound is the covering threadgroup's own size cap: past it the form's
    // bit-identity argument has no covering dispatch to be identical to.
    let simd_form = width.is_power_of_two() && (32..=THREADS_PER_GROUP).contains(&width);
    let rows_per_tg = if simd_form && per_token % NORM_ROWS_PER_TG == 0 {
        NORM_ROWS_PER_TG
    } else {
        1
    };
    let (function, threadgroups_x, threads_x) = if simd_form {
        constants.push(ConstantValue::uint(6, rows_per_tg));
        (
            gdn_rms_norm_gated_simd_static_name(dequant_dtype_for(p)),
            rows / rows_per_tg,
            32 * rows_per_tg,
        )
    } else {
        (
            gdn_rms_norm_gated_static_name(dequant_dtype_for(p)),
            rows,
            width.next_power_of_two().min(THREADS_PER_GROUP),
        )
    };
    LoweredCommand {
        kernel: KernelId::GatedDeltaNet,
        library: "gdn_rms_norm_gated",
        function,
        constants: baked(constants),
        dispatch: DispatchShape {
            threadgroups: (threadgroups_x, 1, 1),
            threads_per_threadgroup: (threads_x, 1, 1),
            m_scaling: Some(MScaling {
                axis: MScaleAxis::X,
                bucket_m: BucketM::new(bucket_m),
                set_axis: None,
            }),
        },
        bindings: baked(vec![
            out,
            Binding::MoeScratch {
                binding_index: 1,
                byte_offset: o,
            },
            z,
            norm_w,
        ]),
    }
}

/// Per-bucket Gated-DeltaNet scratch layout. The four GDN sub-commands
/// pass f32 intermediates between each other through the bucket's
/// shared `moe_scratch` buffer (reused as generic op-scratch — a GDN
/// layer and a MoE layer never run concurrently in the serialized
/// tape, so the single buffer, sized to the max of both layouts, is
/// safe). conv_out / g / beta / o are all f32; the final `core` lands
/// in the model-dtype arena `out_slot`, not here. Regions are
/// 256-byte aligned (Apple Silicon `MTLBuffer.offset` alignment).
#[derive(Clone, Copy, Debug)]
struct GdnScratchLayout {
    conv_out: u32, // [bucket_m, conv_dim] f32  (conv1d out → scan in)
    g: u32,        // [bucket_m, nv]       f32  (gating out → scan in)
    beta: u32,     // [bucket_m, nv]       f32  (gating out → scan in)
    o: u32,        // [bucket_m, value_dim] f32 (scan out → rms in)
    total: u32,
}

impl GdnScratchLayout {
    fn compute(bucket_m: u32, conv_dim: u32, nv: u32, value_dim: u32) -> Self {
        const F32: u32 = 4;
        let mut off = 0u32;
        let conv_out = off;
        off = align_256(off + bucket_m * conv_dim * F32);
        let g = off;
        off = align_256(off + bucket_m * nv * F32);
        let beta = off;
        off = align_256(off + bucket_m * nv * F32);
        let o = off;
        off = align_256(off + bucket_m * value_dim * F32);
        Self {
            conv_out,
            g,
            beta,
            o,
            total: off,
        }
    }
}

impl MoeScratchLayout {
    fn compute(
        bucket_m: u32,
        num_experts: u32,
        top_k: u32,
        moe_inter: u32,
        hidden: u32,
        elem_size: u32,
        pad: Option<u32>,
    ) -> Self {
        let mut off = 0u32;
        let router_logits = off;
        off = align_256(off + bucket_m * num_experts * elem_size);
        let sorted_full = off;
        off = align_256(off + bucket_m * num_experts * 4);
        let topk_inds = off;
        off = align_256(off + bucket_m * top_k * 4);
        let topk_scores = off;
        off = align_256(off + bucket_m * top_k * elem_size);
        let gate_out = off;
        off = align_256(off + bucket_m * top_k * moe_inter * elem_size);
        let up_out = off;
        off = align_256(off + bucket_m * top_k * moe_inter * elem_size);
        let down_out = off;
        off = align_256(off + bucket_m * top_k * hidden * elem_size);
        // Sorted regions (only when the bake sorts). `pad` rounds each
        // expert's run up: 64 = the NAX m-tile of the grouped GEMMs (also
        // a multiple of the steel BM=32); 1 = no padding, the layout the
        // gathered matvecs read sorted.
        let mpad_max = match pad {
            Some(pad) => bucket_m * top_k + (pad - 1) * num_experts,
            None => 0,
        };
        let mut grp = [0u32; 10];
        if pad.is_some() {
            let sizes = [
                num_experts * 4,                  // count
                num_experts * 4,                  // offset
                4,                                // total
                num_experts * 4,                  // fill
                bucket_m * top_k * 4,             // pos
                mpad_max * 4,                     // indices_pad
                mpad_max * hidden * elem_size,    // x_pad
                mpad_max * moe_inter * elem_size, // gate_pad
                mpad_max * moe_inter * elem_size, // up_pad
                mpad_max * hidden * elem_size,    // down_pad
            ];
            for i in 0..10 {
                grp[i] = off;
                off = align_256(off + sizes[i]);
            }
        }
        Self {
            router_logits,
            sorted_full,
            topk_inds,
            topk_scores,
            gate_out,
            up_out,
            down_out,
            grp_count: grp[0],
            grp_offset: grp[1],
            grp_total: grp[2],
            grp_fill: grp[3],
            grp_pos: grp[4],
            grp_indices_pad: grp[5],
            grp_x_pad: grp[6],
            grp_gate_pad: grp[7],
            grp_up_pad: grp[8],
            grp_down_pad: grp[9],
            mpad_max,
            total: off,
        }
    }
}

fn softmax_precise_symbol(p: &ModelFacts) -> &'static str {
    match p.act_dtype() {
        MetalDtype::F16 => "block_softmax_precise_float16",
        MetalDtype::Bf16 => "block_softmax_precise_bfloat16",
    }
}

fn take_along_axis_symbol(p: &ModelFacts) -> &'static str {
    match p.act_dtype() {
        MetalDtype::F16 => "take_along_axis_2d_contig_float16",
        MetalDtype::Bf16 => "take_along_axis_2d_contig_bfloat16",
    }
}

fn moe_weighted_sum_symbol(p: &ModelFacts) -> &'static str {
    match p.act_dtype() {
        MetalDtype::F16 => "moe_weighted_sum_float16",
        MetalDtype::Bf16 => "moe_weighted_sum_bfloat16",
    }
}

/// `c_arg_block_sort_<dtype>_uint32_bn<bn>_tn4` symbol picker for
/// MoE router argsort. `bn=32` (N_PER_BLOCK=128) covers Mixtral E=8,
/// Qwen2-MoE E=60, Qwen3-MoE E=128; Qwen3.5-MoE E=256 needs the
/// `bn=64` (N_PER_BLOCK=256) instantiation. The router input is
/// router-probs (Qwen) or router-logits (Mixtral), both in
/// p.act_dtype().
fn argpartition_symbol(p: &ModelFacts, num_experts: u32) -> &'static str {
    match (p.act_dtype(), num_experts > 128) {
        (MetalDtype::F16, false) => "c_arg_block_sort_float16_uint32_bn32_tn4",
        (MetalDtype::Bf16, false) => "c_arg_block_sort_bfloat16_uint32_bn32_tn4",
        (MetalDtype::F16, true) => "c_arg_block_sort_float16_uint32_bn64_tn4",
        (MetalDtype::Bf16, true) => "c_arg_block_sort_bfloat16_uint32_bn64_tn4",
    }
}

/// The routing kernel over `num_experts`: the argsort's dtype and threadgroup.
fn moe_route_symbol(p: &ModelFacts, num_experts: u32) -> &'static str {
    match (p.act_dtype(), num_experts > 128) {
        (MetalDtype::F16, false) => "moe_route_float16_bn32",
        (MetalDtype::Bf16, false) => "moe_route_bfloat16_bn32",
        (MetalDtype::F16, true) => "moe_route_float16_bn64",
        (MetalDtype::Bf16, true) => "moe_route_bfloat16_bn64",
    }
}

/// Memoize + leak a formatted kernel symbol as `&'static str` (the type
/// `LoweredCommand.function` requires). Distinct names are bounded by the
/// (dtype, scale, gs, bits, …) cross-product, so the leak is a handful of
/// small strings per process — the same convention as
/// `quantized::qmv_kernel_static_name`.
fn leak_symbol(name: String) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("leak_symbol cache poisoned");
    if let Some(&v) = guard.get(&name) {
        return v;
    }
    let leaked: &'static str = Box::leak(name.clone().into_boxed_str());
    guard.insert(name, leaked);
    leaked
}

fn dequant_infix(d: DequantDtype) -> &'static str {
    match d {
        DequantDtype::F16 => "f16",
        DequantDtype::Bf16 => "bf16",
    }
}

fn scale_infix(s: ScaleDtype) -> &'static str {
    match s {
        ScaleDtype::F16 => "f16",
        ScaleDtype::Bf16 => "bf16",
    }
}

/// The gather-matvec kernels of `quantized_qmv.metal`, by what each computes past its matvecs.
#[derive(Clone, Copy)]
enum GatherQmv {
    Plain,
    GateUpAct,
    DownCombine,
}

/// The gather-matvec kernel over experts stored `format` at `bits` in groups of `group_size`:
/// its MLX mode (`CodesFormat::mode`) is the symbol's stem — `affine_gather_qmv…`,
/// `mxfp4_gather_qmv…` — and `scale_dtype` the model's (an MXFP4 kernel's folded norm gain; its
/// own scales are E8M0 bytes).
fn gather_qmv_kernel(
    kernel: GatherQmv,
    n_out: u32,
    k_in: u32,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    (format, group_size, bits): (CodesFormat, AffineGroupSize, AffineBits),
) -> (KernelId, &'static str) {
    let (group_size, bits) = (group_size.get(), bits.get());
    // MLX-native mixed/dynamic quant (OptiQ) ships 8-bit experts on the
    // sensitive edge layers; the `_b_{bits}` suffix selects the matching
    // gather-qmv monomorphization.
    let fast = crate::tape::quantized::qmv_fast_covers(n_out, k_in);
    let (id, name) = match kernel {
        GatherQmv::Plain if fast => (KernelId::AffineGatherQmvFast, "gather_qmv"),
        GatherQmv::Plain => (KernelId::AffineGatherQmv, "gather_qmv"),
        GatherQmv::GateUpAct => (KernelId::MoeGateUpAct, "gather_qmv_gated"),
        GatherQmv::DownCombine => (KernelId::MoeDownCombine, "gather_qmv_combine"),
    };
    let fast = if fast { "_fast" } else { "" };
    let (d, s) = (dequant_infix(dtype), scale_infix(scale_dtype));
    let mode = format.mode();
    let symbol = format!("{mode}_{name}{fast}_{d}_s_{s}_gs_{group_size}_b_{bits}");
    (id, leak_symbol(symbol))
}

/// Symbol for the MoE grouped expert GEMM (`affine_gather_qmm_t_kernel`,
/// quantized_qmm.metallib). Gemma4 ships f16 scales; bf16/f16 activation.
///
/// `compute_dtype` is the Apple7 (M1) fast-path seam, mirroring
/// [`crate::tape::quantized::qmm_t_kernel_static_name_with_compute`]: when it
/// differs from `dtype` the symbol is the `_c_f16_` mixed-compute
/// instantiation — the kernel reads bf16 `x` / writes bf16 `y` but runs its
/// threadgroup tiles and simdgroup MMA in f16 (~1.7× faster than the
/// emulated bf16 MMA). Mixed-compute is instantiated for bits=4 only (the
/// W loader is nibble-specialized); any other width or combo falls back to
/// the same-compute symbol, so a mis-dispatch is structurally impossible.
///
/// The experts' storage `format` names the family — its MLX mode the stem
/// (`affine_gather_qmm_t…`, `mxfp4_gather_qmm_t…`), its scale the `_s_` infix
/// ([`crate::quantized::codes_scale_infix`]).
fn gather_qmm_t_symbol(
    dtype: DequantDtype,
    compute_dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    (format, group_size, bits): (CodesFormat, AffineGroupSize, AffineBits),
    aligned_n: bool,
) -> &'static str {
    let (group_size, bits) = (group_size.get(), bits.get());
    let (d, s) = (
        dequant_infix(dtype),
        crate::quantized::codes_scale_infix(format, scale_dtype),
    );
    let mode = format.mode();
    let aln = if aligned_n { "true" } else { "false" };
    if bits == 4
        && matches!(
            (dtype, compute_dtype),
            (DequantDtype::Bf16, DequantDtype::F16)
        )
    {
        return leak_symbol(format!(
            "{mode}_gather_qmm_t_{d}_c_f16_s_{s}_gs_{group_size}_b_4_alN_{aln}_batch_0"
        ));
    }
    leak_symbol(format!(
        "{mode}_gather_qmm_t_{d}_s_{s}_gs_{group_size}_b_{bits}_alN_{aln}_batch_0"
    ))
}

/// The grouped expert GEMM on NAX for experts stored `format` under `dequant`, when one is
/// instantiated at their group ([`super::kernel_constants::NaxLoader::takes`]) — the aligned-N
/// variant only: NAX is
/// dispatched only when N % 64 == 0.
fn gather_qmm_t_nax_symbol(
    dequant: NaxDequant,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    (format, group_size, bits): (CodesFormat, AffineGroupSize, AffineBits),
) -> Option<&'static str> {
    let (group_size, bits) = (group_size.get(), bits.get());
    MetalCodes::of(format).nax.takes(group_size).then(|| {
        let (d, s) = (
            dequant_infix(dtype),
            crate::quantized::codes_scale_infix(format, scale_dtype),
        );
        let (mode, stem) = (format.mode(), dequant.symbol_stem());
        leak_symbol(format!(
            "{mode}_gather_{stem}_{d}_s_{s}_gs_{group_size}_b_{bits}_alN_true_batch_0"
        ))
    })
}

/// Symbol for `moe_group_scatter_<dtype>` (moe_group.metallib).
fn moe_group_scatter_symbol(dtype: MetalDtype) -> &'static str {
    match dtype {
        MetalDtype::F16 => "moe_group_scatter_float16",
        MetalDtype::Bf16 => "moe_group_scatter_bfloat16",
    }
}

/// Build a `LoweredCommand` for one of the new MoE kernels with the
/// usual fields filled in. Callers populate `bindings` + `dispatch` +
/// `constants` then pass through.
fn make_moe_command(
    kernel: KernelId,
    library: &'static str,
    function: &'static str,
    constants: Vec<ConstantValue>,
    dispatch: DispatchShape,
    bindings: Vec<Binding>,
) -> LoweredCommand {
    LoweredCommand {
        kernel,
        library,
        function,
        constants: baked(constants),
        dispatch,
        bindings: baked(bindings),
    }
}

/// The bake a MoE step lowers at.
#[derive(Clone, Copy)]
struct MoeBake {
    bucket_m: u32,
    /// The fewest rows a request this bucket runs holds ([`BakePoint::fewest_rows`]).
    fewest_rows: std::num::NonZeroU32,
    layer_offset: u32,
    /// M5 matrix accelerator: a grouped projection takes the NAX GEMM (the dominant prefill
    /// lever; the steel grouped GEMM is ~5-10x slower per call).
    is_nax: bool,
    /// M1 fast-path: this target's bf16 simdgroup MMA is software emulation
    /// ([`crate::tape::targets::bf16_simdgroup_is_slow_path`] — Apple7 only), so a
    /// bf16 model's grouped expert GEMMs run `T_compute=F16` — the same flip
    /// the qmm_t lowering applies to its Standard kernel, extended to the
    /// MoE twin that dominates MoE prefill. b4 only; the lowering gates it.
    f16_compute: bool,
    /// How this target stores the experts' codes.
    codes: super::kernel_constants::AffineCodesTarget,
}

/// Whether a grouped bake's expert GEMMs run W4A8 on the matrix unit's int8 lane: the experts'
/// codes are stored offset-8 and the shapes fit its tiles. Every expert's run starts on a 64-row
/// boundary, so each 32-row tile is one expert's. A function of the block and the bake only, so
/// every step of the block agrees.
fn moe_w4a8(b: &MoeBlock, at: MoeBake, s: &MoeScratch) -> bool {
    let (hidden, inter) = (b.hidden.get(), b.inter.get());
    // The codes as the format's W4A8 GEMM reads them (`MetalCodes::w4a8`).
    let codes = b.quant.codes;
    let reads = match MetalCodes::of(codes.format()).w4a8 {
        super::kernel_constants::W4a8Weights::Int4Offset8 => {
            b.quant.widths.uniform().is_some_and(|w| {
                at.codes.for_codes(codes.format(), w.get())
                    == super::kernel_constants::AffineCodes::Offset8
            }) && super::ids::NaxGroupSize::new(codes.group()).is_some()
        }
        // While the bucket's shortest prompt averages under one tile of the bf16 GEMM an expert,
        // which then streams weights it barely multiplies (`W4a8Weights::StagedE2m1`).
        super::kernel_constants::W4a8Weights::StagedE2m1 => {
            b.quant.widths.uniform().is_some()
                && at.fewest_rows.get() * b.top_k.get()
                    < crate::quantized::NAX_QMM_TILE * b.experts.get()
        }
    };
    s.grouping == MoeGrouping::Grouped
        && at.is_nax
        && reads
        && hidden.is_multiple_of(64.max(W4A8_GROUPED_TILE.cols()))
        && inter.is_multiple_of(64.max(W4A8_GROUPED_TILE.cols()))
        && s.l.mpad_max.is_multiple_of(W4A8_TILE_ROWS)
}

/// How a MoE block's bake lays its expert-GEMM rows out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MoeGrouping {
    /// Pure gathered: pair rows in token order, no sort — the projections read the token rows.
    Gathered,
    /// Sorted gathered: the `moe_group` sort at padding 1 — same-expert pairs adjacent, so the
    /// gathered matvecs' repeat slab reads hit cache; `mpad_max` = pairs, the step's live ones
    /// first.
    Sorted,
    /// Grouped: the sort at padding 64 — each 64-row output tile is one expert's, for the
    /// batched per-expert GEMMs.
    Grouped,
}

impl MoeGrouping {
    /// The multiple each expert's sorted run is padded to: 1 (none) when the gathered matvecs
    /// read the rows, 64 = the NAX m-tile of the grouped GEMMs.
    fn pad(self) -> Option<u32> {
        match self {
            Self::Gathered => None,
            Self::Sorted => Some(1),
            Self::Grouped => Some(64),
        }
    }

    /// What the sort's init fills the dead rows of `indices_pad` with: the grouped GEMMs skip a
    /// tile whose expert is out of range; the gathered matvecs have no such guard, so a sorted
    /// bake points them at expert 0 — garbage compute on rows nothing reads back.
    fn sentinel(self, experts: u32) -> u32 {
        match self {
            Self::Gathered => 0,
            Self::Sorted => 0,
            Self::Grouped => experts,
        }
    }
}

/// A MoE block's scratch at one bake: the layout, the router pre-norm's region past it, and how
/// the experts group (see [`MoeGrouping`]) — the declared `op_abi::METAL_GROUPED_EXPERTS` at a
/// bucket the grouping's pair thresholds admit.
struct MoeScratch {
    l: MoeScratchLayout,
    router_normed: u32,
    grouping: MoeGrouping,
}

impl MoeScratch {
    fn of(b: &MoeBlock, bucket_m: u32, p: &ModelFacts, moe_scratch_bytes: &mut u32) -> Self {
        let elem = elem_size_bytes(dequant_dtype_for(p));
        let groups = crate::op_abi::METAL_GROUPED_EXPERTS.contains(&b.bundle);
        // `bucket_m*top_k` counts token–expert pairs; under 64 nothing sorts (mlx-lm's floor).
        // Grouped from 4 per expert (mlx's gate): the batched per-expert GEMM's 64-row tiles are
        // full enough to win — the prefill-speed path; thinner, each expert's padding outweighs its
        // rows (Qwen3.6's 256 experts at bucket 64, 2 per expert: a short prompt 7.5% slower).
        // Sorted at 0.5–1 per expert: the per-pair matvecs stay, sorted by expert so an expert two
        // rows pick is read once from DRAM (Gemma-4 at bucket 8 × top-8: ~52 distinct experts hold
        // 64 pairs, a quarter of the slab reads repeats — 17% of the base-M5 conc-8 step). Anything
        // else gathers. Either runs the step's live pairs alone.
        use crate::op_abi::{
            METAL_DECODE_GROUPED_ROWS, METAL_GROUPED_PAIRS_PER_EXPERT, METAL_LANE_VERIFY_ROWS,
            METAL_SORTED_PAIRS, METAL_SORTED_PAIRS_PER_EXPERT,
        };
        let pairs = bucket_m * b.top_k.get();
        let per_expert = pairs as f32 / b.experts.get() as f32;
        // A lane's verify sorts on every bank (Splash's decode plan); the 2-4-lane verifies wider
        // buckets carry are only a block drafter's target's (`draft_capture_slots`), so only its
        // bake sorts there: another model keeps its own ladder at those buckets.
        let lanes = if p.capture_slots().is_some() {
            METAL_LANE_VERIFY_ROWS..=METAL_DECODE_GROUPED_ROWS
        } else {
            METAL_LANE_VERIFY_ROWS..=METAL_LANE_VERIFY_ROWS
        };
        let grouping = match groups && pairs >= METAL_SORTED_PAIRS {
            // A verify of one to four lanes, Splash's decode plan, groups every route by expert.
            true if lanes.contains(&bucket_m) => MoeGrouping::Sorted,
            true if per_expert >= METAL_GROUPED_PAIRS_PER_EXPERT => MoeGrouping::Grouped,
            true if METAL_SORTED_PAIRS_PER_EXPERT.contains(&per_expert) => MoeGrouping::Sorted,
            _ => MoeGrouping::Gathered,
        };
        let (e, k, i, h) = (
            b.experts.get(),
            b.top_k.get(),
            b.inter.get(),
            b.hidden.get(),
        );
        let l = MoeScratchLayout::compute(bucket_m, e, k, i, h, elem, grouping.pad());
        let router_normed = align_256(l.total);
        let total = match b.input {
            RouterInput::PreNormed => {
                align_256(router_normed + bucket_m * b.router_in.get() * elem)
            }
            RouterInput::Raw => l.total,
        };
        *moe_scratch_bytes = (*moe_scratch_bytes).max(total);
        Self {
            l,
            router_normed,
            grouping,
        }
    }

    /// `region` as a scratch binding at `binding_index`.
    fn at(&self, binding_index: u8, region: MoeRegion) -> Binding {
        self.region(region).at(binding_index)
    }

    /// `region` of the scratch.
    fn region(&self, region: MoeRegion) -> Activation {
        use MoeRegion as R;
        let (l, grouping) = (&self.l, self.grouping);
        let sorted = |gathered: u32, sorted: u32| match grouping {
            MoeGrouping::Gathered => gathered,
            MoeGrouping::Sorted | MoeGrouping::Grouped => sorted,
        };
        let byte_offset = match region {
            R::RouterNormed => self.router_normed,
            R::RouterLogits => l.router_logits,
            R::SortedExperts => l.sorted_full,
            R::TopKIndices => l.topk_inds,
            R::TopKScores => l.topk_scores,
            R::SortedRows => l.grp_x_pad,
            R::ExpertGate => sorted(l.gate_out, l.grp_gate_pad),
            R::ExpertUp => sorted(l.up_out, l.grp_up_pad),
            R::ExpertDown => sorted(l.down_out, l.grp_down_pad),
        };
        Activation::MoeScratch { byte_offset }
    }
}

fn scratch_at(binding_index: u8, byte_offset: u32) -> Binding {
    Binding::MoeScratch {
        binding_index,
        byte_offset,
    }
}

fn arena_at(binding_index: u8, slot: u32) -> Binding {
    Binding::ArenaSlot {
        slot,
        binding_index,
    }
}

/// Lower one step of a MoE block: its command(s) at the block's scratch layout for this bake.
/// A gathered bake's sort and unsort emit none — their readers bind what they view.
fn lower_moe_step(
    p: &ModelFacts,
    b: &MoeBlock,
    step: MoeStep,
    w: RowSources<'_>,
    at: MoeBake,
    moe_scratch_bytes: &mut u32,
) -> Result<Vec<TapeCommand>, LoweringError> {
    use super::kernel_constants::{
        AffineCombineQmvConstants, AffineGatedQmvConstants, AffineGatherQmvConstants,
        AffineQmvConstants, ArgsortConstants, GatedGatherQmvConstants, GatherRows,
        MoeRouteConstants, MoeTopKConstants, RoutedConstants, ScoresRow, SharedExperts,
        SoftmaxConstants,
    };
    use crate::tape::lowered::{MScaleAxis as A, MScaling};
    use ConstantValue as C;
    use MoeRegion as R;
    use MoeStep as S;
    let MoeBake { bucket_m, .. } = at;
    let (dtype, scale_dtype) = (dequant_dtype_for(p), scale_dtype_for(p));
    let layer = |l: &LayerId| LayerId::new(l.get() + at.layer_offset);
    let ms = |axis| {
        let bucket_m = super::ids::BucketM::new(bucket_m);
        Some(MScaling {
            set_axis: None,
            axis,
            bucket_m,
        })
    };
    let rows_1d = |threads: u32, per: u32, axis| {
        let mut d = DispatchShape::dispatch_1d(threads, per);
        d.m_scaling = ms(axis);
        d
    };
    let grid = |threadgroups, threads_per_threadgroup, m_scaling| DispatchShape {
        threadgroups,
        threads_per_threadgroup,
        m_scaling,
    };
    // Per token, `k` columns wide: the top-k kernels' shape.
    let per_k = |k: u32| {
        grid(
            (k.div_ceil(k.min(32)), bucket_m, 1),
            (k.min(32), 1, 1),
            ms(A::Y),
        )
    };
    // Rows where the step that wrote them left them: the router's input, read before any sort.
    // The rows of a norm the step absorbed bind only where its command normalizes them.
    let rows_act = |s: &MoeScratch, rows: MoeRows| match rows {
        MoeRows::Tokens(slot) => Ok(Activation::Arena { slot: slot.get() }),
        MoeRows::Scratch(r) => Ok(s.region(r)),
        MoeRows::Normed(..) => Err(LoweringError::NormedRowsUnread),
    };
    let rows_at = |s: &MoeScratch, i: u8, rows: MoeRows| rows_act(s, rows).map(|a| a.at(i));
    // An expert projection's rows: a sorted bake reads the token rows through the sort's own
    // copy, in sorted order.
    let rows_of = |s: &MoeScratch, i: u8, rows: MoeRows| match rows {
        MoeRows::Tokens(_) if s.grouping == MoeGrouping::Sorted => Ok(s.at(i, R::SortedRows)),
        rows => rows_at(s, i, rows),
    };
    // A gathered expert matvec's rows, and the norm it applies as it loads them: its constants,
    // and its gain at 15 — the row's `RmsNorm` weight at the norm's own layer.
    let normed_rows = |s: &MoeScratch, i: u8, rows: MoeRows| match rows {
        MoeRows::Normed(slot, norm) if s.grouping == MoeGrouping::Gathered => {
            let slot = slot.get();
            let ix = w.of(WeightKind::RmsNorm, 0)?;
            let gain = source(ix, WeightTensor::Weight, layer(&norm.layer), 15);
            Ok((arena_at(i, slot), Vec::from(norm), Some(gain)))
        }
        rows => Ok((rows_of(s, i, rows)?, Vec::new(), None)),
    };
    // The expert-index buffer a gathered matvec pairs rows with: the sort's per-row copy when
    // the bake sorted, the router's top-k indices in token order otherwise.
    let gather_indices = |s: &MoeScratch, i: u8| match s.grouping {
        MoeGrouping::Gathered => s.at(i, R::TopKIndices),
        MoeGrouping::Sorted | MoeGrouping::Grouped => scratch_at(i, s.l.grp_indices_pad),
    };
    let cmd = make_moe_command;
    let s = MoeScratch::of(b, bucket_m, p, moe_scratch_bytes);
    let (e, k, inter, hidden) = (
        b.experts.get(),
        b.top_k.get(),
        b.inter.get(),
        b.hidden.get(),
    );
    let router_in = b.router_in.get();
    let pairs = bucket_m * k;
    let top_k_constants = || MoeTopKConstants {
        experts: b.experts,
        top_k: b.top_k,
    };
    let router = || w.of(b.router.weight_kind(), 0);
    // A routed gated command's routing: its kernel's own when it reads the token rows by their
    // picks and its `threads` cover the softmax over the experts (`moe_route.h`: E / 4), else the
    // routing command's, run first.
    let gathered = s.grouping == MoeGrouping::Gathered;
    let routed_here = |routing: Option<super::step::RouteProgram>, threads: u32| match routing {
        Some(program) if gathered && e <= threads => (Some(program), None),
        routing => (None, routing.map(S::Route)),
    };
    // The grouped W4A8 bake's fused act+quant command — the ONE construction every act
    // routes through (a gated expert's `act(gate) * up`, an ungated expert's `act(up)`
    // with the up rows at `gate`): `act` quantized straight to the int8 scratch the down
    // projection reads, the bf16 intermediate the elementwise act wrote and the pre-pass
    // re-read — DRAM traffic at a prefill bucket's padded rows — never exists.
    let fused_act_quant_command = |tag: W4a8Act,
                                   gate: R,
                                   bias_layer: Option<LayerId>|
     -> Result<LoweredCommand, LoweringError> {
        let mpad = s.l.mpad_max;
        let mut bindings = vec![
            s.at(0, gate),
            s.at(1, R::ExpertUp),
            scratch_at(2, s.l.grp_x_pad),
            scratch_at(3, s.l.grp_indices_pad),
        ];
        let mut constants = vec![
            C::int(0, inter as i32),
            C::int(2, mpad as i32),
            C::int(4, e as i32),
        ];
        if let Some(l) = bias_layer {
            bindings.push(source(
                router()?,
                WeightTensor::MoeExpertGateUpLinearBias,
                l,
                4,
            ));
            constants.push(C::boolean(7, true));
        }
        Ok(cmd(
            KernelId::AffineGatherW4a8ActQuant,
            "quantized_qmm_nax",
            w4a8_act_quant_static_name(tag, dtype),
            constants,
            grid(((inter / 64).div_ceil(16), mpad, 1), (128, 1, 1), None),
            bindings,
        ))
    };
    // The act over the experts' gate/up rows, at `bias_layer` the gpt-oss pair's expert adding its
    // gate and up LINEAR biases first — the [E, 2·inter] concat the loader interleaves, at 4 with
    // the kernel's switch at slot 3; the grouped GEMMs cannot. Every other bundle's `None` leaves
    // both unset and the kernel const-folds the adds away.
    let gated_act_command =
        |act, bias_layer: Option<LayerId>| -> Result<Vec<LoweredCommand>, LoweringError> {
            // A grouped W4A8 bake fuses the act into the quant pre-pass the down projection
            // would run. The down projection then emits no quant of its own: the same
            // `moe_w4a8` every step of the block runs decides both, so the pair cannot
            // disagree.
            if moe_w4a8(b, at, &s) {
                let tag = match act {
                    GatedAct::Silu => W4a8Act::Silu,
                    GatedAct::Gelu => W4a8Act::Gelu,
                    GatedAct::SwigluOai => W4a8Act::SwigluOai,
                };
                return Ok(vec![fused_act_quant_command(
                    tag,
                    R::ExpertGate,
                    bias_layer,
                )?]);
            }
            let (kernel, symbol) = match act {
                GatedAct::Silu => (KernelId::SiluMul, silu_mul_static_name(dtype)),
                GatedAct::Gelu => (KernelId::GeluMul, gelu_mul_static_name(dtype)),
                GatedAct::SwigluOai => (KernelId::SwigluOaiMul, swiglu_oai_mul_static_name(dtype)),
            };
            let (rows, m_scaling) = match s.grouping {
                MoeGrouping::Gathered | MoeGrouping::Sorted => (pairs, ms(A::X)),
                MoeGrouping::Grouped => (s.l.mpad_max, None),
            };
            let n = rows * inter;
            let shape = grid((n.div_ceil(256), 1, 1), (256, 1, 1), m_scaling);
            let gate = |i| s.at(i, R::ExpertGate);
            let mut bindings = vec![gate(0), gate(1), s.at(2, R::ExpertUp)];
            let mut constants = vec![C::uint(0, n)];
            // The row's expert, when a kernel reads it: a grouped bake's sentinel skip, or the bias
            // epilogue's lookup — `gather_indices`' buffer, the pair's own top-k index gathered.
            if s.grouping == MoeGrouping::Grouped || bias_layer.is_some() {
                bindings.push(gather_indices(&s, 3));
                constants.extend([C::uint(1, inter), C::uint(2, e)]);
            }
            if let Some(l) = bias_layer {
                bindings.push(source(
                    router()?,
                    WeightTensor::MoeExpertGateUpLinearBias,
                    l,
                    4,
                ));
                constants.push(C::boolean(3, true));
            }
            Ok(vec![cmd(
                kernel, "silu_mul", symbol, constants, shape, bindings,
            )])
        };
    // The combine of the experts' down rows, at `bias_layer` the gpt-oss pair's expert adding its
    // down LINEAR bias before its score weights it — [E, hidden] at 5, TopKIndices at 4 naming the
    // pair's expert, switch at slot 3; the grouped GEMM cannot. Same `None` contract as the act's.
    let combine_command =
        |out, bias_layer: Option<LayerId>| -> Result<Vec<LoweredCommand>, LoweringError> {
            let threads = hidden.min(64);
            let shape = grid(
                (hidden.div_ceil(threads), bucket_m, 1),
                (threads, 1, 1),
                ms(A::Y),
            );
            let (rows, scores) = (s.at(0, R::ExpertDown), s.at(1, R::TopKScores));
            let mut bindings = vec![rows, scores, arena_at(2, out)];
            let mut constants = vec![C::int(0, k as i32), C::int(1, hidden as i32)];
            if s.grouping != MoeGrouping::Gathered {
                bindings.push(scratch_at(3, s.l.grp_pos));
                constants.push(C::boolean(2, true));
            }
            if let Some(l) = bias_layer {
                bindings.push(s.at(4, R::TopKIndices));
                bindings.push(source(
                    router()?,
                    WeightTensor::MoeExpertDownLinearBias,
                    l,
                    5,
                ));
                constants.push(C::boolean(3, true));
            }
            Ok(vec![cmd(
                KernelId::MoeWeightedSum,
                "moe_weighted_sum",
                moe_weighted_sum_symbol(p),
                constants,
                shape,
                bindings,
            )])
        };
    // An expert projection's weight, scales and — when its format stores them — biases, bound at
    // `first..first + 3`.
    let expert_weights = |proj, l: LayerId, first: u8| -> Result<Vec<Binding>, LoweringError> {
        let (ix, lw) = (w.of(b.bundle.weight_kind(), 0)?, layer(&l));
        let [tw, ts, tb] = crate::op_abi::expert_tensors(proj);
        let at = |t, i| source(ix, t, lw, first + i);
        let biases = b.quant.codes.format().has_biases().then(|| at(tb, 2));
        Ok([at(tw, 0), at(ts, 1)].into_iter().chain(biases).collect())
    };
    let qmv = |n_out: u32, k_in: u32, codes| AffineQmvConstants {
        k: super::ids::KDimI32::new(k_in as i32),
        n: super::ids::NDimI32::new(n_out as i32),
        codes,
    };
    // Token rows are read once per chosen expert; pair rows once. A sorted bake reads the
    // scattered pair rows — every row is its own pair's.
    let rows_read = |s: &MoeScratch, rows| match (s.grouping, rows) {
        (MoeGrouping::Sorted, _) => GatherRows::Pairs,
        (_, MoeRows::Tokens(_) | MoeRows::Normed(..)) => GatherRows::Tokens(b.top_k),
        (_, MoeRows::Scratch(_)) => GatherRows::Pairs,
    };
    let gather_kernel = |kernel, n_out, k_in, gs, bits| {
        let codes = (b.quant.codes.format(), gs, bits);
        gather_qmv_kernel(kernel, n_out, k_in, dtype, scale_dtype, codes)
    };
    // How the experts' codes are stored for their kernels: rewritten (offset-8, planes) only
    // where the format is MLX-affine.
    let codes_for = |bits: AffineBits| at.codes.for_codes(b.quant.codes.format(), bits.get());
    // The commands of each of `steps`, in order.
    let each_step = |steps: &[MoeStep], bytes: &mut u32| {
        let mut commands = Vec::new();
        for &step in steps {
            commands.extend(lower_moe_step(p, b, step, w, at, bytes)?);
        }
        Ok::<_, LoweringError>(commands)
    };
    // Gathered or sorted: one command runs the first projection of every pair — a gated
    // expert's gate and up, an ungated one's up alone, into its own region — then the
    // activation over the rows each threadgroup wrote, routing the block's token first when it
    // can (`routed_here`), else after the routing command.
    let gated_command = |first: ExpertMatmul,
                         body: ExpertBody,
                         routing: Option<super::step::RouteProgram>,
                         bytes: &mut u32| {
        let (routed, route) = routed_here(routing, 4 * 128);
        let mut commands = each_step(route.as_slice(), bytes)?;
        let (gs, bits) = (first.group_size, first.width.bits());
        let (kernel, symbol) = gather_kernel(GatherQmv::GateUpAct, inter, hidden, gs, bits);
        let mut bindings = expert_weights(first.proj, first.layer, 0)?;
        let (x, norm, gain) = normed_rows(&s, 3, first.rows)?;
        let region = match first.proj {
            ExpertProj::Up => R::ExpertUp,
            ExpertProj::Gate | ExpertProj::Down => R::ExpertGate,
        };
        bindings.extend([x, gather_indices(&s, 4), s.at(5, region)]);
        if let ExpertBody::Gated(_) = body {
            bindings.extend(expert_weights(ExpertProj::Up, first.layer, 6)?);
            bindings.push(s.at(9, R::ExpertUp));
        }
        bindings.extend(gain);
        // Pairs along X: the live pairs exactly. Gathered — a verify bucket runs an expert's pairs
        // in its first pair's threadgroup, scanning the live ones; sorted — the sort lays the live
        // pairs out first, the rows past the step's left out (`moe_group_offsets`).
        let scaling = match s.grouping {
            MoeGrouping::Gathered | MoeGrouping::Sorted => ms(A::X),
            MoeGrouping::Grouped => None,
        };
        let shape = grid((pairs, inter.div_ceil(8), 1), (32, 4, 1), scaling);
        let gather = AffineGatherQmvConstants {
            qmv: qmv(inter, hidden, codes_for(bits)),
            rows: rows_read(&s, first.rows),
        };
        // A sorted bake's same-expert pairs are adjacent already, their repeat reads cache hits.
        // A routed command's pairs know their own token's picks only, not the pairs before.
        let shared = match (s.grouping, routed.is_some()) {
            (MoeGrouping::Gathered, false) => SharedExperts::for_pairs(bucket_m, pairs),
            _ => SharedExperts::Apart,
        };
        let qmv = GatedGatherQmvConstants { gather, shared };
        let mut constants: Vec<ConstantValue> = AffineGatedQmvConstants { qmv, act: body }.into();
        constants.extend(norm);
        if let Some(program) = routed {
            bindings.extend([s.at(10, R::RouterLogits), s.at(11, R::TopKScores)]);
            if let Some(l) = program.expert_scale {
                let scale = WeightTensor::GemmaPerExpertScale;
                bindings.push(source(router()?, scale, layer(&l), 12));
            }
            // The F32 router bias, when the pre reads one: GLM's e_score_correction_bias
            // (sigmoid + bias) or gpt-oss's linear router bias.
            if let super::step::RoutePre::SigmoidBias(l) | super::step::RoutePre::Bias(l) =
                program.pre
            {
                bindings.push(source(
                    router()?,
                    WeightTensor::MoeRouterBias,
                    layer(&l),
                    13,
                ));
            }
            constants.extend(Vec::from(RoutedConstants {
                experts: b.experts,
                program,
            }));
        }
        // gpt-oss experts carry per-expert LINEAR biases on gate and up — the [E, 2·inter]
        // concat the loader interleaves — bound at 14, with the kernel's switch at slot 4.
        // Every other bundle leaves both unset, and the kernel const-folds the adds away.
        if b.bundle == ExpertBundle::GptOss {
            let bias = WeightTensor::MoeExpertGateUpLinearBias;
            bindings.push(source(router()?, bias, layer(&first.layer), 14));
            constants.push(C::boolean(4, true));
        }
        commands.push(TapeCommand::Dispatch(cmd(
            kernel,
            "quantized_qmv",
            symbol,
            constants,
            shape,
            bindings,
        )));
        Ok::<_, LoweringError>(commands)
    };
    dispatched(match step {
        // Plain RMSNorm by the router gain: Gemma's `(1 + w)` offset does not apply to it.
        S::RouterNorm(x, l, eps) => vec![LoweredCommand {
            kernel: KernelId::RmsNorm,
            library: "rmsnorm",
            function: rmsnorm_kernel_static_name(p, scale_dtype),
            constants: super::kernel_constants::RmsNormConstants {
                bucket_m: super::ids::BucketM::new(bucket_m),
                q_size: super::ids::QSize::new(router_in),
                rms_norm_eps: super::ids::RmsNormEps::new(eps.get()),
                weight_offset: 0.0,
            }
            .into_baked(),
            dispatch: grid(
                (bucket_m, 1, 1),
                (norm_threads(QSize::new(router_in)), 1, 1),
                ms(A::X),
            ),
            bindings: baked(vec![
                s.at(0, R::RouterNormed),
                arena_at(1, x.get()),
                source(router()?, WeightTensor::GemmaRouterScale, layer(&l), 2),
            ]),
        }],
        // One row, a norm folded in: its own pre-norm, the router scale binding as the norm's
        // gain, or the RMSNorm whose rows it reads, that norm's gain (its row's `RmsNorm` weight).
        // m > 1: the same fold on `gemv_normed_rows` — one threadgroup per (row block, token),
        // its 256 threads collaborating on that token's row, so the norm's sum-of-squares reduce
        // is the one-row kernel's own.
        S::RouterLogits(rows, l, norm) if norm.is_some() || matches!(rows, MoeRows::Normed(..)) => {
            let (x, eps, offset, gain) = match (rows, norm) {
                (MoeRows::Normed(slot, n), None) => {
                    let slot = slot.get();
                    let gain = (w.of(WeightKind::RmsNorm, 0)?, WeightTensor::Weight, n.layer);
                    (arena_at(1, slot), n.eps, n.offset, gain)
                }
                (rows, Some(eps)) => {
                    let gain = (router()?, WeightTensor::GemmaRouterScale, l);
                    (rows_at(&s, 1, rows)?, eps, GainOffset::new(0.0), gain)
                }
                (_, None) => return Err(LoweringError::NormedRowsUnread),
            };
            let one_row = bucket_m == 1;
            vec![LoweredCommand {
                kernel: KernelId::NormedGemv,
                library: "gemm",
                function: normed_gemv_kernel_static_name(
                    p,
                    scale_dtype,
                    super::ids::BucketM::new(bucket_m),
                ),
                constants: super::kernel_constants::NormedGemvConstants {
                    n: super::ids::NDim::new(e),
                    k: super::ids::KDim::new(router_in),
                    eps,
                    offset,
                }
                .into_baked(),
                dispatch: grid(
                    (e.div_ceil(4), if one_row { 1 } else { bucket_m }, 1),
                    (256, 1, 1),
                    if one_row { None } else { ms(A::Y) },
                ),
                bindings: baked(vec![
                    s.at(0, R::RouterLogits),
                    x,
                    source(
                        router()?,
                        crate::op_abi::router_gate(b.router),
                        layer(&l),
                        2,
                    ),
                    source(gain.0, gain.1, layer(&gain.2), 3),
                ]),
            }]
        }
        S::RouterLogits(rows, l, _) => {
            return Ok(vec![TapeCommand::Gemm(Gemm {
                dims: GemmDims {
                    m: bucket_m,
                    n: e,
                    k: router_in,
                },
                weight: GemmWeight {
                    ix: router()?,
                    which: crate::op_abi::router_gate(b.router),
                    layer: layer(&l),
                },
                out: s.region(R::RouterLogits),
                input: rows_act(&s, rows)?,
            })]);
        }
        S::Softmax(scores) => {
            let (region, row) = match scores {
                MoeScores::Router => (R::RouterLogits, ScoresRow::Experts(b.experts)),
                MoeScores::TopK => (R::TopKScores, ScoresRow::TopK(b.top_k)),
            };
            let bindings = vec![s.at(0, region), s.at(1, region)];
            let shape = grid((bucket_m, 1, 1), (256, 1, 1), ms(A::X));
            vec![cmd(
                KernelId::Softmax,
                "softmax",
                softmax_precise_symbol(p),
                SoftmaxConstants { row }.into(),
                shape,
                bindings,
            )]
        }
        // A full per-row sort; bn*tn = 128 covers E ≤ 128, E = 256 takes bn = 64.
        S::Argsort => {
            let bn = if e > 128 { 64 } else { 32 };
            let bindings = vec![s.at(0, R::RouterLogits), s.at(1, R::SortedExperts)];
            let shape = grid((1, bucket_m, 1), (bn, 1, 1), ms(A::Y));
            let symbol = argpartition_symbol(p, e);
            vec![cmd(
                KernelId::ArgPartitionTopK,
                "argpartition",
                symbol,
                ArgsortConstants { experts: b.experts }.into(),
                shape,
                bindings,
            )]
        }
        S::TopK => {
            let bindings = vec![s.at(0, R::SortedExperts), s.at(1, R::TopKIndices)];
            let (kernel, library) = (KernelId::SliceTrailingColsU32, "slice_trailing_cols");
            vec![cmd(
                kernel,
                library,
                "slice_trailing_cols_u32",
                top_k_constants().into(),
                per_k(k),
                bindings,
            )]
        }
        S::GatherScores => {
            let (from, at_inds) = (s.at(0, R::RouterLogits), s.at(1, R::TopKIndices));
            let bindings = vec![from, at_inds, s.at(2, R::TopKScores)];
            let symbol = take_along_axis_symbol(p);
            let kernel = KernelId::TakeAlongAxis;
            vec![cmd(
                kernel,
                "take_along_axis",
                symbol,
                top_k_constants().into(),
                per_k(k),
                bindings,
            )]
        }
        S::Scale(scale) => {
            let (f16, bf16) = ("scalar_mul_f16_specialized", "scalar_mul_bf16_specialized");
            let symbol = pick_specialized_symbol(f16, bf16, p.act_dtype());
            let bindings = vec![s.at(0, R::TopKScores), s.at(1, R::TopKScores)];
            let shape = rows_1d(pairs, THREADS_PER_GROUP, A::X);
            let constants = super::kernel_constants::ScalarMulConstants {
                scale: scale.get(),
                elements: super::ids::ElementCount::new(pairs),
            }
            .into();
            vec![cmd(
                KernelId::ScalarMul,
                "elementwise",
                symbol,
                constants,
                shape,
                bindings,
            )]
        }
        S::Renorm => {
            let symbol = match p.act_dtype() {
                MetalDtype::F16 => "topk_renorm_float16",
                MetalDtype::Bf16 => "topk_renorm_bfloat16",
            };
            let bindings = vec![s.at(0, R::TopKScores), s.at(1, R::TopKScores)];
            let shape = grid((bucket_m, 1, 1), (256, 1, 1), ms(A::X));
            let row = ScoresRow::TopK(b.top_k);
            vec![cmd(
                KernelId::Softmax,
                "softmax",
                symbol,
                SoftmaxConstants { row }.into(),
                shape,
                bindings,
            )]
        }
        S::ExpertScale(l) => {
            let scale = source(router()?, WeightTensor::GemmaPerExpertScale, layer(&l), 2);
            let bindings = vec![s.at(0, R::TopKScores), s.at(1, R::TopKIndices), scale];
            let (kernel, library) = (KernelId::MoePerExpertScale, "moe_per_expert_scale");
            let shape = rows_1d(pairs, THREADS_PER_GROUP, A::X);
            let symbol = moe_per_expert_scale_symbol(p);
            vec![cmd(
                kernel,
                library,
                symbol,
                vec![C::uint(0, pairs)],
                shape,
                bindings,
            )]
        }
        // One command, one threadgroup per token, as wide as the argsort's.
        S::Route(program) => {
            let bn = if e > 128 { 64 } else { 32 };
            let mut bindings = vec![
                s.at(0, R::RouterLogits),
                s.at(1, R::TopKIndices),
                s.at(2, R::TopKScores),
            ];
            if let Some(l) = program.expert_scale {
                let scale = WeightTensor::GemmaPerExpertScale;
                bindings.push(source(router()?, scale, layer(&l), 3));
            }
            // The F32 router bias, when the pre carries one: the sigmoid +
            // bias correction (GLM) or gpt-oss's plain linear add — both
            // read the same `const device float*` buffer 4.
            if let super::step::RoutePre::SigmoidBias(l) | super::step::RoutePre::Bias(l) =
                program.pre
            {
                bindings.push(source(router()?, WeightTensor::MoeRouterBias, layer(&l), 4));
            }
            let shape = grid((1, bucket_m, 1), (bn, 1, 1), ms(A::Y));
            let constants = MoeRouteConstants {
                experts: b.experts,
                top_k: b.top_k,
                program,
            }
            .into();
            let symbol = moe_route_symbol(p, e);
            vec![cmd(
                KernelId::MoeRoute,
                "moe_route",
                symbol,
                constants,
                shape,
                bindings,
            )]
        }
        // Sorted or grouped: histogram + padded-offset scan, sentinel fill, scatter each
        // (token, expert) row to its padded slot — at padding 1 (sorted) or 64 (grouped).
        // Gathered: nothing — the projections read the token rows.
        S::Sort(x) if s.grouping != MoeGrouping::Gathered => {
            let x = x.get();
            let mpad = s.l.mpad_max as i32;
            let pad = s.grouping.pad().expect("a sorted bake pads");
            let sentinel = s.grouping.sentinel(e) as i32;
            // Each command's threads reach its kernel compiled in (`MG_THREADS`, slot 5).
            let offsets_threads = super::kernel_constants::MOE_GROUP_OFFSETS_THREADS;
            // One command groups the routes and fills the padding (Splash's `group_routes`).
            let offsets = vec![
                C::int(0, pairs as i32),
                C::int(1, e as i32),
                C::int(2, mpad),
                C::int(3, k as i32),
                C::uint(5, offsets_threads),
                C::int(6, pad as i32),
                C::int(7, sentinel),
            ];
            let (l, lib) = (&s.l, "moe_group");
            // W4A8: the bucket's token rows are quantized once, into the `down_out` region
            // (unused until the unsort), and scattered as int8 rows + scales into `x_pad` — not
            // once per expert copy.
            let w4a8 = moe_w4a8(b, at, &s);
            let quant = w4a8.then(|| {
                cmd(
                    KernelId::AffineW4a8Quant,
                    "quantized_qmm_nax",
                    w4a8_quant_static_name(W4a8Rows::Dense, dtype),
                    vec![C::int(0, hidden as i32), C::int(2, bucket_m as i32)],
                    grid(
                        ((hidden / 64).div_ceil(16), bucket_m, 1),
                        (128, 1, 1),
                        ms(A::Y),
                    ),
                    vec![arena_at(0, x), scratch_at(1, l.down_out)],
                )
            });
            let (scatter_kernel, scatter_symbol, scatter_src, scatter_threads) = if w4a8 {
                (
                    KernelId::MoeGroupScatterQ8,
                    "moe_group_scatter_q8",
                    scratch_at(2, l.down_out),
                    (hidden / 16).min(256),
                )
            } else {
                (
                    KernelId::MoeGroupScatter,
                    moe_group_scatter_symbol(p.act_dtype()),
                    arena_at(2, x),
                    hidden.min(256),
                )
            };
            let scatter = [0, 1, 2, 3, 4]
                .into_iter()
                .zip([pairs, e, s.l.mpad_max, k, hidden]);
            let scatter = (scatter.map(|(i, v)| C::int(i, v as i32)))
                .chain([C::uint(5, scatter_threads)])
                .collect();
            let at = |i, off| scratch_at(i, off);
            quant
                .into_iter()
                .chain([
                    cmd(
                        KernelId::MoeGroupOffsets,
                        lib,
                        "moe_group_offsets",
                        offsets,
                        grid(
                            (l.mpad_max.max(e).div_ceil(offsets_threads), 1, 1),
                            (offsets_threads, 1, 1),
                            None,
                        ),
                        vec![
                            s.at(0, R::TopKIndices),
                            at(1, l.grp_count),
                            at(2, l.grp_offset),
                            at(3, l.grp_total),
                            Binding::Runtime {
                                kind: RuntimeBindingKind::NumTokensU32,
                                binding_index: 4,
                            },
                            at(5, l.grp_indices_pad),
                            at(6, l.grp_fill),
                        ],
                    ),
                    cmd(
                        scatter_kernel,
                        lib,
                        scatter_symbol,
                        scatter,
                        grid((1, pairs, 1), (scatter_threads, 1, 1), ms(A::Y)),
                        vec![
                            s.at(0, R::TopKIndices),
                            at(1, l.grp_offset),
                            scatter_src,
                            at(3, l.grp_fill),
                            at(4, l.grp_pos),
                            at(5, l.grp_indices_pad),
                            s.at(6, R::SortedRows),
                        ],
                    ),
                ])
                .collect()
        }
        S::Sort(_) => vec![],
        S::ExpertMatmul(ExpertMatmul {
            rows,
            layer: l,
            proj,
            group_size: gs,
            width,
        }) => {
            let (n_out, k_in) = match proj {
                ExpertProj::Down => (hidden, inter),
                ExpertProj::Gate | ExpertProj::Up => (inter, hidden),
            };
            let out = match proj {
                ExpertProj::Gate => R::ExpertGate,
                ExpertProj::Up => R::ExpertUp,
                ExpertProj::Down => R::ExpertDown,
            };
            let weights = expert_weights(proj, l, 0)?;
            let bits = width.bits();
            let codes = codes_for(bits);
            let dims: Vec<ConstantValue> = [C::int(0, k_in as i32), C::int(1, n_out as i32)]
                .into_iter()
                .chain(codes.constant())
                .collect();
            let w4a8_tile = moe_w4a8(b, at, &s).then_some(W4A8_GROUPED_TILE);
            if let Some(tile) = w4a8_tile {
                // y[Mpad, n_out] = gather_qmm_w4a8(x_pad as int8 rows + scales, W, indices_pad):
                // gate and up read the token rows the sort scattered as int8; down reads the
                // rows the act quantized into `x_pad` as it fused into this pre-pass
                // (`gated_act_command` / the relu2 arm — the same `moe_w4a8` decides), so it
                // emits no quant of its own.
                let mpad = s.l.mpad_max;
                let x_pad = scratch_at(3, s.l.grp_x_pad);
                let constants = [
                    C::int(0, k_in as i32),
                    C::int(1, n_out as i32),
                    C::int(2, mpad as i32),
                    C::int(4, e as i32),
                ]
                .into_iter()
                .chain(codes.constant())
                .collect();
                let mut bindings = weights.clone();
                bindings.extend([x_pad, s.at(4, out), scratch_at(5, s.l.grp_indices_pad)]);
                // The format's GEMM (`MetalCodes::w4a8`): affine's offset-8 int4 tiles, or
                // MXFP4's E2M1 codes decoded split over K.
                let format = b.quant.codes.format();
                let (symbol, cols, threads) = match MetalCodes::of(format).w4a8 {
                    super::kernel_constants::W4a8Weights::Int4Offset8 => (
                        qmm_w4a8_static_name(W4a8Rows::Grouped, dtype, scale_dtype, gs.get(), tile),
                        tile.cols(),
                        32 * tile.simdgroups(),
                    ),
                    super::kernel_constants::W4a8Weights::StagedE2m1 => {
                        let split = crate::quantized::MXFP4_GROUPED_SPLIT;
                        (
                            crate::quantized::mxfp4_gather_qmm_w4a8_splitk_static_name(
                                dtype,
                                scale_dtype,
                                b.quant.codes,
                                split,
                            ),
                            crate::quantized::MXFP4_SPLITK_COLS,
                            32 * split.ways(),
                        )
                    }
                };
                let gemm = cmd(
                    KernelId::AffineGatherQmmW4a8,
                    "quantized_qmm_nax",
                    symbol,
                    constants,
                    grid(
                        (n_out / cols, mpad / W4A8_TILE_ROWS, 1),
                        (threads, 1, 1),
                        None,
                    ),
                    bindings,
                );
                return dispatched(vec![gemm]);
            }
            if s.grouping == MoeGrouping::Grouped {
                // y[Mpad, n_out] = gather_qmm(x_pad, W, indices_pad); the host padded to BM = 64.
                // bits=3 rides NAX like 4/8: the loader's index math is
                // bits=3-exact and metal_nax.h carries the dequantize
                // branch; bits=2 likewise (4 codes per byte).
                let codes = (b.quant.codes.format(), gs, bits);
                let dequant = MetalCodes::of(b.quant.codes.format()).nax.dequant(
                    at.fewest_rows.get() * b.top_k.get(),
                    n_out,
                    k_in,
                );
                let nax = (at.is_nax && n_out.is_multiple_of(64))
                    .then(|| gather_qmm_t_nax_symbol(dequant, dtype, scale_dtype, codes))
                    .flatten();
                let (kernel, library, symbol, tile, threads) = if let Some(symbol) = nax {
                    (
                        KernelId::AffineGatherQmmTNax,
                        "quantized_qmm_nax",
                        symbol,
                        64,
                        dequant.threads(),
                    )
                } else {
                    let aligned = n_out.is_multiple_of(32);
                    // M1 fast-path: mirror of the qmm_t flip — on Apple7 the
                    // bf16 simdgroup MMA is software emulation (~1.7× slower
                    // than f16), so a bf16 model's grouped expert GEMM runs
                    // T_compute=F16 (reads bf16 rows, casts into the
                    // threadgroup tile, MMAs in f16, casts back on store).
                    // b4 only: the mixed-compute W loader is
                    // nibble-specialized, and the symbol builder falls back
                    // to same-compute for any other width.
                    let compute_dtype = if at.f16_compute
                        && bits == AffineBits::B4
                        && matches!(dtype, DequantDtype::Bf16)
                    {
                        DequantDtype::F16
                    } else {
                        dtype
                    };
                    let symbol =
                        gather_qmm_t_symbol(dtype, compute_dtype, scale_dtype, codes, aligned);
                    (
                        KernelId::AffineGatherQmmT,
                        "quantized_qmm",
                        symbol,
                        32,
                        (32, 2, 2),
                    )
                };
                let mpad = s.l.mpad_max;
                let mut constants = dims;
                constants.extend([C::int(2, mpad as i32), C::int(4, e as i32)]);
                let x = match rows {
                    MoeRows::Tokens(_) => s.at(3, R::SortedRows),
                    MoeRows::Scratch(r) => s.at(3, r),
                    MoeRows::Normed(..) => return Err(LoweringError::NormedRowsUnread),
                };
                let mut bindings = weights.clone();
                let indices = scratch_at(5, s.l.grp_indices_pad);
                bindings.extend([x, s.at(4, out), indices]);
                let tiles = (n_out.div_ceil(tile), mpad.div_ceil(tile), 1);
                vec![cmd(
                    kernel,
                    library,
                    symbol,
                    constants,
                    grid(tiles, threads, None),
                    bindings,
                )]
            } else {
                let (kernel, symbol) = gather_kernel(GatherQmv::Plain, n_out, k_in, gs, bits);
                let mut bindings = weights.clone();
                let ((x, norm, gain), indices) = (normed_rows(&s, 3, rows)?, gather_indices(&s, 4));
                bindings.extend([x, indices, s.at(5, out)]);
                bindings.extend(gain);
                // The live pairs, which a sorted bake's sort lays out first.
                let scaling = match s.grouping {
                    MoeGrouping::Gathered | MoeGrouping::Sorted => ms(A::Z),
                    MoeGrouping::Grouped => None,
                };
                let shape = grid((1, n_out.div_ceil(8), pairs), (32, 2, 1), scaling);
                let mut qmv: Vec<ConstantValue> = AffineGatherQmvConstants {
                    qmv: qmv(n_out, k_in, codes),
                    rows: rows_read(&s, rows),
                }
                .into();
                qmv.extend(norm);
                vec![cmd(kernel, "quantized_qmv", symbol, qmv, shape, bindings)]
            }
        }
        // Gathered or sorted: one command runs the gate and up matvecs of every pair and then
        // `act(gate) * up` over the rows each threadgroup wrote — per-pair, so the sorted rows
        // work unchanged. A width with a 1-3 row tail would have a threadgroup rewrite rows
        // another one activates, and two widths need two kernels: those, and a grouped bake,
        // run each step's own commands. A routed step its kernel cannot route (steps of their
        // own, sorted rows, or more experts than its threads' softmax covers) runs the routing
        // command first.
        S::GateUpAct(gate, up_width, act, routing)
            if s.grouping == MoeGrouping::Grouped
                || up_width != gate.width
                || !inter.is_multiple_of(4) =>
        {
            let up = ExpertMatmul {
                proj: ExpertProj::Up,
                width: up_width,
                ..gate
            };
            // A grouped gpt-oss bake's GEMMs cannot add the experts' LINEAR biases; the act does.
            let bias_layer = (b.bundle == ExpertBundle::GptOss).then(|| layer(&gate.layer));
            let gemms = [S::ExpertMatmul(gate), S::ExpertMatmul(up)];
            let route = routing.map(S::Route);
            let mut commands = each_step(&[route.as_slice(), &gemms].concat(), moe_scratch_bytes)?;
            commands.extend(dispatched(gated_act_command(act, bias_layer)?)?);
            return Ok(commands);
        }
        S::GateUpAct(gate, _, act, routing) => {
            return gated_command(gate, ExpertBody::Gated(act), routing, moe_scratch_bytes);
        }
        // A grouped bake, or a width with a 1-3 row tail, runs the projection and the act apart.
        S::UpAct(up, act, routing)
            if s.grouping == MoeGrouping::Grouped || !inter.is_multiple_of(4) =>
        {
            let route = routing.map(S::Route);
            let steps = [S::ExpertMatmul(up), S::Act(act)];
            return each_step(&[route.as_slice(), &steps].concat(), moe_scratch_bytes);
        }
        S::UpAct(up, act, routing) => {
            return gated_command(up, ExpertBody::Ungated(act), routing, moe_scratch_bytes);
        }
        // Gathered or sorted: one command runs the down matvec of each token's pairs, 4 rows at a
        // time, and combines those rows — a sorted bake's reading each pair's row where its sort
        // put it (`pos`). A grouped bake runs each step's own commands: its batched GEMMs write
        // the down rows of a 64-row expert tile.
        S::DownCombine(down, out, ends)
            if s.grouping == MoeGrouping::Grouped || matches!(down.rows, MoeRows::Tokens(_)) =>
        {
            let out = out.get();
            // Only the gathered command computes the combine's ends.
            if ends != crate::tape::step::CombineEnds::default() {
                return Err(LoweringError::CombineEndsUngathered);
            }
            // A grouped gpt-oss bake's GEMM cannot add the experts' down LINEAR bias; the
            // combine does.
            let bias_layer = (b.bundle == ExpertBundle::GptOss).then(|| layer(&down.layer));
            let mut commands = each_step(&[S::ExpertMatmul(down), S::Unsort], moe_scratch_bytes)?;
            commands.extend(dispatched(combine_command(out, bias_layer)?)?);
            return Ok(commands);
        }
        S::DownCombine(down, out, ends) => {
            let out = out.get();
            let (gs, bits) = (down.group_size, down.width.bits());
            let (kernel, symbol) = gather_kernel(GatherQmv::DownCombine, hidden, inter, gs, bits);
            let mut bindings = expert_weights(ExpertProj::Down, down.layer, 0)?;
            let (x, indices) = (rows_of(&s, 3, down.rows)?, s.at(4, R::TopKIndices));
            bindings.extend([x, indices, s.at(5, R::ExpertDown)]);
            bindings.extend([s.at(6, R::TopKScores), arena_at(7, out)]);
            if let Some((shared, gate)) = ends.gate_scale {
                let (shared, gate) = (shared.get(), gate.get());
                bindings.extend([arena_at(8, shared), arena_at(9, gate)]);
            }
            let sorted_rows = s.grouping == MoeGrouping::Sorted;
            if sorted_rows {
                bindings.push(scratch_at(11, s.l.grp_pos));
            }
            // Tokens fastest, as the gate/up's pairs.
            let shape = grid((bucket_m, hidden.div_ceil(4), 1), (32, k, 1), ms(A::X));
            let mut constants: Vec<ConstantValue> = AffineCombineQmvConstants {
                qmv: qmv(hidden, inter, codes_for(bits)),
                top_k: b.top_k,
                gate_scale: ends.gate_scale.is_some(),
                residual: ends.residual,
                sorted_rows,
            }
            .into();
            // gpt-oss experts carry a per-expert LINEAR bias on the down projection too — [E,
            // hidden] at buffer 10, switch at slot 6. Other bundles leave both unset and the
            // kernel const-folds the add away.
            if b.bundle == ExpertBundle::GptOss {
                let bias = WeightTensor::MoeExpertDownLinearBias;
                bindings.push(source(router()?, bias, layer(&down.layer), 10));
                constants.push(C::boolean(6, true));
            }
            vec![cmd(
                kernel,
                "quantized_qmv",
                symbol,
                constants,
                shape,
                bindings,
            )]
        }
        // `out = act(gate) * up`, written over the gate rows; a bake that sorted runs every
        // padded row (the sort's static grid covered them), a grouped one skipping the rows the
        // sort's init left sentinel.
        S::GatedAct(act) => {
            // gpt-oss's experts carry LINEAR biases only the fused commands bind — a standalone
            // act holds no layer to bind them with. Reroll always fuses its gate/up/act, so
            // refuse the bake rather than drop them silently.
            if b.bundle == ExpertBundle::GptOss {
                panic!("a GptOss GatedAct must arrive fused into GateUpAct");
            }
            gated_act_command(act, None)?
        }
        // `act(up)` over the up rows, in place; a bake that sorted runs every padded row.
        S::Act(UngatedAct::Relu2) if moe_w4a8(b, at, &s) => {
            // The grouped W4A8 twin of `gated_act_command`'s fusion: `relu(up)²` quantized
            // straight to the int8 scratch, the up rows at the fused command's gate slot.
            vec![fused_act_quant_command(W4a8Act::Relu2, R::ExpertUp, None)?]
        }
        S::Act(UngatedAct::Relu2) => {
            let (rows, m_scaling) = match s.grouping {
                MoeGrouping::Gathered | MoeGrouping::Sorted => (pairs, ms(A::X)),
                MoeGrouping::Grouped => (s.l.mpad_max, None),
            };
            let n = rows * inter;
            let symbol = pick_specialized_symbol("relu2_f16", "relu2_bf16", p.act_dtype());
            let shape = grid((n.div_ceil(256), 1, 1), (256, 1, 1), m_scaling);
            let bindings = vec![s.at(0, R::ExpertUp), s.at(1, R::ExpertUp)];
            let kernel = KernelId::VisionGelu;
            let constants = gelu_constants(n).to_vec();
            vec![cmd(
                kernel,
                "activation",
                symbol,
                constants,
                shape,
                bindings,
            )]
        }
        S::Unsort => vec![],
        // `out[n, d] = Σ_k rows[n, k, d] · scores[n, k]`; a sorted bake's pair rows read where
        // the sort put them, through `pos`.
        S::Combine(out) => {
            let out = out.get();
            // gpt-oss's experts carry a down LINEAR bias only the fused commands bind — a
            // standalone combine holds no layer to bind it with. Reroll always fuses its
            // down/unsort/combine, so refuse the bake rather than drop it silently.
            if b.bundle == ExpertBundle::GptOss {
                panic!("a GptOss Combine must arrive fused into DownCombine");
            }
            combine_command(out, None)?
        }
    })
}

/// `moe_per_expert_scale_{float16,bfloat16}` symbol picker.
fn moe_per_expert_scale_symbol(p: &ModelFacts) -> &'static str {
    match p.act_dtype() {
        MetalDtype::F16 => "moe_per_expert_scale_float16",
        MetalDtype::Bf16 => "moe_per_expert_scale_bfloat16",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::ids::DecodeRows;
    use crate::tape::step::{IntermediateSize, KDim, NDim, QmvBatchLimit, RowsPerToken, Scale};
    use scratchy_ir::CanonicalParams;
    use scratchy_ir::KvCodec;

    use scratchy_ir::model_facts::{
        Attention, AttnScale, AttnWindow, BlockSize, FactsParts, HeadDim, HeadGeometry, HiddenSize,
        KvHeads, KvRope, NumDrafts, QueryHeads, Rope, RopePairing, RotDim, SoftCap,
    };
    use scratchy_state_decoder_gdn::geometry::{ConvDim, ConvKernel, Gdn, GdnHeadDim, GdnHeads};

    /// The dispatch a test reads: a command expected to lower to one (a GEMM's test matches
    /// [`TapeCommand::Gemm`] instead).
    trait Dispatched {
        fn lowered(&self) -> LoweredCommand;
    }

    impl Dispatched for TapeCommand {
        fn lowered(&self) -> LoweredCommand {
            *self.dispatch().expect("a dispatch, not a GEMM")
        }
    }

    impl Dispatched for GatedCommand {
        fn lowered(&self) -> LoweredCommand {
            self.command.lowered()
        }
    }

    /// A class's geometry: `q` query heads over `kv` kv heads of `hd`, `rot` lanes rotated, pages
    /// of `page`.
    const fn geom(q: u32, kv: u32, hd: u32, rot: u32, page: u32) -> HeadGeometry {
        HeadGeometry::new(
            QueryHeads::new(q),
            KvHeads::new(kv),
            HeadDim::new(hd),
            RotDim::new(rot),
            BlockSize::new(page),
        )
    }

    /// The Llama-1B-like decoder's one class: 32 query heads over 4 kv heads of 64, every lane
    /// rotated, 16-position pages.
    const TP_GEOM: HeadGeometry = geom(32, 4, 64, 64, 16);

    /// An attention of `base` and `global` classes at the fixtures' scale (1/8), its sliding
    /// layers' `window`, its keys roped per `kv_rope`.
    fn attn(
        base: HeadGeometry,
        global: HeadGeometry,
        window: Option<u32>,
        kv_rope: KvRope,
    ) -> Attention {
        Attention::new(
            base,
            global,
            AttnScale::new(0.125),
            None,
            window.map(AttnWindow::new),
            Some(Rope::new(RopePairing::Standard, kv_rope, None)),
        )
    }

    /// A test model's attention.
    fn a(p: &ModelFacts) -> Attention {
        p.attention().expect("a test model with attention")
    }

    /// `p` with `f` applied to its parts, its laws checked again.
    fn with(p: ModelFacts, f: impl FnOnce(&mut FactsParts)) -> ModelFacts {
        let mut parts = p.parts();
        f(&mut parts);
        ModelFacts::new(parts)
    }

    /// `p` with its attention restated ([`attn`]).
    fn with_attention(
        p: ModelFacts,
        base: HeadGeometry,
        global: HeadGeometry,
        window: Option<u32>,
        kv_rope: KvRope,
    ) -> ModelFacts {
        with(p, |x| {
            x.attention = Some(attn(base, global, window, kv_rope))
        })
    }

    /// A Gated-DeltaNet geometry at a 4-wide convolution.
    fn gdn_at(nk: u32, nv: u32, hk: u32, hv: u32) -> Gdn {
        Gdn::new(
            GdnHeads::new(nk),
            GdnHeads::new(nv),
            GdnHeadDim::new(hk),
            GdnHeadDim::new(hv),
            ConvKernel::new(4),
            ConvDim::new(2 * (nk * hk) as usize + (nv * hv) as usize),
        )
    }

    /// The lowering tests' model: a Llama-1B-like decoder, bf16, dense KV.
    const TP: ModelFacts =
        crate::tape::facts::llama_like(32, 4, 64, 8192, 2048, 0.125, MetalDtype::Bf16);

    fn tp() -> ModelFacts {
        TP
    }

    /// `tp()` built with its KV cache int8.
    fn int8_consts() -> ModelFacts {
        with(tp(), |x| x.kv_codec = scratchy_ir::KvCodec::Int8)
    }
    /// The sliding class every test here binds — one window size, the
    /// gemma value, because these tests assert STRUCTURE (which step a
    /// class lowers to), not numerics.
    use AttnMask::Causal;
    use RopeFormTag::{Interleaved, NeoX};
    const SW: AttnMask = AttnMask::SlidingWindow {
        window: match std::num::NonZeroU32::new(1024) {
            Some(w) => w,
            // A const arm that cannot happen and must not call formatting macros.
            None => std::num::NonZeroU32::MIN,
        },
    };

    /// Minimal `CanonicalParams` impl for lowering-shape tests. No
    /// kernel actually runs — `lower_one` just inspects the variant
    /// fields and `p.act_dtype()`. Pinned to bf16 to match the
    /// canonical Llama-3.x configuration the macro emits.
    struct TestParams;
    impl CanonicalParams for TestParams {
        const FACTS: scratchy_ir::model_facts::ModelFacts = TP;
        const KV_LORA_RANK: usize = 0;
        const QK_NOPE_HEAD_DIM: usize = 0;
        const QK_ROPE_HEAD_DIM: usize = 0;
        const V_HEAD_DIM: usize = 0;
        const QK_HEAD_DIM: usize = 0;
        const MLA_ATTN_SCALE: f32 = 0.0;
    }
    // `WeightAccessors` is a supertrait of `CanonicalParams`; every method
    // has a default `unreachable!` body, and the lowering-shape tests never
    // resolve a weight source (resolution is the pool's, at load), so the
    // empty impl suffices.
    impl scratchy_ir::WeightAccessors for TestParams {}

    /// A Llama layer's KV writer operands: bias-free projections.
    const LLAMA_KV: scratchy_ir::KvOffsets = scratchy_ir::KvOffsets {
        k: scratchy_ir::KvOffset::Centered,
        v: scratchy_ir::KvOffset::Centered,
    };

    /// `rows` as a step tape with the attention rows' site carrying gpt-oss's trailing sinks
    /// weight — what a sinks attention's rows look like once the codec carries the operand.
    fn sinks_tape(rows: Vec<StepRow>) -> MetalStepTape {
        let mut site = TEST_SITE.clone();
        site.push(RowSource {
            kind: WeightKind::AttnSinks,
            ix: SINKS_IX,
        });
        let mut tape = row_tape(rows);
        for (row, row_site) in tape.backbone.iter().zip(&mut tape.backbone_sources) {
            if let StepRow::Step(
                MetalStep::AttentionViaCache(..)
                | MetalStep::SlidingAttentionViaCache(..)
                | MetalStep::AttnPackedKv(..),
                _,
            ) = row
            {
                *row_site = site.clone();
            }
        }
        tape
    }

    /// The source [`sinks_tape`] names as the attention rows' sink weight.
    const SINKS_IX: SourceIx = SourceIx::new(500);

    /// A layer's KV writer whose K and V carry `offsets`.
    fn kv_writer(layer: u32, class: AttnMask, offsets: scratchy_ir::KvOffsets) -> MetalStep {
        let [q, k, v, q_out, k_out, v_out] = [0, 1, 2, 3, 4, 5].map(Slot::new);
        MetalStep::RopeAppend(
            q,
            k,
            v,
            q_out,
            k_out,
            v_out,
            LayerId::new(layer),
            NeoX,
            class,
            offsets,
            KvWrite::Pool,
        )
    }

    /// `layer`'s attention of `kind`, from q slot 3 into slot 6.
    fn attention(
        kind: fn(Slot, Slot, LayerId, RopeFormTag) -> MetalStep,
        layer: u32,
        pairing: RopeFormTag,
    ) -> MetalStep {
        kind(Slot::new(3), Slot::new(6), LayerId::new(layer), pairing)
    }

    /// The weight kinds a metal step binds. `GptOssMoe` last: `src()` numbers a kind's sources
    /// `10·k + slot` by its index here, so appending keeps every earlier kind's numbers.
    const KINDS: [WeightKind; 12] = [
        WeightKind::Embedding,
        WeightKind::AffineQuantEmbedding,
        WeightKind::RmsNorm,
        WeightKind::LayerNorm,
        WeightKind::Linear,
        WeightKind::CosSin,
        WeightKind::FusedMoe,
        WeightKind::SharedFusedMoe,
        WeightKind::GemmaRouter,
        WeightKind::GemmaSwitchGlu,
        WeightKind::GatedDeltaNet,
        WeightKind::GptOssMoe,
    ];

    /// The source every test row's site names as its `slot`-th `kind` weight: `10·k + slot`, so a
    /// bound `SourceIx` says which `(kind, slot)` the lowering asked for.
    fn src(kind: WeightKind, slot: u32) -> SourceIx {
        let k = KINDS.iter().position(|x| *x == kind).expect("a metal kind");
        SourceIx::new(10 * k as u32 + slot)
    }

    /// Every test row's site: two sources of each kind.
    static TEST_SITE: std::sync::LazyLock<Vec<RowSource>> = std::sync::LazyLock::new(|| {
        let two = |kind: &WeightKind| {
            let kind = kind.clone();
            (0..2).map(move |slot| RowSource {
                kind: kind.clone(),
                ix: src(kind.clone(), slot),
            })
        };
        KINDS.iter().flat_map(two).collect()
    });

    /// The tests' class rotary tables.
    const TEST_ROTARY: RotaryTables = RotaryTables {
        global: SourceIx::new(1000),
        sliding: SourceIx::new(1001),
    };

    /// A test row's sources.
    fn row() -> RowSources<'static> {
        RowSources {
            index: 0,
            site: &TEST_SITE,
            rotary: Some(TEST_ROTARY),
        }
    }

    /// `rows` as a step tape: every row fenced, every row's site [`TEST_SITE`], no lm_head.
    fn row_tape(rows: Vec<StepRow>) -> MetalStepTape {
        MetalStepTape {
            backbone_barriers: vec![Fence::Coherent; rows.len()],
            backbone_sources: vec![TEST_SITE.clone(); rows.len()],
            backbone: rows,
            ..MetalStepTape::default()
        }
    }

    /// `steps` as rows that always run.
    fn plain(steps: &[MetalStep]) -> Vec<StepRow> {
        steps
            .iter()
            .map(|s| StepRow::Step(s.clone(), None))
            .collect()
    }

    /// The tests' bake point: 8 arena slots, the test rotary tables, block capacity 128.
    fn bake_point(
        bucket_m: u32,
        profile: Option<&crate::tape::targets::MetalTargetProfile>,
    ) -> BakePoint<'_> {
        BakePoint {
            chunked: false,
            bucket_m,
            fewest_rows: std::num::NonZeroU32::MIN,
            num_arena_slots: 8,
            rotary: Some(TEST_ROTARY),
            block_cap: 128,
            profile,
            class: profile.map_or(crate::tape::lowered::GenClass::M1, |t| {
                crate::tape::lowered::GenClass::of(t.generation)
            }),
        }
    }

    /// [`coded_with`] under `METAL_GUARD_GATES`: a bucket past the verify rows, or of one row.
    fn coded(writer: MetalStep, attention: MetalStep) -> Vec<StepRow> {
        coded_with(&crate::op_abi::METAL_GUARD_GATES, writer, attention)
    }

    /// A int8-coded layer's rows — `writer`, then `attention` — as the codec steps expand
    /// them from `op_abi::METAL_KV_CODEC` and the folds leave them, each gated by its guard's gate
    /// in `guards` (a bucket's `op_abi::metal_guard_gates`, as the bake realizes them) or dropped
    /// where they drop it: the writer encoding its rows (its encodes folded in), then the
    /// attention's decode or prefill form around it.
    fn coded_with(
        guards: &scratchy_subtile::kv_codec::GuardGates<GuardRun, crate::op_abi::Ungated>,
        writer: MetalStep,
        attention: MetalStep,
    ) -> Vec<StepRow> {
        use crate::op_abi::METAL_KV_CODEC;
        use scratchy_subtile::kv_codec::{After, Before};
        let MetalStep::RopeAppend(q0, k0, v0, q1, k1, v1, wl, wp, wc, offsets, _) = writer else {
            panic!("a coded writer: {writer:?}");
        };
        use MetalStep as S;
        let (decode, q, out, layer, pairing, class) = match attention {
            S::AttentionViaCache(q, o, l, p) => (true, q, o, l, p, Causal),
            S::SlidingAttentionViaCache(q, o, l, p) => (true, q, o, l, p, SW),
            S::AttentionPrefillPaged(q, o, l, p) => (false, q, o, l, p, Causal),
            S::SlidingAttentionPrefillPaged(q, o, l, p) => (false, q, o, l, p, SW),
            other => panic!("a coded attention: {other:?}"),
        };
        let gated = |step, guard| match guards.gate(guard) {
            GuardRun::Gated(gate) => Some(StepRow::Step(step, gate)),
            GuardRun::Dropped => None,
        };
        let codec = METAL_KV_CODEC;
        assert_eq!(codec.after_writer.len(), 2, "the writer's K and V encodes");
        let packed = KvWrite::PoolAndPacked;
        let mut rows = plain(&[S::RopeAppend(
            q0, k0, v0, q1, k1, v1, wl, wp, wc, offsets, packed,
        )]);
        let around = if decode { codec.decode } else { codec.prefill };
        for g in around.before {
            let step = match g.step {
                Before::Stage(operand) => S::KvStage(operand, layer, class),
            };
            rows.extend(gated(step, g.guard));
        }
        rows.extend(gated(attention, around.anchor));
        for g in around.after {
            let step = match g.step {
                After::PackedTwin => S::AttnPackedKv(q, out, layer, pairing, class),
            };
            rows.extend(gated(step, g.guard));
        }
        rows
    }

    /// A cache-only forward plays the commands of the rows the liveness walk keeps: a coded
    /// layer's KV writer and not the attention after it — its stages, its rotations, the
    /// attention itself. A row that writes a cache and is not kept is refused: the walk and the
    /// lowering would disagree on what writes one. Rolled, every iteration of a body plays alike.
    #[test]
    fn a_cache_only_forward_plays_the_rows_the_walk_keeps() {
        let rows = coded(
            kv_writer(0, Causal, LLAMA_KV),
            attention(MetalStep::AttentionPrefillPaged, 0, NeoX),
        );
        let n = rows.len();
        let mut tape = row_tape(rows.clone());
        tape.backbone_live = cache_plays(
            &std::iter::once(true)
                .chain([false].repeat(n - 1))
                .collect::<Vec<_>>(),
        );
        let lowered = lower_subtile_tape_to_metal(&tape, &int8_consts(), bake_point(64, None))
            .expect("lowers");
        let commands = lowered.commands_expanded();
        let live: Vec<bool> = (lowered.live_expanded().iter())
            .map(|p| p.cache_writes)
            .collect();
        assert_eq!(commands[0].lowered().kernel, KernelId::RopeAppend);
        assert!(live[0] && writes_cache(&commands[0]));
        let (played, skipped): (Vec<_>, Vec<_>) = commands.iter().zip(&live).partition(|p| *p.1);
        assert_eq!(played.len(), 1, "the writer alone");
        assert!(
            (skipped.iter())
                .any(|(c, _)| c.lowered().kernel == KernelId::AttentionPrefillSdpaPaged),
            "the attention is skipped"
        );

        let mut refused = row_tape(rows);
        refused.backbone_live = cache_plays(&vec![false; n]);
        let err = lower_subtile_tape_to_metal(&refused, &int8_consts(), bake_point(64, None));
        assert!(matches!(
            err,
            Err(LoweringError::CacheWriterSkipped { index: 0 })
        ));

        let period = lowered.commands.len() as u32;
        let rolled = LoweredMetalTape {
            loops: Box::leak(Box::new([crate::tape::lowered::TapeLoop {
                start: 0,
                period,
                iters: 3,
                layer_stride: 1,
            }])),
            ..lowered
        };
        let rolled_live: Vec<bool> = (rolled.live_expanded().iter())
            .map(|p| p.cache_writes)
            .collect();
        assert_eq!(rolled_live, live.repeat(3));
    }

    /// A tape's rows as the cache play's walk keeps them, every row in the result play.
    fn cache_plays(cache_writes: &[bool]) -> Vec<PlayLive> {
        (cache_writes.iter())
            .map(|&cache_writes| PlayLive {
                cache_writes,
                result: true,
                rebuild: false,
                lm_head: false,
            })
            .collect()
    }

    /// Lower one coded layer — the KV writer, then its attention — at `bucket_m`.
    fn lower_int8_layer(attention: MetalStep, bucket_m: u32) -> LoweredMetalTape {
        let rows = coded(kv_writer(0, Causal, LLAMA_KV), attention);
        lower_int8(&int8_consts(), rows, bucket_m)
    }

    fn lower_int8(p: &ModelFacts, rows: Vec<StepRow>, bucket_m: u32) -> LoweredMetalTape {
        try_lower_int8(p, rows, bucket_m).expect("lower_subtile_tape_to_metal")
    }

    fn try_lower_int8(
        p: &ModelFacts,
        rows: Vec<StepRow>,
        bucket_m: u32,
    ) -> Result<LoweredMetalTape, LoweringError> {
        lower_subtile_tape_to_metal(&row_tape(rows), p, bake_point(bucket_m, None))
    }

    /// A one-row step's decode attention running its KV writer lowers to ONE attention command:
    /// the attention's, plus the writer's rotation (`ATTN_FOLD`, from the writer's slots 3 / 6)
    /// and the writer's raw K and V, positions, rotary table and slot mapping, where
    /// `FOLD_WRITER_BINDINGS` places them. It is the only KV writer a coded tape needs. Any other
    /// bucket refuses it. Coded, the fold rides the int8 split pair: the split's writer
    /// threadgroup, one past its splits, encodes the row, and the combine follows it.
    #[test]
    fn roped_attention_lowers_to_one_command_in_the_one_row_bucket() {
        use crate::tape::step::RopedAttention;
        let packed =
            MetalStep::AttnPackedKv(Slot::new(3), Slot::new(6), LayerId::new(0), NeoX, Causal);
        let fold_tape = |writer: &MetalStep, attention: &MetalStep| MetalStepTape {
            backbone: plain(&[MetalStep::RopedAttention(Box::new(RopedAttention {
                writer: writer.clone(),
                attention: attention.clone(),
                writer_sources: TEST_SITE.len(),
            }))]),
            backbone_barriers: vec![Fence::Coherent],
            backbone_sources: vec![[TEST_SITE.clone(), TEST_SITE.clone()].concat()],
            ..MetalStepTape::default()
        };
        let rewrite = |write| {
            let MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, pr, c, o, _) =
                kv_writer(0, Causal, LLAMA_KV)
            else {
                unreachable!()
            };
            MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, pr, c, o, write)
        };
        let constant = |c: &LoweredCommand, slot: u16| {
            c.constants.iter().find(|k| k.index == slot).map(|k| k.bits)
        };
        // Dense: the one-pass attention running its writer.
        let p = tp();
        let writer = rewrite(KvWrite::Pool);
        let tape = fold_tape(&writer, &attention(MetalStep::AttentionViaCache, 0, NeoX));
        let lowered = lower_subtile_tape_to_metal(&tape, &p, bake_point(1, None))
            .expect("a one-row fold lowers");
        assert_eq!(lowered.commands.len(), 1, "one command");
        let (cmd, w) = (
            &lowered.commands.get(0).lowered(),
            lower_int8(&p, plain(&[writer]), 1),
        );
        let writer = &w.commands.get(0).lowered();
        assert_eq!(cmd.kernel, KernelId::AttentionViaCache);
        assert_eq!(constant(cmd, ATTN_FOLD.0), constant(writer, 3));
        assert_eq!(constant(cmd, ATTN_FOLD.1), constant(writer, 6));
        let bound = |i: u8| cmd.bindings.iter().any(|b| b.index() == i);
        for i in [13, 17, 18, 19, 21] {
            assert!(bound(i), "binding {i}");
        }
        assert!(matches!(
            lower_subtile_tape_to_metal(&tape, &p, bake_point(2, None)),
            Err(LoweringError::OneRowFold { bucket_m: 2 })
        ));
        // Int8: the split pair, the split carrying the writer's rotation, raw rows and the
        // int8 store, one writer threadgroup past its splits.
        let p = int8_consts();
        let writer = rewrite(KvWrite::PoolAndPacked);
        let tape = fold_tape(&writer, &packed);
        let lowered = lower_subtile_tape_to_metal(&tape, &p, bake_point(1, None))
            .expect("a one-row fold lowers");
        let kernels: Vec<KernelId> = (lowered.commands.iter())
            .map(|c| c.lowered().kernel)
            .collect();
        assert_eq!(
            kernels,
            [
                KernelId::AttentionDecodeInt8,
                KernelId::AttentionDecodeCombine,
            ]
        );
        let split = &lowered.commands.get(0).lowered();
        let w = lower_int8(&p, plain(&[writer]), 1);
        let writer = &w.commands.get(0).lowered();
        assert_eq!(constant(split, ATTN_FOLD.0), constant(writer, 3));
        assert_eq!(constant(split, ATTN_FOLD.1), constant(writer, 6));
        let bound = |i: u8| split.bindings.iter().any(|b| b.index() == i);
        for i in [7, 8, 9, 10, 13, 17, 18, 19, 21] {
            assert!(bound(i), "binding {i}");
        }
        assert!(!bound(20) && !bound(22));
        let splits = (128 * a(&p).global().page().get()).div_ceil(AppleSilicon::DECODE_SPLIT_KEYS);
        assert_eq!(split.dispatch.threadgroups.2, splits + 1);
        assert!(matches!(
            lower_subtile_tape_to_metal(&tape, &p, bake_point(2, None)),
            Err(LoweringError::OneRowFold { bucket_m: 2 })
        ));
    }

    /// A GDN layer's commands by the step they serve. A geometry the one-command decode covers
    /// runs it on decode steps and its conv, scan and norm on the rest — the scan the
    /// block-staged pipelined kernel where that covers the geometry too, else the simd mapping;
    /// a one-row bucket, all decode steps, runs the decode command alone. Without the decode
    /// command a pipelined geometry twins its scan (simd on decode steps, pipelined on the rest)
    /// between the ungated conv and norm, and any other keeps the ungated chain. A drafting
    /// model's steps may replay or record, which only the conv and the simd scan run: the decode
    /// command and the pipelined scan take the plain steps, the simd scan every other, at every
    /// bucket — a one-row bucket's too. Pure-CPU lowering checks.
    #[test]
    fn gdn_lowers_by_the_step_it_serves() {
        use crate::tape::lowered::RuntimeGate::{
            All, Any, OnlyIfDecodeStep, OnlyIfPlainGdn, OnlyIfPlainGdnRows, UnlessDecodeStep,
            UnlessPlainGdn,
        };
        let drafting = |(nk, nv, hk, hv): (u32, u32, u32, u32), bucket_m, spec_drafts| {
            let p = with(tp(), |x| {
                x.gdn = Some(gdn_at(nk, nv, hk, hv));
                x.spec_drafts = (spec_drafts > 0).then(|| NumDrafts::new(spec_drafts));
            });
            let step = MetalStep::GatedDeltaNet(
                Slot::new(0),
                Slot::new(1),
                Slot::new(2),
                Slot::new(3),
                Slot::new(4),
                LayerId::new(0),
            );
            lower_int8(&p, plain(&[step]), bucket_m)
                .commands
                .iter()
                .collect::<Vec<GatedCommand>>()
        };
        let lowered = |geometry, bucket_m| drafting(geometry, bucket_m, 0);
        let shape = |c: &[GatedCommand]| -> Vec<(&str, Option<_>)> {
            c.iter().map(|c| (c.lowered().function, c.gate)).collect()
        };
        let (only, unless) = (Some(OnlyIfDecodeStep), Some(UnlessDecodeStep));
        let (decode, conv) = ("gdn_decode_bf16", "gdn_conv1d_varlen_bf16");
        let (simd, pipe) = ("gdn_scan_simd_bf16", "gdn_scan_pipelined_bf16");
        // head_v 128 (a power of two in [32, 256]) lowers the norm's simdgroup
        // form; head_v 48 (not a power of two) its threadgroup form.
        let (norm, norm_tg) = ("gdn_rms_norm_gated_simd_bf16", "gdn_rms_norm_gated_bf16");
        // qwen3.6-27b's geometry (nk=16, nv=48, hk=hv=128): both kernels cover it.
        let q27 = lowered((16, 48, 128, 128), 64);
        let want = [
            (decode, only),
            (conv, unless),
            (pipe, unless),
            (norm, unless),
        ];
        assert_eq!(shape(&q27), want);
        let d = &q27[0].lowered().dispatch;
        assert_eq!(
            (d.threadgroups, d.threads_per_threadgroup),
            ((1, 16, 1), (1024, 1, 1))
        );
        let d = &q27[2].lowered().dispatch;
        assert_eq!(
            (d.threadgroups, d.threads_per_threadgroup),
            ((48 * 128 / 32, 1, 1), (128, 1, 1))
        );
        let d = &q27[3].lowered().dispatch;
        // The simdgroup form: 48 value heads (divisible by four) pack four rows a
        // threadgroup of four simdgroups — a quarter the threadgroups, the same
        // 128 threads.
        assert_eq!(
            (d.threadgroups, d.threads_per_threadgroup),
            ((64 * 48 / 4, 1, 1), (128, 1, 1))
        );
        assert_eq!(shape(&lowered((16, 48, 128, 128), 1)), [(decode, None)]);
        // head_k 64: the decode command, then the chain with its simd scan.
        let want = [
            (decode, only),
            (conv, unless),
            (simd, unless),
            (norm, unless),
        ];
        assert_eq!(shape(&lowered((2, 6, 64, 128), 64)), want);
        // Eight value heads a key head (past the decode command's 1024 threads): no decode
        // command; the scan's twins, sharing the simd command's bindings — only the dispatch
        // shape differs.
        let twins = lowered((1, 8, 128, 128), 64);
        let want = [(conv, None), (simd, only), (pipe, unless), (norm, None)];
        assert_eq!(shape(&twins), want);
        assert_eq!(twins[1].lowered().bindings, twins[2].lowered().bindings);
        // head_v 48: no decode command, and not a whole number of the pipelined scan's 32-row
        // threadgroups — the simd scan alone; neither kernel covers head_k 64 either.
        let want = [(conv, None), (simd, None), (norm_tg, None)];
        assert_eq!(shape(&lowered((2, 4, 128, 48), 64)), want);
        assert_eq!(shape(&lowered((2, 4, 64, 48), 64)), want);

        // A drafting model.
        let plain_decode = Some(All(&[OnlyIfDecodeStep, OnlyIfPlainGdn]));
        let plain_prefill = Some(All(&[UnlessDecodeStep, OnlyIfPlainGdn]));
        let not_plain_decode = Some(Any(&[UnlessDecodeStep, UnlessPlainGdn]));
        let (plain, replays) = (Some(OnlyIfPlainGdn), Some(UnlessPlainGdn));
        // Beside the simd scan, the pipelined scan's twin takes a prefill chunk's rows.
        let beside = Some(All(&[UnlessPlainGdn, OnlyIfPlainGdnRows]));
        let q27 = drafting((16, 48, 128, 128), 64, 2);
        let want = [
            (decode, plain_decode),
            (conv, not_plain_decode),
            (simd, replays),
            (pipe, plain_prefill),
            (pipe, beside),
            (norm, not_plain_decode),
        ];
        assert_eq!(shape(&q27), want);
        // The kernels share the scan's geometry (0-4); only the simd scan, which replays and
        // records, takes the drafts (8) and binds the draft lanes' records (11) — the conv their
        // checkpoints (8). The plain steps' kernels lay a slot out as without drafts: the decode
        // command's conv width and eps follow the geometry at 5 and 6, the pipelined scan's block
        // at 5, and the pipelined scan binds the simd scan's buffers but the lanes.
        let constants = |i: usize| q27[i].lowered().constants;
        let geometry = &constants(2)[..5];
        assert_eq!(
            constants(2)[5],
            ConstantValue::uint(GDN_SCAN_DRAFTS_SLOT, 2)
        );
        assert_eq!(constants(0)[..5], *geometry);
        assert_eq!(
            constants(0)[5..],
            [
                // `gdn_at`'s convolution width.
                ConstantValue::uint(5, 4),
                ConstantValue::float(6, tp().eps().get())
            ]
        );
        assert_eq!(
            constants(3),
            [geometry, &[ConstantValue::uint(10, GDN_PIPE_TB)][..]].concat()
        );
        // The simd scan leaves a prefill chunk's rows to the pipelined scan, whose twin beside it
        // takes only those.
        assert_eq!(
            constants(2)[6..],
            [ConstantValue::boolean(
                GDN_SCAN_PLAIN_ROWS_PIPELINED_SLOT,
                true
            )]
        );
        assert_eq!(
            constants(4),
            [
                constants(3),
                &[ConstantValue::boolean(GDN_PIPE_BESIDE_SIMD_SLOT, true)][..]
            ]
            .concat()
        );
        assert_eq!(q27[4].lowered().bindings, q27[3].lowered().bindings);
        let lanes = |i: usize, kind: fn(LayerId) -> RuntimeBindingKind, index: u8| {
            let lane = Binding::Runtime {
                kind: kind(LayerId::new(0)),
                binding_index: index,
            };
            q27[i].lowered().bindings.contains(&lane)
        };
        let conv_lanes = |layer| RuntimeBindingKind::GdnConvLanes { layer };
        let ssm_lanes = |layer| RuntimeBindingKind::GdnSsmLanes { layer };
        assert!(lanes(1, conv_lanes, 8) && lanes(2, ssm_lanes, 11));
        assert!(!lanes(0, ssm_lanes, 11) && !lanes(3, ssm_lanes, 11));
        let simd_bindings: Vec<_> = (q27[2].lowered().bindings.iter())
            .filter(|b| {
                !matches!(
                    b,
                    Binding::Runtime {
                        kind: RuntimeBindingKind::GdnSsmLanes { .. },
                        ..
                    }
                )
            })
            .copied()
            .collect();
        assert_eq!(q27[3].lowered().bindings, simd_bindings);
        let want = [
            (decode, plain),
            (conv, replays),
            (simd, replays),
            (norm, replays),
        ];
        assert_eq!(shape(&drafting((16, 48, 128, 128), 1, 2)), want);
        let want = [
            (decode, plain_decode),
            (conv, not_plain_decode),
            (simd, not_plain_decode),
            (norm, not_plain_decode),
        ];
        assert_eq!(shape(&drafting((2, 6, 64, 128), 64, 2)), want);
        const SIMD_STEPS: crate::tape::lowered::RuntimeGate =
            Any(&[OnlyIfDecodeStep, UnlessPlainGdn]);
        let want = [
            (conv, None),
            (simd, Some(SIMD_STEPS)),
            (pipe, plain_prefill),
            (pipe, Some(All(&[SIMD_STEPS, OnlyIfPlainGdnRows]))),
            (norm, None),
        ];
        assert_eq!(shape(&drafting((1, 8, 128, 128), 64, 2)), want);
        let want = [(conv, None), (simd, None), (norm_tg, None)];
        assert_eq!(shape(&drafting((2, 4, 128, 48), 64, 2)), want);
        assert_eq!(shape(&drafting((2, 4, 64, 48), 64, 2)), want);
    }

    /// The un-rotated KV writer coded (`KvWrite::PoolAndPacked`, Nemotron-H's): its one
    /// `kv_append` command carries the rope writer's encode switch (slot 10) and binds the
    /// layer's int8 store at 16-19. Plain (a dense model), it carries neither. Its layer's int8
    /// decode lowers after it. Pure-CPU lowering checks.
    #[test]
    fn a_coded_kv_append_encodes_as_it_writes() {
        let writer = |offsets, write| {
            MetalStep::KvAppend(
                Slot::new(1),
                Slot::new(2),
                LayerId::new(0),
                Causal,
                offsets,
                write,
            )
        };
        let lower = |step: MetalStep| try_lower_int8(&int8_consts(), plain(&[step]), 1);
        let coded = lower(writer(LLAMA_KV, KvWrite::PoolAndPacked)).expect("lowers");
        let c = &coded.commands.get(0).lowered();
        assert_eq!((c.library, coded.commands.len()), ("kv_append", 1));
        let slot = |i: u16| c.constants.iter().find(|k| k.index == i).map(|k| k.bits);
        assert_eq!(
            (10..15).map(slot).collect::<Vec<_>>(),
            [Some(1), None, None, None, None]
        );
        let mut int8: Vec<u8> = c
            .bindings
            .iter()
            .map(|b| b.index())
            .filter(|&i| i >= 16)
            .collect();
        int8.sort_unstable();
        assert_eq!(int8, [16, 17, 18, 19]);
        // Plain on a dense model (a coded model refuses a writer that encodes nothing).
        let plain_writer = try_lower_int8(&tp(), plain(&[writer(LLAMA_KV, KvWrite::Pool)]), 1);
        let plain_writer = plain_writer.expect("lowers");
        let c = &plain_writer.commands.get(0).lowered();
        assert!(c.constants.iter().all(|k| k.index < 10));
        assert!(c.bindings.iter().all(|b| b.index() < 16));
        // The layer's int8 decode, after its coded writer: the split pair.
        let twin =
            MetalStep::AttnPackedKv(Slot::new(3), Slot::new(6), LayerId::new(0), NeoX, Causal);
        let rows = plain(&[writer(LLAMA_KV, KvWrite::PoolAndPacked), twin]);
        let layer = try_lower_int8(&int8_consts(), rows, 1).expect("the coded layer lowers");
        let kernels: Vec<KernelId> = layer.commands.iter().map(|c| c.lowered().kernel).collect();
        assert_eq!(
            kernels,
            [
                KernelId::KvAppend,
                KernelId::AttentionDecodeInt8,
                KernelId::AttentionDecodeCombine,
            ]
        );
    }

    /// A Mamba-2 layer lowers to the GDN kernels in their Mamba-2 forms: the conv over the
    /// in-projection's `xBC` columns with its bias; the gating then the per-thread scan (state
    /// 16, ungated: a decode step is the same chain over one row a sequence), or — state 128 —
    /// the simd scan reading `dt` off the row itself on a decode step and the pipelined scan in
    /// its selective form on every other; the gate-before-norm per group. The constants and
    /// bindings are the ones `tests/mamba2_test.rs` dispatches against its CPU reference.
    /// Pure-CPU lowering checks.
    #[test]
    fn mamba2_lowers_the_gdn_kernels_in_their_mamba2_forms() {
        use ConstantValue as C;
        use WeightTensor as T;
        let lowered = |(groups, heads, state, head_dim): (u32, u32, u32, u32), bucket_m| {
            let p = with(tp(), |x| {
                x.gdn = Some(Gdn::new(
                    GdnHeads::new(groups),
                    GdnHeads::new(heads),
                    GdnHeadDim::new(state),
                    GdnHeadDim::new(head_dim),
                    ConvKernel::new(4),
                    ConvDim::new((heads * head_dim + 2 * groups * state) as usize),
                ))
            });
            let step = MetalStep::Mamba2(Slot::new(0), Slot::new(1), LayerId::new(0));
            lower_int8(&p, plain(&[step]), bucket_m)
                .commands
                .iter()
                .collect::<Vec<GatedCommand>>()
        };
        // A binding as (index, what it binds), the scratch by its region's order.
        let binds = |c: &GatedCommand| -> Vec<(u8, String)> {
            let mut b: Vec<(u8, String)> = c
                .lowered()
                .bindings
                .iter()
                .map(|b| match *b {
                    Binding::ArenaSlot {
                        slot,
                        binding_index,
                    } => (binding_index, format!("arena {slot}")),
                    Binding::MoeScratch {
                        binding_index,
                        byte_offset,
                    } => (binding_index, format!("scratch {byte_offset}")),
                    Binding::Source {
                        which,
                        binding_index,
                        ..
                    } => (binding_index, format!("{which:?}")),
                    Binding::Runtime {
                        kind,
                        binding_index,
                    } => (binding_index, format!("{kind:?}")),
                    ref other => panic!("unexpected binding {other:?}"),
                })
                .collect();
            b.sort();
            b
        };
        let named = |pairs: &[(u8, &str)]| -> Vec<(u8, String)> {
            pairs.iter().map(|&(i, s)| (i, s.to_owned())).collect()
        };
        let state = [
            "GdnSsmState { layer: LayerId(0) }",
            "CuSeqlensQ",
            "GdnStateIndices",
            "GdnIsFresh",
        ];
        for bucket_m in [1, 64] {
            // The parity-tiny geometry: in-projection row 128 + 192 + 8 = 328.
            let tiny = lowered((2, 8, 16, 16), bucket_m);
            let functions: Vec<_> = tiny
                .iter()
                .map(|c| (c.lowered().function, c.gate))
                .collect();
            assert_eq!(
                functions,
                [
                    ("gdn_conv1d_varlen_bf16", None),
                    ("gdn_gating_bf16", None),
                    ("gdn_scan_varlen_f32", None),
                    ("gdn_rms_norm_gated_simd_bf16", None),
                ]
            );
            assert_eq!(
                tiny[0].lowered().constants,
                [
                    C::uint(0, 192),
                    C::uint(1, 4),
                    C::uint(5, 0),
                    C::uint(2, 328),
                    C::uint(3, 128),
                    C::boolean(4, true),
                    C::uint(6, 32)
                ]
            );
            let conv_out = "scratch 0".to_owned();
            let mut want = named(&[
                (1, "arena 0"),
                (2, &format!("{:?}", T::GdnConv1d)),
                (3, "GdnConvState { layer: LayerId(0) }"),
                (4, "CuSeqlensQ"),
                (5, "GdnStateIndices"),
                (6, "GdnIsFresh"),
                (7, &format!("{:?}", T::GdnConvBias)),
            ]);
            want.insert(0, (0, conv_out.clone()));
            assert_eq!(binds(&tiny[0]), want);
            assert_eq!(
                tiny[1].lowered().constants,
                [
                    C::uint(0, bucket_m * 8),
                    C::uint(1, 8),
                    C::boolean(2, true),
                    C::uint(3, 328),
                    C::uint(4, 320)
                ]
            );
            let gating = binds(&tiny[1]);
            assert_eq!(
                gating[2..],
                named(&[
                    (2, "arena 0"),
                    (3, "arena 0"),
                    (4, "GdnALog"),
                    (5, "GdnDtBias")
                ])
            );
            let scan_constants = [
                C::uint(0, 2),
                C::uint(1, 8),
                C::uint(2, 16),
                C::uint(3, 16),
                C::float(4, 0.25),
                C::uint(8, 0),
                C::boolean(5, true),
            ];
            assert_eq!(tiny[2].lowered().constants, scan_constants);
            let scan = binds(&tiny[2]);
            assert_eq!(scan[1], (1, conv_out.clone()));
            // The scan reads the gating's g and dt regions.
            assert_eq!(scan[2], (2, gating[0].1.clone()));
            assert_eq!(scan[3], (3, gating[1].1.clone()));
            assert_eq!(
                scan[4..8],
                named(&[(4, state[0]), (5, state[1]), (6, state[2]), (7, state[3])])
            );
            assert_eq!(scan[8], (8, "GdnSkip".to_owned()));
            assert_eq!(
                tiny[3].lowered().constants,
                [
                    C::uint(0, 64),
                    C::uint(1, bucket_m * 2),
                    C::float(2, tp().eps().get()),
                    C::uint(3, 328),
                    C::uint(4, 2),
                    C::boolean(5, true),
                    // Two groups a token is not a multiple of four: the simdgroup
                    // form takes one row a threadgroup, its baseline exact.
                    C::uint(6, 1)
                ]
            );
            let norm = binds(&tiny[3]);
            assert_eq!(norm[0], (0, "arena 1".to_owned()));
            assert_eq!(norm[1], (1, scan[0].1.clone()));
            assert_eq!(norm[2..], named(&[(2, "arena 0"), (3, "GdnNorm")]));

            // The real checkpoints' state: dt at the row's last 64 columns. A decode step's one
            // row a sequence is the simd scan's; every other step — a prefill chunk — the
            // pipelined scan's, in its selective form (state 128, head_dim 64: its geometry).
            let real = lowered((8, 64, 128, 64), bucket_m);
            let functions: Vec<_> = real
                .iter()
                .map(|c| (c.lowered().function, c.gate))
                .collect();
            let routed: &[_] = match bucket_m {
                1 => &[
                    ("gdn_conv1d_varlen_bf16", None),
                    ("gdn_scan_simd_bf16", None),
                    ("gdn_rms_norm_gated_bf16", None),
                ],
                _ => &[
                    ("gdn_conv1d_varlen_bf16", None),
                    ("gdn_scan_simd_bf16", Some(RuntimeGate::OnlyIfDecodeStep)),
                    (
                        "gdn_scan_pipelined_bf16",
                        Some(RuntimeGate::UnlessDecodeStep),
                    ),
                    ("gdn_rms_norm_gated_bf16", None),
                ],
            };
            assert_eq!(functions, routed);
            let (inner, conv_dim) = (64 * 64, 64 * 64 + 2 * 8 * 128);
            let row = inner + conv_dim + 64;
            let geometry = [
                C::uint(0, 8),
                C::uint(1, 64),
                C::uint(2, 128),
                C::uint(3, 64),
                C::float(4, 128f32.powf(-0.5)),
            ];
            let simd_constants = [
                &geometry[..],
                &[
                    C::uint(8, 0),
                    C::boolean(5, true),
                    C::uint(6, row),
                    C::uint(7, inner + conv_dim),
                    C::boolean(9, true),
                ],
            ]
            .concat();
            assert_eq!(real[1].lowered().constants, simd_constants);
            if bucket_m > 1 {
                // The pipelined scan: the simd scan's selective form at 5-7, its block at 10;
                // the simd scan's bindings, `D` at 10 among them.
                let pipe = &real[2].lowered();
                let pipe_constants = [
                    &geometry[..],
                    &[
                        C::boolean(5, true),
                        C::uint(6, row),
                        C::uint(7, inner + conv_dim),
                        C::uint(10, GDN_PIPE_TB),
                    ],
                ]
                .concat();
                assert_eq!(pipe.constants, pipe_constants);
                assert_eq!(pipe.bindings, real[1].lowered().bindings);
                assert_eq!(
                    (
                        pipe.dispatch.threadgroups,
                        pipe.dispatch.threads_per_threadgroup
                    ),
                    ((64 * 64 / 32, 1, 1), (128, 1, 1))
                );
            }
            let simd = binds(&real[1]);
            assert_eq!(simd[2..4], named(&[(2, "arena 0"), (3, "arena 0")]));
            assert_eq!(
                simd[4..8],
                named(&[(4, state[0]), (5, state[1]), (6, state[2]), (7, state[3])])
            );
            assert_eq!(
                simd[8..],
                named(&[(8, "GdnALog"), (9, "GdnDtBias"), (10, "GdnSkip")])
            );
            let d = &real[1].lowered().dispatch;
            assert_eq!(
                (d.threadgroups, d.threads_per_threadgroup),
                ((1, 64 * 64 / 4, 1), (32, 4, 1))
            );
            let d = &real[real.len() - 1].lowered().dispatch;
            assert_eq!(
                (d.threadgroups, d.threads_per_threadgroup),
                ((bucket_m * 8, 1, 1), (256, 1, 1))
            );
        }
    }

    /// A dense model's tape carries no int8 command and gates nothing on the step shape: the
    /// codec pass runs only on a model built with it, so its layers lower as written. Pure-CPU
    /// lowering checks — never submit a Metal command buffer.
    #[test]
    fn dense_codec_lowers_no_int8_commands() {
        assert_eq!(tp().kv_codec(), scratchy_ir::KvCodec::Dense);
        for (attention, bucket_m) in [
            (attention(MetalStep::AttentionViaCache, 0, Interleaved), 1),
            (attention(MetalStep::AttentionPrefillPaged, 0, NeoX), 64),
        ] {
            let rows = plain(&[kv_writer(0, Causal, LLAMA_KV), attention.clone()]);
            let tape = lower_int8(&tp(), rows, bucket_m);
            assert!(
                tape.commands.iter().all(|c| !matches!(
                    c.lowered().kernel,
                    KernelId::KvStage | KernelId::AttentionDecodeInt8
                )),
                "{attention:?}"
            );
            assert!(tape.commands.iter().all(|c| !matches!(
                c.gate,
                Some(RuntimeGate::OnlyIfDecodeStep | RuntimeGate::UnlessDecodeStep)
            )));
        }
    }

    /// An int8 model whose backbone binds the KV cache but compresses none of it does not lower:
    /// a hybrid model's sliding layers alone stay fp16, so nothing would write the stores its
    /// factory provisions.
    #[test]
    fn int8_that_compresses_nothing_does_not_lower() {
        let p = with_attention(
            int8_consts(),
            TP_GEOM,
            geom(32, 1, 512, 128, 32),
            Some(1024),
            KvRope::AtWrite,
        );
        let rows = plain(&[
            kv_writer(1, SW, LLAMA_KV),
            attention(MetalStep::SlidingAttentionViaCache, 1, Interleaved),
        ]);
        assert!(matches!(
            try_lower_int8(&p, rows, 1),
            Err(LoweringError::Int8CompressesNothing)
        ));
    }

    /// A codec row's guard reaches every command of it with the gate VALUE
    /// `op_abi::METAL_GUARD_GATES` declares, and `lower_subtile_tape_to_metal` carries it.
    /// Pure-CPU lowering checks — never submit a Metal command buffer.
    ///
    /// Decode: no staging; the plain attention runs only off decode steps and the split pair —
    /// the per-KV-head kernel and its combine, the int8 store's bindings on the first — only on
    /// them.
    #[test]
    fn decode_int8_reads_the_store_without_staging() {
        use crate::tape::lowered::RuntimeGate::{self, OnlyIfDecodeStep, UnlessDecodeStep};
        let rows = coded(
            kv_writer(0, Causal, LLAMA_KV),
            attention(MetalStep::AttentionViaCache, 0, Interleaved),
        );
        let steps = |tape: &LoweredMetalTape| {
            tape.commands
                .iter()
                .map(|c| (c.lowered().kernel, c.gate))
                .collect::<Vec<(KernelId, Option<RuntimeGate>)>>()
        };
        let p = int8_consts();
        let tape = lower_int8(&p, rows, 1);
        assert_eq!(
            steps(&tape),
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
                (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
                (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
            ]
        );
        let (fp16, split, combine) = (
            &tape.commands.get(1).lowered(),
            &tape.commands.get(2).lowered(),
            &tape.commands.get(3).lowered(),
        );
        // A threadgroup a (query-head group, split) of head_dim threads — the fixture's group of
        // 8 a KV head's — its combine one a query head of two simdgroups — head_dim 64's share
        // of every lane's elements.
        let splits = (128 * a(&p).global().page().get()).div_ceil(AppleSilicon::DECODE_SPLIT_KEYS);
        assert_eq!(
            (
                split.dispatch.threadgroups,
                split.dispatch.threads_per_threadgroup
            ),
            (
                (1, a(&p).global().kv_heads().get(), splits),
                (a(&p).global().head_dim().get(), 1, 1)
            )
        );
        assert_eq!(
            (
                combine.dispatch.threadgroups,
                combine.dispatch.threads_per_threadgroup
            ),
            ((1, a(&p).q_heads().get(), 1), (64, 1, 1))
        );
        // The split takes the plain set less its baked heads (slot 16), then the int8 switch,
        // the rung's split count, the combine's simdgroups (two at head_dim 64), and its own heads
        // and key group; the combine the same less its heads and key group.
        let mut dense = fp16.constants.to_vec();
        assert_eq!(dense.pop(), Some(ConstantValue::uint(16, 8)));
        assert_eq!(split.constants[..dense.len()], *dense);
        assert_eq!(
            split.constants[dense.len()..],
            [
                ConstantValue::uint(13, 1),
                ConstantValue::uint(18, splits),
                ConstantValue::uint(25, 2),
                ConstantValue::uint(16, 8),
                ConstantValue::uint(24, 1),
            ]
        );
        assert_eq!(
            *combine.constants,
            [
                dense,
                vec![
                    ConstantValue::uint(13, 1),
                    ConstantValue::uint(18, splits),
                    ConstantValue::uint(25, 2),
                ]
            ]
            .concat()
        );
        // The split binds the plain set, then the int8 store and the slot mapping, then the
        // partials at the op scratch's front; the combine the output and the partials.
        assert_eq!(split.bindings[..fp16.bindings.len()], *fp16.bindings);
        let layer = crate::tape::ids::LayerId::new(0);
        let n = fp16.bindings.len();
        let int8_kinds: Vec<(u8, RuntimeBindingKind)> = split.bindings[n..n + 5]
            .iter()
            .map(|b| match b {
                Binding::Runtime {
                    kind,
                    binding_index,
                } => (*binding_index, *kind),
                other => panic!("int8 attention binding {other:?} is not a runtime buffer"),
            })
            .collect();
        assert_eq!(
            int8_kinds,
            [
                (7, RuntimeBindingKind::KvCodesK { layer }),
                (8, RuntimeBindingKind::KvCodesV { layer }),
                (9, RuntimeBindingKind::KvScalesK { layer }),
                (10, RuntimeBindingKind::KvScalesV { layer }),
                (13, RuntimeBindingKind::SlotMapping { layer }),
            ]
        );
        let partials = scratch_at(16, 0);
        assert_eq!(split.bindings.last(), Some(&partials));
        let output = (split.bindings.iter()).filter(|b| b.index() == 0).copied();
        assert_eq!(
            *combine.bindings,
            output.chain([partials]).collect::<Vec<_>>()
        );
    }

    /// A sinks attention's int8 decode keeps the dense command's sink column: the dense
    /// `AttentionViaCache` dispatch carries the sink const (slot 21) and the sinks weight binding
    /// (slot 16), and the combine after the split carries them both (its slot 17). A decode that
    /// drops the column diverges from prefill: gpt-oss echoes.
    #[test]
    fn decode_int8_keeps_the_attention_sinks() {
        use crate::tape::ids::LayerId;
        use crate::tape::kernel_bindings::COMBINE_SINKS_SLOT;
        use crate::tape::lowered::{Binding, WeightTensor};
        let tape = sinks_tape(coded(
            kv_writer(0, Causal, LLAMA_KV),
            attention(MetalStep::AttentionViaCache, 0, Interleaved),
        ));
        let tape = lower_subtile_tape_to_metal(&tape, &int8_consts(), bake_point(1, None))
            .expect("lower_subtile_tape_to_metal");
        let find = |k| {
            tape.commands
                .iter()
                .map(|c| c.lowered())
                .find(|c| c.kernel == k)
                .expect("the command")
        };
        let (fp16, combine) = (
            find(KernelId::AttentionViaCache),
            find(KernelId::AttentionDecodeCombine),
        );
        let sink_const = ConstantValue::uint(21, 1);
        let sinks = |binding_index| Binding::Source {
            ix: SINKS_IX,
            which: WeightTensor::Weight,
            layer: LayerId::new(0),
            binding_index,
        };
        assert!(fp16.constants.contains(&sink_const) && combine.constants.contains(&sink_const));
        assert!(fp16.bindings.contains(&sinks(16)));
        assert!(combine.bindings.contains(&sinks(COMBINE_SINKS_SLOT)));
    }

    /// A full-attention sinks decode (gpt-oss's) takes the split pair, the sink column joining
    /// in the combine: the combine carries the twin's sink const and binds the layer's sinks at
    /// its slot 17, after the partials; the split takes neither — its slot 16 is the partials,
    /// and without the const its `ATTN_SINKS` folds away, the same specialization every other
    /// model's split runs. The successor of the twin's contract on this route: a decode that
    /// drops the sink column is the bug that made gpt-oss echo.
    #[test]
    fn decode_int8_split_binds_the_sinks_on_the_combine() {
        use crate::tape::ids::LayerId;
        use crate::tape::kernel_bindings::COMBINE_SINKS_SLOT;
        use crate::tape::lowered::RuntimeGate::{OnlyIfDecodeStep, UnlessDecodeStep};
        use crate::tape::lowered::{Binding, WeightTensor};
        let tape = sinks_tape(coded(
            kv_writer(0, Causal, LLAMA_KV),
            attention(MetalStep::AttentionViaCache, 0, Interleaved),
        ));
        let tape = lower_subtile_tape_to_metal(&tape, &int8_consts(), bake_point(1, None))
            .expect("lower_subtile_tape_to_metal");
        let steps: Vec<_> = (tape.commands.iter())
            .map(|c| (c.lowered().kernel, c.gate))
            .collect();
        assert_eq!(
            steps,
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
                (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
                (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
            ]
        );
        let (fp16, split, combine) = (
            &tape.commands.get(1).lowered(),
            &tape.commands.get(2).lowered(),
            &tape.commands.get(3).lowered(),
        );
        let sinks = |binding_index| Binding::Source {
            ix: SINKS_IX,
            which: WeightTensor::Weight,
            layer: LayerId::new(0),
            binding_index,
        };
        // The plain command keeps its column: the const and the sinks at slot 16.
        let sink_const = ConstantValue::uint(21, 1);
        assert!(fp16.constants.contains(&sink_const));
        assert!(fp16.bindings.contains(&sinks(16)));
        // The split: no sink const, no sinks binding, its slot 16 the partials.
        let partials = scratch_at(16, 0);
        assert!(split.constants.iter().all(|k| k.index != 21));
        assert!(
            (split.bindings.iter()).all(|b| !matches!(b, Binding::Source { ix: SINKS_IX, .. }))
        );
        assert_eq!(
            (split.bindings.iter())
                .filter(|b| b.index() == 16)
                .collect::<Vec<_>>(),
            [&partials]
        );
        // The combine: the split's constants less its heads and key group, plus the sink const,
        // and its whole binding list — the output, the partials, the sinks.
        assert_eq!(
            (combine.constants.iter())
                .filter(|k| **k != sink_const)
                .copied()
                .collect::<Vec<_>>(),
            (split.constants.iter())
                .filter(|k| k.index != 16 && k.index != 24)
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(
            (combine.constants.iter())
                .filter(|k| k.index == 21)
                .collect::<Vec<_>>(),
            [&sink_const]
        );
        let kept: Vec<_> = (split.bindings.iter())
            .filter(|b| b.index() == 0)
            .copied()
            .collect();
        assert_eq!(
            *combine.bindings,
            [kept, vec![partials, sinks(COMBINE_SINKS_SLOT)]].concat()
        );
    }

    use crate::tape::lowered::RuntimeGate;

    /// The int8 commands a multi-token tape wraps around one layer's paged attention: stage K and
    /// V before it (off decode steps), then the layer's decode form (on decode steps).
    fn int8_attention_steps(
        prefill_attention: &[(KernelId, Option<RuntimeGate>)],
        decode: &[(KernelId, Option<RuntimeGate>)],
    ) -> Vec<(KernelId, Option<RuntimeGate>)> {
        use crate::tape::lowered::RuntimeGate::UnlessDecodeStep;
        let mut steps = vec![
            (KernelId::KvStage, Some(UnlessDecodeStep)),
            (KernelId::KvStage, Some(UnlessDecodeStep)),
        ];
        steps.extend(
            prefill_attention
                .iter()
                .map(|&(k, _)| (k, Some(UnlessDecodeStep))),
        );
        steps.extend_from_slice(decode);
        steps
    }

    /// The attention's own commands in `tape`: off decode steps, and not one of the codec's
    /// staging commands ahead of it.
    fn own_attention_steps(tape: &LoweredMetalTape) -> Vec<(KernelId, Option<RuntimeGate>)> {
        gated_steps(tape)
            .into_iter()
            .filter(|&(k, g)| g == Some(RuntimeGate::UnlessDecodeStep) && k != KernelId::KvStage)
            .collect()
    }

    fn gated_steps(tape: &LoweredMetalTape) -> Vec<(KernelId, Option<RuntimeGate>)> {
        tape.commands
            .iter()
            .map(|c| (c.lowered().kernel, c.gate))
            .collect()
    }

    /// A split runs on decode steps alone where its gate requires a decode step: the gate itself,
    /// one member of an `All`, every member of an `Any`. Any other gate — none, one that never
    /// names decode steps, an `Any` one of whose members admits other steps — sizes it for every
    /// step: too large at worst, never short of the rows it writes (#475).
    #[test]
    fn a_split_runs_on_decode_steps_alone_only_where_its_gate_requires_one() {
        use crate::tape::lowered::RuntimeGate::{
            All, Any, OnlyIfDecodeStep, OnlyIfPlainGdn, UnlessDecodeStep, UnlessOneSequence,
        };
        let decode = [
            Some(OnlyIfDecodeStep),
            Some(All(&[OnlyIfDecodeStep, OnlyIfPlainGdn])),
            Some(All(&[UnlessOneSequence, OnlyIfDecodeStep])),
            Some(All(&[Any(&[OnlyIfDecodeStep])])),
            Some(Any(&[
                OnlyIfDecodeStep,
                All(&[OnlyIfPlainGdn, OnlyIfDecodeStep]),
            ])),
        ];
        let every = [
            None,
            Some(UnlessDecodeStep),
            Some(OnlyIfPlainGdn),
            Some(All(&[UnlessOneSequence, OnlyIfPlainGdn])),
            Some(Any(&[OnlyIfDecodeStep, OnlyIfPlainGdn])),
            Some(All(&[Any(&[OnlyIfDecodeStep, UnlessDecodeStep])])),
        ];
        for gate in decode {
            assert_eq!(SplitSteps::of(gate), SplitSteps::Decode, "{gate:?}");
        }
        for gate in every {
            assert_eq!(SplitSteps::of(gate), SplitSteps::Every, "{gate:?}");
        }
    }

    /// A one-row bucket's int8 decode (8 query heads a KV head, head_dim 256) serves each KV
    /// head's heads together: the per-KV-head kernel — the dense command's bindings, the int8
    /// store's and the partials at the op scratch's front, a threadgroup per (head group, split)
    /// of head_dim threads — then a combine of one simdgroup a query head. A verify-sized
    /// bucket's takes it a token a threadgroup row.
    #[test]
    fn int8_decode_serves_each_kv_heads_query_heads_together() {
        use crate::tape::lowered::RuntimeGate::{OnlyIfDecodeStep, UnlessDecodeStep};
        let p = with_attention(
            int8_consts(),
            TP_GEOM,
            geom(32, 4, 256, 64, 16),
            None,
            KvRope::AtWrite,
        );
        let rows = || {
            coded(
                kv_writer(0, Causal, LLAMA_KV),
                attention(MetalStep::AttentionViaCache, 0, Interleaved),
            )
        };
        let tape = lower_int8(&p, rows(), 1);
        assert_eq!(
            gated_steps(&tape),
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
                (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
                (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
            ]
        );
        let (gqa, combine) = (
            &tape.commands.get(2).lowered(),
            &tape.commands.get(3).lowered(),
        );
        let dense = &tape.commands.get(1).lowered();
        // 128 blocks of 16 keys: eight threadgroups of `ATTN_SPLIT_KEYS`.
        let splits = (128 * a(&p).global().page().get()).div_ceil(AppleSilicon::DECODE_SPLIT_KEYS);
        assert_eq!(splits, 8);
        assert_eq!(
            (
                gqa.function,
                gqa.dispatch.threadgroups,
                gqa.dispatch.threads_per_threadgroup
            ),
            (
                "attention_decode_gqa_int8_bf16_specialized",
                (1, 4, splits),
                (256, 1, 1)
            )
        );
        let shared: Vec<_> = (dense.constants.iter())
            .filter(|k| k.index != 16)
            .copied()
            .chain([
                ConstantValue::uint(13, 1),
                ConstantValue::uint(18, splits),
                ConstantValue::uint(25, 4),
            ])
            .collect();
        assert_eq!(
            *gqa.constants,
            [
                shared.clone(),
                vec![ConstantValue::uint(16, 8), ConstantValue::uint(24, 4)]
            ]
            .concat()
        );
        let partials = scratch_at(16, 0);
        let layer = crate::tape::ids::LayerId::new(0);
        let int8: Vec<Binding> = [
            (RuntimeBindingKind::KvCodesK { layer }, 7),
            (RuntimeBindingKind::KvCodesV { layer }, 8),
            (RuntimeBindingKind::KvScalesK { layer }, 9),
            (RuntimeBindingKind::KvScalesV { layer }, 10),
            (RuntimeBindingKind::SlotMapping { layer }, 13),
        ]
        .into_iter()
        .map(|(kind, binding_index)| Binding::Runtime {
            kind,
            binding_index,
        })
        .collect();
        assert_eq!(*gqa.bindings, [dense.bindings, &int8, &[partials]].concat());
        assert_eq!(
            (combine.function, combine.dispatch.threadgroups),
            (
                "attention_via_cache_v2_combine_bf16_specialized",
                (1, a(&p).q_heads().get(), 1)
            )
        );
        assert_eq!(combine.dispatch.threads_per_threadgroup, (128, 1, 1));
        assert_eq!(*combine.constants, *shared);
        let output = (dense.bindings.iter()).filter(|b| b.index() == 0);
        assert_eq!(
            *combine.bindings,
            output.copied().chain([partials]).collect::<Vec<_>>()
        );
        let row = a(&p).q_heads().get() * splits * (2 + a(&p).global().head_dim().get()) * 4;
        let steps = SplitSteps::Decode;
        assert_eq!(
            tape.decode_partials,
            DecodePartials {
                row_bytes: row,
                steps
            }
        );
        assert_eq!(
            tape.scratch_bytes(None)[crate::tape::lowered::ScratchKind::Moe],
            row
        );

        let kernels = |tape: &LoweredMetalTape| {
            (tape.commands.iter())
                .map(|c| c.lowered().kernel)
                .collect::<Vec<_>>()
        };
        // A batched bucket's rows ride the split too: the kernel is per-row throughout,
        // its x threadgroups the rows (`int8_decode_takes_groups_below_the_matrix_rows`
        // pins the grid and the partials it sizes).
        assert!(kernels(&lower_int8(&p, rows(), 2)).contains(&KernelId::AttentionDecodeInt8));
        // A verify-sized bucket, its guards as the bake realizes them (`metal_guard_gates`): the
        // packed-store attention on every step, the prefill form dropped, a threadgroup row a
        // token (`ATTN_ROW_QUERIES`, its sequence's start in `cu_seqlens_q`), a row's partials
        // the same. A prefill of no more tokens than its rows runs it too, so the scratch holds
        // every row's partials however few rows a decode step brings: sized for a decode step's,
        // the rest of a short prefill's ran past what the bucket maps of it (#475).
        let verify_rows = coded_with(
            crate::op_abi::metal_guard_gates(4),
            kv_writer(0, Causal, LLAMA_KV),
            attention(MetalStep::AttentionViaCache, 0, Interleaved),
        );
        let verify = lower_int8(&p, verify_rows, 4);
        assert_eq!(
            gated_steps(&verify),
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionDecodeInt8, None),
                (KernelId::AttentionDecodeCombine, None),
            ]
        );
        let (gqa, combine) = (
            &verify.commands.get(1).lowered(),
            &verify.commands.get(2).lowered(),
        );
        assert_eq!(gqa.dispatch.threadgroups, (4, 4, splits));
        assert_eq!(combine.dispatch.threadgroups, (4, a(&p).q_heads().get(), 1));
        assert!((gqa.constants.iter()).any(|k| *k == ConstantValue::uint(22, 1)));
        assert!((gqa.bindings.iter()).any(|b| b.index() == 23));
        let steps = SplitSteps::Every;
        assert_eq!(
            verify.decode_partials,
            DecodePartials {
                row_bytes: row,
                steps
            }
        );
        for decode_rows in [None, Some(DecodeRows::new(1)), Some(DecodeRows::new(128))] {
            assert_eq!(
                verify.scratch_bytes(decode_rows)[crate::tape::lowered::ScratchKind::Moe],
                4 * row,
                "{decode_rows:?}"
            );
        }

        // Running its KV writer (Gemma 4's global layers), it is the tape's only encoder.
        use crate::tape::step::RopedAttention;
        let MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, pr, c, o, _) =
            kv_writer(0, Causal, LLAMA_KV)
        else {
            unreachable!()
        };
        let writer =
            MetalStep::RopeAppend(q, k, v, qo, ko, vo, l, pr, c, o, KvWrite::PoolAndPacked);
        let fused = MetalStep::RopedAttention(Box::new(RopedAttention {
            writer,
            attention: MetalStep::AttnPackedKv(
                Slot::new(3),
                Slot::new(6),
                LayerId::new(0),
                NeoX,
                Causal,
            ),
            writer_sources: TEST_SITE.len(),
        }));
        let folded = MetalStepTape {
            backbone: plain(&[fused]),
            backbone_barriers: vec![Fence::Coherent],
            backbone_sources: vec![[TEST_SITE.clone(), TEST_SITE.clone()].concat()],
            ..MetalStepTape::default()
        };
        let folded = lower_subtile_tape_to_metal(&folded, &p, bake_point(1, None))
            .expect("a folded per-KV-head decode encodes");
        assert_eq!(
            kernels(&folded),
            [
                KernelId::AttentionDecodeInt8,
                KernelId::AttentionDecodeCombine
            ]
        );
        let fold = &folded.commands.get(0).lowered();
        assert!(fold.constants.iter().any(|k| k.index == ATTN_FOLD.0));
        // Its splits and the writer's threadgroup.
        let fold_splits = (fold.constants.iter())
            .find(|k| k.index == 18)
            .map(|k| k.bits);
        assert_eq!(
            Some(fold.dispatch.threadgroups),
            fold_splits.map(|s| (1, 4, s + 1))
        );
    }

    /// A group smaller than the matrix units' 8 rows takes the split kernel too —
    /// qwen2.5-7b's GQA 7 (28 query heads over 4 KV heads, head_dim 128) — and one past them two
    /// threadgroups a KV head (Nemotron's 16).
    /// The dispatch keeps the split pair's shape — KV heads and key runs in the grid,
    /// one thread a head dim — and the partials the whole query-head count.
    #[test]
    fn int8_decode_takes_groups_below_and_past_the_matrix_rows() {
        use crate::tape::lowered::RuntimeGate::{OnlyIfDecodeStep, UnlessDecodeStep};
        let p = with_attention(
            int8_consts(),
            geom(28, 4, 64, 64, 16),
            geom(28, 4, 128, 64, 16),
            None,
            KvRope::AtWrite,
        );
        let rows = || {
            coded(
                kv_writer(0, Causal, LLAMA_KV),
                attention(MetalStep::AttentionViaCache, 0, Interleaved),
            )
        };
        let tape = lower_int8(&p, rows(), 1);
        assert_eq!(
            gated_steps(&tape),
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
                (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
                (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
            ]
        );
        let (gqa, combine) = (
            &tape.commands.get(2).lowered(),
            &tape.commands.get(3).lowered(),
        );
        let splits = (128 * a(&p).global().page().get()).div_ceil(AppleSilicon::DECODE_SPLIT_KEYS);
        assert_eq!(splits, 8);
        assert_eq!(gqa.dispatch.threadgroups, (1, 4, splits));
        assert_eq!(gqa.dispatch.threads_per_threadgroup, (128, 1, 1));
        assert_eq!(combine.dispatch.threadgroups, (1, a(&p).q_heads().get(), 1));
        assert_eq!(combine.dispatch.threads_per_threadgroup, (128, 1, 1));
        let row = a(&p).q_heads().get() * splits * (2 + a(&p).global().head_dim().get()) * 4;
        let steps = SplitSteps::Decode;
        assert_eq!(
            tape.decode_partials,
            DecodePartials {
                row_bytes: row,
                steps
            }
        );
        assert_eq!(
            tape.scratch_bytes(None)[crate::tape::lowered::ScratchKind::Moe],
            row
        );
        // A group that does not divide the query heads evenly — 29 over 4 — is no geometry at all:
        // its constructor refuses it, so no lowering is handed one.
        assert!(std::panic::catch_unwind(|| geom(29, 4, 128, 64, 16)).is_err());
        // granite-3.3-2b (head_dim 64, GQA 4) takes it too: its two simdgroups form one key
        // group of two — the butterfly, the span keys and the fragments step the same tiling —
        // and the combine narrows to two simdgroups of threads.
        let granite = with_attention(
            p,
            geom(32, 4, 64, 64, 16),
            geom(32, 8, 64, 64, 16),
            None,
            KvRope::AtWrite,
        );
        let granite = lower_int8(&granite, rows(), 1);
        let granite_split = (granite.commands.iter())
            .find(|c| c.lowered().kernel == KernelId::AttentionDecodeInt8)
            .expect("granite's head_dim 64 takes the split");
        assert_eq!(
            granite_split.lowered().dispatch.threads_per_threadgroup,
            (64, 1, 1)
        );
        let granite_combine = (granite.commands.iter())
            .find(|c| c.lowered().kernel == KernelId::AttentionDecodeCombine)
            .expect("granite's split has its combine");
        assert_eq!(
            granite_combine.lowered().dispatch.threads_per_threadgroup,
            (64, 1, 1)
        );
        // A group of 16 a KV head: two threadgroups of 8 heads each.
        let wide = with_attention(
            p,
            geom(32, 2, 64, 64, 16),
            geom(32, 2, 128, 64, 16),
            None,
            KvRope::AtWrite,
        );
        let wide = lower_int8(&wide, rows(), 1);
        let wide_split = (wide.commands.iter())
            .find(|c| c.lowered().kernel == KernelId::AttentionDecodeInt8)
            .expect("the split")
            .lowered();
        assert_eq!(wide_split.dispatch.threadgroups, (1, 4, splits));
        assert!(wide_split.constants.contains(&ConstantValue::uint(16, 8)));
        // A batched bucket's rows ride the grid's x axis: the kernel is per-row throughout
        // (its length, block table, slot and position all key off `seq = tg_pos.x`), so the
        // split serves m rows as m x-threadgroups and the partials carry them.
        let batched = lower_int8(&p, rows(), 4);
        assert_eq!(
            gated_steps(&batched),
            [
                (KernelId::RopeAppend, None),
                (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
                (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
                (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
            ]
        );
        let (gqa, combine) = (
            &batched.commands.get(2).lowered(),
            &batched.commands.get(3).lowered(),
        );
        assert_eq!(gqa.dispatch.threadgroups, (4, 4, splits));
        assert_eq!(combine.dispatch.threadgroups, (4, a(&p).q_heads().get(), 1));
        // Every row's partials, or only those of the rows a decode or verify step brings.
        let row = a(&p).q_heads().get() * splits * (2 + a(&p).global().head_dim().get()) * 4;
        let steps = SplitSteps::Decode;
        assert_eq!(
            batched.decode_partials,
            DecodePartials {
                row_bytes: row,
                steps
            }
        );
        assert_eq!(
            batched.scratch_bytes(None)[crate::tape::lowered::ScratchKind::Moe],
            4 * row
        );
        assert_eq!(
            batched.scratch_bytes(Some(DecodeRows::new(2)))[crate::tape::lowered::ScratchKind::Moe],
            2 * row
        );
        assert_eq!(
            batched.scratch_bytes(Some(DecodeRows::new(128)))
                [crate::tape::lowered::ScratchKind::Moe],
            4 * row
        );
    }

    /// The NAX paged attention's tile law: four warps along a 64-row Q block, two 16-key
    /// fragments a step, the head dims in slices of `MetalTarget::NAX_WARP_HEAD_DIMS` a warp — one
    /// slice the narrow kernel, which takes one fragment a page (16-token pages), several the wide
    /// one.
    #[test]
    fn the_nax_tile_follows_the_head_dim_and_page() {
        use crate::steel_paged::NaxTile;
        let tile = |hd, bs| NaxTile::of(hd, bs).map(|t| (t.symbol("bf16"), t.threads(), t.bq()));
        for hd in [64, 128] {
            assert_eq!(
                tile(hd, 16),
                Some(("attention_nax_paged_bf16", 128, 64)),
                "{hd}"
            );
            assert_eq!(tile(hd, 32), None, "{hd}: one fragment a page");
        }
        assert_eq!(
            tile(256, 16),
            Some(("attention_nax_paged_wide_bf16", 256, 64))
        );
        assert_eq!(
            tile(512, 32),
            Some(("attention_nax_paged_wide_bf16", 512, 64))
        );
        let c = NaxTile::of(512, 32).map(NaxTile::constants);
        assert_eq!(
            c,
            Some([
                ConstantValue::uint(30, 64),
                ConstantValue::uint(31, 32),
                ConstantValue::uint(32, 4),
                ConstantValue::uint(33, 4),
            ])
        );
    }

    /// The sliding class's paged prefill lowers through the global class's arm with its own
    /// geometry and window: on an M5 the head_dim 256 NAX kernel takes it, rope-on-read on (its
    /// span seek, the scratch read) as the global class runs it; without the matrix accelerators
    /// its simdgroup steel spans keep rope-on-read off and the span seek on `self_only`, as the
    /// sliding arm ran them.
    #[test]
    fn sliding_prefill_lowers_through_the_one_paged_prefill_arm() {
        let p = with_attention(
            tp(),
            geom(32, 8, 256, 64, 16),
            TP_GEOM,
            Some(1024),
            KvRope::OnRead,
        );
        let rows = plain(&[attention(MetalStep::SlidingAttentionPrefillPaged, 0, NeoX)]);
        let lower = |profile| {
            lower_subtile_tape_to_metal(&row_tape(rows.clone()), &p, bake_point(64, profile))
                .expect("lower_subtile_tape_to_metal")
        };
        let constant = |c: &LoweredCommand, slot: u16| {
            (c.constants.iter())
                .find(|k| k.index == slot)
                .map(|k| k.bits)
        };
        let m5 = lower(Some(&crate::tape::targets::M5_10CORE));
        let kernels = |t: &LoweredMetalTape| {
            (t.commands.iter())
                .map(|c| c.lowered().kernel)
                .collect::<Vec<_>>()
        };
        assert_eq!(kernels(&m5)[0], KernelId::RopeOnceNax);
        let nax = &m5.commands.get(1).lowered();
        assert_eq!(
            (
                nax.library,
                nax.function,
                nax.dispatch.threads_per_threadgroup
            ),
            (
                "attention_steel_nax_paged",
                "attention_nax_paged_wide_bf16",
                (256, 1, 1)
            )
        );
        assert_eq!(constant(nax, 7), Some(1024));
        assert_eq!((constant(nax, 10), constant(nax, 14)), (Some(1), None));

        let steel = lower(None);
        assert_eq!(kernels(&steel)[0], KernelId::RopeOnceSteel);
        let attn = &steel.commands.get(1).lowered();
        assert_eq!(attn.library, "attention_steel_paged");
        assert_eq!(attn.dispatch.threads_per_threadgroup, (128, 1, 1));
        assert_eq!(constant(attn, 7), Some(1024));
        assert_eq!((constant(attn, 10), constant(attn, 14)), (None, Some(1)));
    }

    /// A verify-lane bucket's full attention at Qwen3.8-27B's geometry (24 q heads, 4 KV heads,
    /// head_dim 256, NAX): the packed split trio — pack, split, combine — runs a step of several
    /// sequences each within a lane's rows, the plain twin every other such step, the rope-once
    /// pair and the re-roping twin as before. Past 64 rows, or without NAX, the trio is absent.
    #[test]
    fn verify_lanes_take_the_packed_split_attention() {
        use crate::tape::lowered::RuntimeGate::{
            All, OnlyIfLaneRows, OnlyIfOneSequence, UnlessLaneRows, UnlessOneSequence,
            UnlessUnrotatedBlocks,
        };
        let p = with_attention(
            tp(),
            geom(24, 4, 64, 64, 16),
            geom(24, 4, 256, 64, 16),
            None,
            KvRope::OnRead,
        );
        let rows = plain(&[attention(MetalStep::AttentionPrefillPaged, 0, NeoX)]);
        let lower = |bucket, profile| {
            lower_subtile_tape_to_metal(&row_tape(rows.clone()), &p, bake_point(bucket, profile))
                .expect("lowers")
        };
        let m5 = lower(64, Some(&crate::tape::targets::M5_10CORE));
        let steps: Vec<_> = (m5.commands.iter())
            .map(|c| (c.lowered().kernel, c.gate))
            .collect();
        let trio = Some(All(&[
            UnlessOneSequence,
            UnlessUnrotatedBlocks,
            OnlyIfLaneRows,
        ]));
        let plain_gate = Some(All(&[
            UnlessOneSequence,
            UnlessUnrotatedBlocks,
            UnlessLaneRows,
        ]));
        assert_eq!(
            steps[..6],
            [
                (KernelId::RopeOnceNax, Some(OnlyIfOneSequence)),
                (KernelId::AttentionPrefillSdpaPaged, Some(OnlyIfOneSequence)),
                (KernelId::AttentionPrefillSdpaPaged, plain_gate),
                (KernelId::AttentionVerifyPack, trio),
                (KernelId::AttentionVerifySplit, trio),
                (KernelId::AttentionDecodeCombine, trio),
            ]
        );
        let [pack, split, combine] = [3, 4, 5].map(|i| m5.commands.get(i).lowered());
        let (pack, split, combine) = (&pack, &split, &combine);
        let tile = crate::steel_paged::NaxTile::of(256, 16).expect("the class's NAX tile");
        assert_eq!(pack.dispatch.threadgroups, (tile.bq(), 4, 64));
        assert_eq!(split.dispatch.threadgroups, (VERIFY_SPLITS, 4, 64));
        assert_eq!(
            (pack.function, split.function),
            (
                "attention_verify_pack_q_bf16",
                "attention_nax_paged_verify_split_bf16"
            )
        );
        // The split runs the plain twin's tile, its keys split the constant's ways.
        assert!((tile.constants().iter()).all(|k| split.constants.contains(k)));
        assert!(
            split
                .constants
                .contains(&ConstantValue::uint(34, VERIFY_SPLITS))
        );
        assert_eq!(combine.dispatch.threadgroups, (64, 24, 1));
        assert!((combine.constants.iter()).any(|k| *k == ConstantValue::uint(18, VERIFY_SPLITS)));
        assert!(
            (combine.constants.iter()).all(|k| k.index != 13),
            "ATTN_INT8 unset"
        );
        // The packed rows then the partials, both in the op scratch.
        let packed = 64 * 4 * tile.bq() * 256 * 2;
        let partials = 64 * 24 * VERIFY_SPLITS * 258 * 4;
        assert!(m5.moe_scratch_bytes >= packed + partials);
        let has_trio = |t: &LoweredMetalTape| {
            (t.commands.iter()).any(|c| c.lowered().kernel == KernelId::AttentionVerifySplit)
        };
        assert!(!has_trio(&lower(
            512,
            Some(&crate::tape::targets::M5_10CORE)
        )));
        assert!(!has_trio(&lower(64, None)));
    }

    /// A hybrid arch (gemma-4) codes every layer, each at its class's geometry: the global
    /// layer's and the sliding layer's rows each lower to their writer, encoding their rows, and
    /// the int8 commands around their attention. The sliding layer's decode reads its own class
    /// (head_dim 64 over 4 KV heads, its window) and spreads the keys of its window, not the
    /// rung's.
    #[test]
    fn hybrid_int8_codes_every_layer() {
        use crate::tape::lowered::RuntimeGate::{OnlyIfDecodeStep, UnlessDecodeStep};
        let p = with_attention(
            int8_consts(),
            TP_GEOM,
            geom(32, 1, 512, 128, 32),
            Some(1024),
            KvRope::AtWrite,
        );
        let global_writer = kv_writer(0, Causal, LLAMA_KV);
        let sliding_writer = kv_writer(1, SW, LLAMA_KV);
        let global = attention(MetalStep::AttentionViaCache, 0, Interleaved);
        let sliding = attention(MetalStep::SlidingAttentionViaCache, 1, Interleaved);
        let rows = [
            coded(global_writer.clone(), global),
            coded(sliding_writer.clone(), sliding),
        ];
        let decode = lower_int8(&p, rows.concat(), 1);
        let layer = [
            (KernelId::RopeAppend, None),
            (KernelId::AttentionViaCache, Some(UnlessDecodeStep)),
            (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
            (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
        ];
        assert_eq!(gated_steps(&decode), [layer, layer].concat());
        let sliding_split = decode.commands.get(6).lowered();
        let constant = |k: u16| {
            (sliding_split.constants.iter())
                .find(|c| c.index == k)
                .copied()
        };
        assert_eq!(constant(0), Some(ConstantValue::uint(0, 64)));
        assert_eq!(constant(2), Some(ConstantValue::uint(2, 4)));
        assert_eq!(constant(7), Some(ConstantValue::int(7, 1024)));
        let window_splits = 1024u32
            .div_ceil(AppleSilicon::DECODE_SPLIT_KEYS)
            .clamp(1, AppleSilicon::DECODE_MAX_SPLITS);
        assert_eq!(sliding_split.dispatch.threadgroups.2, window_splits);

        let global_attention = attention(MetalStep::AttentionPrefillPaged, 0, NeoX);
        let sliding_attention = attention(MetalStep::SlidingAttentionPrefillPaged, 1, NeoX);
        // An int8 attention compresses its layer's writer's operands, so its own commands are
        // read off a tape that has the writer.
        let own = |w: &MetalStep, i: MetalStep| {
            own_attention_steps(&lower_int8(&p, coded(w.clone(), i), 64))
        };
        let prefill = lower_int8(
            &p,
            [
                coded(global_writer.clone(), global_attention.clone()),
                coded(sliding_writer.clone(), sliding_attention.clone()),
            ]
            .concat(),
            64,
        );
        let decoded = [
            (KernelId::AttentionDecodeInt8, Some(OnlyIfDecodeStep)),
            (KernelId::AttentionDecodeCombine, Some(OnlyIfDecodeStep)),
        ];
        let mut want = vec![(KernelId::RopeAppend, None)];
        want.extend(int8_attention_steps(
            &own(&global_writer, global_attention),
            &decoded,
        ));
        want.push((KernelId::RopeAppend, None));
        want.extend(int8_attention_steps(
            &own(&sliding_writer, sliding_attention),
            &decoded,
        ));
        assert_eq!(gated_steps(&prefill), want);
    }

    /// On NAX, an MLX-affine 4-bit GEMM in a bucket that can see a 4–16-token
    /// step gets its small-M twin — the 8-row tile in the 8-token bucket, the
    /// 16-row one in the 64-token bucket — gated against the GEMM it replaces,
    /// with the GEMM's own weights and slots. Batch 1, the 4-token bucket (whose
    /// wide matvec streams its weights once), the prefill buckets, 8-bit weights
    /// and non-NAX devices are left as they were.
    #[test]
    fn small_m_twin_serves_decode_batches_on_nax() {
        use crate::tape::lowered::RuntimeGate::{OnlyIfSmallMTokens, UnlessSmallMTokens};
        let gemm = |bits| {
            MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(3072),
                k: KDim::new(8192),
                bits: AffineBits::new(bits).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ..q_proj()
            })
        };
        let lower_at = |step, bucket_m, profile| {
            lower_subtile_tape_to_metal(
                &row_tape(plain(&[step])),
                &tp(),
                bake_point(bucket_m, profile),
            )
            .expect("lower_subtile_tape_to_metal")
        };
        let m5 = Some(&crate::tape::targets::M5_10CORE);
        for (bucket_m, own, tile) in [
            // The matvec branch's multi-row pick on NAX is the wide
            // kernel (`qmv_wide`, M ≥ 2) — weight groups dequantized
            // once per threadgroup instead of re-streamed per row.
            (8, &[KernelId::AffineQmvWide][..], SmallMTile::Rows8),
            (
                64,
                &[KernelId::AffineW4a8Quant, KernelId::AffineQmmW4a8][..],
                SmallMTile::Rows16,
            ),
        ] {
            let tape = lower_at(gemm(4), bucket_m, m5);
            let mut want: Vec<_> = own.iter().map(|&k| (k, Some(UnlessSmallMTokens))).collect();
            want.push((KernelId::AffineQmmSmallM, Some(OnlyIfSmallMTokens)));
            assert_eq!(gated_steps(&tape), want);
            let (gemm_cmd, small) = (
                &tape.commands.get(own.len() - 1).lowered(),
                &tape.commands.get(own.len()).lowered(),
            );
            // Weights and output; the W4A8 GEMM reads its activation from
            // the pre-pass's scratch (binding 3).
            let but_input = |c: &LoweredCommand| -> Vec<Binding> {
                c.bindings
                    .iter()
                    .filter(|b| {
                        !matches!(
                            b,
                            Binding::ArenaSlot {
                                binding_index: 3,
                                ..
                            } | Binding::Scratch { binding_index: 3 }
                        )
                    })
                    .cloned()
                    .collect()
            };
            let p = tp();
            assert_eq!(
                small.function,
                small_m_kernel_static_name(dequant_dtype_for(&p), scale_dtype_for(&p), 64, tile)
            );
            assert_eq!(
                small.dispatch.threadgroups,
                (3072 / SMALL_M_TILE_COLS, bucket_m / tile.rows(), 1)
            );
            assert!(
                but_input(small) == but_input(gemm_cmd)
                    && small.bindings[..]
                        == affine_qmm_bindings(
                            0,
                            1,
                            crate::tape::ids::LayerId::new(0),
                            src(WeightKind::Linear, 0),
                        )[..],
                "same weights and slots"
            );
        }
        for (instruction, bucket_m, profile) in [
            (gemm(4), 1, m5),
            (gemm(4), 4, m5),
            (gemm(4), 512, m5),
            (gemm(8), 8, m5),
            (gemm(4), 8, Some(&crate::tape::targets::M1_8CORE)),
        ] {
            let tape = lower_at(instruction, bucket_m, profile);
            assert!(
                tape.commands
                    .iter()
                    .all(|c| c.gate.is_none() && c.lowered().kernel != KernelId::AffineQmmSmallM),
                "bucket {bucket_m}: no small-M twin"
            );
        }
        // A matvec whose input's norm and residual add were folded into it has no twin to take
        // a 4–16-token step: the twin's bare product would skip both. Its matvec runs on every
        // step, ends and all.
        let ends = QmvEnds {
            norm: Some(crate::tape::step::RowNorm {
                layer: LayerId::new(0),
                eps: crate::tape::step::Eps::new(1e-6),
                offset: crate::tape::step::GainOffset::new(0.0),
            }),
            residual: true,
            ..QmvEnds::default()
        };
        for bucket_m in [4, 8] {
            let folded = MetalStep::AffineQmm(AffineMatmul {
                ends,
                ..(match gemm(4) {
                    MetalStep::AffineQmm(g) => g,
                    _ => unreachable!("gemm is an AffineQmm"),
                })
            });
            let tape = lower_at(folded, bucket_m, m5);
            assert_eq!(
                gated_steps(&tape),
                [(KernelId::AffineQmvWide, None)],
                "bucket {bucket_m}"
            );
            let constants = tape.commands.get(0).lowered().constants;
            assert!(
                constants.iter().any(|c| c.index == 8) && constants.iter().any(|c| c.index == 10),
                "bucket {bucket_m}: the matvec takes its norm (8) and residual add (10)"
            );
        }
    }

    /// A narrow projection (Qwen3.8-27B's Gated-DeltaNet `a` / `b`, 48 x 5120) at a bucket of up
    /// to 64 rows on NAX runs the row-parallel fast matvec, ungated (no small-M twin), a
    /// threadgroup row a row and its grid scaled to the live rows — past the bucket's matvec /
    /// matmul boundary too (the 16-, 32- and 64-row buckets ran the NAX GEMM's one 64 x 64 tile).
    /// A wider projection, 8-bit weights, the 512-row bucket and a pre-NAX chip keep their own
    /// kernels.
    #[test]
    fn a_narrow_projection_runs_the_fast_matvec_at_verify_buckets() {
        let gemm = |n: u32, bits: u32| {
            MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(5120),
                bits: AffineBits::new(bits).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ..q_proj()
            })
        };
        let lower_at = |step, bucket_m, profile| {
            lower_subtile_tape_to_metal(
                &row_tape(plain(&[step])),
                &tp(),
                bake_point(bucket_m, profile),
            )
            .expect("lower_subtile_tape_to_metal")
        };
        let m5 = Some(&crate::tape::targets::M5_10CORE);
        for bucket_m in [2, 4, 8, 16, 32, 64] {
            let tape = lower_at(gemm(48, 4), bucket_m, m5);
            assert_eq!(
                gated_steps(&tape),
                [(KernelId::AffineQmvFast, None)],
                "bucket {bucket_m}"
            );
            let d = tape.commands.get(0).lowered().dispatch;
            assert_eq!(d.threadgroups, (bucket_m, 48 / 4, 1), "bucket {bucket_m}");
            let scaling = d.m_scaling.expect("X-axis m_scaling");
            assert!(matches!(scaling.axis, MScaleAxis::X) && scaling.set_axis.is_none());
        }
        let kernels = |step, bucket_m, profile| -> Vec<KernelId> {
            lower_at(step, bucket_m, profile)
                .commands
                .iter()
                .map(|c| c.lowered().kernel)
                .collect()
        };
        assert_eq!(kernels(gemm(48, 4), 1, m5), [KernelId::AffineQmvFast]);
        assert_eq!(kernels(gemm(48, 4), 512, m5), [KernelId::AffineQmmTNax]);
        for (n, bits, profile) in [
            (128, 4, m5),
            (48, 8, m5),
            (48, 4, Some(&crate::tape::targets::M4_10CORE)),
        ] {
            assert!(
                !kernels(gemm(n, bits), 64, profile).contains(&KernelId::AffineQmvFast),
                "{n} columns, {bits}-bit: its own kernels"
            );
        }
    }

    /// On the wide class, a W4A8 bucket's small-M step runs the 16-row split-K W4A8 GEMM
    /// (`W4a8Gemm::SmallM`) behind the bucket's own pre-pass, which runs on every step: the
    /// pre-pass ungated, the bucket's GEMM `UnlessSmallMTokens`, the 16-row GEMM
    /// `OnlyIfSmallMTokens` with the GEMM's constants, bindings and row scaling, its grid
    /// `(n / 32, bucket / 16)`, K split the fewest ways from 4 that fill the cores (Qwen3.8-27B's
    /// verify shapes in the 64-row bucket). The M5 class keeps the bf16 twin in every bucket.
    #[test]
    fn a_w4a8_bucket_runs_its_small_m_step_in_a_16_row_w4a8_tile() {
        use crate::quantized::{W4a8Gemm, W4a8SplitK};
        use crate::tape::lowered::GenClass::{M5, M5Wide};
        use crate::tape::lowered::RuntimeGate::{OnlyIfSmallMTokens, UnlessSmallMTokens};
        use W4a8SplitK::{Ways4, Ways8};
        let p = tp();
        let (dtype, scale) = (dequant_dtype_for(&p), scale_dtype_for(&p));
        let gemm = |n, k| {
            row_tape(plain(&[MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(k),
                group_size: AffineGroupSize::new(64).unwrap(),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ends: QmvEnds::default(),
            })]))
        };
        let lower = |class, bucket_m, n, k| {
            let at = BakePoint {
                class,
                ..bake_point(bucket_m, Some(&crate::tape::targets::M5_10CORE))
            };
            lower_subtile_tape_to_metal(&gemm(n, k), &p, at).expect("lowers")
        };
        // (n, k, ways): gate/up, down, gdn z, k/v, lm_head.
        for (n, k, ways) in [
            (17408, 5120, Ways4),
            (5120, 17408, Ways4),
            (6144, 5120, Ways4),
            (1024, 5120, Ways8),
            (248320, 5120, Ways4),
        ] {
            let tape = lower(M5Wide, 64, n, k);
            let case = format!("n {n} k {k}");
            assert_eq!(
                gated_steps(&tape),
                [
                    (KernelId::AffineW4a8Quant, None),
                    (KernelId::AffineQmmW4a8, Some(UnlessSmallMTokens)),
                    (KernelId::AffineQmmW4a8, Some(OnlyIfSmallMTokens)),
                ],
                "{case}"
            );
            let [own, small] = [1, 2].map(|i| tape.commands.get(i).lowered());
            let (own, small) = (&own, &small);
            let kernel = W4a8Gemm::SmallM(ways);
            assert_eq!(
                kernel,
                W4a8Gemm::for_small_m(n, k, 64).expect("a 16-row tile")
            );
            assert_eq!(
                small.function,
                kernel.static_name(dtype, scale, 64),
                "{case}"
            );
            assert!(small.function.contains("_tm_16_tn_32_ks_"), "{case}");
            assert_eq!(small.dispatch.threadgroups, (n / 32, 64 / 16, 1), "{case}");
            assert_eq!(
                small.dispatch.threads_per_threadgroup,
                (32 * ways.ways(), 1, 1),
                "{case}"
            );
            assert_eq!(small.dispatch.m_scaling, own.dispatch.m_scaling, "{case}");
            assert_eq!(small.bindings, own.bindings, "{case}");
            assert_eq!(small.constants, own.constants, "{case}");
            // The pre-pass the step's either GEMM reads runs first on every step.
            assert_eq!(tape.barrier_before[2], tape.barrier_before[1], "{case}");
        }
        // The M5 class keeps the bf16 twin, the 64-row bucket's and the 8-row bucket's.
        for bucket_m in [64, 8] {
            let tape = lower(M5, bucket_m, 17408, 5120);
            let small = tape.commands.last().expect("a command");
            assert_eq!(small.gate, Some(OnlyIfSmallMTokens), "{bucket_m}");
            assert_eq!(
                small.lowered().kernel,
                KernelId::AffineQmmSmallM,
                "{bucket_m}"
            );
        }
    }

    /// On the wide class, the 8-row bucket (its own GEMM the wide matvec, short of the 16-row W4A8
    /// tile) runs its small-M step as a pre-pass and the 16-row split-K W4A8 GEMM
    /// (`W4a8Gemm::SmallM`), both `OnlyIfSmallMTokens`, the wide matvec `UnlessSmallMTokens`
    /// between them: the pre-pass baked at the tile's 16 rows (its constant M, the scratch its
    /// rows size), its grid scaled from the bucket's 8; the GEMM baked at the bucket's 8 (it
    /// stores those), its grid `(n / 32, 1)`, the activation's slot read from the scratch, the
    /// split `W4a8Gemm::for_small_m`'s. The tape's scratch holds the 16-row layout. The pre-pass
    /// runs first, so the next matmul of the activation reuses it; the GEMM fences as the step.
    /// A group size the W4A8 GEMM has no instantiation for keeps the bf16 twin.
    #[test]
    fn the_eight_row_bucket_runs_its_small_m_step_in_a_16_row_w4a8_tile() {
        use crate::quantized::{W4A8_SMALL_M_ROWS, W4a8Gemm, W4a8SplitK};
        use crate::tape::lowered::GenClass::M5Wide;
        use crate::tape::lowered::RuntimeGate::{OnlyIfSmallMTokens, UnlessSmallMTokens};
        use W4a8SplitK::Ways8;
        let p = tp();
        let (dtype, scale) = (dequant_dtype_for(&p), scale_dtype_for(&p));
        let gemm = |n, k, group_size| {
            row_tape(plain(&[MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(k),
                group_size: AffineGroupSize::new(group_size).unwrap(),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ends: QmvEnds::default(),
            })]))
        };
        let at = BakePoint {
            class: M5Wide,
            ..bake_point(8, Some(&crate::tape::targets::M5_10CORE))
        };
        // (n, k, ways): gate/up, down, gdn z, k/v, lm_head.
        for (n, k, ways) in [
            (17408, 5120, Ways8),
            (5120, 17408, Ways8),
            (6144, 5120, Ways8),
            (1024, 5120, Ways8),
            (248320, 5120, Ways8),
        ] {
            let tape = lower_subtile_tape_to_metal(&gemm(n, k, 64), &p, at).expect("lowers");
            let case = format!("n {n} k {k}");
            assert_eq!(
                gated_steps(&tape),
                [
                    (KernelId::AffineW4a8Quant, Some(OnlyIfSmallMTokens)),
                    (KernelId::AffineQmvWide, Some(UnlessSmallMTokens)),
                    (KernelId::AffineQmmW4a8, Some(OnlyIfSmallMTokens)),
                ],
                "{case}"
            );
            let [quant, wide, small] = [0, 1, 2].map(|i| tape.commands.get(i).lowered());
            let [quant, wide, small] = [&quant, &wide, &small];
            let rows = W4A8_SMALL_M_ROWS;
            let slot = |c: &LoweredCommand, i| c.constants.iter().find(|v| v.index == i).copied();
            assert_eq!(
                slot(quant, 0),
                Some(ConstantValue::int(0, k as i32)),
                "{case}"
            );
            assert_eq!(
                slot(quant, 2),
                Some(ConstantValue::int(2, rows as i32)),
                "{case}: the pre-pass writes the tile's rows' layout"
            );
            assert_eq!(quant.dispatch.threadgroups, ((k / 64).div_ceil(16), 8, 1));
            let scaling = quant.dispatch.m_scaling.expect("scaled by the step's rows");
            assert_eq!(scaling.bucket_m.get(), 8, "{case}");
            assert_eq!(scaling.axis, crate::tape::lowered::MScaleAxis::Y, "{case}");
            assert!(
                tape.splitk_scratch_bytes >= w4a8_scratch_bytes(rows, k),
                "{case}"
            );
            let kernel = W4a8Gemm::SmallM(ways);
            assert_eq!(
                kernel,
                W4a8Gemm::for_small_m(n, k, 8).expect("a 16-row tile")
            );
            assert_eq!(
                small.function,
                kernel.static_name(dtype, scale, 64),
                "{case}"
            );
            assert_eq!(small.dispatch.threadgroups, (n / 32, 1, 1), "{case}");
            assert_eq!(
                small.dispatch.threads_per_threadgroup,
                (32 * ways.ways(), 1, 1),
                "{case}"
            );
            assert_eq!(small.dispatch.m_scaling, quant.dispatch.m_scaling, "{case}");
            assert_eq!(
                slot(small, 2),
                Some(ConstantValue::int(2, 8)),
                "{case}: the GEMM stores the bucket's 8 rows"
            );
            // The GEMM reads the scratch where the wide matvec reads the activation; the rest of
            // its bindings are the matvec's.
            assert!(
                small
                    .bindings
                    .contains(&Binding::Scratch { binding_index: 3 }),
                "{case}"
            );
            let weights = |c: &LoweredCommand| -> Vec<Binding> {
                (c.bindings.iter())
                    .filter(|b| !matches!(b, Binding::Scratch { .. }))
                    .filter(|b| {
                        !matches!(
                            b,
                            Binding::ArenaSlot {
                                binding_index: 3,
                                ..
                            }
                        )
                    })
                    .copied()
                    .collect()
            };
            assert_eq!(weights(small), weights(wide), "{case}");
            assert_eq!(tape.barrier_before[1], tape.barrier_before[0], "{case}");
            assert_eq!(
                tape.barrier_before[2],
                Fence::Coherent,
                "{case}: reads the pre-pass"
            );
        }
        // Group size 32: no W4A8 instantiation, the bf16 twin.
        let tape = lower_subtile_tape_to_metal(&gemm(17408, 5120, 32), &p, at).expect("lowers");
        let small = tape.commands.last().expect("a command");
        assert_eq!(small.lowered().kernel, KernelId::AffineQmmSmallM);
    }

    /// On the wide class, a projection whose twin is at most one threadgroup a core of the class's
    /// fewest runs its own matvec at a small-M bucket; a wider one takes the pre-pass and 16-row
    /// W4A8 GEMM at the 8-row bucket (1024 x 2048 at 8 rows, `row8_verify_probe_test`, µs wide /
    /// twin / W4A8: 8.8 / 10.5 / 8.4), and every projection on the M5 class takes the twin.
    #[test]
    fn a_narrow_projection_keeps_its_matvec_on_the_wide_class() {
        use crate::tape::lowered::GenClass;
        use crate::tape::lowered::RuntimeGate::{OnlyIfSmallMTokens, UnlessSmallMTokens};
        let gemm = |n: u32| {
            MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(2048),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ..q_proj()
            })
        };
        let widest = SMALL_M_TILE_COLS * crate::tape::lowered::M5_WIDE_MIN_CORES;
        let twin = vec![
            (KernelId::AffineQmvWide, Some(UnlessSmallMTokens)),
            (KernelId::AffineQmmSmallM, Some(OnlyIfSmallMTokens)),
        ];
        let own = vec![(KernelId::AffineQmvWide, None)];
        let w4a8 = vec![
            (KernelId::AffineW4a8Quant, Some(OnlyIfSmallMTokens)),
            (KernelId::AffineQmvWide, Some(UnlessSmallMTokens)),
            (KernelId::AffineQmmW4a8, Some(OnlyIfSmallMTokens)),
        ];
        for (class, n, want) in [
            (GenClass::M5Wide, widest, &own),
            (GenClass::M5Wide, 2 * widest, &w4a8),
            (GenClass::M5, widest, &twin),
            (GenClass::M5, 2 * widest, &twin),
        ] {
            let at = BakePoint {
                class,
                ..bake_point(8, Some(&crate::tape::targets::M5_10CORE))
            };
            let tape = lower_subtile_tape_to_metal(&row_tape(plain(&[gemm(n)])), &tp(), at)
                .expect("lowers");
            assert_eq!(&gated_steps(&tape), want, "{class:?}, n {n}");
        }
    }

    /// One weight, one vote: the head's family — the weight a drafter borrows of its target
    /// (`LentWeight::LmHead`), which a tied head shares with the embedding table its gather
    /// reads row-whole — never lowers as planes, whichever half reads it. Every command binding
    /// it reads the family's vote (`MetalStepTape::as_stored_sources` → `CodesReading::codes`), so the
    /// wide class's W4A8 path stores its codes as the device does.
    #[test]
    fn the_head_family_never_lowers_as_planes_in_the_backbone() {
        let gemm = |n, k| {
            MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(k),
                group_size: AffineGroupSize::new(64).unwrap(),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ends: QmvEnds::default(),
            })
        };
        let embed = |width| {
            MetalStep::AffineEmbed(
                Slot::new(0),
                AffineGroupSize::new(64).unwrap(),
                AffineBits::new(4).unwrap(),
                crate::tape::lowered::ActivationWidth::of_cols(width),
            )
        };
        let (n, k) = (
            2 * SMALL_M_TILE_COLS * crate::tape::lowered::M5_WIDE_MIN_CORES,
            2048,
        );
        let at = BakePoint {
            class: crate::tape::lowered::GenClass::M5Wide,
            ..bake_point(8, Some(&crate::tape::targets::M5_10CORE))
        };
        let planes = |tape: &crate::tape::lowered::LoweredMetalTape| {
            tape.commands
                .iter()
                .flat_map(|c| c.lowered().constants.iter().copied())
                .filter(|v| {
                    v.index == crate::tape::kernel_constants::AFFINE_CODES_PLANES_SLOT.get()
                })
                .count()
        };
        let rows = plain(&[embed(k), gemm(n, k)]);
        // The head's family, resolved onto the tape: the matmul's linear family is the head —
        // the gather's table family is its own vote.
        let mut head = row_tape(rows.clone());
        head.as_stored_sources = vec![
            TEST_SITE
                .iter()
                .find(|s| s.kind == WeightKind::Linear)
                .expect("a linear source")
                .ix,
        ];
        let head = lower_subtile_tape_to_metal(&head, &tp(), at).expect("lowers");
        assert_eq!(
            planes(&head),
            0,
            "the head's family votes as-stored, whichever half reads it"
        );
        // The control: a weight no as-stored reader touches votes planes on the wide class —
        // the gather's table family does not reach the matmul's.
        let unshared = lower_subtile_tape_to_metal(&row_tape(rows), &tp(), at).expect("lowers");
        assert!(
            planes(&unshared) > 0,
            "the control: an unshared weight votes planes on the wide class"
        );
    }

    /// The small-M wide band follows MLX's gen-15 boundary
    /// (`affine_qmv_wide_ok`): every production bake profile from the M3 on —
    /// the Mid class bakes against an M4 profile, the M5 class its own —
    /// lowers an m≥2 matvec-band bucket to `affine_qmv_wide`, where the M1
    /// class keeps the fast kernel's fold twin. MLX dispatches the same way
    /// (`use_qmv_wide`, quantized.cpp:537): its own comment says the affine
    /// wide kernel only beats the plain qmv from gen 15 on.
    #[test]
    fn qmv_wide_band_follows_the_gen_15_boundary() {
        fn lower_at(
            profile: &crate::tape::targets::MetalTargetProfile,
        ) -> crate::tape::lowered::LoweredMetalTape {
            lower_subtile_tape_to_metal(
                &row_tape(plain(&[MetalStep::AffineQmm(q_proj())])),
                &tp(),
                bake_point(/*bucket_m=*/ 8, Some(profile)),
            )
            .expect("lower_subtile_tape_to_metal")
        }
        for profile in [
            &crate::tape::targets::M4_10CORE,
            &crate::tape::targets::M5_10CORE,
        ] {
            let command = &lower_at(profile).commands.get(0).lowered();
            assert_eq!(
                command.kernel,
                KernelId::AffineQmvWide,
                "the {:?} class bakes the wide band",
                profile.generation
            );
            assert_eq!(
                command.function,
                "affine_qmv_wide_bf16_s_f16_gs_64_b_4_nv_4_kl_8_batch_0"
            );
        }
        let command = &lower_at(&crate::tape::targets::M1_MAX)
            .commands
            .get(0)
            .lowered();
        assert_eq!(
            command.kernel,
            KernelId::AffineQmvFast,
            "the M1 class keeps the fold twin"
        );
        assert_eq!(
            command.function,
            "affine_qmv_fast_bf16_s_f16_gs_64_b_4_t8_batch_0"
        );
    }

    /// Llama-1B's `q_proj` shape (N=K=2048, gs=64, 4-bit, qmv batch limit 18), slot 7 into slot 11
    /// at layer 3.
    fn q_proj() -> AffineMatmul {
        AffineMatmul {
            input: Slot::new(7),
            output: Slot::new(11),
            layer: LayerId::new(3),
            n: NDim::new(2048),
            k: KDim::new(2048),
            group_size: AffineGroupSize::new(64).unwrap(),
            bits: AffineBits::new(4).unwrap(),
            vector_limit: QmvBatchLimit::new(18),
            ends: QmvEnds::default(),
        }
    }

    /// The lm_head half a sample-rows construct over [`q_proj`] lowers from: its four rows, each
    /// with its `flags` entry.
    fn sampled_rows(flags: [Fence; 4]) -> MetalStepTape {
        use SampleRowsStep::{AllRows, Gather, Matmul, Scatter};
        let row = |s| {
            StepRow::Step(
                MetalStep::SampleRows(SampledMatmul::Affine(q_proj()), s),
                None,
            )
        };
        MetalStepTape {
            lm_head: [Gather, Matmul, Scatter, AllRows].map(row).to_vec(),
            lm_head_barriers: flags.to_vec(),
            lm_head_sources: vec![TEST_SITE.clone(); 4],
            ..MetalStepTape::default()
        }
    }

    /// [`q_proj`] lowered on its own at `at`.
    fn plain_q_proj(at: BakePoint<'_>) -> LoweredMetalTape {
        let rows = row_tape(plain(&[MetalStep::AffineQmm(q_proj())]));
        lower_subtile_tape_to_metal(&rows, &tp(), at).expect("lowers")
    }

    /// Where the matmul lowers to one qmm_t command (bucket 512: Standard), the rows slice: on a
    /// step that samples fewer rows than it runs, the gather, the matmul's qmv at the sampled rows
    /// — their logits at the front of the output, in order — and the gathered activation put
    /// back; the plain matmul over every row on a step that samples each. Each row's flag rides
    /// its first command. The logits buffer then holds the sampled rows, in whole tiles of the
    /// plain matmul's rows.
    #[test]
    fn sampled_rows_slice_where_the_matmul_is_one_qmm_t() {
        use crate::tape::ids::DecodeRows;
        use crate::tape::lowered::Fence as F;
        use crate::tape::lowered::RowTile;
        use crate::tape::lowered::RuntimeGate::{OnlyIfEveryRowSampled, UnlessEveryRowSampled};
        let rows = sampled_rows([F::Coherent, F::None, F::Coherent, F::None]);
        let at = bake_point(512, None);
        let tape = lower_subtile_tape_to_metal(&rows, &tp(), at).expect("lowers");
        assert_eq!(
            gated_steps(&tape),
            [
                (KernelId::GatherSampledRows, Some(UnlessEveryRowSampled)),
                (KernelId::AffineQmvFast, Some(UnlessEveryRowSampled)),
                (KernelId::PutSampledRowsBack, Some(UnlessEveryRowSampled)),
                (KernelId::AffineQmmT, Some(OnlyIfEveryRowSampled)),
            ]
        );
        assert_eq!(
            tape.barrier_before,
            [F::Coherent, F::None, F::Coherent, F::None]
        );
        // The all-rows command IS the plain matmul's.
        let plain = plain_q_proj(at);
        assert!(
            plain.commands.len() == 1
                && tape.commands.get(3).lowered() == plain.commands.get(0).lowered()
        );
        // The gather over the matmul's input, `k` wide, and back over it; one thread per column,
        // walking the sampled rows in order (the rows swap in place). The logits stay at the
        // front: nothing moves them back.
        let [gather, qmv, restore] = [0, 1, 2].map(|i| tape.commands.get(i).lowered());
        for c in [gather, restore] {
            assert!(matches!(
                c.bindings[0],
                Binding::ArenaSlot {
                    slot: 7,
                    binding_index: 0
                }
            ));
            assert_eq!(
                c.bindings[1..],
                [
                    Binding::Runtime {
                        kind: RuntimeBindingKind::SampleIndices,
                        binding_index: 1
                    },
                    Binding::Runtime {
                        kind: RuntimeBindingKind::NumSampleRowsU32,
                        binding_index: 2
                    },
                ]
            );
            assert_eq!(c.dispatch.threadgroups, (2048 / 256, 1, 1));
            assert_eq!(c.dispatch.m_scaling, None);
        }
        // The qmv: one row baked, the live sampled rows at dispatch; the matmul's weight and
        // slots.
        assert_eq!(qmv.function, "affine_qmv_fast_bf16_s_f16_gs_64_b_4_batch_0");
        assert_eq!(qmv.dispatch.threadgroups, (1, 2048 / 4, 1));
        let ms = qmv
            .dispatch
            .m_scaling
            .expect("scales with the sampled rows");
        assert_eq!(ms.set_axis, Some(SetAxis::SampledRows(MScaleAxis::X)));
        let bindings = affine_qmm_bindings(7, 11, LayerId::new(3), src(WeightKind::Linear, 0));
        assert_eq!(qmv.bindings, bindings);
        assert_eq!(tape.splitk_scratch_bytes, 0);
        // qmm_t's tile is 32 rows: a step of 33 sampled rows writes 64 of them.
        assert_eq!(
            tape.logits_rows,
            LogitsRows::Sampled {
                tile: RowTile::Rows32
            }
        );
        assert_eq!(tape.logits_slot_rows(Some(DecodeRows::new(33))), 64);
        assert_eq!(tape.logits_slot_rows(Some(DecodeRows::new(4096))), 512);
        assert_eq!(tape.logits_slot_rows(None), 512);
    }

    /// Where the matmul does not lower to one qmm_t command it runs plain and ungated over every
    /// row, the gather and the all-rows matmul emit nothing, and the scatter moves the sampled
    /// rows' logits to the front on a step that samples fewer rows than it runs: one row (bucket
    /// 1), qmv (bucket 8, under its batch limit), SplitK's pair (bucket 64), the small-M twin
    /// (bucket 64 on a NAX device). The matmul runs under its own row's flag and the fence its
    /// elided gather carried, the compaction under its row's. The logits buffer holds the bucket's
    /// rows.
    #[test]
    fn sampled_rows_run_plain_where_the_matmul_does_not_slice() {
        use crate::tape::lowered::Fence as F;
        use crate::tape::lowered::RuntimeGate::UnlessEveryRowSampled;
        use KernelId as K;
        let m5 = Some(&crate::tape::targets::M5_10CORE);
        let cases = [
            (1, None, K::AffineQmvFast),
            (8, None, K::AffineQmvFast),
            (64, None, K::SplitKReduceSum),
            (64, m5, K::AffineQmmSmallM),
        ];
        for (gather_fences, (bucket_m, profile, last)) in [F::None, F::Coherent]
            .into_iter()
            .flat_map(|g| cases.map(|c| (g, c)))
        {
            let rows = sampled_rows([gather_fences, F::None, F::Coherent, F::Coherent]);
            let at = bake_point(bucket_m, profile);
            let tape = lower_subtile_tape_to_metal(&rows, &tp(), at).expect("lowers");
            let plain = plain_q_proj(at);
            let n = plain.commands.len();
            let commands: Vec<GatedCommand> = tape.commands.iter().collect();
            let (matmul, compact) = commands.split_at(n);
            let plain_commands: Vec<GatedCommand> = plain.commands.iter().collect();
            assert!(matmul == plain_commands, "bucket {bucket_m}: plain");
            assert_eq!(matmul.last().map(|c| c.lowered().kernel), Some(last));
            // The compaction: the gather over the matmul's output, `n` wide.
            let [compact] = compact else {
                panic!("bucket {bucket_m}: one compaction after the matmul");
            };
            assert_eq!(compact.gate, Some(UnlessEveryRowSampled));
            assert_eq!(compact.lowered().kernel, K::GatherSampledRows);
            assert!(matches!(
                compact.lowered().bindings[0],
                Binding::ArenaSlot {
                    slot: 11,
                    binding_index: 0
                }
            ));
            assert_eq!(compact.lowered().dispatch.threadgroups, (2048 / 256, 1, 1));
            assert_eq!(tape.barrier_before[n], F::Coherent);
            assert_eq!(tape.logits_rows, LogitsRows::Bucket);
            // A first command that writes the shared scratch (split-K's partial, a W4A8
            // pre-pass) waits out its last reader whatever its row's flag.
            let writes_scratch = tape.commands.first().is_some_and(|c| {
                c.lowered()
                    .bindings
                    .iter()
                    .any(|b| matches!(b, Binding::Scratch { .. }))
            });
            // A scratch write fences Ordered on its own; the elided gather's carried fence maxes
            // with it.
            let first = match writes_scratch {
                true => F::Ordered.max(gather_fences),
                false => gather_fences,
            };
            // A command no step runs with any before it (the small-M twin, gated against the GEMM's
            // commands) fences as the step does; the step's other later commands (the SplitK reduce,
            // the W4A8 GEMM) read what an earlier one wrote: RAW.
            let flags: Vec<F> = (0..n)
                .map(|c| {
                    let alone = matmul[..c].iter().all(|e| match (e.gate, matmul[c].gate) {
                        (Some(e), Some(g)) => e.excludes(g),
                        _ => false,
                    });
                    if alone { first } else { F::Coherent }
                })
                .collect();
            // At the twin's bucket, the twin is the one such later command.
            if last == K::AffineQmmSmallM {
                assert_eq!(flags.last(), Some(&first), "bucket {bucket_m}: the twin");
            }
            assert_eq!(
                tape.barrier_before[..n],
                flags,
                "bucket {bucket_m}, {gather_fences:?}"
            );
            assert_eq!(tape.splitk_scratch_bytes, plain.splitk_scratch_bytes);
        }
    }

    /// On an M5 target, an MLX-affine 4-bit GEMM in a prefill bucket runs
    /// W4A8: the pre-pass quantizes the GEMM's input into the shared scratch
    /// (behind a barrier), and the GEMM reads it there with the GEMM's own
    /// weights and output. Both declare the codes offset-8. 8-bit weights,
    /// a group size the kernel lacks and older devices keep their qmm_t; only
    /// the 4-bit codes on M5 are offset-8. The lm_head slice replaces the
    /// pair on non-spec steps and keeps it for spec verification.
    #[test]
    fn w4a8_serves_prefill_gemms_on_m5() {
        use crate::tape::kernel_constants::AffineCodes;
        use crate::tape::lowered::RuntimeGate::{OnlyIfEveryRowSampled, UnlessEveryRowSampled};
        let gemm = |gs, bits| AffineMatmul {
            input: Slot::new(0),
            output: Slot::new(1),
            layer: LayerId::new(0),
            n: NDim::new(3072),
            k: KDim::new(8192),
            group_size: AffineGroupSize::new(gs).unwrap(),
            bits: AffineBits::new(bits).unwrap(),
            vector_limit: QmvBatchLimit::new(10),
            ends: QmvEnds::default(),
        };
        let lower_at = |rows: MetalStepTape, profile| {
            lower_subtile_tape_to_metal(&rows, &tp(), bake_point(512, profile)).expect("lowers")
        };
        let backbone = |g| row_tape(plain(&[MetalStep::AffineQmm(g)]));
        let codes = |tape: &LoweredMetalTape| -> Vec<AffineCodes> {
            tape.commands
                .iter()
                .map(|c| AffineCodes::of_constants(c.lowered().constants))
                .collect()
        };
        let m5 = Some(&crate::tape::targets::M5_10CORE);

        let tape = lower_at(backbone(gemm(64, 4)), m5);
        assert_eq!(
            gated_steps(&tape),
            [
                (KernelId::AffineW4a8Quant, None),
                (KernelId::AffineQmmW4a8, None)
            ]
        );
        let (quant, qmm) = (
            &tape.commands.get(0).lowered(),
            &tape.commands.get(1).lowered(),
        );
        assert_eq!(
            quant.bindings,
            [
                Binding::ArenaSlot {
                    slot: 0,
                    binding_index: 0
                },
                Binding::Scratch { binding_index: 1 },
            ]
        );
        assert_eq!(quant.dispatch.threadgroups, (8192 / 64 / 16, 512, 1));
        let p = tp();
        assert_eq!(
            qmm.function,
            qmm_w4a8_static_name(
                W4a8Rows::Dense,
                dequant_dtype_for(&p),
                scale_dtype_for(&p),
                64,
                W4a8Tile::Cols128
            )
        );
        assert_eq!(
            qmm.dispatch.threadgroups,
            (3072 / 128, 512 / W4A8_TILE_ROWS, 1)
        );
        assert!(
            qmm.bindings
                .contains(&Binding::Scratch { binding_index: 3 })
        );
        assert!(tape.splitk_scratch_bytes >= w4a8_scratch_bytes(512, 8192));
        assert!(
            tape.barrier_before[0] != Fence::None,
            "the pre-pass waits out the scratch's last reader"
        );
        assert_eq!(codes(&tape), [AffineCodes::Offset8; 2]);

        for (g, profile, want) in [
            (gemm(64, 8), m5, AffineCodes::AsWritten),
            (gemm(32, 4), m5, AffineCodes::Offset8),
            (
                gemm(64, 4),
                Some(&crate::tape::targets::M1_8CORE),
                AffineCodes::AsWritten,
            ),
        ] {
            let tape = lower_at(backbone(g), profile);
            assert!(
                tape.commands
                    .iter()
                    .all(|c| c.lowered().kernel != KernelId::AffineQmmW4a8),
                "{g:?}: no W4A8"
            );
            assert!(codes(&tape).iter().all(|&c| c == want), "{g:?}");
        }

        // The lm_head's sampled rows replace the pair on a step that samples fewer rows than it
        // runs, and keep it for one that samples each.
        use SampleRowsStep::{AllRows, Gather, Matmul, Scatter};
        let row = |s| {
            let g = SampledMatmul::Affine(gemm(64, 4));
            StepRow::Step(MetalStep::SampleRows(g, s), None)
        };
        let sampled = MetalStepTape {
            lm_head: [Gather, Matmul, Scatter, AllRows].map(row).to_vec(),
            lm_head_barriers: vec![Fence::Coherent; 4],
            lm_head_sources: vec![TEST_SITE.clone(); 4],
            ..MetalStepTape::default()
        };
        let steps = gated_steps(&lower_at(sampled, m5));
        assert!(steps.contains(&(KernelId::GatherSampledRows, Some(UnlessEveryRowSampled))));
        assert!(steps.ends_with(&[
            (KernelId::AffineW4a8Quant, Some(OnlyIfEveryRowSampled)),
            (KernelId::AffineQmmW4a8, Some(OnlyIfEveryRowSampled)),
        ]));
    }

    /// On the wide class, a W4A8 GEMM in a bucket of at most two row tiles whose one row tile
    /// holds too few simdgroups for the cores splits K the fewest ways that fill them
    /// (Qwen3.8-27B's verify, in the 64-row bucket: its MLP down, o_proj, k and v), and one whose
    /// row tile already fills them 4 ways (gate/up), keeping the tiled GEMM past the widest row
    /// tile that splits (the lm_head) and in every bucket past two row tiles; the M5 class keeps
    /// the tiled GEMM throughout.
    #[test]
    fn a_sparse_w4a8_grid_splits_k_on_the_wide_class() {
        use crate::quantized::{W4a8Gemm, W4a8SplitK};
        use crate::tape::lowered::GenClass::{M5, M5Wide};
        use W4a8Gemm::{SplitK, Tiled};
        use W4a8SplitK::{Ways2, Ways4, Ways8};
        let p = tp();
        let (dtype, scale) = (dequant_dtype_for(&p), scale_dtype_for(&p));
        let gemm = |n, k| {
            row_tape(plain(&[MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(0),
                output: Slot::new(1),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(k),
                group_size: AffineGroupSize::new(64).unwrap(),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ends: QmvEnds::default(),
            })]))
        };
        let wide = Tiled(W4a8Tile::Cols128);
        // (class, bucket, n, k, kernel, grid width, threads)
        let cases = [
            (M5Wide, 64, 17408, 5120, SplitK(Ways4), 544, 128),
            (M5Wide, 64, 248320, 5120, wide, 1940, 128),
            (M5Wide, 128, 17408, 5120, wide, 136, 128),
            (M5Wide, 64, 5120, 17408, SplitK(Ways4), 160, 128),
            (M5Wide, 32, 5120, 17408, SplitK(Ways4), 160, 128),
            (M5Wide, 64, 1024, 5120, SplitK(Ways8), 32, 256),
            (M5Wide, 64, 10240, 5120, SplitK(Ways2), 320, 64),
            (M5Wide, 64, 1024, 128, SplitK(Ways2), 32, 64),
            (M5Wide, 128, 5120, 17408, wide, 40, 128),
            (M5Wide, 512, 1024, 5120, wide, 8, 128),
            (M5, 64, 5120, 17408, wide, 40, 128),
        ];
        for (class, bucket_m, n, k, kernel, grid, threads) in cases {
            let at = BakePoint {
                class,
                ..bake_point(bucket_m, Some(&crate::tape::targets::M5_10CORE))
            };
            let tape = lower_subtile_tape_to_metal(&gemm(n, k), &tp(), at).expect("lowers");
            let qmm = &tape.commands.get(1).lowered();
            let case = format!("{class:?} bucket {bucket_m} n {n} k {k}");
            assert_eq!(qmm.kernel, KernelId::AffineQmmW4a8, "{case}");
            assert_eq!(qmm.function, kernel.static_name(dtype, scale, 64), "{case}");
            let rows = bucket_m / W4A8_TILE_ROWS;
            assert_eq!(qmm.dispatch.threadgroups, (grid, rows, 1), "{case}");
            assert_eq!(
                qmm.dispatch.threads_per_threadgroup,
                (threads, 1, 1),
                "{case}"
            );
        }
    }

    /// A W4A8 pre-pass over the rows the RMSNorm just before it wrote folds into the norm: its
    /// quantizing twin (`rmsnorm_w4a8q_*`, `fused_add_rmsnorm_w4a8q_*`) writes the scratch, with the
    /// pre-pass's rows at slot 6 and the scratch at binding 3, and the GEMMs read it behind a
    /// coherent fence. Qwen3.8-27B's layer shapes on the wide class, at the 64- and 32-row
    /// buckets (the 2-lane verify's 16 rows run in the 64-row one): the pre-passes after the input
    /// norm (qkv, z) and the post-attention norm (gate, up) go; the ones after a GEMM (the GDN out
    /// projection's input) and after SiluMul (down's) stay. The 16-row bucket has no W4A8 GEMM (not
    /// a multiple of its 32-row tile). The 8-row bucket's pre-pass runs `OnlyIfSmallMTokens`, the
    /// norm on every step: it stays.
    #[test]
    fn a_w4a8_pre_pass_after_a_norm_folds_into_the_norm() {
        use crate::tape::lowered::GenClass::M5Wide;
        use KernelId::{AffineW4a8Quant as Quant, FusedAddRmsNorm, RmsNorm};
        let gemm = |input, output, n, k| {
            MetalStep::AffineQmm(AffineMatmul {
                input: Slot::new(input),
                output: Slot::new(output),
                layer: LayerId::new(0),
                n: NDim::new(n),
                k: KDim::new(k),
                group_size: AffineGroupSize::new(64).unwrap(),
                bits: AffineBits::new(4).unwrap(),
                vector_limit: QmvBatchLimit::new(10),
                ends: QmvEnds::default(),
            })
        };
        let hidden = crate::tape::ids::HiddenSize::new(5120);
        let steps = [
            // The input norm, then qkv and z of its rows.
            MetalStep::RmsNorm(
                Slot::new(1),
                Slot::new(0),
                LayerId::new(0),
                hidden,
                RowsPerToken::new(1),
            ),
            gemm(0, 2, 10240, 5120),
            gemm(0, 3, 6144, 5120),
            // The out projection of another activation.
            gemm(4, 5, 5120, 6144),
            // The post-attention norm, then gate and up of its rows.
            MetalStep::FusedAddRmsNorm(
                Slot::new(5),
                Slot::new(1),
                LayerId::new(0),
                hidden,
                RowsPerToken::new(1),
            ),
            gemm(5, 6, 17408, 5120),
            gemm(5, 7, 17408, 5120),
            MetalStep::SiluMul(
                Slot::new(6),
                Slot::new(7),
                Slot::new(4),
                IntermediateSize::new(17408),
            ),
            gemm(4, 3, 5120, 17408),
        ];
        // One weight per projection, as a real layer states them: qkv (k=5120) and the out
        // projection (k=6144) are distinct families, each its own vote — so each row's site
        // names its own Linear source, where the shared [`TEST_SITE`] would collapse every
        // projection onto one weight read at three contraction widths.
        let rows = plain(&steps);
        let sites: Vec<Vec<RowSource>> = (0..rows.len())
            .map(|row| {
                let mut site = TEST_SITE.clone();
                for s in &mut site {
                    if s.kind == WeightKind::Linear {
                        s.ix = SourceIx::new(10_000 + 10 * row as u32 + s.ix.get() % 10);
                    }
                }
                site
            })
            .collect();
        let lower = |bucket_m| {
            let at = BakePoint {
                class: M5Wide,
                ..bake_point(bucket_m, Some(&crate::tape::targets::M5_10CORE))
            };
            let tape = MetalStepTape {
                backbone_barriers: vec![Fence::Coherent; rows.len()],
                backbone_sources: sites.clone(),
                backbone: rows.clone(),
                ..MetalStepTape::default()
            };
            lower_subtile_tape_to_metal(&tape, &tp(), at).expect("lowers")
        };
        for bucket_m in [64, 32] {
            let tape = lower(bucket_m);
            let kinds: Vec<KernelId> = tape.commands.iter().map(|c| c.lowered().kernel).collect();
            let at = |k: KernelId| kinds.iter().position(|&e| e == k).expect("lowered");
            let quants: Vec<usize> = (kinds.iter().enumerate())
                .filter(|(_, k)| **k == Quant)
                .map(|(i, _)| i)
                .collect();
            let case = format!("bucket {bucket_m}: {kinds:?}");
            // Two pre-passes stay: the out projection's (after a GEMM) and down's (after SiluMul).
            assert_eq!(quants.len(), 2, "{case}");
            assert_eq!(
                kinds[quants[0] - 1],
                KernelId::AffineQmmW4a8,
                "{case}: the out projection's pre-pass follows a GEMM"
            );
            assert_eq!(
                kinds[quants[1] - 1],
                KernelId::SiluMul,
                "{case}: down's pre-pass follows SiluMul"
            );
            let p = tp();
            for (norm, plain) in [
                (RmsNorm, rmsnorm_kernel_static_name(&p, scale_dtype_for(&p))),
                (
                    FusedAddRmsNorm,
                    fused_add_rmsnorm_kernel_static_name(&p, scale_dtype_for(&p)),
                ),
            ] {
                let i = at(norm);
                let c = &tape.commands.get(i).lowered();
                assert_eq!(
                    c.function,
                    quantizing_symbol(plain).expect("a twin"),
                    "{case}"
                );
                assert!(
                    (c.constants.iter()).any(|v| *v == ConstantValue::uint(6, bucket_m)),
                    "{case}: the scratch's rows"
                );
                assert!(
                    c.bindings.contains(&Binding::Scratch { binding_index: 3 }),
                    "{case}"
                );
                assert!(
                    tape.barrier_before[i] >= Fence::Ordered,
                    "{case}: writes the scratch"
                );
                // The GEMMs of its rows follow it, the first behind a coherent fence.
                assert_ne!(kinds[i + 1], Quant, "{case}");
                assert!(matches!(kinds[i + 1], KernelId::AffineQmmW4a8), "{case}");
                assert_eq!(tape.barrier_before[i + 1], Fence::Coherent, "{case}");
            }
            assert!(
                tape.splitk_scratch_bytes >= w4a8_scratch_bytes(bucket_m, 17408),
                "{case}"
            );
        }
        // The 16- and 8-row buckets: each's small-M pre-pass (`OnlyIfSmallMTokens`) folds into
        // the ungated norm, which writes the small-M tile's 16-row scratch on every step.
        for bucket_m in [16, 8] {
            let tape = lower(bucket_m);
            let kinds: Vec<KernelId> = tape.commands.iter().map(|c| c.lowered().kernel).collect();
            let case = format!("bucket {bucket_m}: {kinds:?}");
            assert_eq!(kinds[0], RmsNorm, "{case}");
            assert_ne!(kinds[1], Quant, "{case}");
            let c = &tape.commands.get(0);
            let p = tp();
            assert_eq!(
                c.lowered().function,
                quantizing_symbol(rmsnorm_kernel_static_name(&p, scale_dtype_for(&p)))
                    .expect("a twin"),
                "{case}"
            );
            assert_eq!(c.gate, None, "{case}: the norm runs on every step");
            assert!(
                (c.lowered().constants.iter())
                    .any(|v| *v == ConstantValue::uint(6, W4A8_SMALL_M_ROWS)),
                "{case}: the small-M tile's scratch rows"
            );
        }
    }

    /// W4A8 matmuls of one activation in a row share its pre-pass, whatever their widths: the
    /// next one's GEMM reads the scratch as the first left it, behind no barrier of its own
    /// (nothing it reads is in flight). A matmul of another activation quantizes its own, and so
    /// does the first matmul inside a loop: its previous command is another iteration's. A
    /// cache-only forward plays a skipped row's pre-pass when a row it plays reuses it.
    #[test]
    fn w4a8_matmuls_of_one_activation_share_its_pre_pass() {
        use crate::tape::ids::{BodyLen, LayerStride, LoopIters};
        use KernelId::{AffineQmmW4a8 as Gemm, AffineW4a8Quant as Quant};
        let m5 = Some(&crate::tape::targets::M5_10CORE);
        let gemm = |input, output, n| {
            StepRow::Step(
                MetalStep::AffineQmm(AffineMatmul {
                    input: Slot::new(input),
                    output: Slot::new(output),
                    layer: LayerId::new(0),
                    n: NDim::new(n),
                    k: KDim::new(2048),
                    group_size: AffineGroupSize::new(64).unwrap(),
                    bits: AffineBits::new(4).unwrap(),
                    vector_limit: QmvBatchLimit::new(10),
                    ends: QmvEnds::default(),
                }),
                None,
            )
        };
        let looped = StepRow::Loop {
            iters: LoopIters::new(2),
            body: BodyLen::new(1),
            stride: LayerStride::new(1),
        };
        // q, k and v of slot 0, the output projection of slot 4, then a loop over slot 0's.
        let rows = vec![
            gemm(0, 1, 4096),
            gemm(0, 2, 512),
            gemm(0, 3, 512),
            gemm(4, 5, 2048),
            looped,
            gemm(0, 6, 512),
        ];
        let mut tape = row_tape(rows);
        tape.backbone_barriers = vec![Fence::None; 6];
        // A cache-only forward skips the q projection, and plays the pre-pass k and v reuse.
        tape.backbone_live = cache_plays(&[false, true, true, false, false, true]);
        let tape = lower_subtile_tape_to_metal(&tape, &tp(), bake_point(512, m5)).expect("lowers");
        let kinds: Vec<KernelId> = tape.commands.iter().map(|c| c.lowered().kernel).collect();
        assert_eq!(kinds, [Quant, Gemm, Gemm, Gemm, Quant, Gemm, Quant, Gemm]);
        assert_eq!(
            tape.live.iter().map(|p| p.cache_writes).collect::<Vec<_>>(),
            [true, false, true, true, false, false, true, true]
        );
        assert_eq!(
            tape.barrier_before,
            [
                Fence::Ordered,
                Fence::Coherent,
                Fence::None,
                Fence::None,
                Fence::Ordered,
                Fence::Coherent,
                Fence::Ordered,
                Fence::Coherent,
            ]
        );
    }

    /// The logit tail over the sampled rows — the soft cap, the scale — is one ungated in-place
    /// command over the logits at the buffer's front: its grid one row of threadgroups a live
    /// sampled row, its constants the plain op's and the row width. A soft cap outside the tail
    /// caps its every row.
    #[test]
    fn the_logit_tail_runs_over_the_sampled_rows() {
        use crate::tape::lowered::ActivationWidth;
        let p = with(tp(), |x| x.final_softcap = Some(SoftCap::new(30.0)));
        let width = ActivationWidth::of_cols(1000);
        let at = |step: &MetalStep| {
            let tape = row_tape(plain(std::slice::from_ref(step)));
            lower_subtile_tape_to_metal(&tape, &p, bake_point(512, None)).expect("lowers")
        };
        let every = at(&MetalStep::TanhSoftCap(Slot::new(2), Slot::new(2), width));
        assert_eq!(gated_steps(&every), [(KernelId::TanhSoftCap, None)]);
        assert_eq!(
            every.commands.get(0).lowered().function,
            "tanh_soft_cap_bf16_specialized"
        );
        let scale = LogitOp::Scale(Scale::new(0.25));
        for (op, kernel, function, constant, [input, output]) in [
            (
                LogitOp::SoftCap,
                KernelId::TanhSoftCap,
                "tanh_soft_cap_sampled_bf16",
                ConstantValue::float(1, 30.0),
                [0, 1],
            ),
            (
                scale,
                KernelId::ScalarMul,
                "scalar_mul_sampled_bf16",
                ConstantValue::float(2, 0.25),
                [1, 0],
            ),
        ] {
            let tape = at(&MetalStep::SampledLogits(
                Slot::new(2),
                Slot::new(2),
                op,
                width,
            ));
            assert_eq!(gated_steps(&tape), [(kernel, None)]);
            let c = tape.commands.get(0).lowered();
            assert_eq!(c.function, function);
            assert_eq!(c.constants, [constant, ConstantValue::uint(6, 1000)]);
            assert_eq!(
                c.bindings,
                [
                    Binding::ArenaSlot {
                        slot: 2,
                        binding_index: input
                    },
                    Binding::ArenaSlot {
                        slot: 2,
                        binding_index: output
                    },
                ]
            );
            assert_eq!(c.dispatch.threadgroups, (4, 512, 1));
            let scaling = c.dispatch.m_scaling.expect("row-scaled");
            assert_eq!(scaling.set_axis, Some(SetAxis::SampledRows(MScaleAxis::Y)));
        }
    }

    /// A multi-token tape runs its own attention off decode steps over the dense scratch: K and V
    /// staged before it — K re-roping no span block: the stage writes it as the dense cache holds
    /// it. On a decode step it yields to the int8 decode: the split pair.
    #[test]
    fn prefill_int8_attends_the_staged_scratch() {
        let prefill = attention(MetalStep::AttentionPrefillPaged, 0, NeoX);
        let tape = lower_int8_layer(prefill, 64);
        let mut want = vec![(KernelId::RopeAppend, None)];
        let own = own_attention_steps(&tape);
        assert!(!own.is_empty(), "the attention's own commands");
        want.extend(int8_attention_steps(
            &own,
            &[
                (
                    KernelId::AttentionDecodeInt8,
                    Some(RuntimeGate::OnlyIfDecodeStep),
                ),
                (
                    KernelId::AttentionDecodeCombine,
                    Some(RuntimeGate::OnlyIfDecodeStep),
                ),
            ],
        ));
        assert_eq!(gated_steps(&tape), want);
        // K, then V: each binds its own codes and scales, and no rotary table.
        use RuntimeBindingKind as RB;
        let layer = crate::tape::ids::LayerId::new(0);
        let staged: Vec<(RB, RB)> = (tape.commands.iter())
            .filter(|c| c.lowered().kernel == KernelId::KvStage)
            .map(|c| {
                let c = c.lowered();
                assert!(!(c.bindings.iter()).any(|b| matches!(b, Binding::Source { .. })));
                let kind = |i: usize| match c.bindings[i] {
                    Binding::Runtime { kind, .. } => kind,
                    other => panic!("staging binding {other:?}"),
                };
                (kind(5), kind(6))
            })
            .collect();
        assert_eq!(
            staged,
            [
                (RB::KvCodesK { layer }, RB::KvScalesK { layer }),
                (RB::KvCodesV { layer }, RB::KvScalesV { layer }),
            ]
        );
        let split = |tape: &LoweredMetalTape| {
            tape.commands
                .iter()
                .find(|c| c.lowered().kernel == KernelId::AttentionDecodeInt8)
                .map(|c| c.lowered())
                .expect("the split")
        };
        let decode_form = lower_int8_layer(attention(MetalStep::AttentionViaCache, 0, NeoX), 64);
        assert!(
            split(&tape) == split(&decode_form),
            "the split is the decode kernel's form of the same attention"
        );
    }

    /// The rope-once scratch holds one sequence's keys, so a prefill attention
    /// that reads it runs only on single-sequence steps. A step with several
    /// sequences runs a per-row twin reading K through each sequence's own
    /// block-table row: the same kernel reading the cache's roped K as is, or,
    /// when the step holds an unrotated span block, the sdpa-paged kernel
    /// re-roping it (cos_sin). All keep their int8 gate. Checked for the
    /// full and sliding arms.
    #[test]
    fn prefill_attention_reads_the_rope_once_scratch_only_for_one_sequence() {
        use crate::tape::lowered::RuntimeGate::{
            OnlyIfOneSequence, OnlyIfUnrotatedBlocks, UnlessDecodeStep, UnlessOneSequence,
            UnlessUnrotatedBlocks,
        };
        let p = with_attention(int8_consts(), TP_GEOM, TP_GEOM, Some(512), KvRope::OnRead);
        let one = RuntimeGate::All(&[UnlessDecodeStep, OnlyIfOneSequence]);
        let plain = RuntimeGate::All(&[UnlessDecodeStep, UnlessOneSequence, UnlessUnrotatedBlocks]);
        let reroping =
            RuntimeGate::All(&[UnlessDecodeStep, UnlessOneSequence, OnlyIfUnrotatedBlocks]);
        for attention in [
            attention(MetalStep::AttentionPrefillPaged, 0, NeoX),
            attention(MetalStep::SlidingAttentionPrefillPaged, 0, NeoX),
        ] {
            let tape = lower_int8(
                &p,
                coded(kv_writer(0, Causal, LLAMA_KV), attention.clone()),
                64,
            );
            let own: Vec<GatedCommand> = tape
                .commands
                .iter()
                .filter(|c| [one, plain, reroping].iter().any(|g| c.gate == Some(*g)))
                .collect();
            assert_eq!(
                own.iter()
                    .map(|c| (c.lowered().kernel, c.gate))
                    .collect::<Vec<_>>(),
                [
                    (KernelId::RopeOnceSteel, Some(one)),
                    (KernelId::AttentionPrefillSdpaPaged, Some(one)),
                    (KernelId::AttentionPrefillSdpaPaged, Some(plain)),
                    (KernelId::AttentionPrefillSdpaPaged, Some(reroping)),
                ],
                "{attention:?}"
            );
            let binds =
                |c: &GatedCommand, f: fn(&Binding) -> bool| c.lowered().bindings.iter().any(f);
            let scratch = |b: &Binding| matches!(b, Binding::RopedKScratch { .. });
            let cos_sin = |b: &Binding| matches!(b, Binding::Source { .. });
            assert!(binds(&own[1], scratch) && !binds(&own[1], cos_sin));
            assert!(!binds(&own[2], scratch) && !binds(&own[2], cos_sin));
            assert!(!binds(&own[3], scratch) && binds(&own[3], cos_sin));
            assert_eq!(
                own[2].lowered().function,
                own[1].lowered().function,
                "the plain twin is the scratch attention's own kernel"
            );
            assert_eq!(
                own[3].lowered().function,
                "attention_prefill_sdpa_v2_paged_bf16_specialized"
            );
        }
    }

    /// gpt-oss's prefill attention binds its sinks weight, a model source like the rotary table: its
    /// plain twin still runs only on steps without unrotated blocks and its re-roping twin only on
    /// steps with them. Told apart by any source, both read as re-roping and a step of several
    /// sequences ran both, the sdpa-paged one ~35x the NAX one (a base-M5 2x800-token step: 1.63 s
    /// against 0.80 s for one 1600-token prompt).
    #[test]
    fn a_sinks_prefill_attention_keeps_its_plain_twin_plain() {
        use crate::tape::lowered::RuntimeGate::{
            OnlyIfUnrotatedBlocks, UnlessDecodeStep, UnlessOneSequence, UnlessUnrotatedBlocks,
        };
        let p = with_attention(int8_consts(), TP_GEOM, TP_GEOM, Some(512), KvRope::OnRead);
        let plain = RuntimeGate::All(&[UnlessDecodeStep, UnlessOneSequence, UnlessUnrotatedBlocks]);
        let reroping =
            RuntimeGate::All(&[UnlessDecodeStep, UnlessOneSequence, OnlyIfUnrotatedBlocks]);
        for attention in [
            attention(MetalStep::AttentionPrefillPaged, 0, NeoX),
            attention(MetalStep::SlidingAttentionPrefillPaged, 0, NeoX),
        ] {
            let mut tape = row_tape(coded(kv_writer(0, Causal, LLAMA_KV), attention.clone()));
            let mut site = TEST_SITE.clone();
            site.push(RowSource {
                kind: WeightKind::AttnSinks,
                ix: SINKS_IX,
            });
            for (row, row_site) in tape.backbone.iter().zip(&mut tape.backbone_sources) {
                if let StepRow::Step(
                    MetalStep::AttentionPrefillPaged(..)
                    | MetalStep::SlidingAttentionPrefillPaged(..),
                    _,
                ) = row
                {
                    *row_site = site.clone();
                }
            }
            let lowered = lower_subtile_tape_to_metal(&tape, &p, bake_point(64, None))
                .expect("lower_subtile_tape_to_metal");
            let twins: Vec<GatedCommand> = (lowered.commands.iter())
                .filter(|c| c.lowered().kernel == KernelId::AttentionPrefillSdpaPaged)
                .filter(|c| [plain, reroping].iter().any(|g| c.gate == Some(*g)))
                .collect();
            assert_eq!(
                twins.iter().map(|c| c.gate).collect::<Vec<_>>(),
                [Some(plain), Some(reroping)],
                "{attention:?}"
            );
            let sinks = |c: &GatedCommand| {
                (c.lowered().bindings.iter()).any(|b| {
                    matches!(
                        b,
                        Binding::Source {
                            binding_index: 9,
                            ..
                        }
                    )
                })
            };
            assert!(
                sinks(&twins[0]) && sinks(&twins[1]),
                "both twins keep the sinks"
            );
        }
    }

    /// Gemma-4's hd512 global prefill over 32-token pages runs the simdgroup
    /// WIDE steel kernel (the pre-NAX port of the NAX wide kernel) with its
    /// rope-once twin at the wide kernel's page size: single-sequence steps
    /// rope K once into the shared scratch, run the wide attention off it, and
    /// carry a plain twin of the same kernel for multi-sequence steps without
    /// unrotated blocks; steps holding unrotated span blocks run the sdpa-paged
    /// kernel re-roping them (cos_sin). Both codecs keep their decode gate.
    #[test]
    fn hd512_global_prefill_runs_the_wide_steel_kernel() {
        use crate::tape::lowered::RuntimeGate::{
            OnlyIfOneSequence, OnlyIfUnrotatedBlocks, UnlessDecodeStep, UnlessOneSequence,
            UnlessUnrotatedBlocks,
        };
        use crate::tape::lowered::SeqScope;
        for (codec, step_gate) in [
            (KvCodec::Dense, None),
            (KvCodec::Int8, Some(UnlessDecodeStep)),
        ]
        .into_iter()
        {
            let one = RuntimeGate::and(step_gate, &[OnlyIfOneSequence]);
            let plain_gate =
                RuntimeGate::and(step_gate, &[UnlessOneSequence, UnlessUnrotatedBlocks]);
            let reroping = RuntimeGate::and(step_gate, &[UnlessOneSequence, OnlyIfUnrotatedBlocks]);
            let p = with(
                with_attention(
                    tp(),
                    TP_GEOM,
                    geom(32, 2, 512, 128, 32),
                    None,
                    KvRope::OnRead,
                ),
                |x| x.kv_codec = codec,
            );
            let attention = attention(MetalStep::AttentionPrefillPaged, 0, NeoX);
            let writer = kv_writer(0, Causal, LLAMA_KV);
            // A dense model's tape carries the layer as written; a coded one's, as the codec
            // pass expands it.
            let rows = match crate::MetalKvCodec::of(codec) {
                crate::MetalKvCodec::Dense => plain(&[writer, attention]),
                crate::MetalKvCodec::Int8 => coded(writer, attention),
            };
            let tape = lower_int8(&p, rows, 64);
            let gated = |g: RuntimeGate| {
                tape.commands
                    .iter()
                    .filter(move |c| c.gate == Some(g))
                    .map(|c| c.lowered())
            };
            let own: Vec<_> = gated(one).collect();
            assert_eq!(
                own.iter().map(|c| c.kernel).collect::<Vec<_>>(),
                [KernelId::RopeOnceSteel, KernelId::AttentionPrefillSdpaPaged],
                "{codec:?}"
            );
            assert_eq!(own[0].library, "attention_steel_wide_paged");
            assert_eq!(own[0].function, "rope_once_steel_wide_bf16");
            assert_eq!(own[1].library, "attention_steel_wide_paged");
            assert_eq!(own[1].function, "attention_steel_wide_paged_bf16");
            assert_eq!(own[1].dispatch.threads_per_threadgroup, (512, 1, 1));
            assert_eq!(own[1].dispatch.threadgroups.0, 2, "bucket_m 64 / BQ 32");
            assert!(own.iter().all(|c| c.seq_scope() == SeqScope::RowZero));
            // The plain twin is the same wide kernel, reading the cache's
            // roped K (no scratch).
            assert_eq!(
                gated(plain_gate).map(|c| c.function).collect::<Vec<_>>(),
                [own[1].function],
                "{codec:?}"
            );
            assert_eq!(
                gated(reroping).map(|c| c.function).collect::<Vec<_>>(),
                ["attention_prefill_sdpa_v2_paged_bf16_specialized"],
                "{codec:?}"
            );
            // The rope-once scratch is sized (per-sequence block capacity),
            // not zero: the wide path reads pre-roped K from it.
            assert!(tape.roped_k_scratch_bytes > 0);
        }
    }

    /// head_dim 512 over 16-token pages takes the wide kernel too: its tile law covers every page
    /// of whole key groups — dense or int8, whatever the GQA ratio.
    #[test]
    fn hd512_prefill_takes_the_wide_kernel_at_any_page() {
        for (codec, kv_heads) in [KvCodec::Dense, KvCodec::Int8]
            .into_iter()
            .flat_map(|c| [2, 16].map(|h| (c, h)))
        {
            let p = with(
                with_attention(
                    tp(),
                    TP_GEOM,
                    geom(32, kv_heads, 512, 128, 16),
                    None,
                    KvRope::OnRead,
                ),
                |x| x.kv_codec = codec,
            );
            let attention = attention(MetalStep::AttentionPrefillPaged, 0, NeoX);
            let writer = kv_writer(0, Causal, LLAMA_KV);
            let rows = match crate::MetalKvCodec::of(codec) {
                crate::MetalKvCodec::Dense => plain(&[writer, attention]),
                crate::MetalKvCodec::Int8 => coded(writer, attention),
            };
            let tape = lower_int8(&p, rows, 64);
            let commands: Vec<_> = tape.commands.iter().map(|c| c.lowered()).collect();
            assert!(
                (commands.iter()).any(|c| c.function == "attention_steel_wide_paged_bf16"),
                "{codec}: {kv_heads} kv heads"
            );
        }
    }

    /// A command computing batch row 0 only, in a step without a per-row
    /// twin that re-ropes span blocks, is refused: some step with several
    /// sequences would run no attention, or row 0's for every sequence.
    #[test]
    fn a_row_zero_command_without_a_reroping_per_row_twin_is_refused() {
        use crate::tape::lowered::SeqScope;
        let p = with_attention(int8_consts(), TP_GEOM, TP_GEOM, None, KvRope::OnRead);
        let attention = attention(MetalStep::AttentionPrefillPaged, 0, NeoX);
        let tape = lower_int8(&p, coded(kv_writer(0, Causal, LLAMA_KV), attention), 64);
        let cmds: Vec<GatedCommand> = tape
            .commands
            .iter()
            .filter(|c| {
                matches!(
                    c.lowered().kernel,
                    KernelId::RopeOnceSteel | KernelId::AttentionPrefillSdpaPaged
                )
            })
            .map(|c| GatedCommand::ungated(c.lowered()))
            .collect();
        let [rope_once, scratch, plain, reroping] = cmds[..] else {
            panic!("{} commands", cmds.len());
        };
        assert_eq!(rope_once.lowered().seq_scope(), SeqScope::RowZero);
        assert_eq!(scratch.lowered().seq_scope(), SeqScope::RowZero);
        for without_reroping in [vec![rope_once, scratch], vec![rope_once, scratch, plain]] {
            assert!(matches!(
                route_by_sequence_count(7, without_reroping),
                Err(LoweringError::RowZeroWithoutPerRowTwin {
                    index: 7,
                    kernel: KernelId::RopeOnceSteel
                })
            ));
        }
        assert!(route_by_sequence_count(7, vec![rope_once, scratch, reroping]).is_ok());
    }

    /// Every binding of `cmd` bound at `index` or later, in order.
    fn bound_from(cmd: &LoweredCommand, index: u8) -> Vec<Binding> {
        let at = |b: &Binding| match *b {
            Binding::Runtime { binding_index, .. }
            | Binding::Source { binding_index, .. }
            | Binding::ArenaSlot { binding_index, .. }
            | Binding::MoeScratch { binding_index, .. } => binding_index,
            other => panic!("int8 command binding {other:?}"),
        };
        cmd.bindings
            .iter()
            .filter(|b| at(b) >= index)
            .copied()
            .collect()
    }

    /// The writer's encode binds exactly the ABI `kv_writer.h`'s `KV_WRITER_INT8_BUFFERS`
    /// declares, in order, and carries its switch at slot 10 alone.
    #[test]
    fn int8_writer_encode_binds_the_kernel_abi() {
        use RuntimeBindingKind as RB;
        let layer = crate::tape::ids::LayerId::new(0);
        let rt = |binding_index, kind| Binding::Runtime {
            kind,
            binding_index,
        };
        let tape = lower_int8_layer(attention(MetalStep::AttentionViaCache, 0, Interleaved), 1);
        let writer = tape.commands.get(0).lowered();
        assert_eq!(writer.kernel, KernelId::RopeAppend);
        assert_eq!(
            bound_from(&writer, 16),
            [
                rt(16, RB::KvCodesK { layer }),
                rt(17, RB::KvScalesK { layer }),
                rt(18, RB::KvCodesV { layer }),
                rt(19, RB::KvScalesV { layer }),
            ]
        );
        let encode: Vec<ConstantValue> = (writer.constants.iter())
            .filter(|c| c.index >= 10)
            .copied()
            .collect();
        assert_eq!(encode, [ConstantValue::uint(10, 1)]);
    }

    /// granite regression: the terminal `logits *= recip(logits_scaling)`
    /// ScalarMul must broadcast over the FULL logits row (vocab), not the
    /// head-projection width `Q_SIZE`: the step carries the width of the
    /// rows it writes; covering only `Q_SIZE` leaves each row's tail
    /// unscaled — a non-argmax-invariant partial multiply (granite
    /// gibberish). The fix is type-enforced via `ActivationWidth` (a
    /// `p.q_size` cannot reach `activation_broadcast` at all); this pins
    /// the resulting dispatch. Pure-CPU lowering check.
    #[test]
    fn scalar_mul_after_lm_head_gemm_broadcasts_over_vocab_not_qsize() {
        use crate::tape::lowered::ActivationWidth;
        const VOCAB: u32 = 49_159; // distinct from TestParams::Q_SIZE (2048)
        const BUCKET_M: u32 = 4;
        assert_ne!(
            VOCAB,
            TestParams::Q_SIZE as u32,
            "fixture needs vocab != Q_SIZE"
        );

        let width = ActivationWidth::of_cols(VOCAB);
        let scalar_mul =
            MetalStep::ScalarMul(Slot::new(2), Slot::new(3), Scale::new(0.0625), width);
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &scalar_mul,
            row(),
            StepAt {
                chunked: false,
                bucket_m: BUCKET_M,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower scalar_mul");
        assert_eq!(cmds.len(), 1);
        let cmd = &cmds[0];
        assert_eq!(cmd.lowered().kernel, KernelId::ScalarMul);

        // `dispatch_1d` rounds `eff_m * width` up by THREADS_PER_GROUP (256).
        const TPG: u32 = 256;
        let want_groups = (BUCKET_M * VOCAB).div_ceil(TPG);
        let qsize_groups = (BUCKET_M * TestParams::Q_SIZE as u32).div_ceil(TPG);
        assert_eq!(
            cmd.lowered().dispatch.threadgroups.0,
            want_groups,
            "ScalarMul must cover bucket_m*vocab (the full logits row)"
        );
        assert_ne!(
            cmd.lowered().dispatch.threadgroups.0,
            qsize_groups,
            "the granite bug: bucket_m*Q_SIZE leaves the logits-row tail unscaled"
        );
        assert!(
            cmd.lowered().dispatch.m_scaling.is_some(),
            "ScalarMul carries X-axis m_scaling for the num_tokens rescale"
        );
    }

    /// `step` lowered alone at `bucket_m` for a model of `p`. Pure-CPU.
    fn lower_alone(p: &ModelFacts, step: &MetalStep, bucket_m: u32) -> Vec<TapeCommand> {
        lower_one(
            p,
            step,
            row(),
            StepAt {
                chunked: false,
                bucket_m,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut ScratchBytes::default(),
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower")
    }

    /// The embed splice dispatches whole rows: a grid row per bucket row,
    /// m_scaled on Y to the live tokens, at a width 256 does not divide —
    /// a flat grid over `rows · hidden` rounded up to whole threadgroups
    /// reached a padding row and spliced its destination lane (0) onto row 0.
    #[test]
    fn the_embed_splice_dispatches_whole_rows() {
        let p = with(tp(), |x| x.hidden = HiddenSize::new(2688));
        let cmds = lower_alone(&p, &MetalStep::SpliceMmEmbeds(Slot::new(0)), 8);
        let d = cmds[0].lowered().dispatch;
        assert_eq!(d.threadgroups, (2688u32.div_ceil(256), 8, 1));
        assert_eq!(d.threads_per_threadgroup, (256, 1, 1));
        let scaling = d.m_scaling.expect("row m_scaling");
        assert!(matches!(scaling.axis, crate::tape::lowered::MScaleAxis::Y));
        assert!(scaling.set_axis.is_none());
    }

    /// At `bucket_m < vector_limit` we should land in the qmv branch
    /// and pick `qmv_fast` for the Llama-1B q_proj shape (N=2048,
    /// K=2048, gs=64, bits=4). N % 8 == 0 && K % 512 == 0 → fast,
    /// not generic; K ∉ {64,128} → not quad.
    #[test]
    fn affine_qmm_lowers_to_qmv_fast_at_decode_bucket() {
        let inst = MetalStep::AffineQmm(q_proj());
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m: 1,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 5,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 1, "qmv branch emits exactly one command");
        assert_eq!(
            scratch.splitk, 0,
            "qmv branch never allocates splitk scratch"
        );
        let cmd = &cmds[0];
        assert_eq!(cmd.lowered().kernel, KernelId::AffineQmvFast);
        assert_eq!(cmd.lowered().library, "quantized_qmv");
        assert_eq!(
            cmd.lowered().function,
            "affine_qmv_fast_bf16_s_f16_gs_64_b_4_batch_0"
        );
        assert_eq!(
            cmd.lowered().constants,
            vec![ConstantValue::int(0, 2048), ConstantValue::int(1, 2048)],
        );
        // qmv_fast grid: (M, ceil(N/4), B); group: (32, 2, 1).
        assert_eq!(cmd.lowered().dispatch.threadgroups, (1, 2048 / 4, 1));
        assert_eq!(cmd.lowered().dispatch.threads_per_threadgroup, (32, 2, 1));
        // 5 bindings: weight (idx 0), scales (1), biases (2), in (3), out (4).
        assert_eq!(cmd.lowered().bindings.len(), 5);
        // The `layer` baked into the bindings = inst.layer + layer_offset.
        // The site's first Linear source, at inst.layer + layer_offset.
        let affine = affine_weight_bindings(src(WeightKind::Linear, 0), LayerId::new(8));
        assert_eq!(cmd.lowered().bindings[..3], affine);
        match &cmd.lowered().bindings[0] {
            Binding::Source {
                which,
                layer,
                binding_index,
                ..
            } => {
                assert_eq!(*which, WeightTensor::Weight);
                assert_eq!(layer.get(), 8);
                assert_eq!(*binding_index, 0);
            }
            _ => panic!("bindings[0]: expected Source"),
        }
        match &cmd.lowered().bindings[1] {
            Binding::Source { which, .. } => assert_eq!(*which, WeightTensor::AffineScales),
            _ => panic!("bindings[1]: expected AffineScales Source"),
        }
        match &cmd.lowered().bindings[2] {
            Binding::Source { which, .. } => assert_eq!(*which, WeightTensor::AffineBiases),
            _ => panic!("bindings[2]: expected AffineBiases Source"),
        }
        match &cmd.lowered().bindings[3] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 7);
                assert_eq!(*binding_index, 3);
            }
            _ => panic!("bindings[3]: expected in_slot ArenaSlot"),
        }
        match &cmd.lowered().bindings[4] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 11);
                assert_eq!(*binding_index, 4);
            }
            _ => panic!("bindings[4]: expected out_slot ArenaSlot"),
        }
        assert!(matches!(cmd, TapeCommand::Dispatch(_)));
    }

    /// At a bucket_m where `pick_qmm_t_kernel` returns `Standard`
    /// (current_tgs ≥ 512 → split_k=1), AffineQmm lowers to a single
    /// `KernelId::AffineQmmT` command. bucket_m=512 with N=K=2048,
    /// gs=64 gives n_tiles=64, m_tiles=16 → current_tgs=1024 ≥ 512.
    /// aligned_N=true since N=2048 % 32 == 0.
    #[test]
    fn affine_qmm_lowers_to_qmm_t_standard_when_grid_full() {
        let inst = MetalStep::AffineQmm(q_proj());
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m: 512,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 1, "Standard path emits exactly one command");
        assert_eq!(
            scratch.splitk, 0,
            "Standard path never allocates splitk scratch"
        );
        let cmd = &cmds[0];
        assert_eq!(cmd.lowered().kernel, KernelId::AffineQmmT);
        assert_eq!(cmd.lowered().library, "quantized_qmm");
        assert_eq!(
            cmd.lowered().function,
            "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_true_batch_0"
        );
        assert_eq!(
            cmd.lowered().constants,
            vec![
                ConstantValue::int(0, 2048),
                ConstantValue::int(1, 2048),
                ConstantValue::int(2, 512),
            ],
        );
        // qmm_t grid: (ceil(N/32), ceil(M/32), B); group: (32, 2, 2).
        assert_eq!(
            cmd.lowered().dispatch.threadgroups,
            (2048 / 32, 512 / 32, 1)
        );
        assert_eq!(cmd.lowered().dispatch.threads_per_threadgroup, (32, 2, 2));
        assert_eq!(cmd.lowered().bindings.len(), 5);
        assert!(matches!(cmd, TapeCommand::Dispatch(_)));
    }

    /// At a bucket_m where `pick_qmm_t_kernel` returns SplitK
    /// (current_tgs < 512), AffineQmm lowers to TWO commands:
    /// `AffineQmmTSplitK` writing to the shared scratch buffer +
    /// `SplitKReduceSum` reducing `[split_k, M, N]` → `[M, N]`.
    /// bucket_m=64 with N=K=2048, gs=64 → n_tiles=64, m_tiles=2,
    /// current_tgs=128, split_k=4 (gated to 2048 % (4*64) == 0).
    #[test]
    fn affine_qmm_lowers_to_qmm_t_splitk_pair_at_sparse_prefill() {
        let inst = MetalStep::AffineQmm(q_proj());
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m: 64,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 2, "SplitK pair emits two commands");
        // Scratch sized to split_k * M * N * 2 bytes (bf16 = 2):
        // 4 * 64 * 2048 * 2 = 1_048_576.
        assert_eq!(scratch.splitk, 4 * 64 * 2048 * 2);

        let qmm_t = &cmds[0];
        assert_eq!(qmm_t.lowered().kernel, KernelId::AffineQmmTSplitK);
        assert_eq!(qmm_t.lowered().library, "quantized_qmm");
        assert_eq!(
            qmm_t.lowered().function,
            "affine_qmm_t_splitk_bf16_s_f16_gs_64_b_4_alN_true",
        );
        // qmm_t_splitk grid: (n_tiles, m_tiles, split_k); group same as qmm_t.
        assert_eq!(qmm_t.lowered().dispatch.threadgroups, (64, 2, 4));
        assert_eq!(qmm_t.lowered().dispatch.threads_per_threadgroup, (32, 2, 2));
        // Bindings: w/scales/biases as Weight (0/1/2), in as ArenaSlot (3),
        // y output as Scratch (4).
        assert_eq!(qmm_t.lowered().bindings.len(), 5);
        match &qmm_t.lowered().bindings[4] {
            Binding::Scratch { binding_index } => assert_eq!(*binding_index, 4),
            _ => panic!("qmm_t bindings[4]: expected Scratch"),
        }

        let reduce = &cmds[1];
        assert_eq!(reduce.lowered().kernel, KernelId::SplitKReduceSum);
        assert_eq!(reduce.lowered().library, "quantized_splitk_reduce");
        assert_eq!(reduce.lowered().function, "splitk_reduce_sum_bf16");
        // reduce constants: 0=M, 1=N, 2=split_k.
        assert_eq!(
            reduce.lowered().constants,
            vec![
                ConstantValue::uint(0, 64),
                ConstantValue::uint(1, 2048),
                ConstantValue::uint(2, 4),
            ],
        );
        // Bindings: 0 = output ArenaSlot, 1 = Scratch input.
        assert_eq!(reduce.lowered().bindings.len(), 2);
        match &reduce.lowered().bindings[0] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 11);
                assert_eq!(*binding_index, 0);
            }
            _ => panic!("reduce bindings[0]: expected out ArenaSlot"),
        }
        match &reduce.lowered().bindings[1] {
            Binding::Scratch { binding_index } => assert_eq!(*binding_index, 1),
            _ => panic!("reduce bindings[1]: expected Scratch"),
        }
    }

    /// SiluMul lowers to a 1D dispatch over `bucket_m * width`
    /// elements with three ArenaSlot bindings (out, gate, up). Function
    /// constant 0 holds the total element count; `width` rides on the
    /// instruction (macro-baked from the claim's gate/up Gemm N).
    #[test]
    fn silu_mul_lowers_with_three_arena_bindings_and_n_constant() {
        let inst = MetalStep::SiluMul(
            /*gate=*/ Slot::new(5),
            /*up=*/ Slot::new(6),
            /*out=*/ Slot::new(7),
            /*width=*/ IntermediateSize::new(11008),
        );
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m: 64,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 1, "SiluMul emits exactly one command");
        let cmd = &cmds[0];
        assert_eq!(cmd.lowered().kernel, KernelId::SiluMul);
        assert_eq!(cmd.lowered().library, "silu_mul");
        assert_eq!(cmd.lowered().function, "silu_mul_bf16");
        // n = bucket_m * width = 64 * 11008 (the instruction-carried
        // width, independent of TestParams::INTERMEDIATE_SIZE).
        let n_expected = 64 * 11008_u32;
        assert_eq!(
            cmd.lowered().constants,
            vec![ConstantValue::uint(0, n_expected)]
        );
        assert_eq!(cmd.lowered().bindings.len(), 3);
        match &cmd.lowered().bindings[0] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 7);
                assert_eq!(*binding_index, 0);
            }
            _ => panic!("bindings[0]: expected out_slot ArenaSlot"),
        }
        match &cmd.lowered().bindings[1] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 5);
                assert_eq!(*binding_index, 1);
            }
            _ => panic!("bindings[1]: expected gate_slot ArenaSlot"),
        }
        match &cmd.lowered().bindings[2] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 6);
                assert_eq!(*binding_index, 2);
            }
            _ => panic!("bindings[2]: expected up_slot ArenaSlot"),
        }
        assert!(matches!(cmd, TapeCommand::Dispatch(_)));
    }

    /// Unaligned-N Llama-1B-style lm_head (N=128256 — 128256 % 32 = 0
    /// so this is actually aligned). Use a synthetic shape for the
    /// unaligned branch: N=2050 → N % 32 = 2 → alN=false. Use
    /// bucket_m=512 so we stay on the Standard path
    /// (`pick_qmm_t_kernel` returns SplitK at small bucket_m).
    #[test]
    fn affine_qmm_qmm_t_unaligned_n_picks_unaligned_kernel() {
        let inst = MetalStep::AffineQmm(AffineMatmul {
            layer: LayerId::new(0),
            n: NDim::new(2050),
            ..q_proj()
        });
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m: 512,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 1);
        let cmd = &cmds[0];
        assert_eq!(
            cmd.lowered().function,
            "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_false_batch_0"
        );
        // Ceil-div on N: 2050.div_ceil(32) = 65; M-tiles: 512/32 = 16.
        assert_eq!(cmd.lowered().dispatch.threadgroups, (65, 512 / 32, 1));
    }

    /// AffineEmbed lowers to a single command targeting
    /// `affine_embed_<dtype>_gs_<gs>_b_4` in `quantized_dequantize`,
    /// with hidden_size in function_constant(0) and a 2D dispatch
    /// (bytes_per_row in X, num_tokens in Y).
    #[test]
    fn affine_embed_lowers_to_single_command_with_2d_dispatch() {
        let inst = MetalStep::AffineEmbed(
            /*out_slot=*/ Slot::new(0),
            AffineGroupSize::new(64).unwrap(),
            AffineBits::new(4).unwrap(),
            crate::tape::lowered::ActivationWidth::of_cols(2048),
        );
        let bucket_m = 32u32;
        let mut scratch = ScratchBytes::default();
        let cmds = lower_one(
            &tp(),
            &inst,
            row(),
            StepAt {
                chunked: false,
                bucket_m,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 5,
                block_cap: 128,
                m_divisor: 1,
            },
            &mut scratch,
            CodesReading {
                profile: None,
                class: crate::tape::lowered::GenClass::M1,
                as_stored: &AsStoredCodes::default(),
            },
        )
        .expect("lower");
        assert_eq!(cmds.len(), 1, "AffineEmbed always emits a single command");
        assert_eq!(
            scratch.splitk, 0,
            "AffineEmbed never allocates splitk scratch"
        );

        let cmd = &cmds[0];
        assert_eq!(cmd.lowered().kernel, KernelId::AffineEmbed);
        assert_eq!(cmd.lowered().library, "quantized_dequantize");
        // TestParams pins Bf16; group_size=64 → bf16 / s_f16 / gs_64 symbol.
        assert_eq!(cmd.lowered().function, "affine_embed_bf16_s_f16_gs_64_b_4");

        // function_constant(0) = hidden_size = the step's width = 2048.
        assert_eq!(cmd.lowered().constants, vec![ConstantValue::uint(0, 2048)]);

        // 2D dispatch: (HIDDEN_SIZE/2 / THREADS_PER_GROUP, bucket_m, 1).
        // HIDDEN_SIZE=2048 → bytes_per_row=1024; THREADS_PER_GROUP=256.
        // groups_x = 1024.div_ceil(256) = 4.
        assert_eq!(cmd.lowered().dispatch.threadgroups, (4, bucket_m, 1));
        assert_eq!(
            cmd.lowered().dispatch.threads_per_threadgroup,
            (THREADS_PER_GROUP, 1, 1)
        );

        // 5 bindings: weight (0), scales (1), biases (2), input_ids (3), out (4).
        assert_eq!(cmd.lowered().bindings.len(), 5);
        let embedding = src(WeightKind::AffineQuantEmbedding, 0);
        match &cmd.lowered().bindings[0] {
            Binding::Source {
                ix,
                which,
                layer,
                binding_index,
            } => {
                assert_eq!(*ix, embedding);
                assert_eq!(*which, WeightTensor::Weight);
                // Embed is unlayered — `layer = 0` regardless of layer_offset.
                assert_eq!(layer.get(), 0);
                assert_eq!(*binding_index, 0);
            }
            _ => panic!("bindings[0]: expected the AffineQuantEmbedding source"),
        }
        match &cmd.lowered().bindings[1] {
            Binding::Source { ix, which, .. } => {
                assert_eq!((*ix, *which), (embedding, WeightTensor::AffineScales))
            }
            _ => panic!("bindings[1]: expected AffineScales"),
        }
        match &cmd.lowered().bindings[2] {
            Binding::Source { ix, which, .. } => {
                assert_eq!((*ix, *which), (embedding, WeightTensor::AffineBiases))
            }
            _ => panic!("bindings[2]: expected AffineBiases"),
        }
        match &cmd.lowered().bindings[3] {
            Binding::Runtime {
                kind,
                binding_index,
            } => {
                assert_eq!(*kind, RuntimeBindingKind::InputIds);
                assert_eq!(*binding_index, 3);
            }
            _ => panic!("bindings[3]: expected InputIds runtime"),
        }
        match &cmd.lowered().bindings[4] {
            Binding::ArenaSlot {
                slot,
                binding_index,
            } => {
                assert_eq!(*slot, 0);
                assert_eq!(*binding_index, 4);
            }
            _ => panic!("bindings[4]: expected out_slot ArenaSlot"),
        }
        assert!(matches!(cmd, TapeCommand::Dispatch(_)));
    }

    /// The router reads the token rows it routes in every bake: a sorted bake's sort runs after
    /// it, so the sort's copy holds the previous layer's rows. Its expert projections read that
    /// copy. Qwen3.6-35B-A3B's block (top 8, raw router input) at 128 experts, at buckets 1, 8
    /// and 64: 8, 64 and 512 pairs — gathered, sorted and grouped.
    /// Qwen3.6-35B-A3B's MoE block (top 8, raw router input, 4-bit g64 experts) at `experts`.
    fn qwen_moe_block(experts: u32) -> crate::tape::step::MoeBlock {
        use crate::tape::ids::{AffineBits, HiddenSize, IntermediateSize, NumExperts, TopK};
        use crate::tape::step::{ExpertQuant, ExpertWidths, MoeBlock, RouterInput};
        use scratchy_subtile::subtile_ir::{ExpertBundle, RouterBundle};
        let four = AffineBits::new(4).unwrap();
        MoeBlock {
            experts: NumExperts::new(experts),
            top_k: TopK::new(8),
            inter: IntermediateSize::new(512),
            hidden: HiddenSize::new(2048),
            router_in: HiddenSize::new(2048),
            router: RouterBundle::SharedFused,
            bundle: ExpertBundle::SharedFused,
            input: RouterInput::Raw,
            quant: ExpertQuant {
                codes: scratchy_tensors::Codes::affine(4, 64).unwrap(),
                widths: ExpertWidths {
                    gate: Some(four),
                    up: four,
                    down: four,
                },
            },
        }
    }

    /// A bake groups its experts from 4 pairs per expert (mlx's gate) and sorts them at 0.5–1
    /// (where #232 measured the sort winning), and at a lane's verify bucket at any density
    /// (Splash's decode plan); anything else gathers. On the bucket ladder at top 8: Gemma-4's 128
    /// experts keep the choices they were measured at (sorted at 8, grouped from 64). Qwen3.6's
    /// 256 sort at 8 and gather at 64, where a short prompt prefilled in 98 ms gathered, 105 ms
    /// grouped, 161 ms sorted.
    #[test]
    fn a_bake_groups_and_sorts_where_measured_to_win() {
        let p = tp();
        let grouping = |experts, bucket_m| {
            MoeScratch::of(&qwen_moe_block(experts), bucket_m, &p, &mut 0).grouping
        };
        use MoeGrouping::{Gathered, Grouped, Sorted};
        for (experts, want) in [
            (
                128,
                [Gathered, Gathered, Gathered, Sorted, Grouped, Grouped],
            ),
            (
                256,
                [Gathered, Gathered, Gathered, Sorted, Gathered, Grouped],
            ),
        ] {
            let got = [1, 2, 4, 8, 64, 512].map(|bucket_m| grouping(experts, bucket_m));
            assert!(got == want, "{experts} experts: {:?}", got.map(|g| g.pad()));
        }
    }

    /// gpt-oss-120b's MoE block: 128 experts, top 4, SwiGLU-OAI over 3-bit g64 experts with
    /// per-expert LINEAR biases, raw (biased-linear) router input.
    fn gptoss_moe_block() -> crate::tape::step::MoeBlock {
        use crate::tape::ids::{AffineBits, HiddenSize, IntermediateSize, NumExperts, TopK};
        use crate::tape::step::{ExpertQuant, ExpertWidths, MoeBlock, RouterInput};
        use scratchy_subtile::subtile_ir::{ExpertBundle, RouterBundle};
        let three = AffineBits::new(3).unwrap();
        MoeBlock {
            experts: NumExperts::new(128),
            top_k: TopK::new(4),
            inter: IntermediateSize::new(2880),
            hidden: HiddenSize::new(2880),
            router_in: HiddenSize::new(2880),
            router: RouterBundle::GptOss,
            bundle: ExpertBundle::GptOss,
            input: RouterInput::Raw,
            quant: ExpertQuant {
                codes: scratchy_tensors::Codes::affine(4, 64).unwrap(),
                widths: ExpertWidths {
                    gate: Some(three),
                    up: three,
                    down: three,
                },
            },
        }
    }

    /// The whitelist grew GptOss for its prefill: a 512-row prompt re-read each expert slab 16
    /// times gathered (803 GB, 1462 ms) where the grouped GEMMs read it once. The ladder the
    /// gates give it: decode buckets gather — the same fused commands as before the whitelist
    /// grew — bucket 16 sorts (64 pairs at 0.5 per expert, Gemma-4's own regime), and the
    /// prefill buckets group from 4 pairs per expert (mlx's gate, bucket 128 here).
    #[test]
    fn a_gptoss_block_groups_where_mlx_groups_it() {
        let p = tp();
        let grouping =
            |bucket_m| MoeScratch::of(&gptoss_moe_block(), bucket_m, &p, &mut 0).grouping;
        use MoeGrouping::{Gathered, Grouped, Sorted};
        let got = [1, 8, 16, 32, 64, 128, 512].map(grouping);
        let want = [
            Gathered, Gathered, Sorted, Gathered, Gathered, Grouped, Grouped,
        ];
        assert!(got == want, "gpt-oss: {:?}", got.map(|g| g.pad()));
    }

    /// A grouped GptOss bake's GEMMs cannot add the experts' LINEAR biases, so the decomposed
    /// act and combine do: the [E, 2·inter] gate/up bias at the act's buffer 4 (its switch at
    /// constant 3, the row's expert from `indices_pad` at buffer 3), the [E, hidden] down bias
    /// at the combine's buffer 5 with the pair's own top-k index at 4. At bucket 512 — the
    /// measured prefill regime, the NAX grouped GEMMs (is_nax, bits 3, gs 64).
    #[test]
    fn a_grouped_gptoss_bake_binds_its_linear_biases() {
        use crate::tape::ids::{AffineBits, AffineGroupSize};
        use crate::tape::step::{CombineEnds, ExpertMatmul, ExpertWidth, MoeRows, MoeStep};
        use ConstantValue as C;
        use scratchy_subtile::subtile_ir::ExpertProj;
        let (block, p) = (gptoss_moe_block(), tp());
        let at = MoeBake {
            bucket_m: 512,
            fewest_rows: std::num::NonZeroU32::MIN,
            layer_offset: 0,
            is_nax: true,
            f16_compute: false,
            codes: super::super::kernel_constants::AffineCodesTarget::of(None),
        };
        let lower = |step| {
            lower_moe_step(&p, &block, step, row(), at, &mut 0).expect("a GptOss step lowers")
        };
        let three = AffineBits::new(3).unwrap();
        let gate = ExpertMatmul {
            rows: MoeRows::Tokens(Slot::new(1)),
            layer: LayerId::new(0),
            proj: ExpertProj::Gate,
            group_size: AffineGroupSize::new(64).unwrap(),
            width: ExpertWidth::OpUniform(three),
        };

        // The act: the GateUpAct decomposition's tail after its two NAX GEMMs.
        let commands = lower(MoeStep::GateUpAct(
            gate,
            ExpertWidth::OpUniform(three),
            GatedAct::SwigluOai,
            None,
        ));
        assert_eq!(commands.len(), 3, "gate GEMM, up GEMM, act");
        let (s, act) = (MoeScratch::of(&block, 512, &p, &mut 0), &commands[2]);
        assert_eq!(act.lowered().kernel, KernelId::SwigluOaiMul);
        let n = s.l.mpad_max * 2880;
        assert_eq!(
            act.lowered().constants,
            vec![
                C::uint(0, n),
                C::uint(1, 2880),
                C::uint(2, 128),
                C::boolean(3, true),
            ]
        );
        let bias = src(WeightKind::GptOssMoe, 0);
        assert_eq!(
            act.lowered().bindings,
            vec![
                s.at(0, MoeRegion::ExpertGate),
                s.at(1, MoeRegion::ExpertGate),
                s.at(2, MoeRegion::ExpertUp),
                Binding::MoeScratch {
                    binding_index: 3,
                    byte_offset: s.l.grp_indices_pad,
                },
                Binding::Source {
                    ix: bias,
                    which: WeightTensor::MoeExpertGateUpLinearBias,
                    layer: LayerId::new(0),
                    binding_index: 4,
                },
            ]
        );

        // The combine: the DownCombine decomposition's tail after its NAX GEMM, the pair's own
        // top-k index naming the expert whose down bias it adds.
        let down = ExpertMatmul {
            rows: MoeRows::Scratch(MoeRegion::ExpertGate),
            layer: LayerId::new(0),
            proj: ExpertProj::Down,
            group_size: AffineGroupSize::new(64).unwrap(),
            width: ExpertWidth::OpUniform(three),
        };
        let commands = lower(MoeStep::DownCombine(
            down,
            Slot::new(2),
            CombineEnds::default(),
        ));
        assert_eq!(commands.len(), 2, "down GEMM, combine");
        let combine = &commands[1];
        assert_eq!(combine.lowered().kernel, KernelId::MoeWeightedSum);
        assert_eq!(
            combine.lowered().constants,
            vec![
                C::int(0, 4),
                C::int(1, 2880),
                C::boolean(2, true),
                C::boolean(3, true),
            ]
        );
        assert_eq!(
            combine.lowered().bindings,
            vec![
                s.at(0, MoeRegion::ExpertDown),
                s.at(1, MoeRegion::TopKScores),
                Binding::ArenaSlot {
                    slot: 2,
                    binding_index: 2,
                },
                Binding::MoeScratch {
                    binding_index: 3,
                    byte_offset: s.l.grp_pos,
                },
                s.at(4, MoeRegion::TopKIndices),
                Binding::Source {
                    ix: bias,
                    which: WeightTensor::MoeExpertDownLinearBias,
                    layer: LayerId::new(0),
                    binding_index: 5,
                },
            ]
        );
    }

    /// A grouped W4A8 bake — Qwen3.6-35B's uniform 4-bit g64 experts on M5's offset-8 codes —
    /// fuses the act into the quant pre-pass: the gate/up GEMMs, then ONE
    /// `affine_gather_w4a8_quant_silu_*` reading their rows and writing the int8 scratch
    /// (no elementwise act, no bf16 intermediate), and the down projection reading that scratch
    /// with no quant of its own. The same `moe_w4a8` decides both, so the pair cannot disagree.
    #[test]
    fn a_grouped_w4a8_bake_fuses_the_act_into_the_quant() {
        use crate::tape::ids::{AffineBits, AffineGroupSize};
        use crate::tape::step::{CombineEnds, ExpertMatmul, ExpertWidth, MoeRows, MoeStep};
        use scratchy_subtile::subtile_ir::{ExpertProj, UngatedAct};
        let (block, p) = (qwen_moe_block(256), tp());
        let at = MoeBake {
            bucket_m: 512,
            fewest_rows: std::num::NonZeroU32::MIN,
            layer_offset: 0,
            is_nax: true,
            f16_compute: false,
            codes: super::super::kernel_constants::AffineCodesTarget::of(Some(
                &crate::tape::targets::M5_10CORE,
            )),
        };
        let lower =
            |step| lower_moe_step(&p, &block, step, row(), at, &mut 0).expect("a W4A8 step lowers");
        let four = AffineBits::new(4).unwrap();
        let gate = ExpertMatmul {
            rows: MoeRows::Tokens(Slot::new(1)),
            layer: LayerId::new(0),
            proj: ExpertProj::Gate,
            group_size: AffineGroupSize::new(64).unwrap(),
            width: ExpertWidth::OpUniform(four),
        };

        let commands = lower(MoeStep::GateUpAct(
            gate,
            ExpertWidth::OpUniform(four),
            GatedAct::Silu,
            None,
        ));
        let kernels: Vec<KernelId> = commands.iter().map(|c| c.lowered().kernel).collect();
        assert_eq!(
            kernels,
            [
                KernelId::AffineGatherQmmW4a8,
                KernelId::AffineGatherQmmW4a8,
                KernelId::AffineGatherW4a8ActQuant,
            ],
            "gate GEMM, up GEMM, the fused act+quant"
        );
        let (s, act) = (MoeScratch::of(&block, 512, &p, &mut 0), &commands[2]);
        assert_eq!(
            act.lowered().function,
            w4a8_act_quant_static_name(W4a8Act::Silu, dequant_dtype_for(&p))
        );
        assert_eq!(
            act.lowered().bindings,
            vec![
                s.at(0, MoeRegion::ExpertGate),
                s.at(1, MoeRegion::ExpertUp),
                Binding::MoeScratch {
                    binding_index: 2,
                    byte_offset: s.l.grp_x_pad,
                },
                Binding::MoeScratch {
                    binding_index: 3,
                    byte_offset: s.l.grp_indices_pad,
                },
            ]
        );
        let mpad = s.l.mpad_max;
        assert_eq!(
            act.lowered().constants,
            vec![
                ConstantValue::int(0, 512),
                ConstantValue::int(2, mpad as i32),
                ConstantValue::int(4, 256),
            ]
        );
        assert_eq!(
            act.lowered().dispatch.threadgroups,
            ((512u32 / 64).div_ceil(16), mpad, 1),
            "the pre-pass's own grid"
        );

        let down = ExpertMatmul {
            rows: MoeRows::Scratch(MoeRegion::ExpertGate),
            layer: LayerId::new(0),
            proj: ExpertProj::Down,
            group_size: AffineGroupSize::new(64).unwrap(),
            width: ExpertWidth::OpUniform(four),
        };
        let commands = lower(MoeStep::DownCombine(
            down,
            Slot::new(2),
            CombineEnds::default(),
        ));
        let kernels: Vec<KernelId> = commands.iter().map(|c| c.lowered().kernel).collect();
        assert_eq!(
            kernels,
            [KernelId::AffineGatherQmmW4a8, KernelId::MoeWeightedSum],
            "the down GEMM reads the act's scratch — no quant of its own"
        );

        // The ungated twin: Nemotron-H's relu² runs through the same fused command, the
        // up rows at its gate slot (the up binding itself dead — the kernel never loads
        // it for relu²).
        let relu2 = lower(MoeStep::Act(UngatedAct::Relu2));
        assert_eq!(relu2.len(), 1, "one fused command, no elementwise act");
        assert_eq!(
            relu2[0].lowered().kernel,
            KernelId::AffineGatherW4a8ActQuant
        );
        assert_eq!(
            relu2[0].lowered().function,
            w4a8_act_quant_static_name(W4a8Act::Relu2, dequant_dtype_for(&p))
        );
        assert_eq!(
            relu2[0].lowered().bindings,
            vec![
                s.at(0, MoeRegion::ExpertUp),
                s.at(1, MoeRegion::ExpertUp),
                Binding::MoeScratch {
                    binding_index: 2,
                    byte_offset: s.l.grp_x_pad,
                },
                Binding::MoeScratch {
                    binding_index: 3,
                    byte_offset: s.l.grp_indices_pad,
                },
            ]
        );
    }

    #[test]
    fn the_router_reads_token_rows_in_every_grouping() {
        use crate::tape::ids::{AffineBits, AffineGroupSize};
        use crate::tape::step::{ExpertMatmul, ExpertWidth, MoeRows, MoeStep};
        use scratchy_subtile::subtile_ir::ExpertProj;
        let four = AffineBits::new(4).unwrap();
        let block = qwen_moe_block(128);
        let tokens = MoeRows::Tokens(Slot::new(1));
        let p = tp();
        let sorted_rows = |bucket_m| {
            let mut bytes = 0;
            let s = MoeScratch::of(&block, bucket_m, &p, &mut bytes);
            (s.grouping, s.at(3, MoeRegion::SortedRows))
        };
        for bucket_m in [1, 8, 64] {
            let at = MoeBake {
                bucket_m,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                is_nax: false,
                f16_compute: false,
                codes: super::super::kernel_constants::AffineCodesTarget::of(None),
            };
            let lower = |step| {
                lower_moe_step(&p, &block, step, row(), at, &mut 0).expect("a MoE step lowers")
            };
            let router = lower(MoeStep::RouterLogits(tokens, LayerId::new(0), None));
            assert_eq!(
                router[0].bindings().nth(1),
                Some(Binding::ArenaSlot {
                    slot: 1,
                    binding_index: 1
                }),
                "bucket {bucket_m}: the router's input rows"
            );
            let gate = ExpertMatmul {
                rows: tokens,
                layer: LayerId::new(0),
                proj: ExpertProj::Gate,
                group_size: AffineGroupSize::new(64).unwrap(),
                width: ExpertWidth::OpUniform(four),
            };
            let (grouping, copy) = sorted_rows(bucket_m);
            if grouping == MoeGrouping::Sorted {
                let gate = lower(MoeStep::ExpertMatmul(gate));
                assert_eq!(
                    gate[0].lowered().bindings[3],
                    copy,
                    "the sorted gate reads the sort's copy"
                );
            }
        }
        assert!(
            sorted_rows(8).0 == MoeGrouping::Sorted,
            "bucket 8 is the sorted bake"
        );
    }

    /// Nemotron-3-Super's LatentMoE block: an ungated relu² bank of 512 experts at top 22 over a
    /// 1024-wide latent, its router reading the 4096-wide block input, `fc1` 4-bit, `fc2` 2-bit.
    fn latent_relu2_block() -> crate::tape::step::MoeBlock {
        use crate::tape::ids::{AffineBits, HiddenSize, IntermediateSize, NumExperts, TopK};
        use crate::tape::step::{ExpertQuant, ExpertWidths, RouterInput};
        use scratchy_subtile::subtile_ir::{ExpertBundle, RouterBundle};
        MoeBlock {
            experts: NumExperts::new(512),
            top_k: TopK::new(22),
            inter: IntermediateSize::new(2688),
            hidden: HiddenSize::new(1024),
            router_in: HiddenSize::new(4096),
            router: RouterBundle::SharedFused,
            bundle: ExpertBundle::SharedFused,
            input: RouterInput::Raw,
            quant: ExpertQuant {
                codes: scratchy_tensors::Codes::affine(4, 64).unwrap(),
                widths: ExpertWidths {
                    gate: None,
                    up: AffineBits::new(4).unwrap(),
                    down: AffineBits::new(2).unwrap(),
                },
            },
        }
    }

    /// An ungated bank runs its one in-projection and relu²: gathered, as the gated command at
    /// `GATED_ACT = 3`, binding no up projection and writing the up rows; grouped, as the grouped
    /// GEMM then `relu2` in place over those rows. Its router contracts the block input, not the
    /// latent the experts read.
    #[test]
    fn an_ungated_bank_runs_its_one_projection_then_relu2() {
        use crate::tape::ids::{AffineBits, AffineGroupSize};
        use crate::tape::step::{ExpertMatmul, ExpertWidth, MoeRows, MoeStep, UngatedAct};
        use scratchy_subtile::subtile_ir::ExpertProj;
        let (block, p) = (latent_relu2_block(), tp());
        let up = ExpertMatmul {
            rows: MoeRows::Tokens(Slot::new(1)),
            layer: LayerId::new(0),
            proj: ExpertProj::Up,
            group_size: AffineGroupSize::new(64).unwrap(),
            width: ExpertWidth::Declared(AffineBits::new(4).unwrap()),
        };
        let lower = |step, bucket_m| {
            let at = MoeBake {
                bucket_m,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                is_nax: false,
                f16_compute: false,
                codes: super::super::kernel_constants::AffineCodesTarget::of(None),
            };
            lower_moe_step(&p, &block, step, row(), at, &mut 0).expect("a MoE step lowers")
        };
        let step = MoeStep::UpAct(up, UngatedAct::Relu2, None);
        let gathered = lower(step, 1);
        let [cmd] = gathered.as_slice() else {
            panic!("gathered: one command, got {}", gathered.len())
        };
        assert_eq!(cmd.lowered().kernel, KernelId::MoeGateUpAct);
        let act = cmd.lowered().constants.iter().find(|c| c.index == 3);
        assert_eq!(act.map(|c| c.bits), Some(3), "the ungated relu² epilogue");
        let bound: Vec<u8> = cmd.lowered().bindings.iter().map(binding_index).collect();
        assert!(
            !bound.iter().any(|i| (6..=9).contains(i)),
            "no up projection: {bound:?}"
        );
        let scratch = MoeScratch::of(&block, 1, &p, &mut 0);
        assert!(
            cmd.lowered()
                .bindings
                .contains(&scratch.at(5, MoeRegion::ExpertUp))
        );
        // 2048 rows × 22 picks over 512 experts: 88 per expert, a grouped bake.
        let grouped = lower(step, 2048);
        let kernels: Vec<KernelId> = grouped.iter().map(|c| c.lowered().kernel).collect();
        assert_eq!(
            kernels,
            [KernelId::AffineGatherQmmT, KernelId::VisionGelu],
            "the grouped GEMM, then relu2"
        );
        let relu2 = &grouped[1];
        assert_eq!(relu2.lowered().function, "relu2_bf16");
        let up_rows = MoeScratch::of(&block, 2048, &p, &mut 0).at(0, MoeRegion::ExpertUp);
        assert_eq!(
            relu2.lowered().bindings[0],
            up_rows,
            "relu² over the up rows"
        );
        // The router: `[m, 512]` logits contracting the 4096-wide block input.
        let router = lower(
            MoeStep::RouterLogits(MoeRows::Tokens(Slot::new(2)), LayerId::new(0), None),
            8,
        );
        let TapeCommand::Gemm(g) = router[0] else {
            panic!("the router's logits are a GEMM");
        };
        assert_eq!((g.dims.n, g.dims.k), (512, 4096));
    }

    fn binding_index(b: &Binding) -> u8 {
        match *b {
            Binding::ArenaSlot { binding_index, .. }
            | Binding::MoeScratch { binding_index, .. }
            | Binding::Source { binding_index, .. } => binding_index,
            _ => u8::MAX,
        }
    }

    /// A router with its block's input norm folded in writes every row's logits: one row runs the
    /// one-row normed gemv, a multi-row bucket the per-row kernel, a threadgroup row per token.
    #[test]
    fn a_normed_router_writes_every_row() {
        use crate::tape::step::{Eps, GainOffset, MoeRows, MoeStep, RowNorm};
        let block = qwen_moe_block(256);
        let p = tp();
        let norm = RowNorm {
            layer: LayerId::new(0),
            eps: Eps::new(1e-6),
            offset: GainOffset::new(0.0),
        };
        let step =
            MoeStep::RouterLogits(MoeRows::Normed(Slot::new(1), norm), LayerId::new(0), None);
        for bucket_m in [1, 2, 8, 64] {
            let at = MoeBake {
                bucket_m,
                fewest_rows: std::num::NonZeroU32::MIN,
                layer_offset: 0,
                is_nax: false,
                f16_compute: false,
                codes: super::super::kernel_constants::AffineCodesTarget::of(None),
            };
            let router = lower_moe_step(&p, &block, step, row(), at, &mut 0).expect("lowers");
            let [c] = router.as_slice() else {
                panic!(
                    "bucket {bucket_m}: one router command, got {}",
                    router.len()
                );
            };
            assert_eq!(
                c.lowered().kernel,
                KernelId::NormedGemv,
                "bucket {bucket_m}"
            );
            assert_eq!(
                c.lowered().function.starts_with("gemv_normed_rows_"),
                bucket_m > 1,
                "bucket {bucket_m}: {}",
                c.lowered().function
            );
            assert_eq!(c.lowered().dispatch.threadgroups, (256 / 4, bucket_m, 1));
        }
    }
}
